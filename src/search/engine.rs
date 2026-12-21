//! Runs searches: worker threads that fill and evaluate batches, and a controller that decides
//! when to stop and reports progress.
use super::cache::Cache;
use super::params::Params;
use super::time::Budget;
use super::tree::{Collision, Context, Edge, Outcome, State, Tree, Visit};
use crate::chess::{Board, Color, History, Move};
use crate::nn::{Backend, Planes};
use crate::syzygy::Tablebases;
use crate::util::{Rng, fast_pool, promote_current_thread};
use parking_lot::{Condvar, Mutex};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Default, Debug)]
pub struct Limits {
    pub infinite: bool,
    pub ponder: bool,
    pub nodes: Option<u64>,
    pub depth: Option<u32>,
    /// Stop once a mate in at most this many moves is proven.
    pub mate: Option<u32>,
    pub movetime: Option<u64>,
    /// Remaining time and increment in milliseconds, by color.
    pub time: [Option<u64>; 2],
    pub inc: [u64; 2],
    pub movestogo: Option<u32>,
    pub searchmoves: Vec<Move>,
}

/// Search results for one root move, from the side to move's point of view.
#[derive(Clone, Debug)]
pub struct MoveInfo {
    pub multipv: usize,
    pub depth: usize,
    pub seldepth: usize,
    pub time: Duration,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: usize,
    pub tbhits: u64,
    pub wl: f32,
    pub d: f32,
    pub m: f32,
    /// Moves to mate, negative when being mated.
    pub mate: Option<i32>,
    pub visits: u32,
    pub prior: f32,
    pub pv: Vec<Move>,
}

pub enum Event {
    Info(Vec<MoveInfo>),
    Message(String),
    BestMove { best: Option<Move>, ponder: Option<Move> },
}

pub type Sink = Arc<dyn Fn(Event) + Send + Sync>;

/// State shared by everything that takes part in one search.
struct Shared {
    tree: Arc<Mutex<Tree>>,
    cache: Arc<Cache>,
    backend: Arc<dyn Backend>,
    tablebases: Option<Arc<Tablebases>>,
    params: Params,
    limits: Limits,
    stop: AtomicBool,
    /// Set when the best move has been reported; batches may still be running.
    answered: AtomicBool,
    /// Set when the GUI asked to stop, as opposed to the search ending by itself.
    told_to_stop: AtomicBool,
    /// Set while pondering; cleared by `ponderhit`.
    pondering: AtomicBool,
    /// When the clock started, reset by `ponderhit`.
    clock: Mutex<Instant>,
    start_visits: u64,
    pace: Mutex<Pace>,
    load: Mutex<Load>,
    tbhits: AtomicU64,
    error: Mutex<Option<String>>,
    /// Signalled after every batch and on external requests.
    progress: Condvar,
    progress_lock: Mutex<()>,
}

/// Search speed over the last moments. The average since the start is misleading because
/// searches begin with small batches.
struct Pace {
    since: Instant,
    visits: u64,
    /// Visits per second; starts with the speed of the previous search.
    rate: f64,
}

/// What the backend is busy with, to predict when another batch would be done.
#[derive(Clone, Copy)]
struct Load {
    /// Seconds per unit of work, see `Load::work`; 0 until the first batch is done.
    cost: f64,
    /// Work submitted and not finished.
    queued: f64,
    last_done: Instant,
}

impl Load {
    /// Small batches take longer per position, about as if every batch had this many more.
    const FIXED: f64 = 8.0;

    fn new(cost: f64) -> Load {
        Load { cost, queued: 0.0, last_done: Instant::now() }
    }
    fn work(positions: usize) -> f64 {
        positions as f64 + Load::FIXED
    }
    fn submit(&mut self, positions: usize) {
        self.queued += Load::work(positions);
    }
    fn finish(&mut self, positions: usize, submitted: Instant, now: Instant) {
        let work = Load::work(positions);
        self.queued -= work;
        // Batches run one after another, so this one began when the previous one was done.
        let current = (now - submitted.max(self.last_done).min(now)).as_secs_f64() / work;
        self.cost = if self.cost == 0.0 { current } else { self.cost * 0.7 + current * 0.3 };
        self.last_done = now;
    }
    /// The largest batch that would be done within `time`.
    fn room(&self, time: Duration) -> usize {
        if self.cost == 0.0 {
            return usize::MAX;
        }
        (time.as_secs_f64() / self.cost - self.queued - Load::FIXED).max(0.0) as usize
    }
}

struct Running {
    shared: Arc<Shared>,
    controller: JoinHandle<()>,
}

pub struct Engine {
    pub params: Params,
    backend: Arc<dyn Backend>,
    cache: Arc<Cache>,
    tablebases: Option<Arc<Tablebases>>,
    tree: Arc<Mutex<Tree>>,
    running: Option<Running>,
    last_rate: f64,
    last_cost: f64,
    /// Time lost since the last search waiting for its leftover batches.
    waited: Duration,
}

impl Engine {
    pub fn new(backend: Arc<dyn Backend>, params: Params, cache_entries: usize) -> Engine {
        Engine {
            params,
            backend,
            cache: Arc::new(Cache::new(cache_entries)),
            tablebases: None,
            tree: Arc::new(Mutex::new(Tree::new(History::new(Board::startpos())))),
            running: None,
            last_rate: 0.0,
            last_cost: 0.0,
            waited: Duration::ZERO,
        }
    }
    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }
    pub fn set_backend(&mut self, b: Arc<dyn Backend>) {
        self.stop();
        self.backend = b;
        (self.last_rate, self.last_cost) = (0.0, 0.0);
        self.new_game();
    }
    pub fn set_cache_size(&mut self, entries: usize) {
        self.stop();
        self.cache = Arc::new(Cache::new(entries));
    }
    pub fn set_tablebases(&mut self, t: Option<Arc<Tablebases>>) {
        self.stop();
        self.tablebases = t;
        self.reset_tree();
    }
    /// Forgets everything learned about earlier positions.
    pub fn new_game(&mut self) {
        self.stop();
        self.cache.clear();
        self.reset_tree();
        // No clock runs between games.
        self.waited = Duration::ZERO;
    }
    /// Drops the tree but keeps the position, for parameter changes that affect stored values.
    pub fn reset_tree(&mut self) {
        self.stop();
        let mut t = self.tree.lock();
        let history = t.history.clone();
        *t = Tree::new(history);
    }

    /// Sets the position. The tree is kept if the new game continues the current one.
    pub fn set_position(&mut self, start: Board, moves: &[Move]) {
        self.stop();
        let mut history = History::new(start);
        moves.iter().for_each(|&m| history.play(m));
        let mut t = self.tree.lock();
        let known = t.history.entries().len();
        let same = |a: &crate::chess::history::Entry, b: &crate::chess::history::Entry| a.board == b.board;
        let extends = known <= history.entries().len()
            && t.history.entries().iter().zip(history.entries()).all(|(a, b)| same(a, b));
        if extends {
            if known < history.entries().len() {
                t.advance(&moves[known - 1..]);
            }
        } else {
            *t = Tree::new(history);
        }
    }

    pub fn history(&self) -> History {
        self.tree.lock().history.clone()
    }

    /// Looks at the tree between searches.
    pub fn with_tree<R>(&self, f: impl FnOnce(&Tree) -> R) -> R {
        f(&self.tree.lock())
    }

    /// Access to the tree for callbacks that run while the engine is busy.
    pub fn tree_handle(&self) -> Arc<Mutex<Tree>> {
        self.tree.clone()
    }

    /// Starts searching the current position in the background.
    pub fn go(&mut self, limits: Limits, sink: Sink) {
        self.stop();
        let began = Instant::now() - std::mem::take(&mut self.waited);
        let mut tbhits = 0;
        let start_visits = {
            let mut t = self.tree.lock();
            let board = *t.history.last();
            let mut allowed = limits.searchmoves.clone();
            if let (true, Some(tb)) = (allowed.is_empty(), &self.tablebases) {
                if let Some(probe) = tb.probe_root(&board, &board.legal_moves()) {
                    allowed = probe.moves;
                    tbhits = 1;
                }
            }
            t.root_moves = allowed;
            (t.depth_sum, t.visits, t.max_depth) = (0, 0, 0);
            t.root_node().n as u64
        };
        let shared = Arc::new(Shared {
            tree: self.tree.clone(),
            cache: self.cache.clone(),
            backend: self.backend.clone(),
            tablebases: self.tablebases.clone(),
            params: self.params.clone(),
            stop: AtomicBool::new(false),
            told_to_stop: AtomicBool::new(false),
            answered: AtomicBool::new(false),
            pondering: AtomicBool::new(limits.ponder),
            clock: Mutex::new(began),
            start_visits,
            pace: Mutex::new(Pace { since: Instant::now(), visits: 0, rate: self.last_rate }),
            load: Mutex::new(Load::new(self.last_cost)),
            tbhits: AtomicU64::new(tbhits),
            error: Mutex::new(None),
            progress: Condvar::new(),
            progress_lock: Mutex::new(()),
            limits,
        });
        let s = shared.clone();
        let controller = std::thread::Builder::new().name("search".into()).spawn(move || s.control(&*sink)).unwrap();
        self.running = Some(Running { shared, controller });
    }

    /// Stops a running search and waits until it has reported its best move.
    pub fn stop(&mut self) {
        if let Some(r) = self.running.take() {
            let answered = r.shared.answered.load(Relaxed);
            let start = Instant::now();
            r.shared.told_to_stop.store(true, Relaxed);
            r.shared.stop.store(true, Relaxed);
            r.shared.wake();
            let _ = r.controller.join();
            if answered {
                self.waited += start.elapsed();
            }
            self.last_rate = r.shared.pace.lock().rate;
            self.last_cost = r.shared.load.lock().cost;
        }
    }
    /// Lets a limited search complete and stops an unlimited one.
    pub fn finish(&mut self) {
        let unlimited = |r: &Running| r.shared.limits.infinite || r.shared.pondering.load(Relaxed);
        if self.running.as_ref().is_some_and(unlimited) { self.stop() } else { self.wait() }
    }
    /// Waits for a running search to finish on its own.
    pub fn wait(&mut self) {
        if let Some(r) = self.running.take() {
            let _ = r.controller.join();
            self.last_rate = r.shared.pace.lock().rate;
            self.last_cost = r.shared.load.lock().cost;
        }
    }
    pub fn ponderhit(&mut self) {
        if let Some(r) = &self.running {
            *r.shared.clock.lock() = Instant::now();
            r.shared.pondering.store(false, Relaxed);
            r.shared.wake();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A leaf waiting for the network (used by self-play).
pub(crate) struct Pending {
    pub visit: Visit,
    pub planes: Planes,
    pub moves: Vec<(Move, u16)>,
    pub key: u64,
}

/// A unique position queued for evaluation in a search batch.
struct UniqueLeaf {
    moves: Vec<(Move, u16)>,
    key: u64,
}

/// A visit mapped to its unique position index in the current search batch.
struct QueuedVisit {
    visit: Visit,
    eval_idx: usize,
}

/// Extends leaves in parallel on the Performance-core pool when there are enough of them to pay
/// for the hand-over.
fn extend_all(ctx: &Context, history: &History, visits: &[Visit]) -> Vec<Outcome> {
    const PAR_MIN: usize = 48;
    if visits.len() < PAR_MIN {
        let mut h = history.clone();
        return visits.iter().map(|v| ctx.extend(&mut h, &v.moves)).collect();
    }
    fast_pool().install(|| {
        visits
            .par_iter()
            .with_min_len(16)
            .map_init(|| history.clone(), |h, v| ctx.extend(h, &v.moves))
            .collect()
    })
}

impl Shared {
    fn wake(&self) {
        // Taking the lock makes sure a controller about to wait sees the notification.
        drop(self.progress_lock.lock());
        self.progress.notify_all();
    }

    fn batch_size(&self) -> usize {
        match self.params.minibatch {
            0 => self.backend.preferred_batch(),
            n => n,
        }
        .min(self.backend.max_batch())
    }

    /// The largest batch that can still be evaluated before the time limit.
    fn room_before(&self, limit: Option<Duration>) -> usize {
        let Some(limit) = limit else { return usize::MAX };
        if self.limits.infinite || self.pondering.load(Relaxed) {
            return usize::MAX;
        }
        let left = limit.saturating_sub(self.clock.lock().elapsed());
        self.load.lock().room(left)
    }

    fn worker(&self, limit: Option<Duration>) {
        promote_current_thread();
        if let Err(e) = self.work(limit) {
            self.error.lock().get_or_insert(format!("{e:#}"));
            self.stop.store(true, Relaxed);
            self.wake();
        }
    }

    fn work(&self, limit: Option<Duration>) -> anyhow::Result<()> {
        let history = self.tree.lock().history.clone();
        let ctx = Context {
            params: &self.params,
            cache: &self.cache,
            tablebases: self.tablebases.as_deref(),
            input_format: self.backend.info().input_format,
        };
        /// Smaller batches at the end of the search are not worth the trouble.
        const MIN_LAST_BATCH: usize = 4;
        let batch = self.batch_size();
        let mut queued: Vec<QueuedVisit> = Vec::with_capacity(batch);
        let mut unique: Vec<UniqueLeaf> = Vec::with_capacity(batch);
        let mut planes: Vec<Planes> = Vec::with_capacity(batch);
        let mut batch_keys: HashMap<u64, usize> = HashMap::with_capacity(batch);
        let mut collisions: Vec<Collision> = Vec::with_capacity(batch);
        let mut visits: Vec<Visit> = Vec::with_capacity(batch);
        let mut visit_pool: Vec<Visit> = Vec::with_capacity(batch);
        // At least one round always runs, so that even an immediate `stop` gets a sensible move.
        let mut first = true;
        while first || !self.stop.load(Relaxed) {
            let in_time = self.room_before(limit);
            if !first && in_time < MIN_LAST_BATCH {
                // The controller ends the search when the time is up.
                return Ok(());
            }
            let batch = batch.min(in_time.max(MIN_LAST_BATCH));
            first = false;
            visit_pool.extend(queued.drain(..).map(|q| q.visit));
            unique.clear();
            planes.clear();
            batch_keys.clear();
            // Leaves answered by the cache or the rules free up room for more, so go round again.
            for _ in 0..4 {
                visit_pool.append(&mut visits);
                {
                    let mut t = self.tree.lock();
                    let root = t.root_node();
                    let (done, flying) = (root.n as u64, root.n_in_flight as u64);
                    // A batch that is large compared to the tree would mostly visit bad moves.
                    let mut room =
                        batch.min(16 + done as usize / self.params.batch_divisor).saturating_sub(planes.len());
                    if let Some(limit) = self.limits.nodes {
                        room = room.min(limit.saturating_sub(done + flying) as usize);
                    }
                    if room > 0 {
                        t.gather_into(&self.params, room, &mut visits, &mut collisions, &mut visit_pool);
                    }
                }
                if visits.is_empty() {
                    break;
                }
                let outcomes = extend_all(&ctx, &history, &visits);
                let mut t = self.tree.lock();
                for (visit, outcome) in visits.drain(..).zip(outcomes) {
                    match outcome {
                        Outcome::Terminal { wl, state } => {
                            self.tbhits.fetch_add((state == State::Tablebase) as u64, Relaxed);
                            t.apply_terminal(&visit, wl, state);
                            visit_pool.push(visit);
                        }
                        Outcome::Cached(e) => {
                            t.apply_eval(&visit, &e);
                            visit_pool.push(visit);
                        }
                        Outcome::NeedsEval { planes: p, moves, key } => {
                            let eval_idx = match batch_keys.get(&key) {
                                Some(&idx) => idx,
                                None => {
                                    let idx = planes.len();
                                    planes.push(p);
                                    unique.push(UniqueLeaf { moves, key });
                                    batch_keys.insert(key, idx);
                                    idx
                                }
                            };
                            queued.push(QueuedVisit { visit, eval_idx });
                        }
                    }
                }
                if planes.len() >= batch * 3 / 4 || self.stop.load(Relaxed) {
                    break;
                }
            }
            if queued.is_empty() {
                // Nothing to evaluate: release this worker's collisions immediately so we do not
                // hold phantom virtual loss while waiting for the other workers' batches.
                if !collisions.is_empty() {
                    self.tree.lock().release_paths(&mut collisions);
                }
                self.wake();
                std::thread::sleep(Duration::from_micros(50));
                continue;
            }
            let submitted = Instant::now();
            self.load.lock().submit(planes.len());
            let result = self.backend.evaluate(&planes);
            self.load.lock().finish(planes.len(), submitted, Instant::now());
            let evals = match result {
                Ok(e) => e,
                Err(e) => {
                    let mut t = self.tree.lock();
                    queued.iter().for_each(|q| t.abort(&q.visit));
                    t.release_paths(&mut collisions);
                    return Err(e);
                }
            };
            let finished: Vec<_> = if unique.len() >= 64 {
                fast_pool().install(|| {
                    unique.par_iter().enumerate().map(|(i, u)| ctx.finish(&evals, i, &u.moves, u.key)).collect()
                })
            } else {
                unique.iter().enumerate().map(|(i, u)| ctx.finish(&evals, i, &u.moves, u.key)).collect()
            };
            {
                let mut t = self.tree.lock();
                for q in &queued {
                    t.apply_eval(&q.visit, &finished[q.eval_idx]);
                }
                t.release_paths(&mut collisions);
            }
            self.wake();
        }
        Ok(())
    }

    fn budget(&self, stm: Color, ply: usize) -> Option<Budget> {
        let l = &self.limits;
        if let Some(t) = l.movetime {
            return Some(Budget::fixed(Duration::from_millis(
                t.saturating_sub(self.params.move_overhead_ms.min(t / 4)).max(1),
            )));
        }
        let time = l.time[stm as usize]?;
        Some(Budget::from_clock(time, l.inc[stm as usize], l.movestogo, ply, self.params.move_overhead_ms))
    }

    fn control(&self, sink: &(dyn Fn(Event) + Send + Sync)) {
        let start = Instant::now();
        let (board, ply) = {
            let t = self.tree.lock();
            (*t.history.last(), (t.history.last().fullmove as usize - 1) * 2)
        };
        if board.legal_moves().is_empty() {
            self.wait_until_allowed_to_answer();
            return sink(Event::BestMove { best: None, ponder: None });
        }
        let budget = self.budget(board.stm, ply);
        let limit = budget.map(|b| b.maximum);
        std::thread::scope(|s| {
            for _ in 0..self.params.threads.clamp(1, 32) {
                s.spawn(|| self.worker(limit));
            }
            let mut last_report = Instant::now();
            let mut last_best = Move::NONE;
            loop {
                {
                    let mut g = self.progress_lock.lock();
                    if !self.stop.load(Relaxed) {
                        self.progress.wait_for(&mut g, Duration::from_millis(5));
                    }
                }
                let t = self.tree.lock();
                if self.stop.load(Relaxed) || self.should_stop(&t, start, budget) {
                    break;
                }
                // Report when the best move changes, and regularly otherwise.
                let since = last_report.elapsed();
                if since > Duration::from_millis(50) && t.root_node().n > 1 {
                    let best = t.ranked(t.root, self.params.draw_score)[0].mv;
                    if best != last_best || since > Duration::from_secs(1) {
                        (last_best, last_report) = (best, Instant::now());
                        let info = self.report(&t, start);
                        drop(t);
                        sink(Event::Info(info));
                    }
                }
            }
            self.stop.store(true, Relaxed);
            if self.can_answer_early(budget) {
                self.answer(&board, start, sink);
            }
        });
        if self.answered.load(Relaxed) {
            self.tree.lock().release_collisions();
            return;
        }
        // All workers are done, so nothing is in flight any more.
        if let Some(e) = self.error.lock().take() {
            sink(Event::Message(format!("search stopped: {e}")));
        }
        self.wait_until_allowed_to_answer();
        self.tree.lock().release_collisions();
        self.answer(&board, start, sink);
    }

    /// Whether the best move can be reported without waiting for the batches still running, which
    /// can take a good part of a second with large networks.
    fn can_answer_early(&self, budget: Option<Budget>) -> bool {
        let told = self.told_to_stop.load(Relaxed);
        let may_answer = told || !self.limits.infinite && !self.pondering.load(Relaxed);
        // Other limits ask for a certain amount of work, so they get all of it.
        if !may_answer || !told && budget.is_none() || self.error.lock().is_some() {
            return false;
        }
        let late = !self.limits.infinite
            && !self.pondering.load(Relaxed)
            && budget.is_some_and(|b| self.clock.lock().elapsed() >= b.maximum);
        let t = self.tree.lock();
        let tried =
            || t.ranked(t.root, self.params.draw_score).first().and_then(|e| t.child(e)).is_some_and(|c| c.n > 0);
        // The network's first choice will do when there is no time for more.
        t.root_node().n > 0 && (late || tried())
    }

    fn answer(&self, board: &Board, start: Instant, sink: &(dyn Fn(Event) + Send + Sync)) {
        let (info, best, ponder) = {
            let t = self.tree.lock();
            let best = self.choose(&t);
            let ponder = best.and_then(|e| t.line(&e, 2).get(1).copied());
            (if t.root_node().n > 1 { self.report(&t, start) } else { vec![] }, best, ponder)
        };
        if !info.is_empty() {
            sink(Event::Info(info));
        }
        // Without any search result (e.g. a failed backend) any legal move beats none.
        let fallback = || self.tree.lock().root_moves.first().copied().unwrap_or(board.legal_moves()[0]);
        let best = best.map_or_else(fallback, |e| e.mv);
        self.answered.store(true, Relaxed);
        sink(Event::BestMove { best: Some(best), ponder });
    }

    /// UCI forbids answering before `stop` or `ponderhit` when infinite or pondering.
    fn wait_until_allowed_to_answer(&self) {
        let mut g = self.progress_lock.lock();
        while !self.told_to_stop.load(Relaxed) && (self.limits.infinite || self.pondering.load(Relaxed)) {
            self.progress.wait_for(&mut g, Duration::from_millis(50));
        }
    }

    fn choose(&self, t: &Tree) -> Option<Edge> {
        let ranked = t.ranked(t.root, self.params.draw_score);
        let temp = self.params.temperature;
        let moves_played = t.history.last().fullmove as usize;
        if temp > 0.0 && moves_played <= self.params.temperature_moves {
            return pick_with_temperature(t, &ranked, temp, &mut Rng::from_time());
        }
        ranked.first().copied()
    }

    fn should_stop(&self, t: &Tree, start: Instant, budget: Option<Budget>) -> bool {
        let root = t.root_node();
        // A filter may exclude the very moves that prove the root.
        let solved = root.proven().is_some() && t.root_moves.is_empty();
        if self.params.ram_limit_mb > 0 && t.memory() > self.params.ram_limit_mb << 20 || t.is_full() {
            return true;
        }
        if self.limits.infinite || self.pondering.load(Relaxed) || root.n == 0 {
            return false;
        }
        let l = &self.limits;
        if l.nodes.is_some_and(|n| root.n as u64 >= n) || l.depth.is_some_and(|d| average_depth(t) >= d as usize) {
            return true;
        }
        let elapsed = self.clock.lock().elapsed();
        // Comes first because the workers may leave before any root move was tried.
        if budget.is_some_and(|b| elapsed >= b.maximum) {
            return true;
        }
        let ranked = t.ranked(t.root, self.params.draw_score);
        let Some(best) = ranked.first().and_then(|e| t.child(e)) else { return false };
        if let Some(mate) = l.mate {
            if matches!(best.exact_mate(), Some((1, plies)) if plies / 2 < mate as i32) {
                return true;
            }
        }
        let Some(budget) = budget else {
            // A fixed amount of work was asked for; only a solved position ends it early.
            return (l.nodes.is_some() || l.depth.is_some()) && solved;
        };
        if solved || best.proven() == Some(1) {
            return true;
        }
        if !self.params.smart_pruning {
            return elapsed >= budget.optimum;
        }
        if ranked.len() == 1 {
            return true;
        }
        let second = ranked.get(1).and_then(|e| t.child(e));
        let second_n = second.map_or(0, |c| c.n);
        // The second choice scores better and is still catching up: worth some extra time.
        let unclear = second
            .is_some_and(|c| c.q(self.params.draw_score) > best.q(self.params.draw_score) + 0.01 && c.n * 4 > best.n);
        let horizon = if unclear { budget.maximum } else { budget.optimum };
        if elapsed >= horizon {
            return true;
        }
        let spent = start.elapsed().as_secs_f64();
        let average = t.visits as f64 / spent.max(1e-3);
        let rate = {
            let mut pace = self.pace.lock();
            let window = pace.since.elapsed().as_secs_f64();
            if window > 0.05 {
                let current = (t.visits - pace.visits) as f64 / window;
                *pace = Pace { since: Instant::now(), visits: t.visits, rate: current.max(average) };
            }
            pace.rate.max(average)
        };
        if t.visits < 100 || spent < 0.05 {
            return false;
        }
        let remaining = rate * (horizon - elapsed).as_secs_f64();
        (best.n - best.n.min(second_n)) as f64 > remaining * 1.1
    }

    fn report(&self, t: &Tree, start: Instant) -> Vec<MoveInfo> {
        let time = start.elapsed();
        let nodes = t.root_node().n as u64;
        let nps = (nodes.saturating_sub(self.start_visits)) as f64 / time.as_secs_f64().max(1e-3);
        let tbhits = self.tbhits.load(Relaxed);
        let ranked = t.ranked(t.root, self.params.draw_score);
        ranked
            .iter()
            .take(self.params.multipv.max(1))
            .enumerate()
            .filter_map(|(i, e)| {
                let c = t.child(e).filter(|c| c.n > 0)?;
                // Tablebase proofs carry no exact distance to mate.
                let mate = match c.exact_mate() {
                    Some((1, plies)) => Some(plies / 2 + 1),
                    Some((-1, plies)) => Some(-(plies + 1) / 2),
                    _ => None,
                };
                Some(MoveInfo {
                    multipv: i + 1,
                    depth: average_depth(t).max(1),
                    seldepth: t.max_depth,
                    time,
                    nodes,
                    nps: nps as u64,
                    hashfull: self.cache.full(),
                    tbhits,
                    wl: c.wl as f32,
                    d: c.d,
                    m: c.m + 1.0,
                    mate,
                    visits: c.n,
                    prior: e.p,
                    pv: t.line(e, 64),
                })
            })
            .collect()
    }
}

fn average_depth(t: &Tree) -> usize {
    (t.depth_sum / t.visits.max(1)) as usize
}

/// Picks a root move with probability proportional to `visits^(1 / temperature)`.
pub fn pick_with_temperature(t: &Tree, ranked: &[Edge], temperature: f32, rng: &mut Rng) -> Option<Edge> {
    let n = |e: &Edge| t.child(e).map_or(0.0, |c| c.n as f64);
    let top = ranked.iter().map(n).fold(0.0, f64::max);
    if top == 0.0 {
        return ranked.first().copied();
    }
    let weights: Vec<f64> = ranked.iter().map(|e| (n(e) / top).powf(1.0 / temperature as f64)).collect();
    let mut x = rng.f64() * weights.iter().sum::<f64>();
    for (e, w) in ranked.iter().zip(&weights) {
        x -= w;
        if x < 0.0 {
            return Some(*e);
        }
    }
    ranked.first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_predicts_batches_that_fit() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut load = Load { cost: 0.0, queued: 0.0, last_done: start };
        assert_eq!(load.room(Duration::ZERO), usize::MAX);
        // Two batches of 72 units at 2 ms each, submitted together and run one after the other.
        load.submit(64);
        load.submit(64);
        load.finish(64, at(0), at(144));
        assert!((load.cost - 0.002).abs() < 1e-9);
        // 72 units are still queued: 200 ms hold 100, which leaves 28 including the fixed part.
        assert!((19..=20).contains(&load.room(Duration::from_millis(200))));
        assert_eq!(load.room(Duration::from_millis(100)), 0);
        load.finish(64, at(0), at(288));
        assert!((load.cost - 0.002).abs() < 1e-9 && load.queued.abs() < 1e-9);
    }
}
