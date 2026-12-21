//! Self-play: many games at once, sharing large network batches.
use crate::chess::history::Outcome as GameOutcome;
use crate::chess::{Board, Color, History};
use crate::nn::{Backend, Planes, encode, policy::policy_index};
use crate::search::Params;
use crate::search::cache::Cache;
use crate::search::engine::{Pending, pick_with_temperature};
use crate::search::tree::{Context, Outcome, Tree};
use crate::syzygy::Tablebases;
use crate::trainingdata::{Record, write_game};
use crate::util::{Rng, fast_pool};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Options {
    pub games: u64,
    pub parallel: usize,
    /// Tree size at which a move is played.
    pub visits: u32,
    pub out: Option<PathBuf>,
    pub temperature: f32,
    /// Moves played with temperature before switching to the best move.
    pub temperature_moves: usize,
    /// Resign when the score drops below this; a tenth of the games is played out regardless.
    pub resign: Option<f32>,
    pub max_plies: usize,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            games: 100,
            parallel: 128,
            visits: 400,
            out: None,
            temperature: 1.0,
            temperature_moves: 15,
            resign: Some(-0.95),
            max_plies: 450,
            seed: 0,
        }
    }
}

#[derive(Default)]
pub struct Stats {
    pub started: AtomicU64,
    pub finished: AtomicU64,
    pub white_wins: AtomicU64,
    pub draws: AtomicU64,
    pub black_wins: AtomicU64,
    pub positions: AtomicU64,
    pub evals: AtomicU64,
}

struct Game {
    tree: Tree,
    records: Vec<Record>,
    rng: Rng,
    noisy: bool,
    may_resign: bool,
    id: u64,
    pending: Vec<Pending>,
}

/// Self-play exploration settings on top of the normal search parameters.
pub fn training_params(base: &Params) -> Params {
    Params { noise_epsilon: 0.25, fpu_root: Some(1.0), smart_pruning: false, ..base.clone() }
}

impl Game {
    fn new(id: u64, opts: &Options) -> Game {
        let mut rng = Rng::new(opts.seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let may_resign = rng.f64() >= 0.1;
        Game {
            tree: Tree::new(History::new(Board::startpos())),
            records: vec![],
            rng,
            noisy: false,
            may_resign,
            id,
            pending: vec![],
        }
    }

    /// Advances until network results are needed. Returns the result if the game ended.
    fn step(&mut self, ctx: &Context, tb: Option<&Tablebases>, opts: &Options, per_game: usize) -> Option<i8> {
        loop {
            let root = *self.tree.root_node();
            if root.n > 0 && !self.noisy {
                self.noisy = true;
                self.tree.add_root_noise(ctx.params.noise_epsilon, ctx.params.noise_alpha, &mut self.rng);
            }
            if root.n >= opts.visits {
                if let Some(result) = self.play_move(ctx, tb, opts) {
                    return Some(result);
                }
                continue;
            }
            let room = per_game.min((opts.visits - root.n) as usize);
            let mut visits = vec![];
            self.tree.gather(ctx.params, room, &mut visits);
            let mut h = self.tree.history.clone();
            for v in visits {
                match ctx.extend(&mut h, &v.moves) {
                    Outcome::Terminal { wl, state } => self.tree.apply_terminal(&v, wl, state),
                    Outcome::Cached(e) => self.tree.apply_eval(&v, &e),
                    Outcome::NeedsEval { planes, moves, key } => {
                        self.pending.push(Pending { visit: v, planes, moves, key })
                    }
                }
            }
            if !self.pending.is_empty() {
                return None;
            }
            self.tree.release_collisions();
        }
    }

    fn play_move(&mut self, ctx: &Context, tb: Option<&Tablebases>, opts: &Options) -> Option<i8> {
        let t = &self.tree;
        let board = *t.history.last();
        let ranked = t.ranked(t.root, 0.0);
        let best = ranked[0];
        let temp = if (board.fullmove as usize) <= opts.temperature_moves { opts.temperature } else { 0.0 };
        let played = match temp {
            0.0 => best,
            x => pick_with_temperature(t, &ranked, x, &mut self.rng).unwrap_or(best),
        };
        let stm = if board.stm == Color::White { 1 } else { -1 };
        let eval = |e| t.child(e).map_or((0.0, 0.0, 0.0), |c| (c.wl as f32, c.d, c.m + 1.0));
        let root = t.root_node();

        let planes = encode(1, t.history.entries(), ctx.params.fill_history);
        let mut r = Record::new(&planes, &board);
        let total: u32 = ranked.iter().filter_map(|e| t.child(e)).map(|c| c.n).sum();
        let mut probabilities = [-1.0; 1858];
        for e in &ranked {
            let share = t.child(e).map_or(0, |c| c.n) as f32 / total.max(1) as f32;
            probabilities[policy_index(&board, e.mv, 0)] = share;
        }
        r.probabilities = probabilities;
        (r.root_q, r.root_d, r.root_m) = (-root.wl as f32, root.d, root.m);
        (r.best_q, r.best_d, r.best_m) = eval(&best);
        (r.played_q, r.played_d, r.played_m) = eval(&played);
        r.best_idx = policy_index(&board, best.mv, 0) as u16;
        r.played_idx = policy_index(&board, played.mv, 0) as u16;
        r.visits = root.n;
        self.records.push(r);

        if let (true, Some(limit)) = (self.may_resign, opts.resign) {
            if eval(&best).0 < limit && board.fullmove > 20 {
                return Some(-stm);
            }
        }
        self.tree.advance(&[played.mv]);
        self.noisy = false;
        let h = &self.tree.history;
        match h.outcome() {
            Some(GameOutcome::Checkmate) => return Some(stm),
            Some(GameOutcome::Draw) => return Some(0),
            None => {}
        }
        if let Some(wdl) = tb.and_then(|t| t.probe_wdl(h.last())) {
            return Some(wdl * -stm);
        }
        (h.ply() >= opts.max_plies).then_some(0)
    }
}

/// Plays games until `opts.games` have finished. `report` is called after each one.
pub fn run(
    backend: &dyn Backend,
    params: &Params,
    tb: Option<&Tablebases>,
    opts: &Options,
    report: &(dyn Fn(&Stats, Instant) + Sync),
) -> Result<()> {
    ensure!(
        opts.out.is_none() || backend.info().input_format == 1,
        "training data needs a network with input format 1"
    );
    if let Some(dir) = &opts.out {
        std::fs::create_dir_all(dir)?;
    }
    let stats = Stats::default();
    let cache = Cache::new(500_000);
    let start = Instant::now();
    let per_game = (backend.max_batch() * 2 / opts.parallel.max(1)).clamp(1, 16);
    // Two groups take turns on the GPU while the other one prepares its next batch.
    std::thread::scope(|s| -> Result<()> {
        let group = || -> Result<()> {
            let ctx = Context { params, cache: &cache, tablebases: tb, input_format: backend.info().input_format };
            let new_game = || {
                let id = stats.started.fetch_add(1, Relaxed);
                (id < opts.games).then(|| Game::new(id, opts))
            };
            let mut games: Vec<Game> = (0..opts.parallel.div_ceil(2)).map_while(|_| new_game()).collect();
            while !games.is_empty() {
                let results: Vec<Option<i8>> =
                    fast_pool().install(|| games.par_iter_mut().map(|g| g.step(&ctx, tb, opts, per_game)).collect());
                let mut next = Vec::with_capacity(games.len());
                for (mut g, result) in std::mem::take(&mut games).into_iter().zip(results) {
                    let Some(result) = result else {
                        next.push(g);
                        continue;
                    };
                    if let Some(dir) = &opts.out {
                        let name = format!("game_{:x}_{:07}.gz", opts.seed, g.id);
                        write_game(&dir.join(name), &mut g.records, result, 0.0)?;
                    }
                    stats.positions.fetch_add(g.records.len() as u64, Relaxed);
                    match result {
                        1 => &stats.white_wins,
                        0 => &stats.draws,
                        _ => &stats.black_wins,
                    }
                    .fetch_add(1, Relaxed);
                    stats.finished.fetch_add(1, Relaxed);
                    report(&stats, start);
                    next.extend(new_game());
                }
                games = next;
                let planes: Vec<Planes> = games.iter().flat_map(|g| g.pending.iter().map(|p| p.planes)).collect();
                let mut evals = Vec::new();
                for chunk in planes.chunks(backend.max_batch()) {
                    evals.push(backend.evaluate(chunk)?);
                }
                stats.evals.fetch_add(planes.len() as u64, Relaxed);
                let mut first = 0;
                let offsets: Vec<usize> = games
                    .iter()
                    .map(|g| {
                        first += g.pending.len();
                        first - g.pending.len()
                    })
                    .collect();
                fast_pool().install(|| {
                    games.par_iter_mut().zip(offsets).for_each(|(g, offset)| {
                        for (j, Pending { visit, moves, key, .. }) in
                            std::mem::take(&mut g.pending).into_iter().enumerate()
                        {
                            let i = offset + j;
                            let e = ctx.finish(&evals[i / backend.max_batch()], i % backend.max_batch(), &moves, key);
                            g.tree.apply_eval(&visit, &e);
                        }
                        g.tree.release_collisions();
                    });
                });
            }
            Ok(())
        };
        let other = s.spawn(group);
        let mine = group();
        other.join().unwrap().and(mine)
    })
}
