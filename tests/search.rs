//! Search behaviour with an untrained network: everything here must hold for any weights.
use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use valkyrie::chess::{Board, Move};
use valkyrie::nn::backend::{Evals, NetInfo, OUT_STRIDE};
use valkyrie::nn::{Backend, BackendKind, BackendOptions, Planes, create_backend, random::random_net};
use valkyrie::search::tree::{State, Tree};
use valkyrie::search::{Engine, Event, Limits, MoveInfo, Params, engine::Sink};
use valkyrie::syzygy::Tablebases;

fn backend() -> Arc<dyn Backend> {
    static B: OnceLock<Arc<dyn Backend>> = OnceLock::new();
    B.get_or_init(|| {
        let opts = BackendOptions { kind: BackendKind::Cpu, ..Default::default() };
        create_backend(&random_net("se", 1, 16, 3).unwrap(), &opts).unwrap()
    })
    .clone()
}

fn engine() -> Engine {
    Engine::new(backend(), Params { minibatch: 32, ..Default::default() }, 10_000)
}

#[derive(Default)]
struct Seen {
    info: Vec<MoveInfo>,
    best: Option<Option<Move>>,
    messages: Vec<String>,
}

fn sink() -> (Sink, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let s = seen.clone();
    let f = move |e| match e {
        Event::Info(i) => s.lock().info = i,
        Event::Message(m) => s.lock().messages.push(m),
        Event::BestMove { best, .. } => {
            assert!(s.lock().best.replace(best).is_none(), "two best moves for one search");
        }
    };
    (Arc::new(f), seen)
}

fn search(e: &mut Engine, fen: &str, moves: &[&str], limits: Limits) -> (String, Vec<MoveInfo>) {
    let start = Board::from_fen(fen).unwrap();
    let mut b = start;
    let mut list = vec![];
    for m in moves {
        let m = b.parse_uci(m).unwrap();
        b.play(m);
        list.push(m);
    }
    e.set_position(start, &list);
    let (s, seen) = sink();
    e.go(limits, s);
    e.wait();
    let seen = std::mem::take(&mut *seen.lock());
    assert!(seen.messages.is_empty(), "{:?}", seen.messages);
    (seen.best.unwrap().unwrap().to_uci(&b, false), seen.info)
}

fn nodes(n: u64) -> Limits {
    Limits { nodes: Some(n), ..Default::default() }
}

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Checks that every node's statistics equal what its children add up to.
fn check_tree(t: &Tree) {
    let mut stack = vec![t.root];
    while let Some(i) = stack.pop() {
        let n = *t.node(i);
        assert_eq!(n.n_in_flight, 0);
        assert!(n.lower <= n.upper && n.wl.abs() <= 1.0 + 1e-9 && n.d >= -1e-4 && n.d <= 1.0001);
        let children: Vec<_> = t.edges(i).iter().filter(|e| t.child(e).is_some()).collect();
        let visits: u32 = children.iter().map(|e| t.child(e).unwrap().n).sum();
        if n.state == State::Expanded {
            assert!(visits < n.n || n.n == 0, "{visits} child visits in {}", n.n);
        }
        if n.state == State::Expanded && visits + 1 == n.n && n.n > 1 {
            // What is left is the node's own evaluation, which has to be a sane value.
            let sum: f64 = children.iter().map(|e| t.child(e).unwrap()).map(|c| -c.wl * c.n as f64).sum();
            let own = n.wl * n.n as f64 - sum;
            assert!(own.abs() <= 1.0 + 1e-6 * n.n as f64, "own value {own} with {} visits", n.n);
        }
        stack.extend(children.iter().map(|e| e.child));
    }
}

#[test]
fn finds_and_proves_mates() {
    for (fen, best, mate) in [
        ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8", 1),
        ("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", "a1a6", 2),
        ("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", "f6a6", 3),
    ] {
        let mut e = engine();
        let (m, info) = search(&mut e, fen, &[], nodes(200_000));
        assert_eq!((m.as_str(), info[0].mate), (best, Some(mate)), "{fen}");
        e.with_tree(check_tree);
    }
}

#[test]
fn sees_being_mated() {
    let mut e = engine();
    // After any king move White mates on the back rank.
    let (_, info) = search(&mut e, "k7/8/1K6/8/8/8/8/7R b - - 0 1", &[], nodes(10_000));
    assert_eq!(info[0].mate, Some(-1));
}

#[test]
fn tablebase_proofs_never_impersonate_mates() {
    let mut t = Tree::new(valkyrie::chess::History::new(Board::from_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1").unwrap()));
    let p = Params::default();
    let mut visits = vec![];
    t.gather(&p, 1, &mut visits);
    let moves: Vec<_> = t.history.last().legal_moves().iter().map(|&m| (m, 0u16)).collect();
    let eval = valkyrie::search::cache::Eval {
        q: 0.0,
        d: 0.0,
        m: 10.0,
        policy: moves.iter().map(|&(m, _)| (m, 1.0 / moves.len() as f32)).collect(),
    };
    t.apply_eval(&visits[0], &eval);
    visits.clear();
    t.gather(&p, 1, &mut visits);
    t.apply_terminal(&visits[0], 1, State::Tablebase);
    let top = t.ranked(t.root, 0.0)[0];
    let child = t.child(&top).unwrap();
    assert_eq!(child.proven(), Some(1));
    assert_eq!(child.exact_mate(), None);
}

#[test]
fn tree_is_consistent_and_reused() {
    let mut e = engine();
    let (best, info) = search(&mut e, START, &[], nodes(5000));
    assert_eq!(info[0].nodes, 5000);
    e.with_tree(check_tree);
    let (kept, reply) = e.with_tree(|t| {
        let first = t.ranked(t.root, 0.0)[0];
        let reply = t.ranked(first.child, 0.0)[0];
        (t.child(&reply).unwrap().n, reply.mv.to_uci(&Board::startpos(), false))
    });
    let start = Board::startpos();
    let mut b = start;
    let mut list = vec![];
    for m in [&best, &reply] {
        list.push(b.parse_uci(m).unwrap());
        b.play(*list.last().unwrap());
    }
    e.set_position(start, &list);
    let root = e.with_tree(|t| {
        check_tree(t);
        t.root_node().n
    });
    // Two-fold draws may be forgotten, everything else has to survive.
    assert!(root > 0 && root <= kept && root * 10 >= kept * 8, "{root} of {kept}");
    // A position from another game must not reuse anything.
    e.set_position(Board::from_fen("8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1").unwrap(), &[]);
    assert_eq!(e.with_tree(|t| t.root_node().n), 0);
}

#[test]
fn reuse_forgets_two_fold_draws() {
    let mut e = engine();
    // Few pieces and many possible repetitions.
    let fen = "8/8/4k3/8/8/3K4/8/R6r w - - 0 1";
    let (best, _) = search(&mut e, fen, &[], nodes(20_000));
    e.with_tree(check_tree);
    let start = Board::from_fen(fen).unwrap();
    e.set_position(start, &[start.parse_uci(&best).unwrap()]);
    e.with_tree(check_tree);
}

#[test]
fn limits_are_respected() {
    let mut e = engine();
    let t = Instant::now();
    search(&mut e, START, &[], Limits { movetime: Some(300), ..Default::default() });
    assert!(t.elapsed() < Duration::from_millis(450), "{:?}", t.elapsed());
    e.new_game();
    let t = Instant::now();
    search(&mut e, START, &[], Limits { time: [Some(200), Some(200)], ..Default::default() });
    assert!(t.elapsed() < Duration::from_millis(200), "{:?}", t.elapsed());
    e.new_game();
    let only = vec![Board::startpos().parse_uci("a2a3").unwrap(), Board::startpos().parse_uci("h2h4").unwrap()];
    let (m, _) = search(&mut e, START, &[], Limits { searchmoves: only, ..nodes(500) });
    assert!(m == "a2a3" || m == "h2h4");
    e.new_game();
    let (_, info) = search(&mut e, START, &[], nodes(1));
    assert!(info.is_empty() && e.with_tree(|t| t.root_node().n) == 1);
}

#[test]
fn infinite_and_ponder_wait_for_the_gui() {
    let mut e = engine();
    // Mate in one is solved at once, but the answer has to wait.
    e.set_position(Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap(), &[]);
    let (s, seen) = sink();
    e.go(Limits { infinite: true, ..Default::default() }, s);
    std::thread::sleep(Duration::from_millis(200));
    assert!(seen.lock().best.is_none());
    e.stop();
    assert!(seen.lock().best.is_some());

    e.set_position(Board::startpos(), &[]);
    let (s, seen) = sink();
    e.go(Limits { ponder: true, time: [Some(1000), Some(1000)], ..Default::default() }, s);
    std::thread::sleep(Duration::from_millis(1300));
    assert!(seen.lock().best.is_none());
    e.ponderhit();
    e.wait();
    assert!(seen.lock().best.is_some());
}

#[test]
fn an_immediate_stop_still_gives_an_evaluated_move() {
    let mut e = engine();
    e.set_position(Board::startpos(), &[]);
    let only = vec![Board::startpos().parse_uci("h2h4").unwrap()];
    for _ in 0..20 {
        e.new_game();
        let (s, seen) = sink();
        e.go(Limits { infinite: true, searchmoves: only.clone(), ..Default::default() }, s);
        e.stop();
        assert_eq!(seen.lock().best, Some(Some(only[0])));
        assert!(e.with_tree(|t| t.root_node().n) > 0);
    }
}

#[test]
fn finished_games_have_no_move() {
    let mut e = engine();
    e.set_position(Board::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap(), &[]);
    let (s, seen) = sink();
    e.go(nodes(10), s);
    e.wait();
    assert_eq!(seen.lock().best, Some(None));
}

#[test]
fn third_repetition_is_a_proven_draw() {
    let mut e = engine();
    // Kg8 would repeat the position for the third time.
    let fen = "7k/8/8/8/8/8/1Q6/K7 b - - 0 1";
    let moves = ["h8g8", "b2b8", "g8h7", "b8b2", "h7g8", "b2b8", "g8h7", "b8b2"];
    search(&mut e, fen, &moves, nodes(3000));
    e.with_tree(|t| {
        check_tree(t);
        let value = |name: &str| {
            let edge = t.edges(t.root).iter().find(|e| e.mv.to_uci(t.history.last(), false) == name).unwrap();
            t.child(edge).and_then(|c| c.proven())
        };
        assert_eq!((value("h7g8"), value("h7h6")), (Some(0), None));
    });
}

/// Needs Syzygy files: set SYZYGY_PATH to run.
#[test]
fn tablebases_decide_endgames() {
    let Ok(path) = std::env::var("SYZYGY_PATH") else { return };
    let mut e = engine();
    e.set_tablebases(Some(Arc::new(Tablebases::open(&path).unwrap())));
    // Only the king moves that keep the opposition win.
    let (m, info) = search(&mut e, "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", &[], nodes(500));
    assert!(m == "e6d6" || m == "e6f6", "{m}");
    assert!(info[0].wl > 0.99, "{}", info[0].wl);
    // Queen against rook is won, and the engine must make progress until mate.
    let mut b = Board::from_fen("8/8/8/4k3/4r3/8/8/KQ6 w - - 0 1").unwrap();
    for _ in 0..150 {
        if b.legal_moves().is_empty() {
            break;
        }
        let (m, _) = search(&mut e, &b.fen(), &[], nodes(200));
        let m = b.parse_uci(&m).unwrap();
        b.play(m);
    }
    assert!(b.legal_moves().is_empty() && b.in_check(), "{}", b.fen());
}

#[test]
fn a_gpu_search_works_end_to_end() {
    let Ok(b) = create_backend(&random_net("se", 2, 32, 1).unwrap(), &BackendOptions::default()) else {
        eprintln!("no GPU, skipped");
        return;
    };
    let mut e = Engine::new(b, Params::default(), 100_000);
    let (_, info) = search(&mut e, START, &[], nodes(20_000));
    assert_eq!(info[0].nodes, 20_000);
    e.with_tree(check_tree);
}

/// Takes as long per batch as a large network, one batch at a time, and stalls after some batches.
struct Slow {
    info: NetInfo,
    stall_after: usize,
    batches: Mutex<usize>,
}

impl Backend for Slow {
    fn info(&self) -> &NetInfo {
        &self.info
    }
    fn device(&self) -> String {
        "slow".into()
    }
    fn max_batch(&self) -> usize {
        256
    }
    fn preferred_batch(&self) -> usize {
        64
    }
    fn evaluate(&self, batch: &[Planes]) -> anyhow::Result<Evals> {
        let mut batches = self.batches.lock();
        *batches += 1;
        let stall = if *batches > self.stall_after { 250 } else { 0 };
        std::thread::sleep(Duration::from_millis(20 + stall + 3 * batch.len() as u64));
        Ok(Evals::new(vec![0.0; batch.len() * OUT_STRIDE], true))
    }
}

fn slow_engine(stall_after: usize) -> Engine {
    let name = String::new;
    let info = NetInfo { name: name(), description: name(), input_format: 1, has_moves_left: false, has_wdl: true };
    let params = Params { smart_pruning: false, ..Params::default() };
    Engine::new(Arc::new(Slow { info, stall_after, batches: Mutex::new(0) }), params, 10_000)
}

#[test]
fn slow_networks_keep_to_the_move_time() {
    let mut e = slow_engine(usize::MAX);
    // The shortest ones end before any root move has been tried.
    for ms in [1500, 1000, 300, 100, 40, 1] {
        e.new_game();
        let t = Instant::now();
        let (best, _) = search(
            &mut e,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &[],
            Limits { movetime: Some(ms), ..Limits::default() },
        );
        let spent = t.elapsed().as_millis() as u64;
        assert!(!best.is_empty());
        // One evaluation is the least a search can do.
        assert!(spent <= ms.max(60), "{spent} ms instead of {ms}");
        assert!(spent >= ms / 2, "{spent} ms instead of {ms}");
    }
}

#[test]
fn stalled_batches_do_not_delay_the_move() {
    let mut e = slow_engine(6);
    // The second search starts while batches of the first are still running.
    for ms in [700, 1200] {
        let t = Instant::now();
        e.set_position(Board::startpos(), &[]);
        let spent = Arc::new(Mutex::new(None));
        let s = spent.clone();
        let sink: Sink = Arc::new(move |event| {
            if let Event::BestMove { best, .. } = event {
                assert!(best.is_some());
                *s.lock() = Some(t.elapsed().as_millis() as u64);
            }
        });
        e.go(Limits { movetime: Some(ms), ..Limits::default() }, sink);
        while spent.lock().is_none() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let spent = spent.lock().unwrap();
        assert!(spent <= ms && spent >= ms / 2, "{spent} ms instead of {ms}");
    }
    e.wait();
    e.with_tree(check_tree);
}
