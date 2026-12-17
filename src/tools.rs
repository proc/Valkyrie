//! Command-line utilities around the engine.
use crate::chess::{Board, History};
use crate::nn::{Backend, BackendOptions, FillHistory, NetFile, Planes, create_backend, encode};
use crate::search::{Engine, Event, Limits};
use crate::util::Rng;
use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

fn sample_positions(format: i32, n: usize) -> Vec<Planes> {
    let mut rng = Rng::new(1);
    let mut h = History::new(Board::startpos());
    (0..n)
        .map(|_| {
            let moves = h.last().legal_moves();
            if h.outcome().is_some() || h.ply() > 80 {
                h = History::new(Board::startpos());
            } else {
                h.play(moves[rng.below(moves.len())]);
            }
            encode(format, h.entries(), FillHistory::FenOnly)
        })
        .collect()
}

/// Evaluations per second with `threads` requests in flight.
pub fn throughput(b: &dyn Backend, batch: usize, threads: usize, time: Duration) -> Result<f64> {
    let inputs = sample_positions(b.info().input_format, batch);
    b.evaluate(&inputs)?;
    let (count, stop) = (AtomicU64::new(0), AtomicBool::new(false));
    let start = Instant::now();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    while !stop.load(Ordering::Relaxed) {
                        b.evaluate(&inputs)?;
                        count.fetch_add(batch as u64, Ordering::Relaxed);
                    }
                    Ok(())
                })
            })
            .collect();
        std::thread::sleep(time);
        stop.store(true, Ordering::Relaxed);
        workers.into_iter().try_for_each(|w| w.join().unwrap())
    })?;
    Ok(count.load(Ordering::Relaxed) as f64 / start.elapsed().as_secs_f64())
}

/// Prints where the GPU spends its time for one batch size.
pub fn backend_profile(net: &NetFile, opts: &BackendOptions, batch: usize) -> Result<()> {
    let b = create_backend(net, &BackendOptions { max_batch: opts.max_batch.max(batch), ..opts.clone() })?;
    b.profile(batch)?;
    let mut rows = b.profile(batch)?;
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = rows.iter().map(|r| r.1).sum();
    for (name, ms) in &rows {
        println!("{ms:>9.2} ms {:>5.1}%  {name}", 100.0 * ms / total);
    }
    println!("{total:>9.2} ms for {batch} positions, {:.0} positions/s", batch as f64 * 1e3 / total);
    Ok(())
}

/// Prints raw network speed over a range of batch sizes.
pub fn backend_bench(net: &NetFile, opts: &BackendOptions, only: Option<usize>, seconds: f64) -> Result<()> {
    let largest = only.unwrap_or(512);
    let opts = BackendOptions { max_batch: opts.max_batch.max(largest), ..opts.clone() };
    let b = create_backend(net, &opts)?;
    println!("network  {}\n         {}\ndevice   {}", b.info().name, b.info().description, b.device());
    println!("{:>6} {:>12} {:>10}", "batch", "positions/s", "ms/batch");
    let sizes = only.map_or(vec![1, 8, 16, 32, 64, 128, 192, 256, 384, 512], |b| vec![b]);
    for batch in sizes {
        let nps = throughput(&*b, batch, 2, Duration::from_secs_f64(seconds))?;
        println!("{batch:>6} {nps:>12.0} {:>10.2}", batch as f64 * 1e3 / nps);
    }
    Ok(())
}

const BENCH_POSITIONS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2nppp/4n3/3ppP2/1b1P4/3BP3/PP2N1PP/R1BQNRK1 b - - 0 14",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "2rq1rk1/1p3ppp/p2p1n2/2bPp3/4P1b1/2N2N2/PP2BPPP/R2Q1RK1 w - - 0 12",
    "3r1rk1/p5pp/bpp1pp2/8/q1PP1P2/b3P3/P2NQRPP/1R2B1K1 b - - 6 22",
    "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1",
];

/// Searches a fixed set of positions and reports nodes per second.
pub fn search_bench(engine: &mut Engine, movetime: u64, nodes: Option<u64>) -> Result<()> {
    println!("network  {}\ndevice   {}", engine.backend().info().name, engine.backend().device());
    let (mut total_nodes, mut total_time) = (0, 0.0);
    for fen in BENCH_POSITIONS {
        engine.new_game();
        engine.set_position(Board::from_fen(fen)?, &[]);
        let limits = Limits { movetime: nodes.is_none().then_some(movetime), nodes, ..Default::default() };
        let smart = std::mem::replace(&mut engine.params.smart_pruning, false);
        let start = Instant::now();
        let best = Arc::new(parking_lot::Mutex::new(None));
        let out = best.clone();
        engine.go(
            limits,
            Arc::new(move |e| {
                if let Event::Info(i) = e {
                    *out.lock() = i.into_iter().next();
                }
            }),
        );
        engine.wait();
        engine.params.smart_pruning = smart;
        let t = start.elapsed().as_secs_f64();
        let n = engine.with_tree(|t| t.root_node().n) as u64;
        (total_nodes, total_time) = (total_nodes + n, total_time + t);
        if let Some(i) = best.lock().take() {
            let name = Board::from_fen(fen)?.san(i.pv[0]);
            println!(
                "{n:>9} nodes {:>8.0} nps  depth {:>2}/{:<3} {name:<7} {:+.3}",
                n as f64 / t,
                i.depth,
                i.seldepth,
                i.wl
            );
        }
    }
    println!("total    {total_nodes} nodes, {:.0} nps", total_nodes as f64 / total_time);
    Ok(())
}
