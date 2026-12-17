//! Generates training data labelled by another UCI engine, to bootstrap a network without
//! weeks of self-play.
use crate::chess::history::Outcome;
use crate::chess::{Board, Color, History, Move};
use crate::matchplay::{Player, Process};
use crate::nn::{FillHistory, encode, policy::policy_index};
use crate::trainingdata::{Record, write_game};
use crate::util::Rng;
use anyhow::{Context, Result, anyhow, ensure};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Options {
    pub engine: Vec<String>,
    pub games: u64,
    /// Engine processes running at once.
    pub threads: usize,
    pub nodes: u64,
    /// Moves that get a share of the policy target.
    pub multipv: usize,
    /// Expected-score loss that divides a move's policy target by e.
    pub policy_scale: f32,
    /// Chance of playing a random move, so that the network also sees blunders punished.
    pub random: f64,
    pub openings: Option<PathBuf>,
    pub out: PathBuf,
    pub seed: u64,
}

struct Line {
    mv: Move,
    /// Win minus loss probability and draw probability for the side to move.
    q: f32,
    d: f32,
}

fn parse_info(line: &str, b: &Board) -> Option<(usize, Line)> {
    if line.contains("bound ") {
        return None;
    }
    let words: Vec<&str> = line.split_whitespace().collect();
    let after = |key: &str, i: usize| words.iter().position(|w| *w == key).and_then(|p| words.get(p + i)).copied();
    let wdl = [after("wdl", 1)?, after("wdl", 2)?, after("wdl", 3)?].map(|x| x.parse::<f32>().unwrap_or(0.0) / 1000.0);
    let mv = b.parse_uci(after("pv", 1)?).ok()?;
    let index = after("multipv", 1).and_then(|x| x.parse().ok()).unwrap_or(1);
    Some((index, Line { mv, q: wdl[0] - wdl[2], d: wdl[1] }))
}

fn analyse(e: &mut Process, h: &History, start: &str, moves: &str, o: &Options) -> Result<Vec<Line>> {
    e.send(&format!("position fen {start}{}{moves}", if moves.is_empty() { "" } else { " moves" }))?;
    e.send(&format!("go nodes {}", o.nodes))?;
    let mut lines: Vec<Option<Line>> = (0..o.multipv).map(|_| None).collect();
    loop {
        let text = e.lines.recv_timeout(Duration::from_secs(60)).context("the teacher stopped answering")?;
        if text.starts_with("bestmove") {
            break;
        }
        if let Some((i, l)) = parse_info(&text, h.last()) {
            if i >= 1 && i <= lines.len() {
                lines[i - 1] = Some(l);
            }
        }
    }
    let mut lines: Vec<Line> = lines.into_iter().flatten().collect();
    ensure!(!lines.is_empty(), "the teacher gave no scores with WDL (needs UCI_ShowWDL)");
    // An interrupted iteration can leave the same move in two lines.
    let mut seen = vec![];
    lines.retain(|l| {
        !seen.contains(&l.mv) && {
            seen.push(l.mv);
            true
        }
    });
    Ok(lines)
}

fn play_game(e: &mut Process, start: Board, o: &Options, rng: &mut Rng) -> Result<(Vec<Record>, i8)> {
    e.send("ucinewgame")?;
    let mut h = History::new(start);
    // A few random moves make every game different.
    for _ in 0..rng.below(if o.openings.is_some() { 3 } else { 9 }) {
        let legal = h.last().legal_moves();
        if h.outcome().is_some() {
            break;
        }
        h.play(legal[rng.below(legal.len())]);
    }
    let start = h.last().fen();
    h = History::new(*h.last());
    let mut moves = String::new();
    let mut records = vec![];
    let play_out = rng.f64() < 0.2;
    // Clean games and messy ones alike.
    let random = o.random * 2.0 * rng.f64();
    let mut decided = 0;
    loop {
        let b = *h.last();
        let stm = if b.stm == Color::White { 1 } else { -1 };
        match h.outcome() {
            Some(Outcome::Checkmate) => return Ok((records, -stm)),
            Some(Outcome::Draw) => return Ok((records, 0)),
            None if h.ply() >= 400 => return Ok((records, 0)),
            None => {}
        }
        let lines = analyse(e, &h, &start, &moves, o)?;
        let best = &lines[0];
        let score = |l: &Line| l.q / 2.0;
        let mut target: Vec<f32> =
            lines.iter().map(|l| ((score(l) - score(best)).min(0.0) / o.policy_scale).exp()).collect();
        let sum: f32 = target.iter().sum();
        target.iter_mut().for_each(|t| *t /= sum);

        // Follow the teacher, more loosely in the opening, with occasional random moves.
        let mut choice = 0;
        if h.ply() < 24 {
            let mut x = rng.f64() as f32;
            choice = target
                .iter()
                .position(|t| {
                    x -= t;
                    x < 0.0
                })
                .unwrap_or(0);
        }
        let legal = b.legal_moves();
        let played = if rng.f64() < random { legal[rng.below(legal.len())] } else { lines[choice].mv };
        let played_line = lines.iter().find(|l| l.mv == played);

        let planes = encode(1, h.entries(), FillHistory::FenOnly);
        let mut r = Record::new(&planes, &b);
        let mut p = [-1.0f32; 1858];
        legal.iter().for_each(|&m| p[policy_index(&b, m, 0)] = 0.0);
        for (l, t) in lines.iter().zip(&target) {
            p[policy_index(&b, l.mv, 0)] = *t;
        }
        r.probabilities = p;
        (r.root_q, r.root_d, r.best_q, r.best_d) = (best.q, best.d, best.q, best.d);
        (r.played_q, r.played_d) = played_line.map_or((f32::NAN, f32::NAN), |l| (l.q, l.d));
        r.best_idx = policy_index(&b, best.mv, 0) as u16;
        r.played_idx = policy_index(&b, played, 0) as u16;
        r.visits = o.nodes as u32;
        records.push(r);

        decided = if best.q.abs() > 0.99 { decided + 1 } else { 0 };
        if decided >= 8 && !play_out {
            return Ok((records, if best.q > 0.0 { stm } else { -stm }));
        }
        moves += " ";
        moves += &played.to_uci(&b, false);
        h.play(played);
    }
}

pub fn run(o: &Options) -> Result<()> {
    std::fs::create_dir_all(&o.out)?;
    let openings: Vec<String> = match &o.openings {
        None => vec![],
        Some(p) => std::fs::read_to_string(p)?.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect(),
    };
    let teacher = Player {
        name: "teacher".into(),
        command: o.engine.clone(),
        options: [("UCI_ShowWDL", "true"), ("MultiPV", &o.multipv.to_string()), ("Hash", "8"), ("Threads", "1")]
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .to_vec(),
        ..Default::default()
    };
    let (next, done, positions) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let start = Instant::now();
    std::thread::scope(|s| {
        let worker = || -> Result<()> {
            let mut e = Process::start(&teacher)?;
            loop {
                let id = next.fetch_add(1, Relaxed);
                if id >= o.games {
                    return Ok(());
                }
                let mut rng = Rng::new(o.seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let opening = match openings.len() {
                    0 => Board::startpos(),
                    // EPD lines lack the move counters.
                    n => Board::from_fen(
                        &openings[rng.below(n)].split_whitespace().take(4).collect::<Vec<_>>().join(" "),
                    )?,
                };
                let (mut records, result) = play_game(&mut e, opening, o, &mut rng)?;
                if !records.is_empty() {
                    write_game(&o.out.join(format!("teach_{:x}_{id:07}.gz", o.seed)), &mut records, result, 0.0)?;
                }
                let total = positions.fetch_add(records.len() as u64, Relaxed) + records.len() as u64;
                let n = done.fetch_add(1, Relaxed) + 1;
                if n % (o.games / 50).max(1) == 0 || n == o.games {
                    println!(
                        "{n}/{} games  {total} positions  {:.0}/s",
                        o.games,
                        total as f64 / start.elapsed().as_secs_f64()
                    );
                }
            }
        };
        let workers: Vec<_> = (0..o.threads.max(1)).map(|_| s.spawn(worker)).collect();
        workers.into_iter().try_for_each(|w| w.join().map_err(|_| anyhow!("teacher thread panicked"))?)
    })
}
