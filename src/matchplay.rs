//! Plays matches between two UCI engines and estimates the Elo difference.
use crate::chess::history::Outcome;
use crate::chess::{Board, Color, History};
use crate::util::Rng;
use anyhow::{Context, Result, bail, ensure};
use parking_lot::Mutex;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct Player {
    pub name: String,
    /// Program and arguments.
    pub command: Vec<String>,
    pub options: Vec<(String, String)>,
    pub limit: Limit,
}

#[derive(Clone, Debug)]
pub enum Limit {
    Nodes(u64),
    MoveTime(u64),
    /// Base time and increment in milliseconds.
    Clock(u64, u64),
}

impl Default for Limit {
    fn default() -> Self {
        Limit::MoveTime(100)
    }
}

pub struct MatchOptions {
    pub games: u64,
    pub concurrency: usize,
    /// One FEN or EPD per line; each opening is played with both colors.
    pub openings: Option<PathBuf>,
    pub pgn: Option<PathBuf>,
    pub seed: u64,
}

pub(crate) struct Process {
    child: Child,
    input: ChildStdin,
    pub lines: Receiver<String>,
    name: String,
}

impl Process {
    pub fn start(p: &Player) -> Result<Process> {
        let (program, args) = p.command.split_first().context("empty engine command")?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("starting {program}"))?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let (tx, lines) = channel();
        std::thread::spawn(move || output.lines().map_while(Result::ok).try_for_each(|l| tx.send(l)));
        let mut e = Process { child, input, lines, name: p.name.clone() };
        e.send("uci")?;
        e.wait_for("uciok", Duration::from_secs(60))?;
        for (name, value) in &p.options {
            e.send(&format!("setoption name {name} value {value}"))?;
        }
        e.send("isready")?;
        e.wait_for("readyok", Duration::from_secs(120))?;
        Ok(e)
    }
    pub fn send(&mut self, line: &str) -> Result<()> {
        writeln!(self.input, "{line}").and_then(|_| self.input.flush()).with_context(|| format!("{} exited", self.name))
    }
    pub fn wait_for(&mut self, word: &str, limit: Duration) -> Result<String> {
        let end = Instant::now() + limit;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let line = self.lines.recv_timeout(left).with_context(|| format!("{} sent no {word}", self.name))?;
            if line.split_whitespace().next() == Some(word) {
                return Ok(line);
            }
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.send("quit");
        for _ in 0..100 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Plays one game and returns the result for white, why it ended, and the moves in SAN.
fn play(
    white: &mut Process,
    black: &mut Process,
    limits: [&Limit; 2],
    start: Board,
) -> Result<(i8, String, Vec<String>)> {
    let mut h = History::new(start);
    let mut engines = [white, black];
    for e in &mut engines {
        e.send("ucinewgame")?;
        e.send("isready")?;
        e.wait_for("readyok", Duration::from_secs(60))?;
    }
    let mut clock = limits.map(|l| if let Limit::Clock(base, _) = l { *base } else { 0 });
    let inc = limits.map(|l| if let Limit::Clock(_, inc) = l { *inc } else { 0 });
    let (mut moves, mut san) = (String::new(), vec![]);
    loop {
        let b = *h.last();
        let stm = b.stm as usize;
        let lost = if b.stm == Color::White { -1 } else { 1 };
        match h.outcome() {
            Some(Outcome::Checkmate) => return Ok((lost, "checkmate".into(), san)),
            Some(Outcome::Draw) => return Ok((0, "draw by rule".into(), san)),
            None if san.len() >= 600 => return Ok((0, "move limit".into(), san)),
            None => {}
        }
        let e = &mut engines[stm];
        e.send(&format!("position fen {}{}{moves}", start.fen(), if moves.is_empty() { "" } else { " moves" }))?;
        let (go, allowed) = match limits[stm] {
            Limit::Nodes(n) => (format!("go nodes {n}"), 600_000),
            Limit::MoveTime(t) => (format!("go movetime {t}"), t + 10_000),
            Limit::Clock(..) => (
                format!("go wtime {} btime {} winc {} binc {}", clock[0], clock[1], inc[0], inc[1]),
                clock[stm] + 10_000,
            ),
        };
        let t = Instant::now();
        e.send(&go)?;
        let answer = e.wait_for("bestmove", Duration::from_millis(allowed))?;
        let used = t.elapsed().as_millis() as u64;
        if let Limit::Clock(..) = limits[stm] {
            if used > clock[stm] {
                return Ok((lost, format!("{} lost on time", e.name), san));
            }
            clock[stm] = clock[stm] - used + inc[stm];
        }
        let text = answer.split_whitespace().nth(1).unwrap_or("");
        let Ok(m) = b.parse_uci(text) else {
            return Ok((lost, format!("{} played illegal move '{text}'", e.name), san));
        };
        san.push(b.san(m));
        moves += " ";
        moves += &m.to_uci(&b, false);
        h.play(m);
    }
}

/// Elo difference and its 95% error margin from game pairs' or single games' scores.
pub fn elo(wins: u64, draws: u64, losses: u64) -> (f64, f64) {
    let n = (wins + draws + losses) as f64;
    let score = (wins as f64 + draws as f64 / 2.0) / n;
    let to_elo = |s: f64| -400.0 * (1.0 / s.clamp(1e-4, 1.0 - 1e-4) - 1.0).log10();
    let var =
        (wins as f64 * (1.0 - score).powi(2) + draws as f64 * (0.5 - score).powi(2) + losses as f64 * score.powi(2))
            / n;
    let e = 1.96 * (var / n).sqrt();
    (to_elo(score), (to_elo(score + e) - to_elo(score - e)) / 2.0)
}

pub fn run(players: &[Player; 2], o: &MatchOptions) -> Result<[u64; 3]> {
    let mut openings = match &o.openings {
        None => vec![Board::startpos()],
        Some(path) => std::fs::read_to_string(path)?
            .lines()
            .filter(|l| !l.trim().is_empty())
            // EPD lines lack the move counters.
            .map(|l| Board::from_fen(&l.split_whitespace().take(4).collect::<Vec<_>>().join(" ")))
            .collect::<Result<_>>()?,
    };
    ensure!(!openings.is_empty(), "no openings");
    let mut rng = Rng::new(o.seed);
    for i in (1..openings.len()).rev() {
        openings.swap(i, rng.below(i + 1));
    }
    if o.openings.is_none() {
        println!("note: without --openings, deterministic engines repeat the same game");
    }
    let pgn = o.pgn.as_ref().map(std::fs::File::create).transpose()?.map(Mutex::new);
    let next = AtomicU64::new(0);
    let score = Mutex::new([0u64; 3]);
    std::thread::scope(|s| -> Result<()> {
        let worker = || -> Result<()> {
            let mut a = Process::start(&players[0])?;
            let mut b = Process::start(&players[1])?;
            loop {
                let id = next.fetch_add(1, Relaxed);
                if id >= o.games {
                    return Ok(());
                }
                let start = openings[(id / 2) as usize % openings.len()];
                let a_white = id % 2 == 0;
                let (w, l) = if a_white { (0, 1) } else { (1, 0) };
                let (white, black) = if a_white { (&mut a, &mut b) } else { (&mut b, &mut a) };
                let (result, why, san) = play(white, black, [&players[w].limit, &players[l].limit], start)?;
                let for_a = if a_white { result } else { -result };
                let mut total = score.lock();
                total[(1 - for_a) as usize] += 1;
                let [win, draw, loss] = *total;
                let (e, margin) = elo(win, draw, loss);
                println!(
                    "game {:>4}: {:<7} ({why}, {} plies)  {} +{win} ={draw} -{loss}  Elo {e:+.0} ± {margin:.0}",
                    id + 1,
                    ["0-1", "1/2-1/2", "1-0"][(result + 1) as usize],
                    san.len(),
                    players[0].name
                );
                if let Some(f) = &pgn {
                    write_pgn(&mut f.lock(), [&players[w].name, &players[l].name], &start, result, &why, &san)?;
                }
            }
        };
        let workers: Vec<_> = (0..o.concurrency.max(1)).map(|_| s.spawn(worker)).collect();
        for w in workers {
            match w.join() {
                Ok(r) => r?,
                Err(_) => bail!("match worker panicked"),
            }
        }
        Ok(())
    })?;
    Ok(score.into_inner())
}

fn write_pgn(
    f: &mut std::fs::File,
    names: [&str; 2],
    start: &Board,
    result: i8,
    why: &str,
    san: &[String],
) -> Result<()> {
    let r = ["0-1", "1/2-1/2", "1-0"][(result + 1) as usize];
    writeln!(f, "[Event \"match\"]\n[White \"{}\"]\n[Black \"{}\"]\n[Result \"{r}\"]", names[0], names[1])?;
    writeln!(f, "[SetUp \"1\"]\n[FEN \"{}\"]\n[Termination \"{why}\"]\n", start.fen())?;
    let mut ply = (start.fullmove as usize - 1) * 2 + start.stm as usize;
    let mut text = String::new();
    for (i, m) in san.iter().enumerate() {
        if ply % 2 == 0 {
            text += &format!("{}. ", ply / 2 + 1);
        } else if i == 0 {
            text += &format!("{}... ", ply / 2 + 1);
        }
        text += m;
        text.push(if i % 16 == 15 { '\n' } else { ' ' });
        ply += 1;
    }
    writeln!(f, "{text}{r}\n")?;
    Ok(())
}
