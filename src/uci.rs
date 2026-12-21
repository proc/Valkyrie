//! The UCI protocol.
use crate::chess::{Board, Move, STARTPOS};
use crate::nn::{BackendKind, BackendOptions, FillHistory, NetFile, create_backend, weights};
use crate::search::{Engine, Event, Limits, MoveInfo, Params};
use crate::syzygy::Tablebases;
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

pub const NAME: &str = concat!("Valkyrie ", env!("CARGO_PKG_VERSION"));

#[derive(Clone, Copy, PartialEq)]
enum ScoreType {
    Centipawn,
    WinPercentage,
    Q,
}

/// Everything that can be set with `setoption`.
pub struct Config {
    pub params: Params,
    pub weights: String,
    pub backend: BackendOptions,
    pub cache: usize,
    pub syzygy: String,
    pub chess960: bool,
    show_wdl: bool,
    show_moves_left: bool,
    score: ScoreType,
    verbose: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            params: Params::default(),
            weights: "<autodiscover>".into(),
            backend: BackendOptions::default(),
            cache: 1_000_000,
            syzygy: String::new(),
            chess960: false,
            show_wdl: false,
            show_moves_left: false,
            score: ScoreType::Centipawn,
            verbose: false,
        }
    }
}

/// What has to be rebuilt after an option changed.
#[derive(Clone, Copy, PartialEq)]
enum Effect {
    None,
    Network,
    Cache,
    Tablebases,
    /// Cached priors depend on the option.
    Values,
}

const OPTIONS: &[&str] = &[
    "WeightsFile type string default <autodiscover>",
    "Backend type combo default gpu var gpu var gpu-f32 var gpu-portable var cpu",
    "GpuId type spin default -1 min -1 max 64",
    "PolicyHead type combo default vanilla var vanilla var optimistic var soft var opponent",
    "ValueHead type combo default winner var winner var q var st",
    "Threads type spin default 2 min 1 max 32",
    "MinibatchSize type spin default 0 min 0 max 4096",
    "BatchDivisor type spin default 8 min 1 max 1000000",
    "CollisionDivisor type spin default 64 min 1 max 1000000",
    "NNCacheSize type spin default 1000000 min 0 max 100000000",
    "RamLimitMb type spin default 0 min 0 max 100000000",
    "Ponder type check default false",
    "MultiPV type spin default 1 min 1 max 218",
    "MoveOverheadMs type spin default 100 min 0 max 10000",
    "SmartPruning type check default true",
    "SyzygyPath type string default <empty>",
    "UCI_Chess960 type check default false",
    "UCI_ShowWDL type check default false",
    "UCI_ShowMovesLeft type check default false",
    "ScoreType type combo default centipawn var centipawn var win_percentage var Q",
    "HistoryFill type combo default fen_only var no var fen_only var always",
    "VerboseMoveStats type check default false",
    "TwoFoldDraws type check default true",
    "CPuct type string default 1.745",
    "CPuctBase type string default 38739",
    "CPuctFactor type string default 3.894",
    "FpuValue type string default 0.33",
    "PolicyTemperature type string default 1.359",
    "DrawScore type string default 0",
    "MovesLeftMaxEffect type string default 0.0345",
    "MovesLeftSlope type string default 0.0027",
    "MovesLeftThreshold type string default 0.8",
    "Temperature type string default 0",
    "TempMoves type spin default 0 min 0 max 1000",
    "ClearTree type button",
];

impl Config {
    /// Sets an option by its UCI name.
    pub fn set(&mut self, name: &str, value: &str) -> Result<()> {
        self.apply(name, value).map(|_| ())
    }

    fn apply(&mut self, name: &str, value: &str) -> Result<Effect> {
        fn num<T>(v: &str, min: T, max: T) -> Result<T>
        where
            T: std::str::FromStr + PartialOrd + std::fmt::Display,
        {
            let x: T = v.parse().ok().with_context(|| format!("'{v}' is not a number"))?;
            ensure!(x >= min && x <= max, "{x} is outside {min}..{max}");
            Ok(x)
        }
        fn check(v: &str) -> Result<bool> {
            match v.to_ascii_lowercase().as_str() {
                "true" => Ok(true),
                "false" => Ok(false),
                _ => bail!("expected true or false, got '{v}'"),
            }
        }
        let p = &mut self.params;
        let mut effect = Effect::None;
        match name.to_ascii_lowercase().as_str() {
            "weightsfile" => (self.weights, effect) = (value.into(), Effect::Network),
            "backend" => (self.backend.kind, effect) = (value.parse::<BackendKind>()?, Effect::Network),
            "gpuid" => {
                let id: i32 = num(value, -1, 64)?;
                (self.backend.gpu, effect) = (usize::try_from(id).ok(), Effect::Network);
            }
            "policyhead" => (self.backend.heads.policy, effect) = (value.into(), Effect::Network),
            "valuehead" => (self.backend.heads.value, effect) = (value.into(), Effect::Network),
            "minibatchsize" => {
                p.minibatch = num(value, 0, 4096)?;
                if p.minibatch > self.backend.max_batch {
                    (self.backend.max_batch, effect) = (p.minibatch, Effect::Network);
                }
            }
            "threads" => p.threads = num(value, 1, 32)?,
            "batchdivisor" => p.batch_divisor = num(value, 1, 1_000_000)?,
            "collisiondivisor" => p.collision_divisor = num(value, 1, 1_000_000)?,
            "nncachesize" => (self.cache, effect) = (num(value, 0, 100_000_000)?, Effect::Cache),
            "ramlimitmb" => p.ram_limit_mb = num(value, 0, 100_000_000)?,
            "ponder" => drop(check(value)?),
            "multipv" => p.multipv = num(value, 1, 218)?,
            "moveoverheadms" | "move overhead" => p.move_overhead_ms = num(value, 0, 10_000)?,
            "smartpruning" => p.smart_pruning = check(value)?,
            "syzygypath" => (self.syzygy, effect) = (value.replace("<empty>", ""), Effect::Tablebases),
            "uci_chess960" => self.chess960 = check(value)?,
            "uci_showwdl" => self.show_wdl = check(value)?,
            "uci_showmovesleft" => self.show_moves_left = check(value)?,
            "scoretype" => {
                self.score = match value.to_ascii_lowercase().as_str() {
                    "centipawn" => ScoreType::Centipawn,
                    "win_percentage" => ScoreType::WinPercentage,
                    "q" => ScoreType::Q,
                    _ => bail!("unknown score type '{value}'"),
                }
            }
            "historyfill" => {
                p.fill_history = match value {
                    "no" => FillHistory::No,
                    "fen_only" => FillHistory::FenOnly,
                    "always" => FillHistory::Always,
                    _ => bail!("expected no, fen_only or always"),
                };
                effect = Effect::Values;
            }
            "verbosemovestats" => self.verbose = check(value)?,
            "twofolddraws" => (p.two_fold_draws, effect) = (check(value)?, Effect::Values),
            "cpuct" => p.cpuct = num(value, 0.0, 100.0)?,
            "cpuctbase" => p.cpuct_base = num(value, 1.0, 1e9)?,
            "cpuctfactor" => p.cpuct_factor = num(value, 0.0, 1000.0)?,
            "fpuvalue" => p.fpu_reduction = num(value, -100.0, 100.0)?,
            "policytemperature" => (p.policy_temperature, effect) = (num(value, 0.1, 10.0)?, Effect::Values),
            "drawscore" => p.draw_score = num(value, -1.0, 1.0)?,
            "movesleftmaxeffect" => p.moves_left_max_effect = num(value, 0.0, 1.0)?,
            "movesleftslope" => p.moves_left_slope = num(value, 0.0, 1.0)?,
            "movesleftthreshold" => p.moves_left_threshold = num(value, 0.0, 0.99)?,
            "temperature" => p.temperature = num(value, 0.0, 100.0)?,
            "tempmoves" => p.temperature_moves = num(value, 0, 1000)?,
            "cleartree" => effect = Effect::Values,
            _ => bail!("no such option: {name}"),
        }
        Ok(effect)
    }

    pub fn network_path(&self) -> Result<PathBuf> {
        if self.weights != "<autodiscover>" && !self.weights.is_empty() {
            return Ok(self.weights.clone().into());
        }
        weights::discover().context(
            "no network file found; put an lc0 network (.pb.gz) next to the engine or in networks/, or set WeightsFile",
        )
    }

    pub fn build_engine(&self) -> Result<Engine> {
        let net = NetFile::load(&self.network_path()?)?;
        let mut e = Engine::new(create_backend(&net, &self.backend)?, self.params.clone(), self.cache);
        e.set_tablebases(self.build_tablebases()?);
        Ok(e)
    }

    pub fn build_tablebases(&self) -> Result<Option<Arc<Tablebases>>> {
        if self.syzygy.is_empty() { Ok(None) } else { Tablebases::open(&self.syzygy).map(|t| Some(Arc::new(t))) }
    }
}

fn say(text: &str) {
    let mut out = std::io::stdout().lock();
    // A closed pipe means the GUI is gone; the input loop will notice.
    let _ = writeln!(out, "{text}").and_then(|_| out.flush());
}

/// Expected score to centipawns, with lc0's formula.
pub fn centipawns(q: f32) -> i32 {
    (90.0 * (1.563_754_2 * q.clamp(-1.0, 1.0)).tan()).round() as i32
}

#[derive(Clone, Copy)]
struct Style {
    board: Board,
    chess960: bool,
    show_wdl: bool,
    show_moves_left: bool,
    score: ScoreType,
    draw_score: f32,
}

impl Style {
    fn info(&self, i: &MoveInfo, multipv: bool) -> String {
        let mut s = format!(
            "info depth {} seldepth {} time {} nodes {} nps {} hashfull {} tbhits {}",
            i.depth,
            i.seldepth,
            i.time.as_millis(),
            i.nodes,
            i.nps,
            i.hashfull,
            i.tbhits
        );
        if multipv {
            s += &format!(" multipv {}", i.multipv);
        }
        let q = i.wl + self.draw_score * i.d;
        s += &match (i.mate, self.score) {
            (Some(m), ScoreType::Centipawn) => format!(" score mate {m}"),
            (_, ScoreType::Centipawn) => format!(" score cp {}", centipawns(q)),
            (_, ScoreType::WinPercentage) => format!(" score cp {}", ((i.wl + 1.0) * 5000.0).round()),
            (_, ScoreType::Q) => format!(" score cp {}", (q * 10000.0).round()),
        };
        if self.show_wdl {
            let w = ((1.0 + i.wl - i.d) * 500.0).round().clamp(0.0, 1000.0) as i32;
            let d = ((i.d * 1000.0).round() as i32).clamp(0, 1000 - w);
            s += &format!(" wdl {w} {d} {}", 1000 - w - d);
        }
        if self.show_moves_left {
            s += &format!(" movesleft {}", (i.m / 2.0).round());
        }
        s += " pv";
        let mut b = self.board;
        for &m in &i.pv {
            s.push(' ');
            s += &m.to_uci(&b, self.chess960);
            b.play(m);
        }
        s
    }
}

/// Reads commands until `quit` or end of input.
pub fn run(mut config: Config) -> Result<()> {
    let mut engine: Option<Engine> = None;
    let mut position: (Board, Vec<Move>) = (Board::startpos(), vec![]);

    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let mut words = line.split_whitespace();
        let Some(cmd) = words.next() else { continue };
        let rest: Vec<&str> = words.collect();
        let result = match cmd {
            "uci" => {
                say(&format!("id name {NAME}\nid author the Valkyrie authors"));
                OPTIONS.iter().for_each(|o| say(&format!("option name {o}")));
                say("uciok");
                Ok(())
            }
            "isready" => {
                // Loading the network here keeps the first move from being slow.
                let r = ready(&mut engine, &config).map(|_| ());
                if let Err(e) = r {
                    say(&format!("info string {e:#}"));
                }
                say("readyok");
                Ok(())
            }
            "setoption" => set_option(&mut engine, &mut config, &line),
            "ucinewgame" => {
                if let Some(e) = &mut engine {
                    e.new_game();
                }
                Ok(())
            }
            "position" => parse_position(&rest).map(|p| position = p),
            "go" => go(&mut engine, &config, &position, &rest),
            "stop" => {
                if let Some(e) = &mut engine {
                    e.stop();
                }
                Ok(())
            }
            "ponderhit" => {
                if let Some(e) = &mut engine {
                    e.ponderhit();
                }
                Ok(())
            }
            "d" | "fen" => {
                let mut b = position.0;
                position.1.iter().for_each(|&m| b.play(m));
                say(&if cmd == "d" { b.to_string() } else { b.fen() });
                Ok(())
            }
            "eval" => eval(&mut engine, &config, &position),
            "quit" => return Ok(()),
            _ => Err(anyhow!("unknown command '{cmd}'")),
        };
        if let Err(e) = result {
            say(&format!("info string error: {e:#}"));
            if cmd == "go" {
                // Never leave a GUI waiting.
                say("bestmove 0000");
            }
        }
    }
    // Scripts end by closing the input; let a limited search finish then.
    if let Some(e) = &mut engine {
        e.finish();
    }
    Ok(())
}

fn ready<'a>(engine: &'a mut Option<Engine>, config: &Config) -> Result<&'a mut Engine> {
    if engine.is_none() {
        let e = config.build_engine()?;
        say(&format!("info string network {}: {}", e.backend().info().name, e.backend().info().description));
        say(&format!("info string running on {}", e.backend().device()));
        *engine = Some(e);
    }
    Ok(engine.as_mut().unwrap())
}

fn set_option(engine: &mut Option<Engine>, config: &mut Config, line: &str) -> Result<()> {
    // Names and values may contain spaces.
    let text = line.trim().strip_prefix("setoption").unwrap_or("").trim();
    let text = text.strip_prefix("name ").context("expected 'setoption name <name> value <value>'")?;
    let (name, value) = match text.split_once(" value ") {
        Some((n, v)) => (n.trim(), v.trim()),
        None => (text.trim_end_matches(" value").trim(), ""),
    };
    let effect = config.apply(name, value).with_context(|| format!("option {name}"))?;
    let Some(e) = engine else { return Ok(()) };
    e.stop();
    e.params = config.params.clone();
    match effect {
        Effect::None => {}
        Effect::Network => *engine = None, // Rebuilt on the next isready or go.
        Effect::Cache => e.set_cache_size(config.cache),
        Effect::Tablebases => {
            e.set_tablebases(None);
            let tb = config.build_tablebases()?;
            if let Some(t) = &tb {
                say(&format!("info string {} Syzygy files, up to {} pieces", t.files, t.max_pieces()));
            }
            e.set_tablebases(tb);
        }
        Effect::Values => e.new_game(),
    }
    Ok(())
}

fn parse_position(words: &[&str]) -> Result<(Board, Vec<Move>)> {
    let split = words.iter().position(|w| *w == "moves").unwrap_or(words.len());
    let start = match words.first() {
        Some(&"startpos") => Board::from_fen(STARTPOS)?,
        Some(&"fen") => Board::from_fen(&words[1..split].join(" "))?,
        _ => bail!("expected 'position startpos' or 'position fen <fen>'"),
    };
    let mut b = start;
    let mut moves = vec![];
    for w in words.iter().skip(split + 1) {
        let m = b.parse_uci(w)?;
        b.play(m);
        moves.push(m);
    }
    Ok((start, moves))
}

pub fn parse_limits(words: &[&str], board: &Board) -> Result<Limits> {
    let mut l = Limits::default();
    let mut it = words.iter().peekable();
    while let Some(w) = it.next() {
        let mut number = || -> Result<i64> {
            it.next().and_then(|v| v.parse().ok()).with_context(|| format!("'{w}' needs a number"))
        };
        match *w {
            "infinite" => l.infinite = true,
            "ponder" => l.ponder = true,
            "nodes" => l.nodes = Some(number()?.max(1) as u64),
            "depth" => l.depth = Some(number()?.max(1) as u32),
            "mate" => l.mate = Some(number()?.max(1) as u32),
            "movetime" => l.movetime = Some(number()?.max(1) as u64),
            // Some GUIs send negative times after a flag fall.
            "wtime" => l.time[0] = Some(number()?.max(0) as u64),
            "btime" => l.time[1] = Some(number()?.max(0) as u64),
            "winc" => l.inc[0] = number()?.max(0) as u64,
            "binc" => l.inc[1] = number()?.max(0) as u64,
            "movestogo" => l.movestogo = Some(number()?.max(1) as u32),
            "searchmoves" => {
                while let Some(m) = it.peek().and_then(|m| board.parse_uci(m).ok()) {
                    l.searchmoves.push(m);
                    it.next();
                }
                ensure!(!l.searchmoves.is_empty(), "searchmoves without legal moves");
            }
            _ => {}
        }
    }
    let bounded = l.nodes.is_some() || l.depth.is_some() || l.movetime.is_some() || l.mate.is_some();
    if !bounded && l.time[board.stm as usize].is_none() && !l.ponder {
        l.infinite = true;
    }
    Ok(l)
}

fn go(engine: &mut Option<Engine>, config: &Config, (start, moves): &(Board, Vec<Move>), words: &[&str]) -> Result<()> {
    let e = ready(engine, config)?;
    e.set_position(*start, moves);
    let board = *e.history().last();
    let limits = parse_limits(words, &board)?;
    let style = Style {
        board,
        chess960: config.chess960,
        show_wdl: config.show_wdl,
        show_moves_left: config.show_moves_left,
        score: config.score,
        draw_score: config.params.draw_score,
    };
    let multipv = config.params.multipv > 1;
    let tree = config.verbose.then(|| e.tree_handle());
    e.go(
        limits,
        Arc::new(move |event| match event {
            Event::Info(lines) => lines.iter().for_each(|i| say(&style.info(i, multipv))),
            Event::Message(m) => say(&format!("info string {m}")),
            Event::BestMove { best, ponder } => {
                if let Some(t) = &tree {
                    move_stats(&t.lock(), &style).iter().for_each(|l| say(l));
                }
                let mut s = format!("bestmove {}", best.map_or("0000".into(), |m| m.to_uci(&board, style.chess960)));
                if let (Some(b), Some(p)) = (best, ponder) {
                    let mut next = board;
                    next.play(b);
                    s += &format!(" ponder {}", p.to_uci(&next, style.chess960));
                }
                say(&s);
            }
        }),
    );
    Ok(())
}

/// One `info string` line per root move, least visited first like lc0.
fn move_stats(t: &crate::search::tree::Tree, style: &Style) -> Vec<String> {
    let mut lines: Vec<String> = t
        .ranked(t.root, style.draw_score)
        .iter()
        .map(|e| {
            let name = e.mv.to_uci(&style.board, style.chess960);
            let (n, wl, d, m) = t.child(e).map_or((0, f64::NAN, f32::NAN, f32::NAN), |c| (c.n, c.wl, c.d, c.m));
            let bound = match t.child(e).and_then(|c| c.proven()) {
                Some(1) => " (win)",
                Some(0) => " (draw)",
                Some(_) => " (loss)",
                None => "",
            };
            format!(
                "info string {name:<5} N: {n:>8} P: {:>5.2}% WL: {wl:>8.5} D: {d:>5.3} M: {m:>5.1}{bound}",
                e.p * 100.0
            )
        })
        .collect();
    lines.reverse();
    lines
}

/// Prints the raw network output for the current position.
fn eval(engine: &mut Option<Engine>, config: &Config, (start, moves): &(Board, Vec<Move>)) -> Result<()> {
    let e = ready(engine, config)?;
    e.set_position(*start, moves);
    let h = e.history();
    let b = *h.last();
    let planes = crate::nn::encode(e.backend().info().input_format, h.entries(), config.params.fill_history);
    let out = e.backend().evaluate(&[planes])?;
    let (q, d) = out.value(0);
    say(&format!(
        "win {:.1}%  draw {:.1}%  loss {:.1}%  Q {q:+.4}  ({} cp)  moves left {:.1}",
        (1.0 + q - d) * 50.0,
        d * 100.0,
        (1.0 - q - d) * 50.0,
        centipawns(q),
        out.moves_left(0)
    ));
    let legal = b.legal_moves();
    let logit = |m: Move| out.policy(0)[crate::nn::policy::policy_index(&b, m, planes.transform)];
    let max = legal.iter().map(|&m| logit(m)).fold(f32::MIN, f32::max);
    let sum: f32 = legal.iter().map(|&m| (logit(m) - max).exp()).sum();
    let mut v: Vec<(f32, Move)> = legal.iter().map(|&m| ((logit(m) - max).exp() / sum, m)).collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (p, m) in v {
        say(&format!("{:<8} {:>6.2}%", b.san(m), p * 100.0));
    }
    Ok(())
}
