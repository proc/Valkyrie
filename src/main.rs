//! Command line: a UCI engine by default, plus tools.
use anyhow::{Context, Result, bail, ensure};
use esper_gpu::chess::{Board, movegen};
use esper_gpu::matchplay::{self, Limit, MatchOptions, Player};
use esper_gpu::nn::{NetFile, create_backend, random::random_net};
use esper_gpu::{selfplay, teach, tools, uci};
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

const HELP: &str = "\
Usage: esper-gpu [command] [options]

Commands
  uci                     speak UCI on stdin/stdout (the default)
  bench                   search a set of positions   [--movetime=MS | --nodes=N]
  backendbench            raw network speed by batch size   [--batch=N --seconds=S]
                          --profile=N shows where the time goes for a batch of N
  describe                print what is inside the network file
  devices                 list the GPUs that can be selected with --GpuId
  perft DEPTH [FEN]       count legal move sequences
  selfplay                generate lc0 V6 training data
                          --games=N --parallel=N --visits=N --out=DIR --temperature=T
                          --tempmoves=N --resign=Q|off --seed=N --noise=E
  teach                   generate training data labelled by another UCI engine
                          --engine=CMD --games=N --threads=N --nodes=N --multipv=N --out=DIR
                          --openings=FILE.epd --random=P --seed=N
  match                   play two UCI engines against each other
                          --a='CMD ARGS' --b='CMD ARGS' --a.Option=V --b.Option=V
                          --tc=SECONDS+INC | --nodes=N | --movetime=MS (or per side: --a.tc= ...)
                          --games=N --concurrency=N --openings=FILE.epd --pgn=FILE
                          without --a or --b, that side is this engine
  random-net FILE         write an untrained network   [--kind=se --blocks=6 --width=64 --seed=1]

Every UCI option can be given as --Name=value, e.g. --WeightsFile=net.pb.gz --Backend=cpu.
";

struct Args {
    command: String,
    positional: Vec<String>,
    flags: Vec<(String, String)>,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut a = Args { command: "uci".into(), positional: vec![], flags: vec![] };
        for (i, arg) in std::env::args().skip(1).enumerate() {
            if let Some(f) = arg.strip_prefix("--") {
                let (k, v) = f.split_once('=').unwrap_or((f, "true"));
                a.flags.push((k.into(), v.into()));
            } else if i == 0 {
                a.command = arg;
            } else {
                a.positional.push(arg);
            }
        }
        Ok(a)
    }
    fn take(&mut self, name: &str) -> Option<String> {
        let i = self.flags.iter().position(|f| f.0 == name)?;
        Some(self.flags.remove(i).1)
    }
    fn get<T: std::str::FromStr>(&mut self, name: &str, default: T) -> Result<T> {
        match self.take(name) {
            None => Ok(default),
            Some(v) => v.parse().ok().with_context(|| format!("bad value for --{name}: {v}")),
        }
    }
    /// The remaining flags are engine options.
    fn config(&mut self) -> Result<uci::Config> {
        let mut c = uci::Config::default();
        for (k, v) in self.flags.drain(..) {
            c.set(&k, &v).with_context(|| format!("--{k}={v}"))?;
        }
        Ok(c)
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut a = Args::parse()?;
    if a.take("help").is_some() {
        a.command = "help".into();
    }
    match a.command.as_str() {
        "uci" => uci::run(a.config()?),
        "bench" => {
            let movetime = a.get("movetime", 2000)?;
            let nodes = a.take("nodes").map(|n| n.parse()).transpose()?;
            let mut config = a.config()?;
            config.params.move_overhead_ms = 0;
            tools::search_bench(&mut config.build_engine()?, movetime, nodes)
        }
        "backendbench" => {
            let profile = a.take("profile").map(|n| n.parse()).transpose()?;
            let only = a.take("batch").map(|n| n.parse()).transpose()?;
            let seconds = a.get("seconds", 1.0)?;
            let c = a.config()?;
            let net = NetFile::load(&c.network_path()?)?;
            match profile {
                Some(batch) => tools::backend_profile(&net, &c.backend, batch),
                None => tools::backend_bench(&net, &c.backend, only, seconds),
            }
        }
        "describe" => {
            let net = NetFile::load(&a.config()?.network_path()?)?;
            println!("{}\n{}", net.name, net.describe());
            Ok(())
        }
        "devices" => {
            for (i, d) in esper_gpu::nn::gpu::adapters().iter().enumerate() {
                let info = d.get_info();
                println!("{i}: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
            }
            Ok(())
        }
        "perft" => {
            let depth = a.positional.first().context("perft needs a depth")?.parse()?;
            let fen = a.positional[1..].join(" ");
            let b = if fen.is_empty() { Board::startpos() } else { Board::from_fen(&fen)? };
            let t = Instant::now();
            let n = movegen::perft(&b, depth);
            println!("{n} nodes, {:.1} Mnps", n as f64 / t.elapsed().as_secs_f64() / 1e6);
            Ok(())
        }
        "selfplay" => run_selfplay(a),
        "teach" => run_teach(a),
        "match" => run_match(a),
        "random-net" => {
            let path: PathBuf = a.positional.first().context("random-net needs an output file")?.into();
            let kind: String = a.get("kind", "se".into())?;
            let net = random_net(&kind, a.get("blocks", 6)?, a.get("width", 64)?, a.get("seed", 1)?)?;
            NetFile::save(&net.net, &path)?;
            println!("{}: {}", path.display(), net.describe());
            Ok(())
        }
        "help" | "-h" => {
            print!("{HELP}");
            Ok(())
        }
        other => bail!("unknown command '{other}'\n\n{HELP}"),
    }
}

fn run_selfplay(mut a: Args) -> Result<()> {
    let d = selfplay::Options::default();
    let resign: String = a.get("resign", "-0.95".into())?;
    let seed = std::time::UNIX_EPOCH.elapsed()?.as_secs();
    let opts = selfplay::Options {
        games: a.get("games", d.games)?,
        parallel: a.get("parallel", d.parallel)?,
        visits: a.get("visits", d.visits)?,
        out: a.take("out").map(Into::into),
        temperature: a.get("temperature", d.temperature)?,
        temperature_moves: a.get("tempmoves", d.temperature_moves)?,
        resign: if resign == "off" { None } else { Some(resign.parse()?) },
        max_plies: a.get("maxplies", d.max_plies)?,
        seed: a.get("seed", seed)?,
    };
    ensure!(opts.visits > 1 && opts.parallel > 0, "--visits must be above 1 and --parallel above 0");
    let noise = a.take("noise").map(|v| v.parse()).transpose()?;
    let c = a.config()?;
    let mut params = selfplay::training_params(&c.params);
    params.noise_epsilon = noise.unwrap_or(params.noise_epsilon);
    let backend = create_backend(&NetFile::load(&c.network_path()?)?, &c.backend)?;
    println!("{} on {}", backend.info().name, backend.device());
    let tb = c.build_tablebases()?;
    selfplay::run(&*backend, &params, tb.as_deref(), &opts, &|s, start| {
        let n = s.finished.load(Relaxed);
        if n % (opts.games / 20).max(1) == 0 || n == opts.games {
            let t = start.elapsed().as_secs_f64();
            println!(
                "{n}/{} games  +{} ={} -{}  {} positions  {:.0} evals/s  {:.1} games/min",
                opts.games,
                s.white_wins.load(Relaxed),
                s.draws.load(Relaxed),
                s.black_wins.load(Relaxed),
                s.positions.load(Relaxed),
                s.evals.load(Relaxed) as f64 / t,
                n as f64 / t * 60.0
            );
        }
    })
}

fn run_teach(mut a: Args) -> Result<()> {
    let opts = teach::Options {
        engine: a.take("engine").context("--engine is needed")?.split_whitespace().map(String::from).collect(),
        games: a.get("games", 1000)?,
        threads: a.get("threads", std::thread::available_parallelism()?.get())?,
        nodes: a.get("nodes", 2000)?,
        multipv: a.get("multipv", 4)?,
        policy_scale: a.get("policyscale", 0.03)?,
        random: a.get("random", 0.1)?,
        openings: a.take("openings").map(Into::into),
        out: a.take("out").context("--out is needed")?.into(),
        seed: a.get("seed", std::time::UNIX_EPOCH.elapsed()?.as_secs())?,
    };
    if let Some(f) = a.flags.first() {
        bail!("unknown option --{}", f.0);
    }
    teach::run(&opts)
}

fn limit(a: &mut Args, prefix: &str) -> Result<Option<Limit>> {
    if let Some(tc) = a.take(&format!("{prefix}tc")) {
        let (base, inc) = tc.split_once('+').unwrap_or((&tc, "0"));
        let ms = |s: &str| -> Result<u64> { Ok((s.parse::<f64>().context("bad time control")? * 1e3) as u64) };
        return Ok(Some(Limit::Clock(ms(base)?, ms(inc)?)));
    }
    if let Some(n) = a.take(&format!("{prefix}nodes")) {
        return Ok(Some(Limit::Nodes(n.parse()?)));
    }
    Ok(a.take(&format!("{prefix}movetime")).map(|t| t.parse().map(Limit::MoveTime)).transpose()?)
}

fn run_match(mut a: Args) -> Result<()> {
    let shared = limit(&mut a, "")?.unwrap_or_default();
    let mut player = |side: &str| -> Result<Player> {
        let command = match a.take(side) {
            Some(c) => c.split_whitespace().map(String::from).collect(),
            None => vec![std::env::current_exe()?.to_string_lossy().into_owned()],
        };
        let prefix = format!("{side}.");
        let limit = limit(&mut a, &prefix)?.unwrap_or(shared.clone());
        let name = a.take(&format!("{prefix}name")).unwrap_or_else(|| side.to_uppercase());
        let (mine, rest) = std::mem::take(&mut a.flags).into_iter().partition(|f| f.0.starts_with(&prefix));
        a.flags = rest;
        let options = Vec::into_iter(mine).map(|(k, v): (String, String)| (k[prefix.len()..].replace('_', " "), v));
        // Option names with underscores of their own are the UCI_ ones.
        let options = options.map(|(k, v)| (k.replace("UCI ", "UCI_"), v)).collect();
        Ok(Player { name, command, options, limit })
    };
    let players = [player("a")?, player("b")?];
    let opts = MatchOptions {
        games: a.get("games", 100)?,
        concurrency: a.get("concurrency", 1)?,
        openings: a.take("openings").map(Into::into),
        pgn: a.take("pgn").map(Into::into),
        seed: a.get("seed", 1)?,
    };
    if let Some(f) = a.flags.first() {
        bail!("unknown option --{}", f.0);
    }
    let [w, d, l] = matchplay::run(&players, &opts)?;
    let (e, margin) = matchplay::elo(w, d, l);
    println!("\n{} vs {}: +{w} ={d} -{l}, Elo {e:+.1} ± {margin:.1} (95%)", players[0].name, players[1].name);
    Ok(())
}
