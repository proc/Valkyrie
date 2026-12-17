//! Trains a network on V6 data and writes lc0-format files the engine can play with.
mod data;
mod net;
mod winograd;

use anyhow::{Context, Result, bail, ensure};
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Tensor, TensorData};
use data::{Batch, Loader};
use net::{MOVES_SCALE, Model};
use std::path::{Path, PathBuf};
use std::time::Instant;
use valkyrie::nn::{BackendKind, BackendOptions, NetFile, Planes, create_backend};
use winograd::{Winograd, exact};

const HELP: &str = "\
Usage: valkyrie-trainer --data=PATH[,PATH...] --out=NET.pb.gz [options]

  --data                    folders with games, or .tar archives as published by lc0

  --blocks=10 --width=128   network size
  --steps=50000             optimizer steps
  --batch=1024              positions per step
  --lr=0.001                peak learning rate (warm-up, then cosine decay)
  --qratio=0.7              share of the search score in the value target
  --buffer=500000           shuffle buffer in positions
  --checkpoint=DIR          where to keep resumable state (default: checkpoints)
  --resume                  continue from that state
  --report=500              steps between reports
  --settle=60               batches used to refresh normalization averages before a network is written
";

struct Options {
    data: Vec<PathBuf>,
    out: PathBuf,
    blocks: usize,
    width: usize,
    steps: usize,
    batch: usize,
    lr: f64,
    q_ratio: f32,
    buffer: usize,
    checkpoint: PathBuf,
    resume: bool,
    report: usize,
    settle: usize,
}

fn parse() -> Result<Options> {
    let mut o = Options {
        data: vec![],
        out: PathBuf::new(),
        blocks: 10,
        width: 128,
        steps: 50_000,
        batch: 1024,
        lr: 1e-3,
        q_ratio: 0.7,
        buffer: 500_000,
        checkpoint: "checkpoints".into(),
        resume: false,
        report: 500,
        settle: 60,
    };
    for a in std::env::args().skip(1) {
        let (k, v) = a.split_once('=').unwrap_or((&a, ""));
        let bad = || format!("bad value in {a}");
        match k {
            "--data" => o.data = v.split(',').map(Into::into).collect(),
            "--out" => o.out = v.into(),
            "--blocks" => o.blocks = v.parse().with_context(bad)?,
            "--width" => o.width = v.parse().with_context(bad)?,
            "--steps" => o.steps = v.parse().with_context(bad)?,
            "--batch" => o.batch = v.parse().with_context(bad)?,
            "--lr" => o.lr = v.parse().with_context(bad)?,
            "--qratio" => o.q_ratio = v.parse().with_context(bad)?,
            "--buffer" => o.buffer = v.parse().with_context(bad)?,
            "--checkpoint" => o.checkpoint = v.into(),
            "--resume" => o.resume = true,
            "--settle" => o.settle = v.parse().with_context(bad)?,
            "--report" => o.report = v.parse().with_context(bad)?,
            "--help" | "-h" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            _ => bail!("unknown option {a}\n\n{HELP}"),
        }
    }
    ensure!(!o.data.is_empty() && o.out.file_name().is_some(), "--data and --out are needed\n\n{HELP}");
    ensure!(o.width.is_multiple_of(4) && o.blocks > 0 && o.batch > 0 && o.report > 0, "bad network or batch size");
    Ok(o)
}

fn gpu() -> Device {
    #[cfg(target_os = "macos")]
    return Device::metal(Default::default());
    #[cfg(not(target_os = "macos"))]
    return Device::cuda(0);
}

struct Losses {
    total: Tensor<1>,
    /// Policy loss, value loss, moves-left loss, and policy accuracy.
    parts: Tensor<1>,
}

fn losses(model: &Model, w: &Winograd, b: Batch, device: &Device) -> Losses {
    let n = b.size;
    let t = |v: Vec<f32>, w: usize| Tensor::<2>::from_data(TensorData::new(v, [n, w]), device);
    let planes = Tensor::<3>::from_data(TensorData::new(b.planes, [n, 112, 64]), device);
    let out = model.forward(planes, w);
    let target = t(b.policy, 1858);
    let logits = out.policy + t(b.mask, 1858);
    let hit = logits.clone().detach().argmax(1).equal(target.clone().argmax(1)).float().mean();
    let policy = -(log_softmax(logits, 1) * target).sum_dim(1).mean();
    let value = -(log_softmax(out.value, 1) * t(b.wdl, 3)).sum_dim(1).mean();
    // Huber loss: games of very different lengths should not dominate.
    let err = (out.moves - t(b.plies_left, 1) / MOVES_SCALE).abs();
    let quadratic = err.clone().clamp_max(0.5);
    let moves = ((quadratic.clone() * quadratic.clone()) * 0.5 + (err - quadratic) * 0.5).mean();
    let parts = Tensor::cat(vec![policy.clone(), value.clone(), moves.clone(), hit], 0).detach();
    Losses { total: policy + value + moves * 0.5, parts }
}

fn read(t: Tensor<1>) -> Vec<f32> {
    t.into_data_as::<f32>().try_to_vec().unwrap()
}

/// Writes the network, then checks that the engine computes the same outputs from the file.
fn export(model: &Model, steps: usize, path: &Path, sample: Batch) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let model = model.valid();
    NetFile::save(&model.export(steps as u32), path)?;

    let n = sample.size.min(64);
    let floats = sample.planes[..n * 112 * 64].to_vec();
    let inputs: Vec<Planes> = floats
        .chunks(112 * 64)
        .map(|p| Planes {
            masks: std::array::from_fn(|i| (0..64).fold(0, |m, sq| m | ((p[i * 64 + sq] != 0.0) as u64) << sq)),
            rule50: p[109 * 64],
            transform: 0,
        })
        .collect();
    let opts = BackendOptions { kind: BackendKind::Cpu, ..Default::default() };
    let ours = create_backend(&NetFile::load(path)?, &opts)?.evaluate(&inputs)?;
    let planes = exact(Tensor::from_data(TensorData::new(floats, [n, 112, 64]), &gpu()));
    let out = model.exact().forward(planes, &Winograd::new(&gpu()).exact());
    let policy = out.policy.into_data_as::<f32>().try_to_vec::<f32>().unwrap();
    let value = burn::tensor::activation::softmax(out.value, 1).into_data_as::<f32>().try_to_vec::<f32>().unwrap();
    let mut worst = 0f32;
    for i in 0..n {
        for (a, b) in ours.policy(i).iter().zip(&policy[i * 1858..]) {
            worst = worst.max((a - b).abs());
        }
        worst = worst.max((ours.value(i).0 - (value[i * 3] - value[i * 3 + 2])).abs());
    }
    ensure!(worst < 0.05, "the exported network disagrees with the trained one by {worst}");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let o = parse()?;
    let device = gpu().autodiff();
    let (train, validation) = Loader::open(&o.data, o.q_ratio)?;
    println!("{} training games, {} validation games", train.games(), validation.games());
    let held_out = || validation.all(o.batch, 16);

    let mut model = Model::new(o.blocks, o.width, &device);
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-2).with_epsilon(1e-7).init();
    let (model_file, optimizer_file, step_file) =
        (o.checkpoint.join("model"), o.checkpoint.join("optimizer"), o.checkpoint.join("step"));
    let mut first = 0;
    if o.resume {
        first = std::fs::read_to_string(&step_file).context("no checkpoint to resume")?.trim().parse()?;
        model = model.try_load_file(&model_file).map_err(|e| anyhow::anyhow!("loading the model: {e:?}"))?;
        optimizer = optimizer.load(&optimizer_file).map_err(|e| anyhow::anyhow!("loading the optimizer: {e:?}"))?;
        println!("resuming after step {first}");
    }
    println!("{}x{} network, {} parameters", o.blocks, o.width, model.num_params());

    let winograd = Winograd::new(&device);
    let loaders = std::thread::available_parallelism().map_or(4, |n| n.get() / 2).clamp(2, 8);
    let batches = train.stream(o.batch, o.buffer, loaders, first as u64 + 1);
    let mut sums: Option<Tensor<1>> = None;
    let (mut since, mut clock) = (0, Instant::now());
    for step in first..o.steps {
        let b = batches.recv()?;
        let warmup = ((step + 1) as f64 / 500.0).min(1.0);
        let progress = step as f64 / o.steps as f64;
        let lr = o.lr * warmup * (0.01 + 0.99 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
        let l = losses(&model, &winograd, b, &device);
        let grads = GradientsParams::from_grads(l.total.backward(), &model);
        model = optimizer.step(lr, model, grads);
        sums = Some(match sums {
            None => l.parts,
            Some(s) => s + l.parts,
        });
        since += 1;
        let done = step + 1;
        if done % o.report == 0 || done == o.steps {
            let s = read(sums.take().unwrap());
            let n = since as f32;
            print!(
                "step {done:>6}  lr {lr:.2e}  policy {:.3}  value {:.3}  moves {:.3}  accuracy {:.1}%  {:>5.0} pos/s",
                s[0] / n,
                s[1] / n,
                s[2] / n,
                s[3] / n * 100.0,
                since as f64 * o.batch as f64 / clock.elapsed().as_secs_f64()
            );
            if done % (o.report * 5) == 0 || done == o.steps {
                // The normalization averages trail behind moving weights, which can throw off the
                // value head badly. Let them settle on the current weights first.
                for _ in 0..o.settle {
                    // Going backward as well is what releases the memory of a pass; the gradients
                    // themselves are dropped.
                    losses(&model, &winograd, batches.recv()?, &device).total.backward();
                    device.sync().map_err(|e| anyhow::anyhow!("GPU failure: {e:?}"))?;
                }
                let plain = device.clone().inner();
                let fixed = model.valid();
                let fixed_winograd = Winograd::new(&plain);
                let mut total = [0.0; 4];
                let val = held_out()?;
                let n = val.len() as f32;
                for b in val {
                    for (t, x) in total.iter_mut().zip(read(losses(&fixed, &fixed_winograd, b, &plain).parts)) {
                        *t += x / n;
                    }
                }
                print!("  | held out: {:.3} {:.3} {:.3} {:.1}%", total[0], total[1], total[2], total[3] * 100.0);
                std::fs::create_dir_all(&o.checkpoint)?;
                model.clone().save_file(&model_file).map_err(|e| anyhow::anyhow!("saving the model: {e:?}"))?;
                optimizer.save(&optimizer_file).map_err(|e| anyhow::anyhow!("saving the optimizer: {e:?}"))?;
                std::fs::write(&step_file, done.to_string())?;
                export(&model, done, &o.out, validation.all(64, 1)?.remove(0))?;
            }
            println!();
            (since, clock) = (0, Instant::now());
        }
    }
    println!("wrote {}", o.out.display());
    Ok(())
}
