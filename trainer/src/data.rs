//! Streams shuffled training batches from directories of V6 game files.
use anyhow::{Result, ensure};
use esper_gpu::nn::policy::POLICY_SIZE;
use esper_gpu::trainingdata::{Game, Record, find_games};
use esper_gpu::util::Rng;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, sync_channel};

/// A training record in about a kilobyte instead of eight.
struct Sample {
    masks: [u64; 112],
    rule50: f32,
    /// Legal moves and their target probabilities.
    policy: Box<[(u16, f32)]>,
    wdl: [f32; 3],
    plies_left: f32,
}

impl Sample {
    /// `q_ratio` is the share of the search result, as opposed to the game result, in the
    /// value target.
    fn new(r: &Record, q_ratio: f32) -> Option<Sample> {
        let planes = r.to_planes();
        let p = r.probabilities;
        let policy: Box<[(u16, f32)]> = (0..POLICY_SIZE).filter(|&i| p[i] >= 0.0).map(|i| (i as u16, p[i])).collect();
        let sum: f32 = policy.iter().map(|x| x.1).sum();
        let wdl = |q: f32, d: f32| [(1.0 + q - d) / 2.0, d, (1.0 - q - d) / 2.0];
        let (game, search) = (wdl(r.result_q, r.result_d), wdl(r.root_q, r.root_d));
        let mixed = std::array::from_fn(|i| (game[i] + (search[i] - game[i]) * q_ratio).max(0.0));
        let ok = (sum - 1.0).abs() < 0.01 && mixed.iter().all(|x: &f32| x.is_finite());
        ok.then_some(Sample {
            masks: planes.masks,
            rule50: planes.rule50,
            policy,
            wdl: mixed,
            plies_left: r.plies_left,
        })
    }
}

pub struct Batch {
    pub size: usize,
    pub planes: Vec<f32>,
    /// Zero for legal moves, very negative for illegal ones.
    pub mask: Vec<f32>,
    pub policy: Vec<f32>,
    pub wdl: Vec<f32>,
    pub plies_left: Vec<f32>,
}

fn assemble(samples: &[&Sample]) -> Batch {
    let n = samples.len();
    let mut b = Batch {
        size: n,
        planes: vec![0.0; n * 112 * 64],
        mask: vec![-1e4; n * POLICY_SIZE],
        policy: vec![0.0; n * POLICY_SIZE],
        wdl: Vec::with_capacity(n * 3),
        plies_left: Vec::with_capacity(n),
    };
    for (i, s) in samples.iter().enumerate() {
        let planes = &mut b.planes[i * 112 * 64..][..112 * 64];
        for (p, &m) in s.masks.iter().enumerate() {
            let mut m = m;
            while m != 0 {
                planes[p * 64 + m.trailing_zeros() as usize] = 1.0;
                m &= m - 1;
            }
        }
        planes[109 * 64..110 * 64].fill(s.rule50);
        for &(j, p) in &s.policy {
            b.mask[i * POLICY_SIZE + j as usize] = 0.0;
            b.policy[i * POLICY_SIZE + j as usize] = p;
        }
        b.wdl.extend(s.wdl);
        b.plies_left.push(s.plies_left);
    }
    b
}

pub struct Loader {
    files: Vec<Game>,
    q_ratio: f32,
}

impl Loader {
    /// Returns a training and a validation loader that share no games.
    pub fn open(dirs: &[PathBuf], q_ratio: f32) -> Result<(Loader, Loader)> {
        let mut files = vec![];
        for d in dirs {
            files.extend(find_games(d)?);
        }
        ensure!(files.len() >= 20, "found only {} games; at least 20 are needed", files.len());
        files.sort_by(|a, b| a.name.cmp(&b.name));
        // Decided by name, so the split stays the same when games are added later.
        let held_out = |g: &Game| {
            g.name.bytes().fold(0xCBF2_9CE4u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193)) >> 8 & 63 == 0
        };
        let (mut validation, files): (Vec<_>, Vec<_>) = files.into_iter().partition(held_out);
        ensure!(!validation.is_empty(), "too few games to hold some out for validation");
        let mut rng = Rng::new(42);
        for i in (1..validation.len()).rev() {
            validation.swap(i, rng.below(i + 1));
        }
        Ok((Loader { files, q_ratio }, Loader { files: validation, q_ratio }))
    }

    pub fn games(&self) -> usize {
        self.files.len()
    }

    /// Every position once, in batches, for validation.
    pub fn all(&self, batch: usize, max_batches: usize) -> Result<Vec<Batch>> {
        let mut samples = vec![];
        for f in &self.files {
            samples.extend(f.read()?.iter().filter_map(|r| Sample::new(r, self.q_ratio)));
            if samples.len() >= batch * max_batches {
                break;
            }
        }
        let refs: Vec<&Sample> = samples.iter().collect();
        let mut chunks: Vec<&[&Sample]> = refs.chunks_exact(batch).collect();
        if chunks.is_empty() {
            chunks.push(&refs);
        }
        Ok(chunks.into_iter().take(max_batches).map(assemble).collect())
    }

    /// Endless random batches, prepared on background threads. Every thread keeps its own
    /// shuffle buffer and reads random games to refill it.
    pub fn stream(self, batch: usize, buffer: usize, threads: usize, seed: u64) -> Receiver<Batch> {
        let (tx, rx) = sync_channel(threads * 2);
        let files = std::sync::Arc::new(self.files);
        for t in 0..threads {
            let (tx, files, q_ratio) = (tx.clone(), files.clone(), self.q_ratio);
            let capacity = (buffer / threads).max(batch * 2);
            std::thread::spawn(move || {
                let mut rng = Rng::new(seed.wrapping_add(t as u64 * 7919));
                // Each thread walks a shuffled list of all games, so epochs stay balanced.
                let mut order: Vec<usize> = vec![];
                let mut pool: Vec<Sample> = Vec::with_capacity(capacity + 512);
                loop {
                    while pool.len() < capacity {
                        if order.is_empty() {
                            order = (0..files.len()).filter(|i| i % threads == t || files.len() < threads).collect();
                            for i in (1..order.len()).rev() {
                                order.swap(i, rng.below(i + 1));
                            }
                        }
                        let file = &files[order.pop().unwrap()];
                        match file.read() {
                            Ok(g) => pool.extend(g.iter().filter_map(|r| Sample::new(r, q_ratio))),
                            Err(e) => eprintln!("skipping {}: {e:#}", file.name),
                        }
                    }
                    let picked: Vec<Sample> = (0..batch).map(|_| pool.swap_remove(rng.below(pool.len()))).collect();
                    if tx.send(assemble(&picked.iter().collect::<Vec<_>>())).is_err() {
                        return;
                    }
                }
            });
        }
        rx
    }
}
