//! Cache of network evaluations, shared between searches.
use crate::chess::Move;
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A network evaluation reduced to what the search needs.
pub struct Eval {
    /// Expected score and draw probability for the side to move.
    pub q: f32,
    pub d: f32,
    pub m: f32,
    /// Legal moves with their priors, best first.
    pub policy: Box<[(Move, f32)]>,
}

const SHARDS: usize = 64;

type Entries = Box<[Option<(u64, Arc<Eval>)>]>;

/// Aligned to 128 bytes (Apple Silicon's coherency cache-line size) to prevent false sharing
/// across concurrent readers and writers.
#[repr(align(128))]
struct Shard(RwLock<Entries>);

/// Two-way set associative: each key has two possible slots and evicts the older entry.
pub struct Cache {
    shards: Vec<Shard>,
    sets: usize,
    used: AtomicUsize,
}

impl Cache {
    pub fn new(entries: usize) -> Cache {
        let sets = (entries / SHARDS / 2).max(1);
        let shard = || Shard(RwLock::new((0..sets * 2).map(|_| None).collect()));
        Cache { shards: (0..SHARDS).map(|_| shard()).collect(), sets, used: AtomicUsize::new(0) }
    }
    fn slot(&self, key: u64) -> (&Shard, usize) {
        let set = ((key as u32 as u64 * self.sets as u64) >> 32) as usize;
        (&self.shards[(key >> 58) as usize], set * 2)
    }
    pub fn get(&self, key: u64) -> Option<Arc<Eval>> {
        let (shard, i) = self.slot(key);
        let s = shard.0.read();
        s[i..i + 2].iter().flatten().find(|e| e.0 == key).map(|e| e.1.clone())
    }
    pub fn put(&self, key: u64, eval: Arc<Eval>) {
        let (shard, i) = self.slot(key);
        let mut s = shard.0.write();
        if s[i].as_ref().is_some_and(|e| e.0 == key) {
            return;
        }
        // Newest first; the second slot falls out.
        let old = s[i].take();
        let evicted = std::mem::replace(&mut s[i + 1], old);
        s[i] = Some((key, eval));
        drop(s);
        if evicted.is_none() {
            self.used.fetch_add(1, Ordering::Relaxed);
        }
        drop(evicted);
    }
    pub fn clear(&self) {
        for s in &self.shards {
            s.0.write().iter_mut().for_each(|e| *e = None);
        }
        self.used.store(0, Ordering::Relaxed);
    }
    /// Fill level in permille.
    pub fn full(&self) -> usize {
        (self.used.load(Ordering::Relaxed) * 1000 / (SHARDS * self.sets * 2)).min(1000)
    }
}
