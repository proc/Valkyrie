use super::encoder::Planes;
use super::gpu::GpuBackend;
use super::graph::{Graph, HeadChoice};
use super::policy::POLICY_SIZE;
use super::weights::NetFile;
use anyhow::{Result, bail};
use std::sync::Arc;

/// Floats per position in raw network output: policy logits, value (3), moves left (1), padding.
pub const OUT_STRIDE: usize = 1864;
pub const OUT_VALUE: usize = POLICY_SIZE;
pub const OUT_MLH: usize = POLICY_SIZE + 3;

/// Raw outputs for a batch of positions.
pub struct Evals {
    data: Vec<f32>,
    wdl: bool,
}

impl Evals {
    pub fn new(data: Vec<f32>, wdl: bool) -> Evals {
        Evals { data, wdl }
    }
    pub fn len(&self) -> usize {
        self.data.len() / OUT_STRIDE
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * OUT_STRIDE..(i + 1) * OUT_STRIDE]
    }
    /// Policy logits in lc0's move order.
    pub fn policy(&self, i: usize) -> &[f32] {
        &self.row(i)[..POLICY_SIZE]
    }
    /// Expected score in [-1, 1] and draw probability, for the side to move.
    pub fn value(&self, i: usize) -> (f32, f32) {
        let v = &self.row(i)[OUT_VALUE..OUT_VALUE + 3];
        if !self.wdl {
            return (v[0].tanh(), 0.0);
        }
        let max = v[0].max(v[1]).max(v[2]);
        let [w, d, l] = [0, 1, 2].map(|j| (v[j] - max).exp());
        let sum = w + d + l;
        ((w - l) / sum, d / sum)
    }
    /// Estimated remaining game length in plies.
    pub fn moves_left(&self, i: usize) -> f32 {
        self.row(i)[OUT_MLH]
    }
}

pub struct NetInfo {
    pub name: String,
    pub description: String,
    pub input_format: i32,
    pub has_moves_left: bool,
    pub has_wdl: bool,
}

/// Something that evaluates positions with a neural network. Callable from several threads.
pub trait Backend: Send + Sync {
    fn info(&self) -> &NetInfo;
    /// Human-readable device description.
    fn device(&self) -> String;
    /// Largest batch `evaluate` accepts.
    fn max_batch(&self) -> usize;
    /// Batch size that gives a good trade-off between speed and search quality.
    fn preferred_batch(&self) -> usize;
    fn evaluate(&self, batch: &[Planes]) -> Result<Evals>;
    /// Milliseconds spent in each kind of operation for one batch, where that can be measured.
    fn profile(&self, _batch: usize) -> Result<Vec<(String, f64)>> {
        bail!("this backend cannot be profiled")
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BackendKind {
    Gpu,
    /// GPU with 32-bit floats even if 16-bit ones are available.
    GpuF32,
    /// GPU without vendor-specific matmul acceleration.
    GpuPortable,
    Cpu,
}

impl std::str::FromStr for BackendKind {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "gpu" => BackendKind::Gpu,
            "gpu-f32" => BackendKind::GpuF32,
            "gpu-portable" => BackendKind::GpuPortable,
            "cpu" => BackendKind::Cpu,
            _ => bail!("unknown backend '{s}' (expected gpu, gpu-f32, gpu-portable or cpu)"),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BackendOptions {
    pub kind: BackendKind,
    pub heads: HeadChoice,
    pub max_batch: usize,
    /// Which GPU to use; `None` picks the fastest.
    pub gpu: Option<usize>,
}

impl Default for BackendOptions {
    fn default() -> Self {
        BackendOptions { kind: BackendKind::Gpu, heads: HeadChoice::default(), max_batch: 256, gpu: None }
    }
}

pub fn create_backend(file: &NetFile, opts: &BackendOptions) -> Result<Arc<dyn Backend>> {
    let graph = Graph::build(file, &opts.heads)?;
    let info = NetInfo {
        name: file.name.clone(),
        description: file.describe(),
        input_format: graph.input_format,
        has_moves_left: graph.moves_left.is_some(),
        has_wdl: graph.wdl,
    };
    Ok(match opts.kind {
        BackendKind::Cpu => Arc::new(super::cpu::CpuBackend::new(graph, info)),
        _ => Arc::new(GpuBackend::new(graph, info, opts)?),
    })
}
