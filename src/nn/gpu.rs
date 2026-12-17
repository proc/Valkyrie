//! GPU backend built on wgpu compute shaders (Metal, Vulkan, DirectX 12).
use super::backend::{Backend, BackendKind, BackendOptions, Evals, NetInfo, OUT_STRIDE};
use super::encoder::Planes;
use super::graph::{Act, Graph, Op, T};
use super::shaders::{self, Bias, GEMM_WG, TILE_ROWS};
use anyhow::{Context, Result, anyhow, ensure};
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

/// Words per position in the input buffer: 112 bitboards, rule50 as f32, padding.
const IN_STRIDE: usize = 228;
const SLOTS: usize = 4;

/// How the workgroup count follows the batch size: `[x, ceil(batch * rows / unit), z]`,
/// with the first two swapped for one-dimensional shaders.
struct Dispatch {
    label: String,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    x: u32,
    rows: u32,
    unit: u32,
    z: u32,
    linear: bool,
}

impl Dispatch {
    fn record(&self, pass: &mut wgpu::ComputePass, batch: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        let y = (batch * self.rows).div_ceil(self.unit);
        if self.linear {
            pass.dispatch_workgroups(y, 1, 1);
        } else {
            pass.dispatch_workgroups(self.x, y, self.z);
        }
    }
}

/// Per-request buffers; several requests can be in flight while sharing the working tensors.
struct Slot {
    input: wgpu::Buffer,
    bind: wgpu::BindGroup,
    staging: wgpu::Buffer,
}

pub struct GpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: NetInfo,
    adapter: String,
    wdl: bool,
    max_batch: usize,
    preferred_batch: usize,
    input_pipeline: wgpu::ComputePipeline,
    dispatches: Vec<Dispatch>,
    output: wgpu::Buffer,
    slots: Mutex<Vec<Slot>>,
    slot_free: Condvar,
    failure: std::sync::Arc<Mutex<Option<String>>>,
}

/// Lists usable GPUs in the order `index` refers to them.
pub fn adapters() -> Vec<wgpu::Adapter> {
    pollster::block_on(instance().enumerate_adapters(wgpu::Backends::PRIMARY))
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

struct Compiler<'a> {
    device: &'a wgpu::Device,
    f16: bool,
    /// Use 8x8 subgroup matrices for matmuls whose shape allows it.
    coop: bool,
    cap: usize,
    pipelines: HashMap<String, wgpu::ComputePipeline>,
    dispatches: Vec<Dispatch>,
    /// Working buffers that are free for reuse, with their sizes.
    free: Vec<(u64, wgpu::Buffer)>,
    macs: f64,
    label: String,
}

impl Compiler<'_> {
    fn elem(&self) -> usize {
        if self.f16 { 2 } else { 4 }
    }

    fn storage(&self, bytes: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    fn weights(&self, v: &[f32]) -> wgpu::Buffer {
        if self.f16 {
            let h: Vec<half::f16> = v.iter().map(|&x| half::f16::from_f32(x.clamp(-65504.0, 65504.0))).collect();
            let bits: Vec<u16> = h.iter().map(|x| x.to_bits()).collect();
            self.storage(bytemuck::cast_slice(&bits))
        } else {
            self.storage(bytemuck::cast_slice(v))
        }
    }

    /// Weights laid out with every `ch`-sized row padded to a multiple of four.
    fn padded(&self, v: &[f32], ch: usize) -> wgpu::Buffer {
        let mut out = Vec::with_capacity(v.len() + 4);
        for r in v.chunks(ch) {
            out.extend_from_slice(r);
            out.resize(out.len().next_multiple_of(4), 0.0);
        }
        self.weights(&out)
    }

    /// A working buffer for `vecs` 4-vectors per position.
    fn tensor(&mut self, vecs: usize) -> (u64, wgpu::Buffer) {
        let size = (vecs * self.cap * 4 * self.elem()) as u64;
        let best = self.free.iter().enumerate().filter(|(_, (s, _))| *s >= size).min_by_key(|(_, (s, _))| *s);
        if let Some((i, _)) = best {
            return self.free.swap_remove(i);
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (size, buf)
    }

    fn pipeline(&mut self, source: String) -> wgpu::ComputePipeline {
        if let Some(p) = self.pipelines.get(&source) {
            return p.clone();
        }
        let desc =
            wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.as_str().into()) };
        // SAFETY: the shaders are generated here; every index is derived from compile-time sizes
        // that match the bound buffers, and all loops have constant bounds. Dispatches round up to
        // whole workgroups: kernels with 8 or fewer rows per group stay inside the tensors because
        // the batch capacity is a multiple of 8, and the others return early past the last row.
        let module = unsafe { self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        self.pipelines.insert(source, p.clone());
        p
    }

    fn bind(&self, p: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Adds a 2D dispatch over `cols` columns and `rows` rows per position.
    fn grid(
        &mut self,
        src: String,
        bufs: &[&wgpu::Buffer],
        cols: usize,
        wg: (u32, u32),
        rows: usize,
        rows_per_item: usize,
    ) {
        self.grid3(src, bufs, cols, wg, rows, rows_per_item, 1);
    }
    #[allow(clippy::too_many_arguments)]
    fn grid3(
        &mut self,
        src: String,
        bufs: &[&wgpu::Buffer],
        cols: usize,
        wg: (u32, u32),
        rows: usize,
        per: usize,
        z: usize,
    ) {
        let pipeline = self.pipeline(src);
        let bind = self.bind(&pipeline, bufs);
        self.dispatches.push(Dispatch {
            label: self.label.clone(),
            pipeline,
            bind,
            x: (cols as u32).div_ceil(wg.0),
            rows: rows as u32,
            unit: wg.1 * per as u32,
            z: z as u32,
            linear: false,
        });
    }
    /// Adds a 1D dispatch with `rows` invocations per position.
    fn line(&mut self, src: String, bufs: &[&wgpu::Buffer], rows: usize, wg: u32) {
        let pipeline = self.pipeline(src);
        let bind = self.bind(&pipeline, bufs);
        self.dispatches.push(Dispatch {
            label: self.label.clone(),
            pipeline,
            bind,
            x: 1,
            rows: rows as u32,
            unit: wg,
            z: 1,
            linear: true,
        });
    }

    /// Tile size for the cooperative matmul, if it applies.
    fn coop_tile(&self, k: usize, n: usize, rows: usize) -> Option<(usize, usize)> {
        shaders::coop_tile(self.f16, k, n, rows).filter(|_| self.coop)
    }

    /// `points` matrices of `w(point, out, in)` in the block layout the matmul shader expects.
    fn gemm_weights(
        &self,
        points: usize,
        k: usize,
        n: usize,
        rows: usize,
        w: impl Fn(usize, usize, usize) -> f32 + Sync,
    ) -> wgpu::Buffer {
        use rayon::prelude::*;
        if let Some((_, tc)) = self.coop_tile(k, n, rows) {
            let mut data = vec![0.0f32; points * k * n];
            let (width, panels) = (8 * tc, n / (8 * tc));
            data.par_chunks_mut(width * k).enumerate().for_each(|(i, panel)| {
                for (j, v) in panel.iter_mut().enumerate() {
                    *v = w(i / panels, i % panels * width + j % width, j / width);
                }
            });
            return self.weights(&data);
        }
        let (k4, n4) = (k.div_ceil(4), n.div_ceil(4));
        let mut data = vec![0.0f32; points * n4 * k4 * 16];
        data.par_chunks_mut(k4 * 16).enumerate().for_each(|(i, column)| {
            for (j, v) in column.iter_mut().enumerate() {
                let (kk, nn) = (j / 4, i % n4 * 4 + j % 4);
                if kk < k && nn < n {
                    *v = w(i / n4, nn, kk);
                }
            }
        });
        self.weights(&data)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        b: Option<(&wgpu::Buffer, Bias)>,
        o: &wgpu::Buffer,
        points: usize,
        k: usize,
        n: usize,
        rows: usize,
        act: Act,
    ) {
        let (k4, n4) = (k.div_ceil(4), n.div_ceil(4));
        let bias = b.map_or(Bias::None, |b| b.1);
        self.macs += (points * rows * k * n) as f64;
        self.label = format!(
            "matmul {rows}x{k}x{n}{}{}",
            if points > 1 { " x36" } else { "" },
            if self.coop_tile(k, n, rows).is_some() { "" } else { " (portable)" }
        );
        const BLOCK: usize = 1024;
        let block = (points == 1 && rows > 1 && n > BLOCK && n % BLOCK == 0).then_some(BLOCK);
        let (width, depth) = block.map_or((n, points), |b| (b, n / b));
        let (src, cols, wg, tile_rows) = if let Some((tr, tc)) = self.coop_tile(k, n, rows) {
            let src = shaders::gemm_coop(self.f16, k, n, rows * self.cap, (tr, tc), block, bias, act);
            (src, width / (8 * tc), (1, 1), 8 * tr)
        } else {
            let src = shaders::gemm(self.f16, k4, n4, rows * self.cap, block, bias, act);
            (src, width.div_ceil(4), GEMM_WG, TILE_ROWS)
        };
        let bufs: Vec<&wgpu::Buffer> = [Some(x), Some(w), b.map(|b| b.0), Some(o)].into_iter().flatten().collect();
        self.grid3(src, &bufs, cols, wg, rows, tile_rows, depth);
    }
}

/// Transforms a 3x3 kernel to the 36 Winograd points.
fn winograd_kernel(w: &[f32]) -> [f32; 36] {
    const S: f32 = std::f32::consts::SQRT_2;
    const G: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-2.0 / 3.0, -S / 3.0, -1.0 / 3.0],
        [-2.0 / 3.0, S / 3.0, -1.0 / 3.0],
        [1.0 / 6.0, S / 6.0, 1.0 / 3.0],
        [1.0 / 6.0, -S / 6.0, 1.0 / 3.0],
        [0.0, 0.0, 1.0],
    ];
    std::array::from_fn(|p| {
        let (i, j) = (p / 6, p % 6);
        (0..9).map(|a| G[i][a / 3] * G[j][a % 3] * w[a]).sum()
    })
}

impl GpuBackend {
    pub fn new(graph: Graph, info: NetInfo, opts: &BackendOptions) -> Result<GpuBackend> {
        let adapter = match opts.gpu {
            Some(i) => adapters().into_iter().nth(i).with_context(|| format!("there is no GPU number {i}"))?,
            None => pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("no usable GPU found ({e}); the cpu backend works without one"))?,
        };
        let f16 = opts.kind != BackendKind::GpuF32 && adapter.features().contains(wgpu::Features::SHADER_F16);
        // Subgroup matrices have a fixed 8x8 shape only on Metal. There they make
        // matmuls about 1.6 times as fast; everything else uses the portable kernel.
        let coop = adapter.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
            && adapter.get_info().backend == wgpu::Backend::Metal
            && opts.kind != BackendKind::GpuPortable;
        let mut features = wgpu::Features::empty();
        features.set(wgpu::Features::SHADER_F16, f16);
        features.set(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX, coop);
        features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("esper-gpu"),
            required_features: features,
            // SAFETY: the only experimental feature used is cooperative matrices, restricted to
            // in-bounds loads and stores of the 8x8 shapes the adapter reports.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))?;
        let failure = std::sync::Arc::new(Mutex::new(None));
        let sink = failure.clone();
        device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
            sink.lock().get_or_insert(e.to_string());
        }));

        // Matmuls round rows up to whole tiles, even for tensors with one row per position.
        let cap = opts.max_batch.clamp(1, 4096).next_multiple_of(8 * shaders::COOP_ROWS);
        let mut c = Compiler {
            device: &device,
            f16,
            coop,
            cap,
            pipelines: HashMap::new(),
            dispatches: vec![],
            free: vec![],
            macs: 0.0,
            label: String::new(),
        };

        let input_pipeline = c.pipeline(shaders::input(f16, IN_STRIDE));
        let (tensors, output) = Self::compile(&mut c, &graph);
        let output = output.context("graph has no output")?;
        let slots = (0..SLOTS)
            .map(|_| {
                let input = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (cap * IN_STRIDE * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (cap * OUT_STRIDE * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                Slot { bind: c.bind(&input_pipeline, &[&input, &tensors[0]]), input, staging }
            })
            .collect();
        let dispatches = std::mem::take(&mut c.dispatches);
        // Small networks need large batches to keep the GPU busy; big ones already do with less.
        let preferred_batch = match c.macs {
            m if m < 1e8 => 256,
            m if m < 1e9 => 192,
            _ => 128,
        };
        drop(c);
        let a = adapter.get_info();
        let backend = GpuBackend {
            queue,
            info,
            adapter: format!("{} ({:?}, {})", a.name, a.backend, if f16 { "f16" } else { "f32" }),
            wdl: graph.wdl,
            max_batch: cap,
            preferred_batch: preferred_batch.min(cap),
            input_pipeline,
            dispatches,
            output,
            slots: Mutex::new(slots),
            slot_free: Condvar::new(),
            failure,
            device,
        };
        backend.check()?;
        Ok(backend)
    }

    fn check(&self) -> Result<()> {
        match &*self.failure.lock() {
            Some(e) => Err(anyhow!("GPU error: {e}")),
            None => Ok(()),
        }
    }

    /// Emits the dispatches for the whole graph. Returns the tensor buffers and the output buffer.
    fn compile(c: &mut Compiler, g: &Graph) -> (Vec<wgpu::Buffer>, Option<wgpu::Buffer>) {
        // Follow reshapes to the node that owns the data, then find where each buffer dies.
        let mut owner: Vec<T> = (0..g.nodes.len()).collect();
        let mut last_use = vec![0; g.nodes.len()];
        for (i, n) in g.nodes.iter().enumerate() {
            if let Op::Reshape { x } = n.op {
                owner[i] = owner[x];
            }
            for t in inputs(&n.op) {
                last_use[owner[t]] = i;
            }
        }
        for t in [Some(g.policy), Some(g.value), g.moves_left].into_iter().flatten() {
            last_use[owner[t]] = usize::MAX;
        }
        // Every request's input bind group refers to this one, so it must stay distinct.
        last_use[0] = usize::MAX;

        let f16 = c.f16;
        let cap = c.cap;
        let mut bufs: Vec<(u64, wgpu::Buffer)> = Vec::new();
        for (i, n) in g.nodes.iter().enumerate() {
            let (rows, ch) = (n.shape.rows, n.shape.ch);
            let c4 = ch.div_ceil(4);
            let src_ch = |t: T| g.nodes[t].shape.ch;
            if let Op::Reshape { x } = n.op {
                bufs.push(bufs[x].clone());
                continue;
            }
            let out = c.tensor(rows * c4);
            let o = &out.1;
            c.label = name(&n.op).into();
            match &n.op {
                Op::Input => {} // Dispatched separately, with a per-request input buffer.
                Op::Reshape { .. } => unreachable!(),
                Op::Slice { x } => {
                    let s = shaders::copy_channels(f16, src_ch(*x).div_ceil(4), c4, 0, c4);
                    c.grid(s, &[&bufs[*x].1, o], c4, (8, 8), rows, 1);
                }
                Op::Concat { a, b } => {
                    let (a4, b4) = (src_ch(*a) / 4, src_ch(*b).div_ceil(4));
                    let s = shaders::copy_channels(f16, a4, a4, 0, c4);
                    c.grid(s, &[&bufs[*a].1, o], a4, (8, 8), rows, 1);
                    let s = shaders::copy_channels(f16, b4, b4, a4, c4);
                    c.grid(s, &[&bufs[*b].1, o], b4, (8, 8), rows, 1);
                }
                Op::Conv3 { x, w, b, act, skip } => {
                    let ci = src_ch(*x);
                    let bias = c.padded(b, ch);
                    // Raw input planes hold values up to 100 that f16 Winograd would blur, and the
                    // first layer is cheap enough to do directly.
                    if *x == 0 && skip.is_none() {
                        let weights = c.gemm_weights(1, 9 * ci, ch, 64, |_, o, i| w[(o * ci + i % ci) * 9 + i / ci]);
                        let tmp = c.tensor(64 * 9 * ci.div_ceil(4));
                        c.grid(
                            shaders::unfold(f16, ci.div_ceil(4)),
                            &[&bufs[*x].1, &tmp.1],
                            ci.div_ceil(4),
                            (8, 8),
                            64,
                            1,
                        );
                        c.gemm(&tmp.1, &weights, Some((&bias, Bias::Channel)), o, 1, 9 * ci, ch, 64, *act);
                        c.free.push(tmp);
                    } else {
                        let kernels: Vec<[f32; 36]> = w.chunks(9).map(winograd_kernel).collect();
                        let weights = c.gemm_weights(36, ci, ch, 4, |p, o, i| kernels[o * ci + i][p]);
                        let ci4 = ci.div_ceil(4);
                        let t1 = c.tensor(36 * 4 * ci4);
                        let t2 = c.tensor(36 * 4 * c4);
                        c.grid(shaders::winograd_in(f16, ci4, cap * 4), &[&bufs[*x].1, &t1.1], ci4, (8, 8), 4, 1);
                        c.gemm(&t1.1, &weights, None, &t2.1, 36, ci, ch, 4, Act::None);
                        let s = shaders::winograd_out(f16, c4, cap * 4, skip.is_some(), *act);
                        match skip {
                            Some(k) => c.grid(s, &[&t2.1, &bias, &bufs[*k].1, o], c4, (8, 8), 4, 1),
                            None => c.grid(s, &[&t2.1, &bias, o], c4, (8, 8), 4, 1),
                        }
                        c.free.extend([t1, t2]);
                    }
                }
                Op::Dense { x, w, b, act } => {
                    let k = src_ch(*x);
                    let weights = c.gemm_weights(1, k, ch, rows, |_, o, i| w[o * k + i]);
                    let bias = c.padded(b, ch);
                    let kind = if b.len() == ch { Bias::Channel } else { Bias::Square };
                    c.gemm(&bufs[*x].1, &weights, Some((&bias, kind)), o, 1, k, ch, rows, *act);
                }
                Op::Pool { x } => c.grid(shaders::pool(f16, c4), &[&bufs[*x].1, o], c4, (8, 8), 1, 1),
                Op::SqueezeExcite { x, se, skip, act } => {
                    let s = shaders::squeeze_excite(f16, c4, *act);
                    c.grid(s, &[&bufs[*x].1, &bufs[*se].1, &bufs[*skip].1, o], c4, (8, 8), rows, 1);
                }
                Op::Gate { x, mul, add } => {
                    let (m, a) = (c.padded(mul, ch), c.padded(add, ch));
                    c.grid(shaders::gate(f16, c4), &[&bufs[*x].1, &m, &a, o], c4, (8, 8), rows, 1);
                }
                Op::Norm { x, skip, alpha, gamma, beta, eps } => {
                    let params = c.padded(&[&gamma[..], &beta[..]].concat(), ch);
                    let s = shaders::norm(f16, c4, skip.is_some(), *alpha, *eps);
                    match skip {
                        Some(k) => c.line(s, &[&bufs[*x].1, &params, &bufs[*k].1, o], rows, 1),
                        None => c.line(s, &[&bufs[*x].1, &params, o], rows, 1),
                    }
                }
                Op::Attention { qkv, bias, heads } => {
                    let s = shaders::attention(f16, c4, *heads, bias.is_some());
                    let qkv = &bufs[*qkv].1;
                    c.macs += (2 * 64 * 64 * ch) as f64;
                    match bias {
                        Some(b) => c.grid(s, &[qkv, &bufs[*b].1, o], *heads, (4, 16), 64, 1),
                        None => c.grid(s, &[qkv, o], *heads, (4, 16), 64, 1),
                    }
                }
                Op::PolicyAttention { q, k, promo } => {
                    let p = c.padded(promo, src_ch(*k));
                    let s = shaders::policy_attention(f16, src_ch(*q).div_ceil(4));
                    c.line(s, &[&bufs[*q].1, &bufs[*k].1, &p, o], 1072, 64);
                }
            }
            bufs.push(out);
            for t in inputs(&n.op) {
                let t = owner[t];
                // A tensor may appear twice among the inputs; release it once.
                if last_use[t] == i {
                    last_use[t] = usize::MAX;
                    c.free.push(bufs[t].clone());
                }
            }
        }
        c.label = "output".into();
        let map = c.storage(bytemuck::cast_slice(&g.policy_map));
        let out = c.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (cap * OUT_STRIDE * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let p = &g.nodes[g.policy].shape;
        let src = shaders::output(f16, p.rows * p.ch.div_ceil(4), OUT_STRIDE, g.moves_left.is_some());
        let mut list = vec![&bufs[g.policy].1, &bufs[g.value].1, &map];
        if let Some(m) = g.moves_left {
            list.push(&bufs[m].1);
        }
        list.push(&out);
        c.grid(src, &list, OUT_STRIDE, (8, 8), 1, 1);
        (bufs.into_iter().map(|b| b.1).collect(), Some(out))
    }

    /// GPU milliseconds spent in each kind of operation for a batch of `n` positions.
    pub fn profile(&self, n: usize) -> Result<Vec<(String, f64)>> {
        ensure!(self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY), "this GPU has no timers");
        let n = n.min(self.max_batch) as u32;
        let mut totals: Vec<(String, f64)> = vec![];
        for chunk in self.dispatches.chunks(1024) {
            let count = 2 * chunk.len() as u32;
            let set = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count,
            });
            let buffer = |usage| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: count as u64 * 8,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
            let mut enc = self.device.create_command_encoder(&Default::default());
            for (i, d) in chunk.iter().enumerate() {
                let i = 2 * i as u32;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &set,
                        beginning_of_pass_write_index: Some(i),
                        end_of_pass_write_index: Some(i + 1),
                    }),
                });
                d.record(&mut pass, n);
            }
            enc.resolve_query_set(&set, 0..count, &resolved, 0);
            enc.copy_buffer_to_buffer(&resolved, 0, &staging, 0, count as u64 * 8);
            self.queue.submit([enc.finish()]);
            staging.map_async(wgpu::MapMode::Read, .., |_| {});
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
            self.check()?;
            let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&staging.get_mapped_range(..)?);
            for (t, d) in ticks.chunks(2).zip(chunk) {
                let ms = t[1].saturating_sub(t[0]) as f64 * self.queue.get_timestamp_period() as f64 / 1e6;
                match totals.iter_mut().find(|(l, _)| *l == d.label) {
                    Some(e) => e.1 += ms,
                    None => totals.push((d.label.clone(), ms)),
                }
            }
        }
        Ok(totals)
    }

    fn run(&self, slot: &Slot, batch: &[Planes]) -> Result<Evals> {
        let mut words = vec![0u32; batch.len() * IN_STRIDE];
        for (w, p) in words.chunks_mut(IN_STRIDE).zip(batch) {
            for (i, m) in p.masks.iter().enumerate() {
                w[2 * i] = *m as u32;
                w[2 * i + 1] = (*m >> 32) as u32;
            }
            w[224] = p.rule50.to_bits();
        }
        self.queue.write_buffer(&slot.input, 0, bytemuck::cast_slice(&words));
        let n = batch.len() as u32;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.input_pipeline);
            pass.set_bind_group(0, &slot.bind, &[]);
            pass.dispatch_workgroups(n, 1, 1);
            for d in &self.dispatches {
                d.record(&mut pass, n);
            }
        }
        let bytes = (batch.len() * OUT_STRIDE * 4) as u64;
        enc.copy_buffer_to_buffer(&self.output, 0, &slot.staging, 0, bytes);
        let index = self.queue.submit([enc.finish()]);
        let view = slot.staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        view.map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r)));
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None })?;
        // Another thread's poll may be the one that runs the callback, so wait for it here.
        let mapped = rx.recv().context("GPU device lost")?;
        self.check()?;
        mapped?;
        let data = bytemuck::pod_collect_to_vec(&view.get_mapped_range()?);
        slot.staging.unmap();
        Ok(Evals::new(data, self.wdl))
    }
}

fn name(op: &Op) -> &'static str {
    match op {
        Op::Input => "input",
        Op::Slice { .. } | Op::Concat { .. } | Op::Reshape { .. } => "copy",
        Op::Conv3 { .. } => "winograd transforms",
        Op::Dense { .. } => "matmul",
        Op::Pool { .. } | Op::SqueezeExcite { .. } => "squeeze-excite",
        Op::Gate { .. } => "gate",
        Op::Norm { .. } => "layer norm",
        Op::Attention { .. } => "attention",
        Op::PolicyAttention { .. } => "policy attention",
    }
}

/// Tensors an operator reads.
fn inputs(op: &Op) -> Vec<T> {
    match op {
        Op::Input => vec![],
        Op::Slice { x } | Op::Reshape { x } | Op::Dense { x, .. } | Op::Pool { x } | Op::Gate { x, .. } => vec![*x],
        Op::Concat { a, b } => vec![*a, *b],
        Op::Conv3 { x, skip, .. } | Op::Norm { x, skip, .. } => [Some(*x), *skip].into_iter().flatten().collect(),
        Op::SqueezeExcite { x, se, skip, .. } => vec![*x, *se, *skip],
        Op::Attention { qkv, bias, .. } => [Some(*qkv), *bias].into_iter().flatten().collect(),
        Op::PolicyAttention { q, k, .. } => vec![*q, *k],
    }
}

impl Backend for GpuBackend {
    fn info(&self) -> &NetInfo {
        &self.info
    }
    fn device(&self) -> String {
        self.adapter.clone()
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn preferred_batch(&self) -> usize {
        self.preferred_batch
    }
    fn profile(&self, batch: usize) -> Result<Vec<(String, f64)>> {
        GpuBackend::profile(self, batch)
    }
    fn evaluate(&self, batch: &[Planes]) -> Result<Evals> {
        ensure!(!batch.is_empty() && batch.len() <= self.max_batch, "batch of {} positions", batch.len());
        let slot = {
            let mut slots = self.slots.lock();
            loop {
                match slots.pop() {
                    Some(s) => break s,
                    None => self.slot_free.wait(&mut slots),
                }
            }
        };
        let result = self.run(&slot, batch);
        self.slots.lock().push(slot);
        self.slot_free.notify_one();
        result
    }
}
