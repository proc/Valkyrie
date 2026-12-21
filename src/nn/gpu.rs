//! GPU backend for macOS, built on wgpu compute shaders. Other systems use `cuda.rs`.
use super::backend::{Backend, BackendKind, BackendOptions, Evals, NetInfo, OUT_STRIDE};
use super::encoder::Planes;
use super::graph::{Act, Graph};
use super::lower::lower;
use super::shaders::{self, Bias, CoopTile, GEMM_WG, TILE_ROWS};
use anyhow::{Context, Result, anyhow, ensure};
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

/// Words per position in the input buffer: 112 bitboards, rule50 as f32, padding.
const IN_STRIDE: usize = 228;
const SLOTS: usize = 4;

pub type Buffer = wgpu::Buffer;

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
/// On Apple Silicon unified memory (`MAPPABLE_PRIMARY_BUFFERS`), `input` and `staging` are bound
/// directly to the input/output compute shaders with zero intermediate blit copies.
struct Slot {
    input: wgpu::Buffer,
    input_mapped: bool,
    host_input: Vec<u32>,
    bind: wgpu::BindGroup,
    staging: wgpu::Buffer,
    output_bind: Option<wgpu::BindGroup>,
}

pub struct GpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: NetInfo,
    adapter: String,
    wdl: bool,
    mappable: bool,
    max_batch: usize,
    preferred_batch: usize,
    input_pipeline: wgpu::ComputePipeline,
    output_pipeline: Option<(wgpu::ComputePipeline, u32)>,
    dispatches: Vec<Dispatch>,
    output: wgpu::Buffer,
    slots: Mutex<Vec<Slot>>,
    slot_free: Condvar,
    failure: std::sync::Arc<Mutex<Option<String>>>,
}

/// Describes usable GPUs in the order `BackendOptions::gpu` refers to them.
pub fn devices() -> Vec<String> {
    let describe = |i: wgpu::AdapterInfo| format!("{} ({:?}, {:?})", i.name, i.backend, i.device_type);
    adapters().iter().map(|a| describe(a.get_info())).collect()
}

fn adapters() -> Vec<wgpu::Adapter> {
    pollster::block_on(instance().enumerate_adapters(wgpu::Backends::PRIMARY))
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

pub struct Compiler<'a> {
    device: &'a wgpu::Device,
    pub(super) f16: bool,
    /// Use 8x8 subgroup matrices for matmuls and attention whose shape allows it.
    coop: bool,
    subgroup: bool,
    pub(super) cap: usize,
    pipelines: HashMap<String, wgpu::ComputePipeline>,
    dispatches: Vec<Dispatch>,
    /// Working buffers that are free for reuse, with their sizes.
    pub(super) free: Vec<(u64, wgpu::Buffer)>,
    pub(super) macs: f64,
    pub(super) label: String,
    output_inputs: Vec<wgpu::Buffer>,
}

impl Compiler<'_> {
    fn elem(&self) -> usize {
        if self.f16 { 2 } else { 4 }
    }

    pub(super) fn storage(&self, bytes: &[u8]) -> wgpu::Buffer {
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
    pub(super) fn padded(&self, v: &[f32], ch: usize) -> wgpu::Buffer {
        let mut out = Vec::with_capacity(v.len() + 4);
        for r in v.chunks(ch) {
            out.extend_from_slice(r);
            out.resize(out.len().next_multiple_of(4), 0.0);
        }
        self.weights(&out)
    }

    /// A working buffer for `vecs` 4-vectors per position.
    pub(super) fn tensor(&mut self, vecs: usize) -> (u64, wgpu::Buffer) {
        let size = (vecs * self.cap * 4 * self.elem()) as u64;
        let best = self.free.iter().enumerate().filter(|(_, (s, _))| *s >= size).min_by_key(|(_, (s, _))| *s);
        if let Some((i, _)) = best {
            return self.free.swap_remove(i);
        }
        (size, self.buffer(size))
    }

    pub(super) fn buffer(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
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
    pub(super) fn grid(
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
    pub(super) fn line(&mut self, src: String, bufs: &[&wgpu::Buffer], rows: usize, wg: u32) {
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

    /// Tile plan for the cooperative matmul, if it applies.
    fn coop_tile(&self, points: usize, k: usize, n: usize, rows: usize) -> Option<CoopTile> {
        shaders::coop_tile(self.f16, points, k, n, rows).filter(|_| self.coop)
    }

    /// `points` matrices of `w(point, out, in)` in the block layout the matmul shader expects.
    pub(super) fn gemm_weights(
        &self,
        points: usize,
        k: usize,
        n: usize,
        rows: usize,
        w: impl Fn(usize, usize, usize) -> f32 + Sync,
    ) -> wgpu::Buffer {
        use rayon::prelude::*;
        if let Some(tile) = self.coop_tile(points, k, n, rows) {
            let mut data = vec![0.0f32; points * k * n];
            let (width, panels) = (8 * tile.tc, n / (8 * tile.tc));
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
    pub(super) fn gemm(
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
            if self.coop_tile(points, k, n, rows).is_some() { "" } else { " (portable)" }
        );
        const BLOCK: usize = 1024;
        let block = (points == 1 && n > BLOCK && n % BLOCK == 0).then_some(BLOCK);
        let (width, depth) = block.map_or((n, points), |b| (b, n / b));
        let (src, cols, wg, tile_rows) = if let Some(tile) = self.coop_tile(points, k, n, rows) {
            let src = shaders::gemm_coop(self.f16, k, n, rows * self.cap, tile, block, bias, act);
            (src, width / (8 * tile.tc), (1, 1), 8 * tile.tr)
        } else {
            let src = shaders::gemm(self.f16, k4, n4, rows * self.cap, block, bias, act);
            (src, width.div_ceil(4), GEMM_WG, TILE_ROWS)
        };
        let bufs: Vec<&wgpu::Buffer> = [Some(x), Some(w), b.map(|b| b.0), Some(o)].into_iter().flatten().collect();
        self.grid3(src, &bufs, cols, wg, rows, tile_rows, depth);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn norm(
        &mut self,
        x: &wgpu::Buffer,
        params: &wgpu::Buffer,
        skip: Option<&wgpu::Buffer>,
        o: &wgpu::Buffer,
        rows: usize,
        c4: usize,
        alpha: f32,
        eps: f32,
    ) {
        let s = shaders::norm(self.f16, c4, skip.is_some(), alpha, eps, self.subgroup);
        match skip {
            Some(k) => self.line(s, &[x, params, k, o], rows, 1),
            None => self.line(s, &[x, params, o], rows, 1),
        }
    }

    pub(super) fn attention(
        &mut self,
        qkv: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        o: &wgpu::Buffer,
        c4: usize,
        heads: usize,
    ) {
        let d4 = c4 / heads;
        let bufs: Vec<&wgpu::Buffer> = [Some(qkv), bias, Some(o)].into_iter().flatten().collect();
        if self.coop && d4 % 2 == 0 && d4 <= 8 {
            let s = shaders::attention_coop(self.f16, c4, heads, bias.is_some());
            self.grid(s, &bufs, heads, (1, 1), 1, 1);
        } else {
            let s = shaders::attention(self.f16, c4, heads, bias.is_some());
            self.grid(s, &bufs, heads, (4, 16), 64, 1);
        }
    }

    pub(super) fn policy_attention(
        &mut self,
        q: &wgpu::Buffer,
        k: &wgpu::Buffer,
        promo: &wgpu::Buffer,
        o: &wgpu::Buffer,
        c4: usize,
    ) {
        self.line(shaders::policy_attention(self.f16, c4), &[q, k, promo, o], 1072, 64);
    }

    pub(super) fn output(
        &mut self,
        policy: &wgpu::Buffer,
        value: &wgpu::Buffer,
        mlh: Option<&wgpu::Buffer>,
        map: &wgpu::Buffer,
        out: &wgpu::Buffer,
        policy4: usize,
    ) {
        let src = shaders::output(self.f16, policy4, OUT_STRIDE, mlh.is_some());
        let mut inputs = vec![policy.clone(), value.clone(), map.clone()];
        if let Some(m) = mlh {
            inputs.push(m.clone());
        }
        let mut refs: Vec<&wgpu::Buffer> = inputs.iter().collect();
        refs.push(out);
        self.grid(src, &refs, OUT_STRIDE, (8, 8), 1, 1);
        self.output_inputs = inputs;
    }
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
        let subgroup = adapter.features().contains(wgpu::Features::SUBGROUP);
        let mappable = adapter.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let mut features = wgpu::Features::empty();
        features.set(wgpu::Features::SHADER_F16, f16);
        features.set(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX, coop);
        features.set(wgpu::Features::SUBGROUP, subgroup);
        features.set(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS, mappable);
        features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("valkyrie"),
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
            subgroup,
            cap,
            pipelines: HashMap::new(),
            dispatches: vec![],
            free: vec![],
            macs: 0.0,
            label: String::new(),
            output_inputs: vec![],
        };

        let input_pipeline = c.pipeline(shaders::input(f16, IN_STRIDE));
        let (tensors, output) = lower(&mut c, &graph);
        let output_dispatch = c.dispatches.last().expect("graph has an output dispatch");
        let output_pipeline = mappable.then(|| (output_dispatch.pipeline.clone(), output_dispatch.x));
        let slots = (0..SLOTS)
            .map(|_| {
                let input = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (cap * IN_STRIDE * 4) as u64,
                    usage: if mappable {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE
                    } else {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                    },
                    mapped_at_creation: mappable,
                });
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (cap * OUT_STRIDE * 4) as u64,
                    usage: if mappable {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ
                    } else {
                        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST
                    },
                    mapped_at_creation: false,
                });
                let output_bind = output_pipeline.as_ref().map(|(pipe, _)| {
                    let mut bufs: Vec<&wgpu::Buffer> = c.output_inputs.iter().collect();
                    bufs.push(&staging);
                    c.bind(pipe, &bufs)
                });
                Slot {
                    bind: c.bind(&input_pipeline, &[&input, &tensors[0]]),
                    input,
                    input_mapped: mappable,
                    host_input: vec![0; cap * IN_STRIDE],
                    staging,
                    output_bind,
                }
            })
            .collect();
        let dispatches = std::mem::take(&mut c.dispatches);
        // Small networks need large batches to keep the GPU busy; large transformers saturate
        // Apple Silicon GPUs by 64 positions without inflating MCTS batch latency.
        let preferred_batch = match c.macs {
            m if m < 1e8 => 256,
            m if m < 1e9 => 128,
            _ => 64,
        };
        drop(c);
        let a = adapter.get_info();
        let backend = GpuBackend {
            queue,
            info,
            adapter: format!("{} ({:?}, {})", a.name, a.backend, if f16 { "f16" } else { "f32" }),
            wdl: graph.wdl,
            mappable,
            max_batch: cap,
            preferred_batch: preferred_batch.min(cap),
            input_pipeline,
            output_pipeline,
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

    fn encode_inputs(words: &mut [u32], batch: &[Planes]) {
        for (w, p) in words.chunks_mut(IN_STRIDE).zip(batch) {
            for (i, &m) in p.masks.iter().enumerate() {
                w[2 * i] = m as u32;
                w[2 * i + 1] = (m >> 32) as u32;
            }
            w[224] = p.rule50.to_bits();
            w[225..IN_STRIDE].fill(0);
        }
    }

    fn run(&self, slot: &mut Slot, batch: &[Planes]) -> Result<Evals> {
        let words = &mut slot.host_input[..batch.len() * IN_STRIDE];
        Self::encode_inputs(words, batch);
        let in_bytes = (words.len() * 4) as u64;
        if self.mappable {
            if !slot.input_mapped {
                let (tx, rx) = std::sync::mpsc::channel();
                slot.input.slice(..).map_async(wgpu::MapMode::Write, move |r| drop(tx.send(r)));
                self.device.poll(wgpu::PollType::wait_indefinitely())?;
                rx.recv().context("GPU device lost")??;
                slot.input_mapped = true;
            }
            slot.input.slice(..in_bytes).get_mapped_range_mut()?.copy_from_slice(bytemuck::cast_slice(words));
            slot.input.unmap();
            slot.input_mapped = false;
        } else {
            self.queue.write_buffer(&slot.input, 0, bytemuck::cast_slice(words));
        }

        let n = batch.len() as u32;
        let bytes = (batch.len() * OUT_STRIDE * 4) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.input_pipeline);
            pass.set_bind_group(0, &slot.bind, &[]);
            pass.dispatch_workgroups(n, 1, 1);
            if let (Some((out_pipe, out_x)), Some(out_bind)) = (&self.output_pipeline, &slot.output_bind) {
                for d in &self.dispatches[..self.dispatches.len() - 1] {
                    d.record(&mut pass, n);
                }
                pass.set_pipeline(out_pipe);
                pass.set_bind_group(0, out_bind, &[]);
                pass.dispatch_workgroups(*out_x, n.div_ceil(8), 1);
            } else {
                for d in &self.dispatches {
                    d.record(&mut pass, n);
                }
            }
        }
        if !self.mappable {
            enc.copy_buffer_to_buffer(&self.output, 0, &slot.staging, 0, bytes);
        }
        let index = self.queue.submit([enc.finish()]);
        let view = slot.staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        view.map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r)));
        let in_rx = self.mappable.then(|| {
            let (itx, irx) = std::sync::mpsc::channel();
            slot.input.slice(..).map_async(wgpu::MapMode::Write, move |r| drop(itx.send(r)));
            irx
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None })?;
        // Another thread's poll may be the one that runs the callback, so wait for it here.
        let mapped = rx.recv().context("GPU device lost")?;
        if let Some(irx) = in_rx {
            slot.input_mapped = irx.recv().is_ok_and(|r| r.is_ok());
        }
        self.check()?;
        mapped?;
        let data = bytemuck::pod_collect_to_vec(&view.get_mapped_range()?);
        slot.staging.unmap();
        Ok(Evals::new(data, self.wdl))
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
        let mut slot = {
            let mut slots = self.slots.lock();
            loop {
                match slots.pop() {
                    Some(s) => break s,
                    None => self.slot_free.wait(&mut slots),
                }
            }
        };
        let result = self.run(&mut slot, batch);
        self.slots.lock().push(slot);
        self.slot_free.notify_one();
        result
    }
}
