//! GPU backend for NVIDIA GPUs. cuBLAS multiplies matrices on the tensor cores; everything else is
//! in `kernels.cu`, compiled for each network with NVRTC. The libraries are loaded at run time.
use super::backend::{Backend, BackendKind, BackendOptions, Evals, NetInfo, OUT_STRIDE};
use super::encoder::Planes;
use super::graph::{Act, Graph};
use super::lower::lower;
use super::shaders::{self as kernels, Bias};
use anyhow::{Context, Result, anyhow, ensure};
use cudarc::cublas::{self, CudaBlas, sys as blas};
use cudarc::driver::{self, CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice};
use cudarc::driver::{DevicePtr, PushKernelArg, sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode}};
use cudarc::nvrtc::{self, CompileError, CompileOptions};
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use std::sync::Arc;

/// Words per position in the input buffer: 112 bitboards, rule50 as f32, padding.
const IN_STRIDE: usize = 228;
const SLOTS: usize = 4;
/// Threads per block of the matmul kernel that replaces cuBLAS, and the rows each one computes.
const GEMM_BLOCK: (u32, u32) = (8, 8);
const GEMM_ROWS: usize = 4;

/// Refers to a buffer of the `Compiler`; memory is only allocated once the whole graph is known.
#[derive(Clone)]
pub struct Buffer(usize);

enum Contents {
    Uninit(usize),
    Data(Vec<u8>),
}

enum Work {
    /// Runs `[x, ceil(batch * rows / unit), z]` blocks of a kernel, with the first two swapped for
    /// one-dimensional kernels.
    Kernel { index: usize, buffers: Vec<usize>, block: (u32, u32), x: u32, unit: u32, z: u32, linear: bool },
    /// Matrix products `o = alpha * x * wᵀ` with cuBLAS, where `w` has `n` rows of `k`. `strides` are
    /// the distances between consecutive matrices in `w`, `x` and `o`.
    Product { w: usize, x: usize, o: usize, n: usize, k: usize, strides: [usize; 3], count: Count, alpha: f32 },
}

enum Count {
    /// This many products, each with all rows of the batch.
    Fixed(usize),
    /// A product for every position, with its own rows.
    PerPosition,
}

/// The bias and activation that a matrix product still lacks. The kernel that reads the product
/// next applies them if it can; otherwise a kernel of their own does.
struct Finish {
    bias: usize,
    kind: Bias,
    act: Act,
    c4: usize,
    rows: usize,
    label: String,
}

struct Dispatch {
    label: String,
    rows: usize,
    work: Work,
}

/// Collects the buffers, kernels and dispatches of a network.
pub struct Compiler {
    pub(super) f16: bool,
    pub(super) cap: usize,
    /// Working buffers that are free for reuse, with their sizes.
    pub(super) free: Vec<(u64, Buffer)>,
    pub(super) macs: f64,
    pub(super) label: String,
    cublas: bool,
    sm: i32,
    buffers: Vec<Contents>,
    /// Calls that start each kernel, see `kernels`, and their number of buffers.
    kernels: HashMap<(String, usize), usize>,
    dispatches: Vec<Dispatch>,
    /// Unfinished matrix products by buffer.
    unfinished: HashMap<usize, Finish>,
}

impl Compiler {
    /// Adds the bias to a matrix product and applies the activation, in place.
    fn finish(&mut self, buffer: usize) {
        if let Some(f) = self.unfinished.remove(&buffer) {
            let index = self.kernel(kernels::finish(self.f16, f.c4, f.kind, f.act), 2);
            let cols = if self.f16 && f.c4 % 2 == 0 { f.c4 / 2 } else { f.c4 };
            let bx = if cols <= 8 { 8 } else if cols <= 16 { 16 } else { 32 };
            let by = (256 / bx).min(8);
            let x = (cols as u32).div_ceil(bx);
            let work = Work::Kernel {
                index,
                buffers: vec![f.bias, buffer],
                block: (bx, by),
                x,
                unit: by,
                z: 1,
                linear: false,
            };
            self.dispatches.push(Dispatch { label: f.label, rows: f.rows, work });
        }
    }

    /// Prepares the buffers of a kernel, of which the last is the one it writes.
    fn settle(&mut self, bufs: &[&Buffer]) -> Vec<usize> {
        let (output, inputs) = bufs.split_last().expect("kernels have an output");
        for b in inputs {
            self.finish(b.0);
        }
        self.unfinished.remove(&output.0);
        bufs.iter().map(|b| b.0).collect()
    }

    /// What `x` still lacks, taken out so that the kernel reading it can apply it; see `fused`.
    fn unfinished(&mut self, x: &Buffer, usable: impl Fn(&Finish) -> bool) -> Option<Finish> {
        if self.unfinished.get(&x.0).is_some_and(usable) { self.unfinished.remove(&x.0) } else { None }
    }

    /// Puts back what `unfinished` took, for other readers of the same product.
    fn fused(&mut self, x: &Buffer, f: Option<Finish>) {
        if let Some(f) = f {
            self.unfinished.insert(x.0, f);
        }
    }

    fn push(&mut self, c: Contents) -> Buffer {
        self.buffers.push(c);
        Buffer(self.buffers.len() - 1)
    }

    pub(super) fn buffer(&mut self, size: u64) -> Buffer {
        self.push(Contents::Uninit(size as usize))
    }

    pub(super) fn storage(&mut self, bytes: &[u8]) -> Buffer {
        self.push(Contents::Data(bytes.to_vec()))
    }

    fn weights(&mut self, v: &[f32]) -> Buffer {
        if self.f16 {
            let bits: Vec<u16> = v.iter().map(|&x| half::f16::from_f32(x.clamp(-65504.0, 65504.0)).to_bits()).collect();
            self.storage(bytemuck::cast_slice(&bits))
        } else {
            self.storage(bytemuck::cast_slice(v))
        }
    }

    /// Weights laid out with every `ch`-sized row padded to a multiple of four.
    pub(super) fn padded(&mut self, v: &[f32], ch: usize) -> Buffer {
        let mut out = Vec::with_capacity(v.len() + 4);
        for r in v.chunks(ch) {
            out.extend_from_slice(r);
            out.resize(out.len().next_multiple_of(4), 0.0);
        }
        self.weights(&out)
    }

    /// A working buffer for `vecs` 4-vectors per position.
    pub(super) fn tensor(&mut self, vecs: usize) -> (u64, Buffer) {
        let size = (vecs * self.cap * 4 * if self.f16 { 2 } else { 4 }) as u64;
        let best = self.free.iter().enumerate().filter(|(_, (s, _))| *s >= size).min_by_key(|(_, (s, _))| *s);
        if let Some((i, _)) = best {
            return self.free.swap_remove(i);
        }
        (size, self.buffer(size))
    }

    fn kernel(&mut self, call: String, buffers: usize) -> usize {
        let next = self.kernels.len();
        *self.kernels.entry((call, buffers)).or_insert(next)
    }

    /// Adds a 2D dispatch over `cols` columns and `rows` rows per position.
    pub(super) fn grid(
        &mut self,
        call: String,
        bufs: &[&Buffer],
        cols: usize,
        block: (u32, u32),
        rows: usize,
        rows_per_item: usize,
    ) {
        self.grid3(call, bufs, cols, block, rows, rows_per_item, 1);
    }
    #[allow(clippy::too_many_arguments)]
    fn grid3(
        &mut self,
        call: String,
        bufs: &[&Buffer],
        cols: usize,
        mut block: (u32, u32),
        rows: usize,
        per: usize,
        z: usize,
    ) {
        // Widen the shared 8x8 blocks from `lower.rs` along channels so warps coalesce reads.
        if block == (8, 8) && per == 1 {
            let bx = if cols <= 8 { 8 } else if cols <= 16 { 16 } else { 32 };
            let by = (128 / bx).min(8);
            block = (bx, by);
        }
        let buffers = self.settle(bufs);
        let index = self.kernel(call, bufs.len());
        let work = Work::Kernel {
            index,
            buffers,
            block,
            x: (cols as u32).div_ceil(block.0),
            unit: block.1 * per as u32,
            z: z as u32,
            linear: false,
        };
        self.dispatches.push(Dispatch { label: self.label.clone(), rows, work });
    }
    /// Adds a 1D dispatch over `rows` items per position, `unit` to a block of `block_x` threads.
    fn line_block(&mut self, call: String, bufs: &[&Buffer], rows: usize, unit: u32, block_x: u32) {
        let buffers = self.settle(bufs);
        let index = self.kernel(call, bufs.len());
        let work = Work::Kernel { index, buffers, block: (block_x, 1), x: 1, unit, z: 1, linear: true };
        self.dispatches.push(Dispatch { label: self.label.clone(), rows, work });
    }
    /// Adds a 1D dispatch over `rows` items per position, `unit` to a block.
    pub(super) fn line(&mut self, call: String, bufs: &[&Buffer], rows: usize, unit: u32) {
        // Blocks that handle a single item share its work between 32 threads.
        self.line_block(call, bufs, rows, unit, if unit == 1 { 32 } else { unit });
    }

    /// `points` matrices of `w(point, out, in)` as `[point][out][in]`, padded to multiples of four.
    pub(super) fn gemm_weights(
        &mut self,
        points: usize,
        k: usize,
        n: usize,
        _rows: usize,
        w: impl Fn(usize, usize, usize) -> f32 + Sync,
    ) -> Buffer {
        use rayon::prelude::*;
        let (kp, np) = (k.next_multiple_of(4), n.next_multiple_of(4));
        let mut data = vec![0.0f32; points * np * kp];
        data.par_chunks_mut(kp).enumerate().filter(|(i, _)| i % np < n).for_each(|(i, row)| {
            for (j, v) in row[..k].iter_mut().enumerate() {
                *v = w(i / np, i % np, j);
            }
        });
        self.weights(&data)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(
        &mut self,
        x: &Buffer,
        w: &Buffer,
        b: Option<(&Buffer, Bias)>,
        o: &Buffer,
        points: usize,
        k: usize,
        n: usize,
        rows: usize,
        act: Act,
    ) {
        let (k4, n4) = (k.div_ceil(4), n.div_ceil(4));
        let cap = rows * self.cap;
        self.macs += (points * rows * k * n) as f64;
        self.label = format!(
            "matmul {rows}x{k}x{n}{}{}",
            if points > 1 { " x36" } else { "" },
            if self.cublas { "" } else { " (portable)" }
        );
        if self.cublas {
            self.finish(x.0);
            self.unfinished.remove(&o.0);
            let (k, n) = (4 * k4, 4 * n4);
            let strides = [n * k, cap * k, cap * n];
            let work = Work::Product { w: w.0, x: x.0, o: o.0, n, k, strides, count: Count::Fixed(points), alpha: 1.0 };
            self.dispatches.push(Dispatch { label: self.label.clone(), rows, work });
        } else {
            let call = kernels::gemm(self.f16, k4, n4, cap);
            self.grid3(call, &[x, w, o], n4, GEMM_BLOCK, rows, GEMM_ROWS, points);
        }
        if let Some((b, bias)) = b {
            let zero = matches!(&self.buffers[b.0], Contents::Data(d) if d.iter().all(|&x| x == 0));
            if !zero || act != Act::None {
                let label = self.label.clone();
                self.unfinished.insert(o.0, Finish { bias: b.0, kind: bias, act, c4: n4, rows, label });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn norm(
        &mut self,
        x: &Buffer,
        params: &Buffer,
        skip: Option<&Buffer>,
        o: &Buffer,
        rows: usize,
        c4: usize,
        alpha: f32,
        eps: f32,
    ) {
        let pre = self.unfinished(x, |_| true);
        let s = kernels::norm(self.f16, c4, skip.is_some(), pre.as_ref().map(|f| (f.kind, f.act)), alpha, eps);
        // Buffers the kernel does not use stand in for the missing ones.
        let bias = Buffer(pre.as_ref().map_or(params.0, |f| f.bias));
        // 8 warps (256 threads) per block, each warp normalizes one row.
        self.line_block(s, &[x, params, skip.unwrap_or(params), &bias, o], rows, 8, 256);
        self.fused(x, pre);
    }

    pub(super) fn attention(&mut self, qkv: &Buffer, bias: Option<&Buffer>, o: &Buffer, c4: usize, heads: usize) {
        let d4 = c4 / heads;
        // SM80+ Tensor Core FlashAttention for f16 heads whose width is a multiple of 16 (up to 64).
        if self.sm >= 80 && self.f16 && self.cublas && d4 % 4 == 0 && d4 <= 16 {
            let pre = self.unfinished(qkv, |f| f.act == Act::None && f.kind == Bias::Channel);
            let s = kernels::attention_mma(c4, heads, bias.is_some(), pre.is_some());
            let qkv_bias = Buffer(pre.as_ref().map_or(qkv.0, |f| f.bias));
            let buffers = self.settle(&[qkv, bias.unwrap_or(qkv), &qkv_bias, o]);
            let index = self.kernel(s, 4);
            let work = Work::Kernel {
                index,
                buffers,
                block: (128, 1),
                x: heads as u32,
                unit: 1,
                z: 1,
                linear: false,
            };
            self.dispatches.push(Dispatch { label: self.label.clone(), rows: 1, work });
            self.fused(qkv, pre);
            return;
        }
        // Wide heads do not fit in a block's shared memory.
        if kernels::attention_shared(c4, heads) > 32 << 10 {
            let s = kernels::attention_direct(self.f16, c4, heads);
            return match bias {
                Some(b) => self.grid(s, &[qkv, b, o], heads, (4, 16), 64, 1),
                None => self.grid(s, &[qkv, o], heads, (4, 16), 64, 1),
            };
        }
        let pre = self.unfinished(qkv, |f| f.act == Act::None && f.kind == Bias::Channel);
        let s = kernels::attention(self.f16, c4, heads, bias.is_some(), pre.is_some());
        let qkv_bias = Buffer(pre.as_ref().map_or(qkv.0, |f| f.bias));
        self.grid(s, &[qkv, bias.unwrap_or(qkv), &qkv_bias, o], heads, (1, 64), 64, 1);
        self.fused(qkv, pre);
    }

    pub(super) fn policy_attention(&mut self, q: &Buffer, k: &Buffer, promo: &Buffer, o: &Buffer, c4: usize) {
        if self.cublas {
            self.finish(q.0);
            self.finish(k.0);
            self.unfinished.remove(&o.0);
            let strides = [64 * 4 * c4, 64 * 4 * c4, 4 * 1072];
            let alpha = kernels::policy_scale(c4);
            let work =
                Work::Product { w: k.0, x: q.0, o: o.0, n: 64, k: 4 * c4, strides, count: Count::PerPosition, alpha };
            self.dispatches.push(Dispatch { label: self.label.clone(), rows: 64, work });
        } else {
            self.line(kernels::policy_moves(self.f16, c4), &[q, k, o], 1024, 64);
        }
        self.line_block(kernels::policy_promotions(self.f16, c4), &[q, k, promo, o], 1, 1, 64);
    }

    pub(super) fn output(
        &mut self,
        policy: &Buffer,
        value: &Buffer,
        mlh: Option<&Buffer>,
        map: &Buffer,
        out: &Buffer,
        policy4: usize,
    ) {
        let src = kernels::output(self.f16, policy4, OUT_STRIDE, mlh.is_some());
        let mut list = vec![policy, value, map];
        if let Some(m) = mlh {
            list.push(m);
        }
        list.push(out);
        self.grid(src, &list, OUT_STRIDE, (8, 8), 1, 1);
    }

    /// CUDA C for all kernels, named `k0`, `k1` and so on.
    fn source(&self) -> String {
        let mut s = String::from(kernels::SOURCE);
        for ((call, buffers), i) in &self.kernels {
            let names: Vec<String> = (0..*buffers).map(|b| format!("a{b}")).collect();
            let params: Vec<String> = names.iter().map(|n| format!("Ptr {n}")).collect();
            s += &format!(
                "extern \"C\" __global__ void k{i}({}) {{ {call}{}); }}\n",
                params.join(", "),
                names.join(", ")
            );
        }
        s
    }
}

/// Per-request buffers; several requests can be in flight while sharing the working tensors.
struct Slot {
    _input: CudaSlice<u32>,
    input_ptr: u64,
    _host_input: PinnedHostSlice<u32>,
    host_input_ptr: *mut u32,
    _host_output: PinnedHostSlice<f32>,
    host_output_ptr: *mut f32,
    done: CudaEvent,
}

// SAFETY: Slots are exclusively owned by one thread at a time while checked out of `GpuBackend::slots`.
unsafe impl Send for Slot {}

struct SendGraph(CudaGraph);

// SAFETY: `SendGraph` is stored inside `StreamState` behind `GpuBackend::stream` mutex, so every
// access and drop is externally serialized on the same CUDA context.
unsafe impl Send for SendGraph {}

struct StreamState {
    stream: Arc<CudaStream>,
    cublas: Option<CudaBlas>,
    /// Captured CUDA graphs for the network dispatches, keyed by batch size.
    graphs: HashMap<usize, SendGraph>,
    /// Number of times each batch size has run without a captured graph.
    seen: HashMap<usize, u32>,
}

pub struct GpuBackend {
    info: NetInfo,
    name: String,
    wdl: bool,
    f16: bool,
    small_net: bool,
    max_batch: usize,
    preferred_batch: usize,
    dispatches: Vec<Dispatch>,
    input_kernel: CudaFunction,
    kernels: Vec<CudaFunction>,
    _buffers: Vec<CudaSlice<u8>>,
    _workspace: Option<CudaSlice<u8>>,
    /// Device addresses of `buffers`.
    pointers: Vec<u64>,
    output: usize,
    slots: Mutex<Vec<Slot>>,
    slot_free: Condvar,
    ctx: Arc<CudaContext>,
    /// Held while submitting a batch, because batches share the working tensors and must not be
    /// interleaved in the stream. There is no `CudaBlas` if the library is not installed.
    stream: Mutex<StreamState>,
}

/// Number of NVIDIA GPUs; zero without a driver.
fn device_count() -> usize {
    // SAFETY: this only tries to load the driver library.
    if !unsafe { driver::sys::is_culib_present() } {
        return 0;
    }
    CudaContext::device_count().map_or(0, |n| n as usize)
}

/// Describes usable GPUs in the order `BackendOptions::gpu` refers to them.
pub fn devices() -> Vec<String> {
    let name = |i| -> Result<String> {
        let ctx = CudaContext::new(i)?;
        Ok(format!("{} (CUDA, {:.0} GB)", ctx.name()?, ctx.total_mem()? as f64 / (1u64 << 30) as f64))
    };
    (0..device_count()).map(|i| name(i).unwrap_or_else(|e| format!("unusable: {e}"))).collect()
}

impl GpuBackend {
    pub fn new(graph: Graph, info: NetInfo, opts: &BackendOptions) -> Result<GpuBackend> {
        let count = device_count();
        ensure!(
            count > 0,
            "no usable GPU found (CUDA needs an NVIDIA GPU and driver); the cpu backend works without one"
        );
        // CUDA lists the fastest GPU first.
        let index = opts.gpu.unwrap_or(0);
        ensure!(index < count, "there is no GPU number {index}");
        // SAFETY: these only try to load the libraries.
        let (has_nvrtc, has_cublas) = unsafe { (nvrtc::sys::is_culib_present(), blas::is_culib_present()) };
        ensure!(
            has_nvrtc,
            "the NVRTC library was not found; install the CUDA 13 toolkit and make sure it is on the library path"
        );
        let ctx = CudaContext::new(index)?;
        // SAFETY: all GPU work for this backend is serialized on a single stream and synchronized
        // with per-slot events; disabling cudarc's automatic event tracking avoids per-launch
        // overhead and is required for CUDA graph capture.
        unsafe { ctx.disable_event_tracking() };
        let (major, minor) = ctx.compute_capability()?;
        let stream = ctx.new_stream()?;

        let f16 = opts.kind != BackendKind::GpuF32;
        // Kernels handle up to 64 rows per block, even for tensors with one row per position.
        let cap = opts.max_batch.clamp(1, 4096).next_multiple_of(64);
        let mut c = Compiler {
            f16,
            cap,
            free: vec![],
            macs: 0.0,
            label: String::new(),
            cublas: has_cublas && opts.kind != BackendKind::GpuPortable,
            sm: major * 10 + minor,
            buffers: vec![],
            kernels: HashMap::new(),
            dispatches: vec![],
            unfinished: HashMap::new(),
        };
        let input_kernel = c.kernel(kernels::input(f16, IN_STRIDE), 2);
        let (tensors, output) = lower(&mut c, &graph);
        // The input kernel writes to the first buffer.
        debug_assert_eq!(tensors[0].0, 0);

        let compile_opts = CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{major}{minor}"), "--use_fast_math".into()],
            ..Default::default()
        };
        let ptx = nvrtc::compile_ptx_with_opts(c.source(), compile_opts).map_err(|e| match e {
            CompileError::CompileError { log, .. } => anyhow!("compiling kernels: {}", log.to_string_lossy()),
            e => anyhow!("compiling kernels: {e}"),
        })?;
        let module = ctx.load_module(ptx).context("loading kernels")?;
        let kernels =
            (0..c.kernels.len()).map(|i| module.load_function(&format!("k{i}"))).collect::<Result<Vec<_>, _>>()?;
        let (cublas, workspace) = if c.cublas {
            let blas_handle = CudaBlas::new(stream.clone())?;
            // Provide a 32 MiB workspace so cuBLAS can pick faster split-K / multi-stage kernels.
            const WORKSPACE_BYTES: usize = 32 << 20;
            // SAFETY: workspace lives as long as `GpuBackend` and is exclusively used by this handle.
            let ws = unsafe { stream.alloc::<u8>(WORKSPACE_BYTES) }.ok();
            if let Some(ref ws) = ws {
                let ptr = ws.device_ptr(&stream).0 as *mut std::ffi::c_void;
                let _ = unsafe { blas::cublasSetWorkspace_v2(*blas_handle.handle(), ptr, WORKSPACE_BYTES) };
            }
            if f16 {
                let _ = unsafe {
                    blas::cublasSetMathMode(*blas_handle.handle(), blas::cublasMath_t::CUBLAS_TENSOR_OP_MATH)
                };
            }
            (Some(blas_handle), ws)
        } else {
            (None, None)
        };

        let mut buffers = Vec::with_capacity(c.buffers.len());
        for (i, b) in c.buffers.iter().enumerate() {
            let mut slice = match b {
                // SAFETY: every tensor is written before it is read.
                Contents::Uninit(size) => unsafe { stream.alloc::<u8>(*size) },
                Contents::Data(d) => stream.clone_htod(d),
            }
            .context("allocating GPU memory")?;
            // Zero the input tensor once so padded bucket slots stay finite.
            if i == 0 {
                stream.memset_zeros(&mut slice).context("clearing input buffer")?;
            }
            buffers.push(slice);
        }
        let pointers = buffers.iter().map(|b| b.device_ptr(&stream).0).collect();
        let slots = (0..SLOTS)
            .map(|_| {
                // SAFETY: the host and device sides are written before they are read.
                unsafe {
                    let input = stream.alloc::<u32>(cap * IN_STRIDE)?;
                    let input_ptr = input.device_ptr(&stream).0;
                    let mut host_input = ctx.alloc_pinned(cap * IN_STRIDE)?;
                    let host_input_ptr = host_input.as_mut_ptr()?;
                    // Without flags, as reading write-combined memory is slow.
                    let mut host_output = ctx.alloc_pinned_with_flags(cap * OUT_STRIDE, 0)?;
                    let host_output_ptr = host_output.as_mut_ptr()?;
                    let done = ctx.new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
                    Ok(Slot {
                        _input: input,
                        input_ptr,
                        _host_input: host_input,
                        host_input_ptr,
                        _host_output: host_output,
                        host_output_ptr,
                        done,
                    })
                }
            })
            .collect::<Result<Vec<_>, driver::DriverError>>()?;
        stream.synchronize()?;

        // Small networks need large batches to keep the GPU busy; big ones already do with less.
        let preferred_batch = match c.macs {
            m if m < 1e8 => 256,
            m if m < 1e9 => 192,
            _ => 128,
        };
        Ok(GpuBackend {
            info,
            name: format!(
                "{} (CUDA, {}{})",
                ctx.name()?,
                if f16 { "f16" } else { "f32" },
                if has_cublas { "" } else { ", slow because cuBLAS was not found" }
            ),
            wdl: graph.wdl,
            f16,
            small_net: c.macs < 1e8,
            max_batch: cap,
            preferred_batch: preferred_batch.min(cap),
            dispatches: c.dispatches,
            input_kernel: kernels[input_kernel].clone(),
            kernels,
            _buffers: buffers,
            _workspace: workspace,
            pointers,
            output: output.0,
            slots: Mutex::new(slots),
            slot_free: Condvar::new(),
            ctx,
            stream: Mutex::new(StreamState {
                stream,
                cublas,
                graphs: HashMap::new(),
                seen: HashMap::new(),
            }),
        })
    }

    /// Launches one step for `n` positions.
    fn submit(&self, d: &Dispatch, n_positions: usize, stream: &CudaStream, cublas: Option<&CudaBlas>) -> Result<()> {
        let rows = n_positions * d.rows;
        match &d.work {
            Work::Kernel { index, buffers, block, x, unit, z, linear } => {
                let mut launch = stream.launch_builder(&self.kernels[*index]);
                for &b in buffers {
                    launch.arg(&self.pointers[b]);
                }
                let y = (rows as u32).div_ceil(*unit);
                let grid_dim = if *linear { (y, 1, 1) } else { (*x, y, *z) };
                let config = LaunchConfig { grid_dim, block_dim: (block.0, block.1, 1), shared_mem_bytes: 0 };
                // SAFETY: the kernels are generated for exactly these buffers, whose sizes derive
                // from the same constants. Launches round up to whole blocks: kernels with 64 or
                // fewer rows per block stay inside the tensors because the batch capacity is a
                // multiple of 64, and the others return early past the last row.
                unsafe { launch.launch(config) }?;
            }
            Work::Product { w, x, o, n, k, strides, count, alpha } => {
                let cublas = cublas.context("cuBLAS is not loaded")?;
                let (ty, compute, alpha, zero) = self.cublas_types(*alpha);
                let pointer = |b: usize| self.pointers[b] as *mut std::ffi::c_void;
                // cuBLAS matrices are stored by columns, so all of these are transposed.
                let (columns, count) = match count {
                    Count::Fixed(points) => (rows, *points),
                    Count::PerPosition => (d.rows, n_positions),
                };
                // SAFETY: the buffers hold that many matrices of these sizes, and the scalars are
                // read from the host before the call returns, which is cuBLAS's default.
                let algo = blas::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT;
                let status = unsafe {
                    if count == 1 {
                        blas::cublasGemmEx(
                            *cublas.handle(),
                            blas::cublasOperation_t::CUBLAS_OP_T,
                            blas::cublasOperation_t::CUBLAS_OP_N,
                            *n as i32,
                            columns as i32,
                            *k as i32,
                            (&raw const alpha).cast(),
                            pointer(*w),
                            ty,
                            *k as i32,
                            pointer(*x),
                            ty,
                            *k as i32,
                            (&raw const zero).cast(),
                            pointer(*o),
                            ty,
                            *n as i32,
                            compute,
                            algo,
                        )
                    } else {
                        blas::cublasGemmStridedBatchedEx(
                            *cublas.handle(),
                            blas::cublasOperation_t::CUBLAS_OP_T,
                            blas::cublasOperation_t::CUBLAS_OP_N,
                            *n as i32,
                            columns as i32,
                            *k as i32,
                            (&raw const alpha).cast(),
                            pointer(*w),
                            ty,
                            *k as i32,
                            strides[0] as i64,
                            pointer(*x),
                            ty,
                            *k as i32,
                            strides[1] as i64,
                            (&raw const zero).cast(),
                            pointer(*o),
                            ty,
                            *n as i32,
                            strides[2] as i64,
                            count as i32,
                            compute,
                            algo,
                        )
                    }
                };
                status.result().map_err(|cublas::result::CublasError(e)| anyhow!("cuBLAS error: {e:?}"))?;
            }
        }
        Ok(())
    }

    /// The data type, accumulator type and scalars `alpha` and zero for cuBLAS. 16-bit data is
    /// accumulated in 16 bits, as lc0 does, and the scalars have the type of the accumulator.
    fn cublas_types(&self, alpha: f32) -> (blas::cudaDataType, blas::cublasComputeType_t, [u8; 4], [u8; 4]) {
        if self.f16 {
            let h = |x: f32| {
                let b = half::f16::from_f32(x).to_bits().to_le_bytes();
                [b[0], b[1], 0, 0]
            };
            (blas::cudaDataType::CUDA_R_16F, blas::cublasComputeType_t::CUBLAS_COMPUTE_16F, h(alpha), h(0.0))
        } else {
            let f = f32::to_le_bytes;
            (blas::cudaDataType::CUDA_R_32F, blas::cublasComputeType_t::CUBLAS_COMPUTE_32F, f(alpha), f(0.0))
        }
    }

    /// Batch size used for graph execution. Small networks round up to a handful of bucket sizes
    /// so random MCTS batch sizes share captured graphs without triggering capture storms.
    fn graph_batch(&self, n: usize) -> usize {
        if !self.small_net {
            return n;
        }
        let b = match n {
            1 => 1,
            2..=8 => 8,
            9..=16 => 16,
            17..=32 => 32,
            33..=48 => 48,
            49..=64 => 64,
            65..=128 => n.next_multiple_of(16),
            129..=256 => n.next_multiple_of(32),
            _ => n.next_multiple_of(64),
        };
        b.min(self.max_batch)
    }

    fn run(&self, slot: &mut Slot, batch: &[Planes]) -> Result<Evals> {
        let n = batch.len();
        let gn = self.graph_batch(n);
        // SAFETY: `slot` is exclusively checked out and sized for `self.max_batch >= n`.
        let words = unsafe { std::slice::from_raw_parts_mut(slot.host_input_ptr, n * IN_STRIDE) };
        for (w, p) in words.chunks_mut(IN_STRIDE).zip(batch) {
            for (i, m) in p.masks.iter().enumerate() {
                w[2 * i] = *m as u32;
                w[2 * i + 1] = (*m >> 32) as u32;
            }
            w[224] = p.rule50.to_bits();
        }
        let out_slice = unsafe { std::slice::from_raw_parts_mut(slot.host_output_ptr, n * OUT_STRIDE) };
        {
            let mut state = self.stream.lock();
            self.ctx.bind_to_thread()?;
            // SAFETY: the slot belongs to this request until `slot.done` completes below.
            unsafe {
                driver::result::memcpy_htod_async(slot.input_ptr, words, state.stream.cu_stream())?;
                state
                    .stream
                    .launch_builder(&self.input_kernel)
                    .arg(&slot.input_ptr)
                    .arg(&self.pointers[0])
                    .launch(LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 })?;
            }
            if let Some(graph) = state.graphs.get(&gn) {
                graph.0.launch()?;
            } else {
                let count = state.seen.entry(gn).or_insert(0);
                *count += 1;
                // Capture after one warmup run so cuBLAS has initialized all per-shape state.
                // For large networks, avoid capturing rare one-off intermediate batch sizes.
                let hot = self.small_net || gn == 1 || gn == self.preferred_batch || gn % 16 == 0 || *count >= 8;
                let capture = *count >= 2 && hot && state.graphs.len() < 32;
                if capture
                    && state.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).is_ok()
                {
                    let mut ok = true;
                    for d in &self.dispatches {
                        if self.submit(d, gn, &state.stream, state.cublas.as_ref()).is_err() {
                            ok = false;
                            break;
                        }
                    }
                    let captured = state.stream.end_capture(CUgraphInstantiate_flags(0));
                    if ok && let Ok(Some(graph)) = captured {
                        graph.launch()?;
                        state.graphs.insert(gn, SendGraph(graph));
                    } else {
                        for d in &self.dispatches {
                            self.submit(d, gn, &state.stream, state.cublas.as_ref())?;
                        }
                    }
                } else {
                    for d in &self.dispatches {
                        self.submit(d, gn, &state.stream, state.cublas.as_ref())?;
                    }
                }
            }
            // SAFETY: the output kernel writes plain floats into `self.pointers[self.output]`.
            unsafe {
                driver::result::memcpy_dtoh_async(out_slice, self.pointers[self.output], state.stream.cu_stream())?;
            }
            slot.done.record(&state.stream)?;
        }
        slot.done.synchronize()?;
        let data = out_slice.to_vec();
        self.ctx.check_err()?;
        Ok(Evals::new(data, self.wdl))
    }
}

impl Backend for GpuBackend {
    fn info(&self) -> &NetInfo {
        &self.info
    }
    fn device(&self) -> String {
        self.name.clone()
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn preferred_batch(&self) -> usize {
        self.preferred_batch
    }
    /// GPU milliseconds spent in each kind of operation.
    fn profile(&self, batch: usize) -> Result<Vec<(String, f64)>> {
        let n = batch.clamp(1, self.max_batch);
        let guard = self.stream.lock();
        let (stream, cublas) = (&guard.stream, &guard.cublas);
        self.ctx.bind_to_thread()?;
        let mark = || stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT));
        let mut events = vec![mark()?];
        for d in &self.dispatches {
            self.submit(d, n, stream, cublas.as_ref())?;
            events.push(mark()?);
        }
        let mut totals: Vec<(String, f64)> = vec![];
        for (e, d) in events.windows(2).zip(&self.dispatches) {
            let ms = e[0].elapsed_ms(&e[1])? as f64;
            match totals.iter_mut().find(|(l, _)| *l == d.label) {
                Some(t) => t.1 += ms,
                None => totals.push((d.label.clone(), ms)),
            }
        }
        Ok(totals)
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
