//! GPU backend for NVIDIA GPUs. cuBLAS multiplies matrices on the tensor cores; everything else is
//! in `kernels.cu`, compiled for each network with NVRTC. The libraries are loaded at run time.
use super::backend::{Backend, BackendKind, BackendOptions, Evals, NetInfo, OUT_STRIDE};
use super::encoder::Planes;
use super::graph::{Act, Graph};
use super::lower::lower;
use super::shaders::{self as kernels, Bias};
use anyhow::{Context, Result, anyhow, ensure};
use cudarc::cublas::{self, CudaBlas, sys as blas};
use cudarc::driver::{self, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice};
use cudarc::driver::{DevicePtr, PushKernelArg, sys::CUevent_flags};
use cudarc::nvrtc::{self, CompileError};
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
    /// `points` matrix products `o = x * w` with cuBLAS. `k` and `n` include padding.
    Product { x: usize, w: usize, o: usize, points: usize, k: usize, n: usize, cap: usize },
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
    buffers: Vec<Contents>,
    /// Calls that start each kernel, see `kernels`, and their number of buffers.
    kernels: HashMap<(String, usize), usize>,
    dispatches: Vec<Dispatch>,
}

impl Compiler {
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
        block: (u32, u32),
        rows: usize,
        per: usize,
        z: usize,
    ) {
        let index = self.kernel(call, bufs.len());
        let work = Work::Kernel {
            index,
            buffers: bufs.iter().map(|b| b.0).collect(),
            block,
            x: (cols as u32).div_ceil(block.0),
            unit: block.1 * per as u32,
            z: z as u32,
            linear: false,
        };
        self.dispatches.push(Dispatch { label: self.label.clone(), rows, work });
    }
    /// Adds a 1D dispatch over `rows` items per position, `unit` to a block.
    pub(super) fn line(&mut self, call: String, bufs: &[&Buffer], rows: usize, unit: u32) {
        let index = self.kernel(call, bufs.len());
        let buffers = bufs.iter().map(|b| b.0).collect();
        // Blocks that handle a single item share its work between 32 threads.
        let block = (if unit == 1 { 32 } else { unit }, 1);
        let work = Work::Kernel { index, buffers, block, x: 1, unit, z: 1, linear: true };
        self.dispatches.push(Dispatch { label: self.label.clone(), rows, work });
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
            let work = Work::Product { x: x.0, w: w.0, o: o.0, points, k: 4 * k4, n: 4 * n4, cap };
            self.dispatches.push(Dispatch { label: self.label.clone(), rows, work });
        } else {
            let call = kernels::gemm(self.f16, k4, n4, cap);
            self.grid3(call, &[x, w, o], n4, GEMM_BLOCK, rows, GEMM_ROWS, points);
        }
        if let Some((b, bias)) = b {
            let zero = matches!(&self.buffers[b.0], Contents::Data(d) if d.iter().all(|&x| x == 0));
            if !zero || act != Act::None {
                self.grid(kernels::finish(self.f16, n4, bias, act), &[b, o], n4, (8, 8), rows, 1);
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
        let s = kernels::norm(self.f16, c4, skip.is_some(), alpha, eps);
        match skip {
            Some(k) => self.line(s, &[x, params, k, o], rows, 1),
            None => self.line(s, &[x, params, o], rows, 1),
        }
    }

    pub(super) fn attention(&mut self, qkv: &Buffer, bias: Option<&Buffer>, o: &Buffer, c4: usize, heads: usize) {
        let s = kernels::attention(self.f16, c4, heads, bias.is_some());
        match bias {
            Some(b) => self.grid(s, &[qkv, b, o], heads, (4, 16), 64, 1),
            None => self.grid(s, &[qkv, o], heads, (4, 16), 64, 1),
        }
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
    input: CudaSlice<u32>,
    input_ptr: u64,
    host_input: PinnedHostSlice<u32>,
    host_output: PinnedHostSlice<f32>,
}

pub struct GpuBackend {
    info: NetInfo,
    name: String,
    wdl: bool,
    f16: bool,
    max_batch: usize,
    preferred_batch: usize,
    dispatches: Vec<Dispatch>,
    input_kernel: CudaFunction,
    kernels: Vec<CudaFunction>,
    buffers: Vec<CudaSlice<u8>>,
    /// Device addresses of `buffers`.
    pointers: Vec<u64>,
    output: usize,
    slots: Mutex<Vec<Slot>>,
    slot_free: Condvar,
    ctx: Arc<CudaContext>,
    /// Held while submitting a batch, because batches share the working tensors and must not be
    /// interleaved in the stream. There is no `CudaBlas` if the library is not installed.
    stream: Mutex<(Arc<CudaStream>, Option<CudaBlas>)>,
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
            buffers: vec![],
            kernels: HashMap::new(),
            dispatches: vec![],
        };
        let input_kernel = c.kernel(kernels::input(f16, IN_STRIDE), 2);
        let (tensors, output) = lower(&mut c, &graph);
        // The input kernel writes to the first buffer.
        debug_assert_eq!(tensors[0].0, 0);

        let ptx = nvrtc::compile_ptx(c.source()).map_err(|e| match e {
            CompileError::CompileError { log, .. } => anyhow!("compiling kernels: {}", log.to_string_lossy()),
            e => anyhow!("compiling kernels: {e}"),
        })?;
        let module = ctx.load_module(ptx).context("loading kernels")?;
        let kernels =
            (0..c.kernels.len()).map(|i| module.load_function(&format!("k{i}"))).collect::<Result<Vec<_>, _>>()?;
        let cublas = if c.cublas { Some(CudaBlas::new(stream.clone())?) } else { None };

        let mut buffers = Vec::with_capacity(c.buffers.len());
        for b in c.buffers {
            buffers.push(
                match b {
                    // SAFETY: every tensor is written before it is read.
                    Contents::Uninit(size) => unsafe { stream.alloc::<u8>(size) },
                    Contents::Data(d) => stream.clone_htod(&d),
                }
                .context("allocating GPU memory")?,
            );
        }
        let pointers = buffers.iter().map(|b| b.device_ptr(&stream).0).collect();
        let slots = (0..SLOTS)
            .map(|_| {
                // SAFETY: the host and device sides are written before they are read.
                unsafe {
                    let input = stream.alloc::<u32>(cap * IN_STRIDE)?;
                    let input_ptr = input.device_ptr(&stream).0;
                    Ok(Slot {
                        input,
                        input_ptr,
                        host_input: ctx.alloc_pinned(cap * IN_STRIDE)?,
                        // Without flags, as reading write-combined memory is slow.
                        host_output: ctx.alloc_pinned_with_flags(cap * OUT_STRIDE, 0)?,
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
            max_batch: cap,
            preferred_batch: preferred_batch.min(cap),
            dispatches: c.dispatches,
            input_kernel: kernels[input_kernel].clone(),
            kernels,
            buffers,
            pointers,
            output: output.0,
            slots: Mutex::new(slots),
            slot_free: Condvar::new(),
            ctx,
            stream: Mutex::new((stream, cublas)),
        })
    }

    /// Launches one step for `n` positions.
    fn submit(&self, d: &Dispatch, n: usize, stream: &CudaStream, cublas: Option<&CudaBlas>) -> Result<()> {
        let rows = n * d.rows;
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
            Work::Product { x, w, o, points, k, n, cap } => {
                let cublas = cublas.context("cuBLAS is not loaded")?;
                let ty = if self.f16 { blas::cudaDataType::CUDA_R_16F } else { blas::cudaDataType::CUDA_R_32F };
                let (one, zero) = (1.0f32, 0.0f32);
                let pointer = |b: usize| self.pointers[b] as *mut std::ffi::c_void;
                // cuBLAS matrices are stored by columns, so all of these are transposed.
                // SAFETY: the buffers hold `points` matrices of these sizes, and the scalars are
                // read from the host before the call returns, which is cuBLAS's default.
                let status = unsafe {
                    blas::cublasGemmStridedBatchedEx(
                        *cublas.handle(),
                        blas::cublasOperation_t::CUBLAS_OP_T,
                        blas::cublasOperation_t::CUBLAS_OP_N,
                        *n as i32,
                        rows as i32,
                        *k as i32,
                        (&raw const one).cast(),
                        pointer(*w),
                        ty,
                        *k as i32,
                        (n * k) as i64,
                        pointer(*x),
                        ty,
                        *k as i32,
                        (cap * k) as i64,
                        (&raw const zero).cast(),
                        pointer(*o),
                        ty,
                        *n as i32,
                        (cap * n) as i64,
                        *points as i32,
                        blas::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        blas::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
                    )
                };
                status.result().map_err(|cublas::result::CublasError(e)| anyhow!("cuBLAS error: {e:?}"))?;
            }
        }
        Ok(())
    }

    fn run(&self, slot: &mut Slot, batch: &[Planes]) -> Result<Evals> {
        let n = batch.len();
        let words = &mut slot.host_input.as_mut_slice()?[..n * IN_STRIDE];
        for (w, p) in words.chunks_mut(IN_STRIDE).zip(batch) {
            for (i, m) in p.masks.iter().enumerate() {
                w[2 * i] = *m as u32;
                w[2 * i + 1] = (*m >> 32) as u32;
            }
            w[224] = p.rule50.to_bits();
        }
        {
            let guard = self.stream.lock();
            let (stream, cublas) = &*guard;
            self.ctx.bind_to_thread()?;
            // SAFETY: the slot belongs to this request until the results below have arrived, which
            // is after the copy and the kernel have finished.
            unsafe {
                driver::result::memcpy_htod_async(slot.input_ptr, words, stream.cu_stream())?;
                stream
                    .launch_builder(&self.input_kernel)
                    .arg(&slot.input)
                    .arg(&self.pointers[0])
                    .launch(LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 })?;
            }
            for d in &self.dispatches {
                self.submit(d, n, stream, cublas.as_ref())?;
            }
            // SAFETY: the output kernel writes plain floats.
            let output = unsafe { self.buffers[self.output].transmute::<f32>(n * OUT_STRIDE) };
            stream.memcpy_dtoh(&output.context("output buffer too small")?, &mut slot.host_output)?;
        }
        // This waits for the copy.
        let data = slot.host_output.as_slice()?[..n * OUT_STRIDE].to_vec();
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
        let (stream, cublas) = &*guard;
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
