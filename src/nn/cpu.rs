//! Plain f32 CPU execution of the network graph. Uses Apple's Accelerate framework (AMX) for
//! matrix products on macOS and `matrixmultiply` elsewhere; doubles as the reference for the GPU
//! backend in the tests and works on machines without a usable GPU.
use super::backend::{Backend, Evals, NetInfo, OUT_MLH, OUT_STRIDE, OUT_VALUE};
use super::encoder::Planes;
use super::graph::{Act, Graph, Op};
use crate::util::fast_pool;
use anyhow::Result;
use rayon::prelude::*;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub struct CpuBackend {
    graph: Graph,
    info: NetInfo,
}

pub fn activate(a: Act, x: f32) -> f32 {
    match a {
        Act::None => x,
        Act::Relu => x.max(0.0),
        Act::Relu2 => x.max(0.0) * x.max(0.0),
        Act::Mish => x * (if x > 20.0 { x } else { x.exp().ln_1p() }).tanh(),
        Act::Swish => x / (1.0 + (-x).exp()),
        Act::Selu => 1.050_701 * if x > 0.0 { x } else { 1.673_263_2 * (x.exp() - 1.0) },
    }
}

/// `out[m][n] = a[m][k] * w[n][k]`
fn matmul(a: &[f32], w: &[f32], k: usize, n: usize) -> Vec<f32> {
    let m = a.len() / k;
    assert_eq!(w.len(), n * k);
    let mut out = vec![0.0; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }
    #[cfg(target_os = "macos")]
    // SAFETY: `a`, `w` and `out` hold `m * k`, `n * k` and `m * n` contiguous f32s with positive
    // leading dimensions matching row-major `A (NoTrans) * W^T (Trans)`.
    unsafe {
        const ROW_MAJOR: i32 = 101;
        const NO_TRANS: i32 = 111;
        const TRANS: i32 = 112;
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            w.as_ptr(),
            k as i32,
            0.0,
            out.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: the slices cover exactly the m*k, k*n and m*n elements addressed by these strides.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            w.as_ptr(),
            1,
            k as isize,
            0.0,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    out
}

fn softmax(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::MIN, f32::max);
    v.iter_mut().for_each(|x| *x = (*x - max).exp());
    let sum: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= sum);
}

impl CpuBackend {
    pub fn new(graph: Graph, info: NetInfo) -> CpuBackend {
        CpuBackend { graph, info }
    }

    fn run(&self, p: &Planes) -> Vec<f32> {
        let g = &self.graph;
        let mut t: Vec<Vec<f32>> = Vec::with_capacity(g.nodes.len());
        for node in &g.nodes {
            let ch = node.shape.ch;
            let out = match &node.op {
                Op::Input => {
                    let mut v = vec![0.0; 64 * 112];
                    for (c, &m) in p.masks.iter().enumerate() {
                        let value = if c == 109 { p.rule50 } else { 1.0 };
                        for s in crate::chess::attacks::Bits(m) {
                            v[s as usize * 112 + c] = value;
                        }
                    }
                    v
                }
                Op::Slice { x } => t[*x].chunks(g.nodes[*x].shape.ch).flat_map(|r| r[..ch].iter().copied()).collect(),
                Op::Concat { a, b } => {
                    let (ca, cb) = (g.nodes[*a].shape.ch, g.nodes[*b].shape.ch);
                    t[*a].chunks(ca).zip(t[*b].chunks(cb)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect()
                }
                Op::Reshape { x } => t[*x].clone(),
                Op::Conv3 { x, w, b, act, skip } => {
                    let ci = g.nodes[*x].shape.ch;
                    let mut im = vec![0.0; 64 * ci * 9];
                    for s in 0..64i32 {
                        for k in 0..9i32 {
                            let (r, f) = (s / 8 + k / 3 - 1, s % 8 + k % 3 - 1);
                            if (0..8).contains(&r) && (0..8).contains(&f) {
                                for c in 0..ci {
                                    im[(s as usize * ci + c) * 9 + k as usize] = t[*x][(r * 8 + f) as usize * ci + c];
                                }
                            }
                        }
                    }
                    let mut o = matmul(&im, w, ci * 9, ch);
                    for (i, v) in o.iter_mut().enumerate() {
                        *v = activate(*act, *v + b[i % ch] + skip.map_or(0.0, |s| t[s][i]));
                    }
                    o
                }
                Op::Dense { x, w, b, act } => {
                    let mut o = matmul(&t[*x], w, g.nodes[*x].shape.ch, ch);
                    for (i, v) in o.iter_mut().enumerate() {
                        *v = activate(*act, *v + b[i % b.len()]);
                    }
                    o
                }
                Op::Pool { x } => {
                    let mut o = vec![0.0; ch];
                    t[*x].iter().enumerate().for_each(|(i, v)| o[i % ch] += v / 64.0);
                    o
                }
                Op::SqueezeExcite { x, se, skip, act } => {
                    let se = &t[*se];
                    let sig: Vec<f32> = se[..ch].iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                    let f = |(i, v): (usize, &f32)| activate(*act, v * sig[i % ch] + se[ch + i % ch] + t[*skip][i]);
                    t[*x].iter().enumerate().map(f).collect()
                }
                Op::Gate { x, mul, add } => {
                    t[*x].iter().zip(mul.iter().zip(add)).map(|(x, (m, a))| x * m + a).collect()
                }
                Op::Norm { x, skip, alpha, gamma, beta, eps } => {
                    let mut v: Vec<f32> = t[*x].iter().map(|x| x * alpha).collect();
                    if let Some(s) = skip {
                        v.iter_mut().zip(&t[*s]).for_each(|(a, b)| *a += b);
                    }
                    for r in v.chunks_mut(ch) {
                        let mean = r.iter().sum::<f32>() / ch as f32;
                        let var = r.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / ch as f32;
                        let inv = 1.0 / (var + eps).sqrt();
                        r.iter_mut().enumerate().for_each(|(i, x)| *x = (*x - mean) * inv * gamma[i] + beta[i]);
                    }
                    v
                }
                Op::Attention { qkv, bias, heads } => {
                    let d = ch / heads;
                    let scale = 1.0 / (d as f32).sqrt();
                    let mut o = vec![0.0; 64 * ch];
                    for h in 0..*heads {
                        for a in 0..64 {
                            // Queries, keys and values follow each other in every row.
                            let row = |part: usize, s: usize| &t[*qkv][(3 * s + part) * ch + h * d..][..d];
                            let qa = row(0, a);
                            let mut att: Vec<f32> = (0..64)
                                .map(|b| {
                                    let dot: f32 = qa.iter().zip(row(1, b)).map(|(x, y)| x * y).sum();
                                    dot * scale + bias.map_or(0.0, |t2| t[t2][h * 4096 + a * 64 + b])
                                })
                                .collect();
                            softmax(&mut att);
                            for (b, w) in att.iter().enumerate() {
                                for (i, x) in row(2, b).iter().enumerate() {
                                    o[a * ch + h * d + i] += w * x;
                                }
                            }
                        }
                    }
                    o
                }
                Op::PolicyAttention { q, k, promo } => {
                    let d = g.nodes[*q].shape.ch;
                    let mut o = matmul(&t[*q], &t[*k], d, 64);
                    o.iter_mut().for_each(|x| *x /= (d as f32).sqrt());
                    let offsets = matmul(&t[*k][56 * d..], promo, d, 4);
                    for from in 0..8 {
                        for to in 0..8 {
                            for p in 0..3 {
                                o.push(o[(48 + from) * 64 + 56 + to] + offsets[to * 4 + p] + offsets[to * 4 + 3]);
                            }
                        }
                    }
                    o
                }
            };
            debug_assert_eq!(out.len(), node.shape.rows * ch);
            t.push(out);
        }
        let mut out = vec![0.0; OUT_STRIDE];
        for (o, &i) in out.iter_mut().zip(&g.policy_map) {
            *o = t[g.policy][i as usize];
        }
        let v = &t[g.value];
        out[OUT_VALUE..OUT_VALUE + v.len()].copy_from_slice(v);
        if let Some(m) = g.moves_left {
            out[OUT_MLH] = t[m][0];
        }
        out
    }
}

impl Backend for CpuBackend {
    fn info(&self) -> &NetInfo {
        &self.info
    }
    fn device(&self) -> String {
        format!("CPU, {} threads", fast_pool().current_num_threads())
    }
    fn max_batch(&self) -> usize {
        256
    }
    fn preferred_batch(&self) -> usize {
        fast_pool().current_num_threads()
    }
    fn evaluate(&self, batch: &[Planes]) -> Result<Evals> {
        let rows: Vec<Vec<f32>> = fast_pool().install(|| batch.par_iter().map(|p| self.run(p)).collect());
        Ok(Evals::new(rows.concat(), self.graph.wdl))
    }
}
