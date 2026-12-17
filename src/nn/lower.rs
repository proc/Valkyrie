//! Turns an operator graph into the buffers and kernel launches of the platform's GPU backend.
use super::backend::OUT_STRIDE;
use super::gpu::{Buffer, Compiler};
use super::graph::{Act, Graph, Op, T};
use super::shaders::{self, Bias};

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

/// Emits the dispatches for the whole graph. Returns the tensor buffers and the output buffer.
pub fn lower(c: &mut Compiler, g: &Graph) -> (Vec<Buffer>, Buffer) {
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
    // Every request's input kernel writes to this one, so it must stay distinct.
    last_use[0] = usize::MAX;

    let f16 = c.f16;
    let cap = c.cap;
    let mut bufs: Vec<(u64, Buffer)> = Vec::new();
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
                    c.grid(shaders::unfold(f16, ci.div_ceil(4)), &[&bufs[*x].1, &tmp.1], ci.div_ceil(4), (8, 8), 64, 1);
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
    let out = c.buffer((cap * OUT_STRIDE * 4) as u64);
    let p = &g.nodes[g.policy].shape;
    let src = shaders::output(f16, p.rows * p.ch.div_ceil(4), OUT_STRIDE, g.moves_left.is_some());
    let mut list = vec![&bufs[g.policy].1, &bufs[g.value].1, &map];
    if let Some(m) = g.moves_left {
        list.push(&bufs[m].1);
    }
    list.push(&out);
    c.grid(src, &list, OUT_STRIDE, (8, 8), 1, 1);
    (bufs.into_iter().map(|b| b.1).collect(), out)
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
