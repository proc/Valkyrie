//! A small operator graph describing a network. Both backends execute the same graph, so the
//! CPU backend doubles as a reference for the GPU one.
//!
//! Every tensor is `[batch, rows, channels]` with channels last; the board body uses 64 rows.
use super::policy::{attention_policy_map, conv_policy_map};
use super::proto::{self, fmt};
use super::weights::{Conv, NetFile, floats};
use anyhow::{Context, Result, bail, ensure};
use std::sync::Arc;

pub type T = usize;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Act {
    None,
    Relu,
    /// Squared ReLU.
    Relu2,
    Mish,
    Swish,
    Selu,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub rows: usize,
    pub ch: usize,
}

pub enum Op {
    /// The 112 input planes, `[64, 112]`.
    Input,
    /// The first channels of `x`.
    Slice {
        x: T,
    },
    Concat {
        a: T,
        b: T,
    },
    /// Same data, different split into rows and channels.
    Reshape {
        x: T,
    },
    /// 3x3 convolution, `w` is `[out][in][y][x]`. Computes `act(conv(x) + b + skip)`.
    Conv3 {
        x: T,
        w: Vec<f32>,
        b: Vec<f32>,
        act: Act,
        skip: Option<T>,
    },
    /// Per-row affine map, `w` is `[out][in]`. A 64-row `b` (`[row][out]`) is a per-square bias.
    Dense {
        x: T,
        w: Arc<Vec<f32>>,
        b: Vec<f32>,
        act: Act,
    },
    /// Mean over rows.
    Pool {
        x: T,
    },
    /// `act(sigmoid(se[..c]) * x + se[c..] + skip)`.
    SqueezeExcite {
        x: T,
        se: T,
        skip: T,
        act: Act,
    },
    /// Per-square `x * mul + add`, both `[row][ch]`.
    Gate {
        x: T,
        mul: Vec<f32>,
        add: Vec<f32>,
    },
    /// Layer normalization of `alpha * x + skip`.
    Norm {
        x: T,
        skip: Option<T>,
        alpha: f32,
        gamma: Vec<f32>,
        beta: Vec<f32>,
        eps: f32,
    },
    /// Multi-head attention; `bias` is added to the logits and has `[heads, 64 * 64]`.
    Attention {
        qkv: T,
        bias: Option<T>,
        heads: usize,
    },
    /// Scaled from-to logits (64x64) followed by promotion logits (8 from x 8 to x 3).
    /// `promo` is `[4][channels]`.
    PolicyAttention {
        q: T,
        k: T,
        promo: Vec<f32>,
    },
}

pub struct Node {
    pub op: Op,
    pub shape: Shape,
}

pub struct Graph {
    pub nodes: Vec<Node>,
    /// Policy tensor and, for each of the 1858 moves, its position in that tensor.
    pub policy: T,
    pub policy_map: Vec<u32>,
    pub value: T,
    pub wdl: bool,
    pub moves_left: Option<T>,
    pub input_format: i32,
}

/// Which output heads to use for networks that have several.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadChoice {
    pub policy: String,
    pub value: String,
}
impl Default for HeadChoice {
    fn default() -> Self {
        HeadChoice { policy: "vanilla".into(), value: "winner".into() }
    }
}

struct Builder {
    nodes: Vec<Node>,
    act: Act,
    ffn_act: Option<Act>,
    smolgen_act: Act,
    eps: f32,
    smolgen_w: Arc<Vec<f32>>,
}

/// Swaps the two dimensions of a `[a][b]` matrix.
fn transposed(m: &[f32], a: usize, b: usize) -> Vec<f32> {
    (0..b).flat_map(|j| (0..a).map(move |i| (i, j))).map(|(i, j)| m[i * b + j]).collect()
}

/// lc0 flattens convolutional heads plane by plane; tensors here are square by square.
fn planes_to_squares(w: &[f32], outputs: usize, ch: usize) -> Vec<f32> {
    let inputs = ch * 64;
    let mut out = vec![0.0; w.len()];
    for o in 0..outputs {
        for c in 0..ch {
            for s in 0..64 {
                out[o * inputs + s * ch + c] = w[o * inputs + c * 64 + s];
            }
        }
    }
    out
}

impl Builder {
    fn push(&mut self, op: Op, rows: usize, ch: usize) -> T {
        self.nodes.push(Node { op, shape: Shape { rows, ch } });
        self.nodes.len() - 1
    }
    fn shape(&self, t: T) -> Shape {
        self.nodes[t].shape
    }
    fn reshape(&mut self, x: T, rows: usize, ch: usize) -> Result<T> {
        let s = self.shape(x);
        ensure!(s.rows * s.ch == rows * ch, "reshape size mismatch");
        // GPU tensors pad channels to multiples of four, so a flattened tensor must not have padding.
        ensure!(s.ch % 4 == 0 && ch % 4 == 0, "unsupported channel count {} in a flattened layer", s.ch);
        Ok(self.push(Op::Reshape { x }, rows, ch))
    }
    fn dense(&mut self, x: T, w: Vec<f32>, b: Vec<f32>, act: Act) -> Result<T> {
        let outputs = b.len();
        self.dense_shared(x, Arc::new(w), b, outputs, act)
    }
    fn dense_shared(&mut self, x: T, w: Arc<Vec<f32>>, mut b: Vec<f32>, outputs: usize, act: Act) -> Result<T> {
        let s = self.shape(x);
        ensure!(
            outputs > 0 && w.len() == outputs * s.ch,
            "dense layer has {} weights, expected {outputs}x{}",
            w.len(),
            s.ch
        );
        if b.is_empty() {
            b = vec![0.0; outputs];
        }
        Ok(self.push(Op::Dense { x, w, b, act }, s.rows, outputs))
    }
    fn conv3(&mut self, x: T, c: Conv, act: Act, skip: Option<T>) -> Result<T> {
        let (i, o) = (self.shape(x).ch, c.outputs());
        ensure!(
            o > 0 && c.weights.len() == i * o * 9,
            "3x3 convolution has {} weights, expected {o}x{i}x9",
            c.weights.len()
        );
        Ok(self.push(Op::Conv3 { x, w: c.weights, b: c.biases, act, skip }, 64, o))
    }
    fn norm(&mut self, x: T, skip: Option<T>, alpha: f32, g: Vec<f32>, b: Vec<f32>, eps: f32) -> Result<T> {
        let s = self.shape(x);
        ensure!(g.len() == s.ch && b.len() == s.ch, "layer norm size mismatch");
        Ok(self.push(Op::Norm { x, skip, alpha, gamma: g, beta: b, eps }, s.rows, s.ch))
    }

    fn ffn(&mut self, x: T, f: &Option<proto::Ffn>, act: Act) -> Result<T> {
        let f = f.as_ref().context("missing feed-forward layer")?;
        let act = self.ffn_act.unwrap_or(act);
        let h = self.dense(x, floats(&f.dense1_w)?, floats(&f.dense1_b)?, act)?;
        self.dense(h, floats(&f.dense2_w)?, floats(&f.dense2_b)?, Act::None)
    }

    fn encoder(&mut self, x: T, l: &proto::EncoderLayer, heads: usize, act: Act, alpha: f32) -> Result<T> {
        let m = l.mha.as_ref().context("encoder without attention")?;
        ensure!(
            m.rpe_q.is_none() && m.rpe_k.is_none() && m.rpe_v.is_none(),
            "relative position encoding is not supported"
        );
        // One wide product keeps more of the GPU busy than three in a row.
        let (q, k, v) = (floats(&m.q_b)?, floats(&m.k_b)?, floats(&m.v_b)?);
        let d = q.len();
        ensure!(k.len() == d && v.len() == d, "queries, keys and values differ in size");
        let w = [floats(&m.q_w)?, floats(&m.k_w)?, floats(&m.v_w)?].concat();
        let qkv = self.dense(x, w, [q, k, v].concat(), Act::None)?;
        ensure!(heads > 0 && d % heads == 0 && d / heads % 4 == 0, "unsupported head layout {d}/{heads}");
        let bias = match &m.smolgen {
            Some(s) => Some(self.smolgen(x, s, heads)?),
            None => None,
        };
        let a = self.push(Op::Attention { qkv, bias, heads }, 64, d);
        let a = self.dense(a, floats(&m.dense_w)?, floats(&m.dense_b)?, Act::None)?;
        let x = self.norm(a, Some(x), alpha, floats(&l.ln1_gammas)?, floats(&l.ln1_betas)?, self.eps)?;
        let f = self.ffn(x, &l.ffn, act)?;
        self.norm(f, Some(x), alpha, floats(&l.ln2_gammas)?, floats(&l.ln2_betas)?, self.eps)
    }

    /// Generates attention biases from the whole board.
    fn smolgen(&mut self, x: T, s: &proto::Smolgen, heads: usize) -> Result<T> {
        let act = self.smolgen_act;
        let compress = floats(&s.compress)?;
        let hidden = compress.len() / self.shape(x).ch;
        let c = self.dense_shared(x, Arc::new(compress), vec![], hidden, Act::None)?;
        let c = self.reshape(c, 1, 64 * hidden)?;
        let h = self.dense(c, floats(&s.dense1_w)?, floats(&s.dense1_b)?, act)?;
        let h = self.norm(h, None, 1.0, floats(&s.ln1_gammas)?, floats(&s.ln1_betas)?, 1e-3)?;
        let h = self.dense(h, floats(&s.dense2_w)?, floats(&s.dense2_b)?, act)?;
        let h = self.norm(h, None, 1.0, floats(&s.ln2_gammas)?, floats(&s.ln2_betas)?, 1e-3)?;
        let gen_size = self.shape(h).ch / heads;
        let h = self.reshape(h, heads, gen_size)?;
        let w = self.smolgen_w.clone();
        self.dense_shared(h, w, vec![], 4096, Act::None)
    }

    /// A 1x1 convolution (`conv`) or per-square embedding (`w`, `b`), flattened to one row.
    /// Returns the tensor and whether it came from a convolution.
    fn head_stem(
        &mut self,
        x: T,
        conv: &Option<proto::ConvBlock>,
        w: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<(T, usize, bool)> {
        let is_conv = w.is_empty();
        let (w, b) = if is_conv {
            let c = Conv::decode(conv)?;
            ensure!(!c.weights.is_empty(), "selected output head has no weights");
            (c.weights, c.biases)
        } else {
            (w, b)
        };
        let ch = b.len();
        let e = self.dense(x, w, b, self.act)?;
        Ok((self.reshape(e, 1, ch * 64)?, ch, is_conv))
    }
}

fn activation(code: i32, default: Act) -> Result<Act> {
    Ok(match code {
        0 => default,
        1 => Act::Mish,
        2 => Act::Relu,
        3 => Act::None,
        6 => Act::Selu,
        7 => Act::Swish,
        8 => Act::Relu2,
        c => bail!("unsupported activation function {c}"),
    })
}

/// lc0's fixed positional encoding: squares a queen or knight reaches in one move.
fn position_encoding() -> Vec<f32> {
    let mut p = vec![0.0; 64 * 64];
    for a in 0..64i32 {
        for b in 0..64i32 {
            let (dx, dy) = ((a % 8 - b % 8).abs(), (a / 8 - b / 8).abs());
            p[(a * 64 + b) as usize] = if a == b {
                -1.0
            } else if dx == 0 || dy == 0 || dx == dy || dx * dy == 2 {
                1.0
            } else {
                0.0
            };
        }
    }
    p
}

impl Graph {
    pub fn build(file: &NetFile, heads: &HeadChoice) -> Result<Graph> {
        let f = &file.format;
        let w = file.weights();
        match f.network() {
            fmt::NET_CLASSICAL_HEADS | fmt::NET_SE_HEADS | fmt::NET_ATTENTION | fmt::NET_ATTENTION_MULTIHEAD => {}
            n => bail!("unsupported network structure {n}"),
        }
        let act = if f.default_activation() == 1 { Act::Mish } else { Act::Relu };
        let dense_embedding = f.input_embedding() == fmt::EMBEDDING_PE_DENSE;
        let mut g = Builder {
            nodes: vec![],
            act,
            ffn_act: match f.ffn_activation() {
                0 => None,
                a => Some(activation(a, Act::None)?),
            },
            smolgen_act: activation(f.smolgen_activation(), act)?,
            eps: if dense_embedding { 1e-3 } else { 1e-6 },
            smolgen_w: Arc::new(floats(&w.smolgen_w)?),
        };
        let input = g.push(Op::Input, 64, 112);
        let mut x = input;
        if !w.residual.is_empty() {
            x = g.conv3(x, Conv::decode(&w.input)?, act, None)?;
            for r in &w.residual {
                let h = g.conv3(x, Conv::decode(&r.conv1)?, act, None)?;
                let c2 = Conv::decode(&r.conv2)?;
                x = match &r.se {
                    None => g.conv3(h, c2, act, Some(x))?,
                    Some(se) => {
                        let h = g.conv3(h, c2, Act::None, None)?;
                        let p = g.push(Op::Pool { x: h }, 1, g.shape(h).ch);
                        let s = g.dense(p, floats(&se.w1)?, floats(&se.b1)?, act)?;
                        let s = g.dense(s, floats(&se.w2)?, floats(&se.b2)?, Act::None)?;
                        let sh = g.shape(h);
                        ensure!(g.shape(s).ch == 2 * sh.ch, "squeeze-excitation size mismatch");
                        g.push(Op::SqueezeExcite { x: h, se: s, skip: x, act }, sh.rows, sh.ch)
                    }
                };
            }
        }
        let attention_body = !w.encoder.is_empty();
        if attention_body {
            x = Self::attention_body(&mut g, x, file, input, dense_embedding)?;
        }

        let (policy, policy_map) = Self::policy_head(&mut g, x, file, &heads.policy)?;

        let vh = value_head(w, &heads.value)?;
        let wdl = f.value() == fmt::VALUE_WDL;
        let (v, ch, conv) = g.head_stem(x, &vh.value, floats(&vh.ip_val_w)?, floats(&vh.ip_val_b)?)?;
        let (w1, b1) = (floats(&vh.ip1_val_w)?, floats(&vh.ip1_val_b)?);
        let w1 = if conv && w1.len() == b1.len() * ch * 64 { planes_to_squares(&w1, b1.len(), ch) } else { w1 };
        let v = g.dense(v, w1, b1, act)?;
        let value = g.dense(v, floats(&vh.ip2_val_w)?, floats(&vh.ip2_val_b)?, Act::None)?;
        ensure!(g.shape(value).ch == if wdl { 3 } else { 1 }, "value head output size mismatch");

        let mut moves_left = None;
        if f.moves_left() != 0 {
            let (m, ch, conv) = g.head_stem(x, &w.moves_left, floats(&w.ip_mov_w)?, floats(&w.ip_mov_b)?)?;
            let (w1, b1) = (floats(&w.ip1_mov_w)?, floats(&w.ip1_mov_b)?);
            let w1 = if conv && w1.len() == b1.len() * ch * 64 { planes_to_squares(&w1, b1.len(), ch) } else { w1 };
            let m = g.dense(m, w1, b1, act)?;
            moves_left = Some(g.dense(m, floats(&w.ip2_mov_w)?, floats(&w.ip2_mov_b)?, Act::Relu)?);
        }
        Ok(Graph { nodes: g.nodes, policy, policy_map, value, wdl, moves_left, input_format: f.input() })
    }

    fn attention_body(g: &mut Builder, x: T, file: &NetFile, input: T, dense_embedding: bool) -> Result<T> {
        let w = file.weights();
        let act = g.act;
        let mut emb_w = floats(&w.ip_emb_w)?;
        let mut emb_b = floats(&w.ip_emb_b)?;
        let emb = emb_b.len();
        let mut x = x;
        if w.residual.is_empty() {
            if dense_embedding {
                // A learned embedding of the whole current position is appended to every square.
                let pos = g.push(Op::Slice { x: input }, 64, 12);
                let pos = g.reshape(pos, 1, 64 * 12)?;
                let b = floats(&w.ip_emb_preproc_b)?;
                let ch = b.len() / 64;
                let pos = g.dense(pos, floats(&w.ip_emb_preproc_w)?, b, Act::None)?;
                let pos = g.reshape(pos, 64, ch)?;
                x = g.push(Op::Concat { a: input, b: pos }, 64, 112 + ch);
            } else {
                // The constant positional channels turn into a per-square bias.
                ensure!(emb_w.len() == emb * 176, "embedding size mismatch");
                let pe = position_encoding();
                let mut bias = Vec::with_capacity(64 * emb);
                for s in 0..64 {
                    for o in 0..emb {
                        let row = &emb_w[o * 176 + 112..(o + 1) * 176];
                        let dot: f32 = row.iter().zip(&pe[s * 64..]).map(|(a, b)| a * b).sum();
                        bias.push(emb_b[o] + dot);
                    }
                }
                emb_w = emb_w.chunks(176).flat_map(|r| r[..112].iter().copied()).collect();
                emb_b = bias;
            }
        }
        x = g.dense_shared(x, Arc::new(emb_w), emb_b, emb, act)?;
        if dense_embedding {
            x = g.norm(x, None, 1.0, floats(&w.ip_emb_ln_gammas)?, floats(&w.ip_emb_ln_betas)?, 1e-3)?;
        }
        if w.ip_mult_gate.is_some() || w.ip_add_gate.is_some() {
            let gate = |l: &Option<proto::Layer>, default: f32| -> Result<Vec<f32>> {
                let v = floats(l)?;
                ensure!(v.is_empty() || v.len() == emb * 64, "input gate size mismatch");
                Ok(if v.is_empty() { vec![default; emb * 64] } else { transposed(&v, emb, 64) })
            };
            let (mul, add) = (gate(&w.ip_mult_gate, 1.0)?, gate(&w.ip_add_gate, 0.0)?);
            x = g.push(Op::Gate { x, mul, add }, 64, emb);
        }
        let alpha = (2.0 * w.encoder.len() as f32).powf(-0.25);
        if dense_embedding {
            let h = g.ffn(x, &w.ip_emb_ffn, act)?;
            x = g.norm(h, Some(x), alpha, floats(&w.ip_emb_ffn_ln_gammas)?, floats(&w.ip_emb_ffn_ln_betas)?, 1e-3)?;
        }
        for l in &w.encoder {
            x = g.encoder(x, l, w.headcount.unwrap_or(0) as usize, act, alpha)?;
        }
        Ok(x)
    }

    fn policy_head(g: &mut Builder, x: T, file: &NetFile, name: &str) -> Result<(T, Vec<u32>)> {
        let w = file.weights();
        let h = policy_head(w, name)?;
        match file.format.policy() {
            fmt::POLICY_ATTENTION => {
                // Residual networks used SELU here regardless of their default activation.
                let act = if file.format.network() >= fmt::NET_ATTENTION { g.act } else { Act::Selu };
                let mut x = g.dense(x, floats(&h.ip_pol_w)?, floats(&h.ip_pol_b)?, act)?;
                for l in &h.pol_encoder {
                    x = g.encoder(x, l, h.pol_headcount.unwrap_or(0) as usize, act, 1.0)?;
                }
                let q = g.dense(x, floats(&h.ip2_pol_w)?, floats(&h.ip2_pol_b)?, Act::None)?;
                let k = g.dense(x, floats(&h.ip3_pol_w)?, floats(&h.ip3_pol_b)?, Act::None)?;
                let promo = floats(&h.ip4_pol_w)?;
                ensure!(promo.len() == 4 * g.shape(k).ch && g.shape(k).ch % 4 == 0, "promotion weights size mismatch");
                Ok((g.push(Op::PolicyAttention { q, k, promo }, 1, 4096 + 192), attention_policy_map()))
            }
            fmt::POLICY_CONV => {
                let act = g.act;
                let x = g.conv3(x, Conv::decode(&h.policy1)?, act, None)?;
                let x = g.conv3(x, Conv::decode(&h.policy)?, Act::None, None)?;
                let ch = g.shape(x).ch;
                ensure!(ch >= 73 && ch % 4 == 0, "convolutional policy head has {ch} planes");
                let x = g.reshape(x, 1, ch * 64)?;
                Ok((x, conv_policy_map(ch)))
            }
            fmt::POLICY_CLASSICAL => {
                let (x, ch, _) = g.head_stem(x, &h.policy, vec![], vec![])?;
                let (w, b) = (floats(&h.ip_pol_w)?, floats(&h.ip_pol_b)?);
                ensure!(b.len() == 1858 && w.len() == 1858 * ch * 64, "classical policy head size mismatch");
                let x = g.dense(x, planes_to_squares(&w, 1858, ch), b, Act::None)?;
                Ok((x, (0..1858).collect()))
            }
            p => bail!("unsupported policy format {p}"),
        }
    }
}

/// Selects a policy head, presenting single-head networks in the same form.
fn policy_head(w: &proto::Weights, name: &str) -> Result<proto::PolicyHead> {
    let Some(ph) = &w.policy_heads else {
        return Ok(proto::PolicyHead {
            ip_pol_w: w.ip_pol_w.clone(),
            ip_pol_b: w.ip_pol_b.clone(),
            ip2_pol_w: w.ip2_pol_w.clone(),
            ip2_pol_b: w.ip2_pol_b.clone(),
            ip3_pol_w: w.ip3_pol_w.clone(),
            ip3_pol_b: w.ip3_pol_b.clone(),
            ip4_pol_w: w.ip4_pol_w.clone(),
            pol_encoder: w.pol_encoder.clone(),
            pol_headcount: w.pol_headcount,
            policy1: w.policy1.clone(),
            policy: w.policy.clone(),
        });
    };
    let mut h = match name {
        "vanilla" => &ph.vanilla,
        "optimistic" => &ph.optimistic_st,
        "soft" => &ph.soft,
        "opponent" => &ph.opponent,
        _ => &None,
    }
    .clone()
    .with_context(|| format!("network has no policy head '{name}'"))?;
    // The embedding is shared between heads unless a head brings its own.
    if h.ip_pol_w.is_none() {
        h.ip_pol_w = ph.ip_pol_w.clone().or_else(|| w.ip_pol_w.clone());
        h.ip_pol_b = ph.ip_pol_b.clone().or_else(|| w.ip_pol_b.clone());
    }
    Ok(h)
}

fn value_head(w: &proto::Weights, name: &str) -> Result<proto::ValueHead> {
    let Some(vh) = &w.value_heads else {
        return Ok(proto::ValueHead {
            ip_val_w: w.ip_val_w.clone(),
            ip_val_b: w.ip_val_b.clone(),
            ip1_val_w: w.ip1_val_w.clone(),
            ip1_val_b: w.ip1_val_b.clone(),
            ip2_val_w: w.ip2_val_w.clone(),
            ip2_val_b: w.ip2_val_b.clone(),
            value: w.value.clone(),
        });
    };
    match name {
        "winner" => &vh.winner,
        "q" => &vh.q,
        "st" => &vh.st,
        _ => &None,
    }
    .clone()
    .with_context(|| format!("network has no value head '{name}'"))
}
