//! Instantiations of the templates in `kernels.cu`, the CUDA counterpart of `shaders`.
//!
//! Each function returns the beginning of a call, `name<sizes>(scalars, `, which the compiler
//! completes with one argument per buffer.
use super::graph::Act;

/// What a bias is shared between: all rows, or the same square of every position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bias {
    Channel,
    Square,
}

pub const SOURCE: &str = include_str!("kernels.cu");

fn vector(f16: bool) -> &'static str {
    if f16 { "ushort4" } else { "float4" }
}

pub fn input(f16: bool, stride: usize) -> String {
    format!("input<{}, {stride}>(", vector(f16))
}

pub fn gemm(f16: bool, k4: usize, n4: usize, rows_cap: usize) -> String {
    format!("gemm<{}, {k4}, {n4}, {rows_cap}>(", vector(f16))
}

pub fn finish(f16: bool, c4: usize, bias: Bias, act: Act) -> String {
    if f16 && c4 % 2 == 0 {
        format!("finish_f16x8<{c4}, {bias:?}, {act:?}>(")
    } else {
        format!("finish<{}, {c4}, {bias:?}, {act:?}>(", vector(f16))
    }
}

pub fn unfold(f16: bool, c4: usize) -> String {
    format!("unfold<{}, {c4}>(", vector(f16))
}

pub fn winograd_in(f16: bool, c4: usize, tiles_cap: usize) -> String {
    format!("winograd_in<{}, {c4}, {tiles_cap}>(", vector(f16))
}

/// Whether there is a skip connection follows from the number of buffers, here and below.
pub fn winograd_out(f16: bool, c4: usize, tiles_cap: usize, _skip: bool, act: Act) -> String {
    format!("winograd_out<{}, {c4}, {tiles_cap}, {act:?}>(", vector(f16))
}

pub fn pool(f16: bool, c4: usize) -> String {
    format!("pool<{}, {c4}>(", vector(f16))
}

pub fn squeeze_excite(f16: bool, c4: usize, act: Act) -> String {
    format!("squeeze_excite<{}, {c4}, {act:?}>(", vector(f16))
}

pub fn gate(f16: bool, c4: usize) -> String {
    format!("gate<{}, {c4}>(", vector(f16))
}

pub fn copy_channels(f16: bool, src4: usize, c4: usize, to: usize, total: usize) -> String {
    format!("copy_channels<{}, {src4}, {c4}, {to}, {total}>(", vector(f16))
}

/// `pre` is the bias kind and activation of a matrix product that the kernel finishes on the way.
pub fn norm(f16: bool, c4: usize, skip: bool, pre: Option<(Bias, Act)>, alpha: f32, eps: f32) -> String {
    let (bias, act) = pre.unwrap_or((Bias::Channel, Act::None));
    if f16 && c4 % 2 == 0 {
        format!("norm_f16x8<{c4}, {skip}, {}, {bias:?}, {act:?}>({alpha:?}f, {eps:?}f, ", pre.is_some())
    } else {
        format!("norm<{}, {c4}, {skip}, {}, {bias:?}, {act:?}>({alpha:?}f, {eps:?}f, ", vector(f16), pre.is_some())
    }
}

fn attention_scale(c4: usize, heads: usize) -> f32 {
    1.0 / ((c4 / heads * 4) as f32).sqrt()
}

/// Bytes of shared memory `attention` needs in a block.
pub fn attention_shared(c4: usize, heads: usize) -> usize {
    64 * (c4 / heads * 4) * 4
}

pub fn attention(f16: bool, c4: usize, heads: usize, smolgen: bool, qkv_bias: bool) -> String {
    let scale = attention_scale(c4, heads);
    format!("attention<{}, {c4}, {heads}, {smolgen}, {qkv_bias}>({scale:?}f, ", vector(f16))
}

pub fn attention_mma(c4: usize, heads: usize, smolgen: bool, qkv_bias: bool) -> String {
    let scale = attention_scale(c4, heads);
    format!("attention_mma<{c4}, {heads}, {smolgen}, {qkv_bias}>({scale:?}f, ")
}

pub fn attention_direct(f16: bool, c4: usize, heads: usize) -> String {
    format!("attention_direct<{}, {c4}, {heads}>({:?}f, ", vector(f16), attention_scale(c4, heads))
}

pub fn policy_scale(c4: usize) -> f32 {
    1.0 / ((c4 * 4) as f32).sqrt()
}

pub fn policy_moves(f16: bool, c4: usize) -> String {
    format!("policy_moves<{}, {c4}>({:?}f, ", vector(f16), policy_scale(c4))
}

pub fn policy_promotions(f16: bool, c4: usize) -> String {
    format!("policy_promotions<{}, {c4}>({:?}f, ", vector(f16), policy_scale(c4))
}

pub fn output(f16: bool, policy4: usize, stride: usize, _moves_left: bool) -> String {
    format!("output<{}, {policy4}, {stride}>(", vector(f16))
}
