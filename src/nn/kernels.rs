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
    format!("finish<{}, {c4}, {bias:?}, {act:?}>(", vector(f16))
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

pub fn norm(f16: bool, c4: usize, _skip: bool, alpha: f32, eps: f32) -> String {
    format!("norm<{}, {c4}>({alpha:?}f, {eps:?}f, ", vector(f16))
}

pub fn attention(f16: bool, c4: usize, heads: usize, _bias: bool) -> String {
    let scale = 1.0 / ((c4 / heads * 4) as f32).sqrt();
    format!("attention<{}, {c4}, {heads}>({scale:?}f, ", vector(f16))
}

pub fn policy_attention(f16: bool, c4: usize) -> String {
    let scale = 1.0 / ((c4 * 4) as f32).sqrt();
    format!("policy_attention<{}, {c4}>({scale:?}f, ", vector(f16))
}

pub fn output(f16: bool, policy4: usize, stride: usize, _moves_left: bool) -> String {
    format!("output<{}, {policy4}, {stride}>(", vector(f16))
}
