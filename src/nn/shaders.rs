//! WGSL generation. All sizes are baked in as constants, so the only run-time input is the
//! number of workgroups dispatched, which scales with the batch.
//!
//! Tensors are stored as `[batch * rows][ceil(channels / 4)]` arrays of 4-vectors.
use super::graph::Act;
use std::fmt::Write;

/// Rows that one invocation of the portable matmul computes, for one 4-vector of columns.
/// Larger tiles spill registers on Apple GPUs.
pub const TILE_ROWS: usize = 4;
/// Workgroup size in x and y of the portable matmul kernel.
pub const GEMM_WG: (u32, u32) = (8, 8);

/// Tallest tile of 8x8 matrices that `gemm_coop` uses. The batch capacity must be a multiple
/// of `8 * COOP_ROWS`.
pub const COOP_ROWS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CoopKind {
    /// Four SIMD-groups (128 invocations) splitting the K reduction 4-ways for `rows == 1`.
    SplitK,
    /// Direct hardware-coalesced `coopLoadT` loop (zero barriers in K) with f32 accumulation
    /// and a small workgroup-SRAM epilogue for bias, activation and f16 narrowing.
    Direct,
}

#[derive(Clone, Copy)]
pub struct CoopTile {
    pub tr: usize,
    pub tc: usize,
    pub kind: CoopKind,
}

/// Cooperative matrix tile plan for `rows` rows per position, or `None` if `k`/`n` are not
/// multiples of 8. Epilogue kernels accumulate in f32 (2 GPRs per 8x8 tile), so they cap tiles at
/// 32 accumulators (64 GPRs) to stay clear of Apple G13's 128-GPR spill cliff; epilogue-free
/// Winograd products accumulate in `R` with zero workgroup SRAM.
pub fn coop_tile(_f16: bool, points: usize, k: usize, n: usize, rows: usize) -> Option<CoopTile> {
    if k % 8 != 0 || n % 8 != 0 {
        return None;
    }
    if rows == 1 {
        if k >= 512 && k % 32 == 0 && n <= 512 {
            let tc = [4, 2, 1].into_iter().find(|&c| n % (8 * c) == 0).unwrap();
            return Some(CoopTile { tr: 1, tc, kind: CoopKind::SplitK });
        }
        let tc = [4, 2, 1].into_iter().find(|&c| n % (8 * c) == 0).unwrap();
        let tr = if n >= 512 { 2 } else { 1 };
        return Some(CoopTile { tr, tc, kind: CoopKind::Direct });
    }
    if points > 1 {
        let widths = if n < 128 { &[2, 1][..] } else { &[8, 4, 2, 1][..] };
        return widths.iter().find(|&&c| n % (8 * c) == 0).map(|&tc| CoopTile { tr: 4, tc, kind: CoopKind::Direct });
    }
    let tr = if rows >= 64 { 8 } else { 4 };
    let widths = if n < 128 { &[2, 1][..] } else { &[4, 2, 1][..] };
    widths.iter().find(|&&c| n % (8 * c) == 0).map(|&tc| CoopTile { tr, tc, kind: CoopKind::Direct })
}

fn header(f16: bool) -> String {
    let (enable, r) = if f16 { ("enable f16;\n", "f16") } else { ("", "f32") };
    format!("{enable}alias R = {r};\nalias V = vec4<{r}>;\nalias M = mat4x4<{r}>;\nalias F = vec4<f32>;\n")
}

/// Declares storage buffers; the last one is the read-write output.
fn bindings(names: &[(&str, &str)]) -> String {
    let mut s = String::new();
    for (i, (name, ty)) in names.iter().enumerate() {
        let access = if i + 1 == names.len() { "read_write" } else { "read" };
        writeln!(s, "@group(0) @binding({i}) var<storage, {access}> {name}: array<{ty}>;").unwrap();
    }
    s
}

/// `fn act(x: V) -> V` and `fn act_f(f: F) -> F`, evaluated in f32 where f16 could overflow.
fn act_fn(a: Act) -> String {
    let f_body = match a {
        Act::None => "return f;",
        Act::Relu => "return max(f, F());",
        Act::Relu2 => "let p = max(f, F()); return p * p;",
        // x * tanh(softplus(x)) rewritten with e = exp(x) as x * (e^2 + 2e) / (e^2 + 2e + 2).
        Act::Mish => "let e = exp(min(f, F(20.0))); let t = e * (e + 2.0); return f * (t / (t + 2.0));",
        Act::Swish => "return f / (1.0 + exp(min(-f, F(80.0))));",
        Act::Selu => {
            "return 1.0507009873554805 * select(1.6732632423543772 * (exp(min(f, F(0.0))) - 1.0), f, f > F(0.0));"
        }
    };
    let v_body = match a {
        Act::None => "return x;",
        Act::Relu => "return max(x, V());",
        Act::Relu2 => "let p = max(x, V()); return p * p;",
        _ => "return V(act_f(F(x)));",
    };
    format!("fn act_f(f: F) -> F {{ {f_body} }}\nfn act(x: V) -> V {{ {v_body} }}\n")
}

/// Expands packed input bitboards to `[64][112]`.
pub fn input(f16: bool, stride: usize) -> String {
    header(f16)
        + &bindings(&[("inp", "u32"), ("o", "V")])
        + &format!(
            "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let base = (g.x >> 6u) * {stride}u;
  let sq = g.x & 63u;
  let word = sq >> 5u;
  let bit = sq & 31u;
  let rule50 = bitcast<f32>(inp[base + 224u]);
  for (var c = 0u; c < 28u; c++) {{
    let p = base + c * 8u + word;
    var v = vec4<f32>((vec4<u32>(inp[p], inp[p + 2u], inp[p + 4u], inp[p + 6u]) >> vec4<u32>(bit)) & vec4<u32>(1u));
    if (c == 27u) {{ v.y *= rule50; }}
    o[g.x * 28u + c] = V(v);
  }}
}}"
        )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Bias {
    None,
    Channel,
    Square,
}

/// Index of the matrix and of its first column, for the third dispatch dimension.
fn walk(block: Option<usize>) -> (&'static str, String) {
    match block {
        Some(b) => ("0u", format!("g.z * {b}u")),
        None => ("g.z", "0u".into()),
    }
}

/// Tiled matrix product `o[p][row] = act(x[p][row] * w[p] + bias)` for `points` independent
/// matrices. Weights come as 4x4 blocks: `[p][n / 4][k / 4]`.
///
/// With `block` set there is a single matrix, and the third dispatch dimension walks over blocks of
/// that many columns instead, so that their weights stay in the cache while the rows go by.
pub fn gemm(f16: bool, k4: usize, n4: usize, rows_cap: usize, block: Option<usize>, bias: Bias, act: Act) -> String {
    let mut s = header(f16);
    s += &match bias {
        Bias::None => bindings(&[("x", "V"), ("w", "M"), ("o", "V")]),
        _ => bindings(&[("x", "V"), ("w", "M"), ("b", "V"), ("o", "V")]),
    };
    s += &act_fn(act);
    let (wx, wy) = GEMM_WG;
    let (point, skip) = walk(block.map(|b| b / 4));
    write!(
        s,
        "
@compute @workgroup_size({wx}, {wy})
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let p = {point};
  let col = g.x + {skip};
  let row = g.y * {TILE_ROWS}u;
  if (col >= {n4}u || row >= {rows_cap}u) {{ return; }}
  let xi = (p * {rows_cap}u + row) * {k4}u;
  let wi = (p * {n4}u + col) * {k4}u;
"
    )
    .unwrap();
    for r in 0..TILE_ROWS {
        writeln!(s, "  var a{r} = V();").unwrap();
    }
    writeln!(s, "  for (var k = 0u; k < {k4}u; k++) {{\n    let m = w[wi + k];").unwrap();
    for r in 0..TILE_ROWS {
        writeln!(s, "    a{r} += m * x[xi + {}u + k];", r * k4).unwrap();
    }
    writeln!(s, "  }}\n  let out = (p * {rows_cap}u + row) * {n4}u + col;").unwrap();
    for r in 0..TILE_ROWS {
        let b = match bias {
            Bias::None => String::new(),
            Bias::Channel => " + b[col]".into(),
            Bias::Square => format!(" + b[((row + {r}u) & 63u) * {n4}u + col]"),
        };
        writeln!(s, "  o[out + {}u] = act(a{r}{b});", r * n4).unwrap();
    }
    s + "}\n"
}

/// The same product using 8x8 cooperative (subgroup) matrices with f32 accumulation and
/// workgroup-memory staging/epilogues so global memory is never read back for bias or activation.
/// Weights are stored as `[p][column panel][k][column in panel]`, with panels as wide as a tile.
#[allow(clippy::too_many_arguments)]
pub fn gemm_coop(
    f16: bool,
    k: usize,
    n: usize,
    rows_cap: usize,
    tile: CoopTile,
    block: Option<usize>,
    bias: Bias,
    act: Act,
) -> String {
    match tile.kind {
        CoopKind::SplitK => gemm_coop_splitk(f16, k, n, rows_cap, tile.tc, block, bias, act),
        CoopKind::Direct => gemm_coop_direct(f16, k, n, rows_cap, (tile.tr, tile.tc), block, bias, act),
    }
}

fn bias_expr(bias: Bias, n4: usize, gr: &str, gc: &str) -> String {
    match bias {
        Bias::None => String::new(),
        Bias::Channel => format!(" + F(b[{gc}])"),
        Bias::Square => format!(" + F(b[(({gr}) & 63u) * {n4}u + {gc}])"),
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_coop_splitk(
    f16: bool,
    k: usize,
    n: usize,
    rows_cap: usize,
    tc: usize,
    block: Option<usize>,
    bias: Bias,
    act: Act,
) -> String {
    let mut s = String::from("enable wgpu_cooperative_matrix;\n") + &header(f16);
    s += &match bias {
        Bias::None => bindings(&[("x", "R"), ("w", "R"), ("o", "V")]),
        _ => bindings(&[("x", "R"), ("w", "R"), ("b", "V"), ("o", "V")]),
    };
    s += &act_fn(act);
    let (point, skip) = walk(block);
    let bn = tc * 8;
    let n4 = n / 4;
    let tile_len = 8 * bn;
    write!(
        s,
        "
var<workgroup> part: array<f32, {part_len}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {{
  let p = {point};
  let col = g.x * {bn}u + {skip};
  let row = g.y * 8u;
  let sg = me >> 5u;
  let xi = (p * {rows_cap}u + row) * {k}u;
  let wi = (p * {n}u + col) * {k}u;
",
        part_len = 4 * tile_len,
    )
    .unwrap();
    for c in 0..tc {
        writeln!(s, "  var a{c}: coop_mat8x8<f32, C>;").unwrap();
    }
    writeln!(
        s,
        "  for (var k0 = 0u; k0 < {k}u; k0 += 32u) {{\n    let kk = k0 + sg * 8u;\n    let x0 = coopLoadT<coop_mat8x8<R, A>>(&x[xi + kk], {k}u);"
    )
    .unwrap();
    for c in 0..tc {
        writeln!(s, "    let m{c} = coopLoadT<coop_mat8x8<R, B>>(&w[wi + kk * {bn}u + {}u], {bn}u);", c * 8).unwrap();
        writeln!(s, "    a{c} = coopMultiplyAdd(x0, m{c}, a{c});").unwrap();
    }
    s += "  }\n";
    for c in 0..tc {
        writeln!(s, "  coopStoreT(a{c}, &part[sg * {tile_len}u + {}u], {bn}u);", c * 8).unwrap();
    }
    let b_add = bias_expr(bias, n4, "gr", "gc");
    write!(
        s,
        "  workgroupBarrier();
  if (me < {vecs}u) {{
    let rr = me / {bn4}u;
    let cc = me % {bn4}u;
    let off = me * 4u;
    let s0 = F(part[off], part[off + 1u], part[off + 2u], part[off + 3u]);
    let s1 = F(part[{t1}u + off], part[{t1}u + off + 1u], part[{t1}u + off + 2u], part[{t1}u + off + 3u]);
    let s2 = F(part[{t2}u + off], part[{t2}u + off + 1u], part[{t2}u + off + 2u], part[{t2}u + off + 3u]);
    let s3 = F(part[{t3}u + off], part[{t3}u + off + 1u], part[{t3}u + off + 2u], part[{t3}u + off + 3u]);
    let gr = row + rr;
    let gc = (col >> 2u) + cc;
    o[(p * {rows_cap}u + gr) * {n4}u + gc] = V(act_f(s0 + s1 + s2 + s3{b_add}));
  }}
}}
",
        vecs = tile_len / 4,
        bn4 = bn / 4,
        t1 = tile_len,
        t2 = 2 * tile_len,
        t3 = 3 * tile_len,
    )
    .unwrap();
    s
}

#[allow(clippy::too_many_arguments)]
fn gemm_coop_direct(
    f16: bool,
    k: usize,
    n: usize,
    rows_cap: usize,
    (tr, tc): (usize, usize),
    block: Option<usize>,
    bias: Bias,
    act: Act,
) -> String {
    let mut s = String::from("enable wgpu_cooperative_matrix;\n") + &header(f16);
    let direct_no_epilogue = bias == Bias::None && act == Act::None;
    let out_ty = if direct_no_epilogue { "R" } else { "V" };
    s += &match bias {
        Bias::None => bindings(&[("x", "R"), ("w", "R"), ("o", out_ty)]),
        _ => bindings(&[("x", "R"), ("w", "R"), ("b", "V"), ("o", out_ty)]),
    };
    s += &act_fn(act);
    let (point, skip) = walk(block);
    let (bm, bn, n4) = (tr * 8, tc * 8, n / 4);
    let acc_ty = if direct_no_epilogue { "R" } else { "f32" };
    if !direct_no_epilogue {
        writeln!(s, "var<workgroup> scratch: array<f32, {}>;", bm * bn).unwrap();
    }
    write!(
        s,
        "
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {{
  let p = {point};
  let col = g.x * {bn}u + {skip};
  let row = g.y * {bm}u;
  let xi = (p * {rows_cap}u + row) * {k}u;
  let wi = (p * {n}u + col) * {k}u;
"
    )
    .unwrap();
    let cells = || (0..tr).flat_map(|r| (0..tc).map(move |c| (r, c)));
    for (r, c) in cells() {
        writeln!(s, "  var a{r}{c}: coop_mat8x8<{acc_ty}, C>;").unwrap();
    }
    writeln!(s, "  for (var kk = 0u; kk < {k}u; kk += 8u) {{").unwrap();
    for c in 0..tc {
        writeln!(s, "    let m{c} = coopLoadT<coop_mat8x8<R, B>>(&w[wi + kk * {bn}u + {}u], {bn}u);", c * 8).unwrap();
    }
    for r in 0..tr {
        writeln!(s, "    let x{r} = coopLoadT<coop_mat8x8<R, A>>(&x[xi + kk + {}u], {k}u);", r * 8 * k).unwrap();
    }
    for (r, c) in cells() {
        writeln!(s, "    a{r}{c} = coopMultiplyAdd(x{r}, m{c}, a{r}{c});").unwrap();
    }
    s += "  }\n";
    if direct_no_epilogue {
        writeln!(s, "  let out = (p * {rows_cap}u + row) * {n}u + col;").unwrap();
        for (r, c) in cells() {
            writeln!(s, "  coopStoreT(a{r}{c}, &o[out + {}u], {n}u);", r * 8 * n + c * 8).unwrap();
        }
        return s + "}\n";
    }
    for (r, c) in cells() {
        writeln!(s, "  coopStoreT(a{r}{c}, &scratch[{}u], {bn}u);", r * 8 * bn + c * 8).unwrap();
    }
    let b_add = bias_expr(bias, n4, "gr", "gc");
    write!(
        s,
        "  workgroupBarrier();
  for (var i = me; i < {vecs}u; i += 32u) {{
    let rr = i / {bn4}u;
    let cc = i % {bn4}u;
    let sp = rr * {bn}u + cc * 4u;
    let gr = row + rr;
    let gc = (col >> 2u) + cc;
    let raw = F(scratch[sp], scratch[sp + 1u], scratch[sp + 2u], scratch[sp + 3u]);
    o[(p * {rows_cap}u + gr) * {n4}u + gc] = V(act_f(raw{b_add}));
  }}
}}
",
        vecs = bm * (bn / 4),
        bn4 = bn / 4,
    )
    .unwrap();
    s
}

/// Gathers 3x3 neighbourhoods: `[64][c]` to `[64][9 * c]`, so a convolution becomes a matmul.
pub fn unfold(f16: bool, c4: usize) -> String {
    header(f16)
        + &bindings(&[("x", "V"), ("o", "V")])
        + &format!(
            "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let c = g.x;
  if (c >= {c4}u) {{ return; }}
  let board = g.y & ~63u;
  let r = i32((g.y >> 3u) & 7u) - 1;
  let f = i32(g.y & 7u) - 1;
  for (var k = 0; k < 9; k++) {{
    let rr = r + k / 3;
    let ff = f + k % 3;
    var v = V();
    if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {{ v = x[(board + u32(rr * 8 + ff)) * {c4}u + c]; }}
    o[(g.y * 9u + u32(k)) * {c4}u + c] = v;
  }}
}}"
        )
}

/// Winograd F(4x4, 3x3) forward transform with interpolation points 0, +-sqrt(1/2), +-sqrt(2) and
/// infinity, which lose far less f16 precision than the textbook 0, +-1, +-2. A board is four 4x4 output tiles; the result is
/// `[36 points][batch * 4 tiles][c]`.
pub fn winograd_in(f16: bool, c4: usize, tiles_cap: usize) -> String {
    let mut s = header(f16) + &bindings(&[("x", "V"), ("o", "V")]);
    s += "
fn bt(d: array<V, 6>) -> array<V, 6> {
  let d0 = F(d[0]); let d1 = F(d[1]); let d2 = F(d[2]);
  let d3 = F(d[3]); let d4 = F(d[4]); let d5 = F(d[5]);
  let a = d4 - 2.0 * d2;
  let b = 0.70710678 * d3 - 1.41421356 * d1;
  let c = d4 - 0.5 * d2;
  let e = 1.41421356 * d3 - 0.70710678 * d1;
  return array<V, 6>(V(d0 - 2.5 * d2 + d4), V(a + b), V(a - b), V(c + e), V(c - e), V(d1 - 2.5 * d3 + d5));
}
";
    write!(
        s,
        "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let c = g.x;
  let tile = g.y;
  if (c >= {c4}u || tile >= {tiles_cap}u) {{ return; }}
  let board = (tile >> 2u) * 64u;
  let r0 = i32((tile >> 1u) & 1u) * 4 - 1;
  let f0 = i32(tile & 1u) * 4 - 1;
  var t: array<array<V, 6>, 6>;
  for (var i = 0; i < 6; i++) {{
    var row: array<V, 6>;
    let r = r0 + i;
    if (r >= 0 && r < 8) {{
      for (var j = 0; j < 6; j++) {{
        let f = f0 + j;
        if (f >= 0 && f < 8) {{ row[j] = x[(board + u32(r * 8 + f)) * {c4}u + c]; }}
      }}
      row = bt(row);
    }}
    t[i] = row;
  }}
  let base = tile * {c4}u + c;
  for (var j = 0; j < 6; j++) {{
    let col = bt(array<V, 6>(t[0][j], t[1][j], t[2][j], t[3][j], t[4][j], t[5][j]));
    for (var i = 0; i < 6; i++) {{ o[u32(i * 6 + j) * {}u + base] = col[i]; }}
  }}
}}",
        tiles_cap * c4
    )
    .unwrap();
    s
}

/// Winograd inverse transform plus bias, optional skip connection and activation.
pub fn winograd_out(f16: bool, c4: usize, tiles_cap: usize, skip: bool, act: Act) -> String {
    let mut s = header(f16);
    s += &if skip {
        bindings(&[("x", "V"), ("b", "V"), ("skip", "V"), ("o", "V")])
    } else {
        bindings(&[("x", "V"), ("b", "V"), ("o", "V")])
    };
    s += &act_fn(act);
    s += "
fn at_row(d: array<V, 6>) -> array<V, 4> {
  let d0 = F(d[0]); let d1 = F(d[1]); let d2 = F(d[2]);
  let d3 = F(d[3]); let d4 = F(d[4]); let d5 = F(d[5]);
  let a = d1 + d2;
  let b = d1 - d2;
  let c = d3 + d4;
  let e = d3 - d4;
  return array<V, 4>(V(d0 + a + c), V(0.70710678 * b + 1.41421356 * e), V(0.5 * a + 2.0 * c),
                     V(0.35355339 * b + 2.82842712 * e + d5));
}
fn at_col(d: array<V, 6>) -> array<F, 4> {
  let d0 = F(d[0]); let d1 = F(d[1]); let d2 = F(d[2]);
  let d3 = F(d[3]); let d4 = F(d[4]); let d5 = F(d[5]);
  let a = d1 + d2;
  let b = d1 - d2;
  let c = d3 + d4;
  let e = d3 - d4;
  return array<F, 4>(d0 + a + c, 0.70710678 * b + 1.41421356 * e, 0.5 * a + 2.0 * c,
                     0.35355339 * b + 2.82842712 * e + d5);
}
";
    let add = if skip { " + F(skip[i])" } else { "" };
    write!(
        s,
        "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let c = g.x;
  let tile = g.y;
  if (c >= {c4}u || tile >= {tiles_cap}u) {{ return; }}
  let base = tile * {c4}u + c;
  var t: array<array<V, 4>, 6>;
  for (var i = 0u; i < 6u; i++) {{
    var row: array<V, 6>;
    for (var j = 0u; j < 6u; j++) {{ row[j] = x[(i * 6u + j) * {stride}u + base]; }}
    t[i] = at_row(row);
  }}
  let corner = (tile >> 2u) * 64u + ((tile >> 1u) & 1u) * 32u + (tile & 1u) * 4u;
  let bias = F(b[c]);
  for (var f = 0u; f < 4u; f++) {{
    let col = at_col(array<V, 6>(t[0][f], t[1][f], t[2][f], t[3][f], t[4][f], t[5][f]));
    for (var r = 0u; r < 4u; r++) {{
      let i = (corner + r * 8u + f) * {c4}u + c;
      o[i] = V(act_f(col[r] + bias{add}));
    }}
  }}
}}",
        stride = tiles_cap * c4
    )
    .unwrap();
    s
}

pub fn pool(f16: bool, c4: usize) -> String {
    header(f16)
        + &bindings(&[("x", "V"), ("o", "V")])
        + &format!(
            "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= {c4}u) {{ return; }}
  var sum = F();
  for (var s = 0u; s < 64u; s++) {{ sum += F(x[(g.y * 64u + s) * {c4}u + g.x]); }}
  o[g.y * {c4}u + g.x] = V(sum / 64.0);
}}"
        )
}

pub fn squeeze_excite(f16: bool, c4: usize, act: Act) -> String {
    header(f16)
        + &bindings(&[("x", "V"), ("se", "V"), ("skip", "V"), ("o", "V")])
        + &act_fn(act)
        + &format!(
            "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= {c4}u) {{ return; }}
  let i = g.y * {c4}u + g.x;
  let s = (g.y >> 6u) * {}u + g.x;
  let gamma = V(1.0 / (1.0 + exp(min(-F(se[s]), F(80.0)))));
  o[i] = act(gamma * x[i] + se[s + {c4}u] + skip[i]);
}}",
            2 * c4
        )
}

pub fn gate(f16: bool, c4: usize) -> String {
    header(f16)
        + &bindings(&[("x", "V"), ("m", "V"), ("a", "V"), ("o", "V")])
        + &format!(
            "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= {c4}u) {{ return; }}
  let i = g.y * {c4}u + g.x;
  let j = (g.y & 63u) * {c4}u + g.x;
  o[i] = x[i] * m[j] + a[j];
}}"
        )
}

/// Copies `c4` channels of `x` starting at `from` to position `to` of a `total`-wide output.
pub fn copy_channels(f16: bool, src4: usize, c4: usize, to: usize, total: usize) -> String {
    header(f16)
        + &bindings(&[("x", "V"), ("o", "V")])
        + &format!(
            "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= {c4}u) {{ return; }}
  o[g.y * {total}u + {to}u + g.x] = x[g.y * {src4}u + g.x];
}}"
        )
}

/// Layer normalization over a row of `alpha * x + skip`; statistics are accumulated in f32.
/// Each workgroup handles one row, caching values in registers so global memory is read once,
/// and uses hardware subgroup reductions (`simd_sum` on Metal) when available.
pub fn norm(f16: bool, c4: usize, skip: bool, alpha: f32, eps: f32, subgroup: bool) -> String {
    let mut s = header(f16);
    s += &if skip {
        bindings(&[("x", "V"), ("p", "V"), ("skip", "V"), ("o", "V")])
    } else {
        bindings(&[("x", "V"), ("p", "V"), ("o", "V")])
    };
    let add = if skip { " + F(skip[i])" } else { "" };
    let wg = if c4 > 512 { 256 } else if c4 > 128 { 64 } else { 32 };
    let iters = c4.div_ceil(wg);
    let n = (c4 * 4) as f32;
    let sgs = wg / 32;
    let reduce = if subgroup && sgs == 1 {
        "  let total = subgroupAdd(mine);".to_string()
    } else if subgroup {
        format!(
            "  let sg_sum = subgroupAdd(mine);
  if ((me & 31u) == 0u) {{ parts[me >> 5u] = sg_sum; }}
  workgroupBarrier();
  var total = vec2<f32>();
  for (var i = 0u; i < {sgs}u; i++) {{ total += parts[i]; }}"
        )
    } else {
        format!(
            "  parts[me] = mine;
  workgroupBarrier();
  var total = vec2<f32>();
  for (var i = 0u; i < {wg}u; i++) {{ total += parts[i]; }}"
        )
    };
    let parts_decl = if subgroup && sgs == 1 {
        String::new()
    } else if subgroup {
        format!("var<workgroup> parts: array<vec2<f32>, {sgs}>;\n")
    } else {
        format!("var<workgroup> parts: array<vec2<f32>, {wg}>;\n")
    };
    s + &format!(
        "
fn value(i: u32) -> F {{ return {alpha:?} * F(x[i]){add}; }}
{parts_decl}@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {{
  let base = g.x * {c4}u;
  var vals: array<F, {iters}>;
  var sum = F();
  var sq = F();
  for (var k = 0u; k < {iters}u; k++) {{
    let c = me + k * {wg}u;
    if (c < {c4}u) {{
      let v = value(base + c);
      vals[k] = v;
      sum += v;
      sq += v * v;
    }}
  }}
  let mine = vec2<f32>(dot(sum, F(1.0)), dot(sq, F(1.0)));
{reduce}
  let mean = total.x / {n:?};
  let variance = max(total.y / {n:?} - mean * mean, 0.0);
  let inv = 1.0 / sqrt(variance + {eps:?});
  for (var k = 0u; k < {iters}u; k++) {{
    let c = me + k * {wg}u;
    if (c < {c4}u) {{
      o[base + c] = V((vals[k] - mean) * inv * F(p[c]) + F(p[{c4}u + c]));
    }}
  }}
}}"
    )
}

/// Multi-head attention accelerated with 8x8 cooperative matrices in workgroup SRAM (`d <= 32` and
/// `d % 8 == 0`). One 128-invocation (4-SIMD-group) workgroup handles all 64 squares of one
/// `(head, board)` pair, loading K and V from global memory only once.
pub fn attention_coop(f16: bool, c4: usize, heads: usize, bias: bool) -> String {
    let mut s = String::from("enable wgpu_cooperative_matrix;\n") + &header(f16);
    s += &if bias { bindings(&[("x", "V"), ("bias", "V"), ("o", "V")]) } else { bindings(&[("x", "V"), ("o", "V")]) };
    let d4 = c4 / heads;
    let d = d4 * 4;
    let d8 = d / 8;
    let scale = 1.0 / (d as f32).sqrt();
    let row_v = 3 * c4;
    let v_stride = d + 8;
    let kv_len = (d * 72).max(64 * v_stride);
    let p_decl = if f16 { "var<workgroup> p_mat: array<R, 4096>;\n" } else { "" };
    let q_buf = if f16 { "p_mat" } else { "s_mat" };
    let p_buf = if f16 { "p_mat" } else { "s_mat" };
    let pre_store_barrier = if f16 { "" } else { "  workgroupBarrier();\n" };
    let add_bias = if bias {
        format!(" + F(bias[(((g.y * {heads}u + g.x) * 64u + qr) * 16u) + half_r * 8u + j])")
    } else {
        String::new()
    };
    write!(
        s,
        "
var<workgroup> kv: array<R, {kv_len}>;
var<workgroup> s_mat: array<f32, 4096>;
{p_decl}var<workgroup> row_stat: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {{
  let sg = me >> 5u;
  let board_qkv = (g.y * 64u) * {row_v}u + g.x * {d4}u;
  for (var idx = me; idx < {qd_vecs}u; idx += 128u) {{
    let sq = idx / {d4}u;
    let c = idx % {d4}u;
    let qv = x[board_qkv + sq * {row_v}u + c];
    let qdst = sq * {d}u + c * 4u;
    {q_buf}[qdst] = qv.x; {q_buf}[qdst + 1u] = qv.y; {q_buf}[qdst + 2u] = qv.z; {q_buf}[qdst + 3u] = qv.w;
    let kv_in = x[board_qkv + {c4}u + sq * {row_v}u + c];
    let dc = c * 4u;
    kv[(dc + 0u) * 72u + sq] = kv_in.x;
    kv[(dc + 1u) * 72u + sq] = kv_in.y;
    kv[(dc + 2u) * 72u + sq] = kv_in.z;
    kv[(dc + 3u) * 72u + sq] = kv_in.w;
  }}
  workgroupBarrier();
",
        qd_vecs = 64 * d4,
    )
    .unwrap();
    for r in 0..2 {
        for c in 0..8 {
            writeln!(s, "  var s{r}{c}: coop_mat8x8<f32, C>;").unwrap();
        }
    }
    writeln!(s, "  for (var kk = 0u; kk < {d}u; kk += 8u) {{").unwrap();
    for r in 0..2 {
        writeln!(s, "    let q{r} = coopLoadT<coop_mat8x8<R, A>>(&{q_buf}[(sg * 16u + {}u) * {d}u + kk], {d}u);", r * 8)
            .unwrap();
    }
    for c in 0..8 {
        writeln!(s, "    let k{c} = coopLoadT<coop_mat8x8<R, B>>(&kv[kk * 72u + {}u], 72u);", c * 8).unwrap();
    }
    for r in 0..2 {
        for c in 0..8 {
            writeln!(s, "    s{r}{c} = coopMultiplyAdd(q{r}, k{c}, s{r}{c});").unwrap();
        }
    }
    s += "  }\n";
    s += pre_store_barrier;
    for r in 0..2 {
        for c in 0..8 {
            writeln!(s, "  coopStoreT(s{r}{c}, &s_mat[(sg * 16u + {}u) * 64u + {}u], 64u);", r * 8, c * 8).unwrap();
        }
    }
    write!(
        s,
        "  workgroupBarrier();
  let qr = me >> 1u;
  let half_r = me & 1u;
  var att: array<F, 8>;
  var my_max = -1e30;
  for (var j = 0u; j < 8u; j++) {{
    let off = qr * 64u + half_r * 32u + j * 4u;
    let l = F(s_mat[off], s_mat[off + 1u], s_mat[off + 2u], s_mat[off + 3u]) * {scale:?}{add_bias};
    att[j] = l;
    my_max = max(my_max, max(max(l.x, l.y), max(l.z, l.w)));
  }}
  row_stat[me] = my_max;
  workgroupBarrier();
  let top = max(row_stat[qr * 2u], row_stat[qr * 2u + 1u]);
  var my_sum = 0.0;
  for (var j = 0u; j < 8u; j++) {{
    let e = exp(att[j] - top);
    att[j] = e;
    my_sum += dot(e, F(1.0));
  }}
  workgroupBarrier();
  row_stat[me] = my_sum;
  workgroupBarrier();
  let inv = 1.0 / (row_stat[qr * 2u] + row_stat[qr * 2u + 1u]);
  for (var j = 0u; j < 8u; j++) {{
    let p = att[j] * inv;
    let off = qr * 64u + half_r * 32u + j * 4u;
    {p_buf}[off] = R(p.x); {p_buf}[off + 1u] = R(p.y); {p_buf}[off + 2u] = R(p.z); {p_buf}[off + 3u] = R(p.w);
  }}
  for (var idx = me; idx < {qd_vecs}u; idx += 128u) {{
    let sq = idx / {d4}u;
    let c = idx % {d4}u;
    let vv = x[board_qkv + {val_off}u + sq * {row_v}u + c];
    let vdst = sq * {v_stride}u + c * 4u;
    kv[vdst] = vv.x; kv[vdst + 1u] = vv.y; kv[vdst + 2u] = vv.z; kv[vdst + 3u] = vv.w;
  }}
  workgroupBarrier();
",
        qd_vecs = 64 * d4,
        val_off = 2 * c4,
    )
    .unwrap();
    for r in 0..2 {
        for c in 0..d8 {
            writeln!(s, "  var o{r}{c}: coop_mat8x8<f32, C>;").unwrap();
        }
    }
    writeln!(s, "  for (var kk = 0u; kk < 64u; kk += 8u) {{").unwrap();
    for r in 0..2 {
        writeln!(s, "    let p{r} = coopLoadT<coop_mat8x8<R, A>>(&{p_buf}[(sg * 16u + {}u) * 64u + kk], 64u);", r * 8)
            .unwrap();
    }
    for c in 0..d8 {
        writeln!(s, "    let v{c} = coopLoadT<coop_mat8x8<R, B>>(&kv[kk * {v_stride}u + {}u], {v_stride}u);", c * 8)
            .unwrap();
    }
    for r in 0..2 {
        for c in 0..d8 {
            writeln!(s, "    o{r}{c} = coopMultiplyAdd(p{r}, v{c}, o{r}{c});").unwrap();
        }
    }
    s += "  }\n";
    s += pre_store_barrier;
    for r in 0..2 {
        for c in 0..d8 {
            writeln!(s, "  coopStoreT(o{r}{c}, &s_mat[(sg * 16u + {}u) * {d}u + {}u], {d}u);", r * 8, c * 8).unwrap();
        }
    }
    write!(
        s,
        "  workgroupBarrier();
  let out_base = (g.y * 64u) * {c4}u + g.x * {d4}u;
  for (var idx = me; idx < {qd_vecs}u; idx += 128u) {{
    let sq = idx / {d4}u;
    let c = idx % {d4}u;
    let sp = sq * {d}u + c * 4u;
    o[out_base + sq * {c4}u + c] = V(F(s_mat[sp], s_mat[sp + 1u], s_mat[sp + 2u], s_mat[sp + 3u]));
  }}
}}
",
        qd_vecs = 64 * d4,
    )
    .unwrap();
    s
}

/// Rows of `x` hold queries, keys and values. One invocation computes one query: 64 logits, their softmax, and the weighted values.
pub fn attention(f16: bool, c4: usize, heads: usize, bias: bool) -> String {
    let mut s = header(f16);
    s += &if bias { bindings(&[("x", "V"), ("bias", "V"), ("o", "V")]) } else { bindings(&[("x", "V"), ("o", "V")]) };
    let d4 = c4 / heads;
    let scale = 1.0 / ((d4 * 4) as f32).sqrt();
    // Bias layout is [batch][head][query][key / 4].
    let add = if bias {
        format!(" + F(bias[(((g.y >> 6u) * {heads}u + g.x) * 64u + (g.y & 63u)) * 16u + j])")
    } else {
        String::new()
    };
    s + &format!(
        "
@compute @workgroup_size(4, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= {heads}u) {{ return; }}
  let board = (g.y & ~63u) * {row}u + g.x * {d4}u;
  let me = g.y * {c4}u + g.x * {d4}u;
  var query: array<V, {d4}>;
  for (var i = 0u; i < {d4}u; i++) {{ query[i] = x[g.y * {row}u + g.x * {d4}u + i]; }}
  var att: array<F, 16>;
  var top = -1e30;
  for (var j = 0u; j < 16u; j++) {{
    var d = V();
    let r = board + {c4}u + j * {row4}u;
    for (var i = 0u; i < {d4}u; i++) {{
      let a = query[i];
      d += V(dot(a, x[r + i]), dot(a, x[r + {row}u + i]), dot(a, x[r + {row2}u + i]), dot(a, x[r + {row3}u + i]));
    }}
    let l = F(d) * {scale:?}{add};
    att[j] = l;
    top = max(top, max(max(l.x, l.y), max(l.z, l.w)));
  }}
  var total = 0.0;
  for (var j = 0u; j < 16u; j++) {{
    let e = exp(att[j] - top);
    att[j] = e;
    total += dot(e, F(1.0));
  }}
  var acc: array<V, {d4}>;
  for (var j = 0u; j < 16u; j++) {{
    let a = V(att[j] / total);
    let r = board + {value}u + j * {row4}u;
    for (var i = 0u; i < {d4}u; i++) {{
      acc[i] += a.x * x[r + i] + a.y * x[r + {row}u + i] + a.z * x[r + {row2}u + i] + a.w * x[r + {row3}u + i];
    }}
  }}
  for (var i = 0u; i < {d4}u; i++) {{ o[me + i] = acc[i]; }}
}}",
        row = 3 * c4,
        row2 = 6 * c4,
        row3 = 9 * c4,
        row4 = 12 * c4,
        value = 2 * c4,
    )
}

/// Every invocation computes four logits: 64x64 from-to pairs, then 8x8x3 promotions.
pub fn policy_attention(f16: bool, c4: usize) -> String {
    let scale = 1.0 / ((c4 * 4) as f32).sqrt();
    header(f16)
        + &bindings(&[("q", "V"), ("k", "V"), ("promo", "V"), ("o", "V")])
        + &format!(
            "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let board = g.x / 1072u * 64u;
  let i = g.x % 1072u;
  var d = F();
  if (i < 1024u) {{
    let source = (board + (i >> 4u)) * {c4}u;
    let to = (board + (i & 15u) * 4u) * {c4}u;
    for (var c = 0u; c < {c4}u; c++) {{
      let a = F(q[source + c]);
      d += F(dot(a, F(k[to + c])), dot(a, F(k[to + {c4}u + c])), dot(a, F(k[to + {c8}u + c])), dot(a, F(k[to + {c12}u + c])));
    }}
    o[g.x] = V(d * {scale:?});
    return;
  }}
  let source = (board + 48u + (i - 1024u) / 6u) * {c4}u;
  let first = (i - 1024u) % 6u * 4u;
  for (var j = 0u; j < 4u; j++) {{
    let to = (board + 56u + (first + j) / 3u) * {c4}u;
    let piece = (first + j) % 3u * {c4}u;
    var move_logit = 0.0;
    var offset = 0.0;
    for (var c = 0u; c < {c4}u; c++) {{
      let key = F(k[to + c]);
      move_logit += dot(F(q[source + c]), key);
      offset += dot(key, F(promo[piece + c]) + F(promo[{c12}u + c]));
    }}
    d[j] = move_logit * {scale:?} + offset;
  }}
  o[g.x] = V(d);
}}",
            c8 = 2 * c4,
            c12 = 3 * c4,
        )
}

/// Collects the heads into `stride` floats per position: 1858 policy logits, value, moves left.
pub fn output(f16: bool, policy4: usize, stride: usize, moves_left: bool) -> String {
    let mut names = vec![("policy", "V"), ("value", "V"), ("map", "u32")];
    if moves_left {
        names.push(("mlh", "V"));
    }
    names.push(("o", "f32"));
    let mlh = if moves_left { "v = f32(mlh[b].x);" } else { "" };
    header(f16)
        + &bindings(&names)
        + &format!(
            "
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  let b = g.y;
  if (i >= {stride}u) {{ return; }}
  var v = 0.0;
  if (i < 1858u) {{
    let p = map[i];
    v = f32(policy[b * {policy4}u + (p >> 2u)][p & 3u]);
  }} else if (i < 1861u) {{
    v = f32(value[b][i - 1858u]);
  }} else if (i == 1861u) {{ {mlh} }}
  o[b * {stride}u + i] = v;
}}"
        )
}
