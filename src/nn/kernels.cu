// CUDA kernels. `cuda.rs` appends one `extern "C"` entry point per instantiation and compiles the
// result with NVRTC, so every size is a compile-time constant.
//
// Tensors are stored as `[batch * rows][C4]` arrays of 4-vectors `V`, where C4 is the number of
// channels divided by four and V is `ushort4` (16-bit floats) or `float4`. All arithmetic is done
// in 32 bits, which costs NVIDIA GPUs nothing extra.

typedef unsigned short ushort;
typedef unsigned int uint;
typedef float4 F;

// A kernel argument: converts to whatever pointer type the kernel declares.
struct Ptr {
    void* p;
    template <class T>
    __device__ operator T*() const { return (T*)p; }
};

__device__ __forceinline__ float widen(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ ushort narrow(float f) {
    ushort h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ uint pack_f16x2(float lo, float hi) {
    uint r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
__device__ __forceinline__ float2 unpack_f16x2(uint h2) {
    return make_float2(widen((ushort)(h2 & 0xffffu)), widen((ushort)(h2 >> 16)));
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint a0, uint a1, uint a2, uint a3,
    uint b0, uint b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ F vec(float x) { return make_float4(x, x, x, x); }
__device__ F load(const float4& v) { return v; }
__device__ F load(const ushort4& v) { return make_float4(widen(v.x), widen(v.y), widen(v.z), widen(v.w)); }
__device__ void store(float4& o, F v) { o = v; }
__device__ void store(ushort4& o, F v) { o = make_ushort4(narrow(v.x), narrow(v.y), narrow(v.z), narrow(v.w)); }

__device__ F operator+(F a, F b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ F operator-(F a, F b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
__device__ F operator*(F a, F b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ F operator*(float a, F b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
__device__ void operator+=(F& a, F b) { a = a + b; }
__device__ float dot(F a, F b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ float sum(F a) { return a.x + a.y + a.z + a.w; }
__device__ float pick(F a, uint i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }

// Position of this thread in the whole grid.
__device__ uint gx() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ uint gy() { return blockIdx.y * blockDim.y + threadIdx.y; }

// The names match the Rust enums.
enum Act { None, Relu, Relu2, Mish, Swish, Selu };
enum Bias { Channel, Square };

template <Act A>
__device__ float act(float x) {
    switch (A) {
        case Relu: return fmaxf(x, 0.0f);
        case Relu2: x = fmaxf(x, 0.0f); return x * x;
        // x * tanh(softplus(x)) rewritten with e = exp(x) as x * (e^2 + 2e) / (e^2 + 2e + 2).
        case Mish: {
            float e = expf(fminf(x, 20.0f));
            float t = e * (e + 2.0f);
            return x * (t / (t + 2.0f));
        }
        case Swish: return x / (1.0f + expf(fminf(-x, 80.0f)));
        case Selu: return 1.0507009873554805f * (x > 0.0f ? x : 1.6732632423543772f * (expf(x) - 1.0f));
        default: return x;
    }
}
template <Act A>
__device__ F act(F v) { return make_float4(act<A>(v.x), act<A>(v.y), act<A>(v.z), act<A>(v.w)); }

// Expands packed input bitboards to `[64][112]`.
template <class V, int STRIDE>
__device__ void input(const uint* in, V* o) {
    uint g = gx();
    const uint* base = in + (g >> 6) * STRIDE;
    uint word = (g & 63) >> 5, bit = g & 31;
    float rule50 = *(const float*)(base + 224);
    for (int c = 0; c < 28; c++) {
        const uint* p = base + c * 8 + word;
        F v = make_float4((p[0] >> bit) & 1, (p[2] >> bit) & 1, (p[4] >> bit) & 1, (p[6] >> bit) & 1);
        if (c == 27) v.y *= rule50;
        store(o[g * 28 + c], v);
    }
}

// Matrix product `o[p][row] = x[p][row] * w[p]` without cuBLAS; `w` is `[p][4 * N4][K4]`. Each
// thread computes four rows of one 4-vector of columns.
template <class V, int K4, int N4, int ROWS>
__device__ void gemm(const V* x, const V* w, V* o) {
    uint p = blockIdx.z, col = gx(), row = gy() * 4;
    if (col >= N4 || row >= ROWS) return;
    x += (size_t)(p * ROWS + row) * K4;
    w += (size_t)(p * N4 + col) * 4 * K4;
    o += (size_t)(p * ROWS + row) * N4 + col;
    F a[4] = {vec(0), vec(0), vec(0), vec(0)};
    for (int k = 0; k < K4; k++) {
        F w0 = load(w[k]), w1 = load(w[K4 + k]), w2 = load(w[2 * K4 + k]), w3 = load(w[3 * K4 + k]);
        for (int r = 0; r < 4; r++) {
            F v = load(x[r * K4 + k]);
            a[r] += make_float4(dot(v, w0), dot(v, w1), dot(v, w2), dot(v, w3));
        }
    }
    for (int r = 0; r < 4; r++) store(o[r * N4], a[r]);
}

// Adds the bias to a matrix product and applies the activation, in place.
template <class V, int C4, Bias B, Act A>
__device__ void finish(const V* b, V* o) {
    uint c = gx(), row = gy();
    if (c >= C4) return;
    V& v = o[(size_t)row * C4 + c];
    store(v, act<A>(load(v) + load(b[B == Square ? (row & 63) * C4 + c : c])));
}

// Vectorized 128-bit (8 halves per thread) finish for f16 with even C4.
template <int C4, Bias B, Act A>
__device__ void finish_f16x8(const ushort4* __restrict__ b, ushort4* __restrict__ o) {
    const int C8 = C4 / 2;
    uint c = gx(), row = gy();
    if (c >= C8) return;
    uint4* o8 = (uint4*)(o + (size_t)row * C4);
    const uint4* b8 = (const uint4*)(b + (B == Square ? (row & 63) * C4 : 0));
    uint4 v = o8[c];
    uint4 bv = b8[c];
    float2 f0 = unpack_f16x2(v.x), b0 = unpack_f16x2(bv.x);
    float2 f1 = unpack_f16x2(v.y), b1 = unpack_f16x2(bv.y);
    float2 f2 = unpack_f16x2(v.z), b2 = unpack_f16x2(bv.z);
    float2 f3 = unpack_f16x2(v.w), b3 = unpack_f16x2(bv.w);
    v.x = pack_f16x2(act<A>(f0.x + b0.x), act<A>(f0.y + b0.y));
    v.y = pack_f16x2(act<A>(f1.x + b1.x), act<A>(f1.y + b1.y));
    v.z = pack_f16x2(act<A>(f2.x + b2.x), act<A>(f2.y + b2.y));
    v.w = pack_f16x2(act<A>(f3.x + b3.x), act<A>(f3.y + b3.y));
    o8[c] = v;
}

// Gathers 3x3 neighbourhoods: `[64][c]` to `[64][9 * c]`, so a convolution becomes a matmul.
template <class V, int C4>
__device__ void unfold(const V* x, V* o) {
    uint c = gx(), row = gy();
    if (c >= C4) return;
    uint board = row & ~63u;
    int r = (int)((row >> 3) & 7) - 1, f = (int)(row & 7) - 1;
    for (int k = 0; k < 9; k++) {
        int rr = r + k / 3, ff = f + k % 3;
        F v = vec(0);
        if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) v = load(x[(board + rr * 8 + ff) * C4 + c]);
        store(o[(row * 9 + k) * C4 + c], v);
    }
}

// Winograd F(4x4, 3x3) with the interpolation points described in `shaders.rs`.
__device__ void forward6(const F* d, int s, F* o) {
    F a = d[4 * s] - 2.0f * d[2 * s];
    F b = 0.70710678f * d[3 * s] - 1.41421356f * d[s];
    F c = d[4 * s] - 0.5f * d[2 * s];
    F e = 1.41421356f * d[3 * s] - 0.70710678f * d[s];
    o[0] = d[0] - 2.5f * d[2 * s] + d[4 * s];
    o[1] = a + b;
    o[2] = a - b;
    o[3] = c + e;
    o[4] = c - e;
    o[5] = d[s] - 2.5f * d[3 * s] + d[5 * s];
}
__device__ void inverse6(const F* d, int s, F* o) {
    F a = d[s] + d[2 * s], b = d[s] - d[2 * s];
    F c = d[3 * s] + d[4 * s], e = d[3 * s] - d[4 * s];
    o[0] = d[0] + a + c;
    o[1] = 0.70710678f * b + 1.41421356f * e;
    o[2] = 0.5f * a + 2.0f * c;
    o[3] = 0.35355339f * b + 2.82842712f * e + d[5 * s];
}

// A board is four 4x4 output tiles; the result is `[36 points][batch * 4 tiles][c]`.
template <class V, int C4, int TILES>
__device__ void winograd_in(const V* x, V* o) {
    uint c = gx(), tile = gy();
    if (c >= C4 || tile >= TILES) return;
    uint board = (tile >> 2) * 64;
    int r0 = (int)((tile >> 1) & 1) * 4 - 1, f0 = (int)(tile & 1) * 4 - 1;
    F t[36];
    for (int i = 0; i < 6; i++) {
        F row[6];
        for (int j = 0; j < 6; j++) {
            int r = r0 + i, f = f0 + j;
            bool inside = r >= 0 && r < 8 && f >= 0 && f < 8;
            row[j] = inside ? load(x[(board + r * 8 + f) * C4 + c]) : vec(0);
        }
        forward6(row, 1, t + 6 * i);
    }
    for (int j = 0; j < 6; j++) {
        F col[6];
        forward6(t + j, 6, col);
        for (int i = 0; i < 6; i++) store(o[((size_t)(i * 6 + j) * TILES + tile) * C4 + c], col[i]);
    }
}

// Inverse transform plus bias, optional skip connection and activation.
template <class V, int C4, int TILES, Act A>
__device__ void winograd_out(const V* x, const V* b, const V* skip, V* o) {
    uint c = gx(), tile = gy();
    if (c >= C4 || tile >= TILES) return;
    F t[24];
    for (int i = 0; i < 6; i++) {
        F row[6];
        for (int j = 0; j < 6; j++) row[j] = load(x[((size_t)(i * 6 + j) * TILES + tile) * C4 + c]);
        inverse6(row, 1, t + 4 * i);
    }
    uint corner = (tile >> 2) * 64 + ((tile >> 1) & 1) * 32 + (tile & 1) * 4;
    F bias = load(b[c]);
    for (int f = 0; f < 4; f++) {
        F col[4];
        inverse6(t + f, 4, col);
        for (int r = 0; r < 4; r++) {
            uint i = (corner + r * 8 + f) * C4 + c;
            F v = col[r] + bias;
            if (skip) v += load(skip[i]);
            store(o[i], act<A>(v));
        }
    }
}
template <class V, int C4, int TILES, Act A>
__device__ void winograd_out(const V* x, const V* b, V* o) {
    winograd_out<V, C4, TILES, A>(x, b, (const V*)0, o);
}

template <class V, int C4>
__device__ void pool(const V* x, V* o) {
    uint c = gx(), board = gy();
    if (c >= C4) return;
    F total = vec(0);
    for (int s = 0; s < 64; s++) total += load(x[(board * 64 + s) * C4 + c]);
    store(o[board * C4 + c], (1.0f / 64.0f) * total);
}

template <class V, int C4, Act A>
__device__ void squeeze_excite(const V* x, const V* se, const V* skip, V* o) {
    uint c = gx(), row = gy();
    if (c >= C4) return;
    uint i = row * C4 + c, s = (row >> 6) * 2 * C4 + c;
    F g = load(se[s]);
    F gamma = make_float4(1.0f / (1.0f + expf(-g.x)), 1.0f / (1.0f + expf(-g.y)), 1.0f / (1.0f + expf(-g.z)),
                          1.0f / (1.0f + expf(-g.w)));
    store(o[i], act<A>(gamma * load(x[i]) + load(se[s + C4]) + load(skip[i])));
}

template <class V, int C4>
__device__ void gate(const V* x, const V* mul, const V* add, V* o) {
    uint c = gx(), row = gy();
    if (c >= C4) return;
    uint i = row * C4 + c, j = (row & 63) * C4 + c;
    store(o[i], load(x[i]) * load(mul[j]) + load(add[j]));
}

// Copies C4 channels of `x` to position TO of a TOTAL-wide output.
template <class V, int SRC4, int C4, int TO, int TOTAL>
__device__ void copy_channels(const V* x, V* o) {
    uint c = gx(), row = gy();
    if (c < C4) o[row * TOTAL + TO + c] = x[row * SRC4 + c];
}

// Layer normalization over a row of `alpha * x + skip`. Each warp handles one row via warp
// shuffles (8 warps = 8 rows per block, zero shared memory). With PRE, `x` is a matrix product
// that still lacks its bias and activation.
template <class V, int C4, bool SKIP, bool PRE, Bias B, Act A>
__device__ void norm(float alpha, float eps, const V* __restrict__ x, const V* __restrict__ p,
                     const V* __restrict__ skip, const V* __restrict__ bias, V* __restrict__ o) {
    uint lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint row = blockIdx.x * 8 + warp;
    size_t base = (size_t)row * C4;
    F mine[(C4 + 31) / 32];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (uint c = lane, i = 0; c < C4; c += 32, i++) {
        F v = load(x[base + c]);
        if (PRE) v = act<A>(v + load(bias[B == Square ? (row & 63) * C4 + c : c]));
        v = alpha * v;
        if (SKIP) v += load(skip[base + c]);
        mine[i] = v;
        s1 += sum(v);
        s2 += dot(v, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s1 += __shfl_xor_sync(0xffffffff, s1, off);
        s2 += __shfl_xor_sync(0xffffffff, s2, off);
    }
    const float inv_n = 1.0f / (float)(4 * C4);
    float mean = s1 * inv_n;
    float inv = rsqrtf(fmaxf(s2 * inv_n - mean * mean, 0.0f) + eps);
    #pragma unroll
    for (uint c = lane, i = 0; c < C4; c += 32, i++) {
        store(o[base + c], inv * (mine[i] - vec(mean)) * load(p[c]) + load(p[C4 + c]));
    }
}

// 128-bit vectorized LayerNorm for f16 with even C4 (8 halves per load/store, 8 warps/block).
template <int C4, bool SKIP, bool PRE, Bias B, Act A>
__device__ void norm_f16x8(float alpha, float eps, const ushort4* __restrict__ x, const ushort4* __restrict__ p,
                           const ushort4* __restrict__ skip, const ushort4* __restrict__ bias,
                           ushort4* __restrict__ o) {
    const int C8 = C4 / 2;
    uint lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint row = blockIdx.x * 8 + warp;
    size_t base = (size_t)row * C8;
    const uint4* x8 = (const uint4*)x + base;
    const uint4* sk8 = (const uint4*)skip + base;
    const uint4* b8 = (const uint4*)(bias + (B == Square ? (row & 63) * C4 : 0));
    const uint4* g8 = (const uint4*)p;
    const uint4* bt8 = (const uint4*)(p + C4);
    uint4* o8 = (uint4*)o + base;

    F m0[(C8 + 31) / 32], m1[(C8 + 31) / 32];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (uint c = lane, i = 0; c < C8; c += 32, i++) {
        uint4 xv = x8[c];
        float2 x0 = unpack_f16x2(xv.x), x1 = unpack_f16x2(xv.y);
        float2 x2 = unpack_f16x2(xv.z), x3 = unpack_f16x2(xv.w);
        F v0 = make_float4(x0.x, x0.y, x1.x, x1.y);
        F v1 = make_float4(x2.x, x2.y, x3.x, x3.y);
        if (PRE) {
            uint4 bv = b8[c];
            float2 b0 = unpack_f16x2(bv.x), b1 = unpack_f16x2(bv.y);
            float2 b2 = unpack_f16x2(bv.z), b3 = unpack_f16x2(bv.w);
            v0 = act<A>(v0 + make_float4(b0.x, b0.y, b1.x, b1.y));
            v1 = act<A>(v1 + make_float4(b2.x, b2.y, b3.x, b3.y));
        }
        v0 = alpha * v0;
        v1 = alpha * v1;
        if (SKIP) {
            uint4 kv = sk8[c];
            float2 k0 = unpack_f16x2(kv.x), k1 = unpack_f16x2(kv.y);
            float2 k2 = unpack_f16x2(kv.z), k3 = unpack_f16x2(kv.w);
            v0 += make_float4(k0.x, k0.y, k1.x, k1.y);
            v1 += make_float4(k2.x, k2.y, k3.x, k3.y);
        }
        m0[i] = v0;
        m1[i] = v1;
        s1 += sum(v0) + sum(v1);
        s2 += dot(v0, v0) + dot(v1, v1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s1 += __shfl_xor_sync(0xffffffff, s1, off);
        s2 += __shfl_xor_sync(0xffffffff, s2, off);
    }
    const float inv_n = 1.0f / (float)(4 * C4);
    float mean = s1 * inv_n;
    float inv = rsqrtf(fmaxf(s2 * inv_n - mean * mean, 0.0f) + eps);
    F mv = vec(mean);
    #pragma unroll
    for (uint c = lane, i = 0; c < C8; c += 32, i++) {
        uint4 gv = g8[c], tv = bt8[c];
        float2 g0 = unpack_f16x2(gv.x), g1 = unpack_f16x2(gv.y);
        float2 g2 = unpack_f16x2(gv.z), g3 = unpack_f16x2(gv.w);
        float2 t0 = unpack_f16x2(tv.x), t1 = unpack_f16x2(tv.y);
        float2 t2 = unpack_f16x2(tv.z), t3 = unpack_f16x2(tv.w);
        F r0 = inv * (m0[i] - mv) * make_float4(g0.x, g0.y, g1.x, g1.y) + make_float4(t0.x, t0.y, t1.x, t1.y);
        F r1 = inv * (m1[i] - mv) * make_float4(g2.x, g2.y, g3.x, g3.y) + make_float4(t2.x, t2.y, t3.x, t3.y);
        uint4 out;
        out.x = pack_f16x2(r0.x, r0.y);
        out.y = pack_f16x2(r0.z, r0.w);
        out.z = pack_f16x2(r1.x, r1.y);
        out.w = pack_f16x2(r1.z, r1.w);
        o8[c] = out;
    }
}

#if __CUDA_ARCH__ >= 800
// Fused FlashAttention using SM80+ Tensor Cores (mma.sync.aligned.m16n8k16).
// One block of 128 threads (4 warps) computes one head of one board (64 queries x 64 keys x D).
template <int C4, int HEADS, bool SMOLGEN, bool QKV_BIAS>
__device__ void attention_mma(float scale, const ushort4* x, const ushort4* smolgen, const ushort4* bias, ushort4* o) {
    const int D4 = C4 / HEADS;
    const int D = 4 * D4;
    const int D_H2 = 2 * D4;
    const int D_STRIDE = D_H2 + 1;
    __shared__ union {
        struct {
            uint q[64 * D_STRIDE];
            uint k[64 * D_STRIDE];
        } qk;
        uint v[D * 33];
    } smem;

    uint head = blockIdx.x, board = blockIdx.y;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint gid = lane >> 2, t = lane & 3;
    const ushort4* x_head = x + (size_t)board * 64 * 3 * C4 + head * D4;
    const ushort4* b_head = bias + head * D4;

    // Load Q (scaled, + optional bias) and K (+ optional bias) into shared memory.
    #pragma unroll
    for (int idx = tid; idx < 64 * D4; idx += 128) {
        int sq = idx / D4, d4 = idx % D4;
        const ushort4* rx = x_head + (size_t)sq * 3 * C4;
        F qv = load(rx[d4]);
        if (QKV_BIAS) qv += load(b_head[d4]);
        qv = scale * qv;
        smem.qk.q[sq * D_STRIDE + 2 * d4] = pack_f16x2(qv.x, qv.y);
        smem.qk.q[sq * D_STRIDE + 2 * d4 + 1] = pack_f16x2(qv.z, qv.w);
        if (QKV_BIAS) {
            F kv = load(rx[C4 + d4]) + load(b_head[C4 + d4]);
            smem.qk.k[sq * D_STRIDE + 2 * d4] = pack_f16x2(kv.x, kv.y);
            smem.qk.k[sq * D_STRIDE + 2 * d4 + 1] = pack_f16x2(kv.z, kv.w);
        } else {
            uint2 kv = *(const uint2*)(rx + C4 + d4);
            smem.qk.k[sq * D_STRIDE + 2 * d4] = kv.x;
            smem.qk.k[sq * D_STRIDE + 2 * d4 + 1] = kv.y;
        }
    }
    __syncthreads();

    // S = Q * K^T: each warp computes 16 query rows x 64 keys (8 tiles of n=8).
    float s[8][4];
    #pragma unroll
    for (int tn = 0; tn < 8; tn++) s[tn][0] = s[tn][1] = s[tn][2] = s[tn][3] = 0.0f;
    int r0 = warp * 16 + gid;
    #pragma unroll
    for (int k16 = 0; k16 < D / 16; k16++) {
        int col0 = k16 * 8 + t;
        uint a0 = smem.qk.q[r0 * D_STRIDE + col0];
        uint a1 = smem.qk.q[(r0 + 8) * D_STRIDE + col0];
        uint a2 = smem.qk.q[r0 * D_STRIDE + col0 + 4];
        uint a3 = smem.qk.q[(r0 + 8) * D_STRIDE + col0 + 4];
        #pragma unroll
        for (int tn = 0; tn < 8; tn++) {
            int kr = tn * 8 + gid;
            uint b0 = smem.qk.k[kr * D_STRIDE + col0];
            uint b1 = smem.qk.k[kr * D_STRIDE + col0 + 4];
            mma_m16n8k16(s[tn][0], s[tn][1], s[tn][2], s[tn][3], a0, a1, a2, a3, b0, b1);
        }
    }

    if (SMOLGEN) {
        const uint* sg = (const uint*)smolgen + ((size_t)(board * HEADS + head) * 64) * 32;
        const uint* sg0 = sg + r0 * 32 + t;
        const uint* sg1 = sg + (r0 + 8) * 32 + t;
        #pragma unroll
        for (int tn = 0; tn < 8; tn++) {
            float2 g0 = unpack_f16x2(sg0[tn * 4]);
            float2 g1 = unpack_f16x2(sg1[tn * 4]);
            s[tn][0] += g0.x;
            s[tn][1] += g0.y;
            s[tn][2] += g1.x;
            s[tn][3] += g1.y;
        }
    }

    // Warp-local softmax across the 4 threads that share each query row.
    float m0 = -1e30f, m1 = -1e30f;
    #pragma unroll
    for (int tn = 0; tn < 8; tn++) {
        m0 = fmaxf(m0, fmaxf(s[tn][0], s[tn][1]));
        m1 = fmaxf(m1, fmaxf(s[tn][2], s[tn][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int tn = 0; tn < 8; tn++) {
        s[tn][0] = __expf(s[tn][0] - m0);
        s[tn][1] = __expf(s[tn][1] - m0);
        s[tn][2] = __expf(s[tn][2] - m1);
        s[tn][3] = __expf(s[tn][3] - m1);
        sum0 += s[tn][0] + s[tn][1];
        sum1 += s[tn][2] + s[tn][3];
    }
    sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
    float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;

    uint p[4][4];
    #pragma unroll
    for (int tk = 0; tk < 4; tk++) {
        int tn0 = 2 * tk, tn1 = 2 * tk + 1;
        p[tk][0] = pack_f16x2(s[tn0][0] * inv0, s[tn0][1] * inv0);
        p[tk][1] = pack_f16x2(s[tn0][2] * inv1, s[tn0][3] * inv1);
        p[tk][2] = pack_f16x2(s[tn1][0] * inv0, s[tn1][1] * inv0);
        p[tk][3] = pack_f16x2(s[tn1][2] * inv1, s[tn1][3] * inv1);
    }

    // Reuse shared memory for transposed V: [D][66 halves] (33 uints per row).
    __syncthreads();
    ushort* sv = (ushort*)smem.v;
    #pragma unroll
    for (int idx = tid; idx < 64 * D4; idx += 128) {
        int sq = idx / D4, d4 = idx % D4;
        ushort4 raw = x_head[(size_t)sq * 3 * C4 + 2 * C4 + d4];
        if (QKV_BIAS) {
            F vv = load(raw) + load(b_head[2 * C4 + d4]);
            raw = make_ushort4(narrow(vv.x), narrow(vv.y), narrow(vv.z), narrow(vv.w));
        }
        int d0 = d4 * 4;
        sv[(d0 + 0) * 66 + sq] = raw.x;
        sv[(d0 + 1) * 66 + sq] = raw.y;
        sv[(d0 + 2) * 66 + sq] = raw.z;
        sv[(d0 + 3) * 66 + sq] = raw.w;
    }
    __syncthreads();

    // O = P * V: each warp computes 16 rows x D cols.
    float acc[D / 8][4];
    #pragma unroll
    for (int tn = 0; tn < D / 8; tn++) acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
    #pragma unroll
    for (int tk = 0; tk < 4; tk++) {
        int kcol = tk * 8 + t;
        #pragma unroll
        for (int tn = 0; tn < D / 8; tn++) {
            int dr = tn * 8 + gid;
            uint b0 = smem.v[dr * 33 + kcol];
            uint b1 = smem.v[dr * 33 + kcol + 4];
            mma_m16n8k16(acc[tn][0], acc[tn][1], acc[tn][2], acc[tn][3],
                         p[tk][0], p[tk][1], p[tk][2], p[tk][3], b0, b1);
        }
    }

    uint* out_u = (uint*)o;
    size_t row0_off = (size_t)(board * 64 + r0) * (2 * C4) + head * D_H2;
    size_t row1_off = (size_t)(board * 64 + r0 + 8) * (2 * C4) + head * D_H2;
    #pragma unroll
    for (int tn = 0; tn < D / 8; tn++) {
        out_u[row0_off + tn * 4 + t] = pack_f16x2(acc[tn][0], acc[tn][1]);
        out_u[row1_off + tn * 4 + t] = pack_f16x2(acc[tn][2], acc[tn][3]);
    }
}
#endif

// Rows of `x` hold queries, keys and values. A block handles one head of one position, and each
// of its 64 threads one query: 64 logits, their softmax, and the weighted values. The keys and
// then the values are shared, widened once. `smolgen` is `[batch][head][query][key / 4]`. With QKV_BIAS,
// `x` is a matrix product that still lacks its bias.
template <class V, int C4, int HEADS, bool SMOLGEN, bool QKV_BIAS>
__device__ void attention(float scale, const V* x, const V* smolgen, const V* bias, V* o) {
    const int D4 = C4 / HEADS;
    // Holds the keys first and the values after, to leave room for more blocks at a time.
    __shared__ F shared[64 * D4];
    uint head = gx(), row = gy(), square = threadIdx.y;
    x += (size_t)row * 3 * C4 + head * D4;
    bias += head * D4;
    F q[D4];
    for (int i = 0; i < D4; i++) {
        F a = load(x[i]), k = load(x[C4 + i]);
        if (QKV_BIAS) {
            a += load(bias[i]);
            k += load(bias[C4 + i]);
        }
        q[i] = scale * a;
        shared[square * D4 + i] = k;
    }
    __syncthreads();
    F logits[16];
    float top = -1e30f;
    for (int j = 0; j < 16; j++) {
        const F* k = shared + 4 * j * D4;
        F d = vec(0);
        for (int i = 0; i < D4; i++) {
            d += make_float4(dot(q[i], k[i]), dot(q[i], k[D4 + i]), dot(q[i], k[2 * D4 + i]), dot(q[i], k[3 * D4 + i]));
        }
        logits[j] = d;
    }
    if (SMOLGEN) {
        smolgen += (size_t)(((row >> 6) * HEADS + head) * 64 + square) * 16;
        for (int j = 0; j < 16; j++) logits[j] += load(smolgen[j]);
    }
    for (int j = 0; j < 16; j++) {
        F d = logits[j];
        top = fmaxf(top, fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
    }
    float total = 0;
    for (int j = 0; j < 16; j++) {
        F l = logits[j] - vec(top);
        logits[j] = make_float4(expf(l.x), expf(l.y), expf(l.z), expf(l.w));
        total += sum(logits[j]);
    }
    __syncthreads();
    for (int i = 0; i < D4; i++) {
        F v = load(x[2 * C4 + i]);
        if (QKV_BIAS) v += load(bias[2 * C4 + i]);
        shared[square * D4 + i] = v;
    }
    __syncthreads();
    float inv = 1.0f / total;
    F acc[D4];
    for (int i = 0; i < D4; i++) acc[i] = vec(0);
    for (int j = 0; j < 16; j++) {
        const F* v = shared + 4 * j * D4;
        F a = inv * logits[j];
        for (int i = 0; i < D4; i++) acc[i] += a.x * v[i] + a.y * v[D4 + i] + a.z * v[2 * D4 + i] + a.w * v[3 * D4 + i];
    }
    o += (size_t)row * C4 + head * D4;
    for (int i = 0; i < D4; i++) store(o[i], acc[i]);
}

// The same for heads too wide to share: every thread reads the keys and values it needs.
template <class V, int C4, int HEADS>
__device__ void attention_direct(float scale, const V* x, const V* bias, V* o) {
    const int D4 = C4 / HEADS, ROW = 3 * C4;
    uint head = gx(), row = gy();
    if (head >= HEADS) return;
    const V* query = x + (size_t)row * ROW + head * D4;
    const V* keys = x + (size_t)(row & ~63u) * ROW + C4 + head * D4;
    const V* values = keys + C4;
    if (bias) bias += (size_t)(((row >> 6) * HEADS + head) * 64 + (row & 63)) * 16;
    F q[D4];
    for (int i = 0; i < D4; i++) q[i] = load(query[i]);
    F att[16];
    float top = -1e30f;
    for (int j = 0; j < 16; j++) {
        const V* k = keys + j * 4 * ROW;
        F d = vec(0);
        for (int i = 0; i < D4; i++) {
            d += make_float4(dot(q[i], load(k[i])), dot(q[i], load(k[ROW + i])), dot(q[i], load(k[2 * ROW + i])),
                             dot(q[i], load(k[3 * ROW + i])));
        }
        d = scale * d;
        if (bias) d += load(bias[j]);
        att[j] = d;
        top = fmaxf(top, fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
    }
    float total = 0;
    for (int j = 0; j < 16; j++) {
        F l = att[j] - vec(top);
        att[j] = make_float4(expf(l.x), expf(l.y), expf(l.z), expf(l.w));
        total += sum(att[j]);
    }
    float inv = 1.0f / total;
    F acc[D4];
    for (int i = 0; i < D4; i++) acc[i] = vec(0);
    for (int j = 0; j < 16; j++) {
        const V* v = values + j * 4 * ROW;
        F a = inv * att[j];
        for (int i = 0; i < D4; i++) {
            acc[i] += a.x * load(v[i]) + a.y * load(v[ROW + i]) + a.z * load(v[2 * ROW + i]) + a.w * load(v[3 * ROW + i]);
        }
    }
    for (int i = 0; i < D4; i++) store(o[(size_t)row * C4 + head * D4 + i], acc[i]);
}
template <class V, int C4, int HEADS>
__device__ void attention_direct(float scale, const V* x, V* o) {
    attention_direct<V, C4, HEADS>(scale, x, (const V*)0, o);
}

// The policy is 1072 4-vectors of logits per position: 64x64 from-to pairs, then 8x8x3 promotions.
// Every thread computes one vector. This one does the pairs, when cuBLAS does not.
template <class V, int C4>
__device__ void policy_moves(float scale, const V* q, const V* k, V* o) {
    uint g = gx();
    uint board = g / 1024, i = g % 1024;
    q += (board * 64 + (i >> 4)) * C4;
    k += (board * 64 + (i & 15) * 4) * C4;
    F d = vec(0);
    for (int c = 0; c < C4; c++) {
        F a = load(q[c]);
        d += make_float4(dot(a, load(k[c])), dot(a, load(k[C4 + c])), dot(a, load(k[2 * C4 + c])),
                         dot(a, load(k[3 * C4 + c])));
    }
    store(o[board * 1072 + i], scale * d);
}

// Computes the 8x8x3 promotion logits per position: one block of 64 threads per board.
// Threads 0..23 compute the 8x3 promotion piece offsets into shared memory, then threads 0..47
// combine them with the already-computed 64x64 move logits in `o`.
template <class V, int C4>
__device__ void policy_promotions(float scale, const V* q, const V* k, const V* promo, V* o) {
    __shared__ float offsets[24];
    uint board = blockIdx.x, tid = threadIdx.x;
    if (tid < 24) {
        uint to_sq = tid / 3, piece = tid % 3;
        const V* kv = k + (size_t)(board * 64 + 56 + to_sq) * C4;
        const V* pv = promo + piece * C4;
        const V* pb = promo + 3 * C4;
        float off = 0.0f;
        for (int c = 0; c < C4; c++) {
            off += dot(load(kv[c]), load(pv[c]) + load(pb[c]));
        }
        offsets[tid] = off;
    }
    __syncthreads();
    if (tid < 48) {
        uint from_sq = 48 + tid / 6;
        uint first = (tid % 6) * 4;
        float d[4];
        const V* move_row = o + (size_t)board * 1072 + from_sq * 16;
        for (int j = 0; j < 4; j++) {
            uint idx = first + j;
            uint to_sq = 56 + idx / 3;
            float base = pick(load(move_row[to_sq >> 2]), to_sq & 3);
            d[j] = base + offsets[idx];
        }
        store(o[(size_t)board * 1072 + 1024 + tid], make_float4(d[0], d[1], d[2], d[3]));
    }
}

// Collects the heads into STRIDE floats per position: 1858 policy logits, value, moves left.
template <class V, int POLICY4, int STRIDE>
__device__ void output(const V* policy, const V* value, const uint* map, const V* mlh, float* o) {
    uint i = gx(), b = gy();
    if (i >= STRIDE) return;
    float v = 0;
    if (i < 1858) {
        v = pick(load(policy[b * POLICY4 + (map[i] >> 2)]), map[i] & 3);
    } else if (i < 1861) {
        v = pick(load(value[b]), i - 1858);
    } else if (i == 1861 && mlh) {
        v = load(mlh[b]).x;
    }
    o[b * STRIDE + i] = v;
}
template <class V, int POLICY4, int STRIDE>
__device__ void output(const V* policy, const V* value, const uint* map, float* o) {
    output<V, POLICY4, STRIDE>(policy, value, map, (const V*)0, o);
}
