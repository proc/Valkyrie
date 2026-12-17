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

__device__ float widen(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ ushort narrow(float f) {
    ushort h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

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
    V& v = o[row * C4 + c];
    store(v, act<A>(load(v) + load(b[B == Square ? (row & 63) * C4 + c : c])));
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

// Layer normalization over a row of `alpha * x + skip`. Each block of 32 threads handles one row.
template <class V, int C4>
__device__ void norm(float alpha, float eps, const V* x, const V* p, const V* skip, V* o) {
    __shared__ float2 parts[32];
    uint me = threadIdx.x;
    size_t base = (size_t)blockIdx.x * C4;
    auto value = [&](uint c) {
        F v = alpha * load(x[base + c]);
        if (skip) v += load(skip[base + c]);
        return v;
    };
    float2 mine = make_float2(0, 0);
    for (uint c = me; c < C4; c += 32) {
        F v = value(c);
        mine.x += sum(v);
        mine.y += dot(v, v);
    }
    parts[me] = mine;
    __syncthreads();
    float2 total = make_float2(0, 0);
    for (int i = 0; i < 32; i++) {
        total.x += parts[i].x;
        total.y += parts[i].y;
    }
    const float n = 4 * C4;
    float mean = total.x / n;
    float inv = 1.0f / sqrtf(fmaxf(total.y / n - mean * mean, 0.0f) + eps);
    for (uint c = me; c < C4; c += 32) {
        store(o[base + c], inv * (value(c) - vec(mean)) * load(p[c]) + load(p[C4 + c]));
    }
}
template <class V, int C4>
__device__ void norm(float alpha, float eps, const V* x, const V* p, V* o) {
    norm<V, C4>(alpha, eps, x, p, (const V*)0, o);
}

// Rows of `x` hold queries, keys and values. One thread computes one query: 64 logits, their
// softmax, and the weighted values. `bias` is `[batch][head][query][key / 4]`.
template <class V, int C4, int HEADS>
__device__ void attention(float scale, const V* x, const V* bias, V* o) {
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
__device__ void attention(float scale, const V* x, V* o) {
    attention<V, C4, HEADS>(scale, x, (const V*)0, o);
}

// Every thread computes four logits: 64x64 from-to pairs, then 8x8x3 promotions.
template <class V, int C4>
__device__ void policy_attention(float scale, const V* q, const V* k, const V* promo, V* o) {
    uint g = gx();
    uint board = g / 1072 * 64, i = g % 1072;
    if (i < 1024) {
        q += (board + (i >> 4)) * C4;
        k += (board + (i & 15) * 4) * C4;
        F d = vec(0);
        for (int c = 0; c < C4; c++) {
            F a = load(q[c]);
            d += make_float4(dot(a, load(k[c])), dot(a, load(k[C4 + c])), dot(a, load(k[2 * C4 + c])),
                             dot(a, load(k[3 * C4 + c])));
        }
        store(o[g], scale * d);
        return;
    }
    q += (board + 48 + (i - 1024) / 6) * C4;
    uint first = (i - 1024) % 6 * 4;
    float d[4];
    for (int j = 0; j < 4; j++) {
        const V* to = k + (board + 56 + (first + j) / 3) * C4;
        const V* piece = promo + (first + j) % 3 * C4;
        float move = 0, offset = 0;
        for (int c = 0; c < C4; c++) {
            F key = load(to[c]);
            move += dot(load(q[c]), key);
            offset += dot(key, load(piece[c]) + load(promo[3 * C4 + c]));
        }
        d[j] = move * scale + offset;
    }
    store(o[g], make_float4(d[0], d[1], d[2], d[3]));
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
