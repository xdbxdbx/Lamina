// src/nemochonk/nemochonk_kernels.cuh - NemoChonk's own kernels, in fast math
// as ggml-cuda: the hyper-connections' reads and writes of the residual streams, the norms, the gated DeltaProduct's
// conv and its recurrence, the attention's cells, the indexer's scores and their top-k, multi-query attention over a
// row's cells, the MLPs' clamped relu^2.  llama.cpp's src/models/nemochonk.cpp is the reference.
#pragma once

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/fa_q8.cuh"
#include "lamina/kernels/q8_rows.hpp"
#include "lamina/kernels/warp.cuh"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nck {

using namespace lamina::nemochonk::sizes;
using lamina::kernels::relu2_soft;
using lamina::kernels::sigmoid_fast;
using lamina::kernels::silu_fast;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;
namespace fa_q8 = lamina::kernels::fa_q8;
namespace q8_rows = lamina::kernels::q8_rows;

constexpr int kThreads = 256;
constexpr unsigned kFull = 0xffffffffu;

inline unsigned blocks(int64_t n, int threads = kThreads) { return (unsigned) ((n + threads - 1) / threads); }

/// The sum of v over a block of up to 1024 threads (a multiple of 32), every thread's; `sh` 32 floats
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();   // (sh's last reads done)
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    return warp_sum(lane < nw ? sh[lane] : 0.f);
}

// ------------------------------------------------------------------------------------------- the residual streams
// The streams are [rows][kStreams][n] floats.  A layer part reads them (the weights' sum of the streams, RMS-normed
// and scaled by its norm) and writes its output back (each stream the mix of the old ones plus the output's weight
// times the output).

/// A write of a part's output `upd` [rows][n], plus `upd2` where it has a second one, back into the streams (upd null:
/// none)
struct HcWrite {
    const float *mix = nullptr, *w = nullptr, *upd = nullptr, *upd2 = nullptr;
};
/// A read of the streams into `out` [rows][n] (out null: none)
struct HcRead {
    const float *w = nullptr, *norm = nullptr;
    float* out = nullptr;
};

/// The small weights of k_hc's write and reads in registers, loaded once: the streams' stores could alias them
struct HcWeights {
    float mix[kStreams * kStreams], w[kStreams], r0[kStreams], r1[kStreams];
    __device__ __forceinline__ HcWeights(const HcWrite& wr, const HcRead& a, const HcRead& b) {
#pragma unroll
        for (int i = 0; i < kStreams * kStreams; ++i) mix[i] = wr.upd ? wr.mix[i] : 0.f;
#pragma unroll
        for (int i = 0; i < kStreams; ++i) {
            w[i] = wr.upd ? wr.w[i] : 0.f;
            r0[i] = a.out ? a.w[i] : 0.f;
            r1[i] = b.out ? b.w[i] : 0.f;
        }
    }
};

/// Stream i's value after a write: llama.cpp's F32 GEMM of the mix, the output's product added after it
__device__ __forceinline__ float hc_mixed(const HcWeights& hw, int i, float s0, float s1, float s2, float u) {
    const float* m = hw.mix + i * kStreams;
    return __fadd_rn(fmaf(m[2], s2, fmaf(m[1], s1, m[0] * s0)), __fmul_rn(hw.w[i], u));
}
/// A read's sum in llama.cpp's MMVF order: lanes 0, 1, 2 folded as (0 + 2) + 1
__device__ __forceinline__ float hc_sum(const float (&w)[kStreams], float s0, float s1, float s2) {
    return __fadd_rn(__fadd_rn(w[0] * s0, w[2] * s2), w[1] * s1);
}

constexpr int kRowThreads = 1024;   // k_hc's and k_layer_norm's block: a row in few passes, each waits for its loads

/// k_hc's dynamic shared memory: the reads' rows of n floats
inline size_t hc_smem(int n, int reads) { return (size_t) reads * n * sizeof(float); }

/// A row a block: the write first, then up to two reads (r1 only beside r0) of the streams it leaves, held in shared
/// memory until their RMS is known.  The squares are summed as kThreads threads a row would.
__global__ void __launch_bounds__(kRowThreads) k_hc(float* hs, int n, HcWrite wr, HcRead r0, HcRead r1, float eps) {
    extern __shared__ float held[];
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = hs + t * kStreams * n;
    const float* u = wr.upd ? wr.upd + t * n : nullptr;
    const float* u2 = wr.upd2 ? wr.upd2 + t * n : nullptr;
    float* o0 = r0.out ? r0.out + t * n : nullptr;
    float* o1 = r1.out ? r1.out + t * n : nullptr;
    const HcWeights hw(wr, r0, r1);
    for (int c = tid; c < n; c += blockDim.x) {
        float s0 = row[c], s1 = row[n + c], s2 = row[2 * n + c];
        if (u) {
            const float uc = u2 ? __fadd_rn(u[c], u2[c]) : u[c];
            const float n0 = hc_mixed(hw, 0, s0, s1, s2, uc), n1 = hc_mixed(hw, 1, s0, s1, s2, uc);
            s2 = hc_mixed(hw, 2, s0, s1, s2, uc);
            s0 = n0;
            s1 = n1;
            row[c] = s0;
            row[n + c] = s1;
            row[2 * n + c] = s2;
        }
        if (o0) held[c] = hc_sum(hw.r0, s0, s1, s2);
        if (o1) held[n + c] = hc_sum(hw.r1, s0, s1, s2);
    }
    if (o0 == nullptr) return;   // (the same for the whole block)
    __syncthreads();
    const auto rms_scale = [&](const float* v) {
        float ss = 0.f;
        if (tid < kThreads)
            for (int c = tid; c < n; c += kThreads) ss += v[c] * v[c];
        return rsqrtf(block_sum(ss, sh) / (float) n + eps);
    };
    const float sc0 = rms_scale(held);
    const float sc1 = o1 ? rms_scale(held + n) : 0.f;
    for (int c = tid; c < n; c += blockDim.x) {
        o0[c] = sc0 * held[c] * r0.norm[c];
        if (o1) o1[c] = sc1 * held[n + c] * r1.norm[c];
    }
}

/// The embedding's rows `x` [rows][n] as every stream of theirs
__global__ void k_streams(const float* x, float* hs, int n, int rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n) return;
    const int64_t t = i / n, c = i % n;
    const float v = x[i];
    float* row = hs + t * kStreams * n;
    row[c] = v;
    row[n + c] = v;
    row[2 * n + c] = v;
}

/// y[t] = rms_norm(x[t]) * w over rows of n (a row a block; y may be x)
__global__ void __launch_bounds__(kThreads) k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    const float* xr = x + t * n;
    float ss = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) ss += xr[c] * xr[c];
    const float sc = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x) y[t * n + c] = sc * xr[c] * w[c];
}

/// The mean and variance of a row of n as ggml-cuda's norm_f32 takes them (the sums of x and x^2 in one pass, by
/// kThreads threads at most)
__device__ __forceinline__ float2 mean_inv_std(const float* x, int n, float eps, float* sh) {
    const int threads = min((int) blockDim.x, kThreads);
    float s = 0.f, s2 = 0.f;
    if (threadIdx.x < threads)
        for (int c = threadIdx.x; c < n; c += threads) {
            s += x[c];
            s2 += x[c] * x[c];
        }
    s = block_sum(s, sh);
    s2 = block_sum(s2, sh);
    const float mean = s / (float) n, var = s2 / (float) n - mean * mean;
    return make_float2(mean, rsqrtf(var + eps));
}

/// k_layer_norm's dynamic shared memory: a row of n floats
inline size_t layer_norm_smem(int n) { return (size_t) n * sizeof(float); }

/// k_layer_norm's threads a row: a few rows wait for their loads, a chunk's keep the memory busy
inline int layer_norm_threads(int rows) { return rows <= kMaxT ? kRowThreads : kThreads; }

/// y[t] = layer_norm(x[t]) * w + b over rows of n (a row a block, held in shared memory until its mean is known)
__global__ void __launch_bounds__(kRowThreads) k_layer_norm(const float* x, const float* w, const float* b, float* y,
                                                            int n, float eps) {
    extern __shared__ float held[];
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    for (int c = threadIdx.x; c < n; c += blockDim.x) held[c] = x[t * n + c];
    __syncthreads();
    const float2 mi = mean_inv_std(held, n, eps, sh);
    for (int c = threadIdx.x; c < n; c += blockDim.x) y[t * n + c] = (held[c] - mi.x) * mi.y * w[c] + b[c];
}

/// x = relu(c tanh(x / c))^2 in place (the MLPs' activation)
__global__ void k_relu2(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = relu2_soft(x[i], lamina::nemochonk::kReluClamp);
}

/// y += a, or a + b where there is a b
__global__ void k_add(float* y, const float* a, const float* b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] + (b ? __fadd_rn(a[i], b[i]) : a[i]);
}

/// The MTP block's input rows (a block a row): cat[t] = [rms(e[t]) enorm | rms(h(t)) hnorm], h(t) row t of h0 for
/// t < nh, else row t - nh of h1
__global__ void __launch_bounds__(kThreads) k_mtp_in(const float* e, const float* h0, int nh, const float* h1,
                                                     const float* enorm, const float* hnorm, float* cat, int n,
                                                     float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* er = e + (size_t) t * n;
    const float* hr = t < nh ? h0 + (size_t) t * n : h1 + (size_t) (t - nh) * n;
    float se = 0.f, sq = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        se += er[c] * er[c];
        sq += hr[c] * hr[c];
    }
    const float ce = rsqrtf(block_sum(se, sh) / (float) n + eps);
    const float ch = rsqrtf(block_sum(sq, sh) / (float) n + eps);
    float* out = cat + (size_t) t * 2 * n;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        out[c] = ce * er[c] * enorm[c];
        out[n + c] = ch * hr[c] * hnorm[c];
    }
}

// ------------------------------------------------------------------------------------------- the gated DeltaProduct
// Its conv's channels are [q (nq) | the steps' k (nk) | the steps' v (nv)], three products' rows; its conv state the
// kConvTail rows before a forward's first, [kConvTail][channels].
constexpr int kConvTaps = 4;
constexpr int kConvTail = kConvTaps - 1;

struct ConvIn {
    const float *q, *k, *v;
    int nq, nk, nv;
    __device__ __forceinline__ int channels() const { return nq + nk + nv; }
    __device__ __forceinline__ float at(int t, int c) const {
        if (c < nq) return q[(size_t) t * nq + c];
        c -= nq;
        if (c < nk) return k[(size_t) t * nk + c];
        return v[(size_t) t * nv + (c - nk)];
    }
};

constexpr int kSteps = (int) lamina::nemochonk::kHouseholder;
constexpr int kGdpVecs = 1 + kSteps;               // a token's head: q, then the steps' k
constexpr float kQkScale = 0.08838834764831845f;   // 1 / sqrt(kSsmState)
constexpr int kConvThreads = 2 * kSsmState;        // k_gdp_conv's block: two vectors' channels
constexpr int kConvRows = 16;                      // ... and a prompt chunk's rows
constexpr float kSoftplusLinear = 20.f;            // softplus(x) = x from here (ggml's)

/// y[t][c] = silu(sum_j taps[c][j] x[t - 3 + j][c]), the rows before the first from `state` (ggml_ssm_conv's sum);
/// q's and the k's vectors (the first nq + nk channels, kSsmState each: a block's halves) L2-normed (llama.cpp's
/// build_gdn_l2_norm: an RMS norm of eps / 128, then 1 / sqrt(128)).  A block takes `per` rows of its channels, a
/// thread keeping the kConvTail rows before in registers: grid (blocks(C, kConvThreads), ceil(T / per)).
__global__ void __launch_bounds__(kConvThreads) k_gdp_conv(ConvIn in, const float* taps, const float* state, float* y,
                                                           float eps, int T, int per) {
    constexpr int kWarps = kSsmState / 32;
    __shared__ float part[kConvThreads / 32];
    const int C = in.channels(), tid = threadIdx.x, c = blockIdx.x * kConvThreads + tid;
    const int half = tid / kSsmState, first = blockIdx.x * kConvThreads + half * kSsmState;
    const bool here = c < C, normed = first < in.nq + in.nk;   // (a whole half: nq and nk are multiples of kSsmState)
    const auto at = [&](int r) { return r >= 0 ? in.at(r, c) : state[(size_t) (kConvTail + r) * C + c]; };
    const int t0 = blockIdx.y * per, t1 = min(T, t0 + per);
    float x[kConvTaps] = {}, w[kConvTaps] = {};
    if (here) {
#pragma unroll
        for (int j = 0; j < kConvTaps; ++j) w[j] = taps[(size_t) c * kConvTaps + j];
#pragma unroll
        for (int j = 0; j < kConvTail; ++j) x[j + 1] = at(t0 - kConvTail + j);
    }
    for (int t = t0; t < t1; ++t) {
        float s = 0.f;
        if (here) {
#pragma unroll
            for (int j = 0; j < kConvTail; ++j) x[j] = x[j + 1];
            x[kConvTail] = at(t);
#pragma unroll
            for (int j = 0; j < kConvTaps; ++j) s += x[j] * w[j];
            s = silu_fast(s);
        }
        if (normed) {
            const float sum = warp_sum(s * s);
            if ((tid & 31) == 0) part[tid >> 5] = sum;
            lamina::kernels::bar_sync(1 + half, kSsmState);   // (the half's warps alone)
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWarps; ++i) ss += part[half * kWarps + i];
            lamina::kernels::bar_sync(1 + half, kSsmState);   // (read before the next row's)
            s *= rsqrtf(ss / (float) kSsmState + eps / (float) kSsmState) * kQkScale;
        }
        if (here) y[(size_t) t * C + c] = s;
    }
}

/// The conv state after T rows: the last kConvTail rows of [state; x] (a thread a channel)
__global__ void k_gdp_conv_state(ConvIn in, float* state, int T) {
    const int C = in.channels();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[kConvTail];
#pragma unroll
    for (int i = 0; i < kConvTail; ++i) {
        const int r = T - kConvTail + i;
        v[i] = r >= 0 ? in.at(r, c) : state[(size_t) (kConvTail + r) * C + c];
    }
#pragma unroll
    for (int i = 0; i < kConvTail; ++i) state[(size_t) i * C + c] = v[i];
}

constexpr int kGdpRowGroups = 16;                         // a state column's rows over a half-warp's lanes
constexpr int kGdpLaneRows = kSsmState / kGdpRowGroups;   // a lane's rows: i * kGdpRowGroups + its lane
constexpr int kGdpCols = 16;                              // k_gdp_scan's columns a block: two a warp
constexpr int kGdpScanThreads = kGdpCols * kGdpRowGroups;
constexpr int kGdpLoads = kGdpVecs * kSsmState / kGdpScanThreads;   // a thread's values of a token's q and k
static_assert(kGdpLoads * kGdpScanThreads == kGdpVecs * kSsmState && kSsmV % kGdpCols == 0, "k_gdp_scan's shape");

/// The sum over a half-warp's 16 lanes, each lane's
__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int o = kGdpRowGroups / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}

/// The DeltaProduct's per-token inputs beside the conv's output: the decay's projection [T][H], the steps' betas'
/// [T][steps H] ([step][head]), the decay's bias and factor [H]
struct GdpGates {
    const float *alpha, *beta, *dt_b, *a;
    float decay_min;   // < 0: the log decay clamped to [decay_min, 0]
};

/// The recurrence over T tokens of `mixed` (k_gdp_conv's: q and the k normed), kGdpCols columns of a head's state
/// S [kSsmState][kSsmV] a block (grid (H, kSsmV / kGdpCols)): a column's rows over a half-warp (kGdpLaneRows a lane, in
/// registers), its sums by shuffles; a token's q and k staged in shared memory (two buffers: one barrier a token).  Per
/// token, the decay g = exp(softplus(alpha + dt_b) a) and the betas' sigmoids, then each step  kv = S^T k,
/// delta = (v - g kv) beta, S = g S + k delta^T (ggml's order; g at the first step alone); after the last,
/// o = S^T q / sqrt(128) into o [T][H v] (k_gdp_norm gates and norms it; null: none).  S is written back with `keep`
/// (a verify window's rows leave it, its kept ones replayed after).
__global__ void __launch_bounds__(kGdpScanThreads) k_gdp_scan(float* S, const float* mixed, int channels, GdpGates gt,
                                                              int H, float* o, int T, bool keep) {
    __shared__ float vec[2][kGdpVecs][kSsmState];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, rg = lane & (kGdpRowGroups - 1);
    const int col = blockIdx.y * kGdpCols + (tid >> 5) * 2 + (lane >> 4);
    const int nq = H * kSsmState, nk = kSteps * nq;
    float* Sh = S + (size_t) h * kSsmState * kSsmV + col;
    float s[kGdpLaneRows];
#pragma unroll
    for (int i = 0; i < kGdpLaneRows; ++i) s[i] = Sh[(size_t) (i * kGdpRowGroups + rg) * kSsmV];
    // the next token's q and k loaded while this one runs
    float nx[kGdpLoads];
    auto load = [&](int t) {
        const float* m = mixed + (size_t) t * channels;
#pragma unroll
        for (int j = 0; j < kGdpLoads; ++j) {
            const int i = tid + j * kGdpScanThreads, which = i / kSsmState, d = i % kSsmState;
            nx[j] = m[which == 0 ? (size_t) h * kSsmState + d : nq + (size_t) ((which - 1) * H + h) * kSsmState + d];
        }
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
#pragma unroll
        for (int j = 0; j < kGdpLoads; ++j) {
            const int i = tid + j * kGdpScanThreads;
            vec[par][i / kSsmState][i % kSsmState] = nx[j];
        }
        const float* m = mixed + (size_t) t * channels;
        float v[kSteps], b[kSteps];
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
            v[st] = m[nq + nk + (size_t) (st * H + h) * kSsmV + col];
            b[st] = sigmoid_fast(gt.beta[(size_t) t * kSteps * H + st * H + h]);
        }
        const float x = gt.alpha[(size_t) t * H + h] + gt.dt_b[h];
        float lg = (x > kSoftplusLinear ? x : log1pf(__expf(x))) * gt.a[h];
        if (gt.decay_min < 0.f) lg = fminf(fmaxf(lg, gt.decay_min), 0.f);
        const float g = __expf(lg);
        if (t + 1 < T) load(t + 1);
        __syncthreads();   // (buffer par written; its reads two tokens ago done before the last barrier)
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
            const float* k = vec[par][1 + st];
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < kGdpLaneRows; ++i) kv += s[i] * k[i * kGdpRowGroups + rg];
            kv = half_warp_sum(kv);
            const float gs = st == 0 ? g : 1.f;
            const float delta = (v[st] - gs * kv) * b[st];
#pragma unroll
            for (int i = 0; i < kGdpLaneRows; ++i) s[i] = gs * s[i] + k[i * kGdpRowGroups + rg] * delta;
        }
        if (o == nullptr) continue;
        float ov = 0.f;
#pragma unroll
        for (int i = 0; i < kGdpLaneRows; ++i) ov += s[i] * vec[par][0][i * kGdpRowGroups + rg];
        ov = half_warp_sum(ov);
        if (rg == 0) o[(size_t) t * H * kSsmV + (size_t) h * kSsmV + col] = ov * kQkScale;   // (ggml's 1 / sqrt(128))
    }
    if (!keep) return;
#pragma unroll
    for (int i = 0; i < kGdpLaneRows; ++i) Sh[(size_t) (i * kGdpRowGroups + rg) * kSsmV] = s[i];
}

/// y = rms_norm(o silu(z)) * norm over a head's values, in place over o (grid (H, T), kSsmV threads)
__global__ void __launch_bounds__(kSsmV) k_gdp_norm(float* y, const float* z, const float* norm, float eps, int H) {
    __shared__ float sh[32];
    const int h = blockIdx.x, j = threadIdx.x;
    const size_t at = (size_t) blockIdx.y * H * kSsmV + (size_t) h * kSsmV + j;
    const float yv = y[at] * silu_fast(z[at]);
    const float ss = block_sum(yv * yv, sh);
    y[at] = yv * rsqrtf(ss / (float) kSsmV + eps) * norm[(size_t) h * kSsmV + j];
}

// ------------------------------------------------------------------------------------------- attention
/// An attention layer's cells: K and V [cap][kHeadDim] (F16, or q8_0 rows: lamina/kernels/q8_rows.hpp), the
/// indexer's keys [cap][kIdxDim] in F16
struct Cells {
    __half *k = nullptr, *v = nullptr, *ik = nullptr;
    bool q8 = false;
};
constexpr int kQ8Row = (int) q8_rows::row_bytes(kHeadDim);   // a q8_0 cell's K (V) bytes

/// a q8_0 cell's row
__device__ __forceinline__ uint8_t* q8_row(__half* cells, size_t cell) {
    return reinterpret_cast<uint8_t*>(cells) + cell * kQ8Row;
}
/// dims 2 w2 and 2 w2 + 1 of a q8_0 cell's row, each times its block's scale, as a half2's bits (fa_q8::pairs)
__device__ __forceinline__ uint32_t q8_pair(const __half* cells, size_t cell, int w2) {
    const uint8_t* row = reinterpret_cast<const uint8_t*>(cells) + cell * kQ8Row;
    const uint32_t b = reinterpret_cast<const uint16_t*>(row)[w2];
    return fa_q8::pairs(b, __half2half2(reinterpret_cast<const __half*>(row + kHeadDim)[2 * w2 / q8_rows::kBlock])).x;
}

/// Row t's K, V (F16, or q8_0 rows: a warp a block of 32 values) and the indexer's key (layer-normed by w, b) into the
/// cells at position pos0 + t (a row a block of kIdxDim threads)
__global__ void __launch_bounds__(kIdxDim) k_put_cells(const float* k, const float* v, const float* ik,
                                                       const float* ikw, const float* ikb, float eps, Cells c,
                                                       const int32_t* pos0) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x, cell = (size_t) *pos0 + t;
    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        if (c.q8) {
            fa_q8::put(q8_row(c.k, cell), kHeadDim, d, k[t * kHeadDim + d]);
            fa_q8::put(q8_row(c.v, cell), kHeadDim, d, v[t * kHeadDim + d]);
            continue;
        }
        c.k[cell * kHeadDim + d] = __float2half_rn(k[t * kHeadDim + d]);
        c.v[cell * kHeadDim + d] = __float2half_rn(v[t * kHeadDim + d]);
    }
    const float* x = ik + t * kIdxDim;
    const float2 mi = mean_inv_std(x, kIdxDim, eps, sh);
    const int d = threadIdx.x;
    c.ik[cell * kIdxDim + d] = __float2half_rn((x[d] - mi.x) * mi.y * ikw[d] + ikb[d]);
}

/// The cells row t sees: [0, pos0 + t]
__device__ __forceinline__ int seen(const int32_t* pos0, int t) { return *pos0 + t + 1; }

constexpr int kScoreCells = 256;   // k_scores' cells a block (a thread each)
constexpr int kScoreRows = 8;      // ... and rows, at most
constexpr int kNanoHeads = 4;      // Mistral 5 Nano's indexer

/// The scores of the R rows whose queries lie in `qs` (`heads` of kIdxDim values a row) at one key: sum_h relu(q[h] .
/// key) ws[h], the products summed in pairs of dimensions, whatever R is.  (A lane a key: eight dimensions a load.)
template <int R>
__device__ __forceinline__ void index_scores(const __half* key, const float4* qs, const float ws[][kIdxHeadsMax],
                                             int heads, float (&s)[R]) {
    constexpr int kLoad = sizeof(uint4) / sizeof(__half), kQuads = kIdxDim / 4;
    float acc[R][kIdxHeadsMax] = {};
    for (int d = 0; d < kIdxDim; d += kLoad) {
        const uint4 pack = *reinterpret_cast<const uint4*>(key + d);
        float2 kv[kLoad / 2];
#pragma unroll
        for (int j = 0; j < kLoad / 2; ++j) kv[j] = __half22float2(reinterpret_cast<const __half2*>(&pack)[j]);
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int h = 0; h < kIdxHeadsMax; ++h) {
                if (h >= heads) continue;
#pragma unroll
                for (int j = 0; j < kLoad / 4; ++j) {
                    const float4 q = qs[(r * heads + h) * kQuads + d / 4 + j];
                    acc[r][h] += q.x * kv[2 * j].x + q.y * kv[2 * j].y;
                    acc[r][h] += q.z * kv[2 * j + 1].x + q.w * kv[2 * j + 1].y;
                }
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        s[r] = 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeadsMax; ++h)
            if (h < heads) s[r] += fmaxf(acc[r][h], 0.f) * ws[r][h];
    }
}

/// The indexer's scores of rows [r0, r0 + nr) over the cells each sees: sum_h relu(q[t][h] . key[c]) w[t][h] wscale
/// (llama.cpp's lightning indexer, its weights scaled first), row t's in scores[t - r0].  A block takes R rows, so the
/// keys are read once for them; one whose rows see no more than `top_k` cells ends (they attend every cell).  Grid
/// (blocks a row, each taking every gridDim.x-th tile of 256 cells; ceil(nr / R)): its size the context's, not the
/// position's (a graph's launch).
template <int R>
__global__ void __launch_bounds__(kScoreCells) k_scores(const float* q, const float* w, int heads, const __half* keys,
                                                        const int32_t* pos0, int top_k, int r0, int nr, float wscale,
                                                        float* scores, size_t ld) {
    __shared__ float4 qs[R * kIdxHeadsMax * kIdxDim / 4];
    __shared__ float ws[R][kIdxHeadsMax];
    const int first = blockIdx.y * R, rows = min(R, nr - first), n = seen(pos0, r0 + first + rows - 1);
    if (n <= top_k || blockIdx.x * kScoreCells >= n) return;   // (the same for the whole block)
    const size_t t = r0 + first;
    const float4* const q0 = reinterpret_cast<const float4*>(q + t * heads * kIdxDim);
    for (int i = threadIdx.x; i < rows * heads * kIdxDim / 4; i += blockDim.x) qs[i] = q0[i];
    for (int i = threadIdx.x; i < rows * heads; i += blockDim.x) ws[i / heads][i % heads] = w[t * heads + i] * wscale;
    __syncthreads();
    for (int c = blockIdx.x * kScoreCells + threadIdx.x; c < n; c += gridDim.x * kScoreCells) {
        const __half* key = keys + (size_t) c * kIdxDim;
        float s[R];
        if (heads == kNanoHeads) index_scores<R>(key, qs, ws, kNanoHeads, s);
        else index_scores<R>(key, qs, ws, heads, s);
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < rows) scores[(size_t) (first + r) * ld + c] = s[r];
    }
}

/// A float's bits in an order that sorts as the floats do
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kSelectThreads = 1024;
constexpr int kRadixBits = 8;
constexpr int kRadix = 1 << kRadixBits;

/// The exclusive prefix of v over the block (kSelectThreads), and the block's total in *total; `sh` 32 ints
__device__ __forceinline__ int block_scan(int v, int* sh, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(kFull, x, d);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == 31) sh[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int s = sh[lane];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int y = __shfl_up_sync(kFull, s, d);
            if (lane >= d) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    *total = sh[31];
    return x - v + (warp > 0 ? sh[warp - 1] : 0);
}

__device__ __forceinline__ void emit_picks(const float* row, int n, uint32_t prefix, int left, int* sh, int32_t* out) {
    // Scan counts above and equal to the threshold together. Only the first `left` ties occupy output slots.
    constexpr int per = 4;
    constexpr int tie = 1 << 16;
    static_assert(kSelectThreads * per < tie / 2);
    int above = 0, equal = 0;
    for (int c0 = 0; c0 < n; c0 += kSelectThreads * per) {
        const int c = c0 + threadIdx.x * per;
        int flags[per] = {}, count = 0;
#pragma unroll
        for (int i = 0; i < per; ++i) {
            if (c + i >= n) continue;
            const uint32_t key = order_key(row[c + i]);
            flags[i] = key > prefix ? 1 : key == prefix ? tie : 0;
            count += flags[i];
        }
        int total = 0;
        const int before = block_scan(count, sh, &total);
        int rank = equal + before / tie;
        int at = above + before % tie + min(rank, left);
#pragma unroll
        for (int i = 0; i < per; ++i) {
            if (flags[i] == 1 || (flags[i] == tie && rank < left)) out[at++] = c + i;
            rank += flags[i] == tie;
        }
        above += total % tie;
        equal += total / tie;
    }
}

/// Row t's top `k` scores among the cells it sees (rows that see no more: skipped), their cells in ascending order into
/// sel[t][0..k): a radix select of the k-th largest score's bits, then the cells above it and, of those equal to it,
/// the first ones.  A row a block.
__global__ void __launch_bounds__(kSelectThreads) k_select(const float* scores, size_t ld, const int32_t* pos0, int k,
                                                           int r0, int32_t* sel) {
    __shared__ int hist[kRadix];
    __shared__ int sh[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_left;
    const int t = r0 + blockIdx.x, n = seen(pos0, t);
    if (n <= k) return;
    const float* row = scores + (size_t) blockIdx.x * ld;
    uint32_t prefix = 0, mask = 0;
    int left = k;   // the picks still to make among the keys of `prefix`
    for (int shift = 32 - kRadixBits; shift >= 0; shift -= kRadixBits) {
        for (int i = threadIdx.x; i < kRadix; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            const uint32_t key = order_key(row[c]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & (kRadix - 1)], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // the digit holding the left-th largest, from the top
            int d = kRadix - 1;
            while (hist[d] < left) left -= hist[d--];
            s_prefix = prefix | ((uint32_t) d << shift);
            s_left = left;
        }
        __syncthreads();
        prefix = s_prefix;
        left = s_left;
        mask |= (uint32_t) (kRadix - 1) << shift;
    }
    emit_picks(row, n, prefix, left, sh, sel + (size_t) t * k);
}

constexpr int kAttnThreads = 256;
constexpr int kAttnWarps = kAttnThreads / 32;
constexpr int kAttnTile = 32;                        // cells a tile: a lane each
constexpr int kHeadsWarp = kHeadsMax / kAttnWarps;   // a warp's heads (w, w + 8, ...)
constexpr int kTileStride = kHeadDim / 2 + 1;        // a tile row's words: rows a bank apart
constexpr int kDimsLane = kHeadDim / 64;             // a lane's value pairs (dims 2l + 64 i)

/// k_attn's dynamic shared memory: q [heads][kHeadDim], the tile's K and V, the tile's probabilities [heads][tile]
inline size_t attn_smem(int heads) {
    return (size_t) heads * kHeadDim * sizeof(float) + 2 * (size_t) kAttnTile * kTileStride * sizeof(uint32_t) +
           (size_t) heads * kAttnTile * sizeof(float);
}

/// Row t's heads (multi-query: one K and V head) over its cells: sel[t]'s k cells where it sees more than k (sel not
/// null), else [0, pos0 + t]; block x takes `per` of them from x per on (none past them: its partials empty).  One
/// block a row: the output [t][heads][256]; more: each one's partials (its max, its sum of exponentials, its
/// unnormalized output) for k_attn_combine.
__global__ void __launch_bounds__(kAttnThreads) k_attn(const float* q, Cells c, const int32_t* sel, int k,
                                                       const int32_t* pos0, int heads, float scale, int per, float* out,
                                                       float* pm, float* pl, float* pacc) {
    extern __shared__ float smem[];
    float* qs = smem;
    uint32_t* ks = reinterpret_cast<uint32_t*>(qs + (size_t) heads * kHeadDim);
    uint32_t* vs = ks + kAttnTile * kTileStride;
    float* ps = reinterpret_cast<float*>(vs + kAttnTile * kTileStride);
    const int t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = seen(pos0, t);
    const bool picked = sel != nullptr && n > k;
    const int total = picked ? k : n, c0 = blockIdx.x * per, c1 = min(total, c0 + per);
    const int32_t* list = picked ? sel + (size_t) t * k : nullptr;
    for (int i = threadIdx.x; i < heads * kHeadDim; i += blockDim.x) qs[i] = q[(size_t) t * heads * kHeadDim + i];
    float m[kHeadsWarp], l[kHeadsWarp], acc[kHeadsWarp][2 * kDimsLane];
#pragma unroll
    for (int i = 0; i < kHeadsWarp; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
#pragma unroll
        for (int d = 0; d < 2 * kDimsLane; ++d) acc[i][d] = 0.f;
    }
    for (int b = c0; b < c1; b += kAttnTile) {
        const int nt = min(kAttnTile, c1 - b);
        __syncthreads();   // (the last tile's reads done; q staged)
        for (int i = threadIdx.x; i < kAttnTile * (kHeadDim / 2); i += blockDim.x) {
            const int r = i / (kHeadDim / 2), w2 = i % (kHeadDim / 2);
            uint32_t kw = 0, vw = 0;
            if (r < nt) {
                const size_t cell = (size_t) (list ? list[b + r] : b + r);
                kw = c.q8 ? q8_pair(c.k, cell, w2) : reinterpret_cast<const uint32_t*>(c.k + cell * kHeadDim)[w2];
                vw = c.q8 ? q8_pair(c.v, cell, w2) : reinterpret_cast<const uint32_t*>(c.v + cell * kHeadDim)[w2];
            }
            ks[r * kTileStride + w2] = kw;
            vs[r * kTileStride + w2] = vw;
        }
        __syncthreads();
        // scores: lane = cell, the warp's heads
#pragma unroll
        for (int i = 0; i < kHeadsWarp; ++i) {
            const int h = warp + kAttnWarps * i;
            if (h >= heads) break;
            float s = -INFINITY;
            if (lane < nt) {
                const float* qh = qs + (size_t) h * kHeadDim;
                const uint32_t* kr = ks + lane * kTileStride;
                float a = 0.f;
                for (int w2 = 0; w2 < kHeadDim / 2; ++w2) {
                    const float2 kv = __half22float2(*reinterpret_cast<const __half2*>(kr + w2));
                    a += qh[2 * w2] * kv.x + qh[2 * w2 + 1] * kv.y;
                }
                s = a * scale;
            }
            const float mt = fmaxf(m[i], warp_max(s));
            const float p = lane < nt ? __expf(s - mt) : 0.f;
            const float corr = __expf(m[i] - mt);
            l[i] = l[i] * corr + warp_sum(p);
            m[i] = mt;
#pragma unroll
            for (int d = 0; d < 2 * kDimsLane; ++d) acc[i][d] *= corr;
            ps[h * kAttnTile + lane] = p;
        }
        __syncwarp();
        // values: lane = its dims, the warp's heads (each value pair read once for them)
        for (int r = 0; r < nt; ++r) {
            float2 vv[kDimsLane];
#pragma unroll
            for (int j = 0; j < kDimsLane; ++j)
                vv[j] = __half22float2(*reinterpret_cast<const __half2*>(vs + r * kTileStride + lane + 32 * j));
#pragma unroll
            for (int i = 0; i < kHeadsWarp; ++i) {
                const int h = warp + kAttnWarps * i;
                if (h >= heads) break;
                const float p = ps[h * kAttnTile + r];
#pragma unroll
                for (int j = 0; j < kDimsLane; ++j) {
                    acc[i][2 * j] += p * vv[j].x;
                    acc[i][2 * j + 1] += p * vv[j].y;
                }
            }
        }
    }
    const bool one = gridDim.x == 1;
#pragma unroll
    for (int i = 0; i < kHeadsWarp; ++i) {
        const int h = warp + kAttnWarps * i;
        if (h >= heads) break;
        const size_t part = ((size_t) t * gridDim.x + blockIdx.x) * heads + h;
        const float inv = one && l[i] > 0.f ? 1.f / l[i] : 1.f;
        float* o = one ? out + ((size_t) t * heads + h) * kHeadDim : pacc + part * kHeadDim;
#pragma unroll
        for (int j = 0; j < kDimsLane; ++j) {
            o[2 * lane + 64 * j] = acc[i][2 * j] * inv;
            o[2 * lane + 64 * j + 1] = acc[i][2 * j + 1] * inv;
        }
        if (!one && lane == 0) {
            pm[part] = m[i];
            pl[part] = l[i];
        }
    }
}

/// k_attn's `parts` partials of row t and head h (a block each, a thread a value) into its output
__global__ void k_attn_combine(const float* pm, const float* pl, const float* pacc, int parts, int heads, float* out) {
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const size_t p0 = (size_t) t * parts * heads + h;
    float mx = -INFINITY;
    for (int p = 0; p < parts; ++p) mx = fmaxf(mx, pm[p0 + (size_t) p * heads]);
    float l = 0.f, a = 0.f;
    for (int p = 0; p < parts; ++p) {
        const size_t i = p0 + (size_t) p * heads;
        if (pl[i] == 0.f) continue;
        const float f = __expf(pm[i] - mx);
        l += pl[i] * f;
        a += pacc[i * kHeadDim + d] * f;
    }
    out[((size_t) t * heads + h) * kHeadDim + d] = l > 0.f ? a / l : 0.f;
}

}   // namespace nck
