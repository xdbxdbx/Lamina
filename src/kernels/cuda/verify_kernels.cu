// src/kernels/cuda/verify_kernels.cu - see include/lamina/kernels/verify_kernels.hpp.
//
// A GDN kernel's arithmetic for a token does not depend on the window's length, so a window's tokens are bitwise each
// token's alone; the recurrence keeps fused_gdn.cu's operation order (bitwise fused_gdn_seq's).
#include "hit_plan.cuh"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/gdn_norm.cuh"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/kernels/warp.cuh"
#include "q8_1_il.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>

namespace lamina::kernels {
namespace {

constexpr int S = 128;   // GDN state size
static_assert(S == lamina::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("%s: %s", what, cudaGetErrorString(e));
    }
}

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h, int C,
                                                              int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ float part[S / 32];
    const int t = t_begin + blockIdx.y;
    const int c = blockIdx.x * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;   // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = silu_rn(sum);
    if ((int) blockIdx.x < qk_heads) y *= rsqrtf(block128_sum(y * y, part) + eps);
    h[(size_t) t * C + c] = y;
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;   // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

constexpr int kAbRows = 8;              // gdn_ab_multi_kernel's rows a block, a warp each
constexpr unsigned kCopyBlocks = 384;   // the grid-stride copies' blocks
__global__ void __launch_bounds__(kAbRows * 32)
gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                    const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
                    float* __restrict__ beta, int n, int h_v, int T) {
    const int row = blockIdx.x * kAbRows + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[kVerifyMaxT];
#pragma unroll
    for (int t = 0; t < kVerifyMaxT; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int t = 0; t < kVerifyMaxT; ++t) {
            if (t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
            const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
            acc[t] = bf16x8_fma(acc[t], wv, xa, xb);
        }
    }
#pragma unroll
    for (int t = 0; t < kVerifyMaxT; ++t) {
        if (t >= T) break;
        float a = acc[t];
        a = warp_sum(a);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = sigmoid_rn(a);
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

// The recurrence of a head's 32 state columns a block (blockIdx.y), each column's (column, row group) threads and state
// rows as in fused_gdn_seq, so its arithmetic is unchanged; 4x the blocks of one 512-thread block a head.  OUT:
// the unnormalized output (o times rsqrt(S)) of tokens t_out_begin.. into y, normalized by gdn_out_norm_kernel; else
// the state only (the commit's replay).
constexpr int GS_COLS = 32;
template <bool OUT>
__global__ void __launch_bounds__(GS_COLS* RG)
gdn_step_split_kernel(float* __restrict__ state, const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
                      const float* __restrict__ beta, float* __restrict__ y, int h_k, int h_v, int T,
                      const int32_t* __restrict__ n_keep, int t_out_begin) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int lc = threadIdx.x;   // the block's column
    const int col = blockIdx.y * GS_COLS + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;   // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        const bool out = OUT && t >= t_out_begin;
        __syncthreads();   // the previous token is done with sk/sq/red
        sk[tid] = ht[qk + qh * S + tid];
        if (out) sq[tid] = ht[qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

// y = o * rsqrt(mean(o^2) + eps) * gamma * sigmoid(z) per head and output token, the squares summed by the same warps
// (columns 32 w .. 32 w + 31, the same butterfly) in the same order as fused_gdn_seq; with q8.q also y's q8_1
// blocks, each a warp's columns (output token c's in column c)
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, int h_v, int T,
                                                         const int32_t* __restrict__ n_keep, int t_out_begin,
                                                         Q81Out q8) {
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x, t = t_out_begin + (int) blockIdx.y, col = threadIdx.x;
    if (t >= (n_keep ? *n_keep : T)) return;
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    const float v = gdn_gated_norm<false>(oc, block128_sum(oc * oc, wsum), eps, gamma[col],
                                          z[(size_t) t * value_dim + head * S + col]);
    y[(size_t) t * value_dim + head * S + col] = v;
    if (q8.q != nullptr) q8_1_out_lanes(q8, t - t_out_begin, head * (S / kQ8Values) + col / 32, v, col & 31);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n, int cap,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) min(*n, cap) * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

// block (x, i): part x of listed row i, block (0, i) also its entry of the device list
__global__ void fetch_listed_rows_kernel(const int32_t* list, const float4* src, float4* __restrict__ dst,
                                         int32_t* __restrict__ list_dev, int cap, long long n4, int part) {
    const int n = min(list[0], cap), i = (int) blockIdx.y;
    const int lo = part > 0 ? min(list[part], n) : 0, hi = part >= 0 ? min(list[1 + part], n) : n;
    const bool first = blockIdx.x == 0 && threadIdx.x == 0;
    if (i == 0 && first) list_dev[0] = n;   // every part writes the same count
    if (i < lo || i >= hi) return;
    const int r = list[kListedHeader + i];
    if (first) list_dev[kListedHeader + i] = r;
    if (src == nullptr || r < 0 || r >= cap) return;   // (no src: the list words alone)
    const long long step = (long long) gridDim.x * blockDim.x;
    for (long long c = (long long) blockIdx.x * blockDim.x + threadIdx.x; c < n4; c += step)
        dst[r * n4 + c] = src[r * n4 + c];
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, int cap, unsigned long long base,
                                   long long bytes) {
    const int m = min(*n, cap);
    for (int k = threadIdx.x; k < m; k += blockDim.x)
        ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void hit_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                int n_expert, const unsigned long long* __restrict__ slot_ptr,
                                int32_t* __restrict__ plan, int cap) {
    hit_plan_block(ids, n, k, res, n_expert, slot_ptr, plan, cap);
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

template <typename U>
__global__ void gather_rows_kernel(const U* __restrict__ src, long long row_units, const int32_t* __restrict__ ids,
                                   long long n, U* __restrict__ dst) {
    const long long total = n * row_units;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_units, o = i - r * row_units;
        dst[i] = src[(long long) ids[r] * row_units + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) ids[i] = table[ids[i]];
}

constexpr int kTopProbThreads = 1024;
__global__ void __launch_bounds__(kTopProbThreads) row_top_prob_kernel(const float* __restrict__ logits, int n_vocab,
                                                                       const int32_t* __restrict__ ids,
                                                                       float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs,
                                  float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
    }
}

}   // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) {
        refuse("fetch_blobs: blob size must be a multiple of 16");
    }
    fetch_blobs_kernel<<<kCopyBlocks, 256, 0, (cudaStream_t) stream>>>(src, n, cap, (uint4*) dst,
                                                                       (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void fetch_listed_rows(const int32_t* list, const float* src, float* dst, int32_t* list_dev, int cap, int64_t n_embd,
                       void* stream, int part) {
    if (part >= kListedParts) {
        refuse("fetch_listed_rows: part %d of a list of %d", part, kListedParts);
    }
    if (cap <= 0) return;
    const long long n4 = n_embd / 4;
    const unsigned bx = src == nullptr ? 1u : (unsigned) ((n4 + 255) / 256);
    fetch_listed_rows_kernel<<<dim3(bx, (unsigned) cap), 256, 0, (cudaStream_t) stream>>>(
        list, (const float4*) src, (float4*) dst, list_dev, cap, n4, part);
    check("fetch_listed_rows");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, int cap, uint8_t* base, int64_t blob_bytes, void* stream) {
    if (cap <= 0) return;
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, cap, (unsigned long long) base,
                                                             (long long) blob_bytes);
    check("rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void verify_hit_plan(const int32_t* ids, int n, int k, const int32_t* res, int n_expert,
                     const unsigned long long* slot_ptr, int32_t* plan, int64_t cap, void* stream) {
    if (n < 1 || n > kHitPlanMax || n > cap || k < 1) {
        refuse("verify_hit_plan: invalid arguments");
    }
    hit_plan_kernel<<<1, kHitPlanMax, 0, (cudaStream_t) stream>>>(ids, n, k, res, n_expert, slot_ptr, plan, (int) cap);
    check("verify_hit_plan");
}

namespace {
__global__ void copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const int64_t row = *row_dev;
    if (row == 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
    for (int64_t i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
    for (int64_t i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
}
}   // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                             probs, out_p);
    check("mtp_select");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    if (n <= 0) return;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<kCopyBlocks, 256, 0, (cudaStream_t) stream>>>((const uint4*) src, row_bytes / 16, ids, n,
                                                                           (uint4*) dst);
    else if (row_bytes % 4 == 0)   // e.g. Q6_K rows of 2,560 values: 2,100 bytes
        gather_rows_kernel<<<kCopyBlocks, 256, 0, (cudaStream_t) stream>>>((const uint32_t*) src, row_bytes / 4, ids, n,
                                                                           (uint32_t*) dst);
    else {
        refuse("gather_rows: row size must be a multiple of 4");
    }
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, kTopProbThreads, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

namespace {

constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 8;

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, whether
// a block saw a NaN or an infinity, then the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned bad;
    unsigned pad[2];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, ArgRow* __restrict__ rows,
                                   int32_t* out, float* out_val, uint32_t* nonfinite) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    int bad = 0;   // a NaN or an infinity: the exponent's bits all ones (a test fast math cannot fold away)
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = l[v];
        if (s > bv) {
            bv = s;
            bi = v;
        }
        bad |= (__float_as_uint(s) & 0x7f800000u) == 0x7f800000u;
    }
    arg_block(bv, bi, n);
    if (nonfinite != nullptr) bad = __syncthreads_or(bad);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        if (nonfinite != nullptr && bad) atomicOr(&rows[row].bad, 1u);
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        out[row] = bi < n ? bi : 0;   // no value above -inf: 0, as the one-block kernel
        if (out_val != nullptr) out_val[row] = bv;
        if (nonfinite != nullptr) {
            nonfinite[row] = ((volatile const unsigned*) &rows[row].bad)[0];
            rows[row].bad = 0;
        }
        *counter = 0;
    }
}

__global__ void mapped_bump_kernel(uint32_t* flag) {
    __threadfence_system();
    *(volatile uint32_t*) flag = *(volatile uint32_t*) flag + 1u;
}

__global__ void join_rows_kernel(float* __restrict__ dst, int64_t n, const float* __restrict__ a, int64_t na,
                                 const float* b) {
    const int64_t t = blockIdx.y;
    const int64_t nb = n - na;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[t * n + i] = i < na ? a[t * na + i] : ((const volatile float*) b)[t * nb + i - na];
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
__global__ void row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab,
                                          const int32_t* __restrict__ ids, float* __restrict__ probs,
                                          TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[ids[row]];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = 0.0f;
    for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(&rows[row].counter, 1u) == (unsigned) (gridDim.x - 1);
    __syncthreads();
    if (!last || threadIdx.x != 0) return;
    __threadfence();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += ((volatile const float*) parts)[w];
    probs[row] = 1.0f / tot;
    rows[row].counter = 0;
}

}   // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream, float* out_val,
                 uint32_t* nonfinite) {
    if (n_rows <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, (ArgRow*) scratch, out, out_val, nonfinite);
    check("argmax_rows");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void mapped_bump(uint32_t* flag, void* stream) {
    mapped_bump_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag);
    check("mapped_bump");
}

void join_rows(float* dst, int64_t n, const float* a, int64_t na, const float* b, int rows, void* stream) {
    join_rows_kernel<<<dim3(128, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(dst, n, a, na, b);
    check("join_rows");
}

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0) return;
    row_top_prob_split_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch);
    check("row_top_prob_split");
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * kStepCount;
    const int n_kv = st[kStepNKv];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    if (blockIdx.x == 0 && threadIdx.x == 0) st[kStepWidth] = width;
}
}   // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids,
                                                                                (long long) ids_stride);
    check("window_ids");
}

void gdn_conv_l2_multi(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kMaxGridYZ ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        refuse("gdn_conv_l2_multi: invalid arguments");
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        history, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                   channels, n_keep);
    check("gdn_conv_commit");
}

void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        refuse("gdn_ab_multi: invalid arguments");
    }
    if (h_v < 1) return;
    gdn_ab_multi_kernel<<<(unsigned) ((2 * h_v + (kAbRows - 1)) / kAbRows), kAbRows * 32, 0, (cudaStream_t) stream>>>(
        x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    check("gdn_ab_multi");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* y_q8_1, void* y_il) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT || t_out_begin < 0) {
        refuse("gdn_step_norm_multi: invalid arguments");
    }
    gdn_step_split_kernel<true><<<dim3((unsigned) h_v, S / GS_COLS), dim3(GS_COLS, RG), 0, (cudaStream_t) stream>>>(
        state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    if (n_tok > t_out_begin) {
        Q81Out q8;
        try {
            q8 = native_q8_1_out(y_q8_1, y_il, S * h_v, n_tok - t_out_begin);
        } catch (const std::exception& e) {
            refuse("gdn_step_norm_multi: %s", e.what());
        }
        gdn_out_norm_kernel<<<dim3((unsigned) h_v, (unsigned) (n_tok - t_out_begin)), S, 0, (cudaStream_t) stream>>>(
            z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, q8);
    }
    check("gdn_step_norm_multi");
}

void gdn_step_commit(float* state, const float* h, int conv_channels, const float* gate, const float* beta, int h_k,
                     int h_v, int n_tok, const int32_t* n_keep, void* stream) {
    if (!state || !h || !gate || !beta || !n_keep || h_k <= 0 || h_v % h_k || n_tok < 1 || n_tok > kVerifyMaxT) {
        refuse("gdn_step_commit: invalid arguments");
    }
    gdn_step_split_kernel<false><<<dim3((unsigned) h_v, S / GS_COLS), dim3(GS_COLS, RG), 0, (cudaStream_t) stream>>>(
        state, h, conv_channels, gate, beta, nullptr, h_k, h_v, n_tok, n_keep, 0);
    check("gdn_step_commit");
}

namespace {
__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
    while (*flag < value) __nanosleep(100);
    __threadfence_system();
}
}   // namespace

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

void release_flags(uint32_t* const* flags, int n, void* stream) {
    do {
        for (int i = 0; i < n; ++i) *(volatile uint32_t*) flags[i] = 0xffffffffu;
    } while (cudaStreamQuery((cudaStream_t) stream) == cudaErrorNotReady);
}

namespace {
__global__ void gpu_stamp_kernel(unsigned long long* dst) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *dst = t;
}
}   // namespace

void gpu_stamp(unsigned long long* dst, void* stream) {
    gpu_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dst);
    check("gpu_stamp");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

}   // namespace lamina::kernels
