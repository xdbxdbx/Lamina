// q36_kernels.cuh - decode kernels of the Qwen3.6 engine (q36_engine.cu), written to give the SAME BITS as the shared
// kernels they replace (k_moe_out, k_add_rms, the serial grouping, native_quantize_q8_1) with
// a layout that keeps more bytes in flight and fewer launches.  tests/kernels/q36k_parity.cu checks every kernel here
// bit for bit against the old one.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace q36k {
using lamina::kernels::BlockQ8_1;

using lamina::kQ8_1Bytes;

constexpr int kMoeOutMaxK = 15;             // the picks a row at most (pk): the host's guard
constexpr int kMoeOutSmallN = 2048;         // k_moe_out_small's row at most (vv)
constexpr int kMoeOutSmallThreads = 1024;   // its block
constexpr int kMoeOutTree = 256;            // its squares' tree: k_moe_out's block, for the same bits

using lamina::kernels::q8_1_warp_block;
using lamina::kernels::sigmoid_expf;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;

// The shared CUDA kernels these ones replace (native_mmvq.cu, native_router.cu) are compiled with --use_fast_math
// (CMakeLists.txt); this file is not, so on CUDA the division and the exponential they use are spelled out as the
// instructions that flag selects (div.approx.ftz, rcp.approx.ftz, ex2.approx.ftz via __expf).
#if defined(__CUDACC__)
__device__ __forceinline__ float fdiv_fm(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float frcp_fm(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float fexp_fm(float a) { return __expf(a); }
#else
__device__ __forceinline__ float fdiv_fm(float a, float b) { return a / b; }
__device__ __forceinline__ float frcp_fm(float a) { return 1.0f / a; }
__device__ __forceinline__ float fexp_fm(float a) { return expf(a); }
#endif

/// q8_1_warp_block's division as the fast-math files have it (native_quantize_q8_1's): div.approx.ftz
struct DivFm {
    __device__ __forceinline__ float operator()(float a, float b) const { return fdiv_fm(a, b); }
};

/// k_add_rms (x += y; h = rms(x) * w, one block of 256 per row) and the q8_1 image of h in the same launch.
constexpr int kAddRmsThreads = 256;   // k_add_rms_q's block
__global__ void __launch_bounds__(kAddRmsThreads) k_add_rms_q(float* x, const float* y, const float* w, float* h,
                                                              BlockQ8_1* hq, int n, float eps) {
    __shared__ float sh[kAddRmsThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    BlockQ8_1* qr = hq + (size_t) blockIdx.x * (n >> 5);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += kAddRmsThreads) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = kAddRmsThreads / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    const float r = rsqrtf(sh[0] / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += kAddRmsThreads) {
        const float hv = __fmul_rn(__fmul_rn(xr[i], r), w[i]);   // no FMA with the quantizer's
                                                                 // sums: the old h was stored first
        hr[i] = hv;
        // the stored value, as the standalone quantizer reads it
        q8_1_warp_block(((volatile float*) hr)[i], [&] { return &qr[i >> 5]; }, threadIdx.x & 31,
                        (threadIdx.x & 31) == 0, DivFm{});
    }
}

/// k_moe_out for T <= 8 rows (decode, verify windows) with n <= 2048 and n % 256 == 0: 1024 threads per row instead of
/// 256 (the elements' loads in parallel), the squares summed per old thread (element t, t + 256, ... in order) and the
/// 256-wide tree as before: the same bits.  x += sum_k w_k part_k (+ gate * shared); h = rms(x) * wn; with hq the q8_1
/// image of h as well (the next layer's input).
__global__ void __launch_bounds__(kMoeOutSmallThreads) k_moe_out_small(float* x, const float* parts,
                                                                       const int32_t* prow, const float* wts, int K_,
                                                                       const float* shared, const float* sgate,
                                                                       int sg_stride, const float* wn, float* h, int n,
                                                                       float eps, BlockQ8_1* hq = nullptr) {
    __shared__ float vv[kMoeOutSmallN];
    __shared__ float sh[kMoeOutTree];
    __shared__ const float* pk[kMoeOutMaxK + 1];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigmoid_expf(sgate[(size_t) t * sg_stride]);
    for (int i = threadIdx.x; i < n; i += kMoeOutSmallThreads) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        vv[i] = v;
    }
    if (wn == nullptr) return;
    __syncthreads();
    if (threadIdx.x < kMoeOutTree) {
        float s = 0.f;
        for (int i = threadIdx.x; i < n; i += kMoeOutTree) s += vv[i] * vv[i];
        sh[threadIdx.x] = s;
    }
    __syncthreads();
    for (int s = kMoeOutTree / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = rsqrtf(sh[0] / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += kMoeOutSmallThreads) {
        const float hv = __fmul_rn(__fmul_rn(vv[i], r), wn[i]);
        h[(size_t) t * n + i] = hv;
        if (hq)
            q8_1_warp_block(((volatile float*) h)[(size_t) t * n + i],
                            [&] { return &hq[(size_t) t * (n >> 5) + (i >> 5)]; }, threadIdx.x & 31,
                            (threadIdx.x & 31) == 0, DivFm{});
    }
}

/// route_topk<256, 8> (native_router.cu, copied: the same expressions) for n_tok <= 8 tokens (one warp each) and, in
/// the same launch, group_rank (lamina/kernels/expert_groups.cuh)'s grouping of the picks.  block (32, 8).  HY as
/// group_rank.
template <bool HY>
__global__ void __launch_bounds__(256)
k_route_group(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
              int ld, const int32_t* slot_of, const uint8_t* blobs, unsigned long long blob,
              unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    constexpr int NE = lamina::kernels::kRouteA3BExperts, K = lamina::kernels::kRouteA3BPicks, V = NE / 32;
    __shared__ int sids[64], sid[64];
    const int tk = threadIdx.y;
    const int lane = threadIdx.x;
    if (tk < n_tok) {
        const float* lg = logits + (size_t) tk * ld;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) values[i] = lg[lane + i * 32];
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = fexp_fm(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = frcp_fm(warp_sum(sum));
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < K; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < V; ++i) {
                if (values[i] > best) {
                    best = values[i];
                    expert = lane + i * 32;
                }
            }
            lamina::kernels::warp_argmax(best, expert);
            if ((expert & 31) == lane) {
                values[expert / 32] = -INFINITY;
                ids[(size_t) tk * K + rank] = expert;
                sids[tk * K + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), lamina::kernels::kF16MinNormal);
        const float inverse_selected_sum = frcp_fm(selected_sum);
        if (lane < K) weights[(size_t) tk * K + lane] = selected * inverse_selected_sum;
    }
    __syncthreads();
    const int n_ent = n_tok * K;
    const int e = tk * 32 + lane;   // 0 .. 255: the entries are the first n_ent threads
    const int id = e < n_ent ? sids[e] : 0;
    const bool valid = e < n_ent && (!HY || slot_of[id] >= 0);
    int rank = 0;
    if (valid) {
        for (int e2 = 0; e2 < n_ent; ++e2) {
            const int id2 = sids[e2];
            if (HY && slot_of[id2] < 0) continue;
            if (id2 < id || (id2 == id && e2 < e)) ++rank;
        }
        ent_dst[rank] = e;
        ent_tok[rank] = e / K;
        sid[rank] = id;
    }
    __syncthreads();
    int nv = 0;
    for (int e2 = 0; e2 < n_ent; ++e2) nv += (!HY || slot_of[sids[e2]] >= 0) ? 1 : 0;
    if (valid && (rank == 0 || sid[rank - 1] != sid[rank])) {
        int g = 0;
        for (int q = 1; q < rank; ++q) g += sid[q - 1] != sid[q] ? 1 : 0;
        g += rank > 0 ? 1 : 0;
        grp_ptr[g] = (unsigned long long) (blobs + (size_t) (HY ? slot_of[id] : id) * blob);
        grp_start[g] = rank;
    }
    if (e == 0) {
        int G = nv > 0 ? 1 : 0;
        for (int q = 1; q < nv; ++q) G += sid[q - 1] != sid[q] ? 1 : 0;
        grp_start[G] = nv;
        *n_groups = G;
    }
}

}   // namespace q36k
