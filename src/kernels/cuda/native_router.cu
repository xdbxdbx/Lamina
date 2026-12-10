// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, the routings of native_router.hpp's entry points.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "hit_plan.cuh"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/order_key.cuh"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/warp.cuh"
#include "mmvf_multi.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace lamina::kernels {
namespace {

constexpr float kBiasRate = 0.125f;   // the prediction bias's step: an eighth of a window's mean error a window
static_assert(kRoutePrunedExperts == kRouteA3BExperts, "the bias update's smaller instance serves both routings");
// One token, one warp: NE logits -> the top K ids and weights; ids2 and weights2 take copies when given.  The logits
// load through the L2 (another block may have written them).  Each round takes the largest probability and, among
// equal ones, the lowest expert (a lane's own best, then two warp reductions); only the winning lane rescans.
template <int NE, int K>
__device__ __forceinline__ void route_token(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                            float* __restrict__ weights, int32_t* ids2, float* weights2, int lane) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    float values[NE / 32];
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) values[i] = __ldcg(logits + lane + i * 32);
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float lbest = values[0];   // the lane's largest value, the lowest index among equal ones
    int li = 0;
#pragma unroll
    for (int i = 1; i < NE / 32; ++i)
        if (values[i] > lbest) {
            lbest = values[i];
            li = i;
        }
    float selected = 0.0f, selected_sum = 0.0f;
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        const unsigned mine = order_key(lbest);
        const unsigned top = __reduce_max_sync(0xffffffffu, mine);
        const int expert = __reduce_min_sync(0xffffffffu, mine == top ? lane + li * 32 : 0x7fffffff);
        const float best = order_key_float(top);
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < NE / 32; ++i)
                if (i == li) values[i] = -INFINITY;
            lbest = values[0];
            li = 0;
#pragma unroll
            for (int i = 1; i < NE / 32; ++i)
                if (values[i] > lbest) {
                    lbest = values[i];
                    li = i;
                }
            ids[rank] = expert;
            if (ids2 != nullptr) ids2[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), kF16MinNormal);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) {
        const float wv = selected * inverse_selected_sum;
        weights[lane] = wv;
        if (weights2 != nullptr) weights2[lane] = wv;
    }
}
template <int NE, int K>
__launch_bounds__(256, 1) __global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.  Block b routes token b.
    if (threadIdx.y != 0) return;
    route_token<NE, K>(logits + blockIdx.x * NE, ids + blockIdx.x * K, weights + blockIdx.x * K, nullptr, nullptr,
                       threadIdx.x);
}

// ===================================== the verify window's router in one kernel ======================================
//
// For T tokens: the first blocks (scheduled first) write the input rows' other forms, and fence; then a block a row
// of the logits (bf16_gemv_fp32_mmvf_multi's 256-thread block, mmvf_multi_row).  The last block to finish routes the
// tokens (`route_token`, a warp each); the routing warps, which wrote the mapped ids and weights, fence; then the
// ring's number, and the plan of the main GPU's hits (hit_plan_block).  In place of the gemv, the top K,
// doorbell_publish and verify_hit_plan.  A template of the routing's shape (NE experts, K picks: with_routing).
//
// The rows' forms: a mapped copy; or their q8_1 blocks for the GPUs' experts (quantize_q8_1_rows) and ggml's Q8_K
// blocks for the CPU pool (quantize_row_q8_K_ref), bitwise: the quantizers' float operations are written in PTX, which
// this file's fast-math flags (no denormals, approximate division) do not change - q8_1's divisions approximate
// (div.approx.f32, q8_1_warp_block's __fdividef in a file without fast math, as ggml's fast-math build divides), Q8_K's
// IEEE (the CPU's).  A block takes four Q8_K blocks (292
// bytes each), so its rows go out in 16-byte stores, full PCIe transactions: a block each, written 4 bytes at a time,
// cost twice as much a byte.
constexpr int VR_THREADS = 256;   // mmvf_block_size of n_embd a multiple of 512
using lamina::kQ8_1Bytes;
using lamina::kQ8KBytes;
__device__ __forceinline__ float add_rn(float x, float y) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
    return r;
}
__device__ __forceinline__ float mul_rn(float x, float y) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
    return r;
}
__device__ __forceinline__ float div_rn(float x, float y) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
    return r;
}
__device__ __forceinline__ float div_approx(float x, float y) {   // __fdividef without flushing denormals
    float r;
    asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
    return r;
}
// four superblocks of 256 values a block (their 4 x 292 bytes of Q8_K and 4 x 288 of q8_1 are whole 16-byte stores;
// a warp a q8_1 block of each): block b's q8_1 blocks to xq1 (and xq1_out), its Q8_K blocks to xk_out, its floats to
// x_out, each when given
constexpr int kGroup = 4;
__device__ __forceinline__ void quantize_rows(const VerifyRouterArgs& a, int b) {
    __shared__ uint4 s_q1[kGroup * 8 * kQ8_1Bytes / 16];
    __shared__ uint4 s_qk[(kGroup * kQ8KBytes + 15) / 16];
    __shared__ unsigned s_amax[kGroup][8];
    __shared__ float s_max[kGroup][8];
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, per = a.n_embd / 256;
    const int groups = (per + kGroup - 1) / kGroup, tok = b / groups, sb0 = (b % groups) * kGroup;
    const int ns = min(kGroup, per - sb0);
    const float* xr = (a.x_rows != nullptr ? a.x_rows : a.x) + (size_t) tok * a.n_embd + (size_t) sb0 * 256;
    float x[kGroup];
#pragma unroll
    for (int j = 0; j < kGroup; ++j) x[j] = j < ns ? xr[j * 256 + t] : 0.0f;
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        if (j >= ns) break;
        const unsigned ax = __float_as_uint(x[j]) & 0x7fffffffu;   // |x|, ordered as an integer
        // q8_1 (q8_1_warp_block): d = amax / 127, q = round(x / d), both divisions approximate; the sum d times the
        // codes'
        const unsigned amax = __reduce_max_sync(0xffffffffu, ax);
        const float d = q8_1_finite(div_approx(__uint_as_float(amax), 127.0f));   // #606: q8_1_finite.hpp
        float q = 0.0f;
        if (amax != 0u) {   // roundf: half away from zero
            const float v = div_approx(x[j], d), r = truncf(v);
            q = fminf(fmaxf(fabsf(v - r) >= 0.5f ? r + copysignf(1.0f, v) : r, -127.0f), 127.0f);
        }
        const half2 ds = q8_1_warp_ds(d, (int) q);
        uint8_t* q1 = reinterpret_cast<uint8_t*>(s_q1) + (j * 8 + warp) * kQ8_1Bytes;
        q1[4 + lane] = (uint8_t) (int8_t) q;
        if (lane == 0) *reinterpret_cast<half2*>(q1) = ds;
        if (a.xk_out == nullptr) continue;
        // Q8_K: the superblock's first value of the largest magnitude, from each warp's
        const int first = __reduce_min_sync(0xffffffffu, ax == amax ? lane : 32);
        const float wmax = __shfl_sync(0xffffffffu, x[j], first & 31);
        if (lane == 0) {
            s_amax[j][warp] = amax;
            s_max[j][warp] = wmax;
        }
    }
    __syncthreads();
    // Q8_K: iscale = -127 / that value, q = min(127, nearest_int(iscale * x)), d = 1 / iscale, the sums of 16 quants
    uint8_t* qk = reinterpret_cast<uint8_t*>(s_qk);
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        if (j >= ns || a.xk_out == nullptr) break;
        unsigned best = 0u;
        float mx = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (s_amax[j][w] > best) {
                best = s_amax[j][w];
                mx = s_max[j][w];
            }
        uint8_t* blk = qk + j * kQ8KBytes;
        int qi = 0;
        if (best != 0u) {
            const float iscale = div_rn(-127.0f, mx);
            qi =
                min(127, (int) (__float_as_uint(add_rn(mul_rn(iscale, x[j]), 12582912.0f)) & 0x007fffffu) - 0x00400000);
            if (t == 0) *reinterpret_cast<float*>(blk) = div_rn(1.0f, iscale);
        } else if (t == 0) {
            *reinterpret_cast<float*>(blk) = 0.0f;
        }
        blk[4 + t] = (uint8_t) (int8_t) qi;
        int bsum = qi;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o);   // within the 16-lane halves
        if ((lane & 15) == 0) reinterpret_cast<int16_t*>(blk + 4 + 256)[t >> 4] = (int16_t) bsum;
    }
    __syncthreads();
    const size_t row1 = (size_t) per * 8 * kQ8_1Bytes, at1 = (size_t) sb0 * 8 * kQ8_1Bytes;
    const int n1 = ns * 8 * kQ8_1Bytes / 16, nk = (ns * kQ8KBytes + 15) / 16;
    if (t < n1) {
        const uint4 v = s_q1[t];
        reinterpret_cast<uint4*>(a.xq1 + tok * row1 + at1)[t] = v;
        if (a.xq1_out != nullptr) reinterpret_cast<uint4*>(a.xq1_out + tok * row1 + at1)[t] = v;
    }
    if (a.xk_out != nullptr && t < nk)
        reinterpret_cast<uint4*>(a.xk_out + (size_t) tok * a.xk_stride + (size_t) sb0 * kQ8KBytes)[t] = s_qk[t];
    if (a.x_out != nullptr && t < ns * 64)
        reinterpret_cast<float4*>(a.x_out + (size_t) tok * a.n_embd + (size_t) sb0 * 256)[t] =
            reinterpret_cast<const float4*>(xr)[t];
}
template <int NE, int K, int TT>
__global__ void __launch_bounds__(VR_THREADS) verify_router_kernel(VerifyRouterArgs a, int n_copy) {
    __shared__ bool s_last;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, b = (int) blockIdx.x;
    if (b < n_copy) {
        if (a.xq1 != nullptr) {
            quantize_rows(a, b);
        } else {
            for (int i = b * VR_THREADS + t; i < TT * a.n_embd / 4; i += n_copy * VR_THREADS)
                reinterpret_cast<float4*>(a.x_out)[i] = reinterpret_cast<const float4*>(a.x)[i];
        }
        __threadfence_system();   // this thread's writes before the block counts as done
    } else {
        const int row = b - n_copy;
        float acc[kMmvfMaxRows];
        mmvf_multi_row<VR_THREADS>(a.x, a.w + (size_t) row * a.n_embd, a.n_embd, TT, acc);
        if (t == 0)
            for (int k = 0; k < TT; ++k)
                a.logits[(size_t) k * a.n_expert + row] = a.bias ? acc[k] + a.bias[row] : acc[k];
        __threadfence();
    }
    __syncthreads();
    if (t == 0) s_last = atomicAdd(a.counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    if (warp < TT) {
        route_token<NE, K>(a.logits + (size_t) warp * a.n_expert, a.ids + warp * K, a.weights + warp * K,
                           a.ids_out != nullptr ? a.ids_out + warp * K : nullptr,
                           a.w_out != nullptr ? a.w_out + warp * K : nullptr, lane);
        __threadfence_system();
    }
    __syncthreads();
    if (t == 0) {   // warp 0 routed and fenced
        *(volatile uint32_t*) a.seq = a.ring;
        *a.counter = 0u;   // for the next launch
    }
    if (a.plan != nullptr) hit_plan_block(a.ids, TT * K, K, a.res, a.n_expert, a.slot_ptr, a.plan, a.cap);
}
template <int NE>
__global__ void __launch_bounds__(NE) bias_update(const float* __restrict__ logits, const float* __restrict__ predicted,
                                                  int n_tok, float scale, float* __restrict__ bias) {
    const int e = (int) threadIdx.x;
    float d = 0.0f;
    for (int t = 0; t < n_tok; ++t) d += logits[t * NE + e] - predicted[t * NE + e];
    bias[e] = fmaf(scale, d, bias[e]);
}
// The router's contract for the other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok
// tokens (8 per block).  The 512 / 10 shape keeps the Flash-Next kernels above.
template <int NE, int K>
__launch_bounds__(256, 1) __global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                     float* __restrict__ weights, int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE;
    ids += (size_t) tk * K;
    weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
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
        warp_argmax(best, expert);
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), kF16MinNormal);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}   // namespace
bool native_router_topk_supported(int n_expert, int k) {
    return (n_expert == kRouteExperts && k == kRoutePicks) || (n_expert == kRouteA3BExperts && k == kRouteA3BPicks);
}
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok,
                        void* stream) {
    if (n_expert == kRouteExperts && k == kRoutePicks) {   // Flash-Next's kernels, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    const size_t nl = (size_t) n_tok * n_expert * 4, no = (size_t) n_tok * k * 4;
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) || !valid(logits, nl) || !valid(ids, no) ||
        !valid(weights, no) || overlap(logits, nl, ids, no) || overlap(logits, nl, weights, no) ||
        overlap(ids, no, weights, no))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k), aligned buffers and "
                                    "disjoint outputs");
    route_topk<kRouteA3BExperts, kRouteA3BPicks>
        <<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights,
                                                                                              n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("native_router_topk: %s", cudaGetErrorString(error));
}
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    constexpr size_t nl = kRouteExperts * 4, no = kRoutePicks * 4;
    if (!stream || !valid(logits, nl) || !valid(ids, no) || !valid(weights, no) || overlap(logits, nl, ids, no) ||
        overlap(logits, nl, weights, no) || overlap(ids, no, weights, no))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<kRouteExperts, kRoutePicks><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("native_router_top10: %s", cudaGetErrorString(error));
}
void verify_router(const VerifyRouterArgs& a, void* stream) {
    if (!stream || a.n_tok < 1 || a.n_tok > kMmvqMaxCols || !with_routing(a.n_expert, a.k, [](auto, auto) {}) ||
        a.n_embd <= 0 || a.n_embd % 512 != 0 || !a.x || !a.w || !a.logits || !a.ids || !a.weights || !a.seq ||
        !a.counter || (a.plan && (!a.res || !a.slot_ptr)))
        throw std::invalid_argument("verify_router: 1..8 tokens, 512 experts and 10 picks (256 and 10 or 8), n_embd a "
                                    "multiple of 512, and buffers");
    if ((a.xk_out != nullptr &&
         (a.xq1 == nullptr || a.xk_stride < (a.n_embd / 256 * kQ8KBytes + 15) / 16 * 16 || a.xk_stride % 16)) ||
        (a.xq1_out != nullptr && a.xq1 == nullptr))
        throw std::invalid_argument("verify_router: the Q8_K and mapped q8_1 rows come with the q8_1 rows, the Q8_K "
                                    "rows a multiple of 16 bytes apart and at least a row's");
    const auto st = static_cast<cudaStream_t>(stream);
    const int n_copy = a.xq1 != nullptr     ? a.n_tok * ((a.n_embd / 256 + kGroup - 1) / kGroup)
                       : a.x_out != nullptr ? (a.n_tok * a.n_embd / 4 + VR_THREADS - 1) / VR_THREADS
                                            : 0;
    with_routing(a.n_expert, a.k, [&](auto ne, auto k) {
        constexpr int NE = ne, K = k;
        switch (a.n_tok) {
#define LAMINA_VR(T)                                                                                                   \
    case T: verify_router_kernel<NE, K, T><<<unsigned(n_copy + NE), VR_THREADS, 0, st>>>(a, n_copy); break;
            LAMINA_VR(1) LAMINA_VR(2) LAMINA_VR(3) LAMINA_VR(4) LAMINA_VR(5) LAMINA_VR(6) LAMINA_VR(7) LAMINA_VR(8)
#undef LAMINA_VR
        }
    });
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("verify_router: %s", cudaGetErrorString(error));
}
void verify_router_bias_update(const float* logits, const float* predicted, int n_tok, float* bias, void* stream,
                               int n_expert) {
    if (!stream || n_tok < 1 || n_tok > kMmvqMaxCols || !logits || !predicted || !bias ||
        (n_expert != kRouteExperts && n_expert != kRouteA3BExperts))
        throw std::invalid_argument("verify_router_bias_update: 1..8 tokens, 512 or 256 experts and buffers");
    const auto st = static_cast<cudaStream_t>(stream);
    const float scale = kBiasRate / (float) n_tok;
    if (n_expert == kRouteExperts)
        bias_update<kRouteExperts><<<1, kRouteExperts, 0, st>>>(logits, predicted, n_tok, scale, bias);
    else bias_update<kRouteA3BExperts><<<1, kRouteA3BExperts, 0, st>>>(logits, predicted, n_tok, scale, bias);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("verify_router_bias_update: %s", cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    native_router_route_multi(logits, ids, weights, kRouteExperts, kRoutePicks, n_tok, stream);
}
void native_router_route_multi(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok,
                               void* stream) {
    const size_t nl = size_t(n_tok) * n_expert * 4, no = size_t(n_tok) * k * 4;
    if (!stream || n_tok < 1 ||
        !with_routing(
            n_expert, k, [](auto, auto) {}) ||
        !valid(logits, nl) || !valid(ids, no) || !valid(weights, no) || overlap(logits, nl, ids, no) ||
        overlap(logits, nl, weights, no) || overlap(ids, no, weights, no))
        throw std::invalid_argument("native router requires a stream, a routing it has, aligned spans, and disjoint "
                                    "outputs");
    with_routing(n_expert, k, [&](auto ne, auto tk) {
        route<ne, tk><<<unsigned(n_tok), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    });
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("native_router_route_multi: %s", cudaGetErrorString(error));
}
}   // namespace lamina::kernels
