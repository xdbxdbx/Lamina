// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. Scope: include/lamina/kernels/native_mmvq.hpp.
//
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

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/dp4a.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mma.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/warp.cuh"
#include "q8_1_il.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace lamina::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 && offsetof(IQ4XSBlock, scales_h) == 2 &&
              offsetof(IQ4XSBlock, scales_l) == 4 && offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 && offsetof(Q5KBlock, qs) == 48 &&
              offsetof(BlockQ8_1, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 && offsetof(Q4KBlock, scales) == 4 &&
              offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 && offsetof(Q6KBlock, qh) == 128 &&
              offsetof(Q6KBlock, scales) == 192 && offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 && offsetof(Q50Block, qh) == 2 &&
              offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == kQ8_0Bytes && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__launch_bounds__(QUANT_THREADS, 1) __global__ void native_quantize_q8_1_kernel(const float* __restrict__ x,
                                                                                BlockQ8_1* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return;   // n_in is a multiple of 32: only whole warps return.
    q8_1_warp_block(x[i], [&] { return &y[i / Q8K]; }, i % Q8K, i % Q8K == 0);
}

// silu(gate) * up, then native_quantize_q8_1_kernel's rounding of it: one kernel for the Qwen3.6 path's hidden rows.
__launch_bounds__(QUANT_THREADS, 1) __global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                                                       const float* __restrict__ up,
                                                                                       BlockQ8_1* __restrict__ y,
                                                                                       int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return;   // n_in is a multiple of 32: only whole warps return.
    const float xi = __fmul_rn(silu_fast(gate[i]), up[i]);
    q8_1_warp_block(xi, [&] { return &y[i / Q8K]; }, i % Q8K, i % Q8K == 0);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(const int* __restrict__ vl, const int* __restrict__ vh,
                                                const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                const uint8_t* __restrict__ m, const half2& dm5,
                                                const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = LAMINA_DP4A(v0i, u[2 * i], LAMINA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = LAMINA_DP4A(0x01010101, u[2 * i], LAMINA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5, const BlockQ8_1* __restrict__ bq8,
                                           int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const BlockQ8_1* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template <bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y,
                        int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * kWarpSize / QI;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w, const BlockQ8_1* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const BlockQ8_1* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = LAMINA_DP4A(u, qx, sumi);
        sumi = LAMINA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template <bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y,
                        int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * kWarpSize / 2;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                                const uint8_t* __restrict__ scales, int scale_offset, float d3,
                                                const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (LAMINA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template <bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y,
                        int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * kWarpSize / 16;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = LAMINA_IQ4NL_VALUES;

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                               int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = LAMINA_DP4A(v.x, u0, sumi);
        sumi = LAMINA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template <bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y,
                          int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * kWarpSize / 32;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(const int* __restrict__ v, const int* __restrict__ u,
                                                const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = LAMINA_DP4A(v1i, u[2 * i + 1], LAMINA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = LAMINA_DP4A(0x01010101, u[2 * i + 1], LAMINA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4, const BlockQ8_1* __restrict__ bq8,
                                           int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const BlockQ8_1* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template <bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y,
                        int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * kWarpSize / QI;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                                const int8_t* __restrict__ scales, float d,
                                                const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = lamina_q6_quants(vil, vih);
        sumf += d8[i] * (LAMINA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template <bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y,
                        int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * kWarpSize / 32;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the sum stored in Q8_1 (d times the codes' sum, an
// fp16), exactly as the pinned CUDA dot does; a signed-integer code substitution would round otherwise.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = LAMINA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = LAMINA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = LAMINA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = LAMINA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = LAMINA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = LAMINA_DP4A(v.x, q8[i], sumi);
        sumi = LAMINA_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template <typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void
native_small_mmvq_kernel(const Weight* __restrict__ w, const BlockQ8_1* __restrict__ x, float* __restrict__ y, int n_in,
                         int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * kWarpSize / Qi;
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ================================= ncols = 2..8 (speculative verify, small batches) ==================================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by mmvq_multi_parity). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = kMmvqMaxCols;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * kWarpSize / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W {
        int vl[2], vh[2];
        uint16_t aux[2];
        half2 dm;
        int bq8_offset;
    };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const BlockQ8_1* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * kWarpSize / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W {
        int v[2];
        uint16_t aux[2];
        half2 dm;
        int bq8_offset;
    };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const BlockQ8_1* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * kWarpSize / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W {
        int qx[4], qy[4];
        float d2;
    };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ x, int iqs) {
        const BlockQ8_1* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = LAMINA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = LAMINA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * kWarpSize / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W {
        int vl, vh;
        float d;
        const uint8_t* scales;
        int scale_offset, bq8_offset;
    };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * kWarpSize / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W {
        int vl, vh;
        float d;
        const int8_t* scales;
        int bq8_offset;
    };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * kWarpSize / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W {
        int2 v[4];
        int ls;
        float dw;
    };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = LAMINA_DP4A(r.v[j].x, u0, sumi);
            sumi = LAMINA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` keeps the block pointer (their decode is a few integer ops) and `apply` is
// the unchanged small_q8_dot. Their per-column cost is small; the win above is for the K and IQ formats.
template <typename Weight, int Qi> struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * kWarpSize / Qi;
    __device__ static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W {
        const Weight* w;
    };
    __device__ static W load(const Block* __restrict__ w, int) { return W{w}; }
    __device__ static float apply(const W& r, const BlockQ8_1* __restrict__ x, int k) {
        return small_q8_dot(r.w, x, k);
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): bitwise
// equal to the exact layout at 2-4 columns, to float rounding at 5-8 (2 warps group the partial sums differently).
// On the RTX 3090 (sm_86) it is no faster: per shape from 34% faster (small K, where the exact layout has 4 rows a
// block) to 45% slower, the multi-column calls of Qwen3.8-Flash-Next's verify windows 1-5% longer (IQ3_S,
// UD-Q4_K_XL), decode 1.6% slower on UD-IQ4_XS (PR #22).
bool g_multi_exact = true;

template <typename F, int NCOLS, int NW, int ROWS>
__launch_bounds__(NW* kWarpSize, 1) __global__ void
native_mmvq_multi_kernel(const typename F::Block* __restrict__ w, const BlockQ8_1* __restrict__ x,
                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = F::BPI * NW / WARPS;   // blocks per iteration scale with the warp count
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);   // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)   // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template <typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        native_mmvq_multi_kernel<F, NCOLS, NW, 2><<<blocks, dim3(kWarpSize, NW), 0, s>>>(w, x, y, n_in, n_out);
        return;
    }
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / F::DIV < F::BPI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_mmvq_multi_kernel<F, NCOLS, WARPS, WARPS><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
}

template <typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

// ============================ several products a launch ============================
// native_mmvq_multi_kernel<F, NCOLS, WARPS, 1> a job a block: block b is row b - (the rows of the jobs before) of its
// job's matrix, against that job's activations.  The sums and their order are that kernel's, so each value is the
// single launch's, bitwise.
struct MmvqJobTable {
    const void* w[kMmvqJobs];
    const BlockQ8_1* x[kMmvqJobs];
    float* y[kMmvqJobs];
    int end[kMmvqJobs];   // the first block past job j's rows
};
template <typename F, int NCOLS>
__launch_bounds__(WARPS* kWarpSize, 1) __global__ void native_mmvq_jobs_kernel(MmvqJobTable jt, int n_jobs, int n_in) {
    int job = 0;
#pragma unroll
    for (int j = 0; j + 1 < kMmvqJobs; ++j) job += (j + 1 < n_jobs && int(blockIdx.x) >= jt.end[j]) ? 1 : 0;
    const int first = job > 0 ? jt.end[job - 1] : 0;
    const int row = int(blockIdx.x) - first, n_out = jt.end[job] - first;
    const auto* w = static_cast<const typename F::Block*>(jt.w[job]);
    const BlockQ8_1* x = jt.x[job];
    const int tid = kWarpSize * int(threadIdx.y) + int(threadIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
        const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) tmp[j] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
    }
    __shared__ float partial[WARPS - 1][NCOLS][kWarpSize];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[l][j][threadIdx.x];
        tmp[j] = warp_sum(tmp[j]);
        if (threadIdx.x == 0) jt.y[job][std::size_t(j) * n_out + row] = tmp[j];
    }
}

// =================================== ncols = 2..8 from interleaved activations ===================================
//
// `native_quantize_q8_1_il` also writes the columns interleaved (native_mmvq.hpp), so one load reads the same int of
// every column. A warp takes R rows and walks their blocks in the chunks of the exact layout above - its lane l's chunk
// m is what thread 32 (m % 4) + l does in iteration m / 4 - with a sum per virtual warp, added in warp order before the
// xor tree; each weight block is decoded once (the traits' `load`) and every column takes the single-column dot's
// arithmetic, so each value is bitwise the multi-column kernel's. Formats whose lanes read consecutive ints of one q8_1
// block read the block-major copy; IQ4_XS, whose lanes read the same int of consecutive blocks, the position-major one.
//
// Per format: the traits' blocks and `load`, and `apply` for NC columns (kby = the columns' first q8_1 block of the
// weight block): the single-column `apply`'s expression per column.
struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int sumi[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sumi[c] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int u0[NC], u1[NC];
            x.u(b, j, u0);
            x.u(b, j + 4, u1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sumi[c] = LAMINA_DP4A(r.v[j].x, u0[c], sumi[c]);
                sumi[c] = LAMINA_DP4A(r.v[j].y, u1[c], sumi[c]);
            }
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int s = sumi[c] * (r.ls - 32);
            const float d = r.dw * d8[c];
            out[c] = d * s;
        }
    }
};
struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        const float2 dm4f = __half22float2(r.dm);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
                const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
                const int dot1 = LAMINA_DP4A(v1i, u[2 * i + 1][c], LAMINA_DP4A(v0i, u[2 * i][c], 0));
                const int dot2 = LAMINA_DP4A(0x01010101, u[2 * i + 1][c], LAMINA_DP4A(0x01010101, u[2 * i][c], 0));
                sumf_d += d8[i][c] * (dot1 * sc[i]);
                sumf_m += d8[i][c] * (dot2 * m[i]);
            }
            out[c] = dm4f.x * sumf_d - dm4f.y * sumf_m;
        }
    }
};
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        const float2 dm5f = __half22float2(r.dm);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vl0i = (r.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                const int vl1i = (r.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
                const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
                const int v0i = vl0i | vh0i;
                const int v1i = vl1i | vh1i;
                const int dot1 = LAMINA_DP4A(v0i, u[2 * i][c], LAMINA_DP4A(v1i, u[2 * i + 1][c], 0));
                const int dot2 = LAMINA_DP4A(0x01010101, u[2 * i][c], LAMINA_DP4A(0x01010101, u[2 * i + 1][c], 0));
                sumf_d += d8[i][c] * (dot1 * sc[i]);
                sumf_m += d8[i][c] * (dot2 * m[i]);
            }
            out[c] = dm5f.x * sumf_d - dm5f.y * sumf_m;
        }
    }
};
struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
        int vi[2], sc[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i] = r.scales[4 * i];
            const int vil = (r.vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
            vi[i] = lamina_q6_quants(vil, vih);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) sumf += d8[i][c] * (LAMINA_DP4A(vi[i], u[i][c], 0) * sc[i]);
            out[c] = r.d * sumf;
        }
    }
};
// Q8_0: its traits keep the block pointer (`small_q8_dot` loads it per column); here the codes and scale load once.
struct IlQ80 {
    using F = SmallTraits<Q80Block, 8>;
    static constexpr bool PM = false;
    struct W {
        int v[2];
        float d0;
    };
    __device__ static W load(const Q80Block* __restrict__ w, int iqs) {
        W r;
        r.v[0] = load_int_b2(w->qs, iqs);
        r.v[1] = load_int_b2(w->qs, iqs + 1);
        r.d0 = w->d;
        return r;
    }
    template <int NC, class X>
    __device__ static void apply(const W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u0[NC], u1[NC];
        x.u(kby, iqs, u0);
        x.u(kby, iqs + 1, u1);
        float d8[NC];
        x.scales(kby, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
            sumi = LAMINA_DP4A(r.v[0], u0[c], sumi);
            sumi = LAMINA_DP4A(r.v[1], u1[c], sumi);
            const float d0 = r.d0;
            const float d1 = d8[c];
            out[c] = d0 * d1 * float(sumi);
        }
    }
};
template <typename I> struct IlLoad {
    using W = typename I::F::W;
    __device__ static W load(const typename I::F::Block* w, int kqs) { return I::F::load(w, kqs); }
};
template <> struct IlLoad<IlQ80> {
    using W = IlQ80::W;
    __device__ static W load(const Q80Block* w, int kqs) { return IlQ80::load(w, kqs); }
};

// A warp's R rows from row0 of a matrix of n_out rows (bpr blocks a row) against the NC columns x
template <typename I, int NC, int R, class X>
__device__ __forceinline__ void il_group(const typename I::F::Block* __restrict__ w, const X& x, float* __restrict__ y,
                                         int bpr, int n_out, int row0, int lane, int kqs, int nm) {
    using F = typename I::F;
    constexpr int SUB = kWarpSize / F::T;   // weight blocks a chunk covers
    float acc[4][R][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
    for (int m0 = 0; m0 < nm; m0 += 4) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = SUB * (m0 + v) + lane / F::T;
            if (kbx < bpr) {
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                    const typename IlLoad<I>::W wv = IlLoad<I>::load(w + std::size_t(row) * bpr + kbx, kqs);
                    float o[NC];
                    I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                    for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float s = acc[0][i][c];
            s += acc[1][i][c];
            s += acc[2][i][c];
            s += acc[3][i][c];
            s = warp_sum(s);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
        }
}

template <typename I, int NC, int R>
__launch_bounds__(4 * kWarpSize) __global__ void
native_mmvq_il_kernel(const typename I::F::Block* __restrict__ w, const void* __restrict__ xq,
                      const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = kWarpSize / F::T;
    const int lane = int(threadIdx.x) & (kWarpSize - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    // A grid-stride loop over the row groups, though the grid gives each warp one: without it ptxas gives several
    // instances fewer registers, and Q6_K's at 3 columns run 10-50% slower (the rows-a-warp table is measured on it).
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4)
        il_group<I, NC, R>(w, x, y, bpr, n_out, grp * R, lane, kqs, nm);
}

// Several products a launch: a warp takes a row group of the job its index falls in.  The sums are il_group's.
struct MmvqIlJobTable {
    const void* w[kMmvqJobs];
    const int* xq[kMmvqJobs];   // the columns' interleaved ints, in the order
                                // the format reads (block or position major)
    const float* xd[kMmvqJobs];
    float* y[kMmvqJobs];
    int end[kMmvqJobs];   // the first row group past job j's
    int n_out[kMmvqJobs];
};
// (a table read by a run-time index would be copied to every thread's stack)
template <class T> __device__ __forceinline__ T job_of(T const (&v)[kMmvqJobs], int j) {
    T r = v[0];
#pragma unroll
    for (int i = 1; i < kMmvqJobs; ++i) r = j == i ? v[i] : r;
    return r;
}
template <typename I, int NC, int R>
__launch_bounds__(4 * kWarpSize) __global__ void native_mmvq_il_jobs_kernel(MmvqIlJobTable jt, int n_jobs, int n_in) {
    using F = typename I::F;
    constexpr int SUB = kWarpSize / F::T;
    const int lane = int(threadIdx.x) & (kWarpSize - 1);
    const int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    int job = 0;
#pragma unroll
    for (int j = 0; j + 1 < kMmvqJobs; ++j) job += (j + 1 < n_jobs && grp >= jt.end[j]) ? 1 : 0;
    const int first = job > 0 ? job_of(jt.end, job - 1) : 0;
    const int n_out = job_of(jt.n_out, job), row0 = (grp - first) * R;
    if (row0 >= n_out) return;   // (the last block's warps past the last job)
    const auto x = q8_1_cols<NC, I::PM>(job_of(jt.xq, job), job_of(jt.xd, job), n_in / Q8K);
    const int bpr = n_in / F::DIV;
    il_group<I, NC, R>(static_cast<const typename F::Block*>(job_of(jt.w, job)), x, job_of(jt.y, job), bpr, n_out, row0,
                       lane, F::kqs(lane), (bpr + SUB - 1) / SUB);
}

template <typename I, int R>
void launch_il(const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out, int ncols,
               cudaStream_t s) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {
        native_mmvq_il_kernel<I, 1, R><<<blocks, 4 * kWarpSize, 0, s>>>(w, x_q8_1, nullptr, y, n_in, n_out);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
        // clang-format off
#define LAMINA_IL_CASE(N) case N: native_mmvq_il_kernel<I, N, R><<<blocks, 4 * kWarpSize, 0, s>>>(w, xq, xd, y, n_in, n_out); break;
        LAMINA_IL_CASE(2) LAMINA_IL_CASE(3) LAMINA_IL_CASE(4) LAMINA_IL_CASE(5) LAMINA_IL_CASE(6) LAMINA_IL_CASE(7)
        LAMINA_IL_CASE(8)
#undef LAMINA_IL_CASE
        default: throw std::invalid_argument("native_mmvq_il requires 1 <= ncols <= 8");
    }
    // clang-format on
}

template <typename I>
void launch_il_rows(int r, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out,
                    int ncols, cudaStream_t s) {
    switch (r) {
        case 1: launch_il<I, 1>(weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case 4: launch_il<I, 4>(weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        default: launch_il<I, 2>(weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
    }
}

// native_quantize_q8_1_kernel plus the interleaved copy (native_mmvq.hpp): the same values in the same bytes
__launch_bounds__(QUANT_THREADS, 1) __global__ void
native_quantize_q8_1_il_kernel(const float* __restrict__ x, BlockQ8_1* __restrict__ y, int8_t* __restrict__ bm,
                               int8_t* __restrict__ pm, float* __restrict__ dl, int n_in, int n_total, int cp) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_total) return;   // n_in is a multiple of 32: only whole warps return.
    const int c = i / n_in, e = i - c * n_in, b = e / Q8K, p = (e % Q8K) / 4, nb = n_in / Q8K;
    const Q81Code code = q8_1_warp_block(x[i], [&] { return &y[i / Q8K]; }, i % Q8K, i % Q8K == 0);
    bm[(std::size_t(b * 8 + p) * cp + c) * 4 + e % 4] = code.q;
    pm[(std::size_t(p * nb + b) * cp + c) * 4 + e % 4] = code.q;
    if (e % Q8K == 0) dl[std::size_t(b) * cp + c] = __low2float(code.ds);
}

// The interleaved copy of a q8_1 image another kernel wrote,
// as the kernel above lays it out: a thread an int (4 values)
__global__ void native_q8_1_il_from_kernel(const BlockQ8_1* __restrict__ y, int* __restrict__ bm, int* __restrict__ pm,
                                           float* __restrict__ dl, int nb, int n_ints, int cp) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_ints) return;
    const int blk = i / 8, p = i % 8;   // the q8_1 block (column c's block b at c * nb + b) and its int
    const int c = blk / nb, b = blk - c * nb;
    const int v = reinterpret_cast<const int*>(y[blk].qs)[p];
    bm[std::size_t(b * 8 + p) * cp + c] = v;
    pm[std::size_t(p * nb + b) * cp + c] = v;
    if (p == 0) dl[std::size_t(b) * cp + c] = __low2float(y[blk].ds);
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}

template <typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / 32 < 2 * WARPS * kWarpSize / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

}   // namespace

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(BlockQ8_1);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<BlockQ8_1*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_swiglu_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<BlockQ8_1*>(x_q8_1), n_total);
    launch_check();
}

namespace {
// The per-type products native_mmvq dispatches to
void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / QK < VDR * WARPS * kWarpSize / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / 64 < WARPS * kWarpSize / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / 256 < WARPS * kWarpSize / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / 256 < 4 * WARPS * kWarpSize / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / 256 < WARPS * kWarpSize / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const BlockQ8_1*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    if (n_in / 256 < WARPS * kWarpSize / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}   // namespace

bool native_mmvq_jobs(int ggml_type, const MmvqJob* jobs, int n_jobs, int n_in, int ncols, void* stream) {
    using F = SmallTraits<Q80Block, 8>;
    // (a row of fewer blocks than an iteration takes, and the generic multi-column layout, are other kernels)
    if (ggml_type != GgmlType::Q8_0 || jobs == nullptr || n_jobs < 1 || n_jobs > kMmvqJobs || ncols < 1 ||
        ncols > MAX_NCOLS || n_in <= 0 || n_in % 32 != 0 || n_in / F::DIV < F::BPI || !g_multi_exact)
        return false;
    MmvqJobTable jt{};
    int rows = 0;
    for (int j = 0; j < n_jobs; ++j) {
        if (jobs[j].weights == nullptr || jobs[j].x_q8_1 == nullptr || jobs[j].y == nullptr || jobs[j].n_out <= 0)
            return false;
        jt.w[j] = jobs[j].weights;
        jt.x[j] = static_cast<const BlockQ8_1*>(jobs[j].x_q8_1);
        jt.y[j] = jobs[j].y;
        jt.end[j] = rows += jobs[j].n_out;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(kWarpSize, WARPS);
    switch (ncols) {
        // clang-format off
#define LAMINA_JOBS_CASE(N) case N: native_mmvq_jobs_kernel<F, N><<<unsigned(rows), threads, 0, s>>>(jt, n_jobs, n_in); break;
        LAMINA_JOBS_CASE(1) LAMINA_JOBS_CASE(2) LAMINA_JOBS_CASE(3) LAMINA_JOBS_CASE(4) LAMINA_JOBS_CASE(5)
        LAMINA_JOBS_CASE(6) LAMINA_JOBS_CASE(7) LAMINA_JOBS_CASE(8)
#undef LAMINA_JOBS_CASE
        default: return false;
    }
    // clang-format on
    launch_check();
    return true;
}

bool native_mmvq_il_jobs(int ggml_type, const MmvqJob* jobs, int n_jobs, int n_in, int ncols, void* stream) {
    constexpr int R = 2;   // (Q8_0's rows a warp at 3+ columns, il_rows)
    if (ggml_type != GgmlType::Q8_0 || jobs == nullptr || n_jobs < 1 || n_jobs > kMmvqJobs || ncols < 2 ||
        ncols > MAX_NCOLS || n_in <= 0 || n_in % 32 != 0 || !g_multi_exact)
        return false;
    MmvqIlJobTable jt{};
    int groups = 0;
    for (int j = 0; j < n_jobs; ++j) {
        if (jobs[j].weights == nullptr || jobs[j].x_il == nullptr || jobs[j].y == nullptr || jobs[j].n_out <= 0)
            return false;
        const Q81IlParts parts = q8_1_il_parts(jobs[j].x_il, n_in, ncols);
        jt.w[j] = jobs[j].weights;
        jt.xq[j] = IlQ80::PM ? parts.pm : parts.bm;
        jt.xd[j] = parts.d;
        jt.y[j] = jobs[j].y;
        jt.n_out[j] = jobs[j].n_out;
        jt.end[j] = groups += (jobs[j].n_out + R - 1) / R;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned blocks = unsigned((groups + 3) / 4);
    switch (ncols) {
        // clang-format off
#define LAMINA_IL_JOBS_CASE(N) case N: native_mmvq_il_jobs_kernel<IlQ80, N, R><<<blocks, 4 * kWarpSize, 0, s>>>(jt, n_jobs, n_in); break;
        LAMINA_IL_JOBS_CASE(2) LAMINA_IL_JOBS_CASE(3) LAMINA_IL_JOBS_CASE(4) LAMINA_IL_JOBS_CASE(5) LAMINA_IL_JOBS_CASE(6)
        LAMINA_IL_JOBS_CASE(7) LAMINA_IL_JOBS_CASE(8)
#undef LAMINA_IL_JOBS_CASE
        default: return false;
    }
    // clang-format on
    launch_check();
    return true;
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == GgmlType::Q4_0 || ggml_type == GgmlType::Q5_0 || ggml_type == GgmlType::Q8_0 ||
           ggml_type == GgmlType::Q3_K || ggml_type == GgmlType::Q4_K || ggml_type == GgmlType::Q5_K ||
           ggml_type == GgmlType::Q6_K || ggml_type == GgmlType::IQ4_NL || ggml_type == GgmlType::IQ4_XS ||
           ggml_type == GgmlType::Q2_0 || ggml_type == GgmlType::IQ2_XXS || ggml_type == GgmlType::IQ2_XS ||
           ggml_type == GgmlType::IQ3_XXS || ggml_type == GgmlType::IQ3_S || ggml_type == GgmlType::IQ2_S ||
           ggml_type == GgmlType::IQ1_M;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
        case GgmlType::Q4_0:
            block_elems = 32;
            block_bytes = 18;
            break;
        case GgmlType::Q5_0:
            block_elems = 32;
            block_bytes = 22;
            break;
        case GgmlType::Q8_0:
            block_elems = 32;
            block_bytes = kQ8_0Bytes;
            break;
        case GgmlType::IQ4_NL:
            block_elems = 32;
            block_bytes = 18;
            break;
        case GgmlType::Q3_K:
            block_elems = 256;
            block_bytes = 110;
            break;
        case GgmlType::Q4_K:
            block_elems = 256;
            block_bytes = 144;
            break;
        case GgmlType::Q5_K:
            block_elems = 256;
            block_bytes = 176;
            break;
        case GgmlType::Q6_K:
            block_elems = 256;
            block_bytes = 210;
            break;
        case GgmlType::IQ4_XS:
            block_elems = 256;
            block_bytes = 136;
            break;
        case GgmlType::Q2_0:
            block_elems = 64;
            block_bytes = 18;
            break;
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ1_M:
            block_elems = 256;
            block_bytes = (int) iq_row_bytes(ggml_type, 256);
            break;
        default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream) {
    switch (ggml_type) {
        case GgmlType::Q4_0: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q5_0: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q8_0: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::IQ4_NL: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q3_K: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q4_K: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q5_K: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q6_K: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::IQ4_XS: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::Q2_0: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ1_M: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
        default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

std::size_t native_q8_1_il_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(n_in / Q8K) * std::size_t(native_q8_1_il_cp(ncols)) * (16 * sizeof(int) + sizeof(float));
}

Q81IlView native_q8_1_il_view(void* x_il, int n_in, int ncols) {
    validate_shape(n_in, ncols);
    validate_pointer(x_il);
    const Q81IlParts p = q8_1_il_parts(x_il, n_in, ncols);
    return {const_cast<int*>(p.bm), const_cast<int*>(p.pm), const_cast<float*>(p.d)};
}

Q81Out native_q8_1_out(void* x_q8_1, void* x_il, int n_in, int ncols) {
    Q81Out o;
    if (x_q8_1 == nullptr) return o;
    validate_shape(n_in, ncols);
    validate_pointer(x_q8_1);
    o.q = x_q8_1;
    o.nb = n_in / Q8K;
    if (x_il != nullptr && ncols >= 2) {
        o.il = native_q8_1_il_view(x_il, n_in, ncols);
        o.cp = native_q8_1_il_cp(ncols);
    }
    return o;
}

void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 8");
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    auto* bm = static_cast<int8_t*>(x_il);
    auto* pm = bm + std::size_t(nb) * 8 * cp * 4;
    auto* dl = reinterpret_cast<float*>(pm + std::size_t(nb) * 8 * cp * 4);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_quantize_q8_1_il_kernel<<<blocks, QUANT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<BlockQ8_1*>(x_q8_1), bm, pm, dl, n_in, n_total, cp);
    launch_check();
}

void native_q8_1_il_from(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2) throw std::invalid_argument("native_q8_1_il_from requires 2 <= ncols <= 8");
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    auto* bm = static_cast<int8_t*>(x_il);
    auto* pm = bm + std::size_t(nb) * 8 * cp * 4;
    auto* dl = reinterpret_cast<float*>(pm + std::size_t(nb) * 8 * cp * 4);
    const int n_ints = n_in / 4 * ncols;
    const unsigned blocks = unsigned((n_ints + QUANT_THREADS - 1) / QUANT_THREADS);
    native_q8_1_il_from_kernel<<<blocks, QUANT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BlockQ8_1*>(x_q8_1), reinterpret_cast<int*>(bm), reinterpret_cast<int*>(pm), dl, nb, n_ints,
        cp);
    launch_check();
}

namespace {
// Rows a warp at 1-4 columns ([ncols - 1]) by the row count, in classes around the model's shapes: below 2048 (the
// shared expert's 640, the keys' 512), 4096 (the output projections' 2560), 8192 (the gate projection's 6144), 12288
// (qkv's 10240), and more (the queries' 12288, the head's); 0: native_mmvq's kernels, which spread a row over four
// warps (IQ3_S's decode the weights once a column).  The fastest in the verify window on the RTX 3090
// (the kernels alone, CUPTI traces beside the other branches); 5-8 columns take 2 rows from 2048.
struct IlRows {
    int type;
    uint8_t r[4][5];
};
constexpr IlRows kIlRows[] = {
    {GgmlType::IQ4_XS, {{0, 0, 0, 0, 0}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 1, 2}}},
    {GgmlType::Q4_K, {{0, 0, 0, 0, 0}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},
    {GgmlType::Q5_K, {{0, 0, 0, 0, 0}, {0, 2, 1, 1, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},
    {GgmlType::Q6_K, {{0, 0, 0, 0, 0}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 2, 2, 1, 2}}},
    {GgmlType::Q8_0, {{0, 0, 0, 0, 0}, {0, 0, 4, 2, 1}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},
    {GgmlType::IQ3_S, {{1, 1, 1, 2, 2}, {1, 2, 4, 2, 2}, {1, 1, 1, 1, 1}, {1, 2, 2, 1, 1}}},
};
int il_rows(int type, int ncols, int n_out) {
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    for (const IlRows& e : kIlRows)
        if (e.type == type) return ncols <= 4 ? e.r[ncols - 1][cls] : cls ? 2 : 0;
    return 0;
}

int g_tune_rows = 0;       // native_mmvq_il_tune (tests, benchmarks): rows a warp for every shape (0: the table),
bool g_tune_one = false;   // and 1 column through these kernels too
bool g_no_mma = false;     // native_mmvq_il_tensor_cores(false): the dp4a kernels for every column count
}   // namespace
void native_mmvq_il_tensor_cores(bool on) { g_no_mma = !on; }
void native_mmvq_il_tune(int rows, bool one) {
    g_tune_rows = rows;
    g_tune_one = one;
}

namespace {
/// The formats with native_mmvq_il's own kernels (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0; the i-quants' are iq_mmvq_il's)
bool il_format(int ggml_type) noexcept {
    return ggml_type == GgmlType::IQ4_XS || ggml_type == GgmlType::Q4_K || ggml_type == GgmlType::Q5_K ||
           ggml_type == GgmlType::Q6_K || ggml_type == GgmlType::Q8_0;
}
}   // namespace

bool native_mmvq_il_takes(int ggml_type, int n_out, int ncols) noexcept {
    if (ncols < 2 || ncols > kMmvqMaxCols) return false;
    return (il_format(ggml_type) || iq_mmvq_il_supported(ggml_type)) && il_rows(ggml_type, ncols, n_out) != 0;
}

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream, bool tensor_cores) {
    if (ncols >= 2 && tensor_cores && !g_no_mma && !g_tune_rows &&
        native_mma(ggml_type, weights, x_il, y, n_in, n_out, ncols, stream))
        return;
    const bool il = il_format(ggml_type);
    const int r = g_tune_rows && (ncols > 1 || g_tune_one) ? g_tune_rows : il_rows(ggml_type, ncols, n_out);
    if (r == 0 || (!il && !iq_mmvq_il_supported(ggml_type))) {
        native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    if (!il) {
        iq_mmvq_il(ggml_type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream, r);
        return;
    }
    validate_shape(n_in, ncols, ggml_type == GgmlType::Q8_0 ? Q8K : QK);
    validate_pointer(weights);
    validate_pointer(ncols == 1 ? x_q8_1 : x_il);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
        case GgmlType::IQ4_XS: launch_il_rows<IlIQ4XS>(r, weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case GgmlType::Q4_K: launch_il_rows<IlQ4K>(r, weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case GgmlType::Q5_K: launch_il_rows<IlQ5K>(r, weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case GgmlType::Q6_K: launch_il_rows<IlQ6K>(r, weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case GgmlType::Q8_0: launch_il_rows<IlQ80>(r, weights, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
    }
    launch_check();
}

}   // namespace lamina::kernels
