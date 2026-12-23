// src/kernels/cuda/vecdotq.cuh - the dot products against q8_1 activations that the dense products (native_mmvq.cu,
// draft_proxy.cu, native_mma.cu's helpers) and the expert kernels (iq_dot.cuh) share: llama.cpp's helpers, the formats
// both run (Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q8_0) and the two of them split into a weight's decode and
// an activation's dot (Split).  Each includer compiles them in its own mode (native_mmvq.cu with --use_fast_math,
// iq_kernels.cu without), as their copies were; none divides.
//
// Transcribed from llama.cpp (ggml/src/ggml-cuda/vecdotq.cuh at the commit in third_party/ggml/VERSION.txt; MIT
// license, third_party/ggml/LICENSE); the block structs are its ggml-common.h's (their declarations alone: the grids
// are iq_dot.cuh's).  The ints a call takes (VDR) are that commit's, which the build's ggml (third_party/ggml-src) no
// longer has for Q3_K and Q6_K (1 here, 2 there): the kernels' lane partition, and with it their sums' order, stays.
// Q8: the activations' block, ggml's block_q8_1 or BlockQ8_1 (the same layout).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dp4a.hpp"

#include <cstdint>

namespace lamina::kernels {
namespace {

// ---------------------------------------------------------------- the helpers
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }

// IQ4_NL's and IQ4_XS's codebook, read as four words (hence the alignment)
__device__ const __align__(4) int8_t kIq4nlValues[16] = LAMINA_IQ4NL_VALUES;

// eight 4-bit codes through a 16-entry int8 table held as its four words `tb`: the low nibbles' values, the high ones'
__device__ __forceinline__ int2 iq4_lookup(const int& q4, const uint32_t (&tb)[4]) {
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(tb[0], tb[1], q4 >> shift);
        const uint32_t high = __byte_perm(tb[2], tb[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    const uint32_t tb[4] = {table32[0], table32[1], table32[2], table32[3]};
    return iq4_lookup(q4, tb);
}

// the 6-bit scale and min of the 32-value group pair `bq8_offset / 2` (vecdotq.cuh, shared by Q4_K and Q5_K)
__device__ __forceinline__ void k_scales(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}

// ---------------------------------------------------------------- the dot products
template <class Q8>
__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;   // 2-byte aligned blocks: 16-bit reads
    const Q8* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = LAMINA_DP4A(u, qx, sumi);
        sumi = LAMINA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

template <class Q8>
__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kIq4nlValues);
        sumi = LAMINA_DP4A(v.x, q8[l + 0], sumi);
        sumi = LAMINA_DP4A(v.y, q8[l + 4], sumi);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

// Q4_K / Q5_K: the integer dot order and expression of vec_dot_q4_K_q8_1_impl_vmmq and vec_dot_q5_K_q8_1_impl_vmmq
__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(const int* __restrict__ v, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ sc,
                                                             const uint8_t* __restrict__ m, const half2& dm4,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = LAMINA_DP4A(v1i, u[2 * i + 1], LAMINA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = LAMINA_DP4A(0x01010101, u[2 * i + 1], LAMINA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// the ints and scales of the two q8_1 blocks a Q4_K / Q5_K call takes
template <class Q8>
__device__ __forceinline__ void k_q8_ints(const Q8* __restrict__ bq8_1, int bq8_offset, int iqs, int (&u)[4],
                                          float (&d8)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q8* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
}

template <class Q8>
__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scales(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
    k_q8_ints(bq8_1, bq8_offset, iqs, u, d8);
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(const int* __restrict__ vl, const int* __restrict__ vh,
                                                             const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                             const uint8_t* __restrict__ m, const half2& dm5,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = LAMINA_DP4A(v0i, u[2 * i + 0], LAMINA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = LAMINA_DP4A(0x01010101, u[2 * i + 0], LAMINA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

template <class Q8>
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scales(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
    k_q8_ints(bq8_1, bq8_offset, iqs, u, d8);
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}

// Q6_K and Q3_K in two forms of one arithmetic: the impl for callers holding their activations as arrays (the
// multi-column traits), the dot loading each activation inside its loop (the one-column products, the experts; and
// Q6_K's, through vec_dot_q6_K_sum's accessor act(i, u, d8), the drafter). Loaded before the loop, the experts' Q6_K
// kernels ran 1.6% and the drafter's rescore 7.6% slower; the impls and Q3_K's dot through such an accessor compile
// otherwise.
// Q6_K, VDR 1: signed 16-value scales, the quants less 32 in bytes, vec_dot_q6_K_q8_1_impl_mmvq's float order
template <class Act>
__device__ __forceinline__ float vec_dot_q6_K_sum(int vl, int vh, const int8_t* __restrict__ scales, Act act) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        int u;
        float d8;
        act(i, u, d8);
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = lamina_q6_quants(vil, vih);   // (vil | vih) - 32
        sumf += d8 * (LAMINA_DP4A(vi, u, 0) * sc);
    }
    return sumf;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(int vl, int vh, const int* __restrict__ u,
                                                             const int8_t* __restrict__ scales, float d,
                                                             const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = lamina_q6_quants(vil, vih);   // (vil | vih) - 32
        sumf += d8[i] * (LAMINA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

template <class Q8>
__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const float sumf = vec_dot_q6_K_sum(vl, vh, bq6_K->scales + scale_offset, [&](int i, int& u, float& d8) {
        u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    });
    return __half2float(bq6_K->d) * sumf;
}

// Q3_K, VDR 1: a 2-bit low part and a high bit (hmask, 0 meaning -4) per value, 16 6-bit scales a block, offset by
// 32; vec_dot_q3_K_q8_1_impl_mmvq's float order
__device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(int vl, int vh, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ scales, int scale_offset,
                                                             float d3, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;
        const int sc_low = (scales[isc % (QK_K / 32)] >> (4 * (isc / (QK_K / 32)))) & 0xF;
        const int sc_high = ((scales[(QK_K / 32) + isc % (QK_K / 64)] >> (2 * (isc / (QK_K / 64)))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (LAMINA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

template <class Q8>
__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q3_K* bq3_K = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const int vl = get_int_b2(bq3_K->qs, iqs);
    const int vh = ~get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2)) >> bq8_offset;   // 0 / 1 -> 4 / 0 subtracted
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int u = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        const float d8 = __low2float(bq8_1[bq8_offset + i].ds);
        const int isc = scale_offset + 2 * i;
        const int sc_low = (bq3_K->scales[isc % (QK_K / 32)] >> (4 * (isc / (QK_K / 32)))) & 0xF;
        const int sc_high = ((bq3_K->scales[(QK_K / 32) + isc % (QK_K / 64)] >> (2 * (isc / (QK_K / 64)))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8 * (LAMINA_DP4A(vi, u, 0) * sc);
    }
    return __half2float(bq3_K->d) * sumf;
}

// IQ4_XS, VDR 4
template <class Q8>
__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kIq4nlValues);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = LAMINA_DP4A(v.x, u0, sumi);
        sumi = LAMINA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

constexpr int VDR_Q8_0 = 2;   // VDR_Q8_0_Q8_1_MMVQ
template <class Q8>
__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const Q8* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = LAMINA_DP4A(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    const float d8_0 = __half2float(bq8_0->d), d8_1 = __low2float(bq8_1->ds);
    return d8_0 * d8_1 * ((float) sumi);
}

// ------------------------------------------------------------ the dots split, to decode a weight once for many entries
// `load` takes what depends on the weight (grid words and their negative values' bytes, integer scales, the block scale
// as a float; the codebook `grid()`, `grid_bytes` long, from `lut`: the table or a copy of it), `fetch` an activation's
// ints and scale, `apply` the dot's integer chain and float expression, so that apply(load(w), fetch(x)) is the dot's
// value bitwise (expert_grouped_parity checks it through the grouped kernels, mmvq_multi_parity through the dense
// multi-column products).
template <int TY> struct Split;
template <int N, int D = 1> struct SplitAct {   // N ints of D q8_1 blocks
    int u[N];
    float d8[D];
};
template <int N> struct SplitAct<N, 1> {
    int u[N];
    float d8;
};
// the 8 ints and the scale of q8_1 block b
template <class Q8> __device__ __forceinline__ SplitAct<8> fetch8(const Q8* __restrict__ b) {
    SplitAct<8> a;
#pragma unroll
    for (int l = 0; l < 8; ++l) a.u[l] = get_int_b4(b->qs, l);
    a.d8 = __low2float(b->ds);
    return a;
}
struct SplitNoGrid {
    static constexpr int grid_bytes = 0;
};
template <> struct Split<GgmlType::IQ4_XS> : SplitNoGrid {   // IQ4_XS
    using A = SplitAct<8>;
    struct W {
        int2 v[4];
        int ls;
        float dw;
    };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void*) {
        W w;
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
#pragma unroll
        for (int j = 0; j < 4; ++j) w.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kIq4nlValues);
        w.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        w.dw = __half2float(bq4->d);
        return w;
    }
    template <class Q8> __device__ static A fetch(const Q8* __restrict__ bq8_1, int iqs) {
        return fetch8(bq8_1 + iqs / 4);
    }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = LAMINA_DP4A(w.v[j].x, a.u[j + 0], sumi);
            sumi = LAMINA_DP4A(w.v[j].y, a.u[j + 4], sumi);
        }
        sumi *= w.ls - 32;
        const float d = w.dw * a.d8;
        return d * sumi;
    }
};
template <> struct Split<GgmlType::Q2_0> : SplitNoGrid {   // Q2_0
    using A = SplitAct<8>;
    struct W {
        int qx[4], qy[4];
        float d2;
    };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void*) {
        W w;
        const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
        w.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            w.qx[j] = __byte_perm(qe, qo, 0x5140);
            w.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return w;
    }
    template <class Q8> __device__ static A fetch(const Q8* __restrict__ bq8_1, int iqs) { return fetch8(bq8_1 + iqs); }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = LAMINA_DP4A(a.u[2 * j + 0], w.qx[j], sumi);
            sumi = LAMINA_DP4A(a.u[2 * j + 1], w.qy[j], sumi);
        }
        return w.d2 * a.d8 * sumi;
    }
};

}   // namespace
}   // namespace lamina::kernels
