// src/kernels/cuda/mmvf_multi.cuh - one block's row, or rows, of the FP32-activation BF16 MMVF for up to kMmvfMaxRows
// activation rows, for bf16_gemv_fp32_mmvf_multi (native_bf16.cu) and the verify window's router (native_router.cu);
// both translation units compile with --use_fast_math, the pinned contract's arithmetic.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// MIT License, Copyright (c) 2023-2026 The ggml authors (see native_bf16.cu for the full notice).
#pragma once

#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace lamina::kernels {
namespace {

constexpr int kMmvfMaxRows = kMmvqMaxCols;   // activation rows: a verify window's tokens

// `bf16_f32_mmvf_kernel` for up to kMmvfMaxRows activation rows (x: n_tok rows of n_in) and R consecutive weight rows
// of one matrix (the first `rows` of them real): each pair's inputs are loaded once for the R rows, each thread walks
// the same pairs in the same order for every activation row, and each row is reduced exactly as the single-row kernel
// reduces it; thread 0 ends with acc[r][0 .. n_tok).
template <int BLOCK_SIZE, int R>
__device__ __forceinline__ void mmvf_multi_rows(const float* __restrict__ x, const uint16_t* __restrict__ row0,
                                                int n_in, int n_tok, int rows, float (&acc)[R][kMmvfMaxRows]) {
    const int t = threadIdx.x;
    __shared__ float partials[R][kMmvfMaxRows][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < kMmvfMaxRows; ++k) partials[r][k][t] = 0.0f;
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < kMmvfMaxRows; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float w0[R], w1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t weight = r < rows ? reinterpret_cast<const uint32_t*>(row0 + (size_t) r * n_in)[pair] : 0u;
            w0[r] = f32_from_bf16((uint16_t) weight);
            w1[r] = f32_from_bf16((uint16_t) (weight >> 16));
        }
#pragma unroll
        for (int k = 0; k < kMmvfMaxRows; ++k) {
            if (k >= n_tok) break;
            const float2 input = reinterpret_cast<const float2*>(x + (size_t) k * n_in)[pair];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][k] = __fmaf_rn(w0[r], input.x, acc[r][k]);
                acc[r][k] = __fmaf_rn(w1[r], input.y, acc[r][k]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < kMmvfMaxRows; ++k) {
            if (k >= n_tok) break;
            acc[r][k] = warp_sum(acc[r][k]);
        }
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < kMmvfMaxRows; ++k) {
                    if (k >= n_tok) break;
                    partials[r][k][t / 32] = acc[r][k];
                }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < kMmvfMaxRows; ++k) {
                    if (k >= n_tok) break;
                    acc[r][k] = warp_sum(partials[r][k][t]);
                }
        }
    }
}

}   // namespace
}   // namespace lamina::kernels
