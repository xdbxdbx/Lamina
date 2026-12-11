// tests/kernels/q8_0_code_cells.cuh - q8_0_code_test's blocks in ggml's block_q8_0 layout (the FP16 scale, then the
// 32 codes): q8_0_code's, a warp a block, compiled in each of the test's two files in that file's mode, and ggml's.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/q8_halves.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kCellWarps = 8;   // q8_0_code_cells' warps a block

__global__ void q8_0_code_cells(const float* x, uint8_t* y, int n) {
    const int b = (int) blockIdx.x * kCellWarps + (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (b >= n) return;   // the warp's own block: all its lanes or none
    float d;
    uint8_t* blk = y + (size_t) b * lamina::kQ8_0Bytes;
    blk[2 + lane] = (uint8_t) lamina::kernels::q8_0_code(x[(size_t) b * lamina::kQ8Values + lane], d);
    if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half(d);
}

}   // namespace

/// n blocks of x into y through q8_0_code, from the file without --use_fast_math (as the qwen35 path's kernels are
/// compiled) and from the one with it (Hy4-flash's and Inkling 2's)
void cells_ieee(const float* x, uint8_t* y, int n, cudaStream_t s);
void cells_fast_math(const float* x, uint8_t* y, int n, cudaStream_t s);
/// ggml-cuda's quantize_f32_q8_0_block over n blocks, compiled with --use_fast_math as ggml-cuda is
void blocks_ggml(const float* x, uint8_t* y, int n, cudaStream_t s);

inline unsigned cell_grid(int n) { return (unsigned) ((n + kCellWarps - 1) / kCellWarps); }
