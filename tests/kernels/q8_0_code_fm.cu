// tests/kernels/q8_0_code_fm.cu - q8_0_code_test's file compiled with --use_fast_math, as Hy4-flash's and Inkling
// 2's kernels are and llama.cpp's ggml-cuda: q8_0_code's blocks in that mode, and ggml's own.
#include "q8_0_code_cells.cuh"

namespace {

constexpr int kGgmlThreads = 128;

// ggml-cuda/cpy-utils.cuh's quantize_f32_q8_0_block (set_rows writes a q8_0 K/V cache with it), a thread a block,
// transcribed: its arithmetic, its order
__global__ void ggml_q8_0(const float* x, uint8_t* y, int n) {
    const int b = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n) return;
    const float* xb = x + (size_t) b * lamina::kQ8Values;
    float amax = 0.0f;
    for (int j = 0; j < lamina::kQ8Values; j++) amax = fmaxf(amax, fabsf(xb[j]));
    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    uint8_t* yb = y + (size_t) b * lamina::kQ8_0Bytes;
    *reinterpret_cast<__half*>(yb) = __float2half(d);
    for (int j = 0; j < lamina::kQ8Values; ++j) yb[2 + j] = (uint8_t) (int8_t) roundf(xb[j] * id);
}

}   // namespace

void cells_fast_math(const float* x, uint8_t* y, int n, cudaStream_t s) {
    q8_0_code_cells<<<cell_grid(n), kCellWarps * 32, 0, s>>>(x, y, n);
}

void blocks_ggml(const float* x, uint8_t* y, int n, cudaStream_t s) {
    ggml_q8_0<<<(unsigned) ((n + kGgmlThreads - 1) / kGgmlThreads), kGgmlThreads, 0, s>>>(x, y, n);
}
