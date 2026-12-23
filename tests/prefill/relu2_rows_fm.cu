// tests/prefill/relu2_rows_fm.cu - relu2_soft over rows as an engine in fast math (ggml-cuda's flag) computes it, for
// mmq_quant_parity
#include "lamina/kernels/activation.cuh"

#include <cuda_runtime.h>

namespace {
__global__ void relu2_kernel(const float* u, float* h, size_t n, float clamp) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = lamina::kernels::relu2_soft(u[i], clamp);
}
}   // namespace

void relu2_rows_fm(const float* u, float* h, size_t n, float clamp, cudaStream_t s) {
    constexpr int kThreads = 256;
    relu2_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, s>>>(u, h, n, clamp);
}
