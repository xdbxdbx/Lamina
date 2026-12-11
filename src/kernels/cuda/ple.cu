// src/kernels/cuda/ple.cu - the PLE block's conv history advance (include/lamina/kernels/ple.hpp: the structure, and
// the history of `normalized` rows that is the conv's input).
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace lamina::kernels {
namespace {

constexpr int THREADS = 256;

// a template of the compiled shape (core/geometry.hpp): its hc x n_embd channels
template <int SH>
__global__ void history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized) {
    constexpr int CH = NG_HC * (int) lamina::core::kCompiledShapes[SH].n_embd;
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= CH) return;
    float* column = history + (size_t) channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        cuda_failed("ple_history_advance: %s: %s", what, cudaGetErrorString(e));
    }
}

}   // namespace

void ple_history_advance(float* hist, const float* normalized, void* stream, int shape) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (shape < 0 || shape >= lamina::core::kShapeCount)
        throw std::invalid_argument("ple_history_advance: no compiled shape " + std::to_string(shape));
    const int channels = NG_HC * (int) lamina::core::kCompiledShapes[shape].n_embd;
    if (spans_overlap({hist, (size_t) NG_HIST * channels * sizeof(float)}, {normalized, channels * sizeof(float)}))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    lamina::core::with_shape(shape, [&](auto sh) {
        history_advance_kernel<sh>
            <<<(channels + THREADS - 1) / THREADS, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized);
    });
    ck(cudaGetLastError(), "history advance launch");
}

}   // namespace lamina::kernels
