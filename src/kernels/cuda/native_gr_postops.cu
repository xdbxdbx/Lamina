// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{dsv4-hc.cu,scale.cu,unary.cu,unary.cuh}.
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

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_gr_postops.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace lamina::kernels {
namespace {
constexpr int THREADS = 256;
// ggml SCALE uses scale*x+bias, including its +0 bias. Retain this operation
// explicitly so compile-time zero does not change signed-zero behavior.
__device__ __forceinline__ float scale_zero_bias(float x, float scale) { return __fmaf_rn(scale, x, 0.0f); }
__global__ void post(const float* residual, const float* __restrict__ block_out, const float* __restrict__ inject,
                     float* output, int n_embd, int hc, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    // token blockIdx.y: its stack, its block output and its injection
    residual += std::size_t(blockIdx.y) * n_embd * hc;
    output += std::size_t(blockIdx.y) * n_embd * hc;
    block_out += std::size_t(blockIdx.y) * n_embd;
    inject += std::size_t(blockIdx.y) * hc;
    const int c = int(i / n_embd), d = int(i % n_embd);
    const float weight = scale_zero_bias(sigmoid_fast(scale_zero_bias(inject[c], scale)), 2.0f);
    // Exact residual/output alias is supported; no other thread reads residual[i].
    output[i] = __fmaf_rn(block_out[d], weight, residual[i]);
}
void check_shape(int n, int hc) {
    if (n <= 0 || hc <= 0 || std::uint64_t(n) * hc > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native GR postops require positive bounded dimensions");
}
unsigned blocks(std::size_t n) { return unsigned((n + THREADS - 1) / THREADS); }
void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("native GR postops launch: ") + cudaGetErrorString(error));
}
}   // namespace

void native_gr_post(const float* residual, const float* block_out, const float* inject, float* output, int n_embd,
                    int hc, void* stream, int n_tok) {
    check_shape(n_embd, hc);
    if (n_tok < 1) throw std::invalid_argument("native GR postops require one token or more");
    const std::size_t stack = std::size_t(n_tok) * n_embd * hc * sizeof(float);
    const Span r{residual, stack}, b{block_out, std::size_t(n_tok) * n_embd * sizeof(float)},
        in{inject, std::size_t(n_tok) * hc * sizeof(float)}, o{output, stack};
    if (!span_ok(r) || !span_ok(b) || !span_ok(in) || !span_ok(o))
        throw std::invalid_argument("native GR postops require non-null four-byte aligned bounded buffers");
    // the output may be the residual exactly; no other two overlap
    if (spans_overlap(r, b) || spans_overlap(r, in) || spans_overlap(b, in) || spans_overlap(o, b) ||
        spans_overlap(o, in) || (output != residual && spans_overlap(o, r)))
        throw std::invalid_argument("native GR postops: buffers overlap (the output may be the residual exactly)");
    post<<<dim3(blocks(std::size_t(n_embd) * hc), unsigned(n_tok)), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, block_out, inject, output, n_embd, hc, 1.0f / float(hc));
    check_launch();
}
}   // namespace lamina::kernels
