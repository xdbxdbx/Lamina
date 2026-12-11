// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lamina/core/geometry.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/warp.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace lamina::kernels {
namespace {
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;   // a key's width, the cells a pooled key, the rotated part
static_assert(D == lamina::core::kCompiledGeometry.idx_key_dim && R == lamina::core::kCompiledGeometry.idx_block &&
                  ROT == lamina::core::kCompiledGeometry.n_rot,
              "the indexer is compiled for core/geometry.hpp");
// SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
__device__ __forceinline__ float cell_value(float raw) { return __half2float(__float2half_rn(raw)); }
// The four cells' sum of the block that `pos` completes, thread d's value (d < D): `cell(j)` the block's cell j, the
// last one `incoming`.  The spare's four gather indices all name cell zero (pos 0); completed blocks use chronological
// slices; each graph ADD materializes an F32 sum.
template <class Cell> __device__ __forceinline__ float block_sum(int pos, float incoming, Cell&& cell) {
    float sum = pos == 0 ? incoming : cell(0);
#pragma unroll
    for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : cell(j));
    return sum;
}
// The pooled key of the block `pos` completes from its cells' sum (thread d < D: its value's; the others' unused): the
// mean, RMS-normed, gamma, the first ROT values rotated at the block's position.  Every thread of the block calls it
// (it synchronizes the block); thread d < D gets value d.
template <bool SCALED>
__device__ float pooled_key(float sum, int pos, const float* __restrict__ gamma, float epsilon, float theta_scale,
                            const int32_t* __restrict__ mtab, const RopeKernelArgs& k) {
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) mean = __fmaf_rn(0.25f, sum, 0.0f);   // SCALE includes a zero bias.
    float square_sum = 0.0f;
    if (d < D) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y = 0.0f;
    if (d < D) {
        const int rope_pos = R * (pos / R);
        y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            float c, s;
            rope_cs<SCALED>(k, theta_scale, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s);
            const float a = values[pair], z = values[pair + ROT / 2];
            y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
        }
    }
    __syncthreads();   // values and partials are reused by the next call
    return y;
}
// One token's append; every thread of the block calls it (it synchronizes the block), a later call sees this one's
// tail writes.
template <bool SCALED>
__device__ void append_one(const float* __restrict__ raw, const int pos, const float* __restrict__ gamma, float epsilon,
                           float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                           int max_cells, float theta_scale, const int32_t* __restrict__ mtab,
                           const RopeKernelArgs& k) {
    const int d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    float incoming = 0.0f;
    if (d < D) {
        incoming = cell_value(raw[d]);
        if (slot < R - 1) tail[slot * D + d] = incoming;
    }
    if (pos != 0 && slot != R - 1) return;
    const float sum = d < D ? block_sum(pos, incoming, [&](int j) { return tail[j * D + d]; }) : 0.0f;
    const float y = pooled_key<SCALED>(sum, pos, gamma, epsilon, theta_scale, mtab, k);
    if (d < D) {
        if (pos == 0) dead[d] = y;
        else pooled[std::size_t(pos / R) * D + d] = y;
    }
}
// With `tail_snap`, the tail as it was is copied there first.
template <bool SCALED>
__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_stride, int n_tok,
                       const float* __restrict__ gamma, float epsilon, float* __restrict__ tail,
                       float* __restrict__ dead, float* __restrict__ pooled, int max_cells, float theta_scale,
                       const int32_t* __restrict__ mtab, float* __restrict__ tail_snap, RopeKernelArgs k) {
    if (tail_snap != nullptr) {
        for (int i = threadIdx.x; i < (R - 1) * D; i += blockDim.x) tail_snap[i] = tail[i];
        __syncthreads();
    }
    for (int t = 0; t < n_tok; ++t) {
        append_one<SCALED>(raw + std::size_t(t) * D, pos_dev[std::size_t(t) * pos_stride], gamma, epsilon, tail, dead,
                           pooled, max_cells, theta_scale, mtab, k);
        __syncthreads();   // this token's tail and pooled writes before the next token reads them
    }
}
// A run of cells from pos0 on, as append's tokens one after another leave the buffers: block i pools the run's i-th
// completed block (pos 0's, then each block's last cell), its cells before the run the tail's; the tail is
// append_run_tail's, after it.  Pos 0's key is `dead`.
template <bool SCALED>
__global__ void __launch_bounds__(THREADS)
append_run_blocks(const float* __restrict__ raw, int pos0, const float* __restrict__ gamma, float epsilon,
                  const float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                  float theta_scale, const int32_t* __restrict__ mtab, RopeKernelArgs k) {
    const int d = threadIdx.x, zero = pos0 == 0 ? 1 : 0;
    const int pos = blockIdx.x < zero ? 0 : pos0 + (R - 1 - pos0 % R) + R * (int(blockIdx.x) - zero);
    float sum = 0.0f;
    if (d < D) {
        const auto cell = [&](int j) {
            const int p = pos - (R - 1) + j;
            return p >= pos0 ? cell_value(raw[std::size_t(p - pos0) * D + d]) : tail[j * D + d];
        };
        sum = block_sum(pos, cell_value(raw[std::size_t(pos - pos0) * D + d]), cell);
    }
    const float y = pooled_key<SCALED>(sum, pos, gamma, epsilon, theta_scale, mtab, k);
    if (d < D) {
        if (pos == 0) dead[d] = y;
        else pooled[std::size_t(pos / R) * D + d] = y;
    }
}
// The tail the run's cells after its last completed block leave: a thread a value
__global__ void append_run_tail(const float* __restrict__ raw, int pos0, int n_tok, float* __restrict__ tail) {
    const int d = threadIdx.x, last = pos0 + n_tok - 1;
    for (int j = 0; j < R - 1; ++j) {
        const int p = last - ((last - j) % R + R) % R;   // the run's last cell of slot j, if any
        if (p >= pos0) tail[j * D + d] = cell_value(raw[std::size_t(p - pos0) * D + d]);
    }
}
// The completed blocks of a run of n_tok cells from pos0
int run_blocks(int pos0, int n_tok) {
    const int first_end = pos0 + (R - 1 - pos0 % R), last = pos0 + n_tok - 1;
    return (pos0 == 0 ? 1 : 0) + (first_end <= last ? (last - first_end) / R + 1 : 0);
}
void validate(Span s) {
    if (!span_ok(s)) throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
// The checks every append takes: the fixed geometry, capacity, epsilon, frequency and stream, and its n spans each
// taken, none overlapping
void check_append(const Span* spans, int n, float epsilon, const QsaShapes& s, int64_t max_cells,
                  const RopeScaling& scaling, void* stream) {
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || max_cells < 1 || max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument(
            "native QSA indexer requires fixed geometry, positive capacity/epsilon, valid frequency and explicit stream");
    for (int i = 0; i < n; ++i) validate(spans[i]);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (spans_overlap(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
}
// raw keys of n_tok tokens, gamma and the buffers: the spans of every append but its positions
constexpr int kKeySpans = 5;
void key_spans(Span* out, const float* raw, int n_tok, const float* gamma, const QsaIndexerBuffers& b,
               int64_t max_cells) {
    out[0] = {raw, std::size_t(n_tok) * D * 4};
    out[1] = {gamma, D * 4};
    out[2] = {b.tail, (R - 1) * D * 4};
    out[3] = {b.dead, D * 4};
    out[4] = {b.pooled, std::size_t(max_cells / R + 1) * D * 4};
}
}   // namespace

void native_qsa_indexer_append(const float* raw, const int32_t* pos_device, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                               const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_multi(raw, pos_device, 0, 1, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_multi(const float* raw, const int32_t* pos_device, int pos_stride, int n_tok,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s,
                                     int64_t max_cells, const RopeScaling& scaling, void* stream, float* tail_snap,
                                     const int32_t* mrope) {
    if (n_tok < 1 || pos_stride < 0 || (n_tok > 1 && pos_stride < 1))
        throw std::invalid_argument("native QSA indexer: n_tok >= 1 appends with a positive position stride");
    Span spans[kKeySpans + 1];
    key_spans(spans, raw, n_tok, gamma, b, max_cells);
    spans[kKeySpans] = {pos_device, (std::size_t(n_tok - 1) * pos_stride + 1) * 4};
    check_append(spans, kKeySpans + 1, epsilon, s, max_cells, scaling, stream);
    if (tail_snap != nullptr) {
        const Span snap{tail_snap, (R - 1) * D * 4};
        validate(snap);
        for (const auto& span : spans)
            if (spans_overlap(snap, span))
                throw std::invalid_argument("native QSA indexer: the tail snapshot overlaps");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* const table = mrope != nullptr ? mrope : mrope_table();
    if (rope_scaled(scaling))
        append<true><<<1, THREADS, 0, st>>>(raw, pos_device, pos_stride, n_tok, gamma, epsilon, b.tail, b.dead,
                                            b.pooled, int(max_cells), theta_scale, table, tail_snap, k);
    else
        append<false><<<1, THREADS, 0, st>>>(raw, pos_device, pos_stride, n_tok, gamma, epsilon, b.tail, b.dead,
                                             b.pooled, int(max_cells), theta_scale, table, tail_snap, k);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("native_qsa_indexer_append_multi: %s", cudaGetErrorString(error));
}
void native_qsa_indexer_append_run(const float* raw, int32_t pos0, int n_tok, const float* gamma, float epsilon,
                                   const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                   const RopeScaling& scaling, void* stream, const int32_t* mrope) {
    if (n_tok < 1 || pos0 < 0 || int64_t(pos0) + n_tok > max_cells)
        throw std::invalid_argument("native QSA indexer: a run of n_tok >= 1 cells within the capacity");
    Span spans[kKeySpans];
    key_spans(spans, raw, n_tok, gamma, b, max_cells);
    check_append(spans, kKeySpans, epsilon, s, max_cells, scaling, stream);
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned blocks = (unsigned) run_blocks(pos0, n_tok);
    const int32_t* const table = mrope != nullptr ? mrope : mrope_table();
    if (blocks > 0 && rope_scaled(scaling))
        append_run_blocks<true>
            <<<blocks, THREADS, 0, st>>>(raw, pos0, gamma, epsilon, b.tail, b.dead, b.pooled, theta_scale, table, k);
    else if (blocks > 0)
        append_run_blocks<false>
            <<<blocks, THREADS, 0, st>>>(raw, pos0, gamma, epsilon, b.tail, b.dead, b.pooled, theta_scale, table, k);
    append_run_tail<<<1, D, 0, st>>>(raw, pos0, n_tok, b.tail);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) cuda_failed("native_qsa_indexer_append_run: %s", cudaGetErrorString(error));
}
}   // namespace lamina::kernels
