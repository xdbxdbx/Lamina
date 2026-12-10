// include/lamina/kernels/q8_1_finite.hpp - #606: the q8_1 activation block's scale and sum, kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and its sum as fp16, the sum as ggml's quantizers store it: d times
// the sum of the 32 codes (what the integer dot products and ggml's CPU backend take). A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot
// products then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated (ggml-org/llama.cpp#23606
// is the same defect). Clamped to the largest finite half, such a block gives an approximate product instead of NaN,
// and the values are held to the int8 range they then exceed. Every block that was finite before is stored bit for
// bit as before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127. A NaN
// stays NaN (the comparisons are false for it), for the non-finite checks after it to see.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/q8_1_block.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace lamina::kernels {

__device__ __forceinline__ float q8_1_finite(const float v) { return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v; }

/// The q8_1 quantizers' division: __fdividef, as llama.cpp's quantize_q8_1 divides in its fast-math build (a
/// --use_fast_math file makes '/' that division): the same blocks from a file of either compile mode - IEEE division
/// parted from them in ~1 block of 40,000, a code at a rounding boundary.  A file without the flag that keeps the
/// flag's flush of subnormals too passes its own (the qwen35 path's div.approx.ftz).
struct DivApprox {
    __device__ __forceinline__ float operator()(const float a, const float b) const { return __fdividef(a, b); }
};

/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
template <class Div = DivApprox>
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax, const Div div = {}) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

/// The block's scale `d` and its sum, d times the codes' sum `sum_q`
__device__ __forceinline__ half2 q8_1_ds(const float d, const int sum_q) {
    return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(d * (float) sum_q)));
}
__device__ half2 q8_1_ds(float d, float sum) = delete;   // the sum is the codes', not the values'

/// q8_1_ds of a block whose 32 codes are the warp's lanes' `q`: every lane of the warp calls it
__device__ __forceinline__ half2 q8_1_warp_ds(const float d, const int q) {
    return q8_1_ds(d, __reduce_add_sync(0xffffffffu, q));
}

/// A lane's code and its block's scale and sum
struct Q81Code {
    int8_t q;
    half2 ds;
};

/// A warp's 32 values (each lane's `x`) as one q8_1 block at at() (a callable: the block's address), ggml's
/// quantize_q8_1: the block's absolute maximum, the scale amax / 127 kept finite; the lane's code into qs[slot], the
/// scale and the sum by the lane `first` is true for; the lane's code and the block's scale and sum returned.  Every
/// lane of the warp calls it.
template <class At, class Div = DivApprox>
__device__ __forceinline__ Q81Code q8_1_warp_block(const float x, At at, const int slot, const bool first,
                                                   const Div div = {}) {
    const float amax = warp_max(fabsf(x));
    const float d = q8_1_finite(div(amax, 127.0f));
    const int8_t q = q8_1_quant(x, d, amax, div);
    const half2 ds = q8_1_warp_ds(d, q);
    auto* b = at();   // (the block's address after the code, where the copies this replaces computed it)
    b->qs[slot] = q;
    if (first) b->ds = ds;
    return {q, ds};
}

/// q8_1_warp_block of block `b`, lane i's value its code i
template <class Div = DivApprox>
__device__ __forceinline__ void q8_1_warp_block(const float x, BlockQ8_1* b, const int lane, const Div div = {}) {
    q8_1_warp_block(x, [&] { return b; }, lane, lane == 0, div);
}

}   // namespace lamina::kernels
