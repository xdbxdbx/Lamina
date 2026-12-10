// src/kernels/cuda/q8_0_scaled.cuh - the Q2_0 blob experts' activation block (quantize_act.hpp's quantize_q8_0_scaled),
// for quantize_act.cu's quantizer and s2_expert_grouped.cu's SwiGLU quantized in one kernel.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/warp.cuh"

#include <cstdint>

namespace lamina::kernels {

/// A warp's 32 values (lane i: value i) as ggml's 34-byte Q8_0 block { fp16 d ; int8 qs[32] } at `out`, and its scale
/// unrounded at `*scale`, which the experts multiply by instead of the block's fp16 d (2^-11 apart, relatively).  The
/// arithmetic is cpu/expert.cpp's act_quant's, so the scale is bit for bit the CPU Q2_0 kernels' and so are the codes:
/// the block's |max| (a max over the same values in any order), s = amax / 127 with its `amax > 0` guard, the codes by
/// the reciprocal, rounded half away from zero (`t + copysign(0.5, t)` truncated: lround's rule) - not ggml's Q8_0
/// quantizer's (a division, `rint`).  The division, reciprocal and product are rounded as written in a file of either
/// compile mode.  Every lane of the warp calls it.
__device__ __forceinline__ void q8_0_scaled_warp_block(const float x, uint8_t* out, float* scale, const int lane) {
    const float amax = warp_max(fabsf(x));
    const float s = amax > 0.f ? __fdiv_rn(amax, 127.f) : 0.f;
    const float inv = s > 0.f ? __frcp_rn(s) : 0.f;
    if (lane == 0) {
        *scale = s;
        const uint16_t d16bits = f16_from_f32(s);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    const float t = __fmul_rn(x, inv);
    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
    int v = (int) r;
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    out[2 + lane] = (uint8_t) (int8_t) v;
}

}   // namespace lamina::kernels
