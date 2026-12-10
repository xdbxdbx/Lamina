// include/lamina/kernels/gdn_norm.cuh - a gated delta-net head's output norm, for the kernels that end a step or
// normalize its outputs apart (the decode step, the verify windows' and the prompts' norms, the qwen35 path's).
#pragma once

#include "lamina/kernels/activation.cuh"

namespace lamina::kernels {

/// A head's output o gated and RMS-normed: o * rsqrt(ss / 128 + eps) * gamma * gate(z), gate SiLU(z) (Qwen3.6,
/// Qwen3.8-27B) or sigmoid(z) (Flash-Next); ss is the sum of the head's 128 squared outputs (each warp's butterfly,
/// then its four warps in order: block128_sum where a block is the head's 128 columns).
template <bool SILU>
__device__ __forceinline__ float gdn_gated_norm(float o, float ss, float eps, float gamma, float z) {
    const float scale = rsqrtf(ss / 128.0f + eps);
    if constexpr (SILU) return o * scale * gamma * silu_rn(z);
    else return o * scale * gamma * sigmoid_rn(z);
}

}   // namespace lamina::kernels
