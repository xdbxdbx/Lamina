// include/lamina/kernels/activation.cuh - SiLU and the sigmoid (SwiGLU is silu(gate) * up) in the three arithmetics
// the kernels keep, each named for its rounding, so a kernel shows which one it matches:
//   _fast  ggml-cuda's (llama.cpp compiles its CUDA backend with --use_fast_math): __expf's ex2.approx, then an
//          approximate division or reciprocal; in a file without that flag the same instructions without the flush
//          of subnormals (.ftz) the flag adds
//   _rn    the same exponential, the division correctly rounded (what `/` is in a file without the flag)
//   _expf  CUDA's expf (within 2 ulp) and the division correctly rounded, the qwen35 path's: for files without the
//          flag (under it, expf is __expf)
#pragma once

#include <cuda_runtime.h>

namespace lamina::kernels {

__device__ __forceinline__ float silu_fast(const float x) { return __fdividef(x, 1.0f + __expf(-x)); }

/// rcp.approx.ftz: `1.0f / y` under --use_fast_math, and the instruction __fdividef(1, y) compiles to without the
/// flag; __fdividef(1, y) under the flag adds a flushing move
__device__ __forceinline__ float sigmoid_fast(const float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
    return r;
}

__device__ __forceinline__ float silu_rn(const float x) { return __fdiv_rn(x, 1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_rn(const float x) { return __frcp_rn(1.0f + __expf(-x)); }

/// An attention output gated, x * sigmoid(g), as ggml-cuda computes it (its sigmoid, then the product) and flushed as
/// under --use_fast_math in a file of either mode, its instructions written out: every path's decode and prompt
/// kernels gate with it, so a token's output is gated alike in both
__device__ __forceinline__ float gated(const float x, const float g) {
    float r;
    asm("{\n\t.reg .f32 e;\n\tmul.ftz.f32 e, %2, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"
        "add.ftz.f32 e, e, 0f3F800000;\n\trcp.approx.ftz.f32 e, e;\n\tmul.ftz.f32 %0, %1, e;\n\t}"
        : "=f"(r)
        : "f"(x), "f"(g));
    return r;
}

__device__ __forceinline__ float silu_expf(const float x) { return __fdiv_rn(x, 1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_expf(const float x) { return __frcp_rn(1.0f + expf(-x)); }

}   // namespace lamina::kernels
