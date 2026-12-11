// include/lamina/kernels/quantize_act.hpp - activation quantization, host-callable.
//
// `ggml_mul_mat` converts src1 (the ACTIVATION) to the weight's `vec_dot_type` before the dot product; the GPU kernels
// that read ggml's blocks take their activations in the same form: Q8_0 (Q2_0's) and Q8_K (the K-quants' and
// IQ4_XS's).  An FP16 activation against a quantized weight disagrees with ggml by far more than the rounding.
#pragma once

#include <cstdint>

namespace lamina::kernels {

// x (n floats) -> ggml's block_q8_0 layout (34 bytes per 32 elements, { fp16 d ; int8 qs[32] }) plus each block's
// fp32 scale, with the CPU Q2_0 kernels' rounding (cpu/expert.hpp's act_quant: multiply by the reciprocal, round half
// away from zero): the activations of the Q2_0 blob experts (s2_expert_grouped.hpp), which multiply by the fp32 scale
// rather than the block's fp16 `d`.  Writes `blocks[n/32 * 34]` and `scales[n/32]`; `scales` must not be null.
// n must be a multiple of 32.
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream);

// x (n floats) -> ggml's block_q8_K layout: 292 bytes per 256 elements
//   { float d ; int8_t qs[256] ; int16_t bsums[16] }
// n must be a multiple of 256.
//
// This is ggml-quants.c's `quantize_row_q8_K_ref` transcribed, including the two things that look like
// mistakes and are not:
//
//   * the scale is `-127/max`, NOT `-128/max`.  The source carries the `-128` version COMMENTED OUT with the
//     note that IQ2_XXS needs the change for an awkward AVX implementation.  Getting this wrong is a 0.79%
//     scaling error - the same order as the quantisation step, so it yields a working-looking activation that
//     ggml never sees.
//   * `max` is the SIGNED value at the position of the largest magnitude, so a POSITIVE max gives a NEGATIVE
//     iscale and the `+max` element maps to -127 while the `-max` element maps to +127.
//
// The rounding is `nearest_int`, which is round-half-to-EVEN via the 12582912.0f magic number - not
// `roundf`'s half-away-from-zero.  They differ only on exact ties, i.e. almost never on real data, which is
// precisely why the wrong one would survive any amount of end-to-end testing; the parity test constructs
// exact ties on purpose.
void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream);

}   // namespace lamina::kernels
