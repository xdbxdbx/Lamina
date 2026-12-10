// include/lamina/kernels/fused_gr.hpp - the hyper-connection read in two kernels, with the previous half's write
// folded in, for up to 8 tokens that share the weights.
//
//   down : R' = R + bo_prev * 2 sigmoid(inj_prev / hc)          (only when `apply`, computed on the fly)
//          rs[c] = rsqrt(mean(R'[c]^2) + eps)
//          lo[k] = silu((w_down[k] . xn) / hc),  xn = R' * w_norm * rs    k < hc_lr
//          inject[c] = w_inject[c] . xn                               when w_inject is given
//   up   : R <- R' in place (when `apply`)
//          mixed[d] = mean_c  xn[c,d] * sigmoid(w_up[c*n_embd + d] . lo)
//          gate_ema[c,d] += (mean over the tokens of sigmoid(w_up[c*n_embd + d] . lo) - gate_ema[c,d]) / 4
//                                                                     when `gate_ema` is given
//          est[d] = mean_c R'[c,d] * rs[c] * est_norm[c,d] * est_gates[c,d]   when `est_norm` is given: the mixed of
//                   another read of R' (its norm weights) with the gates `est_gates`
//
// The down projection is split by input slices: Flash-Next's 80 blocks each take a quarter of the 324 rows over a
// twentieth of the input (Qwen4-35B-A3B's 64 a quarter of 260 over a sixteenth), so each block reads a slice of every
// token's R' instead of all of it, and the stream's rs multiplies the slice sums (a slice lies in one stream).  The
// last block of each quarter adds the partials in a fixed order.  FP32 activations and BF16 weights, or the down and up
// projections in 8 bits (`q_down`, `q_up`: int8 codes with an f16 scale a 32 values, as GGUF's Q8_0; the injection's
// rows stay BF16); every token's outputs are the same whatever its place in the window and the window's size.
// Geometry: a compiled shape's (core/geometry.hpp), n_embd 2560, hc 4, hc_lr 320 (Flash-Next) or 2048, 4, 256
// (Qwen4-35B-A3B).  `inj_prev` and `inject_out` must be different buffers (every block reads the former while one
// block writes the latter).
#pragma once

#include "lamina/core/geometry.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

// Its padding is explicit fields, zero from the defaults: a captured graph's argument holds no byte the host's stack
// left there (the static_assert below holds it to that).
struct FusedGrArgs {
    const float* R = nullptr;   ///< (hc, n_embd); `up` updates it in place when apply
    float* R_out = nullptr;     ///< == R for the in-place update
    bool apply = false;         ///< fold the previous half's gr_write
    uint8_t apply_pad[7] = {};
    const float* bo_prev = nullptr;       ///< that half's block output, n_embd
    const float* inj_prev = nullptr;      ///< that half's injection, hc
    const float* w_norm = nullptr;        ///< (hc * n_embd) f32
    const uint16_t* w_down = nullptr;     ///< bf16 [hc_lr][hc*n_embd]
    const uint16_t* w_up = nullptr;       ///< bf16 [hc*n_embd][hc_lr]
    const uint16_t* w_inject = nullptr;   ///< bf16 [hc][hc*n_embd], or null (the final mixer)
    const int8_t* q_down = nullptr;       ///< w_down in 8 bits [hc_lr][hc*n_embd], or null (w_down)
    const uint16_t* s_down = nullptr;     ///< its f16 scales [hc_lr][hc*n_embd/32]
    const int8_t* q_up = nullptr;         ///< w_up in 8 bits [hc*n_embd][hc_lr], or null (w_up)
    const uint16_t* s_up = nullptr;       ///< its f16 scales [hc*n_embd][hc_lr/32]
    float eps = lamina::core::kRmsEps;
    uint32_t eps_pad = 0;
    float* lo = nullptr;                ///< workspace, hc_lr floats
    float* rs = nullptr;                ///< workspace, hc floats
    float* inject_out = nullptr;        ///< hc floats (when w_inject)
    float* mixed = nullptr;             ///< n_embd
    float* gate_ema = nullptr;          ///< (hc, n_embd): the gates' running average over the reads, or null
    const float* est_norm = nullptr;    ///< another read's w_norm, or null
    const float* est_gates = nullptr;   ///< (hc, n_embd): the gates for its estimate
    float* est = nullptr;               ///< n_embd: the estimate
};
static_assert(sizeof(FusedGrArgs) == 20 * sizeof(void*) + sizeof(bool) + 7 + sizeof(float) + sizeof(uint32_t),
              "FusedGrArgs: a field the compiler pads after (make its padding a field)");

/// Whether a compiled shape has these widths
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);

/// The read of `n_tok` tokens (1-8) of compiled shape `shape` (core::kCompiledShapes): `a[t]` is token t's arguments
/// (its own R, pending write, lo, rs, inject, mixed, est; the weight pointers, gate_ema, est_norm, est_gates and eps
/// must be the same for every t).  `scratch` is `fused_gr_scratch_bytes()` (every shape's), zeroed once when allocated
/// (the kernels reset its counters after use and write its sums before they read them); reads that share it must run
/// in stream order.
constexpr int kFusedGrMaxT = kMmvqMaxCols;
size_t fused_gr_scratch_bytes();
void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                         int shape = lamina::core::kShapeFlashNext);
/// fused_gr_read_multi of n_tok tokens laid out one after another: `first` holds token 0's pointers and every token's
/// weights and settings, token t's being first's t tokens on at the shape's widths (R and R_out a stack of hc x n_embd
/// floats a token, bo_prev, mixed and est n_embd, inj_prev, rs and inject_out hc, lo hc_lr; a null one stays null).
void fused_gr_read_tokens(const FusedGrArgs& first, int n_tok, float* scratch, void* stream,
                          int shape = lamina::core::kShapeFlashNext);

}   // namespace lamina::kernels
