// include/lamina/kernels/gr.hpp - the gated residual (hyper-connection) write.
//
// `gr_write`, transcribed from `llama_model_qwen4exp::graph::build_hc_combine` (qwen4exp.cpp at 3cf03257); gr_parity
// checks it against a float64 host reference.
//
// The residual is a STACK of `hc` streams, each `n_embd` wide - not one vector with a gate.  The read
// (kernels/fused_gr.hpp) collapses the stack to the one vector the mixer consumes and produces a per-stream injection;
// `gr_write` puts the mixer's output back into every stream, weighted per stream.
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// Geometry of the hyper-connection's write.  The real model: n_embd = 2560, hc = 4.
struct GrShapes {
    int64_t n_embd = 0;   ///< width of one residual stream
    int64_t hc = 0;       ///< number of streams in the stack
};

/// `build_hc_combine`.  `R_out[i] = R[i] + block_out[d] * w[c]` with `w[c] = 2*sigmoid(inject[c]/hc)`, in the pinned
/// llama.cpp's CUDA arithmetic (native_gr_post); R_out may be R.
///
/// The `2*sigmoid` is what CENTRES the gate on 1, so a zero injection is a plain residual add - the source
/// comment says so outright and `gr_write`'s test asserts it.  Note the block output is added to EVERY stream
/// identically; only the weight is per-stream.  `n_tok` tokens in one launch: token t's stack at R + t * hc * n_embd
/// (R_out alike), its block output at block_out + t * n_embd, its injection at inject + t * hc; no token writes
/// nothing.
void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream, int n_tok = 1);

}   // namespace lamina::kernels
