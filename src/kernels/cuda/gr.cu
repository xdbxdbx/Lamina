// src/kernels/cuda/gr.cu - the gated residual / hyper-connection write, `gr_write` (include/lamina/kernels/gr.hpp).
#include "lamina/kernels/gr.hpp"
#include "lamina/kernels/native_gr_postops.hpp"

namespace lamina::kernels {

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream, int n_tok) {
    if (n_tok < 1) return;   // no token: nothing to write (native_gr_post refuses a stack of no width)
    native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream, n_tok);
}

}   // namespace lamina::kernels
