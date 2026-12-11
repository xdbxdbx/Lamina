#pragma once

namespace lamina::kernels {

// llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d's contiguous F32
// GR post-operation of n_tok tokens, each the single-token operation. Explicit
// stream, no allocation or wait; null selects the default stream. Positive
// dimensions with n*hc <= INT_MAX, finite values/intermediates, and four-byte
// alignment are required.
// Implementation compiles separately with --use_fast_math.

// inject[hc] -> SCALE(1/hc), sigmoid, SCALE(2), identity DSV4_HC_POST.
// residual/output contain [n_embd,hc], block_out has n_embd elements, one
// after the other for the tokens (inject hc floats a token).
// output may equal residual exactly; all other overlaps are invalid.
void native_gr_post(const float* residual, const float* block_out, const float* inject, float* output, int n_embd,
                    int hc, void* stream, int n_tok = 1);

}   // namespace lamina::kernels
