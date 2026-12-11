#pragma once

#include "lamina/kernels/rope_scaling.hpp"

namespace lamina::kernels {

// CUDA F32 arithmetic of llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d,
// over rows of tokens x heads. No allocation or synchronization;
// both functions require a nonnull caller-owned stream and four-byte alignment.
// Positive dimensions with n_cols*n_rows (or head_dim*n_head) <= INT_MAX.
// Finite inputs and finite intermediate sums/products are caller preconditions.

// native_gr_rms_norm_weighted_repeat (native_gr_norm.hpp) at one gamma row, then native_rope_apply_tokens (64 rotated
// columns) on its output, in one launch and bitwise both: n_rows rows of n_cols (128 or 256) read at input + r *
// in_stride, written contiguously to output; row r's position is positions[(r / heads) * pos_stride + r % heads].
// output == input needs in_stride == n_cols.  `mrope`: the positions table (mrope.hpp) a session's cells rotate by,
// where it is not the process's (null: mrope_table()).
void native_qsa_norm_rope_tokens(const float* input, int in_stride, const float* gamma, float* output, int n_cols,
                                 int n_rows, float epsilon, int n_rot, const RopeScaling& scaling, const int* positions,
                                 int heads, int pos_stride, void* stream, const int32_t* mrope = nullptr);

// attn/output [head_dim,n_head]; q_full [2*head_dim,n_head], each row is
// [query channels, gate channels]. Output is attn*sigmoid(second-half gate).
// Exact output==attn is supported; all other spans must be disjoint.
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output, int n_head, int head_dim,
                           void* stream);

}   // namespace lamina::kernels
