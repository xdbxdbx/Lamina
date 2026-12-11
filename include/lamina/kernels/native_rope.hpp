#pragma once

#include "lamina/kernels/rope_scaling.hpp"

namespace lamina::kernels {
// ggml's interleaved M-RoPE (rope_multi): F32 rows, 64 rotated channels, `scaling`'s linear or YaRN form (no
// frequency factors), each pair's position through the M-RoPE table when one is set (mrope.hpp). Each device position
// must be nonnegative. The position buffer remains live through graph replay.
// Supports head_dim 128/256 and exact x==out; partial overlap is rejected.
// Explicit stream required. No allocation or synchronization. The tests' reference: the engine takes the tokens form.
void native_rope_apply(const float* x, float* out, int rows, int head_dim, int n_rot, const RopeScaling& scaling,
                       const int* positions, void* stream);
// The same for several tokens' heads in one launch: row r is head r % heads of token r / heads, and takes
// positions[(r / heads) * pos_stride + r % heads] (a verify window's per-token position vectors).  Each row is
// bitwise what native_rope_apply gives it.
void native_rope_apply_tokens(const float* x, float* out, int rows, int head_dim, int n_rot, const RopeScaling& scaling,
                              const int* positions, int heads, int pos_stride, void* stream);
}   // namespace lamina::kernels
