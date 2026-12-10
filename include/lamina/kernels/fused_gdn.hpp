// include/lamina/kernels/fused_gdn.hpp - the gated delta-net step and its output norm in ONE kernel.
//
// The state is stored `[row][head][col]`.  llama.cpp's gated_delta_net.cu gives each warp one (head, column) and
// strides its 32 lanes over the 128 ROWS, which in this layout puts every lane's load 24.5 KB from its neighbour's:
// each 32 B sector would deliver 4 useful bytes.  Here a block owns one whole head, its 512 threads are (row group
// of 32, column), and a row's 128 columns are one contiguous 512 B load.  With the head in one block, the per-head
// RMS norm, the norm weight and the output gate run in the same kernel.
//
//   S <- g S + k (beta (v - g S^T k))^T      (g = exp(gate[head]) per value head; value head h reads q/k head h % h_k)
//   o  = (S^T q) / sqrt(128)
//   y  = rmsnorm(o) * gamma * SiLU(z)        (sigmoid(z): Flash-Next's gate, this kernel's reference form)
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// The step and its norm for T tokens in one launch, a block a V head, its state rows in registers across the tokens:
/// token t's q, k and v at q / k / v + t * stride (h_k, h_k and h_v heads of 128), its gate and beta at t * h_v + head,
/// its z and y at t * h_v * 128.  y null: the state alone (a commit's replay); write false: the state not written back
/// (a verify window's).  `silu`: the output gate SiLU(z), the qwen35 path's models'; false: sigmoid(z), Flash-Next's,
/// whose window kernels (gdn_step_norm_multi) gdn_parity holds to this form bitwise.  With state_tab,
/// `groups` groups of rows each on its own state, state_tab[slot_rows[g]], from row grow0[g] (else g), gcnt[g] of them
/// (else T).  A token's arithmetic does not depend on T: T tokens in one launch are bitwise T launches of one.
void fused_gdn_seq(float* state, const float* q, const float* k, const float* v, int64_t stride, const float* gate,
                   const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
                   bool write, bool silu, void* stream, int groups = 1, float* const* state_tab = nullptr,
                   const int32_t* slot_rows = nullptr, const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr);

}   // namespace lamina::kernels
