#pragma once

namespace lamina::kernels {

// llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d's CUDA weighted F32 RMSNorm
// (the reference; the engine's ggml pin sums a row's squares in float4s)
// for contiguous [n_cols, n_rows] data and equally shaped F32 gamma.
// Every row has independent norm statistics. Output is (scale * input) * gamma.
// Uses 256 threads below n_cols=1024, otherwise 1024, with that version's XOR tree.
// Compile the implementation with --use_fast_math; no FP64, allocation, or wait.
// All buffers are caller-owned and at least four-byte aligned, the output apart from the input and gamma.
// Require positive dimensions and finite nonnegative epsilon. Inputs/gamma and
// intermediate sums must be finite; epsilon=0 additionally requires nonzero rows.
// Enqueues on the supplied CUDA stream (null: CUDA's default stream); this
// function never syncs.
void native_gr_rms_norm_weighted(const float* input, const float* gamma, float* output, int n_cols, int n_rows,
                                 float epsilon, void* stream);
// The same with gamma holding gamma_rows rows: row r is scaled by gamma row r % gamma_rows (several tokens'
// rows against one token's gamma).
void native_gr_rms_norm_weighted_repeat(const float* input, const float* gamma, float* output, int n_cols, int n_rows,
                                        int gamma_rows, float epsilon, void* stream);

}   // namespace lamina::kernels
