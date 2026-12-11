// include/lamina/kernels/dequant_f16.hpp - native GGUF blocks -> FP16 on the device, for the tensor-core GEMMs of
// batched prompt processing.
//
// The reference `dequantize_row_*` functions of the pinned llama.cpp (`ggml/src/ggml-quants.c`, MIT; written once in
// src/kernels/cuda/dequant8.cuh, which the grouped experts' dequantization shares): Q4_0 (2), Q5_0 (6), Q8_0 (8),
// Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20), IQ4_XS (23) and Q2_0 (42), the native dense types; the
// other i-quants through iq_dequant_f16 (iq_kernels.hpp).  A row-major (n_rows, n_cols) tensor of blocks, 2-byte
// aligned as GGUF's are, becomes a row-major FP16 matrix; `n_cols` must be a multiple of the type's block size.
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// `rows` rows of `cols` values starting at block row `row0` (so a caller can dequantize a slice of a tensor), as FP16
/// bits (Q2_0's values are exact in FP16).
void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream);

}   // namespace lamina::kernels
