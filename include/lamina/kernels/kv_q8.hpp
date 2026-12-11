// include/lamina/kernels/kv_q8.hpp - 8-bit KV storage for the QSA layers.
//
// The FP16 KV pools cost 2 x 12,288 bytes per token over Flash-Next's 12 QSA layers, 6 GiB at 262K. This stores K
// and V as int8 codes with one FP16 scale per 64 values (per cell, per KV head):
//     scale = fp16(max|x| / 127),  code = clamp(rint(x / scale), -127, 127),  x' = code * scale
// Per layer and token: 2 KV heads x 256 values x (K, V) = 1,024 values -> 1,024 B of codes + 32 B of scales,
// instead of 2,048 B in FP16. Over Flash-Next's 12 QSA layers: 12,672 B/token instead of 24,576 (3.1 GiB at 262K).
//
// The attention reads the codes and scales directly (qsa_decode_attn.hpp), at head_dim 256 alone, the appends' one
// size. Layout mirrors the FP16 pools: codes `[page][kv_head][page_size][head_dim]`, scales
// `[page][kv_head][page_size][head_dim/64]`.
#pragma once

#include "lamina/kernels/qsa.hpp"

#include <cstdint>

namespace lamina::kernels {

inline constexpr int KV_Q8_GROUP = 64;

/// n_tok tokens' cells in one launch, token t's at the cell its step record names (step + t * step_stride, its
/// [kStepPos]: graph-capturable, position and page from device memory), its K and V at kcur/vcur + t * n_head_kv *
/// head_dim.  K is stored when k_q is given, V when v_q is (k8v4: K alone).
void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int n_tok,
                        const QsaShapes& s, void* stream);

/// The prompt path's form: T cells from position pos0, token t's K and V rows at K/V + t * ld.
void kv_append_q8_rows(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       int64_t pos0, int64_t T, const float* K, const float* V, int64_t ld, const QsaShapes& s,
                       void* stream);

}   // namespace lamina::kernels
