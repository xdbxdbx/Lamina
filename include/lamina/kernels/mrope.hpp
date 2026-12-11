// lamina/kernels/mrope.hpp - multimodal rotary positions (the vision path).
//
// qwen4exp and qwen35 rotate with interleaved M-RoPE (llama.cpp LLAMA_ROPE_TYPE_IMROPE, rope.dimension_sections
// kImropeSections): each of the 32 rotated pairs takes its position from one of three streams, time t, height h and
// width w (mrope_sector).  Text
// has t = h = w, which is why every rope kernel here takes one position per row.  An image does not: its tokens
// share t and differ in h and w (mtmd: t = p, h = p + y, w = p + x), and the text after it continues at
// p + max(nx, ny), not at its cell index.
//
// The table: nullptr (the default): the position a caller passes is the rotary position.  Set, it is a DEVICE int32
// [cells][3] (t, h, w) and the position a caller passes is read as a CELL index; pair i rotates by mrope_pos(tab, cell,
// i).  Every caller in the engine passes cell indices, so the table covers the prompt path, the verify window and the
// MTP drafter at once. The pointer must be set before any CUDA graph is captured (kernels take it as an argument); the
// contents may change between requests.
#pragma once

#include <cstdint>

#include "lamina/kernels/rope_scaling.hpp"

namespace lamina::kernels {

/// The M-RoPE sections (rotated pairs of t, h, w and a fourth stream) of qwen4exp's and qwen35's files, the only ones
/// their rotary kernels take (mrope_pos): read_geometry refuses others
inline constexpr int64_t kImropeSections[4] = {11, 11, 10, 0};

/// Interleaved M-RoPE: the stream rotated pair `pair` takes its position from (0 t, 1 h, 2 w) under sections
/// (s0, s1, s2): h at pair % 3 == 1 below 3 s1, w at pair % 3 == 2 below 3 s2, t the rest, as transformers' and vLLM's
/// interleaved mrope_section (ggml's IMROPE alike over pairs below 3 s0 and s0 + s1 + s2).
LAMINA_HD constexpr int mrope_sector(int pair, int s1, int s2) {
    return pair % 3 == 1 && pair < 3 * s1 ? 1 : pair % 3 == 2 && pair < 3 * s2 ? 2 : 0;
}

/// kImropeSections' sector is pair % 3 over all their pairs, mrope_pos's index
constexpr bool imrope_sector_is_pair_mod3() {
    const int pairs = (int) (kImropeSections[0] + kImropeSections[1] + kImropeSections[2] + kImropeSections[3]);
    for (int pair = 0; pair < pairs; ++pair)
        if (mrope_sector(pair, (int) kImropeSections[1], (int) kImropeSections[2]) != pair % 3) return false;
    return true;
}
static_assert(imrope_sector_is_pair_mod3(), "mrope_pos reads stream pair % 3");

/// The table of the CURRENT device (a layer split sets one per device; null = the identity).
void mrope_table_set(const int32_t* device_table);
const int32_t* mrope_table();

/// Whether a launch takes rope_cs's scaled form (linear or YaRN scaling); each form is its own kernel instance, so the
/// unscaled kernels carry no scaling code.
inline bool rope_scaled(const RopeScaling& scaling) { return scaling.type != RopeScalingType::None; }

#if defined(__CUDACC__)
/// The rotary position of `pair` at cell `pos`: its kImropeSections stream's (pair % 3, the static_assert above),
/// the cell itself with no table.
__device__ __forceinline__ int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? __ldg(tab + (size_t) pos * 3 + pair % 3) : pos;
}
/// The rotation's cos and sin for `pair` at rotary position `p`, the angle in FP32 as llama.cpp's: unscaled,
/// p * theta_scale^pair through cosf / sinf; SCALED, rope_scaled_angle with `k`.  The fast-math files (decode) take
/// the approximate cosf / sinf, the prompt path the precise ones.
template <bool SCALED>
__device__ __forceinline__ void rope_cs(const RopeKernelArgs& k, float theta_scale, int p, int pair, float& c,
                                        float& s) {
    const float theta = p * powf(theta_scale, float(pair));
    if constexpr (!SCALED) {
        c = cosf(theta);
        s = sinf(theta);
    } else {
        rope_scaled_angle(theta, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, pair, c, s);
    }
}
#endif

}   // namespace lamina::kernels
