// include/lamina/core/expert_store.hpp - where a MoE layer's routed experts lie on the paths that split their layers
// over GPUs (Gemma 4, NemoChonk): on the layer's card, or some of them in pinned RAM (core/ram_experts.hpp).
#pragma once

#include "lamina/artifact/ggml_type.hpp"

#include <cstddef>
#include <cstdint>

namespace lamina::core {

/// The VRAM a card with experts in RAM stages them in: a prompt chunk's in two halves, one filled while the other is
/// read, and one more blob for those that change places.  Of a layer split's cards (`may`), one with few of its layers'
/// experts in RAM (`in_ram`, a layer's most of `n`) streams a layer's whole, so that the host waits for no layer and
/// the cards run a prompt's chunks at once; else the experts the chunk uses go through halves of a few.  (With more in
/// RAM the halves displace so many experts that an agent's turns lose more than its long prompts gain.)
inline constexpr int kStageHalf = 8, kStreamedPart = 4;
inline constexpr bool streams_ram(int64_t in_ram, int64_t n, bool may) { return may && kStreamedPart * in_ram <= n; }
inline constexpr int64_t stage_half(int64_t in_ram, int64_t n, bool may) {
    return streams_ram(in_ram, n, may) && in_ram > kStageHalf ? in_ram : kStageHalf;
}
/// Its bytes for blobs of up to `stride` bytes (0: the card has none in RAM), each half of `half` with its zeroed tail
inline constexpr uint64_t stage_bytes(uint64_t stride, int64_t half = kStageHalf) {
    return stride > 0 ? (uint64_t) (2 * half + 1) * stride + 2 * lamina::kWeightPad : 0;
}

/// A layer's `n` routed experts as native blobs `stride` bytes apart, a blob a cell: `on_card` cells on the layer's
/// card, the other n - on_card in pinned RAM, each expert in one of them (expert e in cell e, the card's cells first,
/// as loaded; RamExperts moves them)
struct ExpertStore {
    size_t stride = 0;
    int n = 0, on_card = 0;
    uint8_t* card = nullptr;
    uint8_t* ram = nullptr;     ///< the RAM's cells as the cards address them ...
    uint8_t* ram_h = nullptr;   ///< ... and as the host does
    bool split() const { return on_card < n; }
};

}   // namespace lamina::core
