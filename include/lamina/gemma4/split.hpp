// include/lamina/gemma4/split.hpp - Gemma 4's layer split over GPUs (lamina/core/layer_split.hpp) and the facts both
// plans size it by (the engine's, src/gemma4/gemma4_load.cpp, and lamina check's, src/server/model_config.cpp).
// Header-only and GPU-free.
#pragma once

#include "lamina/core/layer_split.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/kernel_sizes.hpp"
#include "lamina/kernels/q8_rows.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::gemma4 {

inline constexpr int64_t kPlanCells = 32768;   ///< the context a split's plan keeps room for without --max-context

/// E2B and E4B stay on one GPU: their per-layer inputs and the cells their last layers share cross every layer
inline bool one_card(const Geometry& g) { return g.n_ple > 0 || g.n_kv_layers < g.n_layers; }

/// Why their start refuses --layer-split
inline constexpr const char* kOneCardSplit = "--layer-split: Gemma 4 E2B's and E4B's layers stay on one GPU";

/// A window layer's cells: its window and a decode or verify forward's rows past it
inline int64_t ring_cells(const Geometry& g) { return g.n_swa + sizes::kMaxT; }

/// Whether layer l keeps its cells in q8_0 rows with `q8` (--kv q8_0): a full layer whose heads are the 512-wide ones
/// the attention kernels read q8_0 rows for (every Gemma 4 size's); the window layers' rings stay FP16
inline bool q8_cells(const Geometry& g, int64_t l, bool q8) {
    return q8 && g.full(l) && g.head_dim(l) == sizes::kHeadWide;
}

/// A cell's K (or V) of layer l: its KV heads' values in FP16, or in q8_0 rows (q8_cells)
inline uint64_t kv_cell_bytes(const Geometry& g, int64_t l, bool q8) {
    return q8_cells(g, l, q8) ? (uint64_t) (g.kv_heads(l) * lamina::kernels::q8_rows::row_bytes(g.head_dim(l)))
                              : (uint64_t) g.kv_width(l) * sizeof(uint16_t);
}

/// Layer l's own K and V: a cell's (a full layer's) or its ring's (a window layer's); none where it reads another
/// layer's cells
inline uint64_t cell_bytes(const Geometry& g, int64_t l, bool q8) {
    return l < g.n_kv_layers ? 2 * kv_cell_bytes(g, l, q8) * (uint64_t) (g.full(l) ? 1 : ring_cells(g)) : 0;
}

/// What the last card of a split takes for the first beside its own rows: a prompt chunk's embedding (`rows` of
/// n_embd floats), its position and tokens
inline uint64_t split_embed_bytes(const Geometry& g, int rows) {
    return (uint64_t) rows * g.n_embd * sizeof(float) + ((uint64_t) rows + 1) * sizeof(int32_t);
}

/// The first layer the last card takes: from the last window and full layers on with a drafter (it reads their
/// cells), else the last alone
inline int last_card_from(const Geometry& g, bool drafter) {
    return (int) (drafter ? std::min(g.last_full(), g.last_swa()) : g.n_layers - 1);
}

using lamina::core::context_cells;
using lamina::core::counted_stages;
using lamina::core::fill_stages;
using lamina::core::grown_rows;
using lamina::core::RamSplit;
using lamina::core::split_stages;

}   // namespace lamina::gemma4
