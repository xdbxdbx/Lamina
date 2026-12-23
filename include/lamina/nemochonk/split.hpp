// include/lamina/nemochonk/split.hpp - NemoChonk's layer split over GPUs (lamina/core/layer_split.hpp) and the facts
// both plans size it by (the engine's, src/nemochonk/nemochonk_load.cpp, and lamina check's,
// src/server/model_config.cpp).  Header-only and GPU-free.
#pragma once

#include "lamina/core/layer_split.hpp"
#include "lamina/kernels/q8_rows.hpp"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <algorithm>
#include <cstdint>

namespace lamina::nemochonk {

inline constexpr int64_t kCellGrain = 256;   ///< the context's granularity
/// A prompt chunk's rows (--prefill auto), and where experts stay in RAM
inline constexpr int kPrefillRows = 1024, kPrefillRamRows = 4096;
/// ... in an expert split, whose first card takes a chunk of kHalvesFrom rows or more as two halves in turn
inline constexpr int kPrefillExpertRows = 2048, kHalvesFrom = 64;
/// The most rows a pass through the layers has where a chunk has `rows`
inline int pass_rows(int rows, bool expert_split) {
    return expert_split && rows >= 2 * kHalvesFrom ? (rows + 1) / 2 : rows;
}

/// The indexer's score rows held at once: a part of a prompt chunk's, at least so many (a launch a part: a card's queue
/// takes about a thousand, and a full one holds the host off the other cards' work)
inline constexpr int kScoreParts = 32, kScoreRowsMin = 64;

/// An attention layer's K or V of a cell (one head): FP16, or a q8_0 row with `q8` (--kv q8_0)
inline uint64_t kv_row_bytes(const Geometry& g, bool q8) {
    return q8 ? (uint64_t) lamina::kernels::q8_rows::row_bytes(g.head_dim) : (uint64_t) g.head_dim * sizeof(uint16_t);
}

/// An attention layer's cell: its K and V (one head) and the indexer's key, in FP16 (K and V in q8_0 rows with `q8`)
inline uint64_t cell_bytes(const Geometry& g, bool q8) {
    return 2 * kv_row_bytes(g, q8) + (uint64_t) g.idx_dim * sizeof(uint16_t);
}

/// A DeltaProduct layer's state: its recurrence and its convolution's rows, in FP32
inline uint64_t layer_state_bytes(const Geometry& g) {
    return ((uint64_t) g.ssm_heads * g.ssm_state * g.ssm_v() + (uint64_t) (g.ssm_conv - 1) * g.ssm_channels()) *
           sizeof(float);
}

/// Layer l's bytes beside its weights at a context of `cells`: an attention layer's cells, a DeltaProduct layer's
/// state
inline uint64_t layer_context_bytes(const Geometry& g, int64_t l, int64_t cells, bool q8) {
    return g.attn(l) ? cell_bytes(g, q8) * (uint64_t) cells : layer_state_bytes(g);
}

/// A DeltaProduct layer's verify-window inputs while drafting: a window's rows of q, the steps' k and v, the conv's
/// output, the decay's and the betas' projections (its kept rows replayed into the state from them)
struct GdpWindow {
    float *q = nullptr, *k = nullptr, *v = nullptr, *mix = nullptr, *a = nullptr, *b = nullptr;
};

inline GdpWindow gdp_window(const Geometry& g, float* base) {
    constexpr int64_t rows = sizes::kMaxT;
    GdpWindow w;
    w.q = base;
    w.k = w.q + rows * g.ssm_qk();
    w.v = w.k + rows * kHouseholder * g.ssm_qk();
    w.mix = w.v + rows * kHouseholder * g.ssm_inner;
    w.a = w.mix + rows * g.ssm_channels();
    w.b = w.a + rows * g.ssm_heads;
    return w;
}

inline uint64_t gdp_window_bytes(const Geometry& g) {
    return sizes::kMaxT * (2 * g.ssm_channels() + (1 + kHouseholder) * g.ssm_heads) * sizeof(float);
}

/// The MTP block's buffers with the last stage at prompt chunks of `rows` rows: its input [rows][2 n_embd] and x
/// [rows][n_embd]; the trunk's normed output of the rows it has yet to read and of the next's, the draft chain's seed
inline uint64_t mtp_buffer_bytes(int64_t n_embd, int rows) {
    return ((uint64_t) rows * 3 + (uint64_t) sizes::kMaxT + 2) * (uint64_t) n_embd * sizeof(float);
}

/// The plan's context (cells) below which MoE layers' experts go to RAM, where --max-context sets none
inline constexpr int64_t kRamPlanCells = 32768;

/// The indexer's score rows held at once in forwards of `rows` rows
inline int held_score_rows(int rows) { return std::min(rows, std::max(kScoreRowsMin, rows / kScoreParts)); }

/// A card's bytes a cell beside its layers' cells: its rows of the indexer's scores
inline uint64_t card_cell_bytes(int rows) { return (uint64_t) held_score_rows(rows) * sizeof(float); }

}   // namespace lamina::nemochonk
