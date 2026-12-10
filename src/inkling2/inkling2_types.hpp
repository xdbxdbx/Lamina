// src/inkling2/inkling2_types.hpp - the constants and plain structs of Inkling 2's kernels that the path's host code
// reads too (inkling2_kernels.cuh includes it): a forward's rows, a head's values, the Markov head's rank, the block
// inputs, the row kernels' threads, the query heads a K/V head, a grouping tile's entries, an attention tile's
// cells, a split's carried buffers, a layer's experts, a chunk's attention segments; a visit's cells, the
// attention's arguments and the stretches a range's cells are scored in.  No CUDA in it (its functions host and
// device ones under nvcc).
#pragma once

#include "lamina/inkling2/kernel_sizes.hpp"
#include "lamina/kernels/hd.hpp"

#include <cstdint>

namespace ik {

constexpr int kMaxT = lamina::inkling2::sizes::kMaxT;         // rows a forward takes at most (native_mmvq's columns)
constexpr int kHeadDim = lamina::inkling2::sizes::kHeadDim;   // a head's values
constexpr int kMarkovRank = lamina::inkling2::sizes::kMarkovRank;   // the Markov head's rank
constexpr int kBlk = lamina::inkling2::sizes::kBlk;                 // block inputs a mix reads at most (the
                                                                    // embedding and three blocks' outputs)
constexpr int kTB = lamina::inkling2::sizes::kTB;                   // threads of the row kernels
constexpr int kWide = lamina::inkling2::sizes::kWide;               // of those whose time is their threads' loop
                                                                    // over a row: the mix, the norm, the bias
constexpr int kQH = lamina::inkling2::sizes::kQH;                   // query heads a K/V head at most
constexpr int kGroupTile = 64;                                      // entries a tile (K::kNvfp4GemmEntries)
constexpr int kTcCells = lamina::inkling2::sizes::kTcCells;         // cells a tile

constexpr int kCarry = 12;   // buffers a split's crossing carries a forward's rows in, at most
constexpr int kExpertMax = lamina::inkling2::sizes::kExpertMax;   // experts a layer at most
constexpr int kTcSegs = 8;   // segments a chunk's attention scores a visit's cells in, at most

/// A visit's cells: K and V of each position, HK heads of D values, halves or q8_0 blocks.  A window visit keeps a ring
/// of `cap` cells (position p in slot p % cap, cap the window and a forward's rows); a full visit a range from position
/// `first`.
struct Cells {
    uint8_t* k;   // [cap][HK][D] halves, or [cap][HK][D / 32] q8_0 blocks
    uint8_t* v;
    int64_t first;   // a range's first position (0 for a ring)
    int64_t cap;     // cells
    int ring;        // 1: slot = pos % cap
    int q8;          // 1: q8_0 blocks (34 bytes a 32 values), else halves
};

/// A decode forward's rows against a visit's cells, in stretches: attn_rows_kernel (with the chunks' kernel, below)
/// keeps for a row and query head each stretch's largest logit m, the sum of exp(logit - m) and that-weighted sum of
/// V (D values): the softmax's partial sums, which attn_out_kernel joins over the stretches (another card's cells send
/// theirs joined: attn_join_kernel).  logit = q . k / sqrt(D) + bias[min(distance, ext)]; a cell after the row, or
/// outside a window layer's `win` positions, is left out.
struct AttnIn {
    Cells c;
    const float* q;        // [T][H][D]
    const float* bias;     // [T][H][ext + 1]
    const int32_t* pos;    // [T]
    const int32_t* live;   // the cells in use: a range's count (its positions first
                           // .. first + *live - 1), a ring's last position + 1
    const int32_t* dyn;    // a ring: null, its every slot, `chunk` cells a stretch; else the stretches from the device
                           // (a launch captured in a graph serves any number of cells) {cells a stretch, stretches in
                           // use, the first slot}, going on past its end to its start.  A range: {the first cell in
                           // use, stretches in use, the first one's number}, stretch_lo's stretches
    float* part;           // [T][H][n_chunks][D + 2]: m, s, the D sums (D: 128)
    int H, HK, ext, win;   // win: a window layer's cells (0: every cell)
    int chunk, n_chunks;
};
/// A range's stretches that do not depend on how many cells it has (so a row's sums are the same whatever was scored
/// with it, and whenever): stretch i starts at this cell - 32 of 128 cells, 64 of 512, then of 2,048 (590 for 2^20).
LAMINA_HD_INLINE long long stretch_lo(int i) {
    return i < 32 ? i * 128LL : i < 96 ? 4096 + (i - 32) * 512LL : 36864 + (i - 96) * 2048LL;
}
/// The stretches that cover a range's first `cells` cells, and the one that holds cell `cell`
LAMINA_HD_INLINE int stretches(long long cells) {
    if (cells <= 4096) return (int) ((cells + 127) / 128);
    if (cells <= 36864) return 32 + (int) ((cells - 4096 + 511) / 512);
    return 96 + (int) ((cells - 36864 + 2047) / 2048);
}
LAMINA_HD_INLINE int stretch_of(long long cell) { return stretches(cell + 1) - 1; }

}   // namespace ik
