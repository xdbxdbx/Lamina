// include/lamina/kernels/qsa.hpp - the QSA (full-attention) layer's geometry, its per-token step record, the
// indexer's buffers, the FP16 K/V append and the K/V page table.
//
// The projections are NOT here: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `indexer.q_proj` and `indexer.k_proj` are
// the native GGUF products (core::NativeDense), as the GDN layer's are.  The kernels BETWEEN them, after
// `build_layer_attn` / `build_attn_qsa` in the source, each checked against a float64 host reference by qsa_parity:
//
//     kv_append_steps                    the new tokens' K and V into the paged cache (8-bit: kv_q8.hpp, 4-bit:
//                                        kv_q4.hpp)
//     native_qsa_indexer_append_multi    the raw indexer tail, and the pooling that fires on block completion
//                                        (native_qsa_indexer.hpp)
//     qsa_block_scores, qsa_block_topk   the indexer's block scores and the selection (qsa_select.hpp)
//     qsa_decode_attn_batch              softmax GQA over the selected cells, and the output gate
//                                        (qsa_decode_attn.hpp)
//
// ---- LAYOUTS.  Every one of these is a runtime buffer and not a weight, so the layout is a free choice - but
// it must be WRITTEN DOWN, because the alternatives index the same numbers and a mix-up is silent.
//
// K/V CACHE: FP16 here, paged, `[page][kv_head][page_size][head_dim]` with head_dim fastest.  fp16 against f32: 12
// layers (Flash-Next's) x 2 heads x 256 dims x 2 (K and V) x 2 B x 32768 = 768 MiB, against 1.5 GiB.  The page
// granule is coarse (the shape's `page_size`): this engine serves a handful of sequences and not hundreds, so fine
// granularity buys nothing and costs per-token indirection.  The physical row for logical cell `t` and head `h` is
//
//     page = table[t / page_size];  (page * n_head_kv + h) * page_size + (t % page_size)
//
// i.e. ONE HEAD's worth of consecutive cells is contiguous within a page.  That is the property attention
// wants; the alternative (cell-major inside the page) makes a cell's two heads contiguous instead, which is
// the property the append wants and nowhere near as valuable.  The readers resolve each cell's row through the page
// table, and qsa_parity writes the pool at page_size 1, 4 and 512 with a reversed table and reads it back through this
// mapping.
//
// INDEXER KEYS: FP32, not fp16 and not INT8.  The selected ids carry no tolerance (the parity tests compare them
// EXACTLY), because a different selected cell is a different attention input.  The key is a pooled MEAN of four raw
// keys followed by a norm and a rotation, so an fp16 store perturbs every score by ~2^-11 relative, and the selection
// boundary is exactly where that matters.  The cost of fp32 is 512 B per block per layer = 128 B/token/layer = 1.5
// KiB/token over Flash-Next's 12 QSA layers, i.e. 48 MiB at 32K: cheap next to a correctness contract.  A narrower key
// would have to be justified by a measured selection-flip rate against this baseline.  The RAW tail is fp32 too, only
// `idx_block - 1` rows, holding the keys through fp16 as the reference's cache does.
#pragma once

#include "lamina/core/geometry.hpp"

#include <cstdint>

namespace lamina::kernels {

/// Geometry of one QSA layer (the numbers below Flash-Next's: qsa_real_shapes).
struct QsaShapes {
    int64_t n_head = 0;       ///< query heads (24).  n_head must be a multiple of n_head_kv
    int64_t n_head_kv = 0;    ///< key/value heads (2).  The q -> kv map is `q / (n_head/n_head_kv)`, NOT `q % kv`
    int64_t head_dim = 0;     ///< 256, and must be a multiple of 4
    int64_t n_rot = 0;        ///< 64 rotated dims of head_dim (and of idx_dim), NEOX pairs
    int64_t idx_n_head = 0;   ///< indexer query heads (4)
    int64_t idx_dim = 0;      ///< indexer key width (128)
    int64_t idx_block = 0;    ///< r = 4: the indexer pools one key per 4 cells
    int64_t idx_top_k = 0;    ///< 2048 cells of selection budget
    int64_t page_size = 0;    ///< KV page granule in CELLS; 1 is a legal unpaged configuration
};

/// The KV page granule in cells, the kernels' own choice: one indexer block's.  The readers resolve a row per cell
/// anyway, so the page size costs them nothing (measured: identical output and speed).
inline constexpr int64_t kQsaPageSize = 4;

/// A model's QSA geometry, every field from its geometry but the KV page size (kQsaPageSize).
inline QsaShapes qsa_shapes(const core::ModelGeometry& g) {
    QsaShapes s;
    s.page_size = kQsaPageSize;
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_block = g.idx_block;
    s.idx_top_k = g.idx_top_k;
    return s;
}

/// Flash-Next's geometry (kCompiledGeometry's), so no caller transcribes it by hand.
inline QsaShapes qsa_real_shapes() { return qsa_shapes(core::kCompiledGeometry); }

/// The selection width: `min(n_kv, idx_top_k + idx_block - 1)`.
///
/// The `r - 1 = 3` is not slack, it is the incomplete tail: the budget is whole blocks PLUS whatever cells do not fill
/// one.  So skipping the selection only up to 2,048 cells would be conservative by two - the source's own bound is
/// 2,051.  Below the bound the selection is the IDENTITY, which qsa_block_topk reproduces exactly rather than
/// approximately.
inline int64_t qsa_selection_width(int64_t n_kv, const QsaShapes& s) {
    const int64_t w = s.idx_top_k + s.idx_block - 1;
    return n_kv < w ? n_kv : w;
}

/// The largest selection width, at any context: the capacity of a selection's ids.
inline int64_t qsa_max_selection_width(const QsaShapes& s) { return s.idx_top_k + s.idx_block - 1; }

/// THE PER-TOKEN VALUES EVERY QSA KERNEL NEEDS, IN DEVICE MEMORY.
///
/// This exists so the QSA layer can be a CUDA graph.  A graph bakes kernel ARGUMENTS in at capture time, so any
/// per-token argument is frozen at its first-token value on replay - silently, because the graph still runs and
/// still produces finite output.  So the kernels read these from here, and every argument list is constant across
/// tokens (the launches are sized from constant capacities).
///
/// WHAT IT PREVENTS, concretely: with `pos` frozen, `kv_append_steps` writes every token to cell 0, the block scores
/// and the selection see one cell, and attention runs over a single cell for the whole sequence.  Finite, plausible,
/// and indistinguishable from "the model does not use its context".
///
/// The four entries are NOT independent - `n_kv = pos+1` and `width = qsa_selection_width(n_kv, s)` - which is
/// exactly why they live in one buffer with one writer: `qsa_step_fill` computes all four from `pos`, so a caller
/// cannot update one and forget another.
///
/// It is written by the caller's copy: in the graphs copy_from_mapped_multi, a kernel that re-reads mapped memory at
/// replay - so the same buffer works in a captured graph and in a direct launch; on the prompt path one copy a chunk.
enum QsaStep : int {
    kStepPos = 0,     ///< the new cell's sequence position
    kStepNKv = 1,     ///< pos + 1: how many cells are in the cache
    kStepNBid = 2,    ///< n_kv / idx_block: how many blocks have COMPLETED
    kStepWidth = 3,   ///< qsa_selection_width(n_kv, s): how many cells the selection returns
    kStepCount = 4,
};

/// Fills a HOST array of `kStepCount` int32 from `pos`, so a caller can upload it in one copy.  Keeping the
/// arithmetic here rather than at the call site is the point of the buffer: `n_kv` and `width` are derived,
/// and a caller computing them by hand is a caller who can compute them differently.
void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s);

/// WHERE THE INDEXER'S PER-SEQUENCE STATE LIVES (native_qsa_indexer.hpp).  One set per QSA layer per sequence, every
/// pointer a DEVICE pointer.
///
///   tail      (idx_block - 1, idx_dim) f32  the RAW tail: cells of the block being filled, slot = pos % idx_block
///   dead      (idx_dim,) f32                the open block's key, = rms_norm(raw key of cell 0), CONSTANT
///   pooled    (max_cells/idx_block + 1, idx_dim) f32  block b at row b once it completes
///
/// Every query scores the open block (n_bid) with `dead`, whatever its cells: the reference's spare slot, which moves
/// to row n_bid on every block completion and holds cell 0's key.  That key is constant, because it is derived from
/// cell 0's raw key and the rotation at position 0 is the identity - which is what makes a tail of three keys
/// sufficient.  A design that pooled only from the tail could not produce this key at all after the first block.
struct QsaIndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;
};

/// n_tok tokens' K and V into the paged FP16 cache in one launch, token t's at the logical cell its step record names
/// (step + t * step_stride, its [kStepPos]: the form a graph may contain).
///
///   k_pool, v_pool  `[page][kv_head][page_size][head_dim]` fp16, page_size*n_pages cells each
///   page_table      (n_pages,) i32: logical page -> physical page.  NOT assumed to be the identity
///   kcur, vcur      token t's (n_head_kv, head_dim) f32 at + t * n_head_kv * head_dim.  `kcur` must ALREADY be
///                   normed and rotated - V is never rotated
///
/// The fp32 -> fp16 conversion is `f16_from_f32` (see f16_bits.hpp) and not `__float2half`.
void kv_append_steps(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                     int step_stride, const float* kcur, const float* vcur, int n_tok, const QsaShapes& s,
                     void* stream);
/// The prompt path's form: T cells from position pos0, token t's K and V rows at K/V + t * ld.
void kv_append_rows(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos0, int64_t T,
                    const float* K, const float* V, int64_t ld, const QsaShapes& s, void* stream);
/// The page table of `pages` logical pages, written on `stream` (null: the legacy stream, waited for): page p at
/// physical page p - first, the pages before `first` at the first (0: the identity).
void kv_page_table(int32_t* page_table, int64_t pages, int64_t first, void* stream);

}   // namespace lamina::kernels
