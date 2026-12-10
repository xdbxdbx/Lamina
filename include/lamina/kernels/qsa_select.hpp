// include/lamina/kernels/qsa_select.hpp - the QSA indexer's block scores and top-k selection, for many queries at once
// and at long context.  A block's score counts for each of its cells, so the selection runs over a quarter of the
// elements a per-cell one would.
//
//   qsa_block_scores : FP32; relu per indexer head, summed; block n_bid (the incomplete tail) scores the `dead` key and
//                      gets +1e9 when it has cells (the reference's causal decode input) - `dead` and not
//                      pooled[n_bid], which in a chunk may already hold a block completed later.  Each score sums in
//                      the order one warp per (query, block) did.  Decode windows of 2-8 queries: a warp per key
//                      block, the queries' leaves in registers, the warp's sums by recursive halving (one query and
//                      9-11: an 8-lane group per key block, the queries through shared memory).  Batches: a per-thread
//                      GEMM form, a lane's 2 queries x 4 key blocks over all heads, the tree on a stack of partial
//                      sums, the queries read by the whole warp at once; one persistent block an SM with an equal share
//                      of the (key tile, query chunk) units.
//   qsa_block_topk   : a 4-pass radix select over the query's n_bid + 1 blocks, each weighted by its cell count, then
//                      the cells emitted in ascending order with ties to the lowest index (qsa_parity holds it to a
//                      sort by score and index).  Up to 8 queries (decode windows) in one launch over many 256-thread
//                      blocks, a query's blocks in chunks that meet at barriers in device memory (calls on a GPU must
//                      not overlap); more queries: one 1024-thread block per query.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "lamina/kernels/qsa.hpp"

#include <cstdint>

namespace lamina::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
/// The grid covers the first `grid_blocks` blocks and goes round for the rest: a captured graph passes a fixed size
/// (qsa_score_grid_blocks), the prompt path the batch's largest n_bid + 1.
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t grid_blocks);

/// The block-score grid of the decode paths, whatever the context: one wave of the windows' kernel on the current
/// device, its SMs times the thread blocks an SM holds, 64 key blocks each (the RTX 3090's 82 SMs x 2: 10,496 key
/// blocks); longer contexts go round.  Once a device (not a stream operation: capturable).
int64_t qsa_score_grid_blocks();

/// The most cells qsa_block_topk selects over on the current device, --max-context's limit: its tables take 256 bytes
/// of shared memory per 4,096 cells (1,466,368 in compute capability 8.6's, 8.9's and 12.x's 99 KiB, 3,563,520 in
/// 9.0's 227 KiB).
int64_t qsa_select_max_cells(const QsaShapes& s);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream);

}   // namespace lamina::kernels
