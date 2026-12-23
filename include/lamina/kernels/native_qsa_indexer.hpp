#pragma once

#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/rope_scaling.hpp"

namespace lamina::kernels {

// One token's raw key appended at the cell its position (on the device) names: the rotation's position too.
void native_qsa_indexer_append(const float* raw, const int32_t* pos_device, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes, int64_t max_cells,
                               const RopeScaling& scaling, void* stream);
// n_tok appends in one launch, in order: token t's raw key at raw + t * 128, its position at
// pos_device[t * pos_stride].  Bitwise n_tok calls of native_qsa_indexer_append.  With `tail_snap` (3 * 128 floats)
// the key tail as it was before them is copied there first.  `mrope`: the positions table (mrope.hpp) a session's
// cells rotate by, where it is not the process's (null: mrope_table()); append_run's too.
void native_qsa_indexer_append_multi(const float* raw, const int32_t* pos_device, int pos_stride, int n_tok,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& buffers,
                                     const QsaShapes& shapes, int64_t max_cells, const RopeScaling& scaling,
                                     void* stream, float* tail_snap = nullptr, const int32_t* mrope = nullptr);
// The appends of n_tok consecutive cells from pos0 (within max_cells): bitwise those of
// native_qsa_indexer_append_multi, the completed blocks' keys in parallel (a prompt's sub-chunk).
void native_qsa_indexer_append_run(const float* raw, int32_t pos0, int n_tok, const float* gamma, float epsilon,
                                   const QsaIndexerBuffers& buffers, const QsaShapes& shapes, int64_t max_cells,
                                   const RopeScaling& scaling, void* stream, const int32_t* mrope = nullptr);

}   // namespace lamina::kernels
