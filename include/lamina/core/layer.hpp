// include/lamina/core/layer.hpp - what the verify windows, the drafter and the prompt path share per layer: the QSA
// layers' K/V state and its formats (with the elastic K/V pools), the embedding rows, and the PLE's run.
#pragma once

#include "lamina/core/layout.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/core/weights.hpp"

#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/ple.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::core {

class NativeEmbed;

// ================================ the QSA mixer ================================

/// The K/V storage of a QSA layer (`--kv`): FP16; INT8 codes with an FP16 scale per 64 values (kv_q8.hpp); 4-bit K
/// and V of rotated rows (q4_0) or INT8 K with 4-bit V (k8v4; kv_q4.hpp).
enum class KvFormat : int { F16 = 0, Int8 = 1, Q4 = 2, K8V4 = 3 };

/// THE PERSISTENT STATE OF ONE QSA LAYER FOR ONE SEQUENCE: the KV cache and the indexer's pooled keys.  None of it is
/// scratch - it survives every token.  `max_cells` is the sequence capacity the arena was sized for.
struct QsaState {
    KvFormat kv = KvFormat::F16;
    uint16_t* k_pool = nullptr;   ///< [page][kv_head][page_size][head_dim] fp16 (KvFormat::F16)
    uint16_t* v_pool = nullptr;
    /// INT8 KV. Codes [page][kv_head][page_size][head_dim], one FP16 scale per 64 (K in K8V4 too).
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    /// 4-bit KV (kv_q4.hpp): codes [page][kv_head][page_size][head_dim / 2], scales [...][head_dim / 32]; K in Q4,
    /// V in Q4 and K8V4
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    uint16_t* k_q4s = nullptr;
    uint16_t* v_q4s = nullptr;
    int32_t* page_table = nullptr;   ///< (n_pages,) logical page -> physical page
    int64_t n_pages = 0;
    int64_t max_cells = 0;
    /// The elastic K/V (qsa_set_kv_elastic): this state's pools are in a VMM range mapped only as far as the context
    /// needs - its index in layer.cpp's registry; -1: carved from the arena as before.
    int32_t kv_elastic = -1;

    float* idx_tail = nullptr;     ///< (idx_block - 1, idx_dim): the raw tail of the block being filled
    float* idx_dead = nullptr;     ///< (idx_dim,): the open block's key (cell 0's), CONSTANT for the sequence
    float* idx_pooled = nullptr;   ///< (max_cells/idx_block + 2, idx_dim); elastic: in the K/V's range
};

/// The format of the model's QSA layers (`--kv`): set before sizing and initializing the session.
void qsa_set_kv_format(KvFormat f);
KvFormat qsa_kv_format();
/// The MTP draft layer's: INT8 under the 4-bit formats (its K/V is one layer's, its drafts the speed).
KvFormat qsa_draft_kv_format();

/// Whose an elastic state is (the elastic K/V, below): the session it is made for (-1: the engine's own; an engine
/// with several sessions, its index), and the cells it maps at first (0: qsa_kv_elastic_init()).
struct KvOwner {
    int session = -1;
    int64_t init_cells = 0;
};
/// A QSA state's bytes in its arena for `max_cells` cells, and the state carved from `base`.  `kv`: the K/V format.
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, KvFormat kv = qsa_kv_format());
uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        KvFormat kv = qsa_kv_format(), KvOwner owner = {});
/// Zeroes the pools AND the indexer, so a fresh sequence matches the reference's own `zeros()`.  The KV pool
/// matters even for cells that are never attended, because the attention reads whatever the selection names.
void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream);
/// Copies the first `cells` cells of `src` into `dst` (states of one format and size): the whole pages that hold them
/// in every K/V array, the indexer's tail, spare key and pooled rows of those pages; queued on `stream`.  An elastic
/// state must have those pages mapped.  false: the states differ, or a copy could not be queued.
bool qsa_state_copy_cells(const QsaState& dst, const QsaState& src, const ModelGeometry& g, int64_t cells,
                          void* stream);
/// Copies what of `src` is not its cells into `dst` (states of one format and size): the indexer's tail and spare key;
/// queued on `stream`.  The cells and the pooled keys of an elastic state move with its chunks instead
/// (qsa_kv_elastic_swap).  false: the states differ, or a copy could not be queued.
bool qsa_state_copy_fixed(const QsaState& dst, const QsaState& src, const ModelGeometry& g, void* stream);
/// Zeroes the cells [lo, hi) of the state's K/V pools (not the indexer's pooled keys; cells an elastic state has
/// mapped), as a fresh sequence's.
void qsa_state_zero_cells(const QsaState& st, const ModelGeometry& g, int64_t lo, int64_t hi, void* stream);
/// A state for the batched prompt path on another GPU (prefill/split.hpp), carved from `base`: the K/V pools
/// for cells [first_page * page_size, max_cells) (the page table maps logical page p >= first_page to p - first_page,
/// the pages before it to the first), with `indexer` the indexer's tail, open block's key and pooled keys (for all
/// max_cells).  Never elastic; the pools and the indexer zeroed, and the page table written, on `stream`.
uint64_t qsa_state_prompt_bytes(const ModelGeometry& g, int64_t max_cells, int64_t first_page, bool indexer,
                                KvFormat kv);
uint64_t qsa_state_prompt_init(const ModelGeometry& g, int64_t max_cells, int64_t first_page, bool indexer, KvFormat kv,
                               void* base, QsaState& st, void* stream);
/// The attention kernels' view of the state's K/V pools (qsa_decode_attn.hpp).
lamina::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st);
/// The indexer kernels' view of the state's indexer buffers (qsa.hpp).
lamina::kernels::QsaIndexerBuffers qsa_indexer_buffers(const QsaState& st);
/// Appends n_tok cells in the state's format (graph-capturable): token t's step record at step + t * step_stride,
/// its K and V rows at kcur/vcur + t * n_head_kv * head_dim (4-bit sides rotated and quantized here).
void qsa_kv_append_steps(const QsaState& st, const ModelGeometry& g, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int n_tok, void* stream);
/// The state's K/V arrays, laid out [page][kv_head][page_size][...] (with an identity page table the first cells
/// are one prefix of each), and their bytes per cell and KV head.
struct KvArray {
    void* data;
    uint64_t row_bytes;
};
std::vector<KvArray> qsa_kv_arrays(const QsaState& st, const ModelGeometry& g);
/// A cell's bytes in the K/V pools of format `kv` (every array, every KV head).
uint64_t qsa_kv_cell_bytes(const ModelGeometry& g, KvFormat kv);

/// THE ELASTIC K/V (--kv-grow; vmm.hpp; after Niko1221/Strata 0.1.40).  A state's K/V pools and its indexer's pooled
/// keys get addresses for every cell of the context but physical memory only for the first `init_cells`;
/// `qsa_kv_elastic_grow` maps more as the context grows (from chunks the expert cache gives up) and
/// `qsa_kv_elastic_shrink` hands them back.  The addresses never move, so the captured graphs stay valid.  Set before
/// sizing and initializing the session and the drafter.
void qsa_set_kv_elastic(bool enabled, int64_t init_cells);
bool qsa_kv_elastic();
/// The cells a new elastic state maps at first (qsa_set_kv_elastic's `init_cells`; a state's KvOwner can say fewer).
int64_t qsa_kv_elastic_init();
/// The calls below act on one owner's states (KvOwner::session: -1 the engine's own, a lane's index), or on every state
/// (kKvEveryOwner, their default: one session's engine has no other).
inline constexpr int kKvEveryOwner = -1000;
/// Cells every elastic state of `owner` can hold now (INT64_MAX when none is elastic).
int64_t qsa_kv_elastic_cells(int owner = kKvEveryOwner);
/// Chunks still to map for every elastic state of `owner` to hold `cells` cells.
int64_t qsa_kv_elastic_need(int64_t cells, int owner = kKvEveryOwner);
/// Chunks the elastic states of `owner` hold at `cells` cells, mapped or not (0 cells: their least, a page each).
int64_t qsa_kv_elastic_chunks(int64_t cells, int owner = kKvEveryOwner);
/// Maps them, each from `take()` (0: a new chunk), the new memory zeroed.  Synchronous; nothing may be running on
/// the device.  false: out of memory.
bool qsa_kv_elastic_grow(int64_t cells, const std::function<VmmChunk()>& take, int owner = kKvEveryOwner);
/// Unmaps the chunks past `cells` cells (a page each at least), each handed to `give`.  Returns how many.
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(VmmChunk)>& give, int owner = kKvEveryOwner);
/// Physical bytes the elastic pools of `owner` hold, and what all of them would at the full context.
uint64_t qsa_kv_elastic_mapped_bytes(int owner = kKvEveryOwner);
uint64_t qsa_kv_elastic_full_bytes();
/// Each pair of elastic states trades its physical chunks (the states of one size and format, named one by one: a
/// session's QSA layer with the other session's same layer, a drafter's state with the other drafter's): each then
/// holds what the other's cells held, at the same addresses, nothing copied.  Synchronous; nothing may be running on
/// the device.  false: a state is not elastic or its pair differs (nothing traded), or a chunk could not be mapped
/// again.
bool qsa_kv_elastic_swap(const std::vector<std::pair<const QsaState*, const QsaState*>>& pairs);
/// Unmaps and frees every elastic range (the engine's end: no state may use them after; a server starts the engine
/// again in its process).
void qsa_kv_elastic_release();
/// Tests: the `n`-th chunk the elastic K/V clears from now on fails, as a failed cudaMemset would (0: none).
void qsa_kv_elastic_fail_clear(int64_t n);

// ================================ THE TWO ENDS OF A TOKEN ================================

/// The embeddings of `n` token ids in DEVICE memory (checked by the caller) into out_dev [n, n_embd], one launch of
/// the run's table (`token_embd.weight` in its GGUF form: a row per token, not a GEMV).
bool embed_rows(const NativeEmbed& embed, const int32_t* tokens_dev, int64_t n, float* out_dev, void* stream,
                std::string& err);

// ================================ THE PLE (LAYER 1'S PER-LAYER EMBEDDING) ================================
//
//
// Layer 1's per-layer embedding.  Its table (`per_layer_token_embd.weight`, 28.8 GB of IQ4_NL in the configs' files)
// stays in its GGUF and is read by row: sixteen rows a token (90 bytes each as IQ4_NL).
struct PleRun {
    /// Null when the PLE is not wired (no table, or a pack without `blk.1.ple_*`).
    lamina::kernels::PleTable* table = nullptr;
    lamina::kernels::PleWeights w;
    float* hist = nullptr;   ///< the session's NG_HIST x hc_dim NORMALIZED history, row-fastest
    lamina::kernels::PleConsts consts;
    bool ready() const {
        return table != nullptr && table->is_open() && hist != nullptr &&
               (w.key_bf16 != nullptr || w.key_native_data != nullptr) && w.value_bf16 != nullptr &&
               w.norm_key != nullptr && w.norm_query != nullptr && w.norm_conv != nullptr && w.conv1d_f16 != nullptr;
    }
};

}   // namespace lamina::core
