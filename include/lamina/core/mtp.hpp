// include/lamina/core/mtp.hpp - the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer (transcribed from vLLM 0.30.0's `qwen4_exp` MTP, and validated
// offline: it accepts 0.89 / 0.86 / 0.85 of greedy drafts at steps 1-3).  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Qwen4-35B-A3B's MTP block comes in its model file (llama.cpp's nextn tensors: eh_proj = [fc_embedding | fc_hidden],
// enorm, hnorm, hc_head_* the final mixer, the rest a trunk layer's tensors), read into the same forms (load_nextn).
// Its hidden norm is over all hc x n_embd values as above (SGLang's qwen4_exp_mtp, vLLM's), where llama.cpp's graph
// takes it per stream.
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (`tools/mtp_rt.py` quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM and run through the grouped kernels: Q2_0 in its blob layout (708 MB),
//     other formats as their GGUF blocks through the main model's native expert kernels;
//   * the K/V of a prompt's cells come from the batched prompt path (`prompt_kv`), in its GEMM arithmetic, as the
//     model's own layers there.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/draft_pass.hpp"
#include "lamina/core/drafter.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/session.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina {
class GgufFile;
class GgufModel;
struct TensorInfo;
}   // namespace lamina

namespace lamina::core {

class NativeHead;
struct Bump;

/// What the batched prompt path needs for the draft layer's K/V over a prompt (lamina/prefill/prefill.hpp): the two
/// input norms and projections, the attention hyper-connection read, the K and V projections and the K norm.
struct MtpPromptKv {
    const float *norm_emb = nullptr, *norm_hidden = nullptr;   ///< [n_embd], [hc * n_embd]
    const void *fc_emb = nullptr, *fc_hidden = nullptr;        ///< Q8_0 [n_embd, n_embd]
    const float* hc_norm = nullptr;                            ///< [hc * n_embd]
    const uint16_t *hc_down = nullptr, *hc_up = nullptr;       ///< BF16 [hc_lr, hc * n_embd], [hc * n_embd, hc_lr]
    const void *k_proj = nullptr, *v_proj = nullptr;           ///< Q8_0 [n_head_kv * head_dim, n_embd]
    const float* k_norm = nullptr;                             ///< [head_dim]
    QsaState* kv = nullptr;                                    ///< the layer's K/V cells
    int64_t first_cell = 0;                                    ///< cells before it zeroed, not computed (set_prompt)

    /// Each weight above, a reference to its pointer, given to `f` in one order: the list the prompt split's copies
    /// of them and the prompt path's check go by (a weight added above is added here)
    template <class Kv, class F> static constexpr void each_weight(Kv& kv, F&& f) {
        f(kv.norm_emb);
        f(kv.norm_hidden);
        f(kv.fc_emb);
        f(kv.fc_hidden);
        f(kv.hc_norm);
        f(kv.hc_down);
        f(kv.hc_up);
        f(kv.k_proj);
        f(kv.v_proj);
        f(kv.k_norm);
    }
};

/// MtpPromptKv's weights: each_weight's count
inline constexpr int kMtpPromptKvWeights = [] {
    MtpPromptKv kv;
    int n = 0;
    MtpPromptKv::each_weight(kv, [&n](auto&) { ++n; });
    return n;
}();

/// Why the drafter cannot take a model's MTP block's routed experts of gate/up type `gu` and down type `d` at the
/// widths n_embd x n_ff (MtpDrafter::load_nextn), or "": a format the GPU expert kernels read, taken as stored, else
/// one this build reads, rounded to Q8_0 as the block's projections are (a BF16 block's)
std::string mtp_experts_problem(uint32_t gu, uint32_t d, int64_t n_embd, int64_t n_ff);
/// Why the drafter cannot take the MTP block (the layers past the trunk's `n_layers`) of a file whose Hadamard fold
/// (prism.hadamard.weight_names) lists a weight of it, or "": it would read that weight as a plain one, every draft
/// wrong (the trunk's fold skips the block: PackImage)
std::string mtp_fold_problem(const lamina::GgufFile& meta, int64_t n_layers);

/// A dense tensor of the draft layer in VRAM: the name and kind ("f32", "bf16", "q8_0") the drafter reads it by, its
/// shape (rows of `cols` values) and its bytes at `off` in the layer's dense buffer (dense.txt's columns)
struct MtpTensor {
    std::string name, kind;
    int64_t rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;
};

/// Why the dense tensors a loader left (`t`: the layer's file's, a folder's dense.txt, a model's MTP block in the
/// layer's forms) are not the layer the drafter runs at the geometry `g`: the first tensor it reads that is missing,
/// or of another kind or shape; "" when none is (one it does not read is left alone)
std::string mtp_tensors_problem(const std::vector<MtpTensor>& t, const ModelGeometry& g);

class MtpDrafter final : public Drafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter() override;

    /// Loads the layer (`path`: its file, the GGUF tools/mtp_rt.py writes, artifact/draft_layer.hpp; or a folder of its
    /// earlier layout; or a qwen4exp GGUF with an MTP block of the model's geometry, load_nextn) and allocates the
    /// layer's K/V and buffers for up to `max_t` rows.  Call before the VRAM expert tier is sized: this takes ~0.9 GB.
    bool load(const std::string& path, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
              int64_t window = 32768);
    /// The prompt: cells [reused, n).  Its K/V skip the cells the request's attention window never reaches (prompt_kv's
    /// first_cell); the loaded layer's cells there are zeroed instead: a prompt cache keeps them with a conversation's,
    /// and a later request continued inside the prompt reads them (zeros pass the drafts the cells would, what another
    /// conversation left there fewer).  (The layer's K/V are the prompt cache's: the ids are not read.)
    void set_prompt(const int64_t* ids, int64_t reused, int64_t n) override;
    /// The request's sampling.  A sampled one (a temperature above 0, no penalties) keeps its drafts by their chance
    /// to pass under the number each position is drawn with (core/draft_pass.hpp, `draft`'s `min_p`); the draft
    /// stays the layer's likeliest token.  LAMINA_DRAFT_PASS=0: by their probability, as a greedy request's.
    void set_sampling(const lamina::kernels::SamplerParams& sp) override;
    /// What the last round's drafts were kept by: a sampled request's chances to pass, else their probabilities
    /// (0 past its chain).
    const float* chances() const { return chances_; }
    uint64_t vram_bytes() const override { return vram_; }
    /// The layer's own K/V cells (the prompt cache stashes them with the model's).
    QsaState& kv_state() { return st_; }
    /// The weights and cells the batched prompt path computes the prompt's K/V with (after load and set_prompt_len).
    MtpPromptKv prompt_kv();
    /// The bytes of the dense tensor at `p` (one of prompt_kv's weights), 0 if none starts there: for a copy on
    /// another GPU (prefill/split.hpp).
    uint64_t tensor_bytes(const void* p) const;
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeEmbed& embed, const NativeHead* head, const float* window_R,
              std::string& err);

    /// Round `r` (Drafter::Round: the window's rows its final residuals, row t pairing R_{p+t} with the token at
    /// p+t+1): the catch-up over the cells up to row a (the rejected rows' cells are written by the draft chain or the
    /// next round before anything reads them), then the draft chain from row a at cells p+a+1 ... into `drafts`
    /// (their probabilities into `probs`, if given).  The chain goes on past a draft that is kept: one with at least
    /// the probability `min_p` under the draft layer, or in a sampled request (`set_sampling`) one whose chance to
    /// pass under its own number is at least the chance a draft of probability `min_p` has under an average number.
    /// A lookup round's chain is its first draft (the round's graph makes it).  The drafts kept (the next window's), -1
    /// with `err`.
    int draft(const Round& r, int32_t* drafts, float* probs, std::string& err) override;
    /// A prompt window's catch-up alone: the layer's front over its T cells from `p` (their K/V) from the window's
    /// final residuals and `tokens` as a round reads them, and no draft (the prompt's own tokens come next)
    bool catch_up(const int32_t* tokens, int64_t p, int T, std::string& err) override;
    /// A draft round reading `rows` (device, row 0 on) instead of the bound residuals (`own_rows` copies them in).
    int draft_from(const Round& r, const float* rows, int32_t* drafts, float* probs, std::string& err);
    /// A catch-up reading `rows` (device, row 0 on) instead of the bound residuals (`own_rows` copies them in).
    bool catch_up_from(const int32_t* tokens, int64_t p, int T, const float* rows, std::string& err);

    /// Another session's drafter: the draft layer `from` has loaded, its weights, experts and draft head borrowed
    /// (`from` outlives this), and of its own the K/V state for `ss`'s cells (its elastic K/V `owner`'s), the buffers,
    /// the streams and the graphs, which rotate its cells by `positions` (the session's table, mrope.hpp; null: the
    /// process's).  Then, once `from` is bound, bind_lane: the session's copy of a window's final residuals it drafts
    /// from (own_rows).
    bool load_lane(const MtpDrafter& from, SessionState& ss, KvOwner owner, const int32_t* positions, std::string& err);
    bool bind_lane(float* rows, std::string& err);
    /// The drafter's own copy of a window's final residuals (max_t rows), which a round's or catch-up's rows are copied
    /// into (draft_from / catch_up_from, or src_rows_), in place of the window's own: before capture_all.  An engine
    /// whose sessions decode together gives each drafter one, its first session's too.
    void own_rows(float* rows) {
        own_rows_ = rows;
        window_R_ = rows;
    }
    /// The default source rows (device) copied into `own_rows_` when draft()/catch_up() are called through Drafter*.
    void set_rows_source(const float* rows) { src_rows_ = rows; }

    /// The draft head's rows gathered from the main head now (before the main GPU keeps only part of it); `bind`
    /// then takes them as they are.  All of it or nothing: a call that fails keeps no part (the split head's setup
    /// goes on without it, and `bind` calls it again).
    bool bind_head(const NativeHead* head, std::string& err);
    bool has_draft_head() const { return dhead_ != nullptr; }

    /// Every round's, catch-up's and chain step's graph, captured now, not at their first use
    /// (Verifier::capture_all).
    bool capture_all(std::string& err) override;

private:
    /// load's readers, which leave the same dense buffer, expert blobs and draft vocabulary: the layer's file, or a
    /// folder of the earlier layout (dense.txt with dense.bin, experts.bin, experts.txt when the experts are GGUF
    /// blocks, draft_vocab.bin), as earlier setups downloaded it and the layer's training writes it, or a model's own
    /// MTP block (load_nextn)
    bool load_file(const std::string& path, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err);
    bool load_folder(const std::string& dir, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err);
    /// The MTP block of a qwen4exp GGUF (nextn_predict_layers: the block after the trunk's layers, llama.cpp's
    /// layout), the model's own file or one holding the block alone (llama.cpp's mtp-*.gguf), in the draft layer's
    /// forms and names: no draft vocabulary (the whole head)
    bool load_nextn(const std::string& path, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err);
    /// A model file's MTP block, for load_nextn's steps: the file, its path (for the messages) and the block's prefix
    /// ("blk.N.", N the trunk's layer count)
    struct NextnFile {
        const GgufModel& m;
        const std::string& path;
        std::string prefix;
        /// The block's tensor `name`, of one or two dimensions inside the file, `data` its bytes; null with `err`
        const TensorInfo* tensor(const std::string& name, const uint8_t*& data, std::string& err) const;
    };
    /// load_nextn's steps: the block's dense tensors in the layer's forms (put_dense), its routed experts (`q8`: made
    /// Q8_0 rows, a type the kernels do not read)
    bool nextn_dense(const NextnFile& f, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err);
    bool nextn_experts(const NextnFile& f, const ModelGeometry& g, bool& q8, std::string& err);
    /// load's steps: the weights (load_folder, load_nextn or load_file, then mtp_tensors_problem), the layer's own
    /// K/V, the graphs' buffers (carve: their layout in one arena)
    bool load_weights(const std::string& path, uint64_t& dense_bytes, std::string& err);
    bool make_state(std::string& err, KvOwner owner = {});
    bool make_buffers(int64_t window, std::string& err);
    void carve(Bump& b);
    /// A dense tensor on its way to VRAM: the name and kind the layer reads it by, its shape, its bytes
    struct DenseIn {
        std::string name, kind;
        int64_t rows = 0, cols = 0;
        const uint8_t* data = nullptr;
        uint64_t bytes = 0;
    };
    /// The dense tensors into one VRAM buffer, in their order, each at a 256-byte offset (zeros between)
    bool put_dense(const std::vector<DenseIn>& in, uint64_t& dense_bytes, std::string& err);
    /// The routed experts' layout for gate/up of ggml type `gu` and down of `dn`: two Q2_0 the blob layout of
    /// cpu/expert.hpp (Flash-Next's widths alone), another pair the GPU kernels' native one; false where neither takes
    /// them.  Sets blob_ and nat_.
    bool set_experts(int gu, int dn, const ModelGeometry& g, std::string& err);
    /// The routed experts into one VRAM buffer, blob_ bytes each: `fill(e, blob, why)` writes expert e's (on several
    /// threads at once: upload_filled's), false with why where it cannot
    bool put_experts(uint64_t n_expert, const std::function<bool(size_t, uint8_t*, std::string&)>& fill,
                     std::string& err);
    /// bind_head's work: the draft vocabulary's rows of the head, and their 2-bit copy where the head takes one;
    /// `drop_draft_head` frees whatever of them is there
    bool make_draft_head(const NativeHead* head, std::string& err);
    void drop_draft_head();
    /// The layer's front for T rows at step rows [row0, +T): the embedding, the fc projections, the attention
    /// hyper-connection read (R_, inj_, mixed_) and the K/V appended.
    bool record_front(int T, int row0, cudaStream_t cs, std::string& err);
    /// The rest for row 0 at step row `step_row`: the attention from the q projection, the MLP, the final mixer,
    /// the head, the draft and its probability.  Needs row 0's R_, inj_ and mixed_ (its q8_1 rows in xq_).
    bool record_rest(int step_row, cudaStream_t cs, std::string& err);
    bool capture_round(int T, std::string& err);
    bool capture_front(int T, std::string& err);
    /// Step row `row` set to cell `cell` in the mapped staging the graphs copy in
    void stage_cell(int row, int64_t cell);
    bool capture_step(int j, std::string& err);
    /// The step rows the host stages cells in (step_ and pos_, step_rows() of them): [0, T) a round's catch-up
    /// cells, chain_row(j) chain step j's (1..max_t-2), rest_row() the round's rest (row a's cell)
    int step_rows() const { return 2 * max_t_; }
    int chain_row(int j) const { return max_t_ + j - 1; }
    int rest_row() const { return step_rows() - 1; }
    GraphExec step_exec_[lamina::kernels::kVerifyMaxT - 1];   // chain step j, 1..max_t-2
    const float* f32(const char* name) const;
    /// The draft layer's hyper-connection read `name` (attn_hyper_connection, mlp_hyper_connection,
    /// hyper_connection_mixer): its weights, with `inject` its injection's, on R_'s rows (lo_, rs_ its workspaces)
    lamina::kernels::FusedGrArgs hc_args(const std::string& name, bool inject) const;
    const uint16_t* bf16(const char* name) const;
    const void* q8(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    const MtpDrafter* wsrc_ = this;   // whose weights, experts and draft head the graphs read: a lane's, the loaded
                                      // one's
    SessionState* ss_ = nullptr;
    const NativeEmbed* embed_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    float* own_rows_ = nullptr;            // own_rows: window_R_ is it
    const float* src_rows_ = nullptr;      // set_rows_source: default source copied into own_rows_ by draft/catch_up
    const int32_t* positions_ = nullptr;   // load_lane's table (null: the process's)
    /// `rows` into own_rows_, T rows of them; false with `err`
    bool take_rows(const float* rows, int T, std::string& err);
    int max_t_ = 0;
    bool pass_ = false;   // a sampled request: the drafts' chances to pass (set_sampling)
    uint64_t pass_seed_ = 0;
    float pass_temperature_ = 0.0f;
    float pass_min_p_ = -1.0f, pass_floor_[kDraftPassSteps] = {};   // min_p's floors on the chance, per chain step
    float chances_[lamina::kernels::kVerifyMaxT - 1] = {};          // a draft's each: max_t - 1 at most
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    Stream cs_;
    Stream side_;   // the shared expert's branch of the draft graphs
    Event sh_fork_, sh_join_;
    uint32_t* rseq_ = nullptr;   // verify_router's sequence word and counter (device)
    unsigned* rcount_ = nullptr;
    GraphExec round_exec_[lamina::kernels::kVerifyMaxT + 1];   // a round of T rows, 1..max_t
    GraphExec front_exec_[lamina::kernels::kVerifyMaxT + 1];   // a catch-up of T rows, 1..max_t

    std::vector<MtpTensor> tensors_;
    DeviceBuffer dense_;                        // bytes
    DeviceBuffer experts_;                      // bytes
    uint64_t blob_ = 0;                         // bytes per expert
    lamina::kernels::NativeExpertLayout nat_;   // gu_type >= 0: GGUF blocks; else the Q2_0 blobs
    DeviceBuffer state_arena_;
    QsaState st_;
    DeviceBuffer arena_;

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out and each one's probability under the draft layer
    struct Io {
        Mapped<int32_t> tok, step, pos, row, out;
        Mapped<float> prob;
    } io_;
    // the draft head: the main head's rows for a token subset (the file's draft_vocab), or the whole head
    std::vector<int32_t> dvocab_ids_;   ///< the subset as the file holds it, read at load
    DeviceBuffer dhead_;                // bytes
    DeviceBuffer dvocab_;               // int32_t
    int64_t n_dvocab_ = 0;
    DeviceBuffer proxy_;   ///< the draft head's 2-bit copy (draft_proxy.hpp); null: the exact head over every row
    DeviceBuffer proxy_scratch_;
    int64_t window_ = 0;   // attention over the last window_ cells (0 = every cell)
    int64_t prompt_len_ = 0;
    int64_t first_cell() const;   ///< the prompt's first cell the request's window reaches (with a margin), or 0
    float* probs_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' and row_top_prob_split's partials and counters
    uint8_t* top_scratch_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr,
          *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* grs_ = nullptr;   // the hyper-connection reads' scratch (zeroed with the arena)
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *out_ids_ = nullptr;
    uint8_t *hit_xq_ = nullptr, *nat_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    DeviceBuffer head_logits_;   // floats: the exact head's row (none where the 2-bit copy picks)
    int64_t cap_ = 0, attn_scratch_floats_ = 0;
};

}   // namespace lamina::core
