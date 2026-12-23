// include/lamina/prefill/prefill.hpp - batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks through the model's layers, leaving the session
// state (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path would have left it;
// the decode loop then continues with the next token.  Per layer: the projections are tensor-core GEMMs (quantized
// weights dequantized to FP16 on the fly, BF16 weights as they are) and the recurrences walk the tokens inside one
// kernel, in sub-chunks of up to 2048 tokens whose buffers are reused; the routed experts then run over the whole
// chunk (lamina/prefill/experts.hpp), so an expert the cache does not hold is streamed once per chunk.  Long chunks
// cost little VRAM besides the rows a token keeps for the whole chunk: the residual's hc streams of n_embd floats and
// a few more rows of n_embd (prefill.cpp's `layout`).
//
// Requires the native weights (`--native`): every quantized projection must carry its GGUF blocks.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/dflash.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/prefill/experts.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lamina::prefill {

/// --hc-q8: the hyper-connection matrices have no BF16 copy, and a chunk's buffers hold a layer's in BF16 (26 MiB).
/// Before any sizing.
void set_hc_q8(bool on);

/// The sections `Prefill::profile` times, in the order a layer runs them.
enum PrefillSection {
    kPsPle,
    kPsHcRead,
    kPsGdn,
    kPsGdnConv,
    kPsGdnScan,
    kPsGdnNorm,
    kPsGdnOut,
    kPsQsaProj,
    kPsQsaIndexer,
    kPsQsaScores,
    kPsQsaAttn,
    kPsQsaOut,
    kPsHcFfn,
    kPsRouter,
    kPsExperts,
    kPsCombine,
    kPsDraft,
    kPsCount
};
const char* prefill_section_name(int section);

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;       ///< host time queuing this GPU's experts
    int64_t experts_streamed = 0;     ///< expert blobs copied host -> this GPU
    int64_t experts_prefetched = 0;   ///< ...of which ahead of the routing
    int64_t experts_resident = 0;     ///< expert-layer groups served from its VRAM tier
    double ms_ple = 0;
    double ms_section[kPsCount] = {};   ///< GPU ms per section, with `Prefill::profile`
};

/// The first stage's side of a split prompt path (Prefill::set_layers, lamina/prefill/split.hpp): where a chunk's
/// residual after the stage's last layer goes - through pinned host memory, or (pulls()) the stage after copies it
/// from this stage's own rows by peer copies.
struct SplitOut {
    virtual ~SplitOut() = default;
    /// The stage after takes a chunk's residual from this stage's rows itself (peer copies), no host memory between.
    virtual bool pulls() const = 0;
    /// Without pulls(), before a chunk's residual goes out: pinned host memory for it ([T, hc * n_embd] floats), once
    /// the second stage has read the previous chunk's out of it (waited for on the host; null: an error).
    virtual float* out_begin(std::string& err) = 0;
    /// The chunk's residual is on its way: piece k (the sub-chunk of `piece` tokens) lands at `landed[k]`, or with
    /// pulls() is written at `landed[k]` in `src`, this stage's rows ([T, hc * n_embd] floats on its GPU `src_dev`),
    /// for the stage after to copy.  `tokens`: the chunk's and the one after it (the draft layer's), alive until the
    /// second stage is done; `run_end`: the chunk ends the run() call (the prompt cache may checkpoint after it).
    virtual bool out_end(const int64_t* tokens, int64_t T, int64_t pos0, const core::Event* landed, int64_t piece,
                         bool run_end, const float* src, int src_dev, std::string& err) = 0;
    /// With pulls(), before this stage writes its rows again: waits on the host until the stage after has queued its
    /// copies of the last chunk's, then `taken` the events at which piece k of them has been read (null: no chunk
    /// went out).  false with `err` where that stage failed.
    virtual bool out_taken(const core::Event*& taken, std::string& err) = 0;
};

class Prefill {
public:
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// For chunks of up to `max_chunk` tokens.  `embed`: the token embedding (kept while this is used).  `host_res`:
    /// the static residency table (n_layers x n_expert, slot or -1) or null; `cache` its slots.  `offload`: a runner
    /// on a second GPU (initialized, bound by the caller) that computes the experts this GPU's cache does not hold;
    /// null: they stream here.
    bool init(const core::WeightTable& wt, const core::NativeEmbed& embed, const core::ModelGeometry& g,
              core::SessionState& ss, core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res,
              int64_t max_chunk, void* stream, ExpertRunner* offload, std::string& err);
    /// init's token embedding
    const core::NativeEmbed& embed() const;

    /// Device bytes of the buffers for chunks of `chunk` tokens (`helpers`: with that many of set_helpers' runners).
    static uint64_t bytes_needed(const core::ModelGeometry& g, const lamina::kernels::cpu::ExpertLayout& xl,
                                 const core::SessionState& ss, int64_t chunk, bool offload, int helpers = 0);
    /// Runners on other GPUs that take the experts their caches hold (initialized, bound by the caller; nothing
    /// streams to them): an expert this GPU's cache lacks goes to the `offload` runner when that GPU holds it, else to
    /// the first of these that holds it, and only the rest stream.  Each takes its share in two passes as `offload`
    /// does, from one host copy of the input (ExpertRunner::set_host_input), and its sums come back to this GPU
    /// beside the others', added to the MoE output before the FFN write.  Between prompts (it changes the buffers'
    /// size: bytes_for); empty: none.
    static constexpr int kMaxHelpers = 2;
    void set_helpers(const std::vector<ExpertRunner*>& helpers);
    /// The same with the area its experts are prefetched into (without a second GPU), for the residency as it is now.
    uint64_t bytes_for(int64_t chunk) const;
    /// The buffers for chunks of up to `chunk` tokens, carved from `region` (`bytes` long: lent expert-cache
    /// slots; what is left over takes prefetched experts), or with a null region from its own allocation (made once,
    /// for the longest chunk).  Before the first chunk of every prompt that uses a region, and of the next one.
    bool bind(void* region, uint64_t bytes, int64_t chunk, std::string& err);

    /// The order the experts a layer streams are copied ahead in: per layer (n_layers x n_expert) its experts, the
    /// likeliest to be routed first (the expert profile's ranking).  Empty: by id.
    void set_order(std::vector<int32_t> order);
    /// --prompt-shift: with the second GPU's share, `fraction` of the experts this GPU holds (per layer, the likeliest
    /// in set_order's order that the expert source has in RAM) go to the second GPU too, copied ahead with the ones it
    /// streams (0: none).
    void set_shift(double fraction);

    /// Where a run reads its prompt: the session state, its positions table (mrope.hpp; null: the process's) and its
    /// draft layer (or null).
    struct Session {
        core::SessionState* ss = nullptr;
        const int32_t* positions = nullptr;
        core::MtpDrafter* draft = nullptr;
    };
    /// Positions [pos0, pos0 + n) holding `tokens`, in chunks of the bound length, in session `at`; `ss.ple_prev`
    /// must be the two tokens before pos0 (oldest first, -1 for none) and is advanced to the last two of these.  With
    /// a draft layer tokens[n], the token after the last position, is read too.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, const Session& at, std::string& err);
    /// The same in init's session, its table the process's, with `draft`
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    /// Positions the last `run` completed: n, or fewer after `should_stop` (the session state holds them).
    int64_t processed() const { return processed_; }
    /// The last `run` returned false because `should_stop` ended it between chunks (not on an error).
    bool stopped() const { return stopped_; }

    const PrefillStats& stats() const { return stats_; }
    /// The prompt's routing: per layer (n_layers x n_expert) how often the tokens run since `clear_routed` chose each
    /// expert.
    const std::vector<uint32_t>& routed() const;
    void clear_routed();
    /// Adds another instance's counts (the second stage's layers).
    void add_routed(const std::vector<uint32_t>& counts);

    /// The prompt path in two stages on two GPUs (lamina/prefill/split.hpp): this instance runs layers
    /// [first, last) only.  first > 0: no embedding and no PLE block; a chunk's residual reaches the buffers' R
    /// (`residual()`) a sub-chunk at a time, each piece before the event `set_in_events` names for it; the session
    /// state holds the layers from `first` on (its QSA states and GDN states indexed from there).  last < n_layers:
    /// the residual after layer last - 1 goes to `out`, and the draft layer's K/V are the last stage's.
    void set_layers(int64_t first, int64_t last, SplitOut* out);
    /// Host-pumped copies in a later pipeline stage: ExpertRunner::set_incremental. Before init.
    void set_incremental(bool on);
    /// This GPU's measured link rate, for local streamed experts. Before init.
    void set_transfer(TransferPolicy policy);
    /// A stage on a GPU that runs another stage's work too: at each section of a layer (and each batch of its experts)
    /// the host waits until the GPU has reached the section `sections` back, so that a GPU queue of this stage's
    /// work never holds the other's up for long (0: off).  Before init.
    void set_pacing(int sections);
    float* residual() const;
    /// A later stage, before each run() of one chunk: piece k of its residual is in `residual()` at ev[k].
    void set_in_events(const core::Event* ev, int64_t n);
    /// A later stage that hands its residual on, before each run() of one chunk: whether that chunk ends the first
    /// stage's run() call, which the stage after it is told in turn (SplitOut::out_end's run_end).
    void set_run_end(bool run_end);
    /// A stage that hands its residual on, before the next chunk's rows take its last chunk's place in `residual()`:
    /// `gone` the events at which piece k of them had gone out (null before its first chunk) - with a stage after it
    /// that copies them itself (SplitOut::pulls), its copies, once it has queued them (waited for on the host).
    /// false with `err` where that stage failed.
    bool out_gone(const core::Event*& gone, std::string& err);
    /// The draft layer's weights and cells in place of `draft->prompt_kv()` (the second stage's copies), or null.
    const core::MtpPromptKv* draft_kv = nullptr;
    /// Called after each chunk's last layer (with every layer here) with its final residual rows on the device
    /// ([T, hc * n_embd] floats from position pos0), queued on `stream` and read before the draft layer's K/V pass
    /// overwrites them (--dump-draft-data).  Null: none.
    std::function<void(const float* R, int64_t T, int64_t pos0, void* stream)> on_final;

    /// The MTP draft layer of init's session (or null; Session::draft another's): after every chunk, its K/V over the
    /// chunk's cells in the chunk's batched arithmetic (cell t pairs the chunk's final residual at t with the token at
    /// t + 1).
    core::MtpDrafter* draft = nullptr;
    /// The DFlash2 drafter's rows (or null): the mixer's input (FP16) of each of its layers at the positions it names,
    /// as the layers here read it.  The main GPU's prompt path's; a split's later stage writes its layers' into a
    /// copy in its region, which goes back after each chunk (PromptSplit).
    const core::DFlashPromptTaps* taps = nullptr;

    /// Checked before every chunk: true stops the prompt there (`run` returns false with err "cancelled", and the
    /// state and `ss.ple_prev` hold the chunks before it, `processed()` positions).
    std::function<bool()> should_stop;
    /// Called before each layer of each chunk with the share of this `run`'s layer-tokens already queued (0..1): how
    /// near its end is (the clock locks of --second-gpu-clocks-lead), or null.
    std::function<void(double done)> on_progress;

    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;

    /// GPU time per section into `stats().ms_section` (events between the sections; the host waits for the last
    /// one after every chunk).
    bool profile = false;

    /// The checkpoint the next run() fills as it goes (core::PromptCache::prepare): the state at `pos`, that run's
    /// end, into the pinned `host` (null: none).  Each layer's part is copied out once the run's last chunk is
    /// through that layer and its inputs have left (the copies share this GPU's x4 link), on a stream of its own, so
    /// the checkpoint waits for no copy at the end: a part's 113 MB took 20 ms there, and a split prompt's first
    /// stage waited ~90 ms more behind its residual's hand-off.  The layers this path runs only (set_layers).
    void set_checkpoint(int64_t pos, void* host);
    /// Checkpoints inside the next run(): the state at each position (ascending, strictly inside that run) into its
    /// pinned buffer, the layers this path runs only, as set_checkpoint's.  The sub-chunk that holds one runs its
    /// state's steps - each GDN layer's convolution and scan, each QSA layer's indexer appends, the PLE block - in two
    /// launches around its row, and each layer's part is copied between them into one of two device buffers, which
    /// goes out to the host behind the run: no run ends there, so no expert streams twice.  The convolution, the
    /// appends and the PLE block take their rows one after the other (bitwise one launch's); the scan's chunks of 16
    /// rows then start at the mark, as a run that starts there has them.  A mark a multiple of kMarkGrid rows past the
    /// run's first position (its chunks start at multiples of 256 past it, its sub-chunks at multiples of 2,048 in a
    /// chunk) falls where the scan's chunks end anyway, and the scan carries its state from one chunk to the next in
    /// FP32: the run's arithmetic is the one without the mark, bitwise.  The token window (session_ckpt_put_window)
    /// is the cache's to write.  false: none taken (reserve_marks failed).
    bool set_marks(std::vector<std::pair<int64_t, void*>> marks);
    static constexpr int64_t kMarkGrid = 16;   // the GDN scan's chunk (gdn_chunk_kernel's GCL)
    /// The two device buffers of set_marks (7.3 MB on Flash-Next), allocated once, on the current GPU, from the VRAM
    /// the engine leaves free: the prompt's loans, and with them the expert cache, are what they are without marks.
    /// false: no VRAM for them (logged once; no marks are taken then).
    bool reserve_marks();
    /// After that run: its copies have landed, the marks' too; false: one failed (no checkpoint of it is taken).
    bool checkpoint_wait();

private:
    struct Impl;
    class ChunkRun;   // one run() call's chunks (prefill.cpp)
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
    int64_t processed_ = 0;
    bool stopped_ = false;
};

}   // namespace lamina::prefill
