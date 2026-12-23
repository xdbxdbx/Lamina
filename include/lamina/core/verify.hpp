// include/lamina/core/verify.hpp - the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all the
// layers in ONE captured graph, and the head's argmax is produced for every one of them; a draft is accepted when
// the row before it picks it.  A row is what plain decode computes after its token, to the bit where the kernels are
// the single-token ones applied per token or multi-token ones whose per-token arithmetic is theirs (the dp4a MMVQ's
// columns, the T-token GDN kernels, the per-token hit activation), and to float rounding where a window's size
// changes the arithmetic: the projections the int8 tensor cores take in larger windows (native_mma.hpp), the
// attention's split of a query's cells (fewer blocks the more queries), and where an expert runs (the CPU pool's
// kernels for an expert two tokens share, the GPU tiers' share).  So greedy text with drafts may part from the text
// without them at a near tie.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// EXPERTS.  The main GPU computes the routed experts its VRAM tier holds, decided in the graph from a snapshot of the
// residency table that the pool reads too (`residency`), so neither waits for the other; its shared expert runs on a
// branch of its own, forked before the router, and the wait for the CPU's rows on another.  The pool computes the rest
// on the CPU and the second GPU, and with a PCIe share publishes the missed experts the GPU reads over PCIe.  With the
// native router and a native pack the router kernel writes their input in the forms they take: ggml's Q8_K rows for
// the CPU (`pool_takes_q8k` layers) and q8_1 rows for the GPUs, so neither quantizes it.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer, QSA norms, RoPE, combine, shared expert gate and PLE block) and a profile-filled VRAM
// expert tier.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/split_head.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace lamina::core {

class NativeHead;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids and their router weights (n_tok, k) -> out (n_tok * k,
/// n_embd): the CPU's rows, the main GPU's left unwritten (its gather-combine reads them from VRAM); the GPU tiers
/// write their own (`set_tiers`).
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_tok,
                             int64_t k, float* out, int64_t layer);
/// False, with the reason, when work the window waits for failed (the second GPU's).
using WatchFn = bool (*)(void* user, std::string& err);
/// Layer `layer`'s likely experts, its router applied to an estimate of its FFN input (`Verifier::set_predict`): ids
/// and weights (n_tok, k), host memory.
using PredictFn = void (*)(void* user, int64_t layer, const int32_t* ids, const float* w, int64_t n_tok, int64_t k);
/// The window's last CPU rows are in.
using TailFn = void (*)(void* user);
/// Layer `layer`'s CPU rows are in (`Verifier::set_rows_in`).
using RowsFn = void (*)(void* user, int64_t layer);

/// A lane window's rows of one lane (Verifier::run_lanes): rows [row0, row0 + n) are lane `lane`'s, its token and its
/// drafts at consecutive positions of its own session.
struct LaneRows {
    int lane = 0;
    int row0 = 0;
    int n = 0;
};

/// The main GPU's VRAM expert tier.
struct VerifyHits {
    const int32_t* res = nullptr;          ///< host [n_layers * n_expert]: slot or -1, the live residency table
    const uint8_t* cache_base = nullptr;   ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;    ///< [slots]: each slot's byte offset from `cache_base`; null: slot * blob
    int64_t slots = 0;
    int64_t blob = 0;
    const lamina::kernels::cpu::ExpertLayout* layout = nullptr;   ///< the model's experts' layout (the run's)
};

class Verifier {
public:
    Verifier();
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;

    /// `max_t` <= kVerifyMaxT.  `embed`: the token embedding (kept while this is used).  `head`: the model's native
    /// head, loaded, which every window's graph ends with.
    bool init(const WeightTable& wt, const NativeEmbed& embed, const ModelGeometry& g, SessionState& ss,
              const VerifyHits& hits, const NativeHead* head, int max_t, std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows follow `ss.ple_prev` and the tokens: read while layer 0 runs (the graph waits for them before
    /// layer 1), unless `ple_ahead` already started them.  The graphs are `capture_all`'s.  A window that fails once
    /// launched is released (its graph's waits pass until it ends), and the sequence state is lost: from then on
    /// `run` and `commit` refuse.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Starts reading the PLE rows of the next window's token t (0, 1, ... in order, after `commit`): `run` takes
    /// them if its token t, and the ones before it, are these.  For the drafts, while the draft layer runs.
    void ple_ahead(int t, int32_t token);

    /// The sampling the head applies (temperature / top_p / top_k / min_p / seed, a logit_bias row on this GPU), per
    /// request; greedy by default.  It runs after the captured graph (a captured sampler would bake its parameters in),
    /// so it can change between requests freely: row t of a window at pos0 draws Philox(seed, pos0 + t), tied to the
    /// position it samples, not to how the text was cut into windows.  A rejected row's draw is discarded.
    void set_sampling(const lamina::kernels::SamplerParams& sp) { sampling_ = sp; }
    /// The penalty histories for `penalty_last_n` (0: none): one row per window row, T rows of `history_len` ids
    /// (`lamina::kernels::penalty_rows`), which the caller writes into `rows` (mapped memory, its device view) before
    /// every window; a window that samples copies them on its stream into `device` (as many ids) first.
    void set_history(const int32_t* rows, int32_t* device, int history_len) {
        hist_rows_ = history_len > 0 ? rows : nullptr;
        hist_d_ = history_len > 0 ? device : nullptr;
        hist_len_ = history_len;
    }
    /// Off: `run` skips the head sampling and `out` is the greedy pick (windows whose picks are discarded: a prompt
    /// read through windows commits every token).
    void set_head_sampling(bool on) { head_sampling_ = on; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.  With `wait` false
    /// the commit graph is only launched (the MTP draft, on its own stream, reads nothing it writes): `wait_commit`
    /// before anything outside the next `run` reads the sequence state.
    bool commit(int n_keep, std::string& err, bool wait = true);
    bool wait_commit(std::string& err);
    /// The first token of the last window whose logits held a NaN or an infinity, or -1 (upstream #879): its picks are
    /// not to be used, and the sequence state behind them is poisoned.  Read from flags the head's argmax wrote.
    /// LAMINA_NAN_GUARD=0: always -1.  LAMINA_NAN_INJECT=n[,n...]: the n-th call reports token 0 (a test of the path).
    int nonfinite(int T);

    /// The residency the window decides the main GPU's hits by: `VerifyHits::res` as `init` and the last `run` found
    /// it.  The pool reads this one (`ExpertDispatch::host_res`), so it leaves exactly the GPU's rows to the GPU.
    const int32_t* residency() const { return io_.res.h; }

    const float* final_R_all() const { return R_; }
    /// With `set_host_rows(true)` (before capture_all), the same rows in host memory once `run` returns: the graph
    /// writes them there itself, so reading them waits for no copy engine.
    void set_host_rows(bool on) {
        before_capture("set_host_rows");
        host_rows_ = on;
    }
    const float* final_R_host() const { return io_.rows.h; }
    /// The DFlash2 drafter's rows (core/dflash.hpp), after init and before capture_all: every window writes its row t's
    /// attention input at trunk layer layers[k] (the layer's input after the hyper-connections' mix) to
    /// out + (t * layers.size() + k) * n_embd
    void set_taps(const std::vector<int64_t>& layers, float* out);
    /// The head's logits of the last window's first `T` tokens, T * n_vocab floats, copied to host memory `out` (the
    /// head's logits before any sampling or penalty; a split head's need `set_logits_wanted`).
    bool copy_logits(int T, float* out, std::string& err) const;
    /// The head's rows [split, n_vocab) on another GPU (`head` then holds rows [0, split)): the window hands the head's
    /// input over, and `run` keeps each token's larger pick.  Set before `init`.
    void set_split_head(SplitHead* sh) { shead_ = sh; }
    /// The split head's GPU reads the head's input from this GPU's rows (head_mixed(): SplitHead::set_source): the
    /// window copies none to mapped memory.  After init, before the windows' graphs are made.
    void set_head_peer(bool on) {
        before_capture("set_head_peer");
        head_peer_ = on;
    }
    const float* head_mixed() const { return head_mixed_; }
    /// Whole logits rows after every window from the next one on (copy_logits, --window-logits, score=): with a split
    /// head the second GPU's part then copies its rows back.
    void set_logits_wanted(bool on) { logits_wanted_ = on; }

    /// Where the pool publishes each layer's PCIe share of the misses; give it to the dispatch
    /// (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (off by default: --spec-split).  Set before capture_all.
    void set_split(bool on) {
        before_capture("set_split");
        split_ = on;
    }
    /// How the PCIe share of the misses reaches the GPU: DMA into staging (the copy engine works beside the CPU;
    /// best when the CPU is compute-bound, the i-quants), Direct (the grouped kernel reads the mapped arena), Kernel
    /// (a copy kernel stages it inside the graph: no API calls on the pool's thread; best when the CPU is RAM-bound,
    /// Q2_0).  Set before `init`, which carves the staging blobs for DMA and Kernel alone.
    void set_pcie_mode(PcieMode mode) { sink_.pcie_mode = mode; }
    /// Whether the pool may give the GPU a PCIe share of the misses (`--pcie-frac` > 0); without one the window
    /// has no PCIe stage and no staging blobs.  Set before `init`.
    void set_pcie_share(bool on) {
        pcie_share_ = on;
        sink_.pcie = on;
    }
    /// Diagnostics: GPU timestamps between the stages of every layer (`--window-profile`; each costs a kernel
    /// launch, ~2 us).  Set before capture_all; `print_profile` writes the per-stage table to stdout.
    void set_profile(bool on) {
        before_capture("set_profile");
        profile_ = on;
    }
    void print_profile() const;
    /// Every row of a window as alone (--window-exact, tests): each query's attention a launch of its own, so its
    /// split of the cells does not depend on how many queries the window holds, and the projections, the shared
    /// expert's and the head's on the dp4a kernels (native_mmvq_il's `tensor_cores` off).  Set before capture_all.
    void set_exact_rows(bool on) {
        before_capture("set_exact_rows");
        exact_rows_ = on;
    }
    /// Each layer's router also runs on an estimate of its FFN input from the previous layer's state, on a side branch
    /// of the graph: the layer's FFN read of that state, its gates their running average over the windows, and the
    /// router's logits corrected by a running average of their error.  Once the CPU's rows of a layer are in, `fn`
    /// gets the next layer's prediction (the RAM is idle until the next ring), waited for when it comes later
    /// (`predict_late`).  Without `learn` the averages stay at their start (gates of one half, no correction), so the
    /// prediction depends on the window alone.  Windows of one token group.  Set before capture_all.
    void set_predict(PredictFn fn, void* user, bool learn) {
        before_capture("set_predict");
        predict_ = fn;
        predict_user_ = user;
        learn_ = learn;
    }
    /// `fn` runs once the window's last CPU rows are in: the RAM stays idle until the next window's first pool (the
    /// head, the commit, the drafts).  The main GPU may still run the window then: `window_done` follows its graph.
    /// Set before the first `run`.
    void set_tail(TailFn fn, void* user) {
        tail_ = fn;
        tail_user_ = user;
    }
    /// `fn` runs once each layer's CPU rows are in and the next layer's prediction has gone out, but the last's (the
    /// tail's): the main GPU's link then has nothing to carry until the next layer's router writes its rows to the
    /// host.  Set before the first `run`.
    /// With `after_tiers`, a layer's hook runs only once the GPU tiers' rows are in too (a guarded tier: its copies
    /// can block this thread, which launches the tiers' graphs, while the main GPU waits for them).
    void set_rows_in(RowsFn fn, void* user, bool after_tiers = false) {
        rows_in_ = fn;
        rows_user_ = user;
        rows_after_tiers_ = after_tiers;
    }
    cudaEvent_t window_done() const { return done_; }
    /// The pool gives `n` GPU tiers (at most kMaxGpuTiers) a share of each layer (`GpuPlanSink::tier_flag`): each
    /// writes its rows into the pool's rows and raises its flag for the token group, and a branch of the window per
    /// tier, forked at the ring, takes them into VRAM while the CPU works.  Set before capture_all.
    void set_tiers(int n) {
        before_capture("set_tiers");
        n_tiers_ = n;
    }
    /// GPU tier `t` stores its rows into the main GPU's rows of the window over its peer access (its context reaches
    /// the main GPU's memory: core::PeerLinks): the window takes none of its rows from host memory.  Before the
    /// windows' graphs are made.
    void set_tier_peer(int t, bool rows) {
        before_capture("set_tier_peer");
        if (t >= 0 && t < kMaxGpuTiers) tier_peer_[t] = rows;
    }
    /// `fn` is asked every ~2 ms while the host waits for a ring: on failure the window's waits are released and `run`
    /// returns the reason.  Set before the first `run`.
    void set_watch(WatchFn fn, void* user) {
        watch_ = fn;
        watch_user_ = user;
    }

    /// Every window size's graph and the commit's, captured and uploaded: after the hooks above are set, before the
    /// first `run` (the instantiates and the kernels they load take VRAM, which a start then counts).  The graphs bake
    /// in what set_host_rows, set_head_peer, set_split, set_profile, set_predict, set_tiers and set_tier_peer set:
    /// those refuse once they are captured (std::logic_error).
    bool capture_all(std::string& err);

    // ================================ LANES: SEVERAL SESSIONS IN ONE WINDOW ================================
    //
    // The verifier runs in one of its sessions at a time (select): init's, or one init_sessions adds.  A session's
    // single-session window and commit graphs are captured at its first window of each size (init's by capture_all).
    // A lane window holds the rows of several sessions (--batch): each lane's rows are its token and its drafts at
    // consecutive positions of its own session, its groups' rows one after the other.  What is per row runs once over
    // every row (embeddings, hyper-connections, projections, router, experts, combine, head); what reads or writes a
    // sequence's state runs per lane on that lane's session, over its rows alone, as a window of that many tokens
    // would (GDN conv and recurrence, QSA indexer, block scores, K/V and attention, the PLE post-ops).  Lane windows run
    // as one token group even when --spec-split is set (solo windows keep --spec-split).  A row layout's window and
    // commit graphs are captured at their first use and kept (the
    // most recently used kLaneGraphs).  The single-session windows above are untouched by any of it.

    /// Every session, init's first, the others carved as it is (same geometry, same cells), and with the vision path
    /// each one's positions table (mrope.hpp: its cells' t, h, w; empty or null: the process's table); after
    /// capture_all.  A lane is a session: LaneRows::lane its index here.
    bool init_sessions(const std::vector<SessionState*>& sessions, const std::vector<const int32_t*>& positions,
                       std::string& err);
    int sessions() const { return (int) sess_.size(); }
    /// The session the single-session windows and commits run in from here (`ple_ahead`, `run`, `commit`); its
    /// commit waited for first.
    bool select(int session, std::string& err) {
        if (session < 0 || session >= (int) sess_.size()) {
            err = "verify: no such session";
            return false;
        }
        if (!wait_commit(err)) return false;
        cur_ = session;
        ss_ = sess_[(size_t) session];
        return true;
    }
    int selected() const { return cur_; }
    /// Lane `lane`'s sampling (as set_sampling's; no logit_bias), and its penalty history's length (0: none): its rows
    /// of a window are `n` rows of `history_len` ids at set_lane_history's `rows` + row0 * stride, written by the
    /// caller before each window.
    void set_lane_sampling(int lane, const lamina::kernels::SamplerParams& sp, int history_len);
    void set_lane_history(const int32_t* rows, int32_t* device, int stride) {
        lane_hist_rows_ = rows;
        lane_hist_d_ = device;
        lane_hist_stride_ = stride;
    }
    /// One lane window: `groups[0..G)` in row order (each lane once), `tokens` every row's, `pos0[g]` group g's first
    /// position; `out[t]` the pick after row t (a sampled lane's draw).  The PLE rows follow each lane's ple_prev.
    bool run_lanes(const LaneRows* groups, int G, const int32_t* tokens, const int64_t* pos0, PoolMultiFn pool,
                   void* user, int32_t* out, std::string& err);
    /// Keeps the first keep[g] (1..n) rows of each group of the last lane window: each lane's state advances by them
    /// and its ple_prev by their tokens.  Waits for the commit.
    bool commit_lanes(const int* keep, std::string& err);
    /// The first non-finite row of group `g` of the last lane window, or -1 (nonfinite()'s rule)
    int lane_nonfinite(int g);
    static constexpr int kLaneGraphs = 24;
    /// The lane windows' graphs captured since the start (each row layout at its first use, and again once given up)
    int64_t lane_captures = 0;

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0, ms_predict = 0;
    int64_t predict_late = 0;
    /// Per GPU tier: the layers whose rows came after the CPU's, and the host time from the CPU's rows to theirs.
    int64_t late2[kMaxGpuTiers] = {};
    double ms_late2[kMaxGpuTiers] = {};

private:
    /// A setter whose value the graphs bake in refuses once one is captured: its host side would no longer match
    void before_capture(const char* setter) const {
        if (exec_[1] != nullptr) throw std::logic_error(std::string("verify: ") + setter + " after capture_all");
    }
    bool capture(int T, std::string& err);
    bool capture_commit(std::string& err);
    /// A lane layout's window and commit graphs (run_lanes), captured at their first use: the key's (lane, rows)
    /// pairs in row order
    struct LaneGraphs {
        GraphExec window, commit;
        uint64_t used = 0;
    };
    LaneGraphs* lane_graphs(const LaneRows* groups, int G, std::string& err);
    bool capture_lane_commit(const std::vector<LaneRows>& groups, GraphExec& exec, std::string& err);
    std::vector<SessionState*> sess_;     // every session, init's first
    std::vector<const int32_t*> mrope_;   // each session's positions table, or null (the process's)
    int cur_ = 0;                         // the session `ss_` is (select)
    /// a session's single-session graphs past init's (exec_, commit_exec_), captured at their first use
    struct SoloGraphs {
        GraphExec window[lamina::kernels::kVerifyMaxT + 1];
        GraphExec commit;
    };
    std::vector<SoloGraphs> more_;
    GraphExec& window_exec(int T) { return cur_ == 0 ? exec_[T] : more_[(size_t) cur_ - 1].window[T]; }
    GraphExec& commit_exec() { return cur_ == 0 ? commit_exec_ : more_[(size_t) cur_ - 1].commit; }
    std::map<std::vector<int>, LaneGraphs> lane_graphs_;
    uint64_t lane_clock_ = 0;
    DeviceBuffer lane_buf_;   // per (lane, QSA layer) the indexer tail snapshot; per lane the commit's words
    float* lane_tail_ = nullptr;
    int32_t* lane_commit_ = nullptr;
    Mapped<int32_t> lane_commit_io_;   // per lane [n_keep, n_keep-1, pos_0 .. pos_{max_t-1}]
    float* lane_tail(int lane, int64_t qi) const {
        return lane_tail_ + ((size_t) lane * (size_t) g_->n_qsa_layers() + (size_t) qi) * (size_t) d_.TS;
    }
    std::vector<lamina::kernels::SamplerParams> lane_sp_;
    std::vector<int> lane_hist_len_;
    const int32_t* lane_hist_rows_ = nullptr;
    int32_t* lane_hist_d_ = nullptr;
    int lane_hist_stride_ = 0;
    // the last lane window: its groups, their first positions and tokens (the commit's)
    std::vector<LaneRows> last_lanes_;
    std::vector<int64_t> last_lane_pos_;
    LaneGraphs* last_lane_graphs_ = nullptr;
    bool last_was_lanes_ = false;
    struct LaneRun;         // a lane window's rows, for the host side (verify.cpp)
    class WindowRecorder;   // one window size's graph, as captured (verify.cpp)
    class WindowRun;        // one window's host side, launched and served (verify.cpp)
    /// The window's widths, from the geometry and the largest window: what init sizes the buffers by and the
    /// recordings index them by
    struct WindowDims {
        WindowDims() = default;
        WindowDims(const ModelGeometry& g, int max_t);
        int64_t N = 0, HC = 0, K = 0, NE = 0;              // n_embd, hc, a token's experts, the experts
        int64_t C = 0, ZV = 0, HV = 0, HK = 0;             // GDN: conv channels, value width, value and key heads
        int64_t NH = 0, HD = 0, NKV = 0, IQ = 0, ID = 0;   // QSA: heads, head width, K/V heads, the indexer's heads
                                                           // and key width
        int64_t MT = 0;                                    // the largest window (max_t)
        int64_t HS = 0;                                    // a token's PLE history snapshot, floats
        lamina::kernels::QsaShapes s;
        int64_t TS = 0;   // a QSA layer's indexer tail snapshot, floats
        int SH = -1;      // the compiled shape the kernels are instantiated for (core::kCompiledShapes)
    };
    // init's steps
    bool check(std::string& err) const;
    bool bind_layers(std::string& err);
    bool bind_head(std::string& err);
    bool map_staging(std::string& err);
    bool make_streams(std::string& err);
    bool make_arena(std::string& err);
    void carve(Bump& b);
    bool upload_tables(std::string& err);
    /// A window's token groups: one, or two in a split window (set_split), [0, (T + 1) / 2) and the rest, each with
    /// its share of the staging blobs
    struct TokenGroups {
        int n = 1;
        int begin[2] = {}, end[2] = {};
        int64_t staging_blobs() const { return n == 2 ? kStagingBlobs / 2 : kStagingBlobs; }
    };
    TokenGroups token_groups(int T, bool lanes = false) const;
    /// Whether layer `l` of a window of `n_groups` token groups predicts the next layer's experts (set_predict)
    bool predicts(int64_t l, int n_groups) const;

    lamina::kernels::SamplerParams sampling_ = [] {
        lamina::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    const int32_t* hist_rows_ = nullptr;
    int32_t* hist_d_ = nullptr;
    int hist_len_ = 0;
    bool head_sampling_ = true;

    const WeightTable* wt_ = nullptr;
    std::vector<FlashLayer> layers_;   // each layer's tensors, bound at init
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeEmbed* embed_ = nullptr;
    const NativeHead* head_ = nullptr;
    HcWeights head_hc_;   // the head's final mixer (output_hc_*)
    int max_t_ = 0;
    WindowDims d_;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[lamina::kernels::kVerifyMaxT] = {};
    int64_t n_vocab_ = 0;
    Stream cs_;
    GraphExec exec_[lamina::kernels::kVerifyMaxT + 1];   // a graph per window size
    GraphExec commit_exec_;
    bool commit_pending_ = false;
    bool released_ = false;   // a window was given up (run's release): run and commit refuse from then on

    // mapped staging: what the host and the window's graphs exchange, `h` the host's side and `d` the device's
    // (portable where the GPU tiers write: their rows and flags)
    struct Staging {
        Mapped<int32_t> tok;      // T
        Mapped<int32_t> step;     // T * kStepCount
        Mapped<int32_t> pos;      // T * n_head
        Mapped<int32_t> commit;   // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
        Mapped<float> ple;        // T * n_embd: the PLE rows
        Mapped<int32_t> out;      // T argmax ids
        Mapped<float> val;        // their logits (a split head's merge)
        Mapped<uint32_t> bad;     // T: a NaN or an infinity among the token's logits
        Mapped<float> x;          // the doorbell's payload: T * n_embd
        Mapped<int32_t> ids;      // T * k
        Mapped<float> w;          // T * k
        Mapped<uint32_t> seq;     // the rings so far
        Mapped<uint32_t> flag;    // the CPU's rows are in
        Mapped<uint32_t> flagA;   // the PCIe share's plan is in place
        // the PCIe share's DMA copies have landed: one flag a token group (a split window's two are raised apart, the
        // second's empty share before the first's copies land)
        Mapped<uint32_t> flagB;
        Mapped<float> ymiss;   // T * k * n_embd: the pool's rows
        // the GPU tiers' shares (set_tiers), per token group: the flag each raises (64 bytes apart; token group g,
        // tier t at line g * kMaxGpuTiers + t) and their entries, [n, each tier's end, entries] (`list2_` their device
        // copies, which the combine reads)
        Mapped<uint32_t> flag2;
        Mapped<int32_t> list2;
        // the FFN input as the router kernel writes it: Q8_K rows `xk_stride_` bytes apart for the layers the pool
        // takes them (xk_layer_), q8_1 rows for the GPU tiers, T rows each
        Mapped<uint8_t> xk;
        Mapped<uint8_t> xq1;
        // the next layer's predicted experts: two halves by layer parity, so a prediction stays put until the host
        // has taken it; the counter holds the predictions published in this window
        Mapped<int32_t> pids;   // 2 x T * k
        Mapped<float> pw;       // 2 x T * k
        Mapped<uint32_t> pseq;
        Mapped<uint32_t> pleflag;   // the PLE rows are in `ple`
        Mapped<float> rows;         // T * hc * n_embd: the final rows (set_host_rows)
        Mapped<int32_t> plan;       // the PCIe share's plan block per token group (`init`)
        Mapped<int32_t> res;        // the residency snapshot (`residency`)
    } io_;
    bool nan_guard_ = true;
    uint64_t guard_calls_ = 0;
    std::vector<uint64_t> nan_inject_;
    SplitHead* shead_ = nullptr;
    bool logits_wanted_ = false;
    int64_t head_rows_ = 0;              // the head's rows here: n_vocab, or the split
    float* head_full_ = nullptr;         // T whole logits rows (a split head, when wanted)
    uint32_t hand_n_ = 0, done_n_ = 0;   // the split head's counts so far
    bool host_rows_ = false;
    std::vector<int> tap_of_;   // set_taps: a layer's index among the drafter's taps, -1 where none
    int n_taps_ = 0;
    float* taps_ = nullptr;
    int32_t ahead_tok_[lamina::kernels::kVerifyMaxT] = {};   // the tokens ple_ahead read for
    Stream copy_;                                            // the copy engine's stream (DMA of missed experts)
    struct FlagSet {
        uint32_t* flag;
        uint32_t value;
    };
    FlagSet flag_sets_[2 * 64 * 2] = {};   // host-function arguments, one per (layer, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int64_t plan_i32_ = 0, plan_stride_ = 0;   // a plan block's int32 words (PlanLayout), the device blocks' stride
    int64_t res_words_ = 0;
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    int cur_group_ = 0;   // cur_layer_'s token group (io_.flagB's index)
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;        // opt-in (--spec-split): exact but slower, see the overlap study
    bool exact_rows_ = false;   // (set_exact_rows)
    bool pcie_share_ = false;   // (set_pcie_share; off as the sink's, as --pcie-frac 0)
    /// The PCIe share lands in the staging blobs (DMA, Kernel); Direct reads the mapped arena
    bool stages_pcie() const { return pcie_share_ && sink_.pcie_mode != PcieMode::Direct; }
    // the layers the pool takes the router's Q8_K rows (io_.xk), and its q8_1 rows (io_.xq1: pool_takes_q8_1)
    std::vector<uint8_t> xk_layer_, x1_layer_;      // x1_layer_: the pool takes the q8_1 rows (pool_takes_q8_1)
    float* xr_ = nullptr;                           // Hadamard-folded layers: the FFN input rotated (T rows)
    float *had_sx_ = nullptr, *had_sh_ = nullptr;   // their sign vectors, n_embd and n_ff floats (null: identity)
    int64_t xk_stride_ = 0;
    int n_tiers_ = 0;                       // the GPU tiers (set_tiers)
    bool tier_peer_[kMaxGpuTiers] = {};     // (set_tier_peer)
    bool head_peer_ = false;                // (set_head_peer)
    static constexpr int kFlagWords = 16;   // a flag's own 64-byte line, in words
    uint32_t* tier_flag(int grp, int t) const { return io_.flag2.h + (size_t) (grp * kMaxGpuTiers + t) * kFlagWords; }
    int32_t* list2_ = nullptr;
    int64_t list2_stride_ = 0;
    WatchFn watch_ = nullptr;
    void* watch_user_ = nullptr;
    PredictFn predict_ = nullptr;
    void* predict_user_ = nullptr;
    bool learn_ = false;
    TailFn tail_ = nullptr;
    void* tail_user_ = nullptr;
    RowsFn rows_in_ = nullptr;
    bool rows_after_tiers_ = false;
    void* rows_user_ = nullptr;
    // short branches beside the main stream: on side_ the GDN gates or the QSA indexer (the mixer) and the experts'
    // activations (beside the router), then the prediction; on shs_ the GDN gate projection or the QSA queries (the
    // mixer), then the shared expert
    Stream side_;
    Event join_;            // the prediction's
    Event bfork_, bjoin_;   // side_'s others
    Event pfork_, pjoin_;   // shs_'s projections
    Stream shs_;            // the shared expert's branch (and the snapshot's copy)
    Event shfork_, shjoin_, res_ready_;
    Stream ples_;   // the PLE block's projections, beside layer 0
    Event plefork_, plejoin_;
    Stream g2s_[kMaxGpuTiers];   // each GPU tier's rows, per token group
    Event g2fork_, g2join_[2][kMaxGpuTiers];
    Stream cps_;   // the wait for the CPU's rows, per token group
    Event cpfork_, cpjoin_[2];
    Stream kst_;            // the QSA mixer's keys
    Event kjoin_, iproj_;   // and the end of its indexer's projections
    Stream sgs_;            // the shared expert's scalar gate
    Event sgjoin_;
    Event efork_, rdone_;   // the FFN read's end, the router's
    Event done_;            // after the last window's graph

    // device
    DeviceBuffer arena_;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr;
    float* grs_ = nullptr;                                                              // the hyper-connection
                                                                                        // reads' scratch (zeroed
                                                                                        // with the arena)
    uint8_t* xq_ = nullptr;                                                             // T columns of q8_1
    uint8_t* xil_ = nullptr;                                                            // their interleaved
                                                                                        // copy (2+ tokens)
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;   // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *hit_out_ = nullptr;
    int32_t* ids_ = nullptr;
    unsigned* ring_count_ = nullptr;   // verify_router's block counters: the layer's, the prediction's
    float* plogits_ = nullptr;         // the predictions' logits, by layer parity
    float* pw_ = nullptr;              // the next layer's router (prediction)
    int32_t* pids_ = nullptr;
    float* pmixed_ = nullptr;                  // its input: the next layer's FFN read, estimated
    float* gate_ema_ = nullptr;                // [layer][hc][n_embd]: the FFN reads' gates, averaged
    float* pbias_ = nullptr;                   // [layer][n_expert]: the predictions' logit bias
    int32_t* plan_ = nullptr;                  // device copies of the PCIe share's plan blocks
    int32_t* dplan_ = nullptr;                 // the main GPU's hit plans, decided on the device
    int32_t* res_ = nullptr;                   // the residency snapshot, copied as a window starts
    unsigned long long* slot_ptr_ = nullptr;   // each VRAM slot's address
    uint8_t* staging_ = nullptr;               // VRAM slots for the PCIe share of the misses (stages_pcie)
    static constexpr int64_t kStagingBlobs = 16;
    uint8_t* nat_xq_ = nullptr;   // q8_1 activations for a native pack's grouped experts
    DeviceBuffer xk_dev_;         // --expert-math exact: the window's Q8_K rows for the hits (their own allocation)
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_logits_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;      ///< argmax_rows' partials and counters
    uint8_t* sample_scratch_ = nullptr;   ///< sample_tokens' split lists (null: a vocabulary it does not split)
    int32_t* one_ = nullptr;              ///< device {1}: the n_keep of a one-token window, which commits itself
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;   // T * NG_HIST * NG_HC_DIM
    // the PLE block's projections (keys T * NG_HC_DIM, values T * n_embd) and the rest of the block's rows
    float *ple_key_ = nullptr, *ple_val_ = nullptr, *ple_nkey_ = nullptr, *ple_norm_ = nullptr, *ple_gated_ = nullptr;
    float* ple_gate_ = nullptr;
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;

    // --window-profile (set_profile): its stamps and sums (verify.cpp), made at the first capture
    class WindowProfile;
    bool profile_ = false;
    std::unique_ptr<WindowProfile> prof_;
};

}   // namespace lamina::core
