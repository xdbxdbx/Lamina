// src/program/serve_loop.hpp - Flash-Next's persistent engine (--serve, ServeLoop): on the engine the start left
// (FlashEngine), requests arrive one per line on stdin or lamina's in-process channels, each a prompt through the
// batched prompt path and verify windows, its tokens written as they are decoded (serve_loop.cpp).
#pragma once

#include "decode_round.hpp"
#include "device_owners.hpp"
#include "draft_dump.hpp"
#include "flash_engine.hpp"
#include "kv_grow.hpp"
#include "prompt_buffers.hpp"
#include "prompt_path.hpp"

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/platform/vram_budget.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/prompt_plan.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// The protocol, on stdin (or lamina's channels): a request a line,
///
///     GEN <max_new> <id,id,...>
///
/// and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
///
///     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> ... (serve_io.hpp's print_done)
///
/// (`ERR <message>` instead when a request cannot run; `QUIT` ends the loop).  A request continues from the longest
/// prefix the prompt cache holds, or from an empty sequence: the rest of its prompt goes through the batched prompt
/// path, its last tokens through verify windows.  Decoding is greedy unless the request's keys sample.
///
/// SESSIONS (--batch N): the engine holds N sessions total (session 0 = `ss`, owner -1; session k = `lanes[k - 1]`,
/// owner k - 1).  `INFO batch_slots=N slot_cache=1` is emitted before READY.  `BGEN <slot> ...` / `BGENI <slot> ...`
/// map strictly 1:1 to session `slot`: its prompt is read in session `slot` through its first window (`T`, then DONE),
/// then `BADM <slot> 1` (0: it ended there), and session `slot` decodes on as a lane beside the others in shared
/// verify windows (`Verifier::run_lanes`): `BT <slot> <id>` lines until `BDONE <slot> <produced> <finish> <ms>`.
/// `BSTOP <slot>` is processed in queue order and ends session `slot` immediately (`lane_end`).
///
/// THE K/V POOL (the elastic K/V with lanes): each session's K/V grows with its own conversation, up to the context,
/// all of them inside one bound (KvGrow).  Where it is full, idle conversations park temporarily in RAM/SSD (falling
/// back to drop) and shrink, oldest first (kv_pool.hpp); a prompt it still cannot back is refused with
/// `ERR kv_pool_full: ...`; a window it cannot back ends that request alone with finish `pool` (and returns `spare_`
/// chunks to the expert cache).
class ServeLoop {
public:
    explicit ServeLoop(FlashEngine& engine) : eng(engine) {}
    ServeLoop(const ServeLoop&) = delete;
    ServeLoop& operator=(const ServeLoop&) = delete;
    /// Until QUIT, Ctrl+C or the input's end: 0, or the run's exit code (its words said)
    int run();

private:
    using Clock = std::chrono::steady_clock;
    using TierSlot = FlashEngine::TierSlot;

    /// One request, from its line to its DONE
    struct Request {
        explicit Request(ServeLoop& s);
        bool admit = false;           // BGEN / BGENI: admitted into session `slot` after its first window
        bool go = false;              // BADM 1: continue decoding in its lane
        bool pool_dry = false;        // the K/V pool or VRAM could not back a window (finish `pool`)
        int slot = -1;                // BGEN's slot (strictly 1:1 with session `slot`)
        int sess = 0;                 // target session index
        long long max_new = 0;
        double spec_min_p = 0;        // spec_min_p=: this request's draft floor
        std::vector<int32_t> score;   // score=ID:ID:...: see the first window
        std::vector<int64_t> ids;
        int64_t n = 0;
        int hist_n = 0;               // the penalties' history (kPenaltyWindow at most)
        lamina::kernels::SamplerParams sp{};
        Clock::time_point r0{};       // the request's start
        bool track = false;           // the prompt cache is on
        int64_t reuse = 0;            // the cells it continues from
        DecodeRound dr;               // the feed's windows too
        std::vector<float> dprob;     // the drafts' probabilities (the draft dump's)
        PromptPlan plan;              // the prompt's parts (prompt_plan.hpp)
        int64_t batched_end = 0;      // the batched part's end (a run cut short moves it)
        /// A window whose logits held a NaN or an infinity (upstream #879): nothing of it is used, the request
        /// ends with the finish "nonfinite", and the next one starts from an empty sequence.
        int64_t poison_at = -1;
        int64_t merge_from = 0;       // the first decode window's first position: [merge_from, n) are prompt tokens
        double prompt_ms = 0;
        const char* finish = proto::kFinishLength;
        Clock::time_point d0{};       // the decode's start
        int64_t draft_offered = 0, draft_accepted = 0;
        // the routed entries of the decode a GPU's VRAM held, all of them, and those read over PCIe: the counts before
        int64_t hits0 = 0, look0 = 0, pcie0 = 0;
    };
    /// One active lane (session `s` == HTTP slot `s`)
    struct LaneRun {
        bool active = false;
        int slot = -1;
        int64_t p = 0;
        int32_t x = 0;
        std::vector<int32_t> drafts;
        int kept = 0;
        int64_t produced = 0;
        int64_t max_new = 0;
        int64_t offered = 0, accepted = 0;
        lamina::kernels::SamplerParams sp{};
        int hist_n = 0;
        float min_p = 0.0f;
        std::vector<int32_t> consumed;
        Clock::time_point t0{};
    };
    /// Tracks time spent reading a prompt chunk to pace concurrent lane windows (`--batch-read-share`).
    struct ReadShare {
        double last_read_ms = 0.0;
        double lanes_ms(double share) const {
            if (share <= 0.0 || last_read_ms <= 0.0) return 0.0;
            const double clamped = share < 0.95 ? share : 0.95;
            return last_read_ms * (clamped / (1.0 - clamped));
        }
    };
    /// The expert tiers' counters over a request, as a TIERS line before its DONE (whose positional fields are
    /// upstream's protocol): the moves of every GPU's adaptive tier, the GPU tiers' work and prefetch (the first
    /// tier's fields are named second_*, the next ones' third_* and fourth_*; second_cpu_layers counts the layers
    /// the CPU took all the tiers' shares of).
    struct TierCounters {
        int64_t main_swaps, main_fills, main_dropped, cpu_layers;
        struct Gpu {
            int64_t entries, experts, layers, swaps, fills, dropped, prefetched, prefetch_used;
            int64_t rounds, rounds_asleep, sleeps;   // a card's sleep=
            double us_awake, us_asleep;              // its measure, summed over the rounds awake and asleep
        } gpu[lamina::core::kMaxGpuTiers];
    };

    int n_sessions() const { return 1 + (int) eng.lanes.size(); }
    int n_lanes() const { return n_sessions() > 1 ? n_sessions() : 0; }
    lamina::core::SessionState& session(int s) { return s == 0 ? ss : eng.lanes[(size_t) s - 1]->ss; }
    lamina::core::MtpDrafter& mtp_of(int s) { return s == 0 ? mtp : *eng.lanes[(size_t) s - 1]->mtp; }
    const int32_t* positions(int s) const {
        return s == 0 ? nullptr : eng.lanes[(size_t) s - 1]->positions.as<int32_t>();
    }
    std::vector<lamina::core::QsaState*> kv_states_of(int s);
    bool loans_out() const { return prompt_loan || enc_loan.cache != nullptr; }
    uint64_t busy() const;
    bool lanes_active() const;
    int lanes_beside_read(uint64_t keep);
    void poll_bstop();
    bool lane_stop_now(int slot);
    bool lane_end(int lane, const char* finish);
    void to_lane(Request& rq);
    int lane_window(uint64_t hold);
    bool give_way(int self, int64_t need, uint64_t keep);
    void pool_full(int64_t n);
    bool upload_positions(int s);

    int start();   ///< up to READY: the prompt path, the elastic K/V, the verifier, the prompt cache, the input, the
                   ///< warm-up, the windows' graphs, INFO
    bool loan_line(const std::string& line);   ///< LEND / UNLEND, the image encoder's loan: true when the line is one
    int request(const std::string& line);      ///< a GEN/GENI/BGEN/BGENI line, then its steps: 0, or exit code
    int prompt_part(Request& rq);              ///< the prompt's batched part, the checkpoints on the way
    int feed_prompt(Request& rq);              ///< the rest of the prompt through verify windows, checkpoints
    int decode(Request& rq);                   ///< the verify windows
    void answer(Request& rq);                  ///< TIERS, CACHE and DONE, then the loop's work between requests
    void report(const std::string& e);         ///< a failed request: said, then ERR (the engine exits after it)
    /// --expert-profile-save: the counted routing blended with the profile the engine started from
    /// (blend_learned_profile), written through <P>.tmp
    void save_profile(const char* why);
    void print_cache();   ///< the CACHE line (the server's Conversation cache card): at READY, then before each DONE
    /// The lent slots' refill the last answer did not finish, a batch at a time while no request waits.
    void finish_refill();
    void replan();   ///< --arena-place: the swaps for the residency the tiers left, planned once its refill is in
    /// Periodic maintenance while idle or between lane bursts (profile save timer; arena replan/swaps when idle).
    void idle_maintenance(bool allow_disk);
    bool next_line(std::string& out);   ///< the next request's line, maintenance and disk spill/promotion first
    void pp_line(int64_t done);
    void tr(const char* what, long long a = -1, long long b = -1);
    /// Every tier's queued moves given up or, their residents gone, sent, landed and admitted: no copy may still land
    /// in a slot the prompt path borrows
    void land_moves();
    void lead_tick(double all);   ///< `all`: the share of the part read
    TierCounters tier_counters();
    bool enc_unlend(std::string& why);
    /// Windows' VRAM budget for the main GPU, before a request and each verify window: the elastic K/V's slots give
    /// VRAM back while it is short and take it back once it has room (KvGrow::give_vram, VramPolicy).  `settle`: the
    /// card idle until now (VramBudget::read_settled); `may_take` false while a loan is out (a take's refill would
    /// place experts the loan's slots get back).  False: a CUDA failure left the tier half-changed (`err` says it).
    bool vram_check(std::string& err, bool settle = false, bool may_take = true);

    FlashEngine& eng;
    // what the loop reads of the start
    const Options& o = eng.o;
    Resolved& rv = eng.rv;
    std::string& err = eng.err;
    lamina::kernels::cpu::ExpertLayout& xlay = eng.xlay;
    MropeTables& mrope = eng.mrope;
    std::vector<int32_t>& mrope_host = eng.mrope_host;
    const lamina::core::ModelGeometry& g = eng.g;
    lamina::core::SessionState& ss = eng.ss;
    void*& main_cs = eng.main_cs;
    lamina::kernels::PleTable& ple_table = eng.ple_table;
    std::vector<std::pair<int32_t, int32_t>>& pin1 = eng.pin1;
    lamina::core::ArenaExpertSource& arena_src = eng.arena_src;
    lamina::core::ExpertSource*& srcp = eng.srcp;
    lamina::core::MtpDrafter& mtp = eng.mtp;
    lamina::core::DFlashDrafter& dflash = eng.dflash;
    lamina::kernels::cpu::ExpertPool& pool = *eng.pool;
    int64_t& n_vocab = eng.n_vocab;
    lamina::core::ExpertCache& xcache = eng.xcache;
    std::vector<std::pair<int32_t, int32_t>>& profile = eng.profile;
    Drive& drive = eng.drive;
    std::vector<int32_t>& host_res = eng.host_res;
    int32_t*& d_res = eng.d_res;
    lamina::core::TokenHits& thits = eng.thits;
    lamina::core::AdaptiveTier& tier = eng.tier;
    std::array<TierSlot, lamina::core::kMaxGpuTiers>& tiers = eng.tiers;
    std::array<std::vector<std::pair<int32_t, int32_t>>, lamina::core::kMaxGpuTiers>& work_pins = eng.work_pins;
    lamina::core::GpuClocks& clocks = eng.clocks;
    int& n_tiers = eng.n_tiers;
    std::vector<int32_t>& profile_rank = eng.profile_rank;

    // the session's, in the order the loop makes them
    /// without a drafter (said at its place in the start) the windows hold the last token alone, or prompt lookup's
    /// drafts: the same tokens, a window each
    lamina::core::Drafter* drafter = nullptr;
    bool use_mtp = false;      // the drafter is the MTP draft layer (its K/V the prompt cache's, the draft dump)
    bool use_dflash = false;   // a DFlash2 block drafter (single-stream only, --batch <= 1)
    PromptPath pp;
    lamina::prefill::Prefill& prefill = pp.prefill;
    lamina::prefill::ExpertRunner& offload = pp.offload;
    lamina::prefill::PromptSplit& psplit = pp.split;
    PromptBuffers& pbuf = pp.buf;
    DraftDump ddump;   // --dump-draft-data: every prompt position from the batched path, its final rows there
    KvGrow kvg;        // the elastic K/V (--kv-grow, kv_grow.hpp)
    lamina::platform::VramBudget vram;          // Windows' report of the main GPU's budget (none elsewhere: vram_check)
    lamina::platform::VramPolicy vram_policy;   // what to give and take back for it
    bool vram_floor_said = false;               // the cache at its floor, said once until it takes VRAM back
    lamina::core::Verifier ver;
    /// #477 --expert-profile-save: the routing counted since the start (the verify windows' entries, and each
    /// prompt's as the tiers take it: kPromptUsage a layer), saved as a profile.  Off: nothing is counted or written.
    std::vector<double> prompt_heat;
    Clock::time_point profile_saved_at{};
    bool profile_dirty = false;                        // a request ran since the last save
    std::optional<lamina::core::PromptCache> pcache;   // the prompt cache (lamina/core/prompt_cache.hpp)
    /// stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    /// away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.  Ctrl+C in the
    /// console ends the engine as QUIT does, before any request queued: the running one stops at its next chunk or
    /// window, then the exit work runs (the learned profile).  In-process the host handles it.
    const ServeIo& io = serve_io();
    std::optional<ServeInput> in;
    /// --arena-place: after a request, the arena's swaps for the residency the tiers left, a slice at a time while
    /// no request waits (the GPUs' copies from the arena are done first: nothing reads it meanwhile)
    bool replace = false, replan_due = false;
    size_t replace_left = 0, replace_planned = 0;
    Clock::time_point replace_t0{};
    /// PP <done> <total> <ms> <tok/s>: the prompt's progress, one line per chunk (the server's progress and
    /// keep-alives); `pp_at` is where the running segment starts, `pp_total` 0 outside a prompt
    int64_t pp_from = 0, pp_at = 0, pp_total = 0;
    Clock::time_point pp_t0{};
    bool trace = false;   // LAMINA_TRACE=1: one stderr line per step of a request (the log shows where it stops)
    Clock::time_point trace_t0{};
    /// --second-gpu-clocks: held from the batched part's last chunk on (a chunk takes seconds, a lock half of one);
    /// `hold_from` is where that chunk starts, `pp_chunks` the chunks begun since `pp_at`.  With
    /// --second-gpu-clocks-lead they are asked for that long before the part's end instead: the time since the
    /// part's first layer over the share of its layer-tokens queued tells how far the end is, on the path that
    /// ends the part (the main GPU's, or with --prompt-split the last stage's, on its thread).  And until
    /// --second-gpu-clocks-hold after a request.
    int64_t hold_from = 0, pp_chunk = 1, pp_chunks = 0;
    std::atomic<bool> lead_on{false};
    bool lead_split = false;
    int64_t lead_from = 0, lead_seg = 0, lead_total = 1;
    Clock::time_point lead_t0{};
    /// the penalty-history buffer: one row per window row (`penalty_rows`), allocated once for the widest window
    lamina::core::DeviceBuffer hist_buf;
    lamina::core::Mapped<int32_t> hist_rows;   // the windows' penalty rows, written here (Verifier::set_history)
    int32_t* d_hist = nullptr;
    lamina::program::BiasRow bias_row;   // a request's logit_bias, the row the verifier's sampling adds
    int64_t rounds = 0;
    const int W = o.max_window();   // the widest window: the draft layer's, prompt lookup's or the lanes'
    /// prompt lookup: the text so far, kept across requests (a conversation's next request shares its prefix)
    std::optional<lamina::spec::SuffixDrafter> lookup;
    std::vector<int32_t> ids32;
    /// Per session: its previous request's prompt and pictures (prompt_plan.hpp's `fork`).
    std::vector<std::vector<int64_t>> prev_prompt;
    std::vector<std::vector<lamina::core::ImgKey>> prev_imgs;
    /// Per session: whether its positions table holds the identity, and whether the prompt path's later stages' do.
    std::vector<char> pos_identity;
    bool stage_identity = true;
    std::vector<float> img_rows;
    std::vector<const float*> row_ptr;
    std::vector<lamina::core::ImgKey> req_imgs;
    TierCounters req_tiers{};
    /// Multi-lane state (slot k == session k)
    std::vector<LaneRun> lanes;
    std::vector<int32_t> lane_tok, lane_out;
    long long lane_turn = 0;
    bool prompt_loan = false;
    ReadShare read_share;
    /// The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
    /// server has it borrow (its "vision" section's "lend"): for a new picture it asks for a GPU's last cache
    /// slots, as a prompt's buffers take them, loads its weights there, encodes and gives them back, all between
    /// two requests.  LEND <device> <bytes> -> LENT <address> <bytes> <slots> <experts out> or ERR; UNLEND ->
    /// UNLENT, the slots' experts copied in again from the arena.
    SlotLoan enc_loan;
};

}   // namespace lamina::program
