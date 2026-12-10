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
/// LANES (--batch N): `INFO batch_slots=N slot_cache=1` before READY, and `BGEN <slot> ...` / `BGENI <slot> ...`
/// admit a request into a lane (serve_protocol.hpp): its prompt is read as a GEN's, in this session, through its first
/// window (`T`, then DONE), then the session's state moves into a lane, `BADM <slot> 1` (0: it ended there), and the
/// lane decodes beside the others, one verify window for all of them (Verifier::run_lanes): `BT <slot> <id>` lines to
/// its `BDONE <slot> <produced> <finish> <ms>`; `BSTOP <slot>` ends it at its next window.  The lanes decode between a
/// prompt's chunks and between a GEN's windows; a lane is an engine session, the server's slot its name for it.
///
/// THE K/V POOL (the elastic K/V with lanes): each session's K/V grows with its own conversation, all of them inside
/// one bound (KvGrow).  Where it is full, idle conversations give way first (kv_pool.hpp); a prompt it still cannot
/// back is refused, `ERR kv_pool_full: ...` and nothing else; a window it cannot back ends that request alone, with the
/// finish `pool` (DONE's, or the lane's BDONE), its K/V back to the others.
///
/// The members are the session's, kept across requests, each declared where the loop makes it (and given back in
/// reverse); the prompt cache, the input and prompt lookup, whose constructors work, are optionals made where they
/// were.  A request's state is a Request its steps share.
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
        long long max_new = 0;
        double spec_min_p = 0;        // spec_min_p=: this request's draft floor
        std::vector<int32_t> score;   // score=ID:ID:...: see the first window
        std::vector<int64_t> ids;
        int64_t n = 0;
        int hist_n = 0;             // the penalties' history (kPenaltyWindow at most)
        Clock::time_point r0{};     // the request's start
        bool track = false;         // the prompt cache is on
        int64_t reuse = 0;          // the cells it continues from
        DecodeRound dr;             // the feed's windows too
        std::vector<float> dprob;   // the drafts' probabilities (the draft dump's)
        PromptPlan plan;            // the prompt's parts (prompt_plan.hpp)
        int64_t batched_end = 0;    // the batched part's end (a run cut short moves it)
        /// A window whose logits held a NaN or an infinity (upstream #879): nothing of it is used, the request
        /// ends with the finish "nonfinite", and the next one starts from an empty sequence.
        int64_t poison_at = -1;
        int64_t merge_from = 0;   // the first decode window's first position: [merge_from, n) are prompt tokens
        double prompt_ms = 0;
        const char* finish = proto::kFinishLength;
        Clock::time_point d0{};   // the decode's start
        int64_t draft_offered = 0, draft_accepted = 0;
        // the routed entries of the decode a GPU's VRAM held, all of them, and those read over PCIe: the counts before
        int64_t hits0 = 0, look0 = 0, pcie0 = 0;
        // a BGEN's: the slot, the lane it takes, the sampler it decodes with there; `go`: its first window left it
        // going
        bool admit = false, go = false;
        int slot = -1, lane = -1;
        bool pool_dry = false;   // the K/V pool could not back its next window: it ends with the finish "pool"
        lamina::kernels::SamplerParams sp{};
    };
    /// A lane (--batch): the session it decodes in is the engine's (FlashEngine::Lane); this is its request's state
    struct LaneRun {
        bool active = false, stop = false;
        int slot = -1;   // the server's name for it while it decodes
        int64_t p = 0;   // the next window's first position
        int32_t x = 0;   // ... and token (emitted, not read yet)
        std::vector<int32_t> drafts;
        int kept = 0;   // the drafts the next window verifies
        long long produced = 0, max_new = 0, offered = 0, accepted = 0;
        lamina::kernels::SamplerParams sp{};
        int hist_n = 0;
        float min_p = 0;
        std::vector<int32_t> consumed;   // what its state has read (the penalties' history)
        std::vector<int64_t> held;       // the tokens whose cells its session holds (cell i: held[i])
        bool pictures = false;           // ... among them a picture's (its next request reads them again)
        unsigned long long used = 0;     // when it last decoded (the LRU pick)
        Clock::time_point t0{};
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

    int start();   ///< up to READY: the prompt path, the elastic K/V, the verifier, the prompt cache, the input, the
                   ///< warm-up, the windows' graphs, INFO
    bool loan_line(const std::string& line);   ///< LEND / UNLEND, the image encoder's loan: true when the line is one
    int request(const std::string& line);      ///< a GEN / GENI line, then its steps: 0, or the run's exit code
    int prompt_part(Request& rq);              ///< the prompt's batched part, the checkpoints on the way
    int feed_prompt(Request& rq);        ///< the rest of the prompt through verify windows, the turn's checkpoints
    int decode(Request& rq);             ///< the verify windows
    void answer(Request& rq);            ///< TIERS, CACHE and DONE, then the loop's work between requests
    void report(const std::string& e);   ///< a failed request: said, then ERR (the engine exits after it)
    /// --expert-profile-save: the counted routing blended with the profile the engine started from
    /// (blend_learned_profile), written through <P>.tmp
    void save_profile(const char* why);
    void print_cache();   ///< the CACHE line (the server's Conversation cache card): at READY, then before each DONE
    void replan();        ///< --arena-place: the swaps for the residency the tiers left, planned after a request
    bool next_line(std::string& out);   ///< the next request's line, the arena's swaps and the profile's save first
    void pp_line(int64_t done);
    void tr(const char* what, long long a = -1, long long b = -1);
    /// Every tier's queued moves sent, landed and admitted: no copy may still land in a slot the prompt path borrows
    void land_moves();
    void lead_tick(double all);   ///< `all`: the share of the part read
    TierCounters tier_counters();
    bool enc_unlend(std::string& why);
    // ---- lanes
    int n_lanes() const { return (int) eng.lanes.size(); }
    bool lanes_active() const;
    /// One window over the lanes that decode (lane_plan.hpp's rows): their tokens out, their ends said.  0, or the
    /// run's exit code (its words said: the verifier failed)
    int lane_window();
    /// BSTOP lines queued (applied: the lanes end at their next window)
    void poll_bstop();
    void lane_stop(int slot);
    /// A lane's end: BDONE, the lane free (its session keeps the conversation for a later request)
    void lane_end(int lane, const char* finish);
    // ---- the K/V pool (KvGrow's bound): who holds it, who gives way
    /// KvGrow's make_room: `need` chunks given by the holders other than `self` that may give (kv_pool.hpp's rule);
    /// false, nothing given: they cannot cover it
    bool give_way(int self, int64_t need);
    /// An idle lane's conversation gives way: dropped (Strata's rule), the lane left at its least
    void lane_gives_way(int lane);
    /// The elastic states of sessions `a` and `b` (-1: this session), one by one: each QSA layer with the other's same
    /// layer, and the drafters' states where both draft
    using StatePairs = std::vector<std::pair<const lamina::core::QsaState*, const lamina::core::QsaState*>>;
    StatePairs state_pairs(int a, int b);
    /// A conversation from session `from` into session `to` (-1: this session) with its K/V's chunks, nothing copied
    /// but the state that is not cells (session_copy_state, the drafters' indexer); `to`'s chunks go to `from`.
    /// false: a trade or a copy failed (the sessions' K/V no longer what they say)
    bool move_in(int from, int to);
    /// move_in's copy of the state that is not cells.  false: a copy failed
    bool move_state(int from, int to);
    /// Whether this request may continue a lane's conversation in this session: lanes, a text request, and drafters
    /// in the lanes wherever this session drafts (their K/V comes along)
    bool hands_back() const { return n_lanes() > 1 && req_imgs.empty() && (!use_mtp || eng.lanes[0]->mtp != nullptr); }
    /// Before a request's room: an idle lane's conversation it continues comes back into this session with its K/V
    /// where the pool cannot hold it twice (Strata's), the cache told this session holds it.  0, or the run's exit code
    /// (said)
    int lane_back(Request& rq);
    /// `ERR kv_pool_full: ...` for a prompt of `n` tokens the pool cannot back
    void pool_full(int64_t n);
    /// What this session is doing, for the pool: a request's admission or its reading and decoding (it gives nothing),
    /// between requests (its cells past its conversation give way too)
    enum class Session { Busy, Admitting, Idle };
    Session ss_now = Session::Idle;
    unsigned long long ss_used = 0;   // when its last request ended (the pool's LRU, beside the lanes')
    std::vector<bool> lane_kept;      // a request's admission: the lanes it may continue from (they do not give way)
    /// A lane's held tokens that start `ids` (fewer than its count), else 0
    int64_t lane_match(int lane, const std::vector<int64_t>& ids) const;
    /// The lane a request's conversation continues from, copied into this session (begin()'s `reuse` raised to
    /// what it holds); false: a copy failed (said)
    bool take_lane(int lane, Request& rq);
    /// After a BGEN's first window: this session's state into its lane, which decodes from there: 1; 0, the request
    /// ends there (said; the pool too full: its finish "pool"); -1, the engine stops (said: its K/V may be lost)
    int give_lane(Request& rq);
    /// Whether the prompt path holds its loans, or the image encoder one: the lanes' windows then leave the adaptive
    /// tiers alone (no move may land in a lent slot)
    bool loans_out() const { return prompt_loan || enc_loan.cache != nullptr; }
    bool prompt_loan = false;
    std::vector<LaneRun> lanes;
    std::vector<int> slot_lane;   // the server's slot -> the lane decoding it, -1
    long long lane_turn = 0;
    unsigned long long lane_clock = 0;
    std::vector<int32_t> lane_tok, lane_out;   // a lane window's rows and picks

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
    /// without the draft layer (said at its place in the start) the windows hold the last token alone, or prompt
    /// lookup's drafts: the same tokens, a window each
    bool use_mtp = false;
    PromptPath pp;
    lamina::prefill::Prefill& prefill = pp.prefill;
    lamina::prefill::ExpertRunner& offload = pp.offload;
    lamina::prefill::PromptSplit& psplit = pp.split;
    PromptBuffers& pbuf = pp.buf;
    DraftDump ddump;   // --dump-draft-data: every prompt position from the batched path, its final rows there
    KvGrow kvg;        // the elastic K/V (--kv-grow, kv_grow.hpp)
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
    bool replace = false;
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
    const int W = o.max_window();   // the widest window: the draft layer's, or prompt lookup's
    /// prompt lookup: the text so far, kept across requests (a conversation's next request shares its prefix)
    std::optional<lamina::spec::SuffixDrafter> lookup;
    std::vector<int32_t> ids32;
    /// The previous request's prompt and its pictures: where a new one leaves it, it gets a checkpoint
    /// (prompt_plan.hpp's `fork`).
    std::vector<int64_t> prev_prompt;
    std::vector<lamina::core::ImgKey> prev_imgs;
    /// The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
    /// or more of the image encoder's records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
    /// order, or a list of such files (read_vision_records); each image's rows go to its run of <|image_pad|> tokens
    /// (a video's group: of <|video_pad|> tokens), whose M-RoPE positions are mtmd's: t = p, h = p + y, w = p + x,
    /// and the text after the image continues at p + max(nx, ny) (the pads: the model's ChatTokens).
    bool mrope_identity = true;
    std::vector<float> img_rows;
    std::vector<const float*> row_ptr;
    std::vector<lamina::core::ImgKey> req_imgs;
    TierCounters req_tiers{};
    /// The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
    /// server has it borrow (its "vision" section's "lend"): for a new picture it asks for a GPU's last cache
    /// slots, as a prompt's buffers take them, loads its weights there, encodes and gives them back, all between
    /// two requests.  LEND <device> <bytes> -> LENT <address> <bytes> <slots> <experts out> or ERR; UNLEND ->
    /// UNLENT, the slots' experts copied in again from the arena.
    SlotLoan enc_loan;
};

}   // namespace lamina::program
