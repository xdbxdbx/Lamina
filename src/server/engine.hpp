// src/server/engine.hpp - the engine as the server sees it (LaminaEngine and MockEngine).
//
// LaminaEngine runs the engine (lamina::program::run) on a thread of this process and speaks its --serve line
// protocol through in-process channels: GEN / GENI requests (sampling keys between max_new and the ids), STOP, QUIT,
// and LEND / UNLEND (VRAM of the engine's for the image encoder: LENT, UNLENT; between requests, and with batch
// slots beside the requests that decode);
// T tokens, PP prompt progress, LP / TIERS notes, DONE figures, ERR, READY and INFO. A request runs through generate(),
// whose callbacks take each token and the heartbeats; a callback that returns false ends the request (STOP, then
// the rest of it is read to its DONE).
#pragma once

#include "config.hpp"
#include "fifo.hpp"
#include "json.hpp"
#include "process.hpp"
#include "sync.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace lamina {

/// A batch slot's state in slots_view(), the Monitor's live.slots and /metrics' lamina:live_slots
inline constexpr const char* kSlotIdle = "idle";
inline constexpr const char* kSlotReading = "reading";
inline constexpr const char* kSlotDecoding = "decoding";

/// What the engine does, the Monitor's live.state and /metrics' lamina:live_state
enum class LiveState { kUnloaded, kIdle, kReading, kGenerating };
inline constexpr LiveState kLiveStates[] = {LiveState::kUnloaded, LiveState::kIdle, LiveState::kReading,
                                            LiveState::kGenerating};
inline const char* live_state_name(LiveState s) {
    switch (s) {
        case LiveState::kUnloaded: return "unloaded";
        case LiveState::kIdle: return "idle";
        case LiveState::kReading: return "reading";
        case LiveState::kGenerating: break;
    }
    return "generating";
}

// The adapter's waits on the engine's lines
inline constexpr double kBeatS = 10.0;   ///< a request's heartbeat while the engine is silent, as its own wait's
inline constexpr double kPollS = 0.5;    ///< the control lines and a request's cancel, looked at this often
inline constexpr double kPopSliceS = 1.0, kPopFloorS = 0.1;   ///< a long wait for a line in slices of 0.1-1 s

/// A decode rate is taken over a span of this many seconds at least (at the first token it is no rate yet)...
inline constexpr double kRateFloorS = 0.25;
/// ...and over the last this many seconds where the request's token times reach that far
inline constexpr double kRateWindowS = 2.0;

/// A request's figures, as its DONE line (BDONE with batch slots) and the notes before it gave them: every field
/// unset where the line said nothing of it (an older engine's shorter line, BDONE's few fields, no DONE yet)
struct DoneFigures {
    std::optional<int64_t> generated, prompt_tokens;
    std::optional<double> prompt_ms, decode_ms;
    std::string finish;   ///< the finish word (serve_protocol.hpp's), "" before one came
    std::optional<int64_t> drafts_accepted, drafts_offered, reused;   ///< the speculative drafts, the reused prompt
    std::optional<int64_t> hits, lookups;           ///< the expert caches' hits, of every routed (token, expert) entry
    std::optional<int64_t> ram_blobs, file_blobs;   ///< the experts read from RAM and the file
    std::optional<double> file_mb;
    std::optional<int64_t> prompt_read;   ///< the prompt's tokens the engine read (a cancel's: in part)
    std::optional<int64_t> offloaded;     ///< of the lookups, those the GPU read over PCIe
    json scores = nullptr;                ///< LP's: a token's logprob by its id (null: no LP line)
    json expert_tiers = nullptr;          ///< TIERS' fields (null: no TIERS line)
};

/// a request waited longer than the queue's deadline for its first turn
struct QueueWaitExpired : std::runtime_error {
    QueueWaitExpired() : std::runtime_error("the inference queue wait deadline expired; retry later") {}
};
/// the client hung up while its request was prepared
struct ClientGone : std::runtime_error {
    ClientGone() : std::runtime_error("the client left") {}
};
/// the GPU is in use by another program: a 503 with Retry-After
inline constexpr int kGpuBusyRetryS = 15;    ///< a 503's Retry-After when the GPU is not ours (another program)
inline constexpr int kSlotsBusyRetryS = 5;   ///< and when the engine's batch slots are not free
inline constexpr int kKvPoolRetryS = 10;     ///< and when its K/V pool cannot back the prompt (kv_pool_full)
struct GpuBusy : std::runtime_error {
    GpuBusy(const std::string& m, int retry, std::string error_code = {})
        : std::runtime_error(m), retry_after(retry), code(std::move(error_code)) {}
    int retry_after;
    std::string code;   ///< the error's code in the answer, where it has one (kv_pool_full, kv_no_vram)
};

/// the engine did not end when it was asked to (an unload or a restart): it keeps its GPU and RAM
struct EngineStuck : std::runtime_error {
    using std::runtime_error::runtime_error;
};
/// the engine ended in the middle of a request, or is unavailable (by default: this request was not sent)
struct EngineDied : std::runtime_error {
    using std::runtime_error::runtime_error;
    EngineDied() : std::runtime_error("the engine is unavailable; this request was not sent") {}
};
/// the engine said nothing for too long, or did not finish after a STOP: it was ended
struct EngineSilent : EngineDied {
    using EngineDied::EngineDied;
};
/// no request starts the engine again in this process (a CUDA fault lost a GPU's context): the server is restarted
struct EngineGivenUp : EngineDied {
    using EngineDied::EngineDied;
};
/// what a client is told of an engine that ended: what happened, and that the next request restarts it (not after
/// EngineGivenUp)
inline std::string died_text(const EngineDied& e) {
    return std::string(e.what()) + (dynamic_cast<const EngineGivenUp*>(&e) ? "" : "; the next request restarts it");
}
/// the engine is (re)starting and has not said READY yet: a 503
struct EngineStarting : std::runtime_error {
    using std::runtime_error::runtime_error;
};
/// the engine's logits became non-finite (#879)
struct EngineNonFinite : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
    EngineNonFinite() : std::invalid_argument("the engine's logits became non-finite (#879)") {}
};
/// the engine refused the request (its ERR line): a 400 with its words
struct EngineError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
/// Throws for an engine ERR line: maps a full K/V pool refusal (prefix kv_pool_full) to a retryable GpuBusy (slot
/// freed, nothing read), maps an out-of-VRAM K/V failure (kv_no_vram) to GpuBusy with that code, and maps everything
/// else to EngineError.
[[noreturn]] void throw_engine_err(const std::string& words);

/// what the engine held after the last text request: its prompt's length, and the prompt with every token it sent
struct Held {
    size_t prompt_len = 0;
    std::vector<int32_t> ids;
};

class Engine {
public:
    virtual ~Engine() = default;
    /// tokens one at a time through `on_token`; `on_beat` while the engine is quiet (every 10 s, and on each PP line);
    /// either returning false ends the request early. `embeddings`: GENI's file (empty: GEN).
    virtual void generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                          const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                          const std::function<bool()>& on_beat) = 0;
    virtual bool alive() { return true; }
    /// it was unloaded (and loads again on use)
    virtual bool unloaded() const { return false; }
    /// it starts again by itself after an unload or a death (the scripted engine does not)
    virtual bool auto_load() const { return false; }
    virtual void unload() {}
    virtual void load() {}
    virtual void close() {}
    /// `bytes` of the VRAM the engine holds on its CUDA device `device`, lent until unlend(): the address, with
    /// what it is in `why` (its expert cache's last slots, its prompt path's staging buffers, VRAM it leaves free),
    /// or null with why not (a cache or a card that cannot spare it).  One loan at a
    /// time: the caller holds the service's turn, which without batch slots also keeps requests away; with them
    /// the engine lends beside the requests that decode, once no prompt is being read, and holds a request sent
    /// meanwhile until unlend().
    virtual void* lend(int device, uint64_t bytes, std::string& why) {
        (void) device, (void) bytes;
        why = "this engine lends no VRAM";
        return nullptr;
    }
    virtual void unlend() {}
    virtual int64_t max_context() const { return max_context_; }
    virtual int64_t known_ctx() const { return known_ctx_; }
    virtual bool starting() const { return starting_.load(); }
    /// the requests that run at once (the engine's batch slots; 0: one at a time, behind the service's turn)
    virtual int batch() const { return batch_; }
    /// the engine's own words on why it ended
    virtual std::string death_note() { return ""; }
    /// why no engine may start again in this process (a CUDA fault), else ""
    virtual std::string given_up() { return ""; }
    /// the tokens this thread's request got from the engine after a STOP (the engine holds them)
    virtual std::vector<int32_t> drained_tokens() const { return drained; }

    /// the figures of this thread's request's last DONE (with batch slots each request has its own)
    virtual DoneFigures last_figures() const { return last; }
    /// DONE lines this thread's request read so far (a request's own came when this moved)
    virtual uint64_t done_count() const { return dones.load(); }
    /// --batch: each slot - kSlotIdle (the tokens it holds), kSlotReading or kSlotDecoding (null without batch slots)
    virtual json slots_view() { return nullptr; }
    /// --batch: the requests waiting for the control lines, and those waiting for a free slot (the two lines' lengths)
    virtual std::pair<int, int> admission() { return {0, 0}; }
    /// the Monitor's Conversation cache card: the running engine's last CACHE line and `active` (null: the cache is
    /// off, or no engine runs)
    virtual json cache_view() { return nullptr; }

    // what the last request left (read by its own thread after generate returns)
    DoneFigures last;   ///< the DONE line's figures (and its LP / TIERS notes)
    std::atomic<uint64_t> dones{0};
    std::optional<Held> held;       ///< after a text request that ended with DONE
    std::vector<int32_t> drained;   ///< the tokens the engine sent after a STOP (it holds them)
    /// the running request's prompt progress, from its PP and RESUME lines: its thread writes it while HTTP threads
    /// read it (/metrics, the keep-alives' prompt_progress), so a copy under a lock
    struct Progress {
        std::optional<std::pair<int64_t, int64_t>> read;   ///< (read, total) prompt tokens
        double ms = 0;                                     ///< the prompt's time so far
        double tok_s_mean = -1;                            ///< the engine's mean prompt rate (-1: none)
        int64_t reused = 0;                                ///< the prompt tokens it continues from
    };
    Progress progress() const {
        std::lock_guard<std::mutex> lk(progress_mu_);
        return progress_;
    }
    template <class F> void update_progress(F&& f) {
        std::lock_guard<std::mutex> lk(progress_mu_);
        f(progress_);
    }
    /// the INFO key=value facts (the Monitor), a copy: a start writes them while HTTP threads read
    json info() const {
        std::lock_guard<std::mutex> lk(info_mu_);
        return info_;
    }
    void set_info(json v) {
        std::lock_guard<std::mutex> lk(info_mu_);
        info_ = std::move(v);
    }
    std::atomic<double> silence_s{kEngineSilenceDefaultS};   ///< the config's engine_silence_s (0: wait for ever)
    /// the Settings view's engine_silence_s, for the requests from now on
    virtual void set_silence_s(double s) { silence_s = s; }
    std::string model_path;
    bool can_stop = true;

protected:
    int64_t max_context_ = 0, known_ctx_ = 0;
    std::set<int32_t> end_ids_;   // READY's eos=: the tokens an answer ends with (the batch slots read them)
    int32_t turn_id_ = -1;        // READY's turn=: a turn's first token, where the engine's turn checkpoint sits
    std::atomic<bool> starting_{false};
    int batch_ = 0;

private:
    mutable std::mutex progress_mu_;
    Progress progress_;
    mutable std::mutex info_mu_;
    json info_ = json::object();
};

/// the engine's main, run on the engine's thread with the line protocol's channels set (lamina::program::run; a test's
/// scripted engine)
using EngineRunner = std::function<int(int argc, char** argv)>;

class LaminaEngine : public Engine {
public:
    /// the engine's command line (without --serve), its log file (empty: none); starts it unless `lazy`; `runner`: the
    /// engine's main (none: lamina::program::run)
    LaminaEngine(std::vector<std::string> args, std::string log, bool lazy = false, EngineRunner runner = {});
    ~LaminaEngine() override;
    void generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                  const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                  const std::function<bool()>& on_beat) override;
    bool alive() override;
    void unload() override;
    void load() override;
    void close() override;
    void* lend(int device, uint64_t bytes, std::string& why) override;
    void unlend() override;
    bool unloaded() const override { return unloaded_; }
    bool auto_load() const override { return true; }
    /// the engine's own words on why it ended (its log's tail)
    std::string death_note() override;
    std::string given_up() override;
    static std::string sampling_keys(const json& sampling);
    /// the scheduler's own keys in a request's sampling, for sampling_keys: the pictures' keys (#2228), the LoRA
    /// adapters' scales and the chat route's logit_bias as it normalized it ({"<id>": bias})
    static constexpr const char* kImgKeysKey = "lamina_img_keys";
    static constexpr const char* kLoraKey = "lamina_lora";
    static constexpr const char* kBiasKey = "lamina_logit_bias";
    /// an OpenAI request's validated target slot index (0..batch()-1); absent or < 0 means auto-pick
    static constexpr const char* kSlotKey = "lamina_id_slot";
    /// logit_bias's range; its least bans the token (OpenAI's meaning), the engine's -inf
    static constexpr double kBiasMax = 100.0;
    /// the engine's start: READY within this many seconds (0: no limit)
    static double ready_timeout_s;
    DoneFigures last_figures() const override;
    uint64_t done_count() const override;
    json slots_view() override;
    std::pair<int, int> admission() override;
    json cache_view() override;

protected:
    // ---- --batch: a request's waits for the control lines and a slot, in their lines' order (engine_batch.cpp; the
    // tests drive them without an engine's requests)
    /// a batch slot claimed: its number, and the engine run it is of (a restart's slots are new ones)
    struct SlotClaim {
        int slot;
        int run;
    };
    /// the control lines (one prompt read or admission at a time) into `ctl`, with heartbeats; false: the client left
    /// (or `beat` said so). `re_admission`: a request that had them before (admit_tier ranks it behind the first asks).
    /// An engine restarting as the lines come keeps them, and the request its place, until it is up; EngineDied when
    /// nobody starts it, QueueWaitExpired at the request's queue deadline
    bool take_control(Cancel& cancel, size_t plen, Hold& ctl, bool re_admission, const std::function<bool()>& beat);
    /// Waits for a free batch slot for `prompt`. When `wanted_slot` is set, waits in FIFO order for that exact slot
    /// (including its releasing BDONE); otherwise the slot queue's front claims the slot pick_slot chooses (skipping
    /// slots with explicit waiters). Releases `ctl` while waiting so active slots can read and admit through it.
    /// `re_entry` marks a request that held a slot earlier. Returns std::nullopt if the client left; throws
    /// QueueWaitExpired at the queue deadline.
    std::optional<SlotClaim> wait_for_slot(Cancel& cancel, Hold& ctl, const std::vector<int32_t>& prompt, bool re_entry,
                                           const std::function<bool()>& beat,
                                           std::optional<int> wanted_slot = std::nullopt);
    void free_slot(int b);
    DoneFigures& figures();   ///< where parse_done writes: `last`, or this thread's with batch slots
    void apply_bdone(const std::vector<std::string>& f);
    double queue_beat_s_ = kBeatS;   ///< a waiting request's heartbeat

private:
    void start();
    void send(const std::string& line);
    /// a loan's `line` (LEND, UNLEND) to the engine and its answer, the first line that starts with `answer` or is
    /// its ERR ("": none within `timeout_s`, or the engine ended); with batch slots from the pump's loan_lines_
    std::string ask(const std::string& line, std::string_view answer, double timeout_s);
    /// UNLEND and its answer: false when none came (the next lend() asks again before it borrows)
    bool unlend_now();
    /// the words for a CUDA fault the engine reported (FAULT): the engine given up, the server to be restarted
    static std::string fault_note();
    /// an engine that ended under a request: EngineGivenUp with the fault's words, else EngineDied with its exit code
    [[noreturn]] void throw_stopped() const;
    bool note_line(const std::string& line);
    /// a PP line (the prompt read so far: its tokens read and of all, the read's milliseconds, its mean rate) into the
    /// progress, with the tokens read and the mean rate (-1: not given); false for a malformed one
    bool progress_line(const std::string& line, int64_t* read = nullptr, double* mean = nullptr);
    /// a CACHE line: the prompt cache's state at READY and after each request (the Conversation cache card)
    void cache_line(const std::string& line);
    void parse_done(const std::string& line);
    EngineSilent silent(const std::string& what);
    void count_done();

    // ---- --batch (engine_batch.cpp): several requests at once in the engine's batch slots
    class BatchRequest;   ///< one request through the slots: its state and steps
    void generate_batched(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                          const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                          const std::function<bool()>& on_beat);
    /// after READY: the batch slots' state and their count (0: none), together; then, the engine alive, the line pump
    void start_batch(int n);
    void start_pump();
    void pump();
    /// LAMINA_ADMIT_SHORT_FIRST's order of the two lines (none: the arrival order alone)
    static FifoGate::Tier admit_tier();
    void control(Cancel& cancel, const std::function<void(int32_t)>& on_token, const std::function<bool()>& stop_when,
                 const std::function<void()>& on_quiet, const std::function<void()>& beat);
    static constexpr double kDrainWaitS = 300.0;     ///< drain_control's wait for its line
    static constexpr double kBdoneAfterEosS = 2.0;   ///< a slot's BDONE right behind its stop token
    std::string drain_control(std::string_view until, int born, double timeout_s = kDrainWaitS);
    std::string bdone_after_eos(int slot, double wait_s = kBdoneAfterEosS);
    void release_slot_when_done(int slot, std::optional<std::vector<int32_t>> stream);
    void park_slot(int slot);
    std::vector<int> reap_orphan_slots();
    std::optional<int> pick_slot(const std::vector<int32_t>& prompt);
    bool may_go_solo(int64_t left, int times, const std::string& embeddings);
    std::string done_finish() const;

    int gen_ = 0;
    std::vector<int> slot_order_;
    std::vector<std::shared_ptr<LineChannel>> slot_q_;
    std::shared_ptr<std::vector<bool>> slot_busy_;
    std::set<int> slot_claims_;
    std::shared_ptr<std::set<int>> slot_releasing_;
    std::vector<std::deque<uint64_t>> slot_waiters_;   ///< explicit id_slot waiters queued per slot, FIFO
    uint64_t next_explicit_seq_ = 1;
    std::map<int, double> orphan_seen_;
    std::shared_ptr<std::vector<std::vector<int32_t>>> slot_held_;
    std::vector<double> slot_used_;
    std::vector<json> slot_live_;   ///< /metrics: the request in each slot (null: none)
    // the lock of the slots' state above and of the admission's two lines, which are the server's, kept across
    // restarts (#1012: waiters keep their places)
    std::mutex slot_mu_;
    std::condition_variable slot_cv_;
    FifoGate ctl_{slot_mu_, slot_cv_, admit_tier()};     ///< the control lines: one prompt read or admission at a time
    FifoGate slots_{slot_mu_, slot_cv_, admit_tier()};   ///< the requests waiting for a free slot
    std::shared_ptr<LineChannel> ctl_lines_;
    std::shared_ptr<LineChannel> loan_lines_;    ///< the engine's answers to LEND / UNLEND (LENT, UNLENT, ERR no loan)
    std::atomic<bool> loan_unanswered_{false};   ///< a LEND or UNLEND got no answer in time: it may still come
    std::thread pump_;
    std::atomic<int> bg_{0};   ///< the slots' background waits still running (close() waits for them)
    bool ctl_erred_ = false;
    bool ctl_solo_ = false;   ///< the control lines carry a solo request (its DONE answers it), else an admission
    std::string last_done_;
    std::optional<bool> ctl_result_;   ///< the control lines' answer: the admission's (admitted or not), a DONE's false

    std::vector<std::string> args_;
    std::string log_;
    EngineRunner runner_;
    std::thread thread_;
    std::shared_ptr<LineChannel> in_, out_;   // to the engine, from it
    std::atomic<bool> ended_{true};
    std::atomic<bool> finished_{true};   ///< the engine thread has returned
    std::atomic<int> rc_{-1};
    bool unloaded_ = true;
    json pending_scores_ = nullptr, pending_tiers_ = nullptr;   ///< the request's LP / TIERS notes until its DONE
    std::string silent_note_;
    std::mutex cache_mu_;
    json cache_ = json::object();   ///< the last CACHE line (the Monitor's Conversation cache card)
    std::mutex start_mu_;
};

/// replays scripted completions as token ids, one per step, then the end-of-turn token (the tests' engine); with
/// several scripts, each request takes the next and the last repeats (or `cycle` indexes by position). A script
/// starting with "ERR " refuses the request (via throw_engine_err); a script starting with "POOL|" returns its text
/// and ends with finish "pool" (truncated by a full K/V pool).
class MockEngine : public Engine {
public:
    static constexpr int64_t kDefaultContext = 32768;
    MockEngine(const Tokenizer& tok, std::vector<std::string> scripts, int64_t max_context = kDefaultContext,
               double delay_s = 0, bool cycle = false);
    void generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                  const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                  const std::function<bool()>& on_beat) override;
    std::vector<int32_t> last_prompt;
    std::string last_embeddings;

private:
    struct Script {
        std::vector<int32_t> ids;
        std::string err;     // "ERR ...": the refusal's words
        bool pool = false;   // "POOL|...": the finish "pool"
    };
    std::vector<Script> scripts_;
    double delay_;
    bool cycle_;
    size_t turns_ = 0;
    std::mutex mu_;
};

}   // namespace lamina
