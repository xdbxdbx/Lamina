// src/server/service.hpp - the server's core between the HTTP routes and the engine (upstream's Service,
// serve/server.py).
//
// One request at a time takes the engine's turn, in the order the requests came (fifo.hpp); with the engine's batch
// slots ("parallel") several run at once. run() turns a prompt into events: the parsed output (reasoning, content, tool
// calls), heartbeats while the engine is quiet, and a last "done" with the request's figures. It keeps the server's
// record of what runs and ran (GET /metrics, /v1/status, Prometheus), the guards (one token repeated, a thinking budget
// and the answer's room, a reasoning loop, non-finite logits) and the prompt reuse across turns (PromptEncoder).
#pragma once

#include "engine.hpp"
#include "fifo.hpp"
#include "frontend.hpp"
#include "json.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace lamina {

class Vision;
struct Medium;
struct VideoJob;
namespace images {
class ImageGen;
}
class McpHub;
class Telemetry;
class KeepAwake;

/// the request's events: kind "event" (ev set), "ping" (a keep-alive), "mcp" (value), "done" (value); false: the
/// client is gone
/// what a request's sink is given: a keep-alive, an answer's event, the end (its figures), an MCP round's note
enum class SinkKind { kPing, kEvent, kDone, kMcp };
using Sink = std::function<bool(SinkKind kind, const json& value, const Event* ev)>;

class Vision;
struct Medium;
/// a request's pictures and videos for GENI, as prepare() leaves them for run(): the list of the encoder's files
/// (vision.hpp, write_media_list), the records' keys (#2228), the files it holds in the encoder's caches. run() takes
/// them over; what it did not take is given back with the holder
struct Media {
    std::string path;
    std::vector<std::string> keys;
    std::vector<std::string> parts;
    std::shared_ptr<Vision> vision;   ///< the encoder holding `parts`
    Media() = default;
    Media(const Media&) = delete;
    Media& operator=(const Media&) = delete;
    ~Media();
};

/// how a trailing assistant message continues instead of opening a new turn
enum class ContinuationKind { kNone, kThinking, kContent, kToolCall };
struct Continuation {
    ContinuationKind kind = ContinuationKind::kNone;
    std::string open_call_prefix;   ///< kToolCall: the last unmatched open call substring in trailing content
    int64_t whole_calls = 0;        ///< kToolCall: complete calls preceding open_call_prefix in the trailing turn
};
Continuation inspect_continuation(const json& messages, const ChatForm& form);
std::string strip_continuation_tail(std::string prompt, ContinuationKind kind, const ChatForm& form);

/// a prepared request: its prompt's ids, thinking or not, its max_new, its pictures (shared: a streamed answer's
/// lambdas copy it), and continuation state when messages end in an assistant turn
struct Prepared {
    std::vector<int32_t> ids;
    bool thinking = true;
    int64_t max_new = 0;
    std::shared_ptr<Media> media;   ///< null: none
    Continuation continuation;
};

/// A request's figures on the live status (/status, the Monitor's live card, /metrics): set as it starts and as it
/// runs, kept after it (the last one's); an image job sets its own (no tokens)
struct RequestStatus {
    std::string phase;
    std::optional<int64_t> prompt_tokens, generated;
    double started = 0;
    std::optional<double> first_token;   ///< none before the first token
    std::optional<int64_t> max_tokens;
    int reasoning_recoveries = 0;
    std::optional<int64_t> thinking_budget;
};
/// a text request's answer while it runs: the tool call it writes (none: null) and the answer's end (#212: not kept
/// once it is done)
struct AnswerLive {
    std::optional<std::string> tool;
    std::string tail;
};
/// a request's live status: the server's, or with batch slots each request's own (the server shows the newest)
struct RequestLive {
    bool busy = false;
    std::optional<RequestStatus> req;                                     ///< since the first request
    std::optional<AnswerLive> answer;                                     ///< while a text request runs
    bool reading() const { return busy && !(req && req->first_token); }   ///< no token yet
};
/// what the server does now (GET /status): the requests waiting for their turn, the running one's (or the last's)
struct LiveStatus {
    int64_t queued = 0;
    RequestLive cur;
    json to_json() const;   ///< busy, queued, the request's figures, then the answer's
};

/// Service::unload's answer, /unload's and /v1/unload's "status"
enum class UnloadResult { kUnloaded, kNotLoaded, kBusy };
inline const char* unload_result_name(UnloadResult r) {
    return r == UnloadResult::kUnloaded ? "unloaded" : r == UnloadResult::kNotLoaded ? "not loaded" : "busy";
}

/// the requests answered since the server started (/metrics' "totals")
struct Totals {
    double since = 0;
    int64_t requests = 0, prompt_tokens = 0, reused = 0, output_tokens = 0;
    double prompt_ms = 0, decode_ms = 0;
    int64_t drafts_offered = 0, drafts_accepted = 0;
    std::optional<int64_t> tool_calls_from_reasoning;   ///< since the first request one was rescued or refused in
    void add(int64_t seen, int64_t n, const DoneFigures& last);   ///< a request: its prompt seen, its tokens
    json to_json() const;
};

/// the service's options, read once from the config at the start (main's configure_service; serve's host names)
/// before the server takes a request: the same for the service's life
struct ServiceOptions {
    bool answer_room = true, reasoning_close_retry = false, literal_markers = true, codex_compaction_cache = false,
         codex_thread_titles = false;
    int64_t short_opening_tokens = 0;
    bool effort_end = false, offline = false;
    bool tool_call_recovery = false, before_load_strict = false, before_load_ignore_failure = false;
    bool env_to_user = false;              ///< ConvertOptions' env_to_user
    std::string reasoning_loop_recovery;   ///< "", "stop" or "recover"
    int64_t repeat_stop_tokens = 256;
    std::string model_arch;   ///< the family (family_key: "qwen4exp", "qwen4", "qwen35moe" ...): the card's sampling
    std::string shared_path, config_path, config_effort;
    std::vector<std::string> cors_origins, trusted_origins, allowed_hosts;
    json api_key = "";              ///< a key ("k1,k2": several) or a list of keys; "" none
    int64_t requested_slots = 0;    ///< the slots the config asked for (0: what the engine has)
    std::vector<int> gpu_indices;   ///< every card the engine uses (the Monitor's)
    int gpu_index = 0;              ///< the first of them
    std::set<std::string> host_names;
    double before_load_timeout_s = 120, vram_free_wait_s = 15;
    int64_t min_free_vram_mib = 0;
    json before_load;   ///< a command: a string (shell) or a list
    std::optional<int64_t> max_queue;
    std::optional<double> queue_timeout_s;
};

class Service {
public:
    Service(std::shared_ptr<Engine> engine, const Tokenizer& tok, std::shared_ptr<ChatTemplate> tpl, std::string model,
            std::shared_ptr<Vision> vision = nullptr, json sampling_defaults = json::object(),
            bool fit_max_tokens = true);
    ~Service();

    // ---- configuration: the options read once at the start (main's configure_service), the same for the service's
    // life; the live settings the Settings view changes while requests run (apply_setting)
    ServiceOptions opt;
    std::atomic<bool> api_monitor{false}, anthropic_think_unasked{true}, fit_max_tokens{true};
    std::atomic<double> idle_unload_s{0};
    /// #564: the run's settings as the Settings view shows them: the merged config as it started (started_config),
    /// as this session has it now (live_config: POST /config's changes), the preset under the file, the keys the
    /// command line set; under config_mu
    json live_config = json::object(), started_config = json::object();
    json preset_config = json::object();   ///< the preset the config file's settings went over (empty: none)
    std::set<std::string> command_line_keys;
    std::mutex config_mu;                           ///< POST /config: one change of the run config at a time
    std::set<std::string> hosted_tools_noted;       ///< /v1/responses' hosted tools said once each
    static constexpr double kUnloadWaitS = 300.0;   ///< POST /unload?wait=1 waits this long for the running turn
    std::shared_ptr<images::ImageGen> images;
    std::shared_ptr<McpHub> mcp;
    std::shared_ptr<Telemetry> telemetry;
    std::shared_ptr<KeepAwake> keep_awake;

    // ---- state
    std::shared_ptr<Engine> engine;
    const Tokenizer& tok;
    std::shared_ptr<ChatTemplate> tpl;
    std::string model;
    std::shared_ptr<Vision> vision;
    LiteralTags literals;
    std::set<int32_t> stop_ids;
    std::unique_ptr<PromptEncoder> prompts;
    std::mutex status_mu;
    std::condition_variable admission_changed;
    /// the engine turn's line numbers its places from here: a request's when its route accepts it (Cancel::ticket),
    /// any other wait's as it starts
    std::atomic<uint64_t> turn_tickets{1};
    LiveStatus status;
    std::deque<std::pair<double, int64_t>> rate;   ///< (time, generated) for the live tok/s window
    std::deque<json> history;                      ///< the last finished requests, newest last
    Totals totals;
    json last_timings;
    std::optional<double> last_request_at;
    double started_at;
    std::string instance_id;
    std::map<std::string, json> terminal_requests;   ///< queued or running requests, by id
    int64_t admission_reserved = 0;
    bool draining = false;
    std::set<Cancel*> active_cancels;
    std::deque<std::shared_ptr<json>> api_requests;   ///< the request monitor (/api-monitor), when on
    std::tuple<int64_t, double, int64_t, double> scrape_bucket{0, 0, 0, 0};
    /// a finished request's latencies for the Prometheus histograms (time to first token, tokens, decode s, total s)
    std::function<void(std::optional<double>, int64_t, double, double)> observe_latencies;

    bool loaded();
    std::optional<int64_t> admission_limit();
    /// one bounded inference call, before response headers: true, false (the queue is full), nullopt (draining)
    std::optional<bool> reserve_inference();
    void release_inference();
    void note_client_disconnect(Cancel& cancel);
    /// shutdown with --shutdown-timeout: no new inference; -> the calls still to drain
    int64_t begin_drain();
    /// waits for the admitted calls; -> those still in flight
    int64_t wait_for_drain(double timeout_s);
    int64_t cancel_owned_requests();
    void set_aliases(const json& value);
    std::vector<std::string> aliases_now() const;
    std::vector<std::string> model_names() const;
    std::string model_for(const json& req) const;
    int64_t reported_ctx();
    std::optional<int64_t> reasoning_budget(const json& req) const;
    /// the config's default thinking budget (0: none)
    void set_reasoning_budget_tokens(json v);
    /// the config's "sampling" block, a copy
    json sampling_defaults_now() const;
    // ---- LoRA adapters (the engine's --lora, llama.cpp's server API)
    /// GET /lora-adapters: [{id, path, scale, task_name, prompt_prefix}] with the scales a request that names none
    /// takes (empty until the engine has started with adapters)
    json lora_adapters();
    /// POST /lora-adapters: [{id, scale}, ...] sets those scales, every adapter left out at 0 (llama.cpp's);
    /// RequestError for a bad body
    void set_lora(const json& body);
    /// a request's "lora" field checked (RequestError: a 400 before anything is sent)
    void check_lora(const json& req);
    /// the scales of every adapter for a request: its "lora" field ([{id, scale}], the others 0), else its model name's
    /// in lora_models, else the server's; empty without adapters
    std::vector<double> lora_for(const json& req);
    /// the config's "lora_models": model names a request picks adapters by, {"NAME": [{"id": N, "scale": X}], ...}
    void set_lora_models(const json& value);
    json lora_models_now() const;
    /// a Settings view key (runconfig::kEditable, one that applies while the server runs) set to `value` (null: its
    /// default) for the requests from now on
    void apply_setting(const std::string& key, const json& value);
    std::optional<int64_t> free_vram_mib();
    std::optional<int64_t> free_vram_mib(int index);   ///< nvidia-smi's card `index`
    void ensure_loaded();
    void load();
    UnloadResult unload(std::optional<double> idle_for = std::nullopt);
    UnloadResult unload_waiting(double wait_s);
    void start_idle_unload();
    /// the Chat settings shared with apps, a copy: POST /settings replaces them while requests read them
    json shared() const;
    /// `save`: into shared_path (the start reads them from there)
    json set_shared(const json& defaults, bool save = true);
    std::string effort_default() const;
    json with_shared(const json& req, const std::string& api) const;
    /// how a request's messages are written for the template, as the settings are now
    ConvertOptions convert_options() const {
        return {anthropic_think_unasked.load(), opt.env_to_user, tok.form.compact_think() && tpl->takes_late_system()};
    }
    /// the live status with the newest running request's own view (batch slots: each request has one)
    LiveStatus live_view();
    double tok_s();
    double tok_s_mean();
    json prefill_tok_s_mean();
    /// a request monitor record (null when the monitor is off); this thread's `trace` until end_request
    std::shared_ptr<json> begin_request(const std::string& path, const json& req);
    void end_request();
    json request_records(const std::string& request_id = "");
    json metrics(bool all_requests = false);
    std::string prometheus();
    json v1_status();
    std::string render_prompt(const json& messages, const json& tools, const json& kwargs);
    bool short_opening(const json& messages) const;
    /// the rendered prompt's ids; `videos`: the text each video's template marker becomes (ChatForm::video_text), in
    /// order
    std::vector<int32_t> encode_prompt(const json& messages, const json& tools, const json& kwargs, bool store = true,
                                       const std::vector<std::string>* videos = nullptr);
    void forget_prompt(const std::vector<int32_t>& ids);
    Prepared prepare(json& messages, const json& tools, const json& kwargs, std::optional<int64_t> max_new,
                     const std::optional<std::string>& force = std::nullopt, json* req = nullptr,
                     Cancel* cancel = nullptr);
    json resolve_prefix(const json& spec, const json& messages, const json& tools, const json& kwargs,
                        const std::vector<int32_t>& ids, bool has_images);
    json choose(const json& req, Cancel& cancel);
    /// a request's video ({"type": "video", "source", "video_start"?, "video_end"?}, as parts_of gives it) planned as a
    /// request plans it, in an `earlier` turn or its last (POST /v1/media/check: the last); std::invalid_argument with
    /// why it is not read (MediaUnreadable: the file its source names is not one this server reads; MediaNotHeld)
    std::shared_ptr<VideoJob> plan_video_part(const json& item, bool earlier);
    /// the request's events (its pictures taken from p.media)
    void run(const Prepared& p, const json& tools, json sampling, Cancel& cancel, std::optional<std::string> force,
             const Sink& sink);
    std::string say_died(const std::exception& e);
    /// the engine's single turn (an image encode or job takes it as a request does), in the line's order: a request's
    /// place is its route's (Cancel::turn_place); a client that leaves while waiting for it gives its place up
    /// (#1999: ClientGone)
    Hold turn(Cancel* cancel = nullptr);
    /// the turn if nobody has it and nobody waits for it (empty: a request runs or waits)
    Hold try_turn() { return engine_turn_.try_take(); }
    /// a request is running in the engine's batch slots
    bool slots_busy();
    /// a job that has the GPU to itself (an image job): counted as waiting until it has the turn and the batch
    /// slots' requests have finished, then the live status busy with `phase` while `work` runs (the turn held)
    void exclusive_job(Cancel* cancel, const std::string& phase, const std::function<void()>& work);
    /// POST /v1/load: the engine started now, when no request runs or waits; false (nothing done) when one does
    bool load_idle();

    /// the request monitor's record of the request on this thread
    static thread_local json* trace;

private:
    class Generation;   ///< one request's generation (service_run.cpp)
    void run_inner(const Prepared& p, const json& tools, json sampling, Cancel& cancel,
                   std::optional<std::string> force, const Sink& sink);
    void note(int64_t n, const std::vector<Event>& evs, RequestLive& st, std::deque<std::pair<double, int64_t>>& rt);
    double progress_line(double last_print, const RequestLive& st, double every = 1.0);
    /// an earlier turn's pictures by URL: their held rows into `fetched` ("earlier " and the URL), its URL as text in
    /// place of one this server no longer holds (never fetched again)
    void hold_earlier_pictures(json& messages, std::map<std::string, Medium>& fetched);
    /// `fetched`: a tool's picture URLs as fetched for the check ("earlier " or "last " and the URL: an earlier turn's
    /// taken as unchanged), for the prompt's own pictures
    void note_unreadable_tool_images(json& messages, Cancel* cancel, std::map<std::string, Medium>& fetched);
    /// the request's videos planned, in prompt order (a tool's video that cannot be read becomes a note, as its
    /// picture does); RequestError for a user's
    std::vector<std::shared_ptr<VideoJob>> plan_videos(json& messages, Cancel* cancel);
    /// what a video's template marker becomes in the prompt's text: each group's time and one pad between the
    /// group's tags (Qwen's <|vision_start|> <|vision_end|>; Hy4's picture tags inside its video tags), the pad then
    /// a row a cell as a picture's
    double rate_of(const RequestLive& s, const std::deque<std::pair<double, int64_t>>& rt);
    LiveStatus live_view_locked() const;                                          ///< live_view() under status_mu
    UnloadResult unload_held(std::optional<double> idle_for, bool queued_busy);   ///< unload()'s rest, the turn held

    std::mutex turn_mu_;
    std::condition_variable turn_cv_;
    FifoGate engine_turn_{turn_mu_, turn_cv_};   ///< the engine's single turn
    std::map<const RequestLive*, std::pair<RequestLive*, std::deque<std::pair<double, int64_t>>*>> live_reqs_;
    std::thread idle_thread_;
    std::atomic<bool> stopping_{false};
    mutable std::mutex shared_mu_;
    json shared_ = json::object();
    mutable std::mutex live_mu_;   ///< the three below: the Settings view changes them while requests read them
    std::vector<std::string> aliases_;
    json lora_models_ = json::object();
    json reasoning_budget_tokens_ = 0;
    json sampling_defaults_ = json::object();
    /// the adapters the engine reported (its ADAPTER lines) and the scales the server applies to them
    std::mutex lora_mu_;
    json lora_list_ = json::array();
    std::vector<double> lora_scales_;
    /// the engine's adapters, the server's scales reset to their start's when the list changed (a restart with others)
    json lora_sync();
};

// ---- helpers (module functions of upstream's serve/server.py)
/// the request's stop strings (OpenAI's stop, Anthropic's stop_sequences); RequestError for a bad value
std::vector<std::string> stop_strings(const json& req);
/// cuts the answer at the first stop string; text that could still start one is held back
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}
    std::string push(const std::string& text);
    std::string flush();
    std::optional<std::string> hit;
    const std::string& held() const { return held_; }

private:
    std::vector<std::string> stops_;
    std::string held_;
};
/// a request's sampling field of the wrong JSON type is a RequestError naming it (numbers sent as strings are read)
void check_request_sampling(json& req);
json clean_shared_defaults(const json& d);
/// the config's "sampling" block; a bad value throws std::runtime_error (the server does not start)
json sampling_defaults_from_config(const json& cfg);
json model_card_sampling(const std::string& arch, bool thinking);
std::string default_model_name(const json& cfg, const std::string& arch);
double reasoning_repeat_coverage(const std::string& text);
std::optional<std::vector<int32_t>> focused_recovery_prompt(const Tokenizer& tok, const std::vector<int32_t>& ids,
                                                            const std::vector<int32_t>& generated,
                                                            const ChatTemplate* tpl = nullptr);
std::optional<std::string> held_departure(const Tokenizer& tok, const Held& held, const std::vector<int32_t>& ids,
                                          int64_t reused);
int64_t prompt_tokens_seen(int64_t prompt_tokens, const DoneFigures& last);
json request_timings(int64_t prompt_tokens, int64_t generated, const DoneFigures& last);
/// n things in ms milliseconds, a second's
inline double per_second(double n, double ms) { return n / (ms / 1000); }
/// one API request's figures from its passes' DONEs (a reasoning budget's continuation is another pass): the input
/// and the cache as the first pass saw them, the work summed (no DONE: every field unset)
DoneFigures request_stats(const std::vector<DoneFigures>& segments);
/// what a finished request's history row holds beside its engine's figures
struct RequestOutcome {
    std::string id;
    double started = 0, duration_s = 0;
    std::string finish;
    int64_t prompt_tokens = 0;   ///< those the engine saw (prompt_tokens_seen)
    int64_t output_tokens = 0;
    std::optional<double> first_engine_token_s;
    size_t prompt_total = 0;
    int reasoning_recoveries = 0;
    double reasoning_repeat_coverage = 0;
};
json hit_rate_of(const DoneFigures& last);     ///< the expert cache's hits a lookup (null: no lookups)
json pcie_share_of(const DoneFigures& last);   ///< the lookups the GPU read over PCIe (null: none)
/// the request's row of /v1/history (`last`: request_stats of its DONEs)
json history_row(const RequestOutcome& o, const DoneFigures& last);
double now_s();    ///< time.time()
double mono_s();   ///< time.perf_counter(): the request records' clock

inline constexpr size_t kApiMonitorKeep = 100;   // the API monitor's requests (/api-monitor), the newest
inline constexpr size_t kRecordMax = 262144;     // the API monitor keeps this many characters of a request's text
inline constexpr int64_t kCtxSlack = 8;          // `lamina-engine --serve` rejects prompt + max_new + 8 > context

}   // namespace lamina
