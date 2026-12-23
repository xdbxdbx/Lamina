// src/server/api.cpp - a request's events in the APIs' shapes (api.hpp).
#include "api.hpp"

#include "base64.hpp"
#include "log.hpp"
#include "mcp.hpp"
#include "structured.hpp"
#include "vision.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>

namespace lamina {
namespace {

// the engine's last PP line stops short of the prompt: up to --short-read tokens (64 by default) are read through
// the verify windows, so a PP that close to the end says the prompt is read (a client would see a full bar at once)
constexpr int64_t kPpDoneTail = 64;

bool is_json_text(const std::string& text) {
    json v;
    return py_loads(text, v);
}

/// A tool's picture or video (McpMedia) as this server reads it: its bytes kept as an upload and named by the
/// reference, as the web app's attachments are (the history the client sends back carries the reference, not the
/// bytes), a link as it is; where this server reads none of its kind, why not
json tool_medium(Service& svc, const json& m) {
    const bool video = jstr(m, "kind") == "video";
    if (svc.vision == nullptr) return "this server reads no pictures or videos";
    if (video) {
        if (std::string no = svc.vision->video_refusal(); !no.empty()) return no;
        if (svc.tok.form.media_tags().video_pad.empty()) return "this model's chat template has no place for a video";
    }
    std::string url = jstr(m, "url");
    if (url.empty()) {
        try {
            url = std::string(kMediaScheme) + svc.vision->put_media(b64decode(jstr(m, "data")));
        } catch (const std::exception& e) {
            return std::string("its bytes were not kept: ") + e.what();
        }
    }
    if (!video) return {{"type", "image_url"}, {"image_url", {{"url", url}}}};
    json part = {{"type", "video_url"}, {"video_url", {{"url", url}}}};
    copy_video_range(m, part);
    return part;
}

}   // namespace

json prompt_progress(Service& svc) {
    // llama.cpp's prompt_progress, so a client written for llama.cpp reads both servers: `processed` counts from token
    // 0, and the client takes the reused prefix out with `cache`
    Engine& e = *svc.engine;
    const Engine::Progress pr = e.progress();
    if (e.batch() > 0 || !pr.read) return nullptr;   // --batch: the engine's progress is one global line
    const auto [read, total] = *pr.read;
    if (total <= 0 || total - read <= kPpDoneTail) return nullptr;
    return {{"total", total}, {"cache", pr.reused}, {"processed", read}, {"time_ms", (int64_t) pr.ms}};
}

void openai_chunks(Service& svc, const json& req, const Prepared& p, const json& tools, Cancel& cancel,
                   const Runner* run, const std::optional<std::string>& force, const ChunkSink& out) {
    const std::string cid = "chatcmpl-" + random_hex(24);
    const int64_t created = (int64_t) now_s();
    const std::string model = svc.model_for(req);
    // llama.cpp's flag and its default: a client that wants prompt progress asks for it
    const bool want_progress = truthy(jget(req, "return_progress"));
    auto chunk = [&](json delta, const json& finish = nullptr) {
        return json{{"id", cid},
                    {"object", "chat.completion.chunk"},
                    {"created", created},
                    {"model", model},
                    {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", finish}}})}};
    };
    {
        json first = chunk({{"role", "assistant"}, {"content", ""}});
        first["timings"] = {{"predicted_n", 0}, {"predicted_per_second", 0.0}};
        if (!out(&first)) return;
    }
    int64_t calls = 0;
    std::map<std::string, int64_t> streamed;   // a call sent piece by piece -> its index
    std::set<std::string> finished;            // ... and the ones whose final tool_call came (#211)
    auto with_timings = [](json c, const json& x) {
        if (x.is_object() && truthy(jget(x, "timings"))) c["timings"] = x["timings"];
        return c;
    };
    const Sink sink = [&](SinkKind kind, const json& x, const Event* ev) -> bool {
        if (kind == SinkKind::kPing) {
            const json pp = want_progress ? prompt_progress(svc) : json(nullptr);
            const bool has_t = x.is_object() && truthy(jget(x, "timings"));
            if (pp.is_null() && !has_t) return out(nullptr);
            json c = chunk(json::object());
            if (!pp.is_null()) c["prompt_progress"] = pp;
            if (has_t) c["timings"] = x["timings"];
            return out(&c);
        }
        if (kind == SinkKind::kMcp) {
            json c = chunk(json::object());
            c["lamina_mcp"] = x;
            return out(&c);
        }
        if (kind == SinkKind::kEvent) {
            if (ev->kind == EventKind::kReasoning && !ev->text.empty()) {
                const json c = with_timings(chunk({{"reasoning_content", ev->text}}), x);
                return out(&c);
            }
            if (ev->kind == EventKind::kContent && !ev->text.empty()) {
                const json c = with_timings(chunk({{"content", ev->text}}), x);
                return out(&c);
            }
            if (ev->kind == EventKind::kToolStart) {
                streamed[ev->call->id] = calls++;
                const json c = with_timings(
                    chunk({{"tool_calls", json::array({{{"index", streamed[ev->call->id]},
                                                         {"id", ev->call->id},
                                                         {"type", "function"},
                                                         {"function", {{"name", ev->call->name}, {"arguments", ""}}}}})}}),
                    x);
                return out(&c);
            }
            if (ev->kind == EventKind::kToolArgs) {
                if (!streamed.count(ev->call->id) && x.is_object() && jget(x, "tool_call_index").is_number_integer()) {
                    const int64_t idx = x["tool_call_index"].get<int64_t>();
                    streamed[ev->call->id] = idx;
                    calls = std::max(calls, idx + 1);
                }
                const json c = with_timings(
                    chunk({{"tool_calls", json::array({{{"index", streamed[ev->call->id]},
                                                         {"function", {{"arguments", ev->text}}}}})}}),
                    x);
                return out(&c);
            }
            if (ev->kind == EventKind::kToolCall && streamed.count(ev->call->id)) {
                finished.insert(ev->call->id);
                return true;
            }
            if (ev->kind == EventKind::kToolCall) {
                int64_t idx = calls;
                if (x.is_object() && jget(x, "tool_call_index").is_number_integer()) {
                    idx = x["tool_call_index"].get<int64_t>();
                    streamed[ev->call->id] = idx;
                    finished.insert(ev->call->id);
                    calls = std::max(calls, idx + 1);
                } else {
                    ++calls;
                }
                const json c = with_timings(
                    chunk({{"tool_calls", json::array({{{"index", idx},
                                                         {"id", ev->call->id},
                                                         {"type", "function"},
                                                         {"function",
                                                          {{"name", ev->call->name},
                                                           {"arguments", py_dumps(ev->call->arguments, false)}}}}})}}),
                    x);
                return out(&c);
            }
            return true;
        }
        // done: a streamed call without its final tool_call is one the output ended inside, not "tool_calls" (#211)
        bool whole = calls > 0;
        for (const auto& [id, i] : streamed) whole = whole && finished.count(id);
        const std::string f = jstr(x, "finish");
        const std::string finish = whole && f == "stop" ? "tool_calls" : f == "cancel" ? "stop" : f;
        json last = chunk(json::object(), finish);
        const int64_t pt =
            jget(x, "prompt_tokens").is_number() ? x["prompt_tokens"].get<int64_t>() : (int64_t) p.ids.size();
        const int64_t ct = x["completion_tokens"].get<int64_t>();
        // cached_tokens: the part of the prompt the conversation cache already held (OpenAI's field)
        last["usage"] = {
            {"prompt_tokens", pt},
            {"completion_tokens", ct},
            {"total_tokens", pt + ct},
            {"prompt_tokens_details", {{"cached_tokens", truthy(jget(x, "reused")) ? x["reused"] : json(0)}}}};
        if (truthy(jget(x, "timings")))
            last["timings"] = x["timings"];   // llama.cpp's field: the speed its clients show
        // llama.cpp's field too: an answer cut short (a full K/V pool ended it)
        if (truthy(jget(x, "truncated"))) last["truncated"] = true;
        return out(&last);
    };
    if (run != nullptr) (*run)(sink);
    else svc.run(p, tools, req, cancel, force, sink);
}

json openai_collect(const std::vector<json>& chunks) {
    std::string content, reasoning;
    std::map<int64_t, json> by_index;
    json mcp = json::array();
    const json* last = nullptr;
    for (const json& c : chunks) {
        if (truthy(jget(c, "lamina_mcp"))) mcp.push_back(c["lamina_mcp"]);
        const json& d = c["choices"][0]["delta"];
        if (jget(d, "content").is_string()) content += d["content"].get<std::string>();
        if (jget(d, "reasoning_content").is_string()) reasoning += d["reasoning_content"].get<std::string>();
        if (jget(d, "tool_calls").is_array())
            for (const json& tc : d["tool_calls"]) {   // streamed calls arrive in pieces: merged by index
                const int64_t i =
                    jget(tc, "index").is_number() ? tc["index"].get<int64_t>() : (int64_t) by_index.size();
                if (!by_index.count(i))
                    by_index[i] = {
                        {"id", nullptr}, {"type", "function"}, {"function", {{"name", ""}, {"arguments", ""}}}};
                json& cur = by_index[i];
                if (truthy(jget(tc, "id"))) cur["id"] = tc["id"];
                const json& fn = jget(tc, "function");
                if (jget(fn, "name").is_string())
                    cur["function"]["name"] =
                        cur["function"]["name"].get<std::string>() + fn["name"].get<std::string>();
                if (jget(fn, "arguments").is_string())
                    cur["function"]["arguments"] =
                        cur["function"]["arguments"].get<std::string>() + fn["arguments"].get<std::string>();
            }
        last = &c;
    }
    json calls = json::array();
    const bool tool_finish = jget((*last)["choices"][0], "finish_reason") == "tool_calls";
    for (auto& [i, c] : by_index)   // a call the output ended inside (#211) is left out
        if (tool_finish || is_json_text(c["function"]["arguments"].get<std::string>())) calls.push_back(c);
    json msg = {{"role", "assistant"}, {"content", content.empty() ? json(nullptr) : json(content)}};
    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
    if (!calls.empty()) msg["tool_calls"] = calls;
    if (!mcp.empty()) msg["lamina_mcp"] = mcp;
    json result = {
        {"id", (*last)["id"]},
        {"object", "chat.completion"},
        {"created", (*last)["created"]},
        {"model", (*last)["model"]},
        {"choices",
         json::array({{{"index", 0}, {"message", msg}, {"finish_reason", (*last)["choices"][0]["finish_reason"]}}})},
        {"usage", jget(*last, "usage")}};
    if (truthy(jget(*last, "timings"))) result["timings"] = (*last)["timings"];
    if (truthy(jget(*last, "truncated"))) result["truncated"] = true;
    return result;
}

ChunkSink StructuredBuffer::sink() {
    heartbeat_ = mono();
    return [this](const json* c) -> bool {
        const bool progress = c != nullptr && c->contains("prompt_progress");
        const bool timing_only = c != nullptr && !progress && c->contains("timings") &&
                                 c->contains("choices") && (*c)["choices"].is_array() && !(*c)["choices"].empty() &&
                                 (*c)["choices"][0]["delta"].is_object() && (*c)["choices"][0]["delta"].empty() &&
                                 (*c)["choices"][0]["finish_reason"].is_null();
        if (c != nullptr && !progress && !timing_only) buffered_.push_back(*c);   // a progress or timing-only chunk has nothing to validate
        if (c == nullptr || progress || timing_only || mono() - heartbeat_ >= 1) {
            heartbeat_ = mono();
            return out_(progress || timing_only ? c : nullptr);
        }
        return true;
    };
}

bool StructuredBuffer::finish() {
    const json result = openai_collect(buffered_);
    const json& choice = result["choices"][0];
    const json& content = choice["message"]["content"];
    const std::string valid = validated_json(content.is_string() ? content.get<std::string>() : "", validator_,
                                             jstr(choice, "finish_reason"));
    if (!out_(&buffered_.front())) return false;
    json delta = {{"content", valid}};
    if (truthy(jget(choice["message"], "reasoning_content")))
        delta["reasoning_content"] = choice["message"]["reasoning_content"];
    json c = buffered_.front();
    c["choices"] = json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}});
    if (!out_(&c)) return false;
    return out_(&buffered_.back());
}

void anthropic_events(Service& svc, const json& req, const Prepared& p, const json& tools, Cancel& cancel,
                      const std::optional<std::string>& force, const EventSink& out) {
    const std::string mid = "msg_" + random_hex(24);
    auto send = [&](const char* name, const json& e) {
        const std::string n = name;
        return out(&n, &e);
    };
    if (!send("message_start", {{"type", "message_start"},
                                {"message",
                                 {{"id", mid},
                                  {"type", "message"},
                                  {"role", "assistant"},
                                  {"model", svc.model_for(req)},
                                  {"content", json::array()},
                                  {"stop_reason", nullptr},
                                  {"stop_sequence", nullptr},
                                  {"usage", {{"input_tokens", p.ids.size()}, {"output_tokens", 0}}}}}}))
        return;
    int64_t index = -1;
    std::string open_kind;
    bool used_tool = false;
    std::set<std::string> streamed, finished;   // calls sent piece by piece; those whose final tool_call came (#211)
    auto close = [&] { return send("content_block_stop", {{"type", "content_block_stop"}, {"index", index}}); };
    const Sink sink = [&](SinkKind kind, const json& x, const Event* ev) -> bool {
        if (kind == SinkKind::kPing) return out(nullptr, nullptr);
        if (kind == SinkKind::kEvent) {
            if (ev->kind == EventKind::kToolArgs)
                return send("content_block_delta",
                            {{"type", "content_block_delta"},
                             {"index", index},
                             {"delta", {{"type", "input_json_delta"}, {"partial_json", ev->text}}}});
            if (ev->kind == EventKind::kToolCall && streamed.count(ev->call->id)) {
                finished.insert(ev->call->id);
                return true;
            }
            const std::string want = ev->kind == EventKind::kReasoning ? "thinking"
                                     : ev->kind == EventKind::kContent ? "text"
                                                                       : "tool_use";
            if (ev->kind != EventKind::kToolCall && ev->kind != EventKind::kToolStart && ev->text.empty()) return true;
            if (ev->kind == EventKind::kToolStart) {
                streamed.insert(ev->call->id);
                used_tool = true;
            }
            if (open_kind != want || want == "tool_use") {
                if (!open_kind.empty() && !close()) return false;
                ++index;
                open_kind = want;
                json block;
                if (want == "thinking") block = {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}};
                else if (want == "text") block = {{"type", "text"}, {"text", ""}};
                else
                    block = {{"type", "tool_use"},
                             {"id", ev->call ? ev->call->id : ""},
                             {"name", ev->call ? ev->call->name : ""},
                             {"input", json::object()}};
                if (!send("content_block_start",
                          {{"type", "content_block_start"}, {"index", index}, {"content_block", block}}))
                    return false;
            }
            if (want == "thinking")
                return send("content_block_delta", {{"type", "content_block_delta"},
                                                    {"index", index},
                                                    {"delta", {{"type", "thinking_delta"}, {"thinking", ev->text}}}});
            if (want == "text")
                return send("content_block_delta", {{"type", "content_block_delta"},
                                                    {"index", index},
                                                    {"delta", {{"type", "text_delta"}, {"text", ev->text}}}});
            if (ev->kind == EventKind::kToolStart) return true;   // its input follows as tool_args pieces
            used_tool = true;
            return send(
                "content_block_delta",
                {{"type", "content_block_delta"},
                 {"index", index},
                 {"delta", {{"type", "input_json_delta"}, {"partial_json", py_dumps(ev->call->arguments, false)}}}});
        }
        if (kind != SinkKind::kDone) return true;
        if (!open_kind.empty() && !close()) return false;
        bool all_finished = true;
        for (const auto& id : streamed) all_finished = all_finished && finished.count(id);
        const std::string f = jstr(x, "finish");
        std::string stop;
        if (!jget(x, "stop_sequence").is_null()) stop = "stop_sequence";
        else if (used_tool && all_finished && f == "stop") stop = "tool_use";
        else if (f == "stop" || f == "cancel") stop = "end_turn";
        else if (f == "length") stop = "max_tokens";
        else throw std::out_of_range(f);
        // Anthropic's counts: input_tokens leaves out what the conversation cache held (cache_read_input_tokens). At
        // least the last prompt token is always read: Claude Code takes input_tokens 0 as "not given" (#1013)
        const int64_t n = (int64_t) p.ids.size();
        const int64_t reused = std::max<int64_t>(
            0, std::min<int64_t>(jget(x, "reused").is_number() ? x["reused"].get<int64_t>() : 0, n - 1));
        if (!send("message_delta", {{"type", "message_delta"},
                                    {"delta", {{"stop_reason", stop}, {"stop_sequence", jget(x, "stop_sequence")}}},
                                    {"usage",
                                     {{"input_tokens", n - reused},
                                      {"cache_read_input_tokens", reused},
                                      {"output_tokens", x["completion_tokens"]}}}}))
            return false;
        return send("message_stop", {{"type", "message_stop"}});
    };
    svc.run(p, tools, req, cancel, force, sink);
}

json anthropic_collect(const std::vector<std::pair<std::string, json>>& events) {
    json msg;
    std::vector<json> blocks;
    for (const auto& [name, e] : events) {
        if (name == "message_start") {
            msg = e["message"];
        } else if (name == "content_block_start") {
            blocks.push_back(e["content_block"]);
        } else if (name == "content_block_delta") {
            const json& d = e["delta"];
            json& b = blocks.back();
            const std::string type = jstr(d, "type");
            if (type == "text_delta") b["text"] = b["text"].get<std::string>() + d["text"].get<std::string>();
            else if (type == "thinking_delta")
                b["thinking"] = b["thinking"].get<std::string>() + d["thinking"].get<std::string>();
            else b["_json"] = jstr(b, "_json") + d["partial_json"].get<std::string>();   // parsed when complete
        } else if (name == "content_block_stop" && !blocks.empty() && blocks.back().contains("_json")) {
            json& b = blocks.back();
            std::string text = b["_json"].get<std::string>();
            b.erase("_json");
            json input;
            if (py_loads(text.empty() ? "{}" : text, input)) b["input"] = input;
            else blocks.pop_back();   // a call the output ended inside (#211): it has no input to give
        } else if (name == "message_delta") {
            msg["stop_reason"] = e["delta"]["stop_reason"];
            msg["stop_sequence"] = jget(e["delta"], "stop_sequence");
            for (auto it = e["usage"].begin(); it != e["usage"].end(); ++it) msg["usage"][it.key()] = it.value();
        }
    }
    msg["content"] = blocks;
    return msg;
}

void run_with_mcp(Service& svc, const std::shared_ptr<McpHub>& hub, json messages, const json& tools, const json& kw,
                  Prepared p, int64_t max_req, const json& sampling, const std::shared_ptr<Cancel>& cancel_owner,
                  const std::set<std::string>& mcp_names, const Sink& sink) {
    Cancel& cancel = *cancel_owner;
    const int64_t max_rounds = hub->settings["max_rounds"].get<int64_t>();
    int64_t total = 0, rounds = 0;
    json done;
    for (;;) {
        std::string text, reasoning;
        std::vector<std::shared_ptr<ToolCall>> calls;
        int own_calls = 0;
        bool gone = false;
        svc.run(p, tools, sampling, cancel, std::nullopt, [&](SinkKind kind, const json& x, const Event* ev) -> bool {
            if (kind == SinkKind::kDone) {
                done = x;
                return true;
            }
            if (kind == SinkKind::kEvent) {
                if (ev->call != nullptr && mcp_names.count(ev->call->name)) {
                    if (ev->kind == EventKind::kToolStart) {   // the model has started writing a call: said at once
                        if (!sink(SinkKind::kMcp, {{"event", "start"}, {"id", ev->call->id}, {"name", ev->call->name}},
                                  nullptr))
                            return !(gone = true);
                    } else if (ev->kind == EventKind::kToolCall) {
                        calls.push_back(ev->call);
                    }
                    return true;   // its argument pieces are not streamed to the client
                }
                if (ev->kind == EventKind::kToolCall) ++own_calls;
                else if (ev->kind == EventKind::kContent) text += ev->text;
                else if (ev->kind == EventKind::kReasoning) reasoning += ev->text;
            }
            if (!sink(kind, x, ev)) return !(gone = true);
            return true;
        });
        if (gone || done.is_null()) return;
        total += done["completion_tokens"].get<int64_t>();
        bool run_them = !calls.empty() && !own_calls && jstr(done, "finish") == "stop" && !cancel.is_set();
        if (run_them && rounds >= max_rounds) {
            if (!sink(SinkKind::kMcp, {{"event", "limit"}, {"max_rounds", max_rounds}}, nullptr)) return;
            run_them = false;
        }
        if (!run_them) {
            for (const auto& c : calls)   // announced, never run: closed in the client's view
                if (!sink(SinkKind::kMcp,
                          {{"event", "result"},
                           {"id", c->id},
                           {"ok", false},
                           {"skipped", true},
                           {"text", "not run"},
                           {"chars", 0},
                           {"truncated", false},
                           {"ms", 0}},
                          nullptr))
                    return;
            break;
        }
        ++rounds;
        std::vector<json> results;   // each tool message's content
        const McpMedia media = [&svc](const json& m) { return tool_medium(svc, m); };
        for (const auto& c : calls) {
            const auto routes = hub->routes();
            const auto it = routes.find(c->name);
            const json server =
                it != routes.end() && it->second.first != nullptr ? json(it->second.first->name) : json(nullptr);
            const std::string tool = it != routes.end() ? it->second.second : c->name;
            if (!sink(SinkKind::kMcp,
                      {{"event", "call"},
                       {"id", c->id},
                       {"name", c->name},
                       {"server", server},
                       {"tool", tool},
                       {"arguments", c->arguments},
                       {"round", rounds}},
                      nullptr))
                return;
            // the call runs on a thread while heartbeats go out: they reach the client as keep-alives, which is how a
            // client that went away (the web app's Stop) is noticed during a slow tool
            struct Box {
                std::mutex mu;
                std::condition_variable cv;
                bool finished = false, cancelled = false;
                json result;
                std::string error;
            };
            auto box = std::make_shared<Box>();
            std::thread([box, hub, name = c->name, args = c->arguments, cancel_owner, media] {
                json r;
                bool cancelled = false;
                std::string error;
                try {
                    r = hub->call(name, args, cancel_owner.get(), media);
                } catch (const McpCancelled&) {
                    cancelled = true;
                } catch (const std::exception& e) {
                    error = e.what();
                }
                std::lock_guard<std::mutex> lk(box->mu);
                box->result = std::move(r);
                box->cancelled = cancelled;
                box->error = std::move(error);
                box->finished = true;
                box->cv.notify_all();
            }).detach();
            for (;;) {
                std::unique_lock<std::mutex> lk(box->mu);
                if (box->cv.wait_for(lk, std::chrono::seconds(1), [&] { return box->finished; })) break;
                lk.unlock();
                if (!sink(SinkKind::kPing, nullptr, nullptr)) {
                    cancel.set();   // the client is gone: the tool is stopped too
                    std::unique_lock<std::mutex> wait(box->mu);
                    box->cv.wait_for(wait, std::chrono::seconds(10), [&] { return box->finished; });
                    return;
                }
            }
            if (box->cancelled || !box->error.empty()) {
                if (!box->error.empty()) throw std::runtime_error(box->error);
                break;
            }
            const json& r = box->result;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.1f", r["ms"].get<double>() / 1000);
            std::string chars = std::to_string(r["chars"].get<int64_t>());
            for (int i = (int) chars.size() - 3; i > 0; i -= 3) chars.insert((size_t) i, ",");
            int pictures = 0, videos = 0;
            for (const auto& part : r.contains("content") ? r["content"] : json::array()) {
                pictures += jstr(part, "type") == "image_url";
                videos += jstr(part, "type") == "video_url";
            }
            log_line("tool " + c->name + ": " + (truthy(r["ok"]) ? "ok" : "error") + ", " + chars + " characters" +
                     (pictures ? ", " + std::to_string(pictures) + (pictures > 1 ? " pictures" : " picture") : "") +
                     (videos ? ", " + std::to_string(videos) + (videos > 1 ? " videos" : " video") : "") + " in " +
                     buf + " s" + (truthy(r["truncated"]) ? " (truncated for the model)" : ""));
            // the parts as a client's history brings them back (the web app sends the event's "content")
            results.push_back(r.contains("content") ? parts_of(r["content"]) : r["text"]);
            json ev = {{"event", "result"}, {"id", c->id}};
            for (const char* k : {"ok", "text", "chars", "truncated", "ms", "content"})
                if (r.contains(k)) ev[k] = r[k];
            if (!sink(SinkKind::kMcp, ev, nullptr)) return;
        }
        if (cancel.is_set() || results.size() < calls.size()) {
            done["finish"] = "cancel";
            break;
        }
        json call_list = json::array();
        for (const auto& c : calls)
            call_list.push_back({{"function", {{"name", c->name}, {"arguments", c->arguments}}}});
        json assistant = {{"role", "assistant"}, {"content", std::string(strip(text))}};
        if (!reasoning.empty()) assistant["reasoning_content"] = std::string(strip(reasoning));
        assistant["tool_calls"] = call_list;
        messages.push_back(assistant);
        for (const auto& r : results) messages.push_back({{"role", "tool"}, {"content", r}});
        try {
            p = svc.prepare(messages, tools, kw, max_req, std::nullopt, nullptr, &cancel);
        } catch (const ClientGone&) {   // #1999: the client left while a picture was prepared
            done["finish"] = "cancel";
            break;
        }
    }
    json last = done;
    last["completion_tokens"] = total;
    last["prompt_tokens"] = p.ids.size();
    sink(SinkKind::kDone, last, nullptr);
}

void debug_request(const std::string& api, const json& req, const json& messages, const json& tools, int64_t max_new,
                   bool thinking, size_t prompt_tokens) {
    if (std::getenv("LAMINA_DEBUG") == nullptr || !*std::getenv("LAMINA_DEBUG")) return;
    const json last = messages.empty() ? json::object() : messages.back();
    std::string body;
    const json& content = jget(last, "content");
    if (content.is_array()) {
        for (const auto& p : content)
            body += (body.empty() ? "" : " ") + (p.is_object() ? jstr(p, "text") : std::string());
    } else if (content.is_string()) {
        body = content.get<std::string>();
    }
    std::string preview;
    size_t chars = 0;
    for (size_t i = 0; i < body.size() && chars < 80; ++chars) {
        size_t n = 1;
        utf8_at(body, i, &n);
        preview += body.substr(i, n);
        i += n;
    }
    preview = replace_all(preview, "\n", " ");
    log_line("req " + api + ": msgs=" + std::to_string(messages.size()) +
             " tools=" + std::to_string(tools.is_array() ? tools.size() : 0) + " max_tokens_raw=" +
             py_repr_value(jget(req, "max_tokens")) + "/" + py_repr_value(jget(req, "max_completion_tokens")) +
             " max_new=" + std::to_string(max_new) + " thinking=" + (thinking ? "True" : "False") + " stream=" +
             (truthy(jget(req, "stream")) ? "True" : "False") + " prompt_tokens=" + std::to_string(prompt_tokens) +
             " last=" + py_repr_value(jget(last, "role")) + ":" + py_repr_value(json(preview)));
}

}   // namespace lamina
