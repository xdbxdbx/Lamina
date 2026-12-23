// src/server/http_openai.cpp - OpenAI's Chat Completions route, and llama-server's own: tokenize, detokenize,
// apply-template, and the scored choice (/v1/choose).
#include "http_exchange.hpp"

#include "api.hpp"
#include "frontend.hpp"
#include "mcp.hpp"
#include "structured.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace lamina::http {
namespace {
constexpr double kMcpStartWaitS = 10;   // the MCP servers still starting, waited for once

/// a failure after the response started: the event before [DONE], data: {"error": {"type", "code", "message"}}
/// (nullopt: the stream ends, its console line says why)
std::optional<json> stream_error(const Failure& f) {
    switch (f.kind) {
        case Failure::Kind::kDied: return error_json(f.told, "server_error");
        case Failure::Kind::kQueueWait: return error_json(f.what, "rate_limit_error", "queue_wait_timeout");
        case Failure::Kind::kStructured:
            return error_json(f.what, "structured_output_failed", "structured_output_failed");
        case Failure::Kind::kGpuBusy: {   // a refusal worth retrying (a full K/V pool's): its code, and the wait
            json e = error_json(f.what, "server_error", f.code);
            if (f.retry_after) e["error"]["retry_after"] = f.retry_after;
            return e;
        }
        default:   // the engine's ERR after the stream started: no 400 now
            if (f.invalid()) return error_json(f.what, "server_error");
            return std::nullopt;
    }
}

// ---- logit_bias (upstream's serve/logit_bias.py's checks), refused before streaming where it is wrong: {"<id>":
// bias}, a bias within +-100, -100 a ban (false a ban too, in the pair list's form)
json normalize_bias(const json& value, int64_t vocab) {
    json out = json::object();
    if (value.is_null()) return out;
    std::vector<std::pair<json, json>> entries;
    const bool pairs = value.is_array();
    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) entries.emplace_back(json(it.key()), it.value());
    } else if (pairs) {
        for (const auto& e : value) {
            if (!e.is_array() || e.size() != 2) throw RequestError("logit_bias: each entry must be [token_id, bias]");
            entries.emplace_back(e[0], e[1]);
        }
    } else {
        throw RequestError("logit_bias: expected an object or a list of [token_id, bias] pairs");
    }
    int64_t bans = 0;
    for (auto& [token, bias] : entries) {
        std::string t = token.is_string()           ? token.get<std::string>()
                        : token.is_number_integer() ? std::to_string(token.get<int64_t>())
                                                    : "";
        if (t.empty() || !std::all_of(t.begin(), t.end(), ::isdigit) || t.size() > 10)
            throw RequestError("logit_bias: token IDs must be non-negative integers");
        const int64_t id = std::stoll(t);
        if (id > 2147483647 || (vocab > 0 && id >= vocab))
            throw RequestError("logit_bias: token ID outside the model vocabulary");
        if (out.contains(std::to_string(id))) throw RequestError("logit_bias: duplicate token ID");
        json b = bias;
        if (pairs && b.is_boolean() && !b.get<bool>()) b = -LaminaEngine::kBiasMax;
        if (b.is_boolean() || !b.is_number() || !std::isfinite(b.get<double>()) ||
            std::fabs(b.get<double>()) > LaminaEngine::kBiasMax)
            throw RequestError(
                "logit_bias: biases must be finite numbers between -100 and 100; false is a pair-list ban");
        out[std::to_string(id)] = b.get<double>();
        bans += b.get<double>() == -LaminaEngine::kBiasMax;
    }
    if (vocab > 0 && bans == vocab) throw RequestError("logit_bias: cannot ban the entire vocabulary");
    return out;
}

/// well-formed UTF-8: no overlong forms, surrogates or code points past U+10FFFF
bool valid_utf8(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        const size_t n = c < 0x80                 ? 0
                         : c >= 0xC2 && c <= 0xDF ? 1
                         : c >= 0xE0 && c <= 0xEF ? 2
                         : c >= 0xF0 && c <= 0xF4 ? 3
                                                  : 9;
        if (n == 9 || i + n >= s.size() + (n == 0)) return false;
        for (size_t k = 1; k <= n; ++k)
            if (((unsigned char) s[i + k] & 0xC0) != 0x80) return false;
        const unsigned char d = n > 0 ? (unsigned char) s[i + 1] : 0;
        if ((c == 0xE0 && d < 0xA0) || (c == 0xED && d > 0x9F) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d > 0x8F))
            return false;
        i += n + 1;
    }
    return true;
}

}   // namespace

void post_openai(std::shared_ptr<Exchange> xp, json req) {
    Exchange& x = *xp;
    Service& svc = x.svc;
    req = svc.with_shared(req, "openai");
    json bias = normalize_bias(jget(req, "logit_bias"), svc.tok.n_vocab());   // a bad one: a 400 before the model loads
    Converted conv = openai_to_messages(req, svc.convert_options());
    json messages = std::move(conv.messages), tools = std::move(conv.tools);
    const json kw = std::move(conv.kwargs);
    x.no_local_images(messages);
    if (tool_choice_of(jget(req, "tool_choice")).first == "none")
        tools = nullptr;                                                                     // as the Responses
                                                                                             // route: none offered
    const std::optional<std::string> force = forced_call(jget(req, "tool_choice"), tools);   // a bad value: a 400 now
    auto [formatted, validator] = prepare_format(jget(req, "response_format"), messages, false, xp->req.body,
                                                 {"response_format", "json_schema", "schema"});
    messages = std::move(formatted);
    if (validator != nullptr && (truthy(tools) || truthy(jget(req, "lamina_mcp"))))
        throw RequestError("structured response_format with tools/MCP is not supported");
    const int64_t max_req =
        py_int(first_truthy({&jget(req, "max_completion_tokens"), &jget(req, "max_tokens")}));   // 0/-1: the rest
    int64_t max_new = max_req;
    req.erase(LaminaEngine::kSlotKey);
    const json& id_slot_v = jget(req, "id_slot");
    std::optional<int64_t> id_slot;
    if (!id_slot_v.is_null()) {
        if (!is_int(id_slot_v)) throw RequestError("id_slot must be an integer");
        id_slot = id_slot_v.get<int64_t>();
        if (*id_slot < -1) throw RequestError("id_slot must be -1 or a non-negative slot index");
    }
    check_fields(svc, req);   // a bad one is a 400 before the model loads
    svc.load();
    if (id_slot && *id_slot >= 0) {
        const int64_t total_slots = std::max(1, svc.engine->batch());
        if (*id_slot >= total_slots)
            throw RequestError("id_slot " + std::to_string(*id_slot) + " is out of range (total_slots=" +
                               std::to_string(total_slots) + ")");
        if (svc.engine->batch() > 0) req[LaminaEngine::kSlotKey] = (int) *id_slot;
    }
    if (!bias.empty()) {   // the engine's to add; a window's batch slots share one sampler chain
        if (svc.engine->batch())
            throw RequestError("logit_bias: continuous batching is not supported; run without --batch");
        req[LaminaEngine::kBiasKey] = std::move(bias);
    }
    bool use_mcp = jget(req, "lamina_mcp") == true && svc.mcp != nullptr;   // the web app's opt-in
    std::set<std::string> own;                                              // #592: a second line of defence
    if (tools.is_array())
        for (const auto& t : tools)
            if (t.is_object() && jget(t, "name").is_string()) own.insert(t["name"].get<std::string>());
    json extra = json::array();
    if (use_mcp) {
        if (!x.own_page("MCP tools can be used")) return;   // tools run with the user's rights on this PC
        svc.mcp->wait(kMcpStartWaitS);                      // servers still starting (only right after start)
        extra = svc.mcp->template_tools(own);               // the request's own tools win a name clash
        use_mcp = !extra.empty();
        json all = tools.is_array() ? tools : json::array();
        for (const auto& t : extra) all.push_back(t);
        tools = all.empty() ? json(nullptr) : all;
    }
    if (force && use_mcp) throw RequestError("a forced tool_choice with MCP tools is not supported");
    check_lora(svc, req);                // a "lora" list the adapters do not take (the engine's)
    Cancel& cancel = x.watch_client();   // #430 #431 (#1999: before prepare, which can take long)
    Prepared p = svc.prepare(messages, tools, kw, max_new, force, &req, &cancel);
    debug_request("openai", req, messages, tools, p.max_new, p.thinking, p.ids.size());
    std::set<std::string> mcp_names;
    for (const auto& t : extra) mcp_names.insert(jstr(t, "name"));
    auto runner = std::make_shared<Runner>();
    if (use_mcp) {
        auto hub = svc.mcp;
        *runner = [&svc, hub, messages, tools, kw, p, max_req, req, cancel = x.cancel, mcp_names](const Sink& sink) {
            run_with_mcp(svc, hub, messages, tools, kw, p, max_req, req, cancel, mcp_names, sink);
        };
    }
    std::shared_ptr<const Validator> keep_validator = validator;
    auto produce = [xp, req, p, tools, force, runner, use_mcp, keep_validator](const ChunkSink& out) {
        Exchange& x = *xp;
        auto captured = [&](const json* c) {
            if (c != nullptr) x.capture("openai", *c);
            return out(c);
        };
        if (keep_validator != nullptr) {
            StructuredBuffer buf(keep_validator.get(), captured);
            const ChunkSink in = buf.sink();
            bool gone = false;
            openai_chunks(x.svc, req, p, tools, *x.cancel, nullptr, force,
                          [&](const json* c) { return in(c) || !(gone = true); });
            if (!gone) buf.finish();
        } else {
            openai_chunks(x.svc, req, p, tools, *x.cancel, use_mcp ? runner.get() : nullptr, force, captured);
        }
    };
    if (!truthy(jget(req, "stream"))) {
        std::vector<json> chunks;
        produce([&](const json* c) {
            if (c != nullptr) chunks.push_back(*c);
            return true;
        });
        x.reply(200, openai_collect(chunks));
        return;
    }
    stream(xp, [xp, produce](httplib::DataSink& sink) {
        Exchange& x = *xp;
        bool gone = false;
        auto fail = [&](const json& err) {
            x.note({{"error", err["error"]}});
            write(sink, "data: " + py_dumps(err) + "\n\ndata: [DONE]\n\n");
        };
        try {
            produce([&](const json* c) {
                const bool ok = write(sink, c == nullptr ? std::string(": keep-alive\n\n")   // an SSE comment
                                                         : "data: " + py_dumps(*c, false) + "\n\n");
                if (!ok) gone = true;
                return ok;
            });
            if (gone) {
                x.note({{"outcome", "disconnected"}});
                x.svc.note_client_disconnect(*x.cancel);   // the client went away: the engine stops
                return;
            }
            write(sink, "data: [DONE]\n\n");
        } catch (...) {   // mid-stream: said, then the stream ends properly
            const std::optional<json> err = stream_error(current_failure());
            if (!err) throw;
            fail(*err);
        }
    });
}

void post_tokenize(Exchange& x, const json& req) {
    // llama-server's: a text's ids, the control tokens' texts read as the tokens unless "parse_special" is false (this
    // vocabulary adds no BOS: "add_special" changes nothing); "with_pieces": each id with its text, or its bytes when
    // they are no whole UTF-8 characters
    const json& content = jget(req, "content");
    if (!content.is_string()) throw RequestError("content must be a string");
    const json& special = jget(req, "parse_special");
    const std::vector<int32_t> ids =
        x.svc.tok.encode(content.get<std::string>(), !special.is_boolean() || special.get<bool>());
    json tokens = json::array();
    for (const int32_t id : ids) {
        if (!truthy(jget(req, "with_pieces"))) {
            tokens.push_back(id);
            continue;
        }
        const std::string& piece = x.svc.tok.token_bytes(id);
        json bytes = json::array();
        for (const char c : piece) bytes.push_back((int) (unsigned char) c);
        tokens.push_back({{"id", id}, {"piece", valid_utf8(piece) ? json(piece) : bytes}});
    }
    x.reply(200, {{"tokens", tokens}});
}

void post_detokenize(Exchange& x, const json& req) {
    // llama-server's: the text of a list of ids
    const json& tokens = jget(req, "tokens");
    if (!tokens.is_array()) throw RequestError("tokens must be a list of token ids");
    std::vector<int32_t> ids;
    for (const json& t : tokens) {
        if (!t.is_number_integer() || t.get<int64_t>() < 0 || t.get<int64_t>() >= x.svc.tok.n_vocab())
            throw RequestError("tokens must be a list of token ids below " + std::to_string(x.svc.tok.n_vocab()));
        ids.push_back((int32_t) t.get<int64_t>());
    }
    x.reply(200, {{"content", x.svc.tok.decode(ids)}});
}

void post_apply_template(Exchange& x, json req) {
    // llama-server's: the prompt a chat request is read as (its messages, tools, response format and template
    // variables, as POST /v1/chat/completions takes them)
    Service& svc = x.svc;
    req = svc.with_shared(req, "openai");
    Converted conv = openai_to_messages(req, svc.convert_options());
    if (tool_choice_of(jget(req, "tool_choice")).first == "none") conv.tools = nullptr;
    auto formatted = prepare_format(jget(req, "response_format"), conv.messages, false, x.req.body,
                                    {"response_format", "json_schema", "schema"})
                         .first;
    x.reply(200, {{"prompt", svc.render_prompt(formatted, conv.tools, conv.kwargs)}});
}

void post_choose(Exchange& x, const json& req) {
    x.no_local_images(openai_to_messages(req, x.svc.convert_options()).messages);
    Cancel& cancel = x.watch_client();
    x.reply(200, x.svc.choose(req, cancel));
}

}   // namespace lamina::http
