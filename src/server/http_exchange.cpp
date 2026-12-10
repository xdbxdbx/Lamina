// src/server/http_exchange.cpp - one request's exchange, the streamed answer, the error answers' forms
// (http_exchange.hpp).
#include "http_exchange.hpp"

#include "frontend.hpp"
#include "log.hpp"
#include "net.hpp"
#include "responses.hpp"
#include "structured.hpp"
#include "vision.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <thread>

namespace lamina::http {
namespace {
constexpr const char* kCorsMaxAge = "600";   // a CORS preflight's answer is cached this long (s)
constexpr size_t kControlBodyMax = 65536;
}   // namespace

/// stops a request's disconnect watcher
struct Watch {
    Cancel stop;
    std::thread t;
    ~Watch() {
        stop.set();
        if (t.joinable()) t.join();
    }
};

/// llama-server's error answer, {"error": {"type": type, "code": code, "message": message}}: the type and the
/// code where given
json error_json(const std::string& message, std::string_view type, std::string_view code) {
    json e = json::object();
    if (!type.empty()) e["type"] = type;
    if (!code.empty()) e["code"] = code;
    e["message"] = message;
    return {{"error", e}};
}
/// int() of a request field: an int, a float (truncated), a bool or a string of digits; RequestError otherwise
int64_t py_int(const json& v) {
    // Python's int has no bound: a value past int64's is the same "as many as fit" for every limit read with this
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max(), kMin = std::numeric_limits<int64_t>::min();
    if (v.is_boolean()) return v.get<bool>() ? 1 : 0;
    if (v.is_number_unsigned()) return (int64_t) std::min<uint64_t>(v.get<uint64_t>(), (uint64_t) kMax);
    if (v.is_number_integer()) return v.get<int64_t>();
    if (v.is_number_float()) {
        const double d = v.get<double>();
        if (!std::isfinite(d)) throw RequestError("cannot convert float " + py_repr(d) + " to integer");
        return clamp_i64(d);
    }
    if (v.is_string()) {
        const std::string s(strip(v.get<std::string>()));
        size_t i = s.size() && (s[0] == '-' || s[0] == '+') ? 1 : 0;
        bool ok = i < s.size();
        for (size_t j = i; j < s.size(); ++j)
            ok = ok && ((s[j] >= '0' && s[j] <= '9') || (s[j] == '_' && j > i && j + 1 < s.size()));
        if (ok) {
            const std::string digits = replace_all(s.substr(s[0] == '+' ? 1 : 0), "_", "");
            int64_t out = 0;
            if (std::from_chars(digits.data(), digits.data() + digits.size(), out).ec == std::errc::result_out_of_range)
                return digits[0] == '-' ? kMin : kMax;
            return out;
        }
        throw RequestError("invalid literal for int() with base 10: " + py_repr_value(v));
    }
    throw RequestError("int() argument must be a string, a bytes-like object or a real number, not '" +
                       std::string(v.is_null()    ? "NoneType"
                                   : v.is_array() ? "list"
                                                  : "dict") +
                       "'");
}

/// `or` of request fields as Python reads them: the first truthy one
const json& first_truthy(std::initializer_list<const json*> vs) {
    static const json zero = 0;
    for (const json* v : vs)
        if (truthy(*v)) return *v;
    return zero;
}

/// the API key a request sends: "Authorization: Bearer KEY", else x-api-key (Anthropic's)
namespace {
/// a check's failure as a FieldError naming `field` (nullptr: its message's start, up to the colon)
void named(const char* field, const std::function<void()>& check) {
    try {
        check();
    } catch (const std::invalid_argument& e) {
        const std::string m = e.what();
        throw FieldError(field != nullptr ? field : m.substr(0, m.find(':')), m);
    }
}
}   // namespace

void check_fields(Service& svc, json& req) {
    named("reasoning_budget_tokens", [&] { svc.reasoning_budget(req); });
    named("stop", [&] { stop_strings(req); });
    named(nullptr, [&] { check_request_sampling(req); });
}

void check_lora(Service& svc, const json& req) {
    named(nullptr, [&] { svc.check_lora(req); });
}

std::string given_key(const httplib::Request& req) {
    const std::string auth = req.get_header_value("Authorization");
    return lower(auth.substr(0, 7)) == "bearer " ? std::string(strip(auth.substr(7)))
                                                 : req.get_header_value("x-api-key");
}

Failure current_failure() {
    using K = Failure::Kind;
    const auto of = [](K kind, const std::exception& e) {
        Failure f;
        f.kind = kind;
        f.what = f.told = e.what();
        return f;
    };
    try {
        throw;
    } catch (const responses::ResponsesError& e) {
        Failure f = of(K::kResponses, e);
        f.status = e.status;
        f.body = e.body();
        return f;
    } catch (const EngineNonFinite& e) {
        return of(K::kNonFinite, e);
    } catch (const ToolCallError& e) {
        return of(K::kToolCall, e);
    } catch (const std::invalid_argument& e) {   // Python's ValueError
        return of(K::kInvalid, e);
    } catch (const ModelBusy& e) {
        return of(K::kModelBusy, e);
    } catch (const QueueWaitExpired& e) {
        return of(K::kQueueWait, e);
    } catch (const StructuredOutputError& e) {
        return of(K::kStructured, e);
    } catch (const GpuBusy& e) {
        Failure f = of(K::kGpuBusy, e);
        f.retry_after = e.retry_after;
        f.code = e.code;
        return f;
    } catch (const EngineStarting& e) {
        return of(K::kStarting, e);
    } catch (const json::exception& e) {
        return of(K::kMalformed, e);
    } catch (const EngineDied& e) {
        Failure f = of(K::kDied, e);
        f.told = died_text(e);
        return f;
    } catch (const EngineStuck& e) {
        return of(K::kStuck, e);
    } catch (const ClientGone& e) {
        return of(K::kGone, e);
    } catch (const std::exception& e) {
        return of(K::kOther, e);
    } catch (...) {
        return {};
    }
}

// ============================================================================================ one request
Exchange::Exchange(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res)
    : svc(svc), server(server), req(req), res(res), ticket(svc.turn_tickets.fetch_add(1)), queued_at(mono()) {
    path = req.path;
    while (!path.empty() && path.back() == '/') path.pop_back();
}

Exchange::~Exchange() {
    try {
        finish();
    } catch (...) {}
}

std::optional<std::string> Exchange::param(const char* name) const {
    if (!req.has_param(name)) return std::nullopt;
    return req.get_param_value(name);
}

void Exchange::note(const json& values) {
    if (record == nullptr) return;
    std::lock_guard<std::mutex> lk(svc.status_mu);
    for (auto it = values.begin(); it != values.end(); ++it) (*record)[it.key()] = it.value();
}

void Exchange::cors() {
    if (svc.opt.cors_origins.empty() || !starts_with(path, "/v1/")) return;
    const std::string origin(rstrip_chars(header("Origin"), "/"));
    std::string allow;
    if (std::find(svc.opt.cors_origins.begin(), svc.opt.cors_origins.end(), "*") != svc.opt.cors_origins.end()) {
        allow = "*";
    } else if (!origin.empty() && std::find(svc.opt.cors_origins.begin(), svc.opt.cors_origins.end(), origin) !=
                                      svc.opt.cors_origins.end()) {
        allow = origin;
        res.set_header("Vary", "Origin");
    } else {
        return;
    }
    res.set_header("Access-Control-Allow-Origin", allow);
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    const std::string asked = header("Access-Control-Request-Headers");   // "*" does not cover Authorization
    res.set_header("Access-Control-Allow-Headers",
                   asked.empty() ? "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta" : asked);
    res.set_header("Access-Control-Max-Age", kCorsMaxAge);
}

void Exchange::reply(int code, const json& obj, const json& headers, std::optional<int> retry_after) {
    if (record != nullptr) {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        (*record)["http_status"] = code;
        const std::string raw = py_dumps(obj, false, false, 2);
        (*record)["response"] = head_chars(raw, kRecordMax);
        (*record)["response_truncated"] = utf8_len(raw) > kRecordMax;
        for (const char* key : {"error", "usage", "timings"})
            if (obj.is_object() && obj.contains(key)) (*record)[key] = obj[key];
    }
    res.status = code;
    for (auto it = headers.begin(); it != headers.end(); ++it) res.set_header(it.key(), py_str(it.value()));
    if (retry_after) res.set_header("Retry-After", std::to_string(*retry_after));
    cors();
    res.set_content(py_dumps(obj, false), "application/json");
}

void Exchange::raw(int code, std::string body, const char* type, const char* cache) {
    res.status = code;
    if (cache != nullptr) res.set_header("Cache-Control", cache);
    res.set_content(std::move(body), type);
}

bool Exchange::authorized() {
    if (!truthy(svc.opt.api_key) || key_matches(given_key(req), svc.opt.api_key)) return true;
    reply(401, error_json("missing or wrong API key", "authentication_error"));
    return false;
}

bool Exchange::foreign_origin() {
    const std::string origin(rstrip_chars(header("Origin"), "/"));
    if (origin.empty()) return false;
    const size_t sep = origin.find("://");
    const std::string rest = sep == std::string::npos ? origin : origin.substr(sep + 3);
    return rest != header("Host") && std::find(svc.opt.trusted_origins.begin(), svc.opt.trusted_origins.end(),
                                               origin) == svc.opt.trusted_origins.end();
}

bool Exchange::foreign_page(bool json_body) {
    const std::string origin = header("Origin");
    if (truthy(svc.opt.api_key) || origin.empty()) return false;
    std::vector<std::string> origins = svc.opt.trusted_origins;
    origins.insert(origins.end(), svc.opt.cors_origins.begin(), svc.opt.cors_origins.end());
    if (!origin_allowed(origin, header("Host"), svc.opt.host_names, origins)) {
        log_line("refused an API request from the web page " + py_repr_value(json(origin)) +
                 " (no API key; add its "
                 "host to \"allowed_hosts\" or its origin to \"cors_origins\" in the config)");
        reply(403, {{"error",
                     {{"type", "forbidden"},
                      {"message", "web pages of " + origin +
                                      " may not use this server without an API key; set "
                                      "\"api_key\", or add the page's host to \"allowed_hosts\" (or its origin to "
                                      "\"cors_origins\") in the config"}}}});
        return true;
    }
    const std::string type = lower(header("Content-Type"));
    if (json_body && !starts_with(type, "application/json")) {
        reply(415, error_json("send application/json"));
        return true;
    }
    if (!json_body && (type.empty() || starts_with(type, "text/plain") || starts_with(type, "multipart/form-data") ||
                       starts_with(type, "application/x-www-form-urlencoded"))) {
        reply(415, error_json("send the bytes with their media type (image/..., video/..., or "
                              "application/octet-stream)"));
        return true;
    }
    return false;
}

bool Exchange::own_page(const std::string& what) {
    if (!starts_with(header("Content-Type"), "application/json")) {
        reply(415, error_json("send application/json"));
        return false;
    }
    if (foreign_origin()) {
        reply(403, {{"error",
                     {{"message", what + " only from Lamina's own page (or an origin in the config's "
                                         "trusted_origins)"}}}});
        return false;
    }
    return true;
}

void Exchange::no_local_images(const json& messages) {
    if (!foreign_origin()) return;
    for (const MediaRef& m : media_of(messages))
        if (!starts_with(m.source, "data:") && !starts_with(m.source, "http://") &&
            !starts_with(m.source, "https://") && !starts_with(m.source, kMediaScheme))   // (an upload: its own bytes)
            throw RequestError(std::string("a web page of another origin cannot have a file read as ") +
                               (m.video ? "a video" : "an image") +
                               ": send it as a data: URL or upload it (POST /v1/media), or add the page's origin to "
                               "the config's trusted_origins");
}

bool Exchange::control_body() {
    if (req.body.size() <= kControlBodyMax) return true;
    reply(413, error_json("control request body is limited to 64 KiB"));
    return false;
}

Cancel& Exchange::watch_client() {
    cancel = std::make_shared<Cancel>();
    cancel->ticket = ticket;   // the request waits for the engine from when it came, not from when its prompt was read
    cancel->queued_at = queued_at;
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        svc.active_cancels.insert(cancel.get());
    }
    watch = std::make_shared<Watch>();
    Watch* w = watch.get();
    Cancel* c = cancel.get();
    w->t = std::thread([this, w, c] {
        while (!w->stop.wait(0.5) && !c->is_set()) {
            if (req.is_connection_closed()) {
                note({{"outcome", "disconnected"}});
                svc.note_client_disconnect(*c);
                return;
            }
        }
    });
    return *cancel;
}

void Exchange::finish() {
    if (finished) return;
    finished = true;
    if (reserved) svc.release_inference();
    watch.reset();
    if (cancel != nullptr) {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        svc.active_cancels.erase(cancel.get());
    }
    if (record != nullptr) {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        json& r = *record;
        r["wallclock_s"] = py_round(mono_s() - r["_clock"].get<double>(), 3);
        r["finished_at"] = now_s();
        r["state"] = truthy(jget(r, "error")) ? json("error")
                     : r.contains("outcome")  ? r["outcome"]
                                              : json("completed");
    }
    svc.end_request();
}

void Exchange::capture(const std::string& api, const json& item) {
    if (record == nullptr) return;
    std::string content, reasoning;
    json usage, timings;
    if (api == "openai") {
        const json& d = item["choices"][0]["delta"];
        content = jstr(d, "content");
        reasoning = jstr(d, "reasoning_content");
        usage = jget(item, "usage");
        timings = jget(item, "timings");
    } else if (api == "responses") {
        const std::string kind = jstr(item, "type");
        if (kind == "response.output_text.delta") content = jstr(item, "delta");
        if (kind == "response.reasoning_text.delta") reasoning = jstr(item, "delta");
        usage = jget(jget(item, "response"), "usage");
    } else {
        const json& d = jget(item, "delta");
        content = jstr(d, "text");
        reasoning = jstr(d, "thinking");
        usage = jget(item, "usage");
    }
    std::lock_guard<std::mutex> lk(svc.status_mu);
    json& r = *record;
    for (const auto& [name, value] :
         {std::pair<const char*, const std::string&>{"output", content}, {"reasoning", reasoning}}) {
        if (value.empty()) continue;
        const std::string combined = r[name].get<std::string>() + value;
        r[name] = head_chars(combined, kRecordMax);
        const std::string t = std::string(name) + "_truncated";
        r[t] = r[t].get<bool>() || utf8_len(combined) > kRecordMax;
    }
    if (truthy(usage)) r["usage"] = usage;
    if (truthy(timings)) r["timings"] = timings;
}

void Exchange::sse_headers() {
    note({{"http_status", 200}});
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");   // nginx and similar proxies pass each event at once
    cors();
}

void Exchange::fail(const ErrorAnswer& a) {
    if (!a.note.is_null()) note(a.note);
    if (!a.log.empty()) log_line(a.log);
    if (a.status != 0) reply(a.status, a.body, json::object(), a.retry_after);
}

/// a streamed answer: the provider runs the generation on the connection's thread after the route returned; the
/// Exchange's state outlives the route through this
struct Stream {
    std::shared_ptr<Exchange> x;
    std::function<void(httplib::DataSink&)> body;
};

void stream(std::shared_ptr<Exchange> x, std::function<void(httplib::DataSink&)> body) {
    x->streaming = true;
    x->sse_headers();
    auto s = std::make_shared<Stream>(Stream{x, std::move(body)});
    x->res.set_chunked_content_provider(
        "text/event-stream",
        [s](size_t, httplib::DataSink& sink) {
            try {
                s->body(sink);
            } catch (const std::exception& e) {   // nothing may escape into the HTTP library
                log_line(std::string("the stream ended with an error: ") + e.what());
            }
            sink.done();
            return true;
        },
        [s](bool) { s->x->finish(); });
}

bool write(httplib::DataSink& sink, const std::string& data) { return sink.write(data.data(), data.size()); }

}   // namespace lamina::http
