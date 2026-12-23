// src/server/http_server.cpp - the HTTP side of lamina (http_server.hpp).
#include "http_server.hpp"

#include "api.hpp"
#include "frontend.hpp"
#include "http_exchange.hpp"
#include "images.hpp"
#include "lamina/embedded.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "log.hpp"
#include "mcp.hpp"
#include "net.hpp"
#include "params.hpp"
#include "prometheus.hpp"
#include "responses.hpp"
#include "runconfig.hpp"
#include "structured.hpp"
#include "vision.hpp"

#include <httplib.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>

namespace lamina {
using namespace http;
namespace {

constexpr double kUnloadWaitMaxS = 3600;                // ?wait= of /unload and /v1/unload, at most
constexpr int kIoTimeoutS = 60;                         // a connection's read and write timeouts
constexpr const char* kAssetMaxAge = "max-age=86400";   // the web app's fonts and the generated images, a day
const std::string kImageMaxAge = std::string("private, ") + kAssetMaxAge;   // (an image's URL is its access)

constexpr size_t kChunkedBodyMax = 256u << 20;   // a million-token conversation with room to spare

// Anthropic clients add /v1/messages to their base URL: a base that already ends in /v1 posts /v1/v1/messages
const std::map<std::string, std::string> kV1V1 = {{"/v1/v1/messages", "/v1/messages"},
                                                  {"/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"}};

/// #1997: the `wait` of POST /unload?wait=...: absent / 0 / false: 0; 1 / true / yes: `dflt`; seconds above 1
double unload_wait(const std::optional<std::string>& value, double dflt) {
    if (!value) return 0.0;
    const std::string v = lower(strip(*value));
    if (v.empty() || v == "0" || v == "false" || v == "no" || v == "off") return 0.0;
    if (v == "1" || v == "true" || v == "yes" || v == "on") return dflt;
    try {
        return std::min(kUnloadWaitMaxS, std::max(0.0, std::stod(v)));
    } catch (const std::exception&) {
        return dflt;
    }
}

}   // namespace

size_t body_limit() {
    // the most a request body may hold (read into memory); a larger one is answered 413 before it is read
    const char* v = std::getenv("LAMINA_MAX_BODY_MIB");
    long long mib = 0;
    if (v != nullptr) {
        try {
            mib = std::stoll(v);
        } catch (const std::exception&) {
            mib = 0;
        }
    }
    return mib > 0 ? (size_t) mib << 20 : kChunkedBodyMax;
}

// ============================================================================================ one request
namespace {}   // namespace

// ============================================================================================ the server
// the routes, by method (below)
void do_get(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_post(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_options(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);

HttpServer::HttpServer(Service& svc) : svc_(svc), http_(std::make_unique<httplib::Server>()) {
    auto& h = *http_;
    h.set_payload_max_length(body_limit());
    h.set_read_timeout(kIoTimeoutS, 0);
    h.set_write_timeout(kIoTimeoutS, 0);
    // on Windows SO_REUSEADDR lets a second server bind a port that is already serving (requests then land on either);
    // without it a forgotten second start fails loudly
    h.set_socket_options([](socket_t sock) {
#ifdef _WIN32
        BOOL on = TRUE;
        setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*) &on, sizeof on);
#else
        int on = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#endif
    });
    h.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        // with an API key a POST's body is read only once its key is right (here, before the body: up to 256 MiB of it)
        if (req.method == "POST" && truthy(svc_.opt.api_key) && !key_matches(given_key(req), svc_.opt.api_key)) {
            Exchange x(svc_, *this, req, res);
            x.authorized();                          // the 401, as a handler gives it
            res.set_header("Connection", "close");   // the unread body is not drained
            return httplib::Server::HandlerResponse::Handled;
        }
        // without an API key every request first passes the Host check (DNS rebinding); with a key a rebinding page
        // cannot authenticate, so tunnels and proxies that pass their own name keep working
        const std::string host = req.get_header_value("Host");
        const bool any = std::find(svc_.opt.allowed_hosts.begin(), svc_.opt.allowed_hosts.end(), "*") !=
                         svc_.opt.allowed_hosts.end();
        if (truthy(svc_.opt.api_key) || host_allowed(host, svc_.opt.host_names, any))
            return httplib::Server::HandlerResponse::Unhandled;
        log_line(
            "refused a request for Host " + py_repr_value(json(host)) + " from " + req.remote_addr +
            ": not a name this server answers to (add it to \"allowed_hosts\" in the config or LAMINA_ALLOWED_HOSTS, or "
            "set an API key)");
        res.status = 403;
        res.set_content(
            py_dumps({{"error",
                       {{"type", "forbidden"},
                        {"message", "Host " + py_repr_value(json(host)) +
                                        " is not allowed (DNS rebinding "
                                        "protection). Reaching Lamina under this name on purpose? Add it to "
                                        "\"allowed_hosts\" in the config or to the "
                                        "LAMINA_ALLOWED_HOSTS environment variable, or set an API key "
                                        "(\"api_key\"), which turns this check off"}}}},
                     false),
            "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });
    h.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.status == 413 && res.body.empty())
            res.set_content(
                py_dumps({{"error",
                           {{"type", "invalid_request_error"},
                            {"message", "the request body is larger than " + std::to_string(body_limit() >> 20) +
                                            " MiB (LAMINA_MAX_BODY_MIB raises the limit)"}}}},
                         false),
                "application/json");
    });
    h.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
        std::string what = "unknown error";
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {}
        log_line("500: " + what);
        res.status = 500;
        res.set_content(py_dumps(error_json(what, "server_error"), false), "application/json");
    });
    auto route = [this](void (*fn)(Service&, HttpServer&, const httplib::Request&, httplib::Response&)) {
        return [this, fn](const httplib::Request& req, httplib::Response& res) { fn(svc_, *this, req, res); };
    };
    h.Get(".*", route(&do_get));
    h.Post(".*", route(&do_post));
    h.Options(".*", route(&do_options));
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::bind(const std::string& host, int port) {
    if (port == 0) {
        port_ = http_->bind_to_any_port(host);
        if (port_ <= 0) throw std::runtime_error("cannot listen on " + host + ": no free port");
        return;
    }
    if (!http_->bind_to_port(host, port)) {
        const int code = probe_listen(host, port);
        throw std::runtime_error(listen_problem(host, port, code));
    }
    port_ = port;
}

void HttpServer::start() {
    thread_ = std::thread([this] { http_->listen_after_bind(); });
}

void HttpServer::stop() {
    if (http_ != nullptr) http_->stop();
    if (thread_.joinable()) thread_.join();
}

// ============================================================================================ GET
namespace {

json config_view(Service& svc);   // (with POST /config's, below)

void get_props(Exchange& x) {
    Service& svc = x.svc;
    const std::string model = x.param("model").value_or(svc.model);
    const auto names = svc.model_names();
    if (std::find(names.begin(), names.end(), model) == names.end()) {
        x.reply(404, error_json("model not found"));
        return;
    }
    if (!svc.loaded() && !svc.engine->unloaded()) {
        x.reply(503, error_json("the engine is not running"));
        return;
    }
    json defaults = model_card_sampling(svc.opt.model_arch, true);
    const json config_defaults = svc.sampling_defaults_now();
    for (auto it = config_defaults.begin(); it != config_defaults.end(); ++it) defaults[it.key()] = it.value();
    const json shared = svc.shared();
    for (auto it = shared.begin(); it != shared.end(); ++it) defaults[it.key()] = it.value();
    json params = json::object();
    for (auto it = defaults.begin(); it != defaults.end(); ++it) {
        static const std::set<std::string> keep = {
            "temperature",       "top_p",         "top_k", "min_p", "seed", "repetition_penalty", "presence_penalty",
            "frequency_penalty", "penalty_last_n"};
        if (!keep.count(it.key())) continue;
        const std::string k = it.key() == "repetition_penalty" ? "repeat_penalty"
                              : it.key() == "penalty_last_n"   ? "repeat_last_n"
                                                               : it.key();
        params[k] = it.value();
    }
    params["n_predict"] = shared.contains("max_tokens") ? shared["max_tokens"] : json(-1);
    json props = {{"default_generation_settings", {{"n_ctx", svc.reported_ctx()}, {"params", params}}},
                  {"total_slots", std::max(1, svc.engine->batch())},   // #1004: the batch slots
                  {"model_alias", svc.model},
                  {"chat_template", svc.tpl->source()},
                  {"chat_template_caps", svc.tpl->caps()},
                  {"modalities", {{"vision", svc.vision != nullptr}}},
                  {"models_autoload", svc.engine->auto_load()},
                  {"is_sleeping", !svc.loaded()}};
    if (!svc.engine->model_path.empty()) props["model_path"] = svc.engine->model_path;
    const json info = svc.engine->info();
    if (const json& kvt = jget(info, program::proto::kKvPoolTokens); kvt.is_number_integer())
        props["kv_pool_tokens"] = kvt.get<int64_t>();
    const json version = jget(info, "version");
    if (truthy(version)) props["build_info"] = "Lamina " + py_str(version);
    x.reply(200, props);
}

void get_models(Exchange& x) {
    Service& svc = x.svc;
    bool loaded = svc.loaded();
    json model = {{"id", svc.model},
                  {"object", "model"},
                  {"status", {{"value", "loaded"}}},
                  {"meta", {{"n_ctx", svc.reported_ctx()}}},
                  {"architecture",
                   {{"input_modalities", svc.vision == nullptr                 ? json::array({"text"})
                                         : svc.vision->video_refusal().empty() ? json::array({"text", "image", "video"})
                                                                               : json::array({"text", "image"})},
                    {"output_modalities", json::array({"text"})}}}};
    // the folder whose files alone a request may name (absent, or "/": any file; "": none), so that a client on this
    // computer sends a file's path where the server reads it, and uploads it where not (POST /v1/media/check answers
    // it for a file)
    if (svc.vision != nullptr && (!svc.vision->media_path().empty() || !svc.vision->local_files()))
        model["meta"]["media_path"] = svc.vision->local_files() ? svc.vision->media_path() : "";
    if (!loaded && (svc.idle_unload_s || svc.engine->unloaded())) {
        model["status"] = {{"value", "unloaded"}};   // like llama-server's router: listed, loads on use
        loaded = true;
    }
    const std::vector<std::string> aliases = svc.aliases_now();
    if (!aliases.empty()) model["aliases"] = aliases;   // #297: each alias listed under its own id too
    json data = json::array({model});
    for (const auto& a : aliases) {
        json m = model;
        m["id"] = a;
        m["alias_of"] = svc.model;
        data.push_back(m);
    }
    const json lm = svc.lora_models_now();   // the names that run with LoRA adapters, each with its scales
    for (auto it = lm.begin(); it != lm.end(); ++it) {
        json m = model;
        m["id"] = it.key();
        m["alias_of"] = svc.model;
        m["lora"] = it.value();
        data.push_back(m);
    }
    if (!loaded) data = json::array();
    if (svc.images != nullptr)   // the image model: POST /v1/images/generations
        data.push_back(
            {{"id", svc.images->model},
             {"object", "model"},
             {"status", {{"value", "loaded"}}},
             {"architecture",
              {{"input_modalities", json::array({"text"})}, {"output_modalities", json::array({"image"})}}}});
    x.reply(200, {{"object", "list"}, {"data", data}});
}

void get_slots(Exchange& x) {
    Service& svc = x.svc;
    const bool loaded = svc.engine->alive();
    bool busy;
    int64_t in_use;
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        busy = svc.status.cur.busy;
        // llama.cpp's name for what the slot's context holds (#562: a context meter divides it by n_ctx)
        in_use = svc.status.cur.req ? svc.status.cur.req->prompt_tokens.value_or(0) : 0;
    }
    json slots = json::array();
    const json view = svc.engine->batch() ? svc.engine->slots_view() : json(nullptr);
    if (view.is_array()) {
        const int64_t n_ctx = svc.reported_ctx();
        for (const auto& s : view) {
            const json& pt = truthy(jget(s, "prompt_tokens")) ? s["prompt_tokens"] : jget(s, "held_tokens");
            slots.push_back({{"id", s["slot"]},
                             {"n_ctx", n_ctx},
                             {"is_processing", jstr(s, "state") != kSlotIdle},
                             {"n_prompt_tokens", pt.is_number() ? pt.get<int64_t>() : 0}});
        }
    } else {
        slots.push_back(
            {{"id", 0}, {"n_ctx", svc.reported_ctx()}, {"is_processing", busy}, {"n_prompt_tokens", in_use}});
    }
    x.reply(200, loaded ? slots : json::array());
}

void get_status(Exchange& x) {
    Service& svc = x.svc;
    if (!x.authorized()) return;   // #212: it shows the end of the last answer
    json s = svc.live_view().to_json();
    if (truthy(jget(s, "busy")) && jget(s, "started").is_number()) {
        s["elapsed_s"] = py_round(now_s() - s["started"].get<double>(), 1);
        if (truthy(jget(s, "first_token"))) {
            s["tokens_per_s"] = py_round(svc.tok_s(), 1);
            s["tokens_per_s_mean"] = py_round(svc.tok_s_mean(), 1);
        }
    }
    s.erase("started");
    s.erase("first_token");
    x.reply(200, s);
}

/// an upload's facts: its id, the reference a request names it by, its size
json media_json(const std::string& id, uintmax_t bytes) {
    return {{"id", id}, {"object", "media"}, {"url", std::string(kMediaScheme) + id}, {"bytes", bytes}};
}

/// GET /v1/media/<id>: whether this server still has an upload (a client checks before it names one again)
void get_media(Exchange& x, const std::string& id) {
    const auto bytes = x.svc.vision != nullptr ? x.svc.vision->media_bytes(id) : std::nullopt;
    if (!bytes) {
        x.reply(404, error_json("no upload " + id +
                                    " on this server (it was restarted, or later uploads took its "
                                    "room): upload it again",
                                "invalid_request_error", "media_not_found"));
        return;
    }
    x.reply(200, media_json(id, *bytes));
}

void serve_asset(Exchange& x, const std::string& name, const char* type, const char* cache) {
    const EmbeddedFile* a = web_asset(name);
    if (a == nullptr) {
        x.reply(404, error_json("not found"));
        return;
    }
    x.raw(200, std::string(a->data), type, cache);
}

}   // namespace

void do_get(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    Exchange x(svc, server, req, res);
    const std::string& path = x.path;
    if (const auto font = after_prefix(path, "/fonts/")) {   // the web app's font (Outfit, OFL); else the system's
        const std::string name(*font);
        if (name.find_first_of("/\\") != std::string::npos || !ends_with(name, ".woff2")) {
            x.reply(404, error_json("not found"));
            return;
        }
        serve_asset(x, "fonts/" + name, "font/woff2", kAssetMaxAge);
        return;
    }
    if (const auto file = after_prefix(path, "/web/")) {   // the web app's own files: same origin, no CDN
        const std::string name(*file);
        const std::string ext = name.find('.') == std::string::npos ? "" : name.substr(name.rfind('.'));
        const char* type = ext == ".css"   ? "text/css; charset=utf-8"
                           : ext == ".js"  ? "text/javascript; charset=utf-8"
                           : ext == ".svg" ? "image/svg+xml"
                                           : nullptr;
        if (name.find_first_of("/\\") != std::string::npos || type == nullptr) {
            x.reply(404, error_json("not found"));
            return;
        }
        serve_asset(x, name, type, "no-cache");
        return;
    }
    if (path == "/metrics/prometheus") {
        if (x.authorized()) x.raw(200, svc.prometheus(), "text/plain; version=0.0.4; charset=utf-8");
        return;
    }
    if (path == "/metrics") {
        std::string query;
        for (const auto& [k, v] : req.params) query += (query.empty() ? "" : "&") + k + "=" + v;
        if (prometheus::wants_prometheus(x.header("Accept"), query)) {
            if (x.authorized())   // a scraper: the text format, vLLM's names
                x.raw(200, prometheus::render(svc.metrics(), server.latencies->snapshot()), prometheus::kContentType);
            return;
        }
        // the last 12 requests; ?requests=all every one kept (the Monitor's "Show all", issue #35)
        const bool all = x.param("requests") == "all";
        if (x.authorized()) x.reply(200, svc.metrics(all));
        return;
    }
    if (path == "/api/requests" && svc.api_monitor) {
        if (!x.authorized()) return;
        const std::optional<std::string> id = x.param("id");
        const json records = svc.request_records(id.value_or(""));
        if (records.is_null()) x.reply(404, error_json("request no longer retained"));
        else if (id) x.reply(200, records);
        else
            x.reply(200, {{"requests", records},
                          {"retention", kApiMonitorKeep},
                          {"persistent", false},
                          {"loaded", svc.loaded()},
                          {"auto_load", svc.engine->auto_load()}});
        return;
    }
    if (path == "/settings") {
        if (x.authorized()) {
            const json shared = svc.shared();
            x.reply(200, {{"shared", truthy(shared)}, {"defaults", shared}});
        }
        return;
    }
    if (path == "/config") {   // #564: the Settings view's keys, as this session runs them
        if (!x.authorized()) return;
        json view;
        try {
            std::lock_guard<std::mutex> lk(svc.config_mu);
            view = config_view(svc);
        } catch (const std::exception& e) {
            x.reply(500, {{"error",
                           {{"type", "server_error"},
                            {"message", std::string("the run config cannot be read: ") + e.what()}}}});
            return;
        }
        x.reply(200, view);
        return;
    }
    if (path == "/mcp") {   // the MCP servers, their state and tools (the web app's switch and Monitor card)
        if (x.authorized())
            x.reply(200, svc.mcp != nullptr ? svc.mcp->status() : json{{"servers", json::array()}, {"tools", 0}});
        return;
    }
    if (path.empty() || (path == "/api-monitor" && svc.api_monitor)) {
        // never in another site's frame: the pages act with this server's rights (its MCP tools)
        res.set_header("Content-Security-Policy", "frame-ancestors 'none'");
        res.set_header("X-Frame-Options", "DENY");
        serve_asset(x, path.empty() ? "index.html" : "monitor.html", "text/html; charset=utf-8", nullptr);
        return;
    }
    if (path == "/health" || path == "/api/health") {
        x.reply(200, {{"status", "ok"},
                      {"max_context", svc.reported_ctx()},
                      {"model", svc.model},
                      {"images", svc.vision != nullptr},
                      {"videos", svc.vision != nullptr && svc.vision->video_refusal().empty()},
                      {"api_key", truthy(svc.opt.api_key)},
                      {"image_generation", svc.images != nullptr},
                      {"loaded", svc.loaded()},
                      {"service", "lamina"}});
    } else if (const auto image = after_prefix(path, images::kImageFilesPath)) {
        // response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
        const auto f = svc.images != nullptr ? svc.images->file(std::string(*image)) : std::nullopt;
        std::string body;
        if (f) lamina::platform::read_whole_file(*f, body);
        if (!f || body.empty()) {
            x.reply(404, error_json("not found (the server keeps the newest images only)"));
            return;
        }
        x.raw(200, std::move(body), "image/png", kImageMaxAge.c_str());
    } else if (const auto media = after_prefix(path, "/v1/media/")) {
        if (x.authorized()) get_media(x, std::string(*media));
    } else if (path == "/status") {
        get_status(x);
    } else if (path == "/v1/models" || path == "/models") {
        if (x.authorized()) get_models(x);
    } else if (path == "/props") {
        if (x.authorized()) get_props(x);
    } else if (path == "/slots") {
        if (x.authorized()) get_slots(x);
    } else if (path == "/lora-adapters") {   // llama.cpp's: the adapters and the scales a request that names none takes
        if (x.authorized()) x.reply(200, svc.lora_adapters());
    } else if (path == "/v1/status") {
        if (x.authorized()) x.reply(200, svc.v1_status());
    } else {
        x.reply(404, error_json("not found"));
    }
}

void do_options(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    // a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
    Exchange x(svc, server, req, res);
    res.status = 204;
    x.cors();
}

// ============================================================================================ POST
namespace {

/// the image job's turn on the GPU (upstream's gpu_turn, serve/images.py): the service's exclusive job, the text
/// engine given room per the config's policy; -> the policy used
std::string image_turn(Service& svc, images::ImageGen& gen, const images::Job& job, Cancel* cancel,
                       const std::function<void()>& work) {
    std::string policy;
    svc.exclusive_job(cancel, "generating an image", [&] {
        const int64_t need = images::need_mib(gen.cfg, job.width, job.height);
        // auto -> keep or unload: the text engine stays unless the job's VRAM is not free beside it
        if (!svc.engine->alive() || !svc.engine->auto_load()) {
            policy = "keep";
        } else if (gen.policy != "auto") {
            policy = gen.policy;
        } else if (truthy(jget(gen.cfg, "uma"))) {
            policy = "keep";   // an APU: the job and the engine share the RAM either way
        } else {
            // the job's own card (-1: not known, the engine's main one); unloading frees nothing on a card the engine
            // does not use
            const int card = images::job_card(gen.cfg);
            const std::vector<int>& on = svc.opt.gpu_indices;
            const bool shared = card < 0 || on.empty() || std::find(on.begin(), on.end(), card) != on.end();
            const auto free = card < 0 ? svc.free_vram_mib() : svc.free_vram_mib(card);
            policy = !free || *free >= need || !shared ? "keep" : "unload";
        }
        const bool unloaded = policy == "unload";
        if (unloaded) {
            svc.engine->unload();
            if (svc.vision != nullptr) svc.vision->unload();
        }
        auto reload = [&] {
            if (!unloaded || gen.reload != "eager") return;
            try {
                svc.ensure_loaded();   // the turn is still held
            } catch (const std::exception& e) {
                gen.say(std::string("image job: the model did not load again yet (") + e.what() +
                        "); the next request loads it");
            }
        };
        try {
            work();
        } catch (...) {
            reload();
            throw;
        }
        reload();
    });
    return policy;
}

void post_images(Exchange& x, const json& req) {
    Service& svc = x.svc;
    if (svc.images == nullptr) {
        x.reply(
            404,
            error_json(
                "image generation is not set up on this server (the config's images section: docs/USING.md, Image generation)",
                "invalid_request_error", "images_not_set_up"));
        return;
    }
    images::ImageGen& gen = *svc.images;
    const images::Job job = images::parse_request(req, gen.cfg);   // ImageRequestError: a 400
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);   // (the idle unload reads it under the lock)
        svc.last_request_at = now_s();
    }
    Cancel& cancel = x.watch_client();
    log_line("image: " + std::to_string(job.width) + "x" + std::to_string(job.height) + ", n=" + std::to_string(job.n) +
             ", " + std::to_string(job.steps) + " steps, seed " + std::to_string(job.seed));
    std::vector<std::string> pictures;
    json figures;
    std::string policy;
    try {
        policy = image_turn(svc, gen, job, &cancel, [&] { std::tie(pictures, figures) = gen.run(job, &cancel); });
    } catch (const images::ImageJobFailed& e) {
        x.reply(500, error_json(e.what(), "server_error", "image_generation_failed"));
        return;
    }
    figures["gpu_policy"] = policy;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.1f", figures["seconds"].get<double>());
    log_line("image done in " + std::string(buf) + " s (" + policy + ")");
    std::string host = x.header("Host");
    if (host.empty()) host = "127.0.0.1:" + std::to_string(x.server.port());
    const std::string scheme = lower(x.header("X-Forwarded-Proto")) == "https" ? "https" : "http";
    x.reply(200, gen.response(pictures, job, figures, scheme + "://" + host));
}

void post_settings(Exchange& x) {
    // they change what every client gets, so only the app's own page may set them
    if (!x.own_page("settings can be changed")) return;
    json req;
    std::string err;
    if (!py_loads(x.req.body.empty() ? "{}" : x.req.body, req, &err)) {
        x.reply(400, error_json(err, "invalid_request_error"));
        return;
    }
    if (!req.is_object() || !req.contains("defaults")) {
        x.reply(400,
                {{"error",
                  {{"type", "invalid_request_error"},
                   {"message",
                    "the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them"}}}});
        return;
    }
    json shared;
    try {
        shared = x.svc.set_shared(req["defaults"]);
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
        return;
    }
    if (truthy(shared)) {
        std::string list;
        for (auto it = shared.begin(); it != shared.end(); ++it)
            list += (list.empty() ? "" : ", ") + it.key() + "=" + py_str(it.value());
        log_line("other apps now use the Chat settings: " + list);
    } else {
        log_line("other apps use their own settings again");
    }
    x.reply(200, {{"shared", truthy(shared)}, {"defaults", shared}});
}

/// the session's config file as it is now, and the settings a start takes from it (its preset's under its own, for a
/// config that names a model and has no "args"); under config_mu
runconfig::FileSettings file_settings(const Service& svc, const json& file) {
    runconfig::FileSettings fs;
    fs.path = svc.opt.config_path;
    fs.file = file;
    fs.preset = svc.preset_config;
    fs.gives = svc.preset_config;
    merge_settings(fs.gives, file);
    fs.engine_options = jget(file, "args").is_array();
    return fs;
}

/// GET /config's answer: the session's values, marked against what the config file gives (when the session has
/// one); under config_mu
json config_view(Service& svc) {
    const std::vector<std::string> command_line(svc.command_line_keys.begin(), svc.command_line_keys.end());
    if (svc.opt.config_path.empty()) return runconfig::view(svc.live_config, svc.started_config, command_line, nullptr);
    json file;
    try {
        file = runconfig::load(svc.opt.config_path);
    } catch (const std::exception& e) {   // moved, or edited into something else: Apply still works, Save cannot
        json v = runconfig::view(svc.live_config, svc.started_config, command_line, nullptr);
        v["file"] = u8_str(u8_path(svc.opt.config_path).filename());
        v["note"] = "The config file cannot be read (" + std::string(e.what()) +
                    "): Apply's changes last for this "
                    "session, and Save configuration waits for the file.";
        return v;
    }
    const runconfig::FileSettings fs = file_settings(svc, file);
    return runconfig::view(svc.live_config, svc.started_config, command_line, &fs);
}

std::string joined(const std::vector<std::string>& v) {
    std::string out;
    for (const auto& s : v) out += (out.empty() ? "" : ", ") + s;
    return out;
}

void post_config(Exchange& x) {
    // #564: a few documented keys, from Lamina's own page only: {"set": {...}} changes them for this session (Apply),
    // "save": true also writes the session's values into the config file (Save configuration): the keys whose value is
    // not the one the file gives; every other key of the file stays as it is
    if (!x.own_page("the run config can be changed")) return;
    Service& svc = x.svc;
    const std::string name = u8_str(u8_path(svc.opt.config_path).filename());
    json view;
    std::vector<std::string> changed, at_start, skipped;
    std::string bak;
    bool save = false;
    try {
        json req;
        std::string err;
        if (!py_loads(x.req.body.empty() ? "{}" : x.req.body, req, &err)) throw RequestError(err);
        const json set = req.is_object() ? jget(req, "set") : json(nullptr);
        save = req.is_object() && jget(req, "save") == true;
        if (save && svc.opt.config_path.empty())
            throw RequestError("this session runs without a config file: its changes last until the server stops");
        std::lock_guard<std::mutex> lk(svc.config_mu);
        std::optional<json> file;   // the config file as it is now, read once; a save's before anything changes
        const auto file_now = [&]() -> const json& {
            try {
                if (!file) file = runconfig::load(svc.opt.config_path);
            } catch (const std::exception& e) {   // the file's fault, not the request's
                throw runconfig::ConfigFileError(name + " cannot be read: " + e.what());
            }
            return *file;
        };
        if (save) file_now();
        if (!save || (set.is_object() && !set.empty())) {
            for (auto it = set.is_object() ? set.begin() : set.end(); it != set.end(); ++it) {
                const runconfig::Editable* e = runconfig::editable(it.key());
                if (e == nullptr || e->live) continue;   // a start-up setting the session cannot keep is refused
                if (svc.opt.config_path.empty())
                    throw RequestError(it.key() + " is read when the server starts, and this session has no config "
                                                  "file to keep it in: the command line sets it");
                const runconfig::FileSettings fs = file_settings(svc, file_now());
                if (!runconfig::savable(*e, &fs))
                    throw RequestError(it.key() + " is an engine option, read when the server starts, and a config "
                                                  "without \"args\" holds none: the command line sets it (or a config "
                                                  "lamina write-config writes)");
            }
            json updated;
            std::tie(updated, changed) = runconfig::apply(svc.live_config, set);
            for (const auto& key : changed) {
                if (runconfig::editable(key)->live) svc.apply_setting(key, runconfig::value_of(updated, key));
                else at_start.push_back(key);
            }
            svc.live_config = std::move(updated);
        }
        if (save) {
            std::vector<std::string> in_file;
            const json written = runconfig::saved(svc.live_config, file_settings(svc, *file), in_file, skipped);
            try {
                if (!in_file.empty()) bak = runconfig::save(svc.opt.config_path, written);
            } catch (const std::exception& e) {
                throw runconfig::ConfigFileError(name + " cannot be written: " + e.what());
            }
        }
        view = config_view(svc);
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
        return;
    } catch (const std::exception& e) {
        x.reply(500, error_json(e.what(), "server_error"));
        return;
    }
    if (!changed.empty()) {
        std::vector<std::string> now;
        for (const auto& k : changed)
            if (std::find(at_start.begin(), at_start.end(), k) == at_start.end()) now.push_back(k);
        std::string line = now.empty() ? "" : "applied " + joined(now) + " for this session";
        if (!at_start.empty())
            line += (line.empty() ? "changed " : "; ") + joined(at_start) + " for the next start (once saved)";
        log_line("the Settings view " + line);
    }
    if (save)
        log_line(
            "the Settings view saved the session's settings to " + name +
            (bak.empty() ? " (nothing new for it)" : " (the earlier file: " + u8_str(u8_path(bak).filename()) + ")") +
            (skipped.empty() ? "" : "; " + joined(skipped) + " not: a config without \"args\" holds no engine option"));
    view["changed"] = changed;
    view["at_start"] = at_start;
    view["saved"] = save;
    view["backup"] = bak.empty() ? json(nullptr) : json(u8_str(u8_path(bak).filename()));   // null: the file
                                                                                            // did not change
    view["skipped"] = skipped;
    x.reply(200, view);
}

json error_for(const std::string& path, const std::string& message, const char* kind, const char* code) {
    if (path == "/v1/responses")
        return responses::error_body(message, kind, nullptr, code != nullptr ? json(code) : json(nullptr));
    json e = {{"type", kind}};
    if (code != nullptr) e["code"] = code;
    e["message"] = message;
    return {{"error", e}};
}

/// a failure before the response started, in llama-server's form ({"error": {"type", "code", "message"}}): every
/// route's answer after its own (the Responses API's in its form for five of them, as Python's server answered them
/// there: error_for)
ErrorAnswer server_error_answer(const Failure& f, const std::string& path) {
    using K = Failure::Kind;
    switch (f.kind) {
        case K::kNonFinite:   // #879, twice: not the request's fault
            return {503, error_for(path, f.what, "server_error", nullptr), std::nullopt, "503: " + f.what};
        case K::kToolCall:   // the model's output, not the request
            return {502, error_for(path, f.what, "server_error", "tool_call_failed"), std::nullopt, "502: " + f.what};
        case K::kInvalid:   // Python's ValueError
        case K::kResponses:
            return {400, error_for(path, f.what, "invalid_request_error", nullptr), std::nullopt,
                    "400 invalid request: " + f.what};
        case K::kMalformed:   // a body that is JSON but of the wrong shape: a 400 that says so, not a dropped
                              // connection
            return {400, error_for(path, "the request is malformed (" + f.what + ")", "invalid_request_error", nullptr),
                    std::nullopt, "400 malformed request (" + f.what + ")"};
        case K::kModelBusy: return {409, error_json(f.what, "model_busy")};
        case K::kQueueWait: {
            const json error = error_json(f.what, "rate_limit_error", "queue_wait_timeout");
            return {429,
                    path == "/v1/responses" ? error_for(path, f.what, "server_error", "queue_wait_timeout") : error, 1,
                    "", error};
        }
        case K::kStructured: return {502, error_json(f.what, "structured_output_failed", "structured_output_failed")};
        case K::kGpuBusy:   // #1997: a refusal worth retrying (a full K/V pool's with its code, kv_pool_full)
            return {503, error_json(f.what, "server_error", f.code),
                    f.retry_after ? std::optional<int>(f.retry_after) : std::nullopt};
        case K::kDied: return {503, error_json(f.told, "server_error")};   // before the answer started (not streamed)
        case K::kStarting:
        case K::kStuck:   // an unload or restart that could not end the engine
            return {503, error_json(f.what, "server_error")};
        case K::kGone:   // #1999: the client left while the request was prepared
        case K::kOther: break;
    }
    return {0, nullptr, std::nullopt, "", {{"outcome", "disconnected"}}};
}

}   // namespace

namespace {

/// POST /v1/media: a picture's or video's bytes (the body as it is), kept so that requests name them by the answer's
/// "url" (lamina-media:<id>) in place of sending them again every turn
void post_media(Exchange& x, const std::string& bytes) {
    if (x.svc.vision == nullptr) {
        x.reply(400, error_json("this server reads no pictures or videos (it was started without the vision encoder), "
                                "so it keeps no uploads",
                                "invalid_request_error"));
        return;
    }
    try {
        x.reply(200, media_json(x.svc.vision->put_media(bytes), bytes.size()));
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
    } catch (const std::exception& e) {
        log_line(std::string("an upload could not be kept: ") + e.what());
        x.reply(500, error_json(std::string("the upload could not be kept: ") + e.what(), "server_error"));
    }
}

/// POST /v1/media/check: whether a request would read a video, as it reads its last turn's: the body {"url",
/// "video_start"?, "video_end"?}, the video's URL and part as a request names them, answers {"object": "media", "url",
/// "bytes"} (the size of the file the server reads, where it reads one), else a 400 saying why, "code":
/// "media_unreadable" where the server does not read the file the URL names (none there, a path it may not read, an
/// upload it no longer has): a client then tries another way (a share's path, an upload), where any other refusal
/// (the part, the file's video) holds for every way
void post_media_check(Exchange& x, const std::string& body) {
    json req;
    if (!py_loads(body.empty() ? "{}" : body, req) || !req.is_object() || !jget(req, "url").is_string()) {
        x.reply(400, error_json("the body must be a JSON object with the video's \"url\" (and its part's "
                                "\"video_start\" and \"video_end\", seconds, where it names one)",
                                "invalid_request_error"));
        return;
    }
    json item = {{"type", "video"}, {"source", req["url"]}};
    copy_video_range(req, item);
    try {
        x.no_local_images(json::array({{{"role", "user"}, {"content", json::array({item})}}}));
        const std::shared_ptr<VideoJob> job = x.svc.plan_video_part(item, false);
        json out = {{"object", "media"}, {"url", req["url"]}};
        if (job->file != nullptr && job->file->bytes > 0) out["bytes"] = job->file->bytes;
        x.reply(200, out);
    } catch (const MediaUnreadable& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error", "media_unreadable"));
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
    } catch (const std::exception& e) {
        log_line(std::string("a video could not be checked: ") + e.what());
        x.reply(500, error_json(std::string("the video could not be checked: ") + e.what(), "server_error"));
    }
}

}   // namespace

void do_post(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    auto xp = std::make_shared<Exchange>(svc, server, req, res);
    Exchange& x = *xp;
    if (!x.authorized()) return;
    std::string path = x.path;   // issue #55: Claude Code posts /v1/messages?beta=true
    if (kV1V1.count(path)) path = kV1V1.at(path);
    x.path = path;
    if (starts_with(path, "/v1/") && x.foreign_page(path != "/v1/media")) return;
    if (path == "/v1/media") {
        post_media(x, req.body);
        x.finish();
        return;
    }
    if (path == "/v1/media/check") {
        post_media_check(x, req.body);
        x.finish();
        return;
    }
    if (path == "/settings") {
        post_settings(x);
        return;
    }
    if (path == "/config") {
        post_config(x);
        return;
    }
    if (path == "/unload" || path == "/load") {
        if (!x.control_body()) return;
        // JSON from Lamina's own page only, as /settings: else a plain form POST from any site unloads the model
        if (!x.own_page("the model can be loaded or unloaded")) return;
        if (path == "/unload") {   // give the GPU back now (between requests)
            try {
                const double wait_s = unload_wait(x.param("wait"), Service::kUnloadWaitS);
                const UnloadResult r = wait_s ? svc.unload_waiting(wait_s) : svc.unload();
                x.reply(r == UnloadResult::kBusy ? 409 : 200, {{"status", unload_result_name(r)}});
            } catch (const EngineStuck& e) {
                x.reply(503, error_json(e.what(), "server_error"));
            }
        } else {   // load now, e.g. ahead of a request
            try {
                svc.load();
                x.reply(200, {{"status", "loaded"}});
            } catch (const GpuBusy& e) {
                x.reply(503, error_json(e.what(), "server_error"),
                        e.retry_after ? json{{"Retry-After", e.retry_after}} : json::object());
            }
        }
        return;
    }
    if (path == "/lora-adapters") {   // llama.cpp's: [{"id": N, "scale": X}, ...], the adapters left out at 0
        if (!x.control_body() || !x.own_page("the LoRA adapters' scales can be set")) return;
        try {
            json body;
            std::string err;
            if (!py_loads(req.body.empty() ? "[]" : req.body, body, &err)) throw RequestError(err);
            svc.set_lora(body);
            x.reply(200, {{"success", true}});
        } catch (const std::invalid_argument& e) {
            x.reply(400, error_json(e.what(), "invalid_request_error"));
        }
        return;
    }
    try {
        if (path == "/v1/chat/completions" || path == "/v1/messages" || path == "/v1/responses") {
            const auto r = svc.reserve_inference();
            if (!r) {
                x.reply(503,
                        error_for(path, "this instance is draining; retry against the next instance", "server_error",
                                  "server_draining"),
                        json::object(), 1);
                return;
            }
            if (!*r) {
                x.reply(429,
                        path == "/v1/responses"
                            ? responses::error_body("the inference admission limit is full; retry later",
                                                    "server_error", nullptr, "admission_full")
                            : json{{"error",
                                    {{"type", "rate_limit_error"},
                                     {"code", "admission_full"},
                                     {"message", "the inference admission limit is full; retry later"}}}},
                        json::object(), 1);
                return;
            }
            x.reserved = true;
        }
        json body;
        std::string err;
        if (!py_loads(req.body.empty() ? "{}" : req.body, body, &err)) throw RequestError(err);
        if (!body.is_object()) throw RequestError("send a JSON object");
        if (starts_with(path, "/v1/responses/")) {   // retrieve/delete/cancel/compact: nothing is stored
            x.reply(404,
                    responses::error_body("this server keeps no responses (stateless); send the whole conversation to "
                                          "POST /v1/responses",
                                          "invalid_request_error", nullptr, "not_found"));
            x.finish();
            return;
        }
        if (path == "/v1/load" || path == "/v1/unload") {
            if (!x.own_page("the model can be loaded or unloaded")) {
                x.finish();
                return;
            }
            if (!body["model"].is_null() && body["model"] != svc.model) {
                x.reply(404, error_json("model not found"));
                x.finish();
                return;
            }
            std::string result;
            if (path == "/v1/unload") {
                const double wait_s = unload_wait(x.param("wait"), Service::kUnloadWaitS);
                const UnloadResult r = wait_s ? svc.unload_waiting(wait_s) : svc.unload();
                if (r == UnloadResult::kBusy) throw ModelBusy("a request is running or queued");
                result = unload_result_name(r);
            } else {
                if (!svc.load_idle()) throw ModelBusy("a request is running or queued");
                result = "loaded";
            }
            json out = {{"status", result}};
            const json st = svc.v1_status();
            for (auto it = st.begin(); it != st.end(); ++it) out[it.key()] = it.value();
            x.reply(200, out);
            x.finish();
            return;
        }
        if (path == "/v1/chat/completions" || path == "/v1/messages" || path == "/v1/responses" || path == "/v1/choose")
            x.record = svc.begin_request(path, body);
        if (path == "/v1/responses") post_responses(xp, std::move(body));
        else if (path == "/v1/chat/completions") post_openai(xp, std::move(body));
        else if (path == "/v1/messages") post_anthropic(xp, std::move(body));
        else if (path == "/v1/messages/count_tokens") post_count_tokens(x, std::move(body));
        else if (path == "/tokenize") post_tokenize(x, body);
        else if (path == "/detokenize") post_detokenize(x, body);
        else if (path == "/apply-template") post_apply_template(x, std::move(body));
        else if (path == "/v1/choose") post_choose(x, body);
        else if (path == "/v1/images/generations") post_images(x, body);
        else x.reply(404, error_json("not found"));
    } catch (...) {
        const Failure f = current_failure();
        if (f.kind == Failure::Kind::kOther || (f.kind == Failure::Kind::kMalformed && x.streaming)) throw;
        x.fail(server_error_answer(f, path));
    }
    if (!x.streaming) x.finish();
}

}   // namespace lamina
