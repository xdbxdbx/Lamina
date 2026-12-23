// tests/server/engine_peer_test.cpp - the server's engine adapter (LaminaEngine, src/server/engine.cpp) against a
// scripted engine on its thread (LaminaEngine's runner), CPU only: the line protocol's two halves, each its own side's
// code -
//   1. the start: INFO, CACHE and READY read (the context; no batch slots);
//   2. a request: the GEN line the server writes from a request's sampling, read by the engine's parse_gen (max_new,
//      every sampler key, logit_bias's -100 a ban, the path's own keys, the ids; a client's own logit_bias key that
//      is not ids and numbers left off the line); RESUME and PP into the progress;
//      the tokens to the callback; TIERS and LP notes, and DONE as the engine's print_done writes it, into the
//      request's figures; a shorter DONE of ten fields;
//   3. GENI: the pictures' file after the keys;
//   4. ERR: the engine's refusal as an EngineError with its words;
//   5. a callback that ends the request: STOP, the request read to its DONE, the next one answered;
//   6. the figures through a request's records: request_stats over its DONEs (a continuation's two, an older
//      engine's ten fields, a cancel in the middle of a read, none), request_timings, prompt_tokens_seen, the
//      history row and the totals, as their JSON;
//   7. close(): STOP and QUIT, the engine thread returned;
//   8. the verify graph's hangs (cuda_fault.hpp's messages): the engine ended;
//   9. an engine that ends itself: the note quotes its log's last line of its own, not the image encoder's;
//  10. batch slots (INFO batch_slots), the test writing the engine's lines as each step comes: a start that shows its
//      slots once they exist (their count, their view and the engine up all after them); a request alone on the
//      solo path (GEN); two at once - the first STOPped when the second waits and continued in a slot (BGEN with what
//      it generated), the second admitted into the other, each slot's tokens and BDONE its own request's, the solo
//      leg's figures carried into the request's, what each slot holds after; a consumer that leaves in its slot
//      (BSTOP, the slot free and holding its stream at its BDONE) beside a slot ending non-finite; numbers past their
//      types in a slot's lines (its number, a released slot's token), malformed lines that end nothing; a BGEN the
//      engine refuses (the slot parked, another tried); a request left alone in its slot back on the solo path.
#include "check.hpp"
#include "dialect.hpp"
#include "engine.hpp"
#include "frontend.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "service.hpp"
#include "lamina/program/serve_io.hpp"
#include "log.hpp"
#include "service.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

namespace P = lamina::program;
using lamina::json;

namespace {

std::mutex g_mu;
std::function<void(const std::string&)> g_reply;   // a request's line: the engine's replies, written by the test's
std::vector<std::string> g_heard;                  // every line the engine read
bool g_die = false;                                // the engine ends itself after the reply (code 1)

/// The scripted engine: its start's lines, then each request's replies (g_reply); STOP is noted, QUIT ends it
int peer(int, char**) {
    P::serve_io().write("INFO engine=peer\nCACHE live=0 cells=0\nREADY 32768 stop\n");
    std::string line;
    while (P::serve_io().read_line(line)) {
        std::function<void(const std::string&)> reply;
        {
            const std::lock_guard<std::mutex> g(g_mu);
            g_heard.push_back(line);
            reply = g_reply;
        }
        if (line == "QUIT") return 0;
        if (line != "STOP" && reply) reply(line);
        const std::lock_guard<std::mutex> g(g_mu);
        if (g_die) return 1;
    }
    return 0;
}

void script(std::function<void(const std::string&)> reply) {
    const std::lock_guard<std::mutex> g(g_mu);
    g_reply = std::move(reply);
}

bool heard(const std::string& line) {
    const std::lock_guard<std::mutex> g(g_mu);
    for (const std::string& l : g_heard)
        if (l == line) return true;
    return false;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-6; }

// ---- batch slots: an engine that reads and notes its lines; the test writes its replies (the only writer once it is
// ready), each when the step it answers has come
int g_slots = 2;
bool g_slot_cache = false;

int batch_peer(int, char**) {
    P::serve_print("INFO engine=peer batch_slots=%d kv_pool_tokens=786432%s\nREADY 32768 stop eos=99 turn=98\n", g_slots,
                   g_slot_cache ? " slot_cache=1" : "");
    std::string line;
    while (P::serve_io().read_line(line)) {
        {
            const std::lock_guard<std::mutex> g(g_mu);
            g_heard.push_back(line);
        }
        if (line == "QUIT") return 0;
    }
    return 0;
}

/// polls `done` for up to ten seconds (by the clock: a short sleep lasts a timer tick here, ~15 ms)
bool wait_for(const std::function<bool()>& done) {
    for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
         std::chrono::steady_clock::now() < end;) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done();
}

/// the first line heard that starts with `head`, waited for ("" when none came)
std::string wait_heard(const std::string& head) {
    std::string got;
    wait_for([&] {
        const std::lock_guard<std::mutex> g(g_mu);
        for (const std::string& l : g_heard)
            if (l.rfind(head, 0) == 0) {
                got = l;
                return true;
            }
        return false;
    });
    return got;
}

/// a line heard so far starts with `head`
bool heard_from(const std::string& head) {
    const std::lock_guard<std::mutex> g(g_mu);
    for (const std::string& l : g_heard)
        if (l.rfind(head, 0) == 0) return true;
    return false;
}

void say(const std::string& lines) { P::serve_io().write(lines); }

/// a request on a thread of its own: its tokens, its figures (the thread's), its error
struct Run {
    std::vector<int32_t> tokens;
    lamina::DoneFigures fig;
    std::string error;
    std::thread th;
    int leave_at = -1;   ///< the consumer stops after this many tokens (-1: never)
    lamina::Cancel cancel;
    std::mutex mu;

    void start(lamina::LaminaEngine& eng, std::vector<int32_t> ids, int64_t max_new, json sampling = json::object()) {
        th = std::thread([this, &eng, ids, max_new, sampling = std::move(sampling)] {
            try {
                eng.generate(
                    ids, max_new, sampling, cancel, "",
                    [this](int32_t t) {
                        const std::lock_guard<std::mutex> g(mu);
                        tokens.push_back(t);
                        return leave_at < 0 || (int) tokens.size() < leave_at;
                    },
                    [] { return true; });
                fig = eng.last_figures();
            } catch (const std::exception& e) {
                error = std::string(typeid(e).name()) + ": " + e.what();
            }
        });
    }
    size_t got() {
        const std::lock_guard<std::mutex> g(mu);
        return tokens.size();
    }
};

/// a slot's state as GET /slots shows it, and what it holds
std::pair<std::string, int64_t> slot_of(lamina::LaminaEngine& eng, int b) {
    const json v = eng.slots_view();
    return {v[(size_t) b]["state"].get<std::string>(), v[(size_t) b].value("held_tokens", (int64_t) -1)};
}

/// two requests at once: R1 ({1, 2, 3}) alone on the solo path, STOPped when R2 ({4, 5}) waits and continued in slot
/// 0, R2 admitted into slot `r2_slot` (`refused`: the engine refuses its BGEN for slot 1 first); each admission's
/// first token (12, 20) before its BADM
void two_at_once(lamina::LaminaEngine& eng, Run& r1, Run& r2, int64_t r1_max, bool refused = false) {
    r1.start(eng, {1, 2, 3}, r1_max);
    CHECK(wait_heard("GEN ") == "GEN " + std::to_string(r1_max) + " 1,2,3");
    say("T 10\n");
    CHECK(wait_for([&] { return r1.got() == 1; }));
    r2.start(eng, {4, 5}, 4);
    CHECK(wait_for([&] { return eng.admission().first == 1; }));   // R2 waits for the control lines
    say("T 11\n");                                                 // R1's next token: STOP, others wait
    CHECK(wait_heard("STOP") == "STOP");
    P::print_done({2, 3, 1.0, 2.0, "cancel", 0, 0, 0, 0, 0, 3});
    CHECK(wait_heard("BGEN 0 ") == "BGEN 0 " + std::to_string(r1_max - 2) + " 1,2,3,10,11");
    say("T 12\n");
    P::print_done({1, 5, 0.5, 0.25, "length", 0, 0, 3, 0, 0, 2});
    say("BADM 0 1\n");
    if (refused) {
        CHECK(wait_heard("BGEN 1 ") == "BGEN 1 4 4,5");
        say("ERR BGEN: no such free slot (--batch 3) or a bad max_new\n");
    }
    const std::string slot = refused ? "2" : "1";
    CHECK(wait_heard("BGEN " + slot + " ") == "BGEN " + slot + " 4 4,5");
    say("T 20\n");
    P::print_done({1, 2, 0.5, 0.25, "length", 0, 0, 0, 0, 0, 2});
    say("BADM " + slot + " 1\n");
    CHECK(wait_for([&] { return r2.got() == 1; }));
}

}   // namespace

int main() {
    lamina::LaminaEngine eng({"--max-context", "4096"}, "", false, peer);
    // 1. the start
    CHECK(eng.alive());
    CHECK(eng.max_context() == 32768);

    // 2. a request through GEN, every sampler key from the request's JSON
    const json sampling = {{"temperature", 0.7},
                           {"top_p", 0.9},
                           {"top_k", 20},
                           {"min_p", 0.05},
                           {"repetition_penalty", 1.1},
                           {"frequency_penalty", 0.2},
                           {"presence_penalty", 0.3},
                           {"penalty_last_n", 32},
                           {"seed", 42},
                           {"score", {5, 7}},
                           {"lamina_logit_bias", {{"4", 1.5}, {"12", -100.0}}},
                           {"lamina_lora", {0.5, 1.0}},
                           {"lamina_checkpoint", false}};
    P::GenRequest got;
    std::string bad = "(no request)";
    std::map<std::string, std::string> own;
    script([&](const std::string& line) {
        if (line.rfind("GEN ", 0) != 0) return P::serve_print("ERR not a GEN line\n");
        bad = P::parse_gen(line.c_str() + 4, false, got, [&](const std::string& k, const char* v) { own[k] = v; });
        P::serve_io().write("RESUME 1\nPP 3 3 1.5 2000\nLP 5:-0.5 7:-1.25\nT 10\nT 11\n");
        P::serve_io().write("TIERS main_swaps=2 bad=x\n");
        P::print_done({2, 3, 1.5, 4.0, "length", 1, 2, 1, 7, 9, 2, 1});
    });
    lamina::Cancel cancel;
    std::vector<int32_t> tokens;
    const auto take = [&](int32_t t) {
        tokens.push_back(t);
        return true;
    };
    eng.generate({1, 2, 3}, 5, sampling, cancel, "", take, [] { return true; });
    CHECK(bad.empty());
    CHECK(got.max_new == 5 && got.ids == std::vector<int32_t>({1, 2, 3}) && got.emb.empty());
    CHECK(near(got.smp.temperature, 0.7f) && near(got.smp.top_p, 0.9f) && got.smp.top_k == 20);
    CHECK(near(got.smp.min_p, 0.05f) && near(got.smp.repeat, 1.1f) && near(got.smp.freq, 0.2f));
    CHECK(near(got.smp.present, 0.3f) && got.smp.last_n == 32 && got.smp.seed == 42);
    CHECK(got.score == std::vector<int32_t>({5, 7}));
    CHECK(!got.smp.bias_bad &&
          got.smp.bias == (std::vector<P::TokenBias>{{4, 1.5f}, {12, -std::numeric_limits<float>::infinity()}}));
    // a client's own lamina_logit_bias: an entry not an id and a number keeps the bias key off the line
    for (const json& forged : {json{{"4 temperature=9", 1}}, json{{"4\nQUIT", 1}}, json{{"-4", 1}}, json{{"4", "1"}}})
        CHECK(lamina::LaminaEngine::sampling_keys({{"lamina_logit_bias", forged}}).empty());
    CHECK(own == (std::map<std::string, std::string>{{"lora", "0.5,1.0"}, {"ckpt", "0"}}));
    CHECK(tokens == std::vector<int32_t>({10, 11}));
    lamina::DoneFigures fig = eng.last_figures();
    CHECK(fig.generated == 2 && fig.prompt_tokens == 3);
    CHECK(near(fig.prompt_ms.value_or(0), 1.5) && near(fig.decode_ms.value_or(0), 4.0));
    CHECK(fig.finish == "length");
    CHECK(fig.drafts_accepted == 1 && fig.drafts_offered == 2 && fig.reused == 1);
    CHECK(fig.hits == 7 && fig.lookups == 9 && fig.prompt_read == 2);
    CHECK(fig.ram_blobs == 0 && fig.file_blobs == 0 && fig.offloaded == 1);
    CHECK(fig.expert_tiers == json({{"main_swaps", 2}}));   // (the malformed left)
    CHECK(fig.scores.is_object() && near(fig.scores.value("5", 0.0), -0.5) && near(fig.scores.value("7", 0.0), -1.25));
    CHECK(eng.done_count() == 1);
    //    a request with no sampling keys: greedy, and a DONE of ten fields (the figures the line holds)
    script([&](const std::string& line) {
        bad = P::parse_gen(line.c_str() + 4, false, got);
        P::serve_io().write("T 12\nDONE 1 4 2.0 3.0 stop 0 0 0 5 6\n");
    });
    tokens.clear();
    eng.generate({4, 5, 6, 7}, 9, json::object(), cancel, "", take, [] { return true; });
    CHECK(bad.empty() && got.max_new == 9 && got.ids.size() == 4 && got.smp.temperature == 0.f && got.smp.seed == 0);
    fig = eng.last_figures();
    CHECK(tokens == std::vector<int32_t>({12}) && fig.finish == "stop");
    CHECK(fig.hits == 5 && fig.lookups == 6 && !fig.prompt_read);
    CHECK(fig.expert_tiers.is_null());   // (a request's notes are its own)
    //    the penalties' window: llama.cpp's 64 where a request names none, 0 off, -1 the widest the engine keeps
    script([&](const std::string& line) {
        bad = P::parse_gen(line.c_str() + 4, false, got);
        P::serve_io().write("DONE 0 1 1.0 0.0 length 0 0 0 0 0\n");
    });
    for (const auto& [given, want] :
         std::vector<std::pair<json, int>>{{json(), 64}, {0, 0}, {-1, P::kPenaltyWindow}, {32, 32}}) {
        json s = {{"repetition_penalty", 1.1}};
        if (!given.is_null()) s["penalty_last_n"] = given;
        eng.generate({1}, 1, s, cancel, "", take, [] { return true; });
        CHECK(bad.empty() && got.smp.last_n == want);
    }

    // 3. GENI: the pictures' file after the keys
    script([&](const std::string& line) {
        bad = line.rfind("GENI ", 0) == 0 ? P::parse_gen(line.c_str() + 5, true, got) : "not GENI";
        P::print_done({0, 2, 1.0, 0.0, "stop", 0, 0, 0, 0, 0, 2});
    });
    eng.generate({8, 9}, 3, json{{"seed", 7}}, cancel, "D:/x/rows.bin", take, [] { return true; });
    CHECK(bad.empty() && got.emb == "D:/x/rows.bin" && got.smp.seed == 7 && got.ids == std::vector<int32_t>({8, 9}));

    // 4. ERR: the engine's words
    script([](const std::string&) { P::serve_print("ERR the prompt is too long\n"); });
    std::string refused;
    try {
        eng.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
    } catch (const lamina::EngineError& e) {
        refused = e.what();
    }
    CHECK(refused == "the prompt is too long");
    //    a full K/V pool's: worth retrying, with its code and wait; the next request answered
    script([](const std::string&) { P::serve_print("ERR kv_pool_full: the lanes' conversations hold the pool\n"); });
    int retry = 0;
    std::string code;
    try {
        eng.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
    } catch (const lamina::GpuBusy& e) {
        retry = e.retry_after;
        code = e.code;
        refused = e.what();
    }
    CHECK(retry == lamina::kKvPoolRetryS && code == "kv_pool_full" &&
          refused == "kv_pool_full: the lanes' conversations hold the pool");
    script([](const std::string&) { P::serve_print("ERR kv_no_vram: no VRAM for the K/V\n"); });
    retry = 0;
    code.clear();
    try {
        eng.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
    } catch (const lamina::GpuBusy& e) {
        retry = e.retry_after;
        code = e.code;
        refused = e.what();
    }
    CHECK(retry == lamina::kGpuBusyRetryS && code == "kv_no_vram" && refused == "kv_no_vram: no VRAM for the K/V");
    script([](const std::string&) { P::serve_io().write("T 9\nDONE 1 1 1.0 1.0 pool 0 0 0 0 0\n"); });
    tokens.clear();
    eng.generate({1}, 4, json::object(), cancel, "", take, [] { return true; });
    CHECK(tokens == std::vector<int32_t>({9}) && eng.last_figures().finish == "pool");

    // 5. a callback that ends the request: STOP, the rest read to its DONE, the next request answered
    script([](const std::string&) {
        P::serve_io().write("T 20\nT 21\nT 22\n");
        P::print_done({3, 1, 1.0, 2.0, "cancel", 0, 0, 0, 0, 0, 1});
    });
    tokens.clear();
    const auto first_only = [&](int32_t t) {
        tokens.push_back(t);
        return false;
    };
    eng.generate({1}, 8, json::object(), cancel, "", first_only, [] { return true; });
    CHECK(tokens == std::vector<int32_t>({20}));
    script([](const std::string&) { P::serve_io().write("T 30\nDONE 1 1 1.0 1.0 length 0 0 0 0 0\n"); });
    tokens.clear();
    eng.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
    CHECK(tokens == std::vector<int32_t>({30}) && eng.last_figures().finish == "length");
    CHECK(heard("STOP"));   // (read before the request after it)

    // 6. the figures through a request's records
    const auto figures_of = [&](const std::string& lines) {
        script([lines](const std::string&) { P::serve_io().write(lines); });
        tokens.clear();
        eng.generate({1, 2, 3, 4, 5, 6, 7, 8}, 4, json::object(), cancel, "", take, [] { return true; });
        return eng.last_figures();
    };
    //    a continuation's two DONEs (the first with its notes and words), an older engine's ten fields, a cancel with
    //    its prompt read in part
    const lamina::DoneFigures a =
        figures_of("TIERS main_swaps=2 second_hits=5\nT 10\nT 11\n"
                   "DONE 2 8 12.5 40.25 length 1 3 4 7 9 1 2 3.5 4 2 chunk=512 experts_streamed=3\n");
    const lamina::DoneFigures b =
        figures_of("T 12\nDONE 1 8 0.5 10.0 stop 2 2 0 3 4 0 1 1.25 0 1 experts_streamed=1\n");
    const lamina::DoneFigures c = figures_of("T 13\nDONE 1 4 2.0 3.0 stop 0 0 0 5 6\n");
    const lamina::DoneFigures d = figures_of("DONE 0 8 30.0 0.0 cancel 0 0 2 0 0 0 0 0.0 3 0\n");
    lamina::Totals totals;
    totals.since = 100.0;
    std::vector<std::string> got_records;
    for (const std::vector<lamina::DoneFigures>& segs :
         {std::vector<lamina::DoneFigures>{a, b}, std::vector<lamina::DoneFigures>{c},
          std::vector<lamina::DoneFigures>{d}, std::vector<lamina::DoneFigures>{}}) {
        const lamina::DoneFigures last = lamina::request_stats(segs);
        const int64_t seen = lamina::prompt_tokens_seen(8, last), n = 3;
        lamina::RequestOutcome o;
        o.id = "abc";
        o.started = 100.0;
        o.duration_s = 2.25;
        o.finish = segs.empty() ? "length" : segs.back().finish;
        o.prompt_tokens = seen;
        o.output_tokens = n;
        o.first_engine_token_s = 0.125;
        o.prompt_total = 8;
        o.reasoning_recoveries = 1;
        o.reasoning_repeat_coverage = 0.5;
        totals.add(seen, n, last);
        got_records.push_back(lamina::request_timings(seen, n, last).dump() + "\n" + std::to_string(seen) + "\n" +
                              lamina::history_row(o, last).dump() + "\n" + totals.to_json().dump());
    }
    const char* const want_records[] = {
        R"({"cache_n":4,"prompt_n":4,"prompt_ms":13.0,"prompt_per_token_ms":3.25,"prompt_per_second":307.7,"predicted_n":3,"predicted_ms":50.2,"predicted_per_token_ms":16.75,"predicted_per_second":59.7,"draft_n":5,"draft_n_accepted":3}
8
{"id":"abc","time":100.0,"duration_s":2.2,"finish":"stop","prompt_tokens":8,"reused":4,"output_tokens":3,"first_engine_token_s":0.125,"prompt_total":8,"prompt_read":4,"reasoning_recoveries":1,"reasoning_repeat_coverage":0.5,"engine_generated":3,"prompt_ms":13.0,"decode_ms":50.25,"decode_tok_s":59.7,"hit_rate":0.769,"pcie_share":0.231,"ram_blobs":1,"file_blobs":3,"file_mb":4.75,"drafts_offered":5,"drafts_accepted":3}
{"since":100.0,"requests":1,"prompt_tokens":8,"reused":4,"output_tokens":3,"prompt_ms":13.0,"decode_ms":50.25,"drafts_offered":5,"drafts_accepted":3})",
        R"({"cache_n":0,"prompt_n":8,"prompt_ms":2.0,"prompt_per_token_ms":0.25,"prompt_per_second":4000.0,"predicted_n":3,"predicted_ms":3.0,"predicted_per_token_ms":3.0,"predicted_per_second":333.3,"draft_n":0,"draft_n_accepted":0}
8
{"id":"abc","time":100.0,"duration_s":2.2,"finish":"stop","prompt_tokens":8,"reused":0,"output_tokens":3,"first_engine_token_s":0.125,"prompt_total":8,"prompt_read":null,"reasoning_recoveries":1,"reasoning_repeat_coverage":0.5,"engine_generated":1,"prompt_ms":2.0,"decode_ms":3.0,"decode_tok_s":333.3,"hit_rate":0.833,"pcie_share":null,"ram_blobs":null,"file_blobs":null,"file_mb":null,"drafts_offered":0,"drafts_accepted":0}
{"since":100.0,"requests":2,"prompt_tokens":16,"reused":4,"output_tokens":6,"prompt_ms":15.0,"decode_ms":53.25,"drafts_offered":5,"drafts_accepted":3})",
        R"({"cache_n":2,"prompt_n":3,"prompt_ms":30.0,"prompt_per_token_ms":10.0,"prompt_per_second":100.0,"predicted_n":3,"predicted_ms":0.0,"predicted_per_token_ms":0.0,"predicted_per_second":null,"draft_n":0,"draft_n_accepted":0}
5
{"id":"abc","time":100.0,"duration_s":2.2,"finish":"cancel","prompt_tokens":5,"reused":2,"output_tokens":3,"first_engine_token_s":0.125,"prompt_total":8,"prompt_read":3,"reasoning_recoveries":1,"reasoning_repeat_coverage":0.5,"engine_generated":0,"prompt_ms":30.0,"decode_ms":0.0,"decode_tok_s":null,"hit_rate":null,"pcie_share":null,"ram_blobs":0,"file_blobs":0,"file_mb":0.0,"drafts_offered":0,"drafts_accepted":0}
{"since":100.0,"requests":3,"prompt_tokens":21,"reused":6,"output_tokens":9,"prompt_ms":45.0,"decode_ms":53.25,"drafts_offered":5,"drafts_accepted":3})",
        R"(null
8
{"id":"abc","time":100.0,"duration_s":2.2,"finish":"length","prompt_tokens":8,"reused":null,"output_tokens":3,"first_engine_token_s":0.125,"prompt_total":8,"prompt_read":null,"reasoning_recoveries":1,"reasoning_repeat_coverage":0.5,"engine_generated":null,"prompt_ms":null,"decode_ms":null,"decode_tok_s":null,"hit_rate":null,"pcie_share":null,"ram_blobs":null,"file_blobs":null,"file_mb":null,"drafts_offered":null,"drafts_accepted":null}
{"since":100.0,"requests":4,"prompt_tokens":29,"reused":6,"output_tokens":12,"prompt_ms":45.0,"decode_ms":53.25,"drafts_offered":5,"drafts_accepted":3})"};
    for (size_t k = 0; k < got_records.size(); ++k) {
        if (std::getenv("RECORD") != nullptr) std::printf("R\"(%s)\",\n", got_records[k].c_str());
        CHECK(got_records[k] == want_records[k]);
    }
    // 7. close(): QUIT, the engine's thread returned
    eng.close();
    CHECK(heard("QUIT") && !eng.alive());

    // 8. the verify graph's hangs: the engine's state is lost, so the adapter ends it (EngineDied), where any other ERR
    //    refuses the request alone
    for (const std::string& line : {std::string("ERR ") + lamina::core::kVerifyTimedOut + "3",
                                    std::string("ERR ") + lamina::core::kVerifyNeverRang + "3 (graph finished)"}) {
        lamina::LaminaEngine dead({"--max-context", "4096"}, "", false, peer);
        script([&](const std::string&) { P::serve_print("%s\n", line.c_str()); });
        bool died = false;
        try {
            dead.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
        } catch (const lamina::EngineDied&) {
            died = true;
        } catch (const std::exception&) {}
        CHECK(died && !dead.alive());
        dead.close();
    }

    // 9. the engine ends itself; its log's last line is the image encoder's (the server's stderr goes to the log too)
    {
        const std::filesystem::path log = std::filesystem::temp_directory_path() / "engine_peer_test.log";
        {
            std::ofstream f(log, std::ios::binary);
            f << "lamina: the engine's own last words\n"
              << LAMINA_VISION_LOG
                "the image encoder borrowed 0.30 GiB for 1 picture: 0.10 s, and 0.01 s to give it back"
              << "\n";
        }
        lamina::LaminaEngine dead({"--max-context", "4096"}, log.string(), false, peer);
        script([&](const std::string&) {
            const std::lock_guard<std::mutex> g(g_mu);
            g_die = true;
        });
        bool ended = false;
        try {
            dead.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
        } catch (const lamina::EngineDied&) {
            ended = true;
        }
        const std::string note = dead.death_note();   // (what the server says of it)
        CHECK(ended);
        CHECK(note.find("lamina: the engine's own last words") != std::string::npos);
        CHECK(note.find("image encoder") == std::string::npos);
        dead.close();
        std::filesystem::remove(log);
    }

    // 10. batch slots
    {   //    a start shows its slots once they exist: its note of the count asked, said on the starting thread while it
        //    starts, finds no slot count yet, no slots and the engine not up
        lamina::LaminaEngine slots({"--max-context", "4096", "--batch", "3"}, "", true, batch_peer);
        bool noted = false, early = false;
        {
            const lamina::SayRedirect note([&](std::string_view text, bool) {
                if (text.find("3 asked, the engine runs 2") == std::string_view::npos) return;
                noted = true;
                early = slots.batch() != 0 || !slots.slots_view().is_null() || slots.alive();
            });
            slots.load();
        }
        CHECK(noted && !early);
        CHECK(slots.batch() == 2 && slots.alive() && slots.slots_view().size() == 2);
        slots.close();
    }
    {   //    a request alone: the solo path (GEN), as without slots
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        CHECK(slots.batch() == 2);
        Run r;
        r.start(slots, {1, 2}, 4);
        CHECK(wait_heard("GEN ") == "GEN 4 1,2");
        say("T 7\n");
        P::print_done({1, 2, 1.0, 1.0, "stop", 0, 0, 0, 0, 0, 2});
        r.th.join();
        CHECK(r.error.empty() && r.tokens == std::vector<int32_t>({7}) && r.fig.finish == "stop");
        CHECK(!heard_from("BGEN"));   // (no slot)
        slots.close();
    }
    {   //    two at once: R1 STOPped and continued in slot 0, R2 in slot 1
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        two_at_once(slots, r1, r2, 8);
        CHECK(wait_for([&] {
            return slot_of(slots, 0).first == lamina::kSlotDecoding && slot_of(slots, 1).first == lamina::kSlotDecoding;
        }));
        say("BT 0 13\nBT 1 21\nBDONE 0 2 stop 5.0\nBDONE 1 2 length 3.0\n");
        r1.th.join();
        r2.th.join();
        CHECK(r1.error.empty() && r2.error.empty());
        CHECK(r1.tokens == std::vector<int32_t>({10, 11, 12, 13}) && r2.tokens == std::vector<int32_t>({20, 21}));
        //    R1's figures: its slot's BDONE with the solo leg carried (#1869): the tokens and decode time of both,
        //    the first read's reused tokens and prompt time
        CHECK(r1.fig.finish == "stop" && r1.fig.generated == 4 && near(r1.fig.decode_ms.value_or(0), 7.0));
        CHECK(r1.fig.reused == 0 && near(r1.fig.prompt_ms.value_or(0), 1.0) && r1.fig.prompt_read == 3);
        CHECK(r2.fig.finish == "length" && r2.fig.generated == 2 && near(r2.fig.decode_ms.value_or(0), 3.0));
        CHECK(r2.fig.reused == 0 && r2.fig.prompt_read == 2);
        //    each slot holds its prompt and what it fed (all but the last token): the next turn's start
        CHECK(slot_of(slots, 0) == std::make_pair(std::string(lamina::kSlotIdle), (int64_t) 6));
        CHECK(slot_of(slots, 1) == std::make_pair(std::string(lamina::kSlotIdle), (int64_t) 3));
        CHECK(!heard("BSTOP 0") && !heard("BSTOP 1"));
        slots.close();
    }
    {   //    a consumer that leaves in its slot (R2 after two tokens) beside one that ends non-finite (R1)
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        r2.leave_at = 2;
        two_at_once(slots, r1, r2, 8);
        say("BT 1 21\n");
        r2.th.join();   // it returns at once; its slot ends in the background
        CHECK(r2.error.empty() && r2.tokens == std::vector<int32_t>({20, 21}));
        CHECK(wait_heard("BSTOP 1") == "BSTOP 1");
        say("BT 1 22\nBDONE 1 3 cancel 2.0\n");   // the slot holds its stream once it has ended
        CHECK(wait_for([&] { return slot_of(slots, 1).second == 4; }));
        say("BDONE 0 1 nonfinite 1.0\n");
        r1.th.join();
        CHECK(r1.error.find("EngineNonFinite") != std::string::npos);
        CHECK(slot_of(slots, 0) == std::make_pair(std::string(lamina::kSlotIdle), (int64_t) 0));   // its state dropped
        slots.close();
    }
    {   //    numbers past their types in the engine's lines, read on threads of their own: a slot's number (the pump),
        //    a released slot's token (its BDONE's wait) - malformed lines, the server on and the slot free
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        say("BT 99999999999999999999 7\n");   // no slot's: to the control lines, as any line not a slot's
        Run r1, r2, r3;
        r2.leave_at = 2;
        two_at_once(slots, r1, r2, 8);
        say("BT 1 21\n");
        r2.th.join();
        CHECK(wait_heard("BSTOP 1") == "BSTOP 1");
        say("BT 1 99999999999999999999\nBDONE 1 3 cancel 2.0\n");   // its stream unknown: the slot holds nothing
        r3.start(slots, {6}, 1);                                    // slot 1 free again: a request in it
        CHECK(wait_heard("BGEN 1 1 ") == "BGEN 1 1 6");
        say("T 30\n");
        P::print_done({1, 1, 0.5, 0.25, "length", 0, 0, 0, 0, 0, 1});
        say("BADM 1 0\n");
        r3.th.join();
        CHECK(r3.error.empty() && r3.tokens == std::vector<int32_t>({30}));
        say("BDONE 0 1 stop 1.0\n");
        r1.th.join();
        CHECK(r1.error.empty() && slots.alive());
        slots.close();
    }
    {   //    the engine refuses R2's BGEN for slot 1 (#1994): that slot parked, slot 2 taken
        g_heard.clear();
        g_slots = 3;
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        two_at_once(slots, r1, r2, 8, true);
        say("BDONE 0 1 stop 1.0\nBT 2 21\nBDONE 2 2 stop 2.0\n");
        r1.th.join();
        r2.th.join();
        CHECK(r1.error.empty() && r2.error.empty() && r2.tokens == std::vector<int32_t>({20, 21}));
        slots.close();
        g_slots = 2;
    }
    {   //    alone in its slot with the slots' sessions kept (slot_cache): BSTOP, then the solo path on with drafts
        g_heard.clear();
        g_slot_cache = true;
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        two_at_once(slots, r1, r2, 100);
        say("BT 1 21\nBDONE 1 2 length 3.0\n");
        r2.th.join();
        say("BT 0 13\n");   // R1 alone now
        CHECK(wait_heard("BSTOP 0") == "BSTOP 0");
        say("BDONE 0 2 cancel 4.0\n");
        CHECK(wait_heard("GEN 96 ") == "GEN 96 1,2,3,10,11,12,13");
        say("T 14\n");
        P::print_done({1, 7, 0.1, 1.0, "stop", 0, 0, 6, 0, 0, 1});
        r1.th.join();
        CHECK(r1.error.empty() && r1.tokens == std::vector<int32_t>({10, 11, 12, 13, 14}));
        CHECK(r1.fig.finish == "stop" && r1.fig.generated == 5 && near(r1.fig.decode_ms.value_or(0), 7.0));
        CHECK(r1.fig.reused == 0);   // the first read's
        slots.close();
        g_slot_cache = false;
    }
    {   //    a full K/V pool refuses R2's BGEN: a GpuBusy worth retrying, its slot free again, R1 decoding on
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        CHECK(slots.info().value("kv_pool_tokens", (int64_t) -1) == 786432);
        Run r1, r2;
        r1.start(slots, {1, 2, 3}, 8);
        CHECK(wait_heard("GEN ") == "GEN 8 1,2,3");
        say("T 10\n");
        CHECK(wait_for([&] { return r1.got() == 1; }));
        r2.start(slots, {4, 5}, 4);
        CHECK(wait_for([&] { return slots.admission().first == 1; }));
        say("T 11\n");
        CHECK(wait_heard("STOP") == "STOP");
        P::print_done({2, 3, 1.0, 2.0, "cancel", 0, 0, 0, 0, 0, 3});
        CHECK(wait_heard("BGEN 0 ") == "BGEN 0 6 1,2,3,10,11");
        say("T 12\n");
        P::print_done({1, 5, 0.5, 0.25, "length", 0, 0, 3, 0, 0, 2});
        say("BADM 0 1\n");
        CHECK(wait_heard("BGEN 1 ") == "BGEN 1 4 4,5");
        say("ERR kv_pool_full: the lanes' conversations hold the pool\n");
        r2.th.join();
        CHECK(r2.error.find("GpuBusy") != std::string::npos && r2.error.find("kv_pool_full") != std::string::npos);
        CHECK(r2.tokens.empty());
        CHECK(wait_for([&] { return slot_of(slots, 1).first == lamina::kSlotIdle; }));
        say("BT 0 13\nBDONE 0 2 stop 5.0\n");
        r1.th.join();
        CHECK(r1.error.empty() && r1.tokens == std::vector<int32_t>({10, 11, 12, 13}) && slots.alive());
        slots.close();
    }
    {   //    a promoted request the pool cannot back ends with the finish pool, never a refusal after its tokens
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        r1.start(slots, {1, 2, 3}, 8);
        CHECK(wait_heard("GEN ") == "GEN 8 1,2,3");
        say("T 10\n");
        CHECK(wait_for([&] { return r1.got() == 1; }));
        r2.start(slots, {4, 5}, 4);
        CHECK(wait_for([&] { return slots.admission().first == 1; }));
        say("T 11\n");
        CHECK(wait_heard("STOP") == "STOP");
        P::print_done({2, 3, 1.0, 2.0, "cancel", 0, 0, 0, 0, 0, 3});
        CHECK(wait_heard("BGEN 0 ") == "BGEN 0 6 1,2,3,10,11");
        say("ERR kv_pool_full: the lanes' conversations hold the pool\n");
        r1.th.join();
        CHECK(r1.error.empty() && r1.tokens == std::vector<int32_t>({10, 11}) && r1.fig.finish == "pool");
        CHECK(wait_heard("GEN 4 ") == "GEN 4 4,5");   // (alone now: the solo path)
        say("T 20\n");
        P::print_done({1, 2, 0.5, 0.25, "length", 0, 0, 0, 0, 0, 2});
        r2.th.join();
        CHECK(r2.error.empty() && r2.tokens == std::vector<int32_t>({20}) && slots.alive());
        slots.close();
    }
    {   //    a solo leg the pool ended (finish pool) ends the request: never continued in a slot
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r;
        r.start(slots, {1, 2}, 8);
        CHECK(wait_heard("GEN ") == "GEN 8 1,2");
        say("T 7\n");
        P::print_done({1, 2, 1.0, 1.0, "pool", 0, 0, 0, 0, 0, 2});
        r.th.join();
        CHECK(r.error.empty() && r.tokens == std::vector<int32_t>({7}) && r.fig.finish == "pool");
        CHECK(!heard_from("BGEN"));
        slots.close();
    }
    {   //    a slot the pool ended (BDONE pool): the request's finish, and the slot holds nothing after it
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        two_at_once(slots, r1, r2, 8);
        say("BT 1 21\nBDONE 1 2 pool 3.0\nBDONE 0 1 stop 1.0\n");
        r1.th.join();
        r2.th.join();
        CHECK(r2.error.empty() && r2.tokens == std::vector<int32_t>({20, 21}) && r2.fig.finish == "pool");
        CHECK(slot_of(slots, 1) == std::make_pair(std::string(lamina::kSlotIdle), (int64_t) 0));
        slots.close();
    }
    {   //    explicit id_slot=1 bypasses solo_leg() and stays pinned even with slot_cache=1
        g_heard.clear();
        g_slot_cache = true;
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r;
        r.start(slots, {1, 2, 3}, 100, json{{lamina::LaminaEngine::kSlotKey, 1}});
        CHECK(wait_heard("BGEN 1 ") == "BGEN 1 100 1,2,3");
        CHECK(!heard_from("GEN "));
        say("T 10\n");
        P::print_done({1, 3, 0.5, 0.25, "length", 0, 0, 0, 0, 0, 3});
        say("BADM 1 1\nBT 1 11\n");
        CHECK(wait_for([&] { return r.got() == 2; }));
        CHECK(!heard_from("BSTOP 1"));
        say("BDONE 1 2 stop 2.0\n");
        r.th.join();
        CHECK(r.error.empty() && r.tokens == std::vector<int32_t>({10, 11}));
        slots.close();
        g_slot_cache = false;
    }
    {   //    explicit id_slot=0 waits for slot 0's releasing BDONE before sending BGEN 0
        g_heard.clear();
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r1, r2;
        r1.leave_at = 1;
        r1.start(slots, {1, 2}, 8, json{{lamina::LaminaEngine::kSlotKey, 0}});
        CHECK(wait_heard("BGEN 0 ") == "BGEN 0 8 1,2");
        say("T 10\n");
        P::print_done({1, 2, 0.5, 0.25, "length", 0, 0, 0, 0, 0, 2});
        say("BADM 0 1\n");
        CHECK(wait_heard("BSTOP 0") == "BSTOP 0");
        r1.th.join();
        r2.start(slots, {3, 4}, 4, json{{lamina::LaminaEngine::kSlotKey, 0}});
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        {
            const std::lock_guard<std::mutex> g(g_mu);
            int bgens = 0;
            for (const std::string& l : g_heard)
                if (l.rfind("BGEN 0 ", 0) == 0) ++bgens;
            CHECK(bgens == 1);
        }
        say("BDONE 0 1 cancel 1.0\n");
        CHECK(wait_heard("BGEN 0 4 ") == "BGEN 0 4 3,4");
        say("T 20\n");
        P::print_done({1, 2, 0.5, 0.25, "length", 0, 0, 0, 0, 0, 2});
        say("BADM 0 1\nBDONE 0 1 stop 1.0\n");
        r2.th.join();
        CHECK(r2.error.empty() && r2.tokens == std::vector<int32_t>({20}));
        slots.close();
    }
    {   //    explicit id_slot=1 refused by the engine (#1994): throws GpuBusy instead of switching slots
        g_heard.clear();
        g_slots = 3;
        lamina::LaminaEngine slots({"--max-context", "4096"}, "", false, batch_peer);
        Run r;
        r.start(slots, {1, 2}, 4, json{{lamina::LaminaEngine::kSlotKey, 1}});
        CHECK(wait_heard("BGEN 1 ") == "BGEN 1 4 1,2");
        say("ERR BGEN: slot 1 busy\n");
        r.th.join();
        CHECK(r.error.find("GpuBusy") != std::string::npos);
        CHECK(!heard_from("BGEN 0 ") && !heard_from("BGEN 2 "));
        CHECK(wait_for([&] { return slot_of(slots, 1).first == lamina::kSlotIdle; }));
        slots.close();
        g_slots = 2;
    }

    // Continuation classification, tail stripping, and open tool-call priming (R6)
    {
        const char* const kQwen4Tpl = R"({%- set effort = reasoning_effort | default('high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}{{- '</think>' -}}{%- endif -%}{%- endif -%})";
        const char* const kQwen35Tpl = R"({%- for m in messages -%}{{- m.role + ':' + m.content + '\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}{{- '<think>\n' -}}{%- endif -%}{%- endif -%})";
        const lamina::ChatForm q4 = lamina::ChatForm::of_template(kQwen4Tpl);
        const lamina::ChatForm q35 = lamina::ChatForm::of_template(kQwen35Tpl);

        const json think_msgs = json::array(
            {{{"role", "user"}, {"content", "Hi"}},
             {{"role", "assistant"}, {"content", ""}, {"reasoning_content", "step 1"}}});
        CHECK(lamina::inspect_continuation(think_msgs, q4).kind == lamina::ContinuationKind::kThinking);
        CHECK(lamina::strip_continuation_tail("<|im_start|>assistant\n<think>step 1</think><|im_end|>\n",
                                              lamina::ContinuationKind::kThinking, q4) ==
              "<|im_start|>assistant\n<think>step 1");
        CHECK(lamina::strip_continuation_tail("<|im_start|>assistant\n<think>\nstep 1\n</think>\n\n<|im_end|>\n",
                                              lamina::ContinuationKind::kThinking, q35) ==
              "<|im_start|>assistant\n<think>\nstep 1");

        const json text_msgs = json::array(
            {{{"role", "user"}, {"content", "Hi"}}, {{"role", "assistant"}, {"content", "Hello world"}}});
        CHECK(lamina::inspect_continuation(text_msgs, q4).kind == lamina::ContinuationKind::kContent);
        CHECK(lamina::strip_continuation_tail("<|im_start|>assistant\nHello world<|im_end|>\n",
                                              lamina::ContinuationKind::kContent, q4) ==
              "<|im_start|>assistant\nHello world");

        // Quoted <tool_call> in inline code is plain text, not an open call.
        const json quoted_msgs = json::array(
            {{{"role", "user"}, {"content", "Hi"}},
             {{"role", "assistant"}, {"content", "Use `<tool_call>` syntax"}}});
        CHECK(lamina::inspect_continuation(quoted_msgs, q4).kind == lamina::ContinuationKind::kContent);

        // One whole call followed by one open call: whole_calls == 1 and only the open call prefix is primed.
        const std::string whole_call =
            "<tool_call>\n<function=edit>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>\n";
        const std::string open_call = "<tool_call>\n<function=edit>\n<parameter=content>\nhel";
        const json call_msgs = json::array(
            {{{"role", "user"}, {"content", "Hi"}},
             {{"role", "assistant"}, {"content", whole_call + open_call}}});
        const lamina::Continuation cc = lamina::inspect_continuation(call_msgs, q4);
        CHECK(cc.kind == lamina::ContinuationKind::kToolCall && cc.whole_calls == 1 &&
              cc.open_call_prefix == open_call);

        const json tools = json::parse(R"([{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}])");
        const auto parser = lamina::make_output_parser(false, false, tools, true, false, true);
        const auto primed = parser->feed(cc.open_call_prefix);
        std::string primed_id;
        for (const auto& ev : primed)
            if (ev.kind == lamina::EventKind::kToolStart && ev.call != nullptr) primed_id = ev.call->id;
        CHECK(!primed_id.empty());
        std::string cont_args;
        for (const auto& ev : parser->feed("lo\n</parameter>\n</function>\n</tool_call>"))
            if (ev.kind == lamina::EventKind::kToolArgs && ev.call != nullptr && ev.call->id == primed_id)
                cont_args += ev.text;
        CHECK(cont_args == "lo\"}");

        // MarkedTurn() shape appends a trailing dummy user message: normal rendering, not continuation.
        const json marked_msgs = json::array(
            {{{"role", "user"}, {"content", "Hi"}},
             {{"role", "assistant"}, {"content", "relay-content-end-x"}},
             {{"role", "user"}, {"content", ""}}});
        CHECK(lamina::inspect_continuation(marked_msgs, q4).kind == lamina::ContinuationKind::kNone);
    }

    std::printf(fails ? "engine_peer_test: %d failed\n" : "engine_peer_test: all passed\n", fails);
    return fails ? 1 : 0;
}
