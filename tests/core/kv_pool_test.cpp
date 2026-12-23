// tests/core/kv_pool_test.cpp - the elastic K/V's pool of Flash-Next's lanes (kv_pool.hpp), CPU only:
//
//   1. room enough: nobody gives;
//   2. the cells past the conversations first, the holder used longest ago first, then whole conversations in the
//      same order, no more than the need;
//   3. the holders as the serve loop builds them (kv_pool_holders): sessions that decode, or that the request keeps
//      (its own, its lender), and the one that grows never give;
//   4. all of them together short: nothing gives;
//   5. the bound: the room, or --kv-pool-tokens' cap where lower; the cap refused below one context; the default and
//      the cap's meaning;
//   6. multi-lane step rounding: (n_lanes - 1) extra 8,192-token steps + per-lane margins + pooled-key overhead,
//      4-lane 768K pool check, and exact inverse kv_pool_usable_tokens().
#include "lamina/program/kv_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

using lamina::program::kKvPoolLaneMarginTokens;
using lamina::program::kKvPoolPromptMarginTokens;
using lamina::program::kKvPoolStepTokens;
using lamina::program::kv_pool_bound;
using lamina::program::kv_pool_cap;
using lamina::program::kv_pool_default;
using lamina::program::kv_pool_note_short;
using lamina::program::kv_pool_should_trim;
using lamina::program::kv_pool_trim_target;
using lamina::program::kv_pool_effective_tokens;
using lamina::program::kv_pool_give_way;
using lamina::program::kv_pool_holders;
using lamina::program::kv_pool_tokens_refusal;
using lamina::program::kv_pool_usable_tokens;
using lamina::program::KvGive;
using lamina::program::KvHolder;
using lamina::program::KvSession;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

bool same(const std::vector<KvGive>& a, const std::vector<KvGive>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].whole != b[i].whole || a[i].chunks != b[i].chunks) return false;
    return true;
}

int64_t freed(const std::vector<KvGive>& g) {
    int64_t n = 0;
    for (const KvGive& s : g) n += s.chunks;
    return n;
}

}   // namespace

int main() {
    // four sessions: what each maps, its least, its conversation's chunks, whether it decodes, its last use
    const std::vector<KvSession> sessions = {
        {40, 10, 30, false, 5},   // 10 past its conversation of 20
        {50, 10, 50, false, 2},   // nothing past it, a conversation of 40, used longest ago
        {30, 10, 12, false, 3},   // 18 past it, a conversation of 2
        {90, 10, 90, true, 1},    // decodes
    };
    const std::vector<KvHolder> h = kv_pool_holders(sessions, 0);
    std::vector<KvGive> out;

    std::printf("1. room enough\n");
    check(kv_pool_give_way(h, 0, 3, out) && out.empty(), "no need: nobody gives");

    std::printf("2. the order\n");
    check(kv_pool_give_way(h, 5, 3, out) && same(out, {{2, false, 18}}),
          "the cells past a conversation, the least recently used holder with any first");
    check(kv_pool_give_way(h, 20, 3, out) && same(out, {{2, false, 18}, {0, false, 10}}),
          "then the next one's: no conversation goes while cells past them are left");
    check(kv_pool_give_way(h, 29, 3, out) && same(out, {{2, false, 18}, {0, false, 10}, {1, true, 40}}),
          "then whole conversations, the one used longest ago first");
    check(kv_pool_give_way(h, 70, 3, out) && same(out, {{2, false, 18}, {0, false, 10}, {1, true, 40}, {2, true, 2}}) &&
              freed(out) >= 70,
          "the next whole one only while the need is not covered");

    std::printf("3. who never gives\n");
    check(kv_pool_give_way(h, 20, 0, out) && same(out, {{2, false, 18}, {1, true, 40}}),
          "the session that grows gives nothing, nor does a decoding one");
    check(kv_pool_give_way(kv_pool_holders(sessions, 1u << 1), 30, 3, out) &&
              same(out, {{2, false, 18}, {0, false, 10}, {2, true, 2}}),
          "a session the request keeps (its own, its lender) keeps its conversation");

    std::printf("4. too little in all\n");
    check(!kv_pool_give_way(h, 91, 3, out) && out.empty(), "90 chunks could be given, 91 asked: nothing gives");
    check(kv_pool_give_way(h, 90, 3, out) && freed(out) == 90, "90 asked: every chunk the givers can spare");

    std::printf("5. the bound\n");
    check(kv_pool_default(300, 700) == 1000, "the default: what the pools hold and the room left");
    check(kv_pool_cap(600, 40) == 640, "the cap: N cells' K/V beside the others' least");
    check(kv_pool_bound(1000, 0) == 1000, "no --kv-pool-tokens: the room");
    check(kv_pool_bound(1000, 600) == 600 && kv_pool_bound(1000, 1500) == 1000, "the cap where lower");
    check(kv_pool_tokens_refusal(0, 262144).empty() && kv_pool_tokens_refusal(262144, 262144).empty(),
          "0 and one whole context taken");
    check(!kv_pool_tokens_refusal(262143, 262144).empty() && !kv_pool_tokens_refusal(-1, 262144).empty(),
          "less than one context, or negative, refused");

    std::printf("6. multi-lane 8K step rounding and usable tokens\n");
    constexpr int64_t kPool768K = 786432;
    constexpr int64_t kStep = 8192;
    constexpr int64_t kChunkBytes = 2ll << 20;   // 2 MiB VMM chunk
    constexpr int64_t kPageTokens = 256;
    constexpr int64_t kBytesPerPage = 16384;     // 64 B/token across pages
    constexpr int64_t kPooledExtraBytes = 1024;  // pooled-key rows past last block
    auto chunks_for = [](int64_t tokens) -> int64_t {
        const int64_t pages = std::max<int64_t>((tokens + kPageTokens - 1) / kPageTokens, 1);
        const int64_t kv_chunks = (pages * kBytesPerPage + kChunkBytes - 1) / kChunkBytes;
        const int64_t idx_chunks = (pages * 256 + kPooledExtraBytes + kChunkBytes - 1) / kChunkBytes;
        return kv_chunks + idx_chunks;
    };
    const int64_t eff_1 = kv_pool_effective_tokens(kPool768K, 1, kStep);
    const int64_t eff_4 = kv_pool_effective_tokens(kPool768K, 4, kStep);
    check(eff_1 == kPool768K + kKvPoolPromptMarginTokens, "1 lane: pool_tokens + prompt margin");
    check(eff_4 == kPool768K + kKvPoolPromptMarginTokens + 3 * (kStep + kKvPoolLaneMarginTokens),
          "4 lanes: adds (4 - 1) * 8192 = 24576 extra tokens plus margins");
    check(eff_4 - eff_1 == 3 * (kKvPoolStepTokens + kKvPoolLaneMarginTokens),
          "delta between 4 lanes and 1 lane is exactly 3 * (step + lane_margin)");
    check(kv_pool_effective_tokens(0, 4, kStep) == 0, "0 pool tokens yields 0 effective tokens");

    const int64_t others_least = 3 * chunks_for(0);
    const int64_t cap_1 = kv_pool_cap(kPool768K, 1, kStep, 0, chunks_for);
    const int64_t cap_4 = kv_pool_cap(kPool768K, 4, kStep, others_least, chunks_for);
    check(cap_4 == chunks_for(eff_4) + others_least, "4-lane cap includes eff_4 chunks + others_least");
    check(cap_4 > cap_1, "4-lane cap is strictly larger than 1-lane cap");

    // Exact inverse: when bound == cap_4, usable == kPool768K
    check(kv_pool_usable_tokens(kPool768K, kPool768K * 2, cap_4, 4, kStep, others_least, chunks_for) == kPool768K,
          "uncapped 4-lane 768K pool reports exact 786432 usable tokens");
    // When VRAM caps bound below cap_4, usable satisfies cap(usable) <= bound < cap(usable + 1)
    const int64_t vram_bound = cap_4 - 1;
    const int64_t usable =
        kv_pool_usable_tokens(kPool768K, kPool768K * 2, vram_bound, 4, kStep, others_least, chunks_for);
    check(usable > 0 && usable < kPool768K &&
              kv_pool_cap(usable, 4, kStep, others_least, chunks_for) <= vram_bound &&
              kv_pool_cap(usable + 1, 4, kStep, others_least, chunks_for) > vram_bound,
          "VRAM-capped pool reports exact largest usable token count fitting bound");
    // When requested_tokens == 0 (default elastic pool), searches up to max_tokens
    const int64_t usable_default =
        kv_pool_usable_tokens(0, kPool768K * 2, cap_4, 4, kStep, others_least, chunks_for);
    check(usable_default >= kPool768K &&
              kv_pool_cap(usable_default, 4, kStep, others_least, chunks_for) <= cap_4 &&
              kv_pool_cap(usable_default + 1, 4, kStep, others_least, chunks_for) > cap_4,
          "default pool (requested=0) reports exact largest usable tokens up to max_tokens");
    check(kv_pool_usable_tokens(kPool768K, kPool768K, 0, 4, kStep, others_least, chunks_for) == 0,
          "zero bound returns 0 usable tokens");

    // 7. pure KvGrow trim eligibility and per-owner short-request hysteresis (R9)
    check(kv_pool_trim_target(0, kStep) == kStep && kv_pool_trim_target(kStep + 1, kStep) == 2 * kStep,
          "trim target rounds up to step with a one-step floor");
    check(kv_pool_should_trim(3 * kStep, kStep, kStep) && !kv_pool_should_trim(3 * kStep - 1, kStep, kStep),
          "trim triggers at target + 2*step regardless of lo >= top");
    {
        std::map<int, int> shorts;
        check(!kv_pool_note_short(shorts, -1, 4 * kStep, kStep, kStep), "owner -1 first short request does not trim");
        check(!kv_pool_note_short(shorts, 0, 4 * kStep, kStep, kStep),
              "owner 0 first short request does not disturb owner -1");
        check(kv_pool_note_short(shorts, -1, 4 * kStep, kStep, kStep),
              "owner -1 second consecutive short request triggers trim");
        check(kv_pool_note_short(shorts, 0, 4 * kStep, kStep, kStep),
              "owner 0 second consecutive short request triggers trim independently");
        check(!kv_pool_note_short(shorts, -1, 2 * kStep, kStep, kStep) && shorts[-1] == 0,
              "non-short request resets only that owner's counter");
        check(shorts[0] == 2, "other owner's counter stays untouched");
    }

    std::printf(g_fail == 0 ? "kv_pool_test: all passed\n" : "kv_pool_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
