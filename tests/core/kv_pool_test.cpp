// tests/core/kv_pool_test.cpp - the elastic K/V's pool of Flash-Next's lanes (kv_pool.hpp), CPU only:
//
//   1. room enough: nobody gives;
//   2. the cells past the conversations first, the holder used longest ago first, then whole conversations in the
//      same order, no more than the need;
//   3. holders that decode (or are continued from) and the one that grows never give; the engine's session gives only
//      its cells past its conversation;
//   4. all of them together short: nothing gives;
//   5. the bound: the room, or --kv-pool-tokens' cap where lower; the cap refused below one context; the default and
//      the cap's meaning.
#include "lamina/program/kv_pool.hpp"

#include <cstdio>
#include <vector>

using lamina::program::kv_pool_bound;
using lamina::program::kv_pool_cap;
using lamina::program::kv_pool_default;
using lamina::program::kv_pool_give_way;
using lamina::program::kv_pool_tokens_refusal;
using lamina::program::KvGive;
using lamina::program::KvHolder;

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
    // the engine's session (-1) and three lanes: what each maps, its least, its conversation, busy, last use
    const std::vector<KvHolder> h = {
        {-1, 40, 10, 30, false, true, 5},   // 10 past its conversation of 20, which it keeps
        {0, 50, 10, 50, false, false, 2},   // nothing past it, a conversation of 40, used longest ago
        {1, 30, 10, 12, false, false, 3},   // 18 past it, a conversation of 2
        {2, 90, 10, 90, true, false, 1},    // decodes
    };
    std::vector<KvGive> out;

    std::printf("1. room enough\n");
    check(kv_pool_give_way(h, 0, 2, out) && out.empty(), "no need: nobody gives");

    std::printf("2. the order\n");
    check(kv_pool_give_way(h, 5, 2, out) && same(out, {{1, false, 18}}),
          "the cells past a conversation, the least recently used holder with any first");
    check(kv_pool_give_way(h, 20, 2, out) && same(out, {{1, false, 18}, {-1, false, 10}}),
          "then the next one's: no conversation goes while cells past them are left");
    check(kv_pool_give_way(h, 29, 2, out) && same(out, {{1, false, 18}, {-1, false, 10}, {0, true, 40}}),
          "then whole conversations, the one used longest ago first");
    check(kv_pool_give_way(h, 70, 2, out) &&
              same(out, {{1, false, 18}, {-1, false, 10}, {0, true, 40}, {1, true, 2}}) && freed(out) >= 70,
          "the next whole one only while the need is not covered, never the session's");

    std::printf("3. who never gives\n");
    check(kv_pool_give_way(h, 20, -1, out) && same(out, {{1, false, 18}, {0, true, 40}}),
          "the one that grows (the session) gives nothing, nor does a decoding lane");
    std::vector<KvHolder> h2 = h;
    h2[1].busy = true;   // (the lane a request continues from)
    check(kv_pool_give_way(h2, 30, 2, out) && same(out, {{1, false, 18}, {-1, false, 10}, {1, true, 2}}),
          "a lane marked busy keeps its conversation");

    std::printf("4. too little in all\n");
    check(!kv_pool_give_way(h, 71, 2, out) && out.empty(), "70 chunks could be given, 71 asked: nothing gives");
    check(kv_pool_give_way(h, 70, 2, out) && freed(out) == 70, "70 asked: every chunk the givers can spare");

    std::printf("5. the bound\n");
    check(kv_pool_default(300, 700) == 1000, "the default: what the pools hold and the room left");
    check(kv_pool_cap(600, 40) == 640, "the cap: one session at N cells beside the others' least");
    check(kv_pool_bound(1000, 0) == 1000, "no --kv-pool-tokens: the room");
    check(kv_pool_bound(1000, 600) == 600 && kv_pool_bound(1000, 1500) == 1000, "the cap where lower");
    check(kv_pool_tokens_refusal(0, 262144).empty() && kv_pool_tokens_refusal(262144, 262144).empty(),
          "0 and one whole context taken");
    check(!kv_pool_tokens_refusal(262143, 262144).empty() && !kv_pool_tokens_refusal(-1, 262144).empty(),
          "less than one context, or negative, refused");

    std::printf(g_fail == 0 ? "kv_pool_test: all passed\n" : "kv_pool_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
