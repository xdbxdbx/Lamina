// tests/core/prompt_cache_park_test.cpp - a session's conversation parked on the engine's word and one it moved in
// (SequenceCache::park_live and adopt_live, prompt_cache.hpp: Flash-Next's lanes moving conversations with their K/V),
// on an engine stand-in of one session: the session's own conversation parked and the session empty, a conversation
// adopted and parked beside it, each taken back whole by a request that continues it; with the cache off, nothing (CPU
// only).
#include "lamina/core/prompt_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using lamina::core::ImgKey;
using lamina::core::SequenceCache;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr uint64_t kCkptBytes = 64;

// The cache of an engine whose state is its position and whose K/V copies always land
class Fake : public SequenceCache {
public:
    explicit Fake(int chain) : SequenceCache(chain, kCkptBytes, 1ull << 30, 8, 0) {}
    int64_t at = 0;   // the state's position

protected:
    bool state_save(int64_t pos, void* host, bool) override {
        std::memcpy(host, &pos, sizeof pos);
        return true;
    }
    bool state_load(int64_t pos, const void* host) override {
        int64_t saved = -1;
        std::memcpy(&saved, host, sizeof saved);
        at = pos;
        return saved == pos;
    }
    void state_zero() override { at = 0; }
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) cells; }
    bool kv_copy(int64_t, int64_t, uint8_t*, bool) override { return true; }
    void kv_settle() override {}
};

std::vector<int64_t> tokens(int64_t first, int64_t n) {
    std::vector<int64_t> t((size_t) n);
    for (int64_t i = 0; i < n; ++i) t[(size_t) i] = first + i;
    return t;
}

std::vector<int64_t> plus(std::vector<int64_t> t, int64_t more) {
    t.push_back(more);
    return t;
}

}   // namespace

int main() {
    std::printf("prompt_cache_park_test\n");
    Fake c(4);
    const std::vector<ImgKey> none;
    const std::vector<int64_t> a = tokens(1, 600), b = tokens(5000, 900);
    check(c.begin(a, none) == 0, "conversation A starts empty");
    c.set(0, a.data(), (int64_t) a.size());
    c.park_live();
    check(c.live_cells() == 0 && c.state().parked == 1, "parked on the engine's word: the session holds none");
    c.adopt_live(b);
    check(c.live_cells() == (int64_t) b.size(), "a conversation moved into the session is its own");
    c.park_live();
    check(c.live_cells() == 0 && c.state().parked == 2, "... and parked beside A");
    check(c.begin(plus(b, 7), none) == (int64_t) b.size() && c.at == (int64_t) b.size(),
          "its next request takes it back whole, its end's state restored");
    check(c.begin(plus(a, 7), none) == (int64_t) a.size() && c.at == (int64_t) a.size(),
          "A's too, B parked again for it");
    check(c.state().parked == 1, "one parked: B");

    Fake off(0);   // the cache off: nothing is kept
    off.adopt_live(b);
    off.park_live();
    check(off.live_cells() == 0 && off.state().parked == 0, "the cache off: neither adopts nor parks");

    std::printf(g_fail == 0 ? "prompt_cache_park_test: all passed\n" : "prompt_cache_park_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
