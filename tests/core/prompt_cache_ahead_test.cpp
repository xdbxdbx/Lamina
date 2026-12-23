// tests/core/prompt_cache_ahead_test.cpp - the prompt cache's files on the disk tier, written ahead
// (SequenceCache::write_ahead, prompt_cache.hpp) or at a park or an eviction, on an engine stand-in whose "device"
// holds the cells on the host and whose state at a position records that position and its cells' checksum, a disk tier
// in a folder of the system's temporary one (CPU only):
//
//   1. no park would evict a conversation: nothing to write;
//   2. one that would: its file written a step at a time, its cells (a block) and then its checkpoint, it staying
//      parked in RAM;
//   3. the park that evicts it writes nothing more (its cells end off the unit's grid), and it comes back from its
//      file whole, its checkpoint loading over its cells;
//   4. one taken back from RAM keeps its file; parked in RAM again with it, the next write ahead adds only its new
//      cells (from its last unit's start) and checkpoint, and it comes back whole from the file's two parts;
//   5. a park that evicts one the tier has no room for (its file larger than the tier's budget) lets it go without
//      completing its copy (kv_complete: an engine's parked cells still on its device, GBs of them);
//   6. two sessions (batch slots): the next park is the conversation of the session a new conversation takes, the
//      one used longest ago, which evicts nothing - nothing to write, though the other's park would evict;
//   7. no RAM for the park (every conversation parks on the disk tier): nothing written ahead before the park holds
//      a conversation; then the live one's cells in a step, its checkpoints left to its park; continued, its cells
//      from its last unit on; its park writes no cell, and it comes back from its file whole;
//   8. copies an engine keeps on its device (kv_in_ram: Inkling 2's lots): none written ahead or completed for it
//      (a conversation in turns would come back through RAM); the park that evicts one completes it for the tier,
//      and it comes back whole; where the RAM above the reserve would not take its cells, or below the reserve
//      (shed), it is let go uncompleted;
//   9. a park that evicts two conversations to a tier that holds one: the more recently used one stays there, the
//      other is let go without being written (its file would only have taken the other's room);
//  10. (Windows) a park whose copy the RAM does not give (a job's commit limit) goes to the disk tier, and the
//      conversation comes back from its file whole;
//  11. park_slots = 1 with park_session(s, defer_disk=true): parks arbitrary idle session without calling ensure_kv,
//      queues older RAM entry without synchronous disk I/O, flushes to SSD via write_ahead/flush_pending_spills,
//      and restores whole;
//  12. park_session fallback: returns false and leaves session untouched when RAM/budget cannot hold concurrent
//      incoming + spill_pending copies (no blocking disk I/O);
//  13. opportunistic promote_from_disk(): promotes MRU SSD-parked conversation into RAM once a RAM slot opens,
//      respecting park_slots, park_budget, and ram_spare, and restores with zero disk read.
#include "lamina/core/prompt_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// (windows.h first)
#include <psapi.h>
#endif

using lamina::core::ImgKey;
using lamina::core::SequenceCache;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int kChain = 2;
constexpr uint64_t kCkptBytes = 4096;
constexpr int64_t kRow = 16;    // a cell's bytes
constexpr int64_t kUnit = 64;   // a range's start a multiple of it (a conversation's end need not be)
constexpr int64_t kMaxCells = 8192;
constexpr int64_t kA = 3000, kB = 2000, kC = 1500, kD = 1000;   // the conversations' cells
constexpr int64_t kE = 1100, kF = 4500;   // (9: two of kE leave the park for one of kF, Wide's tier holds one)
// the park holds A and B with a checkpoint each, not C beside them
constexpr uint64_t kPark = (uint64_t) (kA + kB) * kRow + 2 * kCkptBytes + 1000;

uint64_t checksum(const uint8_t* p, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

class Fake : public SequenceCache {
public:
    explicit Fake(int sessions = 1, uint64_t park = kPark, size_t park_slots = 0)
        : SequenceCache(kChain, kCkptBytes, park, park_slots, 100, sessions) {}
    std::vector<uint8_t> dev = std::vector<uint8_t>((size_t) (kMaxCells * kRow));
    std::vector<uint8_t> other = dev;   // the other session's device (two sessions)
    int selected = 0;
    mutable int packs = 0;   // kv_pack's calls (the copies in RAM written to the tier) and their cells
    mutable int64_t packed = 0;
    int64_t ranged = 0;   // the cells kv_range copied from the device (the live sequence's, to the tier)
    int bad_loads = 0;

    /// A prompt run: the cache's start, the cells from there written as the run writes them, its end checkpointed.
    int64_t run(const std::vector<int64_t>& ids) {
        const int64_t from = begin(ids, {});
        for (int64_t i = from; i < (int64_t) ids.size(); ++i)
            for (int64_t b = 0; b < kRow; ++b) dev[(size_t) (i * kRow + b)] = (uint8_t) (ids[(size_t) i] * 31 + i + b);
        set(from, ids.data() + from, (int64_t) ids.size() - from);
        checkpoint((int64_t) ids.size());
        return from;
    }

protected:
    bool state_save(int64_t pos, void* host, bool) override {
        const uint64_t rec[2] = {(uint64_t) pos, checksum(dev.data(), pos * kRow)};
        std::memcpy(host, rec, sizeof rec);
        return true;
    }
    bool state_load(int64_t pos, const void* host) override {
        uint64_t rec[2];
        std::memcpy(rec, host, sizeof rec);
        if (rec[0] != (uint64_t) pos || rec[1] != checksum(dev.data(), pos * kRow)) ++bad_loads;
        return true;
    }
    void state_zero() override {}
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) (cells * kRow); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return kv_range(0, cells, held, host, to_host);
    }
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t, uint8_t* host, bool to_host) override {
        uint8_t* d = dev.data() + lo * kRow;
        if (to_host) ranged += hi - lo;
        if (to_host) std::memcpy(host, d, (size_t) ((hi - lo) * kRow));
        else std::memcpy(d, host, (size_t) ((hi - lo) * kRow));
        return true;
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t, uint8_t* out) const override {
        ++packs;
        packed += hi - lo;
        std::memcpy(out, copy + lo * kRow, (size_t) ((hi - lo) * kRow));
    }
    bool kv_unpack_ready() const override { return true; }
    bool kv_unpack(int64_t lo, int64_t hi, const uint8_t* in, int64_t, uint8_t* copy, int64_t) const override {
        std::memcpy(copy + lo * kRow, in, (size_t) ((hi - lo) * kRow));
        return true;
    }
    int64_t kv_unit() const override { return kUnit; }
    void kv_settle() override {}
    void session_select(int s) override {
        if (s != selected) std::swap(dev, other);
        selected = s;
    }
};

/// The same, its cells wider on the disk than in RAM: a conversation of kA cells takes more than kSmallTier there
class Wide : public Fake {
public:
    int completes = 0;   // kv_complete's calls

protected:
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return (uint64_t) (held - lo) << 16; }
    bool kv_complete(const uint8_t*) override {
        ++completes;
        return true;
    }
};
constexpr uint64_t kSmallTier = uint64_t(128) << 20;   // (the least a tier opens with: its stage's two halves)

/// The same, its copies in RAM of a MiB a cell (their first bytes the cells, as the stand-in's), on the disk as narrow
/// as on its device: a conversation of kD cells asks the RAM for a GiB
class Big : public Fake {
public:
    Big() : Fake(1, uint64_t(64) << 30) {}

protected:
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) cells << 20; }
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return (uint64_t) ((held - lo) * kRow); }
};

#if defined(_WIN32)
/// The process's committed memory held to what it commits now and `more` (a job of its own; 0: no limit again)
bool limit_commit(uint64_t more) {
    static const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    static bool in = job != nullptr && AssignProcessToJobObject(job, GetCurrentProcess());
    PROCESS_MEMORY_COUNTERS_EX m{};
    if (!in || !GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*) &m, sizeof m)) return false;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = more > 0 ? JOB_OBJECT_LIMIT_PROCESS_MEMORY : 0;
    li.ProcessMemoryLimit = (SIZE_T) (m.PrivateUsage + more);
    return SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li) != 0;
}
#endif

/// The same, a parked copy's cells left on the "device" (Inkling 2's lots): its buffer counts as holding none of them
/// until kv_complete brings them in (the stand-in writes them at once, so that a return reads them)
class Lots : public Fake {
public:
    int completes = 0;   // kv_complete's calls for a copy on the device

protected:
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        if (to_host) on_device_.push_back(host);
        return Fake::kv_copy(cells, held, host, to_host);
    }
    bool kv_complete(const uint8_t* host) override {
        completes += forget(host);
        return true;
    }
    void kv_drop(const uint8_t* host) override { forget(host); }
    uint64_t kv_in_ram(const uint8_t* host, uint64_t bytes) const override {
        return std::find(on_device_.begin(), on_device_.end(), host) != on_device_.end() ? 0 : bytes;
    }

private:
    std::vector<const uint8_t*> on_device_;
    bool forget(const uint8_t* host) {
        const auto it = std::find(on_device_.begin(), on_device_.end(), host);
        if (it == on_device_.end()) return false;
        on_device_.erase(it);
        return true;
    }
};

std::vector<int64_t> tokens(int64_t first, int64_t n) {
    std::vector<int64_t> t((size_t) n);
    for (int64_t i = 0; i < n; ++i) t[(size_t) i] = first + i;
    return t;
}

/// write_ahead's steps until it has nothing to write
int steps(Fake& c) {
    int n = 0;
    while (c.write_ahead() && n < 100) ++n;
    return n;
}

}   // namespace

int main() {
    std::printf("prompt_cache_ahead_test\n");
    std::error_code ec;
    const std::filesystem::path root = std::filesystem::temp_directory_path(ec) / "lamina-ahead-test";
    const std::u8string u = root.u8string();
    const std::string dir(u.begin(), u.end());
    const std::vector<int64_t> a = tokens(1, kA), b = tokens(10000, kB), c = tokens(20000, kC), d = tokens(30000, kD);
    std::vector<int64_t> a2 = a, b2 = b;
    a2.push_back(7);
    b2.push_back(8);
    std::vector<int64_t> a3 = a2, b3 = b2;
    a3.push_back(9);
    b3.push_back(9);
    const std::vector<int64_t> e = tokens(40000, kD);
    {
        Fake f;
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "the disk tier opens");
        f.run(a);
        f.run(b);   // A parked
        check(steps(f) == 0, "1. B's park evicts nothing: nothing to write");
        f.run(c);   // B parked beside A
        const int n = steps(f);
        const SequenceCache::State s = f.state();
        check(n == 2 && s.parked == 2 && s.disk == 0 && s.disk_bytes > 0,
              "2. C's park would evict A: its cells and its checkpoint written in two steps, A still in RAM");
        const int packs = f.packs;
        f.run(d);   // C parked: A leaves the RAM
        check(f.state().disk == 1 && f.packs == packs, "3. the park that evicts A writes nothing more");
        check(f.run(a2) == kA && f.bad_loads == 0, "   and A comes back from its file whole");
    }
    {
        Fake f;
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "a second cache's tier opens");
        f.run(a);
        f.run(b);
        f.run(c);
        check(steps(f) == 2, "A's file written ahead");
        check(f.run(a2) == kA && f.bad_loads == 0 && f.state().disk_bytes > 0,
              "4. A taken back from RAM: whole, its file kept");
        const int64_t packed = f.packed;
        f.run(b2);   // A parked in RAM again, with its file; C and A the next park's victims
        check(steps(f) == 4 && f.packed - packed == kC + (kA + 1 - kA / kUnit * kUnit),
              "   parked again: the next write ahead adds C's file and only A's new cells and checkpoint");
        const int packs = f.packs;
        f.run(e);   // B parked: C and A leave the RAM
        check(f.state().disk == 2 && f.packs == packs, "   the park that evicts them writes nothing more");
        check(f.run(a3) == kA + 1 && f.bad_loads == 0, "   and A comes back whole from its file's two parts");
    }
    {
        Wide f;
        std::string msg;
        check(f.open_disk(dir, kSmallTier, msg), "a tier of 128 MiB opens");
        f.run(a);
        f.run(b);
        f.run(c);
        f.run(d);   // C parked: A, whose file the tier has no room for, leaves the RAM
        const SequenceCache::State s = f.state();
        check(s.parked == 2 && s.disk == 0 && s.evictions == 1 && f.completes == 0,
              "5. the park that evicts A, too large for the tier, lets it go without completing its copy");
    }
    {
        Fake f(2);
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "a two-session cache's tier opens");
        const std::vector<int64_t> big = tokens(50000, kA);
        f.run(a);     // session 0
        f.run(d);     // session 1
        f.run(big);   // session 0 (used longest ago): A parked; BIG's park would evict A, D's nothing
        check(steps(f) == 0, "6. two sessions: the next park is D's (the session used longest ago), evicting nothing");
        f.run(e);   // session 1: D parked
        check(f.state().parked == 2 && f.state().evictions == 0, "   and D's park evicts nothing");
    }
    {
        Fake f(1, 0);   // (no RAM for the park)
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "a tier without the RAM's park opens");
        f.run(a);
        check(steps(f) == 0, "7. no RAM for the park: nothing written ahead before the park holds a conversation");
        f.run(b);   // A parked on the disk, B live
        int64_t r = f.ranged;
        check(steps(f) == 1 && f.ranged - r == kB,
              "   with A parked: B's cells written in a step, its checkpoints left to its park");
        r = f.ranged;
        f.run(b2);   // B goes on
        check(steps(f) == 1 && f.ranged - r == kB + 1 - kB / kUnit * kUnit, "   B continued: from its last unit on");
        r = f.ranged;
        check(f.run(a2) == kA && f.ranged == r && f.bad_loads == 0,
              "   B's park writes no cell; A back from its file whole");
        check(f.run(b3) == kB + 1 && f.bad_loads == 0, "   and B comes back from its file whole");
    }
    {
        Lots f;
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "a tier under an engine that keeps parked cells opens");
        f.run(a);
        f.run(b);
        f.run(c);   // A and B parked, their cells on the device; C's park would evict A
        check(steps(f) == 0 && f.completes == 0 && f.state().disk_bytes == 0,
              "8. copies on the device: nothing written ahead, none completed");
        f.run(d);   // C parked: A leaves the RAM
        check(f.completes == 1 && f.state().disk == 1, "   the park that evicts A completes it for the tier");
        check(f.run(a2) == kA && f.bad_loads == 0, "   and A comes back from its file whole");
    }
    {
        Lots f;
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "and with the RAM reckoned");
        f.run(a);
        f.run(b);
        f.run(c);
        f.ram_spare = [] { return int64_t(25000); };   // C's park takes A's chain's room, not A's 48,000 bytes of cells
        f.run(d);
        const SequenceCache::State s = f.state();
        check(f.completes == 0 && s.evictions == 1 && s.disk == 0 && s.parked == 2,
              "   A, whose cells the RAM above the reserve would not take, is let go uncompleted");
        f.ram_spare = [] { return int64_t(-1); };
        check(f.shed() == 1 && f.completes == 0 && f.state().disk == 0, "   and below the reserve shed() lets B go so");
    }
    {
        Wide f;
        std::string msg;
        check(f.open_disk(dir, kSmallTier, msg), "a tier that holds one of two conversations opens");
        const std::vector<int64_t> x = tokens(50000, kE), y = tokens(60000, kE), z = tokens(70000, kF);
        std::vector<int64_t> y2 = y;
        y2.push_back(7);
        f.run(x);
        f.run(y);   // X parked
        f.run(z);   // Y parked beside it
        f.run(d);   // Z parked: X and Y leave the RAM
        const SequenceCache::State s = f.state();
        check(s.disk == 1 && s.evictions == 1 && f.completes == 1 && f.packed == kE,
              "9. a park that evicts two to a tier that holds one: one written, the other let go");
        check(f.run(y2) == kE && f.bad_loads == 0, "   the more recently used one, which comes back whole");
    }
#if defined(_WIN32)
    {
        Big f;
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "a tier beside a park of a MiB a cell opens");
        std::vector<int64_t> d2 = d;
        d2.push_back(7);
        f.run(d);
        const bool limited = limit_commit(uint64_t(256) << 20);
        f.run(e);   // D parked: its copy's GiB not given
        limit_commit(0);
        const SequenceCache::State s = f.state();
        check(limited && s.parked == 1 && s.disk == 1, "10. a park whose copy the RAM does not give: on the disk tier");
        check(f.run(d2) == kD && f.bad_loads == 0, "    and it comes back from its file whole");
    }
#endif
    {   // 11. park_slots = 1 with park_session(s, defer_disk=true) + flush_pending_spills + restore
        Fake f(2, uint64_t(1) << 20, 1);
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "11. park_slots=1 two-session tier opens");
        int ensure_calls = 0;
        f.ensure_kv = [&](int64_t) {
            ++ensure_calls;
            return true;
        };
        f.run(a);   // session 0
        f.run(b);   // session 1 (current is 1)
        const int ec_before = ensure_calls;
        check(f.park_session(0, /*defer_disk=*/true), "   park_session(0, defer_disk=true) parks idle session 0");
        check(ensure_calls == ec_before, "   park_session does not call ensure_kv");
        check(f.cells_of(0) == 0 && f.cells_of(1) == kB && f.current() == 1,
              "   session 0 cleared, session 1 untouched and still selected");
        check(f.state().parked == 1 && f.state().disk == 0, "   A parked in RAM");
        // Park session 1 with defer_disk=true: A marked spill_pending, zero synchronous disk write
        const int packs_before = f.packs;
        check(f.park_session(1, /*defer_disk=*/true), "   park_session(1, defer_disk=true) stages A without disk I/O");
        check(ensure_calls == ec_before && f.packs == packs_before, "   still zero ensure_kv and zero disk writes");
        check(f.state().parked == 2 && f.state().disk == 0, "   both held in RAM until flushed");
        // Flush pending spill outside lane_window()
        check(f.write_ahead(), "   write_ahead flushes pending spill A to SSD");
        check(f.state().parked == 2 && f.state().disk == 1 && f.packs > packs_before,
              "   A moved to SSD, B stays in RAM");
        // Restore A from SSD and B from RAM
        check(f.run(a2) == kA && f.bad_loads == 0, "   A restores whole from SSD");
        check(f.run(b2) == kB && f.bad_loads == 0, "   B restores whole from RAM");
    }
    {   // 12. park_session budget overflow marks spill_pending; ram_spare still blocks; SSD-restored defers cleanly
        const uint64_t tight_budget = (uint64_t) kA * kRow + kCkptBytes + 1000;   // fits A alone, not A + B
        Fake f(2, tight_budget, 1);
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "12. tight-budget park_slots=1 tier opens");
        f.run(a);   // session 0
        f.run(b);   // session 1
        check(f.park_session(0, /*defer_disk=*/true), "   first park fits in budget");
        const int packs_before = f.packs;
        check(f.park_session(1, /*defer_disk=*/true),
              "   second deferred park marks first spill_pending when budget holds each copy individually");
        check(f.packs == packs_before && f.pending_spill_size() == 1,
              "   zero synchronous disk I/O during deferred park");
        // Verify ram_spare refusal still falls back without touching session
        Fake f2(2, uint64_t(1) << 20, 1);
        check(f2.open_disk(dir, uint64_t(1) << 30, msg), "   second tier opens for ram_spare check");
        f2.run(a);
        f2.run(b);
        check(f2.park_session(0, /*defer_disk=*/true), "   first park succeeds");
        f2.ram_spare = [] { return int64_t(100); };
        check(!f2.park_session(1, /*defer_disk=*/true) && f2.cells_of(1) == kB,
              "   deferred park returns false when ram_spare cannot hold incoming copy");
        // Verify a conversation restored from SSD can park with defer_disk=true instead of dropping (BUG-2)
        Fake f3(2, uint64_t(1) << 20, 1);
        check(f3.open_disk(dir, uint64_t(1) << 30, msg), "   third tier opens for SSD-restored deferred park");
        f3.run(a);
        f3.run(b);
        check(f3.park_session(0, /*defer_disk=*/false), "   A parked in RAM");
        check(f3.park_session(1, /*defer_disk=*/false), "   B parked in RAM, A spilled to SSD");
        check(f3.run(a2) == kA && f3.bad_loads == 0, "   A restored from SSD (holds live_.file)");
        const int packs_ssd = f3.packs;
        check(f3.park_session(0, /*defer_disk=*/true) && f3.packs == packs_ssd,
              "   restored-from-SSD session parks with defer_disk=true without dropping or sync disk I/O");
    }
    {   // 13. opportunistic SSD -> RAM promotion respecting park_slots, budget, ram_spare
        Fake f(2, uint64_t(1) << 20, 1);
        std::string msg;
        check(f.open_disk(dir, uint64_t(1) << 30, msg), "13. promotion tier opens");
        f.run(a);   // session 0
        f.run(b);   // session 1
        check(f.park_session(0, /*defer_disk=*/false), "   A parked in RAM");
        check(f.park_session(1, /*defer_disk=*/false), "   B parked in RAM, A spilled to SSD");
        check(f.state().parked == 2 && f.state().disk == 1, "   1 in RAM (B), 1 on SSD (A)");
        check(!f.promote_from_disk(), "   no free RAM slot while B is in RAM: nothing promoted");
        // Restore B -> frees the 1 RAM slot!
        check(f.run(b2) == kB && f.bad_loads == 0, "   B returns to GPU, freeing RAM slot");
        // Blocked while ram_spare is below A's bytes
        f.ram_spare = [] { return int64_t(100); };
        check(!f.promote_from_disk() && f.state().disk == 1,
              "   ram_spare too low: A stays on SSD");
        // Once ram_spare allows, A promotes cleanly to RAM (CPU-only, no ensure_kv)
        f.ram_spare = [] { return int64_t(1 << 20); };
        int ensure_calls = 0;
        f.ensure_kv = [&](int64_t) {
            ++ensure_calls;
            return true;
        };
        check(f.promote_from_disk(), "   A promoted from SSD to RAM once slot freed and ram_spare allows");
        check(ensure_calls == 0 && f.state().parked == 1 && f.state().disk == 0,
              "   promotion did not call ensure_kv and A is now RAM-resident");
        check(f.run(a2) == kA && f.bad_loads == 0, "   promoted A restores whole from RAM");
    }
    std::filesystem::remove_all(root, ec);
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
