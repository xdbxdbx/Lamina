// include/lamina/program/kv_pool.hpp - the elastic K/V's pool of Flash-Next's lanes (--batch): its bound and who gives
// way when it is full (header-only: tests/core/kv_pool_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::program {

/// A holder of the pool's chunks: the engine's session (-1) or a lane, what it maps, its least mapping (a page of
/// each array), what its conversation needs (`least` when it holds none), whether it may give anything (not when it
/// decodes, reads a prompt, or is what a request continues from) and when it was used last (0: never)
struct KvHolder {
    int id = -1;
    int64_t mapped = 0, least = 0, keep = 0;
    bool busy = false;
    unsigned long long used = 0;
};
/// A step of giving way: holder `id` keeps its conversation and gives its chunks past it, or with `whole` its
/// conversation goes (parked where the conversation cache takes it) and it is left at its least; `chunks` it frees
struct KvGive {
    int id = -1;
    bool whole = false;
    int64_t chunks = 0;
};

/// Strata's rule for a pool that cannot back `need` more chunks: the holders that may give (never `self`) give way,
/// first every one's chunks past its conversation (which loses nothing), the one used longest ago first, then whole
/// conversations, the one used longest ago first, until `need` is covered.  When all of them together would not cover
/// it, nothing gives: false, `out` empty.
inline bool kv_pool_give_way(const std::vector<KvHolder>& holders, int64_t need, int self, std::vector<KvGive>& out) {
    out.clear();
    if (need <= 0) return true;
    std::vector<const KvHolder*> givers;
    int64_t could = 0;
    for (const KvHolder& h : holders) {
        if (h.busy || h.id == self || h.mapped <= h.least) continue;
        givers.push_back(&h);
        could += h.mapped - h.least;
    }
    if (could < need) return false;
    std::stable_sort(givers.begin(), givers.end(),
                     [](const KvHolder* a, const KvHolder* b) { return a->used < b->used; });
    for (const KvHolder* h : givers) {   // the cells past each conversation
        const int64_t past = h->mapped - std::max(h->keep, h->least);
        if (past <= 0) continue;
        out.push_back({h->id, false, past});
        need -= past;
        if (need <= 0) return true;
    }
    for (const KvHolder* h : givers) {   // whole conversations
        const int64_t conv = std::min(h->mapped, std::max(h->keep, h->least)) - h->least;
        if (conv <= 0) continue;
        out.push_back({h->id, true, conv});
        need -= conv;
        if (need <= 0) return true;
    }
    return true;   // (could >= need: not reached)
}

/// The pool's bound in chunks: `room`, the chunks the elastic K/V holds and can still take at the start (its default:
/// what one stream can reach), and with --kv-pool-tokens (`cap_chunks` > 0: one session's chunks at that many cells
/// beside every other holder's least) the lower of the two
inline int64_t kv_pool_bound(int64_t room, int64_t cap_chunks) {
    return cap_chunks > 0 ? std::min(room, cap_chunks) : room;
}

/// --kv-pool-tokens N against the served context: "" where it is taken (0: the default), else why not
inline std::string kv_pool_tokens_refusal(int64_t tokens, int64_t max_context) {
    if (tokens < 0) return "--kv-pool-tokens must be 0 (the default) or more";
    if (tokens > 0 && tokens < max_context)
        return "--kv-pool-tokens " + std::to_string(tokens) + " must hold one whole context (--max-context " +
               std::to_string(max_context) + ")";
    return "";
}

}   // namespace lamina::program
