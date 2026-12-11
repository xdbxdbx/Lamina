// include/lamina/program/kv_pool.hpp - the elastic K/V's pool of Flash-Next's lanes (--batch): its bound and who gives
// way when it is full (header-only: tests/core/kv_pool_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::program {

/// A holder of the pool's chunks: an engine session, what it maps, its least mapping (a page of each array), what its
/// conversation needs (`least` when it holds none), whether it may give anything (not when it decodes, reads a prompt,
/// or lends a request its start) and when it was used last (0: never)
struct KvHolder {
    int id = -1;
    int64_t mapped = 0, least = 0, keep = 0;
    bool busy = false;
    uint64_t used = 0;
};
/// A step of giving way: holder `id` keeps its conversation and gives its chunks past it, or with `whole` its
/// conversation goes (dropped, as Strata drops an idle slot's) and it is left at its least; `chunks` it frees
struct KvGive {
    int id = -1;
    bool whole = false;
    int64_t chunks = 0;
};
/// What the engine knows of a session (the serve loop's give-way): its chunks mapped, its least, its conversation's
/// chunks (its least when it holds none), whether it decodes as a lane, when the prompt cache last used it
struct KvSession {
    int64_t mapped = 0, least = 0, conversation = 0;
    bool decodes = false;
    uint64_t used = 0;
};
/// The holders the give-way weighs, session s holder s: busy where it decodes or `keep` holds it (bit s: the request
/// being read there, the session it copies its start from)
inline std::vector<KvHolder> kv_pool_holders(const std::vector<KvSession>& sessions, uint64_t keep) {
    std::vector<KvHolder> h;
    for (size_t s = 0; s < sessions.size(); ++s) {
        const KvSession& x = sessions[s];
        h.push_back({(int) s, x.mapped, x.least, x.conversation, x.decodes || ((keep >> s) & 1) != 0, x.used});
    }
    return h;
}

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

// The pool's two settings that are open (the brief's): each is decided here alone.
/// The pool's default bound in chunks: what the K/V pools hold at the start and the room they can still take there -
/// what one stream can reach.  It holds with lanes; one stream alone never reaches past it.
inline int64_t kv_pool_default(int64_t held, int64_t room) { return held + room; }
/// What --kv-pool-tokens N means in chunks: N cells' K/V for all the sessions together, one session's chunks at N cells
/// (`session_at_n`), beside every other holder's least (`others_least`), so the pool's whole is N tokens (Strata's
/// rule) and one session alone reaches N, of which --max-context is each one's own limit.
inline int64_t kv_pool_cap(int64_t session_at_n, int64_t others_least) { return session_at_n + others_least; }

/// The pool's bound in chunks: `room`, its default (kv_pool_default), and with --kv-pool-tokens (`cap_chunks` > 0,
/// kv_pool_cap) the lower of the two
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
