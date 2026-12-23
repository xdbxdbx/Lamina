// include/lamina/program/kv_pool.hpp - the elastic K/V's pool of Flash-Next's lanes (--batch): its bound and who gives
// way when it is full (header-only: tests/core/kv_pool_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::program {

/// Default elastic K/V growth step and per-lane token margins (matching kv_grow and serve_loop).
inline constexpr int64_t kKvPoolStepTokens = 8192;
inline constexpr int64_t kKvPoolPromptMarginTokens = 64;
inline constexpr int64_t kKvPoolLaneMarginTokens = 256;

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
/// conversation goes (parked when possible, else dropped) and it is left at its least; `chunks` it frees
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

/// For a pool that cannot back `need` more chunks: the holders that may give (never `self`) give way, first every
/// one's chunks past its conversation (which loses nothing), the one used longest ago first, then whole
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

/// The pool's default bound in chunks: what the K/V pools hold at the start and the room they can still take there -
/// what one stream can reach.  It holds with lanes; one stream alone never reaches past it.
inline int64_t kv_pool_default(int64_t held, int64_t room) { return held + room; }

/// Effective token count sized for `--kv-pool-tokens N` across `n_lanes` active lanes: adds the prompt margin once
/// plus `(n_lanes - 1)` extra `step_tokens` rounding steps and per-extra-lane margins so all active lanes together
/// hold the full `N` tokens despite per-lane step rounding.
constexpr int64_t kv_pool_effective_tokens(int64_t pool_tokens, int n_lanes,
                                           int64_t step_tokens = kKvPoolStepTokens,
                                           int64_t prompt_margin = kKvPoolPromptMarginTokens,
                                           int64_t lane_margin = kKvPoolLaneMarginTokens) {
    if (pool_tokens <= 0) return 0;
    const int64_t extra_lanes = std::max<int64_t>(0, (int64_t) n_lanes - 1);
    const int64_t step = std::max<int64_t>(0, step_tokens);
    const int64_t p_margin = std::max<int64_t>(0, prompt_margin);
    const int64_t l_margin = std::max<int64_t>(0, lane_margin);
    return pool_tokens + p_margin + extra_lanes * (step + l_margin);
}

/// What --kv-pool-tokens N means in chunks: one session's chunks sized for the effective token demand (`session_at_n`,
/// including pooled-key row overhead), beside every other holder's least (`others_least`).
inline int64_t kv_pool_cap(int64_t session_at_n, int64_t others_least) { return session_at_n + others_least; }

/// Multi-lane overload: sizes `session_at_n` via `chunks_for(kv_pool_effective_tokens(...))`, which includes
/// pooled-key row overhead, `(n_lanes - 1)` extra growth steps, and per-lane margins.
template <class ChunksFor>
inline int64_t kv_pool_cap(int64_t pool_tokens, int n_lanes, int64_t step_tokens, int64_t others_least,
                           ChunksFor&& chunks_for, int64_t prompt_margin = kKvPoolPromptMarginTokens,
                           int64_t lane_margin = kKvPoolLaneMarginTokens) {
    if (pool_tokens <= 0) return 0;
    const int64_t eff = kv_pool_effective_tokens(pool_tokens, n_lanes, step_tokens, prompt_margin, lane_margin);
    return kv_pool_cap(chunks_for(eff), others_least);
}

/// Actual VRAM-capped usable pool token count for `INFO kv_pool_tokens=<usable>`.
/// When `requested_tokens > 0` and its `kv_pool_cap` fits in `bound_chunks`, returns `requested_tokens`.
/// Otherwise binary-searches the largest token count in `[0, hi_init]` whose `kv_pool_cap` fits in `bound_chunks`
/// (`hi_init` is `requested_tokens` when positive, else `max_tokens`).
template <class ChunksFor>
inline int64_t kv_pool_usable_tokens(int64_t requested_tokens, int64_t max_tokens, int64_t bound_chunks,
                                     int n_lanes, int64_t step_tokens, int64_t others_least, ChunksFor&& chunks_for,
                                     int64_t prompt_margin = kKvPoolPromptMarginTokens,
                                     int64_t lane_margin = kKvPoolLaneMarginTokens) {
    if (bound_chunks <= 0) return 0;
    const int64_t hi_init = requested_tokens > 0 ? requested_tokens : max_tokens;
    if (hi_init <= 0) return 0;
    if (kv_pool_cap(hi_init, n_lanes, step_tokens, others_least, chunks_for, prompt_margin, lane_margin) <=
        bound_chunks)
        return hi_init;
    int64_t lo = 0, hi = hi_init - 1, best = 0;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (mid == 0 || kv_pool_cap(mid, n_lanes, step_tokens, others_least, chunks_for, prompt_margin,
                                    lane_margin) <= bound_chunks) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

/// The pool's bound in chunks: `room`, its default (kv_pool_default), and with --kv-pool-tokens (`cap_chunks` > 0,
/// kv_pool_cap) the lower of the two
inline int64_t kv_pool_bound(int64_t room, int64_t cap_chunks) {
    return cap_chunks > 0 ? std::min(room, cap_chunks) : room;
}

/// Target cell count rounded up to `step`, at least one `step`.
inline int64_t kv_pool_trim_target(int64_t want, int64_t step) {
    return std::max<int64_t>(step, (want + step - 1) / step * step);
}

/// Whether an owner holding `cur` cells is far enough over `want` to trim (independent of `lo >= top`).
inline bool kv_pool_should_trim(int64_t cur, int64_t want, int64_t step) {
    return cur >= kv_pool_trim_target(want, step) + 2 * step;
}

/// Tracks per-owner consecutive short requests: returns true once `owner` reaches 2 consecutive short requests.
template <class Map>
inline bool kv_pool_note_short(Map& short_counts, int owner, int64_t cur, int64_t n, int64_t step,
                               int64_t lane_margin = kKvPoolLaneMarginTokens) {
    if (kv_pool_should_trim(cur, n + lane_margin, step)) return ++short_counts[owner] >= 2;
    short_counts[owner] = 0;
    return false;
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
