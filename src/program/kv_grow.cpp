// src/program/kv_grow.cpp - the elastic K/V's sizing at the start, its growth into the expert cache's slots and its
// trim back (kv_grow.hpp).
#include "kv_grow.hpp"

#include "lamina/core/device_memory.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/program/kv_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace lamina::program {

bool KvGrow::init(const Home& home, int64_t bound_slot, int64_t pins, int64_t max_context, int vram_reserve_mib,
                  bool fit_auto, int64_t pool_tokens) {
    home_ = home;
    max_context_ = max_context;
    lamina::core::ExpertCache& xcache = *home.cache;
    // chunks the K/V can still take: the cache's slots it may have, the VRAM free past the reserve
    int64_t room_chunks = 0;
    if (const char* v = std::getenv("LAMINA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) step = std::atoll(v);
    // tests: the cache keeps this many slots (at or above `bound_slot`: the K/V grows into new VRAM only)
    if (const char* v = std::getenv("LAMINA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0)
        floor = std::min<int64_t>(std::atoll(v), bound_slot);
    floor = std::max<int64_t>(floor, pins);   // the pinned slots stay with their experts
    on = lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && home.d_res != nullptr &&
         !home.res->empty() && home.src != nullptr && bound_slot >= floor;
    if (on) {
        // The whole context's K/V must fit: in the cache's slots between its floor (the pinned ones, if any) and the
        // loan's, then in new VRAM once the cache is at its floor, as far as the VRAM free past --vram-reserve-mib
        // goes (`--expert-cache auto` leaves the reserve alone; a smaller cache leaves more).  A context past that
        // would stop the engine at its first request that long: "ERR the K/V cannot grow to this prompt" (917,504
        // cells on a 3090: 13.40 GiB needed, ~12.2 GiB of slots).  Without a --max-context the context is the longest
        // that fits, in whole K/V steps (a smaller card's).
        const uint64_t G = lamina::core::vmm_granularity();
        const int64_t c0 = (int64_t) ((xcache.slot_offset(floor) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(bound_slot) / G);
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        const int64_t spare = std::max<int64_t>((int64_t) free_b - ((int64_t) vram_reserve_mib << 20), 0);
        room_chunks = std::max<int64_t>(c1 - c0, 0) + spare / (int64_t) G;
        const int64_t room = room_chunks;
        // (one session's: one conversation reaches the whole context, every other session at its least)
        auto need = [](int64_t cells) { return lamina::core::qsa_kv_elastic_need(cells + 64, -1); };
        if (need(max_context) > room) {
            int64_t fit = 0;   // the longest context, in whole K/V steps, whose K/V fits
            for (int64_t l = 1, h = max_context / step; l <= h;) {
                const int64_t mid = l + (h - l) / 2;
                if (need(mid * step) <= room) {
                    fit = mid * step;
                    l = mid + 1;
                } else h = mid - 1;
            }
            const double gib = (double) G / kGiB;
            if (fit_auto && fit >= step) {
                std::fprintf(stderr,
                             "lamina serve: the context is %lld cells, what the main GPU holds: the trained %lld need "
                             "%.2f GiB of K/V and it has %.2f (its cache's slots, the VRAM free past "
                             "--vram-reserve-mib); --max-context sets one\n",
                             (long long) fit, (long long) max_context, (double) need(max_context) * gib,
                             (double) room * gib);
                max_context_ = max_context = fit;
            } else {
                char pins_text[64] = "";
                if (pins > 0)
                    std::snprintf(pins_text, sizeof pins_text, ", or the main GPU's vram-only %.2f GiB lower",
                                  (double) (need(max_context) - room) * gib + 0.05);
                std::fprintf(stderr,
                             "lamina serve: the elastic K/V needs %.2f GiB for the whole context and the main GPU has "
                             "%.2f for it (its cache's slots%s, the VRAM free past --vram-reserve-mib): --max-context "
                             "%lld at most here%s\n",
                             (double) need(max_context) * gib, (double) room * gib,
                             pins > 0 ? " past the pinned ones" : "", (long long) fit, pins_text);
                return false;
            }
        }
    }
    if (on) {
        top = lo = bound_slot;
        cells = lamina::core::qsa_kv_elastic_cells(-1);
        // the pool: what every K/V pool holds now and the room; --kv-pool-tokens lowers it, never below one context
        bound = kv_pool_default(held(), room_chunks);
        if (pool_tokens > 0) {
            if (const std::string no = kv_pool_tokens_refusal(pool_tokens, max_context); !no.empty()) {
                std::fprintf(stderr, "lamina serve: %s\n", no.c_str());
                return false;
            }
            // N cells' K/V wherever they are (not one session's, which stops at its context), beside the others' least
            const int64_t others = lamina::core::qsa_kv_elastic_chunks(0) - lamina::core::qsa_kv_elastic_chunks(0, -1);
            const int64_t cap = kv_pool_cap(lamina::core::qsa_kv_elastic_chunks_for(pool_tokens + 64, -1), others);
            if (cap > bound)
                std::fprintf(stderr,
                             "lamina serve: --kv-pool-tokens %lld: the VRAM holds %.2f of its %.2f GiB: the pool is "
                             "that\n",
                             (long long) pool_tokens, (double) bound * (double) lamina::core::vmm_granularity() / kGiB,
                             (double) cap * (double) lamina::core::vmm_granularity() / kGiB);
            bound = kv_pool_bound(bound, cap);
        }
        if (lamina::core::qsa_kv_elastic_chunks(0) > lamina::core::qsa_kv_elastic_chunks(0, -1) || pool_tokens > 0)
            std::fprintf(stderr, "lamina serve: the K/V pool: %.2f GiB for every session together (%lld chunks%s)\n",
                         (double) bound * (double) lamina::core::vmm_granularity() / kGiB, (long long) bound,
                         pool_tokens > 0 ? ", --kv-pool-tokens" : "");
        std::fprintf(stderr,
                     "lamina serve: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert cache "
                     "(%lld slots) gives the K/V room below slot %lld as the context grows\n",
                     (long long) cells, (long long) max_context,
                     (double) lamina::core::qsa_kv_elastic_mapped_bytes() / kGiB,
                     (double) lamina::core::qsa_kv_elastic_full_bytes() / kGiB, (long long) xcache.slots(),
                     (long long) bound_slot);
    } else if (lamina::core::qsa_kv_elastic()) {
        // nothing can grow it later: the whole context now, in new VRAM; without a --max-context the longest the VRAM
        // free past the reserve holds, in whole steps
        if (fit_auto) {
            const uint64_t G = lamina::core::vmm_granularity();
            size_t free_b = 0, total_b = 0;
            lamina::core::device_mem_info(&free_b, &total_b);
            const int64_t room =
                std::max<int64_t>((int64_t) free_b - ((int64_t) vram_reserve_mib << 20), 0) / (int64_t) G;
            auto need = [](int64_t c) { return lamina::core::qsa_kv_elastic_need(c + 64); };
            if (need(max_context) > room) {
                int64_t fit = 0;
                for (int64_t c = step; c < max_context && need(c) <= room; c += step) fit = c;
                if (fit == 0) {
                    std::fprintf(stderr,
                                 "lamina serve: elastic K/V: the cache cannot give slots up beside the prompt path's "
                                 "loan and %.2f GiB is free past --vram-reserve-mib, short of %lld cells' K/V; a "
                                 "smaller expert cache leaves the context VRAM\n",
                                 (double) room * (double) G / kGiB, (long long) step);
                    return false;
                }
                std::fprintf(stderr,
                             "lamina serve: the context is %lld cells, what the VRAM free past --vram-reserve-mib "
                             "holds (the cache cannot give slots up here); --max-context sets one\n",
                             (long long) fit);
                max_context_ = max_context = fit;
            }
        }
        if (pool_tokens > 0)
            std::fprintf(stderr, "lamina serve: --kv-pool-tokens: no effect, the K/V cannot grow here\n");
        if (!lamina::core::qsa_kv_elastic_grow(max_context + 64, [] { return (lamina::core::VmmChunk) 0; })) {
            std::fprintf(stderr, "lamina serve: elastic K/V: the cache cannot give slots up here and the whole K/V "
                                 "does not fit; start without --kv-grow\n");
            return false;
        }
        std::fprintf(stderr,
                     "lamina serve: elastic K/V: the cache cannot give slots up here; the whole K/V is mapped (%lld "
                     "cells)\n",
                     (long long) lamina::core::qsa_kv_elastic_cells());
    }
    return true;
}

int64_t KvGrow::held() const {
    return (int64_t) (lamina::core::qsa_kv_elastic_mapped_bytes() / lamina::core::vmm_granularity());
}

int64_t KvGrow::cells_of(int owner) const { return owner == -1 ? cells : lamina::core::qsa_kv_elastic_cells(owner); }

KvGrow::Grow KvGrow::grow(int owner, int64_t want, uint64_t keep) {
    if (!on || want <= cells_of(owner)) return Grow::Grown;
    int64_t target = std::min<int64_t>(max_context_ + 64, (want + step - 1) / step * step);
    int64_t need = lamina::core::qsa_kv_elastic_need(target, owner);
    if (need == 0) {
        if (owner == -1) cells = lamina::core::qsa_kv_elastic_cells(-1);
        return Grow::Grown;
    }
    if (held() + need > bound) {
        // past the bound: the cells asked for alone first, then the other holders give way for what those lack
        // alone (their cells past their conversations, then whole idle conversations, kv_pool.hpp); nothing gives
        // where they cannot cover it
        target = std::min<int64_t>(max_context_ + 64, want);
        need = lamina::core::qsa_kv_elastic_need(target, owner);
        if (held() + need > bound) {
            if (!make_room) return Grow::Short;
            home_.quiesce();
            if (!make_room(owner, held() + need - bound, keep) || held() + need > bound) return Grow::Short;
        }
    }
    const int64_t before = cells_of(owner);
    home_.quiesce();
    // the start's parts, as its code names them
    lamina::core::ExpertCache& xcache = *home_.cache;
    std::vector<int32_t>& host_res = *home_.res;
    const std::vector<std::pair<int32_t, int32_t>>& profile = *home_.profile;
    const std::vector<float>& usage = *home_.usage;
    const int64_t n_expert = home_.n_expert;
    lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    std::vector<int32_t> slot_owner;   // slot -> residency index
    // The slots given up are the ones just below the prompt path's loan, and the loan is most of the cache: they hold
    // experts of middling heat.  So an expert there that is hotter than the coldest one in the loan region moves into
    // that one's slot (a device copy), and the coldest is given up instead - the cache then holds what a smaller cache
    // would.  Heat: the adaptive tier's routing counts, then the profile's rank.
    std::vector<int32_t> rank;
    std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
    auto heat = [&](int32_t i) -> float {
        const float u = usage.empty() ? 0.0f : usage[(size_t) i];
        return u * 1048576.0f - (float) rank[(size_t) i];
    };
    const auto& lay = *home_.lay;
    int64_t gave = 0, moved = 0;
    auto freeable = [&]() -> int64_t {   // mapped chunks wholly inside [lo, top): a chunk a live slot shares stays
        const int64_t c0 = (int64_t) ((xcache.slot_offset(lo) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
        int64_t k = 0;
        for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
        return k;
    };
    while ((int64_t) spare_.size() + freeable() < need && lo > floor) {
        if (slot_owner.empty()) {
            slot_owner.assign((size_t) xcache.slots(), -1);
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= 0 && host_res[i] < xcache.slots()) slot_owner[(size_t) host_res[i]] = (int32_t) i;
            rank.assign(host_res.size(), (int32_t) profile.size());
            for (size_t k = 0; k < profile.size(); ++k)
                rank[(size_t) profile[k].first * (size_t) n_expert + (size_t) profile[k].second] = (int32_t) k;
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= top) cold.emplace_back(heat((int32_t) i), (int32_t) i);
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        --lo;
        ++gave;
        if (const int32_t oi = slot_owner[(size_t) lo]; oi >= 0) {
            const int64_t layer = oi / n_expert;
            int32_t vi = -1;
            if (!cold.empty() && cold.back().first < heat(oi)) {
                vi = cold.back().second;
                const int32_t vs = host_res[(size_t) vi];
                if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) <
                        (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(layer)) ||
                    cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) lo), (size_t) lay.blob_bytes(layer),
                               cudaMemcpyDeviceToDevice) != cudaSuccess)
                    vi = -1;
                else {
                    cold.pop_back();
                    host_res[(size_t) oi] = vs;
                    host_res[(size_t) vi] = lamina::core::kNotResident;
                    ++moved;
                }
            }
            if (vi < 0) host_res[(size_t) oi] = lamina::core::kNotResident;
        }
    }
    // a device-to-device cudaMemcpy does not wait for the copy: the moves still read the slots given up, and a chunk
    // unmapped under a copy faults it
    if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "lamina serve: moving experts for the K/V failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return Grow::Fault;
    }
    home_.tier->drop_free_slots(lo, top);   // no adaptive move may target a slot given up
    {
        const int64_t c0 = (int64_t) ((xcache.slot_offset(lo) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
        spare_.unmap_from(r, c0, c1);
    }
    if (gave > 0 && res_put(home_.d_res, host_res) != cudaSuccess) return Grow::Fault;
    int64_t fresh = 0;
    const bool ok = lamina::core::qsa_kv_elastic_grow(
        target,
        [&]() -> lamina::core::VmmChunk {
            if (spare_.empty()) {
                ++fresh;
                return 0;
            }   // the cache is at its floor: new memory
            return spare_.take();
        },
        owner);
    cells = lamina::core::qsa_kv_elastic_cells(-1);
    char whose[32] = "";
    if (owner >= 0) std::snprintf(whose, sizeof whose, "lane %d's ", owner);
    std::fprintf(stderr,
                 "lamina serve: %sK/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, %lld "
                 "hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                 whose, (long long) cells_of(owner), (double) lamina::core::qsa_kv_elastic_mapped_bytes() / kGiB,
                 (long long) gave, (long long) moved, (long long) (lo + (xcache.slots() - top)),
                 (long long) xcache.slots(), fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
    if (ok) return Grow::Grown;
    // the driver is out of VRAM (another program took it): what this growth mapped goes back, and the request is
    // told so, not that the pool is full
    std::fprintf(stderr, "lamina serve: the K/V could not grow to %lld cells (%s): the VRAM is taken\n",
                 (long long) target, cudaGetErrorString(cudaGetLastError()));
    shrink(owner, before);
    return Grow::NoVram;
}

void KvGrow::shrink(int owner, int64_t want) {
    if (!on) return;
    lamina::core::qsa_kv_elastic_shrink(want, [&](lamina::core::VmmChunk h) { spare_.give(h); }, owner);
    cells = lamina::core::qsa_kv_elastic_cells(-1);
}

bool KvGrow::trim(int owner, int64_t want) {
    if (!on) return true;
    const int64_t target = std::max<int64_t>(step, (want + step - 1) / step * step);
    if (cells_of(owner) < target + 2 * step || lo >= top) return true;
    home_.quiesce();
    shrink(owner, target);
    // the start's parts, as its code names them
    lamina::core::ExpertCache& xcache = *home_.cache;
    std::vector<int32_t>& host_res = *home_.res;
    const std::vector<std::pair<int32_t, int32_t>>& profile = *home_.profile;
    lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    {   // one run from the lowest unmapped chunk, as long as the chunks handed back last (one access call)
        const int64_t c0 = (int64_t) (xcache.slot_offset(lo) / G);
        int64_t cend = c0, need = (int64_t) spare_.size();
        while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
        if (!r.map_range(c0, cend, [&] { return spare_.take(); }))
            std::fprintf(stderr, "lamina serve: the expert cache could not take its VRAM back from the K/V\n");
    }
    const int64_t lo0 = lo;
    while (lo < top) {   // a slot whose chunks are all mapped again holds an expert again
        const int64_t a = (int64_t) (xcache.slot_offset(lo) / G);
        const int64_t b = (int64_t) ((xcache.slot_offset(lo + 1) + G - 1) / G);
        bool all = true;
        for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
        if (!all) break;
        ++lo;
    }
    // the refills on one stream (fill_slots: the pinned blobs' as one submission) and one sync
    const auto& lay = *home_.lay;
    std::vector<std::pair<size_t, int32_t>> filled;   // (residency index, slot), resident once landed
    std::vector<lamina::core::ExpertCache::SlotFill> fills;
    size_t pi = 0;
    for (int64_t s = lo0; s < lo; ++s) {
        const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
        for (; pi < profile.size(); ++pi) {
            const int32_t l = profile[pi].first, e = profile[pi].second;
            const size_t i = (size_t) l * (size_t) home_.n_expert + (size_t) e;
            if (host_res[i] >= 0 ||
                (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)) > room)
                continue;
            const uint8_t* b = home_.src->blob(l, e);
            if (b == nullptr) continue;
            fills.push_back({(int32_t) s, b, (int64_t) lay.blob_bytes(l), home_.src->pinned(l, e)});
            filled.emplace_back(i, (int32_t) s);
            ++pi;
            break;
        }
    }
    std::string err;
    if (!xcache.fill_slots(fills, nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = cudaGetErrorString(cudaGetLastError());
        std::fprintf(stderr, "lamina serve: refilling the expert cache failed: %s\n", err.c_str());
        return false;
    }
    for (const auto& [i, s] : filled) host_res[i] = s;
    if (res_put(home_.d_res, host_res) != cudaSuccess) return false;
    spare_.release_all();   // new ones, if any
    std::fprintf(stderr,
                 "lamina serve: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled from the "
                 "profile\n",
                 (long long) cells_of(owner), (long long) (lo - lo0));
    return true;
}

KvGrow::Grow KvGrow::fit(int owner, int64_t n, int64_t live, std::string& why, uint64_t keep) {
    if (!on) return Grow::Grown;
    const int64_t cells = cells_of(owner);
    if (n + 256 > cells) {
        short_ = 0;
        const Grow g = grow(owner, n + 256, keep);
        if (g == Grow::Fault) why = "the K/V cannot grow to this prompt: moving the experts for it failed";
        return g;
    }
    if (cells >= std::max<int64_t>(step, (n + 256 + step - 1) / step * step) + 2 * step) {
        // never below the live sequence: the prompt cache may stash all of its cells next
        if (++short_ >= 2 && !trim(owner, std::max<int64_t>(n, live) + 256)) {
            why = "the K/V could not give its VRAM back to the expert cache";
            return Grow::Fault;
        }
    } else {
        short_ = 0;
    }
    return Grow::Grown;
}

}   // namespace lamina::program
