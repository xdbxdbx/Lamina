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
                  bool fit_auto, int64_t pool_tokens, int n_lanes) {
    home_ = home;
    max_context_ = max_context;
    usable_pool_tokens_ = 0;
    short_.clear();
    lamina::core::ExpertCache& xcache = *home.cache;
    int64_t room_chunks = 0;
    if (const char* v = std::getenv("LAMINA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) step = std::atoll(v);
    // tests: the cache keeps this many slots (at or above `bound_slot`: the K/V grows into new VRAM only)
    if (const char* v = std::getenv("LAMINA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0)
        floor = std::min<int64_t>(std::atoll(v), bound_slot);
    floor = std::max<int64_t>(floor, pins);   // the pinned slots stay with their experts
    on = lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && home.d_res != nullptr &&
         !home.res->empty() && home.src != nullptr && bound_slot >= floor;
    const int lanes_count = std::max(1, n_lanes);
    if (on) {
        // The whole context's K/V must fit: in the cache's slots between its floor (the pinned ones, if any) and the
        // loan's, then in new VRAM once the cache is at its floor, as far as the VRAM free past --vram-reserve-mib
        // goes (`--expert-cache auto` leaves the reserve alone; a smaller cache leaves more).  Without a --max-context
        // the context is the longest that fits, in whole K/V steps.
        const uint64_t G = lamina::core::vmm_granularity();
        const int64_t c0 = (int64_t) ((xcache.slot_offset(floor) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(bound_slot) / G);
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        const int64_t spare = std::max<int64_t>((int64_t) free_b - ((int64_t) vram_reserve_mib << 20), 0);
        room_chunks = std::max<int64_t>(c1 - c0, 0) + spare / (int64_t) G;
        const int64_t room = room_chunks;
        auto need = [](int64_t c) { return lamina::core::qsa_kv_elastic_need(c + kKvPoolPromptMarginTokens, -1); };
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
        const uint64_t G = lamina::core::vmm_granularity();
        const int64_t others_least =
            lamina::core::qsa_kv_elastic_chunks(0) - lamina::core::qsa_kv_elastic_chunks(0, -1);
        auto chunks_for = [](int64_t eff) { return lamina::core::qsa_kv_elastic_chunks_for(eff, -1); };
        bound = kv_pool_default(held(), room_chunks);
        if (pool_tokens > 0) {
            if (const std::string no = kv_pool_tokens_refusal(pool_tokens, max_context); !no.empty()) {
                std::fprintf(stderr, "lamina serve: %s\n", no.c_str());
                return false;
            }
            const int64_t cap = kv_pool_cap(pool_tokens, lanes_count, step, others_least, chunks_for);
            if (cap > bound)
                std::fprintf(stderr,
                             "lamina serve: --kv-pool-tokens %lld: the VRAM holds %.2f of its %.2f GiB: the pool is "
                             "that\n",
                             (long long) pool_tokens, (double) bound * (double) G / kGiB,
                             (double) cap * (double) G / kGiB);
            bound = kv_pool_bound(bound, cap);
        }
        usable_pool_tokens_ =
            kv_pool_usable_tokens(pool_tokens, max_context * (int64_t) lanes_count, bound, lanes_count, step,
                                  others_least, chunks_for);
        if (others_least > 0 || pool_tokens > 0)
            std::fprintf(stderr,
                         "lamina serve: the K/V pool: %.2f GiB for %d session(s) together (%lld chunks, %lld usable "
                         "tokens%s)\n",
                         (double) bound * (double) G / kGiB, lanes_count, (long long) bound,
                         (long long) usable_pool_tokens_, pool_tokens > 0 ? ", --kv-pool-tokens" : "");
        std::fprintf(stderr,
                     "lamina serve: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert cache "
                     "(%lld slots) gives the K/V room below slot %lld as the context grows\n",
                     (long long) cells, (long long) max_context,
                     (double) lamina::core::qsa_kv_elastic_mapped_bytes() / kGiB,
                     (double) lamina::core::qsa_kv_elastic_full_bytes() / kGiB, (long long) xcache.slots(),
                     (long long) bound_slot);
    } else if (lamina::core::qsa_kv_elastic()) {
        if (fit_auto) {
            const uint64_t G = lamina::core::vmm_granularity();
            size_t free_b = 0, total_b = 0;
            lamina::core::device_mem_info(&free_b, &total_b);
            const int64_t room =
                std::max<int64_t>((int64_t) free_b - ((int64_t) vram_reserve_mib << 20), 0) / (int64_t) G;
            auto need = [](int64_t c) { return lamina::core::qsa_kv_elastic_need(c + kKvPoolPromptMarginTokens); };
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
        if (!lamina::core::qsa_kv_elastic_grow(max_context + kKvPoolPromptMarginTokens,
                                               [] { return (lamina::core::VmmChunk) 0; })) {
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
    return on ? (int64_t) (lamina::core::qsa_kv_elastic_mapped_bytes() / lamina::core::vmm_granularity()) : 0;
}

int64_t KvGrow::cells_of(int owner) const { return on ? lamina::core::qsa_kv_elastic_cells(owner) : 0; }

int64_t KvGrow::freeable() const {
    lamina::core::ExpertCache& xcache = *home_.cache;
    const lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c0 = (int64_t) ((xcache.slot_offset(lo) + G - 1) / G);
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    int64_t k = 0;
    for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
    return k;
}

int64_t KvGrow::unmapped() const {
    lamina::core::ExpertCache& xcache = *home_.cache;
    const lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    int64_t k = 0;
    for (int64_t c = (int64_t) (xcache.slot_offset(lo) / G); c < c1; ++c) k += r.mapped(c) ? 0 : 1;
    return k;
}

std::vector<float> KvGrow::heats() const {
    const std::vector<std::pair<int32_t, int32_t>>& profile = *home_.profile;
    const std::vector<float>& usage = *home_.usage;
    const size_t n = home_.res->size();
    std::vector<float> h(n, -(float) profile.size());
    for (size_t k = 0; k < profile.size(); ++k)
        h[(size_t) profile[k].first * (size_t) home_.n_expert + (size_t) profile[k].second] = -(float) k;
    for (size_t i = 0; i < n && !usage.empty(); ++i) h[i] += usage[i] * 1048576.0f;
    return h;
}

bool KvGrow::give_slots(int64_t want, int64_t& gave, int64_t& moved) {
    lamina::core::ExpertCache& xcache = *home_.cache;
    std::vector<int32_t>& host_res = *home_.res;
    const int64_t n_expert = home_.n_expert;
    lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    std::vector<int32_t> owner;
    std::vector<float> heat;
    std::vector<std::pair<float, int32_t>> cold;
    const auto& lay = *home_.lay;
    gave = moved = 0;
    while ((int64_t) spare_.size() + freeable() < want && lo > floor) {
        if (owner.empty()) {
            owner.assign((size_t) xcache.slots(), -1);
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
            heat = heats();
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= top) cold.emplace_back(heat[i], (int32_t) i);
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        --lo;
        ++gave;
        if (const int32_t oi = owner[(size_t) lo]; oi >= 0) {
            const int64_t layer = oi / n_expert;
            int32_t vi = -1;
            if (!cold.empty() && cold.back().first < heat[(size_t) oi]) {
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
    if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "lamina serve: moving experts out of the cache's slots given up failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    home_.tier->drop_free_slots(lo, top);
    {
        const int64_t c0 = (int64_t) ((xcache.slot_offset(lo) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
        spare_.unmap_from(r, c0, c1);
    }
    return gave == 0 || res_put(home_.d_res, host_res) == cudaSuccess;
}

bool KvGrow::take_slots(int64_t n, const std::function<lamina::core::VmmChunk()>& take, int64_t& back,
                        int64_t& mapped) {
    lamina::core::ExpertCache& xcache = *home_.cache;
    std::vector<int32_t>& host_res = *home_.res;
    lamina::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
    const int64_t had = r.mapped_count();
    {
        const int64_t c0 = (int64_t) (xcache.slot_offset(lo) / G);
        int64_t cend = c0, need = n;
        while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
        if (!r.map_range(c0, cend, take))
            std::fprintf(stderr, "lamina serve: the expert cache could not take its VRAM back\n");
    }
    mapped = r.mapped_count() - had;
    const int64_t lo0 = lo;
    while (lo < top) {
        const int64_t a = (int64_t) (xcache.slot_offset(lo) / G);
        const int64_t b = (int64_t) ((xcache.slot_offset(lo + 1) + G - 1) / G);
        bool all = true;
        for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
        if (!all) break;
        ++lo;
    }
    back = lo - lo0;
    const auto& lay = *home_.lay;
    std::vector<std::pair<size_t, int32_t>> filled;
    std::vector<lamina::core::ExpertCache::SlotFill> fills;
    std::vector<int32_t> out;
    if (back > 0) {
        const std::vector<float> heat = heats();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] < 0) out.push_back((int32_t) i);
        std::stable_sort(out.begin(), out.end(),
                         [&](int32_t a, int32_t b) { return heat[(size_t) a] > heat[(size_t) b]; });
    }
    std::vector<char> done(out.size(), 0);
    size_t first = 0;
    for (int64_t s = lo0; s < lo; ++s) {
        const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
        while (first < out.size() && done[first]) ++first;
        for (size_t k = first; k < out.size(); ++k) {
            if (done[k]) continue;
            const size_t i = (size_t) out[k];
            const int32_t l = (int32_t) (i / (size_t) home_.n_expert), e = (int32_t) (i % (size_t) home_.n_expert);
            if ((uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)) > room) continue;
            done[k] = 1;
            const uint8_t* b = home_.src->blob(l, e);
            if (b == nullptr) continue;
            fills.push_back({(int32_t) s, b, (int64_t) lay.blob_bytes(l), home_.src->pinned(l, e)});
            filled.emplace_back(i, (int32_t) s);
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
    return res_put(home_.d_res, host_res) == cudaSuccess;
}

KvGrow::Grow KvGrow::grow(int owner, int64_t want, uint64_t keep) {
    if (!on) return Grow::Grown;
    const int64_t before = cells_of(owner);
    if (want <= before) return Grow::Grown;
    const int64_t cap_cells = max_context_ + kKvPoolPromptMarginTokens;
    const int64_t exact = std::min<int64_t>(cap_cells, want);
    int64_t target = std::min<int64_t>(cap_cells, (exact + step - 1) / step * step);
    int64_t need = lamina::core::qsa_kv_elastic_need(target, owner);
    if (need > 0 && bound > 0 && held() + need > bound) {
        // The rounded step does not fit the remaining pool headroom; try the exact cell count first.
        target = exact;
        need = lamina::core::qsa_kv_elastic_need(target, owner);
    }
    if (need == 0) {
        cells = lamina::core::qsa_kv_elastic_cells(-1);
        return Grow::Grown;
    }
    if (bound > 0 && held() + need > bound) {
        const int64_t deficit = held() + need - bound;
        if (!make_room || !make_room(owner, deficit, keep)) return Grow::Short;
        if (held() + need > bound) return Grow::Short;
    }
    home_.quiesce();
    int64_t gave = 0, moved = 0;
    if (!give_slots(need, gave, moved)) return Grow::Fault;
    int64_t fresh = 0;
    const bool ok = lamina::core::qsa_kv_elastic_grow(
        target,
        [&]() -> lamina::core::VmmChunk {
            if (spare_.empty()) {
                ++fresh;
                return 0;
            }
            return spare_.take();
        },
        owner);
    cells = lamina::core::qsa_kv_elastic_cells(-1);
    const lamina::core::ExpertCache& xcache = *home_.cache;
    char whose[32] = "";
    if (owner >= 0) std::snprintf(whose, sizeof whose, "lane %d's ", owner);
    std::fprintf(stderr,
                 "lamina serve: %sK/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, %lld "
                 "hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                 whose, (long long) cells_of(owner), (double) lamina::core::qsa_kv_elastic_mapped_bytes() / kGiB,
                 (long long) gave, (long long) moved, (long long) (lo + (xcache.slots() - top)),
                 (long long) xcache.slots(), fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
    if (ok) return Grow::Grown;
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

bool KvGrow::return_spare() {
    if (!on || spare_.empty()) return true;
    home_.quiesce();
    int64_t back = 0, mapped = 0;
    if (lo < top) {
        if (!take_slots((int64_t) spare_.size(), [&] { return spare_.take(); }, back, mapped)) {
            spare_.release_all();
            return false;
        }
    }
    spare_.release_all();
    if (back > 0)
        std::fprintf(stderr, "lamina serve: %lld slots returned to the expert cache, refilled with the hottest experts\n",
                     (long long) back);
    return true;
}

bool KvGrow::trim(int owner, int64_t want) {
    if (!on) return true;
    const int64_t target = std::max<int64_t>(step, (want + step - 1) / step * step);
    if (cells_of(owner) < target + 2 * step) return true;
    home_.quiesce();
    shrink(owner, target);
    int64_t back = 0, mapped = 0;
    if (lo < top && !spare_.empty()) {
        if (!take_slots((int64_t) spare_.size(), [&] { return spare_.take(); }, back, mapped)) {
            spare_.release_all();
            return false;
        }
    }
    spare_.release_all();
    short_[owner] = 0;
    std::fprintf(stderr,
                 "lamina serve: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled with the "
                 "hottest experts\n",
                 (long long) cells_of(owner), (long long) back);
    return true;
}

bool KvGrow::give_vram(uint64_t bytes, uint64_t& freed, int64_t& slots, int64_t& moved) {
    freed = 0;
    slots = moved = 0;
    if (!on || (spare_.empty() && lo <= floor && freeable() == 0)) return true;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t want = (int64_t) ((bytes + G - 1) / G);
    home_.quiesce();
    if (!give_slots(want, slots, moved)) return false;
    int64_t n = 0;
    for (; n < want && !spare_.empty(); ++n) lamina::core::vmm_chunk_free(spare_.take());
    lent_ += n;
    freed = (uint64_t) n * G;
    return true;
}

bool KvGrow::take_vram(uint64_t bytes, uint64_t& got, int64_t& slots) {
    got = 0;
    slots = 0;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t n = std::min<int64_t>(lent_, (int64_t) (bytes / G));
    if (!on || n == 0) return true;
    home_.quiesce();
    int64_t mapped = 0;
    if (!take_slots(n, [] { return (lamina::core::VmmChunk) 0; }, slots, mapped)) return false;
    lent_ = mapped == 0 && unmapped() == 0 ? 0 : std::max<int64_t>(lent_ - mapped, 0);
    got = (uint64_t) mapped * G;
    return true;
}

KvGrow::Grow KvGrow::fit(int owner, int64_t n, int64_t live, std::string& why, uint64_t keep) {
    if (!on) return Grow::Grown;
    const int64_t cur = cells_of(owner);
    if (n + kKvPoolLaneMarginTokens > cur) {
        short_[owner] = 0;
        const Grow g = grow(owner, n + kKvPoolLaneMarginTokens, keep);
        if (g == Grow::Fault) why = "the K/V cannot grow to this prompt: moving the experts for it failed";
        return g;
    }
    if (cur >= std::max<int64_t>(step, (n + kKvPoolLaneMarginTokens + step - 1) / step * step) + 2 * step) {
        // never below the live sequence: the prompt cache may stash all of its cells next
        if (++short_[owner] >= 2 && !trim(owner, std::max<int64_t>(n, live) + kKvPoolLaneMarginTokens)) {
            why = "the K/V could not give its VRAM back to the expert cache";
            return Grow::Fault;
        }
    } else {
        short_[owner] = 0;
    }
    return Grow::Grown;
}

}   // namespace lamina::program
