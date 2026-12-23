// src/program/serve_loop.cpp - Flash-Next's persistent engine (serve_loop.hpp): the loop's start up to READY, its
// requests, strict 1:1 batch lanes, in-order BSTOP handling, and their steps.

#include "serve_loop.hpp"

#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/kv_pool.hpp"
#include "lamina/program/lane_plan.hpp"
#include "lamina/program/sampling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace lamina::program {

namespace {

/// A serve request that failed on a CUDA fault (an illegal address: the context is lost for the whole process) hands
/// it on at once (#224), the clock locks released first: the server gives the engine up, a standalone engine ends
/// (destructors run on the lost context can hang).  An out-of-memory (a window's graph that did not fit) loses nothing:
/// it is taken off the thread and the engine ends the ordinary way, so the request's ERR reaches the client and the
/// next request starts the engine again (#37).  cudaGetLastError() clears a fault from the thread too: the probe asks
/// each context (cudaMemGetInfo, which does not wait for queued work).
void hand_on_cuda_fault() {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void) cudaGetLastError();
    (void) lamina::core::failed_call_code();
}

/// Parses the leading `<slot> ` prefix of `BGEN` / `BGENI` fields without `std::atoi`.
/// Returns false if `slot` is malformed, overflows, or falls outside `[0, n_slots)`.
bool parse_slot_prefix(std::string_view fields, int n_slots, int& slot, size_t& rest_off) {
    if (fields.empty() || n_slots <= 0) return false;
    size_t i = 0;
    uint64_t val = 0;
    while (i < fields.size() && fields[i] >= '0' && fields[i] <= '9') {
        val = val * 10 + (uint64_t) (fields[i] - '0');
        if (val >= (uint64_t) n_slots) return false;
        ++i;
    }
    if (i == 0 || (i < fields.size() && fields[i] != ' ')) return false;
    slot = (int) val;
    while (i < fields.size() && fields[i] == ' ') ++i;
    rest_off = i;
    return true;
}

}   // namespace

ServeLoop::Request::Request(ServeLoop& s)
    : dr(s.ver, s.drafter, s.drive, *s.lookup, s.rounds, s.o, s.rv.eos_ids, s.rv.max_context, s.rv.adapt_every),
      dprob((size_t) s.W, 0.0f) {}

std::vector<lamina::core::QsaState*> ServeLoop::kv_states_of(int s) {
    lamina::core::SessionState& st = session(s);
    std::vector<lamina::core::QsaState*> kv_states;
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) kv_states.push_back(&st.qsa_states[i]);
    if (use_mtp) kv_states.push_back(&mtp_of(s).kv_state());
    return kv_states;
}

int ServeLoop::run() {
    if (const int rc = start(); rc != 0) return rc;
    std::string line;
    for (;;) {
        if (lanes_active()) {
            if (!in->poll(line)) {
                if (in->ended()) break;
                idle_maintenance(false);
                if (const int rc = lane_window(0); rc != 0) return rc;
                continue;
            }
        } else if (!next_line(line)) {
            break;
        }
        if (line == proto::kQuit) break;
        if (proto::is_line(line, proto::kBStop)) {
            int slot = -1;
            if (!parse_bstop_slot(line, n_sessions(), slot)) {
                std::fprintf(stderr, "lamina batch: ignoring malformed BSTOP line: %s\n", line.c_str());
                continue;
            }
            if (!lane_stop_now(slot)) return 1;
            continue;
        }
        if (loan_line(line)) continue;
        if (const int rc = request(line); rc != 0) return rc;
    }
    for (int k = 0; k < (int) lanes.size(); ++k)
        if (lanes[(size_t) k].active && !lane_end(k, proto::kFinishCancel)) return 1;
    if (profile_dirty) save_profile("exit");   // QUIT, Ctrl+C, or the server closed stdin
    return 0;
}

int ServeLoop::start() {
    if (o.spec < 2 || rv.prefill_chunk <= 0 || thits.d_res == nullptr || host_res.empty()) {
        std::fprintf(stderr, "lamina serve: needs --spec T, --prefill CHUNK, --expert-profile P and --expert-cache\n");
        return 2;
    }
    use_mtp = !rv.mtp.empty();
    use_dflash = !rv.dflash.empty();
    drafter = eng.drafter();
    if (!use_mtp && !o.dump_draft_data.empty()) {
        std::fprintf(stderr, "lamina serve: --dump-draft-data needs the draft layer (--drafter FILE)\n");
        return 2;
    }
    ddump.dir = o.dump_draft_data;
    if (!ddump.dir.empty()) {
        rv.feed_max = 0;
        rv.prompt_split = 0;
    }
    if (!pp.setup(o, rv, eng.prompt_inputs(), err)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    if (pbuf.lend || pbuf.lend2)
        std::fprintf(stderr,
                     "lamina serve: the prompt path borrows up to %lld cache slots (%.2f GiB), %lld (%.2f GiB) "
                     "on the second GPU\n",
                     (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / kGiB, (long long) pbuf.loan2.slots(),
                     (double) pbuf.loan2.bytes() / kGiB);
    else
        std::fprintf(stderr,
                     "lamina serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
    mem_mark("the head and the prompt path");
    // ---- the elastic K/V (--kv-grow, kv_grow.hpp).  The slots it takes must stay below every loan the prompt path
    // can take.
    {
        int64_t top = xcache.slots();
        if (pbuf.lend) {
            SlotLoan probe;
            probe.cache = &xcache;
            top = probe.plan(eng.worst_loan(pbuf.offload != nullptr))
                      ? std::min<int64_t>(probe.first, pbuf.loan.first >= 0 ? pbuf.loan.first : top)
                      : 0;   // no room for the worst loan: nothing can be given up
        }
        KvGrow::Home home;
        home.cache = &xcache;
        home.res = &host_res;
        home.d_res = d_res;
        home.profile = &profile;
        home.usage = &drive.d.usage;
        home.src = srcp;
        home.lay = &xlay;
        home.n_expert = g.n_expert;
        home.tier = &tier;
        home.quiesce = [&] {
            drive.join_adapt();
            cudaDeviceSynchronize();
            land_moves();
            cudaDeviceSynchronize();
        };
        if (!kvg.init(home, top, (int64_t) pin1.size(), rv.max_context, rv.vram_reserve_mib, o.max_context_fit,
                      o.kv_pool_tokens, n_sessions()))
            return 1;
        rv.max_context = kvg.context();
        kvg.make_room = [this](int owner, int64_t need, uint64_t keep) { return give_way(owner + 1, need, keep); };
    }
    // Windows' VRAM budget (platform/vram_budget.hpp): the slots the K/V may take give VRAM back while it is short
    if (const lamina::core::OnDevice on(rv.main_gpu); kvg.on && vram.open(rv.main_gpu))
        std::fprintf(stderr,
                     "lamina serve: Windows' VRAM budget for GPU %d watched: the expert cache gives VRAM back while "
                     "other programs need it\n",
                     rv.main_gpu);
    if (!eng.make_verifier(ver)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    // With extra lanes and MTP drafting, give each drafter its own copy of a window's final rows before capture_all.
    if (use_mtp && !eng.lanes.empty()) {
        mtp.own_rows(eng.mtp_rows.as<float>());
        for (auto& L : eng.lanes) {
            if (L->mtp != nullptr && !L->mtp->bind_lane(L->rows.as<float>(), err)) {
                std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
                return 1;
            }
        }
    }
    mem_mark("the verifier and the drafter's binding");
    eng.hook_verifier(ver);
    prefill.draft = use_mtp ? &mtp : nullptr;
    prefill.taps = use_dflash ? &dflash.prompt_taps() : nullptr;
    if (!o.expert_profile_save.empty()) {
        if (drive.d.usage.empty())
            std::fprintf(stderr, "lamina serve: --expert-profile-save needs the adaptive tiers (--adapt-every and "
                                 "--adapt-swaps above 0): nothing will be saved\n");
        else {
            drive.d.routed.assign(drive.d.usage.size(), 0);
            prompt_heat.assign(drive.d.usage.size(), 0.0);
        }
    }
    profile_saved_at = Clock::now();
    // ---- the prompt cache (lamina/core/prompt_cache.hpp)
    std::vector<lamina::core::PromptCache::Session> cache_sessions;
    cache_sessions.reserve((size_t) n_sessions());
    for (int s = 0; s < n_sessions(); ++s) cache_sessions.push_back({&session(s), kv_states_of(s)});
    pcache.emplace(g, std::move(cache_sessions), main_cs, o.cache);
    // the elastic K/V: a parked conversation's restore (or the live one's park) or a borrowed prefix copies its cells
    if (kvg.on)
        pcache->ensure_session_kv = [&](int s, int64_t cells, int lender) {
            const uint64_t keep = lender >= 0 ? ((uint64_t) 1 << lender) : 0;
            return kvg.grow(s - 1, cells + kKvPoolLaneMarginTokens, keep) == KvGrow::Grow::Grown;
        };
    // --ram-reserve-mib: the expert arena is pinned, so the parked conversations are what the RAM gives way to.
    pcache->open(o.cache);
    in.emplace(true);
    const char* replace_env = std::getenv("LAMINA_ARENA_REPLACE");   // =0: the A/B arm without it
    replace = o.arena_place && srcp == &arena_src && !profile_rank.empty() &&
              !(replace_env != nullptr && std::atoi(replace_env) == 0);
    // A throw-away part of one chunk through the prompt path before READY.
    if (!o.no_warmup) {
        const Clock::time_point w0 = Clock::now();
        const int64_t wn = std::min<int64_t>(2048, rv.prefill_chunk);
        const std::vector<int64_t> wtok((size_t) wn, 198);
        land_moves();
        pbuf.use_helper(true);
        if ((kvg.on && !kvg.ensure(wn + kKvPoolLaneMarginTokens)) || !pbuf.take(wn, err) ||
            !prefill.run(wtok.data(), wn, 0, err) || !pbuf.give_back(*srcp, err)) {
            std::fprintf(stderr, "lamina serve: the warm-up: %s\n",
                         err.empty() ? "no VRAM for its cells" : err.c_str());
            return 1;
        }
        prefill.clear_routed();
        lamina::core::session_zero(ss, g, main_cs);
        cudaStreamSynchronize((cudaStream_t) main_cs);
        std::fprintf(stderr, "lamina serve: warmed up in %.0f ms (a prompt part of %lld tokens)\n",
                     std::chrono::duration<double, std::milli>(Clock::now() - w0).count(), (long long) wn);
    }
    pp_t0 = Clock::now();
    trace = std::getenv("LAMINA_TRACE") != nullptr;
    trace_t0 = Clock::now();
    prefill.on_progress = [&](double done) {
        if (!lead_split) lead_tick(((double) (pp_at - lead_from) + done * (double) lead_seg) / (double) lead_total);
    };
    psplit.on_progress = [&](int64_t p0, int64_t T, double done) {
        if (lead_split) lead_tick(((double) (p0 - lead_from) + done * (double) T) / (double) lead_total);
    };
    prefill.should_stop = [&] {
        pp_line(pp_at + prefill.processed());
        if (pp_at + pp_chunks++ * pp_chunk >= hold_from) clocks.hold();
        return in->stop.load();
    };
    {
        // every verify window's graph and the draft layer's, captured now rather than by the first request that
        // needs each: the VRAM line below counts their instantiates and the kernels they load
        const Clock::time_point c0 = Clock::now();
        if (!ver.capture_all(err) || (drafter != nullptr && !drafter->capture_all(err))) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        if (n_sessions() > 1) {
            std::vector<lamina::core::SessionState*> all;
            std::vector<const int32_t*> pos;
            all.reserve((size_t) n_sessions());
            pos.reserve((size_t) n_sessions());
            for (int s = 0; s < n_sessions(); ++s) {
                all.push_back(&session(s));
                pos.push_back(positions(s));
            }
            if (!ver.init_sessions(all, pos, err)) {
                std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
                return 1;
            }
            for (auto& L : eng.lanes)
                if (L->mtp != nullptr && !L->mtp->capture_all(err)) {
                    std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
                    return 1;
                }
        }
        std::fprintf(stderr, "lamina serve: the windows' graphs captured in %.0f ms\n",
                     std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
    }
    {
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        std::string others;
        for (int t = 0; t < n_tiers; ++t) {
            size_t free_t = 0, total_t = 0;
            {
                const lamina::core::OnDevice on(rv.tier_gpus[(size_t) t]);
                lamina::core::device_mem_info(&free_t, &total_t);
            }
            others += ", " + std::to_string(free_t >> 20) + " MiB on the " + kTierName[t] + " GPU";
        }
        std::fprintf(stderr, "lamina serve: %lld MiB of VRAM free with everything loaded%s%s\n",
                     (long long) (free_b >> 20), others.c_str(),
                     free_b < ((size_t) 128 << 20)
                         ? " - LOW: requests may stall; lower --max-context or raise --vram-reserve-mib"
                         : "");
    }
    constexpr size_t kHistSlots = (size_t) lamina::program::kPenaltyWindow * (size_t) lamina::kernels::kVerifyMaxT;
    if (!hist_buf.alloc(kHistSlots * sizeof(int32_t)) || !hist_rows.alloc(kHistSlots * sizeof(int32_t))) {
        std::fprintf(stderr, "lamina serve: the penalty-history allocation failed\n");
        return 1;
    }
    d_hist = (int32_t*) hist_buf.get();
    ver.set_lane_history(hist_rows.d, d_hist, lamina::program::kPenaltyWindow);
    lanes.assign((size_t) n_sessions(), LaneRun{});
    pos_identity.assign((size_t) n_sessions(), 1);
    prev_prompt.assign((size_t) n_sessions(), {});
    prev_imgs.assign((size_t) n_sessions(), {});
    lane_tok.assign((size_t) W, 0);
    lane_out.assign((size_t) W, 0);
    {
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        int64_t vram_slots = xcache.slots(), vram_bytes = xcache.bytes();
        for (int t = 0; t < n_tiers; ++t) {
            vram_slots += tiers[(size_t) t].gpu.cache().slots();
            vram_bytes += tiers[(size_t) t].gpu.cache().bytes();
        }
        serve_print("INFO context=%lld kv=%s kv_resident=0 expert_slots=%lld expert_cache_mib=%lld spec=%d "
                    "mtp_max=%d lookup=%d vram_free_mib=%lld arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                    "spec_min_p=%.2f second_gpu=%d tail_role_token=%lld engine=" LAMINA_VERSION " fork=lamina\n",
                    (long long) rv.max_context, o.kv.c_str(), (long long) vram_slots, (long long) (vram_bytes >> 20),
                    o.spec, o.spec, o.spec_lookup, (long long) (free_b >> 20), (long long) (xlay.total >> 20),
                    pool.workers(), rv.pcie_frac, o.spec_min_p, rv.second_gpu, (long long) o.cache.tail_role);
    }
    if (kvg.on)
        serve_print("INFO %.*s=%lld\n", (int) proto::kKvPoolTokens.size(), proto::kKvPoolTokens.data(),
                    (long long) kvg.usable_pool_tokens());
    if (n_sessions() > 1) serve_print("INFO batch_slots=%d slot_cache=1\n", n_sessions());
    print_cache();
    if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready() &&
        !std::getenv("LAMINA_PLE_RAM_NOWAIT")) {
        const auto w0 = std::chrono::steady_clock::now();
        ple_table.wait_ram_load();
        std::fprintf(stderr, "lamina serve: waited %.1f s for the PLE table before READY (%s)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     ple_table.ram_ready() ? "in RAM" : "its rows stay on the SSD");
    }
    serve_print("READY %lld stop\n", (long long) rv.max_context);   // "stop": this engine honours STOP
    lookup.emplace(o.spec_lookup, lamina::spec::SuffixDrafter::kMaxMatch,
                   o.spec_lookup > 0 ? (size_t) rv.max_context + 16 : 16);
    return 0;
}

void ServeLoop::save_profile(const char* why) {
    if (prompt_heat.empty()) return;
    const auto t0 = Clock::now();
    std::vector<double> heat(prompt_heat.size());
    for (size_t i = 0; i < heat.size(); ++i) heat[i] = (double) drive.d.routed[i] + prompt_heat[i];
    const auto ranked = lamina::core::blend_learned_profile(g.n_layers, g.n_expert, heat, profile);
    std::string e;
    if (lamina::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        std::fprintf(stderr, "lamina serve: expert profile saved to %s (%s, %.0f ms)\n", o.expert_profile_save.c_str(),
                     why, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    else std::fprintf(stderr, "lamina serve: the expert profile was not saved: %s\n", e.c_str());
    profile_saved_at = Clock::now();
    profile_dirty = false;
}

void ServeLoop::print_cache() {
    if (!pcache->enabled()) return;
    serve_print("%s\n", pcache->cache_line().c_str());
}

void ServeLoop::replan() {
    const auto sync_on = [](int dev) {
        const lamina::core::OnDevice on(dev);
        cudaDeviceSynchronize();
    };
    sync_on(rv.main_gpu);
    for (const int d : rv.tier_gpus) sync_on(d);
    const size_t n = profile_rank.size();
    std::vector<int32_t> order(n), rank(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int32_t) i;
    const std::vector<float>& u = drive.d.usage;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const float ua = u.empty() ? 0.0f : u[(size_t) a], ub = u.empty() ? 0.0f : u[(size_t) b];
        return ua != ub ? ua > ub : profile_rank[(size_t) a] < profile_rank[(size_t) b];
    });
    for (size_t k = 0; k < n; ++k) rank[(size_t) order[k]] = (int32_t) k;
    replace_planned = replace_left = arena_src.replan(rank, eng.arena_on_gpu());
    replace_t0 = Clock::now();
}

void ServeLoop::finish_refill() {
    std::string e;
    auto step = [&](lamina::core::AdaptiveTier& t) { return !t.refill_left() || t.refill_step(e); };
    auto left = [&] {
        return tier.refill_left() ||
               std::any_of(tiers.begin(), tiers.end(), [](const TierSlot& ts) { return ts.adapt.refill_left(); });
    };
    while (e.empty() && left() && !in->ready()) {
        bool ok = step(tier);
        for (TierSlot& ts : tiers) ok = ok && step(ts.adapt);
        if (!ok) std::fprintf(stderr, "lamina serve: the lent slots' refill between requests: %s\n", e.c_str());
    }
}

void ServeLoop::idle_maintenance(bool allow_disk) {
    if (!lanes_active()) {
        finish_refill();
        if (replan_due) {
            replace_left = 0;
            if (!in->ready()) replan();
            replan_due = false;
        }
        while (replace_left > 0 && !in->ready()) {
            replace_left = arena_src.replace_some(16);
            if (replace_left == 0)
                std::fprintf(stderr, "lamina serve: --arena-place: %zu swaps between requests in %.0f ms\n",
                             replace_planned, std::chrono::duration<double, std::milli>(Clock::now() - replace_t0).count());
        }
        if (replace_left > 0)
            std::fprintf(stderr, "lamina serve: --arena-place: %zu of %zu swaps made before the request\n",
                         replace_planned - replace_left, replace_planned);
    }
    if (allow_disk) {
        // Flush deferred spills first, opportunistically promote SSD->RAM once a RAM slot opens, then write ahead.
        while (!in->ready() && pcache->flush_pending_spills()) {}
        while (!in->ready() && pcache->promote_from_disk()) {}
        while (!in->ready() && pcache->write_ahead()) {}
    }
    // Periodic learned-profile save timer runs both when idle and between active lane bursts.
    const bool periodic = !prompt_heat.empty() && o.expert_profile_save_min > 0;
    const auto every =
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(o.expert_profile_save_min * 60.0));
    if (periodic && profile_dirty && Clock::now() >= profile_saved_at + every)
        save_profile(lanes_active() ? "between lane bursts" : "between requests");
}

bool ServeLoop::next_line(std::string& out) {
    idle_maintenance(true);
    const bool periodic = !prompt_heat.empty() && o.expert_profile_save_min > 0;
    const auto every =
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(o.expert_profile_save_min * 60.0));
    while (periodic && profile_dirty && !in->ready()) {
        if (Clock::now() >= profile_saved_at + every) save_profile("between requests");
        else in->wait_until(profile_saved_at + every);
    }
    return in->next(out);
}

void ServeLoop::pp_line(int64_t done) {
    if (pp_total <= 0) return;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
    lamina::program::print_progress(done - pp_from, pp_total, ms);
}

void ServeLoop::land_moves() {
    tier.drop_queued();
    for (TierSlot& ts : tiers) ts.adapt.drop_queued();
    tier.apply_pending(true);
    for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
}

void ServeLoop::tr(const char* what, long long a, long long b) {
    if (!trace) return;
    std::fprintf(stderr, "lamina trace: %s %lld %lld (%.1f ms)\n", what, a, b,
                 std::chrono::duration<double, std::milli>(Clock::now() - trace_t0).count());
    std::fflush(stderr);
}

void ServeLoop::lead_tick(double all) {
    if (!lead_on.load(std::memory_order_relaxed)) return;
    const Clock::time_point now = Clock::now();
    if (lead_t0 == Clock::time_point{}) lead_t0 = now;
    if (all < 0.02 || std::chrono::duration<double>(now - lead_t0).count() * (1.0 - all) / all > o.clocks_lead) return;
    lead_on.store(false);
    clocks.hold();
    tr("clocks asked for, at this 1/1000 of the part", (long long) (1000.0 * all));
}

ServeLoop::TierCounters ServeLoop::tier_counters() {
    TierCounters c{tier.swaps, tier.fills, tier.dropped, drive.d.tier_skipped, {}};
    for (int t = 0; t < n_tiers; ++t) {
        const lamina::core::TierGpu& gp = tiers[(size_t) t].gpu;
        const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
        const Drive::TierPower& pw = drive.power[t];
        c.gpu[t] = {gp.entries_done, gp.experts,         gp.layers,        ad.swaps,  ad.fills,
                    ad.dropped,      gp.prefetch_copied, gp.prefetch_used, pw.rounds, pw.rounds_asleep,
                    pw.sleeps,       pw.us_awake,        pw.us_asleep};
    }
    return c;
}

bool ServeLoop::enc_unlend(std::string& why) {
    if (enc_loan.cache == nullptr) return true;
    const bool ok = enc_loan.give_back(*srcp, g.n_expert, why);
    enc_loan = SlotLoan{};
    return ok;
}

bool ServeLoop::vram_check(std::string& e, bool settle, bool may_take) {
    lamina::platform::VramReading r;
    if (settle) {
        const lamina::core::OnDevice on(rv.main_gpu);
        if (!vram.read_settled(r)) return true;
    } else if (!vram.read(r)) {
        return true;
    }
    const double now_s = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    const lamina::platform::VramStep s = vram_policy.step(r, kvg.lent_bytes(), now_s);
    const double budget_mib = (double) r.budget / kMiB, use_mib = (double) r.usage / kMiB;
    tr("VRAM budget, use (MiB)", (long long) budget_mib, (long long) use_mib);
    if (s.give > 0) {
        uint64_t freed = 0;
        int64_t slots = 0, moved = 0;
        if (!kvg.give_vram(s.give, freed, slots, moved)) {
            e = "giving VRAM back to other programs failed";
            return false;
        }
        if (freed > 0) {
            vram_floor_said = false;
            std::fprintf(stderr,
                         "lamina serve: other programs need GPU %d's VRAM (Windows' budget for the engine %.0f MiB, "
                         "its use %.0f): the expert cache gave %.0f MiB back, %lld slots (%lld hotter experts moved "
                         "to colder ones' slots)\n",
                         rv.main_gpu, budget_mib, use_mib, (double) freed / kMiB, (long long) slots, (long long) moved);
        } else if (!vram_floor_said) {
            vram_floor_said = true;
            std::fprintf(stderr,
                         "lamina serve: other programs need GPU %d's VRAM (Windows' budget for the engine %.0f MiB, "
                         "its use %.0f) and the expert cache is at its floor: Windows moves the rest to system RAM, "
                         "which slows generation\n",
                         rv.main_gpu, budget_mib, use_mib);
        }
    } else if (s.take > 0 && may_take) {
        uint64_t got = 0;
        int64_t slots = 0;
        if (!kvg.take_vram(s.take, got, slots)) {
            e = "taking VRAM back from other programs failed";
            return false;
        }
        if (got > 0) {
            vram_floor_said = false;
            std::fprintf(stderr,
                         "lamina serve: GPU %d's VRAM has room again (Windows' budget for the engine %.0f MiB, its use "
                         "%.0f): the expert cache took %.0f MiB back, %lld slots refilled with the hottest experts\n",
                         rv.main_gpu, budget_mib, use_mib, (double) got / kMiB, (long long) slots);
        }
    }
    return true;
}

bool ServeLoop::loan_line(const std::string& line) {
    if (proto::has_fields(line, proto::kLend)) {
        long long dev = -1;
        unsigned long long bytes = 0;
        std::string why = lamina::program::lend_refusal(line, io.in_process, enc_loan.cache != nullptr, dev, bytes);
        if (!why.empty()) {
        } else if (srcp == nullptr) {
            why = "the experts have no arena to come back from";
        } else {
            SlotLoan l;
            if (dev == rv.main_gpu && d_res != nullptr && !host_res.empty()) {
                l.cache = &xcache;
                l.res = &host_res;
                l.d_res = d_res;
                l.keep = (int64_t) pin1.size();
            }
            for (int t = 0; t < n_tiers && l.cache == nullptr; ++t)
                if (tiers[(size_t) t].gpu.device() == dev && !tiers[(size_t) t].res.empty()) {
                    l.cache = &tiers[(size_t) t].gpu.cache();
                    l.res = &tiers[(size_t) t].res;
                    l.keep = (int64_t) work_pins[(size_t) t].size();
                }
            l.device = (int) dev;
            l.main_device = rv.main_gpu;
            if (l.cache == nullptr) {
                why = "the engine has no expert cache on GPU " + std::to_string(dev);
            } else {
                land_moves();
                if (!l.plan((bytes + 255) & ~255ull)) {
                    why = "GPU " + std::to_string(dev) + "'s expert cache cannot spare " + std::to_string(bytes >> 20) +
                          " MiB";
                } else if (kvg.reaches(l)) {
                    why = "the main GPU's cache lends " +
                          std::to_string(((uint64_t) xcache.bytes() - l.offset(kvg.top)) >> 20) +
                          " MiB above the slots the K/V may take, less than the " + std::to_string(bytes >> 20) +
                          " asked for";
                } else {
                    l.lend();
                    enc_loan = l;
                }
            }
        }
        if (why.empty())
            lamina::program::print_lent(enc_loan.base(), (unsigned long long) enc_loan.bytes(),
                                        (long long) enc_loan.slots(), (long long) enc_loan.lent.size());
        else lamina::program::print_no_loan(why);
        return true;
    }
    if (line == proto::kUnlend) {
        std::string why;
        if (enc_unlend(why)) serve_print("UNLENT\n");
        else serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
        return true;
    }
    return false;
}

void ServeLoop::report(const std::string& e) {
    std::fprintf(stderr, "lamina serve: %s\n", e.c_str());
    hand_on_cuda_fault();
    serve_print("ERR %s\n", e.c_str());
}

int ServeLoop::request(const std::string& line) {
    Request rq(*this);
    if (enc_loan.cache != nullptr) {
        std::string why;
        std::fprintf(stderr, "lamina serve: a request came while the image encoder's loan was out: taken back\n");
        if (!enc_unlend(why)) {
            serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
            return 1;
        }
    }
    in->start_request();
    err.clear();
    const bool bgeni = proto::has_fields(line, proto::kBGenI);
    const bool bgen = bgeni || proto::has_fields(line, proto::kBGen);
    const bool geni = bgeni || proto::has_fields(line, proto::kGenI);
    if (!bgen && !geni && !proto::has_fields(line, proto::kGen)) {
        serve_print("ERR %.*s\n", (int) proto::kExpectedGen.size(), proto::kExpectedGen.data());
        return 0;
    }
    const char* parse_ptr = nullptr;
    if (bgen) {
        if (n_sessions() <= 1) {
            serve_print("ERR BGEN: this engine was started without --batch\n");
            return 0;
        }
        const std::string_view fields = proto::fields_of(line, bgeni ? proto::kBGenI : proto::kBGen);
        size_t rest_off = 0;
        if (!parse_slot_prefix(fields, n_sessions(), rq.slot, rest_off)) {
            serve_print("ERR BGEN: invalid slot\n");
            return 0;
        }
        if (lanes[(size_t) rq.slot].active) {
            serve_print("ERR BGEN: slot %d is busy\n", rq.slot);
            return 0;
        }
        rq.admit = true;
        parse_ptr = fields.data() + rest_off;
    } else {
        parse_ptr = proto::fields_of(line, geni ? proto::kGenI : proto::kGen).data();
    }
    lamina::program::GenRequest gq;
    rq.spec_min_p = o.spec_min_p;
    std::string bad = lamina::program::parse_gen(parse_ptr, geni, gq, [&](const std::string& key, const char* v) {
        if (key == "spec_min_p") rq.spec_min_p = std::clamp((double) std::strtof(v, nullptr), 0.0, 1.0);
    });
    if (bad.empty()) bad = lamina::program::gen_fits(gq, n_vocab, rv.max_context - 8);
    // Refuse logit_bias explicitly before lane admission/promotion (Verifier::sample_lanes does not apply per-lane bias).
    if (bad.empty() && n_sessions() > 1 && !gq.smp.bias.empty())
        bad = "logit_bias: not supported with batch slots (--batch)";
    if (!bad.empty()) {
        serve_print("ERR %s\n", bad.c_str());
        return 0;
    }
    rq.max_new = gq.max_new;
    rq.score = std::move(gq.score);
    const lamina::program::Sampling& req_smp = gq.smp;
    const std::vector<uint64_t>& req_img_keys = gq.img_keys;
    const std::string& emb_path = gq.emb;
    rq.ids.assign(gq.ids.begin(), gq.ids.end());
    rq.n = (int64_t) rq.ids.size();
    req_imgs.clear();
    if (geni && !o.vision) {
        serve_print("ERR this engine was started without --vision\n");
        return 0;
    }
    if (geni || std::find(pos_identity.begin(), pos_identity.end(), 0) != pos_identity.end() || !stage_identity) {
        std::string ve;
        row_ptr.assign((size_t) rq.n, nullptr);
        const int64_t cells = (int64_t) mrope_host.size() / 3;
        auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
            mrope_host[(size_t) c * 3] = (int32_t) t;
            mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
            mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
        };
        if (!geni) {
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
        } else {
            lamina::program::ImageCells ic;
            ve = lamina::program::picture_cells(emb_path, rq.ids,
                                                {(int32_t) rv.chat.image_pad, (int32_t) rv.chat.video_pad}, g.n_embd,
                                                req_img_keys, ic);
            if (ve.empty()) {
                img_rows = std::move(ic.rows);
                for (const auto& pic : ic.pictures) req_imgs.push_back({pic.cell, pic.key});
                for (int64_t c = 0; c < rq.n; ++c) {
                    put(c, ic.mrope[(size_t) c * 3], ic.mrope[(size_t) c * 3 + 1], ic.mrope[(size_t) c * 3 + 2]);
                    if (ic.cell_row[(size_t) c] >= 0)
                        row_ptr[(size_t) c] = img_rows.data() + (size_t) ic.cell_row[(size_t) c] * (size_t) g.n_embd;
                }
                for (int64_t c = rq.n; c < cells; ++c)
                    put(c, ic.next + (c - rq.n), ic.next + (c - rq.n), ic.next + (c - rq.n));
            }
        }
        tr("positions built", (long long) img_rows.size());
        if (!ve.empty()) {
            serve_print("ERR %s\n", ve.c_str());
            return 0;
        }
    }
    prefill.embd_rows = geni ? row_ptr.data() : nullptr;
    // Check Windows' VRAM budget (the card is idle only when no lane is active).
    if (!vram_check(err, !lanes_active())) {
        serve_print("ERR %s\n", err.c_str());
        return 1;
    }
    lamina::kernels::SamplerParams req_sp = lamina::program::sampler_params(req_smp);
    rq.sp = req_sp;
    if (const lamina::core::OnDevice on(rv.main_gpu);
        !bias_row.set(req_smp.bias, n_vocab, req_sp.logit_bias, err)) {
        serve_print("ERR %s\n", err.c_str());
        return 0;
    }
    ver.set_sampling(req_sp);
    rq.hist_n = req_sp.penalty_last_n;
    ver.set_history(hist_rows.d, d_hist, rq.hist_n);
    req_tiers = tier_counters();
    rq.r0 = Clock::now();
    // Strict 1:1 BGEN <slot> -> session <slot>: mark every other session busy so it can only lend its prefix.
    const uint64_t busy_mask = rq.admit ? (busy() | ~((uint64_t) 1 << rq.slot)) : busy();
    lamina::core::Start plan;
    for (int tries = 0; tries < 2; ++tries) {
        plan = pcache->plan(rq.ids, req_imgs, 0, busy_mask);
        if (plan.session < 0) {
            serve_print("ERR every session is busy\n");
            return 0;
        }
        const bool idle_lender = tries == 0 && plan.kind == lamina::core::Start::kBorrowSession &&
                                 plan.from >= 0 && !lanes[(size_t) plan.from].active;
        const uint64_t keep = ((uint64_t) 1 << plan.session) | (idle_lender ? ((uint64_t) 1 << plan.from) : 0);
        const int64_t live = plan.kind == lamina::core::Start::kContinue ? pcache->cells_of(plan.session) : 0;
        std::string why;
        const KvGrow::Grow room = kvg.fit(plan.session - 1, rq.n, live, why, keep);
        if (room == KvGrow::Grow::Fault) {
            serve_print("ERR %s\n", why.c_str());
            return 1;
        }
        if (room == KvGrow::Grow::NoVram) {
            serve_print("ERR %s: the GPU has no VRAM left for the K/V of a prompt of %lld tokens (another program "
                        "holds it)\n",
                        std::string(proto::kKvNoVram).c_str(), (long long) rq.n);
            return 0;
        }
        if (room == KvGrow::Grow::Short && tries == 0 && idle_lender) continue;
        if (room == KvGrow::Grow::Short) {
            pool_full(rq.n);
            return 0;
        }
        if (tries == 1) plan = pcache->plan(rq.ids, req_imgs, 0, busy() | ~((uint64_t) 1 << plan.session));
        break;
    }
    rq.track = pcache->enabled();
    rq.reuse = pcache->begin(rq.ids, req_imgs, 0, busy_mask, &rq.sess, &plan);
    if (rq.sess < 0) {
        serve_print("ERR every session is busy\n");
        return 0;
    }
    if (rq.admit && rq.sess != rq.slot) {
        report("slot ownership mismatch");
        return 1;
    }
    if (n_sessions() > 1) {
        std::string se;
        if (!ver.select(rq.sess, se)) {
            report(se);
            return 1;
        }
    }
    if (geni || !pos_identity[(size_t) rq.sess] || !stage_identity) {
        cudaDeviceSynchronize();
        tr("device idle");
        if (!upload_positions(rq.sess)) {
            report("the image position upload failed");
            return 1;
        }
        pos_identity[(size_t) rq.sess] = geni ? 0 : 1;
        stage_identity = !geni;
    }
    if (use_mtp) {
        lamina::core::MtpDrafter& dm = mtp_of(rq.sess);
        rq.dr.set_drafter(dm);
        dm.set_sampling(req_sp);
        dm.set_prompt(rq.ids.data(), rq.reuse, rq.n);
    } else if (drafter != nullptr) {
        drafter->set_sampling(req_sp);
        drafter->set_prompt(rq.ids.data(), rq.reuse, rq.n);
    }
    tr("request", rq.n, rq.reuse);
    if (!ddump.dir.empty()) {
        if (!ddump.open(err)) {
            report(err);
            return 1;
        }
        const int64_t HCN = g.hc * g.n_embd;
        prefill.on_final = [this, &rq, HCN](const float* R, int64_t T, int64_t p0, void* s) {
            cudaStreamSynchronize((cudaStream_t) s);
            ddump.put_rows(R, T, HCN);
            for (int64_t t = 0; t < T; ++t)
                ddump.put_meta((int32_t) (p0 + t), (int32_t) rq.ids[(size_t) (p0 + t)], -1, nullptr, 0);
        };
    }
    rq.plan = plan_prompt(
        rq.ids, req_imgs, prev_prompt[(size_t) rq.sess], prev_imgs[(size_t) rq.sess], rq.reuse,
        {rq.track, o.cache.tail_role, rv.feed_max, rv.prefill_chunk, lamina::prefill::Prefill::kMarkGrid}, rv.chat);
    prev_prompt[(size_t) rq.sess].assign(rq.ids.begin(), rq.ids.end());
    prev_imgs[(size_t) rq.sess] = req_imgs;
    rq.batched_end = rq.plan.batched_end;
    if (const int rc = prompt_part(rq); rc != 0) return rc;
    if (const int rc = feed_prompt(rq); rc != 0) return rc;
    if (const int rc = decode(rq); rc != 0) return rc;
    answer(rq);
    if (std::strcmp(rq.finish, proto::kFinishPool) == 0) {
        pcache->drop(rq.sess);
        kvg.quiesce();
        kvg.shrink(rq.sess - 1, 0);
        if (!kvg.return_spare()) {
            report("returning K/V chunks to the expert cache failed");
            return 1;
        }
    }
    if (rq.admit) {
        if (rq.go) to_lane(rq);
        serve_print("BADM %d %d\n", rq.slot, rq.go ? 1 : 0);
    } else {
        pcache->touch(rq.sess);
    }
    return 0;
}

int ServeLoop::prompt_part(Request& rq) {
    if (rq.batched_end > rq.reuse) {
        tr("prompt tiers", rq.batched_end - rq.reuse);
        land_moves();
        tr("prompt tiers landed");
        const int64_t part = rq.batched_end - rq.reuse;
        if (!pp.take_for(part, rq.batched_end, err)) {
            report(err);
            return 1;
        }
        prompt_loan = true;
        const bool halves = pp.halves, split_on = pp.split_on();
        const int64_t chunk = pp.chunk;
        if (pp.split_try && !split_on) tr("prompt split: the stages' caches cannot lend its bytes");
        const int64_t step = halves && split_on ? part : std::max<int64_t>(1, o.cache.every / rv.prefill_chunk) * chunk;
        pp_chunk = chunk;
        tr("prompt slots lent", chunk);
        const bool tier_in_prompt = pbuf.helping || (split_on && pbuf.mid);
        hold_from = tier_in_prompt || halves ? rq.reuse : rq.batched_end - chunk;
        lead_on.store(false);
        if (tier_in_prompt) {
            clocks.sleep(rv.tier_gpus[1], false);
        } else if (o.clocks_lead >= 0) {
            hold_from = INT64_MAX;
            lead_split = split_on;
            lead_from = rq.reuse;
            lead_total = part;
            lead_t0 = Clock::time_point{};
            lead_on.store(true);
        }
        struct LoanGuard {
            bool& flag;
            explicit LoanGuard(bool& f) : flag(f) {}
            ~LoanGuard() { flag = false; }
        } loan_guard(prompt_loan);
        struct SplitEnd {
            lamina::prefill::PromptSplit* s = nullptr;
            ~SplitEnd() {
                std::string e;
                if (s != nullptr) s->finish(e);
            }
        } split_end;
        const lamina::prefill::Prefill::Session at{&session(rq.sess), positions(rq.sess),
                                                   use_mtp ? &mtp_of(rq.sess) : nullptr};
        if (split_on) {
            if (!psplit.begin(pbuf.split_regions, chunk, rq.reuse, rq.batched_end, rq.track, at, err)) {
                report(err);
                return 1;
            }
            split_end.s = &psplit;
            pcache->split_from = psplit.at();
            pcache->split_save = [this](int64_t pos, void* host) { psplit.checkpoint(pos, host); };
        }
        prefill.clear_routed();
        prefill.profile = o.prefill_profile;
        if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
        const lamina::prefill::PrefillStats prof0 = prefill.stats();
        std::vector<lamina::prefill::PrefillStats> prof0_st;
        for (int st = 0; o.prefill_profile && split_on && st < psplit.stages(); ++st)
            prof0_st.push_back(psplit.stats(st));
        if (pbuf.lend && kvg.reaches(pbuf.loan) && kvg.lo < kvg.top) {
            report("the prompt path's loan reached the slots the elastic K/V took (a bug: --no-kv-grow)");
            return 1;
        }
        tr("prompt start", rq.reuse, rq.batched_end);
        pp_from = rq.reuse;
        pp_total = rq.n - 1 - rq.reuse;
        pp_t0 = rq.r0;
        const uint64_t hold = (uint64_t) 1 << rq.sess;
        for (int64_t a0 = rq.reuse; a0 < rq.batched_end;) {
            poll_bstop();
            if (a0 > rq.reuse && !split_on && !vram_check(err, false, false)) {
                report(err);
                return 1;
            }
            // Run active lanes between non-split prompt chunks, never while PromptSplit owns worker stages.
            if (a0 > rq.reuse && !split_on && lanes_active()) {
                if (const int rc = lanes_beside_read(hold); rc != 0) {
                    report(err);
                    return 1;
                }
                if (n_sessions() > 1 && !ver.select(rq.sess, err)) {
                    report(err);
                    return 1;
                }
            }
            int64_t b0 = rq.track ? std::min(rq.batched_end, a0 + step) : rq.batched_end;
            void* const ck = rq.track ? pcache->prepare() : nullptr;
            std::vector<std::pair<int64_t, void*>> marks;
            bool cut = false;
            for (auto c = rq.plan.wanted.begin(); c != rq.plan.wanted.end();) {
                if (*c <= a0 || *c >= b0) {
                    ++c;
                    continue;
                }
                void* const h = pcache->prepare_more();
                if (h == nullptr && *c == rq.plan.optional) {
                    c = rq.plan.wanted.erase(c);
                    continue;
                }
                if (h == nullptr) {
                    b0 = *c;
                    cut = true;
                    break;
                }
                marks.emplace_back(*c, h);
                ++c;
            }
            if ((split_on && !psplit.set_marks(marks)) || !prefill.set_marks(marks)) {
                rq.plan.wanted.erase(std::remove(rq.plan.wanted.begin(), rq.plan.wanted.end(), rq.plan.optional),
                                     rq.plan.wanted.end());
                for (const auto& mk : marks)
                    if (mk.first != rq.plan.optional) {
                        b0 = mk.first;
                        cut = true;
                        break;
                    }
                marks.clear();
                prefill.set_marks({});
                if (split_on) psplit.set_marks({});
            }
            if (cut && b0 >= rq.plan.media_end && rq.batched_end - b0 <= rv.feed_max) rq.batched_end = b0;
            prefill.set_checkpoint(b0, ck);
            tr("prompt run begins", a0, b0);
            pp_at = a0;
            pp_chunks = 0;
            lead_seg = b0 - a0;
            const Clock::time_point run_t0 = Clock::now();
            if (!prefill.run(rq.ids.data() + a0, b0 - a0, a0, at, err)) {
                prefill.checkpoint_wait();
                if (!prefill.stopped()) {
                    report(err);
                    return 1;
                }
                if (rq.track && prefill.processed() > 0) pcache->set(a0, rq.ids.data() + a0, prefill.processed());
                break;
            }
            read_share.last_read_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - run_t0).count();
            tr("prompt run", a0, b0);
            const bool filled = prefill.checkpoint_wait();
            if (rq.track) {
                int64_t pos_at = a0;
                for (const auto& [pos, host] : marks) {
                    pcache->set(pos_at, rq.ids.data() + pos_at, pos - pos_at);
                    if (filled) pcache->checkpoint(pos, host);
                    tr("prompt checkpoint inside the run", pos);
                    pos_at = pos;
                }
                pcache->set(pos_at, rq.ids.data() + pos_at, b0 - pos_at);
                pcache->checkpoint(b0, filled ? ck : nullptr);
                tr("prompt checkpoint", b0);
            }
            if (split_on) psplit.ran(b0);
            a0 = b0;
        }
        if (split_on) {
            pcache->split_from = 0;
            pcache->split_save = nullptr;
            if (!psplit.finish(err)) {
                report(err);
                return 1;
            }
            tr("prompt split done");
        }
        if (!pp.give_back(err)) {
            report("refilling a lent slot failed: " + err);
            return 1;
        }
        add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
        add_prompt_usage(prompt_heat, prefill.routed(), g.n_expert);
        tr("prompt done (slots refilled)");
        if (use_dflash && !prefill.stopped() && !dflash.inject_prompt(rq.batched_end, err)) {
            report(err);
            return 1;
        }
        if (o.prefill_profile) {
            std::fprintf(stderr,
                         "lamina serve: a batched part of %lld tokens at %lld, %.1f ms; its PLE rows "
                         "waited for %.1f ms\n",
                         (long long) (rq.batched_end - rq.reuse), (long long) rq.reuse,
                         prefill.stats().ms_total - prof0.ms_total, prefill.stats().ms_ple - prof0.ms_ple);
            print_sections("", prefill.stats(), &prof0);
            for (size_t st = 0; st < prof0_st.size(); ++st)
                print_sections(st == 0 ? " (the second stage)" : " (the third stage)", psplit.stats((int) st),
                               &prof0_st[st]);
            std::fflush(stderr);
        }
        if (trace) {
            const lamina::prefill::PrefillStats& ps = prefill.stats();
            std::fprintf(stderr,
                         "lamina trace: prompt experts so far: %lld chunks in %.0f ms; main GPU streamed %lld, "
                         "resident %lld, %.1f ms queuing",
                         (long long) ps.chunks, ps.ms_total, (long long) ps.experts_streamed,
                         (long long) ps.experts_resident, ps.ms_experts_host);
            if (pbuf.offload != nullptr)
                std::fprintf(stderr,
                             "; second GPU streamed %lld (%lld ahead), resident %lld, %.1f ms queuing, %.1f "
                             "ms GPU",
                             (long long) offload.experts_streamed, (long long) offload.experts_prefetched,
                             (long long) offload.experts_resident, offload.ms_host, offload.ms_gpu);
            if (pbuf.help)
                std::fprintf(stderr, "; %s GPU resident %lld, %.1f ms queuing, %.1f ms GPU", kTierName[1],
                             (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
            for (int st = 0; pbuf.split != nullptr && st < psplit.stages(); ++st) {
                const lamina::prefill::PrefillStats& p2 = psplit.stats(st);
                std::fprintf(stderr,
                             "; stage %d %lld chunks in %.0f ms, streamed %lld (%lld ahead), resident %lld, "
                             "%.1f ms queuing",
                             st + 2, (long long) p2.chunks, p2.ms_total, (long long) p2.experts_streamed,
                             (long long) p2.experts_prefetched, (long long) p2.experts_resident, p2.ms_experts_host);
                if (pbuf.mid && st == 0)
                    std::fprintf(stderr,
                                 ", its share on the second GPU streamed %lld (%lld ahead), resident %lld, "
                                 "%.1f ms queuing, %.1f ms GPU",
                                 (long long) pbuf.offload_mid.experts_streamed,
                                 (long long) pbuf.offload_mid.experts_prefetched,
                                 (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                                 pbuf.offload_mid.ms_gpu);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
    }
    return 0;
}

int ServeLoop::feed_prompt(Request& rq) {
    DecodeRound& dr = rq.dr;
    lamina::core::Drafter* dm = use_mtp ? (lamina::core::Drafter*) &mtp_of(rq.sess) : drafter;
    auto feed = [&](int64_t from, int64_t to) -> bool {
        for (int64_t j = from; j < to;) {
            poll_bstop();
            const int T = (int) std::min<int64_t>(W, to - j);
            for (int i = 0; i < T; ++i) dr.window[(size_t) i] = (int32_t) rq.ids[(size_t) (j + i)];
            if (dr.run_window(T, j, true, err) != DecodeRound::Fail::None) {
                if (drive.d.failed && drive.d.fail) err = drive.d.fail;
                return false;
            }
            if (const int r = ver.nonfinite(T); r >= 0) {
                rq.poison_at = j + r;
                return true;
            }
            if (!ver.commit(T, err, false)) return false;
            for (int i = 0; i < T; ++i) dr.outv[(size_t) i] = (int32_t) rq.ids[(size_t) (j + i + 1)];
            if ((dm != nullptr && !dm->catch_up(dr.outv.data(), j, T, err)) || !ver.wait_commit(err)) return false;
            if (rq.track) pcache->set(j, rq.ids.data() + j, T);
            j += T;
        }
        return true;
    };
    rq.merge_from = rq.n - 1;
    clocks.hold();
    if (!in->stop.load()) {
        struct NoHeadSampling {
            lamina::core::Verifier& v;
            explicit NoHeadSampling(lamina::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
            ~NoHeadSampling() { v.set_head_sampling(true); }
        } no_head_sampling(ver);
        if (pp_total == 0) {
            pp_from = rq.reuse;
            pp_total = rq.n - 1 - rq.reuse;
            pp_t0 = rq.r0;
        }
        auto feed_to = [&](int64_t from, int64_t to) -> bool {
            for (int64_t c : rq.plan.wanted)
                if (rq.track && c > from && c < to) {
                    if (!feed(from, c)) return false;
                    if (rq.poison_at >= 0) return true;
                    pcache->checkpoint(c);
                    from = c;
                }
            return feed(from, to);
        };
        const MergePoint mp = merge_point(rq.n, rq.plan.q, rq.batched_end, rq.plan.wanted, rq.track, W,
                                          rq.max_new > 0 && rq.score.empty() && !ddump.on());
        const int64_t split = mp.split;
        rq.merge_from = mp.merge_from;
        if (!feed_to(rq.batched_end, split)) {
            report(err);
            return 1;
        }
        if (split > rq.batched_end) pp_line(split);
        if (rq.track && split == rq.plan.q && rq.poison_at < 0) pcache->checkpoint(rq.plan.q);
        if (rq.poison_at < 0 && !feed_to(split, rq.merge_from)) {
            report(err);
            return 1;
        }
        if (rq.merge_from > split) pp_line(rq.merge_from);
        if (rq.track && rq.poison_at < 0) pcache->checkpoint(rq.merge_from);
    }
    pp_total = 0;
    rq.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - rq.r0).count();
    return 0;
}

int ServeLoop::decode(Request& rq) {
    DecodeRound& dr = rq.dr;
    rq.finish = rq.poison_at >= 0 ? proto::kFinishNonfinite : proto::kFinishLength;
    rq.d0 = Clock::now();
    rq.hits0 = drive.d.vram_entries();
    rq.look0 = drive.d.routed_entries();
    rq.pcie0 = drive.d.pcie_entries;
    std::vector<int32_t> consumed;
    if (rq.hist_n > 0)
        for (int64_t i = 0; i < rq.merge_from; ++i) consumed.push_back((int32_t) rq.ids[(size_t) i]);
    if (o.spec_lookup > 0) {
        ids32.resize((size_t) rq.n);
        for (int64_t i = 0; i < rq.n; ++i) ids32[(size_t) i] = (int32_t) rq.ids[(size_t) i];
        lookup->assign(ids32.data(), ids32.size());
    }
    dr.begin(rq.merge_from, (int32_t) rq.ids[(size_t) rq.merge_from], rq.max_new,
             {.first_T = (int) (rq.n - rq.merge_from),
              .first = rq.ids.data() + rq.merge_from,
              .cut = true,
              .nonfinite = true,
              .dprob = rq.dprob.data(),
              .min_p = (float) rq.spec_min_p});
    ver.set_logits_wanted(!rq.score.empty() || ddump.on());
    std::vector<float> dd_logits(ddump.on() ? (size_t) W * (size_t) n_vocab : 0);
    const uint64_t hold = (uint64_t) 1 << rq.sess;
    dr.before_run = [&](int T, std::string& e) {
        if (!vram_check(e)) return false;
        if (kvg.on) {
            const KvGrow::Grow room = kvg.grow(rq.sess - 1, dr.p + T + 64, hold);
            if (room != KvGrow::Grow::Grown) {
                rq.pool_dry = room != KvGrow::Grow::Fault && n_lanes() > 0;
                e = rq.pool_dry                   ? "the K/V pool is full"
                    : room != KvGrow::Grow::Fault ? "the K/V cannot grow: no VRAM is left"
                                                  : "the K/V cannot grow: moving the experts for it failed";
                return false;
            }
        }
        if (rq.hist_n > 0)
            lamina::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), dr.window.data(), T, rq.hist_n,
                                          hist_rows.h);
        tr("window", dr.p, T);
        return true;
    };
    dr.after_run = [&](int, std::string& e) {
        if (dr.first_window && !rq.score.empty()) {
            std::vector<float> row((size_t) n_vocab);
            const bool read = ver.copy_logits(1, row.data(), e);
            if (!read) std::fprintf(stderr, "lamina serve: score=: %s\n", e.c_str());
            lamina::program::print_logprobs(rq.score, read ? row.data() : nullptr, n_vocab);
            ver.set_logits_wanted(false);
        }
        return true;
    };
    dr.on_commit = [&](int T, int a) {
        if (rq.track) pcache->set(dr.p, dr.window.data(), a + 1);
        if (rq.hist_n > 0) consumed.insert(consumed.end(), dr.window.begin(), dr.window.begin() + a + 1);
        if (!dr.first_window) {
            rq.draft_offered += T - 1;
            rq.draft_accepted += a;
        }
    };
    dr.on_token = [](int, int32_t t) { serve_print("T %d\n", (int) t); };
    dr.after_drafts = [&](int T, int a, bool eos, std::string& e) {
        if (!ddump.on()) return true;
        if (!ver.copy_logits(a + 1, dd_logits.data(), e)) return false;
        ddump.put_rows(ver.final_R_all(), a + 1, g.hc * g.n_embd);
        for (int i = 0; i <= a; ++i)
            ddump.put_meta((int32_t) (dr.p + i), dr.window[(size_t) i], dr.outv[(size_t) i],
                           dd_logits.data() + (size_t) i * (size_t) n_vocab, n_vocab);
        const bool none = eos || dr.produced >= rq.max_new;
        const float* ch = mtp_of(rq.sess).chances();
        const int32_t d3[3] = {none ? -1 : dr.drafts[0], none || W < 3 ? -1 : dr.drafts[1],
                               none || W < 4 ? -1 : dr.drafts[2]};
        const float p3[3] = {none ? 0.0f : rq.dprob[0], none || W < 3 ? 0.0f : rq.dprob[1],
                             none || W < 4 ? 0.0f : rq.dprob[2]};
        const float c3[3] = {none ? 0.0f : ch[0], none || W < 3 ? 0.0f : ch[1], none || W < 4 ? 0.0f : ch[2]};
        ddump.put_round((int32_t) dr.p, T, a, d3, p3, c3, none ? 0 : dr.kept);
        return true;
    };
    while (rq.poison_at < 0 && dr.produced < rq.max_new) {
        poll_bstop();
        if (in->stop.load()) {
            rq.finish = proto::kFinishCancel;
            break;
        }
        const DecodeRound::Step s = dr.step(err);
        if (s == DecodeRound::Step::Go) {
            if (rq.admit) {
                rq.go = dr.produced < rq.max_new && !in->stop.load();
                break;
            }
            if (lanes_active()) {
                if (const int rc = lane_window(hold); rc != 0) return rc;
                if (n_sessions() > 1 && !ver.select(rq.sess, err)) {
                    report(err);
                    return 1;
                }
            }
            continue;
        }
        if (s == DecodeRound::Step::Failed) {
            if (rq.pool_dry) {
                rq.finish = proto::kFinishPool;
                break;
            }
            using Fail = DecodeRound::Fail;
            if (dr.fail == Fail::Adapt) report("an adaptive refill failed: " + drive.adapt_err);
            else if ((dr.fail == Fail::Run || dr.fail == Fail::Pool) && drive.d.failed && drive.d.fail)
                report(drive.d.fail);
            else report(err);
            return 1;
        }
        if (s == DecodeRound::Step::Nonfinite) {
            rq.poison_at = dr.nonfinite_at;
            rq.finish = proto::kFinishNonfinite;
        } else if (s == DecodeRound::Step::Eos) {
            rq.finish = proto::kFinishStop;
        }
        break;
    }
    if (std::strcmp(rq.finish, proto::kFinishLength) == 0 && in->stop.load()) rq.finish = proto::kFinishCancel;
    ver.set_logits_wanted(false);
    if (ddump.on()) {
        prefill.on_final = nullptr;
        ddump.close();
        if (ddump.overflow > 0)
            std::fprintf(stderr, "lamina serve: --dump-draft-data: %lld values past FP16's range so far\n",
                         (long long) ddump.overflow);
    }
    if (rq.poison_at >= 0) {
        std::fprintf(stderr,
                     "lamina serve: non-finite logits at position %lld: the request ends, and the next "
                     "one reads its prompt from the start\n",
                     (long long) rq.poison_at);
        pcache->poison(rq.sess);
    }
    return 0;
}

void ServeLoop::answer(Request& rq) {
    const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - rq.d0).count();
    const int64_t hits1 = drive.d.vram_entries(), look1 = drive.d.routed_entries(), pcie1 = drive.d.pcie_entries;
    const TierCounters t1 = tier_counters(), &t0 = req_tiers;
    std::string per_tier;
    for (int t = 0; t < std::max(n_tiers, 1); ++t) {
        const TierCounters::Gpu &a = t0.gpu[t], &b = t1.gpu[t];
        const std::string nm = kTierName[t];
        auto field = [&](const char* key, int64_t v) { per_tier += " " + nm + "_" + key + "=" + std::to_string(v); };
        field("entries", b.entries - a.entries);
        field("experts", b.experts - a.experts);
        field("layers", b.layers - a.layers);
        if (t == 0) per_tier += " second_cpu_layers=" + std::to_string(t1.cpu_layers - t0.cpu_layers);
        field("swaps", b.swaps - a.swaps);
        field("fills", b.fills - a.fills);
        field("dropped", b.dropped - a.dropped);
        field("empty_slots", tiers[(size_t) t].adapt.free_slots());
        field("prefetched", b.prefetched - a.prefetched);
        field("prefetch_used", b.prefetch_used - a.prefetch_used);
        if (drive.power[t].sleep_us > 0) {
            field("rounds", b.rounds - a.rounds);
            field("asleep_rounds", b.rounds_asleep - a.rounds_asleep);
            field("sleeps", b.sleeps - a.sleeps);
            const int64_t asleep = b.rounds_asleep - a.rounds_asleep, awake = b.rounds - a.rounds - asleep;
            if (awake > 0) field("awake_us", std::llround((b.us_awake - a.us_awake) / (double) awake));
            if (asleep > 0) field("asleep_us", std::llround((b.us_asleep - a.us_asleep) / (double) asleep));
        }
    }
    serve_print("TIERS main_swaps=%lld main_fills=%lld main_dropped=%lld%s deterministic_adapt=%d\n",
                (long long) (t1.main_swaps - t0.main_swaps), (long long) (t1.main_fills - t0.main_fills),
                (long long) (t1.main_dropped - t0.main_dropped), per_tier.c_str(), o.deterministic_adapt ? 1 : 0);
    pcache->shed();
    print_cache();
    lamina::program::print_done({(long long) rq.dr.produced, (size_t) rq.n, rq.prompt_ms, decode_ms, rq.finish,
                                 (long long) rq.draft_accepted, (long long) rq.draft_offered, (size_t) rq.reuse,
                                 (long long) (hits1 - rq.hits0), (long long) (look1 - rq.look0),
                                 (long long) (rq.n - rq.reuse), (long long) (pcie1 - rq.pcie0)});
    if (!lanes_active() && !rq.go) clocks.release_after(o.clocks_hold);
    lamina::program::print_request_line((size_t) rq.n, (size_t) rq.reuse, rq.prompt_ms, (long long) rq.dr.produced,
                                        decode_ms, rq.finish, "");
    if (pcache->enabled()) pcache->log_summary();
    pcache->spare();
    check_stack_limit(rv.main_gpu);
    for (const int d : rv.tier_gpus) check_stack_limit(d);
    replan_due = replace;
    profile_dirty = true;
}

// ================================ LANES (strict 1:1 slot == session) ================================

uint64_t ServeLoop::busy() const {
    uint64_t m = 0;
    for (size_t s = 0; s < lanes.size(); ++s)
        if (lanes[s].active) m |= (uint64_t) 1 << s;
    return m;
}

bool ServeLoop::lanes_active() const {
    for (const LaneRun& ln : lanes)
        if (ln.active) return true;
    return false;
}

int ServeLoop::lanes_beside_read(uint64_t keep) {
    const double budget = read_share.lanes_ms(o.batch_read_share);
    const Clock::time_point t0 = Clock::now();
    while (lanes_active() && std::chrono::duration<double, std::milli>(Clock::now() - t0).count() < budget)
        if (const int rc = lane_window(keep); rc != 0) return rc;
    return 0;
}

bool ServeLoop::lane_stop_now(int slot) {
    if (slot < 0 || slot >= (int) lanes.size() || !lanes[(size_t) slot].active) return true;
    return lane_end(slot, proto::kFinishCancel);
}

void ServeLoop::poll_bstop() {
    if (n_sessions() <= 1) return;
    // Strict FIFO order: pop only leading BSTOP lines so a BSTOP queued behind a BGEN stays behind it.
    std::vector<int> stops;
    in->locked([&](auto& q) {
        while (!q.lines.empty() && proto::is_line(q.lines.front().text, proto::kBStop)) {
            int slot = -1;
            if (parse_bstop_slot(q.lines.front().text, n_sessions(), slot)) stops.push_back(slot);
            else
                std::fprintf(stderr, "lamina batch: ignoring malformed BSTOP line: %s\n", q.lines.front().text.c_str());
            q.lines.pop_front();
        }
    });
    for (const int slot : stops) (void) lane_stop_now(slot);
}

bool ServeLoop::lane_end(int lane, const char* finish) {
    LaneRun& ln = lanes[(size_t) lane];
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ln.t0).count();
    std::fprintf(stderr,
                 "lamina batch: slot %d: %lld tokens in %.0f ms (%.1f tok/s), %s; drafts accepted %lld of %lld\n",
                 ln.slot, ln.produced, ms, ms > 0 ? 1000.0 * (double) ln.produced / ms : 0.0, finish, ln.accepted,
                 ln.offered);
    serve_print("BDONE %d %lld %s %.1f\n", ln.slot, ln.produced, finish, ms);
    if (std::strcmp(finish, proto::kFinishNonfinite) == 0) pcache->poison(lane);
    bool ok = true;
    if (std::strcmp(finish, proto::kFinishPool) == 0) {
        pcache->drop(lane);
        kvg.quiesce();
        kvg.shrink(lane - 1, 0);
        if (!kvg.return_spare()) {
            report("returning K/V chunks to the expert cache failed");
            ok = false;
        }
    }
    pcache->touch(lane);
    ln.active = false;
    ln.slot = -1;
    if (!lanes_active() && pcache && pcache->pending_spill_size() > 0) pcache->flush_pending_spills();
    if (!lanes_active()) clocks.release_after(o.clocks_hold);
    return ok;
}

bool ServeLoop::give_way(int self, int64_t need, uint64_t keep) {
    const uint64_t G = lamina::core::vmm_granularity();
    std::vector<lamina::program::KvSession> sessions;
    for (int s = 0; s < n_sessions(); ++s) {
        const int owner = s - 1;
        const int64_t held = pcache->cells_of(s);
        const int64_t least = lamina::core::qsa_kv_elastic_chunks(0, owner);
        sessions.push_back({(int64_t) (lamina::core::qsa_kv_elastic_mapped_bytes(owner) / G), least,
                            held > 0 ? lamina::core::qsa_kv_elastic_chunks(held + kKvPoolLaneMarginTokens, owner) : least,
                            lanes[(size_t) s].active, pcache->stamp_of(s)});
    }
    std::vector<lamina::program::KvGive> steps;
    if (!lamina::program::kv_pool_give_way(lamina::program::kv_pool_holders(sessions, keep), need, self, steps))
        return false;
    for (const lamina::program::KvGive& st : steps) {
        const int64_t held = pcache->cells_of(st.id);
        if (st.whole) {
            if (pcache->park_session(st.id, /*defer_disk=*/lanes_active())) {
                std::fprintf(stderr,
                             "lamina serve: the K/V pool is full: session %d's conversation (%lld cells) parked\n",
                             st.id, (long long) held);
            } else {
                std::fprintf(stderr,
                             "lamina serve: the K/V pool is full: session %d's conversation (%lld cells) gives way\n",
                             st.id, (long long) held);
                pcache->drop(st.id);
            }
        }
        kvg.shrink(st.id - 1, st.whole || held == 0 ? 0 : held + kKvPoolLaneMarginTokens);
    }
    return true;
}

void ServeLoop::pool_full(int64_t n) {
    const double mib = (double) lamina::core::vmm_granularity() / kMiB;
    serve_print("ERR %s: the sessions' conversations hold %.0f of the K/V pool's %.0f MiB, and a prompt of %lld tokens "
                "needs more; try again when one finishes\n",
                std::string(proto::kKvPoolFull).c_str(), (double) kvg.held() * mib, (double) kvg.bound * mib,
                (long long) n);
    std::fprintf(stderr, "lamina serve: the K/V pool is full: a prompt of %lld tokens refused\n", (long long) n);
}

bool ServeLoop::upload_positions(int s) {
    if (s == 0) return mrope.upload(mrope_host);
    const lamina::core::DeviceBuffer& t = eng.lanes[(size_t) s - 1]->positions;
    return t != nullptr &&
           cudaMemcpy(t.get(), mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
               cudaSuccess &&
           mrope.upload(mrope_host, rv.main_gpu);
}

void ServeLoop::to_lane(Request& rq) {
    const int s = rq.sess;
    LaneRun& ln = lanes[(size_t) s];
    DecodeRound& dr = rq.dr;
    ln = LaneRun{};
    ln.active = true;
    ln.slot = rq.slot;
    ln.p = dr.p;
    ln.x = dr.x;
    ln.drafts.assign((size_t) W, 0);
    ln.kept = use_mtp && dr.lk == 0 ? std::min(dr.kept, W - 1) : 0;
    for (int i = 0; i < ln.kept; ++i) ln.drafts[(size_t) i] = dr.drafts[(size_t) i];
    ln.produced = dr.produced;
    ln.max_new = rq.max_new;
    ln.sp = rq.sp;
    ln.sp.logit_bias = nullptr;   // logit_bias requests are refused before admission
    ln.hist_n = rq.hist_n;
    ln.min_p = (float) rq.spec_min_p;
    if (ln.hist_n > 0)
        for (const int64_t id : rq.ids) ln.consumed.push_back((int32_t) id);
    ln.t0 = Clock::now();
    ver.set_lane_sampling(s, ln.sp, ln.hist_n);
    std::fprintf(stderr, "lamina batch: slot %d decodes from position %lld\n", rq.slot, (long long) ln.p);
}

int ServeLoop::lane_window(uint64_t hold) {
    poll_bstop();
    const auto is_eos = [&](int64_t id) {
        return std::find(rv.eos_ids.begin(), rv.eos_ids.end(), id) != rv.eos_ids.end();
    };
    std::vector<lamina::program::LaneWant> wants;
    for (int k = 0; k < (int) lanes.size(); ++k) {
        LaneRun& ln = lanes[(size_t) k];
        if (!ln.active) continue;
        if (ln.p >= rv.max_context) {
            if (!lane_end(k, proto::kFinishLength)) return 1;
            continue;
        }
        int T = 1 + ln.kept;
        T = (int) std::min<int64_t>(T, ln.max_new - ln.produced);
        for (int i = 1; i < T; ++i)
            if (is_eos(ln.drafts[(size_t) i - 1])) {
                T = i + 1;
                break;
            }
        T = (int) std::min<int64_t>(T, rv.max_context - ln.p);
        wants.push_back({k, std::max(1, T)});
    }
    for (auto it = wants.begin(); kvg.on && it != wants.end();) {
        const LaneRun& ln = lanes[(size_t) it->lane];
        const KvGrow::Grow room = kvg.grow(it->lane - 1, ln.p + it->rows + 64, hold);
        if (room == KvGrow::Grow::Fault) {
            report("the K/V cannot grow: moving the experts for it failed");
            return 1;
        }
        if (room == KvGrow::Grow::Grown) {
            ++it;
            continue;
        }
        std::fprintf(stderr, "lamina batch: slot %d: %s: the request ends at %lld tokens\n", ln.slot,
                     room == KvGrow::Grow::NoVram ? "the GPU has no VRAM left for its K/V" : "the K/V pool is full",
                     (long long) ln.p);
        if (!lane_end(it->lane, proto::kFinishPool)) return 1;
        it = wants.erase(it);
    }
    if (wants.empty()) return 0;
    const std::vector<lamina::program::LaneShare> plan = lamina::program::plan_lanes(wants, W, lane_turn++);
    std::vector<lamina::core::LaneRows> groups;
    std::vector<int64_t> pos0;
    int T = 0;
    for (const auto& s : plan) {
        const LaneRun& ln = lanes[(size_t) s.lane];
        groups.push_back({s.lane, s.row0, s.rows});
        pos0.push_back(ln.p);
        lane_tok[(size_t) s.row0] = ln.x;
        for (int j = 1; j < s.rows; ++j) lane_tok[(size_t) (s.row0 + j)] = ln.drafts[(size_t) j - 1];
        if (ln.hist_n > 0)
            lamina::kernels::penalty_rows(ln.consumed.data(), (int64_t) ln.consumed.size(), &lane_tok[(size_t) s.row0],
                                          s.rows, ln.hist_n, hist_rows.h + (size_t) s.row0 * kPenaltyWindow);
        T += s.rows;
    }
    clocks.hold();
    drive.d.failed = false;
    drive.pos = groups.size() == 1 ? pos0[0] : -1;
    drive_window(&drive, T, false);
    const bool adapt = !loans_out() && rv.adapt_every > 0 && !drive.d.usage.empty();
    drive.adapt_next = adapt && ((rounds + 1) % rv.adapt_every) == 0;
    drive.flush_next = adapt && ((rounds + 2) % rv.adapt_every) == 0;
    tr("lane window", (long long) groups.size(), T);
    if (!ver.run_lanes(groups.data(), (int) groups.size(), lane_tok.data(), pos0.data(), &drive_pool_multi, &drive,
                       lane_out.data(), err) ||
        drive.d.failed) {
        drive.join_adapt();
        report(drive.d.failed && drive.d.fail ? std::string(drive.d.fail) : err);
        return 1;
    }
    std::vector<int> keep(groups.size(), 1), bad(groups.size(), 0);
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const lamina::core::LaneRows& r = groups[gi];
        if (ver.lane_nonfinite((int) gi) >= 0) {
            bad[gi] = 1;
            continue;
        }
        int a = 0;
        while (a < r.n - 1 && lane_tok[(size_t) (r.row0 + a + 1)] == lane_out[(size_t) (r.row0 + a)]) ++a;
        keep[gi] = a + 1;
        lanes[(size_t) r.lane].offered += r.n - 1;
        lanes[(size_t) r.lane].accepted += a;
    }
    if (!ver.commit_lanes(keep.data(), err)) {
        drive.join_adapt();
        report(err);
        return 1;
    }
    const int64_t HCN = g.hc * g.n_embd;
    int going = 0;
    for (const LaneRun& ln : lanes) going += ln.active ? 1 : 0;
    const int share = going == 0 || going >= W ? 0 : (W - going + going - 1) / going;
    const int most = std::min(o.spec - 1, share);
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const lamina::core::LaneRows& r = groups[gi];
        LaneRun& ln = lanes[(size_t) r.lane];
        if (bad[gi]) {
            std::fprintf(stderr, "lamina batch: slot %d: non-finite logits at position %lld: the request ends\n",
                         ln.slot, (long long) ln.p);
            if (!lane_end(r.lane, proto::kFinishNonfinite)) return 1;
            continue;
        }
        const int a = keep[gi] - 1;
        const char* fin = nullptr;
        for (int i = 0; i <= a && fin == nullptr; ++i) {
            const int32_t t = lane_out[(size_t) (r.row0 + i)];
            serve_print("BT %d %d\n", ln.slot, (int) t);
            ++ln.produced;
            fin = lamina::program::finish_of(is_eos(t), false, ln.produced >= ln.max_new);
        }
        for (int i = 0; i <= a; ++i) {
            pcache->append(r.lane, lane_tok[(size_t) (r.row0 + i)]);
            if (ln.hist_n > 0) ln.consumed.push_back(lane_tok[(size_t) (r.row0 + i)]);
        }
        const int64_t p_old = ln.p;
        ln.p += a + 1;
        ln.x = lane_out[(size_t) (r.row0 + a)];
        ln.kept = 0;
        if (fin == nullptr && ln.p >= rv.max_context) fin = proto::kFinishLength;
        if (fin != nullptr) {
            if (!lane_end(r.lane, fin)) return 1;
            continue;
        }
        if (!use_mtp || !o.batch_mtp) continue;
        lamina::core::MtpDrafter* dm = &mtp_of(r.lane);
        const float* rows = ver.final_R_all() + (size_t) r.row0 * HCN;
        if (most < 1) {
            if (!dm->catch_up_from(lane_out.data() + r.row0, p_old, a + 1, rows, err)) {
                drive.join_adapt();
                report(err);
                return 1;
            }
            continue;
        }
        const lamina::core::Drafter::Round dr_round{lane_out.data() + r.row0, p_old, a, most, ln.min_p, false};
        const int k = dm->draft_from(dr_round, rows, ln.drafts.data(), nullptr, err);
        if (k < 0) {
            drive.join_adapt();
            report(err);
            return 1;
        }
        ln.kept = std::min(k, W - 1);
    }
    if (!drive.join_adapt()) {
        report("an adaptive refill failed: " + drive.adapt_err);
        return 1;
    }
    ++rounds;
    profile_dirty = true;
    return 0;
}

}   // namespace lamina::program
