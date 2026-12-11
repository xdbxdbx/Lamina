// src/program/serve_loop.cpp - Flash-Next's persistent engine (serve_loop.hpp): the loop's start up to READY, its
// requests and their steps.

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

}   // namespace

ServeLoop::Request::Request(ServeLoop& s)
    : dr(s.ver, s.mtp, s.drive, *s.lookup, s.rounds, s.o, s.rv.eos_ids, s.rv.max_context, s.rv.adapt_every, s.use_mtp),
      dprob((size_t) s.W, 0.0f) {}

int ServeLoop::run() {
    if (const int rc = start(); rc != 0) return rc;
    std::string line;
    for (;;) {
        // while lanes decode a window runs whenever no line is queued; else the loop waits for one (next_line's work
        // between requests meanwhile)
        if (lanes_active()) {
            if (!in->poll(line)) {
                if (in->ended()) break;
                if (const int rc = lane_window(0); rc != 0) return rc;
                continue;
            }
        } else if (!next_line(line)) {
            break;
        }
        if (line == proto::kQuit) break;
        if (proto::has_fields(line, proto::kBStop)) {
            lane_stop(std::atoi(line.c_str() + proto::kBStop.size() + 1));
            continue;
        }
        if (loan_line(line)) continue;
        if (const int rc = request(line); rc != 0) return rc;
    }
    for (int k = 0; k < (int) lanes.size(); ++k)   // QUIT or the input's end: the lanes end where they are
        if (lanes[(size_t) k].active) lane_end(k, proto::kFinishCancel);
    if (profile_dirty) save_profile("exit");   // QUIT, Ctrl+C, or the server closed stdin
    return 0;
}

int ServeLoop::start() {
    if (o.spec < 2 || rv.prefill_chunk <= 0 || thits.d_res == nullptr || host_res.empty()) {
        std::fprintf(stderr, "lamina serve: needs --spec T, --prefill CHUNK, --expert-profile P and --expert-cache\n");
        return 2;
    }
    use_mtp = !rv.mtp.empty();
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
    // can take.  Its buffers grow with the experts the cache does NOT hold (the prefetch area holds a layer's
    // streamed experts, Prefill::bytes_for), and every slot given up adds one: so the bound is the loan for the
    // longest chunk with a whole layer streamed, not the loan at start (that one let a later, larger loan reach the
    // given-up slots).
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
                      o.kv_pool_tokens))
            return 1;
        rv.max_context = kvg.context();
        // the pool full: the conversations that may give way do (kv_pool.hpp's rule)
        kvg.make_room = [this](int self, int64_t need, uint64_t keep) { return give_way(self + 1, need, keep); };
    }
    if (!eng.make_verifier(ver, use_mtp)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    // with lanes, every session's drafter drafts from its own copy of a window's rows (a lane's sit beside others')
    if (use_mtp && !eng.lanes.empty()) mtp.own_rows(eng.mtp_rows.as<float>());
    for (auto& L : eng.lanes)
        if (L->mtp != nullptr && !L->mtp->bind_lane(L->rows.as<float>(), err)) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
    mem_mark("the verifier and the drafter's binding");
    eng.hook_verifier(ver);
    prefill.draft = use_mtp ? &mtp : nullptr;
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
    // (each session's conversation, its K/V cells the QSA layers' and its draft layer's)
    std::vector<lamina::core::PromptCache::Session> cache_sessions;
    for (int s = 0; s < n_sessions(); ++s) {
        lamina::core::PromptCache::Session cs{&session(s), {}};
        for (int64_t i = 0; i < g.n_qsa_layers(); ++i) cs.kv.push_back(&session(s).qsa_states[i]);
        if (use_mtp) cs.kv.push_back(&drafter(s).kv_state());
        cache_sessions.push_back(std::move(cs));
    }
    pcache.emplace(g, std::move(cache_sessions), main_cs, o.cache);
    // the elastic K/V: a parked conversation's restore (or the live one's park) copies all its cells
    // (the session the cache has selected: its owner is the session's index less one)
    if (kvg.on)
        pcache->ensure_kv = [&](int session, int64_t cells, int lender) {
            // (the session the copy is for; its lender, if any, keeps its conversation)
            return kvg.grow(session - 1, cells + 256, lender >= 0 ? (uint64_t) 1 << lender : 0) == KvGrow::Grow::Grown;
        };
    // --ram-reserve-mib: the expert arena is pinned, so the parked conversations are what the RAM gives way to.
    // A 16 GiB park beside a 101 GiB arena on a 125 GiB PC swapped the rest of the system to a halt for hours.
    pcache->open(o.cache, n_sessions() > 1 ? ", one in each of the " + std::to_string(n_sessions()) + " sessions" : "");
    in.emplace(true);
    const char* replace_env = std::getenv("LAMINA_ARENA_REPLACE");   // =0: the A/B arm without it
    replace = o.arena_place && srcp == &arena_src && !profile_rank.empty() &&
              !(replace_env != nullptr && std::atoi(replace_env) == 0);
    // A throw-away part of one chunk through the prompt path before READY: a fresh engine's first prompt loads
    // each kernel it launches on each GPU (CUDA's lazy loading: a first 2K-token part 0.5 s slower than the next
    // on IQ3_S), so the first request does not.  The lent slots come back from the arena as they were (not by the
    // part's routing), the session is as at load, and the tiers and the learned profile do not count its routing.
    if (!o.no_warmup) {
        const Clock::time_point w0 = Clock::now();
        const int64_t wn = std::min<int64_t>(2048, rv.prefill_chunk);
        const std::vector<int64_t> wtok((size_t) wn, 198);   // newlines: any token does
        land_moves();
        pbuf.use_helper(true);
        if ((kvg.on && !kvg.ensure(wn + 256)) || !pbuf.take(wn, err) || !prefill.run(wtok.data(), wn, 0, err) ||
            !pbuf.give_back(*srcp, err)) {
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
        if (!ver.capture_all(err) || (use_mtp && !mtp.capture_all(err))) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        // the other sessions in the verifier (their windows' graphs captured at their first use), their drafters'
        // graphs (each rotating by its session's positions, load_lane's)
        std::vector<lamina::core::SessionState*> all;
        std::vector<const int32_t*> pos;   // (--vision: each session's positions table)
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
        std::fprintf(stderr, "lamina serve: the windows' graphs captured in %.0f ms\n",
                     std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
    }
    {
        // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
        // and a page-in while the verify graph spins on a host flag stalls the request for good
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
    slot_lane.assign(eng.lanes.size(), -1);
    pos_identity.assign((size_t) n_sessions(), 1);
    prev_prompt.assign((size_t) n_sessions(), {});
    prev_imgs.assign((size_t) n_sessions(), {});
    lane_tok.assign((size_t) W, 0);
    lane_out.assign((size_t) W, 0);
    {
        // what the server's Monitor tab shows; the experts in VRAM are every GPU's, as its VRAM figures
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
    if (n_lanes() > 1) serve_print("INFO batch_slots=%d slot_cache=1\n", n_lanes());
    print_cache();
    // --ple-io ram: READY only once the table is in RAM.  While it loads, its 28.8 GB of reads compete with the
    // requests and the rows still come from the SSD: a first chat right after READY decoded at ~21 tok/s instead
    // of ~95 and a 32K prompt read 13% slower.  LAMINA_PLE_RAM_NOWAIT=1: before.
    if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready() &&
        !std::getenv("LAMINA_PLE_RAM_NOWAIT")) {
        const auto w0 = std::chrono::steady_clock::now();
        ple_table.wait_ram_load();
        std::fprintf(stderr, "lamina serve: waited %.1f s for the PLE table before READY (%s)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     ple_table.ram_ready() ? "in RAM" : "its rows stay on the SSD");
    }
    serve_print("READY %lld stop\n", (long long) rv.max_context);   // "stop": this engine honours STOP
    lookup.emplace(o.spec_lookup, 32, o.spec_lookup > 0 ? (size_t) rv.max_context + 16 : 16);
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
    // the CPU's experts the most routed lately first (the tiers' counts), the profile's order between equals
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

bool ServeLoop::next_line(std::string& out) {
    while (replace_left > 0 && !in->ready()) {
        replace_left = arena_src.replace_some(16);
        if (replace_left == 0)
            std::fprintf(stderr, "lamina serve: --arena-place: %zu swaps between requests in %.0f ms\n",
                         replace_planned, std::chrono::duration<double, std::milli>(Clock::now() - replace_t0).count());
    }
    if (replace_left > 0)
        std::fprintf(stderr, "lamina serve: --arena-place: %zu of %zu swaps made before the request\n",
                     replace_planned - replace_left, replace_planned);
    // the parked conversations the next park would evict, written to the disk tier ahead
    while (!in->ready() && pcache->write_ahead()) {}
    // the learned profile, while no request waits, once its interval has passed since the last save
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
    serve_print("PP %lld %lld %.0f %.1f\n", (long long) (done - pp_from), (long long) pp_total, ms,
                ms > 0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
}

void ServeLoop::land_moves() {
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

bool ServeLoop::loan_line(const std::string& line) {
    if (proto::has_fields(line, proto::kLend)) {
        long long dev = -1;
        unsigned long long bytes = 0;
        std::string why;
        if (std::sscanf(line.c_str() + 5, "%lld %llu", &dev, &bytes) != 2 || bytes == 0) {
            why = "expected LEND <device> <bytes>";
        } else if (!io.in_process) {
            why = "a loan is memory of the engine's own process";
        } else if (enc_loan.cache != nullptr) {
            why = "a loan is out already";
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
                    // (the slots below the prompt path's worst loan are the elastic K/V's to take)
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
            serve_print("LENT %llu %llu %lld %zu\n", (unsigned long long) (uintptr_t) enc_loan.base(),
                        (unsigned long long) enc_loan.bytes(), (long long) enc_loan.slots(), enc_loan.lent.size());
        else serve_print("ERR no loan: %s\n", why.c_str());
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
    hand_on_cuda_fault();   // (a fault's FAULT first: lamina's read of the request ends at an ERR)
    serve_print("ERR %s\n", e.c_str());
}

int ServeLoop::request(const std::string& line) {
    Request rq(*this);
    if (enc_loan.cache != nullptr) {   // a request while a loan is out: the slots come back first
        std::string why;
        std::fprintf(stderr, "lamina serve: a request came while the image encoder's loan was out: taken back\n");
        if (!enc_unlend(why)) {
            serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
            return 1;
        }
    }
    in->start_request();   // a STOP that arrived between requests is stale; one after the line is this request's
    err.clear();           // a stopped request's "cancelled" is stale
    rq.admit = proto::has_fields(line, proto::kBGen) || proto::has_fields(line, proto::kBGenI);
    const bool geni = proto::has_fields(line, rq.admit ? proto::kBGenI : proto::kGenI);
    if (!rq.admit && !geni && !proto::has_fields(line, proto::kGen)) {
        serve_print("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
        return 0;
    }
    const char* fields = line.c_str() + (rq.admit ? (geni ? 6 : 5) : (geni ? 5 : 4));
    if (rq.admit) {   // BGEN <slot>: a free slot of the lanes'
        char* e = nullptr;
        const long slot = std::strtol(fields, &e, 10);
        if (e == fields || slot < 0 || slot >= (long) slot_lane.size() || slot_lane[(size_t) slot] >= 0) {
            serve_print("ERR BGEN: no such free slot (--batch %d)\n", n_lanes() > 1 ? n_lanes() : 0);
            return 0;
        }
        rq.slot = (int) slot;
        fields = e;
    }
    // optional keys between max_new and the ids: the sampler's (temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N, bias=ID:F,...), img_keys (each
    // picture's key from the server, its normalized bytes' hash, in prompt order: the conversation cache then
    // matches a picture by key and grid, not by its embedding floats), and this path's spec_min_p=F (this
    // request's draft floor) and score=ID:ID:... (an `LP` line with those ids' log-probabilities after the
    // prompt, before the first `T`); unknown keys are skipped.  Absent keys: greedy, no penalties.
    lamina::program::GenRequest gq;
    rq.spec_min_p = o.spec_min_p;
    std::string bad = lamina::program::parse_gen(fields, geni, gq, [&](const std::string& key, const char* v) {
        if (key == "spec_min_p") rq.spec_min_p = std::clamp((double) std::strtof(v, nullptr), 0.0, 1.0);
    });
    // the room: before a cell's position is written (the image path's table holds max_context + 64 of them)
    if (bad.empty()) bad = lamina::program::gen_fits(gq, n_vocab, rv.max_context - 8);
    // a lane window's rows are drawn lane by lane, without a bias row of their own (the qwen35 path's rule)
    if (bad.empty() && n_lanes() > 1 && !gq.smp.bias.empty()) bad = "logit_bias: not with batch slots (--batch)";
    if (!bad.empty()) {
        serve_print("ERR %s\n", bad.c_str());
        return 0;
    }
    rq.max_new = gq.max_new;
    rq.score = std::move(gq.score);
    const lamina::program::Sampling& req_smp = gq.smp;   // the sampler's keys
    const std::vector<uint64_t>& req_img_keys = gq.img_keys;
    const std::string& emb_path = gq.emb;
    rq.ids.assign(gq.ids.begin(), gq.ids.end());
    rq.n = (int64_t) rq.ids.size();
    req_imgs.clear();
    if (geni && !o.vision) {
        serve_print("ERR this engine was started without --vision\n");
        return 0;
    }
    // positions for every cell this request can reach, built here and copied to its session's table once it has its
    // session: a picture's, or the identity again where a table holds another's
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
    lamina::kernels::SamplerParams req_sp = lamina::program::sampler_params(req_smp);
    rq.sp = req_sp;
    if (const lamina::core::OnDevice on(rv.main_gpu);   // the head's GPU, the verifier's sampling
        !bias_row.set(req_smp.bias, n_vocab, req_sp.logit_bias, err)) {
        serve_print("ERR %s\n", err.c_str());
        return 0;
    }
    ver.set_sampling(req_sp);
    rq.hist_n = req_sp.penalty_last_n;   // (kPenaltyWindow at most)
    ver.set_history(hist_rows.d, d_hist, rq.hist_n);
    req_tiers = tier_counters();
    rq.r0 = Clock::now();
    // ---- the prompt cache: the session the request runs in, which continues from the longest prefix the cache holds
    // (or starts from an empty sequence); the sessions that decode only lend theirs.  Every refusal is above: a
    // request it takes moves conversations.  GENI requests are cacheable too, but only after the parser has supplied
    // embedding/grid identities.
    // The session is planned first, nothing moved: the elastic K/V makes room for the prompt there (KvGrow::fit),
    // within the pool, where the idle conversations give way, the oldest first, never this session's.  The one it
    // copies its start from keeps its conversation, but an idle one only at first: where the pool cannot back the
    // prompt beside it, it may give way too, and the request is planned again from the best start left.  A prompt
    // the pool still cannot back is refused (kv_pool_full), and nothing gave way.
    lamina::core::Start plan;
    for (int tries = 0;; ++tries) {
        plan = pcache->plan(rq.ids, req_imgs, 0, busy());
        if (plan.session < 0) {   // (the server's view of its slots and this one differ: it tries again)
            serve_print("ERR every session decodes (--batch %d)\n", n_lanes());
            return 0;
        }
        if (!kvg.on) break;
        const bool lends = plan.kind == lamina::core::Start::kBorrowSession;
        const bool idle_lender = lends && !lanes[(size_t) plan.from].active;
        const uint64_t keep = lends && (tries == 0 || !idle_lender) ? (uint64_t) 1 << plan.from : 0;
        std::string why;
        const KvGrow::Grow room = kvg.fit(plan.session - 1, rq.n, pcache->cells_of(plan.session), why, keep);
        if (room == KvGrow::Grow::Fault) {
            report(why);
            return 1;
        }
        if (room != KvGrow::Grow::Grown && n_lanes() == 0) {   // (one stream: upstream's failure, the engine ends)
            serve_print("ERR the K/V cannot grow to this prompt: no VRAM is left\n");
            return 1;
        }
        if (room == KvGrow::Grow::NoVram) {
            serve_print("ERR %s: the GPU has no VRAM left for the K/V of a prompt of %lld tokens (another program "
                        "holds it)\n",
                        std::string(proto::kKvNoVram).c_str(), (long long) rq.n);
            return 0;
        }
        if (room == KvGrow::Grow::Short && tries == 0 && idle_lender) continue;   // (the lender may give way now)
        if (room == KvGrow::Grow::Short || tries > 3) {   // (a plan that kept changing: refused as full)
            pool_full(rq.n);
            return 0;
        }
        if (tries == 0) break;
        // a lender that gave way changed the plan: planned again, and room made there
        const lamina::core::Start again = pcache->plan(rq.ids, req_imgs, 0, busy());
        if (again.session == plan.session && again.kind == plan.kind && again.from == plan.from) break;
    }
    rq.track = pcache->enabled();
    rq.reuse = pcache->begin(rq.ids, req_imgs, 0, busy(), &rq.sess, &plan);
    std::string se;
    if (!ver.select(rq.sess, se)) {
        report(se);
        return 1;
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
    lamina::core::MtpDrafter& dm = drafter(use_mtp ? rq.sess : 0);
    rq.dr.set_drafter(dm);
    if (use_mtp) dm.set_sampling(req_sp);   // a sampled request's drafts are kept by their chance to pass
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
    if (use_mtp) dm.set_prompt(rq.reuse, rq.n);
    // ---- the rest of the prompt, [reuse, n - 1): its batched part, the checkpoints on the way
    // (prompt_plan.hpp)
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
    if (std::strcmp(rq.finish, proto::kFinishPool) == 0) {   // as a lane the pool cuts: its K/V back to the others
        pcache->drop(rq.sess);
        kvg.quiesce();
        kvg.shrink(rq.sess - 1, 0);
    }
    if (rq.admit) {   // BADM: whether its session decodes it on as a lane
        if (rq.go) to_lane(rq);
        serve_print("BADM %d %d\n", rq.slot, rq.go ? 1 : 0);
    } else {
        pcache->touch(rq.sess);   // (a new conversation takes the session used longest ago)
    }
    return 0;
}

int ServeLoop::prompt_part(Request& rq) {
    if (rq.batched_end > rq.reuse) {
        tr("prompt tiers", rq.batched_end - rq.reuse);
        land_moves();
        tr("prompt tiers landed");
        // --prompt-split: a prompt of more than one chunk, when the stages' caches can lend the split's bytes.
        // The checkpoints every --prompt-cache-every cells fall at the chunks' ends.
        // --prompt-split-from: a part of one chunk in two, where it is long enough for the stages to pay.
        const int64_t part = rq.batched_end - rq.reuse;
        if (!pp.take_for(part, rq.batched_end, err)) {
            report(err);
            return 1;
        }
        prompt_loan = true;   // (until give_back: the lanes' windows between its runs move no expert)
        const bool halves = pp.halves, split_on = pp.split_on();
        const int64_t chunk = pp.chunk;
        if (pp.split_try && !split_on) tr("prompt split: the stages' caches cannot lend its bytes");
        // (a part in two halves keeps its one checkpoint, at its end)
        const int64_t step = halves && split_on ? part : std::max<int64_t>(1, o.cache.every / rv.prefill_chunk) * chunk;
        pp_chunk = chunk;
        tr("prompt slots lent", chunk);
        // (a later tier that computes its experts in the prompt, or runs a stage of it, works from its first
        // chunk on; a part in two halves is held from its start, as in one chunk)
        const bool tier_in_prompt = pbuf.helping || (split_on && pbuf.mid);
        hold_from = tier_in_prompt || halves ? rq.reuse : rq.batched_end - chunk;
        lead_on.store(false);
        if (tier_in_prompt) {
            clocks.sleep(rv.tier_gpus[1], false);   // (a tier that sleeps wakes for a prompt it computes in)
        } else if (o.clocks_lead >= 0) {
            hold_from = INT64_MAX;
            lead_split = split_on;
            lead_from = rq.reuse;
            lead_total = part;
            lead_t0 = Clock::time_point{};
            lead_on.store(true);
        }
        // a return on an error below lets the second stage end first: its worker writes checkpoints into
        // pcache's buffers, which go before psplit (finish after a finish does nothing)
        struct SplitEnd {
            lamina::prefill::PromptSplit* s = nullptr;
            ~SplitEnd() {
                std::string e;
                if (s != nullptr) s->finish(e);
            }
        } split_end;
        if (split_on) {
            if (!psplit.begin(pbuf.split_regions, chunk, rq.reuse, rq.batched_end, rq.track, prompt_session(rq.sess),
                              err)) {
                report(err);
                return 1;
            }
            split_end.s = &psplit;
            pcache->split_from = psplit.at();
            pcache->split_save = [this](int64_t pos, void* host) { psplit.checkpoint(pos, host); };
        }
        prefill.clear_routed();
        // --prefill-profile: this part's sections (the stats count from the start)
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
        // lanes decoding: a run a chunk, the lanes' windows for their share of the time between two (not between a
        // split prompt's stages, which work across the runs)
        const bool beside = n_lanes() > 1 && !split_on;
        for (int64_t a0 = rq.reuse; a0 < rq.batched_end;) {
            if (beside && a0 > rq.reuse && lanes_active())
                if (const int rc = lanes_beside_read((uint64_t) 1 << rq.sess); rc != 0) return rc;
            read_share.run_begins();
            int64_t b0 = rq.track ? std::min(rq.batched_end, a0 + step) : rq.batched_end;
            if (beside && lanes_active()) b0 = std::min(b0, a0 + chunk);
            // the run fills the checkpoint at its end as it goes (Prefill::set_checkpoint), and the `wanted`
            // ones inside it (Prefill::set_marks; a split prompt's stages theirs), each into a pinned buffer of
            // its own: the run ends at one that gets none, or at the first if the marks' device buffers are
            // not there (its checkpoint then the run's end); the `optional` one is left out there instead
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
                for (const auto& mk : marks)   // (set_marks fails with marks alone; they ascend)
                    if (mk.first != rq.plan.optional) {
                        b0 = mk.first;
                        cut = true;
                        break;
                    }
                marks.clear();   // (their buffers go back at the next prepare())
                prefill.set_marks({});
                if (split_on) psplit.set_marks({});
            }
            // a short piece after such a cut goes through verify windows, as a short last chunk
            if (cut && b0 >= rq.plan.media_end && rq.batched_end - b0 <= rv.feed_max) rq.batched_end = b0;
            prefill.set_checkpoint(b0, ck);
            tr("prompt run begins", a0, b0);   // (its checkpoints' buffers ready)
            pp_at = a0;
            pp_chunks = 0;
            lead_seg = b0 - a0;
            if (!prefill.run(rq.ids.data() + a0, b0 - a0, a0, prompt_session(rq.sess), err)) {
                prefill.checkpoint_wait();   // (its copies land before the buffers go back)
                // an error while a STOP is set is still an error: the states may have gone past the chunks
                if (!prefill.stopped()) {
                    report(err);
                    return 1;
                }
                // STOP: the session holds the chunks read before it
                if (rq.track && prefill.processed() > 0) pcache->set(a0, rq.ids.data() + a0, prefill.processed());
                break;
            }
            tr("prompt run", a0, b0);
            const bool filled = prefill.checkpoint_wait();
            if (rq.track) {
                int64_t at = a0;
                for (const auto& [pos, host] : marks) {
                    pcache->set(at, rq.ids.data() + at, pos - at);
                    if (filled) pcache->checkpoint(pos, host);
                    tr("prompt checkpoint inside the run", pos);
                    at = pos;
                }
                pcache->set(at, rq.ids.data() + at, b0 - at);
                pcache->checkpoint(b0, filled ? ck : nullptr);
                tr("prompt checkpoint", b0);
            }
            if (split_on) psplit.ran(b0);
            a0 = b0;
        }
        if (split_on) {   // the second stage's last chunk, and its layers' state back in the session
            pcache->split_from = 0;
            pcache->split_save = nullptr;
            if (!psplit.finish(err)) {
                report(err);
                return 1;
            }
            tr("prompt split done");
        }
        // the tiers' moves (deterministic modes: refilled before the windows, as they were)
        prompt_loan = false;
        if (!pp.give_back(err)) {
            report("refilling a lent slot failed: " + err);
            return 1;
        }
        add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
        add_prompt_usage(prompt_heat, prefill.routed(), g.n_expert);   // (empty: no learned profile)
        tr("prompt done (slots refilled)");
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
        if (trace) {   // the runners' totals since the start (a request's: the difference from the line before)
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
    // prompt tokens through verify windows as wide as the verifier's: each window is committed whole, and the
    // draft layer catches up on the same cells (its front alone: no draft, the prompt's own tokens come next)
    auto feed = [&](int64_t from, int64_t to) -> bool {
        for (int64_t j = from; j < to;) {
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
            if (!ver.commit(T, err, false)) return false;   // beside the draft
            for (int i = 0; i < T; ++i) dr.outv[(size_t) i] = (int32_t) rq.ids[(size_t) (j + i + 1)];
            if ((use_mtp && !drafter(rq.sess).catch_up(dr.outv.data(), j, T, ver.final_R_all(), err)) ||
                !ver.wait_commit(err))
                return false;
            if (rq.track) pcache->set(j, rq.ids.data() + j, T);
            j += T;
        }
        return true;
    };
    rq.merge_from = rq.n - 1;
    clocks.hold();
    if (!in->stop.load()) {
        struct NoHeadSampling {   // every token is committed and the picks are discarded
            lamina::core::Verifier& v;
            explicit NoHeadSampling(lamina::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
            ~NoHeadSampling() { v.set_head_sampling(true); }
        } no_head_sampling(ver);
        if (pp_total == 0) {
            pp_from = rq.reuse;
            pp_total = rq.n - 1 - rq.reuse;
            pp_t0 = rq.r0;
        }
        auto feed_to = [&](int64_t from, int64_t to) -> bool {   // with the `wanted` checkpoints on the way
            for (int64_t c : rq.plan.wanted)
                if (rq.track && c > from && c < to) {
                    if (!feed(from, c)) return false;
                    if (rq.poison_at >= 0) return true;
                    pcache->checkpoint(c);
                    from = c;
                }
            return feed(from, to);
        };
        // the turn's checkpoint, and the last feed window as the first decode window where it has room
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
    // the verify windows: the first holds the prompt's tokens from merge_from on (its last alone when the last
    // feed window was full, or none ran)
    rq.finish = rq.poison_at >= 0 ? proto::kFinishNonfinite : proto::kFinishLength;
    rq.d0 = Clock::now();
    // the expert-cache hits of the decode: rows a GPU computes from its VRAM cache, of all routed rows, and those
    // the main GPU read over PCIe
    rq.hits0 = drive.d.vram_entries();
    rq.look0 = drive.d.routed_entries();
    rq.pcie0 = drive.d.pcie_entries;
    std::vector<int32_t> consumed;   // what the state has read, for the penalties
    if (rq.hist_n > 0)
        for (int64_t i = 0; i < rq.merge_from; ++i) consumed.push_back((int32_t) rq.ids[(size_t) i]);
    if (o.spec_lookup > 0) {
        ids32.resize((size_t) rq.n);
        for (int64_t i = 0; i < rq.n; ++i) ids32[(size_t) i] = (int32_t) rq.ids[(size_t) i];
        lookup->assign(ids32.data(), ids32.size());
    }
    // the client's next turn continues from the committed cells: the windows stop at max_new and at a drafted
    // end-of-turn token, and at the context's end the decode does
    dr.begin(rq.merge_from, (int32_t) rq.ids[(size_t) rq.merge_from], rq.max_new,
             {.first_T = (int) (rq.n - rq.merge_from),
              .first = rq.ids.data() + rq.merge_from,
              .cut = true,
              .nonfinite = true,
              .dprob = rq.dprob.data(),
              .min_p = (float) rq.spec_min_p});
    ver.set_logits_wanted(!rq.score.empty() || ddump.on());   // score=: a split head's first row whole
    std::vector<float> dd_logits(ddump.on() ? (size_t) W * (size_t) n_vocab : 0);
    dr.before_run = [&](int T, std::string& e) {
        // the elastic K/V: the window's cells and the drafter's beyond them
        if (kvg.on) {
            const KvGrow::Grow room = kvg.grow(rq.sess - 1, dr.p + T + 64);
            if (room != KvGrow::Grow::Grown) {
                // (one stream: upstream's failure, the engine ends; with lanes the pool's rule, the request ends,
                // the VRAM taken from under it too)
                rq.pool_dry = room != KvGrow::Grow::Fault && n_lanes() > 0;
                e = rq.pool_dry                   ? "the K/V pool is full"
                    : room != KvGrow::Grow::Fault ? "the K/V cannot grow: no VRAM is left"
                                                  : "the K/V cannot grow: moving the experts for it failed";
                return false;
            }
        }
        if (rq.hist_n > 0)   // row t counts what plain decode would have: the state's tokens, then window[0..t]
            lamina::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), dr.window.data(), T, rq.hist_n,
                                          hist_rows.h);
        tr("window", dr.p, T);
        return true;
    };
    dr.after_run = [&](int, std::string& e) {
        // score=: the first window's row is the distribution right after the prompt; the candidates'
        // log-probabilities go out as one `LP id:logprob ...` line before the first `T` (an `LP` alone when
        // the row cannot be read: the request fails, the engine goes on)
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
        if (rq.track) pcache->set(dr.p, dr.window.data(), a + 1);   // the committed cells p .. p + a
        if (rq.hist_n > 0) consumed.insert(consumed.end(), dr.window.begin(), dr.window.begin() + a + 1);
        if (!dr.first_window) {
            rq.draft_offered += T - 1;
            rq.draft_accepted += a;
        }
    };
    dr.on_token = [](int, int32_t t) { serve_print("T %d\n", (int) t); };
    dr.after_drafts = [&](int T, int a, bool eos, std::string& e) {
        if (!ddump.on()) return true;
        // the window's committed positions: rows, logits, and the drafts made after them
        if (!ver.copy_logits(a + 1, dd_logits.data(), e)) return false;
        ddump.put_rows(ver.final_R_all(), a + 1, g.hc * g.n_embd);
        for (int i = 0; i <= a; ++i)
            ddump.put_meta((int32_t) (dr.p + i), dr.window[(size_t) i], dr.outv[(size_t) i],
                           dd_logits.data() + (size_t) i * (size_t) n_vocab, n_vocab);
        const bool none = eos || dr.produced >= rq.max_new;
        const float* ch = drafter(rq.sess).chances();
        const int32_t d3[3] = {none ? -1 : dr.drafts[0], none || W < 3 ? -1 : dr.drafts[1],
                               none || W < 4 ? -1 : dr.drafts[2]};
        const float p3[3] = {none ? 0.0f : rq.dprob[0], none || W < 3 ? 0.0f : rq.dprob[1],
                             none || W < 4 ? 0.0f : rq.dprob[2]};
        const float c3[3] = {none ? 0.0f : ch[0], none || W < 3 ? 0.0f : ch[1], none || W < 4 ? 0.0f : ch[2]};
        ddump.put_round((int32_t) dr.p, T, a, d3, p3, c3, none ? 0 : dr.kept);
        return true;
    };
    while (rq.poison_at < 0 && dr.produced < rq.max_new) {
        if (in->stop.load()) {
            rq.finish = proto::kFinishCancel;
            break;
        }   // the client went away
        const DecodeRound::Step s = dr.step(err);
        if (s == DecodeRound::Step::Go) {
            if (rq.admit) {   // a BGEN's first window: its lane decodes the rest
                rq.go = dr.produced < rq.max_new && !in->stop.load();
                break;
            }
            if (lanes_active())   // the lanes go on between this request's windows (its session gives nothing)
                if (const int rc = lane_window((uint64_t) 1 << rq.sess); rc != 0) return rc;
            continue;
        }
        if (s == DecodeRound::Step::Failed && rq.pool_dry) {   // it ends alone, its conversation kept
            std::fprintf(stderr, "lamina serve: the K/V pool is full: the request ends at %lld tokens\n",
                         (long long) dr.p);
            rq.finish = proto::kFinishPool;
            break;
        }
        if (s == DecodeRound::Step::Failed) {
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
        break;   // (or the context's end)
    }
    // max_new reached where the client stopped too: "cancel", as finish_of has it on the other paths (a
    // stop is looked at a window's start)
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
    for (int t = 0; t < std::max(n_tiers, 1); ++t) {   // the first tier's fields even without one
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
        if (drive.power[t].sleep_us > 0) {   // a card's sleep=: the rounds it slept through
            field("rounds", b.rounds - a.rounds);
            field("asleep_rounds", b.rounds_asleep - a.rounds_asleep);
            field("sleeps", b.sleeps - a.sleeps);
            // the measure its threshold is held against, the pool's us a layer without the tier: predicted
            // over the request's rounds awake, measured over its rounds asleep (no rounds: no field)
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
    // (the whole prompt is read: a stop is looked at in the decode)
    lamina::program::print_done({(long long) rq.dr.produced, (size_t) rq.n, rq.prompt_ms, decode_ms, rq.finish,
                                 (long long) rq.draft_accepted, (long long) rq.draft_offered, (size_t) rq.reuse,
                                 (long long) (hits1 - rq.hits0), (long long) (look1 - rq.look0),
                                 (long long) (rq.n - rq.reuse), (long long) (pcie1 - rq.pcie0)});
    clocks.release_after(o.clocks_hold);
    lamina::program::print_request_line((size_t) rq.n, (size_t) rq.reuse, rq.prompt_ms, (long long) rq.dr.produced,
                                        decode_ms, rq.finish, "");
    if (pcache->enabled()) std::fprintf(stderr, "lamina serve: prompt cache: %s\n", pcache->summary().c_str());
    pcache->spare();   // (the next run's checkpoint buffers, pinned, after the answer)
    check_stack_limit(rv.main_gpu);
    for (const int d : rv.tier_gpus) check_stack_limit(d);
    if (replace && !lanes_active()) replan();   // (the lanes' windows read the arena)
    profile_dirty = true;
}

// ================================ LANES ================================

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

void ServeLoop::lane_stop(int slot) {
    if (slot >= 0 && slot < (int) slot_lane.size() && slot_lane[(size_t) slot] >= 0)
        lanes[(size_t) slot_lane[(size_t) slot]].stop = true;
}

void ServeLoop::poll_bstop() {
    std::vector<int> stops;
    in->locked([&](auto& q) {
        for (auto it = q.lines.begin(); it != q.lines.end();) {
            if (proto::has_fields(it->text, proto::kBStop)) {
                stops.push_back(std::atoi(it->text.c_str() + proto::kBStop.size() + 1));
                it = q.lines.erase(it);
            } else {
                ++it;
            }
        }
    });
    for (const int slot : stops) lane_stop(slot);
}

void ServeLoop::lane_end(int lane, const char* finish) {
    LaneRun& ln = lanes[(size_t) lane];
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ln.t0).count();
    std::fprintf(stderr,
                 "lamina batch: slot %d (session %d): %lld tokens in %.0f ms (%.1f tok/s), %s; drafts accepted %lld of "
                 "%lld\n",
                 ln.slot, lane, ln.produced, ms, ms > 0 ? 1000.0 * (double) ln.produced / ms : 0.0, finish, ln.accepted,
                 ln.offered);
    // (its log line before its BDONE: a reader of both finds the line once the BDONE is in)
    serve_print("BDONE %d %lld %s %.1f\n", ln.slot, ln.produced, finish, ms);
    // a lane whose logits were not finite holds a state nothing continues (nor anything else the cache holds)
    if (std::strcmp(finish, proto::kFinishNonfinite) == 0) pcache->poison(lane);
    if (std::strcmp(finish, proto::kFinishPool) == 0) {   // its K/V back to the others
        pcache->drop(lane);
        kvg.quiesce();
        kvg.shrink(lane - 1, 0);
    }
    pcache->touch(lane);
    slot_lane[(size_t) ln.slot] = -1;
    ln.active = false;
    ln.stop = false;
    ln.slot = -1;
    if (!lanes_active()) clocks.release_after(o.clocks_hold);
}

bool ServeLoop::give_way(int self, int64_t need, uint64_t keep) {
    const uint64_t G = lamina::core::vmm_granularity();
    // a session that decodes, reads this request or lends it its start gives nothing (kv_pool_holders); an idle one
    // its cells past its conversation, then its conversation
    std::vector<lamina::program::KvSession> sessions;
    for (int s = 0; s < n_sessions(); ++s) {
        const int owner = s - 1;
        const int64_t held = pcache->cells_of(s);
        const int64_t least = lamina::core::qsa_kv_elastic_chunks(0, owner);
        sessions.push_back({(int64_t) (lamina::core::qsa_kv_elastic_mapped_bytes(owner) / G), least,
                            held > 0 ? lamina::core::qsa_kv_elastic_chunks(held + 256, owner) : least,
                            lanes[(size_t) s].active, pcache->stamp_of(s)});
    }
    std::vector<lamina::program::KvGive> steps;
    if (!lamina::program::kv_pool_give_way(lamina::program::kv_pool_holders(sessions, keep), need, self, steps))
        return false;
    for (const lamina::program::KvGive& st : steps) {
        const int64_t held = pcache->cells_of(st.id);
        if (st.whole) {
            std::fprintf(stderr,
                         "lamina serve: the K/V pool is full: session %d's conversation (%lld cells) gives way\n",
                         st.id, (long long) held);
            pcache->drop(st.id);
        }
        kvg.shrink(st.id - 1, st.whole || held == 0 ? 0 : held + 256);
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

uint64_t ServeLoop::busy() const {
    uint64_t m = 0;
    for (size_t s = 0; s < lanes.size(); ++s)
        if (lanes[s].active) m |= (uint64_t) 1 << s;
    return m;
}

bool ServeLoop::upload_positions(int s) {
    if (s == 0) return mrope.upload(mrope_host);
    const lamina::core::DeviceBuffer& t = eng.lanes[(size_t) s - 1]->positions;
    return t != nullptr &&
           cudaMemcpy(t.get(), mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
               cudaSuccess &&
           mrope.upload(mrope_host, rv.main_gpu);   // (the later stages': they read this prompt)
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
    // the first window's drafts (prompt lookup's, else the draft layer's) are the lane's first proposals
    const std::vector<int32_t>& d = dr.lk > 0 ? dr.ldrafts : dr.drafts;
    ln.kept = dr.lk > 0 ? dr.lk : use_mtp ? dr.kept : 0;
    ln.kept = std::min(ln.kept, W - 1);
    for (int i = 0; i < ln.kept; ++i) ln.drafts[(size_t) i] = d[(size_t) i];
    ln.produced = dr.produced;
    ln.max_new = rq.max_new;
    ln.sp = rq.sp;
    ln.sp.logit_bias = nullptr;
    ln.hist_n = rq.hist_n;
    ln.min_p = (float) rq.spec_min_p;
    if (ln.hist_n > 0)
        for (const int64_t id : rq.ids) ln.consumed.push_back((int32_t) id);
    ln.t0 = Clock::now();
    slot_lane[(size_t) rq.slot] = s;
    ver.set_lane_sampling(s, ln.sp, ln.hist_n);
    std::fprintf(stderr, "lamina batch: slot %d decodes in session %d from position %lld\n", rq.slot, s,
                 (long long) ln.p);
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
        if (ln.stop) {
            lane_end(k, proto::kFinishCancel);
            continue;
        }
        if (ln.p >= rv.max_context) {
            lane_end(k, proto::kFinishLength);
            continue;
        }
        // as the solo decode cuts its windows: never past max_new nor a drafted end of turn, nor the context's end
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
    // every lane's room for the cells its window may write (its drafter's beyond them), within the pool (idle
    // conversations give way first): a lane the pool cannot back ends alone, its K/V back to the others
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
        lane_end(it->lane, proto::kFinishPool);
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
        if (ln.hist_n > 0)   // row t counts the lane's state's tokens, then its rows before and at t
            lamina::kernels::penalty_rows(ln.consumed.data(), (int64_t) ln.consumed.size(), &lane_tok[(size_t) s.row0],
                                          s.rows, ln.hist_n, hist_rows.h + (size_t) s.row0 * kPenaltyWindow);
        T += s.rows;
    }
    clocks.hold();
    // the window through the drive: with a loan out (a prompt's, the image encoder's) no adaptive update
    drive.d.failed = false;
    drive.pos = pos0[0];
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
    // each lane's drafts the window confirms, then the commit of all of them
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
    // the drafts a lane can have verified next window: its share of the rows the lanes still decoding leave beside one
    // each (lane_plan's), none when they take every row
    int going = 0;
    for (const LaneRun& ln : lanes) going += ln.active && !ln.stop ? 1 : 0;
    const int share = going == 0 || going >= W ? 0 : (W - going + going - 1) / going;
    const int most = std::min(o.spec - 1, share);
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const lamina::core::LaneRows& r = groups[gi];
        LaneRun& ln = lanes[(size_t) r.lane];
        if (bad[gi]) {
            std::fprintf(stderr, "lamina batch: slot %d: non-finite logits at position %lld: the request ends\n",
                         ln.slot, (long long) ln.p);
            lane_end(r.lane, proto::kFinishNonfinite);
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
        for (int i = 0; i <= a; ++i) {   // the cells written: the conversation's from here
            pcache->append(r.lane, lane_tok[(size_t) (r.row0 + i)]);
            if (ln.hist_n > 0) ln.consumed.push_back(lane_tok[(size_t) (r.row0 + i)]);
        }
        const int64_t p_old = ln.p;
        ln.p += a + 1;
        ln.x = lane_out[(size_t) (r.row0 + a)];
        ln.kept = 0;
        if (fin == nullptr && ln.p >= rv.max_context) fin = proto::kFinishLength;
        if (fin != nullptr) {
            lane_end(r.lane, fin);
            continue;
        }
        // the lane's next drafts (--batch-mtp), from its rows of this window; where it can have none verified, the
        // draft layer's cells of these rows alone (its K/V stays the conversation's for the windows that draft again)
        if (!use_mtp || !o.batch_mtp) continue;
        lamina::core::MtpDrafter* dm = &drafter(r.lane);
        const float* rows = ver.final_R_all() + (size_t) r.row0 * HCN;
        if (most < 1) {
            if (!dm->catch_up(lane_out.data() + r.row0, p_old, a + 1, rows, err)) {
                drive.join_adapt();
                report(err);
                return 1;
            }
            continue;
        }
        const int k =
            dm->draft({lane_out.data() + r.row0, p_old, a, most, ln.min_p, rows}, ln.drafts.data(), nullptr, err);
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
