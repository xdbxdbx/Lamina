// tests/kernels/cpu/pool_test.cpp - the expert pool's test.
//
// The pool's correctness claims are small and specific, so they are checked directly rather than through a
// timing number.  The jobs are native layers' (synthetic experts that ggml's quantizers made, through
// `run_split_multi_native` and `run_fused_native`), every output bitwise against the same kernels run serially:
//
//   1. THE SAME ANSWER AS SERIAL.  Every token's output must be bit-identical to running that expert serially.
//      A task is a range of rows the kernels compute independently, each expert's intermediate has its own buffer
//      and the activations are shared read-only, so there is no legitimate source of difference - "close enough"
//      here would be hiding a data race.
//   2. EVERY TASK RUNS EXACTLY ONCE.  Claiming is `head.fetch_add`, and an off-by-one in the bound is the
//      classic pool bug: it either drops a task or runs one twice.  Checked with sentinel-filled outputs, so a
//      dropped range of rows is visible as untouched values rather than as a slightly wrong number.
//   3. REPEATED BATCHES.  A pool that works once and hangs or corrupts on the second phase is the failure
//      mode the park protocol exists to prevent, so a layer is run many times in a row.
//   4. LAYERS SMALLER AND BIGGER THAN THE WORKER COUNT, because the tasks are cut by the threads and the experts
//      (one expert, the threads give or take one), and past `kMaxSplitMulti`, which runs in batches of it.
//   Q2_0 KERNELS' ROWS.  A Q2_0 layer as wide as those kernels take, its jobs carrying the Q2_0 kernels' activations
//      (expert_source's, for a Q2_0 pack): each token's output the same in an eight-token job as in a job of its
//      own, every value written - a token's rows never land in another's.
//   5. (--stress) SLEEPING AND LATE WORKERS.  Idle workers sleep after `kIdleSpin`; a phase opened while they
//      sleep is often finished by the host alone before they wake, and a worker that wakes then must not join it:
//      the host may already be writing the next phase.  500 batches a format (--iters N: more), with idle gaps
//      either side of `kIdleSpin` and one-expert batches after the long ones.
//   6. (--placement) WHERE THE THREADS GO.  place_threads on CPUs this PC lacks: one kind of core, a hybrid
//      Intel CPU (P-cores with SMT first, E-cores after), Arm's little cores before its big ones, and the first core
//      spared; the host on a core of the fastest class, every other core a worker's, none twice.
//   (--rate) THE POOL'S READS.  A layer's time on experts that fill no cache, Gemma 4's and Mistral 5 Nano's shapes,
//      by the experts a layer and the tokens an expert.
#include "ggml.h"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = lamina::kernels::cpu;

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/// No real output equals it, so a value never written stays visible.
const float kSentinel = -1.2345e33f;
/// The most tokens a job of these tests routes to one expert, and the tokens they draw from.
constexpr int kMaxTokens = 4, kTokens = 8;

std::vector<float> gauss_vec(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> g(0.0f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = g(rng);
    return v;
}

/// A layer's formats, widths and activation: Flash-Next's widths by default
struct Shape {
    ggml_type gu, dn;
    int n_embd = cpu::H, n_ff = cpu::FF;
    lamina::kernels::ExpertAct act = lamina::kernels::ExpertAct::swiglu;
};

/// A native layer's synthetic experts and the activations of `kTokens` random tokens in its formats; for a Q2_0
/// gate/up on the Q2_0 kernels, also in theirs (`q2acts`).
struct Layer {
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs, acts;
    std::vector<cpu::ActQ> q2acts;
};

/// `n_blobs` experts `n_ff` wide of ggml's quantizers on random weights (valid blocks), one thread each: the i-quant
/// ones are slow.
bool make_layer(const Shape& sh, int n_blobs, std::mt19937& rng, Layer& L, std::string& err) {
    const int n_embd = sh.n_embd, n_ff = sh.n_ff;
    const ggml_type gu = sh.gu, dn = sh.dn;
    if (!cpu::native_fmt((int) gu, (int) dn, n_embd, n_ff, L.f, err)) return false;
    const bool gate = sh.act != lamina::kernels::ExpertAct::relu2;
    if (!gate) L.f = cpu::ungated_fmt(L.f);
    L.f.act = sh.act;
    L.f.act_beta = gate ? 0.f : lamina::nemochonk::kReluClamp;
    L.blobs.assign((size_t) n_blobs, std::vector<uint8_t>(L.f.bytes));
    std::vector<std::thread> th;
    for (int b = 0; b < n_blobs; ++b)
        th.emplace_back([&L, gu, dn, b, n_ff, n_embd, gate, seed = rng()] {
            std::mt19937 r(seed);
            uint8_t* p = L.blobs[(size_t) b].data();
            const std::vector<float> w = gauss_vec(r, (size_t) n_ff * n_embd, 0.02f);
            if (gate) ggml_quantize_chunk(gu, w.data(), p, 0, n_ff, n_embd, nullptr);
            ggml_quantize_chunk(gu, gauss_vec(r, w.size(), 0.02f).data(), p + L.f.up_off, 0, n_ff, n_embd, nullptr);
            ggml_quantize_chunk(dn, gauss_vec(r, w.size(), 0.02f).data(), p + L.f.down_off, 0, n_embd, n_ff, nullptr);
        });
    for (auto& t : th) t.join();
    L.acts.assign((size_t) kTokens, std::vector<uint8_t>(cpu::kNativeActBytes));
    const bool q2 = cpu::q2_native_kernels((int) gu, n_embd);
    L.q2acts.resize(q2 ? (size_t) kTokens : 0);
    for (size_t t = 0; t < L.acts.size(); ++t) {
        const std::vector<float> x = gauss_vec(rng, (size_t) n_embd, 1.0f);
        cpu::native_quant_act(L.f, x.data(), L.acts[t].data());
        if (q2) cpu::act_quant_any(x.data(), n_embd, L.q2acts[t]);
    }
    return true;
}

/// A job's outputs: `kMaxTokens` rows of the widest layer's floats each.
constexpr size_t kRowFloats = cpu::kNativeEmbd, kJobFloats = (size_t) kMaxTokens * kRowFloats;

/// Job `j`: expert `b`'s blob for `nt` distinct tokens in random order, its outputs at `out` set to the sentinel.  It
/// carries the layer's native activations alone, as the qwen35 path's and Hy4-flash's jobs do (MissJobs).
void set_job(cpu::ExpertJobMulti& j, const Layer& L, int b, int nt, std::mt19937& rng, float* out) {
    j = cpu::ExpertJobMulti{};
    j.blob = L.blobs[(size_t) b].data();
    j.nt = nt;
    int tok[kTokens];
    std::iota(tok, tok + kTokens, 0);
    std::shuffle(tok, tok + kTokens, rng);
    for (int t = 0; t < nt; ++t) {
        j.nact[t] = L.acts[(size_t) tok[t]].data();
        j.out[t] = out + (size_t) t * kRowFloats;
    }
    std::fill(out, out + kJobFloats, kSentinel);
}

void clear_outputs(const cpu::ExpertJobMulti* jobs, int n) {
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < jobs[e].nt; ++t) std::fill(jobs[e].out[t], jobs[e].out[t] + kRowFloats, kSentinel);
}

/// Job `j`'s outputs as the pool computes them (pool.cpp: native_gu_part, native_quant_part, native_down_part), on
/// this thread with every row at once, into `ref` (`kJobFloats`).  The gate/up rows are ggml-cpu's: the jobs carry
/// no Q2_0 activations for the Q2_0 kernels.
void serial_expert(const cpu::NativeFmt& f, const cpu::ExpertJobMulti& j, float* ref) {
    std::vector<float> ff((size_t) j.nt * (size_t) f.n_ff);
    std::vector<uint8_t> hq((size_t) j.nt * cpu::kNativeHBytes);
    std::vector<cpu::ActQ> a2((size_t) j.nt);
    float* ffp[cpu::MAXT];
    float* rp[cpu::MAXT];
    const void* hqp[cpu::MAXT];
    const cpu::ActQ* a2p[cpu::MAXT];
    for (int t = 0; t < j.nt; ++t) {
        ffp[t] = ff.data() + (size_t) t * (size_t) f.n_ff;
        rp[t] = ref + (size_t) t * kRowFloats;
        hqp[t] = hq.data() + (size_t) t * cpu::kNativeHBytes;
        a2p[t] = &a2[(size_t) t];
    }
    cpu::native_gu_rows(f, j.blob, j.nact, j.nt, ffp, 0, (int) f.n_ff);
    const bool q2 = cpu::q2_native_kernels(f.d_type, f.n_ff);
    for (int t = 0; t < j.nt; ++t)
        if (q2) cpu::act_quant_any(ffp[t], (int) f.n_ff, a2[(size_t) t]);
        else cpu::native_quant_h(f, ffp[t], hq.data() + (size_t) t * cpu::kNativeHBytes);
    if (q2) cpu::q2_rows_any(j.blob + f.down_off, f.d_row, (int) (f.n_ff / cpu::QK), a2p, j.nt, rp, 0, (int) f.n_embd);
    else cpu::native_down_rows(f, j.blob, hqp, j.nt, rp, 0, (int) f.n_embd);
}

void serial_refs(const cpu::NativeFmt& f, const cpu::ExpertJobMulti* jobs, int n, std::vector<float>& refs) {
    refs.assign((size_t) n * kJobFloats, kSentinel);
    for (int e = 0; e < n; ++e) serial_expert(f, jobs[e], refs.data() + (size_t) e * kJobFloats);
}

/// Token outputs against the serial ones: those that differ by a bit, and of them those with a value never written.
struct Tally {
    long long outputs = 0, differ = 0, untouched = 0;
};

void compare(const cpu::NativeFmt& f, const cpu::ExpertJobMulti* jobs, int n, const std::vector<float>& refs,
             Tally& t) {
    const size_t width = (size_t) f.n_embd;
    for (int e = 0; e < n; ++e)
        for (int k = 0; k < jobs[e].nt; ++k) {
            const float* o = jobs[e].out[k];
            const float* r = refs.data() + (size_t) e * kJobFloats + (size_t) k * kRowFloats;
            ++t.outputs;
            // (the row alone written: the floats past a narrower layer's stay the sentinel)
            if (std::memcmp(o, r, sizeof(float) * kRowFloats) == 0) continue;
            ++t.differ;
            t.untouched += std::find(o, o + width, kSentinel) != o + width;
        }
}

void run_layer(cpu::ExpertPool& pool, const cpu::NativeFmt& f, cpu::ExpertJobMulti* jobs, int n, bool fused) {
    if (fused) pool.run_fused_native(f, jobs, n);
    else pool.run_split_multi_native(f, jobs, n);
}

const char* run_name(bool fused) { return fused ? "run_fused_native" : "run_split_multi_native"; }

// ---- 1-4: one layer, its repeats, its sizes; and its time

/// The selftest's layers, a token's ten routed experts each: an i-quant gate/up with Q2_0 down rows, a pair of the
/// IQ model files (the pool's Q2_0 down branch where the CPU runs the Q2_0 kernels, ggml-cpu's dot elsewhere); and a
/// Q2_0 gate/up, which the pool takes to ggml-cpu's dot here: the jobs carry no Q2_0 activations.
/// Then Gemma 4's experts (its QAT files' Q4_0, GELU) and Mistral 5 Nano's (MXFP4, ungated).
using lamina::kernels::ExpertAct;
constexpr Shape kGemma4{GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 2816, 704, ExpertAct::gelu};
constexpr Shape kNemoChonk{GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, 768, 4096, ExpertAct::relu2};
constexpr Shape kSelfLayers[] = {
    {GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_0}, {GGML_TYPE_Q2_0, GGML_TYPE_Q2_0}, kGemma4, kNemoChonk};
constexpr int kLayerExperts = 10;
constexpr int kRepeats = 200, kTimed = 20;
/// A median this many times the best: the machine was busy with something else.
constexpr double kContended = 1.5;

int report(const char* what, const Tally& t, const char* note) {
    std::printf("  %-44s %s (%lld of %lld outputs differ, %lld with values never written%s)\n", what,
                t.differ ? "*** NO ***" : "yes", t.differ, t.outputs, t.untouched, note);
    return t.differ ? 1 : 0;
}

/// The layer's time, best of `kTimed` (a best-of measures the pool; a mean over a contended machine measures the
/// contention), with the spread so a contended run is visible rather than read as a regression.
void time_layer(cpu::ExpertPool& pool, const Layer& L, cpu::ExpertJobMulti* jobs, bool fused) {
    std::vector<double> t;
    for (int r = 0; r < kTimed; ++r) {
        const double t0 = now_ms();
        run_layer(pool, L.f, jobs, kLayerExperts, fused);
        t.push_back(now_ms() - t0);
    }
    const double best = *std::min_element(t.begin(), t.end()), med = median(t);
    const double gbs = (double) kLayerExperts * (double) L.f.bytes / (best * 1e-3) / 1e9;
    std::printf("  %-44s %7.3f ms (%.1f GB/s), median %.3f ms\n", run_name(fused), best, gbs, med);
    if (med > kContended * best)
        std::printf("  *** the spread is over %.1fx: this machine was CONTENDED and the median is not a\n"
                    "      property of the pool.  Re-run on a quiet machine before quoting it. ***\n",
                    kContended);
}

int selftest_layer(cpu::ExpertPool& pool, const Layer& L, std::mt19937& rng, bool fused) {
    const int max_jobs = cpu::ExpertPool::kMaxSplitMulti + 1;
    std::vector<cpu::ExpertJobMulti> jobs((size_t) max_jobs);
    std::vector<float> out((size_t) max_jobs * kJobFloats), refs;
    auto setup = [&](int n) {
        for (int e = 0; e < n; ++e)
            set_job(jobs[(size_t) e], L, e % kLayerExperts, 1 + e % kMaxTokens, rng,
                    out.data() + (size_t) e * kJobFloats);
        serial_refs(L.f, jobs.data(), n, refs);
    };
    std::printf("\n  %s\n", run_name(fused));
    int bad = 0;
    // 1 + 2
    setup(kLayerExperts);
    run_layer(pool, L.f, jobs.data(), kLayerExperts, fused);
    Tally once;
    compare(L.f, jobs.data(), kLayerExperts, refs, once);
    bad += report("identical to the serial run", once, "");
    // 3
    Tally rep;
    for (int r = 0; r < kRepeats; ++r) {
        clear_outputs(jobs.data(), kLayerExperts);
        run_layer(pool, L.f, jobs.data(), kLayerExperts, fused);
        compare(L.f, jobs.data(), kLayerExperts, refs, rep);
    }
    bad += report("repeated layers stay identical", rep, ("; " + std::to_string(kRepeats) + " in a row").c_str());
    // 4
    const int w = pool.workers();
    std::vector<int> sizes = {1, 2, w - 1, w, w + 1, kLayerExperts, cpu::ExpertPool::kMaxSplitMulti, max_jobs};
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    Tally sz;
    std::string list;
    for (const int n : sizes) {
        if (n < 1) continue;
        setup(n);
        run_layer(pool, L.f, jobs.data(), n, fused);
        compare(L.f, jobs.data(), n, refs, sz);
        list += (list.empty() ? "; " : ", ") + std::to_string(n);
    }
    bad += report("layers of other sizes", sz, (list + " experts").c_str());
    return bad;
}

/// The Q2_0 kernels' gate/up rows (see the top): a layer as wide as they take, its one expert for every token
/// in one job, then for each token in a job of its own, through both runs.
int q2_kernel_rows(cpu::ExpertPool& pool, std::mt19937& rng) {
    std::printf("\n  Q2_0 / Q2_0 %d wide, the jobs carrying the Q2_0 kernels' activations\n", cpu::H);
    if (!cpu::q2_native_kernels(GGML_TYPE_Q2_0, cpu::H)) {
        std::printf("  %-44s skipped: this CPU runs ggml-cpu's Q2_0 dot\n", "each token as alone");
        return 0;
    }
    Layer L;
    std::string err;
    if (!make_layer({GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, cpu::H, cpu::H}, 1, rng, L, err)) {
        std::printf("  the layer: %s\n", err.c_str());
        return 1;
    }
    constexpr int kNt = cpu::MAXT;
    static_assert(kNt <= kTokens, "the layer's tokens");
    int bad = 0;
    for (const bool fused : {false, true}) {
        std::vector<float> grouped((size_t) kNt * cpu::H, kSentinel), alone((size_t) kNt * cpu::H, kSentinel);
        cpu::ExpertJobMulti jobs[kNt];
        jobs[0].blob = L.blobs[0].data();
        jobs[0].nt = kNt;
        for (int t = 0; t < kNt; ++t) {
            jobs[0].act[t] = &L.q2acts[(size_t) t];
            jobs[0].nact[t] = L.acts[(size_t) t].data();
            jobs[0].out[t] = grouped.data() + (size_t) t * cpu::H;
        }
        run_layer(pool, L.f, jobs, 1, fused);
        for (int t = 0; t < kNt; ++t) {
            jobs[t] = cpu::ExpertJobMulti{};
            jobs[t].blob = L.blobs[0].data();
            jobs[t].nt = 1;
            jobs[t].act[0] = &L.q2acts[(size_t) t];
            jobs[t].nact[0] = L.acts[(size_t) t].data();
            jobs[t].out[0] = alone.data() + (size_t) t * cpu::H;
        }
        run_layer(pool, L.f, jobs, kNt, fused);
        Tally same;
        for (int t = 0; t < kNt; ++t) {
            const float* g = grouped.data() + (size_t) t * cpu::H;
            const float* a = alone.data() + (size_t) t * cpu::H;
            ++same.outputs;
            const bool untouched =
                std::find(g, g + cpu::H, kSentinel) != g + cpu::H || std::find(a, a + cpu::H, kSentinel) != a + cpu::H;
            if (std::memcmp(g, a, sizeof(float) * cpu::H) == 0 && !untouched) continue;
            ++same.differ;
            same.untouched += untouched;
        }
        bad += report((std::string(run_name(fused)) + ": each token as alone").c_str(), same, "");
    }
    return bad;
}

int selftest() {
    std::mt19937 rng(99);
    cpu::ExpertPool pool;
    std::printf("  %-44s %d + the host thread\n", "workers", pool.workers());
    int bad = 0;
    std::vector<Layer> layers(std::size(kSelfLayers));
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& sl = kSelfLayers[i];
        std::string err;
        std::printf("\n  %s / %s, %d experts, 1-%d tokens each\n", ggml_type_name(sl.gu), ggml_type_name(sl.dn),
                    kLayerExperts, kMaxTokens);
        if (!make_layer(sl, kLayerExperts, rng, layers[i], err)) {
            std::printf("  the layer: %s\n", err.c_str());
            ++bad;
            continue;
        }
        for (const bool fused : {false, true}) bad += selftest_layer(pool, layers[i], rng, fused);
    }
    bad += q2_kernel_rows(pool, rng);

    // the first layer's time
    const Layer& L = layers[0];
    if (L.blobs.empty()) return bad;
    std::vector<cpu::ExpertJobMulti> jobs((size_t) kLayerExperts);
    std::vector<float> out((size_t) kLayerExperts * kJobFloats);
    for (int e = 0; e < kLayerExperts; ++e)
        set_job(jobs[(size_t) e], L, e, 1 + e % kMaxTokens, rng, out.data() + (size_t) e * kJobFloats);
    std::printf("\n  one %s / %s layer, best of %d:\n", ggml_type_name(kSelfLayers[0].gu),
                ggml_type_name(kSelfLayers[0].dn), kTimed);
    for (const bool fused : {false, true}) time_layer(pool, L, jobs.data(), fused);
    std::printf("\npool: %d failures\n", bad);
    return bad;
}

// ---- --rate

/// Layers of `experts` experts, `nt` tokens each, over `kRateBlobs` blobs in turn: more bytes than any cache holds
int rate() {
    constexpr int kMade = 8, kRateBlobs = 160, kLayers = 200;
    std::mt19937 rng(5);
    cpu::ExpertPool pool;
    std::printf("  %d threads\n", pool.threads());
    for (const Shape& sh : {kGemma4, kNemoChonk}) {
        Layer L;
        std::string err;
        if (!make_layer(sh, kMade, rng, L, err)) {
            std::printf("  the layer: %s\n", err.c_str());
            return 1;
        }
        std::printf("\n  %s, %d x %d, %.2f MB an expert\n", ggml_type_name(sh.gu), sh.n_embd, sh.n_ff,
                    (double) L.f.bytes / 1e6);
        for (int b = kMade; b < kRateBlobs; ++b) L.blobs.push_back(L.blobs[(size_t) (b % kMade)]);
        for (const int nt : {1, 2, 4})
            for (const int experts : {1, 2, 4, 8, 16}) {
                std::vector<cpu::ExpertJobMulti> jobs((size_t) experts);
                std::vector<float> out((size_t) experts * kJobFloats);
                std::vector<double> t;
                for (int l = 0, b = 0; l < kLayers; ++l) {
                    for (int e = 0; e < experts; ++e, b = (b + 1) % kRateBlobs)
                        set_job(jobs[(size_t) e], L, b, nt, rng, out.data() + (size_t) e * kJobFloats);
                    const double t0 = now_ms();
                    pool.run_native(L.f, jobs.data(), experts);
                    t.push_back(now_ms() - t0);
                }
                const double ms = median(t);
                std::printf("    %2d experts, %d tokens each: %6.3f ms (%5.1f GB/s)\n", experts, nt, ms,
                            (double) experts * (double) L.f.bytes / ms / 1e6);
            }
    }
    return 0;
}

// ---- 5: --stress

/// The pause before a batch: mostly none (generation's layers come back to back), sometimes up to 2 ms, and one
/// in 40 longer than `kIdleSpin`, so every worker is asleep when the batch is published.  True for a long one.
bool gap(std::mt19937& rng) {
    const unsigned r = rng() % 40;
    if (r == 0) {
        std::this_thread::sleep_for(cpu::ExpertPool::kIdleSpin + std::chrono::milliseconds(15));
        return true;
    }
    if (r < 5) {   // spun, not slept: the system's timer would stretch it (Windows: to 8 ms on average)
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(100 + rng() % 1900);
        while (std::chrono::steady_clock::now() < until) lamina::platform::cpu_relax();
    }
    return false;
}

struct StressStats {
    Tally t;
    long long batches = 0;
    int long_gaps = 0;
    std::vector<double> ms_spinning, ms_after_sleep;   // one-expert batches
};

void stress_report(const char* what, const StressStats& s, uint32_t sleeps) {
    std::printf("  %-38s %s (%lld of %lld outputs differ, %lld batches; %d long gaps, %u worker sleeps)\n", what,
                s.t.differ ? "*** NO ***" : "identical to serial", s.t.differ, s.t.outputs, s.batches, s.long_gaps,
                sleeps);
    std::printf("  %-38s %.3f ms while the workers wait awake, %.3f ms right after they slept (median)\n",
                "  a one-expert batch", median(s.ms_spinning), median(s.ms_after_sleep));
}

/// The distinct experts a stress format's batches draw from.
constexpr int kStressBlobs = 4;

/// One layer's experts in GGUF formats, split by rows, several tokens per expert: random batches of up to
/// `kMaxBatch` experts after random gaps.
StressStats stress_native(cpu::ExpertPool& pool, std::mt19937& rng, int iters, const Layer& L, bool fused) {
    constexpr int kMaxBatch = 12;
    StressStats s;
    std::vector<cpu::ExpertJobMulti> jobs((size_t) kMaxBatch);
    std::vector<float> out((size_t) kMaxBatch * kJobFloats), refs;
    for (int it = 0; it < iters; ++it) {
        const bool slept = gap(rng);
        s.long_gaps += slept;
        const bool tiny = slept ? rng() % 2 == 0 : rng() % 20 == 0;
        const int n = tiny ? 1 : 1 + (int) (rng() % kMaxBatch);
        for (int e = 0; e < n; ++e)
            set_job(jobs[(size_t) e], L, (int) (rng() % L.blobs.size()), tiny ? 1 : 1 + (int) (rng() % kMaxTokens), rng,
                    out.data() + (size_t) e * kJobFloats);
        const double t0 = now_ms();
        run_layer(pool, L.f, jobs.data(), n, fused);
        const double ms = now_ms() - t0;
        if (tiny) (slept ? s.ms_after_sleep : s.ms_spinning).push_back(ms);
        serial_refs(L.f, jobs.data(), n, refs);
        compare(L.f, jobs.data(), n, refs, s.t);
        ++s.batches;
    }
    return s;
}

int stress(int iters) {
    std::mt19937 rng(20260927);
    cpu::ExpertPool pool;
    std::printf("  %-38s %d + the host thread; parked they %s, and sleep after %lld ms without work\n", "workers",
                pool.workers(),
                *pool.park_wait() ? (std::string("spin, then wait in ") + pool.park_wait()).c_str() : "spin",
                (long long) cpu::ExpertPool::kIdleSpin.count());
    const struct {
        ggml_type gu, dn;
        const char* name;
    } fmts[] = {
        {GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, "Q4_K / Q5_1"},             // ggml-cpu's dot products
        {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, "IQ3_XXS / IQ4_NL"},   // + the AVX-512 i-quant kernel
    };
    int bad = 0;
    for (const auto& ft : fmts) {
        Layer L;
        std::string err;
        if (!make_layer({ft.gu, ft.dn}, kStressBlobs, rng, L, err)) {
            std::printf("  %s: %s\n", ft.name, err.c_str());
            ++bad;
            continue;
        }
        for (const bool fused : {false, true}) {
            const uint32_t z0 = pool.sleeps();
            const StressStats s = stress_native(pool, rng, iters, L, fused);
            const std::string what = std::string(fused ? "fused native phase, " : "native rows, ") + ft.name;
            stress_report(what.c_str(), s, pool.sleeps() - z0);
            bad += s.t.differ != 0 || s.long_gaps == 0 || pool.sleeps() == z0;
        }
    }
    std::printf("\npool stress: %d failures\n", bad);
    return bad ? 1 : 0;
}

int placement() {
    using cpu::place_threads;
    int bad = 0;
    auto check = [&](const char* what, const cpu::Placement& p, int host, std::vector<int> workers) {
        const bool ok = p.host == host && p.workers == workers;
        std::printf("  %-44s host %3d, %2zu workers: %s\n", what, p.host, p.workers.size(), ok ? "ok" : "WRONG");
        bad += ok ? 0 : 1;
    };
    // 8 cores of one kind, SMT pairs (0,1), (2,3), ...
    std::vector<std::vector<int>> one;
    for (int c = 0; c < 8; ++c) one.push_back({2 * c, 2 * c + 1});
    check("one kind: the last core", place_threads(one, std::vector<int>(8, 0), false), 14, {0, 2, 4, 6, 8, 10, 12});
    check("one kind, the first core spared", place_threads(one, std::vector<int>(8, 0), true), 14,
          {2, 4, 6, 8, 10, 12});
    // a Ryzen 7 9700X's preferred cores under Linux (one cpu_capacity, acpi_cppc/highest_perf within it): the last of
    // the best two
    std::vector<int> ranked;
    for (const int perf : {196, 176, 196, 181, 191, 186, 171, 166}) ranked.push_back(1024 * 65536 + perf);
    check("one kind, ranked: the last of the best", place_threads(one, ranked, false), 4, {0, 2, 6, 8, 10, 12, 14});
    // a 14900K's layout: 8 P-cores with SMT (processors 0-15, class 1), then 16 E-cores (16-31, class 0)
    std::vector<std::vector<int>> hybrid = one;
    std::vector<int> hc(8, 1);
    std::vector<int> hw = {0, 2, 4, 6, 8, 10, 12};
    for (int e = 16; e < 32; ++e) {
        hybrid.push_back({e});
        hc.push_back(0);
        hw.push_back(e);
    }
    check("hybrid: the last P-core, the E-cores work", place_threads(hybrid, hc, false), 14, hw);
    // Arm: 4 little cores (class 400) before 4 big ones (class 1024)
    std::vector<std::vector<int>> arm;
    for (int c = 0; c < 8; ++c) arm.push_back({c});
    check("big.LITTLE: the last big core", place_threads(arm, {400, 400, 400, 400, 1024, 1024, 1024, 1024}, false), 7,
          {0, 1, 2, 3, 4, 5, 6});
    // the big cores first, then the little ones
    check("big cores first: the last big one", place_threads(arm, {1024, 1024, 1024, 1024, 400, 400, 400, 400}, false),
          3, {0, 1, 2, 4, 5, 6, 7});
    check("one core: the host alone", place_threads({{0, 1}}, {0}, true), 0, {});
    // this machine's: the processors the process may run on (start /affinity, taskset) and no others
    const cpu::CorePlacement here(true);
    std::string list;
    for (const int w : here.workers()) list += (list.empty() ? "" : ",") + std::to_string(w);
    std::printf("  this machine (a second GPU's spare core): host %d, workers %s\n", here.host(), list.c_str());
    std::printf("\npool placement: %d failures\n", bad);
    return bad ? 1 : 0;
}

}   // namespace

int main(int argc, char** argv) {
    bool ok_line = false;
    int stress_iters = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") ok_line = true;
        else if (a == "--stress") stress_iters = 500;
        else if (a == "--placement") return placement();
        else if (a == "--rate") return rate();
        else if (a == "--iters" && i + 1 < argc) stress_iters = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: pool_test [--selftest]\n"
                                 "       pool_test --stress [--iters N]\n"
                                 "       pool_test --placement            (the threads' places on other CPUs)\n"
                                 "       pool_test --rate                 (a layer's time, its experts in RAM)\n");
            return 2;
        }
    }
    if (stress_iters > 0) return stress(stress_iters);
    if (selftest() != 0) return 1;
    if (ok_line) std::printf("pool_test OK\n");
    return 0;
}
