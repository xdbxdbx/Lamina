// src/core/verify.cpp - see include/lamina/core/verify.hpp.
#include "lamina/core/verify.hpp"
#if defined(_WIN32)
#include <intrin.h>
#endif

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/graph_capture.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cvec.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/gr.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_ple_postops.hpp"
#include "lamina/kernels/native_qsa.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/ple.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/shared_expert.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <tuple>

namespace lamina::core {
using namespace lamina::kernels;

namespace {

constexpr float EPS = lamina::core::kRmsEps;
static_assert(kTierListHeader == kListedHeader, "fetch_listed_rows reads the GPU tiers' list (GpuPlanSink::gpu2_list)");
using Clock = std::chrono::steady_clock;
enum : int {                // (prvalues: a duration's constructor binds them, as it did the literals)
    kLayerQueryUs = 2000,   // a wait asks the window's stream and the GPU tiers for a fault this often
    kLayerTimeoutS = 20,    // a layer not rung by then: kVerifyTimedOut
    kTailWaitMs = 5000,     // the last layer's GPU tier rows, and the head's input from the second GPU
    kPredictWaitMs = 50,    // the next layer's prediction, else the GPU tiers prefetch nothing for it
    kLateTimeMs = 50,       // the last layer's late GPU tier rows, timed (ms_late2) this long at most
};
// run() and commit() after a released window: its sequence state is lost, and what came in after the release (a late
// tier share's flag, a DMA's host function, the head's handoff count) would mislead the next window
constexpr const char* kReleased = "verify: a window failed before, and the sequence state is lost";
const bool g_dbg = std::getenv("LAMINA_VERIFY_DEBUG") != nullptr;

// LAMINA_HEAD_LISTS=0 (an A/B): a split head's sampled windows draw from its whole rows, not from its top_k lists
bool head_lists() {
    static const bool on = [] {
        const char* v = std::getenv("LAMINA_HEAD_LISTS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

/// The counts of a comma-separated list ("3,9"), as far as they parse
std::vector<uint64_t> counts_of(const char* list) {
    std::vector<uint64_t> out;
    for (const char* c = list; *c != '\0';) {
        char* e = nullptr;
        const unsigned long long n = std::strtoull(c, &e, 10);
        if (e == c) break;
        out.push_back(n);
        c = *e == ',' ? e + 1 : e;
    }
    return out;
}
#define VDBG(...)                                                                                                      \
    do {                                                                                                               \
        if (g_dbg) {                                                                                                   \
            std::fprintf(stderr, "verify dbg: " __VA_ARGS__);                                                          \
            std::fflush(stderr);                                                                                       \
        }                                                                                                              \
    } while (0)

// whether the window's kernels can read a layer's projections: each served natively
bool served(const FlashLayer& L, std::string& err) {
    const auto native = [&](const WeightRef* const& w) {
        if (w->native_data != nullptr) return true;
        err = "verify: " + L.name(w) + " is not served natively";
        return false;
    };
    const bool mixer = L.qsa ? native(L.q) && native(L.k) && native(L.v) && native(L.attn_out)
                             : native(L.qkv) && native(L.gate) && native(L.ssm_out);
    return mixer && native(L.sh_gate) && native(L.sh_up) && native(L.sh_down);
}

// whether a served projection reads its input as q8_1 rows (quant; MMVQ); a BF16 one reads the FP32 rows (MMVF)
bool reads_q8(const WeightRef* w) { return w->native_type != GgmlType::BF16; }

// --window-profile's stamps of a layer on the window's stream, each where the stage it names ends (kAtStart's: the gap
// since the layer before's last stamp); then the ends of the branches beside, from the ring on: the shared expert's,
// and each GPU tier's rows'
enum LayerStamp : int {
    kAtStart,
    kAtMixerRead,   // the mixer's HC read
    kAtMixer,
    kAtFfnRead,   // the FFN's HC read
    kAtRouter,    // the router, the ring and the hits
    kAtExpertInputs,
    kAtVramExperts,
    kAtPcieWait,   // the wait for the PCIe share's plan
    kAtPcieExperts,
    kAtCpuWait,    // the wait for the CPU's rows
    kAtTierWait,   // the wait for the GPU tiers' rows
    kAtCombine,    // the rows gathered and combined
    kAtHcWrite,    // the last HC write
    kAtShared,     // the shared expert's branch
    kAtTier,       // + t: GPU tier t's rows
};
constexpr int kLayerStamps = kAtShared;   // a layer's on the window's stream
constexpr int kStamps = kAtTier + kMaxGpuTiers;
// ... and the window's own (its row n_layers): its inputs and embeddings, the layers, the head, then one more stamp
enum WindowStamp : int { kAtInputs, kAtEmbedded, kAtLayers, kAtHead, kAtStampCost };

}   // namespace

// --window-profile: GPU timestamps between the stages of every layer of the windows of one token group, a table for
// each window size, rows [layer, then one for the window][stage], summed over the windows by mixer kind.
class Verifier::WindowProfile {
public:
    /// Every window size's stamps on the current device; false when they do not fit.
    bool alloc(int64_t n_layers) {
        n_layers_ = n_layers;
        return stamps_.alloc((size_t) (lamina::kernels::kVerifyMaxT + 1) * (size_t) (n_layers + 1) * kStamps *
                             sizeof(unsigned long long));
    }
    /// Where stamp `i` of row `row` (a layer, or n_layers: the window's own) of the T-token window's graph goes.
    unsigned long long* at(int T, int64_t row, int i) const {
        return (unsigned long long*) stamps_.get() + ((size_t) T * (size_t) (n_layers_ + 1) + (size_t) row) * kStamps +
               i;
    }
    /// The last T-token window's stamps, read back after its graph, into the sums.
    void add(int T, const ModelGeometry& g, int n_tiers);
    /// The table of the sums, per stage and mixer kind (stdout).
    void print(int n_tiers) const;

private:
    DeviceBuffer stamps_;
    int64_t n_layers_ = 0;
    std::vector<unsigned long long> h_stamps_;
    std::vector<double> ns_ = std::vector<double>(2 * kStamps, 0.0);   // [mixer kind (GDN, QSA)][stage], summed
    double window_ns_[4] = {};   // inputs + embeddings, head, whole window, stamp gap
    int64_t windows_ = 0, layers_[2] = {};
    static constexpr int kWaitBuckets = 7;   // the wait for the CPU's rows, by bucket (us)
    static constexpr double kWaitEdges[kWaitBuckets - 1] = {6, 8, 12, 20, 50, 100};
    int64_t wait_hist_[2][kWaitBuckets] = {};
};

void Verifier::WindowProfile::add(int T, const ModelGeometry& g, int n_tiers) {
    const int64_t NL = g.n_layers;
    h_stamps_.resize((size_t) (NL + 1) * kStamps);
    cudaMemcpy(h_stamps_.data(), at(T, 0, 0), h_stamps_.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    const unsigned long long* w = h_stamps_.data() + (size_t) NL * kStamps;
    for (int64_t l = 0; l < NL; ++l) {
        const unsigned long long* st = h_stamps_.data() + (size_t) l * kStamps;
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        const unsigned long long before = l == 0 ? w[kAtEmbedded] : (st - kStamps)[kAtHcWrite];
        ns_[(size_t) kind * kStamps + kAtStart] += (double) (st[kAtStart] - before);
        for (int i = 1; i < kLayerStamps; ++i) ns_[(size_t) kind * kStamps + i] += (double) (st[i] - st[i - 1]);
        // the shared expert's branch and the GPU tiers' rows', from the doorbell (they fork there) to their ends; a
        // branch that ended before the doorbell (a Q8_0 shared expert beside a rotation and a router) counts as none
        const auto after_ring = [&](unsigned long long end) {
            return end > st[kAtRouter] ? (double) (end - st[kAtRouter]) : 0.0;
        };
        ns_[(size_t) kind * kStamps + kAtShared] += after_ring(st[kAtShared]);
        for (int t = 0; t < n_tiers; ++t) ns_[(size_t) kind * kStamps + kAtTier + t] += after_ring(st[kAtTier + t]);
        {   // the wait for the CPU's rows, by bucket
            const double us = (double) (st[kAtCpuWait] - st[kAtPcieExperts]) / 1e3;
            int b = 0;
            while (b < kWaitBuckets - 1 && us >= kWaitEdges[b]) ++b;
            ++wait_hist_[kind][b];
        }
        ++layers_[kind];
    }
    window_ns_[0] += (double) (w[kAtEmbedded] - w[kAtInputs]);
    window_ns_[1] += (double) (w[kAtHead] - w[kAtLayers]);
    window_ns_[2] += (double) (w[kAtHead] - w[kAtInputs]);
    window_ns_[3] += (double) (w[kAtStampCost] - w[kAtHead]);
    ++windows_;
}

void Verifier::WindowProfile::print(int n_tiers) const {
    if (windows_ == 0) return;
    static const char* const names[] = {"stamp gap",
                                        "HC read, mixer",
                                        "mixer",
                                        "HC read, FFN",
                                        "router, ring, hits",
                                        "expert inputs",
                                        "VRAM experts",
                                        "wait for PCIe plan",
                                        "PCIe experts",
                                        "wait for CPU",
                                        "wait for GPU tiers",
                                        "rows + combine",
                                        "last HC write",
                                        "shared expert, beside",
                                        "2nd GPU rows, beside",
                                        "3rd GPU rows, beside",
                                        "4th GPU rows, beside"};
    static_assert(std::size(names) == kStamps, "a name a stamp");
    const double nw = (double) windows_;
    std::printf("%-24s GPU time over %lld windows, ms per window: inputs %.3f, head %.3f, whole window %.3f; "
                "one stamp %.2f us (each stage below includes one; the branches \"beside\" run from the ring beside "
                "the six before \"rows + combine\")\n",
                "window profile", (long long) windows_, window_ns_[0] / nw / 1e6, window_ns_[1] / nw / 1e6,
                window_ns_[2] / nw / 1e6, window_ns_[3] / nw / 1e3);
    std::printf("  %-22s %12s %12s %14s\n", "stage", "GDN us/layer", "QSA us/layer", "ms per window");
    for (int i = 0; i < kAtTier + n_tiers; ++i) {
        const double a = ns_[(size_t) i], b = ns_[(size_t) kStamps + i];
        std::printf("  %-22s %12.1f %12.1f %14.3f\n", names[i], layers_[0] ? a / (double) layers_[0] / 1e3 : 0.0,
                    layers_[1] ? b / (double) layers_[1] / 1e3 : 0.0, (a + b) / nw / 1e6);
    }
    std::printf("  %-22s", "wait for CPU, layers");
    for (int b = 0; b < kWaitBuckets; ++b) {
        const double f = 100.0 * (double) (wait_hist_[0][b] + wait_hist_[1][b]) /
                         (double) std::max<int64_t>(1, layers_[0] + layers_[1]);
        if (b < kWaitBuckets - 1) std::printf(" <%.0f us %.0f%%,", kWaitEdges[b], f);
        else std::printf(" more %.0f%%\n", f);
    }
}

Verifier::Verifier() = default;

Verifier::~Verifier() {
    // the last graphs and the missed experts' copies done before the owners give back what they hold
    if (cs_) cudaStreamSynchronize(cs_);
    if (copy_) cudaStreamSynchronize(copy_);
}

int Verifier::nonfinite(int T) {
    if (!nan_guard_) return -1;
    ++guard_calls_;
    if (std::find(nan_inject_.begin(), nan_inject_.end(), guard_calls_) != nan_inject_.end()) return 0;
    for (int t = 0; t < T; ++t)
        if (((volatile const uint32_t*) io_.bad.h)[t] != 0 ||
            (shead_ != nullptr && ((volatile const uint32_t*) shead_->nonfinite())[t] != 0))
            return t;
    return -1;
}

Verifier::WindowDims::WindowDims(const ModelGeometry& g, int max_t)
    : N(g.n_embd), HC(g.hc), K(g.n_expert_used), NE(g.n_expert), C(g.ssm_conv_channels), ZV(g.ssm_value_dim),
      HV(g.ssm_v_heads), HK(g.ssm_k_heads), NH(g.n_head), HD(g.head_dim), NKV(g.n_head_kv), IQ(g.idx_q_heads),
      ID(g.idx_key_dim), MT(max_t), HS((int64_t) NG_HIST * g.hc_dim()), s(qsa_shapes(g)), TS((s.idx_block - 1) * ID),
      SH(compiled_shape(g)) {}

bool Verifier::init(const WeightTable& wt, const NativeEmbed& embed, const ModelGeometry& g, SessionState& ss,
                    const VerifyHits& hits, const NativeHead* head, int max_t, std::string& err) {
    if (const char* v = std::getenv("LAMINA_NAN_GUARD")) nan_guard_ = !(v[0] == '0' && v[1] == '\0');
    if (const char* v = std::getenv("LAMINA_NAN_INJECT")) nan_inject_ = counts_of(v);
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    sess_.assign(1, &ss);
    mrope_.assign(1, nullptr);
    hits_ = hits;
    embed_ = &embed;
    head_ = head;
    max_t_ = max_t;
    if (!check(err) || !bind_layers(err) || !bind_head(err)) return false;
    d_ = WindowDims(g, max_t);
    cap_ = lamina::kernels::qsa_max_selection_width(d_.s);
    max_blocks_ = ss.qsa_states[0].max_cells / d_.s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) lamina::kernels::qsa_decode_attn_scratch_floats(cap_, d_.s);
    return map_staging(err) && make_streams(err) && make_arena(err) && upload_tables(err);
}

// what the window needs: a size the kernels take, the profile-filled VRAM tier, a geometry the kernels are compiled for
bool Verifier::check(std::string& err) const {
    const ModelGeometry& g = *g_;
    static_assert(lamina::kernels::kVerifyMaxT <= lamina::kernels::cpu::MAXT, "the CPU's experts take a whole window");
    static_assert(lamina::kernels::kVerifyMaxT <= lamina::kernels::PleTable::kAheadSlots,
                  "a window's PLE rows read ahead, a token a slot");
    if (max_t_ < 2 || max_t_ > lamina::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(lamina::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits_.res == nullptr || hits_.cache_base == nullptr || hits_.blob <= 0 || hits_.slots <= 0 ||
        hits_.layout == nullptr) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)";
        return false;
    }
    if (!lamina::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss_->k != g.n_expert_used ||
        compiled_shape(g) < 0) {
        err = "verify: a geometry the kernels are not compiled for";
        return false;
    }
    return true;
}

// each layer's tensors, bound once, in the forms the window reads: its projections served, and the rows the pool takes
// of its experts' input
bool Verifier::bind_layers(std::string& err) {
    const ModelGeometry& g = *g_;
    const auto n = (size_t) g.n_layers;
    layers_.assign(n, {});
    xk_layer_.assign(n, 0);
    x1_layer_.assign(n, 0);
    for (size_t l = 0; l < n; ++l) {
        if (!bind_flash_layer(*wt_, g, (int64_t) l, layers_[l], err) || !served(layers_[l], err)) return false;
        xk_layer_[l] = pool_takes_q8k(hits_.layout->fmt[l]);
        x1_layer_[l] = pool_takes_q8_1(hits_.layout->fmt[l]);
        // the window rotates a Hadamard-folded layer's input into its q8_1 rows alone (the pack folds the trellis
        // formats, which take those): a layer whose experts took Q8_K rows of it would get unrotated ones
        if (xk_layer_[l] && x1_layer_[l]) {
            err = "verify: layer " + std::to_string(l) +
                  "'s experts take Q8_K rows of a Hadamard-rotated input, which the window does not write";
            return false;
        }
    }
    return true;
}

// the head every window ends with: its rows here (the vocabulary, or a split head's first part) and its final mixer's
// weights in the forms the hyper-connection read takes
bool Verifier::bind_head(std::string& err) {
    const WeightRef* wo = wt_->find("output.weight");
    if (wo == nullptr) {
        err = "verify: output.weight is missing";
        return false;
    }
    n_vocab_ = wo->ne1;
    if (head_ == nullptr || !head_->loaded()) {
        err = "verify: the model's head is not loaded";
        return false;
    }
    head_rows_ = head_->rows();
    if (head_rows_ != n_vocab_ && (shead_ == nullptr || shead_->split() != head_rows_)) {
        err = "verify: the head holds part of the vocabulary without its other part";
        return false;
    }
    head_hc_ = HcWeights{wt_->find("output_hc_norm.weight"), wt_->find("output_hc_down.weight"),
                         wt_->find("output_hc_up.weight"), nullptr};
    if (head_hc_.norm == nullptr || head_hc_.down == nullptr || head_hc_.up == nullptr) {
        err = "verify: an output_hc_* weight is missing";
        return false;
    }
    if (head_hc_.norm->kind != WeightKind::F32 || head_hc_.down->kind != WeightKind::Bf16 ||
        head_hc_.up->kind != WeightKind::Bf16) {
        err = "verify: the output_hc_* weights have the wrong engine forms";
        return false;
    }
    return true;
}

// mapped staging: what the host and the window's graphs exchange (portable where the GPU tiers write: their rows and
// flags), the PCIe share's plan blocks (PlanLayout, a token group's each) and the residency snapshot (rounded up to
// whole 16-byte copies); the PCIe share's sink over them
bool Verifier::map_staging(std::string& err) {
    const WindowDims& d = d_;
    const int64_t NL = g_->n_layers;
    list2_stride_ = (kTierListHeader + d.MT * d.K + 3) & ~3ll;
    xk_stride_ = ((d.N / 256) * kQ8KBytes + 15) & ~15ll;
    plan_i32_ = lamina::kernels::PlanLayout{d.MT * d.K}.words();
    plan_stride_ = plan_i32_ + 16;
    res_words_ = (NL * d.NE + 3) & ~3ll;
    const unsigned portable = cudaHostAllocMapped | cudaHostAllocPortable;
    bool ok = true;
    const auto map = [&ok](auto& m, int64_t bytes, unsigned flags = cudaHostAllocMapped) {
        ok = ok && m.alloc((size_t) bytes, flags);
    };
    map(io_.tok, d.MT * 4);
    map(io_.step, d.MT * lamina::kernels::kStepCount * 4);
    map(io_.pos, d.MT * d.NH * 4);
    map(io_.commit, (2 + d.MT) * 4 + 16);
    map(io_.ple, d.MT * d.N * 4);
    map(io_.out, d.MT * 4 + 16);
    map(io_.val, d.MT * 4 + 16);
    map(io_.bad, d.MT * 4 + 16);
    map(io_.x, d.MT * d.N * 4);
    map(io_.ids, d.MT * d.K * 4);
    map(io_.w, d.MT * d.K * 4);
    for (Mapped<uint32_t>* f : {&io_.seq, &io_.flag, &io_.flagA, &io_.flagB, &io_.pseq, &io_.pleflag})
        map(*f, kFlagWords * 4);
    map(io_.ymiss, d.MT * d.K * d.N * 4, portable);
    map(io_.flag2, 2 * kMaxGpuTiers * kFlagWords * 4, portable);
    map(io_.list2, 2 * list2_stride_ * 4);
    map(io_.xk, d.MT * xk_stride_);
    map(io_.xq1, d.MT * (d.N / 32) * kQ8_1Bytes);
    map(io_.pids, 2 * d.MT * d.K * 4);
    map(io_.pw, 2 * d.MT * d.K * 4);
    map(io_.rows, d.MT * d.HC * d.N * 4);
    map(io_.plan, plan_i32_ * 4 * 2 + 64);
    map(io_.res, res_words_ * 4);
    if (!ok) {
        err = "verify: mapped staging allocation failed";
        return false;
    }
    std::memcpy(io_.res.h, hits_.res, (size_t) (NL * d.NE) * sizeof(int32_t));
    sink_.cap = d.MT * d.K;
    sink_.publish = &Verifier::publish_plan;
    sink_.fetch = &Verifier::fetch_dma;
    sink_.ctx = this;
    return true;
}

// the window's streams, then its events
bool Verifier::make_streams(std::string& err) {
    const auto make_stream = [&err](Stream& st) {
        if (st.create(cudaStreamNonBlocking)) return true;
        err = "verify: stream create failed";
        return false;
    };
    const auto make_event = [&err](Event& ev) {
        if (ev.create(cudaEventDisableTiming)) return true;
        err = "verify: event create failed";
        return false;
    };
    for (Stream* st : {&copy_, &cs_, &side_, &shs_, &ples_, &cps_, &kst_, &sgs_})
        if (!make_stream(*st)) return false;
    for (Stream& st : g2s_)
        if (!make_stream(st)) return false;
    for (Event* ev :
         {&plefork_, &plejoin_, &kjoin_, &iproj_, &sgjoin_, &cpfork_, &cpjoin_[0], &cpjoin_[1], &efork_,     &rdone_,
          &g2fork_,  &join_,    &bfork_, &bjoin_, &pfork_,  &pjoin_,  &shfork_,    &shjoin_,    &res_ready_, &done_})
        if (!make_event(*ev)) return false;
    for (auto& per_group : g2join_)
        for (Event& ev : per_group)
            if (!make_event(ev)) return false;
    return true;
}

// the device arena: carve's sequence counted, allocated and cleared (grs_ and the counters start from zero), then
// carved; the exact hits' Q8_K rows an allocation of their own; the first token group's plan block and staging (each
// ring sets its group's)
bool Verifier::make_arena(std::string& err) {
    Bump count;
    carve(count);
    if (!arena_.alloc(count.used)) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    if (cudaMemset(arena_.get(), 0, count.used) != cudaSuccess) {
        err = "verify: the device arena could not be cleared";
        return false;
    }
    Bump real;
    real.base = (uint8_t*) arena_.get();
    carve(real);
    const auto& fmts = hits_.layout->fmt;   // --expert-math exact: the hits' Q8_K rows
    if (std::any_of(fmts.begin(), fmts.end(), [](const auto& f) { return f.exact; }) &&
        !xk_dev_.alloc((size_t) d_.MT * (size_t) (d_.N / 256) * kQ8KBytes)) {
        err = "verify: the exact hits' Q8_K rows do not fit";
        return false;
    }
    set_plan_slot(0);
    std::fprintf(stderr, "lamina verify: window up to %d tokens, %.1f MiB of device buffers\n", max_t_,
                 (double) count.used / kMiB);
    return true;
}

// the device arena's buffers in their order (make_arena counts them, then carves them), rows of the largest window
void Verifier::carve(Bump& b) {
    const WindowDims& d = d_;
    const ModelGeometry& g = *g_;
    const auto T = (uint64_t) d.MT, nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const int max_in = (int) std::max({d.N, d.ZV, d.NH * d.HD});
    tok_ = b.take<int32_t>(T);
    step_ = b.take<int32_t>(T * lamina::kernels::kStepCount);
    pos_ = b.take<int32_t>(T * d.NH);
    commit_ = b.take<int32_t>(2 + T);
    ple_ = b.take<float>(T * d.N);
    emb_ = b.take<float>(T * d.N);
    R_ = b.take<float>(T * d.HC * d.N);
    mixed_ = b.take<float>(T * d.N);
    bo_ = b.take<float>(T * d.N);
    inj_ = b.take<float>(T * d.HC);
    inj2_ = b.take<float>(T * d.HC);
    lo_ = b.take<float>(T * g.hc_lr);
    rs_ = b.take<float>(T * d.HC);
    grs_ = (float*) b.take<uint8_t>(lamina::kernels::fused_gr_scratch_bytes());
    xq_ = b.take<uint8_t>(lamina::kernels::native_q8_1_bytes(max_in, (int) T));
    xil_ = b.take<uint8_t>(lamina::kernels::native_q8_1_il_bytes(max_in, (int) T));
    qkv_L_ = b.take<float>(nG * T * d.C);
    h_L_ = b.take<float>(nG * T * d.C);
    gate_L_ = b.take<float>(nG * T * d.HV);
    beta_L_ = b.take<float>(nG * T * d.HV);
    z_ = b.take<float>(T * d.ZV);
    y_ = b.take<float>(T * d.ZV);
    qfull_ = b.take<float>(T * d.NH * 2 * d.HD);
    qcur_ = b.take<float>(T * d.NH * d.HD);
    kcur_ = b.take<float>(T * d.NKV * d.HD);
    vcur_ = b.take<float>(T * d.NKV * d.HD);
    idx_raw_L_ = b.take<float>(nQ * T * d.ID);
    qidx_ = b.take<float>(T * d.IQ * d.ID);
    scores_ = b.take<float>(T * (uint64_t) max_blocks_);
    sel_ = b.take<int32_t>(T * (uint64_t) cap_);
    attn32_ = b.take<float>(T * d.NH * d.HD);
    attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
    tail_snap_ = b.take<float>(nQ * d.TS);
    logits_ = b.take<float>(T * d.NE);
    w_ = b.take<float>(T * d.K);
    ids_ = b.take<int32_t>(T * d.K);
    plogits_ = b.take<float>(2 * T * d.NE);
    pw_ = b.take<float>(T * d.K);
    pids_ = b.take<int32_t>(T * d.K);
    pmixed_ = b.take<float>(T * d.N);
    gate_ema_ = b.take<float>((uint64_t) g.n_layers * d.HC * d.N);
    pbias_ = b.take<float>((uint64_t) g.n_layers * d.NE);
    shared_ = b.take<float>(T * d.N);
    hit_out_ = b.take<float>(T * d.K * d.N);
    list2_ = b.take<int32_t>(2 * (uint64_t) list2_stride_);
    ring_count_ = b.take<unsigned>(2);
    plan_ = b.take<int32_t>(2 * (uint64_t) plan_stride_);
    dplan_ = b.take<int32_t>(2 * (uint64_t) plan_stride_);
    res_ = b.take<int32_t>((uint64_t) res_words_);
    slot_ptr_ = b.take<unsigned long long>((uint64_t) hits_.slots);
    if (stages_pcie()) staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * hits_.layout->max_blob);
    nat_xq_ = b.take<uint8_t>(T * (d.N / 32) * kQ8_1Bytes);
    const lamina::kernels::cpu::HadamardSpec& had = hits_.layout->rotation();
    const bool rotated = had.any();
    hit_scratch_ = b.take<uint8_t>(lamina::kernels::native_expert_scratch_bytes((int64_t) (T * d.K), g.n_ff, rotated));
    if (rotated) {
        xr_ = b.take<float>(T * d.N);
        had_sx_ = had.signs_of((int) d.N) != nullptr ? b.take<float>((uint64_t) d.N) : nullptr;
        had_sh_ = had.signs_of((int) g.n_ff) != nullptr ? b.take<float>((uint64_t) g.n_ff) : nullptr;
    }
    head_mixed_ = b.take<float>(T * d.N);
    sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff_shexp);   // the shared expert's width
    sh_up_ = b.take<float>(T * (uint64_t) g.n_ff_shexp);
    sh_g_ = b.take<float>(T + 4);
    head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
    arg_scratch_ = b.take<uint8_t>(lamina::kernels::argmax_rows_scratch_bytes((int) T));
    if (const size_t sb = sample_tokens_scratch_bytes((int) T, (int) n_vocab_); sb > 0)
        sample_scratch_ = b.take<uint8_t>(sb);
    if (shead_ != nullptr) head_full_ = b.take<float>(T * (uint64_t) n_vocab_);
    one_ = b.take<int32_t>(4);
    hist_snap_ = b.take<float>(T * d.HS);
    ple_key_ = b.take<float>(T * d.HC * d.N);
    ple_val_ = b.take<float>(T * d.N);
    ple_nkey_ = b.take<float>(T * d.HC * d.N);
    ple_norm_ = b.take<float>(T * d.HC * d.N);
    ple_gated_ = b.take<float>(T * d.HC * d.N);
    ple_gate_ = b.take<float>(T * d.HC);
}

// what the window starts from: the device {1} a one-token window commits with, the gates' running averages at a gate's
// middle, each VRAM slot's address, the rotated experts' sign vectors (hadamard.hpp)
bool Verifier::upload_tables(std::string& err) {
    const auto upload = [&err](void* dst, const void* src, size_t bytes, const char* what) {
        if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess) return true;
        err = std::string("verify: ") + what + " could not be set";
        return false;
    };
    const int32_t one = 1;
    const std::vector<float> half((size_t) (g_->n_layers * d_.HC * d_.N), 0.5f);
    std::vector<unsigned long long> slots((size_t) hits_.slots);
    for (int64_t i = 0; i < hits_.slots; ++i)
        slots[(size_t) i] = (unsigned long long) (hits_.cache_base + (hits_.slot_off != nullptr
                                                                          ? hits_.slot_off[i]
                                                                          : (uint64_t) i * (uint64_t) hits_.blob));
    if (!upload(one_, &one, sizeof one, "the one-token window's count") ||
        !upload(gate_ema_, half.data(), half.size() * sizeof(float), "the gates' averages") ||
        !upload(slot_ptr_, slots.data(), slots.size() * sizeof(unsigned long long), "the slot table"))
        return false;
    const lamina::kernels::cpu::HadamardSpec& had = hits_.layout->rotation();
    for (const auto& [dst, width] : {std::pair<float*, int64_t>{had_sx_, d_.N}, {had_sh_, g_->n_ff}})
        if (dst != nullptr &&
            !upload(dst, had.signs_of((int) width), (size_t) width * sizeof(float), "the experts' sign vectors"))
            return false;
    return true;
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The split window: with two token groups (token_groups) the window's tokens are cut into A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
//
// The window's graph is the capturing thread's sequence of calls, each stream's in the order they are made: events
// are recorded again every layer and each wait takes the latest record, every branch joins the main stream before
// the capture ends, and nothing inside allocates or synchronizes.  WindowRecorder makes them for one window size
// (capture): its methods are the window's steps, record() calls them in order.
class Verifier::WindowRecorder : WindowDims {   // the window's widths as its own (init's)
public:
    /// `lanes`: a lane window's groups (run_lanes), whose sequence state each lane's session holds; null: the
    /// verifier's own session's window
    WindowRecorder(Verifier& owner, int window, cudaStream_t stream, std::string& error,
                   const std::vector<LaneRows>* lanes = nullptr);
    /// The window's calls in their order; false, with `err` set, at the first that fails.
    bool record();

private:
    float* Rt(int t) const { return ver.R_ + (size_t) t * HC * N; }
    // a control vector after layer l's FFN write (core/control_vector.hpp): its kernel applies the write itself
    const float* cvec(int64_t l) const;
    // --window-profile: row l < n_layers holds layer l's stages, row n_layers the window's own stamps
    void stamp(int64_t row, int i, cudaStream_t st) const;
    // the window's branches: `mark` records what `from` has queued so far, `wait` makes a stream (the main one unless
    // named) wait for a mark, `fork` starts `to` from the main stream's work so far
    bool mark(cudaStream_t from, cudaEvent_t ev);
    bool wait(cudaStream_t on, cudaEvent_t ev);
    bool wait(cudaEvent_t ev) { return wait(cs, ev); }
    bool fork(cudaStream_t to, cudaEvent_t ev) { return mark(cs, ev) && wait(to, ev); }
    // set_predict: this layer's FFN read also estimates the next layer's FFN input (that layer's read of this state,
    // its gates their running average over the windows), and on a side branch forked after the read the next layer's
    // router runs on it with that layer's logit bias.  When learning, the FFN read of a layer the previous one
    // predicts keeps its gates' average, and the layer corrects its bias by its own logits on that branch.
    bool predicts(int64_t l) const { return ver.predicts(l, G); }
    bool corrects(int64_t l) const { return ver.learn_ && l > 0 && predicts(l - 1); }
    bool branches(int64_t l) const { return predicts(l) || corrects(l); }

    // the window's steps
    bool inputs();
    bool ple_branch();
    void embeddings();
    bool shared(int64_t l, int grp);
    bool pre(int64_t l, int grp);   // a layer of a token group up to the ring
    // pre's: the HC read of a half (the weights of the mixer's, or of the FFN's), the group's projections, layer 1's
    // PLE block, the mixer, the router (its doorbell and the VRAM tier's hits), the branches beside the experts
    void hc_read(int grp, const HcWeights& w, bool apply, float* inj_prev, float* inj_out, float* gate_ema,
                 const float* est_norm, const float* est_gates);
    void quant(const float* x, int64_t n_in, int n);
    void mm(int type, const void* w, float* y, int64_t n_in, int64_t n_out, int n, cudaStream_t ps);
    void proj(const WeightRef* w, const float* x, float* y, int64_t n_in, int64_t n_out, int n, cudaStream_t ps);
    bool ple_block(int grp, bool pending);
    bool gdn(const FlashLayer& L, int grp, float* xm);
    bool qsa(const FlashLayer& L, int grp, float* xm);
    bool router(const FlashLayer& L, int grp, float* xm);
    // a lane window's (lanes_): the stateful steps per lane, over its rows
    bool ple_block_lanes(bool pending);
    // the attention of `n` queries from row `t0` over `st`'s cells: one launch, or with set_exact_rows one a query
    void attend(const QsaState& st, int t0, int n);
    bool gdn_lanes(const FlashLayer& L, float* xm);
    bool qsa_lanes(const FlashLayer& L, float* xm);
    bool ring_branches(int64_t l, int grp);
    bool post(int64_t l, int grp);   // its experts and the combine
    void head();

    Verifier& ver;
    const ModelGeometry& g;
    SessionState& ss;
    const int T;
    const cudaStream_t cs;
    std::string& err;
    const GrShapes hc_shape;
    const bool ple_on;
    const TokenGroups tg;   // the window's token groups (G of them: 2 in a split window)
    const int G;
    // the PLE block's key and value projections read only the window's PLE rows: on a branch from the window's start,
    // beside layer 0 (from jesdga95/basalt 2ad5813), for every token at once (each row's bits as in its own call);
    // layer 1 joins it
    const bool ple_beside;
    const bool beside;   // the shared expert on a branch of its own (a window of one token group: shared())
    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx, qsa_idx;
    const std::vector<LaneRows>* lanes_;
    SessionState& lane(const LaneRows& r) const { return *ver.sess_[(size_t) r.lane]; }
    const int32_t* table(const LaneRows& r) const { return ver.mrope_[(size_t) r.lane]; }
};

Verifier::WindowRecorder::WindowRecorder(Verifier& owner, int window, cudaStream_t stream, std::string& error,
                                         const std::vector<LaneRows>* lanes)
    : WindowDims(owner.d_), ver(owner), g(*owner.g_), ss(*owner.ss_), T(window), cs(stream), err(error),
      hc_shape{g.n_embd, g.hc}, ple_on(ss.ple.ready()), tg(owner.token_groups(window, lanes != nullptr)), G(tg.n),
      ple_beside(ple_on && ss.ple.w.key_bf16 != nullptr), beside(G == 1), gdn_idx((size_t) g.n_layers, -1),
      qsa_idx((size_t) g.n_layers, -1), lanes_(lanes) {
    int64_t qi = 0, gi = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
        else gdn_idx[(size_t) l] = gi++;
    }
}

const float* Verifier::WindowRecorder::cvec(int64_t l) const {
    const WeightRef* w = ver.layers_[(size_t) l].cvec;
    return w != nullptr ? (const float*) w->data : nullptr;
}

void Verifier::WindowRecorder::stamp(int64_t row, int i, cudaStream_t st) const {
    if (ver.prof_ != nullptr && G == 1) gpu_stamp(ver.prof_->at(T, row, i), st);
}

bool Verifier::WindowRecorder::mark(cudaStream_t from, cudaEvent_t ev) {
    const cudaError_t e = cudaEventRecord(ev, from);
    if (e == cudaSuccess) return true;
    err = std::string("verify: a branch point could not be recorded: ") + cudaGetErrorString(e);
    return false;
}

bool Verifier::WindowRecorder::wait(cudaStream_t on, cudaEvent_t ev) {
    const cudaError_t e = cudaStreamWaitEvent(on, ev, 0);
    if (e == cudaSuccess) return true;
    err = std::string("verify: a stream could not wait for a branch point: ") + cudaGetErrorString(e);
    return false;
}

// ---- the window's inputs, from mapped staging; the residency snapshot on the shared expert's branch (the first
// hit plan waits for it)
bool Verifier::WindowRecorder::inputs() {
    const MappedCopy in[3] = {{ver.tok_, ver.io_.tok.d, T},
                              {ver.step_, ver.io_.step.d, (int64_t) T * kStepCount},
                              {ver.pos_, ver.io_.pos.d, (int64_t) T * NH}};
    copy_from_mapped_multi(in, 3, cs);
    if (!fork(ver.shs_, ver.shfork_)) return false;
    copy_from_mapped(ver.res_, ver.io_.res.d, ver.res_words_, ver.shs_);
    return mark(ver.shs_, ver.res_ready_);
}

bool Verifier::WindowRecorder::ple_branch() {
    if (ple_beside) {
        if (!fork(ver.ples_, ver.plefork_)) return false;
        wait_flag_ge(ver.io_.pleflag.d, 1, ver.ples_);   // the host reads the rows while layer 0 runs
        copy_from_mapped(ver.ple_, ver.io_.ple.d, (int64_t) T * N, ver.ples_);
        bf16_gemv_fp32_mmvf_multi(ver.ple_, ss.ple.w.key_bf16, ver.ple_key_, N, HC * N, T, ver.ples_);
        bf16_gemv_fp32_mmvf_multi(ver.ple_, ss.ple.w.value_bf16, ver.ple_val_, N, N, T, ver.ples_);
        if (!mark(ver.ples_, ver.plejoin_)) return false;
    }
    return true;
}

// ---- the embeddings, broadcast to the hc streams
void Verifier::WindowRecorder::embeddings() {
    ver.embed_->gather_dev(ver.tok_, T, ver.emb_, cs);   // the GGUF-form table
    broadcast_streams(ver.emb_, ver.R_, N, (int) HC, T, cs);
}

// the shared expert: in a window of one token group on a branch of its own forked after the FFN read (`efork_`),
// beside the router and the routed experts (joined before the combine); in a split window inline.  It ends with
// its down projection: the combine applies its scalar gate, whose logits come from a branch of their own.
bool Verifier::WindowRecorder::shared(int64_t l, int grp) {
    const int tb = tg.begin[grp], te = tg.end[grp], n = te - tb;
    const FlashLayer& L = ver.layers_[(size_t) l];
    const WeightRef *wgi = L.sh_router, *wsg = L.sh_gate, *wsu = L.sh_up, *wsd = L.sh_down;
    NativeSharedWeights nsw;
    nsw.gate_type = wsg->native_type;
    nsw.gate_data = wsg->native_data;
    nsw.up_type = wsu->native_type;
    nsw.up_data = wsu->native_data;
    nsw.down_type = wsd->native_type;
    nsw.down_data = wsd->native_data;
    nsw.q8_1 = ver.xq_;   // the main stream's next use is the next layer's mixer
    nsw.q8_1_il = ver.xil_;
    cudaStream_t ws = cs, gs = cs;
    if (beside) {
        if (!wait(ver.shs_, ver.efork_) || !wait(ver.sgs_, ver.efork_)) return false;
        ws = ver.shs_;
        gs = ver.sgs_;
    }
    const int64_t FS = g.n_ff_shexp;
    shared_expert_multi(n, ver.mixed_ + tb * N, nsw, (const uint16_t*) wgi->data, ver.sh_gate_ + (size_t) tb * FS,
                        ver.sh_up_ + (size_t) tb * FS, ver.sh_g_ + tb, ver.shared_ + tb * N, N, FS, ws, gs,
                        !ver.exact_rows_);
    if (!beside) return true;
    stamp(l, kAtShared, ver.shs_);
    return mark(ver.shs_, ver.shjoin_) && mark(ver.sgs_, ver.sgjoin_);
}

// ---------------------------------------------------------------- pre(l, group): up to the ring
bool Verifier::WindowRecorder::pre(int64_t l, int grp) {
    const int tb = tg.begin[grp];
    stamp(l, kAtStart, cs);
    const FlashLayer& L = ver.layers_[(size_t) l];
    // the previous layer's FFN write, folded into this layer's first read (a control vector after it applied it)
    bool pending = l > 0 && cvec(l - 1) == nullptr;
    if (l == g.ple_layer && ple_on) {
        if (!(lanes_ != nullptr ? ple_block_lanes(pending) : ple_block(grp, pending))) return false;
        pending = false;
    }
    hc_read(grp, L.hc[0], pending, ver.inj2_, ver.inj_, nullptr, nullptr, nullptr);
    stamp(l, kAtMixerRead, cs);
    float* xm = ver.mixed_ + tb * N;
    if (const int k = ver.tap_of_.empty() ? -1 : ver.tap_of_[(size_t) l]; k >= 0)   // the drafter's (set_taps)
        copy_rows(ver.taps_ + ((size_t) tb * ver.n_taps_ + k) * N, ver.n_taps_ * N, xm, N, N, tg.end[grp] - tb, cs);
    if (lanes_ != nullptr) {
        if (!(L.qsa ? qsa_lanes(L, xm) : gdn_lanes(L, xm))) return false;
    } else if (!(L.qsa ? qsa(L, grp, xm) : gdn(L, grp, xm))) {
        return false;
    }
    stamp(l, kAtMixer, cs);
    // the FFN read, and the next layer's estimated FFN input for the prediction (set_predict)
    const WeightRef* wn1 = predicts(l) ? ver.layers_[(size_t) l + 1].hc[1].norm : nullptr;
    hc_read(grp, L.hc[1], true, ver.inj_, ver.inj2_, corrects(l) ? ver.gate_ema_ + (size_t) l * HC * N : nullptr,
            wn1 != nullptr ? (const float*) wn1->data : nullptr,
            wn1 != nullptr ? ver.gate_ema_ + (size_t) (l + 1) * HC * N : nullptr);
    stamp(l, kAtFfnRead, cs);
    if (!router(L, grp, xm) || !ring_branches(l, grp)) return false;
    stamp(l, kAtExpertInputs, cs);
    return beside || shared(l, grp);
}

namespace {
// a hyper-connection read's weights: its norm, its down and up mixes (and their 8-bit forms, where kept), its injection
// (null: none, the final mixer)
FusedGrArgs hc_weights(const HcWeights& w) {
    FusedGrArgs a;
    a.w_norm = (const float*) w.norm->data;
    a.w_down = (const uint16_t*) w.down->data;
    a.w_up = (const uint16_t*) w.up->data;
    a.w_inject = w.inject != nullptr ? (const uint16_t*) w.inject->data : nullptr;
    a.q_down = w.down->hc_codes;
    a.s_down = w.down->hc_scales;
    a.q_up = w.up->hc_codes;
    a.s_up = w.up->hc_scales;
    return a;
}
}   // namespace

// a token group's HC read of one half, the previous half's write folded in when `apply`
void Verifier::WindowRecorder::hc_read(int grp, const HcWeights& w, bool apply, float* inj_prev, float* inj_out,
                                       float* gate_ema, const float* est_norm, const float* est_gates) {
    const int tb = tg.begin[grp], n = tg.end[grp] - tb;
    FusedGrArgs a = hc_weights(w);
    a.R = a.R_out = Rt(tb);
    a.apply = apply;
    a.bo_prev = ver.bo_ + tb * N;
    a.inj_prev = inj_prev + tb * HC;
    a.lo = ver.lo_ + tb * g.hc_lr;
    a.rs = ver.rs_ + tb * HC;
    a.inject_out = inj_out + tb * HC;
    a.mixed = ver.mixed_ + tb * N;
    a.gate_ema = gate_ema;
    a.est_norm = est_norm;
    a.est_gates = est_gates;
    a.est = ver.pmixed_ + tb * N;
    fused_gr_read_tokens(a, n, ver.grs_, cs, SH);
}

// the projections of a group's n tokens: 2+ tokens are quantized with the interleaved copy the multi-token
// kernels read
void Verifier::WindowRecorder::quant(const float* x, int64_t n_in, int n) {
    if (n >= 2) native_quantize_q8_1_il(x, ver.xq_, ver.xil_, (int) n_in, n, cs);
    else native_quantize_q8_1(x, ver.xq_, (int) n_in, n, cs);
}

void Verifier::WindowRecorder::mm(int type, const void* w, float* y, int64_t n_in, int64_t n_out, int n,
                                  cudaStream_t ps) {
    native_mmvq_il(type, w, ver.xq_, ver.xil_, y, (int) n_in, (int) n_out, n, ps, !ver.exact_rows_);
}

// `x`'s rows: a BF16 matrix reads them as they are, a quantized one their q8_1 copy (quant before)
void Verifier::WindowRecorder::proj(const WeightRef* w, const float* x, float* y, int64_t n_in, int64_t n_out, int n,
                                    cudaStream_t ps) {
    if (!reads_q8(w)) bf16_gemv_fp32_mmvf_multi(x, (const uint16_t*) w->native_data, y, n_in, n_out, n, ps);
    else mm(w->native_type, w->native_data, y, n_in, n_out, n, ps);
}

// layer 1's PLE block over a group's tokens, the previous layer's write first when it is pending
bool Verifier::WindowRecorder::ple_block(int grp, bool pending) {
    const int tb = tg.begin[grp], te = tg.end[grp], n = te - tb;
    if (grp == 0 && ple_beside) {
        if (!wait(ver.plejoin_)) return false;
    } else if (grp == 0) {   // the host reads the rows while layer 0 runs
        wait_flag_ge(ver.io_.pleflag.d, 1, cs);
        copy_from_mapped(ver.ple_, ver.io_.ple.d, (int64_t) T * N, cs);
    }
    if (pending) gr_write(Rt(tb), ver.bo_ + tb * N, ver.inj2_ + tb * HC, hc_shape, Rt(tb), cs, te - tb);
    // the PLE block: the group's projections with each weight read once, then the rest of the block over its
    // tokens in order, which leaves the history after each of them for the commit
    const PleWeights& pw = ss.ple.w;
    const float* emb = ver.ple_ + tb * N;
    const int64_t D = HC * N;   // the PLE block's rows: the hyper-connection streams'
    float* key = ver.ple_key_ + (size_t) (tb * D);
    float* norm = ver.ple_norm_ + (size_t) (tb * D);
    if (!ple_beside) {
        quant(emb, N, n);
        mm(pw.key_native_type, pw.key_native_data, key, N, D, n, cs);
        bf16_gemv_fp32_mmvf_multi(emb, pw.value_bf16, ver.ple_val_ + tb * N, N, N, n, cs);
    }
    const NativePleTokensBuffers pb{ver.ple_nkey_ + (size_t) (tb * D),  norm, ver.ple_gate_ + tb * HC,
                                    ver.ple_gated_ + (size_t) (tb * D), norm, Rt(tb)};
    native_ple_postops_tokens(key, Rt(tb), ver.ple_val_ + tb * N, ss.ple.hist, pw, pb, n, cs,
                              ver.hist_snap_ + (size_t) tb * HS, SH);
    return true;
}

bool Verifier::WindowRecorder::gdn(const FlashLayer& L, int grp, float* xm) {
    const int tb = tg.begin[grp], te = tg.end[grp], n = te - tb;
    const WeightRef *wqkv = L.qkv, *wg = L.gate, *wout = L.ssm_out, *wa = L.alpha, *wb = L.beta, *wc = L.conv,
                    *wnm = L.ssm_norm, *wdt = L.dt, *wsa = L.ssm_a;
    const int64_t gi = gdn_idx[(size_t) L.layer];
    const auto [state, conv] = gdn_layer_state(ss, g, gi);
    float* qkv = ver.qkv_L_ + (size_t) gi * MT * C;
    float* hb = ver.h_L_ + (size_t) gi * MT * C;
    float* gate = ver.gate_L_ + (size_t) gi * MT * HV;
    float* beta = ver.beta_L_ + (size_t) gi * MT * HV;
    // beside qkv and the conv: alpha/beta (a few blocks, latency-bound) and the gate projection, joined
    // before the recurrence.  qkv's grid is recorded first, so it is dispatched first and the conv runs
    // beside the gate projection's last blocks.
    if (!fork(ver.side_, ver.bfork_)) return false;
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV, n,
                 ver.side_);
    if (!mark(ver.side_, ver.bjoin_)) return false;
    if (reads_q8(wqkv) || reads_q8(wg)) quant(xm, N, n);
    if (!fork(ver.shs_, ver.pfork_)) return false;
    proj(wqkv, xm, qkv + (size_t) tb * C, N, C, n, cs);
    proj(wg, xm, ver.z_ + (size_t) tb * ZV, N, ZV, n, ver.shs_);
    if (!mark(ver.shs_, ver.pjoin_)) return false;
    // a one-token window keeps its token: it advances the conv history and the state itself (commit)
    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb, T == 1);
    if (!wait(ver.bjoin_) || !wait(ver.pjoin_)) return false;
    // the recurrence from the untouched state over tokens [0, te); outputs only for this group's, and their q8_1 rows
    // for a quantized out projection (what quant() writes)
    gdn_step_norm_multi(state, hb, (int) C, gate, beta, ver.z_, (const float*) wnm->data, EPS, ver.y_, (int) HK,
                        (int) HV, te, T == 1 ? ver.one_ : nullptr, cs, tb, reads_q8(wout) ? ver.xq_ : nullptr,
                        ver.xil_);
    proj(wout, ver.y_ + (size_t) tb * ZV, ver.bo_ + tb * N, ZV, N, n, cs);
    return true;
}

bool Verifier::WindowRecorder::qsa(const FlashLayer& L, int grp, float* xm) {
    const int tb = tg.begin[grp], n = tg.end[grp] - tb;
    const int64_t qi = qsa_idx[(size_t) L.layer];
    const QsaState& st = ss.qsa_states[qi];
    const WeightRef *wik = L.idx_k, *wq = L.q, *wk = L.k, *wv = L.v, *wo = L.attn_out, *wiq = L.idx_q, *wqn = L.q_norm,
                    *wkn = L.k_norm, *wiqn = L.idx_q_norm, *wikn = L.idx_k_norm;
    // the rms norm and rope of the group's heads in one launch: rows of `cols` read at in + r * stride,
    // token t's positions at pos_ + t * NH
    auto norm_rope = [&](const float* in, int stride, float* out, const WeightRef* norm, int heads, int cols,
                         cudaStream_t ns) {
        native_qsa_norm_rope_tokens(in, stride, (const float*) norm->data, out, cols, n * heads, EPS, (int) s.n_rot,
                                    rope_scaling(), ver.pos_ + tb * NH, heads, (int) NH, ns, ver.mrope_[ver.cur_]);
    };
    // three branches beside the values, joined before the attention: the indexer (its key and query
    // projections in one launch, the keys appended, the queries' block scores and top-k), the keys and the
    // queries.  A grid is dispatched whole before a later kernel's blocks, so the keys' and values'
    // projections go ahead of the queries' grid, and that grid waits for the indexer's projections: the
    // append is dispatched ahead of it, and the indexer's last kernels end about when the queries' do.
    if (!fork(ver.side_, ver.bfork_)) return false;
    float* idx_raw = ver.idx_raw_L_ + (size_t) qi * MT * ID;
    bf16_gemv_fp32_mmvf_multi(xm, (const uint16_t*) wik->data, idx_raw + tb * ID, N, ID, n, ver.side_,
                              (const uint16_t*) wiq->data, ver.qidx_ + tb * IQ * ID, IQ * ID);
    if (!mark(ver.side_, ver.iproj_)) return false;
    const QsaIndexerBuffers ib = qsa_indexer_buffers(st);
    native_qsa_indexer_append_multi(idx_raw + tb * ID, ver.step_ + tb * kStepCount + kStepPos, (int) kStepCount, n,
                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), ver.side_,
                                    grp == 0 ? ver.tail_snap_ + (size_t) qi * TS : nullptr, ver.mrope_[ver.cur_]);
    norm_rope(ver.qidx_ + tb * IQ * ID, (int) ID, ver.qidx_ + tb * IQ * ID, wiqn, (int) IQ, (int) ID, ver.side_);
    qsa_block_scores(st.idx_pooled, st.idx_dead, ver.qidx_ + tb * IQ * ID, ver.step_ + tb * kStepCount, n,
                     ver.max_blocks_, s, ver.scores_ + (size_t) tb * ver.max_blocks_, ver.side_,
                     qsa_score_grid_blocks());
    qsa_block_topk(ver.scores_ + (size_t) tb * ver.max_blocks_, ver.step_ + tb * kStepCount, n, ver.max_blocks_,
                   ver.cap_, s, ver.sel_ + (size_t) tb * ver.cap_, ver.side_);
    if (!mark(ver.side_, ver.bjoin_)) return false;
    if (reads_q8(wk) || reads_q8(wv) || reads_q8(wq)) quant(xm, N, n);
    if (!fork(ver.kst_, ver.pfork_) || !wait(ver.shs_, ver.pfork_) || !wait(ver.shs_, ver.iproj_)) return false;
    proj(wk, xm, ver.kcur_ + tb * NKV * HD, N, NKV * HD, n, ver.kst_);
    norm_rope(ver.kcur_ + tb * NKV * HD, (int) HD, ver.kcur_ + tb * NKV * HD, wkn, (int) NKV, (int) HD, ver.kst_);
    if (!mark(ver.kst_, ver.kjoin_)) return false;
    proj(wv, xm, ver.vcur_ + tb * NKV * HD, N, NKV * HD, n, cs);
    proj(wq, xm, ver.qfull_ + tb * NH * 2 * HD, N, NH * 2 * HD, n, ver.shs_);
    // the query halves of every token's heads (rows of 2 * HD: query, then gate)
    norm_rope(ver.qfull_ + tb * NH * 2 * HD, (int) (2 * HD), ver.qcur_ + tb * NH * HD, wqn, (int) NH, (int) HD,
              ver.shs_);
    if (!mark(ver.shs_, ver.pjoin_) || !wait(ver.kjoin_)) return false;
    qsa_kv_append_steps(st, g, ver.step_ + tb * kStepCount, (int) kStepCount, ver.kcur_ + tb * NKV * HD,
                        ver.vcur_ + tb * NKV * HD, n, cs);
    if (!wait(ver.bjoin_) || !wait(ver.pjoin_)) return false;
    attend(st, tb, n);
    if (reads_q8(wo)) quant(ver.attn32_ + tb * NH * HD, NH * HD, n);
    proj(wo, ver.attn32_ + tb * NH * HD, ver.bo_ + tb * N, NH * HD, N, n, cs);
    return true;
}

// ---- a lane window's stateful steps: what is per row runs over every row, as above; the sequence state each lane's
// own, over its rows alone, from row0 on (a window of n tokens' arithmetic: t_begin 0 at the lane's first row)

bool Verifier::WindowRecorder::ple_block_lanes(bool pending) {
    if (ple_beside) {
        if (!wait(ver.plejoin_)) return false;
    } else {
        wait_flag_ge(ver.io_.pleflag.d, 1, cs);
        copy_from_mapped(ver.ple_, ver.io_.ple.d, (int64_t) T * N, cs);
    }
    if (pending) gr_write(Rt(0), ver.bo_, ver.inj2_, hc_shape, Rt(0), cs, T);
    const PleWeights& pw = ss.ple.w;
    const int64_t D = HC * N;
    if (!ple_beside) {
        quant(ver.ple_, N, T);
        mm(pw.key_native_type, pw.key_native_data, ver.ple_key_, N, D, T, cs);
        bf16_gemv_fp32_mmvf_multi(ver.ple_, pw.value_bf16, ver.ple_val_, N, N, T, cs);
    }
    for (const LaneRows& r : *lanes_) {
        const size_t o = (size_t) r.row0;
        float* norm = ver.ple_norm_ + o * (size_t) D;
        const NativePleTokensBuffers pb{ver.ple_nkey_ + o * (size_t) D,  norm, ver.ple_gate_ + o * (size_t) HC,
                                        ver.ple_gated_ + o * (size_t) D, norm, Rt(r.row0)};
        native_ple_postops_tokens(ver.ple_key_ + o * (size_t) D, Rt(r.row0), ver.ple_val_ + o * (size_t) N,
                                  lane(r).ple.hist, pw, pb, r.n, cs, ver.hist_snap_ + o * (size_t) HS, SH);
    }
    return true;
}

bool Verifier::WindowRecorder::gdn_lanes(const FlashLayer& L, float* xm) {
    const WeightRef *wqkv = L.qkv, *wg = L.gate, *wout = L.ssm_out, *wa = L.alpha, *wb = L.beta, *wc = L.conv,
                    *wnm = L.ssm_norm, *wdt = L.dt, *wsa = L.ssm_a;
    const int64_t gi = gdn_idx[(size_t) L.layer];
    float* qkv = ver.qkv_L_ + (size_t) gi * MT * C;
    float* hb = ver.h_L_ + (size_t) gi * MT * C;
    float* gate = ver.gate_L_ + (size_t) gi * MT * HV;
    float* beta = ver.beta_L_ + (size_t) gi * MT * HV;
    if (!fork(ver.side_, ver.bfork_)) return false;
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate, beta, (int) N, (int) HV, T, ver.side_);
    if (!mark(ver.side_, ver.bjoin_)) return false;
    if (reads_q8(wqkv) || reads_q8(wg)) quant(xm, N, T);
    if (!fork(ver.shs_, ver.pfork_)) return false;
    proj(wqkv, xm, qkv, N, C, T, cs);
    proj(wg, xm, ver.z_, N, ZV, T, ver.shs_);
    if (!mark(ver.shs_, ver.pjoin_)) return false;
    // each lane's conv over its rows from its own history (not written: the commit keeps its rows)
    for (const LaneRows& r : *lanes_) {
        const GdnLayerState st = gdn_layer_state(lane(r), g, gi);
        gdn_conv_l2_multi(st.conv, qkv + (size_t) r.row0 * C, (const float*) wc->data, hb + (size_t) r.row0 * C,
                          (int) C, (int) (2 * HK), EPS, r.n, cs);
    }
    if (!wait(ver.bjoin_) || !wait(ver.pjoin_)) return false;
    // each lane's recurrence from its untouched state; the out projection's q8_1 rows for all of them after
    for (const LaneRows& r : *lanes_) {
        const GdnLayerState st = gdn_layer_state(lane(r), g, gi);
        const size_t o = (size_t) r.row0;
        gdn_step_norm_multi(st.state, hb + o * C, (int) C, gate + o * HV, beta + o * HV, ver.z_ + o * ZV,
                            (const float*) wnm->data, EPS, ver.y_ + o * ZV, (int) HK, (int) HV, r.n, nullptr, cs);
    }
    if (reads_q8(wout)) quant(ver.y_, ZV, T);
    proj(wout, ver.y_, ver.bo_, ZV, N, T, cs);
    return true;
}

bool Verifier::WindowRecorder::qsa_lanes(const FlashLayer& L, float* xm) {
    const int64_t qi = qsa_idx[(size_t) L.layer];
    const WeightRef *wik = L.idx_k, *wq = L.q, *wk = L.k, *wv = L.v, *wo = L.attn_out, *wiq = L.idx_q, *wqn = L.q_norm,
                    *wkn = L.k_norm, *wiqn = L.idx_q_norm, *wikn = L.idx_k_norm;
    // each lane's rows rotated at their cells by its own session's positions: rows of `in_row` floats in, `out_row`
    // out
    auto norm_rope = [&](const float* in, int64_t in_row, int stride, float* out, int64_t out_row,
                         const WeightRef* norm, int heads, int cols, cudaStream_t ns) {
        for (const LaneRows& r : *lanes_)
            native_qsa_norm_rope_tokens(in + (size_t) r.row0 * in_row, stride, (const float*) norm->data,
                                        out + (size_t) r.row0 * out_row, cols, r.n * heads, EPS, (int) s.n_rot,
                                        rope_scaling(), ver.pos_ + (size_t) r.row0 * NH, heads, (int) NH, ns, table(r));
    };
    if (!fork(ver.side_, ver.bfork_)) return false;
    float* idx_raw = ver.idx_raw_L_ + (size_t) qi * MT * ID;
    bf16_gemv_fp32_mmvf_multi(xm, (const uint16_t*) wik->data, idx_raw, N, ID, T, ver.side_,
                              (const uint16_t*) wiq->data, ver.qidx_, IQ * ID);
    if (!mark(ver.side_, ver.iproj_)) return false;
    for (const LaneRows& r : *lanes_) {
        const QsaState& st = lane(r).qsa_states[qi];
        native_qsa_indexer_append_multi(idx_raw + (size_t) r.row0 * ID, ver.step_ + r.row0 * kStepCount + kStepPos,
                                        (int) kStepCount, r.n, (const float*) wikn->data, EPS, qsa_indexer_buffers(st),
                                        s, st.max_cells, rope_scaling(), ver.side_, ver.lane_tail(r.lane, qi),
                                        table(r));
    }
    norm_rope(ver.qidx_, IQ * ID, (int) ID, ver.qidx_, IQ * ID, wiqn, (int) IQ, (int) ID, ver.side_);
    for (const LaneRows& r : *lanes_) {
        const QsaState& st = lane(r).qsa_states[qi];
        const size_t o = (size_t) r.row0;
        qsa_block_scores(st.idx_pooled, st.idx_dead, ver.qidx_ + o * IQ * ID, ver.step_ + o * kStepCount, r.n,
                         ver.max_blocks_, s, ver.scores_ + o * ver.max_blocks_, ver.side_, qsa_score_grid_blocks());
        qsa_block_topk(ver.scores_ + o * ver.max_blocks_, ver.step_ + o * kStepCount, r.n, ver.max_blocks_, ver.cap_, s,
                       ver.sel_ + o * ver.cap_, ver.side_);
    }
    if (!mark(ver.side_, ver.bjoin_)) return false;
    if (reads_q8(wk) || reads_q8(wv) || reads_q8(wq)) quant(xm, N, T);
    if (!fork(ver.kst_, ver.pfork_) || !wait(ver.shs_, ver.pfork_) || !wait(ver.shs_, ver.iproj_)) return false;
    proj(wk, xm, ver.kcur_, N, NKV * HD, T, ver.kst_);
    norm_rope(ver.kcur_, NKV * HD, (int) HD, ver.kcur_, NKV * HD, wkn, (int) NKV, (int) HD, ver.kst_);
    if (!mark(ver.kst_, ver.kjoin_)) return false;
    proj(wv, xm, ver.vcur_, N, NKV * HD, T, cs);
    proj(wq, xm, ver.qfull_, N, NH * 2 * HD, T, ver.shs_);
    norm_rope(ver.qfull_, NH * 2 * HD, (int) (2 * HD), ver.qcur_, NH * HD, wqn, (int) NH, (int) HD, ver.shs_);
    if (!mark(ver.shs_, ver.pjoin_) || !wait(ver.kjoin_)) return false;
    for (const LaneRows& r : *lanes_) {
        const size_t o = (size_t) r.row0;
        qsa_kv_append_steps(lane(r).qsa_states[qi], g, ver.step_ + o * kStepCount, (int) kStepCount,
                            ver.kcur_ + o * NKV * HD, ver.vcur_ + o * NKV * HD, r.n, cs);
    }
    if (!wait(ver.bjoin_) || !wait(ver.pjoin_)) return false;
    for (const LaneRows& r : *lanes_) attend(lane(r).qsa_states[qi], r.row0, r.n);
    if (reads_q8(wo)) quant(ver.attn32_, NH * HD, T);
    proj(wo, ver.attn32_, ver.bo_, NH * HD, N, T, cs);
    return true;
}

void Verifier::WindowRecorder::attend(const QsaState& st, int t0, int n) {
    const QsaAttnPools pools = qsa_attn_pools(st);
    const int step = ver.exact_rows_ ? 1 : n;
    for (int t = t0; t < t0 + n; t += step) {
        const size_t o = (size_t) t;
        qsa_decode_attn_batch(ver.qcur_ + o * NH * HD, pools, ver.sel_ + o * ver.cap_, ver.step_ + o * kStepCount,
                              ver.cap_, s, ver.attn_scratch_ + o * ver.attn_scratch_floats_, ver.attn32_ + o * NH * HD,
                              step, cs, ver.qfull_ + o * NH * 2 * HD);
    }
}

// the branches that need only the FFN read fork here; they are recorded after the router, whose blocks are
// then dispatched first, and run beside its routing, the ring and the hit plan
bool Verifier::WindowRecorder::router(const FlashLayer& L, int grp, float* xm) {
    const int64_t l = L.layer;
    const int tb = tg.begin[grp], n = tg.end[grp] - tb;
    if (beside && !mark(cs, ver.efork_)) return false;
    // the router, the doorbell and the main GPU's routed experts - the ones its VRAM tier holds, decided here from
    // the residency snapshot the pool reads too (it leaves their rows to the GPU)
    if (l == 0 && grp == 0 && !wait(ver.res_ready_)) return false;
    int32_t* hit_plan = ver.dplan_ + (size_t) grp * (size_t) ver.plan_stride_;
    // one kernel: logits, top k, ring, hit plan
    const WeightRef* wr = L.router;
    VerifyRouterArgs ra;
    ra.x = xm;
    ra.w = (const uint16_t*) wr->data;
    ra.logits = ver.logits_ + tb * NE;
    ra.ids = ver.ids_ + tb * K;
    ra.weights = ver.w_ + tb * K;
    ra.x_out = ver.xk_layer_[(size_t) l] || ver.x1_layer_[(size_t) l] ? nullptr : ver.io_.x.d + tb * N;
    if (ver.x1_layer_[(size_t) l]) {   // the rows the experts take, from the rotated input
        hadamard_rows(xm, ver.xr_ + tb * N, n, N, ver.had_sx_, cs);
        ra.x_rows = ver.xr_ + tb * N;
    }
    ra.ids_out = ver.io_.ids.d + tb * K;
    ra.w_out = ver.io_.w.d + tb * K;
    ra.seq = ver.io_.seq.d;
    // the q8_1 rows for both GPUs' experts, the Q8_K rows for the CPU's
    ra.xq1 = ver.nat_xq_ + (size_t) tb * (N / 32) * kQ8_1Bytes;
    ra.xq1_out =
        ver.n_tiers_ > 0 || ver.x1_layer_[(size_t) l] ? ver.io_.xq1.d + (size_t) tb * (N / 32) * kQ8_1Bytes : nullptr;
    ra.xk_out = ver.xk_layer_[(size_t) l] ? ver.io_.xk.d + (size_t) tb * (size_t) ver.xk_stride_ : nullptr;
    ra.xk_stride = (int) ver.xk_stride_;
    ra.ring = (uint32_t) (l * G + grp + 1);   // the rings so far (the host waits for this one)
    ra.res = ver.res_ + (size_t) l * NE;
    ra.slot_ptr = ver.slot_ptr_;
    ra.plan = hit_plan;
    ra.cap = (int) (MT * K);
    ra.counter = ver.ring_count_;
    ra.n_tok = n;
    ra.n_embd = (int) N;
    ra.n_expert = (int) NE;
    ra.k = (int) K;
    verify_router(ra, cs);
    stamp(l, kAtRouter, cs);
    return true;
}

// after the doorbell: each GPU tier's rows of this token group, taken into VRAM once its flag rises, and the
// wait for the CPU's rows, each on a branch beside the routed experts; then the branches forked after the FFN
// read: the shared expert, and the next layer's prediction
bool Verifier::WindowRecorder::ring_branches(int64_t l, int grp) {
    const int tb = tg.begin[grp], n = tg.end[grp] - tb;
    if (ver.n_tiers_ > 0 && !mark(cs, ver.g2fork_)) return false;
    for (int t = 0; t < ver.n_tiers_; ++t) {
        if (!wait(ver.g2s_[t], ver.g2fork_)) return false;
        wait_flag_ge(ver.io_.flag2.d + (size_t) (grp * kMaxGpuTiers + t) * kFlagWords, (uint32_t) (l * G + grp + 1),
                     ver.g2s_[t]);
        // its rows (a tier with peer access stored them into hit_out before its flag: the list's words alone)
        fetch_listed_rows(ver.io_.list2.d + grp * ver.list2_stride_,
                          ver.tier_peer_[t] ? nullptr : ver.io_.ymiss.d + (size_t) tb * K * N,
                          ver.hit_out_ + (size_t) tb * K * N, ver.list2_ + grp * ver.list2_stride_, (int) (n * K), N,
                          ver.g2s_[t], t);
        stamp(l, kAtTier + t, ver.g2s_[t]);
        if (!mark(ver.g2s_[t], ver.g2join_[grp][t])) return false;
    }
    if (!fork(ver.cps_, ver.cpfork_)) return false;
    wait_flag_ge(ver.io_.flag.d, (uint32_t) (l * G + grp + 1), ver.cps_);   // the CPU's share is in the mapped rows
    if (!mark(ver.cps_, ver.cpjoin_[grp])) return false;
    if (beside && (!mark(cs, ver.rdone_) || !shared(l, grp))) return false;
    if (branches(l) && !wait(ver.side_, ver.efork_)) return false;
    if (predicts(l)) {
        const WeightRef* wr1 = ver.layers_[(size_t) l + 1].router;
        const size_t half = (size_t) ((l + 1) & 1) * (size_t) (MT * K);
        VerifyRouterArgs pa;
        pa.x = ver.pmixed_;
        pa.w = (const uint16_t*) wr1->data;
        pa.logits = ver.plogits_ + (size_t) ((l + 1) & 1) * MT * NE;
        pa.ids = ver.pids_;
        pa.weights = ver.pw_;
        pa.ids_out = ver.io_.pids.d + half;
        pa.w_out = ver.io_.pw.d + half;
        pa.seq = ver.io_.pseq.d;
        pa.ring = (uint32_t) (l + 1);   // the predictions published so far
        pa.counter = ver.ring_count_ + 1;
        pa.n_tok = n;
        pa.n_embd = (int) N;
        pa.n_expert = (int) NE;
        pa.k = (int) K;
        if (ver.learn_) pa.bias = ver.pbias_ + (size_t) (l + 1) * NE;
        verify_router(pa, ver.side_);
    }
    if (corrects(l)) {   // after the prediction and the router, from the prediction the previous layer made
        if (!wait(ver.side_, ver.rdone_)) return false;
        verify_router_bias_update(ver.logits_ + tb * NE, ver.plogits_ + (size_t) (l & 1) * MT * NE, n,
                                  ver.pbias_ + (size_t) l * NE, ver.side_, (int) NE);
    }
    return !branches(l) || mark(ver.side_, ver.join_);
}

// ---------------------------------------------------------------- post(l, group): experts, combine
bool Verifier::WindowRecorder::post(int64_t l, int grp) {
    const int tb = tg.begin[grp], te = tg.end[grp], n = te - tb;
    const uint32_t ring = (uint32_t) (l * G + grp + 1);
    const int64_t cap = (int64_t) n * K, capx = (int64_t) ver.max_t_ * K;
    struct Plan {   // a plan block's fields (`init`)
        const int32_t *counts = nullptr, *start = nullptr, *dst = nullptr, *tok = nullptr, *start2 = nullptr;
        const unsigned long long *ptr = nullptr, *ptr2 = nullptr;
    };
    auto plan_at = [&](const int32_t* pl) {
        const PlanLayout at{capx};
        Plan p;
        p.counts = pl;
        p.start = pl + at.start();
        p.dst = pl + at.dst();
        p.tok = pl + at.tok();
        p.ptr = (const unsigned long long*) (pl + at.ptr());
        p.ptr2 = (const unsigned long long*) (pl + at.ptr2());
        p.start2 = pl + at.start2();
        return p;
    };
    float* hit_out = ver.hit_out_ + (size_t) tb * K * N;
    const auto& lay = *ver.hits_.layout;
    bool xk_ready = false;   // --expert-math exact: this group's Q8_K rows quantized for the hits
    auto grouped = [&](const Plan& p, const unsigned long long* gp, const int32_t* gs, const int32_t* gn) {
        // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
        const auto& f = lay.fmt[(size_t) l];
        NativeExpertLayout L =
            native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.gpu_gu_act(), f.gpu_d_act());
        L.q5k_fma = f.q5k_fma;
        if (f.had_d) {
            L.had_block = f.had_block;
            L.d_signs = ver.had_sh_;
        }
        // --expert-math exact on a K-quant layer: the CPU's Q8_K rows, quantized here from the FFN input
        // (quantize_q8_K is bitwise ggml's quantize_row_q8_K, as the router kernel's rows for the pool are)
        const uint8_t* xa = ver.nat_xq_ + (size_t) tb * (N / 32) * kQ8_1Bytes;
        int64_t xs = (int64_t) (N / 32) * kQ8_1Bytes;
        if (L.gu_act == GgmlType::Q8_K) {
            xs = (int64_t) (N / 256) * kQ8KBytes;
            xa = (const uint8_t*) ver.xk_dev_.get() + (size_t) tb * (size_t) xs;
            if (!xk_ready)
                quantize_q8_K(ver.mixed_ + (size_t) tb * N, (uint8_t*) ver.xk_dev_.get() + (size_t) tb * (size_t) xs,
                              (int64_t) n * N, cs);
            xk_ready = true;
        }
        native_expert_grouped(L, gp, gs, gn, p.dst, p.tok, cap, cap, xa, xs, ver.hit_scratch_, hit_out, cs);
    };
    // the VRAM groups at once; the PCIe groups once the pool has published them and the copy engine
    // has landed them in staging
    const Plan vram = plan_at(ver.dplan_ + (size_t) grp * (size_t) ver.plan_stride_);
    grouped(vram, vram.ptr, vram.start, vram.counts);
    stamp(l, kAtVramExperts, cs);
    Plan pcie;
    if (ver.pcie_share_) {
        wait_flag_ge(ver.io_.flagA.d, ring, cs);   // the pool published this group's PCIe share
        stamp(l, kAtPcieWait, cs);
        int32_t* pl = ver.plan_ + (size_t) grp * (size_t) ver.plan_stride_;
        copy_from_mapped(pl, ver.io_.plan.d + (size_t) grp * (size_t) ver.plan_i32_, ver.plan_i32_, cs);
        pcie = plan_at(pl);
        wait_flag_ge(ver.io_.flagB.d + grp, ring, cs);   // it is in staging (DMA) or mapped
        if (ver.sink_.pcie_mode == PcieMode::Kernel) {   // stage it with a copy kernel, then point at staging
            const int64_t per = tg.staging_blobs();
            uint8_t* stage = ver.staging_ + (size_t) (grp * per) * lay.max_blob;
            fetch_blobs(pcie.ptr2, pcie.counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) pcie.ptr2, pcie.counts + 2, (int) per, stage, (int64_t) lay.blob_bytes(l),
                        cs);
        }
        grouped(pcie, pcie.ptr2, pcie.start2, pcie.counts + 2);
    } else {
        stamp(l, kAtPcieWait, cs);
    }
    stamp(l, kAtPcieExperts, cs);
    if (!wait(ver.cpjoin_[grp])) return false;   // the CPU's share is in the mapped rows
    stamp(l, kAtCpuWait, cs);
    for (int t = 0; t < ver.n_tiers_; ++t)   // the GPU tiers', in `hit_out`
        if (!wait(ver.g2join_[grp][t])) return false;
    stamp(l, kAtTierWait, cs);
    if (beside && (!wait(ver.shjoin_) || !wait(ver.sgjoin_))) return false;
    // only the CPU's rows cross PCIe here; the GPUs' come from `hit_out` (the pool leaves their rows unwritten)
    const int32_t* list2 = ver.n_tiers_ > 0 ? ver.list2_ + grp * ver.list2_stride_ : nullptr;
    native_moe_gather_combine(hit_out, ver.io_.ymiss.d + (size_t) tb * K * N, vram.dst, vram.counts + 1, pcie.dst,
                              pcie.counts != nullptr ? pcie.counts + 1 : nullptr,
                              list2 != nullptr ? list2 + kTierListHeader : nullptr, list2, ver.w_ + tb * K,
                              ver.shared_ + tb * N, ver.sh_g_ + tb, ver.bo_ + tb * N, N, K, n, cs);
    stamp(l, kAtCombine, cs);
    if (branches(l) && !wait(ver.join_)) return false;
    if (const float* cv = cvec(l)) {   // the layer's write and its control vector
        CvecRows r;
        r.R = Rt(tb);
        r.T = n;
        r.n_embd = N;
        r.hc = HC;
        r.bo = ver.bo_ + tb * N;
        r.inj = ver.inj2_ + tb * HC;
        cvec_apply(r, cv, cs);
    } else if (l == g.n_layers - 1) {
        gr_write(Rt(tb), ver.bo_ + tb * N, ver.inj2_ + tb * HC, hc_shape, Rt(tb), cs, te - tb);
    }
    stamp(l, kAtHcWrite, cs);
    return true;
}

// ---- the head: the final mixer, the window's tokens in one read, then T columns and the argmax of each
void Verifier::WindowRecorder::head() {
    FusedGrArgs a = hc_weights(ver.head_hc_);
    a.R = a.R_out = Rt(0);
    a.lo = ver.lo_;
    a.rs = ver.rs_;
    a.mixed = ver.head_mixed_;
    fused_gr_read_tokens(a, T, ver.grs_, cs, SH);
    if (ver.shead_ != nullptr) {   // the second GPU's part starts once the host sees the count
        if (!ver.head_peer_)       // (with peer access it reads this GPU's rows itself)
            copy_from_mapped(ver.shead_->input(), ver.head_mixed_, (int64_t) T * N, cs);
        mapped_bump(ver.shead_->handoff(), cs);
    }
    head_argmax(ver.head_->type(), ver.head_->weights(), ver.head_rows_, ver.head_mixed_, N, T, ver.xq_, ver.xil_,
                ver.head_logits_, ver.arg_scratch_, ver.io_.out.d, ver.io_.val.d,
                ver.nan_guard_ ? ver.io_.bad.d : nullptr, cs, !ver.exact_rows_);
}

bool Verifier::WindowRecorder::record() {
    stamp(g.n_layers, kAtInputs, cs);
    if (!inputs() || !ple_branch()) return false;
    embeddings();
    stamp(g.n_layers, kAtEmbedded, cs);
    for (int grp = 0; grp < G; ++grp)
        if (!pre(0, grp)) return false;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(l, grp)) return false;
            if (l + 1 < g.n_layers && !pre(l + 1, grp)) return false;
        }
    stamp(g.n_layers, kAtLayers, cs);
    head();
    if (ver.host_rows_)
        copy_from_mapped(ver.io_.rows.d, ver.R_, (int64_t) T * HC * N, cs);   // a plain copy kernel, here to host
    stamp(g.n_layers, kAtHead, cs);
    stamp(g.n_layers, kAtStampCost, cs);   // right after the last: one stamp's own cost
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (window_exec(T) != nullptr) return true;
    if (profile_ && prof_ == nullptr) {
        prof_ = std::make_unique<WindowProfile>();
        if (!prof_->alloc(g_->n_layers)) {
            prof_.reset();
            err = "verify: the profile's stamp buffer does not fit";
            return false;
        }
    }
    if (!capture_graph(
            cs_, window_exec(T), "verify: the " + std::to_string(T) + "-token window", err,
            [&] { return WindowRecorder(*this, T, cs_, err).record(); }, "verify_" + std::to_string(T)))
        return false;
    if (cur_ == 0) std::fprintf(stderr, "lamina verify: captured the %d-token window\n", T);
    else std::fprintf(stderr, "lamina verify: captured session %d's %d-token window\n", cur_, T);
    return true;
}

bool Verifier::capture_all(std::string& err) {
    for (int T = 1; T <= max_t_; ++T)
        if (!capture(T, err)) return false;
    if (shead_ != nullptr && shead_->on() && !shead_->capture_all(err)) return false;   // the split head's parts
    return capture_commit(err);
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec() != nullptr) return true;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const WindowDims& d = d_;
    const auto record = [&] {
        copy_from_mapped(commit_, io_.commit.d, 2 + d.MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (!is_qsa_layer(g, l)) {
                const auto [state, conv] = gdn_layer_state(ss, g, gdn_index);
                const float* qkv = qkv_L_ + (size_t) gdn_index * d.MT * d.C;
                gdn_conv_commit(conv, qkv, (int) d.C, commit_, cs_);
                gdn_step_commit(state, h_L_ + (size_t) gdn_index * d.MT * d.C, (int) d.C,
                                gate_L_ + (size_t) gdn_index * d.MT * d.HV, beta_L_ + (size_t) gdn_index * d.MT * d.HV,
                                (int) d.HK, (int) d.HV, (int) d.MT, commit_, cs_);
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = layers_[(size_t) l].idx_k_norm;
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * d.TS, d.TS, cs_);
                const QsaIndexerBuffers ib = qsa_indexer_buffers(st);
                native_qsa_indexer_append_multi(idx_raw_L_ + (size_t) (qsa_index * d.MT) * d.ID, commit_ + 2, 1,
                                                (int) d.MT, (const float*) wikn->data, EPS, ib, d.s, st.max_cells,
                                                rope_scaling(), cs_, nullptr, mrope_[(size_t) cur_]);
                ++qsa_index;
            }
        }
        if (ss.ple.ready()) copy_indexed(ss.ple.hist, hist_snap_, d.HS, commit_ + 1, d.HS, cs_);
        return true;
    };
    return capture_graph(cs_, commit_exec(), "verify: the commit", err, record, "verify_commit");
}

// ================================ A WINDOW, RUN ================================
//
// The host's side of one window: its inputs staged and its graph launched; then ring by ring (a layer's token group,
// its router done) the pool served, the PCIe and GPU tier shares published or left empty and the flags raised that the
// graph waits for, the next layer's prediction handed on; the last layer's GPU tier rows waited for; the head
// finished.  A failure once launched releases the window (release()).
/// A lane window's host side: its groups, their first positions, its graph
struct Verifier::LaneRun {
    const LaneRows* groups = nullptr;
    int G = 0;
    const int64_t* pos0 = nullptr;
    cudaGraphExec_t exec = nullptr;
};

class Verifier::WindowRun {
public:
    /// `lanes`: a lane window's (run_lanes); null: the verifier's own session's window at `first`
    WindowRun(Verifier& owner, int window, int64_t first, std::string& error, const LaneRun* lanes = nullptr);
    /// The window of `tokens`, `out[t]` the pick after token t; false, with `err` set, when it failed.
    bool run(const int32_t* tokens, PoolMultiFn pool, void* user, int32_t* out);

private:
    /// Per GPU tier, a pool whose rows came after the CPU's: the host time until they were in (ms_late2, late2).
    class Lateness {
    public:
        Lateness(int n_tiers, double* ms) : n_(n_tiers), ms_(ms) {}
        /// Tier t's rows of ring `want` are behind the CPU's: timed from now (its timing of a split window's other
        /// token group ends here)
        void start(int t, const volatile uint32_t* flag, uint32_t want) {
            settle(t, true);
            flag_[t] = flag;
            want_[t] = want;
            at_[t] = Clock::now();
        }
        /// The tiers whose rows are in end their timing; `now`: every one does
        void settle(bool now) {
            for (int t = 0; t < n_; ++t) settle(t, now);
        }
        bool any() const {
            for (int t = 0; t < n_; ++t)
                if (flag_[t] != nullptr) return true;
            return false;
        }

    private:
        void settle(int t, bool now) {
            if (flag_[t] != nullptr && (now || *flag_[t] >= want_[t])) {
                ms_[t] += ms_since(at_[t]);
                flag_[t] = nullptr;
            }
        }
        const int n_;
        double* const ms_;
        const volatile uint32_t* flag_[kMaxGpuTiers] = {};
        uint32_t want_[kMaxGpuTiers] = {};
        Clock::time_point at_[kMaxGpuTiers] = {};
    };
    enum class Spun { Ready, Failed, TimedOut };
    /// Spins until `ready()`, the late tiers' times settled meanwhile: Failed once `poll()`, asked every
    /// kLayerQueryUs, gives up (`err` set), TimedOut once `limit` has passed.
    template <class Ready, class Poll> Spun spin_until(Ready ready, Clock::duration limit, Poll poll);
    static bool no_poll() { return true; }

    void stage(const int32_t* tokens);
    bool collect_ple();
    bool wait_ring(uint32_t want, int64_t l);
    void serve_ring(int64_t l, int grp, uint32_t want, PoolMultiFn pool, void* user);
    void take_prediction(int64_t l);
    bool drain();
    SplitHead::Take head_take(bool sampled, const SamplerParams& p) const;
    bool start_head_part(SplitHead::Take take, const SamplerParams& p);
    bool join_head_part(SplitHead::Take take, const SamplerParams& p);
    bool draw(SplitHead::Take take, const SamplerParams& p);
    bool finish_head(int32_t* out);
    bool release();
    bool tiers_in(uint32_t want) const;   // every GPU tier's rows of ring `want`

    /// A lane window's sampled lanes drawn again after the graph (finish_head's, per lane)
    bool sample_lanes();
    bool lanes_sampled() const;

    Verifier& v;
    const ModelGeometry& g;
    SessionState& ss;
    const int T;
    const int64_t pos0;
    std::string& err;
    const LaneRun* lanes_;
    const TokenGroups tg;
    const int64_t rings;   // a layer's token group each
    // the flags this thread raises for the graph's waits: the CPU's rows, the PCIe share's, its staging's two token
    // groups, the PLE rows, each GPU tier's per group (set to 0 for the window; to their top by release())
    static constexpr int kHostFlags = 5 + 2 * kMaxGpuTiers;
    uint32_t* flags[kHostFlags] = {};
    Lateness late;
};

Verifier::WindowRun::WindowRun(Verifier& owner, int window, int64_t first, std::string& error, const LaneRun* lanes)
    : v(owner), g(*owner.g_), ss(*owner.ss_), T(window), pos0(first), err(error), lanes_(lanes),
      tg(owner.token_groups(window, lanes != nullptr)), rings(g.n_layers * tg.n), late(owner.n_tiers_, owner.ms_late2) {
    int n = 0;
    for (uint32_t* f : {v.io_.flag.h, v.io_.flagA.h, v.io_.flagB.h, v.io_.flagB.h + 1, v.io_.pleflag.h}) flags[n++] = f;
    for (int grp = 0; grp < 2; ++grp)
        for (int t = 0; t < kMaxGpuTiers; ++t) flags[n++] = v.tier_flag(grp, t);
}

template <class Ready, class Poll>
Verifier::WindowRun::Spun Verifier::WindowRun::spin_until(Ready ready, Clock::duration limit, Poll poll) {
    const Clock::time_point t0 = Clock::now();
    Clock::time_point asked = t0;
    for (uint32_t spins = 0; !ready();) {
        late.settle(false);
        platform::cpu_relax();
        if ((++spins & 1023u) != 0) continue;
        const Clock::time_point now = Clock::now();
        if (now - asked > std::chrono::microseconds(kLayerQueryUs)) {
            asked = now;
            if (!poll()) return Spun::Failed;
        }
        if (now - t0 > limit) return Spun::TimedOut;
    }
    return Spun::Ready;
}

bool Verifier::WindowRun::run(const int32_t* tokens, PoolMultiFn pool, void* user, int32_t* out) {
    VDBG("staging\n");
    stage(tokens);
    VDBG("staged; launching\n");
    if (const cudaError_t le = cudaGraphLaunch(lanes_ != nullptr ? lanes_->exec : v.window_exec(T).get(), v.cs_);
        le != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    (void) cudaStreamQuery(v.cs_);
    VDBG("launched\n");
    if (!collect_ple()) return release();
    for (int64_t k = 0; k < rings; ++k) {
        const int64_t l = k / tg.n;
        const int grp = (int) (k % tg.n);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        if (!wait_ring(want, l)) return release();
        const Clock::time_point b = Clock::now();
        VDBG("layer %lld rang\n", (long long) l);
        serve_ring(l, grp, want, pool, user);
        v.ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        v.ms_pool += ms_since(b);
        for (int t = 0; t < v.n_tiers_; ++t)
            if (*(volatile uint32_t*) v.sink_.tier_flag[t] < want) {
                late.start(t, v.sink_.tier_flag[t], want);
                ++v.late2[t];
            }
        if (v.tail_ != nullptr && k + 1 == rings) {
            // recorded only now, every flag of this thread's raised: under WDDM a record can block for as long as the
            // graph spins (a card out of VRAM), and before that only this thread ends the spin
            if (const cudaError_t re = cudaEventRecord(v.done_, v.cs_); re != cudaSuccess) {
                err = std::string("verify: the window's end event: ") + cudaGetErrorString(re);
                return release();
            }
            v.tail_(v.tail_user_);
        }
        if (v.predicts(l, tg.n)) take_prediction(l);
        // a guarded tier's pump never runs while a GPU tier is behind: its enqueue can block on a GPU that is spinning
        // on the tier's flag, and this thread is what launches that tier's next graph (deadlock)
        if (v.rows_in_ != nullptr && k + 1 < rings && (!v.rows_after_tiers_ || tiers_in(want)))
            v.rows_in_(v.rows_user_, l);
    }
    if (!drain()) return release();
    return finish_head(out);
}

// the window's inputs in mapped staging: its tokens, their steps and positions, the PLE rows' reads, the residency it
// decides the main GPU's hits by; the host's flags lowered
void Verifier::WindowRun::stage(const int32_t* tokens) {
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = lamina::kernels::qsa_shapes(g);
    if (lanes_ != nullptr) {   // each lane's rows at its own positions, its PLE rows after its own tokens
        for (int k = 0; k < lanes_->G; ++k) {
            const LaneRows& r = lanes_->groups[k];
            SessionState& ls = *v.sess_[(size_t) r.lane];
            int32_t prev[2] = {ls.ple_prev[0], ls.ple_prev[1]};
            for (int i = 0; i < r.n; ++i) {
                const int t = r.row0 + i;
                const int64_t p = lanes_->pos0[k] + i;
                v.io_.tok.h[t] = tokens[t];
                qsa_step_fill(v.io_.step.h + t * kStepCount, p, s);
                for (int64_t h = 0; h < g.n_head; ++h) v.io_.pos.h[t * g.n_head + h] = (int32_t) p;
                if (!ss.ple.ready()) continue;
                uint32_t rows[PLE_N_HEADS];
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows);
                if (!ss.ple.table->ahead_holds(t, rows)) ss.ple.table->ahead(t, rows);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            v.io_.tok.h[t] = tokens[t];
            qsa_step_fill(v.io_.step.h + t * kStepCount, pos0 + t, s);
            for (int64_t h = 0; h < g.n_head; ++h) v.io_.pos.h[t * g.n_head + h] = (int32_t) (pos0 + t);
        }
    }
    if (ss.ple.ready() && lanes_ == nullptr) {   // the reads start here unless ple_ahead started them
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            uint32_t rows[PLE_N_HEADS];
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows);
            if (!ss.ple.table->ahead_holds(t, rows)) ss.ple.table->ahead(t, rows);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
    }
    // the residency this window decides the main GPU's hits by, and the pool reads (`residency`)
    std::memcpy(v.io_.res.h, v.hits_.res, (size_t) (g.n_layers * g.n_expert) * sizeof(int32_t));
    for (uint32_t* f : flags) *(volatile uint32_t*) f = 0;
    *(volatile uint32_t*) v.io_.seq.h = 0;   // (the graph's)
    *(volatile uint32_t*) v.io_.pseq.h = 0;
    for (uint32_t& r : v.sink_.tier_ring) r = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    v.last_t_ = T;
    v.last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) v.last_tokens_[t] = tokens[t];
    v.ms_host += ms_since(t0);
}

// the PLE rows, before layer 1: the graph waits for their flag, raised even when a read failed
bool Verifier::WindowRun::collect_ple() {
    if (!ss.ple.ready()) return true;
    const Clock::time_point tp = Clock::now();
    bool ok = true;
    for (int t = 0; t < T && ok; ++t) ok = ss.ple.table->ahead_collect(t, v.io_.ple.h + (size_t) t * g.n_embd, err);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    platform::device_store_fence();
    *(volatile uint32_t*) v.io_.pleflag.h = 1;
    v.ms_host += ms_since(tp);
    return ok;
}

// the graph's count of rings reaching `want` (layer l's), a fault of the window's stream or of a tier ending the wait
// with its reason
bool Verifier::WindowRun::wait_ring(uint32_t want, int64_t l) {
    const volatile uint32_t* const seq = v.io_.seq.h;
    const Spun s = spin_until(
        [&] { return *seq >= want; }, std::chrono::seconds(kLayerTimeoutS),
        [&] {
            const cudaError_t q = cudaStreamQuery(v.cs_);
            if (q != cudaErrorNotReady && *seq < want) {
                err = kVerifyNeverRang + std::to_string(l) + " (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                return false;
            }
            return v.watch_ == nullptr || v.watch_(v.watch_user_, err);
        });
    if (s == Spun::TimedOut) err = kVerifyTimedOut + std::to_string(l);
    if (s != Spun::Ready) return false;
    platform::device_load_fence();   // (the layer's rows, ids and weights, which the GPU wrote before the count)
    return true;
}

// ring `want`, layer l's token group grp: the pool's rows, an empty PCIe or GPU tier share where none went out, the
// CPU's flag raised
void Verifier::WindowRun::serve_ring(int64_t l, int grp, uint32_t want, PoolMultiFn pool, void* user) {
    GpuPlanSink& sink = v.sink_;
    v.cur_layer_ = want - 1;
    v.cur_group_ = grp;
    v.set_plan_slot(grp);
    const int tb = tg.begin[grp], n = tg.end[grp] - tg.begin[grp];
    for (int t = 0; t < v.n_tiers_; ++t)   // a tier with peer access: its rows into the group's own on the GPU
        sink.tier_out[t] = v.tier_peer_[t] ? v.hit_out_ + (size_t) tb * (size_t) ss.k * (size_t) g.n_embd : nullptr;
    sink.x1 = v.io_.xq1.h + (size_t) tb * (size_t) (g.n_embd / 32) * kQ8_1Bytes;
    // the rows the pool takes and their stride, chosen together
    sink.xk = nullptr;
    sink.xk_stride = v.xk_stride_;
    if (v.xk_layer_[(size_t) l]) {
        sink.xk = v.io_.xk.h + (size_t) tb * (size_t) v.xk_stride_;
    } else if (v.x1_layer_[(size_t) l]) {
        sink.xk = sink.x1;
        sink.xk_stride = (g.n_embd / 32) * kQ8_1Bytes;
    }
    if (pool != nullptr)
        pool(user, v.io_.x.h + (size_t) tb * g.n_embd, v.io_.ids.h + (size_t) tb * ss.k, v.io_.w.h + (size_t) tb * ss.k,
             n, ss.k, v.io_.ymiss.h + (size_t) tb * ss.k * g.n_embd, l);
    VDBG("layer %lld served\n", (long long) l);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    platform::device_store_fence();
    if (v.pcie_share_ && *(volatile uint32_t*) v.io_.flagA.h != want) {   // no PCIe share published: an empty one
        sink.counts[0] = 0;
        sink.counts[1] = 0;
        sink.counts[2] = 0;
        sink.start2[0] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        platform::device_store_fence();
        *(volatile uint32_t*) v.io_.flagA.h = want;
        raise_flag(v.io_.flagB.h + grp, want);
    }
    bool unsent = false;   // a tier's share did not go out (the pool failed): empty ones, each flag raised
    for (int t = 0; t < v.n_tiers_; ++t) unsent = unsent || sink.tier_ring[t] != want;
    if (unsent) {
        for (int i = 0; i < kTierListHeader; ++i) sink.gpu2_list[i] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        platform::device_store_fence();
        for (int t = 0; t < v.n_tiers_; ++t)
            if (sink.tier_ring[t] != want) *(volatile uint32_t*) sink.tier_flag[t] = want;
    }
    *(volatile uint32_t*) v.io_.flag.h = want;
}

// the next layer's prediction, published during layer l's pool, else microseconds later (its branch is joined before
// the next layer): waited for, so the experts the GPU tiers take never depend on timing
void Verifier::WindowRun::take_prediction(int64_t l) {
    const Clock::time_point c = Clock::now();
    const volatile uint32_t* const pseq = v.io_.pseq.h;
    const auto in = [&] { return *pseq >= (uint32_t) (l + 1); };
    if (!in()) {
        ++v.predict_late;
        spin_until(in, std::chrono::milliseconds(kPredictWaitMs), no_poll);
    }
    if (in()) {
        platform::device_load_fence();
        const size_t half = (size_t) ((l + 1) & 1) * (size_t) v.max_t_ * (size_t) ss.k;
        v.predict_(v.predict_user_, l + 1, v.io_.pids.h + half, v.io_.pw.h + half, T, ss.k);
    }
    v.ms_predict += ms_since(c);
}

// the last layer's GPU tier rows: no later doorbell bounds the graph's wait for them, and a spin kernel left running
// when the engine ends can leave the GPU lost until a power cycle (upstream #267); a fault of the window's stream or
// of a tier ends the wait with its reason, as a layer's does.  Then the last layer's late tiers, timed
bool Verifier::WindowRun::drain() {
    const Spun s =
        spin_until([&] { return tiers_in((uint32_t) rings); }, std::chrono::milliseconds(kTailWaitMs),
                   [&] {
                       if (const cudaError_t q = cudaStreamQuery(v.cs_); q != cudaSuccess && q != cudaErrorNotReady) {
                           err = std::string("verify: the last layer's GPU tier rows: ") + cudaGetErrorString(q);
                           return false;
                       }
                       return v.watch_ == nullptr || v.watch_(v.watch_user_, err);
                   });
    if (s == Spun::TimedOut) err = "verify: a GPU tier's rows of the last layer never came";
    if (s != Spun::Ready) return false;
    spin_until([&] { return !late.any(); }, std::chrono::milliseconds(kLateTimeMs), no_poll);
    late.settle(true);
    return true;
}

// what the window takes of a split head's part beside its picks: a drawn token's top_k lists, or the whole rows where
// the draw or the caller needs them
SplitHead::Take Verifier::WindowRun::head_take(bool sampled, const SamplerParams& p) const {
    using Take = SplitHead::Take;
    if (v.logits_wanted_) return Take::Rows;
    if (!sampled) return Take::Picks;
    const bool lists =
        head_lists() && v.sample_scratch_ != nullptr && samples_by_lists(p, v.hist_d_, T, (int) v.n_vocab_);
    return lists ? Take::Lists : Take::Rows;
}

// the second GPU's part of a split head, once this GPU has handed its input over (after the last layer)
bool Verifier::WindowRun::start_head_part(SplitHead::Take take, const SamplerParams& p) {
    ++v.hand_n_;
    const volatile uint32_t* const hand = (volatile uint32_t*) v.shead_->handoff();
    if (spin_until([&] { return *hand >= v.hand_n_; }, std::chrono::milliseconds(kTailWaitMs), no_poll) !=
        Spun::Ready) {
        err = std::string("verify: the head's input never came (") + cudaGetErrorString(cudaStreamQuery(v.cs_)) + ")";
        return release();
    }
    if (!v.shead_->submit(T, take, p, err)) return false;
    ++v.done_n_;
    return true;
}

// each token's larger logit (on equality this GPU's, the lower index), and what the draw reads of both parts joined
// here: this GPU's lists are made while the other's part runs
bool Verifier::WindowRun::join_head_part(SplitHead::Take take, const SamplerParams& p) {
    const int own = (int) v.head_rows_, vocab = (int) v.n_vocab_;
    const bool lists = take == SplitHead::Take::Lists;
    if (lists) top_k_lists(v.head_logits_, T, 0, own, vocab, nullptr, 0, p, v.sample_scratch_, v.cs_);
    if (!v.shead_->wait(v.done_n_, err)) return false;
    for (int t = 0; t < T; ++t) {
        const float v1 = ((volatile float*) v.io_.val.h)[t], v2 = ((volatile const float*) v.shead_->val())[t];
        if (v2 > v1) ((volatile int32_t*) v.io_.out.h)[t] = (int32_t) (v.shead_->split() + v.shead_->idx()[t]);
    }
    if (lists) copy_top_k_lists(v.sample_scratch_, v.shead_->lists(), T, own, vocab, p, v.cs_);
    if (take == SplitHead::Take::Rows)
        join_rows(v.head_full_, v.n_vocab_, v.head_logits_, v.head_rows_, v.shead_->logits(), T, v.cs_);
    return true;
}

// a sampled, penalized or biased request's tokens, drawn after the graph (see set_sampling) in place of the picks
bool Verifier::WindowRun::draw(SplitHead::Take take, const SamplerParams& p) {
    if (take == SplitHead::Take::Lists) {
        sample_from_lists(v.sample_scratch_, T, (int) v.n_vocab_, p, v.io_.out.d, v.cs_);
    } else {
        if (v.hist_d_ != nullptr) copy_from_mapped(v.hist_d_, v.hist_rows_, (int64_t) T * v.hist_len_, v.cs_);
        sample_tokens(v.shead_ != nullptr ? v.head_full_ : v.head_logits_, T, (int) v.n_vocab_, v.hist_d_, v.hist_len_,
                      p, v.io_.out.d, v.cs_, v.sample_scratch_);
    }
    if (cudaStreamSynchronize(v.cs_) == cudaSuccess) return true;
    err = "verify: the head sampling failed";
    return false;
}

// the head: each token's pick over the whole vocabulary, or its draw
bool Verifier::WindowRun::finish_head(int32_t* out) {
    const bool sampled = lanes_ != nullptr
                             ? lanes_sampled()
                             : v.head_sampling_ && ((!v.sampling_.greedy && v.sampling_.temperature > 0.0f) ||
                                                    v.hist_d_ != nullptr || v.sampling_.logit_bias != nullptr);
    const bool split = v.shead_ != nullptr;
    SamplerParams p = v.sampling_;
    p.counter = (uint64_t) pos0;
    const SplitHead::Take take = !split                      ? SplitHead::Take::Picks
                                 : lanes_ != nullptr && sampled ? SplitHead::Take::Rows
                                                                : head_take(sampled, p);
    if (split && !start_head_part(take, p)) return false;
    const cudaError_t se = cudaStreamSynchronize(v.cs_);
    if (se != cudaSuccess) {
        err = std::string("verify: ") + cudaGetErrorString(se);
        return false;
    }
    cudaStreamSynchronize(v.copy_);   // no host function of this window may raise flag B in the next one
    if (split && !join_head_part(take, p)) return false;
    if (sampled && lanes_ != nullptr) {
        if (!sample_lanes()) return false;
    } else if (sampled) {
        if (!draw(take, p)) return false;
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) v.io_.out.h)[t];
    if (v.prof_ != nullptr && tg.n == 1 && lanes_ == nullptr) v.prof_->add(T, g, v.n_tiers_);
    VDBG("window done\n");
    return true;
}

bool Verifier::WindowRun::lanes_sampled() const {
    for (int k = 0; k < lanes_->G; ++k) {
        const int lane = lanes_->groups[k].lane;
        const SamplerParams& sp = v.lane_sp_[(size_t) lane];
        if ((!sp.greedy && sp.temperature > 0.0f) || v.lane_hist_len_[(size_t) lane] > 0) return true;
    }
    return false;
}

// each sampled lane's rows drawn again with its own sampler: row t of a lane at p0 by Philox(seed, p0 + t), its
// penalties from its own history rows
bool Verifier::WindowRun::sample_lanes() {
    const float* logits = v.shead_ != nullptr ? v.head_full_ : v.head_logits_;
    for (int k = 0; k < lanes_->G; ++k) {
        const LaneRows& r = lanes_->groups[k];
        SamplerParams sp = v.lane_sp_[(size_t) r.lane];
        const int hl = v.lane_hist_len_[(size_t) r.lane];
        if (!((!sp.greedy && sp.temperature > 0.0f) || hl > 0)) continue;
        sp.counter = (uint64_t) lanes_->pos0[k];
        sp.logit_bias = nullptr;   // no logit_bias on lanes: callers refuse or handle it before lane promotion
        int32_t* hist = nullptr;
        if (hl > 0 && v.lane_hist_d_ != nullptr) {
            const size_t at = (size_t) r.row0 * (size_t) v.lane_hist_stride_;
            hist = v.lane_hist_d_ + at;
            copy_from_mapped(hist, v.lane_hist_rows_ + at, (int64_t) r.n * hl, v.cs_);
        }
        sample_tokens(logits + (size_t) r.row0 * (size_t) v.n_vocab_, r.n, (int) v.n_vocab_, hist, hist ? hl : 0, sp,
                      v.io_.out.d + r.row0, v.cs_);
    }
    if (cudaStreamSynchronize(v.cs_) != cudaSuccess) {
        err = "verify: the lanes' head sampling failed";
        return false;
    }
    return true;
}

// on a failure every wait of the graph passes, so it runs to its end before the next window resets the flags: the
// flags held at their top until it has ended (a GPU tier's share still under way stores its ring over its flag)
bool Verifier::WindowRun::release() {
    for (int grp = 0; grp < 2; ++grp)
        for (int i = 0; i < kTierListHeader; ++i) v.io_.list2.h[grp * v.list2_stride_ + i] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    platform::device_store_fence();
    release_flags(flags, kHostFlags, v.cs_);
    v.released_ = true;
    return false;
}

bool Verifier::WindowRun::tiers_in(uint32_t want) const {
    for (int t = 0; t < v.n_tiers_; ++t)
        if (*(volatile uint32_t*) v.sink_.tier_flag[t] < want) return false;
    return true;
}

Verifier::TokenGroups Verifier::token_groups(int T, bool lanes) const {
    const int n = !lanes && split_ && T >= 2 ? 2 : 1;
    return {n, {0, (T + 1) / 2}, {n == 2 ? (T + 1) / 2 : T, T}};
}

bool Verifier::predicts(int64_t l, int n_groups) const {
    return predict_ != nullptr && n_groups == 1 && l + 1 < g_->n_layers;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (released_) {
        err = kReleased;
        return false;
    }
    if (T < 1 || T > max_t_) {
        err = "verify: window size out of range";
        return false;
    }
    if (pos0 + T > ss_->qsa_states[0].max_cells) {
        err = "verify: the window runs past the context";
        return false;
    }
    if (exec_[1] == nullptr) {
        err = "verify: the windows' graphs are not captured (capture_all)";
        return false;
    }
    // another session's graphs at their first use (session 0's are capture_all's)
    if ((window_exec(T) == nullptr || commit_exec() == nullptr) &&
        (cudaStreamSynchronize(cs_) != cudaSuccess || !capture(T, err) || !capture_commit(err)))
        return false;
    last_was_lanes_ = false;
    return WindowRun(*this, T, pos0, err).run(tokens, pool, user, out);
}

void Verifier::set_taps(const std::vector<int64_t>& layers, float* out) {
    before_capture("set_taps");
    tap_of_.assign((size_t) g_->n_layers, -1);
    for (size_t k = 0; k < layers.size(); ++k)
        if (layers[k] >= 0 && layers[k] < g_->n_layers) tap_of_[(size_t) layers[k]] = (int) k;
    n_taps_ = (int) layers.size();
    taps_ = out;
}

bool Verifier::copy_logits(int T, float* out, std::string& err) const {
    if (shead_ != nullptr && !logits_wanted_) {
        err = "verify: the logits need set_logits_wanted";
        return false;
    }
    const float* src = shead_ != nullptr ? head_full_ : head_logits_;
    if (cudaMemcpyAsync(out, src, (size_t) T * (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs_) !=
            cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("verify: reading the logits back: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void Verifier::print_profile() const {
    if (prof_ != nullptr) prof_->print(n_tiers_);
}

void Verifier::ple_ahead(int t, int32_t token) {
    SessionState& ss = *ss_;
    if (!ss.ple.ready() || t < 0 || t >= max_t_) return;
    ahead_tok_[t] = token;
    int32_t prev[2] = {t >= 2 ? ahead_tok_[t - 2] : ss.ple_prev[t], t >= 1 ? ahead_tok_[t - 1] : ss.ple_prev[1]};
    uint32_t rows[PLE_N_HEADS];
    ngram_rows(&token, prev, 1, ss.ple.consts, rows);
    ss.ple.table->ahead(t, rows);
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = io_.plan.h + (size_t) grp * (size_t) plan_i32_;
    const lamina::kernels::PlanLayout at{cap};
    sink_.counts = base;
    sink_.dst = base + at.dst();
    sink_.tok = base + at.tok();
    sink_.ptr2 = (unsigned long long*) (base + at.ptr2());
    sink_.start2 = base + at.start2();
    const int64_t per = token_groups(last_t_, last_was_lanes_).staging_blobs();
    sink_.staging =
        staging_ != nullptr ? (unsigned long long) (staging_ + (size_t) (grp * per) * hits_.layout->max_blob) : 0;
    sink_.staging_cap = per;   // (the PCIe groups' bound in Direct mode too)
    if (n_tiers_ > 0) {
        sink_.gpu2_list = io_.list2.h + (size_t) grp * (size_t) list2_stride_;
        for (int t = 0; t < n_tiers_; ++t) sink_.tier_flag[t] = tier_flag(grp, t);
        sink_.ring = cur_layer_ + 1;
    }
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
#if defined(_WIN32)
    volatile long* f = (volatile long*) flag;
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value &&
           !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// The PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) {
        raise_flag(v->io_.flagB.h + v->cur_group_, want);
        return;
    }
    uint8_t* stage = (uint8_t*) v->sink_.staging;   // this group's half in a split window
    for (int i = 0; i < n; ++i)
        cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->io_.flagB.h + v->cur_group_;
    fs.value = want;
    cudaLaunchHostFunc(
        v->copy_,
        [](void* p) {
            FlagSet* s = (FlagSet*) p;
            raise_flag(s->flag, s->value);
        },
        &fs);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    platform::device_store_fence();
    *(volatile uint32_t*) v->io_.flagA.h = v->cur_layer_ + 1;
}

bool Verifier::commit(int n_keep, std::string& err, bool wait) {
    if (released_) {
        err = kReleased;
        return false;
    }
    if (n_keep < 1 || n_keep > last_t_ || last_was_lanes_) {
        err = last_was_lanes_ ? "verify: the last window was a lane window (commit_lanes)"
                              : "verify: commit count out of range";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    io_.commit.h[0] = n_keep;
    io_.commit.h[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) io_.commit.h[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ > 1) {   // a one-token window has advanced the state itself (WindowRecorder::gdn)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const cudaError_t le = cudaGraphLaunch(commit_exec(), cs_);
        if (le != cudaSuccess) {
            err = std::string("verify: commit launch: ") + cudaGetErrorString(le);
            return false;
        }
        (void) cudaStreamQuery(cs_);   // submit now, not at the next driver call
        commit_pending_ = true;
    }
    for (int t = 0; t < n_keep; ++t) {
        ss_->ple_prev[0] = ss_->ple_prev[1];
        ss_->ple_prev[1] = last_tokens_[t];
    }
    ms_commit += ms_since(t0);
    return !wait || wait_commit(err);
}

bool Verifier::wait_commit(std::string& err) {
    if (!commit_pending_) return true;
    const Clock::time_point t0 = Clock::now();
    commit_pending_ = false;
    const cudaError_t se = cudaStreamSynchronize(cs_);
    ms_commit += ms_since(t0);
    if (se != cudaSuccess) {
        err = std::string("verify: commit: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

// ================================ LANES ================================

bool Verifier::init_sessions(const std::vector<SessionState*>& lanes, const std::vector<const int32_t*>& positions,
                             std::string& err) {
    if (lanes.size() < 2) return true;
    if (exec_[1] == nullptr || cur_ != 0 || lanes[0] != ss_) {
        err = "verify: the sessions come after capture_all, init's session first";
        return false;
    }
    for (const SessionState* l : lanes)
        if (l == nullptr || l->qsa_states == nullptr || l->qsa_states[0].max_cells != ss_->qsa_states[0].max_cells ||
            l->k != ss_->k || l->ple.ready() != ss_->ple.ready()) {
            err = "verify: a session is not carved as the verifier's own";
            return false;
        }
    const size_t n = lanes.size(), words = 2 + (size_t) max_t_;
    const size_t tails = n * (size_t) g_->n_qsa_layers() * (size_t) d_.TS * sizeof(float);
    const size_t commit_at = (tails + 255) & ~(size_t) 255;
    if (!lane_buf_.alloc(commit_at + n * words * sizeof(int32_t)) ||
        !lane_commit_io_.alloc(n * words * sizeof(int32_t) + 16)) {
        err = "verify: the lanes' buffers do not fit";
        return false;
    }
    lane_tail_ = (float*) lane_buf_.get();
    lane_commit_ = (int32_t*) ((uint8_t*) lane_buf_.get() + commit_at);
    for (size_t i = 0; i < n * words; ++i) lane_commit_io_.h[i] = -1;
    sess_ = lanes;
    mrope_ = positions;
    mrope_.resize(lanes.size(), nullptr);
    more_.resize(lanes.size() - 1);
    lamina::kernels::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    lane_sp_.assign(n, greedy);
    lane_hist_len_.assign(n, 0);
    std::fprintf(stderr, "lamina verify: %zu sessions, a window's rows shared among those that decode together\n", n);
    return true;
}

void Verifier::set_lane_sampling(int lane, const lamina::kernels::SamplerParams& sp, int history_len) {
    if (lane < 0 || lane >= (int) lane_sp_.size()) return;
    lane_sp_[(size_t) lane] = sp;
    lane_hist_len_[(size_t) lane] = history_len;
}

// a lane layout's commit: per lane, the GDN replay of its kept rows, the indexer's tail restored and its kept keys
// appended again, the PLE history set to its last kept row's snapshot (the lane's words: lane_commit_)
bool Verifier::capture_lane_commit(const std::vector<LaneRows>& groups, GraphExec& exec, std::string& err) {
    const ModelGeometry& g = *g_;
    const WindowDims& d = d_;
    const int64_t words = 2 + d.MT;
    const auto record = [&] {
        copy_from_mapped(lane_commit_, lane_commit_io_.d, (int64_t) sess_.size() * words, cs_);
        for (const LaneRows& r : groups) {
            SessionState& ls = *sess_[(size_t) r.lane];
            const int32_t* cw = lane_commit_ + (size_t) r.lane * (size_t) words;
            const size_t o = (size_t) r.row0;
            int64_t qsa_index = 0, gdn_index = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                if (!is_qsa_layer(g, l)) {
                    const GdnLayerState st = gdn_layer_state(ls, g, gdn_index);
                    const size_t at = (size_t) gdn_index * (size_t) d.MT;
                    gdn_conv_commit(st.conv, qkv_L_ + (at + o) * (size_t) d.C, (int) d.C, cw, cs_);
                    gdn_step_commit(st.state, h_L_ + (at + o) * (size_t) d.C, (int) d.C,
                                    gate_L_ + (at + o) * (size_t) d.HV, beta_L_ + (at + o) * (size_t) d.HV, (int) d.HK,
                                    (int) d.HV, r.n, cw, cs_);
                    ++gdn_index;
                } else {
                    const QsaState& st = ls.qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, lane_tail(r.lane, qsa_index), d.TS, cs_);
                    native_qsa_indexer_append_multi(
                        idx_raw_L_ + ((size_t) qsa_index * (size_t) d.MT + o) * (size_t) d.ID, cw + 2, 1, r.n,
                        (const float*) layers_[(size_t) l].idx_k_norm->data, EPS, qsa_indexer_buffers(st), d.s,
                        st.max_cells, rope_scaling(), cs_, nullptr, mrope_[(size_t) r.lane]);
                    ++qsa_index;
                }
            }
            if (ls.ple.ready()) copy_indexed(ls.ple.hist, hist_snap_ + o * (size_t) d.HS, d.HS, cw + 1, d.HS, cs_);
        }
        return true;
    };
    return capture_graph(cs_, exec, "verify: a lane window's commit", err, record);
}

Verifier::LaneGraphs* Verifier::lane_graphs(const LaneRows* groups, int G, std::string& err) {
    std::vector<int> key;
    for (int k = 0; k < G; ++k) {
        key.push_back(groups[k].lane);
        key.push_back(groups[k].n);
    }
    if (const auto it = lane_graphs_.find(key); it != lane_graphs_.end()) {
        it->second.used = ++lane_clock_;
        return &it->second;
    }
    // a new layout: captured on the idle stream, the least recently used one given up past kLaneGraphs
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("verify: ") + cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    if (lane_graphs_.size() >= (size_t) kLaneGraphs) {
        auto oldest = lane_graphs_.begin();
        for (auto it = lane_graphs_.begin(); it != lane_graphs_.end(); ++it)
            if (it->second.used < oldest->second.used) oldest = it;
        lane_graphs_.erase(oldest);
    }
    const std::vector<LaneRows> rows(groups, groups + G);
    int T = 0;
    for (const LaneRows& r : rows) T += r.n;
    LaneGraphs lg;
    ++lane_captures;
    std::string what = "verify: a lane window of " + std::to_string(T) + " rows";
    if (!capture_graph(
            cs_, lg.window, what, err, [&] { return WindowRecorder(*this, T, cs_, err, &rows).record(); },
            "verify_lanes_" + std::to_string(T)) ||
        !capture_lane_commit(rows, lg.commit, err))
        return nullptr;
    lg.used = ++lane_clock_;
    std::fprintf(stderr, "lamina verify: captured a lane window of %d rows in %d lanes (%lld lane captures so far)\n",
                 T, G, (long long) lane_captures);
    return &(lane_graphs_[key] = std::move(lg));
}

bool Verifier::run_lanes(const LaneRows* groups, int G, const int32_t* tokens, const int64_t* pos0, PoolMultiFn pool,
                         void* user, int32_t* out, std::string& err) {
    if (released_) {
        err = kReleased;
        return false;
    }
    if (sess_.size() < 2 || G < 1) {
        err = "verify: no lanes (init_sessions)";
        return false;
    }
    int T = 0;
    std::vector<char> seen(sess_.size(), 0);
    for (int k = 0; k < G; ++k) {
        const LaneRows& r = groups[k];
        if (r.lane < 0 || r.lane >= (int) sess_.size() || seen[(size_t) r.lane] || r.n < 1 || r.row0 != T) {
            err = "verify: a lane window's groups are out of order";
            return false;
        }
        seen[(size_t) r.lane] = 1;
        if (pos0[k] < 0 || pos0[k] + r.n > sess_[(size_t) r.lane]->qsa_states[0].max_cells) {
            err = "verify: a lane's window runs past the context";
            return false;
        }
        T += r.n;
    }
    if (T > max_t_) {
        err = "verify: a lane window's rows past the window's";
        return false;
    }
    LaneGraphs* lg = lane_graphs(groups, G, err);
    if (lg == nullptr) return false;
    const LaneRun lr{groups, G, pos0, lg->window.get()};
    last_was_lanes_ = true;
    last_lanes_.assign(groups, groups + G);
    last_lane_pos_.assign(pos0, pos0 + G);
    last_lane_graphs_ = lg;
    return WindowRun(*this, T, 0, err, &lr).run(tokens, pool, user, out);
}

int Verifier::lane_nonfinite(int g) {
    if (!last_was_lanes_ || g < 0 || g >= (int) last_lanes_.size()) return -1;
    const LaneRows& r = last_lanes_[(size_t) g];
    if (!nan_guard_) return -1;
    ++guard_calls_;
    if (std::find(nan_inject_.begin(), nan_inject_.end(), guard_calls_) != nan_inject_.end()) return 0;
    for (int t = 0; t < r.n; ++t)
        if (((volatile const uint32_t*) io_.bad.h)[r.row0 + t] != 0 ||
            (shead_ != nullptr && ((volatile const uint32_t*) shead_->nonfinite())[r.row0 + t] != 0))
            return t;
    return -1;
}

bool Verifier::commit_lanes(const int* keep, std::string& err) {
    if (released_) {
        err = kReleased;
        return false;
    }
    if (!last_was_lanes_ || last_lane_graphs_ == nullptr) {
        err = "verify: no lane window to commit";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    const size_t words = 2 + (size_t) max_t_;
    for (size_t k = 0; k < last_lanes_.size(); ++k) {
        const LaneRows& r = last_lanes_[k];
        if (keep[k] < 1 || keep[k] > r.n) {
            err = "verify: a lane's commit count out of range";
            return false;
        }
        int32_t* w = lane_commit_io_.h + (size_t) r.lane * words;
        w[0] = keep[k];
        w[1] = keep[k] - 1;
        for (int t = 0; t < max_t_; ++t) w[2 + t] = t < keep[k] ? (int32_t) (last_lane_pos_[k] + t) : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (const cudaError_t le = cudaGraphLaunch(last_lane_graphs_->commit, cs_); le != cudaSuccess) {
        err = std::string("verify: a lane commit's launch: ") + cudaGetErrorString(le);
        return false;
    }
    for (size_t k = 0; k < last_lanes_.size(); ++k) {   // each lane's PLE token window, by its kept tokens
        const LaneRows& r = last_lanes_[k];
        SessionState& ls = *sess_[(size_t) r.lane];
        for (int t = 0; t < keep[k]; ++t) {
            ls.ple_prev[0] = ls.ple_prev[1];
            ls.ple_prev[1] = ((volatile const int32_t*) io_.tok.h)[r.row0 + t];
        }
    }
    last_was_lanes_ = false;   // (committed: neither commit takes it again)
    last_lane_graphs_ = nullptr;
    const cudaError_t se = cudaStreamSynchronize(cs_);
    ms_commit += ms_since(t0);
    if (se != cudaSuccess) {
        err = std::string("verify: a lane commit: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

}   // namespace lamina::core
