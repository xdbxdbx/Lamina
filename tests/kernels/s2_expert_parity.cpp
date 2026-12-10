// tests/kernels/s2_expert_parity.cpp - moe_grouped_s2, the draft layer's routed Q2_0 experts (core/mtp.cpp: the IQ3_S
// and UD-Q4_K_XL configs' draft layer, every draft step), against FP64 on synthetic experts: their blobs q2_blob's from
// random GGUF Q2_0 blocks, their weights as ggml's to_float reads those blocks.  A window of 8 tokens routed to 4 of 6
// experts each (one expert in every token: a group of 8 entries, the most a group holds) through moe_group_resident;
// each stage against FP64 from its own input: the gate and up sums from the activations' blocks (quantize_q8_0_scaled),
// the intermediate's blocks within half a step of SwiGLU of those sums, the down rows from the intermediate's blocks.
// Then each token alone: its rows bitwise the window's (an entry's result does not depend on its group).  With
// LAMINA_S2_SWIGLU_Q8=0 the same through SwiGLU's and the quantizer's two launches, SwiGLU written over the gate sums:
// it within the gate's error of SwiGLU of FP64's gate.  A GPU, well under a second; no device: skipped (77).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace K = lamina::kernels;
namespace X = lamina::kernels::cpu;

namespace {

constexpr int kExperts = 6;   // resident at base + id * BLOB
constexpr int kTokens = 8;    // the window
constexpr int kPicks = 4;     // experts a token
constexpr int kEntries = kTokens * kPicks;
constexpr int kChunk = lamina::kQ8Values;
// a sum's error against FP64, of its magnitude (the sum of |w x|): float products and a warp's partial sums, under 6e-7
constexpr double kTol = 1e-6;
constexpr double kSiluTol = 1e-5;    // SwiGLU's float error, of |h| (__expf, the division)
constexpr double kSiluSlope = 1.1;   // silu's slope at most (1.0998)

double silu(double x) { return x / (1.0 + std::exp(-x)); }

int g_fail = 0;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        const cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                       \
            std::printf("FAIL: %s: %s\n", #x, cudaGetErrorString(e_));                                                 \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

void check(bool ok, const char* what, int entry, int row, double got, double want) {
    if (ok) return;
    if (++g_fail <= 8) std::printf("    %s: entry %d row %d: %.9g against %.9g\n", what, entry, row, got, want);
}

/// n random Q2_0 blocks in the GGUF layout: an fp16 scale in [0.01, 0.03], then 16 bytes of codes
std::vector<uint8_t> q2_blocks(size_t n, std::mt19937& rng) {
    std::vector<uint8_t> b(n * X::BB);
    std::uniform_real_distribution<float> scale(0.01f, 0.03f);
    for (size_t i = 0; i < n; ++i) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(scale(rng));
        std::memcpy(&b[i * X::BB], &d, 2);
        for (int j = 2; j < X::BB; ++j) b[i * X::BB + j] = (uint8_t) rng();
    }
    return b;
}

/// rows of `cols` values of GGUF Q2_0 blocks, as ggml's to_float reads them
std::vector<float> q2_floats(const std::vector<uint8_t>& blocks, int rows, int cols) {
    const ggml_to_float_t to_float = ggml_get_type_traits(GGML_TYPE_Q2_0)->to_float;
    std::vector<float> w((size_t) rows * cols);
    const size_t row_bytes = (size_t) cols / X::QK * X::BB;
    for (int r = 0; r < rows; ++r) to_float(blocks.data() + r * row_bytes, w.data() + (size_t) r * cols, cols);
    return w;
}

/// n values of Q8_0 blocks with fp32 scales (quantize_q8_0_scaled's): a code times its block's scale
std::vector<double> q8_values(const uint8_t* blocks, const float* scales, int n) {
    std::vector<double> v((size_t) n);
    for (int j = 0; j < n; ++j)
        v[(size_t) j] =
            (double) (int8_t) blocks[(size_t) j / kChunk * lamina::kQ8_0Bytes + 2 + j % kChunk] * scales[j / kChunk];
    return v;
}

struct Sum {
    double v, mag;
};
Sum dot(const float* w, const double* x, int n) {
    Sum s{0, 0};
    for (int i = 0; i < n; ++i) {
        s.v += w[i] * x[i];
        s.mag += std::fabs(w[i] * x[i]);
    }
    return s;
}
double g_worst = 0;   // the largest error of a sum, of its magnitude
bool near(double got, const Sum& want) {
    const double err = std::fabs(got - want.v);
    if (want.mag > 0) g_worst = std::max(g_worst, err / want.mag);
    return err <= kTol * want.mag + 1e-30;
}

struct Device {
    uint8_t *blobs = nullptr, *xq = nullptr, *scratch = nullptr;
    float *x = nullptr, *xs = nullptr, *out = nullptr;
    int32_t *ids = nullptr, *grp_start = nullptr, *counts = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    unsigned long long* grp_ptr = nullptr;
    cudaStream_t s = nullptr;
};

/// tokens rows of x (device) through the experts: their activations' blocks, the groups, moe_grouped_s2's rows
void run(Device& d, const float* x, const int32_t* ids, int tokens) {
    const int entries = tokens * kPicks;
    K::quantize_q8_0_scaled(x, d.xq, d.xs, (int64_t) tokens * X::H, d.s);
    K::moe_group_resident(ids, entries, kPicks, d.blobs, (int64_t) X::BLOB, d.grp_ptr, d.grp_start, d.counts, d.ent_dst,
                          d.ent_tok, d.s);
    K::moe_grouped_s2(d.grp_ptr, d.grp_start, d.counts, d.ent_dst, d.ent_tok, entries, entries, d.xq, d.xs, d.scratch,
                      d.out, d.s);
    CK(cudaStreamSynchronize(d.s));
}

template <typename T> std::vector<T> fetch(const void* p, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

}   // namespace

int main() {
    std::printf("s2_expert_parity\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261210);
    // the experts: GGUF blocks, their blobs, ggml's weights (gate/up: the gate's FF rows then the up's)
    std::vector<uint8_t> blobs((size_t) kExperts * X::BLOB);
    std::vector<std::vector<float>> wgu, wd;
    for (int e = 0; e < kExperts; ++e) {
        const auto gu = q2_blocks((size_t) 2 * X::FF * X::SC_GU, rng), dn = q2_blocks((size_t) X::H * X::SC_D, rng);
        K::q2_blob(gu.data(), dn.data(), blobs.data() + (size_t) e * X::BLOB);
        wgu.push_back(q2_floats(gu, 2 * X::FF, X::H));
        wd.push_back(q2_floats(dn, X::H, X::FF));
    }
    // the routing: expert 0 in every token (a group of kTokens entries), the others drawn
    std::vector<int32_t> ids;
    for (int t = 0; t < kTokens; ++t) {
        std::vector<int32_t> e(kExperts);
        std::iota(e.begin(), e.end(), 0);
        std::shuffle(e.begin() + 1, e.end(), rng);
        std::shuffle(e.begin(), e.begin() + kPicks, rng);
        ids.insert(ids.end(), e.begin(), e.begin() + kPicks);
    }
    std::vector<float> x((size_t) kTokens * X::H);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto& v : x) v = normal(rng);
    for (size_t i = 0; i < x.size(); i += 97) x[i] *= 20.0f;                 // outliers set some blocks' scales
    std::fill(x.begin() + 3 * X::H + 64, x.begin() + 3 * X::H + 96, 0.0f);   // an all-zero block

    Device d;
    const uint64_t scratch_bytes = K::moe_hit_grouped_scratch_bytes(kEntries, X::FF);
    CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
    CK(cudaMalloc((void**) &d.blobs, blobs.size()));
    CK(cudaMalloc((void**) &d.x, x.size() * sizeof(float)));
    CK(cudaMalloc((void**) &d.xq, x.size() / kChunk * lamina::kQ8_0Bytes));
    CK(cudaMalloc((void**) &d.xs, x.size() / kChunk * sizeof(float)));
    CK(cudaMalloc((void**) &d.ids, ids.size() * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d.grp_ptr, kEntries * sizeof(unsigned long long)));
    CK(cudaMalloc((void**) &d.grp_start, (kEntries + 1) * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d.counts, 2 * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d.ent_dst, kEntries * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d.ent_tok, kEntries * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d.scratch, scratch_bytes));
    CK(cudaMalloc((void**) &d.out, (size_t) kEntries * X::H * sizeof(float)));
    CK(cudaMemcpy(d.blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // ---- the window
    run(d, d.x, d.ids, kTokens);
    const auto xq = fetch<uint8_t>(d.xq, x.size() / kChunk * lamina::kQ8_0Bytes);
    const auto xs = fetch<float>(d.xs, x.size() / kChunk);
    const auto counts = fetch<int32_t>(d.counts, 2);
    const auto ent_dst = fetch<int32_t>(d.ent_dst, kEntries);
    const auto ent_tok = fetch<int32_t>(d.ent_tok, kEntries);
    const auto scratch = fetch<uint8_t>(d.scratch, scratch_bytes);
    const auto out = fetch<float>(d.out, (size_t) kEntries * X::H);
    // the scratch's regions (s2_expert_grouped.hpp): every entry's gate (in the two launches SwiGLU's value) then every
    // entry's up, the intermediate's blocks, their scales, each from a 16-byte boundary
    const char* fused = std::getenv("LAMINA_S2_SWIGLU_Q8");
    const bool two_launches = fused != nullptr && fused[0] == '0';
    const auto up16 = [](size_t b) { return (b + 15) & ~(size_t) 15; };
    const float* gate_up = reinterpret_cast<const float*>(scratch.data());
    const uint8_t* hq = scratch.data() + up16((size_t) kEntries * 2 * X::FF * sizeof(float));
    const float* hs =
        reinterpret_cast<const float*>(hq + up16((size_t) kEntries * X::FF / kChunk * lamina::kQ8_0Bytes));
    int groups = 0;
    for (int e = 0; e < kExperts; ++e) groups += std::count(ids.begin(), ids.end(), e) > 0;
    if (counts[0] != groups || counts[1] != kEntries) {
        std::printf("FAIL: moe_group_resident: %d groups and %d entries, not %d and %d\n", counts[0], counts[1], groups,
                    kEntries);
        return 1;
    }
    std::vector<int> seen(kEntries, 0);
    for (int e = 0; e < kEntries; ++e) {
        const int dst = ent_dst[(size_t) e], tok = ent_tok[(size_t) e];
        if (dst < 0 || dst >= kEntries || tok != dst / kPicks || seen[(size_t) dst]++) {
            std::printf("FAIL: moe_group_resident: entry %d writes row %d for token %d\n", e, dst, tok);
            return 1;
        }
        const int ex = ids[(size_t) dst];
        const auto xhat = q8_values(xq.data() + (size_t) tok * X::H / kChunk * lamina::kQ8_0Bytes,
                                    xs.data() + (size_t) tok * X::H / kChunk, X::H);
        const float* g = gate_up + (size_t) e * X::FF;
        const float* u = gate_up + (size_t) (kEntries + e) * X::FF;
        const uint8_t* hb = hq + (size_t) e * X::FF / kChunk * lamina::kQ8_0Bytes;
        const float* hsc = hs + (size_t) e * X::FF / kChunk;
        for (int r = 0; r < X::FF; ++r) {
            const Sum wg = dot(wgu[(size_t) ex].data() + (size_t) r * X::H, xhat.data(), X::H);
            const Sum wu = dot(wgu[(size_t) ex].data() + (size_t) (X::FF + r) * X::H, xhat.data(), X::H);
            check(near(u[r], wu), "up", e, r, u[r], wu.v);
            double h;   // SwiGLU's value, which the intermediate's blocks hold within half a step
            if (two_launches) {
                h = g[r];
                const double want = silu(wg.v) * u[r];
                check(std::fabs(h - want) <= kSiluSlope * std::fabs(u[r]) * kTol * wg.mag + kSiluTol * std::fabs(want),
                      "SwiGLU", e, r, h, want);
            } else {
                check(near(g[r], wg), "gate", e, r, g[r], wg.v);
                h = silu(g[r]) * u[r];
            }
            const double s = hsc[r / kChunk],
                         hhat = (double) (int8_t) hb[r / kChunk * lamina::kQ8_0Bytes + 2 + r % kChunk] * s;
            check(std::fabs(hhat - h) <= 0.5 * s * (1 + 1e-6) + kSiluTol * std::fabs(h) + 1e-30, "intermediate", e, r,
                  hhat, h);
        }
        const auto hhat = q8_values(hb, hsc, X::FF);
        for (int r = 0; r < X::H; ++r) {
            const Sum want = dot(wd[(size_t) ex].data() + (size_t) r * X::FF, hhat.data(), X::FF);
            const float got = out[(size_t) dst * X::H + r];
            check(near(got, want), "down", e, r, got, want.v);
        }
    }
    std::printf("  %s the window: %d groups, %d entries; %s, up, the intermediate and down against FP64 (a sum's error"
                " %.1e of its magnitude at most)\n",
                g_fail ? "FAIL" : "ok  ", groups, kEntries, two_launches ? "SwiGLU in two launches" : "gate", g_worst);

    // ---- each token alone: its rows the window's, bit for bit
    int alone = 0;
    for (int t = 0; t < kTokens; ++t) {
        CK(cudaMemsetAsync(d.out, 0xff, (size_t) kPicks * X::H * sizeof(float), d.s));
        run(d, d.x + (size_t) t * X::H, d.ids + t * kPicks, 1);
        const auto one = fetch<float>(d.out, (size_t) kPicks * X::H);
        alone += std::memcmp(one.data(), out.data() + (size_t) t * kPicks * X::H, one.size() * sizeof(float)) != 0;
    }
    std::printf("  %s each token alone: %d of %d differ from the window's rows\n", alone ? "FAIL" : "ok  ", alone,
                kTokens);
    g_fail += alone;
    return g_fail ? 1 : 0;
}
