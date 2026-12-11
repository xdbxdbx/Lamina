// tests/kernels/qsa_parity.cpp - the QSA kernels the engine runs against float64 host references: the K/V append
// (kv_append_steps), the indexer (native_qsa_indexer_append_multi), the block scores and the selection
// (qsa_block_scores, qsa_block_topk) and the decode attention with its gate (qsa_decode_attn_batch).
//
// The readings a prose transcription gets WRONG, each of which produces a well-formed result of the right shape,
// are computed here the wrong way round AND required to differ MATERIALLY before the kernel is judged against
// the right one - a test that only does the second half passes against either reading:
//
//   1. `pooled[b]` is rotated at the block's FIRST cell, not its LAST; both give a unit-norm vector and the
//      same downstream shape.  The cells sit at positions from a base of 100, not 0, so the base is observable too.
//   2. Pool THEN norm (`rms_norm(mean(x))`) and not norm THEN pool (`mean(rms_norm(x))`).  The source
//      is explicit, and the two differ whenever the four cells have different magnitudes.
//   3. The spare slot's key is `rms_norm(raw[0])` - cell ZERO - and not the last raw key, and the tail cells
//      map to THAT slot and not to the last complete block.
//   4. The raw indexer keys pass through FP16 first, as the reference's cache holds them.
//   5. The indexer's Relu is PER HEAD, summed afterwards.  `relu(sum_h dot_h)` is the rival reading and
//      differs whenever any head's dot is negative.
//   6. The q -> kv head map is `q / 12` (integer division), NOT `q % 2`.  With 24 and 2 the two give
//      [0 x12, 1 x12] and [0,1,0,1,...].
//   7. The attention reads ONLY the selected cells: an unselected cell has weight exactly zero even when it would
//      score highest - the loud-cell fixture.
//   8. `attn *= sigmoid(gate)` with the gate taken from the SECOND half of each head's 2*head_dim block.
//   9. The KV cache is PAGED and the page table is not assumed to be the identity: the pool is written at page_size
//      1, 4 and 512 with a REVERSED table and read back through the declared layout, against two rivals (linear,
//      i.e. the table ignored; and cell-major inside the page).
//
// THE METRIC.  Both sums here - the indexer's sum of four relu'd dots and the attention's weighted sum of value rows
// - cancel, so a plain |want-got|/|want| reports the condition number instead of the arithmetic.  Where a sum is
// compared below, the denominator is the magnitude of the TERMS.
//
// WHAT SETS EACH TOLERANCE, because a tolerance nobody can explain is one nobody can tighten:
//   * the fp16 converter, the pool contents, the indexer's raw tail and the selected ids: EXACT.  The only
//     arithmetic in the first three is a conversion, which section 0 checks against numpy's float16 over 395
//     vectors covering ties in both directions, subnormals and overflow - an oracle sharing no code with it -
//     plus all 65,536 fp16 patterns in the reverse direction.  A different selected cell is a different attention
//     input.
//   * the pooled block keys: kPoolTol of the rotation's terms, the float32 angle (p * theta_scale^pair, then
//     cosf / sinf) against the reference's float64 one; the spare key, rotated at position 0 (the identity), kSpareTol.
//   * the block scores: kScoreTol of Sum|dot_h|, float32 128-term dots.
//   * the attention and its gate against a reference reading the SAME fp16 cache: kAttnTol, float32 sums and the
//     online softmax's rescaling.  This is the KERNEL's number; the fp16 cache's own cost (the reference over the
//     float32 keys) is reported and held to 1e-3 apart from it, so a kernel bug cannot hide inside it.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kn = lamina::kernels;
using kn::f16_from_f32;
using kn::f32_from_f16;

constexpr double kApart = 0.05;   // a rival reading differs from the right one by more (relative L1)
constexpr double kPoolTol = 1e-4;
constexpr double kSpareTol = 1e-6;
constexpr double kScoreTol = 1e-6;
constexpr double kAttnTol = 1e-5;
constexpr double kCacheCost = 1e-3;         // the fp16 cache's own cost, the phase's bound for FP16 paths
constexpr double kPrecisionMargin = 10.0;   // a rounding rival observable: apart by this times the bound
constexpr float kTailBias = 1e9f;           // the incomplete tail block's score bias (llama.cpp's causal decode input)

int g_bad = 0;
std::string pct(double rel) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f%% apart", rel * 100.0);
    return b;
}
void verdict(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %-52s %-6s %s\n", name.c_str(), ok ? "yes" : "*** NO ***", detail.c_str());
    if (!ok) ++g_bad;
}
void require(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %-52s %-6s %s\n", name.c_str(), ok ? "ok" : "*** BAD ***", detail.c_str());
    if (!ok) ++g_bad;
}
/// a kernel's distance from the reference, shown and judged within `tol`
void within(const std::string& name, double v, const char* unit, double tol) {
    std::printf("  %-52s %s %.3e%s\n", name.c_str(), unit, v, v <= tol ? "" : "  *** over the bound ***");
    if (!(v <= tol)) ++g_bad;
}

/// Relative error against the magnitude of the TERMS.  See the header comment.
double rel_terms(double want, double got, double terms) {
    return std::fabs(want - got) / (terms > 1e-30 ? terms : 1e-30);
}
std::vector<double> as_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }
/// the first n elements of a device buffer
template <typename T> std::vector<T> head(const DevBuf<T>& d, size_t n) {
    std::vector<T> v = d.get();
    v.resize(n);
    return v;
}
/// the value a float takes through fp16
float through_f16(float x) { return f32_from_f16(f16_from_f32(x)); }

// ================= the references, in float64 =================

/// Which of the rival readings to compute.  The defaults are the SOURCE's reading.
struct Alt {
    bool rotate_at_block_start = true;   ///< false: rotate at the block's LAST cell         (WRONG)
    bool pool_then_norm = true;          ///< false: mean of the per-cell norms              (WRONG)
    bool dead_from_first = true;         ///< false: the spare key from the LAST raw key     (WRONG)
    bool rope_raw = false;               ///< true:  rotate the raw keys before pooling      (WRONG)
    bool raw_f16 = true;                 ///< false: the raw keys kept in float32            (WRONG)
    bool relu_per_head = true;           ///< false: relu(sum of the head dots)              (WRONG)
    bool use_relu = true;                ///< false: no relu at all                          (WRONG)
    bool kv_divide = true;               ///< false: q % n_head_kv instead of q / 12          (WRONG)
    bool apply_scale = true;             ///< false: no 1/sqrt(head_dim)                      (WRONG)
    bool gate_second_half = true;        ///< false: the gate from the FIRST half             (WRONG)
    bool gate_sigmoid = true;            ///< false: silu instead of sigmoid                  (WRONG)
};

/// `rms_norm` in double, in place, scaled by `w`
void ref_rms_norm(std::vector<double>& x, const std::vector<float>& w, float eps) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / (double) x.size() + (double) eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * (double) w[i];
}

/// `rope_neox` in double: NEOX pairs (i, i + n_rot/2), partial over the first n_rot dims.
///
/// `terms`, when given, receives the magnitude of each component's TERMS - `|a c| + |b s|` where the
/// rotation subtracts - so a comparison can divide by that instead of by the result, which cancels.
void ref_rope_neox(std::vector<double>& x, double pos, int n_rot, double theta, std::vector<double>* terms = nullptr) {
    const int half = n_rot / 2;
    std::vector<double> a(x.begin(), x.begin() + half), b(x.begin() + half, x.begin() + n_rot);
    if (terms) {
        terms->assign(x.size(), 0.0);
        for (size_t i = (size_t) n_rot; i < x.size(); ++i) (*terms)[i] = std::fabs(x[i]);
    }
    for (int i = 0; i < half; ++i) {
        const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
        const double ang = pos * inv, c = std::cos(ang), s = std::sin(ang);
        x[i] = a[i] * c - b[i] * s;
        x[half + i] = a[i] * s + b[i] * c;
        if (terms) {
            (*terms)[i] = std::fabs(a[i] * c) + std::fabs(b[i] * s);
            (*terms)[half + i] = std::fabs(a[i] * s) + std::fabs(b[i] * c);
        }
    }
}

/// The indexer's inputs: each cell's raw key (float32, as the device gets it) and position, r cells a block
struct IndexerCells {
    std::vector<std::vector<float>> raw;
    std::vector<double> pos;
    int64_t r = 0;
    int64_t n_bid() const { return (int64_t) raw.size() / r; }
};

/// The block keys and the spare key, (n_bid + 1, idx_dim), the spare last
std::vector<double> ref_pooled(const IndexerCells& c, const std::vector<float>& w_kn, float eps, int n_rot,
                               double theta, const Alt& o, std::vector<double>* terms_out = nullptr) {
    const int64_t n_bid = c.n_bid(), dim = (int64_t) c.raw[0].size(), R = c.r;
    std::vector<std::vector<double>> rows(c.raw.size());
    for (size_t j = 0; j < rows.size(); ++j) {
        rows[j].resize((size_t) dim);
        for (int64_t d = 0; d < dim; ++d)
            rows[j][(size_t) d] = o.raw_f16 ? through_f16(c.raw[j][(size_t) d]) : c.raw[j][(size_t) d];
        if (o.rope_raw) ref_rope_neox(rows[j], c.pos[j], n_rot, theta);
    }
    std::vector<double> pooled((size_t) (n_bid + 1) * dim, 0.0);
    if (terms_out) terms_out->assign(pooled.size(), 0.0);
    for (int64_t b = 0; b < n_bid; ++b) {
        std::vector<double> m((size_t) dim, 0.0);
        for (int64_t i = 0; i < R; ++i) {
            std::vector<double> one = rows[(size_t) (b * R + i)];
            if (!o.pool_then_norm) ref_rms_norm(one, w_kn, eps);
            for (int64_t d = 0; d < dim; ++d) m[(size_t) d] += one[(size_t) d] / (double) R;
        }
        if (o.pool_then_norm) ref_rms_norm(m, w_kn, eps);
        std::vector<double> terms;
        ref_rope_neox(m, o.rotate_at_block_start ? c.pos[(size_t) (b * R)] : c.pos[(size_t) (b * R + R - 1)], n_rot,
                      theta, terms_out ? &terms : nullptr);
        for (int64_t d = 0; d < dim; ++d) {
            pooled[(size_t) (b * dim + d)] = m[(size_t) d];
            if (terms_out) (*terms_out)[(size_t) (b * dim + d)] = terms[(size_t) d];
        }
    }
    std::vector<double> dead = rows[o.dead_from_first ? 0 : rows.size() - 1];
    ref_rms_norm(dead, w_kn, eps);   // rotated at position 0: the identity
    for (int64_t d = 0; d < dim; ++d) pooled[(size_t) (n_bid * dim + d)] = dead[(size_t) d];
    return pooled;
}

/// The block scores, n_bid + 1 of them: `keys` (n_bid + 1, idx_dim) the block keys and the spare key last; the
/// spare's block (the incomplete tail) gets the tail bias when it has cells.  `terms`: each score's Sum |dot_h|.
std::vector<double> ref_block_scores(const std::vector<double>& keys, int64_t n_bid, const std::vector<double>& q_idx,
                                     int64_t heads, int64_t dim, int64_t n_kv, int64_t R, const Alt& o,
                                     std::vector<double>* terms = nullptr) {
    std::vector<double> out((size_t) n_bid + 1, 0.0);
    if (terms) terms->assign(out.size(), 0.0);
    for (int64_t b = 0; b <= n_bid; ++b) {
        double s = 0;
        for (int64_t h = 0; h < heads; ++h) {
            double dot = 0;
            for (int64_t d = 0; d < dim; ++d) dot += keys[(size_t) (b * dim + d)] * q_idx[(size_t) (h * dim + d)];
            s += o.use_relu && o.relu_per_head ? std::max(dot, 0.0) : dot;
            if (terms) (*terms)[(size_t) b] += std::fabs(dot);
        }
        if (o.use_relu && !o.relu_per_head) s = std::max(s, 0.0);
        if (b == n_bid && n_kv % R != 0) {
            s = (double) ((float) s + kTailBias);
            if (terms) (*terms)[(size_t) b] += kTailBias;
        }
        out[(size_t) b] = s;
    }
    return out;
}

/// Each cell's score: its block's, the incomplete tail's cells the spare block's
std::vector<double> cell_scores(const std::vector<double>& blocks, int64_t n_kv, int64_t R) {
    const int64_t n_bid = n_kv / R;
    std::vector<double> cell((size_t) n_kv);
    for (int64_t j = 0; j < n_kv; ++j) cell[(size_t) j] = blocks[(size_t) std::min(j / R, n_bid)];
    return cell;
}

/// The selection, spelled with a stable sort rather than the kernel's radix select, so the two are independent
/// implementations of one rule: score DESCENDING, ties by ASCENDING index, the first `width`, returned ascending.
std::vector<int32_t> ref_select(const std::vector<double>& scores, int64_t n_kv, int64_t width, bool dense = false) {
    std::vector<int32_t> idx((size_t) n_kv);
    for (int64_t j = 0; j < n_kv; ++j) idx[(size_t) j] = (int32_t) j;
    if (dense) return idx;
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const double sa = scores[(size_t) a], sb = scores[(size_t) b];
        if (sa != sb) return sa > sb;
        return a < b;
    });
    idx.resize((size_t) std::min(width, n_kv));
    std::sort(idx.begin(), idx.end());
    return idx;
}

/// The attention over an EXPLICIT selected set, reading K/V (cell -> n_head_kv * head_dim) from whichever table the
/// caller passes, so one piece of code runs on the float32 keys and on the fp16 cache's exact values.
std::vector<double> ref_attend(const std::vector<double>& q, const kn::QsaShapes& S, const std::vector<int32_t>& ids,
                               const std::vector<std::vector<double>>& k, const std::vector<std::vector<double>>& v,
                               const Alt& o) {
    const int64_t NH = S.n_head, NKV = S.n_head_kv, HD = S.head_dim;
    const double scale = o.apply_scale ? 1.0 / std::sqrt((double) HD) : 1.0;
    std::vector<double> out((size_t) (NH * HD), 0.0);
    for (int64_t h = 0; h < NH; ++h) {
        const int64_t kv = o.kv_divide ? h / (NH / NKV) : h % NKV;
        std::vector<double> sc(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
            double dot = 0;
            for (int64_t d = 0; d < HD; ++d)
                dot += k[(size_t) ids[j]][(size_t) (kv * HD + d)] * q[(size_t) (h * HD + d)];
            sc[j] = dot * scale;
        }
        const double mx = *std::max_element(sc.begin(), sc.end());
        double sum = 0;
        for (auto& s : sc) {
            s = std::exp(s - mx);
            sum += s;
        }
        for (int64_t d = 0; d < HD; ++d) {
            double acc = 0;
            for (size_t j = 0; j < ids.size(); ++j) acc += sc[j] * v[(size_t) ids[j]][(size_t) (kv * HD + d)];
            out[(size_t) (h * HD + d)] = acc / sum;
        }
    }
    return out;
}

/// The layer's output gate: `attn * sigmoid(gate)`, the gate from the second half of each head's block.
std::vector<double> ref_gate(const std::vector<double>& attn, const std::vector<double>& q_full, int64_t n_head,
                             int64_t head_dim, const Alt& o) {
    std::vector<double> out((size_t) (n_head * head_dim), 0.0);
    for (int64_t h = 0; h < n_head; ++h)
        for (int64_t d = 0; d < head_dim; ++d) {
            const int64_t gi = o.gate_second_half ? h * 2 * head_dim + head_dim + d : h * 2 * head_dim + d;
            const double g = q_full[(size_t) gi];
            const double s = o.gate_sigmoid ? 1.0 / (1.0 + std::exp(-g)) : g / (1.0 + std::exp(-g));
            out[(size_t) (h * head_dim + d)] = attn[(size_t) (h * head_dim + d)] * s;
        }
    return out;
}

/// {f32 bits, the fp16 bits numpy produces for it} interleaved.  Generated by
/// `scripts/_gen_f16_oracle.py` from `np.float16(np.float32(x))`: an oracle that shares no code with
/// f16_bits.hpp, which is the whole point of the table.
const uint32_t kOracle[] = {
#include "qsa_oracle_vectors.inc"
};
constexpr int kOracleN = (int) (sizeof(kOracle) / sizeof(kOracle[0])) / 2;

/// relative L1 of two vectors over [0, n)
double rel_head(const std::vector<double>& want, const std::vector<double>& got, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        num += std::fabs(got[i] - want[i]);
        den += std::fabs(want[i]);
    }
    return num / (den > 1e-300 ? den : 1e-300);
}

/// what the sections share: the geometry, the norms' eps, the rope scaling and its base, the stream (blocking: the
/// test's copies on the legacy stream order with it), the generator
struct Ctx {
    kn::QsaShapes S = kn::qsa_real_shapes();
    float eps = (float) lamina::core::kCompiledGeometry.rms_eps;
    kn::RopeScaling sc;   // the default: none, the artifact's base
    std::mt19937 rng{20260916u};
    std::normal_distribution<double> gauss{0.0, 1.0};
    cudaStream_t st = nullptr;
    float rnd(double s) { return (float) (gauss(rng) * s); }
    std::vector<float> rnd_vec(size_t n, double s) {
        std::vector<float> v(n);
        for (auto& x : v) x = rnd(s);
        return v;
    }
    /// a query's step record at position pos (qsa_step_fill), with `width` cells selected when >= 0
    std::vector<int32_t> step(int64_t pos, int64_t width = -1) const {
        std::vector<int32_t> s((size_t) kn::kStepCount);
        kn::qsa_step_fill(s.data(), pos, S);
        if (width >= 0) s[kn::kStepWidth] = (int32_t) width;
        return s;
    }
};

// ================= 0. the fp16 converter, against numpy =================
void check_f16() {
    int mism = 0, subnormal = 0;
    for (int i = 0; i < kOracleN; ++i) {
        float f;
        const uint32_t fb = kOracle[2 * i];
        std::memcpy(&f, &fb, 4);
        const uint16_t want = (uint16_t) kOracle[2 * i + 1];
        const uint16_t got = f16_from_f32(f);
        if (got != want) {
            if (mism < 5) std::printf("    f32 0x%08X -> got 0x%04X, numpy says 0x%04X\n", fb, got, want);
            ++mism;
        }
        if ((want & 0x7C00u) == 0u && (want & 0x3FFu) != 0u) ++subnormal;
    }
    require("f32->f16 matches numpy's float16 on every vector", mism == 0,
            std::to_string(kOracleN) + " vectors, " + std::to_string(subnormal) + " subnormal");
    int bad_rev = 0;
    for (int h = 0; h < 65536; ++h) {
        const int ex = (h >> 10) & 0x1F, man = h & 0x3FF;
        if (ex == 31) continue;   // inf/NaN come from the vector table above
        const double mag =
            ex == 0 ? (double) man * std::ldexp(1.0, -24) : (double) (1024 + man) * std::ldexp(1.0, ex - 25);
        const double want = (h & 0x8000) ? -mag : mag;
        if ((double) f32_from_f16((uint16_t) h) != want) {
            if (bad_rev < 5)
                std::printf("    f16 0x%04X -> %.9g, want %.9g\n", h, (double) f32_from_f16((uint16_t) h), want);
            ++bad_rev;
        }
    }
    require("f16->f32 is exact on all 65,536 bit patterns", bad_rev == 0, std::to_string(bad_rev) + " wrong");
}

// ================= 1. kv_append_steps: the paged pool, three page granules =================
void check_kv_append(Ctx& c) {
    const int64_t NKV = c.S.n_head_kv, HD = c.S.head_dim, TCELLS = 1100;   // 275 indexer blocks, 3 pages at 512
    const std::vector<float> kcur = c.rnd_vec((size_t) (TCELLS * NKV * HD), 1.0),
                             vcur = c.rnd_vec((size_t) (TCELLS * NKV * HD), 1.0);
    std::vector<int32_t> steps;
    for (int64_t t = 0; t < TCELLS; ++t) {
        const std::vector<int32_t> s = c.step(t);
        steps.insert(steps.end(), s.begin(), s.end());
    }
    DevBuf<float> d_k(kcur), d_v(vcur);
    DevBuf<int32_t> d_steps(steps);
    for (const int64_t ps : {(int64_t) 1, (int64_t) 4, (int64_t) 512}) {
        // the page granule lives in the shapes, so they are built per case
        kn::QsaShapes Sc = c.S;
        Sc.page_size = ps;
        const int64_t n_pages = (TCELLS + ps - 1) / ps;
        std::vector<int32_t> table((size_t) n_pages);
        for (int64_t i = 0; i < n_pages; ++i) table[(size_t) i] = (int32_t) (n_pages - 1 - i);   // REVERSED
        const size_t pool_n = (size_t) (n_pages * NKV * ps * HD);
        DevBuf<uint16_t> dk(pool_n), dv(pool_n);
        DevBuf<int32_t> dtab(table);
        check(cudaMemset(dk.p, 0, pool_n * 2), "pool");
        check(cudaMemset(dv.p, 0, pool_n * 2), "pool");
        for (int64_t t = 0; t < TCELLS; ++t)
            kn::kv_append_steps(dk.p, dv.p, dtab.p, d_steps.p + t * kn::kStepCount, 0, d_k.p + t * NKV * HD,
                                d_v.p + t * NKV * HD, 1, Sc, c.st);
        const std::vector<uint16_t> hk = dk.get(), hv = dv.get();
        int64_t mism = 0, mism_linear = 0, mism_cell_major = 0;
        const int64_t rows_avail = (int64_t) (pool_n / (size_t) HD);
        // A rival layout's address is HYPOTHETICAL: where it would put the value may be outside the pool, and
        // reading there is a host access violation rather than a mismatch.  Off the end counts as "the value is not
        // where the rival would put it", which is the claim being tested.
        auto elsewhere = [&](int64_t r) { return r < 0 || r >= rows_avail; };
        for (int64_t cell = 0; cell < TCELLS; ++cell)
            for (int64_t h = 0; h < NKV; ++h)
                for (int64_t d = 0; d < HD; ++d) {
                    const size_t src = (size_t) ((cell * NKV + h) * HD + d);
                    const uint16_t wk = f16_from_f32(kcur[src]), wv = f16_from_f32(vcur[src]);
                    const int64_t page = table[(size_t) (cell / ps)];
                    // the DECLARED layout: [page][kv_head][page_size][head_dim]
                    const int64_t row = (page * NKV + h) * ps + cell % ps;
                    if (hk[(size_t) (row * HD + d)] != wk || hv[(size_t) (row * HD + d)] != wv) ++mism;
                    // rival (a): the page table ignored, i.e. written at the logical address
                    const int64_t rl = (cell * NKV + h) * ps + cell % ps;
                    if (elsewhere(rl) || hk[(size_t) (rl * HD + d)] != wk) ++mism_linear;
                    // rival (b): cell-major inside the page instead of head-major
                    const int64_t rc = (page * ps + cell % ps) * NKV + h;
                    if (elsewhere(rc) || hk[(size_t) (rc * HD + d)] != wk) ++mism_cell_major;
                }
        const double n_tot = (double) (TCELLS * NKV * HD);
        const std::string at = " at page_size " + std::to_string(ps);
        require("kv_append_steps" + at + ": the pool is BIT-EXACT", mism == 0,
                std::to_string(mism) + " of " + std::to_string((long long) n_tot) + " wrong");
        verdict("  the page table is observable" + at, (double) mism_linear / n_tot > 0.5,
                pct((double) mism_linear / n_tot) + " (linear vs declared)");
        // The cell-major rival is IDENTICAL to the declared layout when page_size == 1 (both reduce to
        // `cell * n_head_kv + h`), so the separation is only asserted where the layouts actually differ.
        if (ps >= 4)
            verdict("  head-major-in-page is observable" + at, (double) mism_cell_major / n_tot > 0.5,
                    pct((double) mism_cell_major / n_tot) + " (cell-major vs head-major)");
    }
}

// ================= 2. the indexer: the raw tail, the pooled block keys, the spare key =================
/// The indexer's buffers on the device, for up to max_cells cells
struct DevIndexer {
    DevBuf<float> tail, dead, pooled;
    DevIndexer(int64_t max_cells, const kn::QsaShapes& S)
        : tail((size_t) ((S.idx_block - 1) * S.idx_dim)), dead((size_t) S.idx_dim),
          pooled((size_t) ((max_cells / S.idx_block + 1) * S.idx_dim)) {
        check(cudaMemset(pooled.p, 0, pooled.n * sizeof(float)), "pooled");
    }
    kn::QsaIndexerBuffers bufs() { return {tail.p, dead.p, pooled.p}; }
};

/// Appends the cells `raw` (n, idx_dim) at positions 0..n-1 in one launch
void indexer_append(Ctx& c, DevIndexer& ix, const std::vector<float>& raw, int64_t max_cells,
                    const DevBuf<float>& gamma) {
    const int64_t n = (int64_t) raw.size() / c.S.idx_dim;
    std::vector<int32_t> rel((size_t) n);
    for (int64_t t = 0; t < n; ++t) rel[(size_t) t] = (int32_t) t;
    DevBuf<float> d_raw(raw);
    DevBuf<int32_t> d_rel(rel);
    kn::native_qsa_indexer_append_multi(d_raw.p, d_rel.p, 1, (int) n, gamma.p, c.eps, ix.bufs(), c.S, max_cells, c.sc,
                                        c.st);
}

/// the indexer's results that section 3 scores: the block keys (n_bid rows) and the spare key, on the device
struct IndexerOut {
    std::vector<float> pooled, dead;
    int64_t n_bid = 0, n_kv = 0;
};

IndexerOut check_indexer(Ctx& c) {
    const int64_t IDXD = c.S.idx_dim, R = c.S.idx_block, NT = 10, MAXC = 64;   // 2 complete blocks + a 2-cell tail
    IndexerCells cells;
    cells.r = R;
    std::vector<float> raw_flat;
    for (int64_t t = 0; t < NT; ++t) {
        // cell MAGNITUDES 1, 4, 16, 64 - four i.i.d. rows of normal noise have nearly the same norm by accident, so
        // "pool then norm" and "norm then pool" would agree to within the noise and the fixture could not see its trap
        std::vector<float> rr((size_t) IDXD);
        for (auto& x : rr) x = c.rnd(std::pow(4.0, (double) (t % 4)));
        raw_flat.insert(raw_flat.end(), rr.begin(), rr.end());
        cells.raw.push_back(rr);
        cells.pos.push_back((double) t);
    }
    std::vector<float> w_kn((size_t) IDXD);
    for (auto& x : w_kn) x = 1.0f + 0.1f * c.rnd(1.0);
    DevBuf<float> d_gamma(w_kn);
    DevIndexer ix(MAXC, c.S);
    indexer_append(c, ix, raw_flat, MAXC, d_gamma);
    const int64_t n_bid = NT / R;
    const double theta = c.sc.freq_base;
    const int n_rot = (int) c.S.n_rot;
    const std::vector<float> got = head(ix.pooled, (size_t) (n_bid * IDXD)), got_dead = ix.dead.get(),
                             got_tail = ix.tail.get();
    std::vector<double> terms;
    const std::vector<double> want = ref_pooled(cells, w_kn, c.eps, n_rot, theta, Alt{}, &terms);

    // (a) the raw tail holds the incomplete block's cells through fp16, BIT-EXACT
    int tail_bad = 0;
    for (int64_t i = n_bid * R; i < NT; ++i)
        for (int64_t d = 0; d < IDXD; ++d)
            if (got_tail[(size_t) ((i % R) * IDXD + d)] != through_f16(cells.raw[(size_t) i][(size_t) d])) ++tail_bad;
    require("the raw tail holds the cells through fp16, BIT-EXACT", tail_bad == 0,
            std::to_string(tail_bad) + " of " + std::to_string((NT - n_bid * R) * IDXD) + " wrong");
    // (b) the spare slot's key: rotated at position 0, the identity
    within("the spare slot's key (rms_norm of cell 0)",
           rel_l1(std::vector<double>(want.begin() + n_bid * IDXD, want.end()), got_dead), "rel", kSpareTol);
    // (c) the pooled blocks.  THE DENOMINATOR IS THE ROPE'S TERMS, not the result: `a*cos - b*sin` cancels.
    double worst = 0;
    for (int64_t i = 0; i < n_bid * IDXD; ++i)
        worst = std::max(worst, rel_terms(want[(size_t) i], (double) got[(size_t) i], terms[(size_t) i]));
    within("pooled block keys vs the reference", worst, "rel/|rope terms|", kPoolTol);

    // (d) THE INCOMPLETE TAIL IS NOT POOLED: the two tail cells take the SPARE slot's score, which is cell 0's key -
    //     not their own mean.  A rival reading that pools them would still fill every row.
    {
        std::vector<double> tm((size_t) IDXD, 0.0);
        for (int64_t i = n_bid * R; i < NT; ++i)
            for (int64_t d = 0; d < IDXD; ++d) tm[(size_t) d] += through_f16(cells.raw[(size_t) i][(size_t) d]) / 2.0;
        ref_rms_norm(tm, w_kn, c.eps);
        verdict("the incomplete tail is NOT pooled into the spare slot", rel_l1(tm, got_dead) > 0.5,
                pct(rel_l1(tm, got_dead)));
    }
    // the rival readings, each judged on the rows it changes: the block keys (rows 0..n_bid-1), or the spare key (row
    // n_bid), which a block rival leaves alone and whose rows would only dilute it
    const std::vector<double> want_dead(want.begin() + n_bid * IDXD, want.end());
    auto sep = [&](const std::string& name, const IndexerCells& cs, const Alt& a, bool spare, double floor) {
        const std::vector<double> alt = ref_pooled(cs, w_kn, c.eps, n_rot, theta, a);
        const double rel = spare ? rel_l1(want_dead, std::vector<double>(alt.begin() + n_bid * IDXD, alt.end()))
                                 : rel_head(want, alt, (size_t) (n_bid * IDXD));
        verdict(name, rel > floor, pct(rel));
    };
    Alt a1, a2, a3, a4, a5;
    a1.rotate_at_block_start = false;
    a2.pool_then_norm = false;
    a3.dead_from_first = false;
    a4.rope_raw = true;
    a5.raw_f16 = false;
    sep("rotating at the block's LAST cell is observable", cells, a1, false, kApart);
    sep("norm-then-pool vs pool-then-norm is observable", cells, a2, false, kApart);
    sep("the spare key from the LAST raw key is observable", cells, a3, true, kApart);
    sep("rotating the RAW indexer keys is observable", cells, a4, false, kApart);
    // the raw keys kept in float32: a rounding, observable on the spare key, whose bound is the tight one
    sep("the raw keys through fp16 is observable (spare key)", cells, a5, true, kPrecisionMargin * kSpareTol);
    // (e) THE TRAP THIS FIXTURE CANNOT SEE, measured and reported rather than hidden.  `rms_norm` divides by
    //     sqrt(mean(x^2) + eps), so the 1/r in the mean cancels EXCEPT through eps: the sum and the mean differ only
    //     before the norm, which is why the raw pooled value is the one place the question is answerable.
    {
        std::vector<double> sum((size_t) (n_bid * IDXD), 0.0), mean;
        for (int64_t b = 0; b < n_bid; ++b)
            for (int64_t i = 0; i < R; ++i)
                for (int64_t d = 0; d < IDXD; ++d)
                    sum[(size_t) (b * IDXD + d)] += through_f16(cells.raw[(size_t) (b * R + i)][(size_t) d]);
        mean = sum;
        for (auto& x : mean) x /= (double) R;
        std::vector<double> ns = sum, nm = mean;
        for (int64_t b = 0; b < n_bid; ++b) {
            std::vector<double> s(ns.begin() + b * IDXD, ns.begin() + (b + 1) * IDXD),
                m(nm.begin() + b * IDXD, nm.begin() + (b + 1) * IDXD);
            ref_rms_norm(s, w_kn, c.eps);
            ref_rms_norm(m, w_kn, c.eps);
            std::copy(s.begin(), s.end(), ns.begin() + b * IDXD);
            std::copy(m.begin(), m.end(), nm.begin() + b * IDXD);
        }
        verdict("the 1/r divisor IS observable in the RAW pooled value", rel_l1(mean, sum) > 0.5,
                pct(rel_l1(mean, sum)) + " (sum vs mean, before any norm)");
        std::printf("  %-52s        %.3e  (after the norm: below every bound)\n", "the same divisor AFTER the norm",
                    rel_l1(nm, ns));
    }
    IndexerOut out;
    out.pooled.assign(got.begin(), got.begin() + n_bid * IDXD);
    out.dead = got_dead;
    out.n_bid = n_bid;
    out.n_kv = NT;
    return out;
}

// ================= 3. the block scores =================
void check_block_scores(Ctx& c, const IndexerOut& ix) {
    const int64_t IDXN = c.S.idx_n_head, IDXD = c.S.idx_dim, R = c.S.idx_block, n_bid = ix.n_bid,
                  max_blocks = n_bid + 2;
    const std::vector<float> q_idx = c.rnd_vec((size_t) (IDXN * IDXD), 1.0);
    std::vector<float> pooled = ix.pooled;
    pooled.resize((size_t) (max_blocks * IDXD), 0.0f);
    DevBuf<float> d_pooled(pooled), d_dead(ix.dead), d_q(q_idx), d_scores((size_t) max_blocks);
    DevBuf<int32_t> d_step(c.step(ix.n_kv - 1));
    kn::qsa_block_scores(d_pooled.p, d_dead.p, d_q.p, d_step.p, 1, max_blocks, c.S, d_scores.p, c.st,
                         kn::qsa_score_grid_blocks());
    const std::vector<float> got = head(d_scores, (size_t) (n_bid + 1));
    std::vector<double> keys = as_d(ix.pooled);
    keys.insert(keys.end(), ix.dead.begin(), ix.dead.end());
    const std::vector<double> q64 = as_d(q_idx);
    std::vector<double> terms;
    const std::vector<double> want = ref_block_scores(keys, n_bid, q64, IDXN, IDXD, ix.n_kv, R, Alt{}, &terms);
    double worst = 0;
    for (int64_t b = 0; b <= n_bid; ++b)
        worst = std::max(worst, rel_terms(want[(size_t) b], (double) got[(size_t) b], terms[(size_t) b]));
    within("block scores (the spare's with the tail bias) vs the reference", worst, "rel/Sum|terms|", kScoreTol);
    auto sep_scores = [&](const std::string& name, const Alt& a) {   // the complete blocks: no tail bias to swamp them
        const std::vector<double> alt = ref_block_scores(keys, n_bid, q64, IDXN, IDXD, ix.n_kv, R, a);
        verdict(name, rel_head(want, alt, (size_t) n_bid) > kApart, pct(rel_head(want, alt, (size_t) n_bid)));
    };
    Alt a1, a2;
    a1.relu_per_head = false;
    a2.use_relu = false;
    sep_scores("relu PER HEAD vs relu(sum of heads) is observable", a1);
    sep_scores("dropping the relu is observable", a2);
}

// Causal decode's incomplete tail must survive even when its dot-product score ties every completed block: the
// reference supplies +1e9 there; without it, the ascending-index rule drops every tail cell past the sparse switch.
// One captured graph is replayed across block and page boundaries to catch a stale count.
void check_tail(Ctx& c) {
    const int64_t IDXN = c.S.idx_n_head, IDXD = c.S.idx_dim, R = c.S.idx_block, max_n = 20480,
                  max_blocks = max_n / R + 1, cap = kn::qsa_max_selection_width(c.S);
    DevBuf<float> pooled(std::vector<float>((size_t) (max_blocks * IDXD), 0.0f)),
        dead(std::vector<float>((size_t) IDXD, 0.0f)), query(std::vector<float>((size_t) (IDXN * IDXD), 0.0f)),
        scores((size_t) max_blocks);
    DevBuf<int32_t> sel((size_t) cap), step((size_t) kn::kStepCount);
    auto select = [&](cudaStream_t s) {
        kn::qsa_block_scores(pooled.p, dead.p, query.p, step.p, 1, max_blocks, c.S, scores.p, s,
                             kn::qsa_score_grid_blocks());
        kn::qsa_block_topk(scores.p, step.p, 1, max_blocks, cap, c.S, sel.p, s);
    };
    cudaStream_t cs;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&cs), "tail stream");
    check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "tail capture begin");
    select(cs);
    check(cudaStreamEndCapture(cs, &graph), "tail capture end");
    check(cudaGraphInstantiate(&exec, graph, 0), "tail instantiate");
    const std::vector<int64_t> counts = {1,    2,    3,    4,    511,  512,  513,   2046,  2047,  2048, 2049,
                                         2050, 2051, 2052, 2053, 2054, 2055, 2056,  2057,  2058,  2059, 2060,
                                         4095, 4096, 4097, 8191, 8192, 8193, 20477, 20478, 20479, 20480};
    int static_bad = 0, captured_bad = 0, bias_bad = 0;
    for (const int64_t n : counts) {
        const int64_t width = kn::qsa_selection_width(n, c.S), tail = n % R, n_bid = n / R;
        std::vector<int32_t> want;
        for (int64_t j = 0; j < width - tail; ++j) want.push_back((int32_t) j);
        for (int64_t j = n - tail; j < n; ++j) want.push_back((int32_t) j);
        step.put(c.step(n - 1));
        select(c.st);
        static_bad += head(sel, (size_t) width) != want;
        check(cudaMemset(sel.p, 0xff, sel.n * sizeof(int32_t)), "poison");
        check(cudaGraphLaunch(exec, cs), "tail replay");
        check(cudaStreamSynchronize(cs), "tail replay sync");
        captured_bad += head(sel, (size_t) width) != want;
        // the block scores: zero everywhere but the tail's block, which has the bias when it has cells
        const std::vector<float> got = head(scores, (size_t) (n_bid + 1));
        for (int64_t b = 0; b <= n_bid; ++b) bias_bad += got[(size_t) b] != (b == n_bid && tail ? kTailBias : 0.0f);
    }
    const std::string sizes = std::to_string(counts.size()) + " sizes, 1-20,480 cells";
    require("the incomplete tail is selected (direct launches)", static_bad == 0, sizes);
    require("  ...and through one captured graph replayed", captured_bad == 0, sizes);
    require("  only the incomplete tail's block has the bias", bias_bad == 0);
    check(cudaGraphExecDestroy(exec), "tail exec destroy");
    check(cudaGraphDestroy(graph), "tail graph destroy");
    check(cudaStreamDestroy(cs), "tail stream destroy");
}

// ================= 4. the selection, against an independent sort =================
void check_topk(Ctx& c) {
    const int64_t R = c.S.idx_block, MAXC = 32768, max_blocks = MAXC / R + 1, cap = kn::qsa_max_selection_width(c.S);
    DevBuf<float> d_scores((size_t) max_blocks);
    DevBuf<int32_t> d_ids((size_t) cap), d_step((size_t) kn::kStepCount);
    std::vector<float> blocks((size_t) max_blocks);
    auto one = [&](const std::string& name, int64_t n_kv) {
        d_scores.put(blocks);
        d_step.put(c.step(n_kv - 1));
        kn::qsa_block_topk(d_scores.p, d_step.p, 1, max_blocks, cap, c.S, d_ids.p, c.st);
        const int64_t width = kn::qsa_selection_width(n_kv, c.S);
        const std::vector<int32_t> g = head(d_ids, (size_t) width);
        const std::vector<int32_t> want = ref_select(cell_scores(as_d(blocks), n_kv, R), n_kv, width);
        const bool ok = g == want;
        require(name, ok, std::to_string(width) + " ids, width = min(n_kv, top_k + r - 1)");
        if (!ok)
            for (size_t i = 0; i < std::min(g.size(), want.size()); ++i)
                if (g[i] != want[i]) {
                    std::printf("    first difference at %zu: got %d, want %d\n", i, g[i], want[i]);
                    break;
                }
        bool asc = true;
        for (size_t i = 1; i < g.size(); ++i) asc = asc && g[i] > g[i - 1];
        require("  ...ascending and unique", asc);
        return g;
    };
    for (auto& x : blocks) x = c.rnd(1.0);
    for (const int64_t n :
         {(int64_t) 1, (int64_t) 7, (int64_t) 2048, (int64_t) 2051, (int64_t) 2052, (int64_t) 5000, MAXC})
        one("qsa_block_topk n_kv = " + std::to_string(n) + " (random)", n);
    // ALL-EQUAL scores: every cell ties, so the answer must be 0..width-1 and any other tie rule shows up on the first
    // element.  ggml does not specify the rule; the reference and the kernel both say ascending index.
    std::fill(blocks.begin(), blocks.end(), 0.25f);
    one("qsa_block_topk with 2052 EQUAL scores (every cell ties)", 2052);
    // a tie run of blocks straddling the cut: 26 blocks (104 cells) share the cut's score, only some of them fit
    for (int64_t b = 0; b < max_blocks; ++b) blocks[(size_t) b] = -(float) b;
    for (int64_t b = 500; b < 526; ++b) blocks[(size_t) b] = -1000.0f;
    one("qsa_block_topk with a 104-cell tie straddling the cut", 5000);
    // THE IDENTITY BELOW THE BOUND: the selection returns every cell whenever width == n_kv - to 2,051, not 2,048
    for (const int64_t n : {(int64_t) 2048, (int64_t) 2051}) {
        for (auto& x : blocks) x = c.rnd(1.0);
        const std::vector<int32_t> g = one("qsa_block_topk n_kv = " + std::to_string(n) + " selects every cell", n);
        bool ident = (int64_t) g.size() == n;
        for (int64_t j = 0; j < n && ident; ++j) ident = g[(size_t) j] == j;
        require("  ...and it really is 0,1,2,...", ident);
    }
    {   // one past the bound the identity must FAIL, or the two checks above prove nothing: the cell dropped is the
        // lowest block's last (its four cells tie, the lowest indices kept)
        for (auto& x : blocks) x = c.rnd(1.0);
        const int64_t n = 2052;
        const std::vector<int32_t> g = one("qsa_block_topk n_kv = 2052 is NOT the identity", n);
        std::vector<char> kept((size_t) n, 0);
        for (int32_t id : g) kept[(size_t) id] = 1;
        int64_t missing = 0, argmin = 0;
        for (int64_t j = 0; j < n; ++j) missing += !kept[(size_t) j];
        for (int64_t b = 1; b < n / R; ++b)
            if (blocks[(size_t) b] < blocks[(size_t) argmin]) argmin = b;
        require("  ...exactly one cell is dropped, the lowest block's last",
                missing == 1 && !kept[(size_t) (argmin * R + R - 1)], std::to_string(missing) + " dropped");
    }
}

// ================= 5. the attention on the loud-cell fixture =================
/// FP16 pools of `cells` cells at the shapes' page size, an identity page table, K and V (cell -> n_head_kv *
/// head_dim) through fp16 in the declared layout
struct DevPools {
    DevBuf<uint16_t> k, v;
    DevBuf<int32_t> table;
    DevPools(const kn::QsaShapes& S, const std::vector<std::vector<double>>& kk,
             const std::vector<std::vector<double>>& vv, int64_t pages)
        : k((size_t) (pages * S.n_head_kv * S.page_size * S.head_dim)), v(k.n), table((size_t) pages) {
        std::vector<int32_t> tab((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        table.put(tab);
        std::vector<uint16_t> hk(k.n, 0), hv(k.n, 0);
        const int64_t NKV = S.n_head_kv, HD = S.head_dim, ps = S.page_size;
        for (size_t cell = 0; cell < kk.size(); ++cell)
            for (int64_t h = 0; h < NKV; ++h)
                for (int64_t d = 0; d < HD; ++d) {
                    const size_t row = (size_t) ((((int64_t) cell / ps) * NKV + h) * ps + (int64_t) cell % ps);
                    hk[row * HD + d] = f16_from_f32((float) kk[cell][(size_t) (h * HD + d)]);
                    hv[row * HD + d] = f16_from_f32((float) vv[cell][(size_t) (h * HD + d)]);
                }
        k.put(hk);
        v.put(hv);
    }
    kn::QsaAttnPools pools() const {
        kn::QsaAttnPools p;
        p.k_pool = k.p;
        p.v_pool = v.p;
        p.page_table = table.p;
        return p;
    }
};

/// qsa_decode_attn_batch for one query over `ids` of pools at shapes `S` (their page size), gated when `q_full` is
/// given: attn (n_head, head_dim)
std::vector<double> decode_attn(Ctx& c, const kn::QsaShapes& S, const kn::QsaAttnPools& pools,
                                const std::vector<float>& q, const std::vector<int32_t>& ids,
                                const std::vector<float>* q_full = nullptr) {
    const int64_t cap = (int64_t) ids.size();
    DevBuf<float> d_q(q), d_attn((size_t) (S.n_head * S.head_dim)),
        d_scr((size_t) kn::qsa_decode_attn_scratch_floats(cap, S));
    DevBuf<float> d_gate(q_full ? *q_full : std::vector<float>(1, 0.0f));
    DevBuf<int32_t> d_ids(ids), d_step(c.step(*std::max_element(ids.begin(), ids.end()), cap));
    kn::qsa_decode_attn_batch(d_q.p, pools, d_ids.p, d_step.p, cap, S, d_scr.p, d_attn.p, 1, c.st,
                              q_full ? d_gate.p : nullptr);
    return as_d(d_attn.get());
}

// The loud-cell numbers: a key with 100 in its first dim against zeros, a value of 10 against 1, and q[:,0] = 1.  The
// logit gap is 100/sqrt(256) = 6.25, so the loud cell takes ~99% of its head's weight - and exactly zero when it is
// not in the selected set.
void check_loud(Ctx& c) {
    const int64_t NH = c.S.n_head, NKV = c.S.n_head_kv, HD = c.S.head_dim, N = 8;
    std::vector<std::vector<double>> k((size_t) N), v((size_t) N);
    for (int64_t j = 0; j < N; ++j) {
        k[(size_t) j].assign((size_t) (NKV * HD), 0.0);
        v[(size_t) j].assign((size_t) (NKV * HD), 0.0);
        for (int64_t h = 0; h < NKV; ++h) v[(size_t) j][(size_t) (h * HD)] = 1.0;
        k[(size_t) j][0] = j == N - 1 ? 100.0 : 0.0;
        v[(size_t) j][0] = j == N - 1 ? 10.0 : 1.0;
    }
    std::vector<float> q((size_t) (NH * HD), 0.0f);
    for (int64_t h = 0; h < NH; ++h) q[(size_t) (h * HD)] = 1.0f;
    const DevPools pools(c.S, k, v, (N + c.S.page_size - 1) / c.S.page_size);
    std::vector<int32_t> all((size_t) N), no_loud((size_t) N - 1);
    for (int64_t j = 0; j < N; ++j) all[(size_t) j] = (int32_t) j;
    for (int64_t j = 0; j < N - 1; ++j) no_loud[(size_t) j] = (int32_t) j;
    const std::vector<double> out_all = decode_attn(c, c.S, pools.pools(), q, all),
                              out_sel = decode_attn(c, c.S, pools.pools(), q, no_loud);
    verdict("with every cell selected the loud cell dominates its head 0", out_all[0] > 5.0,
            "out[0][0] = " + std::to_string(out_all[0]).substr(0, 6));
    require("with the loud cell unselected it contributes EXACTLY nothing", std::fabs(out_sel[0] - 1.0) < 1e-6,
            "out[0][0] = " + std::to_string(out_sel[0]).substr(0, 8));
    Alt a;
    a.kv_divide = false;
    const std::vector<double> q64 = as_d(q), alt = ref_attend(q64, c.S, all, k, v, a);
    verdict("q % 2 vs q / 12 for the kv head is observable", rel_l1(alt, out_all) > kApart, pct(rel_l1(alt, out_all)));
    // the mask: the same reference with and without the loud cell in the selected set.  (The scale trap is asserted
    // on the random fixture of section 6: this one's softmax is saturated.)
    const std::vector<double> with_loud = ref_attend(q64, c.S, all, k, v, Alt{}),
                              without = ref_attend(q64, c.S, no_loud, k, v, Alt{});
    verdict("attending to the unselected cell is observable", rel_l1(with_loud, without) > kApart,
            pct(rel_l1(with_loud, without)));
}

// ================= 6. the whole layer at n_kv = 2100, so the selection is genuinely sparse =============
void check_layer(Ctx& c) {
    const int64_t NH = c.S.n_head, NKV = c.S.n_head_kv, HD = c.S.head_dim, IDXN = c.S.idx_n_head, IDXD = c.S.idx_dim,
                  R = c.S.idx_block, T = 2100;   // > 2051, so the width really truncates
    const int64_t width = kn::qsa_selection_width(T, c.S), n_bid = T / R, cap = kn::qsa_max_selection_width(c.S);
    // K, V and the raw indexer keys of T cells; the reference reads the float32 values the device got and their
    // fp16 images
    const std::vector<float> pk = c.rnd_vec((size_t) (T * NKV * HD), 1.0), pv = c.rnd_vec(pk.size(), 1.0),
                             praw = c.rnd_vec((size_t) (T * IDXD), 1.0);
    std::vector<std::vector<double>> k32((size_t) T), v32((size_t) T), k16((size_t) T), v16((size_t) T);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < NKV * HD; ++i) {
            const size_t s = (size_t) (t * NKV * HD + i);
            k32[(size_t) t].push_back(pk[s]);
            v32[(size_t) t].push_back(pv[s]);
            k16[(size_t) t].push_back(through_f16(pk[s]));
            v16[(size_t) t].push_back(through_f16(pv[s]));
        }
    // the pools at page_size 64 with a REVERSED table, through kv_append_steps
    kn::QsaShapes Sp = c.S;
    Sp.page_size = 64;
    const int64_t n_pages = (T + Sp.page_size - 1) / Sp.page_size;
    std::vector<int32_t> table((size_t) n_pages), steps;
    for (int64_t i = 0; i < n_pages; ++i) table[(size_t) i] = (int32_t) (n_pages - 1 - i);
    for (int64_t t = 0; t < T; ++t) {
        const std::vector<int32_t> s = c.step(t);
        steps.insert(steps.end(), s.begin(), s.end());
    }
    DevBuf<int32_t> d_tab(table), d_steps(steps);
    DevBuf<float> d_pk(pk), d_pv(pv);
    DevBuf<uint16_t> d_kp((size_t) (n_pages * NKV * Sp.page_size * HD)), d_vp(d_kp.n);
    for (int64_t t = 0; t < T; ++t)
        kn::kv_append_steps(d_kp.p, d_vp.p, d_tab.p, d_steps.p + t * kn::kStepCount, 0, d_pk.p + t * NKV * HD,
                            d_pv.p + t * NKV * HD, 1, Sp, c.st);
    kn::QsaAttnPools pools;
    pools.k_pool = d_kp.p;
    pools.v_pool = d_vp.p;
    pools.page_table = d_tab.p;
    // the indexer over every cell, then the query's block scores and selection
    std::vector<float> w_kn((size_t) IDXD);
    for (auto& x : w_kn) x = 1.0f + 0.1f * c.rnd(1.0);
    DevBuf<float> d_gamma(w_kn);
    DevIndexer ix(T, c.S);
    indexer_append(c, ix, praw, T, d_gamma);
    const std::vector<float> q_idx = c.rnd_vec((size_t) (IDXN * IDXD), 1.0);
    const int64_t max_blocks = n_bid + 2;
    DevBuf<float> d_q(q_idx), d_scores((size_t) max_blocks);
    DevBuf<int32_t> d_step(c.step(T - 1)), d_sel((size_t) cap);
    kn::qsa_block_scores(ix.pooled.p, ix.dead.p, d_q.p, d_step.p, 1, max_blocks, c.S, d_scores.p, c.st,
                         kn::qsa_score_grid_blocks());
    kn::qsa_block_topk(d_scores.p, d_step.p, 1, max_blocks, cap, c.S, d_sel.p, c.st);
    const std::vector<int32_t> sel = head(d_sel, (size_t) width);
    std::vector<double> keys = as_d(head(ix.pooled, (size_t) (n_bid * IDXD)));
    const std::vector<float> dead = ix.dead.get();
    keys.insert(keys.end(), dead.begin(), dead.end());
    const std::vector<double> sc_want =
        cell_scores(ref_block_scores(keys, n_bid, as_d(q_idx), IDXN, IDXD, T, R, Alt{}), T, R);
    const std::vector<int32_t> sel_want = ref_select(sc_want, T, width);
    require("the selected set matches the reference (2100 cells, width 2051)", sel == sel_want,
            std::to_string(width) + " ids");
    {   // HOW CLOSE IS THE CUT?  The selected ids carry no tolerance, so a boundary gap of a few fp32 ulp would make
        // them sensitive to the accumulation order.  The gap is measured in ulp of the cut score.
        std::vector<char> issel((size_t) T, 0);
        for (int32_t id : sel) issel[(size_t) id] = 1;
        double lo = 1e300, hi = -1e300;
        for (int32_t id : sel) lo = std::min(lo, sc_want[(size_t) id]);
        for (int64_t j = 0; j < T; ++j)
            if (!issel[(size_t) j]) hi = std::max(hi, sc_want[(size_t) j]);
        if (lo == hi)   // inside a run of equal scores the ascending-index rule alone decides: the tie is the finding
            std::printf("  %-52s        THE CUT IS A TIE at %.6f\n", "the cut", lo);
        else
            std::printf("  %-52s        %.3e ulp (last selected %.6f, first rejected %.6f)\n",
                        "the selection boundary gap", (lo - hi) / (std::fabs(lo) * 1.2e-7), lo, hi);
    }
    // the attention over the selection against the reference on the SAME fp16 cache, ungated and gated
    const std::vector<float> q = c.rnd_vec((size_t) (NH * HD), 1.0), q_full = c.rnd_vec((size_t) (NH * 2 * HD), 2.0);
    const std::vector<double> q64 = as_d(q), qf64 = as_d(q_full);
    const std::vector<double> attn = decode_attn(c, Sp, pools, q, sel),
                              gated = decode_attn(c, Sp, pools, q, sel, &q_full);
    const std::vector<double> want16 = ref_attend(q64, c.S, sel, k16, v16, Alt{});
    within("the decode attention vs the reference on the SAME fp16 cache", rel_l1(want16, attn), "rel", kAttnTol);
    {   // the SCALE trap, on data whose softmax is not saturated
        Alt a;
        a.apply_scale = false;
        const std::vector<double> alt = ref_attend(q64, c.S, sel, k16, v16, a);
        verdict("omitting 1/sqrt(head_dim) is observable (random fixture)", rel_l1(want16, alt) > kApart,
                pct(rel_l1(want16, alt)));
    }
    within("the fp16 KV cache's OWN cost (float32 keys vs fp16 keys)",
           rel_l1(ref_attend(q64, c.S, sel, k32, v32, Alt{}), want16), "rel", kCacheCost);
    const std::vector<double> gwant = ref_gate(want16, qf64, NH, HD, Alt{});
    within("the gated attention vs the reference", rel_l1(gwant, gated), "rel", kAttnTol);
    auto sep_gate = [&](const std::string& name, const Alt& a) {
        const std::vector<double> alt = ref_gate(want16, qf64, NH, HD, a);
        verdict(name, rel_l1(gwant, alt) > kApart, pct(rel_l1(gwant, alt)));
    };
    Alt a1, a2;
    a1.gate_second_half = false;
    a2.gate_sigmoid = false;
    sep_gate("the gate from the FIRST half is observable", a1);
    sep_gate("silu instead of sigmoid on the QSA gate is observable", a2);
    // DENSE vs SPARSE.  Below the bound the width IS n_kv, so the two must be the same selection; above it the
    // attention over every cell must differ, or the selection does nothing.
    require("below the bound, dense and sparse are the SAME selection",
            ref_select(sc_want, 2000, width) == ref_select(sc_want, 2000, width, true));
    const std::vector<double> dense = decode_attn(c, Sp, pools, q, ref_select(sc_want, T, width, true));
    verdict("dense differs from sparse at n_kv = 2100 (> 2051)", rel_l1(attn, dense) > kApart,
            pct(rel_l1(attn, dense)));
}

// ================= 7. the indexer under graph capture =================
//
// The position comes from device memory, so one captured append replays for every token.  The test captures ONE
// call, replays it for cells 0..3 (block 0 completes), then for cells 4..7 with `pos` and `raw` changed between
// replays, and requires the second block to land in its own row: a position baked in at capture would write row 0
// again and leave row 1 at zero.  "Row 0 unchanged AND row 1 filled AND the two different" cannot pass for it.
void check_indexer_capture(Ctx& c) {
    const int64_t IDXD = c.S.idx_dim, NCELL = 8, MAXC = 64;   // two complete blocks of r=4
    std::vector<float> raw((size_t) (NCELL * IDXD));
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = (float) std::sin((double) i * 0.013) * 2.0f - 0.3f;
    DevBuf<float> d_gamma(std::vector<float>((size_t) IDXD, 1.0f)), d_raw((size_t) IDXD);
    DevBuf<int32_t> d_pos(1);
    DevIndexer ix(MAXC, c.S);
    cudaStream_t cs = nullptr;
    check(cudaStreamCreate(&cs), "cs");
    check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begincap");
    kn::native_qsa_indexer_append_multi(d_raw.p, d_pos.p, 1, 1, d_gamma.p, c.eps, ix.bufs(), c.S, MAXC, c.sc, cs);
    cudaGraph_t g = nullptr;
    check(cudaStreamEndCapture(cs, &g), "endcap");
    cudaGraphExec_t ex = nullptr;
    check(cudaGraphInstantiate(&ex, g, 0), "inst");
    auto replay = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            d_raw.put(std::vector<float>(raw.begin() + t * IDXD, raw.begin() + (t + 1) * IDXD));
            d_pos.put(std::vector<int32_t>{t});
            check(cudaGraphLaunch(ex, cs), "launch");
            check(cudaStreamSynchronize(cs), "replay sync");
        }
        return head(ix.pooled, (size_t) (2 * IDXD));
    };
    const std::vector<float> after_a = replay(0, 4), after_b = replay(4, 8);
    int row0_same = 0, row1_nonzero = 0, rows_differ = 0;
    for (int64_t d = 0; d < IDXD; ++d) {
        row0_same += after_a[(size_t) d] == after_b[(size_t) d];
        row1_nonzero += after_b[(size_t) (IDXD + d)] != 0.0f;
        rows_differ += after_b[(size_t) d] != after_b[(size_t) (IDXD + d)];
    }
    const std::string of = " of " + std::to_string(IDXD);
    require("the first block's row survives the later replays", row0_same == IDXD, std::to_string(row0_same) + of);
    require("the SECOND block's row arrives through the same graph", row1_nonzero == IDXD,
            std::to_string(row1_nonzero) + of + " non-zero");
    require("the two pooled rows are different keys", rows_differ == IDXD, std::to_string(rows_differ) + of);
    check(cudaGraphExecDestroy(ex), "exd");
    check(cudaGraphDestroy(g), "gd");
    check(cudaStreamDestroy(cs), "csd");
}

}   // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must not swallow what was printed already
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "usage: qsa_parity [--selftest]\n");
            return 2;
        }
    }
    Ctx c;
    check(cudaStreamCreate(&c.st), "stream");
    std::printf("qsa_parity: n_head %lld  n_head_kv %lld  head_dim %lld  indexer %lldx%lld r=%lld  top_k %lld\n\n",
                (long long) c.S.n_head, (long long) c.S.n_head_kv, (long long) c.S.head_dim, (long long) c.S.idx_n_head,
                (long long) c.S.idx_dim, (long long) c.S.idx_block, (long long) c.S.idx_top_k);
    check_f16();
    check_kv_append(c);
    const IndexerOut ix = check_indexer(c);
    check_block_scores(c, ix);
    check_tail(c);
    check_topk(c);
    check_loud(c);
    check_layer(c);
    check_indexer_capture(c);
    check(cudaStreamDestroy(c.st), "stream");
    std::printf("\nqsa: %d failures\n", g_bad);
    if (g_bad) return 1;
    if (selftest) std::printf("qsa_parity OK\n");
    return 0;
}
