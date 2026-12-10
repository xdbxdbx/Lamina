// The matrix products' planner (src/kernels/cuda/gemm_plan.hpp) on cards described by hand, without a GPU: the two
// fitted cards take their fits as they are, another card its lineage's fit (or both fits' mean) scaled by its own
// facts (its multiply-adds a clock, memory and SMs; not its clock), and every card's plans keep the planner's rules.
#include "gemm_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

using namespace lamina::kernels::gemm_plan;

namespace {

int failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
    failed += !ok;
}
bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::fabs(b); }

Device card(const char* name, int cc, int sms, int l2_mib, int clock_mhz, int mem_mhz, int bus_bits, int mma,
            int ffma) {
    Device d;
    std::snprintf(d.name, sizeof d.name, "%s", name);
    d.cc = cc;
    d.sms = sms;
    d.l2 = (int64_t) l2_mib << 20;
    d.clock_khz = (int64_t) clock_mhz * 1000;
    d.mem_khz = (int64_t) mem_mhz * 1000;
    d.bus_bits = bus_bits;
    d.mma = mma;
    d.ffma = ffma;
    return d;
}
Device fitted(int lineage) {
    Device d;
    static_cast<Facts&>(d) = kFits[lineage].facts;
    std::snprintf(d.name, sizeof d.name, "%s", kFits[lineage].card);
    return d;
}
bool same_fit(const Model& m, const Fit& f) {
    return m.r_tc == f.r_tc && m.r_f32 == f.r_f32 && m.floor == f.floor && m.ob == f.ob && m.ob_f32 == f.ob_f32 &&
           m.red == f.red && m.dram == f.dram && m.rows == f.rows && m.rows_min == f.rows_min &&
           m.l2 == (double) f.facts.l2;
}

/// The planner's rules over a grid of shapes on a card: the same plan again, a valid instance, the row kernel for a
/// few outputs a row alone, a split count of whole slabs with the partials within the scratch, X's tiles inner exactly
/// where W fills the L2 or more and X is the smaller.  (A split can pay with every SM's blocks full: it evens out a
/// last round of fewer warps.)
template <typename F, size_t n> bool rules(const Card& c, const F (&list)[n], bool rows) {
    const int ns[] = {1, 4, 8, 16, 48, 257, 320, 640, 1280, 2560, 6144, 10240, 17408};
    const int ks[] = {16, 64, 320, 640, 2304, 2560, 6144, 10240};
    const int ts[] = {1, 7, 16, 33, 64, 128, 256, 512, 1000, 2048, 4096, 16384};
    for (const int N : ns)
        for (const int K : ks)
            for (const int T : ts)
                for (const size_t scratch : {(size_t) 0, (size_t) 1 << 20, (size_t) 32 << 20}) {
                    const double other = rows && N <= 8 ? price_rows(c, T, N, K) : 1e300;
                    const Plan p = choose(c, list, T, N, K, scratch, other);
                    const Plan q = choose(c, list, T, N, K, scratch, other);
                    const size_t part = (size_t) (((int64_t) T * N + 3) / 4 * 4) * 4;
                    const char* broken = nullptr;
                    if (p.cfg != q.cfg || p.splits != q.splits || p.t_inner != q.t_inner) broken = "another plan again";
                    else if (p.cfg < -1 || p.cfg >= (int) n) broken = "no instance";
                    else if (p.cfg < 0 && !(rows && N <= 8)) broken = "the row kernel";
                    else if (p.splits < 1 || (p.splits > 1 && (size_t) p.splits * part > scratch))
                        broken = "the partials past the scratch";
                    else if (p.cfg >= 0 && p.splits > (K + list[p.cfg].bk() - 1) / list[p.cfg].bk())
                        broken = "a split without a slab";
                    else if (p.t_inner != ((double) N * (double) K * list[0].es() >= c.m.l2 && T < N))
                        broken = "the tiles' order";
                    if (broken != nullptr) {
                        std::printf("  %s at T %d, N %d, K %d, scratch %zu: instance %d, %d splits\n", broken, T, N, K,
                                    scratch, p.cfg, p.splits);
                        return false;
                    }
                }
    return true;
}

}   // namespace

int main() {
    // the fitted cards themselves: their fits to the bit
    for (const int lin : {0, 1}) {
        const Model m = model_of(fitted(lin));
        char what[96];
        std::snprintf(what, sizeof what, "the %s takes its fit as it is", kFits[lin].card);
        check(m.lineage == lin && same_fit(m, kFits[lin]), what);
    }
    // a card's facts not known: its lineage card's
    Device bare;
    bare.cc = 86;
    bare.sms = 82;
    check(same_fit(model_of(bare), kFits[0]), "facts not known take the lineage card's");

    check(lineage_of(80) == 0 && lineage_of(86) == 0 && lineage_of(87) == 0 && lineage_of(89) == 0,
          "compute capability 8.x: the RTX 3090's lineage");
    check(lineage_of(120) == 1 && lineage_of(121) == 1, "12.x: the RTX 5070 Ti's");
    check(lineage_of(90) < 0 && lineage_of(100) < 0 && lineage_of(103) < 0 && lineage_of(110) < 0,
          "9.x, 10.x, 11.x: both fits' mean");

    const Fit& ti = kFits[1];
    const Facts& f1 = ti.facts;

    // an RTX 5060 Ti: the 5070 Ti's lineage, half its memory bus, about half its SMs
    const Device r5060 = card("RTX 5060 Ti", 120, 36, 32, 2572, 14001, 128, 256, 128);
    const Model m5060 = model_of(r5060);
    check(m5060.lineage == 1 && m5060.r_tc == ti.r_tc && m5060.r_f32 == ti.r_f32,
          "RTX 5060 Ti: the 5070 Ti's rates (the same multiply-adds a clock)");
    check(near(m5060.dram, ti.dram * 0.5), "RTX 5060 Ti: half the memory (128 bits)");
    check(near(m5060.rows, ti.rows * 36 / 70), "RTX 5060 Ti: the L2's rate by its SMs");
    check(m5060.l2 == 32.0 * 1048576 && m5060.floor == ti.floor && m5060.ob == ti.ob,
          "RTX 5060 Ti: its own L2, the fit's launch and block parts");

    // an RTX 5090: the 5070 Ti's lineage, twice its memory bus, 170 SMs, a lower clock that changes no rate
    const Device r5090 = card("RTX 5090", 120, 170, 96, 2407, 14001, 512, 256, 128);
    const Model m5090 = model_of(r5090);
    check(m5090.lineage == 1 && m5090.r_tc == ti.r_tc && m5090.ob == ti.ob,
          "RTX 5090: the 5070 Ti's tensor rate and block part (its clock not counted)");
    check(near(m5090.dram, ti.dram * 2.0), "RTX 5090: twice the memory (512 bits)");
    check(near(m5090.rows, ti.rows * 170 / (double) f1.sms), "RTX 5090: the L2's rate by its SMs");
    check(m5090.l2 == 96.0 * 1048576, "RTX 5090: its own L2");

    // a V100 (compute capability 7.0, which the engine's kernels do not run on: they need 8.0): neither lineage, both
    // fits' mean on its facts - its tensor units summing FP32 at full rate (512 a clock), its 64 FP32 lanes an SM, its
    // HBM2
    const Device v100 = card("V100", 70, 80, 6, 1530, 877, 4096, 512, 64);
    const Model mv = model_of(v100);
    const Facts& f0 = kFits[0].facts;
    const auto mean = [](double a, double b) { return std::sqrt(a * b); };
    check(lineage_of(70) < 0 && mv.lineage < 0, "V100: neither lineage");
    check(near(mv.r_tc, mean(kFits[0].r_tc * 512 / f0.mma, ti.r_tc * 512 / f1.mma)),
          "V100: the tensor rate, both fits' mean by its multiply-adds a clock");
    check(near(mv.r_f32, mean(kFits[0].r_f32 * 64 / f0.ffma, ti.r_f32 * 64 / f1.ffma)),
          "V100: the FP32 rate at 64 a clock");
    check(
        near(mv.dram, mean(kFits[0].dram * v100.mem_rate() / f0.mem_rate(), ti.dram * v100.mem_rate() / f1.mem_rate())),
        "V100: the memory by its peak");
    check(mv.l2 == 6.0 * 1048576, "V100: its own L2");

    // an H100: neither lineage, both fits' mean scaled to it: the rates' geometric mean, the times' arithmetic (the
    // RTX 3090's float block cost of 0 does not zero it)
    const Device h100 = card("H100", 90, 132, 50, 1980, 2619, 5120, 1024, 128);
    const Model mh = model_of(h100), m0 = scaled(kFits[0], h100, -1), m1 = scaled(kFits[1], h100, -1);
    check(mh.lineage < 0 && near(mh.r_tc, std::sqrt(m0.r_tc * m1.r_tc)) &&
              near(mh.floor, (kFits[0].floor + kFits[1].floor) / 2) &&
              near(mh.ob_f32, (kFits[0].ob_f32 + kFits[1].ob_f32) / 2) && mh.ob_f32 > 0 && mh.l2 == 50.0 * 1048576,
          "H100: both fits' mean on its facts");
    const Form fh = form_of(kTc[0], mh, 0);
    check(near(fh.rate, std::sqrt(kTc[0].rate[0] * kTc[0].rate[1])), "H100: an instance's rate is both fits' mean");

    // the planner's rules on every card
    const Device cards[] = {fitted(0),
                            fitted(1),
                            r5060,
                            r5090,
                            v100,
                            h100,
                            card("RTX 4090", 89, 128, 72, 2520, 10501, 384, 256, 128),
                            card("RTX 4060", 89, 24, 24, 2460, 8501, 128, 256, 128),
                            card("RTX 4060 Laptop", 89, 24, 32, 2370, 8001, 128, 256, 128),
                            card("RTX PRO 6000", 120, 188, 128, 2617, 14001, 512, 512, 128),
                            card("DGX Spark", 121, 48, 24, 2418, 4266, 256, 256, 128)};
    for (const Device& d : cards) {
        const Card c = card_of(d);
        char what[128];
        std::snprintf(what, sizeof what, "%s: the tensor-core plans keep the rules", d.name);
        check(rules(c, kTc, true), what);
        std::snprintf(what, sizeof what, "%s: the FP32 plans keep the rules", d.name);
        check(rules(c, kSg, false), what);
    }

    // the blocks an SM the card holds of an instance replace the shared-memory formula's, and an instance it cannot run
    // is not planned
    Device held = fitted(0);
    const Form formula = form_of(kTc[0], model_of(held), held.tc_blocks[0]);
    held.tc_blocks[0] = 3;
    check(formula.cap == 2 && form_of(kTc[0], model_of(held), held.tc_blocks[0]).cap == 3,
          "an instance's blocks an SM: the card's, else the shared-memory formula's");
    Device none = fitted(0);
    bool picked = false;
    for (int i = 0; i < kTcCount; ++i) none.tc_blocks[i] = i == 5 ? 2 : -1;
    for (const int T : {16, 512, 4096}) {
        const Plan p = choose(card_of(none), kTc, T, 2560, 2560, 32 << 20, 1e300);
        picked = picked || p.cfg != 5;
    }
    check(!picked, "an instance the card cannot run is not planned");

    // L2 decides the order alone: the 3090 with a 72 MiB L2 walks W's tiles inner where it walked X's
    Device big = fitted(0);
    big.l2 = 72ll << 20;
    const Plan small_l2 = choose(card_of(fitted(0)), kTc, 512, 6144, 2560, 32 << 20, 1e300);
    const Plan big_l2 = choose(card_of(big), kTc, 512, 6144, 2560, 32 << 20, 1e300);
    check(small_l2.t_inner && !big_l2.t_inner && small_l2.cfg == big_l2.cfg && small_l2.splits == big_l2.splits,
          "a larger L2 keeps a 30 MB W's tiles inner, the instance and splits the same");

    // at the memory's floor the least work: a product of 4 outputs over 10,240 inputs, its reads the same in any
    // tile, takes the narrowest
    int narrow = 1 << 30;
    for (int i = 0; i < kTcCount; ++i) narrow = std::min(narrow, kTc[i].bn());
    for (const int lin : {0, 1}) {
        bool ok = true;
        for (const int T : {1830, 2048, 4096}) {
            const Plan p = choose(card_of(fitted(lin)), kTc, T, 4, 10240, 32 << 20, 1e300);
            ok = ok && p.cfg >= 0 && kTc[p.cfg].bn() == narrow;
        }
        check(ok, lin == 0 ? "RTX 3090: a product of 4 outputs at the memory's floor takes the narrowest tile"
                           : "RTX 5070 Ti: a product of 4 outputs at the memory's floor takes the narrowest tile");
    }
    return failed ? 1 : 0;
}
