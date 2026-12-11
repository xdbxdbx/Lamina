// src/kernels/cuda/gemm_plan.hpp - how gemm.cu (include/lamina/kernels/gemm.hpp) picks an instance, a split count of
// K and an order of the tiles for a product: host code over a card's description, which gemm.cu fills from the driver
// and a test can write for any card.
//
// A product's time is its blocks' work at the instance's rate, a launch's and a block's fixed parts, and, with K split,
// the second launch that adds the partials up: choose() prices every instance at a few split counts by that model and
// takes the cheapest (where the memory's reads bound several alike, the least work beside them).  What decides most: an
// SM has four tensor units, a warp is bound to one, and a unit takes one warp's product at a time, so a card is full
// with as many blocks as it has SMs and a block's warps on every unit; a product of few rows has few tiles, and K is
// split to make them enough.  A product of a few outputs a row has a kernel of its own (a block a row), priced beside
// the tiles.
//
// The model's constants follow the card.  What the driver reports is taken as it is (SMs, L2, the memory's clock and
// bus); what it does not - the multiply-adds a clock an SM issues, which a GeForce card's FP32 sums halve against a
// professional card of the same compute capability - gemm.cu's probe counts in the SM's own clocks, and the occupancy
// calculator gives the blocks an SM holds of each instance.  The rest was fitted to measured sweeps on two cards, each
// fit kept with its card's facts (a lineage): a card of the lineage (8.x: the RTX 3090's, 12.x: the RTX 5070 Ti's;
// another: the geometric mean of both) takes the fit's rates times the ratio of its own facts to that card's - the
// products' by the multiply-adds a clock, the memory's by its peak, the L2's by SMs - so the two cards themselves get
// their fits as they are.  The SM clock the driver reports is the rated boost, not the clock under load (2,572 MHz
// on an RTX 5070 Ti whose fitted rate runs at ~2,850), and no rate follows it: carried to the other card, the fits
// picked as well or better without it.  Nothing here is timed: a card's plans are the same at every run.  (A split
// count, with its slab, and the row kernel change the sums' rounding; the tile and the order do not.)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace lamina::kernels::gemm_plan {

constexpr int kSgSlab = 32;   // the FP32 kernel's slab of K (gemm_tc.cuh's kSgK)
/// A time no kernel takes: `other` where no other kernel competes (plan() then refuses a card no instance runs
/// on), and the search's start
constexpr double kNoOther = 1e300;

/// A tensor-core instance: a warp's 16 MT x 16 NT sums, WM x WN warps a block, K in slabs of BK through ST buffers;
/// its products' rate as a share of what the card's tensor units issue, and of that with four warps an SM, by lineage
/// (gemm_tc_cfgs.inc)
struct TcForm {
    int MT, NT, WM, WN, BK, ST;
    double rate[2], share[2];
    constexpr int bm() const { return 16 * MT * WM; }
    constexpr int bn() const { return 16 * NT * WN; }
    constexpr int warps() const { return WM * WN; }
    constexpr int smem() const { return ST * (bm() + bn()) * BK * 2; }
    constexpr int bk() const { return BK; }
    constexpr int es() const { return 2; }
    /// a slab's products of 16 x 8 x 16
    constexpr double work() const { return (double) (bm() / 16) * (bn() / 8) * (BK / 16); }
    void name(char* out, size_t n) const { std::snprintf(out, n, "%d.%d.%d.%d.%d.%d", MT, NT, WM, WN, BK, ST); }
};
/// An FP32 instance: GM x GN threads of TM x TN sums, K in slabs of 32 through ST buffers; its rates as TcForm's
/// (gemm_sg_cfgs.inc)
struct SgForm {
    int GM, GN, TM, TN, ST;
    double rate[2], share[2];
    constexpr int bm() const { return GM * TM; }
    constexpr int bn() const { return GN * TN; }
    constexpr int warps() const { return GM * GN / 32; }
    constexpr int smem() const { return ST * (bm() + bn()) * kSgSlab * 4; }
    constexpr int bk() const { return kSgSlab; }
    constexpr int es() const { return 4; }
    /// a slab's float multiply-adds, in thousands
    constexpr double work() const { return (double) bm() * bn() * kSgSlab / 1000.0; }
    void name(char* out, size_t n) const { std::snprintf(out, n, "s%d.%d.%d.%d.%d", GM, GN, TM, TN, ST); }
};

#define LAMINA_TC(MT, NT, WM, WN, BK, ST, R86, E86, R120, E120)                                                        \
    TcForm {                                                                                                           \
        MT, NT, WM, WN, BK, ST, {R86, R120}, { E86, E120 }                                                             \
    }
inline constexpr TcForm kTc[] = {
#include "gemm_tc_cfgs.inc"
};
#undef LAMINA_TC
#define LAMINA_SG(GM, GN, TM, TN, ST, R86, E86, R120, E120)                                                            \
    SgForm {                                                                                                           \
        GM, GN, TM, TN, ST, {R86, R120}, { E86, E120 }                                                                 \
    }
inline constexpr SgForm kSg[] = {
#include "gemm_sg_cfgs.inc"
};
#undef LAMINA_SG
constexpr int kTcCount = (int) (sizeof kTc / sizeof kTc[0]);
constexpr int kSgCount = (int) (sizeof kSg / sizeof kSg[0]);
/// rows that are not 16-byte aligned: one instance each, plain loads, not priced
inline constexpr TcForm kTcPlain{2, 2, 2, 2, 32, 3, {0.0, 0.0}, {0.0, 0.0}};
inline constexpr SgForm kSgPlain{16, 16, 4, 4, 3, {0.0, 0.0}, {0.0, 0.0}};

/// What the driver reports of a card, and what the probe counts; 0 where it is not known (the lineage's card's value
/// is taken)
struct Facts {
    int cc = 0;              // compute capability, 10 major + minor
    int sms = 0;             // multiprocessors
    int64_t l2 = 0;          // L2 cache (bytes)
    int64_t clock_khz = 0;   // the SMs' peak clock
    int64_t mem_khz = 0;     // the memory's peak clock
    int bus_bits = 0;        // and its bus's width
    int mma = 0;             // mma.sync m16n8k16, 16-bit operands and FP32 sums: multiply-adds a clock and SM
    int ffma = 0;            // FP32 multiply-adds a clock and SM
    /// the memory's peak rate, bytes a us (two transfers a clock)
    double mem_rate() const { return 2.0 * (double) mem_khz * (double) bus_bits / 8.0 / 1000.0; }
};

/// A card as the planner sees it: its facts, and the blocks an SM holds at once of each instance (the occupancy
/// calculator's: its shared memory, registers and threads; 0 not known, the shared-memory formula taken; -1 it cannot
/// run there)
struct Device : Facts {
    char name[64] = {};
    int tc_blocks[kTcCount] = {};
    int sg_blocks[kSgCount] = {};
};
inline const int* blocks_of(const Device& d, const TcForm*) { return d.tc_blocks; }
inline const int* blocks_of(const Device& d, const SgForm*) { return d.sg_blocks; }

/// A lineage's constants as fitted on its card, with that card's facts
struct Fit {
    const char* card;
    const char* key;   // the card's short name, in gemm.cu's description of a card
    Facts facts;
    double r_tc;       // products of 16 x 8 x 16 an SM a microsecond, its tensor units busy
    double r_f32;      // float multiply-adds an SM a microsecond, in thousands
    double floor;      // a launch (us)
    double ob;         // a block's start and stores (us): the tensor-core kernel's
    double ob_f32;     // the float kernel's
    double red;        // the reduce's bytes a us
    double dram;       // the card's memory, bytes a us
    double rows;       // the row kernel: bytes a us through the cache (a row reads W whole)
    double rows_min;   // its least time (us)
};
/// [lineage]: the RTX 3090's (sm_86) and the RTX 5070 Ti's (sm_120), fitted to measured sweeps of the prompt paths'
/// shapes; the facts are those cards' own, as gemm.cu reads them
// clang-format off
inline constexpr Fit kFits[2] = {
    // card, key, facts (cc, SMs, L2, clock, memory clock, bus, mma, FFMA),
    //   r_tc,  r_f32, floor, ob,   ob_f32, red,    dram,   rows,  rows_min
    {"RTX 3090",    "3090",   {86,  82, 6291456,  1695000, 9751000,  384, 256, 128},
         211.0, 89.0,  7.2,   2.9,  0.0,    1.05e6, 0.65e6, 2.5e6, 13.0},
    {"RTX 5070 Ti", "5070ti", {120, 70, 50331648, 2572000, 14001000, 256, 256, 128},
         357.0, 155.0, 3.67,  1.74, 1.23,   2.54e6, 0.694e6, 3.0e6, 8.0},
};
// clang-format on

/// The model's constants on a card
struct Model {
    int lineage;   // kFits' index, -1: both fits' mean
    double r_tc, r_f32, floor, ob, ob_f32, red, dram, rows, rows_min;
    double l2;   // bytes
};

/// The lineage of a compute capability: 8.x the RTX 3090's, 12.x the RTX 5070 Ti's, -1 another
inline int lineage_of(int cc) { return cc / 10 == 8 ? 0 : cc / 10 == 12 ? 1 : -1; }

/// a / b of two facts, 1 where the card's is not known
inline double ratio(double card, double fit) { return card > 0 && fit > 0 ? card / fit : 1.0; }

/// A fit's constants on a card: its rates times the ratio of the card's facts to the fit's card's
inline Model scaled(const Fit& f, const Facts& d, int lineage) {
    const Facts& a = f.facts;
    const double mma = (double) (d.mma > 0 ? d.mma : a.mma), ffma = (double) (d.ffma > 0 ? d.ffma : a.ffma);
    const double sms = (double) (d.sms > 0 ? d.sms : a.sms);
    Model m{};
    m.lineage = lineage;
    m.r_tc = f.r_tc * ratio(mma, (double) a.mma);
    m.r_f32 = f.r_f32 * ratio(ffma, (double) a.ffma);
    m.floor = f.floor;
    m.ob = f.ob;
    m.ob_f32 = f.ob_f32;
    m.red = f.red;
    m.dram = f.dram * ratio(d.mem_rate(), a.mem_rate());
    m.rows = f.rows * ratio(sms, (double) a.sms);
    m.rows_min = f.rows_min;
    m.l2 = (double) (d.l2 > 0 ? d.l2 : a.l2);
    return m;
}

/// The model of a card: its lineage's fit on it, or for another lineage both fits' mean on it - the rates' geometric
/// mean, the times' arithmetic (the RTX 3090's float block cost of 0 would zero a geometric one)
inline Model model_of(const Facts& d) {
    const int lin = lineage_of(d.cc);
    if (lin >= 0) return scaled(kFits[lin], d, lin);
    const Model a = scaled(kFits[0], d, -1), b = scaled(kFits[1], d, -1);
    const auto rate = [](double x, double y) { return std::sqrt(x * y); };
    const auto time = [](double x, double y) { return (x + y) / 2; };
    return {-1,
            rate(a.r_tc, b.r_tc),
            rate(a.r_f32, b.r_f32),
            time(a.floor, b.floor),
            time(a.ob, b.ob),
            time(a.ob_f32, b.ob_f32),
            rate(a.red, b.red),
            rate(a.dram, b.dram),
            rate(a.rows, b.rows),
            time(a.rows_min, b.rows_min),
            a.l2};
}

/// A card and its model
struct Card {
    Device d;
    Model m;
};
inline Card card_of(const Device& d) { return {d, model_of(d)}; }

/// An instance as price() sees it on a card
struct Form {
    int bm, bn;           // rows of X and of W a block
    int warps, cap;       // a block's warps; the blocks an SM runs at once
    int bk, es;           // a slab of K; bytes a value
    double work;          // a slab's: products of 16 x 8 x 16, or float multiply-adds in thousands
    double rate, share;   // of the card's rate with an SM's units busy; of that with four warps an SM
};
/// `blocks`: the card's blocks an SM of it (0: not known - as many as ~100 KB of shared memory holds, four at most)
template <typename F> Form form_of(const F& f, const Model& m, int blocks) {
    const auto by = [&](const double (&v)[2]) { return m.lineage >= 0 ? v[m.lineage] : std::sqrt(v[0] * v[1]); };
    const int cap = blocks > 0 ? blocks : std::max(1, std::min(4, 99000 / f.smem()));
    return {f.bm(), f.bn(), f.warps(), cap, f.bk(), f.es(), f.work(), by(f.rate), by(f.share)};
}

/// An instance's time (us) at a split count by the model: its blocks in rounds over the SMs - as many at once as an
/// SM holds, then the rest - each round the blocks' work at the instance's rate and their starts and stores; a split's
/// second launch; never under what the operands and the sums take through the card's memory.  `own`: that time short
/// of the memory's floor.
inline double price(const Card& c, const Form& f, int z, int64_t T, int64_t N, int64_t K, double* own = nullptr) {
    const Model& m = c.m;
    const bool f32 = f.es == 4;
    const int64_t cap = f.cap;
    const int64_t blocks = ((T + f.bm - 1) / f.bm) * ((N + f.bn - 1) / f.bn) * z;
    const int64_t slabs = ((K + z - 1) / z + f.bk - 1) / f.bk;
    const double work = f.work * (double) slabs, r = (f32 ? m.r_f32 : m.r_tc) * f.rate;
    const int64_t per_sm = (blocks + c.d.sms - 1) / c.d.sms, full = per_sm / cap, rest = per_sm % cap;
    const auto with = [&](int64_t warps) { return warps >= 8 ? 1.0 : f.share * std::min(1.0, (double) warps / 4.0); };
    double t = (double) (full * cap) * work / (r * with(cap * f.warps));
    if (rest > 0) t += (double) rest * work / (r * with(rest * f.warps));
    t += (double) (full + (rest > 0 ? 1 : 0)) * (f32 ? m.ob_f32 : m.ob) + m.floor;
    if (z > 1) t += m.floor + (double) (z + 1) * (double) T * (double) N * 4 / m.red;
    if (own != nullptr) *own = t;
    return std::max(t, m.floor + ((double) (T + N) * (double) K * f.es + (double) T * (double) N * 4) / m.dram);
}

/// The row kernel's time (us): a block a row, each reading X's row and W whole.
inline double price_rows(const Card& c, int64_t T, int64_t N, int64_t K) {
    const Model& m = c.m;
    const double x = (double) T * (double) K * 2;
    return std::max(m.rows_min, m.floor + std::max(x * (double) (N + 1) / m.rows, x / m.dram));
}

struct Plan {
    int cfg = -1;   // the instance's index (-1: the kernel outside the list - the row kernel)
    int splits = 1;
    bool t_inner = false;
};

/// A split's partials: T x N floats, padded to a multiple of four (the reduce reads four at a time)
constexpr int64_t part_floats(int64_t T, int64_t N) { return (T * N + 3) / 4 * 4; }

/// The cheapest of a list's instances at a few split counts, or the kernel outside the list where its time `other`
/// (us) is less; an instance the card cannot run is passed over.  Every candidate the memory's floor bounds costs the
/// same: of those, the one of the least time short of it (the least work beside the reads, which the reads then cover
/// best; by the tables' order alone a tile 16 times as wide as a product of 4 outputs would be taken).
template <typename F, size_t n>
Plan choose(const Card& c, const F (&list)[n], int64_t T, int64_t N, int64_t K, size_t scratch_bytes, double other) {
    Plan best;
    double best_t = other, best_own = kNoOther;
    int es = 2;
    const size_t part = (size_t) part_floats(T, N) * sizeof(float);
    const int z_room = part > 0 ? (int) std::min<size_t>(scratch_bytes / part, 4096) : 1;
    const int* blocks = blocks_of(c.d, list);
    for (size_t i = 0; i < n; ++i) {
        if (blocks[i] < 0) continue;
        const Form f = form_of(list[i], c.m, blocks[i]);
        es = f.es;
        const int64_t tiles = ((T + f.bm - 1) / f.bm) * ((N + f.bn - 1) / f.bn);
        const int z_max = (int) std::max<int64_t>(1, std::min<int64_t>((K + f.bk - 1) / f.bk, z_room));
        int last = 0;
        for (const int per : {0, 1, 2, 3, 4, 6, 8}) {   // blocks an SM (0: K whole)
            int z = per == 0 ? 1 : (int) std::min<int64_t>(z_max, ((int64_t) per * c.d.sms + tiles - 1) / tiles);
            if (z > 1) {   // as the launch rounds it: a split's K in whole slabs
                const int64_t kz = ((K + z - 1) / z + f.bk - 1) / f.bk * f.bk;
                z = (int) ((K + kz - 1) / kz);
            }
            if (z == last) continue;
            last = z;
            double own = 0;
            const double t = price(c, f, z, T, N, K, &own);
            if (t < best_t || (t == best_t && own < best_own)) {
                best_t = t;
                best_own = own;
                best.cfg = (int) i;
                best.splits = z;
            }
        }
    }
    // X's tiles the inner index where W fills the cache or more and X is the smaller: W then comes from the card's
    // memory once
    best.t_inner = (double) N * (double) K * es >= c.m.l2 && T < N;
    return best;
}

}   // namespace lamina::kernels::gemm_plan
