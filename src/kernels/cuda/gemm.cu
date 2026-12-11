// src/kernels/cuda/gemm.cu - see include/lamina/kernels/gemm.hpp.
//
// The kernels are gemm_tc.cuh's templates; this file holds their instances, launches the one gemm_plan.hpp chooses,
// and describes each card to that choice: what the driver reports, the blocks an SM holds of each instance (the
// occupancy calculator's), and a probe of the multiply-adds a clock an SM issues, counted in the SM's own clocks.
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/per_device.cuh"

#include "gemm_plan.hpp"
#include "gemm_tc.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

namespace lamina::kernels {
namespace {

using namespace gemmk;
namespace gp = gemm_plan;

[[noreturn]] void die(const char* what, cudaError_t e) { cuda_failed("gemm: %s: %s", what, cudaGetErrorString(e)); }
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) die(what, e);
}

// ---- the probe: mma.sync's and FFMA's multiply-adds a clock and SM, from clock64 around their loops on one SM -
// the SM's own clocks, which neither its clock rate nor a power cap nor time-slicing by another context's work
// lowers below what the issue rate gives (the least of three runs is taken).  Sixteen warps, four a sub-core: mma.sync
// with sixteen sums a warp at 255 a clock of 256 on an RTX 3090 and an RTX 5070 Ti, FFMA as a GEMM's 8 x 8 sums a
// thread from eight values each way at 122 and 108 of 128 (a loop of x = x y + z over shared y and z: 79).
constexpr int kProbeWarps = 16, kProbeChains = 16, kProbeMmaSteps = 64, kProbeFmaSteps = 256;
__device__ unsigned long long g_probe_clocks[2];
__device__ float g_probe_sink[kProbeWarps * 32];

__global__ void __launch_bounds__(kProbeWarps * 32) rate_probe_kernel() {
    __shared__ unsigned long long t0[2], t1[2];
    const unsigned lane = threadIdx.x & 31;
    if (threadIdx.x < 2) {
        t0[threadIdx.x] = ~0ull;
        t1[threadIdx.x] = 0;
    }
    // any halves: the sums' values do not change the rate
    const unsigned a[4] = {0x3c003c00u ^ lane, 0x38003800u, 0x34003400u, 0x30003000u};
    const unsigned b0 = 0x2c002c00u, b1 = 0x28002800u;
    float d[kProbeChains][4] = {};
#pragma unroll
    for (int j = 0; j < kProbeChains; ++j) mma16816(d[j], a, b0, b1);
    __syncthreads();
    unsigned long long s = clock64();
#pragma unroll 1
    for (int i = 0; i < kProbeMmaSteps; ++i)
#pragma unroll
        for (int j = 0; j < kProbeChains; ++j) mma16816(d[j], a, b0, b1);
    unsigned long long e = clock64();
    if (lane == 0) {
        atomicMin(&t0[0], s);
        atomicMax(&t1[0], e);
    }
    float sum = 0.0f;   // (the sums out of their registers before the FP32 loop's)
#pragma unroll
    for (int j = 0; j < kProbeChains; ++j) sum += d[j][0] + d[j][1] + d[j][2] + d[j][3];
    float x[8], y[8], c[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = 0.5f + (float) lane * 1e-3f + (float) i;
        y[i] = 0.25f + (float) i * 1e-3f;
#pragma unroll
        for (int j = 0; j < 8; ++j) c[i][j] = 0.0f;
    }
    __syncthreads();
    s = clock64();
#pragma unroll 1
    for (int k = 0; k < kProbeFmaSteps; ++k)
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                asm volatile("fma.rn.f32 %0, %1, %2, %0;" : "+f"(c[i][j]) : "f"(x[i]), "f"(y[j]));
    e = clock64();
    if (lane == 0) {
        atomicMin(&t0[1], s);
        atomicMax(&t1[1], e);
    }
    __syncthreads();
    if (threadIdx.x < 2) g_probe_clocks[threadIdx.x] = t1[threadIdx.x] - t0[threadIdx.x];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += c[i][j];
    g_probe_sink[threadIdx.x] = sum;
}

/// The probe's multiply-adds a clock and SM, each rounded to a power of two (the probe reaches 0.6-1.2 of a rate: a
/// card's rates are powers of two), 0 where it failed; on a stream of its own.
void probe_rates(int& mma, int& ffma) {
    mma = ffma = 0;
    cudaStream_t st = nullptr;
    unsigned long long least[2] = {~0ull, ~0ull};
    bool ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess;
    for (int run = 0; ok && run < 3; ++run) {
        rate_probe_kernel<<<1, kProbeWarps * 32, 0, st>>>();
        unsigned long long clocks[2] = {};
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyFromSymbolAsync(clocks, g_probe_clocks, sizeof clocks, 0, cudaMemcpyDeviceToHost, st) ==
                 cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
        for (int i = 0; ok && i < 2; ++i) least[i] = std::min(least[i], clocks[i]);
    }
    if (st != nullptr) cudaStreamDestroy(st);
    (void) cudaGetLastError();
    if (!ok || least[0] == 0 || least[1] == 0) return;
    const auto power = [](double v) { return 1 << std::clamp((int) std::lround(std::log2(v) + 0.25), 0, 20); };
    mma = power((double) kProbeWarps * kProbeMmaSteps * kProbeChains * 2048 / (double) least[0]);
    ffma = power((double) kProbeWarps * 32 * kProbeFmaSteps * 64 / (double) least[1]);
}

// ---- the instances' launches, in gemm_plan.hpp's order (the same lists)
using TcRun = void (*)(const TcArgs&, dim3, cudaStream_t);
using SgRun = void (*)(const SgArgs&, dim3, cudaStream_t);
struct TcLaunch {
    TcRun run[2];      // [bf16]
    int (*blocks)();   // its blocks an SM on the current card (gemm_plan::Device's)
};
struct SgLaunch {
    SgRun run;
    int (*blocks)();
};
/// A kernel's blocks an SM on the current card at its threads and dynamic shared memory: 0 where the calculator does
/// not answer, -1 where none fits (more shared memory than the card gives a block)
template <typename F> int occupancy(F kernel, int threads, int smem) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, smem) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return n > 0 ? n : -1;
}
/// the fewer of two kernels' (an instance's halves and BF16 forms)
int fewer(int a, int b) { return a < 0 || b < 0 ? -1 : a == 0 || b == 0 ? 0 : std::min(a, b); }
template <bool BF, int MT, int NT, int WM, int WN, int BK, int ST, bool PL>
void run_tc(const TcArgs& a, dim3 grid, cudaStream_t st) {
    static SmemOnce once;
    constexpr int smem = tc_smem_bytes<MT, NT, WM, WN, BK, ST>();
    once(tc_kernel<BF, MT, NT, WM, WN, BK, ST, PL>, smem, "gemm");
    tc_kernel<BF, MT, NT, WM, WN, BK, ST, PL><<<grid, 32 * WM * WN, smem, st>>>(a);
}
template <int MT, int NT, int WM, int WN, int BK, int ST> int tc_blocks() {
    constexpr int smem = tc_smem_bytes<MT, NT, WM, WN, BK, ST>();
    return fewer(occupancy(tc_kernel<false, MT, NT, WM, WN, BK, ST, false>, 32 * WM * WN, smem),
                 occupancy(tc_kernel<true, MT, NT, WM, WN, BK, ST, false>, 32 * WM * WN, smem));
}
#define LAMINA_TC(MT, NT, WM, WN, BK, ST, R86, E86, R120, E120)                                                        \
    TcLaunch {                                                                                                         \
        {&run_tc<false, MT, NT, WM, WN, BK, ST, false>, &run_tc<true, MT, NT, WM, WN, BK, ST, false>},                 \
            &tc_blocks<MT, NT, WM, WN, BK, ST>                                                                         \
    }
constexpr TcLaunch kTcRun[] = {
#include "gemm_tc_cfgs.inc"
};
#undef LAMINA_TC
static_assert(sizeof kTcRun / sizeof kTcRun[0] == gp::kTcCount);
// rows that are not 16-byte aligned: plain loads, gemm_plan.hpp's one instance
template <bool BF>
constexpr auto kTcPlainFn = &run_tc<BF, gp::kTcPlain.MT, gp::kTcPlain.NT, gp::kTcPlain.WM, gp::kTcPlain.WN,
                                    gp::kTcPlain.BK, gp::kTcPlain.ST, true>;
constexpr TcLaunch kTcPlainRun{{kTcPlainFn<false>, kTcPlainFn<true>}, nullptr};

template <int GM, int GN, int TM, int TN, int ST, bool PL> void run_sg(const SgArgs& a, dim3 grid, cudaStream_t st) {
    static SmemOnce once;
    constexpr int smem = sg_smem_bytes<GM, GN, TM, TN, ST>();
    once(sg_kernel<GM, GN, TM, TN, ST, PL>, smem, "gemm");
    sg_kernel<GM, GN, TM, TN, ST, PL><<<grid, GM * GN, smem, st>>>(a);
}
template <int GM, int GN, int TM, int TN, int ST> int sg_blocks() {
    return occupancy(sg_kernel<GM, GN, TM, TN, ST, false>, GM * GN, sg_smem_bytes<GM, GN, TM, TN, ST>());
}
#define LAMINA_SG(GM, GN, TM, TN, ST, R86, E86, R120, E120)                                                            \
    SgLaunch { &run_sg<GM, GN, TM, TN, ST, false>, &sg_blocks<GM, GN, TM, TN, ST> }
constexpr SgLaunch kSgRun[] = {
#include "gemm_sg_cfgs.inc"
};
#undef LAMINA_SG
static_assert(sizeof kSgRun / sizeof kSgRun[0] == gp::kSgCount);
constexpr SgLaunch kSgPlainRun{
    &run_sg<gp::kSgPlain.GM, gp::kSgPlain.GN, gp::kSgPlain.TM, gp::kSgPlain.TN, gp::kSgPlain.ST, true>, nullptr};

/// The thread's stream capture mode relaxed while it lives, the thread's own restored however the scope ends (a
/// throw too: a global-mode capture after it would no longer refuse unsafe calls)
class RelaxedCapture {
public:
    RelaxedCapture() : relaxed_(cudaThreadExchangeStreamCaptureMode(&mode_) == cudaSuccess) {
        if (!relaxed_) (void) cudaGetLastError();   // (its own failure: describe() threw a pending one first)
    }
    ~RelaxedCapture() {
        if (relaxed_) (void) cudaThreadExchangeStreamCaptureMode(&mode_);
    }
    RelaxedCapture(const RelaxedCapture&) = delete;
    RelaxedCapture& operator=(const RelaxedCapture&) = delete;

private:
    cudaStreamCaptureMode mode_ = cudaStreamCaptureModeRelaxed;
    bool relaxed_;
};

/// A card as the driver reports it, the probe counts it and the occupancy calculator holds its instances, with the
/// thread's capture mode relaxed meanwhile: a card's first product may come inside a graph capture.  An error an
/// earlier call left is thrown under gemm's name first, not cleared with the queries' own.
gp::Device describe(int dev) {
    check("an error pending before the card's first product");
    const RelaxedCapture relaxed;
    gp::Device d;
    const auto attr = [dev](cudaDeviceAttr a) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, a, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        return v;
    };
    int sms = 0, major = 0;
    if (const cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); e != cudaSuccess)
        die("the card's SM count", e);
    if (const cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev); e != cudaSuccess)
        die("the card's architecture", e);
    d.cc = 10 * major + attr(cudaDevAttrComputeCapabilityMinor);
    d.sms = std::max(1, sms);
    d.l2 = attr(cudaDevAttrL2CacheSize);
    d.clock_khz = attr(cudaDevAttrClockRate);
    d.mem_khz = attr(cudaDevAttrMemoryClockRate);
    d.bus_bits = attr(cudaDevAttrGlobalMemoryBusWidth);
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess)
        std::snprintf(d.name, sizeof d.name, "%.*s", (int) sizeof d.name - 1, p.name);
    else (void) cudaGetLastError();
    probe_rates(d.mma, d.ffma);
    for (int i = 0; i < gp::kTcCount; ++i) d.tc_blocks[i] = kTcRun[i].blocks();
    for (int i = 0; i < gp::kSgCount; ++i) d.sg_blocks[i] = kSgRun[i].blocks();
    return d;
}

void describe_text(const gp::Card& c, char* out, size_t n) {
    const gp::Device& d = c.d;
    int at = std::snprintf(out, n, "sm_%d sms=%d l2=%lld clock_khz=%lld mem_khz=%lld bus_bits=%d mma=%d ffma=%d fit=%s",
                           d.cc, d.sms, (long long) d.l2, (long long) d.clock_khz, (long long) d.mem_khz, d.bus_bits,
                           d.mma, d.ffma, c.m.lineage >= 0 ? gp::kFits[c.m.lineage].key : "mean");
    const auto list = [&](const char* key, const int* v, int count) {
        for (int i = 0; i < count && at >= 0 && (size_t) at < n; ++i)
            at += i == 0 ? std::snprintf(out + at, n - (size_t) at, " %s=%d", key, v[i])
                         : std::snprintf(out + at, n - (size_t) at, ",%d", v[i]);
    };
    list("tc_blocks", d.tc_blocks, gp::kTcCount);
    list("sg_blocks", d.sg_blocks, gp::kSgCount);
}

/// The current card's description and model, made at its first product (the probe's few hundred microseconds) and
/// told on stderr once
const gp::Card& card() {
    static gp::Card cards[kMaxDevices];
    static std::atomic<bool> have[kMaxDevices];
    static std::mutex making;
    const int dev = table_device("gemm");
    if (!have[dev].load(std::memory_order_acquire)) {
        const std::lock_guard<std::mutex> lock(making);
        if (!have[dev].load(std::memory_order_relaxed)) {
            cards[dev] = gp::card_of(describe(dev));
            char text[512];
            describe_text(cards[dev], text, sizeof text);
            std::fprintf(stderr, "gemm: GPU %d (%s): %s\n", dev, cards[dev].d.name, text);
            have[dev].store(true, std::memory_order_release);
        }
    }
    return cards[dev];
}

/// gemm_plan's choice for the current card.  A thread keeps its last plans: a chunk repeats its shapes layer after
/// layer.
template <typename F, size_t n>
gp::Plan plan(const gp::Card& c, const F (&list)[n], int64_t T, int64_t N, int64_t K, size_t scratch_bytes,
              double other) {
    struct Slot {
        int64_t T, N, K;
        size_t scratch;
        int dev;
        gp::Plan p;
    };
    constexpr int kSlots = 32;
    thread_local Slot cache[kSlots];
    thread_local int filled = 0, next = 0;
    const int dev = table_device("gemm");
    for (int i = 0; i < filled; ++i)
        if (cache[i].T == T && cache[i].N == N && cache[i].K == K && cache[i].scratch == scratch_bytes &&
            cache[i].dev == dev)
            return cache[i].p;
    const gp::Plan best = gp::choose(c, list, T, N, K, scratch_bytes, other);
    if (best.cfg < 0 && !(other < gp::kNoOther)) {   // (every card of compute capability 8.0 and newer runs them all)
        refuse("gemm: no instance runs on this card (%lld x %lld x %lld)", (long long) T, (long long) N, (long long) K);
    }
    cache[next] = {T, N, K, scratch_bytes, dev, best};
    next = (next + 1) % kSlots;
    filled = std::min(filled + 1, kSlots);
    return best;
}

bool aligned16(const void* p) { return ((uintptr_t) p & 15) == 0; }
/// The splits' scratch, read and written four floats at a time
void check_scratch(const char* fn, const GemmScratch& s) {
    if (!aligned16(s.p)) refuse("%s: the scratch must be 16-byte aligned", fn);
}
size_t part_bytes(int64_t T, int64_t N) { return (size_t) gp::part_floats(T, N) * sizeof(float); }

/// A launch's split count as it runs, K's parts in whole slabs: `kz` a part's length.
int whole_slabs(int64_t K, int splits, int slab, int64_t& kz) {
    kz = K;
    if (splits <= 1) return 1;
    kz = ((K + splits - 1) / splits + slab - 1) / slab * slab;
    return (int) ((K + kz - 1) / kz);
}

/// A launch's arguments (TcArgs, SgArgs) for product p but the flags: its operands, shape and tiles' order, K's parts
/// in whole slabs; split, each part's sums into the scratch (part_floats apart), else into Y.  Returns the split
/// count as it runs.
template <class Args, class P>
int fill_args(Args& a, const P& p, int64_t ldx, int64_t ldy, bool t_inner, int nT, int nN, int splits, int slab,
              const GemmScratch& scratch) {
    a.x = p.x;
    a.w = p.w;
    a.ldx = ldx;
    a.T = (int) p.T;
    a.N = (int) p.N;
    a.K = (int) p.K;
    a.nI = t_inner ? nT : nN;
    int64_t kz = 0;
    splits = whole_slabs(p.K, splits, slab, kz);
    a.kz = (int) kz;
    const bool split = splits > 1;
    a.y = split ? static_cast<decltype(a.y)>(scratch.p) : p.y;
    a.ldy = split ? p.N : ldy;
    a.zstride = split ? gp::part_floats(p.T, p.N) : 0;
    a.alpha = split ? 1.0f : p.alpha;
    a.beta = split ? 0.0f : p.beta;
    return splits;
}
/// The split parts' sums into Y (tc_reduce_kernel: four outputs a thread)
void launch_reduce(const GemmScratch& scratch, void* y, bool y_half, int64_t ldy, int64_t T, int64_t N, int splits,
                   float alpha, float beta, cudaStream_t st) {
    const long long zs = gp::part_floats(T, N);
    const unsigned blocks = (unsigned) ((zs / 4 + 255) / 256);
    if (y_half)
        tc_reduce_kernel<true>
            <<<blocks, 256, 0, st>>>((const float*) scratch.p, y, ldy, zs, (int) T, (int) N, splits, alpha, beta);
    else
        tc_reduce_kernel<false>
            <<<blocks, 256, 0, st>>>((const float*) scratch.p, y, ldy, zs, (int) T, (int) N, splits, alpha, beta);
}

void launch_tc(const gp::TcForm& f, const TcLaunch& r, int splits, bool t_inner, const Gemm16& p, int64_t ldx,
               int64_t ldy, const GemmScratch& scratch, cudaStream_t st) {
    const int nT = (int) ((p.T + f.bm() - 1) / f.bm()), nN = (int) ((p.N + f.bn() - 1) / f.bn());
    TcArgs a{};
    splits = fill_args(a, p, ldx, ldy, t_inner, nT, nN, splits, f.BK, scratch);
    // a store of two values: Y's pairs (the parts' rows N floats apart in the aligned scratch) at multiples of their
    // size
    if (splits > 1) {
        a.flags = (p.N % 2 == 0 ? kYPair : 0) | (t_inner ? kTInner : 0);
    } else {
        const int esz = p.y_half ? 2 : 4;
        const bool pair = ((uintptr_t) p.y % (2 * esz)) == 0 && ldy % 2 == 0;
        a.flags = (p.y_half ? kYHalf : 0) | (pair ? kYPair : 0) | (t_inner ? kTInner : 0);
    }
    r.run[p.bf16](a, dim3((unsigned) (nT * nN), 1, (unsigned) splits), st);
    if (splits > 1) launch_reduce(scratch, p.y, p.y_half, ldy, p.T, p.N, splits, p.alpha, p.beta, st);
}

void launch_sg(const gp::SgForm& f, const SgLaunch& r, int splits, bool t_inner, const Gemm32& p, int64_t ldx,
               int64_t ldy, const GemmScratch& scratch, cudaStream_t st) {
    const int nT = (int) ((p.T + f.bm() - 1) / f.bm()), nN = (int) ((p.N + f.bn() - 1) / f.bn());
    SgArgs a{};
    splits = fill_args(a, p, ldx, ldy, t_inner, nT, nN, splits, kSgK, scratch);
    // a store of four values: Y's fours (the parts' rows N floats apart in the aligned scratch) at multiples of 16
    // bytes
    const bool quad = splits > 1 ? p.N % 4 == 0 : aligned16(p.y) && ldy % 4 == 0;
    a.flags = (t_inner ? kTInner : 0) | (quad ? kYQuad : 0);
    r.run(a, dim3((unsigned) (nT * nN), 1, (unsigned) splits), st);
    if (splits > 1) launch_reduce(scratch, p.y, false, ldy, p.T, p.N, splits, p.alpha, p.beta, st);
}

/// Rows that take plain loads: the plain instance's tiles, K split for a block an SM where the scratch has the room.
template <class Form>
int plain_splits(const Form& f, const gp::Card& c, int64_t T, int64_t N, int64_t K, const GemmScratch& scratch) {
    const size_t part = part_bytes(T, N);
    const int64_t tiles = ((T + f.bm() - 1) / f.bm()) * ((N + f.bn() - 1) / f.bn());
    int z = (int) std::min<int64_t>((c.d.sms + tiles - 1) / tiles, (K + f.bk() - 1) / f.bk());
    z = (int) std::min<size_t>((size_t) z, scratch.p != nullptr && part > 0 ? scratch.bytes / part : 1);
    return std::max(1, z);
}

[[noreturn]] void bad_form(const char* what, int form, int splits, int64_t T, int64_t N, int64_t K) {
    refuse("%s: instance %d, %d splits of %lld x %lld x %lld", what, form, splits, (long long) T, (long long) N,
           (long long) K);
}

/// the row kernel's time where it may run (a few outputs a row), else never cheaper
double rows_price(const gp::Card& c, int64_t T, int64_t N, int64_t K) {
    return N <= kRdN ? gp::price_rows(c, T, N, K) : gp::kNoOther;
}

// ---- LAMINA_GEMM_LOG=<file>: every product counted by its card, kind, shape, plan and scratch, the table written to
// the file as the process exits - the products a workload runs, for judging the planner by them (the scratch bounds
// its split counts).  A call made while its stream captures a graph counts once, as captured: the graph's replays are
// not calls.
struct CallCount {
    int64_t calls = 0, captured = 0;
};
// card, kind, output, accumulates, T, N, K, path, instance, splits, X's tiles inner, the scratch's bytes
using CallKey = std::tuple<int, std::string, std::string, bool, int64_t, int64_t, int64_t, std::string, std::string,
                           int, bool, size_t>;
struct CallLog {
    std::mutex mu;
    std::string path;
    std::map<CallKey, CallCount> counts;
    std::map<int, std::string> cards;   // a card's description, as it was at its first product
};
CallLog* g_call_log = nullptr;   // (never freed: it is written at the process's exit)

void write_call_log() {
    CallLog& g = *g_call_log;
    const std::lock_guard<std::mutex> lock(g.mu);
    FILE* f = std::fopen(g.path.c_str(), "w");
    if (f == nullptr) {
        std::fprintf(stderr, "gemm: LAMINA_GEMM_LOG: cannot write %s\n", g.path.c_str());
        return;
    }
    std::fprintf(f, "# the matrix products by card, kind, output, accumulation, shape, plan and scratch "
                    "(LAMINA_GEMM_LOG); calls, of them made while a graph was captured\n");
    for (const auto& [dev, text] : g.cards) std::fprintf(f, "# card %d: %s\n", dev, text.c_str());
    std::fprintf(f, "card\tkind\tout\tacc\tT\tN\tK\tcalls\tcaptured\tpath\tinstance\tsplits\tx_inner\tscratch\n");
    for (const auto& [k, v] : g.counts)
        std::fprintf(f, "%d\t%s\t%s\t%d\t%lld\t%lld\t%lld\t%lld\t%lld\t%s\t%s\t%d\t%d\t%zu\n", std::get<0>(k),
                     std::get<1>(k).c_str(), std::get<2>(k).c_str(), (int) std::get<3>(k), (long long) std::get<4>(k),
                     (long long) std::get<5>(k), (long long) std::get<6>(k), (long long) v.calls,
                     (long long) v.captured, std::get<7>(k).c_str(), std::get<8>(k).c_str(), std::get<9>(k),
                     (int) std::get<10>(k), std::get<11>(k));
    std::fclose(f);
}

/// whether LAMINA_GEMM_LOG names a file (read once)
bool logging() {
    static const bool on = [] {
        const char* p = std::getenv("LAMINA_GEMM_LOG");
        if (p == nullptr || *p == 0) return false;
        g_call_log = new CallLog;
        g_call_log->path = p;
        std::atexit(write_call_log);
        return true;
    }();
    return on;
}

void log_call(const char* kind, bool half_out, bool acc, int64_t T, int64_t N, int64_t K, const char* path,
              const std::string& instance, int splits, bool x_inner, const GemmScratch& scratch, cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess) (void) cudaGetLastError();
    const int dev = table_device("gemm");
    CallLog& g = *g_call_log;
    const std::lock_guard<std::mutex> lock(g.mu);
    if (g.cards.find(dev) == g.cards.end()) {
        char text[512];
        describe_text(card(), text, sizeof text);
        g.cards[dev] = std::string(card().d.name) + ": " + text;
    }
    CallCount& c = g.counts[{dev, kind, half_out ? "f16" : "f32", acc, T, N, K, path, instance, splits, x_inner,
                             scratch.p != nullptr ? scratch.bytes : 0}];
    ++c.calls;
    if (cs == cudaStreamCaptureStatusActive) ++c.captured;
}

template <typename F> std::string name_of(const F& f) {
    char n[48];
    f.name(n, sizeof n);
    return n;
}

}   // namespace

size_t gemm_scratch_bytes(int64_t T, int64_t N) {
    constexpr size_t kSplits = 32, kMost = (size_t) 32 << 20;   // the partials of 32 splits, within 32 MiB
    return std::min<size_t>(kSplits * part_bytes(T, N), kMost);
}

void gemm16(const Gemm16& p, const GemmScratch& scratch, void* stream) {
    if (p.T <= 0 || p.N <= 0) return;
    check_scratch("gemm16", scratch);
    if (p.K <= 0 || p.T > INT32_MAX || p.N > INT32_MAX || p.K > INT32_MAX) {
        refuse("gemm16: %lld x %lld x %lld", (long long) p.T, (long long) p.N, (long long) p.K);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t ldx = p.ldx > 0 ? p.ldx : p.K, ldy = p.ldy > 0 ? p.ldy : p.N;
    const gp::Card& c = card();
    const char* kind = p.bf16 ? "bf16" : "f16";
    if (!(aligned16(p.x) && aligned16(p.w) && ldx % 8 == 0 && p.K % 8 == 0)) {
        const int z = plain_splits(gp::kTcPlain, c, p.T, p.N, p.K, scratch);
        if (logging())
            log_call(kind, p.y_half, p.beta != 0.0f, p.T, p.N, p.K, "plain", name_of(gp::kTcPlain), z, false, scratch,
                     st);
        launch_tc(gp::kTcPlain, kTcPlainRun, z, false, p, ldx, ldy, scratch, st);
        check("gemm16");
        return;
    }
    // a few outputs a row: the row kernel where the model has it cheaper than the tiles
    const gp::Plan pl =
        plan(c, gp::kTc, p.T, p.N, p.K, scratch.p != nullptr ? scratch.bytes : 0, rows_price(c, p.T, p.N, p.K));
    if (logging())
        log_call(kind, p.y_half, p.beta != 0.0f, p.T, p.N, p.K, pl.cfg < 0 ? "rows" : "plan",
                 pl.cfg < 0 ? std::string() : name_of(gp::kTc[pl.cfg]), pl.splits, pl.t_inner, scratch, st);
    if (pl.cfg < 0) {
        RdArgs a{};
        a.x = p.x;
        a.w = p.w;
        a.y = p.y;
        a.ldx = ldx;
        a.ldy = ldy;
        a.T = (int) p.T;
        a.N = (int) p.N;
        a.K = (int) p.K;
        a.wpr = gemmk::kRdWarps;   // a row a block: every warp on it
        a.alpha = p.alpha;
        a.beta = p.beta;
        a.flags = p.y_half ? kYHalf : 0;
        if (p.bf16) rd_kernel<true><<<(unsigned) p.T, gemmk::kRdWarps * 32, 0, st>>>(a);
        else rd_kernel<false><<<(unsigned) p.T, gemmk::kRdWarps * 32, 0, st>>>(a);
    } else {
        launch_tc(gp::kTc[pl.cfg], kTcRun[pl.cfg], pl.splits, pl.t_inner, p, ldx, ldy, scratch, st);
    }
    check("gemm16");
}

int gemm16_plan(int64_t T, int64_t N, int64_t K, size_t scratch_bytes, char* name, size_t name_size, bool* x_inner) {
    const gp::Card& c = card();
    const gp::Plan pl = plan(c, gp::kTc, T, N, K, scratch_bytes, rows_price(c, T, N, K));
    if (pl.cfg < 0) std::snprintf(name, name_size, "rows");
    else gp::kTc[pl.cfg].name(name, name_size);
    if (x_inner != nullptr) *x_inner = pl.t_inner;
    return pl.splits;
}

int gemm16_forms(int form, char* name, size_t name_size) {
    if (form >= 0 && form < gp::kTcCount && name != nullptr) gp::kTc[form].name(name, name_size);
    return gp::kTcCount;
}

void gemm16_form(int form, int splits, bool x_inner, const Gemm16& p, const GemmScratch& scratch, void* stream) {
    if (p.T <= 0 || p.N <= 0) return;
    check_scratch("gemm16_form", scratch);
    const int64_t ldx = p.ldx > 0 ? p.ldx : p.K, ldy = p.ldy > 0 ? p.ldy : p.N;
    if (form < 0 || form >= gp::kTcCount || p.K <= 0 || !aligned16(p.x) || !aligned16(p.w) || ldx % 8 != 0 ||
        p.K % 8 != 0 || splits < 1 ||
        (splits > 1 && (scratch.p == nullptr || scratch.bytes / part_bytes(p.T, p.N) < (size_t) splits)))
        bad_form("gemm16_form", form, splits, p.T, p.N, p.K);
    launch_tc(gp::kTc[form], kTcRun[form], splits, x_inner, p, ldx, ldy, scratch, (cudaStream_t) stream);
    check("gemm16_form");
}

void gemm16_grouped(const uint16_t* const* x, const uint16_t* const* w, float* const* y, const int* rows, int n,
                    int64_t N, int64_t K, void* stream) {
    if (n <= 0 || N <= 0) return;
    if (K <= 0 || K % 8 != 0 || N > INT32_MAX || K > INT32_MAX) {
        refuse("gemm16_grouped: %lld x %lld (K a multiple of 8)", (long long) N, (long long) K);
    }
    // 64 x 128 tiles, eight warps: an expert's rows are few, and a batch's tiles fill the card without splitting K
    constexpr int MT = 2, NT = 2, WM = 2, WN = 4, BK = 32, ST = 3, BM = 16 * MT * WM, BN = 16 * NT * WN;
    constexpr int smem = tc_smem_bytes<MT, NT, WM, WN, BK, ST>();
    static SmemOnce once;
    const cudaStream_t st = (cudaStream_t) stream;
    const int nN = (int) ((N + BN - 1) / BN);
    if (logging()) {
        int64_t total = 0;
        for (int i = 0; i < n; ++i) total += std::max(rows[i], 0);
        if (total > 0)
            log_call("f16", false, false, total, N, K, "grouped", name_of(gp::TcForm{MT, NT, WM, WN, BK, ST, {}, {}}),
                     1, false, GemmScratch{}, st);
    }
    for (int i0 = 0; i0 < n; i0 += kTcGroupMax) {
        TcGroupArgs a{};
        a.x = x + i0;
        a.w = w + i0;
        a.y = y + i0;
        a.n = std::min(kTcGroupMax, n - i0);
        a.N = (int) N;
        a.K = (int) K;
        int blocks = 0;
        for (int i = 0; i < a.n; ++i) {
            a.first[i] = blocks;
            a.rows[i] = rows[i0 + i];
            blocks += (std::max(rows[i0 + i], 0) + BM - 1) / BM * nN;
        }
        a.first[a.n] = blocks;
        if (blocks == 0) continue;
        once(tc_group_kernel<MT, NT, WM, WN, BK, ST>, smem, "gemm16_grouped");
        tc_group_kernel<MT, NT, WM, WN, BK, ST><<<(unsigned) blocks, 32 * WM * WN, smem, st>>>(a);
    }
    check("gemm16_grouped");
}

void gemm32(const Gemm32& p, const GemmScratch& scratch, void* stream) {
    if (p.T <= 0 || p.N <= 0) return;
    check_scratch("gemm32", scratch);
    if (p.K <= 0 || p.T > INT32_MAX || p.N > INT32_MAX || p.K > INT32_MAX) {
        refuse("gemm32: %lld x %lld x %lld", (long long) p.T, (long long) p.N, (long long) p.K);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t ldx = p.ldx > 0 ? p.ldx : p.K, ldy = p.ldy > 0 ? p.ldy : p.N;
    const gp::Card& c = card();
    if (!(aligned16(p.x) && aligned16(p.w) && ldx % 4 == 0 && p.K % 4 == 0)) {
        const int z = plain_splits(gp::kSgPlain, c, p.T, p.N, p.K, scratch);
        if (logging())
            log_call("f32", false, p.beta != 0.0f, p.T, p.N, p.K, "plain", name_of(gp::kSgPlain), z, false, scratch,
                     st);
        launch_sg(gp::kSgPlain, kSgPlainRun, z, false, p, ldx, ldy, scratch, st);
    } else {
        const gp::Plan pl = plan(c, gp::kSg, p.T, p.N, p.K, scratch.p != nullptr ? scratch.bytes : 0, gp::kNoOther);
        if (logging())
            log_call("f32", false, p.beta != 0.0f, p.T, p.N, p.K, "plan", name_of(gp::kSg[pl.cfg]), pl.splits,
                     pl.t_inner, scratch, st);
        launch_sg(gp::kSg[pl.cfg], kSgRun[pl.cfg], pl.splits, pl.t_inner, p, ldx, ldy, scratch, st);
    }
    check("gemm32");
}

int gemm32_plan(int64_t T, int64_t N, int64_t K, size_t scratch_bytes, char* name, size_t name_size, bool* x_inner) {
    const gp::Plan pl = plan(card(), gp::kSg, T, N, K, scratch_bytes, gp::kNoOther);
    gp::kSg[pl.cfg].name(name, name_size);
    if (x_inner != nullptr) *x_inner = pl.t_inner;
    return pl.splits;
}

int gemm32_forms(int form, char* name, size_t name_size) {
    if (form >= 0 && form < gp::kSgCount && name != nullptr) gp::kSg[form].name(name, name_size);
    return gp::kSgCount;
}

void gemm32_form(int form, int splits, bool x_inner, const Gemm32& p, const GemmScratch& scratch, void* stream) {
    if (p.T <= 0 || p.N <= 0) return;
    check_scratch("gemm32_form", scratch);
    const int64_t ldx = p.ldx > 0 ? p.ldx : p.K, ldy = p.ldy > 0 ? p.ldy : p.N;
    if (form < 0 || form >= gp::kSgCount || p.K <= 0 || !aligned16(p.x) || !aligned16(p.w) || ldx % 4 != 0 ||
        p.K % 4 != 0 || splits < 1 ||
        (splits > 1 && (scratch.p == nullptr || scratch.bytes / part_bytes(p.T, p.N) < (size_t) splits)))
        bad_form("gemm32_form", form, splits, p.T, p.N, p.K);
    launch_sg(gp::kSg[form], kSgRun[form], splits, x_inner, p, ldx, ldy, scratch, (cudaStream_t) stream);
    check("gemm32_form");
}

void gemm_device_text(char* text, size_t size) { describe_text(card(), text, size); }

}   // namespace lamina::kernels
