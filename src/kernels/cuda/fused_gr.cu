// src/kernels/cuda/fused_gr.cu - see include/lamina/kernels/fused_gr.hpp.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/warp.cuh"
#include "xor_scatter.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace lamina::kernels {
namespace {

constexpr int DT = kFusedGrMaxT;   // tokens a down launch: every token of a read
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int UPM_COLS = 16;            // up: columns of every stream a block
constexpr float kGateEmaRate = 0.25f;   // the gates' running average: a quarter of the way to a read's mean

// down: the NR rows in DG groups of DRB = DW warps x DR rows, the input in DS slices of DCS columns (a slice lies in
// one stream); a block per (slice, group), up to DT tokens a launch.  In 8 bits a group's code rows go to DQW warps of
// DQR rows and its injection row to warp DQW.  The tiling of each compiled shape:
template <int SH> struct DownTile;
template <> struct DownTile<lamina::core::kShapeFlashNext> {   // 324 rows: 4 groups of 9 warps x 9, 20 slices of 512
    static constexpr int DG = 4, DS = 20, DW = 9, DR = 9, DQW = 8;
};
template <> struct DownTile<lamina::core::kShapeQwen4A3B> {   // 260 rows: 4 groups of 5 warps x 13, 16 slices of 512
    static constexpr int DG = 4, DS = 16, DW = 5, DR = 13, DQW = 4;
};

// The kernels' numbers for compiled shape SH (core/geometry.hpp)
template <int SH> struct Gr {
    static constexpr int N = (int) lamina::core::kCompiledShapes[SH].n_embd;   // n_embd
    static constexpr int HC = (int) lamina::core::kCompiledShapes[SH].hc;      // streams
    static constexpr int D = N * HC;
    static constexpr int LR = (int) lamina::core::kCompiledShapes[SH].hc_lr;   // hc_lr
    static constexpr int NR = LR + HC;   // the down projection's rows: w_down's hc_lr, then w_inject's hc
    static constexpr int DG = DownTile<SH>::DG, DS = DownTile<SH>::DS, DW = DownTile<SH>::DW, DR = DownTile<SH>::DR;
    static constexpr int DTH = DW * 32, DRB = DW * DR, DCS = D / DS, DSPC = DS / HC, DSTEPS = DCS / 256, DNF = DCS / 4;
    static_assert(DRB * DG == NR && DCS % 256 == 0 && DS % HC == 0 && DNF <= DTH, "down geometry");
    static constexpr int DQW = DownTile<SH>::DQW, DQR = LR / DG / DQW;   // the code rows' warps a group, rows a warp
    static_assert(DQW * DQR * DG == LR && DQW + 1 == DW && DG == HC, "8-bit down geometry: a group's injection row");
    // up: UPM_COLS columns of every stream a block, UPM_ROWS rows a warp; a row of w_up is hc_lr / 8 lanes' 8 values,
    // read in one or two steps
    static constexpr int UPM_BLOCKS = N / UPM_COLS, UPM_ROWS = HC * UPM_COLS / WARPS;
    // (the warps' rows in whole steps of up to 4 rows: the kernels' RW)
    static_assert(N % UPM_COLS == 0 && UPM_ROWS * WARPS == HC * UPM_COLS && UPM_ROWS % 4 == 0 && LR % 32 == 0 &&
                      LR / 8 >= 32 && LR / 8 <= 64,
                  "up geometry");
    // the scratch (floats): DG counters, the slices' sums of squares [DG][DS][DT], the partial dots [DS][DT][NR]
    static constexpr int SC_CTR = 0, SC_SSP = 64, SC_PART = SC_SSP + DG * DS * DT, SC_FLOATS = SC_PART + DS * DT * NR;
    static_assert(DG <= SC_SSP, "the counters");
};

// 8 bf16 packed in a uint4 against 8 floats held as two float4, summed from 0
__device__ __forceinline__ float dot8h(const uint4 w, const float4 x0, const float4 x1) {
    return bf16x8_fma(0.0f, w, x0, x1);
}

// 8 int8 (two words) against 8 floats held as two float4, in the order of dot8h: each byte biased by 128 into the low
// mantissa bits of 2^23, less 2^23 + 128, is the code exactly
__device__ __forceinline__ float i8f(uint32_t biased, unsigned sel) {
    return __uint_as_float(__byte_perm(biased, 0x4B000000u, sel)) - 8388736.0f;
}
__device__ __forceinline__ float dot8q(const uint2 w, const float4 x0, const float4 x1) {
    const uint32_t a = w.x ^ 0x80808080u, b = w.y ^ 0x80808080u;
    float acc = 0.0f;
    acc = fmaf(i8f(a, 0x7650u), x0.x, acc);
    acc = fmaf(i8f(a, 0x7651u), x0.y, acc);
    acc = fmaf(i8f(a, 0x7652u), x0.z, acc);
    acc = fmaf(i8f(a, 0x7653u), x0.w, acc);
    acc = fmaf(i8f(b, 0x7650u), x1.x, acc);
    acc = fmaf(i8f(b, 0x7651u), x1.y, acc);
    acc = fmaf(i8f(b, 0x7652u), x1.z, acc);
    acc = fmaf(i8f(b, 0x7653u), x1.w, acc);
    return acc;
}
__device__ __forceinline__ float f16f(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
};

__host__ __device__ constexpr int pow2_floor(int n) { return n < 2 ? 1 : 2 * pow2_floor(n / 2); }

// v[B, V) summed across the warp in power-of-two chunks of xor_scatter; emit(value, sum) on one lane per value
template <int V, int B, int VT, typename F>
__device__ __forceinline__ void reduce_chunks(const float (&v)[VT], int lane, F& emit) {
    if constexpr (B < V) {
        constexpr int P = pow2_floor(V - B > 32 ? 32 : V - B);
        float cv[P];
#pragma unroll
        for (int e = 0; e < P; ++e) cv[e] = v[B + e];
        xor_scatter<P>(cv, lane);
        if ((lane & (32 / P - 1)) == 0) emit(B + xor_scatter_index<P>(lane), cv[0]);
        reduce_chunks<V, B + P, VT>(v, lane, emit);
    }
}

// A down kernel's dots of tokens [K0, K0 + TN): each step's activation chunks of the group (xs, staged split into chunk
// halves) against the warp's NRW rows, acc = dot(row, step, x0, x1, acc), then the sums across the warp, emit(row,
// token, sum).  The tokens go in groups of up to kDownGroup against the same weight registers: more sums at once
// spill past the 168 registers a thread of a 288-thread block has.  Each sum adds its steps in the same order whatever
// its group and the launch's tokens.
constexpr int kDownGroup = 4;
template <int K0, int TN, int NRW, int DSTEPS, int DNF, typename Dot, typename Emit>
__device__ __forceinline__ void down_group(const float4 (*xs)[DNF], int lane, Dot& dot, Emit& emit) {
    float acc[NRW * TN];
#pragma unroll
    for (int e = 0; e < NRW * TN; ++e) acc[e] = 0.0f;
#pragma unroll
    for (int j = 0; j < DSTEPS; ++j) {
        float4 x0[TN], x1[TN];
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            x0[k] = xs[K0 + k][j * 32 + lane];
            x1[k] = xs[K0 + k][DNF / 2 + j * 32 + lane];
        }
#pragma unroll
        for (int i = 0; i < NRW; ++i)
#pragma unroll
            for (int k = 0; k < TN; ++k) acc[i * TN + k] = dot(i, j, x0[k], x1[k], acc[i * TN + k]);
    }
    auto at = [&](int vi, float sum) { emit(vi / TN, K0 + vi % TN, sum); };
    reduce_chunks<NRW * TN, 0, NRW * TN>(acc, lane, at);
}
// reload() before the second group: the weights loaded again (from the caches), where holding them through the first
// group's sums spills
template <int TT, int NRW, int DSTEPS, int DNF, typename Dot, typename Emit, typename Reload>
__device__ __forceinline__ void down_groups(const float4 (*xs)[DNF], int lane, Dot dot, Emit emit, Reload reload) {
    static_assert(TT <= 2 * kDownGroup, "two groups at most");
    down_group<0, (TT < kDownGroup ? TT : kDownGroup), NRW, DSTEPS, DNF>(xs, lane, dot, emit);
    if constexpr (TT > kDownGroup) {
        reload();
        down_group<kDownGroup, TT - kDownGroup, NRW, DSTEPS, DNF>(xs, lane, dot, emit);
    }
}

// The down projection and the injection of TT tokens.  Block (s, g): warp w takes rows g DRB + w DR + [0, DR) of
// [w_down; w_inject] over the slice's DCS columns, a lane 8 columns a step, each activation chunk loaded once for its
// DR rows.  The slice's R' = R + bo_prev * 2 sigmoid(inj_prev / hc) times w_norm is staged in shared memory split into
// the halves of the 8-column chunks (conflict-free 16-byte reads), and the sums of squares of R' go to the scratch:
// a slice lies in one stream, so the stream's 1/rms multiplies the slice sums later.  The group's last block (a
// counter) adds each row's partials in slice order, per stream times the stream's 1/rms, and writes lo = silu(y / hc)
// or the injection; group 0's also writes rs.  Every token's arithmetic is the same whatever its place in the window
// and the window's size.
template <int SH, int TT>
__global__ void __launch_bounds__(Gr<SH>::DTH) gr_down_split_kernel(GrMulti m, float* __restrict__ scratch) {
    using G = Gr<SH>;
    constexpr int N = G::N, HC = G::HC, D = G::D, LR = G::LR, NR = G::NR, DS = G::DS, DW = G::DW, DR = G::DR;
    constexpr int DTH = G::DTH, DRB = G::DRB, DCS = G::DCS, DSPC = G::DSPC, DSTEPS = G::DSTEPS, DNF = G::DNF;
    constexpr int SC_CTR = G::SC_CTR, SC_SSP = G::SC_SSP, SC_PART = G::SC_PART;
    static_assert(TT >= 1 && TT <= DT, "tokens a launch");
    __shared__ __align__(16) float4 xs[TT][DNF];
    __shared__ float ssw[TT][DW];
    __shared__ float s_rs[TT][HC];
    __shared__ bool s_last;
    unsigned* ctr = reinterpret_cast<unsigned*>(scratch + SC_CTR);
    float* ssp = scratch + SC_SSP;
    float* part = scratch + SC_PART;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int s = blockIdx.x, g = blockIdx.y;
    const int c = s / DSPC, col0 = s * DCS;
    const bool has_inj = m.a[0].w_inject != nullptr;
    const int rb0 = g * DRB + warp * DR;
    // the staging loads first, then the weights
    float4 pr[TT], pb[TT], pw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < DNF) {
        pw = *reinterpret_cast<const float4*>(m.a[0].w_norm + col0 + 4 * t);
#pragma unroll
        for (int k = 0; k < TT; ++k) {
            const FusedGrArgs& a = m.a[k];
            pr[k] = *reinterpret_cast<const float4*>(a.R + col0 + 4 * t);
            if (a.apply) pb[k] = *reinterpret_cast<const float4*>(a.bo_prev + col0 - c * N + 4 * t);
        }
    }
    uint4 w[DR][DSTEPS];
    auto load_rows = [&] {
#pragma unroll
        for (int i = 0; i < DR; ++i) {
            const int rb = rb0 + i;
            const bool ok = rb < LR || has_inj;
            const uint16_t* base =
                rb < LR ? m.a[0].w_down + (size_t) rb * D : m.a[0].w_inject + (size_t) (ok ? rb - LR : 0) * D;
            const uint4* w4 = reinterpret_cast<const uint4*>(base + col0) + lane;
#pragma unroll
            for (int j = 0; j < DSTEPS; ++j) w[i][j] = ok ? __ldg(w4 + j * 32) : make_uint4(0, 0, 0, 0);
        }
    };
    load_rows();
#pragma unroll
    for (int k = 0; k < TT; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoid_rn(a.inj_prev[c] / (float) HC) : 0.0f;
        float sq = 0.0f;
        if (t < DNF) {
            float4 r = pr[k];
            if (a.apply) {
                r.x = fmaf(pb[k].x, gw, r.x);
                r.y = fmaf(pb[k].y, gw, r.y);
                r.z = fmaf(pb[k].z, gw, r.z);
                r.w = fmaf(pb[k].w, gw, r.w);
            }
            sq = fmaf(r.x, r.x, sq);
            sq = fmaf(r.y, r.y, sq);
            sq = fmaf(r.z, r.z, sq);
            sq = fmaf(r.w, r.w, sq);
            xs[k][(t & 1) * (DNF / 2) + (t >> 1)] = make_float4(r.x * pw.x, r.y * pw.y, r.z * pw.z, r.w * pw.w);
        }
        sq = warp_sum(sq);
        if (lane == 0) ssw[k][warp] = sq;
    }
    __syncthreads();
    if (t < TT) {
        float sq = 0.0f;
#pragma unroll
        for (int q = 0; q < DW; ++q) sq += ssw[t][q];
        ssp[(g * DS + s) * DT + t] = sq;
    }
    down_groups<TT, DR, DSTEPS, DNF>(
        xs, lane, [&](int i, int j, float4 x0, float4 x1, float a) { return a + dot8h(w[i][j], x0, x1); },
        [&](int i, int k, float sum) {
            const int rb = rb0 + i;
            if (rb < LR || has_inj) part[(s * DT + k) * NR + rb] = sum;
        },
        load_rows);
    // the group's last block
    __threadfence();
    __syncthreads();
    if (t == 0) s_last = atomicAdd(ctr + g, 1u) == (unsigned) (DS - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (t < TT * HC) {
        const int k = t / HC, cc = t - k * HC;
        float sq = 0.0f;
#pragma unroll
        for (int q = 0; q < DSPC; ++q) sq += __ldcg(ssp + (g * DS + cc * DSPC + q) * DT + k);
        s_rs[k][cc] = rsqrtf(sq / (float) N + m.a[0].eps);
    }
    __syncthreads();
    for (int e = t; e < TT * DRB; e += DTH) {
        const int k = e / DRB, r = e - k * DRB, rb = g * DRB + r;
        if (rb >= LR && !has_inj) continue;
        float y = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float p = 0.0f;
#pragma unroll
            for (int q = 0; q < DSPC; ++q) p += __ldcg(part + ((cc * DSPC + q) * DT + k) * NR + rb);
            y = fmaf(s_rs[k][cc], p, y);
        }
        if (rb >= LR) {
            m.a[k].inject_out[rb - LR] = y;
        } else {
            m.a[k].lo[rb] = silu_rn(y / (float) HC);
        }
    }
    if (g == 0 && t < TT * HC) m.a[t / HC].rs[t % HC] = s_rs[t / HC][t % HC];
    if (t == 0) ctr[g] = 0u;
}

// The down projection in 8 bits: the BF16 kernel's slices, staging, sums of squares and reduction; a group's rows of
// q_down go to warps 0 .. DQW - 1 (Flash-Next's 80 to warps 0-7, ten each), a lane 8 codes a step with their 32-column
// block's scale, and its injection row (BF16) to warp DQW.
template <int SH, int TT>
__global__ void __launch_bounds__(Gr<SH>::DTH) gr_down_q8_split_kernel(GrMulti m, float* __restrict__ scratch) {
    using G = Gr<SH>;
    constexpr int N = G::N, HC = G::HC, D = G::D, LR = G::LR, NR = G::NR, DS = G::DS, DW = G::DW, DTH = G::DTH;
    constexpr int DCS = G::DCS, DSPC = G::DSPC, DSTEPS = G::DSTEPS, DNF = G::DNF, DQW = G::DQW, DQR = G::DQR;
    constexpr int SC_CTR = G::SC_CTR, SC_SSP = G::SC_SSP, SC_PART = G::SC_PART;
    static_assert(TT >= 1 && TT <= DT, "tokens a launch");
    __shared__ __align__(16) float4 xs[TT][DNF];
    __shared__ float ssw[TT][DW];
    __shared__ float s_rs[TT][HC];
    __shared__ bool s_last;
    unsigned* ctr = reinterpret_cast<unsigned*>(scratch + SC_CTR);
    float* ssp = scratch + SC_SSP;
    float* part = scratch + SC_PART;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int s = blockIdx.x, g = blockIdx.y;
    const int c = s / DSPC, col0 = s * DCS;
    const bool inj_warp = warp == DQW, has_inj = m.a[0].w_inject != nullptr;
    const int rq0 = g * (DQW * DQR) + warp * DQR;   // the warp's first code row
    float4 pr[TT], pb[TT], pw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < DNF) {
        pw = *reinterpret_cast<const float4*>(m.a[0].w_norm + col0 + 4 * t);
#pragma unroll
        for (int k = 0; k < TT; ++k) {
            const FusedGrArgs& a = m.a[k];
            pr[k] = *reinterpret_cast<const float4*>(a.R + col0 + 4 * t);
            if (a.apply) pb[k] = *reinterpret_cast<const float4*>(a.bo_prev + col0 - c * N + 4 * t);
        }
    }
    uint2 w[DQR][DSTEPS];
    float sc[DQR][DSTEPS];
    uint4 wi[DSTEPS];
    auto load_codes = [&] {
#pragma unroll
        for (int i = 0; i < DQR; ++i) {
            const int8_t* row = m.a[0].q_down + (size_t) (rq0 + i) * D + col0;
            const uint16_t* srow = m.a[0].s_down + (size_t) (rq0 + i) * (D / 32) + col0 / 32;
#pragma unroll
            for (int j = 0; j < DSTEPS; ++j) {
                w[i][j] = __ldg(reinterpret_cast<const uint2*>(row) + j * 32 + lane);
                sc[i][j] = f16f(__ldg(srow + (j * 32 + lane) / 4));
            }
        }
    };
    if (!inj_warp) {
        load_codes();
    } else {
        const uint16_t* row = m.a[0].w_inject + (size_t) (has_inj ? g : 0) * D + col0;
        const uint4* w4 = reinterpret_cast<const uint4*>(row) + lane;
#pragma unroll
        for (int j = 0; j < DSTEPS; ++j) wi[j] = has_inj ? __ldg(w4 + j * 32) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < TT; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoid_rn(a.inj_prev[c] / (float) HC) : 0.0f;
        float sq = 0.0f;
        if (t < DNF) {
            float4 r = pr[k];
            if (a.apply) {
                r.x = fmaf(pb[k].x, gw, r.x);
                r.y = fmaf(pb[k].y, gw, r.y);
                r.z = fmaf(pb[k].z, gw, r.z);
                r.w = fmaf(pb[k].w, gw, r.w);
            }
            sq = fmaf(r.x, r.x, sq);
            sq = fmaf(r.y, r.y, sq);
            sq = fmaf(r.z, r.z, sq);
            sq = fmaf(r.w, r.w, sq);
            xs[k][(t & 1) * (DNF / 2) + (t >> 1)] = make_float4(r.x * pw.x, r.y * pw.y, r.z * pw.z, r.w * pw.w);
        }
        sq = warp_sum(sq);
        if (lane == 0) ssw[k][warp] = sq;
    }
    __syncthreads();
    if (t < TT) {
        float sq = 0.0f;
#pragma unroll
        for (int q = 0; q < DW; ++q) sq += ssw[t][q];
        ssp[(g * DS + s) * DT + t] = sq;
    }
    if (!inj_warp) {
        down_groups<TT, DQR, DSTEPS, DNF>(
            xs, lane,
            [&](int i, int j, float4 x0, float4 x1, float a) { return fmaf(sc[i][j], dot8q(w[i][j], x0, x1), a); },
            [&](int i, int k, float sum) { part[(s * DT + k) * NR + rq0 + i] = sum; }, load_codes);
    } else if (has_inj) {
        float acc[TT];
#pragma unroll
        for (int k = 0; k < TT; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int j = 0; j < DSTEPS; ++j)
#pragma unroll
            for (int k = 0; k < TT; ++k) acc[k] += dot8h(wi[j], xs[k][j * 32 + lane], xs[k][DNF / 2 + j * 32 + lane]);
        auto emit = [=](int k, float sum) { part[(s * DT + k) * NR + LR + g] = sum; };
        reduce_chunks<TT, 0, TT>(acc, lane, emit);
    }
    // the group's last block
    __threadfence();
    __syncthreads();
    if (t == 0) s_last = atomicAdd(ctr + g, 1u) == (unsigned) (DS - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (t < TT * HC) {
        const int k = t / HC, cc = t - k * HC;
        float sq = 0.0f;
#pragma unroll
        for (int q = 0; q < DSPC; ++q) sq += __ldcg(ssp + (g * DS + cc * DSPC + q) * DT + k);
        s_rs[k][cc] = rsqrtf(sq / (float) N + m.a[0].eps);
    }
    __syncthreads();
    constexpr int GR = DQW * DQR + 1;   // a group's rows: its code rows, then its injection row
    for (int e = t; e < TT * GR; e += DTH) {
        const int k = e / GR, r = e - k * GR, rb = r < GR - 1 ? g * (GR - 1) + r : LR + g;
        if (rb >= LR && !has_inj) continue;
        float y = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float p = 0.0f;
#pragma unroll
            for (int q = 0; q < DSPC; ++q) p += __ldcg(part + ((cc * DSPC + q) * DT + k) * NR + rb);
            y = fmaf(s_rs[k][cc], p, y);
        }
        if (rb >= LR) {
            m.a[k].inject_out[rb - LR] = y;
        } else {
            m.a[k].lo[rb] = silu_rn(y / (float) HC);
        }
    }
    if (g == 0 && t < TT * HC) m.a[t / HC].rs[t % HC] = s_rs[t / HC][t % HC];
    if (t == 0) ctr[g] = 0u;
}

// The up projection of TT tokens: each row of w_up read once, RW rows a warp at a time; the TT x RW dots of those rows
// summed by one xor tree (xor_scatter) and every (row, token) epilogue on the lane holding its sum, its inputs fetched
// while the dots run: R <- R' for this block's columns (when apply), mixed[d] = mean_c xn[c,d] * sigmoid(u[c,d]), the
// gates' running average (when gate_ema) and the other read's estimate (when est_norm).  The lo vectors are staged
// split into chunk halves.  The shape's numbers are template arguments: as local constants they moved two of
// Flash-Next's registers on sm_86 (another PTX order of two moves).
template <int SH, int TT, int N = Gr<SH>::N, int HC = Gr<SH>::HC, int LR = Gr<SH>::LR, int UPM_ROWS = Gr<SH>::UPM_ROWS>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    constexpr int RW = TT <= 4 ? 4 : 2;
    constexpr int NV = pow2_at_least(TT * RW);   // sums a lane reduces, zero-padded
    constexpr int LPV = 32 / NV;                 // lanes that end up holding each sum
    __shared__ __align__(16) float4 lo4[TT][2][LR / 8];
    __shared__ float g[TT][HC][UPM_COLS];
    __shared__ float gs[TT][HC][UPM_COLS];   // the gates
    __shared__ float ge[TT][HC][UPM_COLS];   // the estimate's terms
    const bool est = m.a[0].est_norm != nullptr;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < TT * LR / 4; i += THREADS) {
        const int k = i / (LR / 4), f = i - k * (LR / 4);
        lo4[k][f & 1][f >> 1] = reinterpret_cast<const float4*>(m.a[k].lo)[f];
    }
    __syncthreads();
    const int vi = xor_scatter_index<NV>(lane);   // the sum this lane ends with: row vi / TT, token vi % TT
    const int vq = vi / TT, vk = vi - vq * TT;
    const bool epi = (lane & (LPV - 1)) == 0 && vi < TT * RW;
    for (int r0 = warp * UPM_ROWS; r0 < (warp + 1) * UPM_ROWS; r0 += RW) {
        uint4 wa[RW], wb[RW];
#pragma unroll
        for (int q = 0; q < RW; ++q) {
            const int r = r0 + q, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa[q] = __ldg(w4 + lane);
            wb[q] = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        }
        const int er = r0 + vq, ec = er / UPM_COLS, edd = er - ec * UPM_COLS, ei = ec * N + d0 + edd;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f, en = 0.0f, eg = 0.0f;
        bool apply = false;
        if (epi) {
            const FusedGrArgs& a = m.a[vk];
            rv = a.R[ei];
            wn = a.w_norm[ei];
            rsc = a.rs[ec];
            apply = a.apply;
            if (apply) {
                bo = a.bo_prev[d0 + edd];
                ip = a.inj_prev[ec];
            }
            if (est) {
                en = a.est_norm[ei];
                eg = a.est_gates[ei];
            }
        }
        float v[NV];
#pragma unroll
        for (int q = 0; q < RW; ++q)
#pragma unroll
            for (int k = 0; k < TT; ++k) {
                float acc = dot8h(wa[q], lo4[k][0][lane], lo4[k][1][lane]);
                if (lane < LR / 8 - 32) acc += dot8h(wb[q], lo4[k][0][32 + lane], lo4[k][1][32 + lane]);
                v[q * TT + k] = acc;
            }
#pragma unroll
        for (int e = TT * RW; e < NV; ++e) v[e] = 0.0f;
        xor_scatter<NV>(v, lane);
        if (epi) {
            float x = rv;
            if (apply) {
                x = fmaf(bo, 2.0f * sigmoid_rn(ip / (float) HC), x);
                m.a[vk].R_out[ei] = x;
            }
            const float y = x * wn * rsc;
            const float gate = sigmoid_rn(v[0]);
            g[vk][ec][edd] = y * gate;
            gs[vk][ec][edd] = gate;
            ge[vk][ec][edd] = x * rsc * en * eg;
        }
    }
    __syncthreads();
    for (int i = t; i < TT * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (est)
        for (int i = t; i < TT * UPM_COLS; i += THREADS) {
            const int k = i / UPM_COLS, col = i - k * UPM_COLS;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) s += ge[k][c][col];
            m.a[k].est[d0 + col] = s / (float) HC;
        }
    if (m.a[0].gate_ema != nullptr && t < HC * UPM_COLS) {
        const int c = t / UPM_COLS, col = t - c * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < TT; ++k) s += gs[k][c][col];
        float* e = m.a[0].gate_ema + (size_t) c * N + d0 + col;
        *e += kGateEmaRate * (s / (float) TT - *e);
    }
}

// The up projection in 8 bits: the BF16 kernel with each row's hc_lr codes read 8 a lane (Flash-Next's 320: lanes 0-7
// twice), each 8 with their 32-column block's scale, 4 rows a step at any token count (the BF16 kernel takes 2 from 5
// tokens: each is the faster so).
template <int SH, int TT, int N = Gr<SH>::N, int HC = Gr<SH>::HC, int LR = Gr<SH>::LR, int UPM_ROWS = Gr<SH>::UPM_ROWS>
__global__ void __launch_bounds__(THREADS) gr_up_q8_multi_kernel(GrMulti m) {
    constexpr int RW = 4;
    constexpr int NV = pow2_at_least(TT * RW);
    constexpr int LPV = 32 / NV;
    __shared__ __align__(16) float4 lo4[TT][2][LR / 8];
    __shared__ float g[TT][HC][UPM_COLS];
    __shared__ float gs[TT][HC][UPM_COLS];
    __shared__ float ge[TT][HC][UPM_COLS];
    const bool est = m.a[0].est_norm != nullptr;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < TT * LR / 4; i += THREADS) {
        const int k = i / (LR / 4), f = i - k * (LR / 4);
        lo4[k][f & 1][f >> 1] = reinterpret_cast<const float4*>(m.a[k].lo)[f];
    }
    __syncthreads();
    const int vi = xor_scatter_index<NV>(lane);
    const int vq = vi / TT, vk = vi - vq * TT;
    const bool epi = (lane & (LPV - 1)) == 0 && vi < TT * RW;
    for (int r0 = warp * UPM_ROWS; r0 < (warp + 1) * UPM_ROWS; r0 += RW) {
        uint2 wa[RW], wb[RW];
        float sa[RW], sb[RW];
#pragma unroll
        for (int q = 0; q < RW; ++q) {
            const int r = r0 + q, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint2* w2 = reinterpret_cast<const uint2*>(m.a[0].q_up + (size_t) i * LR);
            const uint16_t* srow = m.a[0].s_up + (size_t) i * (LR / 32);
            wa[q] = __ldg(w2 + lane);
            sa[q] = f16f(__ldg(srow + lane / 4));
            const bool two = lane < LR / 8 - 32;
            wb[q] = two ? __ldg(w2 + 32 + lane) : make_uint2(0, 0);
            sb[q] = two ? f16f(__ldg(srow + (32 + lane) / 4)) : 0.0f;
        }
        const int er = r0 + vq, ec = er / UPM_COLS, edd = er - ec * UPM_COLS, ei = ec * N + d0 + edd;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f, en = 0.0f, eg = 0.0f;
        bool apply = false;
        if (epi) {
            const FusedGrArgs& a = m.a[vk];
            rv = a.R[ei];
            wn = a.w_norm[ei];
            rsc = a.rs[ec];
            apply = a.apply;
            if (apply) {
                bo = a.bo_prev[d0 + edd];
                ip = a.inj_prev[ec];
            }
            if (est) {
                en = a.est_norm[ei];
                eg = a.est_gates[ei];
            }
        }
        float v[NV];
#pragma unroll
        for (int q = 0; q < RW; ++q)
#pragma unroll
            for (int k = 0; k < TT; ++k) {
                float acc = sa[q] * dot8q(wa[q], lo4[k][0][lane], lo4[k][1][lane]);
                if (lane < LR / 8 - 32)
                    acc = fmaf(sb[q], dot8q(wb[q], lo4[k][0][32 + lane], lo4[k][1][32 + lane]), acc);
                v[q * TT + k] = acc;
            }
#pragma unroll
        for (int e = TT * RW; e < NV; ++e) v[e] = 0.0f;
        xor_scatter<NV>(v, lane);
        if (epi) {
            float x = rv;
            if (apply) {
                x = fmaf(bo, 2.0f * sigmoid_rn(ip / (float) HC), x);
                m.a[vk].R_out[ei] = x;
            }
            const float y = x * wn * rsc;
            const float gate = sigmoid_rn(v[0]);
            g[vk][ec][edd] = y * gate;
            gs[vk][ec][edd] = gate;
            ge[vk][ec][edd] = x * rsc * en * eg;
        }
    }
    __syncthreads();
    for (int i = t; i < TT * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (est)
        for (int i = t; i < TT * UPM_COLS; i += THREADS) {
            const int k = i / UPM_COLS, col = i - k * UPM_COLS;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) s += ge[k][c][col];
            m.a[k].est[d0 + col] = s / (float) HC;
        }
    if (m.a[0].gate_ema != nullptr && t < HC * UPM_COLS) {
        const int c = t / UPM_COLS, col = t - c * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < TT; ++k) s += gs[k][c][col];
        float* e = m.a[0].gate_ema + (size_t) c * N + d0 + col;
        *e += kGateEmaRate * (s / (float) TT - *e);
    }
}

// the largest scratch of the compiled shapes: one size whichever shape a read takes
template <int... SH> constexpr int most_scratch(std::integer_sequence<int, SH...>) {
    return std::max({Gr<SH>::SC_FLOATS...});
}

// the reads of shape SH: the down launch, then the up launch, each of all n_tok tokens (each token's arithmetic the
// same whatever the launch)
template <int SH> void read_multi(int n_tok, const GrMulti& m, float* scratch, cudaStream_t st) {
    using G = Gr<SH>;
    const dim3 down_grid(G::DS, G::DG);
    if (m.a[0].q_down != nullptr) switch (n_tok) {
        // clang-format off
#define LAMINA_DOWN(T) case T: gr_down_q8_split_kernel<SH, T><<<down_grid, G::DTH, 0, st>>>(m, scratch); break;
            LAMINA_DOWN(1) LAMINA_DOWN(2) LAMINA_DOWN(3) LAMINA_DOWN(4)
            LAMINA_DOWN(5) LAMINA_DOWN(6) LAMINA_DOWN(7) LAMINA_DOWN(8)
#undef LAMINA_DOWN
        }
    // clang-format on
    else switch (n_tok) {
        // clang-format off
#define LAMINA_DOWN(T) case T: gr_down_split_kernel<SH, T><<<down_grid, G::DTH, 0, st>>>(m, scratch); break;
        LAMINA_DOWN(1) LAMINA_DOWN(2) LAMINA_DOWN(3) LAMINA_DOWN(4)
        LAMINA_DOWN(5) LAMINA_DOWN(6) LAMINA_DOWN(7) LAMINA_DOWN(8)
#undef LAMINA_DOWN
    }
    // clang-format on
    if (m.a[0].q_up != nullptr) switch (n_tok) {
        // clang-format off
#define LAMINA_UP(T) case T: gr_up_q8_multi_kernel<SH, T><<<G::UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            LAMINA_UP(1) LAMINA_UP(2) LAMINA_UP(3) LAMINA_UP(4) LAMINA_UP(5) LAMINA_UP(6) LAMINA_UP(7) LAMINA_UP(8)
#undef LAMINA_UP
        }
    // clang-format on
    else switch (n_tok) {
        // clang-format off
#define LAMINA_UP(T) case T: gr_up_multi_kernel<SH, T><<<G::UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        LAMINA_UP(1) LAMINA_UP(2) LAMINA_UP(3) LAMINA_UP(4) LAMINA_UP(5) LAMINA_UP(6) LAMINA_UP(7) LAMINA_UP(8)
#undef LAMINA_UP
    }
    // clang-format on
}

}   // namespace

size_t fused_gr_scratch_bytes() {
    return (size_t) most_scratch(std::make_integer_sequence<int, lamina::core::kShapeCount>{}) * sizeof(float);
}

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, int shape) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || scratch == nullptr || shape < 0 || shape >= lamina::core::kShapeCount) {
        refuse("fused_gr_read_multi: invalid arguments");
    }
    // zeroed first: the slots past n_tok reach the kernels too, and no argument byte of a captured graph is left
    // indeterminate (a graph's arguments are then the same run to run)
    GrMulti m;
    std::memset(&m, 0, sizeof m);
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || (!x.w_down && !x.q_down) || (!x.w_up && !x.q_up) || !x.lo || !x.rs || !x.mixed ||
            (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out || x.inj_prev == x.inject_out)) ||
            x.w_down != a[0].w_down || x.w_up != a[0].w_up || x.w_inject != a[0].w_inject || x.q_down != a[0].q_down ||
            x.s_down != a[0].s_down || x.q_up != a[0].q_up || x.s_up != a[0].s_up || (x.q_down && !x.s_down) ||
            (x.q_up && !x.s_up) || x.w_norm != a[0].w_norm || x.gate_ema != a[0].gate_ema || x.eps != a[0].eps ||
            x.est_norm != a[0].est_norm || x.est_gates != a[0].est_gates || (x.est_norm && (!x.est_gates || !x.est))) {
            refuse("fused_gr_read_multi: invalid arguments for token %d", t);
        }
    }
    lamina::core::with_shape(shape, [&](auto sh) { read_multi<sh>(n_tok, m, scratch, (cudaStream_t) stream); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("fused_gr_read_multi: %s", cudaGetErrorString(e));
    }
}

void fused_gr_read_tokens(const FusedGrArgs& first, int n_tok, float* scratch, void* stream, int shape) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || shape < 0 || shape >= lamina::core::kShapeCount) {
        refuse("fused_gr_read_tokens: invalid arguments");
    }
    const lamina::core::ModelGeometry& g = lamina::core::kCompiledShapes[shape];
    const int64_t N = g.n_embd, HC = g.hc;
    FusedGrArgs a[kFusedGrMaxT];
    for (int t = 0; t < n_tok; ++t) {
        const auto at = [t](auto* p, int64_t per) { return p != nullptr ? p + (size_t) t * per : p; };
        a[t] = first;
        a[t].R = at(first.R, HC * N);
        a[t].R_out = at(first.R_out, HC * N);
        a[t].bo_prev = at(first.bo_prev, N);
        a[t].inj_prev = at(first.inj_prev, HC);
        a[t].lo = at(first.lo, g.hc_lr);
        a[t].rs = at(first.rs, HC);
        a[t].inject_out = at(first.inject_out, HC);
        a[t].mixed = at(first.mixed, N);
        a[t].est = at(first.est, N);
    }
    fused_gr_read_multi(a, n_tok, scratch, stream, shape);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    const int sh = lamina::core::shape_of_width(n_embd);
    return sh >= 0 && hc == lamina::core::kCompiledShapes[sh].hc && hc_lr == lamina::core::kCompiledShapes[sh].hc_lr;
}

}   // namespace lamina::kernels
