// src/kernels/cuda/iq_kernels.cu - see include/lamina/kernels/iq_kernels.hpp.
//
// The dequantizers and the q8_1 quantizer are transcribed from llama.cpp (ggml/src/ggml-cuda/dequantize.cuh,
// quantize.cu at the commit in third_party/ggml/VERSION.txt; MIT license, third_party/ggml/LICENSE), the dot products
// in iq_dot.cuh.
#include "dequant8.cuh"
#include "fwht.cuh"
#include "iq_dot.cuh"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/expf_contract.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/per_device.cuh"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/q8_1_il16.hpp"
#include "q8_1_il.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

// The q8 blocks' sizes (ggml_type.hpp) are ggml-common.h's
static_assert(sizeof(block_q8_0) == lamina::kQ8_0Bytes && sizeof(block_q8_1) == lamina::kQ8_1Bytes &&
              sizeof(block_q8_K) == lamina::kQ8KBytes && QK8_0 == lamina::kQ8Values && QK8_1 == lamina::kQ8Values &&
              QK_K == lamina::kQ8KValues);

namespace lamina::kernels {
namespace {

/// A layout's activation of a gate and an up value (ExpertAct): SwiGLU, Inkling 2's (the gate capped at beta and up
/// at lbeta), ggml's tanh GELU of the gate times up, or NemoChonk's clamped relu^2 of the up value alone
__device__ __forceinline__ float expert_act(float g, float u, const NativeExpertLayout& L) {
    if (L.act == ExpertAct::relu2) return relu2_soft(u, L.act_beta);
    if (L.act == ExpertAct::inkling)
        return L.act_beta * tanhf(g / L.act_beta) / (1.0f + __expf(-g)) * (L.act_lbeta * tanhf(u / L.act_lbeta));
    if (L.act == ExpertAct::gelu) return gelu_tanh(g) * u;
    return swiglu_clamped(g, u, L.swiglu_limit);
}
/// A blob's two scales (its gate/up rows' products, its down rows'), or 1: `which` 0 or 1
__device__ __forceinline__ float blob_scale(unsigned long long blob, const NativeExpertLayout& L, int which) {
    return L.scale_off ? ((const float*) ((const uint8_t*) blob + L.scale_off))[which] : 1.0f;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("%s: %s", what, cudaGetErrorString(e));
    }
}

template <int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// mmvq_kernel for NC columns from their interleaved (position-major) copy, or one from its q8_1 blocks: a warp takes R
// rows, decodes each call's weights once and keeps row_dot's lane-strided sum per (row, column), so every value is
// bitwise mmvq_kernel's.
template <int NC, int R>
__global__ void __launch_bounds__(128) mmvq_il_iq3_s_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                            const void* __restrict__ xq, const float* __restrict__ xd,
                                                            float* __restrict__ y, int n_in, int n_out) {
    using F = Fmt<GgmlType::IQ3_S>;
    const int lane = threadIdx.x & 31;
    const auto x = q8_1_cols<NC, true>(xq, xd, n_in / 32);
    const int nb = n_in / F::qk;
    // a grid-stride loop, though the grid gives each warp one group: native_mmvq_il_kernel's form, which its
    // rows-a-warp table is measured on
    for (int grp = blockIdx.x * 4 + (threadIdx.x >> 5); grp * R < n_out; grp += gridDim.x * 4) {
        const int row0 = grp * R;
        float acc[R][NC];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[i][c] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                IQ3SCols wv;
                wv.load(w + (size_t) row * row_bytes, kbx, iqs);
                float o[NC];
                wv.apply<NC>(x, kbx * (F::qk / 32) + iqs / 2, o);
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[i][c] += o[c];
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = warp_sum(acc[i][c]);
                if (lane == 0 && row0 + i < n_out) y[(size_t) c * n_out + row0 + i] = s;
            }
    }
}

// ---------------------------------------------------------------- grouped native experts
// Two kernels a call.  The first computes a group's gate and up rows for one chunk of 32 rows of n_ff - one q8_1 block
// of h - the activation and that block for each entry; the second the down rows.
constexpr int GUS_BATCH = 8;   // entries whose block of h is staged at once
constexpr int DOWN_WARPS = 8;
constexpr int kDownRows = 64;   // the most down rows a block takes (4 lanes each)

// Rows of `calls` calls, G lanes a row, every value row_dot's to the bit: lane t of a G-lane group stands for the
// warp's lanes t + G j, sums each one's calls t + G j, t + G j + 32, ... in row_dot's order and folds those sums in
// warp_sum's (its xor 16 .. G steps in registers, the rest by shuffles within the group).  A call's weights are decoded
// once (S: Split) for the NE entries x[c], and an entry's activation block is fetched once for the R rows w[r]; `lut`
// is the format's codebook.  NS: the calls where they are compiled in (3-20% faster), or 0; LATE: their loop unrolled
// after the other passes, which leaves another allocation of registers (native_gus_kernel).
template <class S, class F, int G, int NS, bool LATE, int R, int NE>
__device__ __forceinline__ void rows_sub(const uint8_t* const (&w)[R], const block_q8_1* const (&x)[NE], int t,
                                         const void* lut, float (&out)[R][NE], int calls = NS) {
    constexpr int J = 32 / G;
    float acc[J][R][NE];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NE; ++c) acc[j][r][c] = 0.0f;
    const auto call = [&](int j, int k0) {
        const int k = k0 + t;
        if ((NS == 0 || NS % G != 0) && k >= calls) return;
        // k0 a multiple of the block's calls: the thread's lane alone picks the slice, its block a constant away (not
        // for IQ3_S: see native_gus_kernel)
        constexpr bool aligned = G % F::ipb == 0 && 32 % F::ipb == 0 && !std::is_same_v<F, Fmt<GgmlType::IQ3_S>>;
        const int kbx = aligned ? k0 / F::ipb + t / F::ipb : k / F::ipb;
        const int iqs = F::step * ((aligned ? t : k) % F::ipb);
        typename S::W wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = S::load(w[r], kbx, iqs, lut);
#pragma unroll
        for (int c = 0; c < NE; ++c) {
            const typename S::A a = S::fetch(x[c] + kbx * (F::qk / 32), iqs);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[j][r][c] += S::apply(wv[r], a);
        }
    };
#pragma unroll
    for (int j = 0; j < J; ++j)
        if constexpr (LATE) {
#pragma unroll(NS)
            for (int k0 = G * j; k0 < calls; k0 += 32) call(j, k0);
        } else {
#pragma unroll
            for (int k0 = G * j; k0 < calls; k0 += 32) call(j, k0);
        }
#pragma unroll
    for (int h = J / 2; h >= 1; h /= 2)
#pragma unroll
        for (int j = 0; j < h; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NE; ++c) acc[j][r][c] = __fadd_rn(acc[j][r][c], acc[j + h][r][c]);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NE; ++c) {
            float v = acc[0][r][c];
#pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            out[r][c] = v;
        }
}

/// The grouped kernels' decode of a format; IL: against interleaved activations (NativeExpertLayout::x_il)
template <int TY, bool IL> struct GroupedSplit : Split<TY> {};
template <> struct GroupedSplit<GgmlType::NVFP4, true> : SplitNvfp4Il {};

/// A row's calls over 256 values: 8, 16 or 32
template <int TY> constexpr int kCalls256 = Fmt<TY>::ipb * 256 / Fmt<TY>::qk;
/// The formats whose rows take fewer lanes than a warp: a call's decode, table lookups, costs more than its loads
template <int TY> constexpr bool kNarrowRows = kCalls256<TY> == 8 || TY == GgmlType::IQ4_NL;

/// A row's calls: NS, or the layout's
template <int TY, int NS> __device__ __forceinline__ int row_calls(int64_t width) {
    return NS > 0 ? NS : (int) (width / Fmt<TY>::qk) * Fmt<TY>::ipb;
}

/// Whether a compiled width is Flash-Next's or Qwen4's (a gate/up row's 2560 or 2048 values, a down row's 640 or 512),
/// whose instances take SwiGLU without per-expert scales alone (Grouped::plain)
template <int TY, int NS, int W = NS * Fmt<TY>::qk / Fmt<TY>::ipb>
constexpr bool kPlainWidth = W == 2560 || W == 2048 || W == 640 || W == 512;

/// f(std::integral_constant<int, n>) for the n entries of a pass, 1 to P
template <int P, class Fn> __device__ __forceinline__ void for_entries(int n, Fn f) {
    if constexpr (P > 1)
        if (n < P) return for_entries<P - 1>(n, f);
    f(std::integral_constant<int, P>{});
}

/// The codebook in shared memory (its scattered lookups 5-15% faster there), or null for a format without one
template <class S, int BYTES> __device__ __forceinline__ const void* stage_grid(uint32_t (&s_grid)[BYTES]) {
    if constexpr (S::grid_bytes > 0) {
        for (int i = threadIdx.x; i < S::grid_bytes / 4; i += blockDim.x) s_grid[i] = ((const uint32_t*) S::grid())[i];
        __syncthreads();
        return s_grid;
    }
    return nullptr;
}
template <class S> constexpr int kGridWords = S::grid_bytes > 0 ? S::grid_bytes / 4 : 1;

// The gate and up rows (ungated: the up rows alone) of h's columns `col` .. col + C - 1 for the NE entries from `tok`
// on, their activation into sh[c]
template <class S, int TG, int G, int NS, int C, bool LATE, bool GATE, int NE>
__device__ __forceinline__ void gus_pass(const uint8_t* wg, const NativeExpertLayout& L,
                                         const block_q8_1* __restrict__ xq, const int32_t* __restrict__ tok, int t,
                                         const void* lut, float (*sh)[32], int col, float sc) {
    constexpr int R = GATE ? 2 * C : C;
    const uint8_t* w[R];
#pragma unroll
    for (int i = 0; i < C; ++i) {
        w[i] = wg + (size_t) i * L.gu_row;
        if constexpr (GATE) w[C + i] = w[i] + L.up_off;
    }
    const block_q8_1* x[NE];
    const int xb = NS > 0 ? NS / Fmt<TG>::ipb * (Fmt<TG>::qk / 32) : (int) (L.n_embd / 32);
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = xq + (size_t) tok[c] * xb;
    float v[R][NE];
    rows_sub<S, Fmt<TG>, G, NS, LATE>(w, x, t, lut, v, row_calls<TG, NS>(L.n_embd));
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c)
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const float up = v[R - C + i][c];
                if constexpr (kPlainWidth<TG, NS>) sh[c][col + i] = swiglu_clamped(v[i][c], up, L.swiglu_limit);
                else sh[c][col + i] = expert_act(GATE ? v[i][c] * sc : 0.0f, up * sc, L);
            }
}

// G lanes take C columns of h, a block of 32 G / C threads one q8_1 block of it, up to P entries a pass, at MINB blocks
// an SM (0: no bound).  A compiled width (NS) is a gated expert's.
template <int TG, int G, int NS, int C, int P, int MINB, bool LATE, bool IL>
__global__ void __launch_bounds__(32 * G / C, MINB)
native_gus_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                  const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
    using S = GroupedSplit<TG, IL>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float sh[GUS_BATCH][32];
    __shared__ __align__(16) uint32_t s_grid[kGridWords<S>];
    const void* lut = stage_grid<S>(s_grid);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const int col = C * ((32 / G) * warp + lane / G), t = lane & (G - 1);
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) (32 * c + col) * L.gu_row;
    // global loads save registers and 2-9% on the tiers' GPUs, but IQ3_S's two-block kernel then spills 368 bytes on
    // sm_120 and runs 4-19% slower, and its one-block kernel, with no spill, 3% (an RTX 5070 Ti's launch 13.5 us
    // against 13.1)
    if constexpr (TG != GgmlType::IQ3_S) __builtin_assume(__isGlobal(wg));
    const int hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const float sc = kPlainWidth<TG, NS> ? 1.0f : blob_scale(grp_ptr[g], L, 0);
    const bool gate = NS > 0 || L.act != ExpertAct::relu2;   // (an ungated blob: its up rows alone, up_off 0)
    for (int b0 = e0; b0 < e1; b0 += GUS_BATCH) {
        const int b1 = min(e1, b0 + GUS_BATCH);
        for (int e = b0; e < b1; e += P)
            for_entries<P>(b1 - e, [&](auto n) {
                constexpr int NE = decltype(n)::value;
                if (gate)
                    gus_pass<S, TG, G, NS, C, LATE, true, NE>(wg, L, xq, ent_tok + e, t, lut, sh + (e - b0), col, sc);
                else if constexpr (NS == 0)
                    gus_pass<S, TG, G, NS, C, LATE, false, NE>(wg, L, xq, ent_tok + e, t, lut, sh + (e - b0), col, sc);
            });
        __syncthreads();
        for (int e = b0 + warp; e < b1; e += G / C)   // an entry's block of h, a warp each
            q8_1_warp_block(
                sh[e - b0][lane], [&] { return hq + (size_t) e * hb + c; }, IL ? q8_1_il16(lane) : lane, lane == 0);
        __syncthreads();
    }
}

// The down rows, G lanes for R of them, DOWN_WARPS * 32 / G * R a block, up to P entries a pass
template <int TD, int G, int NS, int R, int P, bool IL>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
native_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                   const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    using S = GroupedSplit<TD, IL>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ __align__(16) uint32_t s_grid[kGridWords<S>];
    const void* lut = stage_grid<S>(s_grid);
    const int lane = threadIdx.x & 31, t = lane & (G - 1);
    const int row = R * ((blockIdx.x * DOWN_WARPS + (threadIdx.x >> 5)) * (32 / G) + lane / G);
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) row * L.d_row;
    __builtin_assume(__isGlobal(wr));
    const int hb = (int) (L.n_ff / 32), e0 = grp_start[g], e1 = grp_start[g + 1];
    const float sc = kPlainWidth<TD, NS> ? 1.0f : blob_scale(grp_ptr[g], L, 1);
    for (int e = e0; e < e1; e += P)
        for_entries<P>(e1 - e, [&](auto n) {
            constexpr int NE = decltype(n)::value;
            const uint8_t* w[R];
#pragma unroll
            for (int i = 0; i < R; ++i) w[i] = wr + (size_t) i * L.d_row;
            const block_q8_1* x[NE];
#pragma unroll
            for (int c = 0; c < NE; ++c) x[c] = hq + (size_t) (e + c) * hb;
            float v[R][NE];
            rows_sub<S, Fmt<TD>, G, NS, false>(w, x, t, lut, v, row_calls<TD, NS>(L.n_ff));
            if (t == 0)
#pragma unroll
                for (int c = 0; c < NE; ++c) {
                    float* o = out + (size_t) ent_dst[e + c] * L.n_embd + row;
#pragma unroll
                    for (int i = 0; i < R; ++i) o[i] = kPlainWidth<TD, NS> ? v[i][c] : v[i][c] * sc;
                }
        });
}

/// an RTX 50 or later
bool rtx50() { return device_cc("native_expert_grouped") >= kCcRtx50; }

// The widths with instances of their own: Flash-Next's (n_embd 2560, n_ff 640), Qwen4-35B-A3B's (2048, 512), which the
// qwen35moe models share, and Inkling 2 Mini's (2304, 1152)
constexpr lamina::core::ModelGeometry kWide = lamina::core::kCompiledShapes[lamina::core::kShapeFlashNext];
constexpr lamina::core::ModelGeometry kNarrow = lamina::core::kCompiledShapes[lamina::core::kShapeQwen4A3B];
constexpr int kInkEmbd = 2304, kInkFf = 1152;

// ---------------------------------------------------------------- Hadamard-folded experts (hadamard.hpp)
// h is rotated over 128 of its n_ff values at a time, more than a block of the kernels above holds, so a layer takes
// three kernels: the gate and up rows of 160 calls (n_embd 2560), h's floats by column; h rotated and quantized, an
// entry's 128 values a warp; the down rows (native_down_kernel).  At Flash-Next's widths alone, in its trellis
// formats' calls of 16 weights; a token's q8_1 row is n_embd / 32 blocks, a down row G lanes.
constexpr int kHadCallValues = Fmt<GgmlType::TQP5>::qk / Fmt<GgmlType::TQP5>::ipb;
constexpr int kHadXBlocks = (int) kWide.n_embd / 32, kHadGuCalls = (int) kWide.n_embd / kHadCallValues,
              kHadDownCalls = (int) kWide.n_ff / kHadCallValues, kHadDownG = 8,
              kHadGuThreads = 32 * 16;   // half a warp a column of h

// The gate and up rows of h's column `col` for the NE entries from `e` on, SwiGLU into their rows of h
template <int TG, int NE>
__device__ __forceinline__ void gu_h_pass(const uint8_t* wg, const uint8_t* wu, const block_q8_1* __restrict__ xq,
                                          const int32_t* __restrict__ tok, int t, const void* lut, float* h, int n_ff,
                                          float lim) {
    const uint8_t* const w[2] = {wg, wu};
    const block_q8_1* x[NE];
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = xq + (size_t) tok[c] * kHadXBlocks;
    float v[2][NE];
    rows_sub<Split<TG>, Fmt<TG>, 16, kHadGuCalls, false>(w, x, t, lut, v);
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c) h[(size_t) c * n_ff] = swiglu_clamped(v[0][c], v[1][c], lim);
}

template <int TG>
__global__ void __launch_bounds__(kHadGuThreads, 2)
native_gu_h_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                   const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ hf) {
    using S = Split<TG>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ __align__(16) uint32_t s_grid[kGridWords<S>];
    stage_grid<S>(s_grid);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const int col = 32 * c + 2 * warp + (lane >> 4), t = lane & 15;
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) col * L.gu_row;
    __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    constexpr int n_ff = (int) kWide.n_ff;   // native_expert_grouped takes no other
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += 2) {
        float* h = hf + (size_t) e * n_ff + col;
        if (e1 - e == 1) gu_h_pass<TG, 1>(wg, wu, xq, ent_tok + e, t, s_grid, h, n_ff, L.swiglu_limit);
        else gu_h_pass<TG, 2>(wg, wu, xq, ent_tok + e, t, s_grid, h, n_ff, L.swiglu_limit);
    }
}

// The plan's entries' h: 128 values a warp, signs and rotation in registers, each register a q8_1 block
constexpr int kHadRows = 8;   // the Hadamard rotations' blocks of 128 a block, a warp each
__global__ void __launch_bounds__(kHadRows * 32) h_rotate_q8_1_kernel(const float* __restrict__ hf,
                                                                      block_q8_1* __restrict__ hq,
                                                                      const float* __restrict__ signs, float scale,
                                                                      const int32_t* __restrict__ grp_start,
                                                                      const int32_t* __restrict__ n_groups, int n_ff) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, parts = n_ff / cpu::kHadamardBlock;
    const int i = blockIdx.x * kHadRows + warp, e = grp_start[0] + i / parts, b = i % parts;
    if (e >= grp_start[*n_groups]) return;
    const float* h = hf + (size_t) e * n_ff + b * cpu::kHadamardBlock;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = j * 32 + lane;
        v[j] = signs != nullptr ? h[at] * signs[b * cpu::kHadamardBlock + at] : h[at];
    }
    fwht128_warp(v, lane, scale);
    block_q8_1* y = hq + (size_t) e * (n_ff / 32) + b * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) q8_1_warp_block(v[j], [&] { return &y[j]; }, lane, lane == 0);
}

// hadamard_rows: a warp a row's 128 values
template <typename T> __device__ __forceinline__ float had_ld(const T* p) { return *p; }
template <> __device__ __forceinline__ float had_ld<__half>(const __half* p) { return __half2float(*p); }
template <typename T> __device__ __forceinline__ void had_st(T* p, float v) { *p = v; }
template <> __device__ __forceinline__ void had_st<__half>(__half* p, float v) { *p = __float2half(v); }
template <typename T>
__global__ void __launch_bounds__(kHadRows * 32) hadamard_rows_kernel(const T* x, T* y, const float* __restrict__ signs,
                                                                      float scale, int64_t rows, int64_t width) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * kHadRows + warp, parts = width / cpu::kHadamardBlock, row = i / parts;
    if (row >= rows) return;
    const int b = (int) (i % parts);
    const int64_t r0 = row * width + b * cpu::kHadamardBlock;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = j * 32 + lane;
        v[j] = signs != nullptr ? had_ld<T>(x + r0 + at) * signs[b * cpu::kHadamardBlock + at] : had_ld<T>(x + r0 + at);
    }
    fwht128_warp(v, lane, scale);
#pragma unroll
    for (int j = 0; j < 4; ++j) had_st<T>(y + r0 + j * 32 + lane, v[j]);
}

bool il_fits(const NativeExpertLayout& L) {
    return L.gu_type == GgmlType::NVFP4 && L.d_type == GgmlType::NVFP4 && L.gu_act == GgmlType::Q8_1 &&
           L.d_act == GgmlType::Q8_1 && L.had_block == 0 && L.n_embd == kInkEmbd && L.n_ff == kInkFf;
}

__global__ void rows_out_kernel(const float4* __restrict__ src, const int32_t* __restrict__ n_groups,
                                const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                long long n4, float4* const* out, uint32_t* const* flag, const int32_t* ring,
                                unsigned* counter) {
    const int e0 = grp_start[0];
    const long long total = (long long) (grp_start[*n_groups] - e0) * n4, step = (long long) gridDim.x * blockDim.x;
    float4* o = *out;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        const long long at = (long long) ent_dst[e0 + i / n4] * n4 + i % n4;
        o[at] = src[at];
    }
    uint32_t* f = *flag;
    if (f == nullptr) return;
    __shared__ bool last;
    __threadfence_system();   // this thread's rows before the block counts as done
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        *counter = 0u;   // for the next launch
        *(volatile uint32_t*) f = (uint32_t) *ring;
    }
}

// Activation-contract-aware native expert kernels: --expert-math exact.  The kernels above are --expert-math fast
// (llama.cpp's q8_1 contract, every format).  NativeFmt's Q4_K/Q5_K gate/up layers use Q8_K rows, while Q8_0 down
// layers use Q8_0 hidden rows; these kernels keep those formats all the way through the grouped hit path.
__device__ __forceinline__ int native_q8_0_contract_code(float xi, float amax) {
    const float inv = amax == 0.0f ? 0.0f : __fdiv_rn(127.0f, amax);
    const float z = amax == 0.0f ? 0.0f : __fmul_rn(xi, inv);
    const int q = amax == 0.0f ? 0 : __float2int_rn(z);
    return max(-127, min(127, q));
}

constexpr int GUS_ROWS = 2, GUS_WARPS = 16;   // gate and up rows a warp: 16 warps x 2 rows = one q8_1 block
constexpr int DOWN_ROWS = 4;
template <int TG>
__global__ void __launch_bounds__(GUS_WARPS * 32)
native_gus_contract_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                           const void* __restrict__ xq, int64_t x_stride, NativeExpertLayout L, void* __restrict__ hq) {
    using F = Fmt<TG>;
    static_assert(TG == GgmlType::Q4_K || TG == GgmlType::Q5_K, "native Q8_K GU is only defined for K-quants");
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float sh[GUS_BATCH][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) (32 * c + GUS_ROWS * warp) * L.gu_row;
    __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    const int nb = (int) (L.n_embd / F::qk), hb = (int) (L.n_ff / 32);
    const size_t block_stride = L.gu_row / (size_t) nb;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int b0 = e0; b0 < e1; b0 += GUS_BATCH) {
        const int b1 = min(e1, b0 + GUS_BATCH);
        for (int e = b0; e < b1; ++e) {
            const block_q8_K* x = (const block_q8_K*) ((const uint8_t*) xq + (size_t) ent_tok[e] * (size_t) x_stride);
            // The warp's four dots at once, one per eight-lane group: group q takes row q >> 1 of the gate (q even)
            // or the up (q odd) matrix, each in the CPU's own order (row_dot_k_q8_k_cpu_avx2), so the values are
            // bitwise those of the four dots in turn.
            static_assert(GUS_ROWS == 2, "four eight-lane groups: the gate and up dots of two rows");
            const int q = lane >> 3;
            const float dv = row_dot_k_q8_k_cpu_avx2<TG == GgmlType::Q5_K>(
                (q & 1 ? wu : wg) + (size_t) (q >> 1) * L.gu_row, block_stride, x, nb, lane, L.q5k_fma);
            float sg[GUS_ROWS], su[GUS_ROWS];
            sg[0] = __shfl_sync(0xffffffffu, dv, 0);
            su[0] = __shfl_sync(0xffffffffu, dv, 8);
            sg[1] = __shfl_sync(0xffffffffu, dv, 16);
            su[1] = __shfl_sync(0xffffffffu, dv, 24);
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < GUS_ROWS; ++i) {
                    const float lim = L.swiglu_limit;
                    const float gd = lim > 0.f ? fminf(sg[i], lim) : sg[i];
                    const float ud = lim > 0.f ? fminf(fmaxf(su[i], -lim), lim) : su[i];
                    const float ee = expf_contract(-gd);
                    const float den = __fadd_rn(1.0f, ee);
                    const float sil = __fdiv_rn(gd, den);
                    sh[e - b0][GUS_ROWS * warp + i] = __fmul_rn(sil, ud);
                }
            }
        }
        __syncthreads();
        for (int e = b0 + warp; e < b1; e += GUS_WARPS) {
            const float xi = sh[e - b0][lane];
            float amax = fabsf(xi);
            amax = warp_max(amax);
            if (L.d_act == GgmlType::Q8_0) {
                uint8_t* y = (uint8_t*) hq + (size_t) e * (size_t) hb * kQ8_0Bytes + (size_t) c * kQ8_0Bytes;
                const float d32 = amax / 127.0f;
                if (lane == 0) {
                    const uint16_t bits = f16_from_f32(d32);
                    y[0] = (uint8_t) bits;
                    y[1] = (uint8_t) (bits >> 8);
                }
                const int q = native_q8_0_contract_code(xi, amax);
                y[2 + lane] = (uint8_t) (int8_t) q;
            } else {
                uint8_t* y = (uint8_t*) hq + (size_t) e * (size_t) hb * kQ8_1Bytes + (size_t) c * kQ8_1Bytes;
                const float d32 = __fdiv_rn(amax, 127.0f);
                // ggml's AVX2 quantize_row_q8_1 computes the reciprocal once,
                // multiplies by 127/max, and converts with _MM_ROUND_NEAREST
                // (ties-to-even).  Division plus roundf is a different contract
                // at half-integer thresholds and changes the hidden bytes.
                const float id = amax == 0.0f ? 0.0f : __fdiv_rn(127.0f, amax);
                const float z = amax == 0.0f ? 0.0f : __fmul_rn(xi, id);
                const int q = amax == 0.0f ? 0 : __float2int_rn(z);
                int sumq = q;
                sumq = warp_sum(sumq);
                if (lane == 0)
                    *reinterpret_cast<half2*>(y) =
                        __halves2half2(__float2half(d32), __float2half(__fmul_rn((float) sumq, d32)));
                y[4 + lane] = (uint8_t) (int8_t) q;
            }
        }
        __syncthreads();
    }
}

// native_exact_dot_rows: one row per eight-lane group, as the exact kernels take them
__global__ void exact_dot_rows_kernel(int type, const uint8_t* __restrict__ rows, size_t row_bytes, int n_rows,
                                      const void* __restrict__ x, int nb, bool fma_mins, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int r = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4 + (lane >> 3);
    const uint8_t* row = rows + (size_t) min(r, n_rows - 1) * row_bytes;   // every lane takes part in the shuffles
    const size_t bs = row_bytes / (size_t) nb;
    float v = 0.0f;
    if (type == GgmlType::Q4_K) v = row_dot_k_q8_k_cpu_avx2<false>(row, bs, (const block_q8_K*) x, nb, lane, fma_mins);
    else if (type == GgmlType::Q5_K)
        v = row_dot_k_q8_k_cpu_avx2<true>(row, bs, (const block_q8_K*) x, nb, lane, fma_mins);
    else if (type == GgmlType::Q8_0) v = row_dot_q8_0_q8_0(row, bs, (const block_q8_0*) x, nb, lane);
    else if (type == GgmlType::Q5_1) v = row_dot_q5_1_q8_1_cpu_avx2(row, (const block_q8_1*) x, nb, lane);
    if ((lane & 7) == 0 && r < n_rows) out[r] = v;
}

__global__ void native_q8_0_contract_probe_kernel(const float* x, uint8_t* y, int nblocks) {
    const int b = blockIdx.x;
    if (b >= nblocks || threadIdx.x != 0) return;
    const float* xb = x + (size_t) b * 32;
    uint8_t* out = y + (size_t) b * kQ8_0Bytes;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
    const float d32 = amax / 127.0f;
    const uint16_t bits = f16_from_f32(d32);
    out[0] = (uint8_t) bits;
    out[1] = (uint8_t) (bits >> 8);
    for (int i = 0; i < 32; ++i) out[2 + i] = (uint8_t) (int8_t) native_q8_0_contract_code(xb[i], amax);
}

template <int TD>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
native_down_contract_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                            const void* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * DOWN_WARPS + warp) * DOWN_ROWS;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nb = (int) (L.n_ff / 32);   // the hidden's blocks of 32: Q8_0 for a Q8_0 down, q8_1 for Q5_1's
    const size_t block_stride = L.d_row / (size_t) nb;
    // The CPU-order dots, the warp's four rows at once: eight-lane group q takes row r0 + q, so each row's value is
    // bitwise the one-row-per-warp result (see row_dot_q5_1_q8_1_cpu_avx2).
    static_assert(DOWN_ROWS == 4, "four eight-lane groups: one row each");
    static_assert(TD == GgmlType::Q8_0 || TD == GgmlType::Q5_1, "the contract downs: Q8_0 and Q5_1");
    for (int e = e0; e < e1; ++e) {
        const uint8_t* wrow = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) (r0 + (lane >> 3)) * L.d_row;
        float vq;
        if constexpr (TD == GgmlType::Q8_0) {
            const block_q8_0* x = (const block_q8_0*) ((const uint8_t*) hq + (size_t) e * nb * kQ8_0Bytes);
            vq = row_dot_q8_0_q8_0(wrow, block_stride, x, nb, lane);
        } else {
            const block_q8_1* x = (const block_q8_1*) ((const uint8_t*) hq + (size_t) e * nb * kQ8_1Bytes);
            vq = row_dot_q5_1_q8_1_cpu_avx2(wrow, x, nb, lane);
        }
        float v[DOWN_ROWS];
#pragma unroll
        for (int i = 0; i < DOWN_ROWS; ++i) v[i] = __shfl_sync(0xffffffffu, vq, 8 * i);
        if (lane == 0) *(float4*) (out + (size_t) ent_dst[e] * L.n_embd + r0) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long ib = i / 32, iqs = i % 32;
    q8_1_warp_block(x[i], [&] { return &y[ib]; }, (int) iqs, iqs == 0);   // #606: q8_1_finite.hpp
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template <typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template <> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template <> __device__ __forceinline__ __half cvt<__half>(float v) { return __float2half(v); }

template <typename dst_t> __device__ void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t> __device__ void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t> __device__ void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* grid =
        (const uint8_t*) (iq2s_grid + (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t> __device__ void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint8_t* grid1 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template <typename dst_t> __device__ void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template <typename dst_t> __device__ void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
// 32-value blocks: a "superblock" is 8 of them; thread tid writes 8 values of block tid % 8
template <typename dst_t> __device__ void dq_q5_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_1* x = (const block_q5_1*) vx + ibs * (QK_K / QK5_1);
    const int ib = tid % 8, il = tid / 8;
    const float2 dm = __half22float2(x[ib].dm);
    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));
    dst_t* y = yy + 32 * ib;
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        y[iqs] = cvt<dst_t>((float) ((x[ib].qs[iqs] & 0xf) | xh_0) * dm.x + dm.y);
        y[iqs + 16] = cvt<dst_t>((float) ((x[ib].qs[iqs] >> 4) | xh_1) * dm.x + dm.y);
    }
}
template <typename dst_t> __device__ void dq_iq1_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float) x[ibs].d * (2 * ((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib] >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}

// TQP: one 256-value call = two 128-blocks; thread tid decodes block tid / 16, lane (tid >> 1) & 7, its steps 4 * half
// .. + 3 (8 values, 2 a step), through the fp16 codebook, what the fork's ggml reads the type as
template <int K, typename dst_t> __device__ void dq_tqp(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const int blk = tid >> 4, l = (tid >> 1) & 7, half = tid & 1;
    const uint8_t* b = (const uint8_t*) vx + (size_t) (2 * ibs + blk) * (2 + 8 * K);
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) b));
    uint32_t s[8];
    tqp_states8<K>(b + 2, l, s);
    dst_t* y = yy + blk * 128 + 16 * l + 8 * half;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pa = ((const uint32_t*) tq_lut_f16)[(s[4 * half + i] * 0x9e3779b1u) >> 21];
        y[2 * i + 0] = cvt<dst_t>(d * __half2float(__ushort_as_half((unsigned short) (pa & 0xFFFFu))));
        y[2 * i + 1] = cvt<dst_t>(d * __half2float(__ushort_as_half((unsigned short) (pa >> 16))));
    }
}

// BF16: thread tid 8 of the superblock's 256 values
template <typename dst_t> __device__ void dq_bf16(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const uint16_t* x = (const uint16_t*) vx + ibs * QK_K + 8 * tid;
    dst_t* y = yy + 8 * tid;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(bf16_float(x[j]));
}
// MXFP4: 8 blocks of 32 a superblock; thread tid 4 bytes of block tid % 8 (their low nibbles the block's first 16
// values, the high ones its last 16)
template <typename dst_t> __device__ void dq_mxfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_mxfp4* x = (const block_mxfp4*) vx + ibs * (QK_K / QK_MXFP4);
    const int ib = tid % 8, il = tid / 8;
    const float d = e8m0_half(x[ib].e);
    dst_t* y = yy + 32 * ib;
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        y[iqs] = cvt<dst_t>(d * (float) kvalues_mxfp4[x[ib].qs[iqs] & 0xf]);
        y[iqs + 16] = cvt<dst_t>(d * (float) kvalues_mxfp4[x[ib].qs[iqs] >> 4]);
    }
}
// NVFP4: 4 blocks of 64 a superblock, each four sub-blocks of 16 with a scale; thread tid 4 bytes of a sub-block (their
// low nibbles among its first 8 values, the high ones among its last 8)
template <typename dst_t> __device__ void dq_nvfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_nvfp4* x = (const block_nvfp4*) vx + ibs * (QK_K / QK_NVFP4) + tid / 8;
    const int s = (tid % 8) / 2, half = tid % 2;
    const float d = ue4m3_half(x->d[s]);
    dst_t* y = yy + 64 * (tid / 8) + 16 * s + 4 * half;
    for (int j = 0; j < 4; ++j) {
        const uint8_t b = x->qs[8 * s + 4 * half + j];
        y[j] = cvt<dst_t>(d * (float) kvalues_mxfp4[b & 0xf]);
        y[j + 8] = cvt<dst_t>(d * (float) kvalues_mxfp4[b >> 4]);
    }
}

// The formats the dense path widens too (dequant8.cuh): thread tid the 8 values tid % 4 of the superblock's 32-value
// group tid / 4
template <int TY, typename dst_t> __device__ void dq_shared(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    constexpr int bytes256 = Dq8Block<TY>::bytes * (QK_K / Dq8Block<TY>::values);   // a superblock's
    float v[8];
    dequant8<TY>((const uint8_t*) vx + ibs * bytes256, tid / 4, tid % 4, v);
    dst_t* y = yy + 8 * tid;
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = cvt<dst_t>(v[k]);
}

template <typename dst_t>
__device__ __forceinline__ void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid) {
    switch (ty) {
        case GgmlType::BF16: dq_bf16(vx, ibs, y, tid); break;
        case GgmlType::MXFP4: dq_mxfp4(vx, ibs, y, tid); break;
        case GgmlType::NVFP4: dq_nvfp4(vx, ibs, y, tid); break;
        case GgmlType::TQP5: dq_tqp<5>(vx, ibs, y, tid); break;
        case GgmlType::TQP6: dq_tqp<6>(vx, ibs, y, tid); break;
        case GgmlType::TQP7: dq_tqp<7>(vx, ibs, y, tid); break;
        case GgmlType::IQ2_XXS: dq_iq2_xxs(vx, ibs, y, tid); break;
        case GgmlType::IQ2_XS: dq_iq2_xs(vx, ibs, y, tid); break;
        case GgmlType::IQ3_XXS: dq_iq3_xxs(vx, ibs, y, tid); break;
        case GgmlType::IQ4_NL: dq_shared<GgmlType::IQ4_NL>(vx, ibs, y, tid); break;
        case GgmlType::IQ3_S: dq_iq3_s(vx, ibs, y, tid); break;
        case GgmlType::IQ2_S: dq_iq2_s(vx, ibs, y, tid); break;
        case GgmlType::IQ1_M: dq_iq1_m(vx, ibs, y, tid); break;
        case GgmlType::IQ4_XS: dq_shared<GgmlType::IQ4_XS>(vx, ibs, y, tid); break;
        case GgmlType::Q3_K: dq_shared<GgmlType::Q3_K>(vx, ibs, y, tid); break;
        case GgmlType::Q2_0: dq_shared<GgmlType::Q2_0>(vx, ibs, y, tid); break;
        case GgmlType::Q4_K: dq_shared<GgmlType::Q4_K>(vx, ibs, y, tid); break;
        case GgmlType::Q5_K: dq_shared<GgmlType::Q5_K>(vx, ibs, y, tid); break;
        case GgmlType::Q4_0: dq_shared<GgmlType::Q4_0>(vx, ibs, y, tid); break;
        case GgmlType::Q4_1: dq_shared<GgmlType::Q4_1>(vx, ibs, y, tid); break;
        case GgmlType::Q2_K: dq_shared<GgmlType::Q2_K>(vx, ibs, y, tid); break;
        case GgmlType::Q5_0: dq_shared<GgmlType::Q5_0>(vx, ibs, y, tid); break;
        case GgmlType::Q5_1: dq_q5_1(vx, ibs, y, tid); break;
        case GgmlType::Q8_0: dq_shared<GgmlType::Q8_0>(vx, ibs, y, tid); break;
        case GgmlType::Q6_K: dq_shared<GgmlType::Q6_K>(vx, ibs, y, tid); break;
        case GgmlType::IQ1_S: dq_iq1_s(vx, ibs, y, tid); break;
        default: break;
    }
}

// flat: superblock i -> y + 256 i
template <typename dst_t>
__global__ void dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y) {
    const int64_t i = blockIdx.x;
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, threadIdx.x);
}

// several experts at once, expert z's blob at blobs[z]: first its gate and up superblocks, a gate row and its up row
// interleaved (rows 2r and 2r + 1), then its down superblocks (as dequant_flat_kernel)
__global__ void dequant_experts_kernel(int gu_ty, int d_ty, const uint8_t* const* __restrict__ blobs, size_t up_off,
                                       size_t down_off, int64_t per_row, int64_t gu_blocks, __half* __restrict__ gu,
                                       __half* __restrict__ dn, int64_t gu_elems, int64_t dn_elems) {
    const uint8_t* b = blobs[blockIdx.z];
    const int64_t i = blockIdx.x;
    if (i < 2 * gu_blocks) {
        const int parity = (int) (i / gu_blocks);
        const int64_t j = i % gu_blocks, r = j / per_row, c = j % per_row;
        dq_dispatch<__half>(gu_ty, parity ? b + up_off : b, j,
                            gu + blockIdx.z * gu_elems + ((2 * r + parity) * per_row + c) * QK_K, threadIdx.x);
    } else {
        const int64_t j = i - 2 * gu_blocks;
        dq_dispatch<__half>(d_ty, b + down_off, j, dn + blockIdx.z * dn_elems + j * QK_K, threadIdx.x);
    }
}

// the formats dq_dispatch dequantizes
bool is_iq(int t) {
    return t == GgmlType::IQ2_XXS || t == GgmlType::IQ2_XS || t == GgmlType::IQ3_XXS || t == GgmlType::IQ4_NL ||
           t == GgmlType::IQ3_S || t == GgmlType::IQ2_S || t == GgmlType::IQ4_XS || t == GgmlType::IQ1_M ||
           t == GgmlType::Q2_0 || t == GgmlType::Q3_K || t == GgmlType::Q4_K || t == GgmlType::Q5_K ||
           t == GgmlType::Q6_K || t == GgmlType::IQ1_S || t == GgmlType::Q4_0 || t == GgmlType::Q5_0 ||
           t == GgmlType::Q5_1 || t == GgmlType::Q8_0 || t == GgmlType::BF16 || t == GgmlType::MXFP4 ||
           t == GgmlType::Q4_1 || t == GgmlType::Q2_K || t == GgmlType::NVFP4 ||
           (t >= GgmlType::TQP5 && t <= GgmlType::TQP7);
}

}   // namespace

bool iq_supported(int t) noexcept { return is_iq(t); }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    int elems = 0, bytes = 0;
    return is_iq(t) && lamina::block_geometry((uint32_t) t, elems, bytes) ? (size_t) (n / elems) * (size_t) bytes : 0;
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_cols % 32 != 0) {   // a block's 32 values from one row, a warp's full-mask shuffles
        refuse("quantize_q8_1_rows: rows of %lld values, not whole blocks of 32", (long long) n_cols);
    }
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    quantize_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

// clang-format off
/// The types iq_mmvq takes: those native_mmvq hands it, and those neither native_mmvq nor bf16_gemv runs (Inkling 2's
/// dense products)
#define LAMINA_IQ_MMVQ_FMTS(X)                                                                                         \
    X(GgmlType::Q5_1) X(GgmlType::IQ2_XXS) X(GgmlType::IQ2_XS) X(GgmlType::IQ3_XXS) X(GgmlType::IQ1_S)                 \
    X(GgmlType::IQ3_S) X(GgmlType::IQ2_S) X(GgmlType::IQ1_M) X(GgmlType::MXFP4) X(GgmlType::NVFP4) X(GgmlType::Q4_1)   \
    X(GgmlType::Q2_K) LAMINA_TQP_FMTS(X)
// clang-format on
void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const int qk = fmt_qk(t);
    if (qk <= 0 || n_in <= 0 || n_in % qk != 0 || n_out <= 0 || ncols < 1) {
        refuse("iq_mmvq: type %d over %d x %d values, %d columns", t, n_out, n_in, ncols);
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
        // clang-format off
#define LAMINA_MMVQ(T) case T: mmvq_kernel<T><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols); break;
        LAMINA_IQ_MMVQ_FMTS(LAMINA_MMVQ)
#undef LAMINA_MMVQ
        default: refuse("iq_mmvq: type %d is not supported", t);
    }
    // clang-format on
    check("iq_mmvq");
}

bool iq_mmvq_il_supported(int t) noexcept { return t == GgmlType::IQ3_S; }

namespace {
template <int R>
void launch_iq3_s_il(const uint8_t* w, size_t rb, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out,
                     int ncols, cudaStream_t s) {
    const unsigned blocks = (unsigned) (((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {
        mmvq_il_iq3_s_kernel<1, R><<<blocks, 128, 0, s>>>(w, rb, x_q8_1, nullptr, y, n_in, n_out);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    with_count<2, kMmvqMaxCols>(ncols, [&](auto cols) {
        constexpr int N = cols;
        mmvq_il_iq3_s_kernel<N, R><<<blocks, 128, 0, s>>>(w, rb, parts.pm, parts.d, y, n_in, n_out);
    });
}
}   // namespace

void iq_mmvq_il(int t, const void* w, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out, int ncols,
                void* stream, int rows) {
    if (t != GgmlType::IQ3_S || ncols < 1 || ncols > kMmvqMaxCols || n_in % 256 != 0) {
        refuse("iq_mmvq_il: type %d, %d columns are not supported", t, ncols);
    }
    const size_t rb = iq_row_bytes(t, n_in);
    const auto* W = (const uint8_t*) w;
    cudaStream_t s = (cudaStream_t) stream;
    switch (rows) {
        case 1: launch_iq3_s_il<1>(W, rb, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case 4: launch_iq3_s_il<4>(W, rb, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        default: launch_iq3_s_il<2>(W, rb, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
    }
    check("iq_mmvq_il");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream) {
    if (n < 0 || n % 256 != 0 || !is_iq(t)) {
        refuse("iq_dequant_f16: bad arguments");
    }
    if (n == 0) return;
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst);
    check("iq_dequant_f16");
}

namespace {
__global__ void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, size_t row_bytes, int64_t n_rows,
                                  const int32_t* __restrict__ tokens, int64_t n_embd, float* __restrict__ y) {
    const int t = blockIdx.y;
    const int64_t b = blockIdx.x;
    const int32_t tok = tokens[t];
    float* out = y + (size_t) t * n_embd + b * QK_K;
    if (tok < 0 || tok >= n_rows) {   // no row: zeros, not a read outside the table
        for (int i = (int) threadIdx.x; i < QK_K; i += (int) blockDim.x) out[i] = 0.f;
        return;
    }
    dq_dispatch<float>(ty, table + (size_t) tok * row_bytes, b, out, threadIdx.x);
}
}   // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, int64_t n_rows, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream) {
    if (n_tok <= 0) return;
    if (!iq_embed_supported(t, n_embd)) {
        refuse("iq_embed_rows: bad arguments");
    }
    embed_rows_kernel<<<dim3((unsigned) (n_embd / kIqEmbedRowValues), (unsigned) n_tok), 32, 0,
                        (cudaStream_t) stream>>>(t, (const uint8_t*) table, row_bytes, n_rows, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n < 0 || n % 256 != 0 || !is_iq(t)) {
        refuse("iq_dequant_f32: bad arguments");
    }
    if (n == 0) return;
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_experts_f16(int gu_type, int d_type, const uint8_t* const* blobs, int n, size_t up_off, size_t down_off,
                            int64_t n_ff, int64_t n_embd, uint16_t* gu, uint16_t* dn, void* stream) {
    if (n <= 0) return;
    if (n_embd % 256 != 0 || (n_embd * n_ff) % 256 != 0 || !is_iq(gu_type) || !is_iq(d_type) || n > kMaxGridYZ) {
        refuse("iq_dequant_experts_f16: bad arguments");
    }
    const int64_t per_row = n_embd / 256, gu_blocks = n_ff * per_row, d_blocks = n_embd * n_ff / 256;
    dequant_experts_kernel<<<dim3((unsigned) (2 * gu_blocks + d_blocks), 1, (unsigned) n), 32, 0,
                             (cudaStream_t) stream>>>(gu_type, d_type, blobs, up_off, down_off, per_row, gu_blocks,
                                                      (__half*) gu, (__half*) dn, 2 * n_ff * n_embd, n_embd * n_ff);
    check("iq_dequant_experts_f16");
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, bool fp_rows) noexcept {
    auto fp = [](int t) { return t == GgmlType::BF16 || t == GgmlType::MXFP4 || t == GgmlType::NVFP4; };
    if (!fp_rows && (fp(gu_type) || fp(d_type))) return false;
    const int qg = fmt_qk(gu_type), qd = fmt_qk(d_type);
    return qg > 0 && qd > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0;
}
void native_exact_dot_rows(int type, const void* rows, size_t row_bytes, int n_rows, const void* x, int64_t n,
                           bool q5k_fma, float* out, void* stream) {
    const int qk = type == GgmlType::Q4_K || type == GgmlType::Q5_K ? 256 : 32;
    if (n_rows <= 0 || n % qk != 0 ||
        (type != GgmlType::Q5_1 && type != GgmlType::Q8_0 && type != GgmlType::Q4_K && type != GgmlType::Q5_K)) {
        refuse("native_exact_dot_rows: type %d, %lld values", type, (long long) n);
    }
    const unsigned warps = (unsigned) ((n_rows + 3) / 4);
    exact_dot_rows_kernel<<<(warps + 7) / 8, 256, 0, (cudaStream_t) stream>>>(type, (const uint8_t*) rows, row_bytes,
                                                                              n_rows, x, (int) (n / qk), q5k_fma, out);
    check("native_exact_dot_rows");
}

void native_q8_0_contract_probe(const float* x, int64_t n, void* y, void* stream) {
    if (n <= 0 || n % 32 != 0) {
        refuse("native_q8_0_contract_probe: n must be a positive multiple of 32");
    }
    native_q8_0_contract_probe_kernel<<<(unsigned) (n / 32), 1, 0, (cudaStream_t) stream>>>(x, (uint8_t*) y,
                                                                                            (int) (n / 32));
    check("native_q8_0_contract_probe");
}

bool native_expert_exact_supported(int gu_type, int d_type, int gu_act, int d_act) noexcept {
    // native_expert_grouped's contract dispatch: Q8_K gate/up kernels, then the contract down kernels.  A Q4_K / Q5_K
    // down's Q8_K hidden is not among them: the gate/up kernel writes Q8_0 or Q8_1 (n_ff 640 has no K-quant down)
    const bool gu = gu_act == GgmlType::Q8_K && (gu_type == GgmlType::Q4_K || gu_type == GgmlType::Q5_K);
    const bool dn =
        (d_act == GgmlType::Q8_0 && d_type == GgmlType::Q8_0) || (d_act == GgmlType::Q8_1 && d_type == GgmlType::Q5_1);
    return gu && dn;
}

bool native_expert_il(const NativeExpertLayout& L) { return il_fits(L); }

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int gu_act, int d_act) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    // A negative activation type is q8_1, the GPU's own activations: Hy4-flash's, Inkling 2's, the qwen35 path's, the
    // draft layer's and the file check's layouts. The Flash-Next paths pass the CPU pool's types (NativeFmt's gu_act,
    // d_act), which --expert-math sets for the same weight types: not inferred from them here.
    if (gu_act < 0) gu_act = GgmlType::Q8_1;
    if (d_act < 0) d_act = GgmlType::Q8_1;
    L.gu_act = gu_act;
    L.d_act = d_act;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff, bool rotated) {
    const size_t q81 = (size_t) (n_ff / 32) * sizeof(block_q8_1);
    const size_t q80 = (size_t) (n_ff / 32) * kQ8_0Bytes;
    const size_t quant = ((size_t) cap * std::max(q81, q80) + 255) & ~(size_t) 255;
    return rotated ? quant + (size_t) cap * (size_t) n_ff * sizeof(float) : quant;   // the rotated layers' h
                                                                                     // in floats, after it
}

namespace {
// a width the rotation's kernels take: whole blocks
void check_hadamard_width(const char* fn, int64_t width) {
    if (width <= 0 || width % cpu::kHadamardBlock != 0)
        refuse("%s: a width of %lld, not whole blocks of %d", fn, (long long) width, cpu::kHadamardBlock);
}
}   // namespace

void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, const float* signs, void* stream) {
    if (rows <= 0) return;
    check_hadamard_width("hadamard_rows", width);
    const unsigned blocks = (unsigned) ((rows * (width / cpu::kHadamardBlock) + (kHadRows - 1)) / kHadRows);
    hadamard_rows_kernel<float><<<blocks, kHadRows * 32, 0, (cudaStream_t) stream>>>(
        x, y, signs, 1.0f / std::sqrt((float) cpu::kHadamardBlock), rows, width);
    check("hadamard_rows");
}

void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, const float* signs, void* stream) {
    if (rows <= 0) return;
    check_hadamard_width("hadamard_rows_f16", width);
    const unsigned blocks = (unsigned) ((rows * (width / cpu::kHadamardBlock) + (kHadRows - 1)) / kHadRows);
    hadamard_rows_kernel<__half><<<blocks, kHadRows * 32, 0, (cudaStream_t) stream>>>(
        (const __half*) x, (__half*) x, signs, 1.0f / std::sqrt((float) cpu::kHadamardBlock), rows, width);
    check("hadamard_rows_f16");
}

namespace {
// native_expert_grouped's launches: its refusals, then a member a path (the interleaved activations; the
// Hadamard-folded experts; else gate/up, then down)
struct Grouped {
    const NativeExpertLayout& L;
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    int64_t cap_groups, cap_entries;
    const void* x_q8_1;
    int64_t x_stride;
    void* scratch;
    float* out;
    cudaStream_t s;
    const block_q8_1* X = (const block_q8_1*) x_q8_1;
    block_q8_1* hq = (block_q8_1*) scratch;                             // the hidden rows' q8_1
    dim3 ggu = dim3((unsigned) (L.n_ff / 32), (unsigned) cap_groups);   // the gate/up kernels' grid

    /// SwiGLU without per-expert scales, which the instances of kPlainWidth hold
    bool plain() const { return L.act == ExpertAct::swiglu && L.scale_off == 0; }
    void validate() const {
        // the activations: q8_1 throughout, or a pair of --expert-math exact's kernels (SwiGLU, no per-expert scales)
        const bool q8_1 = L.gu_act == GgmlType::Q8_1 && L.d_act == GgmlType::Q8_1;
        if (!q8_1 && (!native_expert_exact_supported(L.gu_type, L.d_type, L.gu_act, L.d_act) || !plain())) {
            refuse("native_expert_grouped: activations %d / %d over types %d / %d (act %d) have no kernels", L.gu_act,
                   L.d_act, L.gu_type, L.d_type, (int) L.act);
        }
        if (L.n_ff % 32 != 0 || L.n_embd % kDownRows != 0) {
            refuse("native_expert_grouped: n_ff %lld / n_embd %lld do not divide into the kernels' rows",
                   (long long) L.n_ff, (long long) L.n_embd);
        }
        // the Q8_1 kernels read their rows unpadded (n_embd / 32 blocks of 36 bytes); only the Q8_K ones take x_stride
        if (L.gu_act != GgmlType::Q8_K && x_stride != (L.n_embd / 32) * kQ8_1Bytes) {
            refuse("native_expert_grouped: q8_1 rows of %lld bytes, the kernels read %lld", (long long) x_stride,
                   (long long) (L.n_embd / 32) * kQ8_1Bytes);
        }
    }
    template <int TG, int G, int NS, int C, int P, int MINB, bool LATE = (NS > 0), bool IL = false> void gus() const {
        native_gus_kernel<TG, G, NS, C, P, MINB, LATE, IL>
            <<<ggu, 32 * G / C, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
    }
    template <int TD, int G, int NS, int R, int P, bool IL = false> void downs() const {
        const dim3 gd((unsigned) (L.n_embd / (DOWN_WARPS * 32 / G * R)), (unsigned) cap_groups);
        native_down_kernel<TD, G, NS, R, P, IL>
            <<<gd, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    // At Inkling 2 Mini's shape 8 lanes a column and 4 a down row: a token's 8 experts in 54 us where plain activations
    // take 63 (RTX 3090; with the loads alone the layout takes 53; 16 lanes a column or 8 a row within 2% of it).  Four
    // entries a pass on the cards before the RTX 50s, two on those, where four left a window's time as it was and took
    // a token's experts 2% longer.
    void interleaved() const {
        if (!il_fits(L)) {
            refuse("native_expert_grouped: interleaved activations for a layout without their kernels");
        }
        constexpr int T = GgmlType::NVFP4, NG = kInkEmbd / 32, ND = kInkFf / 32;
        const bool two = rtx50();
        two ? gus<T, 8, NG, 1, 2, 0, false, true>() : gus<T, 8, NG, 1, 4, 0, false, true>();
        check("native_expert_grouped/gu");
        two ? downs<T, 4, ND, 1, 2, true>() : downs<T, 4, ND, 1, 4, true>();
        check("native_expert_grouped/down");
    }
    // the trellis formats, at the geometry their kernels take
    void folded() const {
        if (L.had_block != cpu::kHadamardBlock || L.n_embd != kWide.n_embd || L.n_ff != kWide.n_ff) {
            refuse("native_expert_grouped: a rotation of %d over %lld x %lld (the folded kernels take Flash-Next's "
                   "%d over %lld x %lld alone)",
                   L.had_block, (long long) L.n_embd, (long long) L.n_ff, cpu::kHadamardBlock, (long long) kWide.n_embd,
                   (long long) kWide.n_ff);
        }
        if (!plain())
            refuse("native_expert_grouped: the folded kernels take SwiGLU without per-expert scales (act %d, scales "
                   "at %zu)",
                   (int) L.act, L.scale_off);
        auto* hf = (float*) ((uint8_t*) scratch + native_expert_scratch_bytes(cap_entries, L.n_ff));
        const unsigned parts = (unsigned) (L.n_ff / cpu::kHadamardBlock);
        // clang-format off
#define LAMINA_GU_H(T) case T: native_gu_h_kernel<T><<<ggu, kHadGuThreads, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hf); break;
        switch (L.gu_type) { LAMINA_TQP_FMTS(LAMINA_GU_H) default: refuse("native_expert_grouped: folded gate/up type %d", L.gu_type); }
#undef LAMINA_GU_H
        // clang-format on
        check("native_expert_grouped/gu");
        h_rotate_q8_1_kernel<<<(unsigned) (((size_t) cap_entries * parts + (kHadRows - 1)) / kHadRows), kHadRows * 32,
                               0, s>>>(hf, hq, L.d_signs, 1.0f / std::sqrt((float) cpu::kHadamardBlock), grp_start,
                                       n_groups, (int) L.n_ff);
        check("native_expert_grouped/rotate");
        // clang-format off
#define LAMINA_DOWN_H(T) case T: downs<T, kHadDownG, kHadDownCalls, 1, 4>(); break;
        switch (L.d_type) { LAMINA_TQP_FMTS(LAMINA_DOWN_H) default: refuse("native_expert_grouped: folded down type %d", L.d_type); }
#undef LAMINA_DOWN_H
        check("native_expert_grouped/down");
        // clang-format on
    }
    // The compiled widths' instances, each the fastest measured on an RTX 3090 and an RTX 5070 Ti: the i-quants, Q2_0
    // and IQ4_NL a half-warp a column of h at two blocks an SM (four entries a pass or one block an SM: 2-17% slower
    // at 1-2 tokens), but IQ3_S at 2560 values on an RTX 50 at one, where its two-block code keeps a 104-byte frame in
    // the entry loop; Q4_K and Q5_K a warp for two columns at one (two: their code spills).  At every other width the
    // formats of kNarrowRows take as many lanes a column as a row has calls over 256 values (which divide every width),
    // the others a warp for two columns; a format without a Split takes an entry a pass.
    template <int TG> void gate_up_of() const {
        if constexpr (TG == GgmlType::Q4_K || TG == GgmlType::Q5_K) {
            if (plain() && L.n_embd == kWide.n_embd) return gus<TG, 32, kWide.n_embd / 16, 2, 2, 1>();
        } else if constexpr (TG == GgmlType::IQ4_NL) {
            if (L.act != ExpertAct::relu2 && L.n_embd == kInkEmbd) return gus<TG, 16, kInkEmbd / 16, 1, 2, 2>();
        } else if constexpr (TG == GgmlType::IQ2_XXS || TG == GgmlType::IQ2_XS || TG == GgmlType::IQ2_S ||
                             TG == GgmlType::IQ3_XXS || TG == GgmlType::IQ3_S || TG == GgmlType::IQ4_XS ||
                             TG == GgmlType::Q2_0) {
            if (plain() && L.n_embd == kWide.n_embd) {
                if constexpr (TG == GgmlType::IQ3_S)
                    if (rtx50()) return gus<TG, 16, kWide.n_embd / 32, 1, 2, 1, false>();
                return gus<TG, 16, kWide.n_embd / 32, 1, 2, 2>();
            }
            if (plain() && L.n_embd == kNarrow.n_embd) return gus<TG, 16, kNarrow.n_embd / 32, 1, 2, 2>();
        }
        if constexpr (!kDecodesOnce<TG>) gus<TG, 32, 0, 2, 1, 0>();
        else if constexpr (kNarrowRows<TG>) gus<TG, kCalls256<TG>, 0, 1, 2, 16 / kCalls256<TG>>();
        else gus<TG, 32, 0, 2, 2, Fmt<TG>::qk == 256 ? 1 : 0>();
    }
    void gate_up() const {
        if (L.gu_act == GgmlType::Q8_K) {
            switch (L.gu_type) {
                case GgmlType::Q4_K:
                    native_gus_contract_kernel<GgmlType::Q4_K><<<ggu, GUS_WARPS * 32, 0, s>>>(
                        grp_ptr, grp_start, n_groups, ent_tok, x_q8_1, x_stride, L, scratch);
                    break;
                case GgmlType::Q5_K:
                    native_gus_contract_kernel<GgmlType::Q5_K><<<ggu, GUS_WARPS * 32, 0, s>>>(
                        grp_ptr, grp_start, n_groups, ent_tok, x_q8_1, x_stride, L, scratch);
                    break;
                default: refuse("native_expert_grouped: Q8_K gate/up type %d", L.gu_type);
            }
            return;
        }
        // clang-format off
        switch (L.gu_type) {
#define LAMINA_GU(T) case T: gate_up_of<T>(); break;
            LAMINA_FMTS(LAMINA_GU)
#undef LAMINA_GU
            default: refuse("native_expert_grouped: gate/up type %d", L.gu_type);
        }
        // clang-format on
    }
    // The down rows of kNarrowRows and of the compiled widths: half those lanes a row, four entries a pass (IQ4_NL at
    // 640 values: 4 or 16 lanes 3-6% slower; Q2_0: 8 or 16 up to 14% slower at 8 tokens; two entries or one: 1-11%
    // slower).  The others': a warp for four rows, which share the activations' loads.
    template <int TD> void down_of() const {
        constexpr int G = kCalls256<TD> / 2;
        constexpr auto at = [](int64_t n_ff) { return (int) (n_ff * kCalls256<TD> / 256); };
        if constexpr (TD == GgmlType::IQ4_NL || TD == GgmlType::Q2_0) {
            if (plain() && L.n_ff == kWide.n_ff) return downs<TD, G, at(kWide.n_ff), 1, 4>();
            if (plain() && L.n_ff == kNarrow.n_ff) return downs<TD, G, at(kNarrow.n_ff), 1, 4>();
            if (L.n_ff == kInkFf) return downs<TD, G, at(kInkFf), 1, 4>();
        } else if constexpr (TD == GgmlType::Q5_1 || TD == GgmlType::Q8_0) {
            if (plain() && L.n_ff == kWide.n_ff) return downs<TD, G, at(kWide.n_ff), 1, 4>();
        }
        if constexpr (!kDecodesOnce<TD>) downs<TD, 32, 0, 4, 1>();
        else if constexpr (kNarrowRows<TD>) downs<TD, G, 0, 1, 4>();
        else downs<TD, 32, 0, 4, 2>();
    }
    void down() const {
        const dim3 gd((unsigned) (L.n_embd / (DOWN_WARPS * DOWN_ROWS)), (unsigned) cap_groups);
        if (L.d_act == GgmlType::Q8_0 && L.d_type == GgmlType::Q8_0) {
            native_down_contract_kernel<GgmlType::Q8_0>
                <<<gd, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, scratch, L, out);
        } else if (L.gu_act == GgmlType::Q8_K && L.d_act == GgmlType::Q8_1 && L.d_type == GgmlType::Q5_1) {
            native_down_contract_kernel<GgmlType::Q5_1>
                <<<gd, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, scratch, L, out);
        } else {
            // clang-format off
            switch (L.d_type) {
#define LAMINA_DOWN(T) case T: down_of<T>(); break;
                LAMINA_FMTS(LAMINA_DOWN)
#undef LAMINA_DOWN
                default: refuse("native_expert_grouped: down type %d", L.d_type);
            }
            // clang-format on
        }
    }
};
}   // namespace

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, int64_t x_stride, void* scratch, float* out,
                           void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const auto s = (cudaStream_t) stream;
    const Grouped g{L,           grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups,
                    cap_entries, x_q8_1,  x_stride,  scratch,  out,     s};
    g.validate();
    if (L.x_il) return g.interleaved();
    if (L.had_block > 0) return g.folded();
    g.gate_up();
    check("native_expert_grouped/gu");
    g.down();
    check("native_expert_grouped/down");
}

void native_expert_rows_out(const float* rows, const int32_t* n_groups, const int32_t* grp_start,
                            const int32_t* ent_dst, int64_t n_embd, int64_t max_rows, float* const* out,
                            uint32_t* const* flag, const int32_t* ring, unsigned* counter, void* stream) {
    const long long n4 = n_embd / 4, most = max_rows * n4;
    const unsigned blocks = (unsigned) std::min<long long>((most + 255) / 256, 256);
    rows_out_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((const float4*) rows, n_groups, grp_start, ent_dst, n4,
                                                               (float4* const*) out, flag, ring, counter);
    check("native_expert_rows_out");
}

}   // namespace lamina::kernels
