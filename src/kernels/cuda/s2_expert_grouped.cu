// src/kernels/cuda/s2_expert_grouped.cu - the grouped GPU experts.  Read the header first.
//
// THE ARITHMETIC IS THE CPU Q2_0 KERNELS' (src/kernels/cpu/expert.cpp), a warp two output rows at a time:
//
//     sum_j (c_j - 1) * d_w * xhat_j * d_x   ==   d_w * d_x * ( sum_j c_j*xhat_j  -  sum_j xhat_j )
//
// Both sums are INT8 x INT8, so both are `__dp4a` - four multiply-accumulates per instruction, exact in
// integer and with no dequantization inside the loop.  The weight scale `d_w` is fp16 (one per 64 elements)
// and the activation scale `d_x` fp32 (`x_scales`, one per 32 elements), so the float
// work is one multiply-add per 32-element chunk rather than one per element.  Lane `L` takes chunks `L, L+32, ...`
// and the partials are reduced through shuffle, not in the CPU's order: the two agree to float rounding, not to
// the bit.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/dp4a.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/warp.cuh"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "q8_0_scaled.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace lamina::kernels {
namespace {

// the blob's geometry (cpu/expert.hpp)
using cpu::FF;
using cpu::H;
using cpu::O_D_CODES;
using cpu::O_D_SCALES;
using cpu::O_GU_SCALES;
using cpu::ROW_D;
using cpu::ROW_GU;
using cpu::SC_D;
using cpu::SC_GU;

/// `silu(gate) * up`, in place, over a GATE-MAJOR buffer: `[0, n_pairs)` is every hit's gate and
/// `[n_pairs, 2*n_pairs)` is every hit's up, so hit `h`'s row `r` meets itself at `h*FF + r`.
///
/// SiLU on the GATE and multiplied by up - llama.cpp's reading, and the one that is wrong the other way round in
/// a way that still produces a finite number.
__global__ void swiglu_kernel(float* __restrict__ gate_up, long long n_pairs) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const float g = gate_up[i];
    const float u = gate_up[n_pairs + i];
    gate_up[i] = silu_rn(g) * u;
}

__global__ void swiglu_quantize_q8_0_scaled_kernel(const float* __restrict__ gate_up, long long n_pairs,
                                                   uint8_t* __restrict__ blocks, float* __restrict__ scales) {
    const long long n_blocks = n_pairs >> 5;
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const long long idx = b * 32 + lane;
    const float g = gate_up[idx];
    const float u = gate_up[n_pairs + idx];
    const float xv = silu_rn(g) * u;
    q8_0_scaled_warp_block(xv, blocks + b * kQ8_0Bytes, scales + b, lane);
}

// ---- THE DOT PRODUCT'S INTEGERS FROM FEW INSTRUCTIONS.
//
// **INSIDE A CHUNK, WHICH CODE MEETS WHICH ACTIVATION IN A `dp4a` WORD IS FREE.**  `s = sum_e code_e * x_e` and
// `hx = sum_e x_e` are exact integer sums (|s| <= 32 * 3 * 128), so any grouping of the 32 products into words
// gives the same two integers.  The grouping used here costs no transposition of the codes: `(w >> 2f) & 0x03030303`
// holds field `f` of each of a code word's four bytes - elements `4b + f`, plus 16 for the second word - so it is
// the ACTIVATIONS that are regrouped, once per chunk, into
//
//     X[4h + f] = { x[16h + f], x[16h + 4 + f], x[16h + 8 + f], x[16h + 12 + f] }
//
// a 4x4 byte transpose of each half of the chunk, eight `__byte_perm`: a code word costs seven integer operations
// for 16 elements, and `hx` is summed once per chunk rather than once per row.

// fp16 at an even address, one 16-bit load.
__device__ __forceinline__ float f16_ld(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const unsigned short*) p));
}

// A chunk's two code words as the eight `dp4a` operands that pair with `X[0..7]`: `m[4h + f]` byte `b` is the
// code of element `16h + 4b + f`.
__device__ __forceinline__ void expand_codes(uint2 cb, int m[8]) {
    const unsigned M = 0x03030303u;
    m[0] = (int) (cb.x & M);
    m[1] = (int) ((cb.x >> 2) & M);
    m[2] = (int) ((cb.x >> 4) & M);
    m[3] = (int) ((cb.x >> 6) & M);
    m[4] = (int) (cb.y & M);
    m[5] = (int) ((cb.y >> 2) & M);
    m[6] = (int) ((cb.y >> 4) & M);
    m[7] = (int) ((cb.y >> 6) & M);
}

// The 32 int8 of the `block_q8_0` at `xb` regrouped into `X[0..7]` (see above), and their sum `hx`.
//
// **NINE ALIGNED WORD LOADS INSTEAD OF 32 BYTE LOADS.**  The caller guarantees a 4-byte aligned activation row, so
// chunk `c`'s int8 start at `34c + 2`, i.e. 0 bytes (odd `c`) or 2 bytes (even `c`) into an aligned word; the
// words are read aligned and funnel-shifted into place.  The ninth word is read only in the 2-byte case, and then
// it lies inside block `c + 1` of the same row: both row lengths (80 and 20 chunks) are even, so an even chunk is
// never a row's last.
__device__ __forceinline__ int load_x_chunk(const uint8_t* __restrict__ xb, int X[8]) {
    const uint8_t* q = xb + 2;
    const int off = (int) ((uintptr_t) q & 3);
    const unsigned* p = (const unsigned*) (q - off);
    const unsigned sh = (unsigned) off * 8;
    unsigned v[9];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __ldg(p + j);
    v[8] = off != 0 ? __ldg(p + 8) : 0u;
    unsigned n[8];
    int hx = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        // natural word j: x[4j .. 4j+3]; a 64-bit shift (sh is 0, 8, 16 or 24) rather than __funnelshift_r, so the same
        // source needs no CUDA-only intrinsic.
        n[j] = (unsigned) ((((unsigned long long) v[j + 1] << 32) | v[j]) >> sh);
        hx = LAMINA_DP4A(0x01010101, (int) n[j], hx);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned t0 = __byte_perm(n[4 * h], n[4 * h + 1], 0x5140);       // a0 b0 a1 b1
        const unsigned t1 = __byte_perm(n[4 * h], n[4 * h + 1], 0x7362);       // a2 b2 a3 b3
        const unsigned t2 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x5140);   // c0 d0 c1 d1
        const unsigned t3 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x7362);   // c2 d2 c3 d3
        X[4 * h + 0] = (int) __byte_perm(t0, t2, 0x5410);                      // a0 b0 c0 d0
        X[4 * h + 1] = (int) __byte_perm(t0, t2, 0x7632);                      // a1 b1 c1 d1
        X[4 * h + 2] = (int) __byte_perm(t1, t3, 0x5410);                      // a2 b2 c2 d2
        X[4 * h + 3] = (int) __byte_perm(t1, t3, 0x7632);                      // a3 b3 c3 d3
    }
    return hx;
}

// `s` for one chunk: the eight expanded code words against the eight regrouped activation words.
__device__ __forceinline__ int chunk_s(const int m[8], const int X[8]) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = LAMINA_DP4A(m[j], X[j], s);
    return s;
}

constexpr int THREADS = 256;

void check(const char* who) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("%s launch: %s", who, cudaGetErrorString(e));
    }
}

/// The scratch's parts for n_hits entries of n_ff, each from a 16-byte boundary: the gate/up sums (floats), the
/// intermediate's Q8_0 blocks and their fp32 scales (one per 32-value chunk an entry)
struct GroupedScratch {
    uint64_t gu, q8, hs;
};
GroupedScratch grouped_scratch(int64_t n_hits, int64_t n_ff) {
    const auto up16 = [](uint64_t b) { return (b + 15) & ~15ull; };
    const uint64_t hits = (uint64_t) n_hits, chunks = (uint64_t) (n_ff / 32);
    return {up16(hits * (uint64_t) (2 * n_ff) * 4), up16(hits * chunks * kQ8_0Bytes), up16(hits * chunks * 4)};
}

}   // namespace

void q2_blob(const uint8_t* gu, const uint8_t* dn, uint8_t* blob) {
    using cpu::BB;
    uint8_t* codes = blob + cpu::O_GU_CODES;
    uint8_t* scales = blob + O_GU_SCALES;
    for (int r = 0; r < 2 * FF; ++r) {
        const uint8_t* row = gu + (size_t) ((r & 1) ? FF + r / 2 : r / 2) * SC_GU * BB;
        for (int b = 0; b < SC_GU; ++b, codes += BB - 2, scales += 2) {
            std::memcpy(codes, row + b * BB + 2, BB - 2);
            std::memcpy(scales, row + b * BB, 2);
        }
    }
    codes = blob + O_D_CODES;
    scales = blob + O_D_SCALES;
    for (int r = 0; r < H; ++r) {
        const uint8_t* row = dn + (size_t) r * SC_D * BB;
        for (int b = 0; b < SC_D; ++b, codes += BB - 2, scales += 2) {
            std::memcpy(codes, row + b * BB + 2, BB - 2);
            std::memcpy(scales, row + b * BB, 2);
        }
    }
}

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_ff) {
    if (n_hits <= 0) return 0;
    const GroupedScratch s = grouped_scratch(n_hits, n_ff);
    return s.gu + s.q8 + s.hs;
}

namespace {
// Experts GROUPED - one blob pointer per group (a VRAM slot or a mapped host blob read over PCIe),
// every entry of the group (a token routed to that expert) computed from ONE read of each row.  Per entry the
// arithmetic runs chunk by chunk in the same lane order, so an entry's result does not depend on its group.
constexpr int GU_CHUNKS = (H / 32 + 31) / 32;   // 3: chunks of a gate/up row per lane (80 chunks / 32 lanes)
constexpr int GMAX = 8;                         // entries per group (tokens routed to one expert in a window)
// a group holds one entry per token of the window routed to its expert, and the kernels below keep at
// most GMAX of them (`min(..., GMAX)`): a longer window would drop entries without a word.
static_assert(GMAX >= kVerifyMaxT, "a verify window's group can exceed GMAX entries");
constexpr int GU_ROWS = 32;   // gate/up rows per block: 4 per warp
constexpr int D_ROWS = 64;    // down rows per block: 8 per warp

// ---- The kernels: a block = rows of ONE group, the group's activations staged once into shared memory.
//
// **THE STAGED ACTIVATIONS ARE WORD-MAJOR.**  Chunk-major (`[k][c * 8 + j]`) would put lane `L`'s word `j` at
// `8L + j`, so lanes `L, L + 4, L + 8, ...` would share a bank on every one of the chunk's eight reads.  The staging
// writes, once per (entry, chunk):
//
//     xs_w[j][k * NC + c]   word j of the regrouped chunk (`load_x_chunk`), so lanes read consecutive words
//     xs_dh[k * NC + c]     (dx, hx) - one 64-bit read per chunk; `hx` depends on the entry alone
//
// Word-major, the staging writes are consecutive as well (the flat index `i` IS `k * NC + c`), so neither side
// conflicts and no padding is needed.  Each warp takes its rows TWO at a time (adjacent rows: gate `r` and up `r`,
// or down rows `r, r + 1`), so every shared read serves both; the codes of both are expanded once per row, not
// once per entry.

// Stages chunk `i = k * NC + c` of a group: its regrouped words at `xs_w[j * STRIDE + i]` and (dx, hx) at `xs_dh[i]`.
template <int STRIDE>
__device__ __forceinline__ void stage_chunk(const uint8_t* __restrict__ xb, float dx, int* xs_w, int2* xs_dh, int i) {
    int X[8];
    const int hx = load_x_chunk(xb, X);
#pragma unroll
    for (int j = 0; j < 8; ++j) xs_w[j * STRIDE + i] = X[j];
    xs_dh[i] = make_int2(__float_as_int(dx), hx);
}

__global__ void __launch_bounds__(256)
gu_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                  const uint8_t* __restrict__ x_q8_0, const float* __restrict__ x_scales, float* __restrict__ gate_up,
                  int cap_entries) {
    constexpr int NC = H / 32;
    __shared__ int xs_w[8 * GMAX * NC];   // 20 KB: word j of entry k's chunk c at [j][k * NC + c]
    __shared__ int2 xs_dh[GMAX * NC];     // 5 KB: (dx as bits, hx)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], ne = min(grp_start[g + 1] - e0, GMAX);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * NC; i += blockDim.x) {
        const int k = i / NC, c = i - k * NC;
        const int tok = ent_tok[e0 + k];
        const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * kQ8_0Bytes + (size_t) c * kQ8_0Bytes;
        const float dx = x_scales[(size_t) tok * NC + c];
        stage_chunk<GMAX * NC>(xb, dx, xs_w, xs_dh, i);
    }
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;   // even: a pair is always (gate r, up r)
    for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
        const int i = row0 + 2 * pp;
        const uint8_t* codes = blob + (size_t) i * ROW_GU;
        const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
        int m0[GU_CHUNKS][8], m1[GU_CHUNKS][8];
        float dw0[GU_CHUNKS], dw1[GU_CHUNKS];
#pragma unroll
        for (int q = 0; q < GU_CHUNKS; ++q) {
            const int c = lane + 32 * q;
            if (c < NC) {
                expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0[q]);
                expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1[q]);
                dw0[q] = f16_ld(scales + (size_t) (c >> 1) * 2);
                dw1[q] = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
            }
        }
        for (int k = 0; k < ne; ++k) {
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c >= NC) break;
                const int at = k * NC + c;
                int X[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) X[j] = xs_w[j * (GMAX * NC) + at];
                const int2 dh = xs_dh[at];
                const float dx = __int_as_float(dh.x);
                acc0 += dw0[q] * dx * (float) (chunk_s(m0[q], X) - dh.y);
                acc1 += dw1[q] * dx * (float) (chunk_s(m1[q], X) - dh.y);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                const int e = e0 + k, r = i >> 1;
                gate_up[(size_t) e * FF + (size_t) r] = s0;
                gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
down_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                    const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales, float* __restrict__ out) {
    constexpr int NC = FF / 32;
    __shared__ int hs_w[8 * GMAX * NC];
    __shared__ int2 hs_dh[GMAX * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], ne = min(grp_start[g + 1] - e0, GMAX);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * NC; i += blockDim.x) {
        const int k = i / NC, c = i - k * NC;
        const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * kQ8_0Bytes + (size_t) c * kQ8_0Bytes;
        const float dx = h_scales[(size_t) (e0 + k) * NC + c];
        stage_chunk<GMAX * NC>(xb, dx, hs_w, hs_dh, i);
    }
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
        const int r = row0 + 2 * pp;
        const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        const int c = lane;   // a down row is 20 chunks: lanes 0..19 hold one each
        int m0[8], m1[8];
        float dw0 = 0.0f, dw1 = 0.0f;
        if (c < NC) {
            expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
            expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
            dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
            dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
        }
        for (int k = 0; k < ne; ++k) {
            float acc0 = 0.0f, acc1 = 0.0f;
            if (c < NC) {
                const int at = k * NC + c;
                int X[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) X[j] = hs_w[j * (GMAX * NC) + at];
                const int2 dh = hs_dh[at];
                const float dx = __int_as_float(dh.x);
                acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                out[o] = s0;
                out[o + 1] = s1;
            }
        }
    }
}
}   // namespace

namespace {
// Groups built on the device when every expert is resident at `base + id * blob` (the MTP layer):
// one block of kResidentEntries threads, groups in first-appearance order, entries of a group in routing order.
constexpr int kResidentEntries = 128;
__global__ void group_resident_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base,
                                      long long blob, unsigned long long* __restrict__ grp_ptr,
                                      int32_t* __restrict__ grp_start, int32_t* __restrict__ counts,
                                      int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    __shared__ int e_s[kResidentEntries], first_s[kResidentEntries], size_s[kResidentEntries], gidx_s[kResidentEntries],
        gstart_s[kResidentEntries + 1];
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    e_s[i] = e;
    __syncthreads();
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) {
                if (first == i) first = j;
                ++rank;
            }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    __syncthreads();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    __syncthreads();
    if (i < n) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }
}
}   // namespace

void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream) {
    if (n < 1 || n > kResidentEntries) {
        refuse("moe_group_resident: n must be 1..%d", kResidentEntries);
    }
    group_resident_kernel<<<1, kResidentEntries, 0, (cudaStream_t) stream>>>(
        ids, n, k_per_tok, base, (long long) blob, grp_ptr, grp_start, counts, ent_dst, ent_tok);
    check("moe_group_resident");
}

void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream, int shape) {
    if (shape != lamina::core::kShapeFlashNext) {
        refuse("moe_grouped_s2: Flash-Next's Q2_0 experts (%d x %d) alone, not compiled shape %d's", H, FF, shape);
    }
    // the kernels read the activations as aligned words (load_x_chunk): the input's rows and the intermediate's
    if ((((uintptr_t) x_q8_0 | (uintptr_t) scratch) & 3) != 0) {
        refuse("moe_grouped_s2: the activations and the scratch must be 4-byte aligned");
    }
    if (x_scales == nullptr) {
        refuse("moe_grouped_s2: x_scales is null");
    }
    if (cap_groups <= 0 || cap_entries <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const GroupedScratch parts = grouped_scratch(cap_entries, FF);
    float* gate_up = (float*) scratch;
    uint8_t* h_q8_0 = (uint8_t*) scratch + parts.gu;
    float* h_scales = (float*) ((uint8_t*) scratch + parts.gu + parts.q8);
    {
        const dim3 grid((unsigned) (2 * FF / GU_ROWS), (unsigned) cap_groups);
        gu_grouped_kernel<<<grid, 256, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0, x_scales, gate_up,
                                                (int) cap_entries);
        check("moe_grouped_s2/gu");
    }
    // SwiGLU and the scaled Q8_0 quantize of its result in one kernel (upstream #783); LAMINA_S2_SWIGLU_Q8=0 keeps the
    // two launches
    static const bool swiglu_q8 = [] {
        const char* e = std::getenv("LAMINA_S2_SWIGLU_Q8");
        return e == nullptr || e[0] != '0';
    }();
    static_assert(FF % 32 == 0, "the fused SwiGLU + Q8_0 kernel works in whole 32-value blocks");
    const long long pairs = cap_entries * (long long) FF;
    if (swiglu_q8) {
        const long long n_blocks = pairs >> 5;
        const int warps = THREADS / 32;
        swiglu_quantize_q8_0_scaled_kernel<<<(unsigned) ((n_blocks + warps - 1) / warps), THREADS, 0, cs>>>(
            gate_up, pairs, h_q8_0, h_scales);
        check("moe_grouped_s2/swiglu_q8");
    } else {
        swiglu_kernel<<<(unsigned) ((pairs + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate_up, pairs);
        check("moe_grouped_s2/swiglu");
        quantize_q8_0_scaled(gate_up, h_q8_0, h_scales, pairs, stream);
    }
    {
        const dim3 grid((unsigned) (H / D_ROWS), (unsigned) cap_groups);
        down_grouped_kernel<<<grid, 256, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q8_0, h_scales, out);
        check("moe_grouped_s2/down");
    }
}

}   // namespace lamina::kernels
