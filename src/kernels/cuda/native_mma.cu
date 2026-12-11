// src/kernels/cuda/native_mma.cu - see include/lamina/kernels/native_mma.hpp.
//
// A CTA takes TM tiles of 16 weight rows (mma's M) and walks their K in stages of SB weight blocks, ST in flight: all
// its threads copy a stage of its rows into shared memory with 16-byte cp.async, a row's bytes from the 16-byte
// boundary below them (a row of a non-multiple of 16 starts `shift` bytes into its copy). A tile's UPT warps take a
// unit of the stage each and decode it into A fragments; the window's tokens are mma's N (8: the columns past the
// copy's cp read as zeros), read from the interleaved q8_1 copy (a fragment's 32 ints contiguous) a stage ahead. A
// tile's warps' sums are added in warp order. Each column's arithmetic is its own, so a token's result does not
// depend on how many tokens the window holds.
//
// mma.m16n8k16 / m16n8k32 .s8 fragments (lane = 4 g + t): A row g (and g + 8), k 4t..4t+3 (and 16 + 4t..); B column g,
// k 4t..4t+3 (and 16 + 4t..); C rows g / g + 8, columns 2t, 2t + 1.
#include "lamina/kernels/native_mma.hpp"
#include "lamina/kernels/warp.cuh"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/per_device.cuh"
#include "q8_1_il.cuh"
#include "vecdotq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace lamina::kernels {
namespace {
static_assert(kMmvqMaxCols <= 8, "a window's columns within mma's N");

__device__ __forceinline__ void mma16(int (&c)[4], int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    const unsigned a[4] = {(unsigned) a0, (unsigned) a1, (unsigned) a2, (unsigned) a3};
    mma16832_s8(c, a, (unsigned) b0, (unsigned) b1);
}
__device__ __forceinline__ void cp16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp4(unsigned dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}
// byte K of w, sign-extended: prmt's selector takes byte K, then its sign (bit 3 of a nibble) into bytes 1-3
template <int K> __device__ __forceinline__ int sbyte(int w) {
    int r;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(w), "n"(K | ((8 | K) << 4) | ((8 | K) << 8) | ((8 | K) << 12)));
    return r;
}
// 4 bytes of shared memory: at a 4-byte aligned address (AL) or 2 bytes past one
template <bool AL> __device__ __forceinline__ int rd(const uint8_t* p) {
    if constexpr (AL) {
        return *reinterpret_cast<const int*>(p);
    } else {
        const unsigned* q = reinterpret_cast<const unsigned*>(p - 2);
        return (int) __byte_perm(q[0], q[1], 0x5432);
    }
}
__device__ __forceinline__ float half_lo(int w) { return __half2float(__ushort_as_half((unsigned short) w)); }
__device__ __forceinline__ float half_hi(int w) { return __half2float(__ushort_as_half((unsigned short) (w >> 16))); }

// The window's tokens: the interleaved q8_1 copy of 2-8 columns, cp of them (2, 4, 8: those past the window's
// columns unwritten, their sums never stored), the columns past cp read as zeros
struct Acts {
    const int* bm;     // bm[(kb 8 + i) cp + c]: int i of column c's block kb
    const float* dl;   // dl[kb cp + c]: its scale
    int cp;
    __device__ __forceinline__ int b(int kb, int i, int g) const {
        return g < cp ? __ldg(bm + ((size_t) kb * 8 + i) * cp + g) : 0;
    }
    __device__ __forceinline__ float2 d(int kb, int c0) const {   // columns c0, c0 + 1 (c0 even)
        return c0 < cp ? __ldg(reinterpret_cast<const float2*>(dl + (size_t) kb * cp + c0)) : make_float2(0.0f, 0.0f);
    }
};
// a unit's tokens: NK q8_1 blocks from kb0, both ints of a lane per block (k 4t.., 16 + 4t..) and its columns' scales
template <int NK> struct Pre {
    int b[NK][2];
    float2 d[NK];
    __device__ __forceinline__ void load(const Acts& x, int kb0, int t, int g) {
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            b[k][0] = x.b(kb0 + k, t, g);
            b[k][1] = x.b(kb0 + k, 4 + t, g);
            d[k] = x.d(kb0 + k, 2 * t);
        }
    }
};

// ---------------------------------------------------------------- Q6_K: 210 bytes a 256 values
// ql[128] low 4 bits, qh[64] high 2 bits, scales[16] int8 (a 16 values each), d (half). Value 128h + 32q + l:
// ql[64h + 32(q & 1) + l] >> 4(q >> 1), qh[32h + l] >> 2q, scale 8h + 2q + l/16; q8_1 block 8b + 4h + q, byte l.
// A stage holds 2 blocks, the second 2 bytes off its first one's word parity (rows of 4-byte multiples). Unit u: block
// u >> 1's h = u & 1: 8 mma (q x the 32 values' two halves), each q8_1 block's halves added in integers.
struct Q6K {
    static constexpr int VALUES = 256, BLOCK = 210, SB = 2, UPT = 4, NK = 4;
    static constexpr int PITCH = 432;   // 420 bytes + a shift of up to 12, at 108 words (12 mod 32: no conflicts)
    __device__ __forceinline__ static int kb0(int s, int u) { return 16 * s + 8 * (u >> 1) + 4 * (u & 1); }
    template <bool AL>
    __device__ __forceinline__ static void half(const uint8_t* r0, const uint8_t* r1, int h, int t, const Pre<NK>& x,
                                                float (&acc)[4]) {
        const uint8_t* p[2] = {r0, r1};
        int la[2][2], lb[2][2], qh[2][2], sa[2], sb[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int o = 16 * hf + 4 * t;
                la[r][hf] = rd<AL>(p[r] + 64 * h + o);
                lb[r][hf] = rd<AL>(p[r] + 64 * h + 32 + o);
                qh[r][hf] = rd<AL>(p[r] + 128 + 32 * h + o);
            }
            sa[r] = rd<AL>(p[r] + 192 + 8 * h);
            sb[r] = rd<AL>(p[r] + 196 + 8 * h);
        }
        float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int c[2][4];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                int a[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int l = (q & 1) ? lb[r][hf] : la[r][hf];
                    const int hi = (2 * q <= 4) ? qh[r][hf] << (4 - 2 * q) : qh[r][hf] >> (2 * q - 4);
                    a[r] = lamina_q6_quants(((q >> 1) ? l >> 4 : l) & 0x0f0f0f0f, hi & 0x30303030);   // v - 32
                }
                c[hf][0] = c[hf][1] = c[hf][2] = c[hf][3] = 0;
                mma16(c[hf], a[0], a[1], x.b[q][hf]);
            }
            int s0[2], s1[2];   // the halves' scales 2q, 2q + 1 of the h's 8 (bytes of sa for q < 2, else sb)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int w = q < 2 ? sa[r] : sb[r];
                s0[r] = (q & 1) ? sbyte<2>(w) : sbyte<0>(w);
                s1[r] = (q & 1) ? sbyte<3>(w) : sbyte<1>(w);
            }
            bacc[0] += x.d[q].x * (float) (c[0][0] * s0[0] + c[1][0] * s1[0]);
            bacc[1] += x.d[q].y * (float) (c[0][1] * s0[0] + c[1][1] * s1[0]);
            bacc[2] += x.d[q].x * (float) (c[0][2] * s0[1] + c[1][2] * s1[1]);
            bacc[3] += x.d[q].y * (float) (c[0][3] * s0[1] + c[1][3] * s1[1]);
        }
        const float d0 = half_hi(rd<!AL>(p[0] + 206)), d1 = half_hi(rd<!AL>(p[1] + 206));
        acc[0] += d0 * bacc[0];
        acc[1] += d0 * bacc[1];
        acc[2] += d1 * bacc[2];
        acc[3] += d1 * bacc[3];
    }
    __device__ __forceinline__ static void unit(const uint8_t* r0, const uint8_t* r1, int u, int t, const Pre<NK>& x,
                                                float (&acc)[4]) {
        if (u >> 1) half<false>(r0 + 210, r1 + 210, u & 1, t, x, acc);
        else half<true>(r0, r1, u & 1, t, x, acc);
    }
};

// ---------------------------------------------------------------- Q4_K / Q5_K: 144 / 176 bytes a 256 values
// dm (half2: d, dmin), scales[12] (6-bit scales and mins of 8 sub-blocks of 32), [Q5_K: qh[32]], qs[128]. Values
// 64j + l (l < 32): qs[32j + l] & 15, 64j + 32 + l: qs[32j + l] >> 4 [| bit 2j / 2j + 1 of qh[l], << 4]; sub-block
// 2j / 2j + 1 = q8_1 block 8b + 2j (+ 1). y = d sc sum(q u) - dmin m sum(u) per sub-block, sum(u) the column's
// quantized sum (an mma with A = ones gives it in the C layout). A stage holds 2 blocks; unit u: block u >> 1's
// j = 2(u & 1), + 1: 4 sub-blocks.
template <bool Q5> struct QK {
    static constexpr int VALUES = 256, BLOCK = Q5 ? 176 : 144, SB = 2, UPT = 4, NK = 4, QS = Q5 ? 48 : 16;
    static constexpr int PITCH = Q5 ? 368 : 304;   // 352 / 288 bytes at 92 / 76 words (28 / 12 mod 32)
    __device__ __forceinline__ static int kb0(int s, int u) { return 16 * s + 8 * (u >> 1) + 4 * (u & 1); }
    __device__ __forceinline__ static void unit(const uint8_t* r0, const uint8_t* r1, int u, int t, const Pre<NK>& x,
                                                float (&acc)[4]) {
        const uint8_t* p[2] = {r0 + BLOCK * (u >> 1), r1 + BLOCK * (u >> 1)};
        const int jp = u & 1;   // j = 2 jp, 2 jp + 1
        int lo[2][2], hi[2][2], hl[2] = {0, 0}, hh[2] = {0, 0}, sc[2][4], mn[2][4];
        float dd[2], dm[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int dmw = rd<true>(p[r]);
            dd[r] = half_lo(dmw);
            dm[r] = half_hi(dmw);
            const int s0 = rd<true>(p[r] + 4), s4 = rd<true>(p[r] + 8), s8 = rd<true>(p[r] + 12);
            // get_scale_min_k4 of sub-blocks 4 jp .. 4 jp + 3
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * jp + k;
                if (j < 4) {
                    sc[r][k] = (s0 >> (8 * j)) & 63;
                    mn[r][k] = (s4 >> (8 * j)) & 63;
                } else {
                    const int jj = j - 4;
                    sc[r][k] = ((s8 >> (8 * jj)) & 0xF) | ((((s0 >> (8 * jj)) >> 6) & 3) << 4);
                    mn[r][k] = ((s8 >> (8 * jj + 4)) & 0xF) | ((((s4 >> (8 * jj)) >> 6) & 3) << 4);
                }
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int j = 2 * jp + k;
                lo[r][k] = rd<true>(p[r] + QS + 32 * j + 4 * t);
                hi[r][k] = rd<true>(p[r] + QS + 32 * j + 16 + 4 * t);
            }
            if (Q5) {
                hl[r] = rd<true>(p[r] + 16 + 4 * t);
                hh[r] = rd<true>(p[r] + 32 + 4 * t);
            }
        }
        float bd[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // sub-block 4 jp + k: j = 2 jp + k / 2, nibble k & 1
            const int jj = k >> 1, nib = k & 1, j = 2 * jp + jj;
            int a[4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                a[r] = (lo[r][jj] >> (4 * nib)) & 0x0f0f0f0f;
                a[r + 2] = (hi[r][jj] >> (4 * nib)) & 0x0f0f0f0f;
                if (Q5) {
                    a[r] |= ((hl[r] >> (2 * j + nib)) & 0x01010101) << 4;
                    a[r + 2] |= ((hh[r] >> (2 * j + nib)) & 0x01010101) << 4;
                }
            }
            int c[4] = {0, 0, 0, 0}, s[4] = {0, 0, 0, 0};
            mma32(c, a[0], a[1], a[2], a[3], x.b[k][0], x.b[k][1]);
            mma32(s, 0x01010101, 0x01010101, 0x01010101, 0x01010101, x.b[k][0], x.b[k][1]);
            const float2 d = x.d[k];
            bd[0] += d.x * (float) (c[0] * sc[0][k]);
            bd[1] += d.y * (float) (c[1] * sc[0][k]);
            bd[2] += d.x * (float) (c[2] * sc[1][k]);
            bd[3] += d.y * (float) (c[3] * sc[1][k]);
            bm[0] += d.x * (float) (s[0] * mn[0][k]);
            bm[1] += d.y * (float) (s[1] * mn[0][k]);
            bm[2] += d.x * (float) (s[2] * mn[1][k]);
            bm[3] += d.y * (float) (s[3] * mn[1][k]);
        }
        acc[0] += dd[0] * bd[0] - dm[0] * bm[0];
        acc[1] += dd[0] * bd[1] - dm[0] * bm[1];
        acc[2] += dd[1] * bd[2] - dm[1] * bm[2];
        acc[3] += dd[1] * bd[3] - dm[1] * bm[3];
    }
};

// ---------------------------------------------------------------- IQ4_XS: 136 bytes a 256 values
// d (half), scales_h (u16), scales_l[4], qs[128]: sub-block ib of 32 (q8_1 block 8b + ib), values 32ib + l from
// qs[16ib + l % 16], the low nibble below 16 and the high one above, through the IQ4 codebook; its 6-bit scale - 32.
// A stage holds 2 blocks; unit u: block u >> 1's sub-blocks 4(u & 1) .. + 3.
struct IQ4XS {
    static constexpr int VALUES = 256, BLOCK = 136, SB = 2, UPT = 4, NK = 4;
    static constexpr int PITCH = 272;   // 68 words (4 mod 32)
    __device__ __forceinline__ static int kb0(int s, int u) { return 16 * s + 8 * (u >> 1) + 4 * (u & 1); }
    __device__ __forceinline__ static void unit(const uint8_t* r0, const uint8_t* r1, int u, int t, const Pre<NK>& x,
                                                float (&acc)[4]) {
        const uint8_t* p[2] = {r0 + 136 * (u >> 1), r1 + 136 * (u >> 1)};
        const int ib0 = 4 * (u & 1);
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(kIq4nlValues);
        const uint32_t tb[4] = {t32[0], t32[1], t32[2], t32[3]};
        int2 v[2][4];
        int ls[2][4];
        float dw[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int w0 = rd<true>(p[r]), w1 = rd<true>(p[r] + 4);   // d, scales_h; scales_l
            dw[r] = half_lo(w0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ib = ib0 + k;
                v[r][k] = iq4_lookup(rd<true>(p[r] + 8 + 16 * ib + 4 * t), tb);
                ls[r][k] = (((w1 >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0x0f) | (((w0 >> (16 + 2 * ib)) & 3) << 4);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c[4] = {0, 0, 0, 0};
            mma32(c, v[0][k].x, v[1][k].x, v[0][k].y, v[1][k].y, x.b[k][0], x.b[k][1]);
            const float2 d = x.d[k];
            acc[0] += (dw[0] * d.x) * (float) (c[0] * (ls[0][k] - 32));
            acc[1] += (dw[0] * d.y) * (float) (c[1] * (ls[0][k] - 32));
            acc[2] += (dw[1] * d.x) * (float) (c[2] * (ls[1][k] - 32));
            acc[3] += (dw[1] * d.y) * (float) (c[3] * (ls[1][k] - 32));
        }
    }
};

// ---------------------------------------------------------------- Q8_0: 34 bytes a 32 values
// d (half), qs[32]. A stage holds UPT * NK blocks (a multiple of 8: its bytes a multiple of 16, so a row's stages all
// start at the row's own 16-byte offset); unit u: NK blocks, one m16n8k32 each. Block j's codes start 34 j + 2 bytes
// in: at a word for odd j, two bytes past one for even j; its scale is the low half of the word at 34 j (even j) or
// the high half of the word two bytes before (odd j). Stages of 24 blocks, 4 warps of 6 (the
// fastest of three layouts on the RTX 3090, within 3% of the best on the RTX 5070 Ti).
struct Q80 {
    static constexpr int VALUES = kQ8Values, BLOCK = kQ8_0Bytes, UPT = 4, NK = 6, SB = UPT * NK, PITCH = 848;
    static_assert(NK % 2 == 0 && SB % 8 == 0, "whole words");
    __device__ __forceinline__ static int kb0(int s, int u) { return SB * s + NK * u; }
    __device__ __forceinline__ static void unit(const uint8_t* r0, const uint8_t* r1, int u, int t, const Pre<NK>& x,
                                                float (&acc)[4]) {
        const uint8_t* p[2] = {r0 + BLOCK * NK * u, r1 + BLOCK * NK * u};
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            int a[2][2];
            float dw[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint8_t* b = p[r] + BLOCK * k;
                if (k & 1) {
                    a[r][0] = rd<true>(b + 2 + 4 * t);
                    a[r][1] = rd<true>(b + 18 + 4 * t);
                    dw[r] = half_hi(rd<true>(b - 2));
                } else {
                    a[r][0] = rd<false>(b + 2 + 4 * t);
                    a[r][1] = rd<false>(b + 18 + 4 * t);
                    dw[r] = half_lo(rd<true>(b));
                }
            }
            int c[4] = {0, 0, 0, 0};
            mma32(c, a[0][0], a[1][0], a[0][1], a[1][1], x.b[k][0], x.b[k][1]);
            const float2 d = x.d[k];
            acc[0] += (dw[0] * d.x) * (float) c[0];
            acc[1] += (dw[0] * d.y) * (float) c[1];
            acc[2] += (dw[1] * d.x) * (float) c[2];
            acc[3] += (dw[1] * d.y) * (float) c[3];
        }
    }
};

// TM tiles of 16 rows a CTA, F::UPT warps a tile (a unit each a stage), ST stages in flight: block `block`'s rows
template <class F, int TM, int ST>
__device__ __forceinline__ void mma_rows(const uint8_t* __restrict__ w, const Acts& acts, float* __restrict__ y,
                                         int n_in, int n_out, int ncols, int block) {
    constexpr int UPT = F::UPT, W = UPT * TM, ROWS = 16 * TM, PITCH = F::PITCH, BYTES = F::SB * F::BLOCK;
    constexpr int CH = PITCH / 16, NCP = (ROWS * CH + W * 32 - 1) / (W * 32);
    extern __shared__ __align__(16) uint8_t smem[];
    float* red = reinterpret_cast<float*>(smem + ST * ROWS * PITCH);   // [W][16][8]
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int tile = warp % TM, u = warp / TM;
    const int row0 = block * ROWS;
    const size_t row_bytes = (size_t) n_in / F::VALUES * F::BLOCK;
    const int stages = n_in / (F::SB * F::VALUES);
    const uint8_t* end = w + row_bytes * (size_t) n_out;
    // this thread's copies of a stage: rows and chunks fixed, the stage's offset added; the row's stage starts
    // (row + offset) & 15 bytes into its copy, chunk c covering its copy's bytes [16c, 16c + 16)
    uintptr_t rowa[NCP];
    unsigned dst[NCP];
    int ch[NCP];
    const unsigned wb0 = (unsigned) __cvta_generic_to_shared(smem);
#pragma unroll
    for (int k = 0; k < NCP; ++k) {
        const int i = (int) threadIdx.x + k * W * 32, r = i / CH, c = i - r * CH;
        rowa[k] = (uintptr_t) (w + (size_t) min(row0 + r, n_out - 1) * row_bytes);
        dst[k] = wb0 + r * PITCH + 16 * c;
        ch[k] = i < ROWS * CH ? 16 * c : 1 << 30;   // past the rows: never copied
    }
    auto issue = [&](int s) {
        if (s < stages) {
            const size_t off = (size_t) s * BYTES;
            const unsigned sb = (s % ST) * ROWS * PITCH;
#pragma unroll
            for (int k = 0; k < NCP; ++k) {
                const uintptr_t a = rowa[k] + off;
                if (ch[k] < (int) ((a & 15) + BYTES)) {
                    const uint8_t* src = reinterpret_cast<const uint8_t*>((a & ~(uintptr_t) 15) + ch[k]);
                    if (src + 16 <= end) {
                        cp16(dst[k] + sb, src);
                    } else {   // the matrix's last row: its words, not past its end
                        for (int o = 0; o < 16 && src + o < end; o += 4) cp4(dst[k] + sb + o, src + o);
                    }
                }
            }
        }
        cp_commit();   // an empty group past the last stage keeps the wait count fixed
    };
    const uintptr_t rp0 = (uintptr_t) (w + (size_t) min(row0 + 16 * tile + g, n_out - 1) * row_bytes);
    const uintptr_t rp1 = (uintptr_t) (w + (size_t) min(row0 + 16 * tile + g + 8, n_out - 1) * row_bytes);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(s);
    Pre<F::NK> pf;
    pf.load(acts, F::kb0(0, u), t, g);
    for (int s = 0; s < stages; ++s) {
        issue(s + ST - 1);
        const Pre<F::NK> cur = pf;
        if (s + 1 < stages) pf.load(acts, F::kb0(s + 1, u), t, g);
        cp_wait<ST - 1>();
        __syncthreads();
        const uint8_t* b = smem + (s % ST) * ROWS * PITCH + 16 * tile * PITCH;
        F::unit(b + g * PITCH + (int) ((rp0 + (size_t) s * BYTES) & 15),
                b + (g + 8) * PITCH + (int) ((rp1 + (size_t) s * BYTES) & 15), u, t, cur, acc);
        __syncthreads();
    }
    // each tile's warps' partial sums, added in warp order
    float* rw = red + warp * 128;
    rw[g * 8 + 2 * t] = acc[0];
    rw[g * 8 + 2 * t + 1] = acc[1];
    rw[(g + 8) * 8 + 2 * t] = acc[2];
    rw[(g + 8) * 8 + 2 * t + 1] = acc[3];
    __syncthreads();
    for (int i = (int) threadIdx.x; i < TM * 128; i += W * 32) {
        const int tl = i >> 7, r = (i >> 3) & 15, c = i & 7;
        float sum = red[tl * 128 + r * 8 + c];
#pragma unroll
        for (int k = 1; k < UPT; ++k) sum += red[(k * TM + tl) * 128 + r * 8 + c];
        const int row = row0 + 16 * tl + r;
        if (c < ncols && row < n_out) y[(size_t) c * n_out + row] = sum;
    }
}
template <class F, int TM, int ST>
__launch_bounds__(TM* F::UPT * 32) __global__ void
native_mma_kernel(const uint8_t* __restrict__ w, Acts acts, float* __restrict__ y, int n_in, int n_out, int ncols) {
    mma_rows<F, TM, ST>(w, acts, y, n_in, n_out, ncols, (int) blockIdx.x);
}
// The 1-tile, 2-stage kernel with its registers held to what lets an SM run kSmCtas CTAs (sm_86's code takes that
// unasked, sm_120's took 4 an SM), for a launch where that saves a wave (held_pays)
constexpr int kSmCtas = 5;
template <class F>
__launch_bounds__(F::UPT * 32, kSmCtas) __global__ void native_mma_held_kernel(const uint8_t* __restrict__ w, Acts acts,
                                                                               float* __restrict__ y, int n_in,
                                                                               int n_out, int ncols) {
    mma_rows<F, 1, 2>(w, acts, y, n_in, n_out, ncols, (int) blockIdx.x);
}
// several matrices of one n_in: job blockIdx.y, its tiles up to its rows
struct Jobs {
    const uint8_t* w[kMmaJobs];
    Acts a[kMmaJobs];
    float* y[kMmaJobs];
    int n_out[kMmaJobs];
};
template <class F, int TM, int ST>
__launch_bounds__(TM* F::UPT * 32) __global__ void native_mma_jobs_kernel(Jobs j, int n_in, int ncols) {
    const int k = (int) blockIdx.y;
    if ((int) blockIdx.x * 16 * TM >= j.n_out[k]) return;
    mma_rows<F, TM, ST>(j.w[k], j.a[k], j.y[k], n_in, j.n_out[k], ncols, (int) blockIdx.x);
}

// The dynamic shared memory of TM tiles in ST stages: within the default 48 KB, no opt-in attribute to set
template <class F, int TM, int ST> constexpr int smem_of() {
    constexpr int bytes = ST * 16 * TM * F::PITCH + F::UPT * TM * 512;
    static_assert(bytes <= 48 * 1024, "within the default dynamic shared memory");
    return bytes;
}

// The current card's SMs and the CTAs an SM holds of F's 1-tile, 2-stage kernel and its held one (per device: a split
// runs these on two)
struct Fit {
    int own = 0, held = 0;   // the CTAs the card runs at once of the 1-tile, 2-stage kernel and of the held one
    bool operator==(const Fit& o) const { return own == o.own && held == o.held; }
};
template <class F> Fit fit_of() {
    static PerDevice<Fit> of_device;
    return of_device.get("native_mma", [](int) {
        constexpr int smem = smem_of<F, 1, 2>();
        int own = 0, held = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&own, native_mma_kernel<F, 1, 2>, F::UPT * 32, smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&held, native_mma_held_kernel<F>, F::UPT * 32, smem) !=
                cudaSuccess) {
            (void) cudaGetLastError();
            return Fit{};   // (not kept: asked again the next time)
        }
        const int sms = device_sms("native_mma");
        return Fit{own * sms, held * sms};
    });
}
// Whether `ctas` CTAs of F's 1-tile, 2-stage kernel run held in at most two thirds of its own waves: there the held one
// is sooner (320 CTAs on a card of 70 SMs at 4 an SM, 2 waves to 1, ~15%; Q5_K's 768-800 on 82 SMs, 3 to 2, 4-14%),
// where it saves one of 4-6 from 3% sooner to 8% later, so the compiler's own allocation
template <class F> bool held_pays(int ctas) {
    const Fit f = fit_of<F>();
    if (f.own <= 0 || f.held <= f.own) return false;
    return 3 * ((ctas + f.held - 1) / f.held) <= 2 * ((ctas + f.own - 1) / f.own);
}

template <class F, int TM, int ST>
void launch(const void* w, const Acts& a, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    constexpr int smem = smem_of<F, TM, ST>();
    const int ctas = (n_out + 16 * TM - 1) / (16 * TM);
    if constexpr (TM == 1 && ST == 2) {
        if (held_pays<F>(ctas)) {
            native_mma_held_kernel<F>
                <<<(unsigned) ctas, F::UPT * 32, smem, s>>>(static_cast<const uint8_t*>(w), a, y, n_in, n_out, ncols);
            return;
        }
    }
    native_mma_kernel<F, TM, ST>
        <<<(unsigned) ctas, TM * F::UPT * 32, smem, s>>>(static_cast<const uint8_t*>(w), a, y, n_in, n_out, ncols);
}

// Where the tensor cores are the faster on the RTX 3090 (timed against native_mmvq_il's kernels and
// MMQ, every format and shape of the two model files at 1-8 tokens): by format and rows (the first class a matrix
// reaches), from n0 tokens, with tm tiles a CTA and st stages in flight. The heads' class also on the RTX 5070 Ti.
// Not Q8_0 (UD-Q4_K_XL's): faster alone from 5 tokens, but its shorter dense chain and head took time from the
// adaptive tiers' copies, and that model's CPU-bound rounds were 0.3-1.3% longer.
struct Rule {
    int type, min_out, n0, tm, st;
};
constexpr int kQ6K = GgmlType::Q6_K, kQ5K = GgmlType::Q5_K, kQ4K = GgmlType::Q4_K, kIQ4XS = GgmlType::IQ4_XS;
// clang-format off
constexpr Rule kRules[] = {
    {kQ6K, 65536, 2, 2, 2}, {kQ6K, 12288, 2, 1, 2}, {kQ6K, 8192, 2, 2, 2}, {kQ6K, 4096, 2, 1, 2},
    {kQ6K, 2048, 2, 1, 3},
    {kQ5K, 12288, 6, 1, 2}, {kQ5K, 8192, 5, 2, 2}, {kQ5K, 4096, 6, 1, 3}, {kQ5K, 2048, 6, 1, 2},
    {kQ4K, 12288, 5, 1, 2}, {kQ4K, 8192, 5, 2, 2}, {kQ4K, 4096, 5, 1, 3}, {kQ4K, 2048, 6, 1, 2},
    {kIQ4XS, 12288, 6, 1, 2}, {kIQ4XS, 8192, 5, 1, 2}, {kIQ4XS, 4096, 6, 1, 3},
};
// clang-format on

// Whether a rule of `type` takes tm tiles a CTA and (at one tile) st stages: the kernels compiled for the type
constexpr bool has_rule(int type, int tm, int st) {
    for (const Rule& e : kRules)
        if (e.type == type && e.tm == tm && (tm == 2 || e.st == st)) return true;
    return false;
}

template <class F, int TYPE>
bool run(const Rule& r, const void* w, const Acts& a, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (n_in % (F::SB * F::VALUES) != 0) return false;
    // stages from 16-byte boundaries: Q6_K's rows of 4-byte multiples (their blocks' parity in rd<AL>), the others'
    // rows and stages of 16-byte multiples
    const size_t row_bytes = (size_t) n_in / F::VALUES * F::BLOCK;
    const unsigned al = std::is_same_v<F, Q6K> ? 4u : 16u;
    if ((uintptr_t) w % al != 0 || row_bytes % al != 0) return false;
    if (r.tm == 2) {
        if constexpr (has_rule(TYPE, 2, 2)) launch<F, 2, 2>(w, a, y, n_in, n_out, ncols, s);
    } else if (r.st == 3) {
        if constexpr (has_rule(TYPE, 1, 3)) launch<F, 1, 3>(w, a, y, n_in, n_out, ncols, s);
    } else if constexpr (has_rule(TYPE, 1, 2)) {
        launch<F, 1, 2>(w, a, y, n_in, n_out, ncols, s);
    }
    return true;
}

// An error the launch left (no code for the card, a fault before it): thrown, under the entry point's name
void check_launch(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("%s launch: %s", fn, cudaGetErrorString(e));
}

}   // namespace

bool native_mma(int ggml_type, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols,
                void* stream) {
    if (stream == nullptr) refuse("native_mma: an explicit non-null CUDA stream");
    if (ncols < 2 || ncols > kMmvqMaxCols || weights == nullptr || y == nullptr || !span_ok({x_il, 0, kQ81IlAlign}))
        return false;
    const Rule* r = nullptr;
    for (const Rule& e : kRules)
        if (e.type == ggml_type && n_out >= e.min_out) {
            r = &e;
            break;
        }
    if (r == nullptr || ncols < r->n0) return false;
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const Acts a{parts.bm, parts.d, native_q8_1_il_cp(ncols)};
    const auto s = static_cast<cudaStream_t>(stream);
    bool launched = false;
    switch (ggml_type) {
        case GgmlType::Q6_K: launched = run<Q6K, kQ6K>(*r, weights, a, y, n_in, n_out, ncols, s); break;
        case GgmlType::Q5_K: launched = run<QK<true>, kQ5K>(*r, weights, a, y, n_in, n_out, ncols, s); break;
        case GgmlType::Q4_K: launched = run<QK<false>, kQ4K>(*r, weights, a, y, n_in, n_out, ncols, s); break;
        case GgmlType::IQ4_XS: launched = run<IQ4XS, kIQ4XS>(*r, weights, a, y, n_in, n_out, ncols, s); break;
        default: break;
    }
    if (launched) check_launch("native_mma");
    return launched;
}

bool native_mma_q8_0(const MmaJob* jobs, int n_jobs, int n_in, int ncols, void* stream) {
    constexpr int TM = 1, ST = 2, smem = smem_of<Q80, TM, ST>();
    if (stream == nullptr) refuse("native_mma_q8_0: an explicit non-null CUDA stream");
    if (jobs == nullptr || ncols < 2 || ncols > kMmvqMaxCols || n_jobs < 1 || n_jobs > kMmaJobs || n_in <= 0 ||
        n_in % (Q80::SB * Q80::VALUES) != 0)
        return false;
    Jobs j{};
    int most = 0;
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].weights == nullptr || !span_ok({jobs[i].x_il, 0, kQ81IlAlign}) || jobs[i].y == nullptr ||
            jobs[i].n_out <= 0 || (uintptr_t) jobs[i].weights % 16 != 0)
            return false;
        const Q81IlParts parts = q8_1_il_parts(jobs[i].x_il, n_in, ncols);
        j.w[i] = static_cast<const uint8_t*>(jobs[i].weights);
        j.a[i] = Acts{parts.bm, parts.d, native_q8_1_il_cp(ncols)};
        j.y[i] = jobs[i].y;
        j.n_out[i] = jobs[i].n_out;
        most = most > jobs[i].n_out ? most : jobs[i].n_out;
    }
    native_mma_jobs_kernel<Q80, TM, ST>
        <<<dim3((unsigned) ((most + 16 * TM - 1) / (16 * TM)), (unsigned) n_jobs), TM * Q80::UPT * 32, smem,
           static_cast<cudaStream_t>(stream)>>>(j, n_in, ncols);
    check_launch("native_mma_q8_0");
    return true;
}

}   // namespace lamina::kernels
