// include/lamina/kernels/f16_bits.hpp - the fp16 conversions, written out, as bits.
//
// WHY WRITTEN OUT.  One conversion for the host and the device: plain C++ translation units (the host's loaders, the
// artifact's dequantizers, the parity tests' references) have no `__float2half`, and F16C is an x86 extension, so the
// kernels and the host take the same integer code from here, the same bits on both (f16_bits_test: against the CPU's
// F16C over every fp16 and every f32 pattern; on the device `__float2half_rn` rounds alike, NaN payloads aside) - but
// the CPU kernels built for one ISA keep copies with internal linkage (src/kernels/cpu/f16c.hpp's F16C conversion in
// the AVX2 and AVX-512 files, tq_states.hpp's written-out one in the trellis files, the baseline scalar one among
// them): an inline function such a file emits is compiled for its ISA, and the linker keeps one copy for every caller
// (gguf_loader.cpp calls f32_from_f16 out of line), so a shared one could run AVX-512 code on any CPU.
//
// The rounding is ROUND-TO-NEAREST-EVEN, which is what numpy's `.astype(np.float16)` does and what IEEE-754
// specifies for the default mode.  The three interesting regimes are all handled explicitly and all three are
// covered by the test's oracle vectors:
//
//   * normal      - exponent fits, mantissa is rounded from 13 surviving bits with a sticky remainder
//   * subnormal    - the implicit 1 is restored and the result is shifted right, so the rounding point MOVES
//   * overflow     - exp >= 31 saturates to inf (0x7C00) and keeps the sign; a NaN input stays a NaN
//
// `f32_from_f16` deliberately does NOT round: it is used to compare against a reference that holds the same
// bits, so it only has to be exact.
#pragma once

#include <cstdint>
#include <cstring>

namespace lamina::kernels {
constexpr float kHalfMax = 65504.0f;        ///< the largest finite half
constexpr float kF16MinNormal = 0x1p-14f;   ///< the smallest normal half (6.103515625e-5)
}   // namespace lamina::kernels

#if defined(__CUDACC__)
#define LAMINA_HD __host__ __device__
#else
#define LAMINA_HD
#endif

namespace lamina::kernels {

/// Round-to-nearest-even f32 -> fp16, returned as raw bits.
LAMINA_HD inline uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    // TWO different things reach here and they must not be conflated: an f32 inf/NaN (raw exponent 255) stays
    // an inf/NaN, and a FINITE value too large for fp16 (1e30) SATURATES TO INF.  The private copies
    // this one replaced (quantize_act.cu's, shared_expert.cu's) tested `if (exp >= 31) return sign | 0x7C00 | (man ?
    // 0x200 : 0)` and therefore returned a NaN for every overflowing finite value - which their own fixtures could
    // not see, because all of their values were O(1).  A numpy oracle caught it here on the first run (1e30,
    // 65536, 1e45: numpy says inf, the conflated test said NaN).
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf, or a quiet/NaN
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);                               // finite overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;   // underflows to a signed zero
        man |= 0x800000u;                        // restore the implicit 1
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;   // the carry may bump the exponent
    return h;
}

/// Exact fp16 bits -> f32.  No rounding, no exceptions: every one of the 65,536 inputs maps to a value f32
/// represents exactly, including the subnormals (which is why the `ex == 0` case cannot be skipped).
LAMINA_HD inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        // Subnormal or zero.  The value is `man * 2^-24`, so after `s` left shifts the leading 1 reaches bit
        // 10 and the value is `(1 + frac) * 2^(-14-s)`: the f32 exponent field is 113 - s and `frac` is the low
        // ten bits.  Flushing these to zero would map 0x0001 to 0.0 instead of 2^-24, a 100% relative error on any
        // KL-quant scale that lands here.
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++s;
            }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

}   // namespace lamina::kernels
