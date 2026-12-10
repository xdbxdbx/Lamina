// src/kernels/cuda/dequant_f16.cu - see include/lamina/kernels/dequant_f16.hpp.  The values: dequant8.cuh's.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dequant_f16.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/per_device.cuh"

#include "dequant8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace lamina::kernels {
namespace {

__device__ __forceinline__ void put(uint16_t* o, int i, float v) { o[i] = __half_as_ushort(__float2half_rn(v)); }

// a thread a 32-value group: its four pieces in turn, a value at a time
template <int TYPE>
__global__ void dequant_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                               int64_t groups_per_row, uint16_t* __restrict__ out) {
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * groups_per_row) return;
    const int64_t r = g / groups_per_row, gi = g % groups_per_row;
    const uint8_t* row = blocks + (row0 + r) * row_bytes;
#pragma unroll
    for (int piece = 0; piece < 4; ++piece) {
        float v[8];
        dequant8<TYPE>(row, (int) gi, piece, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) put(out + g * 32, 8 * piece + k, v[k]);
    }
}

// ---- the wide kernels: a thread per 8 values ------------------------------------------------------------------------
// dequant_kernel's thread writes its 32-value group's two-byte values one by one, 64 bytes from its neighbour's.  Here
// a thread takes one piece of 8 and writes it in one 16-byte store, so a warp writes 512 consecutive bytes; the values
// are the same.  Q8_0 always (a thread per block wrote 2-byte values 64 bytes apart: ~110 GB/s, a quarter of a prompt
// projection's time); Q4_K, Q5_K, Q6_K and IQ4_XS on compute capability 8.6, where it was measured faster (an RTX
// 3060's and an A4000's short prompts' first token 12-17% sooner); elsewhere as fast (an RTX 5070 Ti's IQ3_S prompt
// the same either way); LAMINA_DEQUANT_WIDE=0 / =1 turns them off / on for every card.
template <int TYPE>
__global__ void dequant_wide_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, uint32_t rows,
                                    uint32_t groups_per_row, uint16_t* __restrict__ out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;   // launch(): 4 * rows * groups_per_row < 2^31
    const uint32_t g = i >> 2, r = g / groups_per_row, gi = g - r * groups_per_row;
    if (r >= rows) return;
    const int piece = (int) (i & 3);
    float v[8];
    dequant8<TYPE>(blocks + (row0 + (int64_t) r) * row_bytes, (int) gi, piece, v);
    __align__(16) uint16_t h[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) put(h, k, v[k]);
    *(uint4*) (out + (int64_t) g * 32 + 8 * piece) = *(const uint4*) h;
}
// the formats with a wide kernel
constexpr bool wide_type(int type) {
    return type == GgmlType::Q8_0 || type == GgmlType::Q4_K || type == GgmlType::Q5_K || type == GgmlType::Q6_K ||
           type == GgmlType::IQ4_XS;
}
bool dequant_wide_on() {
    static const int env = [] {
        const char* v = std::getenv("LAMINA_DEQUANT_WIDE");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_cc("dequant_f16") == kCcRtx30;
}

// f(std::integral_constant<int, type>) for the formats this file widens; false for another
template <class F> bool with_type(int type, F&& f) {
    switch (type) {
        case GgmlType::Q2_0: f(std::integral_constant<int, GgmlType::Q2_0>{}); return true;
        case GgmlType::Q4_0: f(std::integral_constant<int, GgmlType::Q4_0>{}); return true;
        case GgmlType::Q5_0: f(std::integral_constant<int, GgmlType::Q5_0>{}); return true;
        case GgmlType::Q8_0: f(std::integral_constant<int, GgmlType::Q8_0>{}); return true;
        case GgmlType::IQ4_NL: f(std::integral_constant<int, GgmlType::IQ4_NL>{}); return true;
        case GgmlType::Q3_K: f(std::integral_constant<int, GgmlType::Q3_K>{}); return true;
        case GgmlType::Q4_K: f(std::integral_constant<int, GgmlType::Q4_K>{}); return true;
        case GgmlType::Q5_K: f(std::integral_constant<int, GgmlType::Q5_K>{}); return true;
        case GgmlType::Q6_K: f(std::integral_constant<int, GgmlType::Q6_K>{}); return true;
        case GgmlType::IQ4_XS: f(std::integral_constant<int, GgmlType::IQ4_XS>{}); return true;
        default: return false;
    }
}

void launch(int type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream) {
    int be = 0, bb = 0;
    if (!with_type(type,
                   [&](auto ty) {
                       be = Dq8Block<decltype(ty)::value>::values;
                       bb = Dq8Block<decltype(ty)::value>::bytes;
                   }) ||
        cols % be != 0 || rows <= 0) {
        refuse("dequant: unsupported type %d or shape %lld x %lld", type, (long long) rows, (long long) cols);
    }
    if ((reinterpret_cast<uintptr_t>(blocks) & 1) != 0) refuse("dequant: blocks at an odd address (GGUF's are even)");
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32, total = rows * gpr;
    // the wide kernels: 16-byte stores (a row of 256-value blocks is whole stores), 32-bit indices
    const bool wide = (reinterpret_cast<uintptr_t>(out) & 15) == 0 && 4 * total < (1ll << 31) &&
                      (type == GgmlType::Q8_0 || dequant_wide_on());
    const uint8_t* p = (const uint8_t*) blocks;
    cudaStream_t st = (cudaStream_t) stream;
    with_type(type, [&](auto ty) {
        constexpr int TY = decltype(ty)::value;
        if constexpr (wide_type(TY)) {
            if (wide) {
                dequant_wide_kernel<TY><<<(unsigned) ((4 * total + 255) / 256), 256, 0, st>>>(
                    p, row_bytes, row0, (uint32_t) rows, (uint32_t) gpr, out);
                return;
            }
        }
        dequant_kernel<TY><<<(unsigned) ((total + 255) / 256), 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out);
    });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("dequant launch: %s", cudaGetErrorString(e));
    }
}

}   // namespace

namespace {
// the i-quant formats (llama.cpp's dequantizers, iq_kernels.cu)
bool iq_only(int t) {
    return t == GgmlType::IQ2_XXS || t == GgmlType::IQ2_XS || t == GgmlType::IQ3_XXS || t == GgmlType::IQ3_S ||
           t == GgmlType::IQ2_S || t == GgmlType::IQ1_M;
}
}   // namespace

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch(ggml_type, blocks, row0, rows, cols, out, stream);
}

}   // namespace lamina::kernels
