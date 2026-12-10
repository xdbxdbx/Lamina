// src/kernels/cuda/kv_q4.cu - see include/lamina/kernels/kv_q4.hpp.
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/kv_q4.hpp"
#include "lamina/kernels/launch.hpp"

#include "fwht.cuh"

#include <cuda_runtime.h>

namespace lamina::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("kv_q4: %s: %s", what, cudaGetErrorString(e));
    }
}

// The cells' head size, the transform's (fwht256_warp): a lane's values, a block's code bytes (value j's and j + 16's
// a byte), a row's code bytes and blocks
constexpr int kHeadDim = 256, kLaneValues = kHeadDim / 32, kBlockBytes = KV_Q4_GROUP / 2, kCodeBytes = kHeadDim / 2,
              kBlocks = kHeadDim / KV_Q4_GROUP;
static_assert(KV_Q4_GROUP == 32 && kBlocks == kLaneValues, "a block is a register of every lane");

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim != kHeadDim) {
        refuse("kv_q4: %s: head_dim %lld must be %d (the transform's size)", what, (long long) s.head_dim, kHeadDim);
    }
    if (s.n_head_kv <= 0 || s.page_size <= 0) {
        refuse("kv_q4: %s: %lld KV heads, pages of %lld cells: both positive", what, (long long) s.n_head_kv,
               (long long) s.page_size);
    }
}

// One warp per (token, KV head, side): the head's 256 values (lane l: values l + 32 i) rotated, then block b - register
// b of every lane - quantized: its value of largest magnitude (on a tie the larger value, so every lane agrees) over
// -8 is the scale.  STEP: the position from the token's step record, else pos0 + token.
template <bool STEP>
__global__ void __launch_bounds__(32)
kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint16_t* __restrict__ k_q4s, uint8_t* __restrict__ v_q4,
                    uint16_t* __restrict__ v_q4s, const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                    int step_stride, int64_t pos0, const float* __restrict__ K, const float* __restrict__ V, int64_t ld,
                    int kv_heads, int page_size) {
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const bool is_v = blockIdx.z + (k_q4 == nullptr ? 1 : 0) == 1;
    const float* x = (is_v ? V : K) + (size_t) t * ld + (size_t) h * kHeadDim;
    float v[kLaneValues];
#pragma unroll
    for (int i = 0; i < kLaneValues; ++i) v[i] = x[32 * i + lane];
    fwht256_warp(v, lane);
    const long long pos = STEP ? (long long) __ldg(step + (size_t) t * step_stride + kStepPos) : (long long) (pos0 + t);
    const long long row = ((long long) table[pos / page_size] * kv_heads + h) * page_size + pos % page_size;
    uint8_t* codes = (is_v ? v_q4 : k_q4) + row * kCodeBytes;
    uint16_t* scales = (is_v ? v_q4s : k_q4s) + row * kBlocks;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        float a = fabsf(v[b]), m = v[b];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float a2 = __shfl_xor_sync(0xffffffffu, a, o), m2 = __shfl_xor_sync(0xffffffffu, m, o);
            if (a2 > a || (a2 == a && m2 > m)) {
                a = a2;
                m = m2;
            }
        }
        const uint16_t db = f16_from_f32(m / -8.0f);
        const float d = f32_from_f16(db);   // quantized against the STORED scale
        int q = 8;
        if (d != 0.0f) q = min(15, max(0, __float2int_rn(v[b] / d) + 8));
        const int hi = __shfl_down_sync(0xffffffffu, q, kBlockBytes);
        if (lane < kBlockBytes) codes[kBlockBytes * b + lane] = (uint8_t) (q | (hi << 4));
        if (lane == 0) scales[b] = db;
    }
}

}   // namespace

void kv_append_q4_steps(uint8_t* k_q4, uint16_t* k_q4s, uint8_t* v_q4, uint16_t* v_q4s, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int n_tok,
                        const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q4_steps");
    const unsigned sides = (k_q4 != nullptr ? 1u : 0u) + (v_q4 != nullptr ? 1u : 0u);
    if (n_tok < 1 || sides == 0) return;
    const dim3 grid((unsigned) n_tok, (unsigned) s.n_head_kv, sides);
    kv_append_q4_kernel<true>
        <<<grid, 32, 0, (cudaStream_t) stream>>>(k_q4, k_q4s, v_q4, v_q4s, page_table, step, step_stride, 0, kcur, vcur,
                                                 s.n_head_kv * s.head_dim, (int) s.n_head_kv, (int) s.page_size);
    check("kv_append_q4_steps launch");
}

void kv_append_q4_rows(uint8_t* k_q4, uint16_t* k_q4s, uint8_t* v_q4, uint16_t* v_q4s, const int32_t* page_table,
                       int64_t pos0, int64_t T, const float* K, const float* V, int64_t ld, const QsaShapes& s,
                       void* stream) {
    validate(s, "kv_append_q4_rows");
    // positions are 32-bit, as the step records'
    if (pos0 < 0 || T > INT32_MAX - pos0) {
        refuse("kv_q4: kv_append_q4_rows: %lld cells from position %lld", (long long) T, (long long) pos0);
    }
    const unsigned sides = (k_q4 != nullptr ? 1u : 0u) + (v_q4 != nullptr ? 1u : 0u);
    if (T < 1 || sides == 0) return;
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, sides);
    kv_append_q4_kernel<false><<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, k_q4s, v_q4, v_q4s, page_table, nullptr, 0, pos0, K, V, ld, (int) s.n_head_kv, (int) s.page_size);
    check("kv_append_q4_rows launch");
}

}   // namespace lamina::kernels
