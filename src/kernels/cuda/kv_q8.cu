// src/kernels/cuda/kv_q8.cu - see include/lamina/kernels/kv_q8.hpp.
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace lamina::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("kv_q8: %s: %s", what, cudaGetErrorString(e));
    }
}

// The cells' head size, the INT8 attention's (qsa_decode_attn.cu takes no other): compiled in, the appends' addressing
// runs the prompt's cells 21% faster than at a run-time size
constexpr int kHeadDim = 256, kGroups = kHeadDim / KV_Q8_GROUP;

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim != kHeadDim) {
        refuse("kv_q8: %s: head_dim %lld must be %d (the INT8 attention's)", what, (long long) s.head_dim, kHeadDim);
    }
    if (s.n_head_kv <= 0 || s.page_size <= 0) {
        refuse("kv_q8: %s: %lld KV heads, pages of %lld cells: both positive", what, (long long) s.n_head_kv,
               (long long) s.page_size);
    }
}

// One block = one 64-value group (blockIdx.z, halved when both sides are appended) of KV head blockIdx.y of token
// blockIdx.x's K or V (blockIdx.z's low bit then, else the side given); 64 threads, one value each.  STEP: the position
// from the token's step record, else pos0 + token.  The cell's row first: its table read overlaps the group's maximum.
template <bool STEP>
__global__ void kv_append_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q, uint16_t* __restrict__ k_scale,
                                    uint16_t* __restrict__ v_scale, const int32_t* __restrict__ table,
                                    const int32_t* __restrict__ step, int step_stride, int pos0,
                                    const float* __restrict__ K, const float* __restrict__ V, int64_t ld,
                                    int page_size) {
    const int tok = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const bool both = k_q != nullptr && v_q != nullptr;
    const int g = both ? blockIdx.z >> 1 : blockIdx.z;
    const bool is_v = both ? (blockIdx.z & 1) != 0 : k_q == nullptr;
    const int pos = STEP ? __ldg(step + (size_t) tok * step_stride + kStepPos) : pos0 + tok;
    const float x = (is_v ? V : K)[(size_t) tok * ld + h * kHeadDim + g * KV_Q8_GROUP + t];
    const long long row = ((long long) table[pos / page_size] * gridDim.y + h) * page_size + pos % page_size;
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    a = warp_max(a);
    __shared__ float wmax[2];
    if ((t & 31) == 0) wmax[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wmax[0], wmax[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);   // quantize against the STORED scale
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    (is_v ? v_q : k_q)[row * kHeadDim + g * KV_Q8_GROUP + t] = (int8_t) q;
    if (t == 0) (is_v ? v_scale : k_scale)[row * kGroups + g] = sbits;
}

// the launch of n tokens' cells, K, V or both as given
template <bool STEP>
void launch(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
            const int32_t* step, int step_stride, int pos0, int64_t n, const float* K, const float* V, int64_t ld,
            const QsaShapes& s, void* stream) {
    const unsigned sides = (k_q != nullptr ? 1u : 0u) + (v_q != nullptr ? 1u : 0u);
    if (n < 1 || sides == 0) return;
    const dim3 grid((unsigned) n, (unsigned) s.n_head_kv, sides * kGroups);
    kv_append_q8_kernel<STEP><<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, step_stride, pos0, K, V, ld, (int) s.page_size);
}

}   // namespace

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int n_tok,
                        const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q8_steps");
    launch<true>(k_q, v_q, k_scale, v_scale, page_table, step, step_stride, 0, n_tok, kcur, vcur,
                 s.n_head_kv * s.head_dim, s, stream);
    check("kv_append_q8_steps launch");
}

void kv_append_q8_rows(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       int64_t pos0, int64_t T, const float* K, const float* V, int64_t ld, const QsaShapes& s,
                       void* stream) {
    validate(s, "kv_append_q8_rows");
    // positions are 32-bit, as the step records'
    if (pos0 < 0 || T > INT32_MAX - pos0) {
        refuse("kv_q8: kv_append_q8_rows: %lld cells from position %lld", (long long) T, (long long) pos0);
    }
    launch<false>(k_q, v_q, k_scale, v_scale, page_table, nullptr, 0, (int) pos0, T, K, V, ld, s, stream);
    check("kv_append_q8_rows launch");
}

}   // namespace lamina::kernels
