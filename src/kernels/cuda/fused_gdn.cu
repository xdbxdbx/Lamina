// src/kernels/cuda/fused_gdn.cu - see include/lamina/kernels/fused_gdn.hpp.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/gdn_norm.cuh"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

namespace lamina::kernels {
namespace {

constexpr int S = 128;   // state size (rows = cols = 128)
static_assert(S == lamina::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;         // row groups
constexpr int RPG = S / RG;   // 32 rows per thread

// The step for T tokens in one launch: a block a V head (128 columns x 4 row groups, state [row][head][col]: a row's
// 128 columns one contiguous load), each thread its column's 32 state rows of its group in registers across the
// tokens.  Token t's q, k and v at q / k / v + t * stride (h_k, h_k and h_v heads of 128), its gate and beta at
// t * h_v + head, its z and y at t * h_v * 128.  y null: no outputs (a commit's replay); write false: the state is not
// written back (a verify window's).  With state_tab, grid y is a group of rows on its own state
// (state_tab[slot_rows[g]]), from row grow0[g] (else g), gcnt[g] of them (else T).  SILU: the output gate SiLU(z)
// (the qwen35 path's models) instead of sigmoid(z) (Flash-Next).
template <bool SILU>
__global__ void __launch_bounds__(S* RG)
gdn_seq_kernel(float* state, const float* q, const float* k, const float* v, int64_t stride, const float* gate,
               const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
               bool write, float* const* state_tab, const int32_t* slot_rows, const int32_t* grow0,
               const int32_t* gcnt) {
    if (state_tab) {
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        q += (size_t) r * stride;
        k += (size_t) r * stride;
        v += (size_t) r * stride;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        if (y) {
            y += (size_t) r * h_v * S;
            z += (size_t) r * h_v * S;
        }
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];   // row group 0's warps' sums of squares
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        if (tid < S) {
            sk[tid] = k[(size_t) t * stride + qh * S + tid];
            sq[tid] = q[(size_t) t * stride + qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (v[(size_t) t * stride + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f;
        if (rg == 0) {   // RMS over the head's 128 outputs: row group 0's four warps, threads 0..127
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            const float sq = warp_sum(oc * oc);
            if (col % 32 == 0) wsum[col / 32] = sq;
        }
        __syncthreads();
        if (rg == 0 && y != nullptr)
            y[(size_t) t * ZV + head * S + col] = gdn_gated_norm<SILU>(oc, wsum[0] + wsum[1] + wsum[2] + wsum[3], eps,
                                                                       gamma[col], z[(size_t) t * ZV + head * S + col]);
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

}   // namespace

void fused_gdn_seq(float* state, const float* q, const float* k, const float* v, int64_t stride, const float* gate,
                   const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
                   bool write, bool silu, void* stream, int groups, float* const* state_tab, const int32_t* slot_rows,
                   const int32_t* grow0, const int32_t* gcnt) {
    if ((!state && !state_tab) || (state_tab && !slot_rows) || (groups > 1 && !state_tab) || !q || !k || !v || !gate ||
        !beta || (y && (!z || !gamma)) || h_k <= 0 || h_v <= 0 || h_v % h_k || T < 0 || groups < 1) {
        refuse("fused_gdn_seq: invalid arguments");
    }
    const dim3 grid((unsigned) h_v, (unsigned) groups);
    if (silu)
        gdn_seq_kernel<true><<<grid, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, stride, gate, beta, z,
                                                                              gamma, eps, y, h_k, h_v, T, write,
                                                                              state_tab, slot_rows, grow0, gcnt);
    else
        gdn_seq_kernel<false><<<grid, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, stride, gate, beta, z,
                                                                               gamma, eps, y, h_k, h_v, T, write,
                                                                               state_tab, slot_rows, grow0, gcnt);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("fused_gdn_seq: %s", cudaGetErrorString(e));
    }
}

}   // namespace lamina::kernels
