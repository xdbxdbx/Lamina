// include/lamina/kernels/route.cuh - a sigmoid router's kernels the MoE paths share (Hy4-flash, NemoChonk): its F32
// logits, each row's picks and weights (llama.cpp's build_moe_ffn with sigmoid gating and a selection bias), and the
// picked experts' rows weighted and summed.  Each file's copy (an unnamed namespace) computes the same in either
// compile mode: the sigmoid is activation.cuh's sigmoid_fast, its instructions written out.
#pragma once

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/gemv_f32.cuh"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace lamina::kernels {
namespace {

constexpr int kRouteBlock = 256;   // k_route_w's block: a warp a row
constexpr int kRoutePer = 32;      // k_route_w's candidates a lane: n_expert <= 32 kRoutePer

/// The router of T rows, a warp a row (grid ceil(T / 8) of kRouteBlock, n_expert <= 32 kRoutePer, k <= 32): p =
/// sigmoid(logit); the top k of p + bias (`bias_on_logits`: of logit + bias; ties: the lower expert), k rounds of a
/// warp-wide pick, each lane holding n_expert / 32 of the candidates; their p normalized by their sum (clamped to
/// 2^-14 from below) when `norm`, then times `scale`, in pick order; a NaN score picked after every other
__global__ void __launch_bounds__(kRouteBlock) k_route_w(const float* logits, const float* bias, int n_expert, int k,
                                                         bool norm, float scale, int T, int32_t* ids, float* w,
                                                         bool bias_on_logits = false) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.x * (kRouteBlock / 32) + warp;
    if (t >= T) return;
    const float* lg = logits + (size_t) t * n_expert;
    constexpr int kPer = kRoutePer;
    float sel[kPer], prob[kPer];
    const int per = (n_expert + 31) / 32;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = lane + 32 * i;
        if (i < per && e < n_expert) {
            const float p = sigmoid_fast(lg[e]);
            prob[i] = p;
            // (a NaN score the lowest of all, not none: the picks stay experts; its weight carries the NaN on)
            const float v = (bias_on_logits ? lg[e] : p) + (bias ? bias[e] : 0.f);
            sel[i] = isnan(v) ? -FLT_MAX : v;
        } else {
            prob[i] = 0.f;
            sel[i] = -INFINITY;
        }
    }
    float sum = 0.f;
    int my_pick = -1;
    float my_p = 0.f;
    for (int j = 0; j < k; ++j) {
        // the lane's best (ties: the lower expert: its lower i)
        float v = -INFINITY;
        int bi = 0;
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (i < per && sel[i] > v) {
                v = sel[i];
                bi = i;
            }
        int id = lane + 32 * bi;
        if (v == -INFINITY) id = 0x7fffffff;
        warp_argmax(v, id);
        // the owner takes it out; its p to every lane (the sum in pick order)
        float pp = 0.f;
        if ((id & 31) == lane) {
            const int i = id >> 5;
#pragma unroll
            for (int q = 0; q < kPer; ++q)
                if (q == i) {
                    pp = prob[q];
                    sel[q] = -INFINITY;
                }
        }
        pp = __shfl_sync(0xffffffffu, pp, id & 31);
        sum += pp;
        if (lane == j) {
            my_pick = id;
            my_p = pp;
        }
    }
    sum = fmaxf(sum, kF16MinNormal);
    if (lane < k) {
        float v = my_p;
        if (norm) v = v / sum;
        ids[(size_t) t * k + lane] = my_pick;
        w[(size_t) t * k + lane] = v * scale;
    }
}

/// The routed experts' rows combined: y[t] = sum_j w[t][j] * parts[t * k + j] (each product rounded, summed in pick
/// order: ggml_mul then the add chain); `inv` (not null): entry e's row of parts at inv[e] (a prompt chunk's rows
/// sorted by expert).  Grid (ceil(n / threads), T), a thread a column.
__global__ void k_moe_sum(const float* parts, const float* w, float* y, int k, int n, const int32_t* inv = nullptr) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    auto row = [&](int j) {
        const size_t e = (size_t) t * k + j;
        return parts + (size_t) (inv ? inv[e] : (int32_t) e) * n;
    };
    float acc = row(0)[c] * w[(size_t) t * k];
    for (int j = 1; j < k; ++j) {
        const float p = row(j)[c] * w[(size_t) t * k + j];
        acc = acc + p;
    }
    y[(size_t) t * n + c] = acc;
}

/// The same over the picks whose expert this card holds alone (slot[ids[e]] >= 0; 0 for a row without one)
__global__ void k_held_sum(const float* parts, const float* w, const int32_t* ids, const int32_t* slot, float* y, int k,
                           int n, const int32_t* inv) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) {
        const size_t e = (size_t) t * k + j;
        if (slot[ids[e]] < 0) continue;
        const float p = parts[(size_t) (inv ? inv[e] : (int32_t) e) * n + c] * w[e];
        acc = acc + p;
    }
    y[(size_t) t * n + c] = acc;
}

}   // namespace
}   // namespace lamina::kernels
