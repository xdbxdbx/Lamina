#pragma once
#include "lamina/core/geometry.hpp"

#include <cstdint>
#include <type_traits>

namespace lamina::kernels {
/// The routings (experts, a token's picks): Flash-Next's 512 / 10, its pruned files' half the experts, and the
/// 35B-A3B models' 256 / 8 (Qwen4-35B-A3B's compiled shape; the qwen35 path's Qwen3.6-35B-A3B routes alike).
inline constexpr int kRouteExperts = (int) lamina::core::kCompiledShapes[lamina::core::kShapeFlashNext].n_expert;
inline constexpr int kRoutePicks = (int) lamina::core::kCompiledShapes[lamina::core::kShapeFlashNext].n_expert_used;
inline constexpr int kRoutePrunedExperts = kRouteExperts / 2;
inline constexpr int kRouteA3BExperts = (int) lamina::core::kCompiledShapes[lamina::core::kShapeQwen4A3B].n_expert;
inline constexpr int kRouteA3BPicks = (int) lamina::core::kCompiledShapes[lamina::core::kShapeQwen4A3B].n_expert_used;

/// The routings the router kernels (verify_router, native_router_topk, the prompt path's route) are compiled for:
/// Flash-Next's, its pruned files' and Qwen4-35B-A3B's.  Calls f(experts, picks) as std::integral_constants; false
/// for another pair.
template <class F> bool with_routing(int n_expert, int k, F&& f) {
    using std::integral_constant;
    if (n_expert == kRouteExperts && k == kRoutePicks)
        f(integral_constant<int, kRouteExperts>{}, integral_constant<int, kRoutePicks>{});
    else if (n_expert == kRoutePrunedExperts && k == kRoutePicks)
        f(integral_constant<int, kRoutePrunedExperts>{}, integral_constant<int, kRoutePicks>{});
    else if (n_expert == kRouteA3BExperts && k == kRouteA3BPicks)
        f(integral_constant<int, kRouteA3BExperts>{}, integral_constant<int, kRouteA3BPicks>{});
    else return false;
    return true;
}

// Pinned CUDA topk-moe contract, n_tok tokens at one of with_routing's routings (n_expert, k): softmax, no selection
// bias, lower normalization clamp 2^-14, and scale 1.  Reads (n_tok, n_expert) finite F32 logits; writes (n_tok, k)
// I32 IDs and F32 weights. Equal computed probabilities select the lower expert index. All spans must be four-byte
// aligned and outputs disjoint from each other and the input. Requires a nonnull ordered CUDA stream. No allocation
// or synchronization. verify_router's arithmetic (verify_parity's reference for it).
constexpr bool native_router_topk_supported(int64_t n_expert, int64_t k) {
    return ((n_expert == kRouteExperts || n_expert == kRoutePrunedExperts) && k == kRoutePicks) ||
           (n_expert == kRouteA3BExperts && k == kRouteA3BPicks);
}
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok,
                        void* stream);

// A verify window layer's router in one kernel: bf16_gemv_fp32_mmvf_multi's logits,
// native_router_topk's ids and weights and doorbell_publish's ring,
// bitwise, and verify_hit_plan's plan.  The forms of x are written while the logits run (with `xq1`, its q8_1 rows
// bitwise quantize_q8_1_rows' and its Q8_K rows ggml's quantize_row_q8_K's); the ids and weights (and their mapped
// copies) once every token's logits are in; then the sequence number; then the plan.  The routings (n_expert, k):
// Flash-Next's 512 / 10, its pruned files' 256 / 10, Qwen4-35B-A3B's 256 / 8.
struct VerifyRouterArgs {
    const float* x = nullptr;        // (n_tok, n_embd)
    const uint16_t* w = nullptr;     // the router: bf16 (n_expert, n_embd)
    float* logits = nullptr;         // (n_tok, n_expert) scratch
    int32_t* ids = nullptr;          // (n_tok, k)
    float* weights = nullptr;        // (n_tok, k)
    float* x_out = nullptr;          // mapped copy of x, or null (not with x_rows)
    uint8_t* xq1 = nullptr;          // x as q8_1 rows (n_embd / 32 blocks each), or null
    const float* x_rows = nullptr;   // what the rows quantize when not x (a rotated copy), or null
    uint8_t* xq1_out = nullptr;      // mapped copy of them, or null (needs xq1)
    uint8_t* xk_out = nullptr;       // mapped: x as Q8_K rows, `xk_stride` bytes apart (a multiple
    int xk_stride = 0;               // of 16), or null (needs xq1)
    int32_t* ids_out = nullptr;      // mapped copies of ids and weights, or null
    float* w_out = nullptr;
    uint32_t* seq = nullptr;        // mapped: set to `ring` once those copies are visible
    uint32_t ring = 0;              // (doorbell_publish's increment: the rings so far, fixed at capture)
    const int32_t* res = nullptr;   // verify_hit_plan's arguments; plan null: no plan
    const unsigned long long* slot_ptr = nullptr;
    int32_t* plan = nullptr;
    int cap = 0;                               // the plan block's entries (PlanLayout)
    unsigned* counter = nullptr;               // device, zero before the first launch (each launch leaves it so)
    int n_tok = 0, n_embd = 0, n_expert = 0;   // 1..kMmvqMaxCols tokens, a routing's experts, n_embd a multiple of 512
    int k = kRoutePicks;                       // a token's picks
    const float* bias = nullptr;               // (n_expert) added to the logits, or null
};
void verify_router(const VerifyRouterArgs& a, void* stream);
// A prediction's bias: bias[e] = fmaf(1/8 / n_tok, sum over the n_tok tokens of (logits[t][e] - predicted[t][e]),
// bias[e]), where predicted holds the logits a verify_router with this bias computed for the same tokens (512 or 256
// experts).
void verify_router_bias_update(const float* logits, const float* predicted, int n_tok, float* bias, void* stream,
                               int n_expert = kRouteExperts);
}   // namespace lamina::kernels
