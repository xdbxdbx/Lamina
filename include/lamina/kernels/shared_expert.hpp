// include/lamina/kernels/shared_expert.hpp - the shared expert, host-callable.
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU ON GATE
//     h = h @ down_shexp.T
//     g = sigmoid(x @ gate_inp_shexp)                     one SCALAR per token
//     return h * g[:, None]
//
// The result is ADDED to the routed output, not weighted against it.  The projections are the model's GGUF blocks
// (NativeSharedWeights) through the pinned CUDA Q8_1 MMVQ (MMVF for a BF16 one in shared_expert_multi) with FP32
// SwiGLU; the scalar gate is BF16 through the pinned MMVF on the unrounded F32 activation, with an FP32 sigmoid.
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// The projections' GGUF weights: their ggml types and device data, and the caller's Q8_1 scratch for the largest
/// input (n_embd for gate/up, n_ff for down), sized by native_q8_1_bytes.  All storage must survive graph execution;
/// use one ordered nonnull stream with no overlap.
struct NativeSharedWeights {
    int gate_type = -1, up_type = -1, down_type = -1;
    const void* gate_data = nullptr;
    const void* up_data = nullptr;
    const void* down_data = nullptr;
    void* q8_1 = nullptr;
    void* q8_1_il = nullptr;   // shared_expert_multi: the interleaved copy of 2+ tokens' inputs (native_q8_1_il_bytes)
};

/// Bytes of caller-owned scratch `shared_expert` needs: the token path allocates nothing, and a `cudaMalloc` is
/// illegal inside a capture.
uint64_t shared_expert_scratch_bytes(int64_t n_ff);

/// The shared expert for one token: `x_f32` (n_embd) -> `out` (n_embd), its three projections MMVQ formats
/// (native_mmvq_supported; a missing or other one is refused with std::invalid_argument before anything is enqueued).
/// `scratch` holds shared_expert_scratch_bytes(n_ff); `stream` must be non-null.  No allocation occurs.
void shared_expert(const float* x_f32, const NativeSharedWeights& w, const uint16_t* gate_inp_bf16, float* scratch,
                   float* out, int64_t n_embd, int64_t n_ff, void* stream);

/// The native scalar gate applied: `g` (n_tok logits) becomes sigmoid(g), and each token's row of `out` (n_tok,
/// n_embd) is multiplied by it.
void shared_expert_gate_rows(float* out, float* g, int64_t n_embd, int n_tok, void* stream);

/// The shared expert for `n_tok` <= 8 tokens (a verify window) with all three projections and the gate
/// native: multi-column MMVQ (MMVF on the FP32 rows for a BF16 projection), so the weights are read once.  `x` (n_tok,
/// n_embd) f32, `gate`/`up` (n_tok, n_ff) scratch; `out` (n_tok, n_embd) receives the down projection's rows and `g`
/// the scalar gate's n_tok logits, computed on `gate_stream` (may be `stream`), so that the chain ends with the down
/// projection: `shared_expert_gate_rows` on them, or `native_moe_gather_combine` applying them, gives every token
/// bitwise `shared_expert` on that token.  `nw.q8_1` must hold n_tok columns of n_embd; with `nw.q8_1_il` 2+ tokens'
/// gate and up projections run through `native_mmvq_il` (IQ3_S's weights decoded once for all tokens; its
/// `tensor_cores`).
void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16,
                         float* gate, float* up, float* g, float* out, int64_t n_embd, int64_t n_ff, void* stream,
                         void* gate_stream, bool tensor_cores = true);

}   // namespace lamina::kernels
