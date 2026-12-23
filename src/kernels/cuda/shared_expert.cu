// src/kernels/cuda/shared_expert.cu - the shared expert.
//
// The shared expert (shared_expert_parity checks it against a float64 host reference):
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU GOES ON GATE, not on up
//     h = h @ down_shexp.T                                (nt, n_embd)
//     g = sigmoid(x @ gate_inp_shexp)                     (nt,) ONE SCALAR PER TOKEN
//     return h * g[:, None]
//
// TWO THINGS HERE WERE LONG BELIEVED WRONG.  SILU GOES ON THE GATE TENSOR: the opposite reading is plausible, produces
// the right shapes, and is wrong.  And `ffn_gate_inp_shexp` is `(n_embd,)` whose output is "one value per token" - a
// SCALAR gate obtained by dotting that vector with the hidden state, NOT a per-expert gate and NOT a per-dimension
// elementwise one.  Both were live readings of the same shapes until the source comment settled them.
//
// The result is ADDED to the routed output - not router-weighted, not renormalised against it.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <climits>

namespace lamina::kernels {
namespace {

constexpr int THREADS = 128;

__global__ void native_swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Pinned CUDA unary.cuh op_silu, then unary_gated_op_kernel's multiply
    out[i] = silu_fast(gate[i]) * up[i];
}

__global__ void native_scalar_sigmoid_kernel(float* gate) {
    // The single-token CUDA sigmoid's FP32 fast-math operations; the dot product was already reduced by the pinned
    // native MMVF implementation.  One thread per token.
    gate[threadIdx.x] = sigmoid_fast(gate[threadIdx.x]);
}

__global__ void scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(size_t) t * n + i] *= g[t];
}

/// gate (n_ff f32) | up (n_ff f32) | g (1 f32), each 16-byte aligned
uint64_t gate_bytes(int64_t n_ff) { return ((uint64_t) n_ff * 4 + 15) & ~15ull; }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("%s: %s", what, cudaGetErrorString(e));
}

}   // namespace

void shared_expert_gate_rows(float* out, float* g, int64_t n_embd, int n_tok, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    native_scalar_sigmoid_kernel<<<1, (unsigned) n_tok, 0, cs>>>(g);
    scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
        out, g, (int) n_embd);
    check("shared_expert_gate_rows");
}

void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16,
                         float* gate, float* up, float* g, float* out, int64_t n_embd, int64_t n_ff, void* stream,
                         void* gate_stream, bool tensor_cores) {
    if (n_tok < 1 || n_tok > kMmvqMaxCols || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream ||
        !gate_stream)
        refuse("shared_expert_multi: needs 1..%d tokens, native weights and gate, scratch and streams", kMmvqMaxCols);
    cudaStream_t cs = (cudaStream_t) stream;
    bf16_gemv_fp32_mmvf_multi(x, gate_inp_bf16, g, n_embd, 1, n_tok, gate_stream);
    // a BF16 projection reads the FP32 rows (MMVF; gate and up in one launch), a quantized one their q8_1 copy:
    // native_mmvq_il's kernels where they are the faster (1 token, or 2+ with the interleaved copy)
    const bool bf_gate = nw.gate_type == GgmlType::BF16, bf_up = nw.up_type == GgmlType::BF16;
    const bool il = n_tok == 1 || nw.q8_1_il;
    if (!bf_gate || !bf_up) {
        if (n_tok >= 2 && nw.q8_1_il) native_quantize_q8_1_il(x, nw.q8_1, nw.q8_1_il, (int) n_embd, n_tok, stream);
        else native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
    }
    auto proj = [&](int type, const void* w, float* y) {
        if (type == GgmlType::BF16) bf16_gemv_fp32_mmvf_multi(x, (const uint16_t*) w, y, n_embd, n_ff, n_tok, stream);
        else if (il)
            native_mmvq_il(type, w, nw.q8_1, nw.q8_1_il, y, (int) n_embd, (int) n_ff, n_tok, stream, tensor_cores);
        else native_mmvq(type, w, nw.q8_1, y, (int) n_embd, (int) n_ff, n_tok, stream);
    };
    if (bf_gate && bf_up) {
        bf16_gemv_fp32_mmvf_multi(x, (const uint16_t*) nw.gate_data, gate, n_embd, n_ff, n_tok, stream,
                                  (const uint16_t*) nw.up_data, up, n_ff);
    } else {
        proj(nw.gate_type, nw.gate_data, gate);
        proj(nw.up_type, nw.up_data, up);
    }
    const int n = (int) (n_ff * n_tok);
    native_swiglu_kernel<<<(unsigned) ((n + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, gate, n);
    check("shared_expert_multi: SwiGLU");
    if (nw.down_type == GgmlType::BF16) {
        bf16_gemv_fp32_mmvf_multi(gate, (const uint16_t*) nw.down_data, out, n_ff, n_embd, n_tok, stream);
    } else {
        native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
    }
    check("shared_expert_multi");
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) { return 2 * gate_bytes(n_ff) + 16; }

void shared_expert(const float* x_f32, const NativeSharedWeights& w, const uint16_t* gate_inp_bf16, float* scratch,
                   float* out, int64_t n_embd, int64_t n_ff, void* stream) {
    if (n_embd <= 0 || n_ff <= 0) return;
    if (!x_f32 || !gate_inp_bf16 || !scratch || !w.q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX ||
        !w.gate_data || !w.up_data || !w.down_data || !native_mmvq_supported(w.gate_type) ||
        !native_mmvq_supported(w.up_type) || !native_mmvq_supported(w.down_type))
        refuse("shared_expert: needs x_f32, the gate's weights, scratch, a stream, int32 dimensions and MMVQ gate, up "
               "and down weights");
    // every shape validated before any kernel is enqueued
    native_mmvq_weight_bytes(w.gate_type, (int) n_embd, (int) n_ff);
    native_mmvq_weight_bytes(w.up_type, (int) n_embd, (int) n_ff);
    native_mmvq_weight_bytes(w.down_type, (int) n_ff, (int) n_embd);
    float* gate = scratch;
    float* up = (float*) ((uint8_t*) scratch + gate_bytes(n_ff));
    float* g = (float*) ((uint8_t*) scratch + 2 * gate_bytes(n_ff));

    // gate and up projections, then silu(gate) * up in place in `gate`; down reads the intermediate quantized to its
    // own Q8_1, as `ggml_mul_mat` converts every matmul's activation
    native_quantize_q8_1(x_f32, w.q8_1, (int) n_embd, 1, stream);
    native_mmvq(w.gate_type, w.gate_data, w.q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
    native_mmvq(w.up_type, w.up_data, w.q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
    native_swiglu_kernel<<<(unsigned) ((n_ff + THREADS - 1) / THREADS), THREADS, 0, (cudaStream_t) stream>>>(
        gate, up, gate, (int) n_ff);
    check("shared_expert: SwiGLU");
    native_quantize_q8_1(gate, w.q8_1, (int) n_ff, 1, stream);
    native_mmvq(w.down_type, w.down_data, w.q8_1, out, (int) n_ff, (int) n_embd, 1, stream);

    // the per-token scalar gate from `x`, the ORIGINAL hidden state, not from anything the expert produced
    bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
    shared_expert_gate_rows(out, g, n_embd, 1, stream);
}

}   // namespace lamina::kernels
