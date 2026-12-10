// src/kernels/cuda/quantize_act.cu - quantize an activation the way ggml converts src1.
//
// `ggml_mul_mat` converts the ACTIVATION (src1) to the weight's `vec_dot_type` before the dot product, and a GPU kernel
// that reads ggml's blocks takes its activation in that form (quantize_act.hpp): Q8_0 for Q2_0, Q8_K for the K-quants
// and IQ4_XS (`quantize_q8_K` below).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "q8_0_scaled.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lamina::kernels {
namespace {

constexpr int QK8_0 = 32;

/// The Q2_0 blob experts' quantizer (quantize_act.hpp): a warp a block (q8_0_scaled.cuh), lane i on value i
__global__ void quantize_q8_0_scaled_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                            float* __restrict__ scales, long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int i = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    q8_0_scaled_warp_block(x[b * QK8_0 + i], blocks + b * kQ8_0Bytes, scales + b, i);
}

// ===================== Q8_K =====================
//
// `block_q8_K` = { float d ; int8_t qs[256] ; int16_t bsums[16] } = 292 bytes, no padding
// (`static_assert` in ggml-common.h).  QK_K = 256.

constexpr int QK_K = 256;

/// ggml's `nearest_int` (ggml-quants.c L621), transcribed rather than replaced.
///
/// The magic number is 1.5 * 2^23: adding it forces the mantissa's integer part into the low bits, and the
/// mask/subtract recover it.  The reason it is transcribed and not written as `rintf` is that the two differ
/// on exact ties - and that is the whole point of the constant, so a "cleaner" rewrite would silently change
/// which way ties go.
__device__ __forceinline__ int nearest_int_dev(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

__global__ void quantize_q8_K_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks, long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* xb = x + b * QK_K;
    uint8_t* out = blocks + b * kQ8KBytes;
    float* d = (float*) out;
    int8_t* qs = (int8_t*) (out + 4);
    int16_t* bsums = (int16_t*) (out + 4 + QK_K);

    // `max` is the SIGNED value at the largest magnitude position, and the comparison is STRICTLY greater,
    // so a tie keeps the FIRST maximum - which is what `np.argmax` does in the reference transcription too.
    float max = 0.0f, amax = 0.0f;
    for (int j = 0; j < QK_K; ++j) {
        const float ax = fabsf(xb[j]);
        if (ax > amax) {
            amax = ax;
            max = xb[j];
        }
    }
    if (amax == 0.0f) {
        // ggml writes d = 0 and zeroes qs, then `continue`s - which LEAVES bsums UNWRITTEN.  A zeroed block
        // and an untouched one are indistinguishable to the dot product, but not to a byte comparison, so
        // this zeroes bsums as well and the parity test's reference does the same.  Recorded because it is a
        // deliberate divergence from the letter of the source.
        *d = 0.0f;
        for (int j = 0; j < QK_K; ++j) qs[j] = 0;
        for (int j = 0; j < QK_K / 16; ++j) bsums[j] = 0;
        return;
    }
    const float iscale = -127.0f / max;   // -127, NOT -128; see the header
    for (int j = 0; j < QK_K; ++j) {
        // `__fmul_rn`, NOT `iscale * xb[j]`.  ggml computes the product, ROUNDS IT TO F32, and then adds
        // 12582912.0f inside `nearest_int`.  Written as a plain expression, nvcc CONTRACTS the multiply into
        // the add as an FMA - which is a more accurate product but not the same one, and it flips the result
        // wherever the true product sits just off a .5 boundary.  The first version of this kernel differed
        // from the reference in 1 element of 524,288 for exactly this reason, and `__fmul_rn` pins the
        // rounding step the source actually performs.
        const int v = nearest_int_dev(__fmul_rn(iscale, xb[j]));
        qs[j] = (int8_t) min(127, v);   // MIN only - the source has no lower clamp
    }
    for (int j = 0; j < QK_K / 16; ++j) {
        int sum = 0;
        for (int ii = 0; ii < 16; ++ii) sum += qs[j * 16 + ii];
        bsums[j] = (int16_t) sum;
    }
    *d = 1.0f / iscale;
}

}   // namespace

/// See `quantize_q8_0_scaled_kernel`: the 34-byte `block_q8_0` layout plus `scales[n/32]`, the fp32 `s` of the CPU
/// path's rounding, which the Q2_0 kernels multiply by instead of the block's fp16 `d`.  `scales` must not be null.
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK8_0 != 0) {
        refuse("quantize_q8_0_scaled: n %lld is not a multiple of %d", (long long) n, QK8_0);
    }
    if (scales == nullptr) {
        refuse("quantize_q8_0_scaled: scales is null");
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb + threads / 32 - 1) / (threads / 32));   // a warp a block
    quantize_q8_0_scaled_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("quantize_q8_0_scaled launch: %s", cudaGetErrorString(e));
    }
}

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK_K != 0) {
        refuse("quantize_q8_K: n %lld is not a multiple of %d", (long long) n, QK_K);
    }
    const long long nb = n / QK_K;
    const int threads = 64;   // one block per thread, and a block is 256 elements
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
    quantize_q8_K_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("quantize_q8_K launch: %s", cudaGetErrorString(e));
    }
}

}   // namespace lamina::kernels
