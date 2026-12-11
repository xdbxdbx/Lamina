// include/lamina/kernels/warp.cuh - the kernels' warp-level helpers: sums and maxima over a warp's 32 lanes (the XOR
// butterfly: every lane gets the result, the additions always in one order), an F32 row's dot, a block's sums, named
// barriers, the
// ldmatrix, cp.async and mma instructions of the tensor-core kernels, a __half2's bits as a word, and a bf16 dot of 8.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>

namespace lamina::kernels {

constexpr unsigned kFullMask = 0xffffffffu;   ///< every lane of a warp
constexpr int kWarpSize = 32;

/// Named barrier `id` (0-15; __syncthreads is barrier 0 over the whole block, so a kernel that names 0 calls no
/// __syncthreads where those threads wait) over `threads` of the block's threads (whole warps): bar_sync
/// waits until they have all arrived, bar_arrive counts the caller's warp in and goes on (a producer's signal).  The
/// "memory" clobber keeps the compiler's shared memory accesses on their side of it.
__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int threads) {
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFullMask, v, o);
    return v;
}

__device__ __forceinline__ int warp_sum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFullMask, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullMask, v, o));
    return v;
}

/// The dot of F32 rows w and x of n values (n a multiple of 4, both 16-byte aligned) by a warp, every lane's: lane l
/// sums the float4s l, l + 32, ...
__device__ __forceinline__ float warp_dot_f32(const float* w, const float* x, int n) {
    const float4* wr = reinterpret_cast<const float4*>(w);
    const float4* xr = reinterpret_cast<const float4*>(x);
    float acc = 0.f;
    for (int i = (int) (threadIdx.x & 31); i < n / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

/// The largest of a warp's (value, index) pairs, the lower index of equals: every lane's (the XOR butterfly), for
/// values without NaN (a NaN compares false both ways, so lanes could keep different pairs)
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, v, o);
        const int oi = __shfl_xor_sync(kFullMask, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
}

/// The sum over a block of up to 1,024 threads, a multiple of 32 (the shuffles take every lane), every thread's: each
/// warp's sum, then the first warp's sum of those (`sh` 32 floats of shared memory; the barriers before and after it)
__device__ __forceinline__ float block_sum_wide(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}

/// The sum over a block of THREADS threads (whole warps), every thread's, in ggml's block_reduce<SUM> order: each
/// warp's sum, then every warp the butterfly over those (`sh` 32 floats of shared memory, read after one barrier: a
/// caller that writes them again first waits for every thread's read)
template <int THREADS> __device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
    static_assert(THREADS % 32 == 0 && THREADS <= 1024, "whole warps of a block");
    v = warp_sum(v);
    const int lane = threadIdx.x % 32;
    if (lane == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    return warp_sum(lane < THREADS / 32 ? sh[lane] : 0.0f);
}

/// The sum over a block of 128 threads: `part` 4 floats of shared memory, read after one barrier (a caller that writes
/// them again first waits for every thread's read).
__device__ __forceinline__ float block128_sum(float v, float* part) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    return part[0] + part[1] + part[2] + part[3];
}

__device__ __forceinline__ void ldsm4(unsigned (&r)[4], const void* s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(s)));
}
__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], const void* s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(s)));
}
/// 16 bytes from global memory to shared memory, in the background (cp.async.cg)
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
/// 16 bytes, `bytes` of them from g and zeros after (cp.async.cg with a source size: a tile's missing rows as zeros)
__device__ __forceinline__ void cp_async16_fill(void* s, const void* g, unsigned bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)),
                 "l"(g), "r"(bytes));
}
/// 8 bytes (cp.async.ca: a source that is no multiple of 16 bytes into its buffer)
__device__ __forceinline__ void cp_async8(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
/// 4 bytes (cp.async.ca)
__device__ __forceinline__ void cp_async4(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
/// waits until at most N committed groups are still in flight
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

/// d += a b on the tensor cores: a 16 x 16 tile of halves by a 16 x 8 one, FP32 sums (mma.m16n8k16, the operands as
/// ldmatrix leaves them)
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// The same with BF16 operands (mma.m16n8k16 .bf16)
__device__ __forceinline__ void mma16816_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// d += a b on the int8 tensor cores: a 16 x 32 tile of signed bytes by a 32 x 8 one, int32 sums (mma.m16n8k32 .s8)
__device__ __forceinline__ void mma16832_s8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// A __half2 as the word of its bits, and back: copied, neither read through the other's address
__device__ __forceinline__ unsigned half2_bits(__half2 v) {
    unsigned u;
    memcpy(&u, &v, sizeof u);
    return u;
}
__device__ __forceinline__ __half2 half2_from_bits(unsigned u) {
    __half2 v;
    memcpy(&v, &u, sizeof v);
    return v;
}
/// two floats as the halves of a word, rounded to nearest (an mma operand's): converted into the word itself, as
/// __floats2half2_rn's instruction (sm_80 and later); a copy out of a __half2 reshapes its callers' code
__device__ __forceinline__ unsigned h2(float a, float b) {
    unsigned u;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(u) : "f"(a), "f"(b));
    return u;
}

/// `acc` plus 8 bf16 packed in a uint4 (the first in w.x's low half) against 8 floats held as two float4: one fmaf
/// each, in that order
__device__ __forceinline__ float bf16x8_fma(float acc, const uint4 w, const float4 x0, const float4 x1) {
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

}   // namespace lamina::kernels
