// src/kernels/cuda/mapped_copy.cu - see include/lamina/kernels/mapped_copy.hpp.
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/mapped_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace lamina::kernels {
namespace {

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("%s launch: %s", what, cudaGetErrorString(e));
    }
}

}   // namespace

// `n4` float4s, then the `tail` floats after them (n % 4), one a thread of the first block
__global__ void copy_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t n4, int tail) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = const_cast<const float4*>(src)[i];
        dst[i] = v;
    }
    if (blockIdx.x == 0 && (int) threadIdx.x < tail) {
        const int64_t i = n4 * 4 + threadIdx.x;
        ((float*) dst)[i] = ((const volatile float*) src)[i];
    }
}

void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        refuse("copy_from_mapped: both pointers must be 16-byte aligned");
    }
    constexpr int64_t kThreads = 256, kMostBlocks = 64;
    const int64_t n4 = n / 4;
    const int blocks = (int) std::clamp<int64_t>((n4 + kThreads - 1) / kThreads, 1, kMostBlocks);
    copy_from_mapped_kernel<<<blocks, (unsigned) kThreads, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, n4, (int) (n % 4));
    check_launch("copy_from_mapped");
}

__global__ void doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                        float* w_out, uint32_t* seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    if ((int) threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
    }
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) {
        refuse("doorbell_publish: k too large");
    }
    doorbell_publish_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out, ids_out,
                                                                   weights_out, d_seq);
    check_launch("doorbell_publish");
}

__global__ void copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

struct MappedCopies {
    MappedCopy c[8];
};

__global__ void copy_from_mapped_multi_kernel(MappedCopies a) {
    const MappedCopy c = a.c[blockIdx.y];
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0) {
        const volatile float4* s = (const volatile float4*) c.src;
        for (int64_t i = i0; i < c.words / 4; i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];
    } else {
        const volatile int32_t* s = (const volatile int32_t*) c.src;
        for (int64_t i = i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
    }
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > 8) {
        refuse("copy_from_mapped_multi: at most 8 copies");
    }
    MappedCopies a;
    int64_t most = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        most = copies[i].words > most ? copies[i].words : most;
    }
    const int64_t units = (most + 3) / 4;
    const unsigned bx = (unsigned) ((units + 255) / 256 < 32 ? (units + 255) / 256 : 32);
    copy_from_mapped_multi_kernel<<<dim3(bx < 1 ? 1 : bx, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(a);
    check_launch("copy_from_mapped_multi");
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    copy_i32_from_mapped_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n);
    check_launch("copy_i32_from_mapped");
}

}   // namespace lamina::kernels
