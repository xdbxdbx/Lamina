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

constexpr int kPublishThreads = 1024;
__global__ void __launch_bounds__(kPublishThreads)
doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, const float* __restrict__ w,
                        int n, int k, float* x_out, int32_t* ids_out, float* w_out, uint32_t* seq) {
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
    if (k > kPublishThreads) {
        refuse("doorbell_publish: k %lld past the kernel's %d threads", (long long) k, kPublishThreads);
    }
    doorbell_publish_kernel<<<1, kPublishThreads, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out,
                                                                              ids_out, weights_out, d_seq);
    check_launch("doorbell_publish");
}

constexpr int kMostCopies = 8;

struct MappedCopies {
    MappedCopy c[kMostCopies];
};

// copy blockIdx.y: a float4 a thread over its whole float4s where both ends are 16-byte aligned, then the rest a word
// a thread (the float4s read without volatile: a volatile float4 would be four loads)
__global__ void copy_from_mapped_kernel(MappedCopies a) {
    const MappedCopy c = a.c[blockIdx.y];
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    const bool vec = ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0;
    const int64_t n4 = vec ? c.words / 4 : 0;
    const volatile float4* s4 = (const volatile float4*) c.src;
    for (int64_t i = i0; i < n4; i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s4)[i];
    const volatile int32_t* s = (const volatile int32_t*) c.src;
    for (int64_t i = n4 * 4 + i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > kMostCopies) {
        refuse("copy_from_mapped_multi: at most %d copies", kMostCopies);
    }
    constexpr int64_t kThreads = 256, kMostBlocks = 64;
    MappedCopies a;
    int64_t most = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        most = std::max(most, copies[i].words);
    }
    const int64_t units = (most + 3) / 4;   // a thread's float4
    const unsigned bx = (unsigned) std::clamp<int64_t>((units + kThreads - 1) / kThreads, 1, kMostBlocks);
    copy_from_mapped_kernel<<<dim3(bx, (unsigned) n), (unsigned) kThreads, 0, (cudaStream_t) stream>>>(a);
    check_launch("copy_from_mapped");
}

void copy_from_mapped(void* dst, const void* src, int64_t words, void* stream) {
    if (words <= 0) return;
    const MappedCopy c{dst, src, words};
    copy_from_mapped_multi(&c, 1, stream);
}

}   // namespace lamina::kernels
