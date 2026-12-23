// src/kernels/cuda/ram_experts.cu - the kernels of a layer's experts between its card and RAM (the header)
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/ram_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace lamina::kernels {
namespace {

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("%s launch: %s", what, cudaGetErrorString(e));
}

constexpr int kDoorThreads = 1024;   // a thread a load: a mapped access is a round trip of the link
constexpr int kPickThreads = 256;

/// The next number on the door, after every thread of the block has written what it announces
__device__ __forceinline__ void ring(const RamDoor& door) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) return;
    const uint32_t n = *door.count + 1;
    *door.count = n;
    *(volatile uint32_t*) door.rung = n;
}
/// The block waits for the host's answer to the last number rung
__device__ __forceinline__ void await_answer(const RamDoor& door) {
    if (threadIdx.x == 0) {
        const uint32_t n = *door.count;
        while ((int32_t) (*(volatile uint32_t*) door.done - n) < 0) __nanosleep(100);
        __threadfence_system();
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kDoorThreads) ram_publish_kernel(const int32_t* __restrict__ ids, int n_ent,
                                                                   int top_k, const int32_t* __restrict__ slot_of,
                                                                   const float4* __restrict__ x, int n4,
                                                                   int32_t* __restrict__ ids_out, RamDoor door) {
    __shared__ int needed[kDoorRows];
    const int i = threadIdx.x;
    if (i < kDoorRows) needed[i] = 0;
    __syncthreads();
    if (i < n_ent) {
        ids_out[i] = ids[i];
        if (slot_of[ids[i]] < 0) needed[i / top_k] = 1;
    }
    if (door.rows == nullptr) return;
    __syncthreads();
    for (int t = 0; t < n_ent / top_k; ++t) {
        if (!needed[t]) continue;
        float4* const out = reinterpret_cast<float4*>(door.rows) + (size_t) t * n4;
        for (int c = i; c < n4; c += blockDim.x) out[c] = x[(size_t) t * n4 + c];
    }
    ring(door);
}

// a block an entry; the blocks of the card's own experts have nothing to wait for
__global__ void __launch_bounds__(kDoorThreads) ram_merge_kernel(float4* __restrict__ parts,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ slot_of, int n4,
                                                                 RamDoor door) {
    const int e = blockIdx.x;
    if (slot_of[ids[e]] >= 0) return;
    await_answer(door);
    const float4* const in = reinterpret_cast<const float4*>(door.out) + (size_t) e * n4;
    for (int c = threadIdx.x; c < n4; c += blockDim.x) parts[(size_t) e * n4 + c] = in[c];
}

__global__ void __launch_bounds__(kDoorThreads) ram_publish_rows_kernel(const float4* __restrict__ x,
                                                                        const int32_t* __restrict__ tok, int n4,
                                                                        float4* __restrict__ rows) {
    const int i = blockIdx.x;
    const float4* const in = x + (size_t) tok[i] * n4;
    for (int c = threadIdx.x; c < n4; c += blockDim.x) rows[(size_t) i * n4 + c] = in[c];
}
__global__ void ram_ring_kernel(RamDoor door) { ring(door); }

// A copy by a few blocks, each thread's next loads issued before its stores (an RTX 5070 Ti's x16 link read 41-42 GB/s
// from 2-4 blocks, 30 from the whole card's; a window's scattered blobs ~31 at any grid)
constexpr int kStageBlocks = 2, kStageThreads = 1024;
constexpr int kStageLoads = 4;   // a thread's 16-byte loads in flight

/// Group g's `per` 16-byte pieces at stage + g per; each block a contiguous share of the staged groups' pieces
__global__ void __launch_bounds__(kStageThreads) ram_stage_kernel(const unsigned long long* grp_ptr,
                                                                  const int32_t* n_groups, uint32_t per, int4* stage,
                                                                  int cap, unsigned long long* staged) {
    const int all = *n_groups;
    const uint32_t ng = (uint32_t) min(all, cap), total = ng * per;
    if (blockIdx.x == 0)
        for (int g = threadIdx.x; g < all; g += blockDim.x)
            staged[g] = g < cap ? (unsigned long long) (stage + (size_t) g * per) : grp_ptr[g];
    const uint32_t lo = (uint32_t) ((uint64_t) total * blockIdx.x / gridDim.x),
                   hi = (uint32_t) ((uint64_t) total * (blockIdx.x + 1) / gridDim.x);
    const uint32_t span = blockDim.x * kStageLoads;
    const auto piece = [&](uint32_t j) {
        const uint32_t g = j / per;
        return reinterpret_cast<const int4*>(grp_ptr[g])[j - g * per];
    };
    int4 v[kStageLoads];
#pragma unroll
    for (int k = 0; k < kStageLoads; ++k)
        if (const uint32_t j = lo + k * blockDim.x + threadIdx.x; j < hi) v[k] = piece(j);
    for (uint32_t i = lo; i < hi; i += span) {
        int4 w[kStageLoads];
#pragma unroll
        for (int k = 0; k < kStageLoads; ++k)
            if (const uint32_t j = i + span + k * blockDim.x + threadIdx.x; j < hi) w[k] = piece(j);
#pragma unroll
        for (int k = 0; k < kStageLoads; ++k) {
            if (const uint32_t j = i + k * blockDim.x + threadIdx.x; j < hi) stage[j] = v[k];
            v[k] = w[k];
        }
    }
}

__global__ void ram_count_kernel(const int32_t* __restrict__ ids, int64_t n, int32_t* __restrict__ uses) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&uses[ids[i]], 1);
}
__global__ void ram_lookup_kernel(const int32_t* ids, int64_t n, const int32_t* table, int32_t* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = table[ids[i]];
}

/// A block's threads for rows of n4 loads: a thread each, whole warps
int row_threads(int n4) { return std::min(kDoorThreads, (n4 + 31) / 32 * 32); }
unsigned pick_blocks(int64_t n) { return (unsigned) ((n + kPickThreads - 1) / kPickThreads); }

}   // namespace

void ram_publish(const int32_t* ids, int n_ent, int top_k, const int32_t* slot_of, const float* x, int n_in,
                 int32_t* ids_out, const RamDoor& door, void* stream) {
    if (n_ent < 1 || n_ent > kDoorEntries || top_k < 1 || n_ent / top_k > kDoorRows || n_in % 4 != 0)
        refuse("ram_publish: %d entries of %d a row, rows of %d values", n_ent, top_k, n_in);
    ram_publish_kernel<<<1, kDoorThreads, 0, (cudaStream_t) stream>>>(
        ids, n_ent, top_k, slot_of, reinterpret_cast<const float4*>(x), n_in / 4, ids_out, door);
    check_launch("ram_publish");
}

void ram_merge(float* parts, const int32_t* ids, int n_ent, const int32_t* slot_of, int n_in, const RamDoor& door,
               void* stream) {
    if (n_ent < 1 || n_in % 4 != 0) refuse("ram_merge: %d entries, rows of %d values", n_ent, n_in);
    ram_merge_kernel<<<(unsigned) n_ent, (unsigned) row_threads(n_in / 4), 0, (cudaStream_t) stream>>>(
        reinterpret_cast<float4*>(parts), ids, slot_of, n_in / 4, door);
    check_launch("ram_merge");
}

void ram_publish_rows(const float* x, const int32_t* tok, int n, int n_in, const RamDoor& door, void* stream) {
    if (n < 1 || n_in % 4 != 0) refuse("ram_publish_rows: %d rows of %d values", n, n_in);
    const cudaStream_t s = (cudaStream_t) stream;
    ram_publish_rows_kernel<<<(unsigned) n, (unsigned) row_threads(n_in / 4), 0, s>>>(
        reinterpret_cast<const float4*>(x), tok, n_in / 4, reinterpret_cast<float4*>(door.rows));
    ram_ring_kernel<<<1, 1, 0, s>>>(door);   // (a kernel's writes are out at its end: the ring is the next one's)
    check_launch("ram_publish_rows");
}

void ram_stage(const unsigned long long* grp_ptr, const int32_t* n_groups, size_t blob, uint8_t* stage, int cap,
               unsigned long long* staged, void* stream) {
    if (blob % sizeof(int4) != 0 || cap < 1 || (uint64_t) cap * blob / sizeof(int4) > UINT32_MAX)
        refuse("ram_stage: %d blobs of %lld bytes", cap, (long long) blob);
    ram_stage_kernel<<<kStageBlocks, kStageThreads, 0, (cudaStream_t) stream>>>(
        grp_ptr, n_groups, (uint32_t) (blob / sizeof(int4)), reinterpret_cast<int4*>(stage), cap, staged);
    check_launch("ram_stage");
}

void ram_count(const int32_t* ids, int64_t n, int32_t* uses, void* stream) {
    if (n < 1) return;
    ram_count_kernel<<<pick_blocks(n), kPickThreads, 0, (cudaStream_t) stream>>>(ids, n, uses);
    check_launch("ram_count");
}

void ram_lookup(const int32_t* ids, int64_t n, const int32_t* table, int32_t* out, void* stream) {
    if (n < 1) return;
    ram_lookup_kernel<<<pick_blocks(n), kPickThreads, 0, (cudaStream_t) stream>>>(ids, n, table, out);
    check_launch("ram_lookup");
}

}   // namespace lamina::kernels
