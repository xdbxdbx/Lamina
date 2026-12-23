// include/lamina/kernels/expert_groups.cuh - the routed entries (T tokens x K picks, entry e = t * K + k) grouped per
// expert on the device, for the qwen35 path's and Hy4-flash's grouped expert kernels: one group per expert used, in
// ascending id, its blob's address, its entries in entry order (ent_dst the entry, ent_tok its token).  Three forms
// write the same arrays: the serial one (one thread's walk, any count of entries), the rank one (n_ent <= 64) and the
// scan one (n_ent <= 128, n_expert <= 512).  HY: only the entries whose expert holds a VRAM slot (slot_of[x] >= 0),
// the group's blob at blobs + slot * blob; else every entry, the blob at blobs + x * blob.  With them, the two copies
// the paths share: the CPU pool's rows into the entries' rows, and picture rows into a chunk's embeddings; and the
// qwen35 path's, Gemma 4's and NemoChonk's sort of a prompt chunk's entries for MMQ's expert tiles (sort_entries).
// Integer work and copies alone: each file's copy of them (an unnamed namespace) is the same in either compile mode.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {
namespace {

template <bool HY> __device__ __forceinline__ bool group_held(const int32_t* slot_of, int x) {
    return !HY || slot_of[x] >= 0;
}
template <bool HY>
__device__ __forceinline__ unsigned long long group_blob(const uint8_t* blobs, unsigned long long blob,
                                                         const int32_t* slot_of, int x) {
    return (unsigned long long) (blobs + (size_t) (HY ? slot_of[x] : x) * blob);
}

/// The serial form: one block; its first thread walks the experts (CAP at most: the counts in shared memory) and the
/// entries
template <int CAP, bool HY>
__global__ void group_serial(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                             const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr,
                             int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[CAP], off[CAP];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (group_held<HY>(slot_of, ids[e])) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = group_blob<HY>(blobs, blob, slot_of, x);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (!group_held<HY>(slot_of, ids[e])) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}

constexpr int kGroupRankEntries = 64;    // group_rank: its block, an entry a thread
constexpr int kGroupScanExperts = 512;   // group_scan: its block, an expert a thread
constexpr int kGroupScanEntries = 128;   // and the entries it takes

/// The rank form, n_ent <= 64: one block of 64 threads ranks each entry by (expert id, entry) in parallel
template <bool HY>
__global__ void group_rank(const int32_t* ids, int n_ent, int K_, const int32_t* slot_of, const uint8_t* blobs,
                           unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups,
                           int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int sid[kGroupRankEntries];
    const int e = threadIdx.x;
    const int id = e < n_ent ? ids[e] : 0;
    const bool valid = e < n_ent && group_held<HY>(slot_of, id);
    int rank = 0;
    if (valid) {
        for (int e2 = 0; e2 < n_ent; ++e2) {
            const int id2 = ids[e2];
            if (!group_held<HY>(slot_of, id2)) continue;
            if (id2 < id || (id2 == id && e2 < e)) ++rank;
        }
        ent_dst[rank] = e;
        ent_tok[rank] = e / K_;
        sid[rank] = id;
    }
    __syncthreads();
    int nv = 0;
    for (int e2 = 0; e2 < n_ent; ++e2) nv += group_held<HY>(slot_of, ids[e2]) ? 1 : 0;
    if (valid && (rank == 0 || sid[rank - 1] != sid[rank])) {
        int g = 0;
        for (int q = 1; q < rank; ++q) g += sid[q - 1] != sid[q] ? 1 : 0;
        g += rank > 0 ? 1 : 0;
        grp_ptr[g] = group_blob<HY>(blobs, blob, slot_of, id);
        grp_start[g] = rank;
    }
    if (e == 0) {
        int G = nv > 0 ? 1 : 0;
        for (int q = 1; q < nv; ++q) G += sid[q - 1] != sid[q] ? 1 : 0;
        grp_start[G] = nv;
        *n_groups = G;
    }
}

/// The scan form, n_ent <= 128 and n_expert <= 512: one block of 512 threads - the experts' counts, two scans over them
/// (an expert's group and its first place), each entry's place by the entries of its expert before it
template <bool HY>
__global__ void __launch_bounds__(kGroupScanExperts)
group_scan(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of, const uint8_t* blobs,
           unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups,
           int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[kGroupScanExperts];
    __shared__ int wsum[2][kGroupScanExperts / 32];
    __shared__ int e_ids[kGroupScanEntries];
    const int x = threadIdx.x, lane = x & 31, warp = x >> 5;
    cnt[x] = 0;
    if (x < n_ent) e_ids[x] = ids[x];
    __syncthreads();
    if (x < n_ent && group_held<HY>(slot_of, e_ids[x])) atomicAdd(&cnt[e_ids[x]], 1);
    __syncthreads();
    const int c = x < n_expert ? cnt[x] : 0;
    // inclusive warp scans of (c > 0) and c, then the warps' totals
    int g = c > 0 ? 1 : 0, o = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int g2 = __shfl_up_sync(0xffffffffu, g, d), o2 = __shfl_up_sync(0xffffffffu, o, d);
        if (lane >= d) {
            g += g2;
            o += o2;
        }
    }
    if (lane == 31) {
        wsum[0][warp] = g;
        wsum[1][warp] = o;
    }
    __syncthreads();
    int gb = 0, ob = 0;
    for (int i = 0; i < warp; ++i) {
        gb += wsum[0][i];
        ob += wsum[1][i];
    }
    const int grp = gb + g - (c > 0 ? 1 : 0), off = ob + o - c;   // exclusive
    if (c > 0) {
        grp_ptr[grp] = group_blob<HY>(blobs, blob, slot_of, x);
        grp_start[grp] = off;
    }
    if (x == kGroupScanExperts - 1) {
        int gt = 0, ot = 0;
        for (int i = 0; i < kGroupScanExperts / 32; ++i) {
            gt += wsum[0][i];
            ot += wsum[1][i];
        }
        grp_start[gt] = ot;
        *n_groups = gt;
    }
    __syncthreads();
    cnt[x] = off;   // each expert's first place
    __syncthreads();
    if (x < n_ent) {
        const int ex = e_ids[x];
        if (group_held<HY>(slot_of, ex)) {
            int rank = 0;
            for (int e = 0; e < x; ++e) rank += e_ids[e] == ex ? 1 : 0;
            const int p = cnt[ex] + rank;
            ent_dst[p] = x;
            ent_tok[p] = x / K_;
        }
    }
}

/// MMQ's sort, a prompt chunk's routed entries by expert: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row
/// r holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r], and inv[e] is entry e's row
/// (where its down product lands).  An expert's rows lie in the entries' order: a row's place decides how MMQ splits
/// its sums over blocks, so the last bits of its product too.  cnt / cur: n_expert ints of scratch.
__global__ void sort_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void sort_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void sort_scatter(const int32_t* ids, int n_ent, int32_t* cur, int32_t* list) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e < n_ent) list[atomicAdd(&cur[ids[e]], 1)] = e;   // (in the order the threads come)
}
constexpr int kSortThreads = 256;
constexpr int kSortWords = 1024;   // sort_order's bits, a word of 32 entries
/// A block an expert: its entries (from sort_scatter in `src`) as bits, kSortWords of them at a time, and those written
/// back in their order
__global__ void sort_order(const int32_t* bounds, int n_ent, int K_, int32_t* dst, int32_t* src, int32_t* inv) {
    __shared__ uint32_t bits[kSortWords];
    __shared__ int before[kSortWords];   // the rows before each word's
    const int lo = bounds[blockIdx.x], n = bounds[blockIdx.x + 1] - lo, tid = threadIdx.x;
    if (n == 0) return;
    int row = lo;
    for (int first = 0; first < n_ent; first += 32 * kSortWords) {
        const int words = min(kSortWords, (n_ent - first + 31) / 32);
        for (int w = tid; w < words; w += blockDim.x) bits[w] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += blockDim.x) {
            const int e = src[lo + i] - first;
            if (e >= 0 && e < 32 * kSortWords) atomicOr(&bits[e >> 5], 1u << (e & 31));
        }
        __syncthreads();
        for (int w0 = 0; w0 < words; w0 += 32) {   // (every warp the same sums, the first one's kept)
            const int w = w0 + (tid & 31), own = w < words ? __popc(bits[w]) : 0;
            int s = own;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, s, d);
                if ((tid & 31) >= d) s += up;
            }
            if (tid < 32 && w < words) before[w] = row + s - own;
            row += __shfl_sync(0xffffffffu, s, 31);
        }
        __syncthreads();
        for (int w = tid; w < words; w += blockDim.x) {
            int r = before[w];
            for (uint32_t b = bits[w]; b != 0; b &= b - 1, ++r) {
                const int e = first + 32 * w + __ffs(b) - 1;
                dst[r] = e;
                inv[e] = r;
            }
        }
        __syncthreads();
    }
    for (int r = lo + tid; r < lo + n; r += blockDim.x) src[r] = dst[r] / K_;
}
/// The sort on `st` (the counts zeroed first), the bounds and the most rows an expert has left on the device; the
/// memset's error
inline cudaError_t sort_entries(const int32_t* ids, int n_ent, int K_, int n_expert, int32_t* cnt, int32_t* cur,
                                int32_t* bounds, int32_t* max_rows, int32_t* dst, int32_t* src, int32_t* inv,
                                cudaStream_t st) {
    if (const cudaError_t e = cudaMemsetAsync(cnt, 0, (size_t) n_expert * sizeof(int32_t), st); e != cudaSuccess)
        return e;
    const unsigned blocks = (unsigned) ((n_ent + kSortThreads - 1) / kSortThreads);
    sort_count<<<blocks, kSortThreads, 0, st>>>(ids, n_ent, cnt);
    sort_scan<<<1, 32, 0, st>>>(cnt, n_expert, bounds, cur, max_rows);
    sort_scatter<<<blocks, kSortThreads, 0, st>>>(ids, n_ent, cur, src);
    sort_order<<<n_expert, kSortThreads, 0, st>>>(bounds, n_ent, K_, dst, src, inv);
    return cudaSuccess;
}

/// The CPU pool's rows into the entries' rows: parts[e] = cpu[e] where miss[e].  A block per entry.
__global__ void merge_cpu_rows(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}

/// Picture rows over a chunk's embeddings: x[r] = img[map[r]] for the rows with map[r] >= 0.  A block per row.
__global__ void put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

}   // namespace
}   // namespace lamina::kernels
