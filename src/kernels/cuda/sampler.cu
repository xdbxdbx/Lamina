// src/kernels/cuda/sampler.cu - the sampler chain, in llama.cpp's order.
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// THE ORDER IS THE WHOLE CONTENT OF THIS FILE.  llama.cpp builds its chain by walking `params.samplers`, whose
// default is { PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC, TEMPERATURE } (`common/common.h`
// at 3cf03257) - ONE penalties stage, first, and TEMPERATURE AFTER THE TRUNCATION FILTERS (issue #53); the order of
// the `case` labels in `common/sampling.cpp` is not the order the chain runs.  Every order produces a valid token, so
// only a comparison at the distribution level can tell them apart; the parity test does that against an
// independently computed distribution.
//
// `sampler_greedy_kernel` is the greedy pick, one block per token over the vocabulary (the plain argmax's callers
// take argmax_rows: verify_kernels.hpp).  The sampled chain has three implementations that pick the same token, bit
// for bit:
//   - the SPLIT top_k (default): `sampler_split_part_kernel` cuts each row into 4,096-logit blocks over the whole
//     GPU, each keeps its own top_k, and `sampler_split_merge_kernel` merges those lists and runs the tail;
//   - `sampler_one_block_kernel` (`LAMINA_SAMPLER_ONE_BLOCK=1`, and the fallback when the split cannot run or the
//     caller gives it no scratch): one block per token, `top_k` block-argmax rounds, each over the logits after the
//     previous pick;
//   - `sampler_kernel` (`LAMINA_OLD_SAMPLER=1`), the reference.
// The first two share `sampled_tail_warp` (top_p / min_p / temperature / draw on one warp).
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/per_device.cuh"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace lamina::kernels {
namespace {

constexpr int kRowThreads = 1024;   // the one-block-a-row kernels' threads: their per-warp arrays hold 32 warps
constexpr int kRowWarps = kRowThreads / 32;

// The penalty application, transcribed from `llama_sampler_penalties_apply` (its `count` an id's occurrences in the
// window, `count_in_history`).  The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive ones -
// dividing unconditionally is the natural reading of the source paper and it INVERTS the penalty on half the
// vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.
__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

/// Row t's penalty window: the last `penalty_last_n` entries of its history (hlen of them; none without a history)
__device__ __forceinline__ const int* penalty_tail(const int* history, int history_len, int t, const SamplerParams& p,
                                                   int& hlen) {
    hlen = 0;
    if (history == nullptr) return nullptr;
    hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
    if (hlen < 0) hlen = 0;
    return history + (size_t) t * history_len + (history_len - hlen);   // the window is the TAIL
}

/// The sorted window's length: the power of two at or above `hlen` (the bitonic sort's), 2^30 at most (a window
/// sample_tokens refuses: past any GPU's shared memory)
__host__ __device__ __forceinline__ int sorted_len(int hlen) {
    int n = 1;
    while (n < hlen && n < (1 << 30)) n <<= 1;
    return n;
}

/// The bitmap's words: a bit an id of the vocabulary
__host__ __device__ __forceinline__ int window_bits(int n_vocab) { return (n_vocab + 31) / 32; }

/// The longest window a hit's count scans in its copy; a longer one is sorted.  A tuning bound: up to it the scans
/// cost a row less than the sort's barriers.
constexpr int kScanWindow = 64;

/// The window's copy in words: sorted (sorted_len's) past kScanWindow entries
__host__ __device__ __forceinline__ int window_words(int hlen) { return hlen > kScanWindow ? sorted_len(hlen) : hlen; }

/// **PENALTY MEMBERSHIP AS A BITMAP, COUNTS FROM THE SORTED WINDOW.**  The window touches at most `hlen` ids of a
/// quarter-million vocabulary: the bitmap over the vocabulary is every candidate's O(1) test, and a hit's count is
/// its run in a sorted copy of the window, two binary searches, where a scan of the window a hit cost D x W compares
/// a row on one SM (6 ms a greedy row at a window of 4,096, 111 ms a one-block top_k of 20); a window of up to
/// kScanWindow entries is scanned in its copy, unsorted.  The counts, and so every sampled value, are the scan's.
/// Both live in the one-block-a-row kernels' dynamic shared memory: the bitmap (window_bits' words), then the window
/// (window_words').  Row t's, built by the whole block: returns the copy's length (every thread the same; 0: no
/// window).  It needs a NON-EMPTY window: the launch sizes the shared memory only when penalties are on, so a caller
/// handing over a history buffer with `penalty_last_n == 0` must not touch it.
__device__ __forceinline__ int penalty_window(const int* history, int history_len, int t, int n_vocab,
                                              const SamplerParams& p, unsigned* smem) {
    int hlen = 0;
    const int* h = penalty_tail(history, history_len, t, p, hlen);
    const int words = window_bits(n_vocab);
    if (h == nullptr || hlen <= 0 || words <= 0) return 0;
    int* s = reinterpret_cast<int*>(smem + words);
    const int n = window_words(hlen);
    for (int i = threadIdx.x; i < words; i += blockDim.x) smem[i] = 0u;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = i < hlen ? h[i] : INT_MAX;   // INT_MAX: no id
    __syncthreads();
    for (int i = threadIdx.x; i < hlen; i += blockDim.x)
        if (h[i] >= 0 && h[i] < n_vocab)   // an id outside the vocabulary is never a candidate
            atomicOr(&smem[h[i] >> 5], 1u << (h[i] & 31));
    for (int k = 2; n > kScanWindow && k <= n; k <<= 1)   // bitonic, ascending
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const int x = i ^ j;
                if (x > i) {
                    const int a = s[i], b = s[x];
                    if ((a > b) == ((i & k) == 0)) {
                        s[i] = b;
                        s[x] = a;
                    }
                }
            }
            __syncthreads();
        }
    __syncthreads();   // the bitmap and an unsorted copy
    return n;
}

/// v's occurrences in the window penalty_window left in `smem` (`n`: its return)
__device__ __forceinline__ int window_count(const unsigned* smem, int n_vocab, int n, int v) {
    if (n == 0 || !(smem[v >> 5] & (1u << (v & 31)))) return 0;
    const int* s = reinterpret_cast<const int*>(smem + window_bits(n_vocab));
    if (n <= kScanWindow) {
        int c = 0;
        for (int i = 0; i < n; ++i) c += s[i] == v;
        return c;
    }
    int lo = 0, hi = n;   // the first entry >= v
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (s[m] < v) lo = m + 1;
        else hi = m;
    }
    int end = lo;   // the first entry > v
    hi = n;
    while (end < hi) {
        const int m = (end + hi) >> 1;
        if (s[m] <= v) end = m + 1;
        else hi = m;
    }
    return end - lo;
}

/// v's occurrences in the window h[0, n), counted by the whole warp, a stride a lane (every lane passes the same v)
__device__ __forceinline__ int warp_history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = (int) (threadIdx.x & 31); i < n; i += 32) c += h[i] == v;
    return warp_sum(c);
}

/// **THE GREEDY ARGMAX, ONE BLOCK PER TOKEN, COVERING THE VOCABULARY.**
///
/// The grid is over tokens and the BLOCK over the vocabulary: a block reduction needs every thread of the block, so
/// the scan cannot run in a launch whose threads are tokens, where one thread would walk a row's 248,320 logits in a
/// dependent loop on one SM.
///
/// **THE TIE RULE IS THE CORRECTNESS ARGUMENT.**  A serial scan walking `v` ascending with `if (s > bv)` lets the
/// LOWEST index win a tie.  Each thread keeps that rule over its own strided subset and the reduction resolves two
/// candidates by taking the larger value and, on equality, the SMALLER index - the same total order, which
/// `sampler_parity` and the logits against llama.cpp hold it to.
__global__ void __launch_bounds__(kRowThreads) sampler_greedy_kernel(const float* __restrict__ logits, int n_vocab,
                                                                     const int* __restrict__ history, int history_len,
                                                                     const SamplerParams p, int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    extern __shared__ unsigned int penal_smem[];
    const int window = penalty_window(history, history_len, t, n_vocab, p, penal_smem);

    // `n_vocab` is the "no candidate" index: it loses every comparison to a real one, so a thread with no
    // elements contributes nothing rather than contributing a bogus zero.
    float bv = __int_as_float(0xff800000);   // -inf
    int best = n_vocab;
    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v],
                                        window_count(penal_smem, n_vocab, window, v), p);
        if (s > bv) {
            bv = s;
            best = v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(kFullMask, bv, off);
        const int oi = __shfl_down_sync(kFullMask, best, off);
        if (ov > bv || (ov == bv && oi < best)) {
            bv = ov;
            best = oi;
        }
    }
    __shared__ float sv[kRowWarps];
    __shared__ int si[kRowWarps];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = best;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) ((blockDim.x + 31) >> 5);
        float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, wv, off);
            const int oi = __shfl_down_sync(kFullMask, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        // A tie between two `-inf` candidates leaves `wi == n_vocab`, and the serial version answered 0.
        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;
    }
}

/// sampler_kernel's top_k: k rounds of a block argmax over the logits not taken yet, penalised by the window
/// penalty_window left in `penal_smem` (`window`: its return), round i's pick at sel_ids[i] and its logit at
/// sel_logit[i]; `sv` and `si` a round's per-warp results
__device__ __forceinline__ void taken_rounds(const float* l, int n_vocab, int k, const SamplerParams& p,
                                             const unsigned* penal_smem, int window, int* sel_ids, float* sel_logit,
                                             float* sv, int* si) {
    for (int i = 0; i < k; ++i) {
        // `n_vocab` is the "no candidate" index: it loses every comparison to a real one (same convention as
        // the greedy kernel, whose tie rule this reduction shares).
        float bv = __int_as_float(0xff800000);   // -inf
        int best = n_vocab;
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            bool taken = false;
            for (int j = 0; j < i; ++j)
                if (sel_ids[j] == v) {
                    taken = true;
                    break;
                }
            if (taken) continue;
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v],
                                            window_count(penal_smem, n_vocab, window, v), p);
            if (s > bv) {
                bv = s;
                best = v;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, bv, off);
            const int oi = __shfl_down_sync(kFullMask, best, off);
            if (ov > bv || (ov == bv && oi < best)) {
                bv = ov;
                best = oi;
            }
        }
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = best;
        }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) ((blockDim.x + 31) >> 5);
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, wv, off);
                const int oi = __shfl_down_sync(kFullMask, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sel_ids[i] = (wi < n_vocab) ? wi : 0;
                sel_logit[i] = wv;
            }
        }
        __syncthreads();
    }
}

/// sampler_kernel's tail on the k kept: token t's pick
__device__ __forceinline__ int sampled_pick(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p,
                                            float inv_t, int t) {
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += exp((double) sel_logit[i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += exp((double) sel_logit[i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) {
                cut = i + 1;
                break;
            }
        }
        n_keep = cut;
    }
    // ---- min_p on top_p's survivors: the descending prefix whose probability is at least `min_p` of the top
    // token's.  In logit space the threshold is `sel_logit[0] + logf(min_p)` - equivalent to `p >= min_p * p_max`
    // without the overflow an exp of raw logits risks.  0 disables, and the head itself always survives
    // (`expf(0) == 1 >= min_p` for min_p in 0..1), so the count never reaches zero.
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) {
                n_keep = i;
                break;
            }
    }
    // temperature only: the penalties were applied once, before the selection (llama.cpp's chain has one penalties
    // stage)
    auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += exp((double) scaled(i) - (double) smx);
    int pick = sel_ids[n_keep - 1];
    const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) {
            pick = sel_ids[i];
            break;
        }
    }
    return pick;
}

/// **THE SAMPLED PATH, ONE BLOCK PER TOKEN.**  The selection is `k` argmax rounds, and an argmax over the
/// vocabulary parallelises exactly like `sampler_greedy_kernel` (block over the vocab), so the rounds run back to
/// back inside a block-per-token launch: per token `k x n_vocab / 1024` plus `k` block reductions.
///
/// THE SEMANTICS ARE A SERIAL SCAN'S, EXACTLY.  Each round's argmax resolves ties to the LOWEST index (a serial
/// scan's strict `>` keeps the first maximum it meets), so the kept sequence - both its set and its order - is the
/// serial one; `top_p`'s cut reads that order in double arithmetic; temperature and the Philox draw apply after the
/// cut.  `sampler_parity` pins all of it against the host reference.
///
/// **KEPT AS THE REFERENCE, BEHIND `LAMINA_OLD_SAMPLER=1`.**  Two costs remain in it: the `taken`
/// sweep is O(k) per logit per round, O(k^2 x n_vocab) per row (47 M shared-memory compares at k = 20, 500 M at
/// 64), and the double-precision tail runs on all 1,024 threads where one warp suffices - GeForce issues FP64 at
/// 1/64 of FP32.  The kernels after this one remove both and select the same list in the same order.
__global__ void __launch_bounds__(kRowThreads) sampler_kernel(const float* __restrict__ logits, int n_vocab,
                                                              int n_tokens, const int* __restrict__ history,
                                                              int history_len, const SamplerParams p,
                                                              int* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const float* l = logits + (size_t) t * n_vocab;

    // Temperature is needed by BOTH stages below, so it is computed here; the chain still APPLIES it after
    // the truncation filters - the survivors are chosen on the raw logits and only then scaled.
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;

    // the penalty window (`sample_tokens` refuses a non-zero `penalty_last_n` without a history buffer)
    extern __shared__ unsigned int penal_smem[];
    const int window = penalty_window(history, history_len, t, n_vocab, p, penal_smem);

    // top_k in 1..kTopKMax is taken as given; 0 ("off") and anything wider mean the widest shortlist the kernel
    // keeps.  Every row writes out[t]: a verify window reads all of them.
    constexpr int KMAX = kTopKMax;
    int k = (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;

    // ---- top_k: k rounds of a block argmax over the not-yet-taken.  `sel_*` holds the kept ids and their
    // raw logits in selection order: descending by value, ties to the lower index, which is the order the
    // top_p cut below is defined over.
    __shared__ int sel_ids[KMAX];
    __shared__ float sel_logit[KMAX];
    __shared__ float sv[kRowWarps];
    __shared__ int si[kRowWarps];
    taken_rounds(l, n_vocab, k, p, penal_smem, window, sel_ids, sel_logit, sv, si);

    // ---- top_p over the top_k list (penalised logits, descending as the selection produced them), then min_p,
    // then temperature and one Philox draw - llama.cpp's order (issue #53).  Every thread computes the same chain
    // redundantly over `sel_*` - the same instructions in every thread - so they agree on `pick` and thread 0 writes
    // it.
    const int pick = sampled_pick(sel_ids, sel_logit, k, p, inv_t, t);
    if (threadIdx.x == 0) out[t] = pick;
}

// ---- the same list, in the same order, without the `taken` sweep ----
//
// THE SELECTION ORDER.  `sampler_kernel`'s rounds rank a candidate (value, id) before (value', id') when value >
// value', or value == value' and id < id' - each thread's ascending scan keeps the first maximum it meets (strict
// `>`), and the reductions resolve a tie to the lower id.  That is a strict total order (-0 and +0 compare equal and
// fall to the id, as there), so round i picks the i-th logit of the order.  NaN and -inf are never picked (`s > bv`
// from -inf fails); a round that finds nothing yields the SENTINEL (-inf, n_vocab), stored as id 0.

constexpr int kSelMax = kTopKMax;

// top_k 1..64 as given; 0 ("off") and anything wider keep 64; never more than the vocabulary
__host__ __device__ __forceinline__ int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

// (bv, bi) <- the first of (bv, bi) and (ov, oi) in the selection order
__device__ __forceinline__ void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

// The first of the warp's 32 candidates, left in EVERY lane.  An XOR butterfly is exact here: "the first of two" is
// associative and commutative in a strict total order (two lanes never hold different candidates that compare
// equal - an id is in one lane at most, and two sentinels are the same pair), so every lane ends with the same pair.
__device__ __forceinline__ void warp_first(float& bv, int& bi) { warp_argmax(bv, bi); }

/// **THE TAIL ON ONE WARP, WITH `sampler_kernel`'S ARITHMETIC.**  `sel_ids` / `sel_logit` (shared, `k` entries) are
/// the top_k list in selection order; the 32 lanes of one warp call this and lane 0 writes `out[t]`.  The old tail
/// ran on all 1,024 threads, each computing the same ~4k double `exp`s - FP64 issues at 1/64 of FP32 on GeForce.
/// Here the lanes share the `exp`s (one per entry, into `ex`) and then the quotients, and lane 0 alone runs the two
/// ORDERED sums and the two cumulative scans.  Every double is the one the old chain computed: the same `exp` of
/// the same argument, the sums in the same order, `cum += e / sum` with the same correctly rounded quotient - so
/// the cut, the survivors and the pick are the same.  (`n_keep == 0`, reachable only with min_p > 1, which the
/// callers clamp, read `sel_ids[-1]` in the old tail; it reads `sel_ids[0]` here.)
__device__ void sampled_tail_warp(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p, int t,
                                  int* __restrict__ out, double* ex) {
    const int lane = (int) (threadIdx.x & 31);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        for (int i = lane; i < k; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < k; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();   // lane 0 has read every `ex` before it is overwritten
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) {
                    cut = i + 1;
                    break;
                }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        n_keep = cut;
        __syncwarp();   // `ex` is written again below
    }
    // min_p on top_p's survivors, as in `sampler_kernel` (every lane, the same float arithmetic)
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) {
                n_keep = i;
                break;
            }
    }
    // temperature, then one Philox draw
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    if (lane == 0) {
        int pick = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
        const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
        double cum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) {
                pick = sel_ids[i];
                break;
            }
        }
        out[t] = pick;
    }
}

/// **THE ONE-BLOCK SAMPLED PATH: `sampler_kernel` WITHOUT THE `taken` SWEEP.**  Round i's candidates are the logits
/// strictly AFTER round i-1's pick in the selection order, `s < prev_v || (s == prev_v && v > prev_i)`, which is
/// exactly the set `taken` left: the picks so far are the first i of the order, so what comes after the last one is
/// what has not been picked.  The round is then the same block argmax with the same tie rule, so the list is the
/// same list in the same order.  An empty round leaves (-inf, id 0) as before, and every round after it is empty
/// in both versions (nothing after -inf beats -inf).  O(k x n_vocab) per row instead of O(k^2 x n_vocab), then warp
/// 0 runs the tail.  `LAMINA_SAMPLER_ONE_BLOCK=1`, and the fallback when the split path cannot run.
__global__ void __launch_bounds__(kRowThreads) sampler_one_block_kernel(const float* __restrict__ logits, int n_vocab,
                                                                        const int* __restrict__ history,
                                                                        int history_len, const SamplerParams p,
                                                                        int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;

    extern __shared__ unsigned int penal_smem[];
    const int window = penalty_window(history, history_len, t, n_vocab, p, penal_smem);

    const int k = sampled_k(p.top_k, n_vocab);
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ float sv[kRowWarps];
    __shared__ int si[kRowWarps];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    for (int i = 0; i < k; ++i) {
        float bv = __int_as_float(0xff800000);   // -inf
        int best = n_vocab;
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v],
                                            window_count(penal_smem, n_vocab, window, v), p);
            if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) {
                bv = s;
                best = v;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, bv, off);
            const int oi = __shfl_down_sync(kFullMask, best, off);
            if (ov > bv || (ov == bv && oi < best)) {
                bv = ov;
                best = oi;
            }
        }
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = best;
        }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) ((blockDim.x + 31) >> 5);
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, wv, off);
                const int oi = __shfl_down_sync(kFullMask, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sel_ids[i] = (wi < n_vocab) ? wi : 0;
                sel_logit[i] = wv;
            }
        }
        __syncthreads();
        // An empty round leaves (-inf, 0): nothing comes after it, as nothing was left untaken.
        prev_v = sel_logit[i];
        prev_i = sel_ids[i];
    }
    if (warp != 0) return;
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

// ---- THE SPLIT top_k.  `sampler_kernel` and the one-block kernel keep a row on ONE SM and walk its 248,320 logits
// k times.  Here a warp keeps the top_k of 1,024 logits held in registers, four warps make a block of
// 4,096 logits that merges their lists, and a row is 61 such blocks over the whole GPU; one warp per row then
// merges the 61 lists and runs the tail.  Exact, because the first k of a union are within the first k of each part
// and a merge of ordered lists is ordered - the selection order being a strict total order (above).
constexpr int kSplitPerLane = 32;                    // logits per lane, in registers
constexpr int kSplitWarpSpan = 32 * kSplitPerLane;   // 1,024 logits per warp
constexpr int kSplitWarps = 4;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;   // 4,096 logits per block
static_assert(kSplitBlockSpan == kTopKListSpan);
constexpr int kSplitMaxBlocks = 64;   // lists the merge holds: n_vocab <= 262,144
constexpr int kSplitMaxRows = 64;     // rows per split launch

/// Merge `nl` (<= 64) lists of `k` candidates - list L at `lists[L * stride]`, each in the selection order and
/// padded with sentinels - into their first `k`: `sink(i, value, id)` runs in every lane for i = 0..k-1 with the
/// same pair.  Lane owns lists `lane` and `lane + 32`; a round takes the first of all heads and advances the list
/// it came from.  An id is in one list at most (the lists cover disjoint logits), so exactly one head matches.
template <typename Sink>
__device__ __forceinline__ void warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                 Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        take_first(bv, bi, hv[1], hi[1]);
        warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

/// **SPLIT STAGE 1: THE top_k OF EACH 4,096-LOGIT BLOCK.**  Grid (blocks per row, rows), 128 threads.  Each warp
/// loads its 1,024 penalised logits once into registers (lane + 32 j: every load is one coalesced 128-byte line)
/// and runs `k` warp-argmax rounds over them with the threshold of `sampler_one_block_kernel` - no shared memory
/// and no block barrier per round.  Warp 0 then merges the four warp lists into the block's list in `cand`
/// (row-major: row t, block b, entry i at `(t * n_blocks + b) * k + i`, as (id, value bits)).  The logits may be the
/// vocabulary's part from block `block0` on (`n_vocab` ids a row of `vocab`): its lists in the whole row's places,
/// their ids the vocabulary's.
__global__ void __launch_bounds__(kSplitWarps * 32)
sampler_split_part_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                          int history_len, const SamplerParams p, int k, int n_blocks, int block0, int vocab,
                          int2* __restrict__ cand) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSplitBlockSpan;

    int hlen = 0;
    const int* hrow = penalty_tail(history, history_len, t, p, hlen);
    // The membership bitmap of THIS BLOCK'S 4,096 logits (512 bytes, not the vocabulary's 31 KB): the same test, and
    // each hit's exact count over the whole window, taken before the logits load (warp_history_count, by the warp
    // whose logits hold it) into `counts` by its offset in the block: the register loop below reads it alone.
    __shared__ unsigned int bits[kSplitBlockSpan / 32];
    extern __shared__ int counts[];   // kSplitBlockSpan, launched with a window alone
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSplitBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kSplitBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
        constexpr int kWarpWords = kSplitWarpSpan / 32;   // word w holds offsets 32 w + lane
        for (int w = warp * kWarpWords; w < (warp + 1) * kWarpWords; ++w)
            for (unsigned hits = bits[w]; hits != 0; hits &= hits - 1) {
                const int b = 32 * w + __ffs((int) hits) - 1;
                const int c = warp_history_count(hrow, hlen, blo + b);
                if (lane == 0) counts[b] = c;
            }
        __syncwarp();
    }

    // This warp's logits, penalised: `apply_penalties` with a zero count returns the logit unchanged, so only the
    // bitmap's hits go through it.  Past the vocabulary: -inf, which no round picks.
    const int lo = blo + warp * kSplitWarpSpan;
    float s[kSplitPerLane];
#pragma unroll
    for (int j = 0; j < kSplitPerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? (p.logit_bias ? l[v] + p.logit_bias[v] : l[v]) : __int_as_float(0xff800000);
    }
    if (use_bits) {
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v = lo + 32 * j + lane, b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31)))) s[j] = apply_penalties(s[j], counts[b], p);
        }
    }

    __shared__ int2 wl[kSplitWarps][kSelMax];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        // two chains (even and odd j), each walked in ascending id with a strict `>`, so each keeps its first in
        // the order; `take_first` then orders the two
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) {
                b0 = x0;
                i0 = v0;
            }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) {
                b1 = x1;
                i1 = v1;
            }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;   // the same in every lane: nothing left in these 1,024 logits
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);   // sentinels
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * n_blocks + block0 + blockIdx.x) * k;
        const int id0 = block0 * kSplitBlockSpan;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id < n_vocab ? id0 + id : vocab, __float_as_int(v));
        });
    }
}

/// **SPLIT STAGE 2: ONE WARP PER ROW MERGES THE BLOCK LISTS, THEN RUNS THE TAIL.**  The row's lists (at most 64 x
/// 64 entries, 32 KB) are copied to shared memory, merged into the row's top_k list, and `sampled_tail_warp` picks.
__global__ void __launch_bounds__(32) sampler_split_merge_kernel(const int2* __restrict__ cand, int n_blocks,
                                                                 int n_vocab, const SamplerParams p, int k,
                                                                 int* __restrict__ out) {
    const int t = blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    const int2* src = cand + (size_t) t * n_blocks * k;
    for (int e = lane; e < n_blocks * k; e += 32) lists[e] = src[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, k, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) {
            sel_ids[i] = id < n_vocab ? id : 0;
            sel_logit[i] = v;
        }
    });
    __syncwarp();
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

// Which sampled path runs, read once: `LAMINA_OLD_SAMPLER=1` is `sampler_kernel`,
// `LAMINA_SAMPLER_ONE_BLOCK=1` the one-block kernel; by default the split top_k wherever it applies.
enum class SampledPath { Split, OneBlock, Old };

bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}

SampledPath sampled_path() {
    static const SampledPath path = env_flag("LAMINA_OLD_SAMPLER")         ? SampledPath::Old
                                    : env_flag("LAMINA_SAMPLER_ONE_BLOCK") ? SampledPath::OneBlock
                                                                           : SampledPath::Split;
    return path;
}

/// Lets `Kernel` take `bytes` of dynamic shared memory.  Without the opt-in a launch takes 48 KB less the kernel's
/// static shared memory (cudaFuncAttributes' maxDynamicSharedSizeBytes); past that (a vocabulary past ~380,000 ids, a
/// window past ~4,000 at the engine's) the attribute is raised, up to what this GPU gives a block, or the call is
/// refused
template <auto Kernel> void fit_window_smem(size_t bytes, int n_vocab, int window) {
    constexpr size_t kDefaultSmem = 48 * 1024;
    static PerDevice<int> static_bytes;   // the kernel's static shared memory + 1 (PerDevice's 0: not read yet)
    if (bytes == 0) return;
    const size_t fixed = (size_t) static_bytes.get("sample_tokens", [](int) {
        cudaFuncAttributes fa{};
        if (const cudaError_t e = cudaFuncGetAttributes(&fa, Kernel); e != cudaSuccess) {
            (void) cudaGetLastError();
            cuda_failed("sample_tokens: the kernel's shared memory: %s", cudaGetErrorString(e));
        }
        return (int) fa.sharedSizeBytes + 1;
    }) - 1;
    if (bytes + fixed <= kDefaultSmem) return;
    int dev = 0, optin = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (e != cudaSuccess) cuda_failed("sample_tokens: the penalty window's shared memory: %s", cudaGetErrorString(e));
    if (bytes + fixed > (size_t) optin)
        refuse("sample_tokens: a penalty window of %d over %d ids takes %zu bytes of shared memory, past the %d this "
               "GPU gives a block",
               window, n_vocab, bytes + fixed, optin);
    if ((e = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes)) != cudaSuccess)
        cuda_failed("sample_tokens: the penalty window's shared memory: %s", cudaGetErrorString(e));
}

}   // namespace

namespace {

int split_blocks(int n_ids) { return (n_ids + kSplitBlockSpan - 1) / kSplitBlockSpan; }

// a temperature under 1e-30 (or NaN) is greedy: from ~1e-37 on, logit / T overflows and the softmax turns NaN, which
// drew the last kept candidate; down to 1e-30 the softmax is already greedy but for exact ties
bool draws(const SamplerParams& p) { return !p.greedy && p.temperature >= 1e-30f; }

// the penalty window sample_tokens counts in, in ids
int penalty_window(const SamplerParams& p, const int* history, int history_len) {
    if (history == nullptr || history_len <= 0 || p.penalty_last_n <= 0) return 0;
    return p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
}

void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed((std::string(what) + ": %s").c_str(), cudaGetErrorString(e));
}

}   // namespace

bool samples_by_lists(const SamplerParams& p, const int* history, int n_tokens, int n_vocab) {
    return draws(p) && history == nullptr && p.logit_bias == nullptr && sampled_path() == SampledPath::Split &&
           split_blocks(n_vocab) <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows;
}

void top_k_lists(const float* logits, int n_tokens, int first, int n_rows, int n_vocab, const int* history,
                 int history_len, const SamplerParams& p, void* lists, void* stream) {
    if (n_tokens <= 0 || n_rows <= 0) return;
    if (first % kSplitBlockSpan != 0 || first + n_rows > n_vocab)
        refuse("top_k_lists: ids %d to %d of %d (a part starts at a multiple of %d)", first, first + n_rows, n_vocab,
               kSplitBlockSpan);
    const size_t counts = penalty_window(p, history, history_len) > 0 ? kSplitBlockSpan * sizeof(int) : 0;
    sampler_split_part_kernel<<<dim3((unsigned) split_blocks(n_rows), (unsigned) n_tokens), kSplitWarps * 32, counts,
                                (cudaStream_t) stream>>>(logits, n_rows, history, history_len, p,
                                                         sampled_k(p.top_k, n_vocab), split_blocks(n_vocab),
                                                         first / kSplitBlockSpan, n_vocab, static_cast<int2*>(lists));
    launched("top_k_lists launch");
}

void copy_top_k_lists(void* dst, const void* src, int n_tokens, int first, int n_vocab, const SamplerParams& p,
                      void* stream) {
    const int64_t k = sampled_k(p.top_k, n_vocab), row = split_blocks(n_vocab) * k, at = first / kSplitBlockSpan * k;
    constexpr int kCopies = 8;   // a launch's at most
    MappedCopy c[kCopies];
    for (int t0 = 0; t0 < n_tokens; t0 += kCopies) {
        const int n = n_tokens - t0 < kCopies ? n_tokens - t0 : kCopies;
        for (int i = 0; i < n; ++i) {
            const int64_t o = (t0 + i) * row + at;
            c[i] = {static_cast<int2*>(dst) + o, static_cast<const int2*>(src) + o,
                    (row - at) * (int64_t) (sizeof(int2) / sizeof(int32_t))};
        }
        copy_from_mapped_multi(c, n, stream);
    }
}

void sample_from_lists(const void* lists, int n_tokens, int n_vocab, const SamplerParams& p, int* out, void* stream) {
    if (n_tokens <= 0) return;
    sampler_split_merge_kernel<<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
        static_cast<const int2*>(lists), split_blocks(n_vocab), n_vocab, p, sampled_k(p.top_k, n_vocab), out);
    launched("sample_from_lists launch");
}

size_t sample_tokens_scratch_bytes(int n_tokens, int n_vocab) {
    const int n_blocks = split_blocks(n_vocab);
    return n_tokens > 0 && n_vocab > 0 && n_blocks <= kSplitMaxBlocks
               ? (size_t) n_tokens * (size_t) n_blocks * kSelMax * sizeof(int2)
               : 0;
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p_in, int* out, void* stream, void* scratch) {
    SamplerParams p = p_in;
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        refuse("sample_tokens: penalty_last_n %d needs a history (got %p, len %d)", p.penalty_last_n,
               (const void*) history, history_len);
    }
    // the one-block kernels' penalty_window: the bitmap, then the sorted window
    const int window = penalty_window(p, history, history_len);
    const size_t shmem =
        window > 0 ? ((size_t) window_bits(n_vocab) + (size_t) window_words(window)) * sizeof(unsigned) : 0;
    if (!draws(p)) {
        // One block per token over the vocabulary.  See `sampler_greedy_kernel`.
        fit_window_smem<sampler_greedy_kernel>(shmem, n_vocab, window);
        sampler_greedy_kernel<<<(unsigned) n_tokens, kRowThreads, shmem, (cudaStream_t) stream>>>(
            logits, n_vocab, history, history_len, p, out);
    } else if (sampled_path() == SampledPath::Old) {
        // The same block-per-token shape: the selection's k argmax rounds reduce inside the block.  See
        // `sampler_kernel`'s header for what the old one-thread-per-token launch cost.
        fit_window_smem<sampler_kernel>(shmem, n_vocab, window);
        sampler_kernel<<<(unsigned) n_tokens, kRowThreads, shmem, (cudaStream_t) stream>>>(
            logits, n_vocab, n_tokens, history, history_len, p, out);
    } else {
        // The split top_k by default: stage 1 over (61 blocks x rows) for 248,320 logits, stage 2 one warp per
        // row.  The one-block kernel when asked for, or when the split cannot run: a wider vocabulary than the merge
        // holds, more than `kSplitMaxRows` rows (the engine samples at most a verify window), no scratch.
        if (scratch != nullptr && sampled_path() == SampledPath::Split && split_blocks(n_vocab) <= kSplitMaxBlocks &&
            n_tokens <= kSplitMaxRows) {
            top_k_lists(logits, n_tokens, 0, n_vocab, n_vocab, history, history_len, p, scratch, stream);
            sample_from_lists(scratch, n_tokens, n_vocab, p, out, stream);
        } else {
            fit_window_smem<sampler_one_block_kernel>(shmem, n_vocab, window);
            sampler_one_block_kernel<<<(unsigned) n_tokens, kRowThreads, shmem, (cudaStream_t) stream>>>(
                logits, n_vocab, history, history_len, p, out);
        }
    }
    launched("sample_tokens launch");
}

namespace {

constexpr int kFlagParts = 16;   // the blocks a row's scan is split over

/// flags[row] |= 1 where the block's part of the row (n floats) holds a NaN or an infinity
__global__ void __launch_bounds__(256) rows_nonfinite_kernel(const float* __restrict__ logits, int n,
                                                             int32_t* __restrict__ flags) {
    const float* l = logits + (size_t) blockIdx.y * (size_t) n;
    const int span = (n + kFlagParts - 1) / kFlagParts, lo = (int) blockIdx.x * span, hi = min(n, lo + span);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) bad |= !(fabsf(l[v]) <= FLT_MAX);
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicOr(&flags[blockIdx.y], 1);
}

}   // namespace

void rows_nonfinite(const float* logits, int n_rows, int n, int32_t* flags, void* stream) {
    if (n_rows <= 0) return;
    cudaMemsetAsync(flags, 0, (size_t) n_rows * sizeof(int32_t), (cudaStream_t) stream);
    rows_nonfinite_kernel<<<dim3(kFlagParts, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(logits, n, flags);
    launched("rows_nonfinite launch");
}

}   // namespace lamina::kernels
