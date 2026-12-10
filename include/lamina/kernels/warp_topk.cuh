// include/lamina/kernels/warp_topk.cuh - a warp's top K of its 32 V values, largest first, the lowest index among
// equal ones (the routers' expert picks).
#pragma once

#include "lamina/kernels/order_key.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace lamina::kernels {

/// values[i] of a lane holds index lane + 32 i; values above -INFINITY, no NaN and no -0 (the reductions compare
/// order_key's integers, which order -0 below +0), each pick left -INFINITY.  Each round every lane calls pick(rank,
/// index, value) with the round's winner.  A lane keeps its own best, two warp reductions find the round's, and only
/// the winning lane rescans (a store to values[index / 32] at a runtime index would keep the values in a stack frame).
template <int V, int K, class Pick>
__device__ __forceinline__ void warp_topk(float (&values)[V], int lane, Pick&& pick) {
    static_assert(K <= 32 * V, "no more picks than values");
    float lbest = values[0];
    int li = 0;
    const auto rescan = [&] {
        lbest = values[0];
        li = 0;
#pragma unroll
        for (int i = 1; i < V; ++i)
            if (values[i] > lbest) {
                lbest = values[i];
                li = i;
            }
    };
    rescan();
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        const unsigned mine = order_key(lbest);
        const unsigned top = __reduce_max_sync(0xffffffffu, mine);
        const int index = __reduce_min_sync(0xffffffffu, mine == top ? lane + li * 32 : 0x7fffffff);
        if ((index & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i)
                if (i == li) values[i] = -INFINITY;
            rescan();
        }
        pick(rank, index, order_key_float(top));
    }
}

}   // namespace lamina::kernels
