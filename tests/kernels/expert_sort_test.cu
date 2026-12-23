// A prompt chunk's routed entries sorted by expert (expert_groups.cuh's sort_entries) against a stable sort on the
// host: the experts' bounds, their rows in the entries' order, each entry's row, the most rows; experts without rows,
// one with a token's several entries, more entries than a block's bits.
#include "lamina/kernels/expert_groups.cuh"
#include "parity.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace K = lamina::kernels;

bool sorted(int tokens, int top_k, int experts, bool crowded) {
    const int n = tokens * top_k;
    std::mt19937 rng(17);
    std::vector<int32_t> ids((size_t) n);
    for (int32_t& x : ids) x = (int32_t) (rng() % (unsigned) experts);
    if (crowded)   // (most entries on the last expert)
        for (int32_t& x : ids) x = rng() % 16 != 0 ? experts - 1 : x;
    std::vector<int32_t> dst((size_t) n), src(dst.size()), inv(dst.size()), bounds((size_t) experts + 1);
    std::iota(dst.begin(), dst.end(), 0);
    std::stable_sort(dst.begin(), dst.end(), [&](int32_t a, int32_t b) { return ids[(size_t) a] < ids[(size_t) b]; });
    for (int r = 0; r < n; ++r) {
        src[(size_t) r] = dst[(size_t) r] / top_k;
        inv[(size_t) dst[(size_t) r]] = r;
        ++bounds[(size_t) ids[(size_t) r] + 1];
    }
    const int most = *std::max_element(bounds.begin(), bounds.end());
    std::partial_sum(bounds.begin(), bounds.end(), bounds.begin());

    DevBuf<int32_t> d_ids(ids), cnt((size_t) experts), cur((size_t) experts), d_bounds(bounds.size()), max_rows(1),
        d_dst(dst.size()), d_src(src.size()), d_inv(inv.size());
    check(K::sort_entries(d_ids.p, n, top_k, experts, cnt.p, cur.p, d_bounds.p, max_rows.p, d_dst.p, d_src.p, d_inv.p,
                          nullptr),
          "sort_entries");
    check(cudaGetLastError(), "sort_entries' launches");
    if (d_bounds.get() == bounds && d_dst.get() == dst && d_src.get() == src && d_inv.get() == inv &&
        max_rows.get()[0] == most)
        return true;
    std::fprintf(stderr, "%d tokens, %d of %d experts%s: not the stable sort\n", tokens, top_k, experts,
                 crowded ? ", most on one" : "");
    return false;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    for (const bool crowded : {false, true}) {
        for (const int tokens : {1, 9, 33, 1024, 4096})
            if (!sorted(tokens, 10, 512, crowded)) return 1;
        if (!sorted(777, 8, 256, crowded) || !sorted(20000, 8, 128, crowded)) return 1;
    }
    return 0;
}
