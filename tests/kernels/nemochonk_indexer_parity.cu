// NemoChonk's indexer against integer dot products and a stable sort. Scores are exactly representable.  Its query's
// layer norm against FP64, for a window's rows and a chunk's.
#include "../../src/nemochonk/nemochonk_kernels.cuh"
#include "parity.hpp"

#include <algorithm>
#include <numeric>
#include <random>

namespace {

bool layer_norm(int n, int T) {
    constexpr double kTolerance = 1e-6;
    constexpr float kEps = 1e-5f;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.25f, 1.f);   // (a mean of its own)
    const auto sample = [&](size_t count) {
        std::vector<float> v(count);
        std::generate(v.begin(), v.end(), [&] { return nd(rng); });
        return v;
    };
    const std::vector<float> x = sample((size_t) T * n), w = sample(n), b = sample(n);
    DevBuf<float> d_x(x), d_w(w), d_b(b), y(x.size());
    nck::k_layer_norm<<<T, nck::layer_norm_threads(T), nck::layer_norm_smem(n)>>>(d_x.p, d_w.p, d_b.p, y.p, n, kEps);
    check(cudaGetLastError(), "k_layer_norm");
    std::vector<double> want(x.size());
    for (int t = 0; t < T; ++t) {
        const float* row = x.data() + (size_t) t * n;
        double s = 0, s2 = 0;
        for (int c = 0; c < n; ++c) s += row[c], s2 += (double) row[c] * row[c];
        const double mean = s / n, scale = 1 / std::sqrt(s2 / n - mean * mean + (double) kEps);
        for (int c = 0; c < n; ++c) want[(size_t) t * n + c] = (row[c] - mean) * scale * w[c] + b[c];
    }
    const double e = rel_l1(want, y.get());
    if (e <= kTolerance) return true;
    std::fprintf(stderr, "layer norm, %d wide, %d rows: %.2e from FP64\n", n, T, e);
    return false;
}

/// `nr` rows from the second of nr + 1 on, R a block, each over the cells it sees
template <int R> bool scores(int heads, int nr) {
    constexpr int cells = 2300, top_k = 2048, dim = nck::kIdxDim;
    const int rows = nr + 1, pos0 = cells - rows;
    std::mt19937 rng(31);
    auto sample = [&] { return (float) ((int) (rng() % 7) - 3); };
    std::vector<float> q((size_t) rows * heads * dim), w((size_t) rows * heads);
    std::generate(q.begin(), q.end(), sample);
    std::generate(w.begin(), w.end(), sample);
    std::vector<__half> keys(cells * dim);
    for (auto& x : keys) x = __float2half(sample());
    DevBuf<float> query(q), weights(w), out((size_t) nr * cells);
    DevBuf<__half> key(keys);
    DevBuf<int32_t> pos(std::vector<int32_t>{pos0});
    nck::k_scores<R><<<dim3(2, (nr + R - 1) / R), nck::kScoreCells>>>(query.p, weights.p, heads, key.p, pos.p, top_k, 1,
                                                                      nr, 1.f, out.p, cells);
    check(cudaGetLastError(), "k_scores");
    const auto got = out.get();
    for (int r = 0; r < nr; ++r)
        for (int c = 0; c <= pos0 + 1 + r; ++c) {
            float expected = 0;
            for (int h = 0; h < heads; ++h) {
                const size_t at = (size_t) (1 + r) * heads + h;
                float dot = 0;
                for (int d = 0; d < dim; ++d) dot += q[at * dim + d] * __half2float(keys[(size_t) c * dim + d]);
                expected += std::max(dot, 0.f) * w[at];
            }
            const float score = got[(size_t) r * cells + c];
            if (score == expected) continue;
            std::fprintf(stderr, "%d heads, row %d of %d, %d a block, cell %d: score %g, expected %g\n", heads, r, nr,
                         R, c, score, expected);
            return false;
        }
    return true;
}

bool picks(int n, int k, int bins) {
    std::mt19937 rng(42);
    std::vector<float> row(n);
    for (float& x : row) x = (float) ((int) (rng() % bins) - bins / 2);
    std::vector<int32_t> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return row[a] > row[b]; });
    expected.resize(k);
    std::sort(expected.begin(), expected.end());

    DevBuf<float> input(row);
    DevBuf<int32_t> pos(std::vector<int32_t>{n - 1}), out(k);
    nck::k_select<<<1, nck::kSelectThreads>>>(input.p, n, pos.p, k, 0, out.p);
    check(cudaGetLastError(), "k_select");
    const auto got = out.get();
    for (int i = 0; i < k; ++i) {
        if (got[i] == expected[i]) continue;
        std::fprintf(stderr, "%d cells, k=%d, %d bins: pick %d is %d, expected %d\n", n, k, bins, i, got[i],
                     expected[i]);
        return false;
    }
    return true;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int heads : {1, 4, 8})
        if (!scores<1>(heads, 1) || !scores<2>(heads, 2) || !scores<4>(heads, 3) ||
            !scores<nck::kScoreRows>(heads, 8) || !scores<nck::kScoreRows>(heads, 21))
            return 1;
    for (int n : {256, 1000, 3072, 3328})
        for (int T : {1, 3, 200})
            if (!layer_norm(n, T)) return 1;
    for (int n : {2049, 4095, 4096, 4097, 8194, 63085, 131072})
        for (int bins : {1, 7, 1000000})
            if (!picks(n, 2048, bins)) return 1;
    return picks(8193, 4097, 1) && picks(4097, 1, 3) ? 0 : 1;
}
