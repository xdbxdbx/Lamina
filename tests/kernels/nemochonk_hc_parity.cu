// NemoChonk's hyper-connection kernel (k_hc) against FP64: a write alone, a write with one and two reads, a read
// without a write, a write of two outputs' sum, at row widths below, at and between multiples of its block; the other
// rows of a call left as they were.
#include "../../src/nemochonk/nemochonk_kernels.cuh"
#include "parity.hpp"

#include <algorithm>
#include <functional>
#include <random>

namespace {

constexpr double kTolerance = 1e-6;
constexpr float kEps = 1e-5f;
constexpr int S = nck::kStreams;

struct Rows {
    std::vector<double> streams, r0, r1;
};

/// the reference: row t's streams hs [S][n] after the write, and the normed reads of them
Rows reference(const std::vector<float>& hs, int n, int T, const std::vector<float>* upd, const std::vector<float>& mix,
               const std::vector<float>& w, const std::vector<float>& a, const std::vector<float>& b,
               const std::vector<float>& na, const std::vector<float>& nb) {
    Rows out{std::vector<double>(hs.begin(), hs.end()), std::vector<double>((size_t) T * n),
             std::vector<double>((size_t) T * n)};
    for (int t = 0; t < T; ++t) {
        double* row = out.streams.data() + (size_t) t * S * n;
        if (upd)
            for (int c = 0; c < n; ++c) {
                double v[S];
                for (int i = 0; i < S; ++i) {
                    v[i] = (double) w[i] * (*upd)[(size_t) t * n + c];
                    for (int k = 0; k < S; ++k) v[i] += (double) mix[k + S * i] * row[k * n + c];
                }
                for (int i = 0; i < S; ++i) row[i * n + c] = v[i];
            }
        const auto read = [&](const std::vector<float>& rw, const std::vector<float>& norm, std::vector<double>& o) {
            double ss = 0;
            for (int c = 0; c < n; ++c) {
                double v = 0;
                for (int i = 0; i < S; ++i) v += (double) rw[i] * row[i * n + c];
                o[(size_t) t * n + c] = v;
                ss += v * v;
            }
            for (int c = 0; c < n; ++c) o[(size_t) t * n + c] *= norm[c] / std::sqrt(ss / n + (double) kEps);
        };
        read(a, na, out.r0);
        read(b, nb, out.r1);
    }
    return out;
}

bool close(const std::vector<double>& want, const std::vector<float>& got, const char* what, int n, int T, int reads) {
    const double e = rel_l1(want, got);
    if (e <= kTolerance) return true;
    std::fprintf(stderr, "%d wide, %d rows, %d reads: %s differ from FP64 by %.2e\n", n, T, reads, what, e);
    return false;
}

bool rows(int n, int T, int writes, int reads) {
    std::mt19937 rng(17);
    std::normal_distribution<float> nd;
    const auto sample = [&](size_t count) {
        std::vector<float> v(count);
        std::generate(v.begin(), v.end(), [&] { return nd(rng); });
        return v;
    };
    const size_t xn = (size_t) T * n;
    const std::vector<float> hs = sample(xn * S), upd = sample(xn), upd2 = sample(xn), mix = sample(S * S),
                             w = sample(S), a = sample(S), b = sample(S), na = sample(n), nb = sample(n);
    std::vector<float> sum = upd;
    if (writes > 1) std::transform(upd.begin(), upd.end(), upd2.begin(), sum.begin(), std::plus<float>());
    DevBuf<float> d_hs(hs), d_upd(upd), d_upd2(upd2), d_mix(mix), d_w(w), d_a(a), d_b(b), d_na(na), d_nb(nb), x(xn),
        xr(xn);
    const nck::HcWrite wr =
        writes ? nck::HcWrite{d_mix.p, d_w.p, d_upd.p, writes > 1 ? d_upd2.p : nullptr} : nck::HcWrite{};
    const nck::HcRead r0 = reads > 0 ? nck::HcRead{d_a.p, d_na.p, x.p} : nck::HcRead{},
                      r1 = reads > 1 ? nck::HcRead{d_b.p, d_nb.p, xr.p} : nck::HcRead{};
    nck::k_hc<<<T, nck::kRowThreads, nck::hc_smem(n, reads)>>>(d_hs.p, n, wr, r0, r1, kEps);
    check(cudaGetLastError(), "k_hc");
    const Rows want = reference(hs, n, T, writes ? &sum : nullptr, mix, w, a, b, na, nb);
    return close(want.streams, d_hs.get(), "the streams", n, T, reads) &&
           (reads < 1 || close(want.r0, x.get(), "the first read's rows", n, T, reads)) &&
           (reads < 2 || close(want.r1, xr.get(), "the second read's rows", n, T, reads));
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int n : {256, 1024, 3072, 3328})
        for (int T : {1, 3, 200})
            for (int reads : {0, 1, 2})
                for (int writes : {1, 2})
                    if (!rows(n, T, writes, reads)) return 1;
    if (!rows(3072, 3, 0, 1)) return 1;
    std::printf("nemochonk_hc_parity: PASS\n");
    return 0;
}
