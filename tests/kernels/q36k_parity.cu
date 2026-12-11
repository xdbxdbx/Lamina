// q36k_parity: the qwen35 path's decode kernels (src/qwen35/q36_kernels.cuh) against the kernels they replace, bit for
// bit, on synthetic activations (the engine runs them for windows of up to 8 rows):
//   * k_add_rms_q: x += y, h = rms(x) * w and h's q8_1 image, against q36_engine_kernels.cuh's k_add_rms and
//     native_quantize_q8_1 (1-8 rows of 5120, 2048 and 256; rows of other magnitudes, a row of zeros);
//   * k_moe_out_small: the MoE block's end against k_moe_out, and the next layer's q8_1 image against
//     native_quantize_q8_1 where it writes one (8, 15 and 1 picks; with and without the next norm; the picks in entry
//     order and through a row table; the shared expert's gate in every row or every other);
//   * k_route_group<HY>: the router's top 8 of 256 experts and their grouping against native_router_topk and
//     group_serial (rows of 256 logits and of 257, the shared expert's gate last; ties and a NaN), every expert
//     resident and some without a slot; group_rank<HY> against group_serial on the same picks.
#include "../../src/qwen35/q36_attn.cuh"   // (the old kernels' file reads it)
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/gdn_norm.cuh"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/q8_halves.cuh"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "../../src/qwen35/q36_kernels.cuh"   // first, as q36_engine.cu includes it
#include "../../src/qwen35/q36_types.hpp"
#include "lamina/kernels/mrope.hpp"   // mrope_pos, which k_attn_prep reads

namespace {
using lamina::kernels::block128_sum;
using lamina::kernels::gated;
using lamina::kernels::sigmoid_expf;
using lamina::kernels::silu_expf;
using lamina::kernels::silu_rn;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;
using lamina::qwen35::kChunkCells;   // (the constants q36_engine.cu's kernel block takes)
using lamina::qwen35::kConvTile;
using lamina::qwen35::kKvQ8Row;
using lamina::qwen35::kThreads;
#include "../../src/qwen35/q36_engine_kernels.cuh"   // the old kernels, where q36_engine.cu has them
}   // namespace

namespace {

namespace K = lamina::kernels;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "%s failed: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);                   \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

std::mt19937 rng(1234);
int g_checks = 0, g_fail = 0;
cudaStream_t g_st = nullptr;   // (the shared kernels take an explicit stream)

std::vector<float> normal(size_t n, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (float& f : v) f = d(rng);
    return v;
}

template <class T> T* up(const std::vector<T>& v) {
    T* d = nullptr;
    CK(cudaMalloc((void**) &d, v.size() * sizeof(T) + 16));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
void* zeros(size_t bytes) {
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes + 16));
    CK(cudaMemset(d, 0, bytes + 16));
    return d;
}

/// The two device buffers' first `bytes` alike
void same(const void* a, const void* b, size_t bytes, const std::string& what, bool written = true) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    ++g_checks;
    if (written && bytes > 0 && std::all_of(ha.begin(), ha.end(), [](uint8_t c) { return c == 0; })) {   // (zeros
                                                                                                         // alike:
                                                                                                         // nothing
                                                                                                         // ran)
        std::printf("  FAIL %s: nothing written\n", what.c_str());
        ++g_fail;
        return;
    }
    if (std::memcmp(ha.data(), hb.data(), bytes) == 0) return;
    size_t i = 0;
    while (ha[i] == hb[i]) ++i;
    std::printf("  FAIL %s: first difference at byte %zu of %zu\n", what.c_str(), i, bytes);
    ++g_fail;
}

void add_rms() {
    const float eps = 1e-6f;
    for (int n : {5120, 2048, 256})
        for (int T : {1, 2, 3, 5, 8}) {
            std::vector<float> x = normal((size_t) T * n, 0.f, 1.f), y = normal((size_t) T * n, 0.f, 0.5f);
            const std::vector<float> w = normal((size_t) n, 1.f, 0.1f);
            for (int r = 0; r < T; ++r)   // rows of other magnitudes
                for (int i = 0; i < n; ++i) x[(size_t) r * n + i] *= std::pow(10.f, (float) (r % 3) - 1.f);
            if (T == 3)   // a row of zeros: its q8_1 blocks' scale 0
                for (int i = 0; i < n; ++i) x[(size_t) n + i] = y[(size_t) n + i] = 0.f;
            float *xa = up(x), *xb = up(x), *dy = up(y), *dw = up(w);
            float *ha = (float*) zeros((size_t) T * n * 4), *hb = (float*) zeros((size_t) T * n * 4);
            const size_t qbytes = K::native_q8_1_bytes(n * T, 1);
            void *qa = zeros(qbytes), *qb = zeros(qbytes);
            k_add_rms<<<T, kThreads, 0, g_st>>>(xa, dy, dw, ha, n, eps);
            K::native_quantize_q8_1(ha, qa, n * T, 1, g_st);
            q36k::k_add_rms_q<<<T, 256, 0, g_st>>>(xb, dy, dw, hb, (q36k::BlockQ8_1*) qb, n, eps);
            CK(cudaGetLastError());
            const std::string c = "add_rms n " + std::to_string(n) + " T " + std::to_string(T);
            same(xa, xb, (size_t) T * n * 4, c + ": x");
            same(ha, hb, (size_t) T * n * 4, c + ": h");
            same(qa, qb, qbytes, c + ": q8_1");
            for (void* p : {(void*) xa, (void*) xb, (void*) dy, (void*) dw, (void*) ha, (void*) hb, qa, qb})
                CK(cudaFree(p));
        }
}

void moe_out() {
    const float eps = 1e-6f;
    int cs = 0;
    for (int n : {2048, 1024, 256})
        for (int Kp : {8, 15, 1})
            for (int T : {1, 4, 8})
                for (int norm = 0; norm < 2; ++norm)
                    for (int table = 0; table < 2; ++table) {
                        const int sgs = ++cs % 2 ? 1 : 2;   // the gate's row stride
                        const int rows = T * Kp;
                        const std::vector<float> x = normal((size_t) T * n, 0.f, 1.f),
                                                 parts = normal((size_t) rows * n, 0.f, 0.3f),
                                                 shared = normal((size_t) T * n, 0.f, 0.3f),
                                                 sgate = normal((size_t) T * sgs, 0.f, 2.f),
                                                 wn = normal((size_t) n, 1.f, 0.1f);
                        std::vector<float> wts((size_t) rows);
                        for (int t = 0; t < T; ++t) {   // a token's weights: positive, summing to 1
                            float s = 0.f;
                            for (int k = 0; k < Kp; ++k)
                                s += wts[(size_t) t * Kp + k] = std::exp(normal(1, 0.f, 1.f)[0]);
                            for (int k = 0; k < Kp; ++k) wts[(size_t) t * Kp + k] /= s;
                        }
                        std::vector<int32_t> prow((size_t) rows);
                        for (int r = 0; r < rows; ++r) prow[(size_t) r] = r;
                        std::shuffle(prow.begin(), prow.end(), rng);
                        float *xa = up(x), *xb = up(x), *dp = up(parts), *ds = up(shared), *dg = up(sgate);
                        float *dw = up(wts), *dwn = up(wn);
                        int32_t* dprow = up(prow);
                        float *ha = (float*) zeros((size_t) T * n * 4), *hb = (float*) zeros((size_t) T * n * 4);
                        const size_t qbytes = K::native_q8_1_bytes(n * T, 1);
                        void *qa = zeros(qbytes), *qb = zeros(qbytes);
                        const int32_t* pr = table ? dprow : nullptr;
                        const float* nw = norm ? dwn : nullptr;
                        k_moe_out<<<T, kThreads, 0, g_st>>>(xa, dp, pr, dw, Kp, ds, dg, sgs, nw, ha, n, eps);
                        if (norm) K::native_quantize_q8_1(ha, qa, n * T, 1, g_st);
                        q36k::k_moe_out_small<<<T, 1024, 0, g_st>>>(xb, dp, pr, dw, Kp, ds, dg, sgs, nw, hb, n, eps,
                                                                    norm ? (q36k::BlockQ8_1*) qb : nullptr);
                        CK(cudaGetLastError());
                        const std::string c = "moe_out n " + std::to_string(n) + " K " + std::to_string(Kp) + " T " +
                                              std::to_string(T) + (norm ? " norm" : "") + (table ? " table" : "");
                        same(xa, xb, (size_t) T * n * 4, c + ": x");
                        if (norm) {
                            same(ha, hb, (size_t) T * n * 4, c + ": h");
                            same(qa, qb, qbytes, c + ": q8_1");
                        }
                        for (void* p : {(void*) xa, (void*) xb, (void*) dp, (void*) ds, (void*) dg, (void*) dw,
                                        (void*) dwn, (void*) dprow, (void*) ha, (void*) hb, qa, qb})
                            CK(cudaFree(p));
                    }
}

struct Groups {   // the grouping's arrays, as the engine sizes them for 64 entries
    unsigned long long* ptr = (unsigned long long*) zeros(65 * 8);
    int32_t* start = (int32_t*) zeros(66 * 4);
    int32_t* n = (int32_t*) zeros(2 * 4);
    int32_t* dst = (int32_t*) zeros(64 * 4);
    int32_t* tok = (int32_t*) zeros(64 * 4);
    ~Groups() {
        for (void* p : {(void*) ptr, (void*) start, (void*) n, (void*) dst, (void*) tok}) CK(cudaFree(p));
    }
};

/// The groups of a and b alike: their count, blobs and starts, then the entries
void same_groups(const Groups& a, const Groups& b, const std::string& what) {
    int na = 0, nb = 0;
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&na, a.n, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&nb, b.n, 4, cudaMemcpyDeviceToHost));
    ++g_checks;
    if (na != nb) {
        std::printf("  FAIL %s: %d groups against %d\n", what.c_str(), na, nb);
        ++g_fail;
        return;
    }
    int tot = 0;
    CK(cudaMemcpy(&tot, a.start + na, 4, cudaMemcpyDeviceToHost));
    same(a.ptr, b.ptr, (size_t) na * 8, what + ": blobs");
    same(a.start, b.start, ((size_t) na + 1) * 4, what + ": starts", false);
    same(a.dst, b.dst, (size_t) tot * 4, what + ": entries", false);
    same(a.tok, b.tok, (size_t) tot * 4, what + ": tokens", false);   // (token 0 alone: zeros)
}

void route_group() {
    const uint8_t* blobs = (const uint8_t*) (uintptr_t) 0x100000000ull;   // (addresses alone: nothing reads them)
    const unsigned long long stride = 3ull << 20;
    for (int ld : {256, 257})
        for (int T : {1, 2, 5, 8})
            for (int hy = 0; hy < 2; ++hy) {
                std::vector<float> lg = normal((size_t) T * ld, 0.f, 2.f);
                if (T >= 5) {
                    for (int i : {7, 9, 40}) lg[(size_t) 2 * ld + i] = 9.f;   // ties among the top picks
                    lg[(size_t) 3 * ld + 11] = NAN;
                }
                std::vector<float> packed((size_t) T * 256);   // the old router's rows of 256
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < 256; ++i) packed[(size_t) t * 256 + i] = lg[(size_t) t * ld + i];
                std::vector<int32_t> slots(256);
                std::uniform_int_distribution<int> held(0, 9);
                for (int x = 0; x < 256; ++x) slots[(size_t) x] = held(rng) < 7 ? (x * 37) % 400 : -1;
                float *dlg = up(lg), *dpk = up(packed);
                int32_t* dslot = up(slots);
                const int32_t* so = hy ? dslot : nullptr;
                int32_t *ida = (int32_t*) zeros(64 * 4), *idb = (int32_t*) zeros(64 * 4);
                float *wa = (float*) zeros(64 * 4), *wb = (float*) zeros(64 * 4);
                Groups ga, gb, gr;
                K::native_router_topk(dpk, ida, wa, 256, 8, T, g_st);
                if (hy) {
                    K::group_serial<512, true><<<1, kThreads, 0, g_st>>>(ida, T * 8, 8, 256, so, blobs, stride, ga.ptr,
                                                                         ga.start, ga.n, ga.dst, ga.tok);
                    q36k::k_route_group<true><<<1, dim3(32, 8), 0, g_st>>>(dlg, idb, wb, T, ld, so, blobs, stride,
                                                                           gb.ptr, gb.start, gb.n, gb.dst, gb.tok);
                    K::group_rank<true>
                        <<<1, 64, 0, g_st>>>(ida, T * 8, 8, so, blobs, stride, gr.ptr, gr.start, gr.n, gr.dst, gr.tok);
                } else {
                    K::group_serial<512, false><<<1, kThreads, 0, g_st>>>(ida, T * 8, 8, 256, nullptr, blobs, stride,
                                                                          ga.ptr, ga.start, ga.n, ga.dst, ga.tok);
                    q36k::k_route_group<false><<<1, dim3(32, 8), 0, g_st>>>(dlg, idb, wb, T, ld, nullptr, blobs, stride,
                                                                            gb.ptr, gb.start, gb.n, gb.dst, gb.tok);
                    K::group_rank<false><<<1, 64, 0, g_st>>>(ida, T * 8, 8, nullptr, blobs, stride, gr.ptr, gr.start,
                                                             gr.n, gr.dst, gr.tok);
                }
                CK(cudaGetLastError());
                const std::string c =
                    "route_group ld " + std::to_string(ld) + " T " + std::to_string(T) + (hy ? " slots" : "");
                same(ida, idb, (size_t) T * 8 * 4, c + ": ids");
                same(wa, wb, (size_t) T * 8 * 4, c + ": weights");
                same_groups(ga, gb, c + ": groups");
                same_groups(ga, gr, c + ": group_rank");
                for (void* p :
                     {(void*) dlg, (void*) dpk, (void*) dslot, (void*) ida, (void*) idb, (void*) wa, (void*) wb})
                    CK(cudaFree(p));
            }
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("q36k_parity: no CUDA device\n");
        return 77;
    }
    std::printf("q36k_parity\n");
    CK(cudaStreamCreate(&g_st));
    try {
        add_rms();
        moe_out();
        route_group();
    } catch (const std::exception& e) {   // (the shared kernels' argument checks)
        std::printf("FAILED: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("FAILED: %d of %d checks\n", g_fail, g_checks);
        return 1;
    }
    std::printf("all %d checks: the old kernels' bits\n", g_checks);
    return 0;
}
