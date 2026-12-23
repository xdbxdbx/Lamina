// mmq_quant_parity - the prompt experts' q8_1 inputs, each in one kernel, byte for byte the pair it replaces:
//   mmq::quantize_f16 with row ids (the routed rows from the FP16 input) against gather_rows16_f32 + mmq::quantize,
//   mmq::swiglu_quantize (H) against mmq::swiglu + mmq::quantize (gate/up rows split and interleaved),
//   mmq::quantize_rows_f16 (each token's row once) + mmq::gather_q8_rows (the routed rows) against quantize_f16 by row
//   id, the tokens' rows also between two GPUs where the process sees them (a prompt's input rounded on one GPU for
//   the experts of another),
//   mmq::relu2_quantize against relu^2 + mmq::quantize, every row or the first ones alone, and mmq::quantize_scatter
//   (each token's row once) against mmq::quantize by row id, both for MXFP4's image too where the card has one,
//   and the first two with a Hadamard rotation in them (`signs`; H's from either gate/up layout) against hadamard_rows
//   between the pair,
// for every q8_1 layout MMQ reads (D4: Q8_0 IQ4_NL Q2_0 IQ3_S, DS4: Q5_1 Q4_K, D2S6: Q2_K), on rows routed as the
// prompt path routes them (10 of 512 experts a token, grouped by expert), with an all-zero token and row counts that
// are multiples of nothing.  --bench: both forms at a batch of 8192 rows (the engine's), ms and the rows' bytes moved.
// And the engine's own q8_1 rows (quantize_q8_1_rows, the GPU experts' activations) against ggml's
// quantize_row_q8_1_cuda, built as llama.cpp builds it (fast math): the same blocks byte for byte, but a sum ggml
// rounds to inf, which the engine keeps finite.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/prefill/kernels.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// ggml-cuda's quantize.cuh (its common.cuh's internals stay out of this file)
void quantize_row_q8_1_cuda(const void* x, ggml_type type_src1, void* vy, int64_t ne00, int64_t s01, int64_t s02,
                            int64_t s03, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// relu2_rows_fm.cu: relu^2 alone, in the engine's fast math
void relu2_rows_fm(const float* u, float* h, size_t n, float clamp, cudaStream_t s);

namespace {
namespace mmq = lamina::prefill::mmq;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <class T> T* as() const { return (T*) p; }
};

constexpr int64_t N = 2560, FF = 640;
constexpr int kExperts = 512, kUsed = 10;

struct Layout {
    const char* name;
    ggml_type type;
};
const Layout kTypes[] = {{"Q8_0 (D4)", GGML_TYPE_Q8_0},  {"IQ4_NL (D4)", GGML_TYPE_IQ4_NL},
                         {"Q2_0 (D4)", GGML_TYPE_Q2_0},  {"IQ3_S (D4)", GGML_TYPE_IQ3_S},
                         {"Q5_1 (DS4)", GGML_TYPE_Q5_1}, {"Q4_K (DS4)", GGML_TYPE_Q4_K},
                         {"Q2_K (D2S6)", GGML_TYPE_Q2_K}};

// the prompt path's rows: each token's 10 experts, rows grouped by expert; src[row] = its token
std::vector<int32_t> routed_rows(int64_t T, std::mt19937& rng) {
    std::vector<std::vector<int32_t>> by(kExperts);
    std::uniform_int_distribution<int> pick(0, kExperts - 1);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int> used;
        while ((int) used.size() < kUsed) {
            const int e = pick(rng);
            if (std::find(used.begin(), used.end(), e) == used.end()) used.push_back(e);
        }
        for (int e : used) by[(size_t) e].push_back((int32_t) t);
    }
    std::vector<int32_t> src;
    for (const auto& v : by) src.insert(src.end(), v.begin(), v.end());
    return src;
}

size_t diff_bytes(const Dev& a, const Dev& b, size_t n) {
    std::vector<uint8_t> x(n), y(n);
    ck(cudaMemcpy(x.data(), a.p, n, cudaMemcpyDeviceToHost), "download");
    ck(cudaMemcpy(y.data(), b.p, n, cudaMemcpyDeviceToHost), "download");
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += x[i] != y[i];
    return d;
}

constexpr size_t kBlock = 144;   // MMQ's block of a row's activations: every row's first, then every row's second ...
constexpr uint8_t kUnwritten = 0xA5;

// The blocks of `b` that are not `a`'s in the rows before `used`, or not left unwritten in the others
size_t diff_rows(const Dev& a, const Dev& b, int64_t rows, int64_t used) {
    const size_t n = mmq::q8_bytes(rows, FF);
    std::vector<uint8_t> x(n), y(n);
    ck(cudaMemcpy(x.data(), a.p, n, cudaMemcpyDeviceToHost), "download");
    ck(cudaMemcpy(y.data(), b.p, n, cudaMemcpyDeviceToHost), "download");
    const std::vector<uint8_t> none(kBlock, kUnwritten);
    size_t d = 0;
    for (size_t i = 0; (i + 1) * kBlock <= n; ++i) {
        const bool written = (int64_t) (i % (size_t) rows) < used;
        d += std::memcmp(written ? &x[i * kBlock] : none.data(), &y[i * kBlock], kBlock) != 0;
    }
    return d;
}

int g_fail = 0;
void report(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// quantize_f16's rows `qf` against each token's row quantized once and gathered: the bytes that differ
size_t once_diff(const Dev& x, const Dev& src, const Dev& qf, int type, int64_t T, int64_t rows, const float* signs,
                 cudaStream_t s) {
    const size_t qb = mmq::q8_bytes(rows, N);
    Dev once((size_t) T * mmq::q8_row_bytes(N)), qo(qb);
    ck(cudaMemset(qo.p, 0xA5, qb), "fill");
    mmq::quantize_rows_f16((const uint16_t*) x.p, once.p, type, N, N, T, s, signs);
    mmq::gather_q8_rows(once.p, (const int32_t*) src.p, qo.p, N, rows, s);
    ck(cudaStreamSynchronize(s), "sync");
    return diff_bytes(qf, qo, qb);
}

// a rotation's signs, +1 or -1 a value
std::vector<float> random_signs(int64_t n, std::mt19937& rng) {
    std::vector<float> v((size_t) n);
    for (auto& x : v) x = (rng() & 1) ? 1.0f : -1.0f;
    return v;
}

// the MoE input: T tokens' FP16 rows (token 1 all zero, a few large values), the routed rows by id
void input_case(int64_t T, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> x((size_t) (T * N));
    for (int64_t i = 0; i < T * N; ++i) {
        float v = nd(rng);
        if (i % 977 == 0) v *= 300.0f;
        if (T > 1 && i / N == 1) v = 0.0f;
        x[(size_t) i] = __float2half_rn(v);
    }
    const std::vector<int32_t> src = routed_rows(T, rng);
    const int64_t rows = (int64_t) src.size();
    Dev xd(x.size() * 2), sd(src.size() * 4), f32((size_t) rows * N * 4);
    ck(cudaMemcpy(xd.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(sd.p, src.data(), src.size() * 4, cudaMemcpyHostToDevice), "src");
    const size_t qb = mmq::q8_bytes(rows, N);
    Dev qa(qb), qf(qb);
    for (const Layout& l : kTypes) {
        ck(cudaMemset(qa.p, 0xA5, qb), "fill");
        ck(cudaMemset(qf.p, 0xA5, qb), "fill");
        lamina::prefill::gather_rows16_f32(xd.as<uint16_t>(), sd.as<int32_t>(), f32.as<float>(), rows, N, s);
        mmq::quantize(f32.as<float>(), nullptr, qa.p, (int) l.type, N, N, rows, s);
        mmq::quantize_f16(xd.as<uint16_t>(), sd.as<int32_t>(), qf.p, (int) l.type, N, N, rows, s);
        ck(cudaStreamSynchronize(s), "sync");
        size_t d = diff_bytes(qa, qf, qb);
        report(d == 0, std::string("input ") + l.name + ", " + std::to_string(T) + " tokens (" + std::to_string(rows) +
                           " rows): " + std::to_string(d) + " of " + std::to_string(qb) + " bytes differ");
        d = once_diff(xd, sd, qf, (int) l.type, T, rows, nullptr, s);
        report(d == 0, std::string("input ") + l.name + ", each token once and gathered: " + std::to_string(d) +
                           " bytes differ");
    }
}

// quantize_rows_f16 of T tokens on every GPU the process sees against the first one's, the weights rotated or not
void devices_case(int64_t T, bool rotated, std::mt19937& rng) {
    int n = 0;
    ck(cudaGetDeviceCount(&n), "devices");
    if (n < 2) return;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> mag(0.01f, 30.0f);
    std::vector<__half> x((size_t) (T * N));
    for (int64_t t = 0; t < T; ++t) {
        const float m = t == 1 ? 0.0f : mag(rng);
        for (int64_t k = 0; k < N; ++k) x[(size_t) (t * N + k)] = __float2half_rn(nd(rng) * m);
    }
    const std::vector<float> signs = random_signs(N, rng);
    const size_t qb = (size_t) T * mmq::q8_row_bytes(N);
    for (const Layout& l : kTypes) {
        std::vector<uint8_t> first, q(qb);
        for (int i = 0; i < n; ++i) {
            ck(cudaSetDevice(i), "device");
            Dev xd(x.size() * 2), sd(N * 4), qd(qb);
            ck(cudaMemcpy(xd.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
            ck(cudaMemcpy(sd.p, signs.data(), N * 4, cudaMemcpyHostToDevice), "signs");
            mmq::quantize_rows_f16(xd.as<uint16_t>(), qd.p, (int) l.type, N, N, T, nullptr,
                                   rotated ? sd.as<float>() : nullptr);
            ck(cudaMemcpy(q.data(), qd.p, qb, cudaMemcpyDeviceToHost), "download");
            if (i == 0) {
                first = q;
                continue;
            }
            size_t d = 0;
            for (size_t k = 0; k < qb; ++k) d += q[k] != first[k];
            report(d == 0, std::string("tokens' rows ") + l.name + (rotated ? " rotated" : "") + ", GPU " +
                               std::to_string(i) + " against GPU 0: " + std::to_string(d) + " of " +
                               std::to_string(qb) + " bytes differ");
        }
    }
    ck(cudaSetDevice(0), "device");
}

// H: `rows` gate/up rows (FP32, the MMQ product's output), row 0 all zero, gate values over SwiGLU's whole bend
void h_case(int64_t rows, bool interleaved, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> gate(0.0f, 4.0f), up(0.0f, 2.0f);
    std::vector<float> gu((size_t) (rows * 2 * FF));
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < FF; ++k) {
            const int64_t gi = interleaved ? r * 2 * FF + 2 * k : r * 2 * FF + k;
            const int64_t ui = interleaved ? gi + 1 : r * 2 * FF + FF + k;
            gu[(size_t) gi] = r == 0 ? 0.0f : gate(rng) * ((r * FF + k) % 811 == 0 ? 40.0f : 1.0f);
            gu[(size_t) ui] = r == 0 ? 0.0f : up(rng);
        }
    Dev gd(gu.size() * 4), h((size_t) rows * FF * 4);
    ck(cudaMemcpy(gd.p, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "gu");
    const size_t qb = mmq::q8_bytes(rows, FF);
    Dev qa(qb), qf(qb);
    for (const Layout& l : kTypes) {
        ck(cudaMemset(qa.p, 0xA5, qb), "fill");
        ck(cudaMemset(qf.p, 0xA5, qb), "fill");
        mmq::swiglu(gd.as<float>(), h.as<float>(), rows, FF, interleaved, s);
        mmq::quantize(h.as<float>(), nullptr, qa.p, (int) l.type, FF, FF, rows, s);
        mmq::swiglu_quantize(gd.as<float>(), qf.p, (int) l.type, rows, FF, interleaved, s);
        ck(cudaStreamSynchronize(s), "sync");
        const size_t d = diff_bytes(qa, qf, qb);
        report(d == 0, std::string("H ") + l.name + (interleaved ? ", interleaved" : ", split") + ", " +
                           std::to_string(rows) + " rows: " + std::to_string(d) + " of " + std::to_string(qb) +
                           " bytes differ");
    }
}

// relu^2 of `rows` up rows and its image in one kernel against the two apart, and (`used` < rows) those rows alone
void relu2_case(int64_t rows, int64_t used, std::mt19937& rng, cudaStream_t s) {
    constexpr float kClamp = 8.0f;
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> u((size_t) (rows * FF));
    for (size_t i = 0; i < u.size(); ++i) u[i] = i < (size_t) FF ? 0.0f : nd(rng) * (i % 811 == 0 ? 40.0f : 1.0f);
    std::vector<float> h(u.size());
    const int32_t n = (int32_t) used;
    Dev ud(u.size() * 4), hd(u.size() * 4), nd4(4);
    ck(cudaMemcpy(ud.p, u.data(), u.size() * 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMemcpy(nd4.p, &n, 4, cudaMemcpyHostToDevice), "used");
    relu2_rows_fm(ud.as<float>(), hd.as<float>(), u.size(), kClamp, s);
    const size_t qb = mmq::q8_bytes(rows, FF);
    Dev qa(qb), qf(qb);
    std::vector<int> types;
    for (const Layout& l : kTypes) types.push_back((int) l.type);
    types.push_back((int) GGML_TYPE_MXFP4);   // (FP4's image where the card has its tensor cores)
    for (const int t : types) {
        if (!mmq::relu2_quantizes(t)) continue;
        ck(cudaMemset(qa.p, 0xA5, qb), "fill");
        ck(cudaMemset(qf.p, 0xA5, qb), "fill");
        mmq::quantize(hd.as<float>(), nullptr, qa.p, t, FF, FF, rows, s);
        mmq::relu2_quantize(ud.as<float>(), qf.p, t, rows, FF, kClamp, used < rows ? nd4.as<int32_t>() : nullptr, s);
        ck(cudaStreamSynchronize(s), "sync");
        const size_t d = diff_rows(qa, qf, rows, used);
        report(d == 0, "relu2 " + std::string(lamina::ggml_type_name((uint32_t) t)) + ", " + std::to_string(used) +
                           " of " + std::to_string(rows) + " rows: " + std::to_string(d) + " blocks differ");
    }
}

// A token's row quantized once and written to each of its routed rows, against each routed row quantized
void scatter_case(int64_t T, int per, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) (T * N));
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> inv((size_t) (T * per)), src(inv.size());
    std::iota(inv.begin(), inv.end(), 0);
    std::shuffle(inv.begin(), inv.end(), rng);
    for (size_t e = 0; e < inv.size(); ++e) src[(size_t) inv[e]] = (int32_t) (e / (size_t) per);
    Dev xd(x.size() * 4), id(inv.size() * 4), sd(src.size() * 4);
    ck(cudaMemcpy(xd.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(id.p, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice), "inv");
    ck(cudaMemcpy(sd.p, src.data(), src.size() * 4, cudaMemcpyHostToDevice), "src");
    const int64_t rows = T * per;
    const size_t qb = mmq::q8_bytes(rows, N);
    Dev qa(qb), qf(qb);
    for (const int t : {(int) GGML_TYPE_IQ3_S, (int) GGML_TYPE_MXFP4}) {
        ck(cudaMemset(qa.p, 0xA5, qb), "fill");
        ck(cudaMemset(qf.p, 0xA5, qb), "fill");
        mmq::quantize(xd.as<float>(), sd.as<int32_t>(), qa.p, t, N, N, rows, s);
        mmq::quantize_scatter(xd.as<float>(), id.as<int32_t>(), qf.p, t, N, N, T, per, s);
        ck(cudaStreamSynchronize(s), "sync");
        const size_t d = diff_bytes(qa, qf, qb);
        report(d == 0, "scatter " + std::string(lamina::ggml_type_name((uint32_t) t)) + ", " + std::to_string(T) +
                           " tokens: " + std::to_string(d) + " of " + std::to_string(qb) + " bytes differ");
    }
}

// The folded experts' inputs: a sign vector of the width, rows
// rotated inside the quantizer against rotated between the two
void rotated_case(int64_t T, std::mt19937& rng, cudaStream_t s) {
    const auto xsign = random_signs(N, rng), hsign = random_signs(FF, rng);
    Dev sx(N * 4), sh(FF * 4);
    ck(cudaMemcpy(sx.p, xsign.data(), N * 4, cudaMemcpyHostToDevice), "signs");
    ck(cudaMemcpy(sh.p, hsign.data(), FF * 4, cudaMemcpyHostToDevice), "signs");
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> x((size_t) (T * N));
    for (auto& v : x) v = __float2half_rn(nd(rng));
    const std::vector<int32_t> src = routed_rows(T, rng);
    const int64_t rows = (int64_t) src.size();
    Dev xd(x.size() * 2), sd(src.size() * 4), f32((size_t) rows * N * 4);
    ck(cudaMemcpy(xd.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(sd.p, src.data(), src.size() * 4, cudaMemcpyHostToDevice), "src");
    const size_t qb = mmq::q8_bytes(rows, N);
    Dev qa(qb), qf(qb);
    ck(cudaMemset(qa.p, 0xA5, qb), "fill");
    ck(cudaMemset(qf.p, 0xA5, qb), "fill");
    lamina::prefill::gather_rows16_f32(xd.as<uint16_t>(), sd.as<int32_t>(), f32.as<float>(), rows, N, s);
    lamina::kernels::hadamard_rows(f32.as<float>(), f32.as<float>(), rows, N, sx.as<float>(), s);
    mmq::quantize(f32.as<float>(), nullptr, qa.p, (int) GGML_TYPE_IQ3_S, N, N, rows, s);
    mmq::quantize_f16(xd.as<uint16_t>(), sd.as<int32_t>(), qf.p, (int) GGML_TYPE_IQ3_S, N, N, rows, s, sx.as<float>());
    ck(cudaStreamSynchronize(s), "sync");
    size_t d = diff_bytes(qa, qf, qb);
    report(d == 0, "input rotated, " + std::to_string(rows) + " rows: " + std::to_string(d) + " of " +
                       std::to_string(qb) + " bytes differ");
    d = once_diff(xd, sd, qf, (int) GGML_TYPE_IQ3_S, T, rows, sx.as<float>(), s);
    report(d == 0, "input rotated, each token once and gathered: " + std::to_string(d) + " bytes differ");

    std::normal_distribution<float> gate(0.0f, 4.0f), up(0.0f, 2.0f);
    const size_t qh = mmq::q8_bytes(rows, FF);
    Dev gd((size_t) (rows * 2 * FF) * 4), h((size_t) rows * FF * 4), ha(qh), hf(qh);
    for (bool il : {false, true}) {   // gate/up rows split and interleaved
        std::vector<float> gu((size_t) (rows * 2 * FF));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t k = 0; k < FF; ++k) {
                gu[(size_t) (il ? r * 2 * FF + 2 * k : r * 2 * FF + k)] = gate(rng);
                gu[(size_t) (il ? r * 2 * FF + 2 * k + 1 : r * 2 * FF + FF + k)] = up(rng);
            }
        ck(cudaMemcpy(gd.p, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "gu");
        ck(cudaMemset(ha.p, 0xA5, qh), "fill");
        ck(cudaMemset(hf.p, 0xA5, qh), "fill");
        mmq::swiglu(gd.as<float>(), h.as<float>(), rows, FF, il, s);
        lamina::kernels::hadamard_rows(h.as<float>(), h.as<float>(), rows, FF, sh.as<float>(), s);
        mmq::quantize(h.as<float>(), nullptr, ha.p, (int) GGML_TYPE_IQ3_S, FF, FF, rows, s);
        mmq::swiglu_quantize(gd.as<float>(), hf.p, (int) GGML_TYPE_IQ3_S, rows, FF, il, s, sh.as<float>());
        ck(cudaStreamSynchronize(s), "sync");
        d = diff_bytes(ha, hf, qh);
        report(d == 0, std::string("H rotated, ") + (il ? "interleaved" : "split") + ", " + std::to_string(rows) +
                           " rows: " + std::to_string(d) + " of " + std::to_string(qh) + " bytes differ");
    }
}

// both forms at the engine's batch of 8192 rows: each call's median over 50 after a warm-up, in ms
void bench(cudaStream_t s) {
    std::mt19937 rng(7);
    const int64_t T = 819, rows = 8190;   // 819 tokens x 10
    std::vector<__half> x((size_t) (T * N));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = __float2half_rn(nd(rng));
    std::vector<int32_t> src = routed_rows(T, rng);
    Dev xd(x.size() * 2), sd(src.size() * 4), f32((size_t) rows * N * 4), gu((size_t) rows * 2 * FF * 4),
        h((size_t) rows * FF * 4), q(mmq::q8_bytes(rows, N));
    ck(cudaMemcpy(xd.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(sd.p, src.data(), src.size() * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaMemset(gu.p, 0x3C, (size_t) rows * 2 * FF * 4), "gu");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    auto time = [&](auto&& f) {
        for (int i = 0; i < 20; ++i) f();
        std::vector<float> t;
        for (int i = 0; i < 50; ++i) {
            ck(cudaEventRecord(a, s), "record");
            f();
            ck(cudaEventRecord(b, s), "record");
            ck(cudaEventSynchronize(b), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
            t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    const int ty = GGML_TYPE_IQ3_S, td = GGML_TYPE_IQ4_NL;
    const float in2 = time([&] {
        lamina::prefill::gather_rows16_f32(xd.as<uint16_t>(), sd.as<int32_t>(), f32.as<float>(), rows, N, s);
        mmq::quantize(f32.as<float>(), nullptr, q.p, ty, N, N, rows, s);
    });
    const float in1 = time([&] { mmq::quantize_f16(xd.as<uint16_t>(), sd.as<int32_t>(), q.p, ty, N, N, rows, s); });
    Dev once((size_t) T * mmq::q8_row_bytes(N));
    const float t1 = time([&] { mmq::quantize_rows_f16(xd.as<uint16_t>(), once.p, ty, N, N, T, s); });
    const float g1 = time([&] { mmq::gather_q8_rows(once.p, sd.as<int32_t>(), q.p, N, rows, s); });
    std::printf("bench, %lld tokens' rows once %.3f ms, their %lld routed rows gathered %.3f ms\n", (long long) T, t1,
                (long long) rows, g1);
    const float h2 = time([&] {
        mmq::swiglu(gu.as<float>(), h.as<float>(), rows, FF, false, s);
        mmq::quantize(h.as<float>(), nullptr, q.p, td, FF, FF, rows, s);
    });
    const float h1 = time([&] { mmq::swiglu_quantize(gu.as<float>(), q.p, td, rows, FF, false, s); });
    std::printf("bench, %lld rows: input gather + quantize %.3f ms, quantize_f16 by id %.3f ms (%.2fx); "
                "H swiglu + quantize %.3f ms, swiglu_quantize %.3f ms (%.2fx)\n",
                (long long) rows, in2, in1, in2 / in1, h2, h1, h2 / h1);
}

// the engine's q8_1 rows against ggml's: `rows` rows of `cols` values (normal at `scale`, every 977th 300x larger, a
// row of zeros), the blocks that part counted
void plain_case(int64_t rows, int64_t cols, float scale, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> x((size_t) (rows * cols));
    for (int64_t i = 0; i < rows * cols; ++i) {
        float v = nd(rng);
        if (i % 977 == 0) v *= 300.0f;
        if (rows > 1 && i / cols == 1) v = 0.0f;
        x[(size_t) i] = v;
    }
    const size_t qb = (size_t) (rows * cols / 32) * 36;
    Dev xd(x.size() * 4), qa(qb), qg(qb);
    ck(cudaMemcpy(xd.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemset(qa.p, 0xA5, qb), "fill");
    ck(cudaMemset(qg.p, 0x5A, qb), "fill");
    lamina::kernels::quantize_q8_1_rows(xd.as<float>(), rows, cols, qa.p, s);
    quantize_row_q8_1_cuda(xd.as<float>(), GGML_TYPE_F32, qg.p, cols, cols, rows * cols, rows * cols, cols, rows, 1, 1,
                           s);
    ck(cudaStreamSynchronize(s), "sync");
    std::vector<uint8_t> a(qb), g(qb);
    ck(cudaMemcpy(a.data(), qa.p, qb, cudaMemcpyDeviceToHost), "download");
    ck(cudaMemcpy(g.data(), qg.p, qb, cudaMemcpyDeviceToHost), "download");
    size_t blocks = 0, scales = 0, sums = 0, codes = 0;
    for (size_t k = 0; k < qb / 36; ++k) {
        const uint8_t* pa = a.data() + k * 36;
        const uint8_t* pg = g.data() + k * 36;
        const bool d = std::memcmp(pa, pg, 2) != 0;
        // the sum ggml's is, where it rounds to inf the largest finite half (q8_1_finite.hpp)
        uint16_t gs;
        std::memcpy(&gs, pg + 2, 2);
        if ((gs & 0x7fffu) == 0x7c00u) gs = (uint16_t) (gs - 1);
        const bool sm = std::memcmp(pa + 2, &gs, 2) != 0;
        size_t c = 0;
        for (int i = 4; i < 36; ++i) c += pa[i] != pg[i];
        blocks += d || sm || c > 0;
        scales += d;
        sums += sm;
        codes += c;
    }
    report(blocks == 0, "q8_1 rows against ggml's, " + std::to_string(rows) + " x " + std::to_string(cols) + " at " +
                            std::to_string(scale) + ": " + std::to_string(blocks) + " of " + std::to_string(qb / 36) +
                            " blocks part (" + std::to_string(scales) + " scales, " + std::to_string(sums) + " sums, " +
                            std::to_string(codes) + " codes)");
}

}   // namespace

int main(int argc, char** argv) {
    try {
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, 0), "device");
        std::printf("mmq_quant_parity on %s\n", prop.name);
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream");
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
            bench(s);
            return 0;
        }
        std::mt19937 rng(1525);
        for (int64_t T : {1, 2, 7, 333, 2099}) input_case(T, rng, s);
        for (int64_t T : {1, 7, 333}) rotated_case(T, rng, s);
        for (bool rotated : {false, true}) devices_case(2048, rotated, rng);
        for (int64_t rows : {1, 3, 31, 1000, 8190})
            for (bool il : {false, true}) h_case(rows, il, rng, s);
        for (int64_t rows : {1, 31, 1000})
            for (int64_t used : {rows, rows / 3}) relu2_case(rows, used, rng, s);
        for (int64_t T : {1, 7, 333}) scatter_case(T, kUsed, rng, s);
        for (float scale : {0.001f, 1.0f, 40.0f}) plain_case(8192, N, scale, rng, s);
        std::printf(g_fail ? "FAIL\n" : "PASS\n");
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mmq_quant_parity: %s\n", e.what());
        return 1;
    }
}
