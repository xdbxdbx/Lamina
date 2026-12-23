// src/prefill/products.cu - lamina/prefill/products.hpp: a card's products of a forward's rows on the native MMVQ,
// llama.cpp's MMQ, MMVF and the tensor cores.
#include "lamina/prefill/products.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/gemv_f32.cuh"
#include "lamina/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>

#include <algorithm>

namespace lamina::prefill {

namespace K = lamina::kernels;
using lamina::core::Mat;

namespace {

constexpr int kRoundThreads = 256;

__global__ void k_round16(const float* x, uint16_t* y, int64_t n, bool bf16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16 ? K::bf16_from_f32(x[i]) : __half_as_ushort(__float2half_rn(x[i]));
}

}   // namespace

bool float_matrix(const Mat& w) {
    return w.type == lamina::GgmlType::F16 || w.type == lamina::GgmlType::BF16 || w.type == lamina::GgmlType::F32;
}

void round16(const float* x, uint16_t* y, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    k_round16<<<(unsigned) ((n + kRoundThreads - 1) / kRoundThreads), kRoundThreads, 0, st>>>(x, y, n, bf16);
    LAMINA_CK(cudaGetLastError());
}

namespace {
/// A window's q8_1 image, from two rows interleaved too
void window_image(const float* in, void* xq, void* xil, int n, int T, cudaStream_t st) {
    if (T == 1) K::native_quantize_q8_1(in, xq, n, 1, st);
    else K::native_quantize_q8_1_il(in, xq, xil, n, T, st);
}
/// A window's products of one format in one launch; false, nothing launched, where the kernels do not take them
bool launch_jobs(int type, const K::MmvqJob* jobs, int n, int n_in, int T, cudaStream_t st) {
    const auto launch = T == 1 ? K::native_mmvq_jobs : K::native_mmvq_il_jobs;
    return launch(type, jobs, n, n_in, T, st);
}
}   // namespace

void Products::quant(const float* in, int n, int T, cudaStream_t st) {
    px = in;   // (the float matrices read the floats)
    pn = n;
    p16 = kNoImage;
    pimg = kNoImage;
    if (T > window) return;   // a prompt chunk: mm() makes its image for each format
    window_image(in, xq, xil, n, T, st);
    pimg = kQ81Image;
}

void Products::mm(const Mat& w, float* out, int T, cudaStream_t st) {
    if (float_matrix(w)) {
        mm_float(w, out, T, st);
        return;
    }
    if (T == 1 && steady) {
        K::native_mmvq_steady(w.type, w.d, xq, out, w.n_in, w.n_out, st);
        return;
    }
    if (T <= window) {
        K::native_mmvq_il(w.type, w.d, xq, xil, out, w.n_in, w.n_out, T, st);
        return;
    }
    // (a matrix MMQ does not take: the MMVQ's pieces)
    const bool on_mmq = use_mmq && mmq::supported(w.type) && mmq::fits(w.type, w.n_out);
    const int image = on_mmq ? mmq::ds_layout(w.type) : kQ81Image;
    const bool fresh = pimg != image;   // the input's image for this format (the formats of one image share it)
    pimg = image;
    if (on_mmq) {
        if (fresh) mmq::quantize(px, nullptr, mq_x, w.type, pn, pn, T, st);
        mctx->run_dense(w.d, w.type, w.n_out, w.n_in, mq_x, T, out, w.n_out, st);
        return;
    }
    const size_t qb = K::native_q8_1_bytes(w.n_in, 1);   // (the MMVQ's `window` rows at a time)
    for (int r0 = 0; r0 < T; r0 += window) {
        const int nc = std::min(window, T - r0);
        char* q = static_cast<char*>(xq) + (size_t) r0 * qb;
        if (fresh) K::native_quantize_q8_1(px + (size_t) r0 * pn, q, pn, nc, st);
        K::native_mmvq(w.type, w.d, q, out + (size_t) r0 * w.n_out, w.n_in, w.n_out, nc, st);
    }
}

void Products::mm_group(std::initializer_list<Out> outs, int T, cudaStream_t st) {
    K::MmvqJob jobs[K::kMmvqJobs];
    const Out* grouped[K::kMmvqJobs];
    int n = 0;
    for (const Out& o : outs) {
        if (o.w.d == nullptr) continue;
        const bool joins = n == 0 ? K::native_mmvq_jobs_format(o.w.type) : o.w.type == grouped[0]->w.type;
        if (T <= window && joins && n < K::kMmvqJobs) {
            jobs[n] = {o.w.d, xq, o.out, (int) o.w.n_out, xil};
            grouped[n++] = &o;
        } else {
            mm(o.w, o.out, T, st);
        }
    }
    if (n > 1 && launch_jobs(grouped[0]->w.type, jobs, n, pn, T, st)) return;
    for (int i = 0; i < n; ++i) mm(grouped[i]->w, grouped[i]->out, T, st);
}

void Products::mm_pair(const Out& a, const float* xa, const Out& b, const float* xb, int T, cudaStream_t st) {
    const int n = (int) a.w.n_in;
    quant(xa, n, T, st);
    if (T <= window && xq2 != nullptr && a.w.type == b.w.type && K::native_mmvq_jobs_format(a.w.type)) {
        window_image(xb, xq2, xil2, n, T, st);
        const K::MmvqJob jobs[] = {{a.w.d, xq, a.out, (int) a.w.n_out, xil},
                                   {b.w.d, xq2, b.out, (int) b.w.n_out, xil2}};
        if (launch_jobs(a.w.type, jobs, 2, n, T, st)) return;
    }
    mm(a.w, a.out, T, st);
    quant(xb, n, T, st);
    mm(b.w, b.out, T, st);
}

void Products::mm_float(const Mat& w, float* out, int T, cudaStream_t st) {
    if (w.type == lamina::GgmlType::F32) {
        const auto* wd = reinterpret_cast<const float*>(w.d);
        if (T <= window) {
            constexpr int kRows = K::kGemvF32Block / 32;
            K::k_gemv_f32<<<dim3((unsigned) ((w.n_out + kRows - 1) / kRows), (unsigned) T), K::kGemvF32Block, 0, st>>>(
                wd, px, out, (int) w.n_in, (int) w.n_out, 1.f);
            LAMINA_CK(cudaGetLastError());
            return;
        }
        K::Gemm32 p;
        p.x = px;
        p.w = wd;
        p.y = out;
        p.T = T;
        p.N = w.n_out;
        p.K = w.n_in;
        K::gemm32(p, gscr, st);
        return;
    }
    const bool f16 = w.type == lamina::GgmlType::F16;
    const auto* wd = reinterpret_cast<const uint16_t*>(w.d);
    if (T <= window) {   // the rows' floats, each weight read once for them
        if (f16) K::f16_gemv_fp32_mmvf_multi(px, wd, out, w.n_in, w.n_out, T, st);
        else K::bf16_gemv_fp32_mmvf_multi(px, wd, out, w.n_in, w.n_out, T, st);
        return;
    }
    // a prompt chunk: its rows rounded to the weight's form once an input (as llama.cpp's cuBLAS path rounds them),
    // the sums FP32 on the tensor cores
    const int image = f16 ? kF16Image : kBF16Image;
    if (p16 != image) {
        round16(px, x16, (int64_t) T * pn, !f16, st);
        p16 = image;
    }
    K::Gemm16 p;
    p.x = x16;
    p.w = wd;
    p.y = out;
    p.T = T;
    p.N = w.n_out;
    p.K = w.n_in;
    p.bf16 = !f16;
    K::gemm16(p, gscr, st);
}

}   // namespace lamina::prefill
