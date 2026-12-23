// include/lamina/prefill/products.hpp - a forward's products on one card for the engine paths that hold every weight
// in VRAM in its GGUF blocks: out [T][n_out] = W in, the input's image made once for the products after it (a decode
// or verify window's q8_1 for the native MMVQ, interleaved from two rows; a prompt chunk's for llama.cpp's MMQ, one an
// image layout; F16 and BF16 matrices' rows rounded to their form for the tensor cores, a window's floats on MMVF;
// F32 matrices' sums in floats throughout).
#pragma once

#include "lamina/core/gguf_loader.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <memory>

namespace lamina::prefill {

/// A matrix of floats (F16, BF16, F32): float activations, not the MMVQ's q8_1
bool float_matrix(const lamina::core::Mat& w);

/// x's n floats rounded to nearest-even F16, or (bf16) BF16, as ggml rounds them (llama.cpp's cuBLAS path's input)
void round16(const float* x, uint16_t* y, int64_t n, bool bf16, cudaStream_t st);

struct Products {
    static constexpr int kNoImage = -1;     ///< pimg, p16: no image of the input yet
    static constexpr int kQ81Image = -2;    ///< the MMVQ's q8_1 image in xq (MMQ's: its format's mmq::ds_layout)
    static constexpr int kF16Image = -3;    ///< x16 holds the input in F16
    static constexpr int kBF16Image = -4;   ///< ... in BF16

    int window = 0;         ///< the most rows a window takes (the MMVQ's columns, 8 at most); more: a prompt chunk
    bool steady = false;    ///< the model keeps this card busy from token to token (native_mmvq_steady)
    bool use_mmq = false;   ///< a prompt chunk's products on MMQ (a matrix whose format or width it does not take:
                            ///< the MMVQ's pieces of `window` rows)
    void* xq = nullptr;     ///< q8_1 activations [rows][widest input]
    void* xil = nullptr;    ///< a window's q8_1 columns interleaved (native_quantize_q8_1_il)
    void *xq2 = nullptr, *xil2 = nullptr;   ///< mm_pair's second input as xq and xil hold a window's (null: no pairs)
    void* mq_x = nullptr;                   ///< MMQ's image of a prompt chunk's input
    uint16_t* x16 = nullptr;   ///< [rows][widest input] a prompt chunk's input in a float matrix's 16-bit form
    std::unique_ptr<mmq::Context> mctx;
    lamina::kernels::GemmScratch gscr;   ///< the tensor cores' split sums
    // the input quant() named last and the images held of it
    const float* px = nullptr;
    int pn = 0, pimg = kNoImage, p16 = kNoImage;

    /// The input of the products after it: T rows of n floats (a window's q8_1 image at once, 2+ rows interleaved too;
    /// a prompt chunk's made by mm() for its matrix's format, once for the formats of one image)
    void quant(const float* in, int n, int T, cudaStream_t st);
    /// out [T][w.n_out] = w . quant's input
    void mm(const lamina::core::Mat& w, float* out, int T, cudaStream_t st);
    /// A product of quant's input: out [T][w.n_out] = w . it
    struct Out {
        const lamina::core::Mat& w;
        float* out;
    };
    /// mm() for each of `outs` with a matrix (its d not null), bitwise: a window's of one format in one launch, where
    /// the format has it (native_mmvq_jobs_format)
    void mm_group(std::initializer_list<Out> outs, int T, cudaStream_t st);
    /// quant(xa) and mm() of a, quant(xb) and mm() of b, bitwise, the matrices of one width: a window's in one launch,
    /// where they are of one format that has it
    void mm_pair(const Out& a, const float* xa, const Out& b, const float* xb, int T, cudaStream_t st);

private:
    void mm_float(const lamina::core::Mat& w, float* out, int T, cudaStream_t st);
};

}   // namespace lamina::prefill
