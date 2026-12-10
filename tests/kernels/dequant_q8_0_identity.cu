// tests/kernels/dequant_q8_0_identity.cu - the coalesced Q8_0 dequant (upstream #1720) against the per-block kernel:
// an output 16-byte aligned takes the coalesced kernel, one shifted by an element the per-block one, and the two
// must be the same FP16 bytes.  Prints each path's time.  Exit 0 when they match.
#include "lamina/kernels/dequant_f16.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    const int64_t rows = 3072, cols = 2560, gpr = cols / 32, rb = gpr * 34;
    std::vector<uint8_t> h((size_t) (rows * rb));
    std::mt19937 rng(7);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < gpr; ++g) {
            uint8_t* b = h.data() + r * rb + g * 34;
            const __half d = __float2half((float) (rng() % 20000) / 1e6f + 1e-4f);
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) b[2 + k] = (uint8_t) rng();
        }
    uint8_t* db = nullptr;
    if (cudaMalloc(&db, h.size()) != cudaSuccess) {
        std::fprintf(stderr, "no device memory\n");
        return 2;
    }
    cudaMemcpy(db, h.data(), h.size(), cudaMemcpyHostToDevice);
    const size_t n = (size_t) (rows * cols), es = 2;
    uint8_t* o = nullptr;
    cudaMalloc(&o, (n + 16) * es);
    std::vector<uint8_t> a(n * es), b(n * es);
    float ms[2] = {0, 0};
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int pass = 0; pass < 2; ++pass) {   // pass 1: misaligned, the old kernel
        uint16_t* out = (uint16_t*) (o + (pass ? es : 0));
        cudaMemset(o, 0, (n + 16) * es);
        lamina::kernels::dequant_f16(8, db, 0, rows, cols, out, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(pass ? b.data() : a.data(), out, n * es, cudaMemcpyDeviceToHost);
        cudaEventRecord(e0);
        for (int it = 0; it < 50; ++it) lamina::kernels::dequant_f16(8, db, 0, rows, cols, out, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms[pass], e0, e1);
    }
    const bool same = std::memcmp(a.data(), b.data(), n * es) == 0;
    std::printf("FP16: %s | coalesced %.3f ms, per block %.3f ms (x%.1f)\n", same ? "identical" : "DIFFERENT",
                ms[0] / 50, ms[1] / 50, ms[1] / ms[0]);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(o);
    cudaFree(db);
    return same ? 0 : 1;
}
