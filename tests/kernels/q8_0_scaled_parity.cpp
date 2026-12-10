// tests/kernels/q8_0_scaled_parity.cpp - the Q2_0 blob experts' activation quantizer on the GPU
// (quantize_q8_0_scaled, q8_0_scaled.cuh) against the CPU's (cpu::act_quant_avx2, and cpu::act_quant where the CPU has
// AVX-512), byte for byte: a block's codes and its fp32 scale the CPU's, its fp16 d the scale's f16_from_f32.  The
// experts run on the GPU or on the CPU pool by where their weights are, so a code or a scale apart would make the same
// expert's product depend on its place.
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

namespace {

namespace cpu = lamina::kernels::cpu;

constexpr int kBlock = cpu::QKA;          // values a block (and a CPU chunk)
constexpr int kBlockBytes = 2 + kBlock;   // ggml's block_q8_0: fp16 d, 32 codes
constexpr int kRow = cpu::H;              // the widest activation ActQ holds
constexpr int kChunks = kRow / kBlock;
constexpr int kRows = 64;

using CpuQuant = void (*)(const float*, int, cpu::ActQ&);

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// The GPU's blocks and scales for `x` against one CPU quantizer's, row by row; the bytes apart (codes, d, scale bits)
int compare(const char* name, const char* cpu_name, CpuQuant quant, const std::vector<float>& x,
            const std::vector<uint8_t>& blocks, const std::vector<float>& scales) {
    auto a = std::make_unique<cpu::ActQ>();
    long long bad = 0, first = -1;
    for (int r = 0; r < kRows; ++r) {
        quant(x.data() + (size_t) r * kRow, kRow, *a);
        for (int k = 0; k < kChunks; ++k) {
            const size_t b = (size_t) r * kChunks + (size_t) k;
            const uint8_t* g = blocks.data() + b * kBlockBytes;
            const uint16_t d = lamina::kernels::f16_from_f32(a->scale[k]);
            long long here =
                (bits(scales[b]) != bits(a->scale[k])) + (g[0] != (uint8_t) (d & 0xFF)) + (g[1] != (uint8_t) (d >> 8));
            for (int i = 0; i < kBlock; ++i) here += g[2 + i] != (uint8_t) a->q[k * kBlock + i];
            if (here != 0 && first < 0) first = (long long) b;
            bad += here;
        }
    }
    std::printf("  %-28s against %-15s %s (%lld bytes apart)\n", name, cpu_name, bad ? "*** WRONG ***" : "byte-exact",
                bad);
    if (first >= 0) {
        quant(x.data() + (size_t) (first / kChunks) * kRow, kRow, *a);
        const int k = (int) (first % kChunks);
        std::printf("      first: block %lld, scale GPU %.9g CPU %.9g, code 0 GPU %d CPU %d\n", first,
                    (double) scales[(size_t) first], (double) a->scale[k],
                    (int) (int8_t) blocks[(size_t) first * kBlockBytes + 2], (int) a->q[k * kBlock]);
    }
    return bad != 0;
}

int run_case(const char* name, const std::vector<float>& x) {
    const size_t n = x.size(), nb = n / kBlock;
    float *d_x = nullptr, *d_s = nullptr;
    uint8_t* d_b = nullptr;
    check(cudaMalloc(&d_x, n * sizeof(float)), "malloc x");
    check(cudaMalloc(&d_b, nb * kBlockBytes), "malloc blocks");
    check(cudaMalloc(&d_s, nb * sizeof(float)), "malloc scales");
    check(cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    lamina::kernels::quantize_q8_0_scaled(d_x, d_b, d_s, (int64_t) n, nullptr);
    std::vector<uint8_t> blocks(nb * kBlockBytes);
    std::vector<float> scales(nb);
    check(cudaMemcpy(blocks.data(), d_b, blocks.size(), cudaMemcpyDeviceToHost), "back blocks");
    check(cudaMemcpy(scales.data(), d_s, nb * sizeof(float), cudaMemcpyDeviceToHost), "back scales");
    cudaFree(d_x);
    cudaFree(d_b);
    cudaFree(d_s);
    int bad = compare(name, "act_quant_avx2", cpu::act_quant_avx2, x, blocks, scales);
    if (cpu::cpu_avx512_ok()) bad += compare(name, "act_quant", cpu::act_quant, x, blocks, scales);
    return bad;
}

// kRows rows of values from `gen(i)`, i the value's index
std::vector<float> fill(const std::function<float(size_t)>& gen) {
    std::vector<float> x((size_t) kRows * kRow);
    for (size_t i = 0; i < x.size(); ++i) x[i] = gen(i);
    return x;
}

}   // namespace

int main() {
    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    bad += run_case("normal", fill([&](size_t) { return nd(rng); }));
    // magnitudes over 2^-40..2^40 within a row, a block's max far from most of its values
    bad += run_case("heavy-tailed", fill([&](size_t) { return nd(rng) * std::exp2(nd(rng) * 13.0f); }));
    // a block's |max| 127 * 2^e (the scale 2^e, its reciprocal exact): the other values k + 0.5 times 2^e, every
    // product a tie the rounding takes away from zero; the max's sign alternating by block
    bad += run_case("exact ties", fill([&](size_t i) {
                        const size_t b = i / kBlock;
                        const int e = (int) (b % 41) - 20, j = (int) (i % kBlock);
                        const float sign = (b & 1) ? -1.0f : 1.0f;
                        if (j == (int) (b % kBlock)) return sign * std::ldexp(127.0f, e);
                        const int k = (int) ((i * 2654435761u) % 253) - 126;   // -126..126
                        return std::ldexp((float) k + (k < 0 ? -0.5f : 0.5f), e);
                    }));
    // blocks of zeros (+0 and -0), one value alone, and values at 1e-30 (scales far below 1, still normal)
    bad += run_case("zeros, lone values, tiny", fill([&](size_t i) {
                        const size_t b = i / kBlock;
                        const int j = (int) (i % kBlock);
                        switch (b % 4) {
                            case 0: return (j & 1) ? -0.0f : 0.0f;
                            case 1: return j == (int) (b % kBlock) ? nd(rng) : 0.0f;
                            case 2: return nd(rng) * 1e-30f;
                            default: return nd(rng);
                        }
                    }));
    std::printf("\nq8_0_scaled_parity: %d failures over 4 distributions (%s)\n", bad,
                cpu::cpu_avx512_ok() ? "AVX2 and AVX-512" : "AVX2 alone: this CPU has no AVX-512");
    return bad ? 1 : 0;
}
