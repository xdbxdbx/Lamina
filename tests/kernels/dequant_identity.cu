// tests/kernels/dequant_identity.cu - the three ways a format's blocks become FP16, on random blocks (any scale bits):
// dequant_f16's wide kernel (an output 16-byte aligned; LAMINA_DEQUANT_WIDE=1 here, as on compute capability 8.6), its
// narrow one (the output shifted by an element) and the grouped experts' iq_dequant_f16 (the formats it shares), each
// format's the same FP16 bytes: one dequant8.cuh transcription, three addressings.  Prints the wide and narrow
// kernels' times.  Exit 0 when every format matches.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dequant_f16.hpp"
#include "lamina/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Format {
    const char* name;
    int type, block_values, block_bytes;
    bool wide, experts;   // a wide kernel; iq_dequant_f16 takes it
};
constexpr Format kFormats[] = {
    {"Q2_0", lamina::GgmlType::Q2_0, 64, 18, false, true},
    {"Q4_0", lamina::GgmlType::Q4_0, 32, 18, false, false},
    {"Q5_0", lamina::GgmlType::Q5_0, 32, 22, false, true},
    {"Q8_0", lamina::GgmlType::Q8_0, 32, lamina::kQ8_0Bytes, true, true},
    {"IQ4_NL", lamina::GgmlType::IQ4_NL, 32, 18, false, true},
    {"Q3_K", lamina::GgmlType::Q3_K, 256, 110, false, true},
    {"Q4_K", lamina::GgmlType::Q4_K, 256, 144, true, true},
    {"Q5_K", lamina::GgmlType::Q5_K, 256, 176, true, true},
    {"Q6_K", lamina::GgmlType::Q6_K, 256, 210, true, true},
    {"IQ4_XS", lamina::GgmlType::IQ4_XS, 256, 136, true, true},
};
constexpr int64_t kRows = 1536, kCols = 2560;
constexpr int kTimed = 20;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

// the FP16 bytes of `run` into `out`, and its time a call (ms; 0: not timed)
template <class F> float take(F&& run, uint8_t* out, size_t bytes, std::vector<uint8_t>& host, bool timed) {
    check(cudaMemset(out, 0, bytes), "memset");
    run();
    check(cudaDeviceSynchronize(), "dequant");
    check(cudaMemcpy(host.data(), out, bytes, cudaMemcpyDeviceToHost), "copy");
    if (!timed) return 0.0f;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int it = 0; it < kTimed; ++it) run();
    cudaEventRecord(e1);
    check(cudaEventSynchronize(e1), "timing");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / kTimed;
}

}   // namespace

int main() {
#ifdef _WIN32
    _putenv_s("LAMINA_DEQUANT_WIDE", "1");
#else
    setenv("LAMINA_DEQUANT_WIDE", "1", 1);
#endif
    const size_t n = (size_t) (kRows * kCols), bytes = n * 2;
    uint8_t* o = nullptr;
    check(cudaMalloc(&o, bytes + 16), "output");
    std::vector<uint8_t> wide(bytes), narrow(bytes), experts(bytes);
    std::mt19937 rng(7);
    int bad = 0;
    for (const Format& f : kFormats) {
        std::vector<uint8_t> h((size_t) (kRows * kCols / f.block_values * f.block_bytes));
        for (auto& b : h) b = (uint8_t) rng();
        uint8_t* db = nullptr;
        check(cudaMalloc(&db, h.size()), "blocks");
        check(cudaMemcpy(db, h.data(), h.size(), cudaMemcpyHostToDevice), "blocks");
        uint16_t* aligned = (uint16_t*) o;
        uint16_t* shifted = (uint16_t*) (o + 2);
        const float ms_w = take([&] { lamina::kernels::dequant_f16(f.type, db, 0, kRows, kCols, aligned, nullptr); }, o,
                                bytes, wide, true);
        const float ms_n = take([&] { lamina::kernels::dequant_f16(f.type, db, 0, kRows, kCols, shifted, nullptr); },
                                o + 2, bytes, narrow, true);
        bool same = std::memcmp(wide.data(), narrow.data(), bytes) == 0;
        if (f.experts) {
            take([&] { lamina::kernels::iq_dequant_f16(f.type, db, (int64_t) n, aligned, nullptr); }, o, bytes, experts,
                 false);
            same = same && std::memcmp(wide.data(), experts.data(), bytes) == 0;
        }
        std::printf("%-7s %s | %s %.3f ms, narrow %.3f ms\n", f.name, same ? "identical" : "DIFFERENT",
                    f.wide ? "wide" : "narrow", ms_w, ms_n);
        bad += same ? 0 : 1;
        cudaFree(db);
    }
    cudaFree(o);
    std::printf("dequant_identity: %s\n", bad ? "MISMATCH" : "every format's wide, narrow and experts' bytes the same");
    return bad ? 1 : 0;
}
