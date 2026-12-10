// tests/kernels/q8_0_code_test.cu - q8_0_code (q8_halves.cuh), the q8_0 K/V cells' quantizer of the qwen35, Hy4-flash
// and Inkling 2 paths, bitwise against ggml-cuda's quantize_f32_q8_0_block (mainline's q8_0 cells) from a file of
// either compile mode: this one has no --use_fast_math (as the qwen35 path's kernels), q8_0_code_fm.cu has it (as
// Hy4-flash's and Inkling 2's, and ggml-cuda).  Blocks: random values over eight decades; values on the codes'
// rounding ties; zeros, a NaN, an infinity, the largest floats, subnormals and scales that are subnormal.  A GPU,
// well under a second; no device: skipped (77).
#include "q8_0_code_cells.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

void cells_ieee(const float* x, uint8_t* y, int n, cudaStream_t s) {
    q8_0_code_cells<<<cell_grid(n), kCellWarps * 32, 0, s>>>(x, y, n);
}

namespace {

constexpr int kRandom = 1 << 20;   // blocks of random values
constexpr int kTies = 1 << 16;     // blocks of values on rounding ties
constexpr int kBlock = lamina::kQ8Values;
constexpr int kBytes = lamina::kQ8_0Bytes;

/// The edge blocks: each lane's value from its index
std::vector<std::vector<float>> edge_blocks() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    std::vector<std::vector<float>> out;
    auto block = [&](auto value) {
        std::vector<float> b(kBlock);
        for (int i = 0; i < kBlock; ++i) b[i] = value(i);
        out.push_back(b);
    };
    block([](int) { return 0.0f; });
    block([](int i) { return (float) (i - 16) * 1e-40f; });                         // subnormal values
    block([](int i) { return (float) (i - 16) * (FLT_MIN / 4.0f); });               // amax normal, the scale subnormal
    block([](int i) { return (float) (i - 16) * (FLT_MIN * 8.0f); });               // the scale normal again
    block([&](int i) { return i == 5 ? nan : (float) (i - 16) * 0.25f; });          // a NaN among values
    block([&](int i) { return i == 9 ? -inf : (float) (i - 16) * 0.25f; });         // an infinity
    block([](int i) { return (i & 1 ? -FLT_MAX : FLT_MAX) * ((float) i / 31); });   // the largest floats
    return out;
}

}   // namespace

int main() {
    std::printf("q8_0_code_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261210);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> decade(-4.0f, 4.0f);
    std::uniform_int_distribution<int> code(-127, 126);
    const auto edges = edge_blocks();
    const int n = kRandom + kTies + (int) edges.size();
    std::vector<float> x((size_t) n * kBlock);
    float* p = x.data();
    for (int b = 0; b < kRandom; ++b) {
        const float scale = std::pow(10.0f, decade(rng));
        for (int i = 0; i < kBlock; ++i) *p++ = normal(rng) * scale;
    }
    for (int b = 0; b < kTies; ++b) {   // the block's amax first, then values half a step between two codes
        const float amax = std::pow(10.0f, decade(rng)), step = amax / 127.0f;
        *p++ = b & 1 ? -amax : amax;
        for (int i = 1; i < kBlock; ++i) *p++ = ((float) code(rng) + 0.5f) * step;
    }
    for (const auto& e : edges) p = std::copy(e.begin(), e.end(), p);

    float* xd = nullptr;
    uint8_t* yd = nullptr;
    cudaStream_t s = nullptr;
    const size_t out_bytes = (size_t) n * kBytes;
    if (cudaMalloc((void**) &xd, x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &yd, 3 * out_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMemcpy(xd, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("FAIL: the buffers: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    blocks_ggml(xd, yd, n, s);
    cells_ieee(xd, yd + out_bytes, n, s);
    cells_fast_math(xd, yd + 2 * out_bytes, n, s);
    std::vector<uint8_t> y(3 * out_bytes);
    if (cudaMemcpyAsync(y.data(), yd, y.size(), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        std::printf("FAIL: the kernels: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    const char* kinds[] = {"random", "ties", "edge"};
    auto kind = [&](int b) { return b < kRandom ? 0 : b < kRandom + kTies ? 1 : 2; };
    int failed = 0;
    for (int v = 1; v <= 2; ++v) {
        const uint8_t* ref = y.data();
        const uint8_t* got = y.data() + v * out_bytes;
        int diff[3] = {};
        for (int b = 0; b < n; ++b) {
            const uint8_t* r = ref + (size_t) b * kBytes;
            const uint8_t* g = got + (size_t) b * kBytes;
            if (std::memcmp(r, g, kBytes) == 0) continue;
            if (diff[0] + diff[1] + diff[2] < 3) {
                int i = 2;
                while (i < kBytes && r[i] == g[i]) ++i;
                uint16_t rd, gd;
                std::memcpy(&rd, r, 2);
                std::memcpy(&gd, g, 2);
                std::printf("    block %d (%s): d %04x against ggml's %04x", b, kinds[kind(b)], gd, rd);
                if (i < kBytes)
                    std::printf(", code %d: %d against %d", i - 2, (int) (int8_t) g[i], (int) (int8_t) r[i]);
                std::printf("\n");
            }
            ++diff[kind(b)];
        }
        const int all = diff[0] + diff[1] + diff[2];
        std::printf("  %s %s: %d of %d blocks differ from ggml's (%s %d, %s %d, %s %d)\n", all ? "FAIL" : "ok  ",
                    v == 1 ? "without --use_fast_math" : "with --use_fast_math", all, n, kinds[0], diff[0], kinds[1],
                    diff[1], kinds[2], diff[2]);
        failed += all != 0;
    }
    cudaFree(xd);
    cudaFree(yd);
    cudaStreamDestroy(s);
    return failed ? 1 : 0;
}
