// tests/kernels/mapped_copy_test.cu - copy_from_mapped (mapped_copy.hpp) at every count, whole float4s and a tail of
// one to three floats, from 16-byte aligned pointers and from pointers a word past them (a word a thread): from mapped
// host memory to the device, and back into mapped host memory as the split head copies its logits (rows past the main
// GPU's share of a vocabulary of any size, a window of any length); the floats before and past the copy left as they
// were.  Then every count at once, aligned and not, as copy_from_mapped_multi's copies of one launch.  A GPU, well
// under a second; no device: skipped (77).
#include "lamina/kernels/mapped_copy.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr int64_t kMost = 4096 + 7;   // the largest count: several blocks' float4s and a tail
constexpr int64_t kPast = 4;          // floats after the count that must stay as they were
constexpr float kUntouched = -1.0f;

int g_fail = 0;

void check(bool ok, int64_t n, int64_t at) {
    std::printf("  %s %lld floats%s\n", ok ? "ok  " : "FAIL", (long long) n, at ? ", a word past alignment" : "");
    if (!ok) ++g_fail;
}

}   // namespace

int main() {
    std::printf("mapped_copy_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const size_t bytes = (size_t) (kMost + kPast) * sizeof(float);
    float *in_h = nullptr, *in_m = nullptr, *out_h = nullptr, *out_m = nullptr, *dev = nullptr;
    cudaStream_t s = nullptr;
    if (cudaHostAlloc((void**) &in_h, bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &in_m, in_h, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &out_h, bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &out_m, out_h, 0) != cudaSuccess ||
        cudaMalloc((void**) &dev, bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL: the buffers: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const int64_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 1021, 1024, kMost - 1};
    // the copies land at `at` (0, or a word past the aligned start), the rest of `out` untouched
    auto reset = [&] {
        for (int64_t i = 0; i < kMost + kPast; ++i) {
            in_h[i] = (float) (i + 1);
            out_h[i] = kUntouched;
        }
        return cudaMemsetAsync(dev, 0, bytes, s) == cudaSuccess;
    };
    auto copied = [&](int64_t at, int64_t n) {
        bool ok = true;
        for (int64_t i = 0; ok && i < at; ++i) ok = out_h[i] == kUntouched;
        for (int64_t i = at; ok && i < at + n; ++i) ok = out_h[i] == in_h[i];
        for (int64_t i = at + n; ok && i < at + n + kPast && i < kMost + kPast; ++i) ok = out_h[i] == kUntouched;
        return ok;
    };
    for (const int64_t at : {0, 1})
        for (const int64_t n : counts) {
            const bool ran = reset();
            lamina::kernels::copy_from_mapped(dev + at, in_m + at, n, s);    // mapped host -> device
            lamina::kernels::copy_from_mapped(out_m + at, dev + at, n, s);   // device -> mapped host
            check(ran && cudaStreamSynchronize(s) == cudaSuccess && copied(at, n), n, at);
        }
    // one launch of several copies of their own counts and alignments, into disjoint ranges
    {
        const bool ran = reset();
        const int64_t sizes[8] = {3, 1021, 4, 13, 1024, 5, 9, 8};
        lamina::kernels::MappedCopy in[8], back[8];
        int64_t at = 0;
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            const int64_t n = sizes[i], start = at + (i & 1);
            in[i] = {dev + start, in_m + start, n};
            back[i] = {out_m + start, dev + start, n};
            at = (start + n + kPast + 3) & ~3;
        }
        lamina::kernels::copy_from_mapped_multi(in, 8, s);
        lamina::kernels::copy_from_mapped_multi(back, 8, s);
        ok = ran && at <= kMost && cudaStreamSynchronize(s) == cudaSuccess;
        for (int i = 0; ok && i < 8; ++i) {
            const int64_t start = (const float*) back[i].dst - out_m;
            for (int64_t j = start; ok && j < start + back[i].words; ++j) ok = out_h[j] == in_h[j];
            ok = ok && out_h[start + back[i].words] == kUntouched;
        }
        std::printf("  %s 8 copies in one launch\n", ok ? "ok  " : "FAIL");
        if (!ok) ++g_fail;
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
