// tests/core/session_test.cpp - session.hpp for every compiled shape: session_init carves every layer's state from
// the bytes session_bytes counts and none past them, and a checkpoint loaded into the session and saved from it again
// gives back the same bytes, its token window too, while one saved after session_zero holds zeros.  A GPU, under a
// second; no device: skipped (77).
#include "lamina/core/geometry.hpp"
#include "lamina/core/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace lamina::core;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr int64_t kCells = 1024;    // the context the sessions are carved for
constexpr uint64_t kGuard = 4096;   // bytes after the session's, which must stay as they were
constexpr uint8_t kGuardByte = 0x5A;

bool inside(const void* p, const uint8_t* base, uint64_t used) {
    return p != nullptr && (const uint8_t*) p >= base && (const uint8_t*) p < base + used;
}

}   // namespace

int main() {
    std::printf("session_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaStream_t cs = nullptr;
    if (cudaStreamCreate(&cs) != cudaSuccess) {
        std::printf("FAIL: a stream\n");
        return 1;
    }
    for (int shape = 0; shape < kShapeCount; ++shape) {
        const ModelGeometry& g = kCompiledShapes[shape];
        const std::string title = kShapeTitles[shape];
        std::printf("%s\n", title.c_str());
        const uint64_t bytes = session_bytes(g, kCells);
        uint8_t* base = nullptr;
        if (cudaMalloc((void**) &base, bytes + kGuard) != cudaSuccess ||
            cudaMemset(base, kGuardByte, bytes + kGuard) != cudaSuccess) {
            check(false, "the session's memory");
            continue;
        }
        SessionState s;
        const uint64_t used = session_init(g, kCells, g.n_expert_used, base, s);
        check(used > 0 && used <= bytes, "carved " + std::to_string(used) + " of " + std::to_string(bytes) + " B");
        bool in = inside(s.gdn_state, base, used) && inside(s.ple_hist, base, used);
        for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
            const QsaState& q = s.qsa_states[i];
            for (const KvArray& a : qsa_kv_arrays(q, g)) in = in && inside(a.data, base, used);
            in = in && inside(q.page_table, base, used) && inside(q.idx_tail, base, used) &&
                 inside(q.idx_dead, base, used) && inside(q.idx_pooled, base, used);
        }
        check(in, "every layer's state inside the carve");

        // a checkpoint: a pattern loaded, then saved again; after session_zero, zeros
        const uint64_t cb = session_ckpt_bytes(g);
        std::vector<uint8_t> pattern((size_t) cb), back((size_t) cb, 0xff);
        for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (uint8_t) (i * 13 + shape + 1);
        session_zero(s, g, cs);
        const bool loaded = session_ckpt_load(s, g, pattern.data(), cs);
        const bool saved = session_ckpt_save(s, g, back.data(), cs);
        check(loaded && saved && back == pattern,
              "a checkpoint loaded and saved: the same " + std::to_string(cb) + " B");
        session_zero(s, g, cs);
        session_ckpt_put_window(g, pattern.data(), -1, -1);
        std::vector<uint8_t> zeroed((size_t) cb, 0xff);
        const bool saved0 = session_ckpt_save(s, g, zeroed.data(), cs);
        const std::vector<uint8_t> window(pattern.end() - 2 * sizeof(int32_t), pattern.end());   // (its two tokens)
        size_t first = 0;   // the first byte that is not zero
        while (first + window.size() < zeroed.size() && zeroed[first] == 0) ++first;
        check(saved0 && first + window.size() == zeroed.size() &&
                  std::equal(window.begin(), window.end(), zeroed.end() - (long) window.size()),
              "after session_zero: zeros, an empty token window" +
                  (first + window.size() < zeroed.size() ? " (byte " + std::to_string(first) + " is not)" : ""));
        // each layer's regions in the prompt path's stage of one layer (prefill's marks): within its room, the
        // largest layer's filling it
        uint64_t most = 0;
        bool fit = true;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            uint64_t room = 0;
            for (const CkptPart& p : session_ckpt_parts(s, g, l, l + 1, 0)) room += session_ckpt_stage_room(p.bytes);
            fit = fit && room <= session_ckpt_layer_bytes(g);
            most = std::max(most, room);
        }
        check(fit && most == session_ckpt_layer_bytes(g),
              "a layer's regions fit the stage's room (" + std::to_string(session_ckpt_layer_bytes(g)) + " B)");
        session_free(s);
        std::vector<uint8_t> guard((size_t) kGuard);
        cudaMemcpy(guard.data(), base + bytes, kGuard, cudaMemcpyDeviceToHost);
        bool untouched = true;
        for (const uint8_t b : guard) untouched = untouched && b == kGuardByte;
        check(untouched, "nothing written past session_bytes");
        cudaFree(base);
    }
    cudaStreamDestroy(cs);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
