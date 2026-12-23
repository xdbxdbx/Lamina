// tests/core/ram_experts_test.cpp - RamExperts (ram_experts.hpp) on the first GPU with small experts of real blocks: a
// prompt chunk's experts each multiplied once from their blob (the card's, those across the link) or by the CPU (its
// rows bitwise the pool's on the blob as loaded), a window's likewise, and every expert's blob whole in the cell the
// tables name after the chunks' promotions, the moves after a prompt and an answer's; the same with a split's streamed
// chunks.  No device: skipped (77).
#include "ggml.h"
#include "lamina/core/ram_experts.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cpu = lamina::kernels::cpu;
namespace K = lamina::kernels;
using namespace lamina::core;

constexpr int kExperts = 40, kTopK = 4, kIn = 256, kFf = 128, kLi = 3;
constexpr int kChunk = 96, kWindow = 4;
constexpr int kFew = 12, kMost = 30;   // the experts on the card: too few to stream the others, enough to
constexpr float kSentinel = -1.2345e33f;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("CUDA: %s\n", cudaGetErrorString(e));
    std::exit(1);
}

/// A device array of n T
template <class T> struct Dev {
    T* d = nullptr;
    size_t n;
    explicit Dev(size_t n) : n(n) { ck(cudaMalloc(&d, n * sizeof(T))); }
    ~Dev() { (void) cudaFree(d); }
    Dev(const Dev&) = delete;
    void put(const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

struct Rig {
    std::mt19937 rng{7};
    K::NativeExpertLayout gl = K::native_expert_layout(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, kIn, kFf);
    cpu::NativeFmt fmt;
    size_t stride = 0;
    std::vector<std::vector<uint8_t>> blobs;   // by expert, as loaded
    ExpertStore store;
    Mapped<uint8_t> ram_cells;
    cudaStream_t st = nullptr;
    Dev<uint8_t> card, seen;
    Dev<int32_t> ids, tok;
    Dev<float> x, parts;
    std::vector<float> xh;
    int on_card;
    std::unique_ptr<cpu::ExpertPool> pool = std::make_unique<cpu::ExpertPool>(1);
    RamExperts ram;

    /// `on_card` of the experts on the card; `split`: the card one of two, the other without layers
    Rig(const RamOptions& o, int on_card, bool split)
        : stride((K::native_expert_layout(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, kIn, kFf).bytes + 127) / 128 * 128),
          card((size_t) on_card * stride + lamina::kWeightPad), seen(kExperts * stride), ids(kChunk * kTopK),
          tok(kChunk * kTopK), x((size_t) kChunk * kIn), parts((size_t) kChunk * kTopK * kIn), on_card(on_card) {
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, kIn, kFf, fmt, err)) check(false, err);
        gl.act = fmt.act = K::ExpertAct::gelu;
        std::normal_distribution<float> gauss(0.f, 0.05f);
        for (int e = 0; e < kExperts; ++e) {
            std::vector<uint8_t>& b = blobs.emplace_back(stride, (uint8_t) 0);
            std::vector<float> w((size_t) kIn * kFf);
            for (const size_t at : {(size_t) 0, gl.up_off, gl.down_off}) {
                std::generate(w.begin(), w.end(), [&] { return gauss(rng); });
                const bool down = at == gl.down_off;
                ggml_quantize_chunk(GGML_TYPE_Q4_0, w.data(), b.data() + at, 0, down ? kIn : kFf, down ? kFf : kIn,
                                    nullptr);
            }
        }
        ram_cells.alloc((size_t) (kExperts - on_card) * stride, cudaHostAllocMapped | cudaHostAllocPortable);
        for (int e = 0; e < kExperts; ++e)
            if (e < on_card)
                ck(cudaMemcpy(card.d + (size_t) e * stride, blobs[(size_t) e].data(), stride, cudaMemcpyHostToDevice));
            else std::memcpy(ram_cells.h + (size_t) (e - on_card) * stride, blobs[(size_t) e].data(), stride);
        store.stride = stride;
        store.n = kExperts;
        store.on_card = on_card;
        store.card = card.d;
        store.ram = ram_cells.d;
        store.ram_h = ram_cells.h;
        ck(cudaStreamCreate(&st));
        ram.add(kLi, 0, store, gl);
        if (split) ram.start(o, {0, 0}, {st, nullptr}, kIn, kTopK, kWindow);
        else ram.start(o, {0}, {st}, kIn, kTopK, kWindow);
        xh.resize(x.n);
        std::normal_distribution<float> one(0.f, 1.f);
        std::generate(xh.begin(), xh.end(), [&] { return one(rng); });
        x.put(xh);
    }

    /// T rows' picks, distinct in a row, most of them of the kTopK * 2 experts from `hot`
    std::vector<int32_t> picks(int T, int hot) {
        std::vector<int32_t> v;
        std::uniform_int_distribution<int> any(0, kExperts - 1), near(0, kTopK * 2 - 1), often(0, 9);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kTopK;) {
                const int e = often(rng) > 0 ? (hot + near(rng)) % kExperts : any(rng);
                if (std::find(v.end() - k, v.end(), e) != v.end()) continue;
                v.push_back(e);
                ++k;
            }
        return v;
    }

    /// Row t of x through expert e's blob as loaded, on the CPU
    std::vector<float> expected(int t, int e) {
        std::vector<uint8_t> act(cpu::kNativeActBytes);
        std::vector<float> out((size_t) kIn);
        cpu::native_quant_act(fmt, xh.data() + (size_t) t * kIn, act.data());
        cpu::ExpertJobMulti j;
        j.blob = blobs[(size_t) e].data();
        j.nt = 1;
        j.nact[0] = act.data();
        j.out[0] = out.data();
        pool->run_native(fmt, &j, 1);
        return out;
    }

    bool same_row(const std::vector<float>& rows, size_t r, const std::vector<float>& want) const {
        return std::memcmp(rows.data() + r * kIn, want.data(), kIn * sizeof(float)) == 0;
    }

    /// Whether every expert's blob is whole where the card's tables say it is
    bool blobs_whole() {
        ck(cudaStreamSynchronize(st));
        std::vector<int32_t> slot((size_t) kExperts), cell((size_t) kExperts);
        ck(cudaMemcpy(slot.data(), ram.slots(kLi), slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(cell.data(), ram.ram_cells(kLi), cell.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const std::vector<uint8_t> vram = card.get();
        for (int e = 0; e < kExperts; ++e) {
            const int s = slot[(size_t) e], c = cell[(size_t) e];
            if ((s >= 0) == (c >= 0)) return false;
            const uint8_t* const at = s >= 0 ? vram.data() + (size_t) s * stride : ram_cells.h + (size_t) c * stride;
            if (std::memcmp(at, blobs[(size_t) e].data(), stride) != 0) return false;
        }
        return true;
    }
    int held(int first, int n) {   // of the experts [first, first + n), those on the card
        std::vector<int32_t> slot((size_t) kExperts);
        ck(cudaMemcpy(slot.data(), ram.slots(kLi), slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return (int) std::count_if(slot.begin() + first, slot.begin() + first + n, [](int32_t s) { return s >= 0; });
    }

    /// A prompt chunk; whether each used expert was multiplied once, from its blob or by the CPU
    bool chunk(int hot) {
        const std::vector<int32_t> v = picks(kChunk, hot);
        ids.put(v);
        const ChunkOrder* const k = ram.plan_chunk(kLi, ids.d, (int) v.size());
        ck(cudaStreamSynchronize(st));
        const std::vector<int32_t> place = ids.get(), bounds = k != nullptr ? k->bounds : std::vector<int32_t>{};
        const int cpu0 = k != nullptr ? on_card + k->link : 0, cpu1 = k != nullptr ? cpu0 + k->cpu : 0;
        // the entries by place, as the engines' sort leaves them
        std::vector<int32_t> ent(v.size()), row(v.size());
        std::iota(ent.begin(), ent.end(), 0);
        const auto at = [&](int e) { return place[(size_t) e]; };
        std::stable_sort(ent.begin(), ent.end(), [&](int a, int b) { return at(a) < at(b); });
        for (size_t r = 0; r < ent.size(); ++r) row[r] = ent[r] / kTopK;
        tok.put(row);
        std::vector<int> times((size_t) kExperts, 0);   // by place
        const auto multiply = [&](const uint8_t* w, int first, int n) {
            for (int i = 0; i < n; ++i) ++times[(size_t) (first + i)];
            ck(cudaMemcpyAsync(seen.d + (size_t) first * stride, w, (size_t) n * stride, cudaMemcpyDeviceToDevice, st));
        };
        if (k != nullptr) ram.run_chunk(kLi, x.d, tok.d, parts.d, multiply);
        else
            ram.run_streamed(kLi, [&](const uint8_t* rest) {
                multiply(card.d, 0, on_card);
                multiply(rest, on_card, kExperts - on_card);
            });
        ck(cudaStreamSynchronize(st));
        const std::vector<uint8_t> blob = seen.get();
        const std::vector<float> rows = parts.get();
        bool ok = true;
        for (size_t r = 0; r < ent.size(); ++r) {
            const int e = v[(size_t) ent[r]], p = at(ent[r]);
            if (k != nullptr) ok = ok && (int) r >= bounds[(size_t) p] && (int) r < bounds[(size_t) p + 1];
            if (p >= cpu0 && p < cpu1) ok = ok && times[(size_t) p] == 0 && same_row(rows, r, expected(row[r], e));
            else
                ok = ok && times[(size_t) p] == 1 &&
                     std::memcmp(blob.data() + (size_t) p * stride, blobs[(size_t) e].data(), stride) == 0;
        }
        return ok;
    }

    /// A window of T rows run eagerly on the CPU: the rows of its experts in RAM, those on the card left alone
    bool window(int T, int hot) {
        const std::vector<int32_t> v = picks(T, hot);
        ids.put(v);
        parts.put(std::vector<float>(parts.n, kSentinel));
        ram.publish(kLi, ids.d, x.d, T);
        ram.merge(kLi, ids.d, parts.d, T);
        ck(cudaStreamSynchronize(st));
        std::vector<int32_t> slot((size_t) kExperts);
        ck(cudaMemcpy(slot.data(), ram.slots(kLi), slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const std::vector<float> rows = parts.get();
        bool ok = true;
        for (size_t e = 0; e < v.size(); ++e)
            ok = ok && same_row(rows, e,
                                slot[(size_t) v[e]] >= 0 ? std::vector<float>((size_t) kIn, kSentinel)
                                                         : expected((int) e / kTopK, v[e]));
        return ok;
    }
};

constexpr int kChunks = 6;

void follows_the_text(RamRun run, int on_card, bool split, const std::string& name) {
    RamOptions o;
    o.run = run;
    o.workers = 2;
    Rig r(o, on_card, split);
    const bool windows = r.ram.cpu();
    check(r.blobs_whole(), name + ": as loaded");
    r.ram.begin_feed(kChunks);
    check(r.ram.streams(kLi) == split, name + (split ? ": streams" : ": does not stream"));
    bool ok = true;
    for (int i = 0; i < kChunks; ++i) ok = r.chunk(16) && ok;
    check(ok, name + ": a prompt's chunks");
    if (windows) check(r.window(3, 16), name + ": the prompt's last rows, after its chunks' promotions");
    r.ram.end_feed();
    check(r.blobs_whole(), name + ": every blob whole after the prompt");
    check(r.held(16, kTopK * 2) == kTopK * 2, name + ": the prompt's experts on the card");
    if (!windows) return;
    ok = true;
    for (int i = 0; i < 400; ++i) {
        ok = r.window(kWindow, 28) && ok;
        r.ram.kept(kWindow);
    }
    check(ok, name + ": an answer's windows");
    check(r.blobs_whole(), name + ": every blob whole after the answer");
    check(r.held(28, kTopK * 2) == kTopK * 2, name + ": the answer's experts on the card");
}

void stays(bool split) {
    RamOptions o;
    o.moves = false;
    o.workers = 2;
    Rig r(o, split ? kMost : kFew, split);
    r.ram.begin_feed(2);
    const bool ok = r.chunk(16) && r.chunk(16);
    r.ram.end_feed();
    check(ok && r.blobs_whole() && r.held(0, r.on_card) == r.on_card,
          "no moves: the experts stay as loaded" + std::string(split ? ", streamed" : ""));
}

/// --ram-stream 0: a split's chunks read the experts they use
void no_stream() {
    RamOptions o;
    o.stream = false;
    Rig r(o, kMost, true);
    r.ram.begin_feed(2);
    const bool planned = !r.ram.streams(kLi), ok = r.chunk(16) && r.chunk(16);
    r.ram.end_feed();
    check(planned && ok && r.blobs_whole(), "no streaming: the experts used alone");
}

/// A prompt of one chunk does not stream: its experts are promoted at once
void one_chunk() {
    RamOptions o;
    o.workers = 2;
    Rig r(o, kMost, true);
    r.ram.begin_feed(1);
    const bool alone = !r.ram.streams(kLi), ok = r.chunk(28);
    r.ram.end_feed();
    check(alone && ok && r.blobs_whole() && r.held(28, kTopK * 2) == kTopK * 2,
          "one chunk: not streamed, promoted at once");
}

/// The blobs of a window's groups in RAM, copied to the card's stage
void stages() {
    RamOptions o;
    o.run = RamRun::Card;
    Rig r(o, kFew, false);
    check(!r.ram.cpu(), "card: no CPU");
    std::vector<unsigned long long> at;
    for (const int c : {5, 0, 27, 11}) at.push_back((unsigned long long) (r.store.ram + (size_t) c * r.stride));
    Dev<unsigned long long> groups(at.size());
    Dev<int32_t> count(1);
    groups.put(at);
    count.put({(int32_t) at.size()});
    const unsigned long long* const staged = r.ram.stage(kLi, groups.d, count.d);
    ck(cudaStreamSynchronize(r.st));
    std::vector<unsigned long long> to(at.size());
    ck(cudaMemcpy(to.data(), staged, to.size() * sizeof(to[0]), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (size_t g = 0; g < at.size(); ++g) {
        std::vector<uint8_t> b(r.stride);
        ck(cudaMemcpy(b.data(), reinterpret_cast<const void*>(to[g]), r.stride, cudaMemcpyDeviceToHost));
        const size_t cell = (size_t) ((const uint8_t*) at[g] - r.store.ram) / r.stride;
        ok = ok && to[g] != at[g] && b == r.blobs[(size_t) r.on_card + cell];
    }
    check(ok, "card: a window's blobs in the stage");
}

}   // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    follows_the_text(RamRun::Cpu, kFew, false, "cpu");
    follows_the_text(RamRun::Card, kFew, false, "card");
    follows_the_text(RamRun::Cpu, kMost, true, "split");
    stays(false);
    stays(true);
    no_stream();
    one_chunk();
    stages();
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
