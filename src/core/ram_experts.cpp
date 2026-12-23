// src/core/ram_experts.cpp - the routed experts between their cards and pinned RAM (the header)
#include "lamina/core/ram_experts.hpp"

#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/text.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace lamina::core {
namespace {

namespace K = lamina::kernels;
namespace C = lamina::kernels::cpu;

constexpr double kMiB = 1024.0 * 1024.0;

// ---- which experts are on the cards
// (an answer uses other experts than its prompt, and the next answers those of the last: its tokens weigh more)
constexpr double kFeedHalfLife = 8192, kAnswerHalfLife = 2048;   // the tokens over which a pick's count halves
constexpr double kAnswerWeight = 8;                              // an answer's pick in a prompt's
constexpr int kMoveEvery = 32;                                   // an answer's tokens between its moves
constexpr size_t kAnswerMoves = 32;                              // the most at once

// ---- a prompt chunk
constexpr int kHalf = kStageHalf;
constexpr int kCpuRows = 2048;   // the rows of a layer the CPU takes at most (its mapped memory)

// ---- the rates, timed at the start
// (an idle card's link takes a while to come up to speed: the links copy until their best time has stood for so long)
constexpr double kSteadyMs = 500, kSteadier = 0.95;
constexpr int kTimedCopies = 3, kTimedBlobs = 16, kTimedLayers = 12;
// The CPU runs a window's experts up to this much slower than the link brings them: the card runs its own meanwhile
constexpr double kCpuBeside = 1.25;

/// A line of the CPU's cache, which the card's flag and the host's do not share
constexpr size_t kFlagWords = 64 / sizeof(uint32_t);
constexpr unsigned kSpinsAQuery = 1u << 14;

constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;

template <class T> void map(Mapped<T>& m, size_t n) {
    if (m.alloc(n * sizeof(T), kMapped)) return;
    std::fprintf(stderr, "lamina: %.2f GiB of pinned RAM for the experts' rows was refused\n",
                 (double) (n * sizeof(T)) / (double) lamina::kGiB);
    throw Fatal{1};
}

uint32_t load(const uint32_t* p) { return *(const volatile uint32_t*) p; }

/// The CPU's format of the blobs a card reads as `g`; false where ggml-cpu has no dot for a type of theirs
bool cpu_format(const K::NativeExpertLayout& g, C::NativeFmt& f) {
    std::string err;
    if (!C::native_fmt(g.gu_type, g.d_type, g.n_embd, g.n_ff, f, err)) return false;
    if (g.act == K::ExpertAct::relu2) f = C::ungated_fmt(f);
    f.act = g.act;
    f.act_beta = g.act_beta;
    return f.down_off == g.down_off && f.bytes == g.bytes;
}

}   // namespace

RamExperts::~RamExperts() {
    for (Side& c : sides_) {
        if (cuda_faulted() || c.st == nullptr) continue;
        open(c);   // (a run that ends on an error leaves no kernel waiting for this host)
        (void) cudaStreamSynchronize(c.st);
        (void) cudaStreamSynchronize(c.copies);
        (void) cudaStreamSynchronize(c.evicts);
    }
}

// ------------------------------------------------------------------------------------------------ the start
void RamExperts::add(int li, int card, const ExpertStore& store, const K::NativeExpertLayout& layout) {
    if ((int) index_.size() <= li) index_.resize((size_t) li + 1, -1);
    index_[(size_t) li] = (int) layers_.size();
    Layer& y = layers_.emplace_back();
    y.li = li;
    y.card = card;
    y.store = &store;
    if (!cpu_format(layout, y.fmt)) y.fmt.bytes = 0;
    y.places = ExpertPlaces(store.n, store.on_card);
}

void RamExperts::card_memory(Side& c, size_t widest) {
    int n = 0, ram = 0;
    for (const int l : c.layers) {
        const ExpertStore& x = *layers_[(size_t) l].store;
        n = std::max(n, x.n);
        ram = std::max(ram, x.n - x.on_card);
    }
    const int64_t half = stage_half(ram, n, may_stream_);
    c.streams = streams_ram(ram, n, may_stream_);
    c.half_bytes = (size_t) half * widest + lamina::kWeightPad;
    c.half[0] = dzero<uint8_t>((size_t) stage_bytes(widest, half));
    c.half[1] = c.half[0] + c.half_bytes;
    c.spare = c.half[1] + c.half_bytes;
    c.staged = dzero<unsigned long long>((size_t) K::kDoorEntries);
    c.cnt = dzero<int32_t>((size_t) n);
    c.place = dzero<int32_t>((size_t) n);
    c.cnt_h = halloc<int32_t>((size_t) n);
    c.copies = stream_new();
    c.evicts = stream_new();
    c.exchanged = event_new();
    for (int h = 0; h < 2; ++h) {
        c.ready[h] = event_new();
        c.free[h] = event_new();
    }
    for (const int l : c.layers) {
        Layer& y = layers_[(size_t) l];
        y.table_d = dalloc<int32_t>(y.places.table().size());
        y.stale = true;
        upload(y);
        map(y.ids, (size_t) K::kDoorEntries);
        y.landed = event_new();
        if (!c.streams) continue;
        y.used = dzero<int32_t>((size_t) y.store->n);
        y.used_h = halloc<int32_t>((size_t) y.store->n);
        y.copied = event_new();
        y.counted.assign((size_t) y.store->n, 0);
    }
    map(c.rows, (size_t) kCpuRows * n_in_);
    map(c.out, (size_t) kCpuRows * n_in_);
    map(c.flags, 2 * kFlagWords);
    c.door = {c.rows.d, c.out.d, c.flags.d, c.flags.d + kFlagWords, dzero<uint32_t>(1)};
}

/// The cards' links: brought up to speed all at once, then each timed alone
void RamExperts::time_links() {
    std::vector<Side*> used;
    for (Side& c : sides_)
        if (!c.layers.empty()) used.push_back(&c);
    const auto store = [&](const Side& c) -> const ExpertStore& { return *layers_[(size_t) c.layers.front()].store; };
    const auto bytes = [&](const Side& c) {
        const ExpertStore& x = store(c);
        return (size_t) std::min(kHalf, x.n - x.on_card) * x.stride;
    };
    const auto copy = [&](const Side& c) {
        const OnDevice on(c.dev);
        LAMINA_CK(cudaMemcpyAsync(c.half[0], store(c).ram_h, bytes(c), cudaMemcpyHostToDevice, c.copies));
        (void) cudaStreamQuery(c.copies);   // (submitted now)
    };
    const auto copied = [](const Side& c) { LAMINA_CK(cudaStreamSynchronize(c.copies)); };
    double best = std::numeric_limits<double>::max(), stood = best;
    for (auto since = std::chrono::steady_clock::now(); ms_since(since) < kSteadyMs;) {
        const auto t = std::chrono::steady_clock::now();
        for (const Side* c : used) copy(*c);
        for (const Side* c : used) copied(*c);
        best = std::min(best, ms_since(t));   // (the slowest link's: the last to wake)
        if (best > stood * kSteadier) continue;
        stood = best;
        since = std::chrono::steady_clock::now();
    }
    for (Side* c : used) {
        c->link_ms = std::numeric_limits<double>::max();
        for (int r = 0; r < kTimedCopies; ++r) {
            const auto t = std::chrono::steady_clock::now();
            copy(*c);
            copied(*c);
            c->link_ms = std::min(c->link_ms, ms_since(t) / ((double) bytes(*c) / kMiB));
        }
    }
}

void RamExperts::time_cpu() {
    const Layer& y = layers_.front();
    const int cells = y.store->n - y.store->on_card, blobs = std::min(kTimedBlobs, cells);
    std::vector<float> x((size_t) n_in_, 1.f), out((size_t) blobs * C::MAXT * n_in_);
    std::vector<uint8_t> act(C::kNativeActBytes);
    C::native_quant_act(y.fmt, x.data(), act.data());
    const auto best = [&](int nt) {
        double ms = std::numeric_limits<double>::max();
        for (int r = 0, cell = 0; r < kTimedLayers; ++r) {
            std::vector<C::ExpertJobMulti> jobs((size_t) blobs);
            for (int b = 0; b < blobs; ++b, cell = (cell + 1) % cells) {
                C::ExpertJobMulti& j = jobs[(size_t) b];
                j.blob = y.store->ram_h + (size_t) cell * y.store->stride;
                j.nt = nt;
                for (int t = 0; t < nt; ++t) {
                    j.nact[t] = act.data();
                    j.out[t] = out.data() + ((size_t) b * C::MAXT + (size_t) t) * n_in_;
                }
            }
            const auto t = std::chrono::steady_clock::now();
            pool_->run_native(y.fmt, jobs.data(), blobs);
            ms = std::min(ms, ms_since(t));
        }
        return ms / ((double) blobs * (double) y.store->stride / kMiB);
    };
    rate_.one = best(1);
    rate_.most = best(C::MAXT);
}

ChunkRates RamExperts::rates(const Layer& y) const {
    const double mib = (double) y.store->stride / kMiB, link = sides_[(size_t) y.card].link_ms;
    ChunkRates r;
    r.link = link * mib;
    r.row = 2 * link * (double) n_in_ * sizeof(float) / kMiB;   // (there and back)
    r.cpu_one = rate_.one * mib;
    r.cpu_most = rate_.most * mib;
    r.cpu_batch = C::MAXT;
    r.cpu_rows = pool_ ? kCpuRows : 0;
    return r;
}

void RamExperts::start(const RamOptions& o, const std::vector<int>& devs, const std::vector<cudaStream_t>& st, int n_in,
                       int top_k, int window) {
    if (!on()) return;
    n_in_ = n_in;
    top_k_ = top_k;
    moves_ = o.moves;
    may_stream_ = o.stream && devs.size() > 1;
    if (window > K::kDoorRows || window * top_k > K::kDoorEntries) {
        std::fprintf(stderr, "lamina: windows of %d rows are more than the experts in RAM take\n", window);
        throw Fatal{1};
    }
    sides_.resize(devs.size());
    for (size_t l = 0; l < layers_.size(); ++l) sides_[(size_t) layers_[l].card].layers.push_back((int) l);
    for (size_t s = 0; s < sides_.size(); ++s) {
        Side& c = sides_[s];
        c.dev = devs[s];
        if (c.layers.empty()) continue;
        c.st = st[s];
        const OnDevice on(c.dev);
        size_t widest = 0;
        for (const int l : c.layers) widest = std::max(widest, layers_[(size_t) l].store->stride);
        card_memory(c, widest);
    }
    time_links();
    const bool takes = std::all_of(layers_.begin(), layers_.end(), [](const Layer& y) { return y.fmt.bytes > 0; });
    if (takes && o.run != RamRun::Card) {
        pool_ = std::make_unique<C::ExpertPool>(o.workers);
        pin_ = std::make_unique<C::HostPin>(C::CorePlacement(false).host());
        acts_.resize((size_t) kCpuRows * C::kNativeActBytes);
        time_cpu();
        cpu_ = o.run == RamRun::Cpu || std::any_of(layers_.begin(), layers_.end(), [&](const Layer& y) {
                   const ChunkRates r = rates(y);
                   return r.cpu(1) < kCpuBeside * r.link;
               });
    } else if (o.run == RamRun::Cpu)
        std::fprintf(stderr, "lamina: --ram-experts cpu: the CPU has no kernel for these experts' formats, so their "
                             "cards run them\n");
    say();
}

void RamExperts::say() const {
    int least = std::numeric_limits<int>::max(), most = 0;
    double ram = 0;
    std::vector<int64_t> lays;
    for (const Layer& y : layers_) {
        lays.push_back(y.li);
        least = std::min(least, y.store->on_card);
        most = std::max(most, y.store->on_card);
        ram += (double) (y.store->n - y.store->on_card) * (double) y.store->stride;
    }
    const std::string held = least == most ? std::to_string(most) : std::to_string(least) + "-" + std::to_string(most);
    std::fprintf(stderr,
                 "lamina: layers %s keep %s of their %d experts on their cards%s, the others in pinned RAM, %.2f GiB\n",
                 lamina::platform::ranges_text(lays).c_str(), held.c_str(), layers_.front().store->n,
                 moves_ ? ", the text's most used" : "", ram / (double) lamina::kGiB);
    const auto gbs = [](double ms_a_mib) { return kMiB / ms_a_mib / 1e6; };
    std::string links;
    for (const Side& c : sides_) {
        if (c.layers.empty()) continue;
        char text[64];
        std::snprintf(text, sizeof text, "%sGPU %d's link %.1f", links.empty() ? "" : ", ", c.dev, gbs(c.link_ms));
        links += text;
    }
    if (pool_)
        std::fprintf(stderr, "lamina: a window's experts in RAM run on %s: %d CPU threads read %.1f GB/s, %s\n",
                     cpu_ ? "the CPU" : "their cards", pool_->threads(), gbs(rate_.one), links.c_str());
    else std::fprintf(stderr, "lamina: a window's experts in RAM run on their cards: %s GB/s\n", links.c_str());
}

// ------------------------------------------------------------------------------------------------ the door
bool RamExperts::capturing(cudaStream_t st) {
    cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
    LAMINA_CK(cudaStreamIsCapturing(st, &s));
    return s != cudaStreamCaptureStatusNone;
}

void RamExperts::open(Side& c) noexcept {
    if (c.flags.h == nullptr) return;
    *(volatile uint32_t*) (c.flags.h + kFlagWords) = c.number + K::kDoorOpen;
    lamina::platform::device_store_fence();
}

void RamExperts::await_ring(Side& c) {
    const uint32_t* const rung = c.flags.h;
    const uint32_t n = ++c.number;
    const auto in = [&] { return (int32_t) (load(rung) - n) >= 0; };
    (void) cudaStreamQuery(c.st);   // (submitted now, not at the next call into the driver)
    for (unsigned spins = 1; !in(); ++spins) {
        lamina::platform::cpu_relax();
        if (spins % kSpinsAQuery != 0) continue;
        const cudaError_t q = cudaStreamQuery(c.st);   // (a stream that stopped says why: no wait without an end)
        if (q == cudaErrorNotReady) {
            (void) cudaGetLastError();
            continue;
        }
        LAMINA_CK(q);
        if (in()) break;
        std::fprintf(stderr, "lamina: a layer's picks did not reach the host\n");
        throw Fatal{1};
    }
    lamina::platform::device_load_fence();   // (what the card wrote before the ring)
}

void RamExperts::compute(Side& c, Layer& y) {
    pool_->run_native(y.fmt, jobs_.jobs.data(), (int) jobs_.jobs.size());
    lamina::platform::device_store_fence();   // (the outputs before the answer)
    *(volatile uint32_t*) (c.flags.h + kFlagWords) = c.number;
}

// ------------------------------------------------------------------------------------------------ a window
void RamExperts::publish(int li, const int32_t* ids, const float* x, int T) {
    Layer& y = layer(li);
    const Side& c = sides_[(size_t) y.card];
    K::RamDoor door = c.door;
    if (!cpu_) door.rows = nullptr;
    if (!capturing(c.st)) {   // (a prompt's last few rows, its chunks' experts moved)
        landed(y);
        upload(y);
    }
    K::ram_publish(ids, T * top_k_, top_k_, y.table_d, x, n_in_, y.ids.d, door, c.st);
    if (!capturing(c.st)) pending_ = T;
}

void RamExperts::merge(int li, const int32_t* ids, float* parts, int T) {
    Layer& y = layer(li);
    Side& c = sides_[(size_t) y.card];
    if (!capturing(c.st)) answer(y, T, feeding_);
    K::ram_merge(parts, ids, T * top_k_, y.table_d, n_in_, c.door, c.st);
}

const unsigned long long* RamExperts::stage(int li, const unsigned long long* grp_ptr, const int32_t* n_groups) {
    const Layer& y = layer(li);
    const Side& c = sides_[(size_t) y.card];
    K::ram_stage(grp_ptr, n_groups, y.store->stride, c.half[0], (int) (2 * c.half_bytes / y.store->stride), c.staged,
                 c.st);
    return c.staged;
}

void RamExperts::serve(int card, int T) {
    if (!on()) return;
    pending_ = T;
    if (!cpu_) return;
    Side& c = sides_[(size_t) card];
    try {
        for (const int l : c.layers) answer(layers_[(size_t) l], T, false);
    } catch (...) {
        open(c);
        throw;
    }
}

void RamExperts::answer(Layer& y, int T, bool counted) {
    Side& c = sides_[(size_t) y.card];
    await_ring(c);
    jobs_.begin(T, y.store->n, y.fmt, c.rows.h, (size_t) n_in_, acts_.data());
    for (int e = 0; e < T * top_k_; ++e) {
        const int x = y.ids.h[e], cell = y.places.cell(x);
        if (cell >= 0)
            jobs_.add(e / top_k_, x, y.store->ram_h + (size_t) cell * y.store->stride, c.out.h + (size_t) e * n_in_);
    }
    if (!jobs_.jobs.empty()) compute(c, y);   // (none: the card waits for nothing)
    if (counted) count(y, T, 1);
}

// ------------------------------------------------------------------------------------------------ a prompt chunk
const ChunkOrder* RamExperts::plan_chunk(int li, int32_t* ids, int n_ent) {
    Layer& y = layer(li);
    Side& c = sides_[(size_t) y.card];
    const int n = y.store->n;
    if (&y == &layers_.front()) --chunks_;
    if (streams(li)) {
        if (&y == &layers_.front()) passed(n_ent / top_k_, 1, kFeedHalfLife);
        K::ram_count(ids, n_ent, y.used, c.st);
        copy_uses(c, y);
        const std::vector<int32_t> place = y.places.by_cell();
        LAMINA_CK(cudaMemcpyAsync(c.place, place.data(), place.size() * sizeof(int32_t), cudaMemcpyHostToDevice, c.st));
        K::ram_lookup(ids, n_ent, c.place, ids, c.st);
        return nullptr;
    }
    landed(y);
    LAMINA_CK(cudaMemsetAsync(c.cnt, 0, (size_t) n * sizeof(int32_t), c.st));
    K::ram_count(ids, n_ent, c.cnt, c.st);
    LAMINA_CK(cudaMemcpyAsync(c.cnt_h, c.cnt, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, c.st));
    LAMINA_CK(cudaStreamSynchronize(c.st));
    if (&y == &layers_.front()) passed(n_ent / top_k_, 1, kFeedHalfLife);
    for (int x = 0; x < n; ++x) y.places.uses[(size_t) x] += c.cnt_h[x] * clock_.weight();

    ChunkOrder& k = chunk_;
    plan_order(y.places, c.cnt_h, rates(y), k);
    LAMINA_CK(cudaMemcpyAsync(c.place, k.place.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, c.st));
    K::ram_lookup(ids, n_ent, c.place, ids, c.st);
    return &k;
}

/// The feed's uses of layer y so far on their way to the host, the last copy counted; one at a time
void RamExperts::copy_uses(Side& c, Layer& y) {
    count_uses(y);
    if (y.copying) return;
    LAMINA_CK(cudaMemcpyAsync(y.used_h, y.used, (size_t) y.store->n * sizeof(int32_t), cudaMemcpyDeviceToHost, c.st));
    LAMINA_CK(cudaEventRecord(y.copied, c.st));
    y.copying = true;
}

void RamExperts::count_uses(Layer& y) {
    if (!y.copying) return;
    const cudaError_t e = cudaEventQuery(y.copied);
    if (e == cudaErrorNotReady) {
        (void) cudaGetLastError();
        return;
    }
    LAMINA_CK(e);
    y.copying = false;
    for (int x = 0; x < y.store->n; ++x)
        y.places.uses[(size_t) x] += (y.used_h[x] - y.counted[(size_t) x]) * clock_.weight();
    y.counted.assign(y.used_h, y.used_h + y.store->n);
}

void RamExperts::run_streamed(int li, const std::function<void(const uint8_t* rest)>& run) {
    Layer& y = layer(li);
    Side& c = sides_[(size_t) y.card];
    const int h = std::exchange(c.turn, c.turn ^ 1);
    uint8_t* const rest = c.half[h];
    LAMINA_CK(cudaStreamWaitEvent(c.copies, c.free[h], 0));
    if (y.landing) LAMINA_CK(cudaStreamWaitEvent(c.copies, y.landed, 0));
    LAMINA_CK(cudaMemcpyAsync(rest, y.store->ram_h, (size_t) y.places.in_ram() * y.store->stride,
                              cudaMemcpyHostToDevice, c.copies));
    LAMINA_CK(cudaEventRecord(c.ready[h], c.copies));
    (void) cudaStreamQuery(c.copies);   // (submitted now)
    LAMINA_CK(cudaStreamWaitEvent(c.st, c.ready[h], 0));
    run(rest);
    // the experts on the card do nothing for a streamed chunk: they follow the text once, for the answer
    bool evicted = false;
    if (chunks_ == 0) {
        const std::vector<int32_t> x = y.places.in_cells(), held = promotions(y, x);
        evicted = promote(c, y, rest, x.data(), held.data(), (int) x.size());
    }
    LAMINA_CK(cudaEventRecord(c.free[h], evicted ? c.evicts : c.st));
    if (evicted) LAMINA_CK(cudaEventRecord(y.landed, c.evicts));
}

void RamExperts::run_chunk(int li, const float* x, const int32_t* tok, float* parts, const Products& run) {
    Layer& y = layer(li);
    Side& c = sides_[(size_t) y.card];
    const ChunkOrder& k = chunk_;
    const int first = y.store->on_card + k.link, r0 = k.bounds[(size_t) first],
              rows = k.bounds[(size_t) (first + k.cpu)] - r0;
    if (rows > 0) K::ram_publish_rows(x, tok + r0, rows, n_in_, c.door, c.st);
    if (y.store->on_card > 0) run(y.store->card, 0, y.store->on_card);
    link_experts(c, y, run);
    if (rows > 0) cpu_experts(c, y, parts + (size_t) r0 * n_in_);
}

void RamExperts::link_experts(Side& c, Layer& y, const Products& run) {
    const ChunkOrder& k = chunk_;
    const size_t stride = y.store->stride;
    const auto cell = [&](int i) { return y.places.cell(k.order[(size_t) i]); };
    const std::vector<int32_t> links(k.order.begin(), k.order.begin() + k.link), held = promotions(y, links);
    for (int i = 0, h = 0; i < k.link; i += kHalf, h ^= 1) {
        const int n = std::min(kHalf, k.link - i);
        LAMINA_CK(cudaStreamWaitEvent(c.copies, c.free[h], 0));
        for (int a = 0, b = 0; a < n; a = b) {   // a run of neighbouring cells a copy
            for (b = a + 1; b < n && cell(i + b) == cell(i + a) + (b - a);) ++b;
            LAMINA_CK(cudaMemcpyAsync(c.half[h] + (size_t) a * stride, y.store->ram_h + (size_t) cell(i + a) * stride,
                                      (size_t) (b - a) * stride, cudaMemcpyHostToDevice, c.copies));
        }
        LAMINA_CK(cudaEventRecord(c.ready[h], c.copies));
        LAMINA_CK(cudaStreamWaitEvent(c.st, c.ready[h], 0));
        run(c.half[h], y.store->on_card + i, n);
        const bool evicted = promote(c, y, c.half[h], &links[(size_t) i], &held[(size_t) i], n);
        LAMINA_CK(cudaEventRecord(c.free[h], evicted ? c.evicts : c.st));
        (void) cudaStreamQuery(c.copies);   // (submitted now)
    }
    if (y.landing) LAMINA_CK(cudaEventRecord(y.landed, c.evicts));
}

std::vector<int32_t> RamExperts::promotions(const Layer& y, const std::vector<int32_t>& incoming) const {
    return moves_ ? plan_promotions(y.places, incoming, least_gain(y, 1)) : std::vector<int32_t>(incoming.size(), -1);
}

bool RamExperts::promote(Side& c, Layer& y, uint8_t* staged, const int32_t* x, const int32_t* held, int n) {
    if (std::all_of(held, held + n, [](int32_t e) { return e < 0; })) return false;
    const size_t stride = y.store->stride;
    const auto each = [&](auto f) {
        for (int i = 0; i < n; ++i)
            if (held[i] >= 0) f(i, staged + (size_t) i * stride);
    };
    each([&](int i, uint8_t* blob) {
        uint8_t* const slot = y.store->card + (size_t) y.places.slot(held[i]) * stride;
        LAMINA_CK(cudaMemcpyAsync(c.spare, slot, stride, cudaMemcpyDeviceToDevice, c.st));
        LAMINA_CK(cudaMemcpyAsync(slot, blob, stride, cudaMemcpyDeviceToDevice, c.st));
        LAMINA_CK(cudaMemcpyAsync(blob, c.spare, stride, cudaMemcpyDeviceToDevice, c.st));
    });
    // (across the link beside the next copies)
    LAMINA_CK(cudaEventRecord(c.exchanged, c.st));
    LAMINA_CK(cudaStreamWaitEvent(c.evicts, c.exchanged, 0));
    each([&](int i, uint8_t* blob) {
        LAMINA_CK(cudaMemcpyAsync(y.store->ram_h + (size_t) y.places.cell(x[i]) * stride, blob, stride,
                                  cudaMemcpyDeviceToHost, c.evicts));
        trade(y, held[i], x[i]);
    });
    y.landing = true;
    return true;
}

void RamExperts::landed(Layer& y) {
    if (!y.landing) return;
    LAMINA_CK(cudaEventSynchronize(y.landed));
    y.landing = false;
}

void RamExperts::cpu_experts(Side& c, Layer& y, float* parts) {
    const ChunkOrder& k = chunk_;
    const int H = y.store->on_card, first = H + k.link, r0 = k.bounds[(size_t) first],
              rows = k.bounds[(size_t) (first + k.cpu)] - r0;
    await_ring(c);
    jobs_.begin(rows, y.store->n, y.fmt, c.rows.h, (size_t) n_in_, acts_.data());
    for (int p = first; p < first + k.cpu; ++p) {
        const int32_t ex = k.order[(size_t) (p - H)];
        const uint8_t* const blob = y.store->ram_h + (size_t) y.places.cell(ex) * y.store->stride;
        for (int r = k.bounds[(size_t) p] - r0; r < k.bounds[(size_t) p + 1] - r0; ++r)
            jobs_.add(r, ex, blob, c.out.h + (size_t) r * n_in_);
    }
    compute(c, y);
    LAMINA_CK(cudaMemcpyAsync(parts, c.out.h, (size_t) rows * n_in_ * sizeof(float), cudaMemcpyHostToDevice, c.st));
}

// ------------------------------------------------------------------------------------------------ the text
void RamExperts::count(Layer& y, int rows, double weight) {
    for (int e = 0; e < rows * top_k_; ++e) y.places.uses[(size_t) y.ids.h[e]] += weight * clock_.weight();
}

void RamExperts::passed(int64_t tokens, double weight, double half_life) {
    clock_.pass(tokens, weight, half_life);
    if (const double by = clock_.rescale(); by > 0)
        for (Layer& y : layers_)
            for (double& u : y.places.uses) u /= by;
}

void RamExperts::begin_feed(int64_t chunks) {
    feeding_ = true;
    streaming_ = chunks > 1;
    chunks_ = chunks;
    for (Side& c : sides_)   // (the stage's halves are free once the windows before are through)
        if (!c.layers.empty())
            for (const cudaEvent_t e : c.free) LAMINA_CK(cudaEventRecord(e, c.st));
}

void RamExperts::end_feed() {
    feeding_ = false;
    pending_ = 0;
    since_ = 0;
    if (std::exchange(streaming_, false)) last_uses();
    if (!on() || !moves_) return;
    for (Layer& y : layers_) landed(y);
    move(std::numeric_limits<size_t>::max());
}

/// The feed's uses counted to the last (every card's work is done), none left for the next
void RamExperts::last_uses() {
    for (Side& c : sides_) {
        if (!c.streams) continue;
        const OnDevice on(c.dev);
        LAMINA_CK(cudaStreamSynchronize(c.st));
        for (const int l : c.layers) {
            Layer& y = layers_[(size_t) l];
            count_uses(y);
            copy_uses(c, y);
            LAMINA_CK(cudaMemsetAsync(y.used, 0, (size_t) y.store->n * sizeof(int32_t), c.st));
        }
        LAMINA_CK(cudaStreamSynchronize(c.st));
        for (const int l : c.layers) {
            count_uses(layers_[(size_t) l]);
            std::fill(layers_[(size_t) l].counted.begin(), layers_[(size_t) l].counted.end(), 0);
        }
    }
}

void RamExperts::kept(int n) {
    if (!on() || pending_ == 0) return;
    passed(n, kAnswerWeight, kAnswerHalfLife);
    for (Layer& y : layers_) count(y, (int) std::min<int64_t>(n, pending_), kAnswerWeight);
    pending_ = 0;
    if ((since_ += n) < kMoveEvery || !moves_) return;
    since_ = 0;
    move(kAnswerMoves);
}

double RamExperts::least_gain(const Layer& y, int links) const {
    // (what the link's copies cost in picks served from RAM: a blob on the CPU each, or across the link)
    const ChunkRates r = rates(y);
    return clock_.least_gain(links * r.link / (cpu_ ? r.cpu(1) : r.link));
}

void RamExperts::move(size_t most) {
    std::vector<ExpertTrade> trades;
    for (size_t l = 0; l < layers_.size(); ++l)
        add_trades(layers_[l].places, (int) l, least_gain(layers_[l], 2), trades);
    keep_best(trades, most);
    for (const ExpertTrade& t : trades) {
        Layer& y = layers_[(size_t) t.layer];
        swap(sides_[(size_t) y.card], y, t.held, t.other);
    }
    for (Layer& y : layers_) upload(y);
}

/// Expert `held`'s blob and `other`'s change places, on the card's stream
void RamExperts::swap(Side& c, Layer& y, int held, int other) {
    const OnDevice on(c.dev);
    const size_t stride = y.store->stride;
    uint8_t* const slot = y.store->card + (size_t) y.places.slot(held) * stride;
    uint8_t* const cell = y.store->ram_h + (size_t) y.places.cell(other) * stride;
    LAMINA_CK(cudaMemcpyAsync(c.spare, cell, stride, cudaMemcpyHostToDevice, c.st));
    LAMINA_CK(cudaMemcpyAsync(cell, slot, stride, cudaMemcpyDeviceToHost, c.st));
    LAMINA_CK(cudaMemcpyAsync(slot, c.spare, stride, cudaMemcpyDeviceToDevice, c.st));
    trade(y, held, other);
}

void RamExperts::trade(Layer& y, int held, int other) {
    y.places.trade(held, other);
    y.stale = true;
}

void RamExperts::upload(Layer& y) {
    if (!y.stale) return;
    const Side& c = sides_[(size_t) y.card];
    const OnDevice on(c.dev);
    const std::vector<int32_t>& t = y.places.table();
    LAMINA_CK(cudaMemcpyAsync(y.table_d, t.data(), t.size() * sizeof(int32_t), cudaMemcpyHostToDevice, c.st));
    y.stale = false;
}

}   // namespace lamina::core
