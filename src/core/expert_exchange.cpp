// src/core/expert_exchange.cpp - the expert split's exchange, the host's side (the header)
#include "lamina/core/expert_exchange.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/units.hpp"

#include <cstdio>

namespace lamina::core {
namespace {

namespace K = lamina::kernels;

constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;

template <class T> void map(Mapped<T>& m, size_t n) {
    if (m.alloc(n * sizeof(T), kMapped)) return;
    std::fprintf(stderr, "lamina: %.2f GiB of pinned RAM for the experts' rows was refused\n",
                 (double) (n * sizeof(T)) / (double) lamina::kGiB);
    throw Fatal{1};
}

template <class T> void copy(T* to, const T* from, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    LAMINA_CK(cudaMemcpyAsync(to, from, n * sizeof(T), kind, st));
}

/// `ev` where `st` is now, sent to the card
void mark(cudaEvent_t ev, cudaStream_t st) {
    LAMINA_CK(cudaEventRecord(ev, st));
    (void) cudaStreamQuery(st);
}

}   // namespace

void ExpertExchange::start(const std::vector<int>& devs, const std::vector<cudaStream_t>& st, int n_in, int top_k,
                           int window, int rows) {
    if (devs.size() > (size_t) K::kExchangeCards + 1 || window > K::kExchangeRows ||
        window * top_k > K::kExchangeEntries) {
        std::fprintf(stderr, "lamina: --expert-split takes %d GPUs and windows of %d rows at most\n",
                     K::kExchangeCards + 1, K::kExchangeRows);
        throw Fatal{1};
    }
    n_in_ = n_in;
    top_k_ = top_k;
    map(rows_, (size_t) window * n_in);
    map(ids_, (size_t) window * top_k);
    map(wts_, (size_t) window * top_k);
    map(rung_, 1);
    post_ = {rows_.d, ids_.d, wts_.d, rung_.d};
    cards_.resize(devs.size());
    answers_.n = (int) devs.size() - 1;
    for (size_t s = 0; s < devs.size(); ++s) {
        Card& c = cards_[s];
        c.dev = devs[s];
        c.st = st[s];
        const OnDevice on(c.dev);
        c.count = dzero<uint32_t>(1);
        if (s > 0) {
            map(c.sum, (size_t) window * n_in);
            map(c.done, 1);
            answers_.rows[s - 1] = c.sum.d;
            answers_.done[s - 1] = c.done.d;
        }
        c.out = stream_new();
        c.in = stream_new();
        for (Half& h : c.half) {
            if (s == 0) {
                map(h.x, (size_t) rows * n_in);
                map(h.ids, (size_t) rows * top_k);
                map(h.wts, (size_t) rows * top_k);
            } else map(h.sum, (size_t) rows * n_in);
            h.made = event_new();
            h.moved = event_new();
            h.got = event_new();
        }
    }
}

void ExpertExchange::open() noexcept {
    const auto raise = [](Mapped<uint32_t>& flag) {
        if (flag.h != nullptr) *(volatile uint32_t*) flag.h = *(volatile uint32_t*) flag.h + K::kExchangeOpen;
    };
    raise(rung_);
    for (Card& c : cards_) raise(c.done);
    lamina::platform::device_store_fence();
}

void ExpertExchange::post(const ExpertRows& r, int T) {
    const Card& c = cards_[0];
    K::exchange_post(r.x, r.ids, r.wts, T, top_k_, n_in_, post_, c.count, c.st);
}
void ExpertExchange::take(int s, const ExpertRows& r, int T) {
    const Card& c = cards_[(size_t) s];
    K::exchange_take(post_, T, top_k_, n_in_, r.x, r.ids, r.wts, c.count, c.st);
}
void ExpertExchange::answer(int s, const float* sum, int T) {
    const Card& c = cards_[(size_t) s];
    K::exchange_answer(sum, T, n_in_, c.sum.d, c.done.d, c.count, c.st);
}
void ExpertExchange::add(float* sum, bool own, int T) {
    K::exchange_add(sum, own, T, n_in_, answers_, cards_[0].count, cards_[0].st);
}

void ExpertExchange::send(int h, const ExpertRows& r, int T) {
    Card& c = cards_[0];
    Half& f = c.half[h];
    mark(f.made, c.st);
    LAMINA_CK(cudaStreamWaitEvent(c.out, f.made, 0));
    copy(f.x.h, r.x, (size_t) T * n_in_, cudaMemcpyDeviceToHost, c.out);
    copy(f.ids.h, r.ids, (size_t) T * top_k_, cudaMemcpyDeviceToHost, c.out);
    copy(f.wts.h, r.wts, (size_t) T * top_k_, cudaMemcpyDeviceToHost, c.out);
    mark(f.moved, c.out);
}
void ExpertExchange::receive(int s, int h, const ExpertRows& r, int T) {
    Card& c = cards_[(size_t) s];
    const Half& from = cards_[0].half[h];
    LAMINA_CK(cudaStreamWaitEvent(c.in, from.moved, 0));
    copy(r.x, from.x.h, (size_t) T * n_in_, cudaMemcpyHostToDevice, c.in);
    copy(r.ids, from.ids.h, (size_t) T * top_k_, cudaMemcpyHostToDevice, c.in);
    copy(r.wts, from.wts.h, (size_t) T * top_k_, cudaMemcpyHostToDevice, c.in);
    mark(c.half[h].got, c.in);
    LAMINA_CK(cudaStreamWaitEvent(c.st, c.half[h].got, 0));
}
void ExpertExchange::reply(int s, int h, const float* sum, int T) {
    Card& c = cards_[(size_t) s];
    Half& f = c.half[h];
    mark(f.made, c.st);
    LAMINA_CK(cudaStreamWaitEvent(c.out, f.made, 0));
    copy(f.sum.h, sum, (size_t) T * n_in_, cudaMemcpyDeviceToHost, c.out);
    mark(f.moved, c.out);
}
void ExpertExchange::collect(int h, float* sum, bool own, int T) {
    const Card& c = cards_[0];
    K::ExpertAnswers a;
    a.n = answers_.n;
    for (size_t s = 1; s < cards_.size(); ++s) {
        LAMINA_CK(cudaStreamWaitEvent(c.st, cards_[s].half[h].moved, 0));
        a.rows[s - 1] = cards_[s].half[h].sum.d;
    }
    K::exchange_add(sum, own, T, n_in_, a, nullptr, c.st);
}

}   // namespace lamina::core
