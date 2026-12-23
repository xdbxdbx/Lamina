// include/lamina/core/expert_exchange.hpp - how the first card of an expert split (core/expert_split.hpp) has the
// others compute their share of a layer's experts: its picks, their weights and the rows they read go out through
// pinned memory, each card's weighted sum of the experts it holds comes back.  A window's exchange runs inside the
// cards' graphs, launched together, behind flags the kernels wait on; a prompt chunk's by copies behind events, two
// halves of it (kHalves) under way at once.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/expert_exchange.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace lamina::core {

/// The entries of T rows a card computes: the picks [T][top_k], their weights, the rows [T][n_in]
struct ExpertRows {
    int32_t* ids = nullptr;
    float* wts = nullptr;
    float* x = nullptr;
};

class ExpertExchange {
public:
    static constexpr int kHalves = 2;
    ExpertExchange() = default;
    ~ExpertExchange() { open(); }
    ExpertExchange(const ExpertExchange&) = delete;
    ExpertExchange& operator=(const ExpertExchange&) = delete;

    /// The cards `devs` and the streams they compute on, the layers' first; windows of up to `window` rows, halves of
    /// up to `rows`.  The current device stays.
    void start(const std::vector<int>& devs, const std::vector<cudaStream_t>& st, int n_in, int top_k, int window,
               int rows);
    bool on() const { return !cards_.empty(); }
    /// No card waits for another any more (a run that ends in the middle of a window)
    void open() noexcept;

    // ---- a layer of a window of T rows, captured into every card's graph in the layers' order (the kernels wait for
    // each other: launched eagerly, one could hold up the load of a kernel it waits for)
    void post(const ExpertRows& r, int T);
    void take(int s, const ExpertRows& r, int T);
    void answer(int s, const float* sum, int T);
    void add(float* sum, bool own, int T);

    // ---- a layer of half h of a prompt chunk, or of any rows run eagerly: `r` and the sums stay as they are until the
    // first card's collect
    void send(int h, const ExpertRows& r, int T);
    void receive(int s, int h, const ExpertRows& r, int T);
    void reply(int s, int h, const float* sum, int T);
    void collect(int h, float* sum, bool own, int T);

private:
    /// A half's rows and sums in pinned memory
    struct Half {
        Mapped<float> x, wts, sum;
        Mapped<int32_t> ids;
        cudaEvent_t made = nullptr, moved = nullptr;   // on the card's stream, across its link: rows out, sums back
        cudaEvent_t got = nullptr;                     // (another card's) the rows are there
    };
    struct Card {
        int dev = 0;
        cudaStream_t st = nullptr, out = nullptr, in = nullptr;   // its work, its copies to RAM and from it
        Half half[kHalves];
        uint32_t* count = nullptr;   // the last layer of a window it has seen (its memory)
        Mapped<float> sum;           // a window's sums
        Mapped<uint32_t> done;
    };
    std::vector<Card> cards_;
    Mapped<float> rows_, wts_;   // a window's
    Mapped<int32_t> ids_;
    Mapped<uint32_t> rung_;
    kernels::ExpertPost post_;
    kernels::ExpertAnswers answers_;
    int n_in_ = 0, top_k_ = 0;
};

}   // namespace lamina::core
