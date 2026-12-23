// include/lamina/kernels/expert_exchange.hpp - what the cards of an expert split (core/expert_exchange.hpp) pass each
// other through pinned memory: inside their running graphs a layer's picks, weights and rows out and the other cards'
// sums back, each behind a flag; a prompt chunk's sums as they lie there.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

/// The most cards beside the layers' own, and rows (tokens) and entries (rows x picks) of a window
inline constexpr int kExchangeCards = 7, kExchangeRows = 16, kExchangeEntries = 256;
/// Past every number a flag takes: a card let go of
inline constexpr uint32_t kExchangeOpen = 1u << 30;

/// A window's rows (mapped memory).  Each layer posted takes the next number, which every card counts for itself in its
/// memory (`count` below); a flag shows the last number whose data is in, and is never lowered.
struct ExpertPost {
    float* rows = nullptr;   ///< [T][n_in]
    int32_t* ids = nullptr;
    float* wts = nullptr;
    uint32_t* rung = nullptr;
};
/// The other cards' sums [T][n_in] and flags
struct ExpertAnswers {
    float* rows[kExchangeCards] = {};
    uint32_t* done[kExchangeCards] = {};
    int n = 0;
};

/// The layers' card: T rows' picks, weights (top_k a row) and values (n_in floats, a multiple of 4), then the flag
void exchange_post(const float* x, const int32_t* ids, const float* wts, int T, int top_k, int n_in,
                   const ExpertPost& post, uint32_t* count, void* stream);
/// Another card: the next layer's, once posted
void exchange_take(const ExpertPost& post, int T, int top_k, int n_in, float* x, int32_t* ids, float* wts,
                   uint32_t* count, void* stream);
/// ... its sum of them back, then its flag
void exchange_answer(const float* sum, int T, int n_in, float* rows, uint32_t* done, const uint32_t* count,
                     void* stream);
/// The layers' card: sum = (its own `sum` where `own`) + every other card's in turn, once each answered (`count` null:
/// they have, a prompt chunk's)
void exchange_add(float* sum, bool own, int T, int n_in, const ExpertAnswers& answers, const uint32_t* count,
                  void* stream);

}   // namespace lamina::kernels
