// include/lamina/core/expert_split.hpp - a MoE model over several GPUs by its routed experts (--expert-split, beside
// layer_split.hpp's split by layers): the first card runs every layer's dense part and holds the context's cells, every
// card a share of each layer's experts.  Header-only and GPU-free (the engine's plan and lamina check's share it).
#pragma once

#include "lamina/core/layer_split.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace lamina::core {

struct ExpertSplit {
    uint64_t dense = 0, per_cell = 0;   ///< the first card's bytes beside its experts, and a cell of the context
    uint64_t expert = 0;                ///< one expert of every MoE layer: their blobs' bytes
    int n_expert = 1;
    std::vector<uint64_t> room;   ///< each card's past its reserve and, but for the first, its buffers
    std::function<uint64_t(int64_t cells)> buffers;   ///< the first card's at a context

    /// The layer split `b` (its layers' bytes, its cards' rooms) by experts instead, `beside`: a further card's buffers
    static ExpertSplit of(const RamSplit& b, uint64_t beside) {
        ExpertSplit e;
        e.dense = b.last;
        e.per_cell = b.last_cell;
        for (size_t l = 0; l < b.weights.size(); ++l) {
            e.dense += b.weights[l] - b.experts[l];
            e.per_cell += b.per_cell[l];
            e.expert += b.blob(l);
        }
        e.n_expert = (int) b.n_expert;
        e.room = b.room;
        for (size_t s = 1; s < e.room.size(); ++s) e.room[s] -= std::min(e.room[s], beside);
        e.buffers = b.buffers;
        return e;
    }
    /// What the first card holds beside its experts
    uint64_t first(int64_t cells) const { return dense + per_cell * (uint64_t) cells + buffers(cells); }
    /// The longest context the cards hold, in steps of `grain` up to `most`; `grain` where they hold none
    int64_t longest(int64_t grain, int64_t most) const {
        return std::max(grain, most_cells(grain, most, [&](int64_t c) { return !held(c).empty(); }));
    }

    /// The experts of a layer each card holds at `cells`, as even as the rooms allow (the slowest card is waited for);
    /// empty: the cards do not hold them
    std::vector<int> held(int64_t cells) const {
        const uint64_t mine = first(cells);
        if (room.empty() || room[0] < mine || expert == 0) return {};
        std::vector<int> most;
        for (size_t s = 0; s < room.size(); ++s)
            most.push_back((int) std::min<uint64_t>((uint64_t) n_expert, (room[s] - (s == 0 ? mine : 0)) / expert));
        std::vector<size_t> order(room.size());
        std::iota(order.begin(), order.end(), (size_t) 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return most[a] < most[b]; });
        std::vector<int> out(room.size(), 0);
        int left = n_expert;
        for (size_t i = 0; i < order.size(); ++i) {   // (the smallest room first: what it lacks the others take)
            const int cards = (int) (order.size() - i);
            out[order[i]] = std::min(most[order[i]], (left + cards - 1) / cards);
            left -= out[order[i]];
        }
        return left == 0 ? out : std::vector<int>{};
    }
};

/// Why --expert-split 1 does not start over `gpus` GPUs with --layer-split's `counts` given or not; empty: it may
inline std::string expert_split_refused(size_t gpus, bool counts) {
    if (gpus < 2) return "--expert-split 1 takes two GPUs or more";
    return counts ? "--expert-split 1 takes no --layer-split" : "";
}

/// The card of each expert of a layer, the cards' shares (`held`) interleaved
inline std::vector<int32_t> expert_cards(const std::vector<int>& held) {
    const int n = std::accumulate(held.begin(), held.end(), 0);
    std::vector<int32_t> card((size_t) n);
    std::vector<int> due(held.size(), 0);
    for (int32_t& c : card) {
        for (size_t s = 0; s < held.size(); ++s) due[s] += held[s];
        c = (int32_t) (std::max_element(due.begin(), due.end()) - due.begin());
        due[(size_t) c] -= n;
    }
    return card;
}

/// The experts card `s` holds, in the order of their places there
inline std::vector<int32_t> experts_of(const std::vector<int32_t>& cards, int s) {
    std::vector<int32_t> out;
    for (size_t e = 0; e < cards.size(); ++e)
        if (cards[e] == s) out.push_back((int32_t) e);
    return out;
}

/// Each expert's place among card `s`'s, `other` for those it does not hold
inline std::vector<int32_t> expert_places_on(const std::vector<int32_t>& cards, int s, int32_t other) {
    std::vector<int32_t> place(cards.size(), other);
    int32_t n = 0;
    for (size_t e = 0; e < cards.size(); ++e)
        if (cards[e] == s) place[e] = n++;
    return place;
}

}   // namespace lamina::core
