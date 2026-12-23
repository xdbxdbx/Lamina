// tests/core/expert_split_test.cpp - a MoE model over several GPUs by its experts (lamina/core/expert_split.hpp; CPU
// only): each card's share at a context, the longest context, which card holds which expert.
#include "lamina/core/expert_split.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace lamina::core;
using Held = std::vector<int>;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// 100 experts of 10 bytes, a first card of 200 bytes, 1 a cell and 50 of buffers beside its own
ExpertSplit split(std::vector<uint64_t> room) {
    ExpertSplit e;
    e.dense = 200;
    e.per_cell = 1;
    e.expert = 10;
    e.n_expert = 100;
    e.room = std::move(room);
    e.buffers = [](int64_t) { return (uint64_t) 50; };
    return e;
}

void shares() {
    check(split({2000, 2000, 2000}).held(100) == Held{34, 33, 33}, "even where every card has the room");
    check(split({450, 2000, 2000}).held(100) == Held{10, 45, 45},
          "the first card's rest holds 10, the others the rest");
    check(split({450, 2000, 300}).held(100) == Held{10, 60, 30}, "each card up to its room, the widest the rest");
    check(split({350, 500, 500}).held(100) == Held{0, 50, 50}, "none on a first card its layers fill");
    check(split({350, 500, 490}).held(100).empty(), "an expert without a place: none");
    check(split({340, 2000, 2000}).held(100).empty(), "a first card that does not hold its layers: none");
    check(split({}).held(100).empty(), "no card: none");
}

void contexts() {
    const ExpertSplit e = split({1000, 500, 480});   // (the first keeps 2 experts: 730 bytes for its cells)
    check(e.longest(10, 10000) == 730 && !e.held(730).empty() && e.held(740).empty(), "the longest context it holds");
    check(e.longest(10, 400) == 400, "... up to the model's");
    check(split({100, 500, 500}).longest(10, 400) == 10, "a step where none fits");
}

void from_layers() {
    RamSplit b;   // a dense layer, two of 4 experts; a head
    b.weights = {30, 100, 100};
    b.experts = {0, 80, 80};
    b.per_cell = {1, 0, 2};
    b.last = 7;
    b.last_cell = 3;
    b.n_expert = 4;
    b.room = {500, 500, 5};
    b.buffers = [](int64_t cells) { return (uint64_t) cells; };
    const ExpertSplit e = ExpertSplit::of(b, 40);
    check(e.dense == 77 && e.per_cell == 6 && e.expert == 40 && e.n_expert == 4, "a layer split's bytes by part");
    check(e.room == std::vector<uint64_t>{500, 460, 0} && e.first(10) == 147,
          "the further cards' buffers off their room");
}

void places() {
    for (const Held& held : {Held{34, 33, 33}, Held{10, 45, 45}, Held{0, 50, 50}, Held{47, 233, 232}}) {
        const std::vector<int32_t> cards = expert_cards(held);
        bool counts = true, whole = true, spread = true;
        for (int s = 0; s < (int) held.size(); ++s) {
            const std::vector<int32_t> mine = experts_of(cards, s), at = expert_places_on(cards, s, -1);
            counts = counts && (int) mine.size() == held[(size_t) s];
            for (size_t i = 0; i < mine.size(); ++i) whole = whole && at[(size_t) mine[i]] == (int32_t) i;
            whole = whole && std::count(at.begin(), at.end(), -1) == (std::ptrdiff_t) (cards.size() - mine.size());
            // its experts among the first half of them: half of its share
            const auto half = std::count(cards.begin(), cards.begin() + (std::ptrdiff_t) (cards.size() / 2), s);
            spread = spread && std::abs(2 * (int) half - held[(size_t) s]) <= 2;
        }
        const std::string what = std::to_string(held[0]) + " of " + std::to_string(cards.size()) + " on the first card";
        check(counts && whole, what + ": each card its share, each expert its place there");
        check(spread, what + ": the shares interleaved");
    }
}

void refusals() {
    check(!expert_split_refused(1, false).empty() && !expert_split_refused(3, true).empty() &&
              expert_split_refused(2, false).empty(),
          "one GPU or layer counts: refused");
}

}   // namespace

int main() {
    shares();
    contexts();
    from_layers();
    places();
    refusals();
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
