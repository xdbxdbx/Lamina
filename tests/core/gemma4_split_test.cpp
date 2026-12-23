// tests/core/gemma4_split_test.cpp - Gemma 4's layer split over GPUs (lamina/gemma4/split.hpp): the fewest cards that
// hold the layers, each card's bytes in proportion to its room, the drafter's layers on the last card, and on random
// layers and rooms the spread within every card's room on fill_stages' cards; the rings, cells, one-card rule and
// --layer-split counts both plans size it by; the longest context a split holds (lamina/core/layer_split.hpp's
// most_cells, NemoChonk's plan); the MoE layers' experts a plan keeps in RAM (RamSplit, both paths').  CPU only.
#include "lamina/gemma4/split.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using lamina::gemma4::fill_stages;
using lamina::gemma4::split_stages;

namespace {

using Ends = std::vector<int>;
using Bytes = std::vector<uint64_t>;

/// Every card's bytes within its room, at least a layer each, the last from `last_from` at the latest
bool fits(const Ends& ends, const Bytes& cost, const Bytes& room, uint64_t last, int last_from) {
    int lo = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        uint64_t used = i + 1 == ends.size() ? last : 0;
        if (ends[i] <= lo) return false;
        for (int l = lo; l < ends[i]; ++l) used += cost[(size_t) l];
        if (used > room[i]) return false;
        lo = ends[i];
    }
    const int last_start = ends.size() < 2 ? 0 : ends[ends.size() - 2];
    return lo == (int) cost.size() && (ends.size() < 2 || last_start <= last_from);
}

}   // namespace

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += !ok;
    };
    const Bytes ten(10, 1);
    check(split_stages(ten, {12, 12}, 2, 9) == Ends{10}, "one card that holds the model: no split");
    check(fill_stages(ten, {8, 8}, 0, 9) == Ends({8, 10}), "fill_stages: the first card full, the rest on the last");
    check(split_stages(ten, {8, 8}, 0, 9) == Ends({5, 10}), "two cards of the same room: half each");
    check(split_stages(Bytes(12, 1), {11, 6}, 0, 11) == Ends({8, 12}), "each card's share by its room: 11 to 6");
    check(split_stages(ten, {10, 10}, 2, 9) == Ends({6, 10}), "the last card's embedding counted in its share");
    check(split_stages(ten, {8, 4, 8}, 0, 9) == Ends({7, 10}), "the fewest cards: two of three, spread by room");
    check(split_stages(ten, {8, 8}, 0, 3) == Ends({3, 10}), "the drafter's layers from 3 on the last card");
    check(split_stages(ten, {4, 4}, 0, 9).empty() && fill_stages(ten, {4, 4}, 0, 9).empty(),
          "cards that do not hold the layers: none");
    check(split_stages(ten, {0, 12}, 0, 9).empty(), "a first card that holds no layer: none");

    // the facts both plans size a split by: six layers, a full one in three, 2 K/V heads of 256 (full) and 128 wide
    lamina::gemma4::Geometry g;
    g.n_layers = g.n_kv_layers = 6;
    g.swa = {1, 1, 0, 1, 1, 0};
    g.n_head_kv.assign(6, 2);
    g.dim_full = 256;
    g.dim_swa = 128;
    g.n_swa = 512;
    const int64_t ring = 512 + lamina::gemma4::sizes::kMaxT;
    check(lamina::gemma4::ring_cells(g) == ring, "a window layer's ring: its window and a window's rows");
    check(lamina::gemma4::cell_bytes(g, 2, false) == 2 * 2 * 256 * 2 &&
              lamina::gemma4::cell_bytes(g, 0, false) == 2 * 2 * 128 * 2 * ring,
          "a full layer's K and V a cell, a window layer's over its ring");
    lamina::gemma4::Geometry wide = g;
    wide.dim_full = 512;
    check(lamina::gemma4::cell_bytes(wide, 2, true) == 2 * 2 * (512 + 512 / 32 * 2) &&
              lamina::gemma4::cell_bytes(wide, 0, true) == lamina::gemma4::cell_bytes(wide, 0, false),
          "q8_0: a full layer's rows, its values in int8 and a block's FP16 scale; a window layer's ring in FP16");
    check(lamina::gemma4::cell_bytes(g, 2, true) == lamina::gemma4::cell_bytes(g, 2, false),
          "q8_0: a full layer narrower than the q8_0 kernels' 512 dims stays FP16");
    check(lamina::gemma4::last_card_from(g, true) == 4 && lamina::gemma4::last_card_from(g, false) == 5,
          "the last card: from the drafter's layers with one, else the last layer");
    check(!lamina::gemma4::one_card(g), "a model without per-layer inputs or shared cells splits");
    g.n_kv_layers = 4;   // (E2B's and E4B's last layers read others' cells)
    check(lamina::gemma4::one_card(g) && lamina::gemma4::cell_bytes(g, 4, false) == 0,
          "shared cells: one card, no cells of the readers' own");
    std::string err;
    check(lamina::gemma4::counted_stages({2, 4}, 2, 6, 4, err) == Ends({2, 6}) && err.empty(), "--layer-split 2,4");
    check(lamina::gemma4::counted_stages({5, 1}, 2, 6, 4, err).empty() && !err.empty(),
          "--layer-split: the drafter's layers off the last card refused");
    err.clear();
    check(lamina::gemma4::counted_stages({2, 3}, 2, 6, 5, err).empty() && !err.empty(), "--layer-split: 5 of 6 layers");
    err.clear();
    check(lamina::gemma4::counted_stages({6}, 2, 6, 5, err).empty() && !err.empty(), "--layer-split: a count short");

    // random layers and rooms: the spread on fill_stages' cards, within each card's room
    std::mt19937 rng(7);
    int spread = 0, cases = 0;
    bool same_cards = true, within = true;
    for (int k = 0; k < 20000; ++k) {
        const int nl = 2 + (int) (rng() % 40), cards = 1 + (int) (rng() % 4);
        Bytes cost((size_t) nl), room((size_t) cards);
        uint64_t total = 0;
        for (uint64_t& c : cost) total += c = 1 + rng() % 100;
        for (uint64_t& r : room) r = rng() % (2 * total / (uint64_t) cards + 1);
        const uint64_t last = rng() % 50;
        const int last_from = (int) (rng() % (uint64_t) nl);
        const Ends filled = fill_stages(cost, room, last, last_from), ends = split_stages(cost, room, last, last_from);
        if (filled.empty()) {
            same_cards = same_cards && ends.empty();
            continue;
        }
        ++cases;
        spread += ends != filled;
        same_cards = same_cards && ends.size() == filled.size();
        within = within && fits(filled, cost, room, last, last_from) && fits(ends, cost, room, last, last_from);
    }
    std::printf("random: %d splits, %d spread past fill_stages' ends\n", cases, spread);
    check(same_cards, "random: split_stages on fill_stages' cards, none where it finds none");
    check(within, "random: every card within its room, the drafter's layers on the last");
    // the engine's sizing: a prompt chunk's rows doubled while every card holds them, the context in whole chunks
    {
        const auto bytes = [](int t) { return (uint64_t) t * 100; };
        check(lamina::gemma4::grown_rows(1024, 4096, {500000, 900000}, {50000, 100000}, bytes) == 4096, "rows: room");
        check(lamina::gemma4::grown_rows(1024, 4096, {500000, 300000}, {50000, 100000}, bytes) == 1024,
              "rows: a card short of 2,048");
        check(lamina::gemma4::grown_rows(1024, 8192, {500000, 900000}, {50000, 100000}, bytes) == 4096,
              "rows: 8,192 past the first card");
        check(lamina::gemma4::grown_rows(1024, 1024, {1, 1}, {0, 0}, bytes) == 1024, "rows: no doubling asked");
        int short_card = 0;
        check(lamina::gemma4::context_cells(131072, 256, {10000, 20000}, {1000, 2000}, {100, 200}, short_card) ==
                      90 * 256 &&
                  short_card == -1,
              "context: the smaller card's chunks");
        check(lamina::gemma4::context_cells(4096, 256, {10000}, {1000}, {100}, short_card) == 4096 && short_card == -1,
              "context: the trained context");
        check(lamina::gemma4::context_cells(131072, 256, {10000, 2000}, {1000, 2000}, {100, 200}, short_card) == 0 &&
                  short_card == 1,
              "context: a card without room");
    }
    // the longest context a split holds (NemoChonk's plan): ten layers of 10, the fifth's cells 1 byte each, on two
    // cards of 60 - the first holds five layers and 10 cells at most, the second the rest; in whole chunks of 4
    {
        const auto holds = [&](int64_t cells) {
            Bytes cost(10, 10);
            cost[4] += (uint64_t) cells;
            return !split_stages(cost, {60, 60}, 0, 9).empty();
        };
        check(lamina::core::most_cells(4, 1000, holds) == 8, "most cells: the last chunk the split holds");
        check(lamina::core::most_cells(4, 6, holds) == 4, "most cells: up to the trained context's whole chunks");
        check(lamina::core::most_cells(4, 1000, [](int64_t) { return false; }) == 0, "most cells: none held");
        check(lamina::core::most_cells(4, 1000, [](int64_t) { return true; }) == 1000, "most cells: all of them");
    }
    {   // experts in RAM: 6 layers of 1,000,000 bytes and a byte a cell, the MoE layers 1-5's 800,000 bytes of experts
        // among them (80 blobs of 10,000), a card with some in RAM its stage besides; 10 cells
        static constexpr uint64_t kLayer = 1000000, kBlob = 10000, kAll = 6 * kLayer + 60;
        const uint64_t stage = lamina::core::stage_bytes(kBlob);
        const auto streamed = [](int64_t in_ram) { return lamina::core::stage_bytes(kBlob, in_ram); };
        const auto ram_split = [](Bytes room) {
            lamina::core::RamSplit b;
            b.weights = Bytes(6, kLayer);
            b.per_cell = Bytes(6, 1);
            b.experts = Bytes(6, 80 * kBlob);
            b.experts[0] = 0;
            b.room = std::move(room);
            b.n_expert = 80;
            b.last_from = 5;
            b.buffers = [](int64_t) { return (uint64_t) 0; };
            return b;
        };
        using InRam = std::vector<int64_t>;   // (by layer)
        const auto in_ram = [](const lamina::core::RamSplit& b) {
            InRam n;
            for (size_t l = 0; l < b.weights.size(); ++l) n.push_back(b.in_ram(l));
            return n;
        };
        lamina::core::RamSplit b = ram_split({kAll});
        b.fill_ram({}, 10);
        check(b.held.empty() && in_ram(b) == InRam(6, 0) && b.ends_at({}, 10) == Ends{6},
              "ram: a card that holds the layers keeps their experts");
        b = ram_split({kAll - 5 * 30 * kBlob + stage});
        b.fill_ram({}, 10);
        check(in_ram(b) == InRam({0, 30, 30, 30, 30, 30}) && b.ends_at({}, 10) == Ends{6} &&
                  b.ram_bytes(1) == 30 * kBlob,
              "ram: as many experts of every MoE layer");
        b = ram_split({kAll - 5 * 30 * kBlob + stage - 1});
        b.fill_ram({}, 10);
        check(in_ram(b) == InRam({0, 31, 31, 31, 31, 31}), "ram: a byte less, one more each");
        b = ram_split({kAll - 5 * 80 * kBlob + stage - 1});
        b.fill_ram({}, 10);
        check(in_ram(b) == InRam({0, 80, 80, 80, 80, 80}) && b.ends_at({}, 10).empty(),
              "ram: every expert in RAM, the card still short: none");
        b = ram_split({kAll / 2, kAll / 2 - 3 * 20 * kBlob + streamed(20)});   // (--layer-split 3,3)
        b.fill_ram({3, 6}, 10);
        check(in_ram(b) == InRam({0, 0, 0, 20, 20, 20}) && b.ends_at({3, 6}, 10) == Ends({3, 6}),
              "ram: --layer-split, the experts of the card that overflows alone");
        check(b.stage(0, 3) == 0 && b.stage(3, 6) == streamed(20),
              "ram: a stage of its layers' experts there, on that card");
        b.stream = false;
        check(b.stage(3, 6) == stage, "ram: no streaming: the small stage");
        b = ram_split({kAll / 2, kAll / 2 - 3 * 40 * kBlob + stage});
        b.fill_ram({3, 6}, 10);
        check(in_ram(b) == InRam({0, 0, 0, 40, 40, 40}) && b.stage(3, 6) == stage,
              "ram: more than a quarter of a layer's experts: the small stage");
        b = ram_split({kLayer, 9 * kLayer});   // (the first card's layers without their experts: 1,400,030)
        b.fill_ram({3, 6}, 10);
        check(b.ends_at({3, 6}, 10).empty(), "ram: --layer-split, a card short with its experts out");
        b = ram_split({3 * kLayer, 2 * kLayer});   // (no counts: the stages stay where the plan found them)
        b.fill_ram({}, 10);
        const Ends ends = b.ends_at({}, 10);
        check(ends.size() == 2 && ends == b.placed && b.overflow(ends, 10) < 0 && b.ends_at({}, kLayer).empty(),
              "ram: two cards, their stages kept");
    }
    std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
