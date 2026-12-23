// tests/core/expert_places_test.cpp - which experts lie on the card (lamina/core/expert_places.hpp; CPU only): trades,
// the fading counts, the trades and promotions that pay, a prompt chunk's experts between the link and the CPU.
#include "lamina/core/expert_places.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace lamina::core;
using Ids = std::vector<int32_t>;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// Every cell of the card and of the RAM holds one expert, every expert in one cell
bool whole(const ExpertPlaces& p) {
    std::set<int> slots, cells;
    for (int x = 0; x < p.n(); ++x) {
        if ((p.slot(x) >= 0) == (p.cell(x) >= 0)) return false;
        if (p.slot(x) >= 0) slots.insert(p.slot(x));
        else cells.insert(p.cell(x));
    }
    return (int) slots.size() == p.on_card() && (int) cells.size() == p.in_ram() && *slots.rbegin() < p.on_card() &&
           *cells.rbegin() < p.in_ram();
}

void places() {
    ExpertPlaces p(6, 2);
    check(whole(p) && p.slot(1) == 1 && p.cell(2) == 0 && p.cell(5) == 3, "as loaded: the first on the card");
    p.trade(1, 4);
    check(whole(p) && p.slot(4) == 1 && p.cell(1) == 2 && p.slot(1) == -1 && p.cell(4) == -1, "a trade");
    p.uses = {5, 1, 1, 9, 0, 3};
    check(p.by_use(true) == Ids({4, 0}) && p.by_use(false) == Ids({3, 5, 1, 2}), "by use: ties by number");
    check(p.by_cell() == Ids({0, 4, 2, 3, 1, 5}) && p.in_cells() == Ids({2, 3, 1, 5}),
          "by cell: the card's, the RAM's");
}

void use_clock() {
    UseClock c;
    c.pass(100, 1, 100);
    check(c.weight() == 2, "a half-life: a new pick weighs two old ones");
    check(c.least_gain(0) == 4 * 2, "the least gain: four picks of now");
    check(c.least_gain(1e6) > c.least_gain(1e5), "a dear move needs a greater gain");
    check(c.rescale() == 0, "no rescale yet");
    c.pass(100 * 400, 1, 100);   // (2^400 > 1e100)
    const double w = c.weight(), gain = c.least_gain(1e6);
    check(c.rescale() == w && c.weight() == 1 && std::abs(c.least_gain(1e6) * w / gain - 1) < 1e-9,
          "rescaled: the same rule in the new unit");
}

void moves() {
    ExpertPlaces p(6, 2);
    p.uses = {10, 0, 30, 9, 5, 0};
    std::vector<ExpertTrade> t;
    add_trades(p, 7, 4, t);
    check(t.size() == 1 && t[0].layer == 7 && t[0].held == 1 && t[0].other == 2 && t[0].gain == 30,
          "a trade that pays, none for 9 against 10");
    p.uses = {10, 0, 30, 14, 5, 0};
    add_trades(p, 8, 4, t);
    keep_best(t, 2);
    check(t.size() == 2 && t[0].gain == 30 && t[1].gain == 30 && t[0].layer == 7,
          "the best alone, the first of equals");
    check(plan_promotions(p, {5, 3, 2}, 4) == Ids({-1, 0, 1}),
          "promotions: the most used takes the least used's place");
    check(plan_promotions(p, {5, 4}, 6) == Ids({-1, -1}), "promotions: none that does not pay");
    check(plan_promotions(ExpertPlaces(3, 0), {1, 2}, 0) == Ids({-1, -1}), "promotions: no expert on the card");
}

void order() {
    ChunkRates r;
    r.link = 10;
    r.row = 0;
    r.cpu_one = 1;
    r.cpu_most = 4;
    r.cpu_batch = 4;
    check(r.cpu(1) == 1 && r.cpu(4) == 4 && r.cpu(6) == 4 + 2, "the CPU's time: whole batches, then the rest");
    ExpertPlaces p(8, 2);
    p.trade(0, 7);   // (7 on the card in cell 0, 0 in RAM in cell 5)
    const int32_t rows[] = {3, 0, 40, 1, 0, 2, 50, 8};
    ChunkOrder o;
    plan_order(p, rows, r, o);
    check(o.link == 5 && o.cpu == 0, "no CPU: all across the link");
    r.cpu_rows = 1000;
    plan_order(p, rows, r, o);
    // (3: 1 ms, 5: 2, 0: 3 - the link's 2 and 6 take 20 meanwhile; 2's 40 rows would take 40)
    check(o.link == 2 && o.cpu == 3 && o.order == Ids({2, 6, 3, 5, 0, 4}),
          "the fewest rows to the CPU, the link by cell");
    check(o.place == Ids({6, 1, 2, 4, 7, 5, 3, 0}), "the places: the card's cells, then the order");
    check(o.bounds == Ids({0, 8, 8, 48, 98, 99, 101, 104, 104}) && o.max_rows == 50, "the bounds by place");
    r.cpu_rows = 3;
    plan_order(p, rows, r, o);
    check(o.link == 3 && o.cpu == 2, "no more rows than the CPU's memory holds");
}

}   // namespace

int main() {
    places();
    use_clock();
    moves();
    order();
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
