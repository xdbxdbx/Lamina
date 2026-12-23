// src/core/expert_places.cpp - a MoE layer's experts between its card and RAM (the header)
#include "lamina/core/expert_places.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace lamina::core {
namespace {

constexpr double kPayTokens = 4000;   // a move has paid for itself within so many tokens, the text's picks staying ...
constexpr double kLeastGain = 4;      // ... and is not made for fewer picks more than its pair has
constexpr double kRescale = 1e100;    // (far from a double's end)

}   // namespace

ExpertPlaces::ExpertPlaces(int n, int on_card)
    : uses((size_t) n, 0.0), n_(n), on_card_(on_card), table_((size_t) 2 * n, -1) {
    for (int x = 0; x < n; ++x) table_[(size_t) (x < on_card ? x : n + x)] = x < on_card ? x : x - on_card;
}

std::vector<int32_t> ExpertPlaces::by_cell() const {
    std::vector<int32_t> place((size_t) n_);
    for (int x = 0; x < n_; ++x) place[(size_t) x] = slot(x) >= 0 ? slot(x) : on_card_ + cell(x);
    return place;
}

std::vector<int32_t> ExpertPlaces::in_cells() const {
    std::vector<int32_t> at((size_t) in_ram());
    for (int x = 0; x < n_; ++x)
        if (cell(x) >= 0) at[(size_t) cell(x)] = x;
    return at;
}

void ExpertPlaces::trade(int held, int other) {
    int32_t &slot = table_[(size_t) held], &cell = table_[(size_t) (n_ + other)];
    table_[(size_t) other] = slot;
    table_[(size_t) (n_ + held)] = cell;
    slot = cell = -1;
}

std::vector<int32_t> ExpertPlaces::by_use(bool on_card) const {
    std::vector<int32_t> v;
    for (int x = 0; x < n_; ++x)
        if ((slot(x) >= 0) == on_card) v.push_back(x);
    std::stable_sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
        const double ua = uses[(size_t) a], ub = uses[(size_t) b];
        return on_card ? ua < ub : ua > ub;
    });
    return v;
}

double UseClock::least_gain(double cost) const { return std::max(kLeastGain * weight_, seen_ * cost / kPayTokens); }

void UseClock::pass(int64_t tokens, double each, double half_life) {
    weight_ *= std::exp2((double) tokens / half_life);
    seen_ += (double) tokens * each * weight_;
}

double UseClock::rescale() {
    if (weight_ < kRescale) return 0;
    const double by = weight_;
    seen_ /= by;
    weight_ = 1;
    return by;
}

void add_trades(const ExpertPlaces& p, int layer, double least, std::vector<ExpertTrade>& out) {
    const std::vector<int32_t> held = p.by_use(true), other = p.by_use(false);
    for (size_t i = 0; i < std::min(held.size(), other.size()); ++i) {
        const double gain = p.uses[(size_t) other[i]] - p.uses[(size_t) held[i]];
        if (gain < least) return;
        out.push_back({gain, layer, held[i], other[i]});
    }
}

std::vector<int32_t> plan_promotions(const ExpertPlaces& p, const std::vector<int32_t>& incoming, double least) {
    std::vector<int32_t> out(incoming.size(), -1), at(incoming.size());
    const auto uses = [&](int32_t x) { return p.uses[(size_t) x]; };
    std::iota(at.begin(), at.end(), 0);
    std::stable_sort(at.begin(), at.end(),
                     [&](int32_t a, int32_t b) { return uses(incoming[(size_t) a]) > uses(incoming[(size_t) b]); });
    const std::vector<int32_t> held = p.by_use(true);
    for (size_t i = 0; i < std::min(at.size(), held.size()); ++i) {
        if (uses(incoming[(size_t) at[i]]) - uses(held[i]) < least) break;
        out[(size_t) at[i]] = held[i];
    }
    return out;
}

void keep_best(std::vector<ExpertTrade>& trades, size_t most) {
    std::stable_sort(trades.begin(), trades.end(),
                     [](const ExpertTrade& a, const ExpertTrade& b) { return a.gain > b.gain; });
    if (trades.size() > most) trades.resize(most);
}

double ChunkRates::cpu(int rows) const {
    const int full = rows / cpu_batch, rest = rows % cpu_batch;
    const double last = rest == 0 ? 0 : cpu_one + (cpu_most - cpu_one) * (rest - 1) / std::max(1, cpu_batch - 1);
    return full * cpu_most + last;
}

void plan_order(const ExpertPlaces& p, const int32_t* rows, const ChunkRates& rates, ChunkOrder& out) {
    std::vector<int32_t> used, unused;
    for (int x = 0; x < p.n(); ++x)
        if (p.slot(x) < 0) (rows[x] > 0 ? used : unused).push_back(x);
    std::stable_sort(used.begin(), used.end(), [&](int32_t a, int32_t b) { return rows[a] < rows[b]; });
    size_t cpu = 0;
    double busy = 0;
    for (int taken = 0; cpu < used.size(); ++cpu) {
        const int r = rows[used[cpu]];
        busy += rates.cpu(r) + r * rates.row;
        if ((taken += r) > rates.cpu_rows || busy >= rates.link * (double) (used.size() - cpu)) break;
    }
    // (the link's in the order of their cells: neighbours cross it in one copy)
    const auto links = used.begin() + (std::ptrdiff_t) cpu;
    std::sort(links, used.end(), [&](int32_t a, int32_t b) { return p.cell(a) < p.cell(b); });
    out.link = (int) (used.size() - cpu);
    out.cpu = (int) cpu;
    out.order.assign(links, used.end());
    out.order.insert(out.order.end(), used.begin(), links);
    out.order.insert(out.order.end(), unused.begin(), unused.end());

    out.place.resize((size_t) p.n());
    for (int x = 0; x < p.n(); ++x)
        if (const int s = p.slot(x); s >= 0) out.place[(size_t) x] = s;
    for (size_t i = 0; i < out.order.size(); ++i) out.place[(size_t) out.order[i]] = p.on_card() + (int32_t) i;
    out.bounds.assign((size_t) p.n() + 1, 0);
    for (int x = 0; x < p.n(); ++x) out.bounds[(size_t) out.place[(size_t) x] + 1] = rows[x];
    out.max_rows = *std::max_element(out.bounds.begin(), out.bounds.end());
    std::partial_sum(out.bounds.begin(), out.bounds.end(), out.bounds.begin());
}

}   // namespace lamina::core
