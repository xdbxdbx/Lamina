// include/lamina/core/expert_places.hpp - which of a MoE layer's experts lie on its card and which in pinned RAM, and
// which should change places, by how often the text picks them (core/ram_experts.hpp makes the copies; no GPU here).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::core {

/// A layer's n experts over its card's cells and the RAM's, each in one of them: as loaded the first on_card on the
/// card
class ExpertPlaces {
public:
    ExpertPlaces() = default;
    ExpertPlaces(int n, int on_card);

    int n() const { return n_; }
    int on_card() const { return on_card_; }
    int in_ram() const { return n_ - on_card_; }
    /// Expert x's cell on the card, or in RAM; -1 where it is not there
    int slot(int x) const { return table_[(size_t) x]; }
    int cell(int x) const { return table_[(size_t) (n_ + x)]; }
    /// Every expert's slot, then every expert's cell [2 n]: what the card's kernels look up
    const std::vector<int32_t>& table() const { return table_; }
    /// Each expert's place where the card's cells come first, then the RAM's
    std::vector<int32_t> by_cell() const;
    /// The expert in each cell of the RAM
    std::vector<int32_t> in_cells() const;
    /// `held`, on the card, and `other`, in RAM, change places
    void trade(int held, int other);

    /// The counts of the text's picks, in units of UseClock's weight
    std::vector<double> uses;
    /// The experts on the card, the least used first, or those in RAM, the most used first
    std::vector<int32_t> by_use(bool on_card) const;

private:
    int n_ = 0, on_card_ = 0;
    std::vector<int32_t> table_;
};

/// The text's time, over which the counts of its picks fade: a new pick weighs more, so the old counts stay as they are
class UseClock {
public:
    double weight() const { return weight_; }   ///< a pick's now
    /// The least a blob in RAM must have been picked more than the one whose place it takes, for a move that costs as
    /// much as `cost` picks served from RAM
    double least_gain(double cost) const;
    /// `tokens` of the text, each of the weight `each`, the counts halving every `half_life`
    void pass(int64_t tokens, double each, double half_life);
    /// What every count is divided by for the weight to start again at 1 (0: not yet)
    double rescale();

private:
    double weight_ = 1, seen_ = 0;   // (seen_: the fading count of the tokens)
};

struct ExpertTrade {
    double gain = 0;
    int layer = 0, held = 0, other = 0;   ///< the experts: on the card, in RAM
};
/// The trades in one layer worth at least `least` picks: its most used experts in RAM for its least used on the card
void add_trades(const ExpertPlaces& p, int layer, double least, std::vector<ExpertTrade>& out);
/// ... for `incoming` alone, the experts a prompt chunk brings to the card anyway: for each, the one whose place it
/// takes
/// (-1: none)
std::vector<int32_t> plan_promotions(const ExpertPlaces& p, const std::vector<int32_t>& incoming, double least);
/// The `most` that gain the most, those first
void keep_best(std::vector<ExpertTrade>& trades, size_t most);

/// What a layer's blob takes, in ms: across the link, on the CPU at `rows` rows (ms_cpu; none: no CPU), a row to the
/// CPU and back
struct ChunkRates {
    double link = 0, row = 0;
    double cpu_one = 0, cpu_most = 0;   ///< a blob on the CPU with one row, with cpu_batch rows
    int cpu_batch = 1, cpu_rows = 0;    ///< the rows the CPU multiplies at once; the most it takes (0: no CPU)
    double cpu(int rows) const;
};
/// The order a prompt chunk's experts are multiplied in
struct ChunkOrder {
    int link = 0, cpu = 0;         ///< the places after the card's cells: across the link, then the CPU's
    std::vector<int32_t> place;    ///< by expert [n]: the card's cells, then `order`'s
    std::vector<int32_t> order;    ///< the experts in RAM: the link's by cell, the CPU's, the unused
    std::vector<int32_t> bounds;   ///< by place [n + 1]: the first entry of each
    int max_rows = 0;              ///< the most rows an expert has
};
/// The chunk whose experts have `rows` rows each, the experts in RAM shared so that the link and the CPU end soonest:
/// the CPU takes those with the fewest rows
void plan_order(const ExpertPlaces& p, const int32_t* rows, const ChunkRates& rates, ChunkOrder& out);

}   // namespace lamina::core
