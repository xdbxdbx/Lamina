// src/program/kv_grow.hpp - the elastic K/V of Flash-Next's serve loop (--kv-grow, KvGrow): the K/V takes the main
// GPU's expert-cache slots as the context grows and gives them back to short requests; the same slots give their VRAM
// back while Windows' budget for the engine is short (kv_grow.cpp).
#pragma once

#include "prompt_buffers.hpp"

#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// THE ELASTIC K/V (--kv-grow; vmm.hpp; after Niko1221/Strata 0.1.40, 2fbe321 + 4da8a57).  Allocated for the whole
/// --max-context up front, the K/V takes VRAM the expert cache could hold more experts in (at 200K, int8: 7,222 ->
/// 6,142 slots on a 3090, -14% decode).  Now the K/V pools hold physical memory only for the cells the requests reach.
/// When a request needs more, the slots just below the prompt path's loan give up their experts (the CPU computes those
/// from RAM, like any miss) and their whole chunks are mapped into the K/V; a later short request hands them back and
/// the slots refill with the hottest experts.  Neither side's addresses move, so every captured graph stays
/// valid.  The K/V's precision is unchanged.  With lanes (--batch) each session's pools grow with its own conversation
/// (an owner each, layer.hpp), all of them inside one pool (`bound`).
///
/// WINDOWS' VRAM BUDGET (platform/vram_budget.hpp).  When other programs need the main GPU's VRAM, the same slots give
/// their experts up and their chunks are freed, until the engine is within the budget again; once it has room again
/// for a while, new chunks take them back and they refill with the hottest experts.  Without that the OS moves memory
/// of its own choosing to system RAM, and the windows' kernels slow to the link's speed.
class KvGrow {
public:
    /// What the K/V and the expert cache trade through: the main GPU's cache, its residency table and the table's
    /// device copy, the profile and the adaptive tiers' routing counts (an expert's heat: the counts, then the
    /// profile's rank), the experts in RAM and their layout, the main GPU's adaptive tier, and the quiesce: nothing
    /// running on the device, the adaptive tiers' copies landed (a swap in flight could still be writing a slot given
    /// up here), and no adaptation round in progress
    struct Home {
        lamina::core::ExpertCache* cache = nullptr;
        std::vector<int32_t>* res = nullptr;
        int32_t* d_res = nullptr;
        const std::vector<std::pair<int32_t, int32_t>>* profile = nullptr;
        const std::vector<float>* usage = nullptr;   // (empty: no adaptive tier)
        lamina::core::ExpertSource* src = nullptr;
        const lamina::kernels::cpu::ExpertLayout* lay = nullptr;
        int64_t n_expert = 0;
        lamina::core::AdaptiveTier* tier = nullptr;
        std::function<void()> quiesce;
    };

    /// Outcome of a growth: room made; the pool is too full for it (nothing changed); the driver ran out of VRAM
    /// (another program holds it: chunks mapped for the attempt are released); a CUDA failure left the expert tier
    /// half-changed (the engine stops).
    enum class Grow { Grown, Short, NoVram, Fault };

    bool on = false;
    int64_t top = 0, lo = 0;   // slots [lo, top) hold no expert; their whole chunks may be with the K/V
    int64_t floor = 128;       // the cache keeps at least these slots
    int64_t step = 8192;       // the K/V grows in whole steps of cells
    int64_t cells = 0;         // what session 0's K/V pools hold now (owner -1: every pool without lanes)
    /// THE POOL (--batch's sessions): the chunks every K/V pool holds together at most - session 0's (owner -1) and
    /// each extra lane's (owner k), each up to the context.  By default what they held at the start and the room init
    /// found (one stream at its deepest), so the sessions never take more of the expert cache than one stream would;
    /// --kv-pool-tokens N sizes it for N usable tokens across `n_lanes` active lanes (adding `(n_lanes - 1)` extra
    /// rounding steps and margins).  A growth past `bound` asks `make_room` first.
    int64_t bound = 0;
    /// The pool's give-way (the serve loop's): `need` chunks more from holders other than `owner` and those in
    /// `keep` (bit owner + 1 each), after a quiesce; false, with nothing given: they cannot cover it.
    std::function<bool(int owner, int64_t need, uint64_t keep)> make_room;

    /// The start's sizing, once the prompt path is set up: the slots below `bound_slot` (below every loan the prompt
    /// path can take) may go to the K/V while the cache keeps `pins` slots at least (its experts only in VRAM); the
    /// step and the floor as LAMINA_KV_GROW_STEP and LAMINA_KV_GROW_FLOOR (tests) set them.  The whole context's K/V
    /// (session 0's) must fit, in those slots and the VRAM free past `vram_reserve_mib`, or with `fit_auto` (no
    /// --max-context given) the longest context that does, in whole steps (context()); without a cache that can give
    /// slots up, it is mapped now.  `pool_tokens` > 0 (--kv-pool-tokens): caps the pool using `kv_pool_cap` sized for
    /// `n_lanes` active lanes.  False, said: it cannot be.
    bool init(const Home& home, int64_t bound_slot, int64_t pins, int64_t max_context, int vram_reserve_mib,
              bool fit_auto, int64_t pool_tokens = 0, int n_lanes = 1);
    /// The context the K/V holds: init's, or the longest that fits.
    int64_t context() const { return max_context_; }
    /// Actual VRAM-capped usable pool tokens across active lanes (for `INFO kv_pool_tokens=<usable>`).
    int64_t usable_pool_tokens() const { return usable_pool_tokens_; }
    /// Total chunks currently mapped across every elastic K/V pool.
    int64_t held() const;
    /// Cells `owner`'s elastic pools hold now.
    int64_t cells_of(int owner) const;
    /// Room for `want` cells (rounded up to a step, else exact where the step does not fit the pool) in `owner`'s
    /// pools, within `bound`: where even the exact cells do not fit, holders other than `owner` and `keep`'s (bit
    /// owner + 1 each) give way via `make_room`.
    Grow grow(int owner, int64_t want, uint64_t keep = 0);
    /// Session 0's room for `want` cells (grow(-1, ...)); false: none.
    bool ensure(int64_t want) { return grow(-1, want) == Grow::Grown; }
    /// Unmaps `owner`'s chunks past `want` cells (a page of each array at least) into `spare_`; nothing may be
    /// running on the device.
    void shrink(int owner, int64_t want);
    /// Returns any chunks sitting in `spare_` to the expert cache (when `lo < top`, refilling the hottest experts),
    /// and releases the remainder back to CUDA.  False: a CUDA failure left the tier half-changed.
    bool return_spare();
    /// A request that needs far fewer cells than `owner`'s session holds gives the rest back: the slots refill with
    /// the hottest experts the GPU does not hold (and excess chunks outside `[lo, top)` are released back to CUDA).
    /// False: a CUDA failure left the tier half-changed.
    bool trim(int owner, int64_t want);
    /// Before a request of `n` prompt tokens in `owner`'s session, `live` the cells of its conversation (the prompt
    /// cache may stash all of them next): room for its prompt before the prompt cache restores or the prompt path
    /// writes a cell (the decode grows it further).  A K/V far longer than the request is given back only after two
    /// such requests in a row for that owner (per-owner hysteresis).  Short: the pool cannot back the prompt (the
    /// request is refused, the engine goes on); Fault, its words in `why`: the tier may be half-changed (the engine
    /// stops, as for a CUDA failure).
    Grow fit(int owner, int64_t n, int64_t live, std::string& why, uint64_t keep = 0);
    /// Whether the loan `l` of the main GPU's cache reaches the slots the K/V may take.
    bool reaches(const SlotLoan& l) const { return on && l.cache == home_.cache && l.first >= 0 && l.first < top; }
    /// Windows' budget short: `bytes` of the cache's VRAM freed - the pool's chunks first, then slots given up as for
    /// the K/V, their chunks freed.  `freed` what it freed (0 at the floor, where it quiesces nothing), `slots` the
    /// slots given up, `moved` the hotter experts moved.  False: a CUDA failure left the tier half-changed.
    bool give_vram(uint64_t bytes, uint64_t& freed, int64_t& slots, int64_t& moved);
    /// The budget's room back: new VRAM for up to `bytes` of what give_vram freed; `got` what was mapped, `slots` the
    /// slots refilled.  False: a CUDA failure left the tier half-changed.
    bool take_vram(uint64_t bytes, uint64_t& got, int64_t& slots);
    /// What give_vram freed and take_vram has not taken back.
    uint64_t lent_bytes() const { return (uint64_t) lent_ * lamina::core::vmm_granularity(); }
    /// The quiesce (Home's): nothing on the device, the tiers' moves landed.
    void quiesce() const { home_.quiesce(); }

private:
    /// The mapped chunks wholly inside [lo, top) (a chunk a live slot shares stays), and the unmapped ones from lo's.
    int64_t freeable() const;
    int64_t unmapped() const;
    /// Each expert's heat, by its residency index: the adaptive tiers' routing counts, then the profile's rank.
    std::vector<float> heats() const;
    /// Slots below `lo` given up until the pool and freeable() make `want` chunks, or to the floor: a hotter expert
    /// in one moves to the loan region's coldest one's slot.  Then every whole chunk in [lo, top) is unmapped into
    /// `spare_`.  `gave` the slots given up, `moved` the experts moved; false: a CUDA failure.
    bool give_slots(int64_t want, int64_t& gave, int64_t& moved);
    /// `n` chunks mapped from `lo` up, each `take()`'s or new; the slots now wholly mapped refill with the hottest
    /// experts the GPU does not hold (heats()).  `back` those slots, `mapped` the chunks mapped; false: a CUDA failure.
    bool take_slots(int64_t n, const std::function<lamina::core::VmmChunk()>& take, int64_t& back, int64_t& mapped);

    Home home_;
    int64_t max_context_ = 0;
    int64_t usable_pool_tokens_ = 0;
    int64_t lent_ = 0;   // chunks give_vram freed and take_vram has not taken back
    // out of the cache, not (yet) in the K/V; freed at the engine's end: they belong to no range (the in-process
    // engine starts again in this process)
    lamina::core::VmmPool spare_;
    std::map<int, int> short_;   // per-owner count of consecutive requests far shorter than the owner's K/V
};

}   // namespace lamina::program
