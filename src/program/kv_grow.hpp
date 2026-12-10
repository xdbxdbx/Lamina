// src/program/kv_grow.hpp - the elastic K/V of Flash-Next's serve loop (--kv-grow, KvGrow): the K/V takes the main
// GPU's expert-cache slots as the context grows and gives them back to short requests (kv_grow.cpp).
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
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// THE ELASTIC K/V (--kv-grow; vmm.hpp; after Niko1221/Strata 0.1.40, 2fbe321 + 4da8a57).  Allocated for the whole
/// --max-context up front, the K/V takes VRAM the expert cache could hold more experts in (at 200K, int8: 7,222 ->
/// 6,142 slots on a 3090, -14% decode).  Now the K/V pools hold physical memory only for the cells the requests reach.
/// When a request needs more, the slots just below the prompt path's loan give up their experts (the CPU computes those
/// from RAM, like any miss) and their whole chunks are mapped into the K/V; a later short request hands them back and
/// the slots refill with the profile's hottest experts.  Neither side's addresses move, so every captured graph stays
/// valid.  The K/V's precision is unchanged.  With lanes (--batch) each session's pools grow with its own conversation
/// (an owner each, layer.hpp), all of them inside one pool (`bound`).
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

    /// What a growth came to: the room made; the pool too full for it (or the driver out of VRAM: what was mapped
    /// stays, nothing else changed); a CUDA failure that left the expert tier half-changed (the engine stops)
    enum class Grow { Grown, Short, Fault };

    bool on = false;
    int64_t top = 0, lo = 0;   // slots [lo, top) hold no expert; their whole chunks may be with the K/V
    int64_t floor = 128;       // the cache keeps at least these slots
    int64_t step = 8192;       // the K/V grows in whole steps of cells
    int64_t cells = 0;         // what the engine's session's K/V pools hold now (owner -1: every pool without lanes)
    /// THE POOL (--batch's lanes): the chunks every K/V pool holds together at most - the engine's
    /// session (owner -1, where every request reads its prompt) and each lane's (owner k).  By default what they held
    /// at the start and the room init found (one stream at its deepest), so the lanes never take more of the expert
    /// cache than one stream would; --kv-pool-tokens lowers it.  A growth past it asks `make_room` first.
    int64_t bound = 0;
    /// The pool's give-way (the serve loop's): `need` chunks more from the holders other than `owner`, after a
    /// quiesce; false, with nothing given: they cannot cover it.
    std::function<bool(int owner, int64_t need)> make_room;

    /// The start's sizing, once the prompt path is set up: the slots below `bound_slot` (below every loan the prompt
    /// path can take) may go to the K/V while the cache keeps `pins` slots at least (its experts only in VRAM); the
    /// step and the floor as LAMINA_KV_GROW_STEP and LAMINA_KV_GROW_FLOOR (tests) set them.  The whole context's K/V
    /// (the engine's session's) must fit, in those slots and the VRAM free past `vram_reserve_mib`, or with
    /// `fit_auto` (no --max-context given) the longest context that does, in whole steps (context()); without a cache
    /// that can give slots up, it is mapped now.  `pool_tokens` > 0 (--kv-pool-tokens): the pool's bound at one
    /// session's chunks for that many cells beside the other holders' least, at least one whole context.  False,
    /// said: it cannot be.
    bool init(const Home& home, int64_t bound_slot, int64_t pins, int64_t max_context, int vram_reserve_mib,
              bool fit_auto, int64_t pool_tokens = 0);
    /// The context the K/V holds: init's, or the longest that fits
    int64_t context() const { return max_context_; }
    /// The chunks every K/V pool holds now
    int64_t held() const;
    /// The cells `owner`'s pools hold now
    int64_t cells_of(int owner) const;
    /// Room for `cells` cells (rounded up to a step, else exactly where the step does not fit) in `owner`'s pools,
    /// within the pool's bound: with `give_way`, holders give way first (make_room) where it is full.
    Grow grow(int owner, int64_t cells, bool give_way = true);
    /// The engine's session's room for `want` cells (grow(-1, ...)); false: none
    bool ensure(int64_t want) { return grow(-1, want) == Grow::Grown; }
    /// `owner`'s chunks past `cells` cells (a page of each array at least) back to the pool; nothing may be running
    /// on the device
    void shrink(int owner, int64_t cells);
    /// Each pair of states trades its chunks, nothing copied (qsa_kv_elastic_swap); nothing may be running on the
    /// device.  false: they could not (said by the caller)
    bool swap(const std::vector<std::pair<const lamina::core::QsaState*, const lamina::core::QsaState*>>& pairs);
    /// A request that needs far fewer cells than the engine's session holds gives the rest back: the slots refill
    /// with the profile's hottest experts the GPU does not hold.  False: a CUDA failure left the tier half-changed.
    bool trim(int64_t cells);
    /// Before a request of `n` prompt tokens, `live` the cells of the live sequence (the prompt cache may stash all of
    /// them next): room for its prompt in the engine's session before the prompt cache restores or the prompt path
    /// writes a cell (the decode grows it further).  A K/V far longer than the request is given back only after two
    /// such requests in a row: an agent's short side requests (a title, a summary) between the turns of a long
    /// conversation would otherwise shrink it and grow it again every turn.  Short: the pool cannot back the prompt
    /// (the request is refused, the engine goes on); Fault, its words in `why`: the tier may be half-changed (the
    /// engine stops, as for a CUDA failure).
    Grow fit(int64_t n, int64_t live, std::string& why);
    /// Whether the loan `l` of the main GPU's cache reaches the slots the K/V may take.
    bool reaches(const SlotLoan& l) const { return on && l.cache == home_.cache && l.first >= 0 && l.first < top; }
    /// The quiesce (Home's): nothing on the device, the tiers' moves landed
    void quiesce() const { home_.quiesce(); }

private:
    Home home_;
    int64_t max_context_ = 0;
    // out of the cache, not (yet) in the K/V; freed at the engine's end: they belong to no range (the in-process
    // engine starts again in this process)
    lamina::core::VmmPool spare_;
    int short_ = 0;   // requests in a row far shorter than the K/V holds (trim after two)
};

}   // namespace lamina::program
