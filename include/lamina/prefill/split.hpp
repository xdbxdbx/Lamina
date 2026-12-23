// include/lamina/prefill/split.hpp - the batched prompt path in stages on two or three GPUs (--prompt-split).
//
// One GPU alone runs a 16K-token chunk's layer about as fast as the main GPU does with the second GPU computing the
// experts its cache lacks: the RTX 5070 Ti here runs the dense prompt steps 1.4x as fast as the RTX 3090 (its MMQ
// 1.18-1.48x, its FP32 and L2 more) and streams the experts it lacks over its x16 link.  So the layers of a chunk are
// shared out in order, and each GPU runs its own of one chunk while the one before it runs the next chunk's:
//
//   main GPU:     chunk c, layers [0, at)  (the experts it lacks on the second GPU, ExpertRunner remote)
//   later stages: chunk c - 1, c - 2, ..., each its layers (a Prefill of its own on its GPU: its tier's experts, the
//                 rest on another GPU's runner or streamed over its own link); the last one then the draft layer's
//                 K/V over the chunk's cells
//
// A chunk's residual after a stage's last layer crosses to the next stage's GPU once (FP32) a sub-chunk at a time:
// through a pinned buffer, or where the two GPUs have peer access (core::PeerLinks) copied by the next stage from the
// stage's own rows, which the stage's next chunk then waits for before it writes them.  Each later stage runs on a
// thread of its own, on its own stream, below a remote runner's priority, its GPU queue kept short where its GPU also
// runs another stage's share (Prefill::set_pacing: two sections under WDDM, where work queued behind a long queue
// waits for all of it, eight elsewhere); it works on copies in its GPU's lent cache slots: the dense weights of its
// layers, and the session state of its layers - the K/V cells and the indexer of its QSA layers and its GDN states -
// the DFlash2 drafter's rows of its layers, and, the last stage, the draft layer's cells of one chunk.  The weights and
// the state at the prompt's start come from the main GPU's (through a staging buffer, while the first chunk runs
// there); each chunk's new cells and drafter rows go back after it, the GDN states and the indexers' tails at `finish`,
// which the prompt's end waits for. A prompt-cache checkpoint after a chunk is saved by every stage into one buffer,
// each its layers.  Copies on a later stage's GPU go out once they can run, never behind a wait: a GPU's one copy
// engine would hold every later copy behind it, another stage's too.
#pragma once

#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lamina::prefill {

class PromptSplit {
public:
    PromptSplit();
    ~PromptSplit();
    PromptSplit(const PromptSplit&) = delete;
    PromptSplit& operator=(const PromptSplit&) = delete;

    /// A stage after the main GPU's: the layers from `first` (past the PLE block's: ple_layer + 1 .. n_layers - 1) to
    /// the next stage's first, the last stage's to the model's end, on `device` with its cache `cache` and residency
    /// `res` (n_layers x n_expert).  `offload`: a runner on another GPU for the experts its cache lacks (initialized by
    /// the caller with `device` as its caller's, bound before each prompt), or null: they stream to it over its own
    /// link (ExpertRunner::set_incremental), and its
    /// GPU's queue is kept short (it runs other stages' shares).
    struct Stage {
        int64_t first = 0;
        int device = -1;
        const core::ExpertCache* cache = nullptr;
        const int32_t* res = nullptr;
        ExpertRunner* offload = nullptr;
        TransferPolicy transfer;
    };
    /// A stage's memory for a prompt: lent slots of its GPU's cache.
    struct Region {
        void* base = nullptr;
        uint64_t bytes = 0;
    };

    /// Why `init` refuses `stages` for a model of geometry `g` ("": it takes them): one or two, in the layers' order,
    /// each starting past the PLE block's layer (the main GPU's prompt path runs the block; a later stage's session
    /// has no PLE state) and before the model's last.
    static std::string stages_problem(const std::vector<Stage>& stages, const core::ModelGeometry& g);
    /// Once, with the main GPU current: `first` is the main GPU's prompt path (its session `ss`, weights `wt`), which
    /// runs the layers before the first of `stages` (one or two, in the layers' order); they stream what they stream
    /// from `src`.  `mtp`: the draft layer, whose prompt K/V the last stage computes (or null).
    bool init(Prefill& first, const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::MtpDrafter* mtp, const std::vector<Stage>& stages, int main_device, core::ExpertSource* src,
              int64_t max_chunk, std::string& err);
    /// The stages after the main GPU's, and each one's first layer and GPU.
    int stages() const;
    int64_t at(int stage = 0) const;
    int device(int stage) const;
    /// Prefill::set_order for the later stages' copies ahead.
    void set_order(const std::vector<int32_t>& order);

    /// A stage's device bytes for a prompt in chunks of `chunk` tokens that ends at cell `cells`.
    uint64_t bytes_for(int stage, int64_t chunk, int64_t cells) const;
    /// Before a prompt [pos0, cells) whose chunks hold up to `chunk` tokens: each stage's buffers and copies in its
    /// region (`regions[stage]`, of bytes_for), the weights copied in, the session state of its layers at pos0
    /// copied from the main GPU's (on its thread, while the first chunk runs there); `first` then runs the layers
    /// before the first stage's and hands each chunk on.  `checkpoints`: the prompt cache may checkpoint at the end of
    /// a run() call (`ran` says when it has decided).
    /// `at`: the session the prompt is read in, as `first.run` reads it (its draft layer one whenever init's was); the
    /// stages rotate by their GPUs' own tables, which hold the prompt's positions.
    bool begin(const std::vector<Region>& regions, int64_t chunk, int64_t pos0, int64_t cells, bool checkpoints,
               const Prefill::Session& at, std::string& err);
    /// Before the first stage's run() with marks (Prefill::set_marks): the same positions and buffers.  Each stage
    /// saves its layers' state at one as it passes it: a mark inside its chunk as its prompt path's, one at its
    /// chunk's end after that chunk.  false: a stage's GPU has no VRAM for them (Prefill::reserve_marks): none taken.
    bool set_marks(std::vector<std::pair<int64_t, void*>> marks);
    /// The prompt cache's checkpoint at `pos` (core::PromptCache::split_save): each stage saves its layers' state
    /// into `host` once its chunk ending at `pos` is done (a mark's: the stages have it already).
    void checkpoint(int64_t pos, void* host);
    /// After `first.run(...)` returned with its last chunk ending at `pos` and the prompt cache has checkpointed there
    /// or not: the stages may go on past that chunk.
    void ran(int64_t pos);
    /// After the prompt's last run(): waits for the stages, then the state of their layers goes back to the main
    /// GPU's session and their routing counts into `first`'s; `first` runs every layer again.
    bool finish(std::string& err);

    /// The last stage's progress through its chunk [pos0, pos0 + T): the share of the chunk's layer-tokens it has
    /// queued (Prefill::on_progress), called on its thread; the prompt's part ends with that stage's last chunk.
    std::function<void(int64_t pos0, int64_t T, double done)> on_progress;

    /// A stage's prompt path (its stats, the --prefill-profile sections of its layers).
    const PrefillStats& stats(int stage = 0) const;
    void set_profile(bool on);
    double ms_first_waited = 0;   ///< host time the first stage waited to hand a chunk on
    double ms_finish = 0;         ///< host time `finish` waited for the stages and the state's copies
    double ms_copy_in = 0;        ///< the prefix state's copies to the stages' GPUs (their threads)
    uint64_t weight_bytes = 0;    ///< the dense weights the stages copy in at each `begin`

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}   // namespace lamina::prefill
