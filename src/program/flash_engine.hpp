// src/program/flash_engine.hpp - Qwen3.8-Flash-Next's engine as its start leaves it: the objects the start makes, in
// the order it makes them (and gives them back in reverse), and the start itself as ordered phases.  The serve loop
// (serve_loop.hpp) and the generate mode (generate_mode.hpp) run on its members.
#pragma once

#include "device_owners.hpp"
#include "drive.hpp"
#include "flash_options.hpp"
#include "prompt_path.hpp"

#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/dflash.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/core/pack_image.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/split_head.hpp"
#include "lamina/core/tier_gpu.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/prefill/prefill.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace lamina::program {

/// The engine's start: start() runs the phases in order, each returning 0 or the run's exit code (its words said);
/// the members are what the phases make, each declared where the start makes it.
class FlashEngine {
public:
    explicit FlashEngine(const Options& opts) : o(opts), rv(opts) {}
    FlashEngine(const FlashEngine&) = delete;
    FlashEngine& operator=(const FlashEngine&) = delete;
    int start();
    using Clock = std::chrono::steady_clock;

    /// The threads making the tier GPUs' contexts beside the loads: joined before their first use, and at every return
    struct JoinOnExit {
        std::vector<std::thread> t;
        void join() {
            for (std::thread& th : t)
                if (th.joinable()) th.join();
        }
        ~JoinOnExit() { join(); }
    };
    struct SessionFree {   // what session_init takes outside sbuf, after everything below that uses it
        explicit SessionFree(lamina::core::SessionState& state) : s(state) {}
        SessionFree(const SessionFree&) = delete;   // (a copy's end would free the session it still names)
        SessionFree& operator=(const SessionFree&) = delete;
        ~SessionFree() { lamina::core::session_free(s); }
        lamina::core::SessionState& s;
    };
    /// --dump-routing's file, closed at every return (lamina's process starts the engine again after an unload)
    struct FileClose {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    /// A cache's profile fill at the start (queue_fill): its copies from the arena on a stream of its GPU
    struct Fill {
        int device = -1;
        lamina::core::ExpertCache* cache = nullptr;
        lamina::core::Stream stream;
        lamina::core::ExpertCache::SlotFill first, last;   // read back once landed
        uint64_t bytes = 0;
        std::string who;   // its GPU, for the log
    };
    /// The fills in flight: landed once every GPU's is queued (land_fills), else waited for at the engine's end, before
    /// the caches they fill and the arena they read go
    struct Fills {
        std::vector<Fill> v;
        Clock::time_point t0{};   // the first one queued
        Fills() = default;
        Fills(const Fills&) = delete;
        Fills& operator=(const Fills&) = delete;
        ~Fills() { wait(); }
        void wait() {
            for (Fill& f : v) {
                const lamina::core::OnDevice on(f.device);
                (void) cudaStreamSynchronize(f.stream);
            }
        }
    };
    /// A GPU tier: its cache, its residency and its adaptive tier
    struct TierSlot {
        lamina::core::TierGpu gpu;
        std::vector<int32_t> res;   // its residency (n_layers x n_expert, slot or kNotResident)
        lamina::core::AdaptiveTier adapt;
        /// A fresh slot for the next GPU: the adaptive tier made again before the cache it points to
        void reset() {
            std::destroy_at(&adapt);
            std::construct_at(&adapt);
            res.clear();
            std::destroy_at(&gpu);
            std::construct_at(&gpu);
        }
    };

    const Options& o;   // as the command line gave them
    Resolved rv;        // what the start decides of them
    int q5k_mins{};
    std::vector<lamina::core::GpuInfo> gpus{};
    bool tier_auto{};
    uint64_t first_tier_pins{};
    std::vector<std::string> tier_unusable;
    JoinOnExit second_ctx;
    std::vector<std::string> native_shards;   // the --native model's GGUF shards
    std::string err;
    lamina::core::PackImage pack_image;
    lamina::kernels::cpu::ExpertLayout xlay;   // the experts' layout (the pack's): the arena, the tiers, the windows
                                               // and the prompts take it
    lamina::core::NativeEmbed native_embed;
    lamina::core::DeviceBuffer arena;
    lamina::core::WeightTable wt;
    lamina::core::NativeDense native_dense;
    lamina::core::HcQ8 hc_q8;
    lamina::core::ControlVector cvec;
    MropeTables mrope;
    std::vector<int32_t> mrope_host;
    lamina::core::ModelGeometry g;                         // the model file's (read_model)
    int64_t trained_ctx = lamina::core::kTrainedContext;   // its context_length: RoPE scaling's original context
    bool kv_elastic = false;   // (the main GPU's expert cache in a VMM range then: its open, below)
    lamina::core::DeviceBuffer sbuf;
    std::optional<ElasticKvPools> kv_pools;   // the session's and the drafter's
    lamina::core::SessionState ss;
    std::optional<SessionFree> ss_free;
    lamina::core::Stream main_stream;
    void* main_cs{};
    lamina::kernels::PleTable ple_table;
    lamina::kernels::PleConsts ple_consts{};         // the PLE hash's constants, the model file's (read_model)
    std::vector<std::pair<int32_t, int32_t>> pin1;   // the main GPU's
    std::vector<std::vector<std::pair<int32_t, int32_t>>> tier_pins;   // per tier (o.tier_gpus's order at the pins)
    std::vector<uint8_t> vram_only;   // per (layer, expert): 1 only in the main GPU's VRAM, 2 + t only in tier t's
    int pin_auto = -2;                // the card with vram-only=auto: -1 the main GPU, t a tier, -2 none
    bool pinning{};
    lamina::core::ArenaExpertSource arena_src;
    lamina::core::ExpertSource* srcp = nullptr;
    uint64_t ple_ram = 0;   // --ple-io ram: the PLE table's bytes in RAM beside the arena
    lamina::core::MtpDrafter mtp;
    lamina::core::DFlashDrafter dflash;
    /// --batch: extra lanes beside `ss` (make_lanes allocates batch - 1 so total sessions == batch), each with its own
    /// drafter sharing `mtp`'s weights and its own copy of a window's final rows it drafts from
    struct Lane {
        lamina::core::DeviceBuffer buf;   // the session's arena
        lamina::core::SessionState ss;
        std::optional<SessionFree> free;
        std::unique_ptr<lamina::core::MtpDrafter> mtp;
        lamina::core::DeviceBuffer rows;   // max_window x hc x n_embd floats (the drafter's window_R)
        /// --vision: its cells' rotary positions (mrope.hpp's table, `mrope_host`'s size): its conversation's, which
        /// the engine's own table holds only while that conversation's request is read
        lamina::core::DeviceBuffer positions;
    };
    std::vector<std::unique_ptr<Lane>> lanes;   // declare after the drafter so lane drafters (which borrow its weights) are destroyed first
    /// --batch with the draft layer: `mtp`'s own copy of a window's final rows (MtpDrafter::own_rows), as a lane's
    lamina::core::DeviceBuffer mtp_rows;
    /// The drafter loaded: the MTP draft layer, a DFlash2 block drafter, or none (null)
    lamina::core::Drafter* drafter() {
        return !rv.mtp.empty() ? (lamina::core::Drafter*) &mtp : !rv.dflash.empty() ? &dflash : nullptr;
    }
    std::optional<lamina::kernels::cpu::CorePlacement> placement;
    std::optional<lamina::kernels::cpu::ExpertPool> pool;
    std::optional<lamina::kernels::cpu::HostPin> host_pin;   // the core the workers leave it
    int64_t n_vocab{};
    lamina::core::NativeHead native_head;
    std::unique_ptr<lamina::core::SplitHead> split_head;
    lamina::core::ExpertCache xcache;
    std::vector<std::pair<int32_t, int32_t>> profile;
    int64_t prefilled = 0;
    std::vector<lamina::core::ExpertCache::SlotFill> main_fill;   // the arena's experts of the profile fill, queued
                                                                  // with the tiers' (make_tiers)
    Drive drive;
    std::unique_ptr<std::FILE, FileClose> routing;
    std::vector<int64_t> produced;
    double total_ms = 0;
    double prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    Clock::time_point t_start{};
    double ttft_ms = 0;
    int64_t n_prompt{};
    int64_t tok{};   // the first verify window's token: the prompt's last, once the batched path read the rest
    std::vector<int32_t> host_res;
    lamina::core::DeviceBuffer res_buf;   // its device copy
    int32_t* d_res = nullptr;
    lamina::core::TokenHits thits;
    lamina::core::AdaptiveTier tier;
    bool adaptive{};
    std::array<TierSlot, lamina::core::kMaxGpuTiers> tiers;
    std::array<std::vector<std::pair<int32_t, int32_t>>, lamina::core::kMaxGpuTiers> work_pins;
    lamina::core::GpuClocks clocks;   // --second-gpu-clocks: the tiers' clocks held while the engine generates
    int n_tiers = 0;
    lamina::core::TierGpu& gpu2 = tiers[0].gpu;
    std::vector<int32_t>& host_res2 = tiers[0].res;
    lamina::core::AdaptiveTier& tier2 = tiers[0].adapt;
    int prompt_helpers{};
    int64_t stay1 = 0;
    int64_t stay2 = 0;   // the slots below which the GPUs' experts stay there
    std::vector<int32_t> profile_rank;
    Fills fills_in_flight;   // the profile's (last: waited for before any cache or the arena goes)

    bool ram_fits(uint64_t arena_bytes);
    bool load_experts();
    bool is_vram_only(int64_t layer, int64_t expert);
    bool fill_from_model(lamina::core::ExpertCache& cache, int device, const std::vector<std::array<int32_t, 3>>& list,
                         std::string& e);
    bool verify_from_model(lamina::core::ExpertCache& cache, int32_t slot, int64_t layer, int64_t expert,
                           std::string& e);
    /// `list` of `cache` (on `device`) queued on a stream of their own (fills_in_flight); false with the reason,
    /// nothing of them then in flight
    bool queue_fill(lamina::core::ExpertCache& cache, int device,
                    const std::vector<lamina::core::ExpertCache::SlotFill>& list, const std::string& who,
                    std::string& e);
    /// Every fill queued waited for and its first and last slots read back and compared; false with the reason
    bool land_fills(std::string& e);
    /// `cache`'s fill in flight waited for and dropped (the cache about to go)
    void forget_fill(const lamina::core::ExpertCache& cache);
    void start_ple_ram();
    uint64_t worst_loan(bool off);
    uint64_t worst_loan(bool off, int64_t chunk);
    std::vector<uint8_t> arena_on_gpu();
    PromptPath::Inputs prompt_inputs();
    /// The verifier, and the drafter's binding to it
    bool make_verifier(lamina::core::Verifier& ver);
    void hook_verifier(lamina::core::Verifier& ver);
    /// --pcie-frac in the drive's unit (core::kPcieShareOne a layer's misses)
    int pcie_share() const;

private:
    int select_gpus();   ///< the GPUs: the main one, the tiers named (their contexts made beside the loads), the stack
                         ///< limit
    int read_model();   ///< the model: its file checked, the pack, the experts' layout, the embedding, the weights, the
                        ///< control vector
    int make_session();    ///< the session: the elastic K/V, the rope scaling, the process-wide settings, the state and
                           ///< the main stream
    int open_ple();        ///< the PLE
    int place_experts();   ///< the experts in RAM: the vram-only pins, the arena and its loads
    int load_drafter();    ///< the MTP draft layer
    int make_lanes();      ///< --batch: the extra lanes' sessions and drafters, before the expert cache takes the VRAM left
    int probe_tiers();     ///< the GPU tiers' probe: the ones that run, auto's order, each card's settings
    int make_host();       ///< the host: the PLE table's RAM load, the CPU pool and its cores, the head
    int size_cache();      ///< the main GPU's expert cache
    int fill_cache();      ///< the cache's fill from the profile
    int make_drive();      ///< the drive, the routing trace, the generate mode's counters
    int upload_residency();        ///< the residency table, the hits, the main GPU's adaptive tier
    void place_prompt_experts();   ///< a prompt's experts the main GPU lacks: on the first tier, or streamed to it
    int make_tiers();   ///< the GPU tiers, the fitted prompt chunk, --arena-place, the tiers' adaptation and what the
                        ///< drive reads of them
};

/// LAMINA_TRACE's VRAM marks (the start's and the modes')
void mem_mark(const char* where);
/// Says once a GPU's CUDA stack limit was grown by a kernel's frame (the modes ask after each request)
void check_stack_limit(int dev);
/// --prefill-profile: a stage's GPU ms per section since `before` (null: since the start)
void print_sections(const char* stage, const lamina::prefill::PrefillStats& now,
                    const lamina::prefill::PrefillStats* before);

}   // namespace lamina::program
