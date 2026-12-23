// src/program/flash_options.hpp - Qwen3.8-Flash-Next's engine's command line as generate.cpp's parse_options reads
// it (Options), and the names its messages give the GPU tiers.
#pragma once

#include "lamina/artifact/chat_tokens.hpp"
#include "lamina/core/cache_options.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/prefill/transfer_policy.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::program {

/// --spec's default with a DFlash2 block drafter, whose blocks draft up to 7 tokens: windows of 6 were the fastest on
/// Qwen4-35B-A3B (with 8, prompt lookup's drafts, 7 at most, are never the longer ones and the drafter takes every
/// window)
inline constexpr int kDFlashSpec = 6;

struct Options {
    std::vector<int64_t> tokens;   // the prompt, PRE-TOKENIZED
    int64_t max_new = 16;
    /// the K/V's cells; 0 (or auto) until parse_options settles it: --serve the trained context (kTrainedContext),
    /// else 4096
    int64_t max_context = 0;
    /// --serve's context not given: the trained context, or the longest the main GPU holds where that one does not fit
    /// (KvGrow::init; Resolved::max_context)
    bool max_context_fit = false;
    std::string ple_gguf;   // the GGUF holding the PLE table (default: found among --native's)
    /// rope scaling past the trained 262K (upstream main's knobs, through the CLI: the model files carry no
    /// rope.scaling keys).  A process constant, resolved before session_init and any graph capture.
    std::string rope_scaling;           ///< --rope-scaling none|linear|yarn
    double rope_scale = 0;              ///< --rope-scale F (0 = absent; >= 1 when given)
    double rope_freq_base = 0;          ///< --rope-freq-base N (0: the file's rope.freq_base)
    double rope_freq_scale = 0;         ///< --rope-freq-scale F (0 = 1/factor)
    double yarn_orig_ctx = 0;           ///< --yarn-orig-ctx N (0 = 262144)
    double yarn_ext_factor = -1.0;      ///< --yarn-ext-factor F (< 0 = auto: 1 for yarn, else 0)
    double yarn_attn_factor = 1.0;      ///< --yarn-attn-factor F
    double yarn_beta_fast = 32.0;       ///< --yarn-beta-fast F
    double yarn_beta_slow = 1.0;        ///< --yarn-beta-slow F
    bool disable_hit = false;           // every routed expert on the CPU (exact's reference)
    std::string expert_math = "fast";   // the GPU's native expert arithmetic: fast (llama.cpp q8_1) or exact (CPU ggml)
    /// the model's GGUF (its first shard: a split model's others are found by name): the quantized tensors,
    /// the head, the token embedding and the PLE table come from it, the float tensors from the pack computed
    /// from it at load
    std::string native_preset;
    /// How the n-gram table is read. Direct (default) = unbuffered SSD reads, table never in RAM.
    std::string ple_io = "direct";
    std::string kv = "fp16";   ///< KV storage, fp16 (default) or int8 (half the VRAM)
    /// The routing trace (--dump-routing).  One record per layer per position:
    /// `int32 layer, int32 k, k int32 ids, k float weights`.  It is what a hit-rate curve for a candidate VRAM expert
    /// cache is computed from, and it needs no new kernels - the doorbell already publishes exactly this much to pinned
    /// memory.
    std::string dump_routing;
    int pool_workers = 0;   ///< 0 = "all physical cores minus the host's"; >0 overrides
    /// the VRAM tier's slots (--expert-cache: 0 = the profile's count, -1 = auto, sized from the free VRAM)
    int expert_cache = -1;
    /// A `profile.bin` from `tools/make_profile.py`.  **When given, it decides residency instead of the compulsory-miss
    /// policy**, which is the whole point: a profile ranked by routing frequency over a whole trace is what the
    /// measured `h = 0.6447` (expert_cache.hpp) refers to, and compulsory-miss measured 0.4864 because it fills with
    /// whatever the prompt touched FIRST.  Empty means no profile.
    std::string expert_profile;
    /// #477 (--serve): where to save what the run learned, as a profile `--expert-profile` reads (the routing counted
    /// since the start blended with the profile it started from: blend_learned_profile); at QUIT and, once
    /// `expert_profile_save_min` minutes have passed since the last save, between requests (0: at QUIT only).
    /// Empty (the default): nothing is counted or written.
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    bool stats = false;
    /// `--expert-cache auto` sizes the VRAM tier from what is free after the weights, the session
    /// and the KV state, minus this reserve for the graphs, the hit scratch and the head.  -1 (the default): the main
    /// card's (core::gpu_default_reserve: 700 MiB, 1,536 on a card the desktop or another graphics program uses)
    int vram_reserve_mib = -1;
    /// Batched prompt processing in chunks of this many tokens (0 = the token path); auto, the
    /// default, 16384, halved until its buffers fit the caches' lendable slots.
    int64_t prefill_chunk = 16384;
    /// The prompt path borrows the last expert-cache slots of each GPU for its buffers and refills
    /// them after the prompt (default); `--no-prefill-borrow` reserves the buffers' VRAM for the whole session.
    bool no_prefill_borrow = false;
    /// With --second-gpu, the prompt path's experts the main GPU's cache does not hold run on the second GPU
    /// (`--prompt-offload`) or are streamed to the main GPU (`--no-prompt-offload`); by default what the two links move
    /// sooner (FlashEngine::place_prompt_experts).
    enum class PromptOffload { Auto, Tier, Main };
    PromptOffload prompt_offload = PromptOffload::Auto;
    /// --serve: a throw-away prompt part through the prompt path before READY (the kernels its first part loads);
    /// `--no-warmup` leaves that to the first request.
    bool no_warmup = false;
    /// verify windows of up to this many tokens: the last emitted one and spec - 1 drafts (kDFlashSpec with a
    /// DFlash2 drafter, unless given)
    int spec = 4;
    /// Benchmarks: the run emits this continuation (token ids) instead of the window's pick, and a draft is
    /// accepted when it matches it, so runs with different speculation settings process the same text.
    std::string spec_follow;
    /// Generate mode's sampling, as a --serve request's keys (temperature 0: greedy; seed 0: from the clock).
    double temperature = 0.0, top_p = 1.0, min_p = 0.0;
    int top_k = 20;
    unsigned long long seed = 0;
    /// The MTP draft layer's file (artifact/draft_layer.hpp, tools/mtp_rt.py); drafts come from it.
    /// --drafter FILE, or an earlier name of it (artifact/drafter.hpp): `mtp_flag` the one the line used.
    std::string mtp, mtp_flag = "--drafter";
    int64_t mtp_window = 32768;   ///< the draft layer attends to the last N cells (0 = every cell)
    /// --no-mtp: a model file's own MTP block (Qwen4-35B-A3B's) drafts nothing where no --drafter names a layer
    bool no_mtp = false;
    /// the CUDA device (of the visible ones) the engine runs on: --main-gpu names it as find_gpu (gpu_select.hpp) reads
    /// it, an ordinal, a UUID, a PCI bus id or a name; "": core::pick_main_gpu's
    std::string main_gpu_name;
    int main_gpu = 0;
    /// GPUs as further expert tiers, in order (--second-gpu A[,B,C], each named as --main-gpu is, or "auto": every
    /// other visible GPU, the fastest link first): `second_gpu` is the first, which also takes the prompt path's
    /// share, the head's rows and --prompt-split's second stage (-1: none).  Per tier, its VRAM for experts (0 = all
    /// but its reserve), its reserve and its prefetch budget: a list's last value stands for the tiers past it
    /// (tier_value).
    std::vector<std::string> tier_names;
    std::vector<int> tier_gpus;
    int second_gpu = -1;
    /// --gpu, in order: the first runs the model, the others are the tiers (program/gpu_cards.hpp).  parse_options
    /// moves them into main_gpu_name and the main GPU's settings, and into tier_names and tier_cards.
    std::vector<lamina::program::GpuCard> cards;
    /// per tier, beside tier_names and then tier_gpus as they are resolved: the settings its --gpu gives (an empty
    /// card for one --second-gpu names); the per-tier lists below stand in for a setting a card leaves out
    std::vector<lamina::program::GpuCard> tier_cards;
    /// The tiers' settings once their links are probed (beside
    /// tier_gpus): the card's, else the list's, else the probe's.
    struct TierSet {
        double gib = 0.0;   ///< its VRAM for experts (0: all but the reserve)
        double reserve_mib = 0.0;
        double prefetch_mb = 0.0;
        std::string clocks;   ///< its clocks' lock while generating ("" or "0": none)
        double sleep_us = 0.0;
        uint64_t vram_only = 0;   ///< the profile's experts only in its VRAM, out of the RAM arena
        bool vram_only_auto = false;
    };
    std::vector<TierSet> tier_set;
    uint64_t expert_cache_bytes = 0;   ///< the main GPU's cache=SIZE: its slots once their size is known
    bool vram_pin_auto = false;        ///< the main GPU's vram-only=auto
    std::vector<double> second_gpu_gib{0.0};
    /// default (empty): 1,536 MiB on a GPU the desktop or another graphics program uses, 512 on a headless one
    /// (gpu_select.hpp's probe)
    std::vector<double> second_gpu_reserve_mib;
    double second_gpu_min_mb = 4.0;   ///< a layer's misses from which the tiers take
                                      ///< their shares (smaller: the CPU is quicker)
    /// per layer, the likeliest experts no GPU holds copied ahead in the RAM's idle time (0 = off).  Default (empty):
    /// 12 MiB to a GPU whose link the probe measured at 20 GB/s or more (the 5070 Ti's x16, 46-55 GB/s), none to a
    /// slower one: 4 MiB into the 5060 Ti's x4 (~7 GB/s) made UD-Q4_K_XL's code and after-16K text 6% slower
    std::vector<double> second_gpu_prefetch_mb;
    /// per tier, its clocks' lock while the engine generates, "<graphics min>-<graphics max>/<memory>" in MHz
    /// (core::GpuClocks), or "0": the driver's clocks
    std::vector<std::string> second_gpu_clocks;
    /// Those locks' timing (--serve): kept this long after a request (--second-gpu-clocks-hold), and asked for this
    /// long before a batched prompt part's end, by its progress (--second-gpu-clocks-lead; < 0: from the part's last
    /// chunk on).
    double clocks_hold = 5.0, clocks_lead = -1.0;
    /// Per tier after the first: the CPU pool's time a layer (us) without the tier, averaged over a few seconds of
    /// generation, below which it sleeps, its experts the CPU's, its clocks' lock released and its moves stopped until
    /// the pool needs longer (--second-gpu-sleep-us; 0: it never sleeps).  Such a tier is also left out while a lock of
    /// its own is on its way (tier_power).
    std::vector<double> second_gpu_sleep_us;
    /// Keep the GPU tiers resident and executing, but do not adapt their residency while the main tier adapts.
    /// The default remains coupled adaptation of every tier.
    bool no_second_gpu_adapt = false;
    /// Fixed epoch-boundary adaptive copies and total tie ordering; opt-in, preserving async adaptation by default.
    bool deterministic_adapt = false;
    /// The profile's hottest experts, up to this many GiB, live only in the main GPU's VRAM (its lowest slots, never
    /// evicted, lent to the prompt path or given to the K/V) and the RAM arena leaves them out; `second_gpu_pin_gib`
    /// the next ones in the second GPU's.  A model whose experts outgrow the RAM then fits (a 119.5 GiB Q8_0 on a
    /// 125.7 GiB machine).
    double vram_pin_gib = 0.0;
    double second_gpu_pin_gib = 0.0;
    /// The arena's blobs placed by the RAM's measured read rate once the GPUs' experts are known
    /// (ArenaExpertSource::place): for RAM with slower regions, off by default.
    bool arena_place = false;
    bool no_file_cache = false;
    /// The prompt path's share of the experts the main GPU holds that the second GPU computes (Prefill::set_shift).
    double prompt_shift = 0.0;
    /// The prompt path in stages (prefill/split.hpp): the second GPU runs each chunk's layers from this one on
    /// while the main GPU runs the next chunk (0: off).  Prompts of more than one chunk.  With `prompt_split2` (a
    /// later layer; 0: none) three stages: the tier after the first runs the layers from prompt_split up to it, the
    /// second GPU those from it on (without such a tier: two stages, split halfway between the two layers).
    double prompt_split = 0.0, prompt_split2 = 0.0;
    /// With the split: a batched part of this many tokens or more that fits one chunk is read in two chunks of one
    /// size, through the stages (0: a part of one chunk runs on the main GPU's stage alone).
    double prompt_split_from = 0.0;
    /// The GPU tiers that compute their experts in prompts, counted from the first (1: the second GPU alone, which
    /// streams the later tiers' experts; 2: the tier after it computes the ones its cache holds).
    double prompt_tiers = 1.0;
    /// The elastic K/V (--kv-grow, LAMINA_KV_GROW=1): the K/V
    /// takes VRAM as the context grows, the expert cache the rest.
    bool kv_grow = true;
    bool no_kv_grow = false;   ///< --no-kv-grow: off whatever LAMINA_KV_GROW says
    bool hc_q8 = true;         ///< the hyper-connection matrices only in 8 bits (core::HcQ8)
    /// --control-vector*, --cvec-mode, --cvec-dir: a control vector on the residual stream (core::ControlVector)
    lamina::core::ControlVectorSpec cvec;
    /// the second GPU's share of the head's rows (0: all on the main GPU); -1 (the default): by the two cards' memory
    /// bandwidth (FlashEngine::load_head)
    double head_split = -1.0;
    /// The share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the
    /// pinned arena while the CPU computes the rest (verify windows).  -1 (the default): by the main GPU's link as
    /// the probe measured it - 0.55 at 20 GB/s or more (IQ3_S on an RTX 5070 Ti alone at x16: a round 30.3 ms
    /// against 31.8 at 0 and 32.6 at 0.8), else 0 (over an RTX 3090's x4 the CPU computes them sooner)
    double pcie_frac = -1.0;
    std::string pcie_mode;   ///< "" (not given: kernel; direct on a GPU that shares the system's memory) | dma |
                             ///< kernel | direct
    /// Every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into
    /// the VRAM tier in place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = 1;
    /// A draft enters the verify window only while every draft before it (and itself) has at least
    /// this probability under the draft layer; 0 = always --spec-1 drafts.  A sampled request judges each draft by
    /// its chance to pass under the number its position draws with, against the chance a draft of this probability
    /// has under an average number (core/draft_pass.hpp).
    double spec_min_p = 0.5;
    /// Prompt lookup: when the text's last N+ tokens occurred before and the tokens after that occurrence are more
    /// drafts than --spec gives the draft layer, the next window verifies up to kVerifyMaxT - 1 of them instead;
    /// 0 = off.
    int spec_lookup = 16;
    /// The verify windows' capacity: --spec, or the kernels' maximum with prompt lookup; with lanes (--serve --batch),
    /// at least enough rows for one per lane (up to kVerifyMaxT).
    int max_window() const {
        const int w = spec_lookup > 0 ? std::max(spec, lamina::kernels::kVerifyMaxT) : spec;
        return serve && batch > 1 ? std::max(w, std::min(batch, lamina::kernels::kVerifyMaxT)) : w;
    }
    /// Stop when the model emits an end-of-turn token: --eos-ids, else the model file's (GgufFile::end_ids:
    /// <|endoftext|> and <|im_end|>).
    bool stop_eos = false;
    std::vector<int64_t> eos_ids;
    bool spec_split = false;        ///< opt-in split verify window (the overlap study: exact, ~7% slower)
    bool window_profile = false;    ///< GPU timestamps between the verify window's stages, printed by --stats
    std::string window_hashes;      ///< per verify window: a hash of its final residual rows and its argmaxes
    std::string window_logits;      ///< per emitted position: the 64 likeliest tokens and their log-probabilities
    std::string dump_draft_data;    ///< --serve: each request's positions for the draft layer's training (DraftDump)
    bool prefill_profile = false;   ///< GPU time per section of the batched prompt path
    /// Stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests.
    bool vision = false;
    /// --batch N (--slots N; lamina's "parallel"): with --serve, N lanes (2..8), each a session of its own, decode
    /// their requests together in one verify window; 0 or 1: one request at a time.  --batch-mtp: each lane drafts
    /// with the draft layer (a drafter of its own: its K/V and buffers), else a lane verifies its token alone.
    int batch = 0;
    bool batch_mtp = false;
    /// --kv-pool-tokens N: with lanes, the elastic K/V's pool (the K/V every session holds together) below its
    /// default, the room one stream reaches, at one session's cells for N tokens beside the other lanes' least; at
    /// least one whole --max-context (KvGrow::init).  0: the default.
    int64_t kv_pool_tokens = 0;
    /// --batch-read-share F (lamina's parallel_read_share): the lanes' share of the time while a prompt is read beside
    /// them - after each run of the read the lanes' windows go on until their time is F / (1 - F) of the run's (0: the
    /// lanes wait for the read)
    double batch_read_share = 1.0 / 3.0;
    /// --window-exact (tests): each verify window row's arithmetic that of a window of one, whatever the rows beside
    /// it - the projections on the dp4a kernels, each query's attention a launch of its own (Verifier::set_exact_rows,
    /// SplitHead::set_tensor_cores) - for the test that compares a lane's greedy text with its text alone, the
    /// experts' places fixed too (docs/HOW_IT_WORKS.md, Exactness)
    bool window_exact = false;
    /// --serve's prompt cache (prompt_cache.hpp's CacheOptions, every path's flags): checkpoints of the sequence state
    /// each conversation keeps in host memory (0 = every request starts from an empty sequence; a request continues
    /// from the longest prefix the session, one of the live conversation's checkpoints or a parked conversation
    /// holds), the parked conversations' RAM, count and shortest length, the RAM reserve they give way to, the disk
    /// tier below them (SequenceCache::open_disk), the checkpoints inside long prompts, and the role token of a short
    /// turn the server puts right before the new assistant turn (upstream #458: the "system" of a trailing
    /// reasoning-effort turn, with the config's "effort_position": "end"; when the turn before the last
    /// <|im_start|> opens with it, the turn checkpoint goes in front of that turn, so it holds the conversation and
    /// not the effort).
    lamina::core::CacheOptions cache;
    /// Prompt parts of up to this many tokens go through verify windows instead of the batched prompt path: a new
    /// part that short, and a last prompt chunk that short.  A batched call has a fixed cost (it lends and refills
    /// expert-cache slots and streams every expert its tokens use over the main GPU's link); verify windows of 8 tokens
    /// cost ~3 ms a token with GPU tiers, 6-7 without (the CPU computes the experts no GPU holds).  -1 (the default):
    /// by the setup (probe_tiers): with tiers 46, the break-even of both models' (~45); on one GPU from its link's
    /// measured rate, as fitted to IQ3_S's break-even alone on an RTX 5070 Ti at x16 (~27 tokens, 52 GB/s) and an RTX
    /// 3090 at x4 (~550, 6.4 GB/s)
    int64_t feed_max = -1;
    int adapt_swaps = 96;
    float adapt_decay = 0.7f;   ///< --adapt-decay: the routing counts kept after each update (upstream's option)
};

/// What Flash-Next's start decides of the options (Options keeps them as the command line gave them): the GPUs found
/// and the tiers kept with their cards and settings, the main GPU's cache, the prompt chunk fitted, the draft layer
/// found, the prompt path's shares; the serve loop's feed and split.  Each starts as the option and takes every
/// decision after the parse.
struct Resolved {
    explicit Resolved(const Options& o)
        : no_prompt_offload(o.prompt_offload == Options::PromptOffload::Main), tier_names(o.tier_names),
          tier_cards(o.tier_cards), adapt_every(o.adapt_every), main_gpu(o.main_gpu), tier_gpus(o.tier_gpus),
          second_gpu(o.second_gpu), ple_gguf(o.ple_gguf), pcie_frac(o.pcie_frac), prompt_tiers(o.prompt_tiers),
          mtp(o.mtp), tier_set(o.tier_set), expert_cache(o.expert_cache), vram_reserve_mib(o.vram_reserve_mib),
          prefill_chunk(o.prefill_chunk), feed_max(o.feed_max), prompt_split(o.prompt_split),
          max_context(o.max_context), pcie_mode(o.pcie_mode), prefill_borrow(!o.no_prefill_borrow), eos_ids(o.eos_ids) {
    }
    bool no_prompt_offload;   // (auto's answer once the caches are filled)
    std::vector<std::string> tier_names;
    std::vector<lamina::program::GpuCard> tier_cards;
    int adapt_every;
    int main_gpu;
    std::vector<int> tier_gpus;
    int second_gpu;
    std::vector<lamina::prefill::TransferPolicy> prompt_transfer;   // CUDA ordinal, unaffected by tier ordering
    lamina::prefill::TransferPolicy transfer_for(int device) const {
        return device >= 0 && (size_t) device < prompt_transfer.size() ? prompt_transfer[(size_t) device]
                                                                       : lamina::prefill::TransferPolicy{};
    }
    std::string ple_gguf;
    double pcie_frac;
    double prompt_tiers;
    std::string mtp;
    std::string dflash;   // the drafter named, where it is a DFlash2 block drafter (in mtp's place)
    std::vector<Options::TierSet> tier_set;
    int expert_cache;
    int vram_reserve_mib;   // the main GPU's, the card's own where the command line gave none (select_gpus)
    int64_t prefill_chunk;
    int64_t feed_max;
    double prompt_split;
    int64_t max_context;            // the requests' context: --max-context, else what the main GPU holds (KvGrow)
    std::string pcie_mode;          // --pcie-mode, else kernel (direct where the main GPU shares the system's memory)
    bool prefill_borrow;            // the prompt path borrows cache slots (not --no-prefill-borrow, not uma)
    bool uma = false;               // the main GPU shares the system's memory (core::gpu_shares_memory)
    std::vector<int64_t> eos_ids;   // the tokens an answer ends with: --eos-ids, else the model file's
    lamina::ChatTokens chat;        // the model's chat tokens (the prompt plan's turns, the pictures' pads)
    /// Whether the model file's own MTP block drafts, where it has one (Qwen4-35B-A3B's): no drafter named, not
    /// --no-mtp.  The start's file check asks it, as the drafter's load does.
    bool file_mtp(const Options& o) const { return mtp.empty() && dflash.empty() && !o.no_mtp; }
};

/// The tiers by their GPU: the first tier is the second GPU.
inline constexpr const char* kTierName[lamina::core::kMaxGpuTiers] = {"second", "third", "fourth"};

/// parse_id_list's ids (a request's rule) as the 64-bit list the command line keeps
inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    std::vector<int32_t> ids;
    const bool ok = lamina::program::parse_id_list(s, ids, err);
    out.assign(ids.begin(), ids.end());
    return ok;
}

}   // namespace lamina::program
