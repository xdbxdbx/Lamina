// src/program/generate.cpp - the engine's run (`lamina-engine`): the family switch (another model family's file
// goes to its own path), Flash-Next's command line into its options, then the engine's start (flash_engine.hpp)
// and one of its two modes, the persistent loop of --serve (serve_loop.hpp) or the generate mode (generate_mode.hpp).

#include "family_switch.hpp"
#include "flash_engine.hpp"
#include "flash_options.hpp"
#include "generate_mode.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/text.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/options.hpp"
#include "lamina/program/serve_io.hpp"
#include "serve_loop.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using lamina::program::Options;
using lamina::program::parse_i64_list;

using lamina::core::kTrainedContext;
static_assert(lamina::kernels::RopeScaling{}.orig_ctx == (double) kTrainedContext, "RoPE scaling's default");
using lamina::kGiB;
using lamina::kMiB;

/// --gpu's cards into the options the engine reads: the first card names the main GPU and gives its settings, the
/// others name the tiers (tier_names, tier_cards).  A --main-gpu after the last --gpu names the main GPU in the first
/// card's place (its settings stay), a --second-gpu after it the tiers in the later cards' place (-1: none), as a later
/// flag takes an earlier one's place.  False (said) for a card's setting its place does not take.
bool apply_cards(Options& o, bool main_after, bool tiers_after) {
    using lamina::program::GpuCard;
    if (o.cards.empty()) return true;
    const GpuCard& m = o.cards[0];
    auto refuse = [&](const GpuCard& c, const char* why) {
        std::fprintf(stderr, "lamina: --gpu %s: %s\n", lamina::program::gpu_card_text(c).c_str(), why);
        return false;
    };
    if (m.name == "auto") {   // the main GPU as by default, every other one a tier
        if (o.cards.size() > 1) return refuse(m, "auto stands for every GPU: name the main GPU first, then auto");
        if (m.has_cache() || m.reserve || m.has_vram_only() || m.prefetch || m.clocks || m.sleep)
            return refuse(m, "auto as the first card takes no settings (name the main GPU to give it some)");
        if (!main_after) o.main_gpu_name.clear();
        if (!tiers_after) {
            o.tier_names = {"auto"};
            o.tier_cards.assign(1, GpuCard{});
            o.tier_cards[0].name = "auto";
        }
        return true;
    }
    if (m.prefetch || m.clocks || m.sleep || m.layers)
        return refuse(
            m, "the main GPU takes cache, reserve and vram-only (prefetch, clocks and sleep are a tier's, layers "
               "Inkling 2 Mini's)");
    if (!main_after) o.main_gpu_name = m.name;
    if (m.cache_auto) o.expert_cache = -1;
    else if (m.cache_slots) o.expert_cache = (int) *m.cache_slots;
    else if (m.cache_bytes) o.expert_cache_bytes = *m.cache_bytes;
    if (m.reserve) o.vram_reserve_mib = (int) (*m.reserve >> 20);
    if (m.vram_only_auto) o.vram_pin_auto = true;
    else if (m.vram_only) o.vram_pin_gib = (double) *m.vram_only / kGiB;
    if (tiers_after) return true;   // --second-gpu's names, their settings the per-tier lists'
    o.tier_names.clear();
    o.tier_cards.clear();
    for (size_t i = 1; i < o.cards.size(); ++i) {
        const GpuCard& c = o.cards[i];
        if (c.cache_slots) return refuse(c, "a tier's cache is a size (22G) or auto, not a number of slots");
        if (c.layers) return refuse(c, "layers=A-B is Inkling 2 Mini's layer split: this model's tiers hold experts");
        if (c.name == "auto" && o.cards.size() > 2)
            return refuse(c, "auto stands for every other GPU: name the tiers, or give auto alone after the main GPU");
        if (c.name == "auto" && c.has_vram_only())
            return refuse(c, "vram-only needs a named card (an auto tier's place is known once its link is probed)");
        o.tier_names.push_back(c.name);
        o.tier_cards.push_back(c);
    }
    return true;
}

/// "A,B,C" as numbers; false on anything else.
bool number_list(const char* s, std::vector<double>& out) {
    out.clear();
    for (;;) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) return false;
        out.push_back(v);
        if (*end == '\0') return true;
        if (*end != ',') return false;
        s = end + 1;
    }
}

/// --help: the options most runs set; --help-all: every one, then the deprecated spellings the engine still takes.
void usage(bool all = false) {
    std::fputs("lamina-engine --native MODEL.gguf [options]   (lamina runs it; generate mode also takes --tokens)\n"
               "\n"
               "A switch also takes --no-<name>.\n",
               stderr);
    std::fputs(lamina::program::options_help(all ? 0u : (unsigned) lamina::program::kListCommon, all, 118, 36).c_str(),
               stderr);
}

/// The command line into `o` (argv[0] the program's name): 0, else the exit code with the reason printed (and the
/// usage after it with `usage_on_error`); --help prints the usage and sets `help`.  No CUDA call: lamina checks
/// the options it is given with it (check_args) before anything loads.
int parse_options(int argc, char** argv, Options& o, bool& help, bool usage_on_error = true) {
    struct MissingValue {
        const char* what;
    };
    bool have_tokens = false, spec_given = false;
    // the places of the last --gpu, --main-gpu and --second-gpu: a later one takes the earlier one's place
    int last_gpu = 0, last_main = 0, last_tiers = 0;
    // the switches, each also as --no-<name>; a negative one (--no-warmup) as --<name> too (--warmup): the later wins
    struct Switch {
        const char* name;
        bool* field;
        bool negative;   // the field is the --no- form's
    };
    const Switch switches[] = {{"hc-q8", &o.hc_q8, false},
                               {"arena-place", &o.arena_place, false},
                               {"file-cache", &o.no_file_cache, true},
                               {"prefill-borrow", &o.no_prefill_borrow, true},
                               {"warmup", &o.no_warmup, true},
                               {"tier-adapt", &o.no_second_gpu_adapt, true},
                               {"second-gpu-adapt", &o.no_second_gpu_adapt, true},
                               {"disable-hit", &o.disable_hit, false},
                               {"deterministic-adapt", &o.deterministic_adapt, false},
                               {"stop-eos", &o.stop_eos, false},
                               {"spec-split", &o.spec_split, false},
                               {"window-profile", &o.window_profile, false},
                               {"prefill-profile", &o.prefill_profile, false},
                               {"serve", &o.serve, false},
                               {"vision", &o.vision, false},
                               {"batch-mtp", &o.batch_mtp, false},
                               {"window-exact", &o.window_exact, false},
                               {"stats", &o.stats, false}};
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&](const char* what) -> const char* {
                if (i + 1 >= argc) throw MissingValue{what};
                return argv[++i];
            };
            {   // switches outside the chain below: MSVC refuses one this long (C1061)
                const bool no = a.rfind("--no-", 0) == 0;
                const std::string name = a.substr(no ? 5 : 2);
                bool hit = false;
                for (const Switch& s : switches)
                    if (a.rfind("--", 0) == 0 && name == s.name) {
                        *s.field = no == s.negative;
                        hit = true;
                    }
                if (hit) continue;
                if (a == "--prompt-offload" || a == "--no-prompt-offload") {   // (neither: by the links)
                    o.prompt_offload = no ? Options::PromptOffload::Main : Options::PromptOffload::Tier;
                    continue;
                }
            }
            if (a == "--gpu") {   // a card: the first runs the model, the others are the tiers
                lamina::program::GpuCard card;
                std::string e;
                if (!lamina::program::parse_gpu_card(next("--gpu"), card, e)) {
                    std::fprintf(stderr, "lamina: --gpu %s\n", e.c_str());
                    return 2;
                }
                if (last_gpu < last_main || last_gpu < last_tiers) o.cards.clear();   // after the older flags: anew
                o.cards.push_back(std::move(card));
                last_gpu = i;
                continue;
            }
            if (a == "--clocks-hold" || a == "--clocks-lead") {   // a time with its unit (the lead: or off)
                const std::string v = next(a.c_str());
                double s = 0.0;
                std::string e;
                if (a == "--clocks-lead" && v == "off") {
                    o.clocks_lead = -1.0;
                } else if (!lamina::program::parse_seconds(v, s, e)) {
                    std::fprintf(stderr, "lamina: %s %s\n", a.c_str(), e.c_str());
                    return 2;
                } else {
                    (a == "--clocks-hold" ? o.clocks_hold : o.clocks_lead) = s;
                }
                continue;
            }
            if (a == "--tier-min") {   // a size with its unit
                uint64_t b = 0;
                std::string e;
                if (!lamina::program::parse_size(next("--tier-min"), b, e)) {
                    std::fprintf(stderr, "lamina: --tier-min %s\n", e.c_str());
                    return 2;
                }
                o.second_gpu_min_mb = (double) b / kMiB;
                continue;
            }
            if (a.rfind("--control-vector", 0) == 0 || a.rfind("--cvec-", 0) == 0) {   // core/control_vector.hpp
                std::string e;
                bool ok = true;
                if (a == "--control-vector" || a == "--control-vector-scaled") {
                    ok = lamina::core::parse_control_vectors(next(a.c_str()), a == "--control-vector-scaled",
                                                             o.cvec.files, e);
                } else if (a == "--control-vector-layer-range") {
                    o.cvec.first = std::atoi(next(a.c_str()));
                    o.cvec.last = std::atoi(next(a.c_str()));
                } else if (a == "--cvec-mode") {
                    const std::string m = next(a.c_str());
                    ok = m == "add" || m == "project";
                    o.cvec.project = m == "project";
                    if (!ok) e = "--cvec-mode: add or project, not '" + m + "'";
                } else if (a == "--cvec-dir") {
                    const std::string d = next(a.c_str());
                    char* end = nullptr;
                    const long l = d.rfind("single:", 0) == 0 ? std::strtol(d.c_str() + 7, &end, 10) : -1;
                    ok = d == "per-layer" || (l >= 1 && end != d.c_str() + 7 && *end == '\0');
                    o.cvec.single = d == "per-layer" ? -1 : (int) l;
                    if (!ok) e = "--cvec-dir: per-layer or single:L (L >= 1), not '" + d + "'";
                } else {
                    ok = false;
                    e = "unknown argument: " + a;
                }
                if (!ok) {
                    std::fprintf(stderr, "%s\n", e.c_str());
                    return 2;
                }
                continue;
            }
            {   // the knobs, the texts and the lists below outside the chain as well
                std::string* text = a == "--expert-profile-save" ? &o.expert_profile_save
                                    : a == "--dump-draft-data"   ? &o.dump_draft_data
                                    : a == "--rope-scaling"      ? &o.rope_scaling
                                                                 : nullptr;
                if (text != nullptr) {
                    *text = next(a.c_str());
                    continue;
                }
                if (a == "--prompt-split") {   // a layer, or two
                    const std::string v = next(a.c_str());
                    const size_t comma = v.find(',');
                    o.prompt_split = std::atof(v.c_str());
                    o.prompt_split2 = comma == std::string::npos ? 0.0 : std::atof(v.c_str() + comma + 1);
                    continue;
                }
                double* knob = a == "--prompt-shift"                ? &o.prompt_shift
                               : a == "--prompt-tiers"              ? &o.prompt_tiers
                               : a == "--prompt-split-from"         ? &o.prompt_split_from
                               : a == "--second-gpu-clocks-hold"    ? &o.clocks_hold
                               : a == "--second-gpu-clocks-lead"    ? &o.clocks_lead
                               : a == "--expert-profile-save-every" ? &o.expert_profile_save_min
                               : a == "--rope-scale"                ? &o.rope_scale
                               : a == "--rope-freq-base"            ? &o.rope_freq_base
                               : a == "--rope-freq-scale"           ? &o.rope_freq_scale
                               : a == "--yarn-orig-ctx"             ? &o.yarn_orig_ctx
                               : a == "--yarn-ext-factor"           ? &o.yarn_ext_factor
                               : a == "--yarn-attn-factor"          ? &o.yarn_attn_factor
                               : a == "--yarn-beta-fast"            ? &o.yarn_beta_fast
                               : a == "--yarn-beta-slow"            ? &o.yarn_beta_slow
                                                                    : nullptr;
                if (knob != nullptr) {
                    *knob = std::atof(next(a.c_str()));
                    continue;
                }
                if (a == "--second-gpu" || a == "--tier-gpus") {   // names, as --main-gpu's (a negative number: none)
                    last_tiers = i;
                    o.tier_names.clear();
                    std::stringstream names(next(a.c_str()));
                    for (std::string s; std::getline(names, s, ',');)
                        if (const std::string_view t = lamina::platform::trim(s); !t.empty() && t[0] != '-')
                            o.tier_names.emplace_back(t);
                    continue;
                }
                if (a == "--second-gpu-clocks") {
                    o.second_gpu_clocks.clear();
                    std::stringstream specs(next(a.c_str()));
                    for (std::string s; std::getline(specs, s, ',');)
                        o.second_gpu_clocks.emplace_back(lamina::platform::trim(s));
                    continue;
                }
                std::vector<double>* list = a == "--second-gpu-gib"           ? &o.second_gpu_gib
                                            : a == "--second-gpu-reserve-mib" ? &o.second_gpu_reserve_mib
                                            : a == "--second-gpu-prefetch-mb" ? &o.second_gpu_prefetch_mb
                                            : a == "--second-gpu-sleep-us"    ? &o.second_gpu_sleep_us
                                                                              : nullptr;
                if (list != nullptr) {
                    if (!number_list(next(a.c_str()), *list)) {
                        std::fprintf(stderr, "lamina: %s takes a number or a comma-separated list\n", a.c_str());
                        return 2;
                    }
                    continue;
                }
            }
            if (a == "--help" || a == "-h" || a == "--help-all") {
                usage(a == "--help-all");
                help = true;
                return 0;
            } else if (a == "--tokens") {
                if (have_tokens) {
                    std::fprintf(stderr, "supply one token input only\n");
                    return 2;
                }
                std::string e;
                if (!parse_i64_list(next("--tokens"), o.tokens, e)) {
                    std::fprintf(stderr, "%s\n", e.c_str());
                    return 2;
                }
                have_tokens = true;
            } else if (a == "--tokens-file") {
                if (have_tokens) {
                    std::fprintf(stderr, "supply one token input only\n");
                    return 2;
                }
                std::string text, error;
                if (const std::string e = lamina::program::read_tokens_file(next("--tokens-file"), text); !e.empty()) {
                    std::fprintf(stderr, "lamina: %s\n", e.c_str());
                    return 2;
                }
                if (!parse_i64_list(text.c_str(), o.tokens, error)) {
                    std::fprintf(stderr, "malformed token file: %s\n", error.c_str());
                    return 2;
                }
                have_tokens = true;
            } else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
            else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
            else if (a == "--batch" || a == "--slots") o.batch = std::atoi(next(a.c_str()));
            else if (a == "--kv-pool-tokens") o.kv_pool_tokens = std::atoll(next("--kv-pool-tokens"));
            else if (a == "--batch-read-share") o.batch_read_share = std::atof(next("--batch-read-share"));
            else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
            else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
            else if (a == "--ple-io") o.ple_io = next("--ple-io");
            else if (a == "--kv") o.kv = next("--kv");
            else if (a == "--expert-math") o.expert_math = next("--expert-math");
            else if (a == "--native") o.native_preset = next("--native");
            else if (a == "--pool-workers") o.pool_workers = std::atoi(next("--pool-workers"));
            else if (a == "--expert-cache") {
                const std::string v = next("--expert-cache");
                o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
            } else if (a == "--vram-reserve-mib") {   // auto (or a negative number): the main card's own
                const std::string v = next("--vram-reserve-mib");
                o.vram_reserve_mib = v == "auto" ? -1 : std::max(-1, std::atoi(v.c_str()));
            } else if (a == "--prefill") {   // auto: 16K-token chunks, halved until their buffers fit the lendable
                                             // slots
                const std::string v = next("--prefill");
                o.prefill_chunk = v == "auto" ? 16384 : std::atoll(v.c_str());
            } else if (a == "--spec") {
                o.spec = std::atoi(next("--spec"));
                spec_given = true;
            } else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
            else if (a == "--temperature") o.temperature = std::atof(next("--temperature"));
            else if (a == "--top-p") o.top_p = std::atof(next("--top-p"));
            else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
            else if (a == "--min-p") o.min_p = std::atof(next("--min-p"));
            else if (a == "--seed") o.seed = std::strtoull(next("--seed"), nullptr, 10);
            else if (a == "--drafter" || a == "--mtp" || a == "--dspark" || a == "--dfly") {
                o.mtp_flag = a;
                o.mtp = next(a.c_str());
                if (!lamina::is_drafter_flag(a, o.mtp)) {   // --mtp N: the other paths' earlier draft count
                    std::fprintf(stderr,
                                 "lamina: %s %s is no file: Flash-Next's drafts a window are --spec T (T-1 drafts)\n",
                                 a.c_str(), o.mtp.c_str());
                    return 2;
                }
            } else if (a == "--mtp-window") o.mtp_window = std::atoll(next("--mtp-window"));
            else if (a == "--no-mtp") o.no_mtp = true;
            else if (a == "--main-gpu") {
                o.main_gpu_name = next("--main-gpu");
                last_main = i;
            } else if (a == "--second-gpu-min-mb") o.second_gpu_min_mb = std::atof(next("--second-gpu-min-mb"));
            else if (a == "--vram-pin-gib") o.vram_pin_gib = std::atof(next("--vram-pin-gib"));
            else if (a == "--second-gpu-pin-gib") o.second_gpu_pin_gib = std::atof(next("--second-gpu-pin-gib"));
            else if (a == "--kv-grow") {
                o.kv_grow = true;
                o.no_kv_grow = false;
            } else if (a == "--no-kv-grow") {
                o.kv_grow = false;
                o.no_kv_grow = true;
            } else if (a == "--head-split") {   // auto: by the cards' memory bandwidth
                const std::string v = next("--head-split");
                o.head_split = v == "auto" ? -1.0 : std::max(0.0, std::atof(v.c_str()));
            } else if (a == "--pcie-frac") {   // auto: by the main GPU's link
                const std::string v = next("--pcie-frac");
                o.pcie_frac = v == "auto" ? -1.0 : std::max(0.0, std::min(1.0, std::atof(v.c_str())));
            } else if (a == "--adapt-every") o.adapt_every = std::atoi(next("--adapt-every"));
            else if (a == "--spec-min-p") o.spec_min_p = std::atof(next("--spec-min-p"));
            else if (a == "--spec-lookup") o.spec_lookup = std::max(0, std::atoi(next("--spec-lookup")));
            else if (a == "--window-hashes") o.window_hashes = next("--window-hashes");
            else if (a == "--window-logits") o.window_logits = next("--window-logits");
            else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
            else if (o.cache.parse(a, [&] { return std::string(next(a.c_str())); })) {   // the prompt cache's flags
            } else if (a == "--feed-max") {                                              // auto: by the setup
                const std::string v = next("--feed-max");
                o.feed_max = v == "auto" ? -1 : std::max<int64_t>(0, std::atoll(v.c_str()));
            } else if (a == "--eos-ids") {
                std::string e;
                if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) {
                    std::fprintf(stderr, "--eos-ids: %s\n", e.c_str());
                    return 2;
                }
                o.stop_eos = true;
            } else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(next("--adapt-swaps"));
            else if (a == "--adapt-decay") {
                o.adapt_decay = (float) std::atof(next("--adapt-decay"));
                // at 1 or more the usage counts grow without end and the swap gains turn NaN (upstream PR #591)
                if (!(o.adapt_decay > 0.0f && o.adapt_decay < 1.0f)) {
                    std::fprintf(stderr, "--adapt-decay must be between 0 and 1 (exclusive)\n");
                    return 2;
                }
            } else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
            else if (a == "--lora" || a == "--lora-scaled" || a == "--lora-init-without-apply") {
                std::fprintf(stderr,
                             "lamina: %s: LoRA adapters run on the engine path of Qwen3.6-35B-A3B and Qwen3.8-27B "
                             "only\n",
                             a.c_str());
                return 2;
            } else {
                // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
                // tokens would look like a working run.
                std::fprintf(stderr, "lamina: unknown argument: %s\n", a.c_str());
                if (usage_on_error) usage();
                return 2;
            }
        }
    } catch (const MissingValue& m) {
        std::fprintf(stderr, "lamina: %s needs a value\n", m.what);
        return 2;
    }
    if (!apply_cards(o, last_main > last_gpu, last_tiers > last_gpu)) return 2;
    if (!spec_given && !o.mtp.empty() && lamina::drafter_kind(o.mtp) == lamina::DrafterKind::DFlash2)
        o.spec = lamina::program::kDFlashSpec;
    if (o.max_context == 0) {   // (auto reads as 0)
        o.max_context = o.serve ? kTrainedContext : 4096;
        o.max_context_fit = o.serve;
    }
    if (!have_tokens && o.serve) {   // requests bring their own tokens (the run's prompt: a placeholder)
        o.tokens = {0};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "lamina: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate_mode.hpp)\n");
        if (usage_on_error) usage();
        return 2;
    }

    if (o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") {
        std::fprintf(stderr, "lamina: --ple-io must be direct, mmap or ram\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "k8v4" && o.kv != "q4_0") {
        std::fprintf(stderr, "lamina: --kv must be fp16, int8, k8v4 or q4_0\n");
        return 2;
    }
    if (o.kv_pool_tokens < 0) {
        std::fprintf(stderr, "lamina: --kv-pool-tokens must be 0 (the default) or more\n");
        return 2;
    }
    if (o.expert_math != "fast" && o.expert_math != "exact") {
        std::fprintf(stderr, "lamina: --expert-math must be fast or exact\n");
        return 2;
    }
    if (!o.pcie_mode.empty() && o.pcie_mode != "kernel" && o.pcie_mode != "dma" && o.pcie_mode != "direct") {
        std::fprintf(stderr, "lamina: --pcie-mode must be kernel, dma or direct\n");
        return 2;
    }
    if (!(o.batch_read_share >= 0.0 && o.batch_read_share <= 0.9)) {   // (NaN too)
        std::fprintf(stderr, "lamina: --batch-read-share must be between 0 and 0.9\n");
        return 2;
    }
    // the profile serve mode fills the VRAM tiers from when none is named: Qwen3.8-Flash-Next's, built in
    if (o.serve && o.expert_profile.empty()) o.expert_profile = lamina::core::kBuiltinExpertProfile;
    return 0;
}

/// --p2p taken out of the line (into `line`, argc and argv pointing at it) and read; with `start`, its rules (the last
/// --p2p's, "auto" where the line has none) given to core::PeerLinks: the GPUs' peer access, one setting per pair for
/// every path of this start, whatever an earlier line of the process set.  0, else 2 with the reason said.
int take_p2p(int& argc, char**& argv, std::vector<char*>& line, bool start) {
    line.assign(argv, argv + argc);
    std::string text = "auto";
    for (size_t i = 1; i < line.size();) {
        const std::string a = line[i];
        if (a == "--p2p") {
            if (i + 1 >= line.size()) {
                std::fprintf(stderr, "lamina: --p2p needs a value: auto, off or rules (CARD+CARD=MODE, ...)\n");
                return 2;
            }
            text = line[i + 1];
            std::vector<lamina::core::PeerRule> rules;
            if (std::string err; !lamina::core::parse_peer_rules(text, rules, err)) {
                std::fprintf(stderr, "lamina: --p2p %s\n", err.c_str());
                return 2;
            }
            line.erase(line.begin() + (std::ptrdiff_t) i, line.begin() + (std::ptrdiff_t) i + 2);
            continue;
        }
        ++i;
    }
    if (std::string err; start && !lamina::core::PeerLinks::get().configure(text, err)) {
        std::fprintf(stderr, "lamina: --p2p %s\n", err.c_str());
        return 2;
    }
    argc = (int) line.size();
    line.push_back(nullptr);
    argv = line.data();
    return 0;
}

}   // namespace

int lamina::program::check_args(int argc, char** argv) {
    std::vector<char*> line;
    if (const int rc = take_p2p(argc, argv, line, false); rc != 0) return rc;
    if (const int rc = family_check(argc, argv); rc != kOwnFile) return rc;
    Options o;
    bool help = false;
    return parse_options(argc, argv, o, help, false);
}

const char* lamina::program::option_default(const char* flag) {
    static const std::vector<std::pair<std::string, std::string>> table = [] {
        const Options o;   // the defaults (--max-context: --serve's)
        auto num = [](double v) {
            char b[32];
            std::snprintf(b, sizeof b, "%g", v);
            return std::string(b);
        };
        auto on = [](bool b) { return std::string(b ? "on" : "off"); };
        return std::vector<std::pair<std::string, std::string>>{
            {"--expert-cache", o.expert_cache < 0 ? "auto" : std::to_string(o.expert_cache)},
            {"--prefill", std::to_string(o.prefill_chunk)},
            {"--spec", std::to_string(o.spec)},
            {"--spec-min-p", num(o.spec_min_p)},
            {"--spec-lookup", std::to_string(o.spec_lookup)},
            {"--adapt-every", std::to_string(o.adapt_every)},
            {"--adapt-swaps", std::to_string(o.adapt_swaps)},
            {"--adapt-decay", num(o.adapt_decay)},
            {"--feed-max", o.feed_max < 0 ? "auto" : std::to_string(o.feed_max)},
            {"--pcie-frac", o.pcie_frac < 0 ? "auto" : num(o.pcie_frac)},
            {"--batch-read-share", num(o.batch_read_share)},
            {"--pcie-mode", o.pcie_mode.empty() ? std::string("kernel") : o.pcie_mode},
            {"--max-context", std::to_string(kTrainedContext)},
            {"--kv", o.kv},
            {"--head-split", o.head_split < 0 ? "auto" : num(o.head_split)},
            {"--prompt-shift", num(o.prompt_shift)},
            {"--prompt-tiers", num(o.prompt_tiers)},
            {"--prompt-cache", std::to_string(o.cache.chain)},
            {"--mtp-window", std::to_string(o.mtp_window)},
            {"--vram-reserve-mib", o.vram_reserve_mib < 0 ? "auto" : std::to_string(o.vram_reserve_mib)},
            {"--kv-grow", on(o.kv_grow)},
            {"--hc-q8", on(o.hc_q8)},
            {"--arena-place", on(o.arena_place)},
            {"--no-file-cache", on(o.no_file_cache)},
            {"--deterministic-adapt", on(o.deterministic_adapt)},
            {"--tier-adapt", on(!o.no_second_gpu_adapt)},
        };
    }();
    for (const auto& [f, v] : table)
        if (f == flag) return v.c_str();
    return "";
}

namespace lamina::program {
/// run()'s body: the family switch, then Qwen3.8-Flash-Next's engine
int run_paths(int argc, char** argv);
}   // namespace lamina::program

namespace {
bool g_fault_serving = false;   // the run is a --serve loop: a fault is a FAULT line too
/// A CUDA fault's hand-on, after the clock locks: said on stderr and to the serve loop's reader (lamina gives the
/// engine up: no new engine in its process); a standalone engine ends here, as destructors run on the lost context
/// could wait for ever
void hand_on_fault(const std::string& what) {
    std::fprintf(stderr, "lamina: a CUDA fault (%s): CUDA cannot be used again in this process\n", what.c_str());
    std::fflush(stderr);
    if (g_fault_serving) lamina::program::serve_print("FAULT %s\n", what.c_str());
    if (!lamina::program::serve_io().in_process) {
        std::fflush(nullptr);
        std::_Exit(lamina::core::kCudaFault);
    }
}
}   // namespace

int lamina::program::run(int argc, char** argv) {
    g_fault_serving = false;
    for (int i = 1; i < argc; ++i) g_fault_serving = g_fault_serving || std::strcmp(argv[i], "--serve") == 0;
    lamina::core::set_cuda_fault_hook(&hand_on_fault);
    int rc = 1;
    try {
        rc = run_paths(argc, argv);
    } catch (...) {   // (the caller says what it was; a lost context is reported first)
        (void) lamina::core::failed_call_code();
        throw;
    }
    if (rc != 0) (void) lamina::core::failed_call_code();
    return lamina::core::cuda_faulted() ? lamina::core::kCudaFault : rc;
}

int lamina::program::run_paths(int argc, char** argv) {
    // device ordinals in nvidia-smi's order, not CUDA's fastest-first guess (before the first CUDA call)
    lamina::platform::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID", false);
    std::vector<char*> line;
    if (const int rc = take_p2p(argc, argv, line, true); rc != 0) return rc;
    if (const int rc = family_switch(argc, argv); rc != kOwnFile) return rc;   // another family's path
    Options o;
    bool help = false;
    if (const int rc = parse_options(argc, argv, o, help); rc != 0 || help) return rc;
    FlashEngine e(o);
    if (const int rc = e.start(); rc != 0) return rc;
    // --serve: the persistent engine, requests on stdin or lamina's channels (serve_loop.hpp)
    if (o.serve) {
        ServeLoop loop(e);
        return loop.run();
    }
    // the generate mode: --tokens through the prompt path, then --max-new tokens decoded (generate_mode.hpp)
    GenerateMode mode(e);
    return mode.run();
}
