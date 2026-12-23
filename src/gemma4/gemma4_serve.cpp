// src/gemma4/gemma4_serve.cpp - the Gemma 4 engine's command line (run_engine: the parse, the setup, generate mode;
// --serve: lamina/program/split_serve.hpp's protocol and conversation cache); lamina::gemma4::run and check_args
// (lamina/gemma4/engine.hpp).
#include "gemma4_engine.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/gemma4/chat_tags.hpp"
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace lamina::gemma4 {

// ------------------------------------------------------------------------------------------------ the command line
// --prefill auto (the default): a prompt chunk's rows, doubled up to the most while the VRAM holds the whole context
// beside them (on long prompts each doubling up to 4,096 rows is faster; 8,192 is slower for the 12B)
constexpr int kPrefillRows = 1024, kPrefillMaxRows = 4096;
// ... with experts in RAM (4,096 read long prompts a little faster, but leave fewer experts on the cards: slower
// answers)
constexpr int kPrefillRamRows = 2048;

struct Args {
    std::string model, drafter, drafter_flag = lamina::kDrafterFlag;
    std::string kv = "fp16";   // the full layers' K and V: fp16 or q8_0 (the window layers' rings: FP16)
    lamina::program::GenModeArgs gen;
    lamina::program::SplitArgs split;
    lamina::program::DraftArgs draft;
    int drafts = kDraftsPerStep, prefill = kPrefillRows, prefill_max = kPrefillMaxRows;
    int prefill_ram = kPrefillRamRows;
    bool serve = false, graphs = true, vision = false;
    lamina::core::CacheOptions copt;
};

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = 8192;   // (a checkpoint at each multiple of 8,192 cells of a read)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (o.split.parse(a, next) || o.gen.parse(a, next) || o.draft.parse(a, next)) {
        } else if (a == "--serve") o.serve = true;
        else if (a == "--no-graph") o.graphs = false;
        else if (a == "--prefill") {   // (auto: the default; N: chunks of N rows alone)
            const std::string v = next();
            const bool fixed = v != "auto";
            o.prefill = fixed ? std::max(0, std::atoi(v.c_str())) : kPrefillRows;
            o.prefill_max = fixed ? o.prefill : kPrefillMaxRows;
            o.prefill_ram = fixed ? o.prefill : kPrefillRamRows;
        } else if (a == "--vision") o.vision = true;
        else if (a == "--kv") o.kv = next();
        else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else if (lamina::is_drafter_flag(a, i + 1 < argc ? argv[i + 1] : "")) {
            o.drafter_flag = a;
            o.drafter = next();
        } else {
            std::fprintf(stderr, "lamina: Gemma 4's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "q8_0") {
        std::fprintf(stderr, "lamina: --kv takes fp16 or q8_0 on this path\n");
        return 2;
    }
    if (!o.drafter.empty()) {
        if (const std::string e =
                lamina::drafter_mismatch(o.drafter_flag, o.drafter, lamina::DrafterKind::Gemma4Assistant, "Gemma 4",
                                         "its gemma4-assistant file (unsloth's mtp-*.gguf beside the model)");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
    }
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    const Placement where = o.split.placement(o.prefill, o.prefill_ram);
    CK(cudaSetDevice(where.devs[0]));
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (where.devs.size() > 1) lamina::core::PeerLinks::get().check(where.devs);
    std::error_code ec;
    const uint64_t draft_bytes = o.drafter.empty() ? 0 : (uint64_t) std::filesystem::file_size(o.drafter, ec);
    std::string err;
    Model m;
    m.kv_q8 = o.kv == "q8_0";
    if (!load(o.model, m, where, draft_bytes, err) || (!o.drafter.empty() && !load_drafter(o.drafter, m, err))) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (size_t s = 0; s < m.stage_dev.size(); ++s) reserve.push_back(where.reserve[s]);
    Engine E;
    E.use_graphs = o.graphs;
    E.vision = o.vision || !o.gen.emb.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr, "lamina: the model's vocabulary has no %.*s token, so --vision has no cells to fill\n",
                     (int) kImagePad.size(), kImagePad.data());
        return 2;
    }
    E.ram_opt = o.split.ram;
    E.init(m, std::min<int64_t>(o.split.max_ctx, m.g.n_ctx), m.chunk, o.prefill_max, reserve);
    E.drafts = m.drafter.on ? o.drafts : 0;
    lamina::core::GpuClocks clocks;
    o.split.add_clocks(clocks, m.stage_dev);
    if (o.serve) {
        lamina::core::WarmUp warm;
        o.split.add_warm_up(warm, m.stage_dev, clocks);
        lamina::program::SplitServe<Engine> sv(E, o.copt, o.draft);
        if (o.split.park_vram) sv.park_vram(reserve);
        sv.clocks = &clocks;
        sv.clocks_hold = o.split.clocks_hold;
        sv.warm = &warm;
        return sv.run();
    }
    clocks.hold();   // (generate mode: the run is one request)
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    return lamina::program::generate(E, o.gen, o.draft);
}

}   // namespace lamina::gemma4

int lamina::gemma4::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::gemma4::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
