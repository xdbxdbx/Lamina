// src/nemochonk/nemochonk_serve.cpp - the NemoChonk engine's command line (run_engine: the parse, the setup, generate
// mode; --serve: lamina/program/split_serve.hpp's protocol and conversation cache); lamina::nemochonk::run and
// check_args (lamina/nemochonk/engine.hpp).
#include "nemochonk_engine.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace {

constexpr int64_t kCheckpointCells = 8192;   // --serve's checkpoint at each multiple of these cells of a read
// --spec-min-p, a sampled request's draft floor: at the preset's temperature 1.0 thinking +2-7%, after 16K tokens +3%
constexpr float kDraftMinP = 0.5f;

struct Args {
    std::string model, drafter, drafter_flag = lamina::kDrafterFlag;
    std::string kv = "fp16";   // the attention blocks' K and V: fp16 or q8_0 (the indexer's keys: FP16)
    int drafts = kDraftsPerStep, drafts_ram = kRamDraftsPerStep;   // (drafts_ram: with experts in RAM)
    int64_t draft_vocab = 0;                                       // (--draft-vocab: the whole vocabulary)
    float spec_min_p = kDraftMinP;
    lamina::program::GenModeArgs gen;
    lamina::program::SplitArgs split;
    lamina::program::DraftArgs draft;
    int prefill = kPrefillRows, prefill_ram = kPrefillRamRows, prefill_experts = kPrefillExpertRows;
    bool expert_split = false;           // (--expert-split: the experts over the GPUs in place of the layers)
    bool serve = false, graphs = true;   // (--no-graph: windows launched eagerly)
    bool vision = false;                 // (--vision: GENI requests' pictures)
    lamina::core::CacheOptions copt;
};

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = kCheckpointCells;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (o.split.parse(a, next) || o.gen.parse(a, next) || o.draft.parse(a, next)) {
        } else if (a == "--prefill") {   // (auto: the default)
            const std::string v = next();
            const bool fixed = v != "auto";
            o.prefill = fixed ? std::max(0, std::atoi(v.c_str())) : kPrefillRows;
            o.prefill_ram = fixed ? o.prefill : kPrefillRamRows;
            o.prefill_experts = fixed ? o.prefill : kPrefillExpertRows;
        } else if (a == "--expert-split") {
            o.expert_split = std::atoi(next()) != 0;
        } else if (a == "--drafts-per-step") {
            o.drafts = o.drafts_ram = std::clamp(std::atoi(next()), 0, kMaxT - 1);
        } else if (a == "--draft-vocab") o.draft_vocab = std::max(0, std::atoi(next()));
        else if (a == "--spec-min-p") o.spec_min_p = std::clamp((float) std::atof(next()), 0.f, 1.f);
        else if (lamina::is_drafter_flag(a, i + 1 < argc ? argv[i + 1] : "")) {
            o.drafter_flag = a;
            o.drafter = next();
        } else if (a == "--serve") o.serve = true;
        else if (a == "--vision") o.vision = true;
        else if (a == "--kv") o.kv = next();
        else if (a == "--no-graph") o.graphs = false;
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else {
            std::fprintf(stderr, "lamina: Mistral 5 Nano's path does not take %s\n", a.c_str());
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
                lamina::drafter_mismatch(o.drafter_flag, o.drafter, lamina::DrafterKind::NemoChonkMtp, "Mistral 5 Nano",
                                         "its MTP head (the model file's block, or unsloth's mtp-*.gguf)");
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
    Placement where = o.split.placement(o.expert_split ? o.prefill_experts : o.prefill, o.prefill_ram);
    where.expert_split = o.expert_split;
    CK(cudaSetDevice(where.devs[0]));
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (where.devs.size() > 1 && !where.expert_split) lamina::core::PeerLinks::get().check(where.devs);
    std::string err;
    Model m;
    m.kv_q8 = o.kv == "q8_0";
    if (!load(o.model, m, where, MtpSource{o.drafts > 0, o.drafter}, err)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (size_t s = 0; s < m.stages.dev.size(); ++s) reserve.push_back(where.reserve[s]);
    Engine E;
    if (m.mtp.on()) E.drafts = m.experts_in_ram() ? o.drafts_ram : o.drafts;
    E.spec_min_p = o.spec_min_p;
    E.vision = o.vision || !o.gen.emb.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr, "lamina: the model's vocabulary has no %.*s token, so --vision has no cells to fill\n",
                     (int) kImagePad.size(), kImagePad.data());
        return 2;
    }
    E.ram_opt = o.split.ram;
    E.init(m, std::min<int64_t>(o.split.max_ctx, m.g.n_ctx), m.chunk, reserve);
    if (E.mtp()) E.draft_vocab(o.draft_vocab);
    E.use_graphs = o.graphs;
    lamina::core::GpuClocks clocks;
    o.split.add_clocks(clocks, m.devs());
    if (o.serve) {
        lamina::core::WarmUp warm;
        o.split.add_warm_up(warm, m.devs(), clocks);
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

}   // namespace

}   // namespace lamina::nemochonk

int lamina::nemochonk::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::nemochonk::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
