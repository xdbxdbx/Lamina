// tests/core/nemochonk_file_check_test.cpp - NemoChonk's file check (nemochonk_file_problem: the engine's load and
// lamina check) on synthetic GGUFs, no model and no GPU: a small file of a dense layer, an attention layer, a
// DeltaProduct layer and the MTP block at the sizes the path's kernels are built for passes, with MXFP4 or Q8_0
// experts (the unread MTP block's of any format), an F32 matrix on the products (unsloth's indexer projections);
// refused, naming what: BF16 experts, a missing tensor, attention heads of another width (the kernels' limit), a
// convolution of another width (llama.cpp's checks), an MTP block without attention. The geometry
// (lamina/nemochonk/geometry.hpp) and the split's facts (lamina/nemochonk/split.hpp): a cell's bytes, a DeltaProduct
// layer's state, the indexer's score rows.
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/split.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace nc = lamina::nemochonk;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path =
            fs::temp_directory_path() / ("lamina-nemochonk-file-check-test-" +
                                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

/// Three trunk layers and the MTP block: a dense layer, an attention layer and a DeltaProduct layer with experts,
/// then the MTP block (attention and experts); the kernels' head widths, the rest small
struct Dims {
    uint64_t embd = 256, heads = 2, head_dim = 256, idx_heads = 2, idx_dim = 128, ssm_heads = 2, conv = 4;
    uint64_t ff = 64, experts = 4, top_k = 2, ff_exp = 64, latent = 256, vocab = 8;
    bool mtp_attention = true;
};

std::vector<fixture::Kv> metadata(const Dims& d) {
    using namespace fixture;
    const std::string p = "nemochonk.";
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < d.vocab; ++i) tokens.push_back("t" + std::to_string(i));
    return {str("general.architecture", "nemochonk"),
            u32(p + "block_count", 4),
            u32(p + "nextn_predict_layers", 1),
            u32(p + "embedding_length", d.embd),
            u32(p + "context_length", 4096),
            f32(p + "attention.layer_norm_rms_epsilon", 1e-5f),
            f32(p + "attention.layer_norm_epsilon", 1e-6f),
            u32(p + "attention.head_count", d.heads),
            u32(p + "attention.key_length", d.head_dim),
            u32(p + "attention.value_length", d.head_dim),
            u32(p + "attention.indexer.head_count", d.idx_heads),
            u32(p + "attention.indexer.key_length", d.idx_dim),
            u32(p + "attention.indexer.top_k", 64),
            u32s(p + "attention.head_count_kv", {0, 1, 0, d.mtp_attention ? 1u : 0u}),
            u32(p + "ssm.group_count", d.ssm_heads),
            u32(p + "ssm.time_step_rank", d.ssm_heads),
            u32(p + "ssm.state_size", 128),
            u32(p + "ssm.inner_size", 64 * d.ssm_heads),
            u32(p + "ssm.conv_kernel", d.conv),
            u32(p + "hyper_connection.count", 3),
            u32s(p + "feed_forward_length", {d.ff, 0, 0, 0}),
            u32s(p + "expert_feed_forward_length", {0, d.ff_exp, d.ff_exp, d.ff_exp}),
            u32(p + "expert_count", d.experts),
            u32(p + "expert_used_count", d.top_k),
            u32(p + "expert_shared_count", 1),
            u32(p + "moe_latent_size", d.latent),
            f32(p + "expert_weights_scale", 2.5f),
            u32(p + "expert_gating_func", 2),
            u32(p + "expert_weights_norm", 1),
            str(p + "router_bias_space", "score"),
            str_array("tokenizer.ggml.tokens", tokens)};
}

/// How a file's tensors are written: the matrices' and the experts' formats (the MTP block's experts' apart), a matrix
/// written F32 (none: ""), a tensor left out (none: "")
struct Formats {
    uint32_t mat = lamina::GgmlType::Q8_0, exps = lamina::GgmlType::MXFP4, mtp_exps = lamina::GgmlType::MXFP4;
    std::string f32_matrix, missing;
};

/// The tensors the geometry names: 2-D ones (but the router, the conv's taps and the hyper-connections' weights)
/// `f.mat`, the experts `f.exps`, the rest F32
std::vector<fixture::Tensor> tensors_of(const nc::Geometry& g, const Formats& f) {
    std::vector<lamina::TensorWant> want = nc::global_tensors(g);
    for (int64_t l = 0; l < g.n_blocks(); ++l)
        for (lamina::TensorWant& w : nc::layer_tensors(g, l))
            want.push_back({"blk." + std::to_string(l) + "." + w.name, w.shape, w.optional});
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 1;
    for (const lamina::TensorWant& w : want) {
        if (w.optional || w.name == f.missing) continue;
        const bool experts = w.name.ends_with("_exps.weight"),
                   floats = w.name.find("ffn_gate_inp") != std::string::npos ||
                            w.name.find("ssm_conv1d") != std::string::npos || w.name.find("hc_") != std::string::npos;
        const uint32_t type = experts                  ? (w.name.starts_with("blk.3.") ? f.mtp_exps : f.exps)
                              : w.name == f.f32_matrix ? (uint32_t) lamina::GgmlType::F32
                              : w.shape.size() == 2 && w.shape[1] > 1 && !floats ? f.mat
                                                                                 : (uint32_t) lamina::GgmlType::F32;
        ts.push_back({w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()), type, seed++});
    }
    return ts;
}

/// A model file of `d` written as `f`, and its geometry; "" or the geometry's problem
std::string write_model(const fs::path& file, const Dims& d, nc::Geometry& g, const Formats& f = {}) {
    const fs::path meta = file.parent_path() / "meta.gguf";
    fixture::write(meta, metadata(d), {});
    if (std::string e = nc::read_geometry(lamina::GgufFile(meta.string()), g); !e.empty()) return e;
    fixture::write(file, metadata(d), tensors_of(g, f));
    return {};
}

/// nemochonk_file_problem on `d` written as `f` ("geometry: ..." where the geometry itself is refused)
std::string problem(const fs::path& dir, const std::string& name, const Dims& d, const Formats& f = {}) {
    const fs::path file = dir / (name + ".gguf");
    nc::Geometry g;
    if (std::string e = write_model(file, d, g, f); !e.empty()) return "geometry: " + e;
    return lamina::core::nemochonk_file_problem(lamina::GgufModel::open(file.string()));
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

}   // namespace

int main() {
    TempDir dir;
    std::printf("NemoChonk's file check\n");
    {
        nc::Geometry g;
        check(write_model(dir.path / "geometry.gguf", Dims{}, g).empty() && g.n_layers == 3 && g.n_mtp == 1 &&
                  g.dense(0) && g.attn(1) && g.moe(1) && !g.attn(2) && g.moe(2) && g.attn(3),
              "the geometry: a dense layer, an attention and a DeltaProduct layer with experts, the MTP block");
        check(nc::cell_bytes(g, false) == (2 * 256 + 128) * 2,
              "a cell: K and V of one head and the indexer's key in FP16");
        check(nc::cell_bytes(g, true) == 2 * (256 + 256 / 32 * 2) + 128 * 2,
              "q8_0: K and V in rows of int8 values and a block's FP16 scale, the indexer's key in FP16");
        const uint64_t channels = 2 * 128 + nc::kHouseholder * (2 * 128 + 2 * 64);
        check(nc::layer_state_bytes(g) == (2 * 128 * 64 + 3 * channels) * 4,
              "a DeltaProduct layer's state: its recurrence and three rows of conv channels in FP32");
        const auto rows = nc::sizes::kMaxT;
        const auto steps = nc::kHouseholder;
        std::vector<float> storage(nc::gdp_window_bytes(g) / sizeof(float));
        const auto w = nc::gdp_window(g, storage.data());
        check(w.q == storage.data() && w.k - w.q == rows * g.ssm_qk() && w.v - w.k == rows * steps * g.ssm_qk() &&
                  w.mix - w.v == rows * steps * g.ssm_inner && w.a - w.mix == rows * g.ssm_channels() &&
                  w.b - w.a == rows * g.ssm_heads &&
                  w.b + rows * steps * g.ssm_heads == storage.data() + storage.size(),
              "verification inputs fill one window without overlap");
        check(nc::layer_context_bytes(g, 1, 1000, false) == 1000 * nc::cell_bytes(g, false) &&
                  nc::layer_context_bytes(g, 2, 1000, false) == nc::layer_state_bytes(g),
              "a layer's context bytes: an attention layer's cells, a DeltaProduct layer's state");
        check(nc::held_score_rows(8) == 8 && nc::held_score_rows(1024) == nc::kScoreRowsMin &&
                  nc::held_score_rows(4096) == 4096 / nc::kScoreParts &&
                  nc::card_cell_bytes(1024) == (uint64_t) nc::kScoreRowsMin * 4,
              "the indexer's score rows: a forward's, a part of a large chunk's");
    }
    check(problem(dir.path, "mxfp4", Dims{}).empty(), "MXFP4 experts, Q8_0 matrices: taken");
    Formats q8;
    q8.exps = lamina::GgmlType::Q8_0;
    check(problem(dir.path, "q8_0", Dims{}, q8).empty(), "Q8_0 experts: taken");
    Formats bf16;
    bf16.exps = lamina::GgmlType::BF16;
    check(has(problem(dir.path, "bf16", Dims{}, bf16), "blk.1: experts of BF16"), "BF16 experts: refused, named");
    Formats mtp_bf16;
    mtp_bf16.mtp_exps = lamina::GgmlType::BF16;
    check(problem(dir.path, "mtp_bf16", Dims{}, mtp_bf16).empty(),
          "BF16 experts in the MTP block alone: taken (unread)");
    Formats f32;
    f32.f32_matrix = "blk.1.attn_q.weight";
    check(problem(dir.path, "f32", Dims{}, f32).empty(), "an F32 matrix on the products: taken");
    Formats gap;
    gap.missing = "blk.2.ssm_beta.weight";
    check(has(problem(dir.path, "gap", Dims{}, gap), "blk.2.ssm_beta.weight"), "a missing tensor: refused, named");
    Dims narrow;
    narrow.head_dim = 128;
    check(has(problem(dir.path, "narrow", narrow), "attention heads other than up to 32 of 256"),
          "attention heads of 128: the kernels' limit");
    Dims conv;
    conv.conv = 3;
    check(has(problem(dir.path, "conv", conv), "geometry: ") && has(problem(dir.path, "conv", conv), "llama.cpp's"),
          "a convolution of 3: llama.cpp's checks");
    Dims plain_mtp;
    plain_mtp.mtp_attention = false;
    check(has(problem(dir.path, "plain_mtp", plain_mtp), "the MTP block is not an attention and MoE layer"),
          "an MTP block without attention: refused");
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
