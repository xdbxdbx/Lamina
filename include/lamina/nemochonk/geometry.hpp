// include/lamina/nemochonk/geometry.hpp - NemoChonk (GGUF architecture nemochonk: Mistral 5 Nano Preview,
// NemoChonk-Nano-95B-A7B): the geometry read from a file's metadata, and its layout table (every tensor by name and
// GGUF shape) checked against the file's directory.
//
// The model as llama.cpp computes it (src/models/nemochonk.cpp): a trunk of `n_layers` layers whose residual is `hc`
// streams (static hyper-connections: a layer reads them through learned weights and an RMS norm, and writes its output
// back through a learned mix of the streams plus a weighted copy of the output).  A layer's mixer is either attention
// (head_count_kv 1: multi-query attention without positions, its keys picked by an indexer once the context passes
// idx_top_k) or a gated DeltaProduct (head_count_kv 0: the gated delta rule run kHouseholder times a token over keys,
// values and betas of their own, the decay at the first step and the query read at the last).  Its FFN is a dense
// MLP, a latent MoE (512 experts read a latent of the streams as they were before the mixer; a shared expert reads
// them after it) or nothing.  Every MLP's activation is relu(c tanh(x / c))^2.  One MTP block may follow the trunk
// (an attention and MoE layer on one stream), in the model's file or in a file of its own (unsloth's mtp-*.gguf).
// Header-only and GPU-free: the engine path, the tools and the tests share it.
#pragma once

#include "lamina/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lamina::nemochonk {

inline constexpr const char* kArch = "nemochonk";
/// The DeltaProduct's steps a token (llama.cpp's ssm_householder_count: the checkpoint's constant, not in the file)
inline constexpr int64_t kHouseholder = 3;
/// The MLPs' activation relu(kReluClamp tanh(x / kReluClamp))^2 (llama.cpp's relu_clamp, not in the file)
inline constexpr float kReluClamp = 16.0f;
/// The GDP's q and k L2 norm's epsilon (llama.cpp's build_gdn_l2_norm argument)
inline constexpr float kL2Eps = 1e-6f;
/// The MTP block's drafts a step by default (--drafts-per-step: 2 was the fastest, thinking and editing alike)
inline constexpr int kDraftsPerStep = 2;
inline constexpr int kRamDraftsPerStep = 1;   // with experts in RAM: a draft's rows use others of them

struct Geometry {
    int64_t n_layers = 0;   ///< the trunk (block_count - nextn_predict_layers)
    int64_t n_mtp = 0;      ///< nextn_predict_layers: the MTP block after the trunk (0 or 1)
    int64_t n_embd = 0;     ///< embedding_length (3,072)
    int64_t n_vocab = 0;    ///< the length of tokenizer.ggml.tokens
    int64_t n_ctx = 0;      ///< context_length: the trained context
    float eps = 1e-5f;      ///< attention.layer_norm_rms_epsilon: every RMS norm
    float eps_ln = 1e-6f;   ///< attention.layer_norm_epsilon: the indexer's layer norms

    // attention (multi-query, no positions)
    int64_t n_head = 0;               ///< attention.head_count (16)
    int64_t head_dim = 0;             ///< attention.key_length = value_length (256)
    std::vector<int64_t> n_head_kv;   ///< attention.head_count_kv per layer of block_count: 1 attention, 0 GDP
    int64_t idx_heads = 0;            ///< attention.indexer.head_count (4)
    int64_t idx_dim = 0;              ///< attention.indexer.key_length (128)
    int64_t idx_top_k = 0;            ///< attention.indexer.top_k (2,048): the cells a query attends at most

    // the gated DeltaProduct
    int64_t ssm_heads = 0;   ///< ssm.group_count = ssm.time_step_rank (24)
    int64_t ssm_state = 0;   ///< ssm.state_size (128): a head's q and k
    int64_t ssm_inner = 0;   ///< ssm.inner_size (1,536): the heads' values together
    int64_t ssm_conv = 0;    ///< ssm.conv_kernel (4)
    float decay_min = 0.f;   ///< ssm.decay_min (< 0: the log decay clamped to [decay_min, 0]; 0: none)

    int64_t hc = 0;   ///< hyper_connection.count (3 streams)

    // FFN
    std::vector<int64_t> n_ff;       ///< feed_forward_length per layer: the dense MLP's width (0: none)
    std::vector<int64_t> n_ff_exp;   ///< expert_feed_forward_length per layer: an expert's width (0: no MoE)
    int64_t n_expert = 0;            ///< expert_count (512)
    int64_t top_k = 0;               ///< expert_used_count (10)
    int64_t n_latent = 0;            ///< moe_latent_size (768): the routed experts' input and output width
    float w_scale = 1.f;             ///< expert_weights_scale (3.16)
    bool w_norm = false;             ///< expert_weights_norm
    bool bias_on_logits = false;     ///< router_bias_space "logit": the selection bias added to the logits, not the
                                     ///< sigmoid's scores ("score")

    int64_t n_blocks() const { return n_layers + n_mtp; }
    bool attn(int64_t l) const { return n_head_kv[(size_t) l] != 0; }
    bool moe(int64_t l) const { return n_ff_exp[(size_t) l] != 0; }
    bool dense(int64_t l) const { return !moe(l) && n_ff[(size_t) l] != 0; }
    bool has_ffn(int64_t l) const { return moe(l) || dense(l); }
    int64_t ssm_v() const { return ssm_heads ? ssm_inner / ssm_heads : 0; }   ///< a GDP head's values (64)
    int64_t ssm_qk() const { return ssm_heads * ssm_state; }                  ///< the q (and one step's k) width
    /// the GDP's conv channels: q, then kHouseholder steps' k, then their v
    int64_t ssm_channels() const { return ssm_qk() + kHouseholder * (ssm_qk() + ssm_inner); }
    int64_t q_width() const { return n_head * head_dim; }
};

/// Fills `g` from the metadata shard; "" or the first problem.  The checks are llama.cpp's (load_arch_hparams): the
/// shapes its graph takes, else the file is refused.
inline std::string read_geometry(const GgufFile& f, Geometry& g) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->s != kArch) return "not a NemoChonk model";
    g = Geometry{};
    const std::string p = std::string(kArch) + ".";
    MetaNumbers M{f, p, {}};
    std::string& err = M.err;
    int64_t block_count = 0, n_shared = 0, gating = 0, dt_rank = 0, kv_len = 0, v_len = 0;
    M.i64("block_count", block_count);
    M.i64("nextn_predict_layers", g.n_mtp, false);
    M.i64("embedding_length", g.n_embd);
    M.i64("context_length", g.n_ctx);
    M.real("attention.layer_norm_rms_epsilon", g.eps);
    M.real("attention.layer_norm_epsilon", g.eps_ln);
    M.i64("attention.head_count", g.n_head);
    M.i64("attention.key_length", kv_len);
    M.i64("attention.value_length", v_len);
    M.i64("attention.indexer.head_count", g.idx_heads);
    M.i64("attention.indexer.key_length", g.idx_dim);
    M.i64("attention.indexer.top_k", g.idx_top_k);
    M.i64("ssm.group_count", g.ssm_heads);
    M.i64("ssm.time_step_rank", dt_rank);
    M.i64("ssm.state_size", g.ssm_state);
    M.i64("ssm.inner_size", g.ssm_inner);
    M.i64("ssm.conv_kernel", g.ssm_conv);
    M.real("ssm.decay_min", g.decay_min, false);
    M.i64("hyper_connection.count", g.hc);
    M.i64("expert_count", g.n_expert);
    M.i64("expert_used_count", g.top_k);
    M.i64("expert_shared_count", n_shared);
    M.i64("moe_latent_size", g.n_latent);
    M.real("expert_weights_scale", g.w_scale);
    M.i64("expert_gating_func", gating);
    if (const MetaValue* v = M.num("expert_weights_norm", true)) g.w_norm = v->u != 0;
    if (!err.empty()) return err;
    const MetaValue* space = f.get(p + "router_bias_space");
    if (!space || (space->s != "score" && space->s != "logit"))
        return p + "router_bias_space is missing, or neither score nor logit";
    g.bias_on_logits = space->s == "logit";
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens"); v && v->type == MetaType::ARRAY)
        g.n_vocab = (int64_t) v->count;

    auto bad = [&](const std::string& what) { return f.path() + ": " + what; };
    g.n_layers = block_count - g.n_mtp;
    if (g.n_layers <= 0 || g.n_mtp < 0 || g.n_mtp > 1) return bad("block_count / nextn_predict_layers out of range");
    const size_t nb = (size_t) block_count;
    std::vector<uint64_t> kv, ff, ffx;
    for (auto [key, out] : {std::pair{"attention.head_count_kv", &kv}, std::pair{"feed_forward_length", &ff},
                            std::pair{"expert_feed_forward_length", &ffx}})
        if (std::string e = f.numbers_or_one(p + key, nb, *out); !e.empty()) return bad(e);
    for (size_t l = 0; l < nb; ++l) {
        g.n_head_kv.push_back((int64_t) kv[l]);
        g.n_ff.push_back((int64_t) ff[l]);
        g.n_ff_exp.push_back((int64_t) ffx[l]);
    }
    g.head_dim = kv_len;
    if (g.n_embd <= 0 || g.n_embd % 256 || g.n_head <= 0 || kv_len <= 0 || kv_len != v_len || g.idx_heads <= 0 ||
        g.idx_dim <= 0 || g.idx_top_k <= 0 || g.n_vocab <= 0 || g.n_ctx <= 0)
        return bad("a geometry key is zero or out of range");
    // llama.cpp's own checks (load_arch_hparams): the shapes its graph is written for
    if (g.ssm_state != 128 || dt_rank != g.ssm_heads || g.ssm_heads <= 0 || g.ssm_heads > 256 ||
        g.ssm_inner != 64 * g.ssm_heads || g.ssm_conv != 4 || g.hc != 3 || gating != 2 || n_shared != 1)
        return bad("an unsupported NemoChonk configuration (llama.cpp's checks)");
    if (g.decay_min > 0.f) return bad("ssm.decay_min is positive");
    bool any_moe = false;
    for (int64_t l = 0; l < block_count; ++l) {
        const std::string at = "layer " + std::to_string(l) + ": ";
        if (g.n_head_kv[(size_t) l] > 1) return bad(at + "attention.head_count_kv above 1 (multi-query attention)");
        if (g.n_ff[(size_t) l] < 0 || g.n_ff_exp[(size_t) l] < 0) return bad(at + "a negative FFN width");
        if (l >= g.n_layers && (!g.attn(l) || !g.moe(l) || g.n_ff[(size_t) l] != 0))
            return bad(at + "the MTP block is not an attention and MoE layer");
        any_moe = any_moe || g.moe(l);
    }
    if (any_moe && (g.n_expert <= 0 || g.top_k <= 0 || g.top_k > g.n_expert || g.n_latent <= 0 || g.n_latent % 256))
        return bad("the experts' keys are zero or out of range");
    return {};
}

/// The MTP block of a file of its own (`head`: unsloth's mtp-*.gguf, its geometry the model's with the block) after
/// the trunk of `g`, which has none: g takes the block's facts; "" or why the head is another model's
inline std::string join_mtp_head(Geometry& g, const Geometry& head) {
    const auto same = [&](int64_t Geometry::* k) { return g.*k == head.*k; };
    for (int64_t Geometry::* k : {&Geometry::n_layers, &Geometry::n_embd, &Geometry::n_vocab, &Geometry::n_head,
                                  &Geometry::head_dim, &Geometry::idx_heads, &Geometry::idx_dim, &Geometry::idx_top_k,
                                  &Geometry::n_expert, &Geometry::top_k, &Geometry::n_latent})
        if (!same(k)) return "its geometry is another model's";
    if (head.n_mtp != 1 || g.n_mtp != 0 || g.eps != head.eps || g.eps_ln != head.eps_ln || g.w_scale != head.w_scale ||
        g.w_norm != head.w_norm || g.bias_on_logits != head.bias_on_logits)
        return "its geometry is another model's";
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (g.n_head_kv[(size_t) l] != head.n_head_kv[(size_t) l] ||
            g.n_ff_exp[(size_t) l] != head.n_ff_exp[(size_t) l])
            return "its layers are another model's";
    const size_t b = (size_t) g.n_layers;
    g.n_mtp = 1;
    g.n_head_kv.push_back(head.n_head_kv[b]);
    g.n_ff.push_back(head.n_ff[b]);
    g.n_ff_exp.push_back(head.n_ff_exp[b]);
    return {};
}

using lamina::TensorWant;

/// Every tensor of block l (a trunk layer, or the MTP block at l >= n_layers): GGUF names (blk.N.<suffix>), GGUF
/// shapes.  `pre_exp` false: the MTP block's ffn_pre_exp_norm is optional (llama.cpp's TENSOR_NOT_REQUIRED there).
inline std::vector<TensorWant> layer_tensors(const Geometry& g, int64_t l) {
    const int64_t N = g.n_embd, hc = g.hc;
    const bool mtp = l >= g.n_layers;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape, bool optional = false) {
        t.push_back({s, std::move(shape), optional});
    };
    add("attn_norm.weight", {N});
    if (mtp) {
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    } else {
        add("hc_attn_read.weight", {hc});
        add("hc_attn_write.weight", {hc});
        add("hc_attn_mix.weight", {hc, hc});
    }
    if (g.attn(l)) {
        add("attn_q.weight", {N, g.q_width()});
        add("attn_k.weight", {N, g.head_dim});
        add("attn_v.weight", {N, g.head_dim});
        add("attn_output.weight", {g.q_width(), N});
        add("indexer.q_norm.weight", {N});
        add("indexer.q_norm.bias", {N});
        add("indexer.k_norm.weight", {g.idx_dim});
        add("indexer.k_norm.bias", {g.idx_dim});
        add("indexer.attn_q_b.weight", {N, g.idx_dim * g.idx_heads});
        add("indexer.attn_k.weight", {N, g.idx_dim});
        add("indexer.proj.weight", {N, g.idx_heads});
    } else {
        const int64_t h = g.ssm_heads, d = g.ssm_qk(), v = g.ssm_inner, r = kHouseholder;
        add("attn_q.weight", {N, d});
        add("attn_k.weight", {N, d * r});
        add("attn_v.weight", {N, v * r});
        add("attn_output.weight", {v, N});
        add("attn_gate.weight", {N, v});
        add("ssm_conv1d.weight", {g.ssm_conv, g.ssm_channels()});
        add("ssm_alpha.weight", {N, h});
        add("ssm_beta.weight", {N, h * r});
        add("ssm_a.weight", {h});
        add("ssm_dt.bias", {h});
        add("ssm_norm.weight", {v});
    }
    if (!g.has_ffn(l)) return t;
    add("ffn_norm.weight", {N});
    if (!mtp) {
        add("hc_ffn_read.weight", {hc});
        add("hc_ffn_write.weight", {hc});
        add("hc_ffn_mix.weight", {hc, hc});
    }
    if (g.dense(l)) {
        add("ffn_up.weight", {N, g.n_ff[(size_t) l]});
        add("ffn_down.weight", {g.n_ff[(size_t) l], N});
        return t;
    }
    const int64_t L = g.n_latent, F = g.n_ff_exp[(size_t) l], E = g.n_expert;
    if (!mtp) add("hc_moe_read.weight", {hc});
    add("ffn_pre_exp_norm.weight", {N}, mtp);
    add("ffn_gate_inp.weight", {N, E});
    add("exp_probs_b.bias", {E});
    add("ffn_latent_down.weight", {N, L});
    add("ffn_latent_up.weight", {L, N});
    add("ffn_routed_norm.weight", {L});
    add("ffn_up_exps.weight", {L, F, E});
    add("ffn_down_exps.weight", {F, L, E});
    add("ffn_up_shexp.weight", {N, F});
    add("ffn_down_shexp.weight", {F, N});
    return t;
}

inline std::vector<TensorWant> global_tensors(const Geometry& g) {
    return {{"token_embd.weight", {g.n_embd, g.n_vocab}},
            {"output.weight", {g.n_embd, g.n_vocab}},
            {"output_norm.weight", {g.n_embd}},
            {"hc_head_read.weight", {g.hc}}};
}

/// Every table entry present with its shape, inside its file, of a type with a known block size, and no tensor the
/// table does not name; `checked` counts them.  The trunk's file holds the globals and the trunk (and the MTP block
/// where it has one).
inline std::string check_layout(const GgufModel& m, const Geometry& g, size_t* checked = nullptr) {
    std::vector<TensorWant> want = global_tensors(g);
    for (int64_t l = 0; l < g.n_blocks(); ++l)
        for (TensorWant& w : layer_tensors(g, l))
            want.push_back({"blk." + std::to_string(l) + "." + w.name, w.shape, w.optional});
    return check_tensor_table(m, want, "NemoChonk's layout", true, checked);
}

/// An MTP head's file (g: the geometry join_mtp_head gave): the block's tensors, and the copies of the embedding and
/// the head it may hold (the trunk's are read)
inline std::string check_mtp_head_layout(const GgufModel& m, const Geometry& g) {
    std::vector<TensorWant> want;
    for (const TensorWant& w : global_tensors(g))
        if (w.name == "token_embd.weight" || w.name == "output.weight") want.push_back({w.name, w.shape, true});
    for (TensorWant& w : layer_tensors(g, g.n_layers))
        want.push_back({"blk." + std::to_string(g.n_layers) + "." + w.name, w.shape, w.optional});
    return check_tensor_table(m, want, "NemoChonk's MTP head", true);
}

}   // namespace lamina::nemochonk
