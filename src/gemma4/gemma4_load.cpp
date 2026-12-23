// src/gemma4/gemma4_load.cpp - Gemma 4's model and drafter read from their files (gemma4_model.hpp): the layer split's
// plan, every matrix in VRAM in its GGUF blocks (a layer's on its stage's GPU), the norms as floats, the 26B-A4B's
// experts as native blobs; E2B's and E4B's per-layer inputs' table in pinned RAM.
#include "gemma4_engine.hpp"
#include "gemma4_model.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/card_loader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/gemma4/chat_tags.hpp"
#include "lamina/gemma4/split.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace lamina::gemma4 {

using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

namespace {

constexpr int kReadAheadThreads = 8;   // the file's reads in flight (GgufLoader::read_ahead)
constexpr size_t kExpertAlign = 256;   // an expert blob's alignment

constexpr const char* kWeights = "Gemma 4's weights";   // (the uploads' errors name them)

/// The layer split's loader with this path's one-value tensors
struct Loader : lamina::core::CardLoader {
    using CardLoader::CardLoader;
    /// A one-value tensor's value on the host (layer_output_scale), 1 where the file has none
    float scalar(const std::string& name) const {
        if (!has(name)) return 1.f;
        const std::vector<float> v = floats(name);
        return v.empty() ? 1.f : v[0];
    }
};

/// The attention part both files share: a layer's heads, its RoPE, its norms and the query and output projections
void attention(Loader& L, const Heads& h, int64_t l, Layer& y) {
    const std::string p = lamina::block_prefix(l);
    y.full = h.full(l);
    y.hd = (int) h.head_dim(l);
    y.n_head = (int) h.n_head;
    y.n_kv = (int) h.kv_heads(l);
    y.n_rot = (int) h.n_rot(l);
    y.theta_scale = std::pow((float) h.rope_base(l), -2.0f / (float) y.n_rot);
    y.attn_norm = L.vec(p + "attn_norm.weight");
    y.q_norm = L.vec(p + "attn_q_norm.weight");
    y.post_attn = L.vec(p + "post_attention_norm.weight");
    y.ffn_norm = L.vec(p + "ffn_norm.weight");
    y.post_ffw = L.vec(p + "post_ffw_norm.weight");
    y.out_scale = L.scalar(p + "layer_output_scale.weight");
    y.wq = L.mat(p + "attn_q.weight");
    y.wo = L.mat(p + "attn_output.weight");
    y.gate = L.mat(p + "ffn_gate.weight");
    y.up = L.mat(p + "ffn_up.weight");
    y.down = L.mat(p + "ffn_down.weight");
}

/// The 26B-A4B's routed experts of layer l as native blobs [gate | up | down] (the fused gate/up tensor's rows are the
/// gate's, then the up's), on the current device and, those the plan leaves there, in `ram` (CardLoader::
/// expert_blobs); the router and its norms
bool experts(Loader& L, const Geometry& g, int64_t l, Layer& y, lamina::core::Mapped<uint8_t>& ram, std::string& err) {
    const std::string p = lamina::block_prefix(l);
    y.router = L.vec(p + "ffn_gate_inp.weight");
    y.router_scale = L.vec(p + "ffn_gate_inp.scale");
    y.pre_ffw2 = L.vec(p + "pre_ffw_norm_2.weight");
    y.post_ffw1 = L.vec(p + "post_ffw_norm_1.weight");
    y.post_ffw2 = L.vec(p + "post_ffw_norm_2.weight");
    if (L.has(p + "ffn_down_exps.scale")) y.down_scale = L.vec(p + "ffn_down_exps.scale");
    const lamina::TensorInfo* tg = L.find(p + "ffn_gate_up_exps.weight");
    const lamina::TensorInfo* td = L.find(p + "ffn_down_exps.weight");
    y.gl = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff_exp);
    y.gl.act = lamina::kernels::ExpertAct::gelu;
    y.ex.stride = lamina::core::expert_stride(y.gl.gu_type, y.gl.d_type, y.gl.bytes, kExpertAlign);
    y.ex.n = (int) g.n_expert;
    return L.expert_blobs(p + "ffn_gate_up_exps.weight", y.gl.down_off, p + "ffn_down_exps.weight",
                          y.gl.bytes - y.gl.down_off, y.ex, ram, "Gemma 4's experts", err);
}

/// E2B's and E4B's per-layer inputs' table in pinned RAM the GPU maps: a forward reads a row a token (5-6 KiB) across
/// the bus, and the 1.3-1.6 GiB stay off the card, as llama.cpp keeps them; false where the host does not pin that
/// much (WSL2's budget), the table then the card's
bool ple_table(Loader& L, Model& m) {
    const lamina::TensorInfo* t = nullptr;
    const uint8_t* src = L.host("per_layer_token_embd.weight", &t);
    const size_t bytes = lamina::tensor_payload_bytes(*t);
    if (!m.ple_host.alloc(bytes, cudaHostAllocMapped | cudaHostAllocPortable)) {
        std::fprintf(stderr, "lamina: %.2f GiB of pinned RAM refused: the per-layer inputs' table in VRAM\n",
                     (double) bytes / (double) lamina::kGiB);
        return false;
    }
    std::memcpy(m.ple_host.h, src, bytes);
    m.ple.d = m.ple_host.d;
    m.ple.type = (int) t->type;
    m.ple.n_in = (int) t->shape[0];
    m.ple.n_out = (int) t->shape[1];
    return true;
}

/// The plan's bytes (RamSplit): each layer's weights, routed experts and cells (a full layer's a cell, a window
/// layer's its ring), the last GPU's (the embedding and what a split's takes for the first card, the final norm, the
/// logits, the drafter), each GPU's free VRAM less its reserve, the engine's buffers there at a context
/// (Engine::card_bytes at a prompt chunk of `chunk` rows)
RamSplit split_bytes(const lamina::GgufModel& gm, const Model& m, const Placement& where, int chunk,
                     const std::vector<int>& devs, uint64_t draft_bytes) {
    const Geometry& g = m.g;
    const size_t nl = (size_t) g.n_layers;
    RamSplit b;
    b.weights.assign(nl, 0);
    b.per_cell.assign(nl, 0);
    b.experts.assign(nl, 0);
    b.n_expert = std::max<int64_t>(1, g.n_expert);
    b.last = draft_bytes + (uint64_t) kMaxT * g.n_vocab * sizeof(float);   // (the logits too)
    bool floats = false, bf16_experts = false;   // (as init finds them: the router is read as floats)
    for (size_t si = 0; si < gm.size(); ++si)
        for (const lamina::TensorInfo& t : gm.shard(si).tensors()) {
            const uint64_t n = lamina::tensor_payload_bytes(t);
            const bool f16 = t.type == lamina::GgmlType::F16 || t.type == lamina::GgmlType::BF16,
                       exps = t.name.find("_exps") != std::string::npos,
                       router = t.name.find("ffn_gate_inp") != std::string::npos;
            floats = floats || (f16 && t.shape.size() == 2 && !exps && !router);
            bf16_experts = bf16_experts || (t.type == lamina::GgmlType::BF16 && exps);
            if (const int64_t l = lamina::block_layer(t.name); l >= 0 && l < (int64_t) nl) {
                b.weights[(size_t) l] += n;
                if (t.name.ends_with("_exps.weight")) b.experts[(size_t) l] += n;
            } else b.last += n;
        }
    for (size_t l = 0; l < nl; ++l)
        (g.full((int64_t) l) ? b.per_cell : b.weights)[l] += cell_bytes(g, (int64_t) l, m.kv_q8);
    const int rows = std::max(kMaxT, chunk);
    if (devs.size() > 1) b.last += split_embed_bytes(g, rows);
    b.stream = where.ram_stream && !bf16_experts;   // (experts_gemm reads the host's bounds)
    b.buffers = [&m, rows, floats, bf16_experts](int64_t cells) {
        return Engine::card_bytes(m, rows, cells, floats, bf16_experts);
    };
    for (size_t i = 0; i < devs.size(); ++i) {
        CK(cudaSetDevice(devs[i]));
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        b.room.push_back(fr > where.reserve[i] ? fr - where.reserve[i] : 0);
    }
    CK(cudaSetDevice(devs[0]));
    return b;
}

/// The layer split (m.stage_dev, m.stage_end) by `where`: its layer counts, else the fewest of its GPUs that hold the
/// model, each its share by its room (split_stages) at where.ctx's cells (kPlanCells where it names none).  Where they
/// do not hold the 26B-A4B so, some of each layer's experts stay in RAM (RamSplit::fill_ram), room kept for prompt
/// chunks of where.ram_chunk rows (m.chunk: the rows planned with).  E2B and E4B stay on one GPU (one_card), as a dense
/// model on one GPU: the context what the card holds.
bool plan_stages(const lamina::GgufModel& gm, Model& m, const Placement& where, uint64_t draft_bytes,
                 std::string& err) {
    const Geometry& g = m.g;
    const int nl = (int) g.n_layers;
    const std::vector<int> devs = where.devs.empty() ? std::vector<int>{Loader::current_device()} : where.devs;
    if (one_card(g) && !where.split.empty()) {
        err = kOneCardSplit;
        return false;
    }
    m.stage_dev = {devs[0]};
    m.stage_end = {nl};
    m.chunk = where.chunk;
    m.layers.resize((size_t) nl);
    for (Layer& y : m.layers) y.ex.on_card = (int) g.n_expert;
    if (one_card(g) || (devs.size() == 1 && !g.moe())) return true;
    std::vector<int> fixed;   // --layer-split's stages
    if (!where.split.empty()) {
        fixed = counted_stages(where.split, devs.size(), nl, last_card_from(g, draft_bytes > 0), err);
        if (fixed.empty()) return false;
    }
    const int64_t cells = where.ctx > 0 ? where.ctx : std::min<int64_t>(g.n_ctx, kPlanCells);
    const auto plan = [&](int chunk) {
        RamSplit b = split_bytes(gm, m, where, chunk, devs, draft_bytes);
        b.last_from = last_card_from(g, draft_bytes > 0);
        b.fill_ram(fixed, cells);
        return b;
    };
    RamSplit b = plan(where.chunk);
    if (!b.held.empty() && where.ram_chunk > where.chunk) b = plan(m.chunk = where.ram_chunk);
    for (int l = 0; l < nl; ++l) m.layers[(size_t) l].ex.on_card -= (int) b.in_ram((size_t) l);
    std::vector<int> ends = b.ends_at(fixed, cells);
    if (ends.empty()) ends = fixed;   // (--layer-split's: the start says what it lacks)
    if (ends.empty() && devs.size() > 1) {
        err = "the GPUs do not hold the model at a context of " + std::to_string(cells) +
              " cells: --max-context sets a shorter one, --layer-split the layers each takes, or another GPU";
        return false;
    }
    if (ends.empty()) ends = {nl};   // (one GPU: the context what it holds)
    m.stage_dev.assign(devs.begin(), devs.begin() + (std::ptrdiff_t) ends.size());
    m.stage_end = ends;
    for (size_t i = ends.size(); i < devs.size(); ++i) lamina::core::gpu_reset_unused(devs[i]);   // (the plan's query)
    CK(cudaSetDevice(devs[0]));
    return true;
}

/// The tokens an answer ends with: the file's end ids, <eos>, <turn|>, and <|tool_response> (a turn that calls a tool
/// ends there, the tool's answer coming in its place)
std::vector<int32_t> end_ids(const lamina::GgufFile& f) {
    std::set<int32_t> ids;
    for (const int64_t id : f.end_ids()) ids.insert((int32_t) id);
    for (const std::string_view text : kReplyEnds)
        if (const int64_t id = f.token_id(std::string(text)); id >= 0) ids.insert((int32_t) id);
    return {ids.begin(), ids.end()};
}

}   // namespace

bool load(const std::string& path, Model& m, const Placement& where, uint64_t draft_bytes, std::string& err) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *m.file;
    if (err = lamina::core::gemma4_file_problem(gm); !err.empty()) return false;
    if (err = read_geometry(gm.meta(), m.g); !err.empty()) return false;
    if (!plan_stages(gm, m, where, draft_bytes, err)) return false;
    const Geometry& g = m.g;
    const int S = (int) m.stage_dev.size();
    Loader L(gm, m.weights);
    if (!L.read_ahead([](const std::string& n) { return n.find("_exps.weight") == std::string::npos; },
                      kReadAheadThreads, false, err))
        return false;
    std::vector<uint64_t> stage_bytes((size_t) S, 0);
    m.layers.resize((size_t) g.n_layers);
    for (int s = 0; s < S; ++s) {   // each stage's layers on its GPU, the last's the embedding and the final norm
        CK(cudaSetDevice(m.stage_dev[(size_t) s]));
        const uint64_t before = L.bytes;
        const float* rope_ff = L.vec("rope_freqs.weight");
        if (s == 0 && g.n_ple > 0) {
            if (!ple_table(L, m)) m.ple = L.mat("per_layer_token_embd.weight");
            m.ple_row = K::iq_row_bytes(m.ple.type, g.n_ple * g.n_layers);
            m.ple_model = L.mat("per_layer_model_proj.weight");
            m.ple_model_norm = L.vec("per_layer_proj_norm.weight");
        }
        for (int64_t l = m.stage_begin(s); l < m.stage_end[(size_t) s]; ++l) {
            Layer& y = m.layers[(size_t) l];
            const std::string p = lamina::block_prefix(l);
            attention(L, g, l, y);
            if (y.full) y.rope_ff = rope_ff;
            y.kv_layer = (int) g.kv_layer(l);
            if (y.kv_layer == l) {
                y.k_norm = L.vec(p + "attn_k_norm.weight");
                y.wk = L.mat(p + "attn_k.weight");
                if (L.has(p + "attn_v.weight")) y.wv = L.mat(p + "attn_v.weight");
            }
            if (g.n_ple > 0) {
                y.ple_gate = L.mat(p + "inp_gate.weight");
                y.ple_proj = L.mat(p + "proj.weight");
                y.ple_norm = L.vec(p + "post_norm.weight");
            }
        }
        if (s + 1 == S) {
            m.embd = L.mat("token_embd.weight");
            m.embd_row = K::iq_row_bytes(m.embd.type, g.n_embd);
            m.out_norm = L.vec("output_norm.weight");
            m.rope_ff = rope_ff;
        }
        stage_bytes[(size_t) s] += L.bytes - before;
    }
    std::vector<int> last_reader((size_t) g.n_layers);
    for (int l = 0; l < (int) g.n_layers; ++l) last_reader[(size_t) m.layers[(size_t) l].kv_layer] = l;
    for (int l = 0; l < (int) g.n_layers; ++l)
        m.layers[(size_t) l].last_on_cells = last_reader[(size_t) m.layers[(size_t) l].kv_layer] == l;
    if (!L.send(kWeights, err)) return false;
    L.drop_ahead();
    for (int64_t l = 0; g.moe() && l < g.n_layers; ++l) {   // a layer's experts in host memory at a time
        const std::string p = lamina::block_prefix(l);
        const int s = m.stage_of(l);
        CK(cudaSetDevice(m.stage_dev[(size_t) s]));
        const uint64_t before = L.bytes;
        if (!L.read_ahead([&](const std::string& n) { return n.starts_with(p) && n.ends_with("_exps.weight"); },
                          kReadAheadThreads, false, err) ||
            !experts(L, g, l, m.layers[(size_t) l], m.ram_experts.emplace_back(), err) || !L.send(kWeights, err))
            return false;
        stage_bytes[(size_t) s] += L.bytes - before;
        L.drop_ahead();
    }
    CK(cudaSetDevice(m.stage_dev.back()));
    m.end_ids = end_ids(gm.meta());
    m.image_pad = (int32_t) gm.meta().token_id(std::string(kImagePad));
    const auto tag = [&](std::string_view t) { return (int32_t) gm.meta().token_id(std::string(t)); };
    m.chat.starts = {tag(kTurnOpen)};   // a message: kTurnOpen, its role and a newline, its text, kTurnClose
    m.chat.ends = {tag(kTurnClose)};
    m.chat.bos = tag(kBos);
    m.chat.head = 3;
    m.chat.gen_prompt = true;
    m.gib = (double) L.bytes / (double) lamina::kGiB;
    std::fprintf(stderr, "lamina: %s: %.2f GiB on the GPU%s in %.1f s\n", path.c_str(), m.gib, S > 1 ? "s" : "",
                 ms_since(t0) / 1000.0);
    for (int s = 0; S > 1 && s < S; ++s)
        std::fprintf(stderr, "lamina: layers %d-%d on GPU %d, %.2f GiB%s\n", m.stage_begin(s),
                     m.stage_end[(size_t) s] - 1, m.stage_dev[(size_t) s],
                     (double) stage_bytes[(size_t) s] / (double) lamina::kGiB,
                     s + 1 == S ? " with the embedding (the head's)" : "");
    if (m.ple_host.h != nullptr)
        std::fprintf(stderr, "lamina: the per-layer inputs' table in pinned RAM, %.2f GiB\n",
                     (double) m.ple.n_out * (double) m.ple_row / (double) lamina::kGiB);
    return true;
}

bool load_drafter(const std::string& path, Model& m, std::string& err) {
    CK(cudaSetDevice(m.stage_dev.back()));
    auto file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *file;
    Drafter& d = m.drafter;
    if (err = lamina::core::gemma4_drafter_problem(gm, m.g); !err.empty()) return false;
    read_draft_geometry(gm.meta(), d.g);   // (its problems said above)
    std::vector<TensorWant> want = draft_tensors(d.g);
    if (err = check_tensor_table(gm, want, "Gemma 4's drafter", true); !err.empty()) return false;
    Loader L(gm, m.weights);
    d.pre = L.mat("nextn.pre_projection.weight");
    d.post = L.mat("nextn.post_projection.weight");
    d.head = L.mat("token_embd.weight");
    d.out_norm = L.vec("output_norm.weight");
    d.layers.resize((size_t) d.g.n_layers);
    for (int64_t l = 0; l < d.g.n_layers; ++l) {
        Layer& y = d.layers[(size_t) l];
        attention(L, d.g, l, y);
        if (y.full) y.rope_ff = m.rope_ff;
        d.src.push_back((int) m.g.kv_layer(d.g.full(l) ? m.g.last_full() : m.g.last_swa()));
    }
    if (!L.send(kWeights, err)) return false;
    d.on = true;
    m.gib += (double) L.bytes / (double) lamina::kGiB;
    std::fprintf(stderr, "lamina: %s: the drafter, %lld layers, %.2f GiB on the GPU\n", path.c_str(),
                 (long long) d.g.n_layers, (double) L.bytes / (double) lamina::kGiB);
    return true;
}

}   // namespace lamina::gemma4
