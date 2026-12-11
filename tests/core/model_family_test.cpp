// tests/core/model_family_test.cpp - the model families on synthetic GGUFs: no model, no GPU.
//
//   * the architecture guard accepts qwen4exp and qwen35moe and refuses anything else; the compiled kernels'
//     guard (geometry_unsupported) refuses Qwen3.6's geometry and an expert count no router takes, and takes
//     Flash-Next's;
//   * geometry_from_gguf reads Qwen3.6-35B-A3B's real metadata values (hidden 2048, 40 + 1 MTP layers, 32 GDN V
//     heads, conv 8192, no hyper-connections, no indexer) and Flash-Next's as exactly the compiled defaults, and
//     refuses a key past kGeometryKeyMax by its name (before the products of it overflow);
//   * the layout tables, on tiny files of either family: a complete file passes, a wrong shape, a missing tensor
//     and (qwen35moe) a tensor the table does not name are refused, naming the tensor; a qwen35moe file without
//     nextn_predict_layers (converted without its MTP block) is its trunk alone.
//
// `model_family_test --real SHARD`: the same view of a real model (headers only): family, geometry, the kernels'
// verdict and the layout check over every shard.
#include "gguf_fixture.hpp"

#include "lamina/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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
            fs::temp_directory_path() /
            ("lamina-model-family-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;
const uint32_t F32 = 0;

using fixture::Dims;
using fixture::kFlashNext;
using fixture::kNoKey;
using fixture::kQwen36;
using fixture::metadata;
// tiny models of each family for the layout checks (every tensor F32, a few KB)
const Dims kTiny36 = {5, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 1, 0, 0, 0, 0};
const Dims kTinyFlash = {8, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 0, 2, 8, 2, 8};

/// The tensors the layout table of `g` names, as F32 fixtures.
std::vector<Tensor> tensors_of(const lamina::core::ModelGeometry& g) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        std::vector<uint64_t> s(shape.begin(), shape.end());
        ts.push_back({name, s, F32, seed++});
    };
    for (const auto& w : lamina::core::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const auto& w : lamina::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    return ts;
}

bool geometry_of(const fs::path& p, lamina::core::ModelGeometry& g, std::string& err) {
    const lamina::GgufFile f(p.string());
    return lamina::core::geometry_from_gguf(f, g, err);
}

/// `mtp`: qwen4exp's MTP block inside the file, its last layers (the trunk block_count - mtp)
std::string layout_error(const fs::path& dir, const char* arch, const Dims& d, uint64_t vocab,
                         void (*mutate)(std::vector<Tensor>&), int64_t mtp = 0) {
    const fs::path meta = dir / "meta.gguf";
    fixture::write(meta, metadata(arch, d, vocab), {});
    lamina::core::ModelGeometry g;
    std::string err;
    if (std::string(arch) == "qwen35moe") {
        if (!geometry_of(meta, g, err)) return "geometry: " + err;
    } else {
        // the qwen4exp guard pins Flash-Next's own block count and widths, so the tiny model's geometry is set here
        g.n_layers = (int64_t) d.block_count - mtp;
        g.n_mtp_layers = mtp;
        g.n_embd = (int64_t) d.embd;
        g.n_head = (int64_t) d.heads;
        g.n_head_kv = (int64_t) d.heads_kv;
        g.head_dim = (int64_t) d.key_len;
        g.n_expert = (int64_t) d.experts;
        g.n_ff = (int64_t) d.ff;
        g.n_ff_shexp = (int64_t) d.ff_sh;
        g.ssm_d_conv = (int64_t) d.conv;
        g.ssm_state_size = (int64_t) d.state;
        g.ssm_k_heads = (int64_t) d.groups;
        g.ssm_v_heads = (int64_t) d.v_heads;
        g.ssm_value_dim = (int64_t) d.inner;
        g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
        g.hc = (int64_t) d.hc;
        g.hc_lr = (int64_t) d.hc_lr;
        g.idx_q_heads = (int64_t) d.idx_heads;
        g.idx_key_dim = (int64_t) d.idx_key;
        g.n_vocab = (int64_t) vocab;
    }
    std::vector<Tensor> ts = tensors_of(g);
    if (mutate) mutate(ts);
    const fs::path model = dir / (std::string(arch) + "-tiny.gguf");
    fixture::write(model, metadata(arch, d, vocab), ts);
    const lamina::GgufModel m({model.string()});
    size_t n = 0;
    if (!lamina::core::check_gguf_layout(m, g, err, &n)) return err;
    return {};
}

int real_model(const std::string& any) {
    try {
        const lamina::GgufModel m = lamina::GgufModel::open(any);
        const std::string arch = lamina::check_architecture(m.meta());
        std::printf("  %zu shard(s); architecture guard: %s\n", m.size(), arch.empty() ? "ok" : arch.c_str());
        if (!arch.empty()) return 1;
        lamina::core::ModelGeometry g;
        std::string err;
        if (!lamina::core::geometry_from_gguf(m.meta(), g, err)) {
            std::printf("  geometry: %s\n", err.c_str());
            return 1;
        }
        std::printf(
            "  family %s: layers %lld (+%lld MTP), hidden %lld, attention %lld/%lld x %lld every %lld, GDN K %lld"
            " V %lld x %lld conv %lld (%lld), MoE %lld experts top-%lld FF %lld shared %lld, hc %lld, indexer"
            " %lld, vocab %lld\n",
            lamina::model_family_title(g.family), (long long) g.n_layers, (long long) g.n_mtp_layers,
            (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim,
            (long long) g.qsa_interval, (long long) g.ssm_k_heads, (long long) g.ssm_v_heads,
            (long long) g.ssm_state_size, (long long) g.ssm_conv_channels, (long long) g.ssm_d_conv,
            (long long) g.n_expert, (long long) g.n_expert_used, (long long) g.n_ff, (long long) g.n_ff_shexp,
            (long long) g.hc, (long long) g.idx_q_heads, (long long) g.n_vocab);
        const std::string mm = lamina::geometry_unsupported(g);
        std::printf("  compiled kernels: %s\n", mm.empty() ? "match" : mm.c_str());
        size_t n = 0;
        const bool ok = lamina::core::check_gguf_layout(m, g, err, &n);
        std::printf("  layout: %s (%zu tensors checked)\n", ok ? "ok" : err.c_str(), n);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}
}   // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("model_family_test\n");
    TempDir d;
    {
        // the guards
        const fs::path q36 = d.path / "q36.gguf", fn = d.path / "fn.gguf", other = d.path / "other.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 8), {});
        fixture::write(fn, metadata("qwen4exp", kFlashNext, 8), {});
        fixture::write(other, {fixture::str("general.architecture", "llama")}, {});
        const lamina::GgufFile a(q36.string()), b(fn.string()), c(other.string());
        check(lamina::model_family(a) == lamina::ModelFamily::Qwen35Moe &&
                  lamina::model_family(b) == lamina::ModelFamily::Qwen4Exp &&
                  lamina::model_family(c) == lamina::ModelFamily::Unknown,
              "model_family: qwen35moe, qwen4exp, unknown");
        check(lamina::check_architecture(a).empty(), "the architecture guard accepts qwen35moe");
        check(lamina::check_architecture(b).empty(), "the architecture guard accepts qwen4exp");
        check(lamina::check_architecture(c).find("'llama'") != std::string::npos, "and refuses llama, naming it");
        std::vector<Kv> kv = metadata("qwen35moe", kQwen36, 8);
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen35moe.ssm.time_step_rank") {
                kv.erase(it);
                break;
            }
        const fs::path miss = d.path / "miss.gguf";
        fixture::write(miss, kv, {});
        check(lamina::check_architecture(lamina::GgufFile(miss.string())).find("ssm.time_step_rank") !=
                  std::string::npos,
              "a qwen35moe file without ssm.time_step_rank is refused, naming the key");
        std::vector<Kv> fk = metadata("qwen35moe", kQwen36, 8);
        for (Kv& k : fk)
            if (k.key == "qwen35moe.block_count") k = fixture::f32("qwen35moe.block_count", 41.0f);
        const fs::path fl = d.path / "float.gguf";
        fixture::write(fl, fk, {});
        const std::string ef = lamina::check_architecture(lamina::GgufFile(fl.string()));
        check(ef == "qwen35moe.block_count is not an integer",
              "a qwen35moe block_count of F32 is refused as such: " + ef);
        // Flash-Next's layer split as attention.compress_ratios lists it: integers, or no split
        auto ratios = [&](const char* name, uint32_t elem) {
            std::vector<uint8_t> b(12);
            const uint64_t n = kFlashNext.block_count;
            std::memcpy(b.data(), &elem, 4);
            std::memcpy(b.data() + 4, &n, 8);
            for (uint64_t l = 0; l < n; ++l) {
                const uint32_t r = l % 4 == 3 ? 4u : 0u;
                const float f = (float) r;
                b.insert(b.end(), (const uint8_t*) (elem == 6 ? (const void*) &f : (const void*) &r),
                         (const uint8_t*) (elem == 6 ? (const void*) &f : (const void*) &r) + 4);
            }
            std::vector<Kv> kv = metadata("qwen4exp", kFlashNext, 8);
            kv.push_back(fixture::raw("qwen4exp.attention.compress_ratios", 9, b));
            const fs::path path = d.path / name;
            fixture::write(path, kv, {});
            return lamina::check_architecture(lamina::GgufFile(path.string()));
        };
        check(ratios("ratios-u32.gguf", 4).empty(), "compress_ratios as u32 (0 0 0 4 ...) is taken");
        const std::string er = ratios("ratios-f32.gguf", 6);
        check(er.find("compress_ratios must list one integer") != std::string::npos,
              "compress_ratios as f32 is refused, not read as zeros: " + er);
        // a key past kGeometryKeyMax, refused before the products formed of it (2 * state * groups past int64, a
        // block count of 2^63 less the MTP layer)
        auto huge = [&](const char* key, uint64_t value) {
            std::vector<Kv> kv = metadata("qwen35moe", kQwen36, 8);
            for (Kv& k : kv)
                if (k.key == std::string("qwen35moe.") + key) {
                    std::vector<uint8_t> b(8);
                    std::memcpy(b.data(), &value, 8);
                    k = fixture::raw(k.key, 10, b);   // (a uint64)
                }
            const fs::path path = d.path / "huge.gguf";
            fixture::write(path, kv, {});
            lamina::core::ModelGeometry g;
            std::string err;
            return lamina::core::geometry_from_gguf(lamina::GgufFile(path.string()), g, err) ? std::string() : err;
        };
        std::string eh = huge("ssm.state_size", uint64_t(1) << 62);
        check(eh.find("qwen35moe.ssm.state_size is out of range") != std::string::npos,
              "an ssm.state_size of 2^62 is refused, naming the key: " + eh);
        eh = huge("block_count", uint64_t(1) << 63);
        check(eh.find("qwen35moe.block_count is out of range") != std::string::npos,
              "a block_count of 2^63 is refused, naming the key: " + eh);
    }
    {
        // the geometry of the real models, from their metadata values
        const fs::path q36 = d.path / "q36g.gguf", fn = d.path / "fng.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 248320), {});
        fixture::write(fn, metadata("qwen4exp", kFlashNext, 248320), {});
        lamina::core::ModelGeometry g;
        std::string err;
        const bool ok = geometry_of(q36, g, err);
        check(ok, "Qwen3.6 geometry reads" + (ok ? std::string() : ": " + err));
        check(g.family == lamina::ModelFamily::Qwen35Moe && g.n_layers == 40 && g.n_mtp_layers == 1 && g.n_embd == 2048,
              "Qwen3.6: 40 trunk layers + 1 MTP block, hidden 2048");
        check(g.n_qsa_layers() == 10 && g.n_gdn_layers() == 30 &&
                  lamina::core::layer_kind(g, 3) == lamina::core::LayerKind::Attention &&
                  lamina::core::layer_kind(g, 40) == lamina::core::LayerKind::Mtp,
              "Qwen3.6: 10 attention / 30 GDN layers, layer 40 is the MTP block");
        check(g.ssm_k_heads == 16 && g.ssm_v_heads == 32 && g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096,
              "Qwen3.6 GDN: 16 K groups, 32 V heads, conv 8192, inner 4096");
        check(g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && !g.has_indexer() && !g.has_hyper_connections(),
              "Qwen3.6 attention: 16 Q / 2 KV x 256, no indexer, no hyper-connections");
        check(g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512 && g.n_ff_shexp == 512 && g.n_vocab == 248320,
              "Qwen3.6 MoE: 256 experts top-8, FF 512, shared 512; vocab 248320");
        check(!lamina::geometry_unsupported(g).empty(), "Qwen3.6 does not match the compiled kernels");
        lamina::core::ModelGeometry f;
        const bool okf = geometry_of(fn, f, err);
        const lamina::core::ModelGeometry c;
        check(okf && lamina::geometry_unsupported(f).empty() && f.n_expert_used == 10 && f.n_expert == c.n_expert &&
                  f.ssm_conv_channels == c.ssm_conv_channels && f.n_vocab == c.n_vocab && f.hc_dim() == c.hc_dim(),
              "Flash-Next's metadata gives exactly the compiled geometry");
        Dims coder = kFlashNext;
        coder.experts = 256;
        const fs::path cp = d.path / "coder.gguf";
        fixture::write(cp, metadata("qwen4exp", coder, 8), {});
        check(geometry_of(cp, f, err) && f.n_expert == 256 && lamina::geometry_unsupported(f).empty(),
              "the Coder's 256 experts are a run-time size, not a kernel mismatch");
        Dims pruned = kFlashNext;
        pruned.experts = 384;
        const fs::path pp = d.path / "pruned.gguf";
        fixture::write(pp, metadata("qwen4exp", pruned, 8), {});
        // the rotations' base is the file's (1e7 where it has none), a base not above 1 refused
        std::vector<Kv> rk = metadata("qwen4exp", kFlashNext, 8);
        rk.push_back(fixture::f32("qwen4exp.rope.freq_base", 5e6f));
        const fs::path rp = d.path / "rope.gguf";
        fixture::write(rp, rk, {});
        check(geometry_of(rp, f, err) && f.rope_base == 5e6 && geometry_of(fn, f, err) && f.rope_base == 1e7,
              "rope.freq_base is the file's, 1e7 where it has none");
        rk.back() = fixture::f32("qwen4exp.rope.freq_base", 0.5f);
        fixture::write(rp, rk, {});
        const bool okr = geometry_of(rp, f, err);
        check(!okr && err == "qwen4exp.rope.freq_base must be a number above 1",
              "a rope.freq_base not above 1 is refused: " + err);
        // the M-RoPE sections the kernels rotate taken, others refused
        rk.back() = fixture::u32s("qwen4exp.rope.dimension_sections", {11, 11, 10, 0});
        fixture::write(rp, rk, {});
        err.clear();
        check(geometry_of(rp, f, err), "rope.dimension_sections 11/11/10/0 taken" + err);
        rk.back() = fixture::u32s("qwen4exp.rope.dimension_sections", {12, 10, 10, 0});
        fixture::write(rp, rk, {});
        const bool oks = geometry_of(rp, f, err);
        check(!oks && err.find("qwen4exp.rope.dimension_sections = 12/10/10/0 over 32 rotated pairs") == 0,
              "other M-RoPE sections are refused, naming the key: " + err);
        const bool okp = geometry_of(pp, f, err);
        check(!okp && err.find("qwen4exp.expert_count = 384") == 0,
              "an expert count no router is compiled for is refused, naming the key: " + err);
        // an MTP block inside a Flash-Next file (block_count 49 counting it, nextn_predict_layers 1): the trunk's 48
        // layers are the compiled geometry, the block apart, and compress_ratios lists all 49
        Dims with_mtp = kFlashNext;
        with_mtp.block_count = 49;
        std::vector<Kv> mk = metadata("qwen4exp", with_mtp, 8);
        mk.push_back(fixture::u32("qwen4exp.nextn_predict_layers", 1));
        std::vector<uint64_t> r49(49, 0);
        for (size_t l = 3; l < 49; l += 4) r49[l] = 4;
        mk.push_back(fixture::u32s("qwen4exp.attention.compress_ratios", r49));
        const fs::path mp = d.path / "fn-mtp.gguf";
        fixture::write(mp, mk, {});
        const bool okm = geometry_of(mp, f, err);
        check(okm && f.n_layers == 48 && f.n_mtp_layers == 1 && lamina::geometry_unsupported(f).empty(),
              "Flash-Next with its MTP block inside: 48 trunk layers, the block apart" + (okm ? "" : ": " + err));
        Dims wrong = kQwen36;
        wrong.inner = 4000;
        const fs::path wp = d.path / "wrong.gguf";
        fixture::write(wp, metadata("qwen35moe", wrong, 8), {});
        check(!geometry_of(wp, f, err) && err.find("ssm.inner_size") != std::string::npos,
              "an inconsistent ssm.inner_size is refused");
    }
    {
        // the layout tables
        check(layout_error(d.path, "qwen35moe", kTiny36, 16, nullptr).empty(),
              "a complete qwen35moe file passes its layout (incl. the nextn MTP block)");
        const std::string ef = layout_error(d.path, "qwen4exp", kTinyFlash, 16, nullptr);
        check(ef.empty(), "a complete qwen4exp file passes its layout (hyper-connections, indexer)" +
                              (ef.empty() ? std::string() : ": " + ef));
        // a qwen4exp MTP block in the file is its drafter's load's to check: its tensors (unsloth's carry no
        // shared_head_norm) are neither wanted nor refused
        Dims tiny_mtp = kTinyFlash;
        tiny_mtp.block_count += 1;
        const std::string em = layout_error(
            d.path, "qwen4exp", tiny_mtp, 16,
            [](std::vector<Tensor>& ts) {
                for (auto it = ts.begin(); it != ts.end(); ++it)
                    if (it->name == "blk.8.nextn.shared_head_norm.weight") {
                        ts.erase(it);
                        break;
                    }
            },
            1);
        check(em.empty(), "a qwen4exp file with an MTP block passes its layout, the block not checked" +
                              (em.empty() ? std::string() : ": " + em));
        std::string e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.1.ssm_conv1d.weight") t.shape[1] += 1;
        });
        check(e.find("blk.1.ssm_conv1d.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes");
        // Flash-Next's file check holds its layers to these rows: a projection of more rows than the geometry's
        e = layout_error(d.path, "qwen4exp", kTinyFlash, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.0.attn_qkv.weight") t.shape[1] += 32;
        });
        check(e.find("blk.0.attn_qkv.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a qwen4exp projection of another shape is refused, naming it: " + e);
        // a vector written [N, 1] (unsloth's Qwen3.6 BF16 holds ffn_gate_inp_shexp so): the table's [N], as llama.cpp
        // takes it; [N, 2] is not
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name.find("ffn_gate_inp_shexp") != std::string::npos) t.shape.push_back(1);
        });
        check(e.empty(), "ffn_gate_inp_shexp written [N, 1] passes the layout" + (e.empty() ? "" : ": " + e));
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.2.ffn_gate_inp_shexp.weight") t.shape.push_back(2);
        });
        check(e.find("blk.2.ffn_gate_inp_shexp.weight is [64, 2]") != std::string::npos,
              "written [N, 2] it is refused: " + e);
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.4.nextn.eh_proj.weight") {
                    ts.erase(it);
                    break;
                }
        });
        check(e == "missing blk.4.nextn.eh_proj.weight", "a missing MTP tensor is refused");
        Dims bare = kTiny36;   // converted without its MTP block: no nextn_predict_layers, block_count the trunk's
        bare.block_count = 4;
        bare.nextn = kNoKey;
        const std::string eb = layout_error(d.path, "qwen35moe", bare, 16, nullptr);
        lamina::core::ModelGeometry gb;
        std::string errb;
        check(eb.empty() && geometry_of(d.path / "meta.gguf", gb, errb) && gb.n_mtp_layers == 0 && gb.n_layers == 4,
              "a qwen35moe file without nextn_predict_layers is its trunk alone, no MTP block" +
                  (eb.empty() ? std::string() : ": " + eb));
        e = layout_error(d.path, "qwen35moe", kTiny36, 16,
                         [](std::vector<Tensor>& ts) { ts.push_back({"blk.0.hc_attn_norm.weight", {64}, F32, 99}); });
        check(e.find("blk.0.hc_attn_norm.weight") != std::string::npos && e.find("not in the") != std::string::npos,
              "a tensor the qwen35moe table does not name is refused");
        e = layout_error(d.path, "qwen4exp", kTinyFlash, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.3.indexer.k_proj.weight") {
                    ts.erase(it);
                    break;
                }
        });
        check(e == "missing blk.3.indexer.k_proj.weight",
              "Flash-Next: a missing indexer tensor is refused (" + e + ")");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
