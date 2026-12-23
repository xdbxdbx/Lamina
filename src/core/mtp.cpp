// src/core/mtp.cpp - see include/lamina/core/mtp.hpp.
#include "lamina/core/mtp.hpp"

#include "lamina/artifact/draft_layer.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/draft_pass.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/graph_capture.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/q8_0_rows.hpp"
#include "lamina/kernels/draft_proxy.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/gr.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/native_gr_norm.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_qsa.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/shared_expert.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/platform/workers.hpp"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

namespace lamina::core {
namespace {

constexpr float EPS = lamina::core::kRmsEps;
/// The rows the layer's rest runs (record_rest: row 0 alone), which its buffers and the head's logits hold
constexpr int kRestRows = 1;

/// The dense tensors' forms in VRAM (DenseTensor::kind, dense.txt's words): F32, BF16 (rounded to nearest even) and
/// Q8_0 (blocks of 32)
constexpr const char *kF32 = "f32", *kBf16 = "bf16", *kQ8_0 = "q8_0";

/// The bytes of `rows` rows of `cols` values in form `kind`: 0 for another word, or Q8_0 rows not of whole blocks
uint64_t dense_form_bytes(const std::string& kind, int64_t rows, int64_t cols) {
    const uint64_t n = rows > 0 && cols > 0 ? (uint64_t) rows * (uint64_t) cols : 0;
    return kind == kF32                      ? n * sizeof(float)
           : kind == kBf16                   ? n * sizeof(uint16_t)
           : kind == kQ8_0 && cols % 32 == 0 ? n / 32 * kQ8_0Bytes
                                             : 0;
}

/// The form a file's tensor of `type` is kept in as it is stored; null for another type
const char* dense_kind_of(uint32_t type) {
    return type == GgmlType::F32 ? kF32 : type == GgmlType::BF16 ? kBf16 : type == GgmlType::Q8_0 ? kQ8_0 : nullptr;
}
using Clock = std::chrono::steady_clock;

/// Whether `path` is a model's GGUF (a qwen4exp file: its MTP block is the draft layer, load_nextn), not the draft
/// layer's own file
bool model_gguf(const std::string& path) {
    try {
        const GgufFile f(path);
        const MetaValue* a = f.get("general.architecture");
        return a != nullptr && a->s == "qwen4exp";
    } catch (const std::exception&) {
        return false;   // (load_file says what is wrong with it)
    }
}

/// A dense tensor the layer reads (record_front, record_rest, prompt_kv): its name and kind in the layer's forms, the
/// model's MTP block's tensor it comes from (load_nextn; null: one of eh_proj's halves) and its shape at a geometry
struct DenseWant {
    const char *name, *kind, *nextn;
    int64_t rows, cols;
};

/// Every one at `g`, in the order load_nextn puts them in the dense buffer
std::vector<DenseWant> dense_wants(const ModelGeometry& g) {
    const int64_t N = g.n_embd, HCN = g.hc_dim(), LR = g.hc_lr, HD = g.head_dim, Q = g.n_head * HD,
                  KV = g.n_head_kv * HD, FS = g.n_ff_shexp;
    return {
        {"fc_embedding.weight", kQ8_0, nullptr, N, N},
        {"fc_hidden.weight", kQ8_0, nullptr, N, N},
        {"pre_fc_norm_embedding.weight", kF32, "nextn.enorm.weight", 1, N},
        {"pre_fc_norm_hidden.weight", kF32, "nextn.hnorm.weight", 1, HCN},
        {"self_attn.q_proj.weight", kQ8_0, "attn_q.weight", 2 * Q, N},   // the queries and their gates
        {"self_attn.k_proj.weight", kQ8_0, "attn_k.weight", KV, N},
        {"self_attn.v_proj.weight", kQ8_0, "attn_v.weight", KV, N},
        {"self_attn.o_proj.weight", kQ8_0, "attn_output.weight", N, Q},
        {"self_attn.q_norm.weight", kF32, "attn_q_norm.weight", 1, HD},
        {"self_attn.k_norm.weight", kF32, "attn_k_norm.weight", 1, HD},
        {"attn_hyper_connection.hc_norm.weight", kF32, "hc_attn_norm.weight", 1, HCN},
        {"attn_hyper_connection.input_mix_weight_down.weight", kBf16, "hc_attn_down.weight", LR, HCN},
        {"attn_hyper_connection.input_mix_weight_up.weight", kBf16, "hc_attn_up.weight", HCN, LR},
        {"attn_hyper_connection.block_inject_weight.weight", kBf16, "hc_attn_inject.weight", g.hc, HCN},
        {"mlp_hyper_connection.hc_norm.weight", kF32, "hc_ffn_norm.weight", 1, HCN},
        {"mlp_hyper_connection.input_mix_weight_down.weight", kBf16, "hc_ffn_down.weight", LR, HCN},
        {"mlp_hyper_connection.input_mix_weight_up.weight", kBf16, "hc_ffn_up.weight", HCN, LR},
        {"mlp_hyper_connection.block_inject_weight.weight", kBf16, "hc_ffn_inject.weight", g.hc, HCN},
        {"hyper_connection_mixer.hc_norm.weight", kF32, "nextn.hc_head_norm.weight", 1, HCN},
        {"hyper_connection_mixer.input_mix_weight_down.weight", kBf16, "nextn.hc_head_down.weight", LR, HCN},
        {"hyper_connection_mixer.input_mix_weight_up.weight", kBf16, "nextn.hc_head_up.weight", HCN, LR},
        {"mlp.gate.weight", kBf16, "ffn_gate_inp.weight", g.n_expert, N},
        {"mlp.shared_expert_gate.weight", kBf16, "ffn_gate_inp_shexp.weight", 1, N},
        {"mlp.shared_expert.gate_proj.weight", kQ8_0, "ffn_gate_shexp.weight", FS, N},
        {"mlp.shared_expert.up_proj.weight", kQ8_0, "ffn_up_shexp.weight", FS, N},
        {"mlp.shared_expert.down_proj.weight", kQ8_0, "ffn_down_shexp.weight", N, FS},
    };
}

/// The rows of `t` (its payload at `src`), columns [c0, c0 + cols) of each, in `kind`'s form into `out`: "q8_0" (ggml's
/// quantize_row_q8_0_ref rounding; a Q8_0 tensor's blocks as stored), "bf16" (to nearest even) or "f32"; a row at a
/// time on kUploadThreads threads.  False for a type read_floats does not read.
bool convert_rows(const TensorInfo& t, const uint8_t* src, const std::string& kind, int64_t c0, int64_t cols,
                  std::vector<uint8_t>& out) {
    if (!floats_readable(t.type)) return false;
    const int64_t width = (int64_t) t.shape[0], rows = t.shape.size() > 1 ? (int64_t) t.shape[1] : 1;
    const uint64_t in_row = tensor_payload_bytes(t) / (uint64_t) rows;
    const uint64_t out_row = dense_form_bytes(kind, 1, cols);
    if (out_row == 0) return false;
    out.resize((size_t) (out_row * (uint64_t) rows));
    const bool as_stored = kind == kQ8_0 && t.type == GgmlType::Q8_0;   // its blocks as they are
    std::atomic<int64_t> next{0};
    lamina::platform::run_workers(std::min<size_t>(kUploadThreads, (size_t) rows), [&] {
        std::vector<float> x(as_stored ? 0 : (size_t) width);
        for (int64_t r = next++; r < rows; r = next++) {
            if (as_stored) {
                std::memcpy(out.data() + (uint64_t) r * out_row,
                            src + (uint64_t) r * in_row + (uint64_t) (c0 / 32) * kQ8_0Bytes, (size_t) out_row);
                continue;
            }
            read_floats(t.type, src + (uint64_t) r * in_row, x.size(), x.data());
            const float* v = x.data() + c0;
            uint8_t* o = out.data() + (uint64_t) r * out_row;
            if (kind == kQ8_0) {
                lamina::kernels::cpu::quantize_q8_0_rows(v, 1, cols, o);
            } else if (kind == kBf16) {
                for (int64_t i = 0; i < cols; ++i) {
                    const uint16_t h = lamina::kernels::bf16_from_f32(v[i]);
                    std::memcpy(o + i * 2, &h, 2);
                }
            } else {
                std::memcpy(o, v, (size_t) cols * sizeof(float));
            }
        }
    });
    return true;
}

}   // namespace

std::string mtp_experts_problem(uint32_t gu, uint32_t d, int64_t n_embd, int64_t n_ff) {
    if (lamina::kernels::native_expert_supported((int) gu, (int) d, n_embd, n_ff)) return {};
    if (floats_readable(gu) && floats_readable(d) && n_embd % 32 == 0 && n_ff % 32 == 0 &&
        lamina::kernels::native_expert_supported(GgmlType::Q8_0, GgmlType::Q8_0, n_embd, n_ff))
        return {};
    return std::string("the MTP block's experts' formats, ") + lamina::ggml_type_name(gu) + " / " +
           lamina::ggml_type_name(d) + ", have no GPU expert kernels and are not read here";
}

std::string mtp_fold_problem(const lamina::GgufFile& meta, int64_t n_layers) {
    const MetaValue* names = meta.get("prism.hadamard.weight_names");
    if (meta.get("prism.hadamard.version") == nullptr || names == nullptr || names->type != MetaType::ARRAY) return {};
    for (const MetaValue& n : names->items)
        if (past_trunk(n.s, n_layers))
            return "the MTP block's " + n.s +
                   " is Hadamard-folded (prism.hadamard), which the draft layer does not rotate";
    return {};
}

std::string mtp_tensors_problem(const std::vector<MtpTensor>& t, const ModelGeometry& g) {
    for (const DenseWant& w : dense_wants(g)) {
        const auto it = std::find_if(t.begin(), t.end(), [&](const MtpTensor& x) { return x.name == w.name; });
        if (it == t.end()) return std::string(w.name) + " is missing";
        if (it->kind != w.kind || it->rows != w.rows || it->cols != w.cols)
            return std::string(w.name) + " is " + it->kind + " " + std::to_string(it->rows) + " x " +
                   std::to_string(it->cols) + ", the layer reads " + w.kind + " " + std::to_string(w.rows) + " x " +
                   std::to_string(w.cols);
    }
    return {};
}

MtpDrafter::~MtpDrafter() {
    if (cs_ != nullptr) cudaStreamSynchronize(cs_);   // its last graphs done before the owners give back what they hold
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == kF32) return (const float*) (wsrc_->dense_.as<uint8_t>() + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == kBf16) return (const uint16_t*) (wsrc_->dense_.as<uint8_t>() + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == kQ8_0) return wsrc_->dense_.as<uint8_t>() + t.off;
    return nullptr;
}

bool MtpDrafter::load(const std::string& path, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window) {
    if (max_t < 1 || max_t > lamina::kernels::kVerifyMaxT) {
        err = "mtp: max_t out of range";
        return false;
    }
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    const Clock::time_point t_load = Clock::now();
    uint64_t dense_bytes = 0;
    if (!load_weights(path, dense_bytes, err) || !make_state(err) || !make_buffers(window, err)) return false;
    if (!cs_.create(cudaStreamNonBlocking) || !side_.create(cudaStreamNonBlocking) ||
        !sh_fork_.create(cudaEventDisableTiming) || !sh_join_.create(cudaEventDisableTiming)) {
        err = "mtp: streams";
        return false;
    }
    const std::string fmts = nat_.gu_type >= 0 ? std::string(lamina::ggml_type_name((uint32_t) nat_.gu_type)) + "/" +
                                                     lamina::ggml_type_name((uint32_t) nat_.d_type)
                                               : "Q2_0 blobs";
    std::fprintf(stderr,
                 "lamina mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f as %s, dense %.0f), in %.2f s\n",
                 (double) vram_ / kMiB, (double) g.n_expert * blob_ / kMiB, fmts.c_str(), (double) dense_bytes / kMiB,
                 std::chrono::duration<double>(Clock::now() - t_load).count());
    return true;
}

// The layer's weights from the folder or file at `path` (load_folder, load_nextn, load_file), then every tensor the
// graphs read checked of its kind and shape: a missing norm would reach a kernel as null, a short projection be read
// past its end
bool MtpDrafter::load_weights(const std::string& path, uint64_t& dense_bytes, std::string& err) {
    const ModelGeometry& g = *g_;
    std::error_code ec;
    if (!(std::filesystem::is_directory(path, ec) ? load_folder(path, g, dense_bytes, err)
          : model_gguf(path)                      ? load_nextn(path, g, dense_bytes, err)
                                                  : load_file(path, g, dense_bytes, err)))
        return false;
    if (const std::string e = mtp_tensors_problem(tensors_, g); !e.empty()) {
        err = "mtp: " + path + ": " + e;
        return false;
    }
    return true;
}

// The layer's own K/V (dense attention: no indexer state is read), FP16 or INT8 (qsa_draft_kv_format), zeroed
bool MtpDrafter::make_state(std::string& err, KvOwner owner) {
    const ModelGeometry& g = *g_;
    const int64_t max_cells = ss_->qsa_states[0].max_cells;
    const uint64_t sb = qsa_state_bytes(g, max_cells, qsa_draft_kv_format());
    if (!state_arena_.alloc(sb)) {
        err = "mtp: the K/V state does not fit";
        return false;
    }
    if (qsa_state_init(g, max_cells, state_arena_.get(), st_, qsa_draft_kv_format(), owner) == 0) {
        err = "mtp: state init failed";
        return false;
    }
    qsa_state_zero(st_, g, nullptr);
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        err = std::string("mtp: the K/V state's zeros: ") + cudaGetErrorString(e);
        return false;
    }
    vram_ += sb;
    return true;
}

// The graphs' buffers: the mapped staging, the arena carve() lays them out in (zeroed) and the attention's identity
// rows; an attention `window` short of the context its cells' reach
bool MtpDrafter::make_buffers(int64_t window, std::string& err) {
    const int64_t max_cells = ss_->qsa_states[0].max_cells;
    window_ = (window > 0 && window < max_cells) ? window : 0;
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ =
        (int64_t) lamina::kernels::qsa_decode_attn_scratch_floats(cap_, lamina::kernels::qsa_shapes(*g_));
    const uint64_t T = (uint64_t) max_t_, R2 = (uint64_t) step_rows(), NH = (uint64_t) g_->n_head;
    if (!io_.tok.alloc(T * 4 + 64) || !io_.step.alloc(R2 * lamina::kernels::kStepCount * 4 + 64) ||
        !io_.pos.alloc(R2 * NH * 4 + 64) || !io_.row.alloc(64) || !io_.out.alloc(T * 4 + 64) ||
        !io_.prob.alloc(T * 4 + 64)) {
        err = "mtp: mapped staging failed";
        return false;
    }
    Bump count;
    carve(count);
    if (!arena_.alloc(count.used)) {
        err = "mtp: buffers do not fit";
        return false;
    }
    Bump real;
    real.base = arena_.as<uint8_t>();
    carve(real);
    vram_ += count.used;
    std::vector<int32_t> id((size_t) (kRestRows * cap_));
    for (int t = 0; t < kRestRows; ++t)
        for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * cap_ + i)] = (int32_t) i;
    cudaError_t e = cudaMemset(arena_, 0, count.used);
    if (e == cudaSuccess) e = cudaMemcpy(ident_, id.data(), id.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        err = std::string("mtp: the buffers' setup: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The graphs' buffers carved off `b` (adding up their size where its base is null): a round's rows (max_t), the step
// rows, the rest's (kRestRows)
void MtpDrafter::carve(Bump& b) {
    const ModelGeometry& g = *g_;
    const uint64_t T = (uint64_t) max_t_, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss_->k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = (uint64_t) step_rows(), R1 = kRestRows;
    tok_ = b.take<int32_t>(T);
    step_ = b.take<int32_t>(R2 * lamina::kernels::kStepCount);
    pos_ = b.take<int32_t>(R2 * NH);
    row_ = b.take<int32_t>(4);
    ident_ = b.take<int32_t>(R1 * (uint64_t) cap_);
    Rin_ = b.take<float>(T * HC * N);
    R_ = b.take<float>(T * HC * N);
    emb_ = b.take<float>(T * N);
    en_ = b.take<float>(T * N);
    e2_ = b.take<float>(T * N);
    hn_ = b.take<float>(T * HC * N);
    h2_ = b.take<float>(T * HC * N);
    mixed_ = b.take<float>(T * N);
    inj_ = b.take<float>(T * HC);
    inj2_ = b.take<float>(R1 * HC);
    lo_ = b.take<float>(T * (uint64_t) g.hc_lr);
    rs_ = b.take<float>(T * HC);
    bo_ = b.take<float>(R1 * N);
    grs_ = (float*) b.take<uint8_t>(lamina::kernels::fused_gr_scratch_bytes());
    xq_ = b.take<uint8_t>(lamina::kernels::native_q8_1_bytes((int) (NH * HD), 8));
    qfull_ = b.take<float>(R1 * NH * 2 * HD);
    qcur_ = b.take<float>(R1 * NH * HD);
    kcur_ = b.take<float>(T * NKV * HD);
    vcur_ = b.take<float>(T * NKV * HD);
    attn32_ = b.take<float>(R1 * NH * HD);
    attn_scratch_ = b.take<float>(R1 * (uint64_t) attn_scratch_floats_);   // a query's each (qsa_decode_attn_batch)
    logits_ = b.take<float>(R1 * (uint64_t) g.n_expert);
    w_ = b.take<float>(R1 * K);
    ids_ = b.take<int32_t>(R1 * K);
    shared_ = b.take<float>(R1 * N);
    parts_ = b.take<float>(R1 * K * N);
    y_ = b.take<float>(R1 * N);
    sample_ = b.take<float>(R1 * N);
    hit_slot_ = b.take<int32_t>(R1 * K);
    hit_dst_ = b.take<int32_t>(R1 * K);
    grp_ptr_ = b.take<unsigned long long>(R1 * K);
    grp_start_ = b.take<int32_t>(R1 * K + 1);
    grp_counts_ = b.take<int32_t>(4);
    hit_xq_ = b.take<uint8_t>(R1 * (N / 32) * kQ8_0Bytes);
    hit_xs_ = b.take<float>(R1 * (N / 32));
    nat_xq_ = b.take<uint8_t>(R1 * (N / 32) * kQ8_1Bytes);
    rseq_ = b.take<uint32_t>(4);
    rcount_ = b.take<unsigned>(4);
    hit_scratch_ =
        b.take<uint8_t>(std::max<uint64_t>(lamina::kernels::moe_hit_grouped_scratch_bytes((int64_t) (R1 * K), g.n_ff),
                                           lamina::kernels::native_expert_scratch_bytes((int64_t) (R1 * K), g.n_ff)));
    sh_scratch_ = (float*) b.take<uint8_t>(lamina::kernels::shared_expert_scratch_bytes(g.n_ff_shexp));
    out_ids_ = b.take<int32_t>(R1 + 4);
    probs_ = b.take<float>(R1 + 4);
    arg_scratch_ = b.take<uint8_t>(lamina::kernels::argmax_rows_scratch_bytes((int) R1));
    top_scratch_ = b.take<uint8_t>(lamina::kernels::row_top_prob_scratch_bytes((int) R1));
}

bool MtpDrafter::load_file(const std::string& path, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err) {
    std::unique_ptr<GgufFile> f;   // mapped while its tensors go to VRAM
    try {
        f = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = "mtp: " + path + ": " + e.what();
        return false;
    }
    const MetaValue* arch = f->get("general.architecture");
    const MetaValue* ver = f->get("lamina.mtp.version");
    if (arch == nullptr || arch->s != kDraftLayerArch || ver == nullptr || !ver->is_num() ||
        ver->u != kDraftLayerVersion) {
        err = "mtp: " + path + " is not a draft layer this engine reads (general.architecture " + kDraftLayerArch +
              ", lamina.mtp.version " + std::to_string(kDraftLayerVersion) + ": tools/mtp_rt.py writes one)";
        return false;
    }
    auto bytes_of = [&](const TensorInfo& t) -> uint64_t {   // 0: not a whole tensor of a known type inside the file
        return f->in_bounds(t) ? tensor_payload_bytes(t) : 0;
    };
    const TensorInfo* gu = f->find("mlp.experts.gate_up_proj");
    const TensorInfo* dn = f->find("mlp.experts.down_proj");
    const TensorInfo* dv = f->find("draft_vocab");
    // ---- the dense weights in one VRAM buffer, in the file's order
    {
        std::vector<const TensorInfo*> dense;
        for (const TensorInfo& t : f->tensors())
            if (&t != gu && &t != dn && &t != dv) dense.push_back(&t);
        std::sort(dense.begin(), dense.end(),
                  [](const TensorInfo* a, const TensorInfo* b) { return a->offset < b->offset; });
        std::vector<DenseIn> in;
        for (const TensorInfo* t : dense) {
            const char* kind = dense_kind_of(t->type);
            const uint64_t b = bytes_of(*t);
            if (kind == nullptr || t->shape.size() > 2 || b == 0) {
                err = "mtp: " + path + ": " + t->name + " (" + t->type_name() +
                      ") is not a dense tensor the layer "
                      "takes (F32, BF16 or Q8_0, one or two dimensions, inside the file)";
                return false;
            }
            in.push_back({t->name, kind, t->shape.size() > 1 ? (int64_t) t->shape[1] : 1, (int64_t) t->shape[0],
                          f->tensor_data(*t), b});
        }
        if (!put_dense(in, dense_bytes, err)) return false;
    }
    // ---- the routed experts, one blob each: Q2_0 in the blob layout of cpu/expert.hpp (q2_blob; Flash-Next's widths
    //      alone), other formats as their GGUF blocks [gate | up | down] for the native expert kernels
    {
        const uint64_t E = (uint64_t) g.n_expert, N = (uint64_t) g.n_embd, F = (uint64_t) g.n_ff;
        if (gu == nullptr || dn == nullptr || gu->shape != std::vector<uint64_t>{N, 2 * F, E} ||
            dn->shape != std::vector<uint64_t>{F, N, E} || bytes_of(*gu) == 0 || bytes_of(*dn) == 0) {
            err = "mtp: " + path + " has no mlp.experts.gate_up_proj [" + std::to_string(N) + ", " +
                  std::to_string(2 * F) + ", " + std::to_string(E) + "] and mlp.experts.down_proj [" +
                  std::to_string(F) + ", " + std::to_string(N) + ", " + std::to_string(E) + "] of a known format";
            return false;
        }
        const bool q2 = gu->type == GgmlType::Q2_0 && dn->type == GgmlType::Q2_0;
        if (!set_experts((int) gu->type, (int) dn->type, g, err)) return false;
        const uint64_t gu_e = bytes_of(*gu) / E, dn_e = bytes_of(*dn) / E;   // an expert's bytes of each
        if (blob_ != gu_e + dn_e) {
            err = "mtp: the experts' blocks do not make the expert layout's blobs";
            return false;
        }
        // read from the file (the mapping's pages come a fault at a time): as stored into the blob, or Q2_0 rows
        // through a thread's buffer
        lamina::platform::FileAt file;
        if (!file.open(path, false, err)) return false;
        const uint64_t g_at = f->data_start() + gu->offset, d_at = f->data_start() + dn->offset;
        const bool ok = put_experts(
            E,
            [&](size_t e, uint8_t* blob, std::string& why) {
                thread_local std::vector<uint8_t> src;
                if (q2) src.resize((size_t) blob_);
                uint8_t* at = q2 ? src.data() : blob;
                if (!file.read(g_at + e * gu_e, at, gu_e, why) || !file.read(d_at + e * dn_e, at + gu_e, dn_e, why))
                    return false;
                if (q2) lamina::kernels::q2_blob(at, at + gu_e, blob);
                return true;
            },
            err);
        if (!ok) return false;
    }
    // ---- the draft head's token ids (bind_head gathers their rows of the main head); without them the whole head
    if (dv != nullptr) {
        if (dv->type != GgmlType::I32 || dv->shape.size() != 1 || bytes_of(*dv) == 0) {
            err = "mtp: " + path + "'s draft_vocab is not a one-dimensional I32 tensor";
            return false;
        }
        dvocab_ids_.resize((size_t) dv->shape[0]);
        std::memcpy(dvocab_ids_.data(), f->tensor_data(*dv), dvocab_ids_.size() * sizeof(int32_t));
    }
    f.reset();
    return true;
}

bool MtpDrafter::put_dense(const std::vector<DenseIn>& in, uint64_t& dense_bytes, std::string& err) {
    for (const DenseIn& t : in) {
        dense_bytes = (dense_bytes + 255) / 256 * 256;
        tensors_.push_back({t.name, t.kind, t.rows, t.cols, dense_bytes, t.bytes});
        dense_bytes += t.bytes;
    }
    if (in.empty()) {
        err = "mtp: the layer has no dense weights";
        return false;
    }
    if (!dense_.alloc(dense_bytes)) {
        err = "mtp: the dense weights' " + std::to_string(dense_bytes >> 20) + " MiB do not fit in VRAM (" +
              cudaGetErrorString(dense_.refusal()) + ")";
        return false;
    }
    std::vector<Upload> jobs;
    for (size_t i = 0; i < in.size(); ++i)
        jobs.push_back({dense_.as<uint8_t>() + tensors_[i].off, in[i].data, in[i].bytes});
    // the zeros between them (the upload's copies wait for them)
    if (cudaMemset(dense_, 0, dense_bytes) != cudaSuccess) {
        err = std::string("mtp: the dense weights' zeroing: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (!upload_parallel(jobs, "mtp: the dense weights' upload", err)) return false;
    vram_ += dense_bytes;
    return true;
}

bool MtpDrafter::set_experts(int gu, int dn, const ModelGeometry& g, std::string& err) {
    if (gu == GgmlType::Q2_0 && dn == GgmlType::Q2_0) {
        if (g.n_embd != lamina::kernels::cpu::H || g.n_ff != lamina::kernels::cpu::FF) {
            err = "mtp: Q2_0 experts in the blob layout are Flash-Next's widths' alone";
            return false;
        }
        nat_ = lamina::kernels::NativeExpertLayout{};
        blob_ = lamina::kernels::cpu::BLOB;
        return true;
    }
    if (!lamina::kernels::native_expert_supported(gu, dn, g.n_embd, g.n_ff)) {
        err = std::string("mtp: the experts' formats, ") + lamina::ggml_type_name((uint32_t) gu) + " / " +
              lamina::ggml_type_name((uint32_t) dn) + ", have no GPU expert kernels";
        return false;
    }
    // the fast kernels under either --expert-math: drafts are verified, and both runs of a comparison compute them here
    nat_ = lamina::kernels::native_expert_layout(gu, dn, g.n_embd, g.n_ff);
    nat_.shape_rows = true;   // the kernels of every compiled shape's widths (Flash-Next's are the same)
    blob_ = nat_.bytes;
    return true;
}

bool MtpDrafter::put_experts(uint64_t n_expert, const std::function<bool(size_t, uint8_t*, std::string&)>& fill,
                             std::string& err) {
    const uint64_t bytes = n_expert * blob_;
    if (!experts_.alloc(bytes)) {
        err = "mtp: the " + std::to_string(n_expert) + " experts do not fit in VRAM";
        return false;
    }
    // each blob written into pinned staging by the upload's threads, which send one while they write the next
    if (!upload_filled(experts_.as<uint8_t>(), (size_t) n_expert, blob_, fill, "mtp: the experts' upload", err))
        return false;
    vram_ += bytes;
    return true;
}

namespace {
/// The model at `path`, mapped (its PLE table's shard not needed), where it holds an MTP block of the model `g`
/// describes: the block reads the model's residual and writes its head's rows, so another model's is refused; null
/// with `err` saying why
std::unique_ptr<GgufModel> open_nextn(const std::string& path, const ModelGeometry& g, std::string& err) {
    std::unique_ptr<GgufModel> m;
    try {
        m = std::make_unique<GgufModel>(gguf_split_paths(path, true));
    } catch (const std::exception& e) {
        err = "mtp: " + path + ": " + e.what();
        return nullptr;
    }
    ModelGeometry mg;
    if (const std::string e = read_geometry(m->meta(), mg); !e.empty()) {
        err = "mtp: " + path + ": " + e;
        return nullptr;
    }
    if (mg.n_mtp_layers < 1) {
        err = "mtp: " + path + " is a model without an MTP block (nextn_predict_layers): no draft layer";
        return nullptr;
    }
    if (compiled_shape(mg) != compiled_shape(g) || mg.n_layers != g.n_layers || mg.n_expert != g.n_expert) {
        err = "mtp: " + path + "'s MTP block is another model's: its geometry is not the model's";
        return nullptr;
    }
    if (const std::string e = mtp_fold_problem(m->meta(), g.n_layers); !e.empty()) {
        err = "mtp: " + path + ": " + e + " (--no-mtp runs without a drafter)";
        return nullptr;
    }
    return m;
}

/// An MTP block's routed experts (`b`: "blk.N."): gate, up and down, and their shards
struct NextnExperts {
    const TensorInfo* t[3] = {};
    size_t shard[3] = {};
};

/// The block's experts, [n_embd, n_ff, n_expert] gate and up of one type and [n_ff, n_embd, n_expert] down, inside
/// their files; nulls where one is missing or not so
NextnExperts find_experts(const GgufModel& m, const std::string& b, const ModelGeometry& g) {
    static const char* const kNames[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    const uint64_t E = (uint64_t) g.n_expert, N = (uint64_t) g.n_embd, F = (uint64_t) g.n_ff;
    const std::vector<uint64_t> shapes[3] = {{N, F, E}, {N, F, E}, {F, N, E}};
    NextnExperts x;
    for (int i = 0; i < 3; ++i) {
        const TensorInfo* t = m.find(b + kNames[i], &x.shard[i]);
        if (t == nullptr || t->shape != shapes[i] || !m.in_bounds(*t, x.shard[i])) return {};
        x.t[i] = t;
    }
    return x.t[0]->type == x.t[1]->type ? x : NextnExperts{};
}
}   // namespace

bool MtpDrafter::load_nextn(const std::string& path, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err) {
    const std::unique_ptr<GgufModel> m = open_nextn(path, g, err);   // mapped while its tensors go to VRAM
    if (m == nullptr) return false;
    const NextnFile f{*m, path, "blk." + std::to_string(g.n_layers) + "."};
    bool q8_experts = false;
    if (!nextn_dense(f, g, dense_bytes, err) || !nextn_experts(f, g, q8_experts, err)) return false;
    std::fprintf(stderr, "lamina mtp: the MTP block %s* of %s, its projections%s as Q8_0, the whole head\n",
                 f.prefix.c_str(), path.c_str(), q8_experts ? " and experts" : "");
    return true;
}

const TensorInfo* MtpDrafter::NextnFile::tensor(const std::string& name, const uint8_t*& data, std::string& err) const {
    size_t s = 0;
    const TensorInfo* t = m.find(prefix + name, &s);
    const std::string why =
        t == nullptr ? "has no " + prefix + name
        : t->shape.empty() || t->shape.size() > 2
            ? "has " + prefix + name + " of " + std::to_string(t->shape.size()) + " dimensions, not one or two"
        : !m.in_bounds(*t, s) ? "has " + prefix + name + " past its end"
                              : std::string();
    if (!why.empty()) {
        err = "mtp: " + path + " " + why;
        return nullptr;
    }
    data = m.shard(s).tensor_data(*t);
    return t;
}

// The block's dense tensors in the layer's forms: the projections Q8_0 (a Q8_0 file's blocks as stored, another type's
// values rounded as ggml's quantize_row_q8_0_ref rounds them), the hyper-connection and router weights BF16 (rounded to
// nearest even), the norms F32.  eh_proj's input columns are [fc_embedding | fc_hidden] (llama.cpp's converter
// concatenates the two), each half one projection.
bool MtpDrafter::nextn_dense(const NextnFile& f, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err) {
    std::vector<std::vector<uint8_t>> own;   // the converted tensors' bytes, while they go to VRAM
    std::vector<DenseIn> in;
    // `t`'s rows (cols of each from `c0`) in `kind`'s form (convert_rows)
    auto put = [&](const char* name, const char* kind, const TensorInfo& t, const uint8_t* data, int64_t c0,
                   int64_t cols) {
        std::vector<uint8_t> bytes;
        if (!convert_rows(t, data, kind, c0, cols, bytes)) {
            err = "mtp: " + t.name + " is " + t.type_name() + ", which this build cannot read";
            return false;
        }
        own.push_back(std::move(bytes));
        in.push_back(
            {name, kind, t.shape.size() > 1 ? (int64_t) t.shape[1] : 1, cols, own.back().data(), own.back().size()});
        return true;
    };
    // eh_proj [2 n_embd, n_embd] -> fc_embedding, fc_hidden [n_embd, n_embd]
    const uint8_t* d = nullptr;
    const TensorInfo* t = f.tensor("nextn.eh_proj.weight", d, err);
    if (t == nullptr) return false;
    const int64_t N = g.n_embd;
    if (t->shape.size() != 2 || (int64_t) t->shape[0] != 2 * N || (int64_t) t->shape[1] != N) {
        err = "mtp: " + f.prefix + "nextn.eh_proj.weight is not [" + std::to_string(2 * N) + ", " + std::to_string(N) +
              "]";
        return false;
    }
    if (!put("fc_embedding.weight", kQ8_0, *t, d, 0, N) || !put("fc_hidden.weight", kQ8_0, *t, d, N, N)) return false;
    for (const DenseWant& x : dense_wants(g)) {
        if (x.nextn == nullptr) continue;   // eh_proj's halves, above
        if ((t = f.tensor(x.nextn, d, err)) == nullptr) return false;
        const int64_t cols = (int64_t) t->shape[0];
        if (x.kind == std::string(kQ8_0) && cols % 32 != 0) {
            err = "mtp: " + f.prefix + x.nextn + "'s rows are not whole Q8_0 blocks";
            return false;
        }
        if (!put(x.name, x.kind, *t, d, 0, cols)) return false;
    }
    return put_dense(in, dense_bytes, err);
}

// The block's routed experts, one blob each: their GGUF blocks [gate | up | down] for the native expert kernels, as
// stored where those read them, else rounded to Q8_0 rows (`q8`: a BF16 block's)
bool MtpDrafter::nextn_experts(const NextnFile& f, const ModelGeometry& g, bool& q8, std::string& err) {
    const GgufModel& m = f.m;
    const std::string& b = f.prefix;
    const uint64_t E = (uint64_t) g.n_expert, N = (uint64_t) g.n_embd, F = (uint64_t) g.n_ff;
    const NextnExperts x = find_experts(m, b, g);
    const TensorInfo *tg = x.t[0], *tu = x.t[1], *td = x.t[2];
    const size_t sg = x.shard[0], su = x.shard[1], sd = x.shard[2];
    if (tg == nullptr) {
        err = "mtp: " + f.path + " has no " + b + "ffn_{gate,up}_exps [" + std::to_string(N) + ", " +
              std::to_string(F) + ", " + std::to_string(E) + "] of one type and ffn_down_exps [" + std::to_string(F) +
              ", " + std::to_string(N) + ", " + std::to_string(E) + "]";
        return false;
    }
    if (const std::string e = mtp_experts_problem(tg->type, td->type, g.n_embd, g.n_ff); !e.empty()) {
        err = "mtp: " + e;
        return false;
    }
    q8 = !lamina::kernels::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
    if (!set_experts(q8 ? (int) GgmlType::Q8_0 : (int) tg->type, q8 ? (int) GgmlType::Q8_0 : (int) td->type, g, err))
        return false;
    const uint64_t g_e = tensor_payload_bytes(*tg) / E, d_e = tensor_payload_bytes(*td) / E;   // the file's
    // the blob's
    const uint64_t g_b = q8 ? F * (N / 32) * kQ8_0Bytes : g_e, d_b = q8 ? N * (F / 32) * kQ8_0Bytes : d_e;
    if (nat_.up_off != g_b || nat_.down_off != 2 * g_b || blob_ != 2 * g_b + d_b) {
        err = "mtp: the MTP block's experts' blocks do not make the expert layout's blobs";
        return false;
    }
    // read from the shards (the mapping's pages come a fault at a time): as stored into the blob, or through a
    // thread's buffer as Q8_0 rows
    std::vector<lamina::platform::FileAt> files;
    if (!shard_readers(m, files, err)) return false;
    const uint64_t g_at = m.shard(sg).data_start() + tg->offset, u_at = m.shard(su).data_start() + tu->offset,
                   d_at = m.shard(sd).data_start() + td->offset;
    return put_experts(
        E,
        [&](size_t e, uint8_t* blob, std::string& why) {   // (on the upload's threads: an expert each)
            thread_local std::vector<uint8_t> src;
            if (q8) src.resize((size_t) (2 * g_e + d_e));
            uint8_t* at = q8 ? src.data() : blob;
            if (!files[sg].read(g_at + e * g_e, at, g_e, why) || !files[su].read(u_at + e * g_e, at + g_e, g_e, why) ||
                !files[sd].read(d_at + e * d_e, at + 2 * g_e, d_e, why))
                return false;
            if (q8 && (!q8_0_rows(tg->type, at, (int64_t) F, (int64_t) N, blob) ||
                       !q8_0_rows(tu->type, at + g_e, (int64_t) F, (int64_t) N, blob + g_b) ||
                       !q8_0_rows(td->type, at + 2 * g_e, (int64_t) N, (int64_t) F, blob + 2 * g_b))) {
                why = "mtp: the MTP block's experts cannot be made Q8_0 rows";
                return false;
            }
            return true;
        },
        err);
}

bool MtpDrafter::load_folder(const std::string& dir, const ModelGeometry& g, uint64_t& dense_bytes, std::string& err) {
    // ---- the index and the dense weights: dense.bin's tensors, each to a 256-byte offset of the VRAM buffer
    //      (put_dense; the hyper-connection reads load 16-byte vectors, and dense.txt's offsets need not be their
    //      multiples)
    {
        std::ifstream idx(dir + "/dense.txt");
        if (!idx) {
            err = "mtp: " + dir + " is a folder without dense.txt: --drafter takes the draft layer's file, " +
                  kDraftLayerFile + " (" + kDraftLayerScript +
                  " downloads it), or a folder of its earlier layout (dense.txt, dense.bin, "
                  "experts.bin, draft_vocab.bin)";
            return false;
        }
        std::vector<MtpTensor> listed;   // (its offsets dense.bin's)
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            MtpTensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) {
                err = "mtp: malformed dense.txt line: " + line;
                return false;
            }
            listed.push_back(t);
        }
        std::vector<uint8_t> blob;
        if (!lamina::platform::read_whole_file(dir + "/dense.bin", blob)) {
            err = "mtp: cannot read " + dir + "/dense.bin";
            return false;
        }
        // each entry of its kind's size inside dense.bin: a broken folder is refused, not read past
        std::vector<DenseIn> in;
        for (const MtpTensor& t : listed) {
            const uint64_t want = dense_form_bytes(t.kind, t.rows, t.cols);
            if (want == 0 || t.bytes != want || t.off > blob.size() || t.bytes > blob.size() - t.off) {
                err = "mtp: dense.txt's " + t.name + " (" + t.kind + " " + std::to_string(t.rows) + " x " +
                      std::to_string(t.cols) + ", " + std::to_string(t.bytes) + " bytes at " + std::to_string(t.off) +
                      ") is not a tensor of dense.bin's " + std::to_string(blob.size()) + " bytes";
                return false;
            }
            in.push_back({t.name, t.kind, t.rows, t.cols, blob.data() + t.off, t.bytes});
        }
        if (!put_dense(in, dense_bytes, err)) return false;
    }
    // ---- the 512 routed experts, one blob each: raw GGUF blocks [gate | up | down] in the formats experts.txt names
    //      (the ggml type ids of gate/up and down), or without it the Q2_0 blob layout of cpu/expert.hpp
    {
        int gu = GgmlType::Q2_0, dn = GgmlType::Q2_0;
        if (std::ifstream fmt(dir + "/experts.txt"); fmt && !(fmt >> gu >> dn)) {
            err = "mtp: " + dir + "/experts.txt does not hold the experts' two ggml type ids";
            return false;
        }
        if (!set_experts(gu, dn, g, err)) return false;
        const uint64_t bytes = (uint64_t) g.n_expert * blob_;
        const std::string path = dir + "/experts.bin";
        std::error_code ec;
        const uint64_t have = (uint64_t) std::filesystem::file_size(path, ec);
        lamina::platform::FileAt f;
        std::string why;
        if (ec || !f.open(path, false, why)) {
            err = "mtp: cannot open " + path;
            return false;
        }
        if (have != bytes) {
            err = "mtp: experts.bin does not match its format";
            return false;
        }
        const bool read = put_experts((uint64_t) g.n_expert,
                                      [&](size_t e, uint8_t* blob, std::string& w) {   // an expert's blob at its place
                                                                                       // (several read at once)
                                          if (f.read((uint64_t) e * blob_, blob, blob_, w)) return true;
                                          w = "mtp: experts.bin could not be read: " + w;
                                          return false;
                                      },
                                      err);
        if (!read) return false;
    }
    // ---- the draft head's token ids, when tools/draft_vocab.py wrote them (none: the whole head)
    std::vector<uint8_t> raw;
    if (!lamina::platform::read_whole_file(dir + "/draft_vocab.bin", raw)) return true;
    if (raw.empty() || raw.size() % sizeof(int32_t) != 0) {
        err = "mtp: " + dir + "/draft_vocab.bin is not whole 32-bit token ids";
        return false;
    }
    dvocab_ids_.resize(raw.size() / sizeof(int32_t));
    std::memcpy(dvocab_ids_.data(), raw.data(), raw.size());
    return true;
}

bool MtpDrafter::load_lane(const MtpDrafter& from, SessionState& ss, KvOwner owner, const int32_t* positions,
                           std::string& err) {
    if (from.g_ == nullptr || from.dense_ == nullptr || from.experts_ == nullptr || from.wsrc_ != &from) {
        err = "mtp: a lane's drafter needs the loaded draft layer";
        return false;
    }
    g_ = from.g_;
    ss_ = &ss;
    max_t_ = from.max_t_;
    wsrc_ = &from;
    tensors_ = from.tensors_;
    blob_ = from.blob_;
    nat_ = from.nat_;
    positions_ = positions;
    if (!make_state(err, owner) || !make_buffers(from.window_, err)) return false;
    if (!cs_.create(cudaStreamNonBlocking) || !side_.create(cudaStreamNonBlocking) ||
        !sh_fork_.create(cudaEventDisableTiming) || !sh_join_.create(cudaEventDisableTiming)) {
        err = "mtp: streams";
        return false;
    }
    return true;
}

bool MtpDrafter::bind_lane(float* rows, std::string& err) {
    const MtpDrafter& w = *wsrc_;
    if (&w == this || w.head_ == nullptr) {
        err = "mtp: a lane's drafter binds after the draft layer's own bind";
        return false;
    }
    embed_ = w.embed_;
    head_ = w.head_;
    n_vocab_ = w.n_vocab_;
    n_dvocab_ = w.n_dvocab_;
    own_rows(rows);
    src_rows_ = w.src_rows_;
    if (w.proxy_ != nullptr && proxy_scratch_ == nullptr) {   // the 2-bit copy's scratch is a round's own
        const size_t sb = lamina::kernels::draft_proxy_scratch_bytes(n_dvocab_);
        if (!proxy_scratch_.alloc(sb) || cudaMemset(proxy_scratch_, 0, sb) != cudaSuccess) {
            err = "mtp: a lane's draft head scratch does not fit";
            return false;
        }
        vram_ += sb;
    }
    if (w.proxy_ == nullptr && head_logits_ == nullptr &&
        !head_logits_.alloc((size_t) kRestRows * (size_t) n_vocab_ * sizeof(float))) {
        err = "mtp: a lane's draft logits do not fit";
        return false;
    }
    return true;
}

bool MtpDrafter::bind(const WeightTable& wt, const NativeEmbed& embed, const NativeHead* head, const float* window_R,
                      std::string& err) {
    embed_ = &embed;
    head_ = head;
    window_R_ = window_R;
    src_rows_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) {
        err = "mtp: output.weight is missing";
        return false;
    }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) {
        err = "mtp: the draft layer needs the native head (--native)";
        return false;
    }
    if (dhead_ == nullptr && !bind_head(head, err)) return false;
    if (dhead_ == nullptr && head->rows() != n_vocab_) {
        err = "mtp: the main head holds part of the vocabulary and the draft layer has no draft head of its own";
        return false;
    }
    // the exact head's logits (the 2-bit copy's pick needs none: record_rest)
    if (proxy_ == nullptr && head_logits_ == nullptr &&
        !head_logits_.alloc((size_t) kRestRows * (size_t) n_vocab_ * sizeof(float))) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    return true;
}

bool MtpDrafter::bind_head(const NativeHead* head, std::string& err) {
    if (head == nullptr || !head->loaded()) {
        err = "mtp: the draft layer needs the native head (--native)";
        return false;
    }
    // the draft head's token subset, when the layer's file holds one (tools/draft_vocab.py, tools/mtp_rt.py)
    if (dhead_ != nullptr || dvocab_ids_.empty()) return true;
    for (const int32_t id : dvocab_ids_)   // the head's rows they are gathered from
        if (id < 0 || id >= head->rows()) {
            err = "mtp: the draft vocabulary holds the token " + std::to_string(id) + ", outside the head's " +
                  std::to_string(head->rows()) + " rows";
            return false;
        }
    if (make_draft_head(head, err)) return true;
    // nothing of it kept: a later call starts again (a draft head without its 2-bit copy's scratch faulted)
    drop_draft_head();
    return false;
}

bool MtpDrafter::make_draft_head(const NativeHead* head, std::string& err) {
    n_dvocab_ = (int64_t) dvocab_ids_.size();
    const size_t ids_bytes = dvocab_ids_.size() * sizeof(int32_t);
    const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
    if (!dvocab_.alloc(ids_bytes) || !dhead_.alloc((size_t) (n_dvocab_ * row_bytes))) {
        err = "mtp: the draft head does not fit";
        return false;
    }
    cudaMemcpy(dvocab_, dvocab_ids_.data(), ids_bytes, cudaMemcpyHostToDevice);
    lamina::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_.as<int32_t>(), n_dvocab_,
                                 dhead_.as<uint8_t>(), nullptr);
    cudaDeviceSynchronize();
    uint64_t bytes = (uint64_t) (n_dvocab_ * row_bytes) + ids_bytes;
    // its 2-bit copy finds each draft's row (LAMINA_DRAFT_PROXY=0: the exact head over every row)
    const char* px = std::getenv("LAMINA_DRAFT_PROXY");
    const bool copy = px == nullptr || std::atoi(px) != 0;
    const bool takes = copy && lamina::kernels::draft_proxy_supported(head->type(), (int) g_->n_embd);
    if (takes) {
        const int sh = compiled_shape(*g_);
        const size_t pb = lamina::kernels::draft_proxy_bytes(n_dvocab_, sh);
        const size_t sb = lamina::kernels::draft_proxy_scratch_bytes(n_dvocab_);
        if (!proxy_.alloc(pb) || !proxy_scratch_.alloc(sb)) {
            err = "mtp: the draft head's 2-bit copy does not fit";
            return false;
        }
        cudaMemset(proxy_scratch_, 0, sb);
        lamina::kernels::draft_proxy_pack(head->type(), dhead_.as<uint8_t>(), n_dvocab_, proxy_.as<uint8_t>(), nullptr,
                                          sh);
        cudaDeviceSynchronize();
        bytes += pb + sb;
    }
    vram_ += bytes;
    std::fprintf(stderr, "lamina mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / kMiB);
    if (copy && !takes)   // a head type or width the copy does not take
        std::fprintf(stderr, "lamina mtp: draft head over %lld tokens: the exact head (no 2-bit copy for it)\n",
                     (long long) n_dvocab_);
    return true;
}

void MtpDrafter::drop_draft_head() {
    dhead_.reset();
    dvocab_.reset();
    proxy_.reset();
    proxy_scratch_.reset();
    n_dvocab_ = 0;
}

lamina::kernels::FusedGrArgs MtpDrafter::hc_args(const std::string& name, bool inject) const {
    lamina::kernels::FusedGrArgs a;
    a.R = a.R_out = R_;
    a.w_norm = f32((name + ".hc_norm.weight").c_str());
    a.w_down = bf16((name + ".input_mix_weight_down.weight").c_str());
    a.w_up = bf16((name + ".input_mix_weight_up.weight").c_str());
    if (inject) a.w_inject = bf16((name + ".block_inject_weight.weight").c_str());
    a.lo = lo_;
    a.rs = rs_;
    return a;
}

bool MtpDrafter::record_front(int T, int row0, cudaStream_t cs, std::string& err) {
    using namespace lamina::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int32_t* step = step_ + row0 * kStepCount;
    const int32_t* pos = pos_ + row0 * NH;
    // ---- the two input branches
    if (!embed_rows(*embed_, tok_, T, emb_, cs, err)) return false;
    native_gr_rms_norm_weighted_repeat(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, 1, EPS, cs);
    native_quantize_q8_1(en_, xq_, (int) N, T, cs);
    native_mmvq(GgmlType::Q8_0, q8("fc_embedding.weight"), xq_, e2_, (int) N, (int) N, T, cs);
    native_gr_rms_norm_weighted_repeat(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, 1, EPS, cs);
    for (int c0 = 0; c0 < T * HC; c0 += 8) {
        const int nc = (int) std::min<int64_t>(8, T * HC - c0);
        native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
        native_mmvq(GgmlType::Q8_0, q8("fc_hidden.weight"), xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
    }
    add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
    // ---- the attention hyper-connection
    {
        FusedGrArgs a = hc_args("attn_hyper_connection", true);
        a.inject_out = inj_;
        a.mixed = mixed_;
        fused_gr_read_tokens(a, T, grs_, cs, compiled_shape(g));
    }
    // ---- attention: K/V into the layer's own cache
    native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
    native_mmvq(GgmlType::Q8_0, q8("self_attn.k_proj.weight"), xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
    native_mmvq(GgmlType::Q8_0, q8("self_attn.v_proj.weight"), xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
    // the keys' norm and rope, the T tokens' heads in one launch (token t's positions at pos + t * NH)
    native_qsa_norm_rope_tokens(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS,
                                (int) qsa_shapes(g).n_rot, rope_scaling(), pos, (int) NKV, (int) NH, cs, positions_);
    qsa_kv_append_steps(st_, g, step, kStepCount, kcur_, vcur_, T, cs);
    return true;
}

bool MtpDrafter::record_rest(int step_row, cudaStream_t cs, std::string& err) {
    using namespace lamina::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = kRestRows;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = lamina::kernels::qsa_shapes(g);
    const GrShapes gs{g.n_embd, g.hc};
    const int32_t* step = step_ + step_row * kStepCount;
    const int32_t* pos = pos_ + step_row * NH;
    // ---- dense attention over every cell
    native_mmvq(GgmlType::Q8_0, q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
    // the queries out of the projection's rows (a head's queries, then its gate logits), normed and rotated in one
    // launch
    native_qsa_norm_rope_tokens(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) HD, (int) (T * NH),
                                EPS, (int) s.n_rot, rope_scaling(), pos, (int) NH, (int) NH, cs, positions_);
    const QsaAttnPools pools = qsa_attn_pools(st_);
    if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
    qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn32_, T, cs, qfull_);
    native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
    native_mmvq(GgmlType::Q8_0, q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, T, cs);
    // ---- the MLP hyper-connection (the attention write folded in)
    {
        FusedGrArgs a = hc_args("mlp_hyper_connection", true);
        a.apply = true;
        a.bo_prev = bo_;
        a.inj_prev = inj_;
        a.inject_out = inj2_;
        a.mixed = mixed_;
        fused_gr_read_tokens(a, T, grs_, cs, compiled_shape(g));
    }
    // ---- MoE: the shared expert on a branch beside the router and the 512 resident experts, then the combine
    // and the write
    NativeSharedWeights nsw;
    nsw.gate_type = GgmlType::Q8_0;
    nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
    nsw.up_type = GgmlType::Q8_0;
    nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
    nsw.down_type = GgmlType::Q8_0;
    nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
    nsw.q8_1 = xq_;   // the routed experts read nat_xq_ / hit_xq_
    if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
        err = "mtp: the shared expert's branch";
        return false;
    }
    for (int t = 0; t < T; ++t)
        shared_expert(mixed_ + t * N, nsw, bf16("mlp.shared_expert_gate.weight"), sh_scratch_, shared_ + t * N, N,
                      g.n_ff_shexp, side_);
    if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
        err = "mtp: the shared expert's branch";
        return false;
    }
    VerifyRouterArgs ra;
    ra.x = mixed_;
    ra.w = bf16("mlp.gate.weight");
    ra.logits = logits_;
    ra.ids = ids_;
    ra.weights = w_;
    ra.xq1 = nat_.gu_type >= 0 ? nat_xq_ : nullptr;   // the native experts' q8_1 rows
    ra.seq = rseq_;
    ra.counter = rcount_;
    ra.n_tok = T;
    ra.n_embd = (int) N;
    ra.n_expert = (int) g.n_expert;
    ra.k = (int) K;
    verify_router(ra, cs);
    moe_group_resident(ids_, (int) (T * K), (int) K, wsrc_->experts_.as<uint8_t>(), (int64_t) blob_, grp_ptr_,
                       grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
    if (nat_.gu_type >= 0) {
        native_expert_grouped(nat_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K,
                              (int64_t) T * K, nat_xq_, (int64_t) (N / 32) * kQ8_1Bytes, hit_scratch_, parts_, cs);
    } else {
        quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
        moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K,
                       hit_xq_, hit_xs_, hit_scratch_, parts_, cs, compiled_shape(g));
    }
    if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) {
        err = "mtp: the shared expert's join";
        return false;
    }
    for (int t = 0; t < T; ++t) {
        native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
        gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
    }
    // ---- the final mixer and the main model's head
    {
        FusedGrArgs a = hc_args("hyper_connection_mixer", false);
        a.mixed = sample_;
        fused_gr_read_tokens(a, T, grs_, cs, compiled_shape(g));
    }
    native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
    const MtpDrafter& w = *wsrc_;   // the draft head's rows and their copy: the weights' owner's
    const bool sub = w.dhead_ != nullptr;
    const int64_t nv = sub ? n_dvocab_ : n_vocab_;
    if (w.proxy_ != nullptr) {   // the draft head's copy finds the row, the rows near it rescored exactly
        draft_proxy_top1(head_->type(), w.proxy_.as<uint8_t>(), w.dhead_.as<uint8_t>(), xq_, nv,
                         w.dvocab_.as<int32_t>(), out_ids_, probs_, proxy_scratch_, cs, compiled_shape(g));
    } else {
        float* logits = head_logits_.as<float>();
        native_mmvq(head_->type(), sub ? w.dhead_.get() : head_->weights(), xq_, logits, (int) N, (int) nv, T, cs);
        argmax_rows(logits, T, (int) nv, arg_scratch_, out_ids_, cs);
        row_top_prob_split(logits, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        if (sub) map_ids(out_ids_, w.dvocab_.as<int32_t>(), T, cs);
    }
    return true;
}

bool MtpDrafter::capture_all(std::string& err) {
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, err) || !capture_front(T, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, err)) return false;
    return true;
}

bool MtpDrafter::capture_round(int T, std::string& err) {
    if (round_exec_[T]) return true;
    using namespace lamina::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row rest_row(); the draft chain is
    // one graph per step (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = rest_row();
    const int64_t N = g_->n_embd, NH = g_->n_head;
    const auto record = [&] {
        const MappedCopy in[7] = {{tok_, io_.tok.d, T},
                                  {step_, io_.step.d, (int64_t) 2 * T * kStepCount},
                                  {pos_, io_.pos.d, 2 * T * NH},
                                  {row_, io_.row.d, 2},
                                  {Rin_, window_R_, T * HCN},
                                  {step_ + ra * kStepCount, io_.step.d + ra * kStepCount, kStepCount},
                                  {pos_ + ra * NH, io_.pos.d + ra * NH, NH}};
        copy_from_mapped_multi(in, 7, cs_);
        if (!record_front(T, 0, cs_, err)) return false;
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        if (!record_rest(ra, cs_, err)) return false;
        mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, io_.out.d, 0, cs_, probs_, io_.prob.d);
        return true;
    };
    return capture_graph(cs_, round_exec_[T], "mtp: a round of " + std::to_string(T) + " rows", err, record);
}

// A catch-up of T rows: the round's inputs for its T cells and the layer's front over them (their K/V), no more
bool MtpDrafter::capture_front(int T, std::string& err) {
    if (front_exec_[T]) return true;
    using namespace lamina::kernels;
    const int64_t HCN = g_->hc * g_->n_embd, NH = g_->n_head;
    const auto record = [&] {
        const MappedCopy in[4] = {{tok_, io_.tok.d, T},
                                  {step_, io_.step.d, (int64_t) T * kStepCount},
                                  {pos_, io_.pos.d, T * NH},
                                  {Rin_, window_R_, T * HCN}};
        copy_from_mapped_multi(in, 4, cs_);
        return record_front(T, 0, cs_, err);
    };
    return capture_graph(cs_, front_exec_[T], "mtp: a catch-up of " + std::to_string(T) + " rows", err, record);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row chain_row(j), from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, std::string& err) {
    if (step_exec_[j]) return true;
    using namespace lamina::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = chain_row(j);
    const auto record = [&] {
        const MappedCopy in[2] = {{step_ + row * kStepCount, io_.step.d + row * kStepCount, kStepCount},
                                  {pos_ + row * g_->n_head, io_.pos.d + row * g_->n_head, g_->n_head}};
        copy_from_mapped_multi(in, 2, cs_);
        if (!record_front(1, row, cs_, err) || !record_rest(row, cs_, err)) return false;
        mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, io_.out.d, j, cs_, probs_, io_.prob.d);
        return true;
    };
    return capture_graph(cs_, step_exec_[j], "mtp: chain step " + std::to_string(j), err, record);
}

MtpPromptKv MtpDrafter::prompt_kv() {
    MtpPromptKv k;
    k.norm_emb = f32("pre_fc_norm_embedding.weight");
    k.norm_hidden = f32("pre_fc_norm_hidden.weight");
    k.fc_emb = q8("fc_embedding.weight");
    k.fc_hidden = q8("fc_hidden.weight");
    k.hc_norm = f32("attn_hyper_connection.hc_norm.weight");
    k.hc_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
    k.hc_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
    k.k_proj = q8("self_attn.k_proj.weight");
    k.v_proj = q8("self_attn.v_proj.weight");
    k.k_norm = f32("self_attn.k_norm.weight");
    k.kv = &st_;
    k.first_cell = first_cell();
    return k;
}

int64_t MtpDrafter::first_cell() const { return (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0; }

void MtpDrafter::set_prompt(const int64_t*, int64_t reused, int64_t n) {
    prompt_len_ = n;
    const int64_t first = first_cell();
    if (first <= reused) return;
    qsa_state_zero_cells(st_, *g_, reused, first, cs_);
    cudaStreamSynchronize(cs_);   // (ahead of the prompt path's and the prompt cache's streams)
}

uint64_t MtpDrafter::tensor_bytes(const void* p) const {
    for (const auto& t : tensors_)
        if (dense_.as<uint8_t>() + t.off == (const uint8_t*) p) return t.bytes;
    return 0;
}

void MtpDrafter::set_sampling(const lamina::kernels::SamplerParams& sp) {
    static const bool on = [] {
        const char* e = std::getenv("LAMINA_DRAFT_PASS");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const bool penalties =
        sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    // a temperature the sampler takes for greedy (sample_tokens) draws nothing; penalties move the verifier's
    // logits where the draft layer's stay
    pass_ = on && !sp.greedy && sp.temperature >= 1e-30f && !penalties && sp.logit_bias == nullptr;
    pass_seed_ = sp.seed;
    pass_temperature_ = sp.temperature;
    pass_min_p_ = -1.0f;   // the floors follow the temperature
}

void MtpDrafter::stage_cell(int row, int64_t cell) {
    using namespace lamina::kernels;
    int32_t* st = io_.step.h + row * kStepCount;
    st[kStepPos] = (int32_t) cell;
    st[kStepNKv] = (int32_t) (cell + 1);
    st[kStepNBid] = (int32_t) ((cell + 1) / g_->idx_block);
    st[kStepWidth] = (int32_t) (cell + 1);   // the draft layer's attention is dense: every cell
    const int64_t NH = g_->n_head;
    for (int64_t h = 0; h < NH; ++h) io_.pos.h[row * NH + h] = (int32_t) cell;
}

bool MtpDrafter::take_rows(const float* rows, int T, std::string& err) {
    if (rows == nullptr || rows == window_R_) return true;
    if (own_rows_ == nullptr) {
        err = "mtp: rows other than the bound ones need own_rows";
        return false;
    }
    const size_t bytes = (size_t) T * (size_t) g_->hc * (size_t) g_->n_embd * sizeof(float);
    if (cudaMemcpyAsync(own_rows_, rows, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = std::string("mtp: a window's rows: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool MtpDrafter::catch_up(const int32_t* tokens, int64_t p, int T, std::string& err) {
    return catch_up_from(tokens, p, T, src_rows_, err);
}

bool MtpDrafter::catch_up_from(const int32_t* tokens, int64_t p, int T, const float* rows, std::string& err) {
    if (T < 1 || T > max_t_) {
        err = "mtp: a catch-up's rows are out of range";
        return false;
    }
    if (!capture_front(T, err) || !take_rows(rows, T, err)) return false;
    for (int t = 0; t < T; ++t) {
        io_.tok.h[t] = tokens[t];
        stage_cell(t, p + t);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaGraphLaunch(front_exec_[T], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp catch-up: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

int MtpDrafter::draft(const Round& r, int32_t* drafts, float* probs, std::string& err) {
    return draft_from(r, src_rows_, drafts, probs, err);
}

int MtpDrafter::draft_from(const Round& r, const float* rows, int32_t* drafts, float* probs, std::string& err) {
    const int64_t p = r.p;
    const int a = r.a;
    if (a < 0 || a >= max_t_) {
        err = "mtp: a draft round's accepted row is out of range";
        return -1;
    }
    // the accepted rows' K/V and row a's layer: no read reaches a cell past the one being drafted, and the chain or the
    // next round writes the rejected rows' cells first
    const int T = a + 1;
    if (!capture_round(T, err) || !take_rows(rows, T, err)) return -1;
    const Clock::time_point t0 = Clock::now();
    for (int t = 0; t < T; ++t) {
        io_.tok.h[t] = r.tokens[t];
        stage_cell(t, p + t);
    }
    stage_cell(rest_row(), p + a);
    io_.row.h[0] = a;
    io_.row.h[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaGraphLaunch(round_exec_[T], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    // Whether draft j, of probability q under the layer, is kept.  A sampled request's draft is judged by its chance
    // to pass: chain step j drafts the token after cell p + a + j's, which its verify row draws with counter
    // p + a + j + 1 (row t of a window at pos0 draws Philox(seed, pos0 + t): Verifier::set_sampling).
    const float min_p = r.min_p;
    if (pass_ && pass_min_p_ != min_p) {
        for (int j = 0; j < kDraftPassSteps; ++j) pass_floor_[j] = draft_pass_floor(j, min_p, pass_temperature_);
        pass_min_p_ = min_p;
    }
    const auto keeps = [&](int j, float q) {
        if (probs) probs[j] = q;
        if (!pass_) {
            chances_[j] = q;
            return q >= min_p;
        }
        const float u = lamina::kernels::philox_uniform(pass_seed_, (uint64_t) (p + a + j + 1));
        chances_[j] = draft_pass_chance(j, q, u, pass_temperature_);
        return chances_[j] >= pass_floor_[std::min(j, kDraftPassSteps - 1)];
    };
    drafts[0] = ((volatile int32_t*) io_.out.h)[0];
    bool kept = keeps(0, ((volatile float*) io_.prob.h)[0]);
    if (on_draft) on_draft(0, drafts[0], kept);
    int n = 1, nk = kept ? 1 : 0;
    // the chain goes on past a kept draft; draft j's K/V goes to cell p + a + j, so near the context's end it stops
    // at the last cell
    const int limit = r.lookup ? 1 : r.max_drafts > 0 ? std::min(r.max_drafts, max_t_ - 1) : max_t_ - 1;
    const int chain = (int) std::min<int64_t>(limit, st_.max_cells - (p + a));
    for (int j = 1; j < chain && kept; ++j) {
        if (!capture_step(j, err)) return -1;
        stage_cell(chain_row(j), p + a + j);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (cudaGraphLaunch(step_exec_[j], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        drafts[j] = ((volatile int32_t*) io_.out.h)[j];
        kept = keeps(j, ((volatile float*) io_.prob.h)[j]);
        if (on_draft) on_draft(j, drafts[j], kept);
        ++n;
        nk += kept ? 1 : 0;
    }
    for (int j = n; j < max_t_ - 1; ++j) {
        drafts[j] = 0;
        chances_[j] = 0.0f;
        if (probs) probs[j] = 0.0f;
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return nk;
}

}   // namespace lamina::core
