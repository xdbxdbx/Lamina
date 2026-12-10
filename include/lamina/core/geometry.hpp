// include/lamina/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`lamina::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`lamina::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "lamina/artifact/model_family.hpp"

#include <cstdint>
#include <type_traits>

namespace lamina::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp), the shape the kernels
/// are compiled for; the GGUF key each field is read from is named beside it.
struct ModelGeometry {
    int64_t n_embd = 2560;      ///< embedding_length
    int64_t n_layers = 48;      ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;   ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;   ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;      ///< attention.layer_norm_rms_epsilon
    double rope_base = 1e7;     ///< rope.freq_base: the rotations' base (--rope-freq-base overrides it)

    // GDN (36 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 48;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = 6144;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;         ///< attention.head_count
    int64_t n_head_kv = 2;       ///< attention.head_count_kv
    int64_t head_dim = 256;      ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;          ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;     ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;   ///< attention.indexer.key_length
    int64_t idx_block = 4;       ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = 2048;    ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = 4;        ///< hyper_connection.count
    int64_t hc_lr = 320;   ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 512;       ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 10;   ///< expert_used_count
    int64_t n_ff = 640;           ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = 640;   ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;   ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)
    int64_t ple_layer = 1;      ///< ple.layers: the trunk layer whose PLE block runs before its mixer (qwen4exp)

    constexpr bool has_indexer() const { return idx_q_heads > 0; }    ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }   ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// Flash-Next's trained context (context_length): --serve's --max-context by default, RoPE scaling's orig_ctx
inline constexpr int64_t kTrainedContext = 262144;

/// The shape the kernels are compiled for first (Flash-Next's).  A kernel that fixes a dimension at compile time
/// asserts it against the shape it is instantiated for (kCompiledShapes).
inline constexpr ModelGeometry kCompiledGeometry{};
/// The RMS norms' epsilon the kernels are compiled for (read_geometry refuses a file of another)
inline constexpr float kRmsEps = (float) kCompiledGeometry.rms_eps;

/// Qwen4-35B-A3B: Flash-Next's layers at a smaller width (40 layers, 256 experts, a token's 8, a hidden width of 2048,
/// the PLE table's rows of 128 values), its MTP block inside the file (blk.40)
inline constexpr ModelGeometry qwen4_a3b_geometry() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 8192;   // 2*128*16 + 128*32
    g.ssm_value_dim = 4096;       // 128 * 32
    g.n_head = 16;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.n_mtp_layers = 1;
    return g;
}

/// The shapes the kernels are compiled for, by index: a kernel that fixes a dimension at compile time is a template
/// of the index (with_shape below picks the instance), and a model file's geometry is one of them or is refused
/// (compiled_shape).  The layer count and the vocabulary are run-time sizes, and so is the routed experts' count but
/// to the routers, each compiled for its routings (lamina::kernels::with_routing).
inline constexpr ModelGeometry kCompiledShapes[] = {kCompiledGeometry, qwen4_a3b_geometry()};
inline constexpr int kShapeCount = (int) (sizeof kCompiledShapes / sizeof kCompiledShapes[0]);
inline constexpr int kShapeFlashNext = 0, kShapeQwen4A3B = 1;
/// Each compiled shape's model, for messages
inline constexpr const char* kShapeTitles[] = {"Qwen3.8-Flash-Next", "Qwen4-35B-A3B"};
static_assert(sizeof kShapeTitles / sizeof kShapeTitles[0] == kShapeCount, "a title for each compiled shape");

/// The compiled shape whose kernel dimensions `g` has (the widths, the heads, the experts a token takes; not the layer
/// count, the routed experts' count or the vocabulary), or -1
inline constexpr int compiled_shape(const ModelGeometry& g) {
    for (int s = 0; s < kShapeCount; ++s) {
        const ModelGeometry& c = kCompiledShapes[s];
        if (g.n_embd == c.n_embd && g.qsa_interval == c.qsa_interval && g.ssm_state_size == c.ssm_state_size &&
            g.ssm_k_heads == c.ssm_k_heads && g.ssm_v_heads == c.ssm_v_heads && g.ssm_d_conv == c.ssm_d_conv &&
            g.ssm_conv_channels == c.ssm_conv_channels && g.ssm_value_dim == c.ssm_value_dim && g.n_head == c.n_head &&
            g.n_head_kv == c.n_head_kv && g.head_dim == c.head_dim && g.n_rot == c.n_rot &&
            g.idx_q_heads == c.idx_q_heads && g.idx_key_dim == c.idx_key_dim && g.idx_block == c.idx_block &&
            g.idx_top_k == c.idx_top_k && g.hc == c.hc && g.hc_lr == c.hc_lr && g.n_expert_used == c.n_expert_used &&
            g.n_ff == c.n_ff && g.n_ff_shexp == c.n_ff_shexp)
            return s;
    }
    return -1;
}

/// The compiled shape whose gated delta net `g`'s is (its key and value heads, their width, the conv's channels), or
/// -1: a model of another family with that GDN reads its prompts through that shape's chunkwise recurrence
inline constexpr int gdn_shape(const ModelGeometry& g) {
    for (int s = 0; s < kShapeCount; ++s) {
        const ModelGeometry& c = kCompiledShapes[s];
        if (g.ssm_k_heads == c.ssm_k_heads && g.ssm_v_heads == c.ssm_v_heads && g.ssm_state_size == c.ssm_state_size &&
            g.ssm_conv_channels == c.ssm_conv_channels)
            return s;
    }
    return -1;
}

/// The compiled shape by its hidden width alone (the kernels' wrappers that are handed a width): -1 for none
inline constexpr int shape_of_width(int64_t n_embd) {
    for (int s = 0; s < kShapeCount; ++s)
        if (kCompiledShapes[s].n_embd == n_embd) return s;
    return -1;
}

/// f(std::integral_constant<int, S>{}) for shape S: a run-time index to a template's instance.  `shape` is one of
/// kCompiledShapes' (its callers refused a geometry compiled_shape or shape_of_width gives -1 for).
template <class F> inline void with_shape(int shape, F&& f) {
    static_assert(kShapeCount == 2, "with_shape: a case for each compiled shape");
    switch (shape) {
        case kShapeQwen4A3B: f(std::integral_constant<int, kShapeQwen4A3B>{}); break;
        default: f(std::integral_constant<int, kShapeFlashNext>{}); break;
    }
}

/// True for the full-attention layers.  The GGUF metadata gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) { return layer % g.qsa_interval == g.qsa_interval - 1; }

}   // namespace lamina::core
