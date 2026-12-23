#pragma once

#include "lamina/core/cuda_owners.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina {
class GgufModel;
}

namespace lamina::core {

/// The output projection (`output.weight`): its GGUF blocks unchanged, uploaded once at the start, in any type the
/// native MMVQ takes (IQ3_S's Q6_K, UD-Q4_K_XL's Q8_0).  The verify window's head and the draft layer's run it.
/// `load` takes the model's shards (lamina::gguf_split_paths).
class NativeHead {
public:
    NativeHead() = default;
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err);
    /// Why load() does not take the model's output.weight for rows of `n_in` values: absent, of a type the native
    /// MMVQ does not take, not [n_in, rows] with 1 to INT_MAX rows of whole 256-value super-blocks, or its bytes past
    /// its file's end; empty when it does (lamina check asks it too).
    static std::string problem(const lamina::GgufModel& model, int64_t n_in);
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_.get() != nullptr; }
    /// The GGUF blocks, for the verify window's multi-column head.
    const void* weights() const { return weights_.get(); }
    int type() const { return type_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }
    /// The rows held: all of the vocabulary, or the first ones after keep_rows.
    int64_t rows() const { return n_out_; }
    /// Keeps rows [0, rows) (the rest of the head runs on another GPU: split_head.hpp) and frees the others' VRAM.
    bool keep_rows(int64_t rows, std::string& err);

private:
    DeviceBuffer weights_;
    uint64_t bytes_ = 0;
    int n_out_ = 0;
    int type_ = -1;
};

/// The head's rows of format `type` at `weights` (`rows` of them) over T input rows `x` of n_in floats, each row's pick
/// (`idx`, its logit in `val`, a NaN or an infinity flagged in `nonfinite`; either may be null) and its logits in
/// `logits` (T x rows): `x` quantized to q8_1 into `xq` (and its interleaved copy `xil` for 2+ rows), the multi-column
/// MMVQ, argmax_rows with its `scratch`.  The one head of a GPU and a split head's part alike, so every logit is the
/// same bits on either.  Graph-capturable.  Without `tensor_cores` a row's logits do not depend on T
/// (native_mmvq_il's).
void head_argmax(int type, const void* weights, int64_t rows, const float* x, int64_t n_in, int T, void* xq, void* xil,
                 float* logits, void* scratch, int32_t* idx, float* val, uint32_t* nonfinite, void* stream,
                 bool tensor_cores = true);

/// `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token, so the table costs no VRAM.  The run's: the verify windows, the prompt path and the MTP
/// drafter are given it (embed_rows).
class NativeEmbed {
public:
    NativeEmbed() = default;
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    /// The model's token_embd.weight into mapped, portable host memory, read from the file by `threads` threads
    /// (`uncached`: past the OS file cache); false with why in `err`
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, int threads, bool uncached,
              std::string& err);
    /// Why load() does not take the model's token_embd.weight at n_embd x n_vocab: absent, of another shape, or rows
    /// the embedding kernel does not read (iq_embed_supported); empty when it does (lamina check asks it too).
    static std::string problem(const lamina::GgufModel& model, int64_t n_embd, int64_t n_vocab);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// in mapped, portable host memory, which every GPU reads (false: the main GPU's VRAM, where the pinned
    /// allocation failed)
    bool mapped() const { return host_.get() != nullptr; }

private:
    HostAlloc host_;              // the table in mapped, portable host memory
    DeviceBuffer vram_;           // or in the VRAM, where it could not be pinned
    const void* dev_ = nullptr;   // the table as the kernels read it: host_'s device alias or vram_
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};

}   // namespace lamina::core
