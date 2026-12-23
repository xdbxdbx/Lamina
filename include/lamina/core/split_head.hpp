// include/lamina/core/split_head.hpp - the verify window's output head across two GPUs.
//
// The head streams the whole output matrix after the last layer (IQ3_S's Q6_K 521 MB, UD-Q4_K_XL's Q8_0 675 MB): the
// main GPU keeps rows [0, split) and a second GPU holds rows [split, n_vocab), so each streams part of it.  The main
// GPU's window graph writes the head's input rows (the final hyper-connection mix, T x n_in floats) to mapped memory
// and raises a count; the host then launches this GPU's part (the same quantization, projection and per-row argmax
// kernels, so every logit is the one-GPU head's), which writes each token's pick and logit to mapped memory and raises
// a count of its own.  The host keeps the larger logit, on equality the main GPU's (the lower index).  It never waits
// on host memory on this GPU (a display may draw there).  A sampled window takes the part's top_k lists beside the
// picks (kernels::top_k_lists), or its whole rows where the draw needs them (penalties, a logit_bias, --window-logits).
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::core {

class SplitHead {
public:
    SplitHead() = default;
    ~SplitHead();
    SplitHead(const SplitHead&) = delete;
    SplitHead& operator=(const SplitHead&) = delete;

    /// Rows [split, n_vocab) of `head` (on `head_device`, every row of the vocabulary there yet: before its keep_rows)
    /// copied to `device`, for windows of up to `max_t` tokens; `split` a multiple of kernels::kTopKListSpan.  The
    /// device current before a call is current again after it.
    bool init(int device, const NativeHead& head, int head_device, int64_t n_in, int64_t n_vocab, int64_t split,
              int max_t, std::string& err);
    bool on() const { return dev_ >= 0; }
    int64_t split() const { return split_; }
    uint64_t bytes() const { return bytes_; }
    /// Mapped: the head's input rows the main GPU writes (max_t x n_in floats) and the count it raises after them.
    float* input() const { return h_in_.as<float>(); }
    /// Where this GPU's part reads the head's input: the main GPU's own rows, over this GPU's peer access
    /// (core::PeerLinks), in place of input() (which the main GPU then leaves unwritten); null: input().  Before
    /// capture_all.
    void set_source(const float* rows) { src_ = rows; }
    /// Without the tensor cores (--window-exact: head_argmax's `tensor_cores`).  Before capture_all.
    void set_tensor_cores(bool on) { tensor_cores_ = on; }
    /// Every window size's part, for each Take, captured and uploaded (Verifier::capture_all): the
    /// instantiates take VRAM, which a start then counts, and no request's window captures one.
    bool capture_all(std::string& err);
    int device() const { return dev_; }
    uint32_t* handoff() const { return h_hand_.as<uint32_t>(); }
    /// What a window takes of the part beside its picks: nothing, its whole rows (logits()), its top_k lists (lists())
    enum class Take { Picks, Rows, Lists };
    /// Launches this GPU's part for a window of T tokens (after the handoff count has risen); `p`: the draw whose
    /// top_k the lists keep.
    bool submit(int T, Take take, const lamina::kernels::SamplerParams& p, std::string& err);
    /// Until this GPU's count reaches `n` (the submits so far).
    bool wait(uint32_t n, std::string& err);
    /// Per token: the pick's row within this part, its logit; T x (n_vocab - split) logits after a submit of
    /// Take::Rows.
    const int32_t* idx() const { return h_idx_.as<const int32_t>(); }
    const float* val() const { return h_val_.as<const float>(); }
    /// Per token: 1 when its rows here held a NaN or an infinity, else 0.
    const uint32_t* nonfinite() const { return h_bad_.as<const uint32_t>(); }
    const float* logits() const { return h_logits_.as<const float>(); }
    /// Mapped, in the whole vocabulary's places (kernels::top_k_lists), after a submit of Take::Lists
    const void* lists() const { return h_lists_.get(); }

private:
    bool capture(int T, Take take, std::string& err);
    static constexpr int kTakes = 3;

    int dev_ = -1, max_t_ = 0, type_ = -1;
    int64_t n_in_ = 0, split_ = 0, rows_ = 0, n_vocab_ = 0;
    uint64_t bytes_ = 0;
    Stream s_;
    DeviceBuffer w_;             // the rows' GGUF blocks
    DeviceBuffer mixed_, out_;   // device floats: the input, the logits
    DeviceBuffer xq_, xil_, scratch_;
    HostAlloc h_in_;                                             // mapped (portable), as the rest: floats
    const float* src_ = nullptr;                                 // set_source's
    bool tensor_cores_ = true;                                   // set_tensor_cores'
    HostAlloc h_hand_, h_done_;                                  // uint32_t counts
    HostAlloc h_idx_;                                            // int32_t
    HostAlloc h_val_, h_logits_;                                 // floats
    HostAlloc h_bad_;                                            // uint32_t
    HostAlloc h_lists_;                                          // kernels::top_k_lists'
    GraphExec exec_[lamina::kernels::kVerifyMaxT + 1][kTakes];   // [window size][what it takes]
};

}   // namespace lamina::core
