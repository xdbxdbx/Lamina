// src/core/tier_gpu.cpp - see include/lamina/core/tier_gpu.hpp.
#include "lamina/core/tier_gpu.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/graph_capture.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cpu/tq_cpu.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include <cstring>

namespace lamina::core {
namespace {

// the plan block: [groups of part 0, of part 1, ring, pad] [starts, part 0: cap+1] [part 1: cap+1] [dst: cap]
// [tok: cap] (8-byte aligned) [slot addresses, part 0: cap] [part 1: cap] [out] [flag after part 0] [after part 1],
// padded to whole 16-byte loads
struct PlanLayout {
    int64_t starts[2], dst, tok, ptr;   // int32 offsets; `ptr` even
    size_t bytes;
    explicit PlanLayout(int64_t cap)
        : starts{4, 4 + cap + 1}, dst(4 + 2 * (cap + 1)), tok(dst + cap), ptr((tok + cap + 1) & ~1ll),
          bytes(((size_t) ptr * 4 + (size_t) (2 * cap + 3) * 8 + 15) & ~(size_t) 15) {}
};

// a token's gate/up activation row: Q8_K's or q8_1's
int64_t act_row_bytes(int act, int64_t n_embd) {
    return act == GgmlType::Q8_K ? (n_embd / 256) * kQ8KBytes : (n_embd / 32) * kQ8_1Bytes;
}

// the group counts the grouped kernels' grids are sized for: 1, 2, 3, then each twice the one two before (4, 6, 8,
// 12, ...), the last `cap` (a layer's share has at most an entry a group)
std::vector<int> bucket_sizes(int cap) {
    std::vector<int> b;
    for (int s = 1; b.empty() || b.back() < cap; s = b.size() < 3 ? (int) b.size() + 1 : 2 * b[b.size() - 2])
        b.push_back(std::min(s, cap));
    return b;
}

}   // namespace

TierGpu::~TierGpu() {
    if (dev_ < 0) return;
    const OnDevice scope(dev_);
    // its last shares and copies done before the owners give back what they hold
    if (s_ != nullptr) cudaStreamSynchronize(s_);
    if (pre_s_ != nullptr) cudaStreamSynchronize(pre_s_);
    cache_.close();
}

bool TierGpu::init(int device, int64_t n_embd, int64_t n_ff, int max_t, int64_t k,
                   const lamina::kernels::cpu::ExpertLayout& lay, std::string& err) {
    lay_ = &lay;
    dev_ = device;
    max_t_ = max_t;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    k_ = k;
    cap_ = (int64_t) max_t * k;
    OnDevice scope(dev_);
    if (!scope.ok) {
        err = "second GPU: " + device_refused(dev_);
        return false;
    }
    // whole float4s: copy_from_mapped's unit (Q8_K's 730 words a token are not, for an odd max_t)
    const size_t xb = ((size_t) max_t * (size_t) std::max(act_row_bytes(GgmlType::Q8_1, n_embd),
                                                          act_row_bytes(GgmlType::Q8_K, n_embd)) +
                       15) &
                      ~(size_t) 15;
    const size_t ob = (size_t) cap_ * (size_t) n_embd * sizeof(float);
    const size_t pb = PlanLayout(cap_).bytes;
    const unsigned pm = cudaHostAllocPortable | cudaHostAllocMapped;
    const char* step = nullptr;
    cudaError_t e = cudaSuccess;
    int unified = 0;
    auto run = [&](const char* what, cudaError_t r) {
        if (e == cudaSuccess && r != cudaSuccess) {
            e = r;
            step = what;
        }
    };
    run("context", cudaFree(nullptr));
    run("unified addressing", cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, dev_));
    // (an owner whose step fails leaves that step's error as the thread's last)
    auto made = [&](const char* what, bool ok) { run(what, ok ? cudaSuccess : cudaGetLastError()); };
    made("stream", s_.create(cudaStreamNonBlocking));
    made("event", ev_.create(cudaEventDisableTiming));
    made("mapped staging", x_.alloc(xb, pm) && plan_.alloc(pb, pm));
    made("device buffers",
         d_xq_.alloc(xb) && d_plan_.alloc(pb) &&
             d_scratch_.alloc(lamina::kernels::native_expert_scratch_bytes(cap_, n_ff, lay_->rotation().any())) &&
             d_rows_.alloc(ob) && d_count_.alloc(sizeof(unsigned)));
    // (the counter's zeroing and the signs' copy on the tier's stream, which its kernels read on: the legacy stream's
    // are not ordered with it, and a pageable copy there waits for every queued legacy-stream work first)
    run("device buffers", cudaMemsetAsync(d_count_, 0, sizeof(unsigned), s_));
    // the rotated experts' down sign vector (hadamard.hpp): this GPU's copy, given back with the tier
    if (const float* signs = lay.rotation().signs_of((int) n_ff); signs != nullptr) {
        made("the experts' sign vector", d_signs_.alloc((size_t) n_ff * sizeof(float)));
        run("the experts' sign vector",
            cudaMemcpyAsync(d_signs_, signs, (size_t) n_ff * sizeof(float), cudaMemcpyHostToDevice, s_));
    }
    run("device buffers", cudaStreamSynchronize(s_));
    if (e != cudaSuccess) {
        err = std::string("second GPU: ") + step + ": " + cudaGetErrorString(e);
        return false;
    }
    if (!unified) {   // it writes its rows through the host pointers of the first GPU's mapped memory
        err = "second GPU: no unified addressing";
        return false;
    }
    // the layers' format pairs, the buckets, and the graphs of the experts in its cache
    fmt_of_.assign(lay.fmt.size(), 0);
    fmt_layer_.clear();
    for (size_t l = 0; l < lay.fmt.size(); ++l) {
        size_t i = 0;
        while (i < fmt_layer_.size() && !same_graphs(lay.fmt[(size_t) fmt_layer_[i]], lay.fmt[l])) ++i;
        if (i == fmt_layer_.size()) fmt_layer_.push_back((int64_t) l);
        fmt_of_[l] = (int) i;
    }
    buckets_ = bucket_sizes((int) cap_);
    bucket_of_.assign((size_t) cap_ + 1, 0);
    for (int g = 1, b = 0; g <= (int) cap_; ++g) {
        if (g > buckets_[(size_t) b]) ++b;
        bucket_of_[(size_t) g] = (uint8_t) b;
    }
    graphs_.clear();
    graphs_.resize(fmt_layer_.size() * buckets_.size() * kKinds);
    return capture(kOwn, err);
}

bool TierGpu::init_prefetch(int slots, uint64_t blob_bytes, std::string& err) {
    slots = std::min(slots, kPrefetchMax);
    if (slots <= 0) return true;
    OnDevice scope(dev_);
    if (!scope.ok) {
        err = "second GPU: prefetch slots: " + device_refused(dev_);
        return false;
    }
    pre_cap_ = (blob_bytes + 255) / 256 * 256;
    const cudaError_t e = !pre_s_.create(cudaStreamNonBlocking)      ? pre_s_.refusal()
                          : !pre_ev_.create(cudaEventDisableTiming)  ? pre_ev_.refusal()
                          : !d_pre_.alloc((size_t) slots * pre_cap_) ? d_pre_.refusal()
                                                                     : cudaSuccess;
    if (e != cudaSuccess) {
        err = std::string("second GPU: prefetch slots: ") + cudaGetErrorString(e);
        return false;
    }
    pre_max_ = slots;
    return capture(kPrefetchFirst, err) && capture(kPrefetchAfter, err);
}

bool TierGpu::prefetch(int64_t layer, const int32_t* ids, const uint8_t* const* src, int n, uint64_t bytes,
                       std::string& err) {
    if (n <= 0) return true;
    if (n > pre_max_ || bytes > pre_cap_) {
        err = "second GPU: a prefetch does not fit its slots";
        return false;
    }
    OnDevice scope(dev_);
    void* dst[kPrefetchMax];
    size_t size[kPrefetchMax];
    for (int i = 0; i < n; ++i) {
        dst[i] = d_pre_.as<uint8_t>() + (size_t) i * pre_cap_;
        size[i] = (size_t) bytes;
    }
    if (cudaStreamWaitEvent(pre_s_, ev_, 0) != cudaSuccess ||   // the last submitted layer may read the slots
        !copy_blobs(dst, (const void* const*) src, size, (size_t) n, pre_s_) ||
        cudaEventRecord(pre_ev_, pre_s_) != cudaSuccess) {
        err = std::string("second GPU: prefetch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(pre_s_);   // submit now, not at the next driver call
    pre_layer_ = layer;
    pre_n_ = n;
    for (int i = 0; i < n; ++i) pre_ids_[i] = ids[i];
    prefetch_copied += n;
    return true;
}

bool TierGpu::same_graphs(const lamina::kernels::cpu::NativeFmt& a, const lamina::kernels::cpu::NativeFmt& b) {
    return a.gu_type == b.gu_type && a.d_type == b.d_type && a.gpu_gu_act() == b.gpu_gu_act() &&
           a.gpu_d_act() == b.gpu_d_act() && a.q5k_fma == b.q5k_fma;
}

bool TierGpu::capture(int kind, std::string& err) {
    const OnDevice scope(dev_);
    for (size_t fi = 0; fi < fmt_layer_.size(); ++fi)
        for (size_t bi = 0; bi < buckets_.size(); ++bi)
            if (!record_graph(lay_->fmt[(size_t) fmt_layer_[fi]], buckets_[bi], kind == kOwn ? 0 : 1,
                              kind != kPrefetchAfter, graphs_[(fi * buckets_.size() + bi) * kKinds + (size_t) kind],
                              err))
                return false;
    return true;
}

cudaGraphExec_t TierGpu::graph(int64_t layer, int groups, int kind) const {
    const size_t at = ((size_t) fmt_of_[(size_t) layer] * buckets_.size() + bucket_of_[(size_t) groups]) * kKinds;
    return graphs_[at + (size_t) kind].get();
}

bool TierGpu::record_graph(const lamina::kernels::cpu::NativeFmt& f, int groups, int part, bool prep, GraphExec& exec,
                           std::string& err) {
    const int gu_type = f.gu_type, d_type = f.d_type, gu_act = f.gpu_gu_act(), d_act = f.gpu_d_act();
    lamina::kernels::NativeExpertLayout L =
        lamina::kernels::native_expert_layout(gu_type, d_type, n_embd_, n_ff_, gu_act, d_act);
    L.q5k_fma = f.q5k_fma;
    if (lamina::kernels::cpu::tq_supported(d_type)) {   // the trellis formats are Hadamard-folded (core::PackImage)
        L.had_block = lay_->rotation().block;
        L.d_signs = d_signs_.as<float>();
    }
    const PlanLayout P(cap_);
    const auto* pi = d_plan_.as<const int32_t>();
    const auto* p64 = (const unsigned long long*) (pi + P.ptr);
    const int64_t act_bytes = act_row_bytes(L.gu_act, n_embd_);
    const auto record = [&] {
        if (prep) {
            // one kernel copies the plan and the activations in (a copy node costs ~15 us on this link: one each
            // made a share's rows ~10 us later); the grouped kernels read the group count from the plan and skip the
            // groups past it
            const lamina::kernels::MappedCopy in[2] = {{d_plan_, plan_.d, (int64_t) P.bytes / 4},
                                                       {d_xq_, x_.d, (max_t_ * act_bytes / 4 + 3) & ~3ll}};
            lamina::kernels::copy_from_mapped_multi(in, 2, s_);
        }
        lamina::kernels::native_expert_grouped(L, p64 + part * cap_, pi + P.starts[part], pi + part, pi + P.dst,
                                               pi + P.tok, groups, cap_, d_xq_.as<uint8_t>(), act_bytes,
                                               d_scratch_.get(), d_rows_.as<float>(), s_);
        lamina::kernels::native_expert_rows_out(d_rows_.as<float>(), pi + part, pi + P.starts[part], pi + P.dst,
                                                n_embd_, cap_, (float* const*) (p64 + 2 * cap_),
                                                (uint32_t* const*) (p64 + 2 * cap_ + 1 + part), pi + 2,
                                                d_count_.as<unsigned>(), s_);
        return true;
    };
    return capture_graph(s_, exec, "second GPU: a share's graph", err, record);
}

// the plan: the experts in its cache first (part 0), then the prefetched ones (part 1), their entries in that order
void TierGpu::fill_plan(const TierShare& share, float* out, uint32_t* flag, uint32_t ring, int ng[2]) {
    const PlanLayout P(cap_);
    auto* pi = (int32_t*) plan_.h;
    auto* p64 = (unsigned long long*) (pi + P.ptr);
    int e = 0;
    for (int part = 0; part < 2; ++part) {
        int32_t* st = pi + P.starts[part];
        for (int g = 0; g < share.n_groups; ++g) {
            const int32_t slot = share.slots[g];
            const bool pre = is_prefetch(slot);
            if (pre != (part == 1)) continue;
            p64[(size_t) part * (size_t) cap_ + (size_t) ng[part]] =
                pre ? (unsigned long long) (d_pre_.as<uint8_t>() + (size_t) prefetch_index(slot) * pre_cap_)
                    : (unsigned long long) cache_.device_slot(slot);
            st[ng[part]++] = e;
            for (int j = share.starts[g]; j < share.starts[g + 1]; ++j, ++e) {
                pi[P.dst + e] = share.entries[j];
                pi[P.tok + e] = (int32_t) (share.entries[j] / k_);
            }
        }
        st[ng[part]] = e;
        pi[part] = ng[part];
    }
    pi[2] = (int32_t) ring;
    p64[2 * cap_] = (unsigned long long) out;
    p64[2 * cap_ + 1] = ng[1] == 0 ? (unsigned long long) flag : 0;   // the last launch raises it
    p64[2 * cap_ + 2] = ng[1] > 0 ? (unsigned long long) flag : 0;
}

bool TierGpu::submit(int64_t layer, const uint8_t* x, int64_t x_stride, int n_tok, const TierShare& share, float* out,
                     uint32_t* flag, uint32_t ring, std::string& err) {
    if (share.n_groups <= 0 || share.n_groups > cap_ || share.starts[share.n_groups] > cap_ || n_tok > max_t_) {
        err = "second GPU: a layer's share is out of range";
        return false;
    }
    cudaError_t q;
    while ((q = cudaEventQuery(ev_)) == cudaErrorNotReady) platform::cpu_relax();
    if (q != cudaSuccess) {
        err = std::string("second GPU: ") + cudaGetErrorString(q);
        return false;
    }
    int ng[2] = {0, 0};
    fill_plan(share, out, flag, ring, ng);
    const auto& f = lay_->fmt[(size_t) layer];
    const int64_t act_bytes = act_row_bytes(f.gpu_gu_act(), n_embd_);
    for (int t = 0; t < n_tok; ++t)
        std::memcpy(x_.h + (size_t) t * act_bytes, x + (size_t) t * x_stride, (size_t) act_bytes);
    OnDevice scope(dev_);
    cudaGraphExec_t own = ng[0] > 0 ? graph(layer, ng[0], kOwn) : nullptr;
    cudaGraphExec_t pre = ng[1] > 0 ? graph(layer, ng[1], ng[0] == 0 ? kPrefetchFirst : kPrefetchAfter) : nullptr;
    if ((own != nullptr && cudaGraphLaunch(own, s_) != cudaSuccess) ||
        (pre != nullptr &&
         (cudaStreamWaitEvent(s_, pre_ev_, 0) != cudaSuccess || cudaGraphLaunch(pre, s_) != cudaSuccess)) ||
        cudaEventRecord(ev_, s_) != cudaSuccess) {
        err = std::string("second GPU: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ++layers;
    experts += share.n_groups;
    entries_done += share.starts[share.n_groups];
    prefetch_used += ng[1];
    return true;
}

bool TierGpu::healthy(std::string& err) const {
    const cudaError_t q = cudaEventQuery(ev_);
    if (q == cudaSuccess || q == cudaErrorNotReady) return true;
    err = std::string("second GPU: ") + cudaGetErrorString(q);
    return false;
}

}   // namespace lamina::core
