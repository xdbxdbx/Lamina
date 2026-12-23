// src/prefill/experts.cpp - see include/lamina/prefill/experts.hpp.
#include "lamina/prefill/experts.hpp"

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/poll_wait.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/prefill/gemm.hpp"
#include "lamina/prefill/kernels.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>

namespace lamina::prefill {
namespace {

// a remote runner's GPU current for one call (`m.remote`), the caller's again afterwards: the main GPU's for the prompt
// path's thread, a later stage's own on its thread (prefill/split.hpp)
using lamina::core::device_refused;
using lamina::core::OnDevice;

/// A token's routed experts at most, of any compiled shape (core::kCompiledShapes): the capacity of a chunk's (token,
/// expert) rows; the routing's own count is the run's
constexpr int64_t max_experts_used() {
    int64_t k = 0;
    for (const core::ModelGeometry& s : core::kCompiledShapes) k = std::max(k, s.n_expert_used);
    return k;
}
constexpr int64_t K = max_experts_used();
/// The experts' widths, the layout's (every layer's are the model's, core::PackImage): their input and output N, their
/// hidden FF, gate and up's FF2
struct Widths {
    int64_t N, FF, FF2;
};
Widths widths(const lamina::kernels::cpu::ExpertLayout& lay) {
    return {lay.fmt[0].n_embd, lay.fmt[0].n_ff, 2 * lay.fmt[0].n_ff};
}
// Batches of consecutive ids, at most G experts and ROWS rows (an expert with more rows is a batch of its own, in
// pieces of ROWS).  Per-expert launches made the host, not the GPU, the limit (~10 calls for each of ~500 experts a
// layer); with ROWS 4096 the second GPU's share of a 16K chunk still took ~9-13 ms of launches a layer, which the main
// GPU waited for (8192: 2.8-3.6% off a 16K prompt; G 32 on top: <= 0.6%).
constexpr int G = 16;
static_assert(G <= mmq::kGatherGroupMax, "a batch's experts gathered in one launch");
constexpr int64_t ROWS = 8192;
static_assert(ExpertRunner::kInputPieceTokens <= ROWS, "a piece's experts all on MMQ (rounds_input)");
constexpr int64_t IDENT_ROWS = mmq::ids_table_rows(ROWS);   // MMQ's row map: what a launch of ROWS rows reads
constexpr int SLOTS = 2;                                    // batches in staging: the copies of
                                                            // one overlap the work on the other
constexpr size_t GEMM_WS = 8u << 20;                        // the FP16 products' scratch (an expert
                                                            // in pieces: its last, short piece)
constexpr int NPTR = 7;                                     // per-expert device pointers: blob,
                                                            // xs, gate/up, gu, h, down, d

// Bump allocation from a region; without one it only counts (bytes_needed).
using Alloc = core::Bump;   // (its cap set where it carves)

size_t blob_cap(const lamina::kernels::cpu::ExpertLayout& lay) { return ((size_t) lay.max_blob + 255) & ~(size_t) 255; }
// a blob's bytes in the copy-ahead area: the cache slots' stride, the room after it for the bytes the down product
// reads past its matrix (run_layer)
uint64_t area_stride(const lamina::kernels::cpu::ExpertLayout& lay, int64_t layer) {
    return (uint64_t) core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(layer));
}

// the pinned upload block: NPTR x n_expert pointers, then the adds (at most 3 per row, 2 per expert) with each
// batch's row bounds (2 per expert), rows, weights
size_t adds_cap(int64_t chunk, int64_t n_expert) { return (size_t) (chunk * K * 3 + n_expert * 4); }

// a native layer whose expert types llama.cpp's MMQ covers takes it (LAMINA_PREFILL_MMQ=0: FP16 for every layer)
bool mmq_layer(const lamina::kernels::cpu::NativeFmt& f) {
    static const bool on = [] {
        const char* e = std::getenv("LAMINA_PREFILL_MMQ");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on && mmq::supported(f.gu_type) && mmq::supported(f.d_type);
}
bool mmq_any(const lamina::kernels::cpu::ExpertLayout& lay) {
    for (const auto& f : lay.fmt)
        if (mmq_layer(f)) return true;
    return false;
}
size_t up_bytes(int64_t chunk, int64_t n_expert) {
    return (size_t) NPTR * (size_t) n_expert * sizeof(void*) + (adds_cap(chunk, n_expert) + (size_t) chunk * K * 2) * 4;
}

}   // namespace

struct ExpertRunner::Impl {
    int dev = -1, main = 0;
    bool remote = false, streams = false;
    bool incremental = false;   // host-pumped copies; independent of link bandwidth
    TransferPolicy transfer;
    double overlap_us = TransferWindow::kBootstrapUs, bound_overlap_us = TransferWindow::kBootstrapUs;
    std::function<bool()> pace;   // set_pace
    double shift = 0.0;           // set_shift
    core::ExpertSource* src = nullptr;
    const lamina::kernels::cpu::ExpertLayout* lay = nullptr;   // the source's
    const core::ExpertCache* cache = nullptr;
    const int32_t* res = nullptr;
    int64_t n_expert = 0, max_chunk = 0, T = 0;   // T: the chunk the buffers are bound for
    cudaStream_t s = nullptr;                     // its products': the caller's, or (remote) own_s
    core::Stream own_s, copy;
    core::Event copied[SLOTS], used[SLOTS];
    std::vector<core::Event> piece_ev;   // remote: a piece of the sums is in host_sum
    core::Event t0, t1;                  // the previous layer's GPU time (remote), read at the next one
    bool timed = false, live[SLOTS] = {};
    Gemm gemm;
    std::unique_ptr<mmq::Context> mmq_ctx;   // the MMQ layers' launches (null: none)
    core::DeviceBuffer owned;                // the buffers' own allocation (no region)
    uint64_t owned_bytes = 0;
    uint16_t *input = nullptr, *xs = nullptr, *hh = nullptr, *dq_gu = nullptr, *dq_d = nullptr;
    float *sum = nullptr, *w = nullptr, *gu = nullptr, *d = nullptr;
    int32_t* rows_src = nullptr;
    int32_t* adds = nullptr;    // per batch: its tokens, their row lists'
                                // starts, the row lists (moe_gather_add), bounds
    uint8_t* xq = nullptr;      // MMQ: a batch's rows as q8_1 (gate/up's input, then down's)
    int32_t* ident = nullptr;   // MMQ: the identity row map
    // the rotated experts' sign vectors on this GPU, n_embd and n_ff floats (null: identity, none)
    core::DeviceBuffer had_sx, had_sh;
    std::vector<int32_t> mark, first, count;
    uint8_t* stage[SLOTS] = {};
    void** ptrs = nullptr;   // NPTR arrays of n_expert device pointers
    // a call's uploads, staged in pinned memory (a pageable copy blocks the host behind queued expert copies):
    // [pointers | adds | rows | weights], for chunks of up to max_chunk tokens; two blocks, calls alternating (a
    // layer's second pass would wait on the host for the first one's upload)
    core::HostAlloc h_up[2];
    core::Event up_done[2];   // the block's uploads have been read
    bool up_live[2] = {};
    int up_cur = 0;
    uint16_t* h_input = nullptr;   // its own (h_input_own) or another runner's (set_host_input)
    core::HostAlloc h_input_own, h_sum;
    // set_peer: the caller's input rows and sums buffer on its GPU (`main`), crossed by peer copies (null: through
    // h_input and h_sum), each way on a stream of its own (made at the first set_peer): over the slower link a copy
    // takes ~8x the staging's leg on this GPU's, and on `s` the two ways and the products would run one after the
    // other where the staging's legs on the caller's GPU ran beside them.  in_ev[k]: piece k of the input is here;
    // sum_ev[k]: piece k of the sums is in `input` (in FP16), and piece_ev[k] then after their copy out
    const uint16_t* peer_in = nullptr;
    const void* peer_q8 = nullptr;
    bool in_q8 = false;   // stage_input's rows are round_input's
    uint16_t* peer_sum = nullptr;
    core::Stream px_in, px_out;
    std::vector<core::Event> in_ev, sum_ev;
    // a layer's blobs copied ahead: at pre_off[e] in `pre` (-1: not there), covered by event pre_ev[pre_grp[e]] (its
    // piece); pre_list the experts to copy in order, pre_next the next one, pre_at the area's next free byte
    uint8_t* pre = nullptr;
    uint64_t pre_cap = 0, pre_end = 0, pre_at = 0, piece_bytes = 0;   // pre_end: copies ahead; pre_cap: reuse too
    int64_t pre_layer = -1;
    std::vector<int64_t> pre_off;
    std::vector<int32_t> pre_grp, pre_list;
    size_t pre_next = 0;
    int32_t pre_pieces = 0;
    // keep_for_pass: the layer's experts its second pass reads too (keep), and those placed in the area that their
    // batch's staging copies have yet to copy there (pre_due), then covered by pre_ev[pre_grp[e]]
    std::vector<uint8_t> keep, pre_due;
    bool pre_gate = false;   // the layer's first piece waits for the area's last reader
    std::vector<core::Event> pre_ev;
    core::Event pre_used;   // the last read of the area
    bool pre_live = false;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    // its streams' work done and the MMQ context ended (a legacy pool's end makes its GPU current) with its GPU
    // current, before its owners give back what they read
    ~Impl() {
        const OnDevice on(dev, remote);
        for (cudaStream_t x : {s, copy.get(), px_in.get(), px_out.get()})
            if (x != nullptr) cudaStreamSynchronize(x);
        mmq_ctx.reset();
    }

    // the same sequence counted (bytes_needed) or carved
    static void carve(Alloc& a, const lamina::kernels::cpu::ExpertLayout& lay, int64_t T, int64_t n_expert, bool remote,
                      bool streams, Impl* m, void** ws) {
        const auto [N, FF, FF2] = widths(lay);
        const size_t t = (size_t) T;
        uint16_t* input = remote ? a.take<uint16_t>(t * N) : nullptr;
        float* sum = remote ? a.take<float>(t * N) : nullptr;
        int32_t* rows_src = a.take<int32_t>(t * K);
        float* w = a.take<float>(t * K);
        int32_t* adds = a.take<int32_t>(adds_cap(T, n_expert));
        uint16_t* xs = a.take<uint16_t>((size_t) ROWS * N);
        float* gu = a.take<float>((size_t) ROWS * FF2);
        uint16_t* hh = a.take<uint16_t>((size_t) ROWS * FF);
        float* d = a.take<float>((size_t) ROWS * N);
        uint16_t* dq_gu = a.take<uint16_t>((size_t) G * FF2 * N);
        uint16_t* dq_d = a.take<uint16_t>((size_t) G * N * FF);
        uint8_t* stage[SLOTS] = {};   // G blobs and the room after the last for down's over-read (run_layer)
        if (streams)
            for (auto& p : stage) p = a.take<uint8_t>((size_t) G * blob_cap(lay) + core::ExpertCache::kSlotGuard);
        void** ptrs = a.take<void*>((size_t) NPTR * (size_t) n_expert);
        *ws = a.take<uint8_t>(GEMM_WS);
        const bool q = mmq_any(lay);
        uint8_t* xq = q ? a.take<uint8_t>(mmq::q8_bytes(ROWS, N)) : nullptr;
        int32_t* ident = q ? a.take<int32_t>((size_t) IDENT_ROWS) : nullptr;
        if (m == nullptr) return;
        m->xq = xq;
        m->ident = ident;
        m->input = input;
        m->sum = sum;
        m->rows_src = rows_src;
        m->w = w;
        m->adds = adds;
        m->xs = xs;
        m->gu = gu;
        m->hh = hh;
        m->d = d;
        m->dq_gu = dq_gu;
        m->dq_d = dq_d;
        for (int i = 0; i < SLOTS; ++i) m->stage[i] = stage[i];
        m->ptrs = ptrs;
    }
};

ExpertRunner::ExpertRunner() : impl_(new Impl) {}

ExpertRunner::~ExpertRunner() = default;
ExpertRunner::ExpertRunner(ExpertRunner&&) noexcept = default;
ExpertRunner& ExpertRunner::operator=(ExpertRunner&&) noexcept = default;

uint64_t ExpertRunner::bytes_needed(const lamina::kernels::cpu::ExpertLayout& lay, int64_t chunk, int64_t n_expert,
                                    bool remote, bool streams) {
    Alloc a;
    void* ws = nullptr;
    Impl::carve(a, lay, chunk, n_expert, remote, streams, nullptr, &ws);
    return a.used;
}

bool ExpertRunner::init(int device, int main_device, void* stream, core::ExpertSource* src,
                        const core::ExpertCache* cache, const int32_t* res, int64_t n_expert, int64_t max_chunk,
                        bool streams, std::string& err) {
    Impl& m = *impl_;
    m.dev = device;
    m.main = main_device;
    m.remote = stream == nullptr;
    m.streams = streams;
    m.incremental = m.incremental || m.remote;
    m.piece_bytes = m.transfer.piece_bytes();
    m.src = src;
    m.lay = &src->layout();
    m.cache = cache;
    m.res = res;
    m.n_expert = n_expert;
    m.max_chunk = max_chunk;
    m.mark.assign((size_t) max_chunk, -1);
    m.first.resize((size_t) max_chunk);
    m.count.resize((size_t) max_chunk);
    OnDevice on(device, m.remote);
    if (!on.ok) {
        err = "prompt experts: " + device_refused(device);
        return false;
    }
    bool ok = m.t0.create(cudaEventDefault) && m.t1.create(cudaEventDefault);
    for (int i = 0; ok && i < 2; ++i)
        ok = m.up_done[i].create(cudaEventDisableTiming) &&
             m.h_up[i].alloc(up_bytes(max_chunk, n_expert), cudaHostAllocDefault);
    // a remote runner's work is on the main GPU's path: its kernels go first on a GPU that runs another stage too
    // (prefill/split.hpp)
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (m.remote) ok = ok && m.own_s.create(cudaStreamNonBlocking, greatest);
    m.s = m.remote ? m.own_s.get() : (cudaStream_t) stream;
    if (streams) {
        ok = ok && m.copy.create(cudaStreamNonBlocking);
        for (int i = 0; ok && i < SLOTS; ++i)
            ok = m.copied[i].create(cudaEventDisableTiming) && m.used[i].create(cudaEventDisableTiming);
        // a piece holds at least one expert
        ok = ok && core::create_events(m.pre_ev, (size_t) n_expert, cudaEventDisableTiming) &&
             m.pre_used.create(cudaEventDisableTiming);
        m.pre_off.assign((size_t) n_expert, -1);
        m.pre_grp.assign((size_t) n_expert, 0);
        m.keep.assign((size_t) n_expert, 0);
        m.pre_due.assign((size_t) n_expert, 0);
    }
    if (!ok) {
        if (err.empty()) err = "prompt experts: streams or events";
        return false;
    }
    m.gemm.init(m.s);
    if (mmq_any(*m.lay)) m.mmq_ctx = std::make_unique<mmq::Context>();
    // the input and the sums: pinned and portable, both GPUs copy them
    const int64_t N = widths(*m.lay).N;
    if (m.remote) {
        if (!m.h_input_own.alloc((size_t) max_chunk * N * 2, cudaHostAllocPortable) ||
            !m.h_sum.alloc((size_t) max_chunk * N * 2, cudaHostAllocPortable)) {
            err = "prompt experts: pinned input and sum buffers";
            return false;
        }
        m.h_input = m.h_input_own.as<uint16_t>();
    }
    // the rotated experts' sign vectors (hadamard.hpp): this GPU's copies, given back with the runner
    const int64_t FF = widths(*m.lay).FF;
    for (const auto& [d, width] : {std::pair<core::DeviceBuffer*, int64_t>{&m.had_sx, N}, {&m.had_sh, FF}})
        if (const float* h = m.lay->rotation().signs_of((int) width);
            h != nullptr &&
            (!d->alloc((size_t) width * sizeof(float)) ||
             cudaMemcpy(d->get(), h, (size_t) width * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
            err = "prompt experts: the experts' sign vectors";
            return false;
        }
    return true;
}

bool ExpertRunner::bind(void* region, uint64_t bytes, int64_t chunk, std::string& err, void* area,
                        uint64_t area_bytes) {
    Impl& m = *impl_;
    OnDevice on(m.dev, m.remote);
    m.pre_layer = -1;
    m.bound_overlap_us = m.overlap_us;
    if (region == nullptr) {   // its own buffers, allocated once for the longest chunk, carved for this one
        if (m.owned == nullptr) {
            const uint64_t need = bytes_needed(*m.lay, m.max_chunk, m.n_expert, m.remote, m.streams);
            if (!m.owned.alloc(need)) {
                err = "prompt experts: " + std::to_string(need >> 20) + " MiB of device buffers";
                return false;
            }
            m.owned_bytes = need;
        }
        region = m.owned;
        bytes = m.owned_bytes;
    }
    if (chunk > m.max_chunk) {
        err = "prompt experts: a chunk longer than the one they were set up for";
        return false;
    }
    Alloc a;
    a.base = (uint8_t*) region;
    a.cap = bytes;
    void* ws = nullptr;
    Impl::carve(a, *m.lay, chunk, m.n_expert, m.remote, m.streams, &m, &ws);
    if (!a.ok) {
        err = "prompt experts: their buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    m.gemm.set_buffers(nullptr, 0, ws, GEMM_WS);
    m.T = chunk;
    if (area == nullptr && region != m.owned && bytes > a.used) {
        area = (uint8_t*) region + a.used;
        area_bytes = bytes - a.used;
    }
    m.pre = m.streams ? (uint8_t*) area : nullptr;
    m.pre_cap = m.pre != nullptr ? area_bytes : 0;
    return true;
}

uint64_t ExpertRunner::bytes_for(int64_t chunk, const int32_t* skip) const {
    const Impl& m = *impl_;
    return bytes_needed(*m.lay, chunk, m.n_expert, m.remote, m.streams) + prefetch_area(chunk, skip);
}

uint64_t ExpertRunner::prefetch_area(int64_t chunk, const int32_t* skip) const {
    const Impl& m = *impl_;
    const double shift = chunk >= kShiftMinTokens ? m.shift : 0.0;
    return m.transfer.storage_bytes(chunk, prefetch_need(*m.lay, m.res, skip, m.n_expert, m.streams, shift),
                                    m.overlap_us, m.remote && chunk > kInputPieceTokens);
}

uint64_t ExpertRunner::prefetch_need(const int32_t* skip) const {
    const Impl& m = *impl_;
    return prefetch_need(*m.lay, m.res, skip, m.n_expert, m.streams, m.shift);
}

void ExpertRunner::set_shift(double fraction) { impl_->shift = std::min(1.0, std::max(0.0, fraction)); }
void ExpertRunner::set_incremental(bool on) { impl_->incremental = on; }
void ExpertRunner::set_transfer(TransferPolicy policy) { impl_->transfer = policy; }
void ExpertRunner::set_overlap(double us) { impl_->overlap_us = us; }
void ExpertRunner::set_pace(std::function<bool()> f) { impl_->pace = std::move(f); }

uint64_t ExpertRunner::prefetch_need(const lamina::kernels::cpu::ExpertLayout& lay, const int32_t* res,
                                     const int32_t* skip, int64_t n_expert, bool streams, double shift) {
    if (!streams) return 0;
    uint64_t most = 0;
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        const uint64_t stride = area_stride(lay, l);
        uint64_t sum = 0;
        int64_t held = 0;   // by the other GPU (`skip`): --prompt-shift's share of them streams here too
        for (int64_t e = 0; e < n_expert; ++e) {
            const size_t i = (size_t) (l * n_expert + e);
            if ((res == nullptr || res[i] < 0) && (skip == nullptr || skip[i] < 0)) sum += stride;
            held += skip != nullptr && skip[i] >= 0;
        }
        sum += (uint64_t) (shift * (double) held) * stride;
        most = std::max(most, sum);
    }
    return most + most / 10;   // the slots lent for the prompt make a few more experts stream
}

bool ExpertRunner::prefetch_begin(int64_t layer, int64_t chunk, const std::vector<int32_t>& experts, std::string& err) {
    Impl& m = *impl_;
    m.pre_list.clear();
    m.pre_next = 0;
    m.pre_at = 0;
    m.pre_pieces = 0;
    m.pre_layer = -1;
    if (m.pre_cap == 0) return true;
    std::fill(m.pre_off.begin(), m.pre_off.end(), -1);
    std::fill(m.keep.begin(), m.keep.end(), 0);
    std::fill(m.pre_due.begin(), m.pre_due.end(), 0);
    m.pre_layer = layer;
    m.pre_end = std::min(m.pre_cap, m.transfer.area_cap(chunk, m.bound_overlap_us));
    const int32_t* res = m.res && m.cache ? m.res + (size_t) layer * (size_t) m.n_expert : nullptr;
    for (int32_t e : experts)
        if (!(res && res[e] >= 0)) m.pre_list.push_back(e);
    m.pre_gate = m.pre_live;
    if (m.incremental) return true;   // in pieces while the prompt path waits for the GPU (prefetch_next)
    m.pre_list.resize(std::min<size_t>(m.pre_list.size(), (size_t) (m.pre_end / area_stride(*m.lay, layer))));
    std::sort(m.pre_list.begin(), m.pre_list.end());
    while (prefetch_left())
        if (!prefetch_next(err)) return false;
    return true;
}

bool ExpertRunner::prefetch_left() const {
    const Impl& m = *impl_;
    if (m.pre_layer < 0 || m.pre_next >= m.pre_list.size()) return false;
    return m.pre_at + area_stride(*m.lay, m.pre_layer) <= m.pre_end;
}

void ExpertRunner::keep_for_pass(const std::vector<int32_t>& experts) {
    Impl& m = *impl_;
    if (m.pre_layer < 0) return;
    for (int32_t e : experts) m.keep[(size_t) e] = 1;
}

int ExpertRunner::prefetch_pending() const {
    const Impl& m = *impl_;
    int n = 0;
    for (int32_t k = m.pre_pieces - 1; k >= 0; --k, ++n)   // pieces land in order
        if (cudaEventQuery(m.pre_ev[(size_t) k]) == cudaSuccess) break;
    return n;
}

bool ExpertRunner::prefetch_next(std::string& err) {
    Impl& m = *impl_;
    if (!prefetch_left()) return true;
    OnDevice on(m.dev, m.remote);
    const int64_t layer = m.pre_layer;
    const size_t bb = (size_t) m.lay->blob_bytes(layer);
    const size_t stride = (size_t) area_stride(*m.lay, layer);
    if (m.pre_gate) {   // the previous layer's batches have read the area
        // pieces go out once they have: a copy queued behind a wait holds up every copy queued after it on this GPU's
        // copy engine (another stage's too, prefill/split.hpp); the main GPU's, all queued at once, wait there
        if (m.incremental) {
            const cudaError_t q = cudaEventQuery(m.pre_used);
            if (q == cudaErrorNotReady) return true;
            if (q != cudaSuccess) {
                err = std::string("prompt experts: ") + cudaGetErrorString(q);
                return false;
            }
        } else {
            cudaStreamWaitEvent(m.copy, m.pre_used, 0);
        }
        m.pre_gate = false;
    }
    std::vector<void*> dst;
    std::vector<const void*> srcs;
    std::vector<size_t> bytes;
    bool pinned = true;
    for (uint64_t piece = 0;
         m.pre_next < m.pre_list.size() && piece < m.piece_bytes && m.pre_at + stride <= m.pre_end;) {
        const int32_t e = m.pre_list[m.pre_next++];
        const uint8_t* b = m.src->blob(layer, e);
        if (b == nullptr) {
            err = "prompt experts: the expert source has no blob";
            return false;
        }
        pinned = pinned && m.src->pinned(layer, e);
        dst.push_back(m.pre + m.pre_at);
        srcs.push_back(b);
        bytes.push_back(bb);
        m.pre_off[(size_t) e] = (int64_t) m.pre_at;
        m.pre_grp[(size_t) e] = m.pre_pieces;
        m.pre_at += stride;
        piece += stride;
        ++experts_prefetched;
        ++experts_streamed;
    }
    (void) core::copy_runs(dst.data(), srcs.data(), bytes.data(), dst.size(), pinned, m.copy);
    cudaEventRecord(m.pre_ev[(size_t) m.pre_pieces++], m.copy);
    (void) cudaStreamQuery(m.copy);   // submitted now, not at the next driver call
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("prompt experts: prefetch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

uint16_t* ExpertRunner::host_input() const { return impl_->h_input; }
uint16_t* ExpertRunner::host_sum() const { return impl_->h_sum.as<uint16_t>(); }

void ExpertRunner::set_host_input(uint16_t* host) {
    Impl& m = *impl_;
    if (host == m.h_input) return;
    m.h_input_own.reset();
    m.h_input = host;
}

void ExpertRunner::set_peer(const uint16_t* input, uint16_t* sums, const void* input_q8) {
    Impl& m = *impl_;
    m.peer_in = m.remote ? input : nullptr;
    m.peer_q8 = m.remote ? input_q8 : nullptr;
    m.peer_sum = m.remote ? sums : nullptr;
    if ((m.peer_in == nullptr && m.peer_sum == nullptr) || m.px_in != nullptr) return;
    OnDevice on(m.dev, m.remote);
    int least = 0, greatest = 0;   // (the runner's own work goes first: s's priority)
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    const size_t pieces = (size_t) ((m.max_chunk + kInputPieceTokens - 1) / kInputPieceTokens);
    bool ok = m.px_in.create(cudaStreamNonBlocking, greatest) && m.px_out.create(cudaStreamNonBlocking, greatest) &&
              core::create_events(m.in_ev, pieces, cudaEventDisableTiming) &&
              core::create_events(m.sum_ev, pieces, cudaEventDisableTiming);
    while (ok && m.piece_ev.size() < pieces) {
        ok = m.piece_ev.emplace_back().create(cudaEventDisableTiming);
        if (!ok) m.piece_ev.pop_back();
    }
    if (!ok) {   // through host memory, as without peer access; nothing of it kept (px_in: made in full)
        m.px_in.reset();
        m.px_out.reset();
        m.in_ev.clear();
        m.sum_ev.clear();
        m.peer_in = nullptr;
        m.peer_sum = nullptr;
    }
}
bool ExpertRunner::peer() const { return impl_->peer_sum != nullptr; }
int ExpertRunner::device() const { return impl_->dev; }

bool ExpertRunner::holds(int64_t layer, int32_t e) const {
    const Impl& m = *impl_;
    return m.res != nullptr && m.cache != nullptr && m.res[(size_t) layer * (size_t) m.n_expert + (size_t) e] >= 0;
}

bool ExpertRunner::rounds_input(int64_t layer) const {
    const Impl& m = *impl_;
    const int64_t N = widths(*m.lay).N;   // (a padded row that outgrew its FP16 would not fit the input's buffers)
    return m.mmq_ctx != nullptr && mmq_layer(m.lay->fmt[(size_t) layer]) && mmq::q8_row_bytes(N) <= (size_t) N * 2;
}

void ExpertRunner::round_input(int64_t layer, const uint16_t* x, void* out, int64_t rows) {
    const Impl& m = *impl_;
    const auto& f = m.lay->fmt[(size_t) layer];
    const int64_t N = widths(*m.lay).N;
    mmq::quantize_rows_f16(x, out, f.gu_type, N, N, rows, m.s, f.had_gu ? m.had_sx.as<float>() : nullptr);
}

cudaEvent_t ExpertRunner::piece_done(int64_t k) const { return impl_->piece_ev[(size_t) k]; }

void ExpertRunner::stage_input(int64_t t0, int64_t rows, cudaEvent_t ready, bool q8) {
    Impl& m = *impl_;
    const int64_t N = widths(*m.lay).N;
    const size_t bytes = (size_t) rows * (q8 ? mmq::q8_row_bytes(N) : (size_t) N * 2);
    m.in_q8 = q8;   // (then t0 is 0)
    OnDevice on(m.dev, m.remote);
    if (m.peer_in != nullptr) {   // (the copy goes to the card whose context has the other's memory)
        // on its stream, once the rows are written there and the last layer's sums have left this piece of `input`
        const size_t k = (size_t) (t0 / kInputPieceTokens);
        if (k < m.piece_ev.size()) cudaStreamWaitEvent(m.px_in, m.piece_ev[k], 0);
        cudaStreamWaitEvent(m.px_in, ready, 0);
        const void* from = q8 ? m.peer_q8 : m.peer_in + t0 * N;
        cudaMemcpyPeerAsync(m.input + t0 * N, m.dev, from, m.main, bytes, m.px_in);
        cudaEventRecord(m.in_ev[k], m.px_in);
        return;
    }
    cudaStreamWaitEvent(m.s, ready, 0);   // behind the previous layer's sums, which pass through `input`
    cudaMemcpyAsync(m.input + t0 * N, m.h_input + t0 * N, bytes, cudaMemcpyHostToDevice, m.s);
}

bool ExpertRunner::run_layer(int64_t layer, int64_t T, int64_t t_begin, int64_t t_end, const ExpertPass& pass,
                             int64_t piece, const uint16_t* input, float* sum, std::string& err) {
    Impl& m = *impl_;
    const std::vector<int32_t>& experts = pass.experts;
    const std::vector<int32_t>& off = pass.off;
    const std::vector<int32_t>& src = pass.src;
    const std::vector<float>& w = pass.w;
    const size_t n_exp = experts.size(), n_rows = src.size();
    const int64_t pc = piece > 0 ? piece : T;
    if (T > m.T || off.size() != n_exp + 1 || w.size() != n_rows || (size_t) off.back() != n_rows ||
        n_rows > (size_t) T * K || n_exp > (size_t) m.n_expert || (!m.remote && (input == nullptr || sum == nullptr)) ||
        t_begin < 0 || t_begin >= t_end || t_end > T || t_begin % pc != 0) {
        err = "prompt experts: a layer's share is out of range";
        return false;
    }
    OnDevice on(m.dev, m.remote);
    const auto h0 = std::chrono::steady_clock::now();
    if (t_begin == 0) {
        if (m.timed && cudaEventQuery(m.t1) == cudaSuccess) {   // the previous layer (the main GPU waited for it)
            float ms = 0;
            cudaEventElapsedTime(&ms, m.t0, m.t1);
            ms_gpu += ms;
        }
        m.timed = false;
    }
    const auto& lay = *m.lay;
    const auto& f = lay.fmt[(size_t) layer];
    const auto [N, FF, FF2] = widths(lay);
    const int shape = core::shape_of_width(N);   // the kernels' instance of these widths
    const size_t bb = (size_t) lay.blob_bytes(layer);
    const size_t stride = (bb + 255) & ~(size_t) 255;   // staging: a run of arena blobs lands as one copy when equal
    const bool use_mmq = m.mmq_ctx != nullptr && mmq_layer(f);
    const size_t gub = use_mmq ? mmq::matrix_bytes(f.gu_type, FF2, N) : 0;
    const size_t db = use_mmq ? mmq::matrix_bytes(f.d_type, N, FF) : 0;
    // gate/up and down read in place by the MMQ, the blob being [gate | up | down] in its matrix bytes.  Down's 640
    // columns take MMQ's k loop `over` bytes past the matrix (tab_overread), whose values must be finite: they are
    // zeroed before each batch's down product, in the room each place keeps after a blob (a cache slot's guard, the
    // copy-ahead area's stride, the end of a staging slot) or in the start of the next blob staged, whose gate/up
    // product has run by then
    const bool gu_tab =
        use_mmq && f.up_off * 2 == gub && mmq::tab_takes(f.gu_type, FF2, N) && mmq::tab_overread(f.gu_type, N) == 0;
    const size_t over = gu_tab && f.down_off == gub && f.down_off + db == bb && mmq::tab_takes(f.d_type, N, FF)
                            ? mmq::tab_overread(f.d_type, FF)
                            : SIZE_MAX;
    const bool d_tab = over <= (size_t) core::ExpertCache::kSlotGuard;
    auto held = [&](int32_t e) -> int32_t {
        return m.res && m.cache ? m.res[(size_t) layer * (size_t) m.n_expert + (size_t) e] : -1;
    };
    auto pre = [&](int32_t e) -> int64_t { return m.pre_layer == layer ? m.pre_off[(size_t) e] : -1; };
    // ---- the batches, and every expert's device pointers (one upload)
    std::vector<std::pair<size_t, size_t>> batches;
    for (size_t j0 = 0; j0 < n_exp;) {
        size_t j1 = j0 + 1;
        int64_t rows = off[j0 + 1] - off[j0];
        if (rows <= ROWS)
            for (; j1 < n_exp && j1 - j0 < (size_t) G && rows + (off[j1 + 1] - off[j1]) <= ROWS; ++j1)
                rows += off[j1 + 1] - off[j1];
        batches.emplace_back(j0, j1);
        j0 = j1;
    }
    const int ub = m.up_cur;
    m.up_cur ^= 1;
    if (m.up_live[ub]) core::wait_event(m.up_done[ub]);   // the host block is free again
    const size_t E = (size_t) m.n_expert;                 // array stride
    void** P = m.h_up[ub].as<void*>();
    int32_t* h_adds = (int32_t*) (P + NPTR * E);
    int32_t* h_rows = h_adds + adds_cap(m.max_chunk, m.n_expert);
    float* h_w = (float*) (h_rows + (size_t) m.max_chunk * K);
    std::vector<int> rows_of(n_exp);
    const uint64_t a_stride = m.pre_layer == layer ? area_stride(*m.lay, layer) : 0;
    for (size_t b = 0; b < batches.size(); ++b) {
        const auto [j0, j1] = batches[b];
        size_t streamed = 0;
        for (size_t j = j0; j < j1; ++j) {
            const int64_t r = off[j] - off[j0];
            const int32_t e = experts[j], slot = held(e);
            if (slot < 0 && !m.streams) {
                err = "prompt experts: an expert its cache does not hold, and no staging";
                return false;
            }
            if (slot < 0 && pre(e) < 0 && a_stride > 0 && m.keep[(size_t) e] && m.pre_at + a_stride <= m.pre_cap) {
                // No copy ahead may have opened the gate (even one expert can exceed its time budget).
                if (m.pre_gate) {
                    const cudaError_t q = core::wait_event(m.pre_used);
                    if (q != cudaSuccess) {
                        err = std::string("prompt reuse: ") + cudaGetErrorString(q);
                        return false;
                    }
                    m.pre_gate = false;
                }
                m.pre_off[(size_t) e] = (int64_t) m.pre_at;   // keep_for_pass: its staging copies it into the area
                m.pre_at += a_stride;
                m.pre_due[(size_t) e] = 1;
            }
            P[0 * E + j] = slot >= 0              ? (void*) m.cache->device_slot(slot)
                           : pre(experts[j]) >= 0 ? (void*) (m.pre + pre(experts[j]))
                                                  : (void*) (m.stage[b % SLOTS] + streamed++ * stride);
            P[1 * E + j] = m.xs + r * N;
            P[2 * E + j] = m.dq_gu + (j - j0) * (size_t) (FF2 * N);
            P[3 * E + j] = m.gu + r * FF2;
            P[4 * E + j] = m.hh + r * FF;
            P[5 * E + j] = m.dq_d + (j - j0) * (size_t) (N * FF);
            P[6 * E + j] = m.d + r * N;
            rows_of[j] = off[j + 1] - off[j];
        }
    }
    // per batch, its tokens and each one's rows in order (a token may be routed to several of the batch's experts):
    // [tokens | starts (n + 1) | rows] at adds_at[b]
    std::vector<size_t> adds_at(batches.size()), bounds_at(batches.size());
    std::vector<int32_t> ntok(batches.size());
    size_t n_adds = 0;
    for (size_t b = 0; b < batches.size(); ++b) {
        const int32_t r0 = off[batches[b].first], r1 = off[batches[b].second];
        std::vector<int32_t> toks;
        for (int32_t r = r0; r < r1; ++r) {
            const int32_t t = src[(size_t) r];
            if (m.mark[(size_t) t] != (int32_t) b) {
                m.mark[(size_t) t] = (int32_t) b;
                m.first[(size_t) t] = (int32_t) toks.size();
                m.count[(size_t) toks.size()] = 0;
                toks.push_back(t);
            }
            ++m.count[(size_t) m.first[(size_t) t]];
        }
        const size_t nt = toks.size(), at = n_adds;
        adds_at[b] = at;
        ntok[b] = (int32_t) nt;
        n_adds = at + nt + (nt + 1) + (size_t) (r1 - r0);
        int32_t* h_tok = h_adds + at;
        int32_t* h_start = h_tok + nt;
        int32_t* h_list = h_start + nt + 1;
        h_start[0] = 0;
        for (size_t i = 0; i < nt; ++i) {
            h_tok[i] = toks[i];
            h_start[i + 1] = h_start[i] + m.count[i];
            m.count[i] = h_start[i];   // the fill cursor
        }
        for (int32_t r = r0; r < r1; ++r) h_list[m.count[(size_t) m.first[(size_t) src[(size_t) r]]]++] = r;
        for (int32_t t : toks) m.mark[(size_t) t] = -1;
        bounds_at[b] = n_adds;   // MMQ: the batch's experts' rows, from the batch's first
        for (size_t j = batches[b].first; j <= batches[b].second; ++j) h_adds[n_adds++] = off[j] - r0;
    }
    if (m.peer_in != nullptr)   // (set_peer: the input's pieces this pass reads, copied on their own stream)
        for (int64_t k = t_begin / kInputPieceTokens; k * kInputPieceTokens < t_end; ++k)
            cudaStreamWaitEvent(m.s, m.in_ev[(size_t) k], 0);
    if (m.remote && t_begin == 0) cudaEventRecord(m.t0, m.s);
    const uint16_t* in = m.remote ? m.input : input;
    float* out = m.remote ? m.sum : sum;
    std::copy(src.begin(), src.end(), h_rows);
    std::copy(w.begin(), w.end(), h_w);
    if (n_adds > 0) cudaMemcpyAsync(m.adds, h_adds, n_adds * 4, cudaMemcpyHostToDevice, m.s);
    cudaMemcpyAsync(m.ptrs, P, NPTR * E * sizeof(void*), cudaMemcpyHostToDevice, m.s);
    if (n_rows > 0) {
        cudaMemcpyAsync(m.rows_src, h_rows, n_rows * 4, cudaMemcpyHostToDevice, m.s);
        cudaMemcpyAsync(m.w, h_w, n_rows * 4, cudaMemcpyHostToDevice, m.s);
    }
    if (use_mmq) mmq::iota(m.ident, IDENT_ROWS, m.s);   // each layer: the local runner's buffers share the dense steps'
    cudaEventRecord(m.up_done[ub], m.s);
    m.up_live[ub] = true;
    if (m.remote) cudaMemsetAsync(m.sum + t_begin * N, 0, (size_t) (t_end - t_begin) * N * 4, m.s);
    // ---- staging: the streamed experts of batch b into slot b % SLOTS, a run of adjacent arena blobs one copy, the
    // batch's copies one submission (copy_blobs: one interrupt a batch under WDDM, whatever the experts' ids)
    std::vector<void*> st_dst;
    std::vector<const void*> st_src;
    std::vector<size_t> st_bytes;
    auto stage_batch = [&](size_t b) {
        const auto [j0, j1] = batches[b];
        const int sl = (int) (b % SLOTS);
        st_dst.clear();
        st_src.clear();
        st_bytes.clear();
        bool pinned = true, due = false;
        for (size_t j = j0; j < j1;) {
            const int32_t e = experts[j];
            if (held(e) >= 0 || (pre(e) >= 0 && !m.pre_due[(size_t) e])) {
                ++j;
                continue;
            }
            const uint8_t* b0 = m.src->blob(layer, e);
            uint8_t* dst = (uint8_t*) P[0 * E + j];
            size_t k = j + 1;              // the run: the next experts' blobs follow
                                           // this one in the arena and in staging
            if (pre(e) >= 0) due = true;   // keep_for_pass: into the area, alone
            else if (m.src->pinned(layer, e) && stride == bb)
                while (k < j1 && held(experts[k]) < 0 && pre(experts[k]) < 0 && m.src->pinned(layer, experts[k]) &&
                       m.src->blob(layer, experts[k]) == b0 + (k - j) * bb &&
                       (uint8_t*) P[0 * E + k] == dst + (k - j) * bb)
                    ++k;
            pinned = pinned && m.src->pinned(layer, e);
            st_dst.push_back(dst);
            st_src.push_back(b0);
            st_bytes.push_back((k - j) * bb);
            experts_streamed += (int64_t) (k - j);
            j = k;
        }
        if (st_dst.empty()) return false;
        if (m.live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);   // its previous batch is read
        (void) core::copy_runs(st_dst.data(), st_src.data(), st_bytes.data(), st_dst.size(), pinned, m.copy);
        cudaEventRecord(m.copied[sl], m.copy);
        m.live[sl] = true;
        if (due) {   // the experts this batch copied into the area: a piece of their own, for the second pass
            cudaEventRecord(m.pre_ev[(size_t) m.pre_pieces], m.copy);
            for (size_t j = j0; j < j1; ++j)
                if (m.pre_due[(size_t) experts[j]]) {
                    m.pre_grp[(size_t) experts[j]] = m.pre_pieces;
                    m.pre_due[(size_t) experts[j]] = 0;
                }
            ++m.pre_pieces;
        }
        return true;
    };
    std::vector<char> has_stream(batches.size(), 0);
    if (!batches.empty()) has_stream[0] = stage_batch(0);
    auto** dp = (const uint16_t**) m.ptrs;   // device arrays by index
    for (size_t b = 0; b < batches.size(); ++b) {
        if (b > 0 && m.pace && !m.pace()) {
            err = "prompt experts: " + err;
            return false;
        }   // set_pace
        if (b + 1 < batches.size()) has_stream[b + 1] = stage_batch(b + 1);   // the next batch copies meanwhile
        const auto [j0, j1] = batches[b];
        const int n = (int) (j1 - j0);
        const int sl = (int) (b % SLOTS);
        if (has_stream[b]) cudaStreamWaitEvent(m.s, m.copied[sl], 0);
        int32_t last_grp = -1;   // the batch's prefetched blobs have landed with their last group
        for (size_t j = j0; j < j1; ++j)
            if (held(experts[j]) < 0 && pre(experts[j]) >= 0)
                last_grp = std::max(last_grp, m.pre_grp[(size_t) experts[j]]);
        if (last_grp >= 0) cudaStreamWaitEvent(m.s, m.pre_ev[(size_t) last_grp], 0);
        const int64_t r0 = off[j0], rows = off[j1] - r0;
        const bool q = use_mmq && rows <= ROWS;   // an expert with more rows is multiplied in pieces, in FP16
        // Hadamard-folded experts (hadamard.hpp): their inputs rotated, in the quantizers of the MMQ path, here in FP16
        const float* sx = f.had_gu ? m.had_sx.as<float>() : nullptr;
        const float* sh = f.had_d ? m.had_sh.as<float>() : nullptr;
        const bool in_place = q && gu_tab;
        bool d_place = in_place && d_tab;   // down too, where each cache slot has the room (a uniform one may not)
        for (size_t j = j0; d_place && j < j1; ++j)
            if (const int32_t slot = held(experts[j]); slot >= 0)
                d_place = m.cache->slot_offset(slot + 1) - m.cache->slot_offset(slot) >= bb + over;
        if (q) {
            // the batch's GGUF blocks side by side in the dequantization buffers' place (MMQ reads the experts at
            // one stride), a zeroed tail after them; one launch for the batch (G <= kGatherGroupMax).  Gate/up in
            // place: down alone; both in place: none
            const size_t half = in_place ? 0 : gub / 2;
            if (!d_place && !mmq::gather_native_group((const uint8_t* const*) (P + 0 * E + j0), n, f.up_off, half,
                                                      f.down_off, db, m.dq_gu, gub, m.dq_d, db, m.s))
                for (size_t j = j0; j < j1; ++j) {
                    const uint8_t* bl = (const uint8_t*) P[0 * E + j];
                    mmq::gather_native(bl, bl + f.up_off, half, bl + f.down_off, db,
                                       (uint8_t*) m.dq_gu + (j - j0) * gub, (uint8_t*) m.dq_d + (j - j0) * db, m.s);
                }
            if (!in_place) cudaMemsetAsync((uint8_t*) m.dq_gu + (size_t) n * gub, 0, kWeightPad, m.s);
            if (!d_place) cudaMemsetAsync((uint8_t*) m.dq_d + (size_t) n * db, 0, kWeightPad, m.s);
        } else
            lamina::kernels::iq_dequant_experts_f16(f.gu_type, f.d_type, (const uint8_t* const*) (m.ptrs + 0 * E + j0),
                                                    n, f.up_off, f.down_off, f.n_ff, f.n_embd, m.dq_gu, m.dq_d, m.s);
        // the batch's staging slot and the copy-ahead area are free once their last reader is queued: the gather,
        // the gate/up product, or with down read in place too that product
        auto release = [&] {
            if (has_stream[b]) cudaEventRecord(m.used[sl], m.s);
            if (last_grp >= 0) {
                cudaEventRecord(m.pre_used, m.s);
                m.pre_live = true;
            }
        };
        if (!in_place) release();
        if (t_begin == 0)   // counted once a layer
            for (size_t j = j0; j < j1; ++j)
                if (held(experts[j]) >= 0) ++experts_resident;
        if (rows > ROWS) {   // one expert: its rows in pieces
            for (int64_t p = 0; p < rows; p += ROWS) {
                const int64_t nr = std::min<int64_t>(ROWS, rows - p);
                gather_rows16(in, m.rows_src + r0 + p, m.xs, nr, N, m.s);
                if (f.had_gu) lamina::kernels::hadamard_rows_f16(m.xs, nr, N, sx, m.s);
                m.gemm.f16(m.xs, m.dq_gu, m.gu, nr, FF2, N);
                swiglu_interleaved(m.gu, m.hh, nr, m.s, shape);
                if (f.had_d) lamina::kernels::hadamard_rows_f16(m.hh, nr, FF, sh, m.s);
                m.gemm.f16(m.hh, m.dq_d, m.d, nr, N, FF);
                moe_scatter_add(out, m.d, m.w + r0 + p, m.rows_src + r0 + p, nr, m.s, shape);
            }
            continue;
        }
        if (q) {
            // the rows as q8_1 for the gate/up product, from the input by row id
            if (m.in_q8) mmq::gather_q8_rows(in, m.rows_src + r0, m.xq, N, rows, m.s);
            else mmq::quantize_f16(in, m.rows_src + r0, m.xq, f.gu_type, N, N, rows, m.s, sx);
            int64_t maxr = 0;
            for (size_t j = j0; j < j1; ++j) maxr = std::max<int64_t>(maxr, off[j + 1] - off[j]);
            mmq::Product p;
            p.w = m.dq_gu;
            p.type = f.gu_type;
            p.w_rows = FF2;
            p.w_cols = N;
            p.expert_bytes = gub;
            p.n = n;
            p.xq = m.xq;
            p.bounds = m.adds + bounds_at[b];
            p.bounds_h = h_adds + bounds_at[b];
            p.ids = m.ident;
            p.ids_rows = IDENT_ROWS;
            p.total_rows = rows;
            p.max_rows = maxr;
            p.dst = m.gu;
            p.ld_dst = FF2;
            if (in_place) p.tab = (const void* const*) (P + 0 * E + j0);
            m.mmq_ctx->run(p, m.s);
            const void* d_at[mmq::kGatherGroupMax];
            if (d_place) {   // the bytes down reads past each matrix, after the gate/up product read them
                uint8_t* after[mmq::kGatherGroupMax];
                for (size_t j = j0; j < j1; ++j) {
                    d_at[j - j0] = (const uint8_t*) P[0 * E + j] + f.down_off;
                    after[j - j0] = (uint8_t*) P[0 * E + j] + bb;
                }
                mmq::zero_after(after, n, over, m.s);
            } else if (in_place) {
                release();
            }
            mmq::swiglu_quantize(m.gu, m.xq, f.d_type, rows, FF, false, m.s, sh);   // H's q8_1 rows
            p.tab = d_place ? d_at : nullptr;
            p.w = m.dq_d;
            p.type = f.d_type;
            p.w_rows = N;
            p.w_cols = FF;
            p.expert_bytes = db;
            p.dst = m.d;
            p.ld_dst = N;
            m.mmq_ctx->run(p, m.s);
            if (d_place) release();
            const int32_t* a = m.adds + adds_at[b];
            moe_gather_add(out, m.d, r0, m.w, a, a + ntok[b], a + 2 * ntok[b] + 1, ntok[b], m.s, shape);
            continue;
        }
        gather_rows16(in, m.rows_src + r0, m.xs, rows, N, m.s);
        if (f.had_gu) lamina::kernels::hadamard_rows_f16(m.xs, rows, N, sx, m.s);
        m.gemm.f16_grouped(dp + 1 * E + j0, dp + 2 * E + j0, (float* const*) (m.ptrs + 3 * E + j0), rows_of.data() + j0,
                           n, FF2, N);
        swiglu_interleaved(m.gu, m.hh, rows, m.s, shape);
        if (f.had_d) lamina::kernels::hadamard_rows_f16(m.hh, rows, FF, sh, m.s);
        m.gemm.f16_grouped(dp + 4 * E + j0, dp + 5 * E + j0, (float* const*) (m.ptrs + 6 * E + j0), rows_of.data() + j0,
                           n, N, FF);
        const int32_t* a = m.adds + adds_at[b];
        moe_gather_add(out, m.d, r0, m.w, a, a + ntok[b], a + 2 * ntok[b] + 1, ntok[b], m.s, shape);
    }
    if (m.remote) {   // the sums as FP16 in the input's place (half the bytes over the first GPU's x4 link), in pieces
        for (int64_t t0 = t_begin, k = t_begin / pc; t0 < t_end; t0 += pc, ++k) {
            const int64_t n = std::min(pc, t_end - t0);
            while ((size_t) k >= m.piece_ev.size())
                if (!m.piece_ev.emplace_back().create(cudaEventDisableTiming)) {
                    m.piece_ev.pop_back();
                    err = "prompt experts: an event of the sums' pieces";
                    return false;
                }
            sums_to_f16(m.sum + t0 * N, m.input + t0 * N, n * N, m.s);
            if (m.peer_sum != nullptr) {
                // into the caller's buffer, whose last reader - its write of the layer before - came before the rows
                // of this layer this pass read, on its stream: the next pass goes on meanwhile
                cudaEventRecord(m.sum_ev[(size_t) k], m.s);
                cudaStreamWaitEvent(m.px_out, m.sum_ev[(size_t) k], 0);
                cudaMemcpyPeerAsync(m.peer_sum + t0 * N, m.main, m.input + t0 * N, m.dev, (size_t) n * N * 2, m.px_out);
                cudaEventRecord(m.piece_ev[(size_t) k], m.px_out);
                continue;
            }
            cudaMemcpyAsync(m.h_sum.as<uint16_t>() + t0 * N, m.input + t0 * N, (size_t) n * N * 2,
                            cudaMemcpyDeviceToHost, m.s);
            cudaEventRecord(m.piece_ev[(size_t) k], m.s);
        }
        if (t_end == T) {
            cudaEventRecord(m.t1, m.s);
            m.timed = true;
        }
    }
    ms_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("prompt experts: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}   // namespace lamina::prefill
