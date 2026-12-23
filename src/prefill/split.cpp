// src/prefill/split.cpp - see include/lamina/prefill/split.hpp.
#include "lamina/prefill/split.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/poll_wait.hpp"
#include "lamina/prefill/experts.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>

namespace lamina::prefill {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int64_t SUB = ExpertRunner::kInputPieceTokens;   // a sub-chunk: the residual goes across in these
uint64_t up(uint64_t n) { return (n + 255) & ~255ull; }

/// A copy of `bytes` from `src` to `dst`, each a device pointer on its own GPU.
struct Run {
    const uint8_t* src;
    uint8_t* dst;
    uint64_t bytes;
};

/// The runs that copy cells [c0, c1) of one K/V array, laid out [page][kv_head][page_size][row] in both states, from
/// one whose physical pages start at logical page `src_first` to one whose start at `dst_first`: whole pages in one
/// run, a page's part one run a head.
void cell_runs(int64_t c0, int64_t c1, int64_t ps, int64_t nkv, uint64_t rb, const void* src, int64_t src_first,
               void* dst, int64_t dst_first, std::vector<Run>& out) {
    const uint64_t page = (uint64_t) nkv * (uint64_t) ps * rb;
    auto at = [&](const void* base, int64_t first, int64_t p, uint64_t in) {
        return (uint8_t*) base + (uint64_t) (p - first) * page + in;
    };
    for (int64_t c = c0; c < c1;) {
        const int64_t p = c / ps;
        if (c == p * ps && c1 >= (p + 1) * ps) {
            const int64_t q = c1 / ps;   // pages [p, q) whole
            out.push_back({at(src, src_first, p, 0), at(dst, dst_first, p, 0), (uint64_t) (q - p) * page});
            c = q * ps;
            continue;
        }
        const int64_t e = std::min(c1, (p + 1) * ps);
        for (int64_t h = 0; h < nkv; ++h) {
            const uint64_t in = ((uint64_t) h * (uint64_t) ps + (uint64_t) (c - p * ps)) * rb;
            out.push_back({at(src, src_first, p, in), at(dst, dst_first, p, in), (uint64_t) (e - c) * rb});
        }
        c = e;
    }
}

/// A tensor of a stage's layers: the main GPU's row, and its buffers' bytes and offsets in the copies.
struct Tensor {
    std::string name;
    core::WeightRef ref;
    uint64_t off[4] = {}, bytes[4] = {};   // data, native_data, hc_codes, hc_scales
};

struct Job {
    bool chunk = false;   // false: the session state at the prompt's start, and the weights, in
    const int64_t* tokens = nullptr;
    int64_t T = 0, p0 = 0;
    bool run_end = false;
    std::vector<cudaEvent_t> landed;   // the stage before's (out_end)
    const float* src = nullptr;        // the stage pulls: the stage before's rows, on its GPU src_dev
    int src_dev = -1;
    std::vector<std::pair<int64_t, void*>> marks;   // set_marks' in (p0, p0 + T]
};

}   // namespace

/// What the stages share.
struct PromptSplit::Impl {
    struct St;
    PromptSplit* self = nullptr;
    Prefill* p1 = nullptr;
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* geo = nullptr;
    core::SessionState* ss = nullptr;   // the prompt's session on the main GPU (begin's; init's until then)
    core::MtpDrafter* mtp = nullptr;    // ... and its draft layer
    int64_t max_chunk = 0;
    int main = 0;
    lamina::kernels::QsaShapes shapes;
    int64_t pos0 = 0, first_cell = 0;
    bool on = false, ckpts_on = false;
    std::vector<std::pair<int64_t, void*>> marks;   // set_marks: the checkpoints inside the first stage's run
    std::vector<std::unique_ptr<St>> st;            // the stages after the main GPU's, in the layers' order
    std::vector<int32_t> order;                     // set_order, for the stages init makes
    std::mutex stats_mu;                            // ms_copy_in, added to from the stages' threads
};

/// A stage after the main GPU's: its prompt path, its copies and its thread.  The stage before it (the main GPU's
/// prompt path, or the stage before on its own thread) hands it each chunk's residual through SplitOut.
struct PromptSplit::Impl::St final : public SplitOut {
    Impl* im = nullptr;
    St* before = nullptr;   // the stage that hands it its chunks (null: the main GPU's prompt path)
    bool last = false;      // the model's last layers: the draft layer's prompt K/V are its work
    int dev = -1;
    int64_t at = 0, end = 0;                       // its layers
    int64_t run_p0 = 0, run_T = 0;                 // the chunk its prompt path runs (PromptSplit::on_progress)
    std::unique_ptr<Prefill> own_p{new Prefill};   // (ends with its GPU current: ~St)
    Prefill& p = *own_p;
    // the dense weights of its layers and, the last stage, the draft layer's prompt-K/V weights: the main GPU's rows,
    // the copies' layout, and this GPU's table of its copies
    std::vector<Tensor> tensors;
    uint64_t dkv_off[core::kMtpPromptKvWeights] = {},
             dkv_bytes[core::kMtpPromptKvWeights] = {};   // MtpPromptKv's weights, in each_weight's order
    uint64_t wbytes = 0;
    struct WSrc {
        const void* dev;
        uint64_t off, bytes;
    };
    std::vector<WSrc> wsrc;   // the main GPU's buffers and their place in the copies
    core::WeightTable wt2;
    // its session state, indexed from `at`: its QSA layers' copies, its GDN layers' (the main session's GDN states
    // [gdn_first, gdn_first + gdn_count)), and the draft layer's cells of one chunk at a time
    core::SessionState ss2;
    std::vector<core::QsaState> qsa2;
    std::vector<int64_t> qsa_main;   // their index among the main session's QSA states
    int64_t gdn_first = 0, gdn_count = 0;
    core::QsaState draft2;
    core::MtpPromptKv dkv2;
    uint8_t *w_base = nullptr, *draft_base = nullptr;
    // the DFlash2 drafter's rows its layers write (Prefill::taps): the main GPU's window, laid out as the main GPU's
    // rows, in this stage's region (rows null: none of the drafter's layers here, or no drafter)
    core::DFlashPromptTaps taps2;
    // its stage stream and copy stream; the main GPU's stream for the copies to and from its session
    core::Stream s2, cp2, back;
    std::vector<core::Event> ev_in;   // its GPU: a piece of the residual is in the stage's buffers
    core::Event ev_free;              // its GPU: the pinned residual has been read
    // it takes its residual from the stage before's rows by peer copies (that stage's GPU and its own have peer
    // access), no pinned buffer between them: the stage before writes its next chunk's rows once they are copied
    bool pull = false;
    core::Event ev_a;         // its GPU's last use of the staging buffer
    core::Event ev_m;         // the main GPU's last use of the staging buffer
    core::HostAlloc host_R;   // pinned, portable: [max_chunk, hc * n_embd] floats (none with `pull`)
    core::HostAlloc stage;    // pinned, portable (none with `peer`)
    uint64_t stage_bytes = 0;
    bool peer = false;   // its GPU and the main one have peer access (core::PeerLinks): stage_copy's copies are direct
    // (with `peer`) its GPU's stream for the copies it makes, beside cp2: a copy to the main GPU runs at that one's
    // link's rate, and the residual's pieces on cp2 would wait behind it
    core::Stream cpx;
    // its thread and its queue
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;
    bool quit = false, busy = false, failed = false;
    std::string err;
    int64_t pushed = 0, taken = 0;   // chunks handed on, and those whose residual the stage has read
    int64_t ran_pos = -1;            // ran(): the main thread's checkpoint decisions up to there are made
    std::vector<std::pair<int64_t, void*>> ckpts;
    // the marks of the chunk its prompt path runs, which the stage after it takes with that chunk (out_end, on this
    // stage's thread): by then the main thread may have set the next run's
    std::vector<std::pair<int64_t, void*>> chunk_marks;

    const core::QsaState& main_qsa(size_t i) const { return im->ss->qsa_states[qsa_main[i]]; }

    /// After its thread has ended: its streams' work done and its prompt path ended with its GPU current, the main
    /// GPU's copy stream's work done, before its owners give back what they read; the current device stays.
    ~St() override {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                quit = true;
            }
            cv.notify_all();
            th.join();
        }
        if (dev < 0) return;
        {
            const core::OnDevice scope(dev);
            for (cudaStream_t x : {s2.get(), cp2.get(), cpx.get()})
                if (x != nullptr) cudaStreamSynchronize(x);
            own_p.reset();
        }
        if (back != nullptr) cudaStreamSynchronize(back);
    }

    /// `runs` through the staging buffer, a buffer's worth at a time: from the main GPU's memory to this stage's
    /// (`in`) or back.  Each side's copies go out once the buffer is theirs, waited for on the host: a copy queued
    /// behind a wait holds up every copy queued after it on its GPU's copy engine (another stage's too).  The last
    /// batch's copies to the reading side are left running (`last_read`).  The caller may have either device current,
    /// and has it again on every return (the stage's thread sets its device once).
    cudaEvent_t last_read = nullptr;
    bool stage_copy(const std::vector<Run>& runs, bool in, std::string& e) {
        const core::OnDevice keep(-1);
        if (peer) {
            // one copy each, on the stream of the card that makes it (its context has the other's memory: a copy on
            // the other card's stream the driver would stage through host memory), behind the writer's work so far
            // and the reader's (its own writes to the runs' destinations: `begin` zeroes a stage's copies on cp2);
            // the reader's stream after them, and the writer's next writes to the runs' sources after their reads
            const int wdev = in ? im->main : dev, rdev = in ? dev : im->main;
            cudaStream_t ws = in ? back : cp2, rs = in ? cp2 : back;
            cudaEvent_t wev = in ? ev_m : ev_a, rev = in ? ev_a : ev_m;
            const int maker = core::PeerLinks::get().maker(wdev, rdev);
            // the maker's stream: this GPU's cpx, else the main GPU's side's own (`back`, its copies alone)
            const bool here = maker == dev;
            cudaStream_t ms = here ? cpx : (in ? ws : rs);
            cudaSetDevice(wdev);
            cudaEventRecord(wev, ws);   // the writer's work so far
            cudaSetDevice(rdev);
            cudaEventRecord(rev, rs);   // the reader's
            cudaSetDevice(maker);
            if (ms != ws) cudaStreamWaitEvent(ms, wev, 0);
            if (ms != rs) cudaStreamWaitEvent(ms, rev, 0);
            for (const Run& r : runs)
                if (r.bytes > 0) cudaMemcpyPeerAsync(r.dst, rdev, r.src, wdev, (size_t) r.bytes, ms);
            // the maker's side's event after the copies, on their stream (its other streams go on: the residual's
            // pieces on cp2), and the other side's stream behind it: the reader after the copies, the writer's next
            // writes to the sources after their reads
            if (maker == rdev) {
                cudaEventRecord(rev, ms);
                cudaSetDevice(wdev);
                cudaStreamWaitEvent(ws, rev, 0);
                cudaEventRecord(wev, ws);
            } else {
                cudaEventRecord(wev, ms);
                cudaSetDevice(rdev);
                cudaStreamWaitEvent(rs, wev, 0);
                cudaEventRecord(rev, rs);
            }
            last_read = rev;
            const cudaError_t x = cudaGetLastError();
            if (x != cudaSuccess) {
                e = std::string("prompt split: peer copies: ") + cudaGetErrorString(x);
                return false;
            }
            return true;
        }
        std::vector<Run> batch;
        uint64_t used = 0;
        auto flush = [&]() -> bool {
            if (batch.empty()) return true;
            // the side that writes the staging buffer, then the side that reads it
            const int wdev = in ? im->main : dev, rdev = in ? dev : im->main;
            cudaStream_t ws = in ? back : cp2, rs = in ? cp2 : back;
            cudaEvent_t wev = in ? ev_m : ev_a, rev = in ? ev_a : ev_m;
            if (last_read != nullptr && core::wait_event(last_read) != cudaSuccess) {
                e = std::string("prompt split: copies: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cudaSetDevice(wdev);
            uint64_t o = 0;
            for (const Run& r : batch) {
                cudaMemcpyAsync(stage.as<uint8_t>() + o, r.src, (size_t) r.bytes, cudaMemcpyDeviceToHost, ws);
                o += up(r.bytes);
            }
            cudaEventRecord(wev, ws);
            if (core::wait_event(wev) != cudaSuccess) {
                e = std::string("prompt split: copies: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cudaSetDevice(rdev);
            o = 0;
            for (const Run& r : batch) {
                cudaMemcpyAsync(r.dst, stage.as<uint8_t>() + o, (size_t) r.bytes, cudaMemcpyHostToDevice, rs);
                o += up(r.bytes);
            }
            cudaEventRecord(rev, rs);
            last_read = rev;
            batch.clear();
            used = 0;
            const cudaError_t x = cudaGetLastError();
            if (x != cudaSuccess) {
                e = std::string("prompt split: copies: ") + cudaGetErrorString(x);
                return false;
            }
            return true;
        };
        for (Run r : runs)
            while (r.bytes > 0) {
                if (used >= stage_bytes && !flush()) return false;
                const uint64_t n = std::min(r.bytes, stage_bytes - used);
                batch.push_back({r.src, r.dst, n});
                used += up(n);
                r.src += n;
                r.dst += n;
                r.bytes -= n;
            }
        return flush();
    }

    /// The runs of cells [c0, c1) of every QSA layer here (and the pooled keys of their blocks), from this stage's
    /// copies to the main session's (`back_to_main`) or the other way.
    void qsa_runs(int64_t c0, int64_t c1, bool back_to_main, std::vector<Run>& runs) const {
        if (c0 >= c1) return;
        const lamina::kernels::QsaShapes& s = im->shapes;
        const core::ModelGeometry& g = *im->geo;
        const uint64_t row = (uint64_t) s.idx_dim * 4;
        const int64_t r0 = c0 / s.idx_block, r1 = c1 / s.idx_block;   // the blocks the run completes
        for (size_t i = 0; i < qsa2.size(); ++i) {
            const auto a2 = core::qsa_kv_arrays(qsa2[i], g), am = core::qsa_kv_arrays(main_qsa(i), g);
            for (size_t k = 0; k < a2.size(); ++k)
                if (back_to_main)
                    cell_runs(c0, c1, s.page_size, s.n_head_kv, a2[k].row_bytes, a2[k].data, 0, am[k].data, 0, runs);
                else cell_runs(c0, c1, s.page_size, s.n_head_kv, am[k].row_bytes, am[k].data, 0, a2[k].data, 0, runs);
            const uint8_t* px = (const uint8_t*) qsa2[i].idx_pooled + (uint64_t) r0 * row;
            const uint8_t* pm = (const uint8_t*) main_qsa(i).idx_pooled + (uint64_t) r0 * row;
            const uint64_t n = (uint64_t) (r1 - r0) * row;
            runs.push_back(back_to_main ? Run{px, (uint8_t*) pm, n} : Run{pm, (uint8_t*) px, n});
        }
    }

    /// The fixed-size state of the layers here: the GDN states and the indexers' tails and open blocks' keys.
    void state_runs(bool back_to_main, std::vector<Run>& runs) const {
        const lamina::kernels::QsaShapes& s = im->shapes;
        const core::ModelGeometry& g = *im->geo;
        const uint64_t row = (uint64_t) s.idx_dim * 4;
        const uint64_t gdn = (uint64_t) gdn_count * core::gdn_state_floats(g) * 4;
        uint8_t* gm = (uint8_t*) (im->ss->gdn_state + (uint64_t) gdn_first * core::gdn_state_floats(g));
        auto add = [&](const void* x2, const void* xm, uint64_t n) {
            if (n == 0) return;
            runs.push_back(back_to_main ? Run{(const uint8_t*) x2, (uint8_t*) xm, n}
                                        : Run{(const uint8_t*) xm, (uint8_t*) x2, n});
        };
        add(ss2.gdn_state, gm, gdn);
        for (size_t i = 0; i < qsa2.size(); ++i) {
            add(qsa2[i].idx_tail, main_qsa(i).idx_tail, (uint64_t) (s.idx_block - 1) * row);
            add(qsa2[i].idx_dead, main_qsa(i).idx_dead, row);
        }
    }

    /// The draft layer's cells of one chunk: its copy for cells [p0, p0 + T).
    uint64_t draft_bytes(int64_t chunk, int64_t cells) const {
        const lamina::kernels::QsaShapes& s = im->shapes;
        const int64_t pages = (cells + s.page_size - 1) / s.page_size,
                      held = (chunk + s.page_size - 1) / s.page_size + 1;
        return core::qsa_state_prompt_bytes(*im->geo, cells, std::max<int64_t>(pages - held, 0), false,
                                            core::qsa_draft_kv_format());
    }

    /// The DFlash2 drafter's rows of the main GPU's prompt path (Prefill::taps) where a layer of it is here: their
    /// window, whose columns of its layers this stage writes (0: none here, or no drafter).
    uint64_t taps_bytes() const {
        const core::DFlashPromptTaps* tp = im->p1->taps;
        if (tp == nullptr) return 0;
        for (const int64_t l : tp->layers)
            if (l >= at && l < end) return (uint64_t) tp->cap * tp->layers.size() * (uint64_t) im->geo->n_embd * 2;
        return 0;
    }

    /// The rows its layers wrote at positions [c0, c1) of the drafter's window, back to the main GPU's: a run a
    /// position (its columns), runs that meet merged (one for the range where every tap's layer is here).
    void tap_runs(int64_t c0, int64_t c1, std::vector<Run>& runs) const {
        const core::DFlashPromptTaps& tm = *im->p1->taps;
        const int64_t lo = std::max(c0, tm.first), hi = std::min(c1, tm.first + tm.cap);
        const uint64_t row = (uint64_t) im->geo->n_embd * 2, nt = tm.layers.size();
        for (int64_t q = lo; q < hi; ++q)
            for (uint64_t k = 0; k < nt; ++k) {
                if (tm.layers[k] < at || tm.layers[k] >= end) continue;
                const uint64_t o = ((uint64_t) (q - tm.first) * nt + k) * row;
                const uint8_t* s = (const uint8_t*) taps2.rows + o;
                uint8_t* d = (uint8_t*) tm.rows + o;
                Run* b = runs.empty() ? nullptr : &runs.back();
                if (b != nullptr && b->src + b->bytes == s && b->dst + b->bytes == d) b->bytes += row;
                else runs.push_back({s, d, row});
            }
    }

    uint64_t bytes_for(int64_t chunk, int64_t cells) const {
        uint64_t n = up(p.bytes_for(chunk)) + up(wbytes);
        n += (uint64_t) qsa2.size() * up(core::qsa_state_prompt_bytes(*im->geo, cells, 0, true, core::qsa_kv_format()));
        n += up((uint64_t) gdn_count * core::gdn_state_floats(*im->geo) * 4);
        n += up(taps_bytes());
        if (last && im->mtp != nullptr) n += up(draft_bytes(chunk, cells));
        return n;
    }

    // ---- its thread
    bool copy_in(std::string& e) {
        const auto t0 = Clock::now();
        // the weights from the main GPU's, through the staging buffer beside the first stage's first chunk (a pinned
        // host copy of them was no faster: 0.5% of a 32K-token prompt)
        std::vector<Run> runs;
        for (const WSrc& w : wsrc) runs.push_back({(const uint8_t*) w.dev, w_base + w.off, w.bytes});
        state_runs(false, runs);
        qsa_runs(0, im->pos0, false, runs);
        if (!stage_copy(runs, true, e)) return false;
        cudaStreamWaitEvent(s2, ev_a, 0);   // the stage's work after its state and weights
        core::Event w_done;
        if (!w_done.create(cudaEventDisableTiming)) {
            e = "prompt split: copy in: an event";
            return false;
        }
        cudaEventRecord(w_done, cp2);
        cudaStreamWaitEvent(s2, w_done, 0);
        if (core::wait_stream(cp2) != cudaSuccess) {
            e = std::string("prompt split: copy in: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(im->stats_mu);
            im->self->ms_copy_in += core::ms_since(t0);
        }
        return true;
    }

    bool run_chunk(const Job& j, std::string& e) {
        const core::ModelGeometry& g = *im->geo;
        const lamina::kernels::QsaShapes& s = im->shapes;
        const int64_t D = g.hc * g.n_embd, n = (j.T + SUB - 1) / SUB;
        // the residual's pieces, each queued once it has landed in host memory - or (pull) is written in the stage
        // before's rows, copied from there - (a copy queued behind a wait would hold up another stage's copies on
        // this GPU's engine) and, a stage that hands its own on, once the last chunk's rows in its place have gone out
        float* R = p.residual();
        const core::Event* gone = nullptr;
        if (!p.out_gone(gone, e)) return false;
        for (int64_t k = 0; k < n; ++k) {
            const int64_t P = std::min(SUB, j.T - k * SUB);
            if (core::wait_event(j.landed[(size_t) k]) != cudaSuccess ||
                (gone != nullptr && core::wait_event(gone[(size_t) k]) != cudaSuccess)) {
                e = std::string("prompt split: the residual: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (j.src != nullptr)
                cudaMemcpyPeerAsync(R + k * SUB * D, dev, j.src + k * SUB * D, j.src_dev, (size_t) (P * D * 4), cp2);
            else
                cudaMemcpyAsync(R + k * SUB * D, host_R.as<float>() + k * SUB * D, (size_t) (P * D * 4),
                                cudaMemcpyHostToDevice, cp2);
            cudaEventRecord(ev_in[(size_t) k], cp2);
        }
        cudaEventRecord(ev_free, cp2);
        {
            std::lock_guard<std::mutex> lk(mu);
            ++taken;
        }
        cv.notify_all();
        // the last chunk's cells have gone out (its copies read the copies this chunk writes next to them)
        cudaStreamWaitEvent(s2, ev_a, 0);
        const bool drafts = last && im->mtp != nullptr;
        if (drafts && core::qsa_state_prompt_init(g, j.p0 + j.T, j.p0 / s.page_size, false, core::qsa_draft_kv_format(),
                                                  draft_base, draft2, s2) == 0) {
            e = "prompt split: the draft layer's cells";
            return false;
        }
        dkv2.kv = &draft2;
        dkv2.first_cell = im->first_cell;
        if (taps2.rows != nullptr) {   // the window the drafter set for this prompt
            taps2.first = im->p1->taps->first;
            taps2.cap = im->p1->taps->cap;
        }
        p.set_in_events(ev_in.data(), n);
        p.set_run_end(j.run_end);
        run_p0 = j.p0;
        run_T = j.T;
        // the first stage's checkpoints inside its run: those inside this chunk as this prompt path's marks, one at
        // the chunk's end (where the first stage's next chunk starts) after it
        std::vector<std::pair<int64_t, void*>> inside, at_end;
        for (const auto& k : j.marks) (k.first < j.p0 + j.T ? inside : at_end).push_back(k);
        p.set_marks(inside);   // (set_marks reserved its buffers)
        chunk_marks = j.marks;
        if (!p.run(j.tokens, j.T, j.p0, e)) {
            p.checkpoint_wait();
            return false;
        }
        if (!p.checkpoint_wait()) {
            e = "prompt split: a stage's part of a checkpoint";
            return false;
        }
        for (const auto& [pos, host] : at_end)
            if (!core::session_ckpt_save_layers(ss2, g, host, s2, at, end, at)) {
                e = "prompt split: a stage's part of a checkpoint";
                return false;
            }
        // the chunk's cells to the main GPU's session, and its rows of the DFlash2 drafter's window
        std::vector<Run> runs;
        qsa_runs(j.p0, j.p0 + j.T, true, runs);
        if (taps2.rows != nullptr) tap_runs(j.p0, j.p0 + j.T, runs);
        if (drafts) {
            const core::QsaState& dm = im->mtp->kv_state();
            const auto a2 = core::qsa_kv_arrays(draft2, g), am = core::qsa_kv_arrays(dm, g);
            const int64_t c0 = std::max(im->first_cell, j.p0), fp = j.p0 / s.page_size;
            for (size_t k = 0; k < a2.size() && c0 < j.p0 + j.T; ++k)
                cell_runs(c0, j.p0 + j.T, s.page_size, s.n_head_kv, a2[k].row_bytes, a2[k].data, fp, am[k].data, 0,
                          runs);
        }
        if (!stage_copy(runs, false, e)) return false;
        // a prompt-cache checkpoint at its end: its layers' part, once the main thread has decided
        if (j.run_end && im->ckpts_on) {
            const int64_t pos = j.p0 + j.T;
            void* host = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || ran_pos >= pos; });
                for (size_t i = 0; i < ckpts.size(); ++i)
                    if (ckpts[i].first == pos) {
                        host = ckpts[i].second;
                        ckpts.erase(ckpts.begin() + (ptrdiff_t) i);
                        break;
                    }
            }
            if (host != nullptr && !core::session_ckpt_save_layers(ss2, g, host, s2, at, end, at)) {
                e = "prompt split: a stage's part of the checkpoint";
                return false;
            }
        }
        return true;
    }

    void worker() {
        cudaSetDevice(dev);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !jobs.empty(); });
                if (jobs.empty()) return;
                j = std::move(jobs.front());
                jobs.pop_front();
                busy = true;
            }
            std::string e;
            bool ok = failed;
            try {   // (a kernel's wrapper that throws would otherwise end the process without a word)
                ok = ok || (j.chunk ? run_chunk(j, e) : copy_in(e));
            } catch (const std::exception& x) {
                e = x.what();
                ok = false;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (j.chunk && taken < pushed && failed) ++taken;   // a failed stage never read it
                if (!ok && !failed) {
                    failed = true;
                    err = e;
                    if (j.chunk && taken < pushed) ++taken;
                }
                busy = false;
            }
            cv.notify_all();
        }
    }

    // ---- the stage before it hands a chunk on (its thread)
    bool pulls() const override { return pull; }

    float* out_begin(std::string& e) override {
        const auto t0 = Clock::now();
        bool any = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return failed || taken >= pushed; });
            if (failed) {
                e = "prompt split: " + err;
                return nullptr;
            }
            any = pushed > 0;
        }
        // the last chunk's copies out of it are done (waited for here: the copies into it would hold up this GPU's
        // copies queued after them)
        if (any && core::wait_event(ev_free) != cudaSuccess) {
            e = std::string("prompt split: ") + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        if (this == im->st.front().get()) im->self->ms_first_waited += core::ms_since(t0);
        return host_R.as<float>();
    }

    bool out_end(const int64_t* tokens, int64_t T, int64_t pos0, const core::Event* landed, int64_t piece, bool run_end,
                 const float* src, int src_dev, std::string& e) override {
        if (piece != SUB || T > im->max_chunk || (src != nullptr) != pull) {
            e = "prompt split: a chunk out of range";
            return false;
        }
        Job j;
        j.chunk = true;
        j.tokens = tokens;
        j.T = T;
        j.p0 = pos0;
        j.run_end = run_end;
        j.landed.assign(landed, landed + (T + SUB - 1) / SUB);
        j.src = src;
        j.src_dev = src_dev;
        // the chunk's marks: the main thread hands on the main GPU's chunks while their run's are set, a stage before
        // its own chunk (chunk_marks)
        for (const auto& k : before != nullptr ? before->chunk_marks : im->marks)
            if (k.first > pos0 && k.first <= pos0 + T) j.marks.push_back(k);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (failed) {
                e = "prompt split: " + err;
                return false;
            }
            jobs.push_back(std::move(j));
            ++pushed;
        }
        cv.notify_all();
        return true;
    }

    bool out_taken(const core::Event*& read, std::string& e) override {
        read = nullptr;
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || taken >= pushed; });
        if (failed) {
            e = "prompt split: " + err;
            return false;
        }
        if (pushed > 0) read = ev_in.data();   // (its copies of the last chunk's pieces: ev_in after each)
        return true;
    }
};

PromptSplit::PromptSplit() : impl_(new Impl) { impl_->self = this; }

PromptSplit::~PromptSplit() {
    Impl& m = *impl_;
    if (m.st.empty()) return;
    const core::OnDevice keep(-1);
    // in the layers' order: a stage's thread ends before the stage it hands chunks to, whose pointer its prompt path
    // holds until then
    for (auto& sp : m.st) {
        Impl::St& t = *sp;
        {
            std::lock_guard<std::mutex> lk(t.mu);
            t.quit = true;
        }
        t.cv.notify_all();
        if (t.th.joinable()) t.th.join();
    }
    m.st.clear();
}

std::string PromptSplit::stages_problem(const std::vector<Stage>& stages, const core::ModelGeometry& g) {
    if (stages.empty() || stages.size() > 2) return "--prompt-split: one or two stages after the main GPU's";
    const int64_t lo = g.ple_layer + 1;   // (the main GPU's prompt path runs the PLE block)
    for (size_t i = 0; i < stages.size(); ++i)
        if (stages[i].first < lo || stages[i].first >= g.n_layers || (i > 0 && stages[i].first <= stages[i - 1].first))
            return "--prompt-split: each stage's first layer must be " + std::to_string(lo) + ".." +
                   std::to_string(g.n_layers - 1) + " (past the PLE block's layer " + std::to_string(g.ple_layer) +
                   "), above the stage before it";
    return "";
}

bool PromptSplit::init(Prefill& first, const core::WeightTable& wt, const core::ModelGeometry& g,
                       core::SessionState& ss, core::MtpDrafter* mtp, const std::vector<Stage>& stages, int main_device,
                       core::ExpertSource* src, int64_t max_chunk, std::string& err) {
    Impl& m = *impl_;
    err = stages_problem(stages, g);
    if (!err.empty()) return false;
    // the last stage gathers the draft layer's token rows on its own GPU: from VRAM it could not
    if (mtp != nullptr && !first.embed().mapped()) {
        err = "--prompt-split: the draft layer's prompt K/V need the token embedding in mapped host memory";
        return false;
    }
    m.p1 = &first;
    m.wt = &wt;
    m.geo = &g;
    m.ss = &ss;
    m.mtp = mtp;
    m.main = main_device;
    m.max_chunk = max_chunk;
    m.shapes = lamina::kernels::qsa_shapes(g);
    const int64_t D = g.hc * g.n_embd;
    for (size_t i = 0; i < stages.size(); ++i) {
        m.st.push_back(std::make_unique<Impl::St>());
        Impl::St& t = *m.st.back();
        t.im = &m;
        t.before = i > 0 ? m.st[i - 1].get() : nullptr;
        t.last = i + 1 == stages.size();
        t.dev = stages[i].device;
        t.at = stages[i].first;
        t.end = t.last ? g.n_layers : stages[i + 1].first;
    }
    for (size_t i = 0; i < stages.size(); ++i) {
        Impl::St& t = *m.st[i];
        const bool drafts = t.last && mtp != nullptr;
        // ---- the tensors of its layers, and (the last stage) the draft layer's prompt-K/V weights
        for (const auto& [name, ref] : wt.all()) {
            const int64_t l = lamina::block_layer(name);
            if (l < 0 || l < t.at || l >= t.end) continue;
            Tensor x;
            x.name = name;
            x.ref = ref;
            x.bytes[0] = ref.data != nullptr ? ref.bytes : 0;
            if (ref.native_data != nullptr)   // NativeDense's allocation, its zeroed tail too
                x.bytes[1] = core::native_dense_bytes((uint32_t) ref.native_type, ref.ne0, ref.ne1) + kWeightPad;
            if (ref.hc_codes != nullptr) x.bytes[2] = (uint64_t) (ref.ne0 * ref.ne1);
            if (ref.hc_scales != nullptr) x.bytes[3] = (uint64_t) (ref.ne0 * ref.ne1 / 32) * 2;
            for (int k = 0; k < 4; ++k) {
                x.off[k] = t.wbytes;
                t.wbytes += up(x.bytes[k]);
            }
            t.tensors.push_back(std::move(x));
        }
        const void* dkv_src[core::kMtpPromptKvWeights] = {};
        if (drafts) {
            const core::MtpPromptKv k = mtp->prompt_kv();
            int n = 0;
            core::MtpPromptKv::each_weight(k, [&](const void* w) { dkv_src[n++] = w; });
            for (int q = 0; q < core::kMtpPromptKvWeights; ++q) {
                t.dkv_bytes[q] = dkv_src[q] != nullptr ? mtp->tensor_bytes(dkv_src[q]) : 0;
                if (t.dkv_bytes[q] == 0) {
                    err = "--prompt-split: a draft layer weight has no size";
                    return false;
                }
                t.dkv_off[q] = t.wbytes;
                t.wbytes += up(t.dkv_bytes[q]);
            }
        }
        weight_bytes += t.wbytes;
        for (const Tensor& x : t.tensors) {
            const void* d[4] = {x.ref.data, x.ref.native_data, x.ref.hc_codes, x.ref.hc_scales};
            for (int k = 0; k < 4; ++k)
                if (x.bytes[k] > 0) t.wsrc.push_back({d[k], x.off[k], x.bytes[k]});
        }
        for (int q = 0; q < core::kMtpPromptKvWeights && drafts; ++q)
            t.wsrc.push_back({dkv_src[q], t.dkv_off[q], t.dkv_bytes[q]});
        // ---- the layers' state indices
        for (int64_t l = 0, qi = 0, gi = 0; l < g.n_layers; ++l) {
            if (core::is_qsa_layer(g, l)) {
                if (l >= t.at && l < t.end) t.qsa_main.push_back(qi);
                ++qi;
            } else {
                if (l < t.at) t.gdn_first = gi + 1;
                else if (l < t.end) ++t.gdn_count;
                ++gi;
            }
        }
        if (t.qsa_main.empty()) {   // (its prompt path sizes its selection buffers
                                    // by its first attention layer's state)
            err = "--prompt-split: layers " + std::to_string(t.at) + "-" + std::to_string(t.end - 1) +
                  " hold no attention layer: a stage needs one";
            return false;
        }
        // ---- the main GPU's copy stream for its copies, then its GPU's side
        if (!t.back.create(cudaStreamNonBlocking) || !t.ev_m.create(cudaEventDisableTiming)) {
            err = "--prompt-split: the main GPU's copy stream";
            return false;
        }
        const core::OnDevice scope(t.dev);
        if (!scope.ok) {
            err = "--prompt-split: " + core::device_refused(t.dev);
            return false;
        }
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        bool ok = t.s2.create(cudaStreamNonBlocking, least) && t.cp2.create(cudaStreamNonBlocking) &&
                  t.ev_free.create(cudaEventDisableTiming) && t.ev_a.create(cudaEventDisableTiming) &&
                  core::create_events(t.ev_in, (size_t) ((max_chunk + SUB - 1) / SUB), cudaEventDisableTiming);
        // a chunk's cells of every K/V state here and the pooled keys of their blocks, through one staging buffer
        {
            uint64_t per_cell =
                (uint64_t) t.qsa_main.size() * (core::qsa_kv_cell_bytes(g, core::qsa_kv_format()) +
                                                (uint64_t) m.shapes.idx_dim * 4 / (uint64_t) m.shapes.idx_block);
            if (drafts) per_cell += core::qsa_kv_cell_bytes(g, core::qsa_draft_kv_format());
            t.stage_bytes = std::max<uint64_t>(
                64ull << 20, up((uint64_t) (max_chunk + 4 * m.shapes.page_size) * per_cell + (4ull << 20)));
        }
        // with peer access the copies are direct, and the staging buffer is not made (LAMINA_P2P_SPLIT=0, an A/B:
        // through it as without peer access)
        static const bool split_peer = [] {
            const char* v = std::getenv("LAMINA_P2P_SPLIT");
            return v == nullptr || std::atoi(v) != 0;
        }();
        t.peer = split_peer && core::PeerLinks::get().maker(main_device, t.dev) >= 0;
        if (t.peer) ok = ok && t.cpx.create(cudaStreamNonBlocking);
        // its residual from the stage before's rows by peer copies where that stage's GPU and this one have peer
        // access, and no pinned buffer (LAMINA_P2P_RESIDUAL=0, an A/B: through it, as without peer access)
        static const bool residual_peer = [] {
            const char* v = std::getenv("LAMINA_P2P_RESIDUAL");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const int from = i == 0 ? main_device : stages[i - 1].device;
        t.pull = residual_peer && core::PeerLinks::get().maker(from, t.dev) >= 0;
        ok = ok && (t.pull || t.host_R.alloc((size_t) max_chunk * (size_t) D * 4, cudaHostAllocPortable)) &&
             (t.peer || t.stage.alloc((size_t) t.stage_bytes, cudaHostAllocPortable));
        if (!ok) {
            err = "--prompt-split: a stage's streams, events or pinned buffers";
            return false;
        }
        // its session state: the QSA states sized as the main session's until `begin` makes the copies
        t.qsa2.assign(t.qsa_main.size(), core::QsaState{});
        for (core::QsaState& q : t.qsa2) q.max_cells = ss.qsa_states[0].max_cells;
        t.ss2.qsa_states = t.qsa2.data();
        t.ss2.k = ss.k;
        t.ss2.max_cells = ss.max_cells;
        t.p.set_layers(t.at, t.last ? -1 : t.end, t.last ? nullptr : m.st[i + 1].get());
        t.p.set_transfer(stages[i].transfer);
        if (stages[i].offload == nullptr) {
            t.p.set_incremental(true);
            // its GPU's queue of this stage's work kept short, in the prompt path's sections: under WDDM another
            // stage's shares queued after a long queue wait for all of it (1, 2 and 4 sections measured alike); off
            // WDDM they start at once, and 8 sections (about a sub-chunk's) read 131K-token prompts 0.9-1.5% faster
            // than 2, 16-32K ones alike, where none at all read 16K ones 1.0-3.7% slower
            t.p.set_pacing(core::gpu_wddm(t.dev) ? 2 : 8);
        }
        if (t.last)
            t.p.on_progress = [this, tp = &t](double done) {
                if (on_progress) on_progress(tp->run_p0, tp->run_T, done);
            };
        t.p.draft = drafts ? mtp : nullptr;
        t.p.draft_kv = drafts ? &t.dkv2 : nullptr;
        if (!m.order.empty()) t.p.set_order(m.order);
        if (!t.p.init(t.wt2, first.embed(), g, t.ss2, src, stages[i].cache, stages[i].res, max_chunk, t.s2,
                      stages[i].offload, err)) {
            err = "--prompt-split: " + err;
            return false;
        }
    }
    for (auto& sp : m.st) {
        Impl::St* t = sp.get();
        t->th = std::thread([t] { t->worker(); });
    }
    return true;
}

int PromptSplit::stages() const { return (int) impl_->st.size(); }
int64_t PromptSplit::at(int stage) const { return impl_->st[(size_t) stage]->at; }
int PromptSplit::device(int stage) const { return impl_->st[(size_t) stage]->dev; }
void PromptSplit::set_order(const std::vector<int32_t>& order) {
    impl_->order = order;
    for (auto& t : impl_->st) t->p.set_order(order);
}
const PrefillStats& PromptSplit::stats(int stage) const { return impl_->st[(size_t) stage]->p.stats(); }
void PromptSplit::set_profile(bool on) {
    for (auto& t : impl_->st) t->p.profile = on;
}

uint64_t PromptSplit::bytes_for(int stage, int64_t chunk, int64_t cells) const {
    return impl_->st[(size_t) stage]->bytes_for(chunk, cells);
}

bool PromptSplit::begin(const std::vector<Region>& regions, int64_t chunk, int64_t pos0, int64_t cells,
                        bool checkpoints, const Prefill::Session& at, std::string& err) {
    Impl& m = *impl_;
    if (at.ss == nullptr || (at.draft == nullptr) != (m.mtp == nullptr)) {
        err = "prompt split: a session with a draft layer where init had one";
        return false;
    }
    if (!m.on) {
        m.ss = at.ss;
        m.mtp = at.draft;
    }
    if (m.on) {
        err = "prompt split: begin twice";
        return false;
    }
    if (regions.size() != m.st.size()) {
        err = "prompt split: a region for each stage";
        return false;
    }
    if (m.mtp != nullptr) m.first_cell = m.mtp->prompt_kv().first_cell;
    {
        const core::OnDevice keep(-1);   // (each stage's buffers bound with its GPU current)
        for (size_t i = 0; i < m.st.size(); ++i) {
            Impl::St& t = *m.st[i];
            // the copies after the stage's buffers, whose copies ahead take what is left: bytes_for sized that for the
            // residency before the loan, which made more of its experts stream
            const uint64_t fixed = t.bytes_for(chunk, cells) - up(t.p.bytes_for(chunk));
            if (regions[i].base == nullptr || regions[i].bytes < fixed + (64ull << 20)) {
                err = "prompt split: a stage's region is too small";
                return false;
            }
            cudaSetDevice(t.dev);
            uint8_t* p = (uint8_t*) regions[i].base;
            const uint64_t pb = (regions[i].bytes - fixed) & ~255ull;
            if (!t.p.bind(p, pb, chunk, err)) {
                return false;
            }
            p += pb;
            t.w_base = p;
            p += up(t.wbytes);
            // the weights' rows on its GPU
            for (const Tensor& x : t.tensors) {
                core::WeightRef r = x.ref;
                r.data = x.bytes[0] ? t.w_base + x.off[0] : nullptr;
                r.native_data = x.bytes[1] ? t.w_base + x.off[1] : nullptr;
                r.hc_codes = x.bytes[2] ? (const int8_t*) (t.w_base + x.off[2]) : nullptr;
                r.hc_scales = x.bytes[3] ? (const uint16_t*) (t.w_base + x.off[3]) : nullptr;
                t.wt2.put(x.name, r);
            }
            if (t.last && m.mtp != nullptr) {
                int n = 0;
                core::MtpPromptKv::each_weight(
                    t.dkv2, [&](auto& w) { w = (std::remove_reference_t<decltype(w)>) (t.w_base + t.dkv_off[n++]); });
            }
            // its session state's copies, zeroed (the prefix's cells and the state at pos0 come in on its thread)
            for (core::QsaState& q : t.qsa2) {
                const uint64_t n =
                    core::qsa_state_prompt_init(*m.geo, cells, 0, true, core::qsa_kv_format(), p, q, t.cp2);
                if (n == 0) {
                    err = "prompt split: the K/V copies";
                    return false;
                }
                p += up(n);
            }
            t.ss2.gdn_state = (float*) p;
            p += up((uint64_t) t.gdn_count * core::gdn_state_floats(*m.geo) * 4);
            const uint64_t tb = t.taps_bytes();
            t.taps2.rows = tb > 0 ? (uint16_t*) p : nullptr;
            if (tb > 0) t.taps2.layers = m.p1->taps->layers;
            t.p.taps = tb > 0 ? &t.taps2 : nullptr;
            p += up(tb);
            t.draft_base = p;
        }
    }
    m.pos0 = pos0;
    m.ckpts_on = checkpoints;
    m.marks.clear();
    m.on = true;
    for (auto& sp : m.st) {
        Impl::St& t = *sp;
        {
            std::lock_guard<std::mutex> lk(t.mu);
            t.pushed = t.taken = 0;
            t.ran_pos = -1;
            t.ckpts.clear();
            t.failed = false;
            t.err.clear();
            t.jobs.push_back(Job{});   // the state at pos0 and the weights, first
        }
        t.cv.notify_all();
    }
    m.p1->set_layers(0, m.st.front()->at, m.st.front().get());
    return true;
}

bool PromptSplit::set_marks(std::vector<std::pair<int64_t, void*>> marks) {
    Impl& m = *impl_;
    m.marks.clear();
    if (marks.empty()) return true;
    const core::OnDevice keep(-1);
    bool ok = true;
    for (auto& sp : m.st) {   // (each stage's buffers on its GPU, before it runs a chunk with them)
        cudaSetDevice(sp->dev);
        ok = ok && sp->p.reserve_marks();
    }
    if (ok) m.marks = std::move(marks);
    return ok;
}

void PromptSplit::checkpoint(int64_t pos, void* host) {
    for (const auto& k : impl_->marks)   // (the stages save theirs as they pass it)
        if (k.first == pos) return;
    for (auto& sp : impl_->st) {
        Impl::St& t = *sp;
        {
            std::lock_guard<std::mutex> lk(t.mu);
            t.ckpts.emplace_back(pos, host);
        }
        t.cv.notify_all();
    }
}

void PromptSplit::ran(int64_t pos) {
    for (auto& sp : impl_->st) {
        Impl::St& t = *sp;
        {
            std::lock_guard<std::mutex> lk(t.mu);
            t.ran_pos = std::max(t.ran_pos, pos);
        }
        t.cv.notify_all();
    }
}

bool PromptSplit::finish(std::string& err) {
    Impl& m = *impl_;
    if (!m.on) return true;
    const auto t0 = Clock::now();
    bool ok = true;
    for (auto& sp : m.st) {   // in the layers' order: a stage is done once the
                              // one before it has handed its last chunk on
        Impl::St& t = *sp;
        std::unique_lock<std::mutex> lk(t.mu);
        t.ran_pos = INT64_MAX;
        t.cv.notify_all();
        t.cv.wait(lk, [&] { return t.jobs.empty() && !t.busy; });
        if (t.failed && ok) {
            ok = false;
            err = "prompt split: " + t.err;
        }
    }
    m.on = false;
    m.p1->set_layers(0, -1, nullptr);
    const core::OnDevice keep(-1);
    for (auto& sp : m.st) {
        Impl::St& t = *sp;
        // the GDN states and the indexers' fixed-size state go back (the cells went after each chunk)
        if (ok) {
            std::vector<Run> runs;
            t.state_runs(true, runs);
            ok = t.stage_copy(runs, false, err);
        }
        cudaSetDevice(m.main);
        if (core::wait_stream(t.back) != cudaSuccess && ok) {
            err = std::string("prompt split: ") + cudaGetErrorString(cudaGetLastError());
            ok = false;
        }
        cudaSetDevice(t.dev);
        if (core::wait_stream(t.cp2) != cudaSuccess && ok) {
            err = std::string("prompt split: ") + cudaGetErrorString(cudaGetLastError());
            ok = false;
        }
        m.p1->add_routed(t.p.routed());
        t.p.clear_routed();
    }
    ms_finish += core::ms_since(t0);
    return ok;
}

}   // namespace lamina::prefill
