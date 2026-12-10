// src/core/session.cpp - the sequence state: its layout, its zeroing and the prompt cache's checkpoints of it.
#include "lamina/core/session.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace lamina::core {
/// `gdn_buffers_bytes` carves a GDN layer's state for ONE layer and `GdnBuffers::state`/`conv_state` point INTO that
/// carve, so a session with 36 GDN layers has to give each one its own - they cannot share, because the recurrence
/// is the whole point.
namespace {
uint64_t gdn_recurrence_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
}
}   // namespace
uint64_t gdn_state_floats(const ModelGeometry& g) {
    return gdn_recurrence_floats(g) + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}
GdnLayerState gdn_layer_state(const SessionState& s, const ModelGeometry& g, int64_t gdn_index) {
    float* state = s.gdn_state + (size_t) gdn_index * gdn_state_floats(g);
    return {state, state + gdn_recurrence_floats(g)};
}

/// `NG_HIST` rows of `hc_dim` floats: the PLE conv's history, which is the ONLY PLE state that lives in the
/// session arena.  The table and the weights are model-level and the caller owns them.
static uint64_t ple_hist_bytes(const ModelGeometry& g) {
    return (uint64_t) lamina::kernels::NG_HIST * (uint64_t) g.hc_dim() * sizeof(float);
}

namespace {
/// The session's regions in its arena (a counting Bump: their bytes alone): every GDN layer's state, the QSA layers'
/// states (`per` bytes each), and the PLE's history
void carve_session(Bump& b, const ModelGeometry& g, int64_t max_cells, SessionState& s, uint64_t& per) {
    s.gdn_state = b.take<float>((uint64_t) g.n_gdn_layers() * gdn_state_floats(g));
    per = qsa_state_bytes(g, max_cells);
    s.qsa_state_arena = b.take<uint8_t>((uint64_t) g.n_qsa_layers() * per);
    s.ple_hist = (float*) b.take<uint8_t>(ple_hist_bytes(g));
}
}   // namespace

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells) {
    SessionState s;
    Bump count;
    uint64_t per = 0;
    carve_session(count, g, max_cells, s, per);
    return count.used;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s) {
    s.max_cells = max_cells;
    s.k = k;
    Bump b;
    b.base = (uint8_t*) base;
    uint64_t per = 0;
    carve_session(b, g, max_cells, s, per);

    // the 12 QSA states are separate allocations carved from one arena, because `QsaState` is a struct of
    // pointers and `qsa_state_init` writes them - a contiguous array would need the arena to be laid out the
    // same way, which is a coupling with nothing to gain.
    s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()];

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    // a layer whose elastic range could not be had is half-built: the session fails here
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
        if (qsa_state_init(g, max_cells, qp + (uint64_t) i * per, s.qsa_states[i]) == 0) return 0;
    // (the PLE history, row-fastest, is sequence state zeroed by `session_zero`: it survives every token, which is the
    // whole point of a conv history)
    return b.used;
}

void session_free(SessionState& s) {
    if (s.qsa_states == nullptr) return;
    delete[] s.qsa_states;
    s.qsa_states = nullptr;
}

void session_zero(SessionState& s, const ModelGeometry& g, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    // every GDN layer's recurrence and conv history
    cudaMemsetAsync(s.gdn_state, 0, (size_t) g.n_gdn_layers() * gdn_state_floats(g) * 4, cs);
    // and every QSA layer's cache and indexer
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) qsa_state_zero(s.qsa_states[i], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(g), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
}

namespace {
/// session_copy's, and with `cells` below 0 session_copy_state's: every QSA layer's cells left out
bool copy_session(SessionState& dst, const SessionState& src, const ModelGeometry& g, int64_t cells, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (dst.max_cells != src.max_cells || dst.qsa_states == nullptr || src.qsa_states == nullptr) return false;
    if (cudaMemcpyAsync(dst.gdn_state, src.gdn_state, (size_t) g.n_gdn_layers() * gdn_state_floats(g) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
        cudaMemcpyAsync(dst.ple_hist, src.ple_hist, (size_t) ple_hist_bytes(g), cudaMemcpyDeviceToDevice, cs) !=
            cudaSuccess)
        return session_copy_failed(stream);
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
        if (cells < 0 ? !qsa_state_copy_fixed(dst.qsa_states[i], src.qsa_states[i], g, stream)
                      : !qsa_state_copy_cells(dst.qsa_states[i], src.qsa_states[i], g, cells, stream))
            return session_copy_failed(stream);
    dst.ple_prev[0] = src.ple_prev[0];
    dst.ple_prev[1] = src.ple_prev[1];
    return cudaStreamSynchronize(cs) == cudaSuccess || session_copy_failed(stream);
}
}   // namespace

bool session_copy(SessionState& dst, const SessionState& src, const ModelGeometry& g, int64_t cells, void* stream) {
    return cells >= 0 && copy_session(dst, src, g, cells, stream);
}

bool session_copy_state(SessionState& dst, const SessionState& src, const ModelGeometry& g, void* stream) {
    return copy_session(dst, src, g, -1, stream);
}

namespace {

/// The parts of a checkpoint at `pos` of the layers [lo, hi), from a state whose GDN and QSA states are indexed from
/// `first` <= lo (a split prompt path's later stage, prefill/split.hpp, which holds its own layers alone: no state of
/// a layer outside [lo, hi) is touched; 0: a whole session); `s` null: the layout alone, no device addresses.
/// Storage order: every GDN layer's state, the PLE history, each QSA layer's indexer tail, spare key, open block's
/// pooled row and block position; the PLE token window follows them on the host, at `*end`.
std::vector<CkptPart> ckpt_parts(const SessionState* s, const ModelGeometry& g, int64_t pos, int64_t first = 0,
                                 int64_t lo = 0, int64_t hi = INT64_MAX, int what = kCkptAll, uint64_t* end = nullptr) {
    const lamina::kernels::QsaShapes sh = lamina::kernels::qsa_shapes(g);
    const uint64_t row = (uint64_t) sh.idx_dim * sizeof(float);
    const uint64_t gdn = (uint64_t) gdn_state_floats(g) * sizeof(float);
    const bool state = (what & kCkptState) != 0, ple = (what & kCkptPle) != 0;
    std::vector<CkptPart> parts;
    uint64_t at = 0;
    for (int64_t l = 0, i = 0; l < g.n_layers; ++l) {
        if (is_qsa_layer(g, l)) continue;
        if (l >= first) {
            if (state && l >= lo && l < hi)
                parts.push_back({s ? (uint8_t*) s->gdn_state + (uint64_t) i * gdn : nullptr, gdn, at, l});
            ++i;
        }
        at += gdn;
    }
    const int64_t pl = g.ple_layer;
    if (ple && first <= pl && lo <= pl && pl < hi)
        parts.push_back({s ? s->ple_hist : nullptr, ple_hist_bytes(g), at, pl});
    at += ple_hist_bytes(g);
    for (int64_t l = 0, i = 0; l < g.n_layers; ++l) {
        if (!is_qsa_layer(g, l)) continue;
        const bool in = state && l >= first && l >= lo && l < hi;
        const QsaState* st = in && s ? &s->qsa_states[i] : nullptr;
        if (l >= first) ++i;
        const CkptPart q[3] = {
            {st ? st->idx_tail : nullptr, (uint64_t) (sh.idx_block - 1) * row, 0, l},
            {st ? st->idx_dead : nullptr, row, 0, l},
            {st ? (uint8_t*) st->idx_pooled + (uint64_t) (pos / sh.idx_block) * row : nullptr, row, 0, l}};
        for (CkptPart p : q) {
            p.host = at;
            at += p.bytes;
            if (in) parts.push_back(p);
        }
    }
    if (end != nullptr) *end = at;
    return parts;
}

constexpr uint64_t kCkptHostInts = 2;   // ple_prev[0], ple_prev[1]

/// Where the token window starts in the host buffer: the layout's end.
uint64_t ckpt_ints_at(const ModelGeometry& g) {
    uint64_t end = 0;
    (void) ckpt_parts(nullptr, g, 0, 0, 0, INT64_MAX, 0, &end);   // (no part asked for: the walk alone)
    return end;
}

}   // namespace

uint64_t session_ckpt_bytes(const ModelGeometry& g) { return ckpt_ints_at(g) + kCkptHostInts * sizeof(int32_t); }

bool session_ckpt_save(const SessionState& s, const ModelGeometry& g, int64_t pos, void* host, void* stream) {
    return session_ckpt_save_layers(s, g, pos, host, stream, 0, g.n_layers, 0);
}

bool session_ckpt_save_layers(const SessionState& s, const ModelGeometry& g, int64_t pos, void* host, void* stream,
                              int64_t lo, int64_t hi, int64_t first) {
    if (!session_ckpt_queue_layers(s, g, pos, host, stream, lo, hi, first)) return false;
    if (lo == 0) session_ckpt_put_window(s, g, host);
    return cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess || session_copy_failed(stream);
}

bool session_ckpt_queue_layers(const SessionState& s, const ModelGeometry& g, int64_t pos, void* host, void* stream,
                               int64_t lo, int64_t hi, int64_t first, int what) {
    cudaStream_t cs = (cudaStream_t) stream;
    uint8_t* h = (uint8_t*) host;
    for (const CkptPart& p : ckpt_parts(&s, g, pos, first, lo, hi, what))
        if (cudaMemcpyAsync(h + p.host, p.dev, (size_t) p.bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess)
            return session_copy_failed(stream);
    return true;
}

uint64_t session_ckpt_layer_bytes(const ModelGeometry& g) {
    std::vector<uint64_t> room((size_t) g.n_layers, 0);
    for (const CkptPart& p : ckpt_parts(nullptr, g, 0)) room[(size_t) p.layer] += session_ckpt_stage_room(p.bytes);
    return room.empty() ? 0 : *std::max_element(room.begin(), room.end());
}

std::vector<CkptPart> session_ckpt_parts(const SessionState& s, const ModelGeometry& g, int64_t pos, int64_t lo,
                                         int64_t hi, int64_t first, int what) {
    return ckpt_parts(&s, g, pos, first, lo, hi, what);
}

void session_ckpt_put_window(const SessionState& s, const ModelGeometry& g, void* host) {
    session_ckpt_put_window(g, host, s.ple_prev[0], s.ple_prev[1]);
}

void session_ckpt_put_window(const ModelGeometry& g, void* host, int32_t prev0, int32_t prev1) {
    const int32_t ints[kCkptHostInts] = {prev0, prev1};
    std::memcpy((uint8_t*) host + ckpt_ints_at(g), ints, sizeof ints);
}

bool session_ckpt_load(SessionState& s, const ModelGeometry& g, int64_t pos, const void* host, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const uint8_t* h = (const uint8_t*) host;
    for (const CkptPart& p : ckpt_parts(&s, g, pos))
        if (cudaMemcpyAsync(p.dev, h + p.host, (size_t) p.bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess)
            return session_copy_failed(stream);
    h += ckpt_ints_at(g);
    int32_t ints[kCkptHostInts];
    std::memcpy(ints, h, sizeof ints);
    s.ple_prev[0] = ints[0];
    s.ple_prev[1] = ints[1];
    return cudaStreamSynchronize(cs) == cudaSuccess || session_copy_failed(stream);
}

bool session_copy_failed(void* stream) {
    (void) cudaGetLastError();
    (void) cudaStreamSynchronize((cudaStream_t) stream);
    (void) cudaGetLastError();
    return false;
}

}   // namespace lamina::core
