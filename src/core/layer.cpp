// src/core/layer.cpp - what the verify windows, the drafter and the prompt path share per layer (layer.hpp): the QSA
// layers' K/V state and its formats, the elastic K/V pools, the embedding rows.
#include "lamina/core/layer.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/kv_q4.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
namespace lamina::core {
namespace {
KvFormat g_kv_format = KvFormat::F16;
}
void qsa_set_kv_format(KvFormat f) { g_kv_format = f; }
KvFormat qsa_kv_format() { return g_kv_format; }
KvFormat qsa_draft_kv_format() { return g_kv_format == KvFormat::F16 ? KvFormat::F16 : KvFormat::Int8; }
// ================================ the QSA layers' state ================================
namespace {
using lamina::kernels::qsa_shapes;
using lamina::kernels::QsaShapes;
/// Visits the K/V arrays of the state's format in the arena's order: f(the state's pointer to the array, its bytes per
/// cell and KV head).  The one list of each format's arrays (a state holds its format's alone, the others null).
template <class State, class F> void for_kv_arrays(State& st, uint64_t hd, F&& f) {
    const uint64_t s8 = hd / lamina::kernels::KV_Q8_GROUP * 2, s4 = hd / lamina::kernels::KV_Q4_GROUP * 2;
    switch (st.kv) {
        case KvFormat::Int8:
            f(st.k_q, hd);
            f(st.v_q, hd);
            f(st.k_scale, s8);
            f(st.v_scale, s8);
            break;
        case KvFormat::Q4:
            f(st.k_q4, hd / 2);
            f(st.v_q4, hd / 2);
            f(st.k_q4s, s4);
            f(st.v_q4s, s4);
            break;
        case KvFormat::K8V4:
            f(st.k_q, hd);
            f(st.k_scale, s8);
            f(st.v_q4, hd / 2);
            f(st.v_q4s, s4);
            break;
        default: f(st.k_pool, hd * 2); f(st.v_pool, hd * 2);
    }
}

/// Format `kv`'s K/V arrays' bytes per cell and KV head, in the arena's order
std::vector<uint64_t> kv_row_bytes(KvFormat kv, uint64_t hd) {
    QsaState st;
    st.kv = kv;
    std::vector<uint64_t> rows;
    for_kv_arrays(st, hd, [&](auto&, uint64_t row) { rows.push_back(row); });
    return rows;
}

/// The state's K/V arrays at `a`, in kv_row_bytes' order
void bind_kv_arrays(QsaState& st, const std::vector<uint8_t*>& a) {
    size_t i = 0;
    for_kv_arrays(st, 0,
                  [&](auto& p, uint64_t) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(a[i++]); });
}

// ---- the elastic K/V (--kv-grow; after Niko1221/Strata 0.1.40): one VMM range per state, each pool array at a chunk
// boundary in it, mapped in whole pages from the first cell on (the page table is the identity).  A state's range holds
// its K/V arrays and the indexer's pooled keys.
bool g_kv_elastic = false;
int64_t g_kv_elastic_init = 16384;
int g_kv_elastic_owner = -1;   // (qsa_set_kv_elastic_owner) the session the next states are made for
struct ElasticPool {
    VmmRange range;
    int owner = -1;   // the session it was made for: -1 the engine's own, else a lane
    // each array's offset in the range (whole chunks), bytes per page, and bytes past its pages (the pooled keys' two
    // rows past the last block's: the score kernels' width, max_blocks)
    std::vector<uint64_t> off, per_page, extra;
    int64_t n_pages = 0, page_size = 0;
    /// Appends an array (after n_pages is set).
    void add(uint64_t page_bytes, uint64_t extra_bytes = 0) {
        off.push_back(bytes());
        per_page.push_back(page_bytes);
        extra.push_back(extra_bytes);
    }
    /// The range's size: every array in whole chunks.
    uint64_t bytes() const {
        const uint64_t G = vmm_granularity();
        return off.empty() ? 0 : off.back() + ((uint64_t) n_pages * per_page.back() + extra.back() + G - 1) / G * G;
    }
    /// Array a's chunks: its first, the first past those `pages` pages take, and the next array's first (the range's
    /// end for the last)
    struct Span {
        int64_t first, need, end;
    };
    Span span(size_t a, int64_t pages) const {
        const uint64_t G = vmm_granularity();
        const int64_t first = (int64_t) (off[a] / G);
        return {first, first + (int64_t) (((uint64_t) pages * per_page[a] + extra[a] + G - 1) / G),
                a + 1 < off.size() ? (int64_t) (off[a + 1] / G) : range.chunks()};
    }
};
std::vector<std::unique_ptr<ElasticPool>> g_pools;

/// Array a's bytes mapped from its start.
uint64_t pool_mapped_bytes(const ElasticPool& p, size_t a) {
    const ElasticPool::Span c = p.span(a, p.n_pages);
    int64_t n = 0;
    while (c.first + n < c.end && p.range.mapped(c.first + n)) ++n;
    return std::min<uint64_t>((uint64_t) n * vmm_granularity(), (uint64_t) p.n_pages * p.per_page[a] + p.extra[a]);
}
int64_t pool_pages(const ElasticPool& p, int64_t cells) {
    return std::min<int64_t>(p.n_pages, std::max<int64_t>((cells + p.page_size - 1) / p.page_size, 1));
}
/// Whole pages every array of the pool has mapped.
int64_t pool_pages_mapped(const ElasticPool& p) {
    int64_t pages = p.n_pages;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const uint64_t m = pool_mapped_bytes(p, a);
        pages = std::min<int64_t>(pages, m < p.extra[a] ? 0 : (int64_t) ((m - p.extra[a]) / p.per_page[a]));
    }
    return pages;
}
int64_t g_fail_clear = 0;   // (qsa_kv_elastic_fail_clear) the clears to go until one fails; 0: none

bool pool_grow(ElasticPool& p, int64_t cells, const std::function<VmmChunk()>& take) {
    const uint64_t G = vmm_granularity();
    const int64_t pages = pool_pages(p, cells);
    std::vector<std::vector<int64_t>> fresh(p.off.size());
    size_t most = 0;
    bool mapped_all = true;
    for (size_t a = 0; a < p.off.size() && mapped_all; ++a) {
        const ElasticPool::Span span = p.span(a, pages);
        for (int64_t c = span.first; c < span.need; ++c)
            if (!p.range.mapped(c)) fresh[a].push_back(c);
        if (fresh[a].empty()) continue;
        most = std::max(most, fresh[a].size());
        if (!p.range.map_range(span.first, span.need, take)) {
            std::fprintf(stderr, "lamina: the elastic K/V could not map %zu chunks (the driver has no VRAM left)\n",
                         fresh[a].size());
            mapped_all = false;   // what was mapped stays mapped, and a later growth skips it: cleared below too
        }
    }
    // what a chunk held before (another pool's cells, an expert) is not K/V: zeroed, as a new session is, the k-th new
    // chunk of every array in turn.  One that cannot be is unmapped with every new chunk after it in that order: none
    // counts as mapped (nor does a later growth pass it over) while it holds what it held before.
    for (size_t k = 0; k < most; ++k)
        for (size_t a = 0; a < p.off.size(); ++a) {
            if (k >= fresh[a].size() || !p.range.mapped(fresh[a][k])) continue;
            uint8_t* dst = p.range.base() + (uint64_t) fresh[a][k] * G;
            const bool fails =
                (g_fail_clear > 0 && --g_fail_clear == 0) || cudaMemset(dst, 0, (size_t) G) != cudaSuccess;
            if (!fails) continue;
            std::fprintf(stderr, "lamina: the elastic K/V could not clear a chunk: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            for (size_t k2 = k; k2 < most; ++k2)
                for (size_t a2 = k2 == k ? a : 0; a2 < p.off.size(); ++a2)
                    if (k2 < fresh[a2].size()) vmm_chunk_free(p.range.unmap(fresh[a2][k2]));
            return false;
        }
    return mapped_all;
}

int64_t kv_pages(int64_t cells, const QsaShapes& s) { return (cells + s.page_size - 1) / s.page_size; }
/// The indexer's pooled keys: a row per block of cells and two past the last, the score kernels' width (max_blocks:
/// they read the open block's row and take `dead` for it)
uint64_t pooled_floats(int64_t max_cells, const QsaShapes& s) {
    return (uint64_t) (max_cells / s.idx_block + 2) * (uint64_t) s.idx_dim;
}

/// The state's K/V arrays for `pages` pages, in kv_row_bytes' order
void carve_kv(Bump& b, const QsaShapes& s, int64_t pages, QsaState& st) {
    std::vector<uint8_t*> a;
    for (const uint64_t row : kv_row_bytes(st.kv, (uint64_t) s.head_dim))
        a.push_back(b.take<uint8_t>((uint64_t) pages * s.n_head_kv * s.page_size * row));
    bind_kv_arrays(st, a);
}
/// The indexer's key tail and open block's key, and with `pooled` its pooled keys
void carve_indexer(Bump& b, const QsaShapes& s, int64_t max_cells, bool pooled, QsaState& st) {
    st.idx_tail = b.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = b.take<float>((uint64_t) s.idx_dim);
    if (pooled) st.idx_pooled = b.take<float>(pooled_floats(max_cells, s));
}
/// A state's regions in its arena (a counting Bump: their bytes alone): the K/V arrays and the indexer's pooled keys
/// unless the K/V is elastic (in a range of its own), the page table and the indexer's other buffers
void carve_state(Bump& b, const QsaShapes& s, int64_t max_cells, QsaState& st) {
    const int64_t pages = kv_pages(max_cells, s);
    if (!g_kv_elastic) carve_kv(b, s, pages, st);
    st.page_table = b.take<int32_t>((uint64_t) pages);
    carve_indexer(b, s, max_cells, !g_kv_elastic, st);
}
/// A prompt state's regions (qsa_state_prompt_init): the K/V arrays for the pages from `first_page` on, the page table
/// for all of them, with `indexer` the indexer's buffers
void carve_prompt_state(Bump& b, const QsaShapes& s, int64_t max_cells, int64_t first_page, bool indexer,
                        QsaState& st) {
    const int64_t pages = kv_pages(max_cells, s);
    st.n_pages = std::max<int64_t>(pages - first_page, 1);
    st.max_cells = max_cells;
    carve_kv(b, s, st.n_pages, st);
    st.page_table = b.take<int32_t>((uint64_t) pages);
    if (indexer) carve_indexer(b, s, max_cells, true, st);
}

/// The elastic K/V of a state: its arrays, then the indexer's pooled keys (a row per idx_block cells, and two past the
/// last), each at a chunk boundary of the state's own range, the first cells mapped
bool elastic_kv(const QsaShapes& s, int64_t pages, QsaState& st) {
    if (s.page_size % s.idx_block != 0) {
        std::fprintf(stderr, "lamina: the elastic K/V needs whole indexer blocks in a page\n");
        return false;
    }
    auto pool = std::make_unique<ElasticPool>();
    pool->owner = g_kv_elastic_owner;
    pool->n_pages = pages;
    pool->page_size = s.page_size;
    for (const uint64_t row : kv_row_bytes(st.kv, (uint64_t) s.head_dim))
        pool->add((uint64_t) s.n_head_kv * s.page_size * row);
    const uint64_t key = (uint64_t) s.idx_dim * 4;
    pool->add((uint64_t) (s.page_size / s.idx_block) * key, 2 * key);
    if (!pool->range.reserve(pool->bytes()) || !pool_grow(*pool, g_kv_elastic_init, [] { return (VmmChunk) 0; })) {
        std::fprintf(stderr, "lamina: the elastic K/V could not reserve or map its pools\n");
        return false;
    }
    std::vector<uint8_t*> a;
    for (const uint64_t o : pool->off) a.push_back(pool->range.base() + o);
    st.idx_pooled = (float*) a.back();
    a.pop_back();
    bind_kv_arrays(st, a);
    st.kv_elastic = (int32_t) g_pools.size();
    g_pools.push_back(std::move(pool));
    return true;
}

/// The page table of `pages` logical pages (page p at physical page p - first, the pages before `first` at the first),
/// written on `stream`, which the kernels reading it follow (a synchronous copy from pageable memory may return before
/// it lands, and a kernel on a non-blocking stream does not wait for it)
bool write_page_table(int32_t* table, int64_t pages, int64_t first, void* stream) {
    try {
        lamina::kernels::kv_page_table(table, pages, first, stream);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lamina: the K/V page table could not be written: %s\n", e.what());
        return false;
    }
}
}   // namespace

void qsa_set_kv_elastic(bool enabled, int64_t init_cells) {
    g_kv_elastic = enabled && vmm_available();
    if (init_cells > 0) g_kv_elastic_init = init_cells;
}
bool qsa_kv_elastic() { return g_kv_elastic; }
void qsa_set_kv_elastic_owner(int session) { g_kv_elastic_owner = session; }
int64_t qsa_kv_elastic_init() { return g_kv_elastic_init; }
namespace {
bool owned_by(const ElasticPool& p, int owner) { return owner == kKvEveryOwner || p.owner == owner; }
}   // namespace
int64_t qsa_kv_elastic_cells(int owner) {
    int64_t cells = std::numeric_limits<int64_t>::max();
    for (const auto& p : g_pools)
        if (owned_by(*p, owner)) cells = std::min<int64_t>(cells, pool_pages_mapped(*p) * p->page_size);
    return cells;
}
int64_t qsa_kv_elastic_need(int64_t cells, int owner) {
    int64_t n = 0;
    for (const auto& p : g_pools) {
        if (!owned_by(*p, owner)) continue;
        const int64_t pages = pool_pages(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const ElasticPool::Span span = p->span(a, pages);
            for (int64_t c = span.first; c < span.need; ++c) n += !p->range.mapped(c);
        }
    }
    return n;
}
int64_t qsa_kv_elastic_chunks(int64_t cells, int owner) {
    int64_t n = 0;
    for (const auto& p : g_pools) {
        if (!owned_by(*p, owner)) continue;
        const int64_t pages = pool_pages(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const ElasticPool::Span span = p->span(a, pages);
            n += span.need - span.first;
        }
    }
    return n;
}
bool qsa_kv_elastic_grow(int64_t cells, const std::function<VmmChunk()>& take, int owner) {
    for (auto& p : g_pools)
        if (owned_by(*p, owner) && !pool_grow(*p, cells, take)) return false;
    return cudaDeviceSynchronize() == cudaSuccess;
}
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(VmmChunk)>& give, int owner) {
    int64_t n = 0;
    for (auto& p : g_pools) {
        if (!owned_by(*p, owner)) continue;
        const int64_t pages = pool_pages(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const ElasticPool::Span span = p->span(a, pages);
            for (int64_t c = span.need; c < span.end; ++c)
                if (const VmmChunk h = p->range.unmap(c)) {
                    give(h);
                    ++n;
                }
        }
    }
    return n;
}
uint64_t qsa_kv_elastic_mapped_bytes(int owner) {
    uint64_t n = 0;
    for (const auto& p : g_pools)
        if (owned_by(*p, owner)) n += (uint64_t) p->range.mapped_count() * vmm_granularity();
    return n;
}
bool qsa_kv_elastic_swap(const std::vector<std::pair<const QsaState*, const QsaState*>>& pairs) {
    std::vector<ElasticPool*> pa, pb;
    for (const auto& [x, y] : pairs) {
        if (x == nullptr || y == nullptr || x->kv_elastic < 0 || y->kv_elastic < 0 || x->kv != y->kv) return false;
        pa.push_back(g_pools[(size_t) x->kv_elastic].get());
        pb.push_back(g_pools[(size_t) y->kv_elastic].get());
    }
    const size_t n = pairs.size();
    for (size_t i = 0; i < n; ++i)
        if (pa[i] == pb[i] || pa[i]->off != pb[i]->off || pa[i]->per_page != pb[i]->per_page ||
            pa[i]->extra != pb[i]->extra || pa[i]->n_pages != pb[i]->n_pages ||
            pa[i]->range.chunks() != pb[i]->range.chunks())
            return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    bool ok = true;
    // each chunk's handles traded, then mapped again in runs of consecutive chunks (one access call a run)
    const auto map_runs = [&](VmmRange& r, const std::vector<std::pair<int64_t, VmmChunk>>& got) {
        for (size_t k = 0; k < got.size();) {
            size_t e = k + 1;
            while (e < got.size() && got[e].first == got[e - 1].first + 1) ++e;
            size_t at = k;
            ok = r.map_range(got[k].first, got[e - 1].first + 1, [&] { return got[at++].second; }) && ok;
            k = e;
        }
    };
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::pair<int64_t, VmmChunk>> to_a, to_b;
        for (int64_t c = 0; c < pa[i]->range.chunks(); ++c) {
            if (const VmmChunk h = pb[i]->range.unmap(c)) to_a.emplace_back(c, h);
            if (const VmmChunk h = pa[i]->range.unmap(c)) to_b.emplace_back(c, h);
        }
        map_runs(pa[i]->range, to_a);
        map_runs(pb[i]->range, to_b);
    }
    return ok;
}
uint64_t qsa_kv_elastic_full_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.chunks() * vmm_granularity();
    return n;
}
void qsa_kv_elastic_release() { g_pools.clear(); }
void qsa_kv_elastic_fail_clear(int64_t n) { g_fail_clear = n; }
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, KvFormat kv) {
    QsaState st;
    st.kv = kv;
    Bump count;
    carve_state(count, qsa_shapes(g), max_cells, st);
    return count.used;
}
uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st, KvFormat kv) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t pages = kv_pages(max_cells, s);
    st = QsaState{};
    st.kv = kv;
    st.n_pages = pages;
    st.max_cells = max_cells;
    Bump b;
    b.base = (uint8_t*) base;
    carve_state(b, s, max_cells, st);
    if (g_kv_elastic && !elastic_kv(s, pages, st)) return 0;
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants.  A real allocator re-points it; only the appends and the readers resolve rows through it.
    return write_page_table(st.page_table, pages, 0, nullptr) ? b.used : 0;
}
std::vector<KvArray> qsa_kv_arrays(const QsaState& st, const ModelGeometry& g) {
    std::vector<KvArray> a;
    for_kv_arrays(st, (uint64_t) g.head_dim, [&](const auto& p, uint64_t row) {
        if (p != nullptr) a.push_back({(void*) p, row});
    });
    return a;
}
lamina::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    // (a state holds its format's arrays alone, the others null)
    return {st.k_pool, st.v_pool, st.k_q,   st.v_q,   st.k_scale,   st.v_scale,
            st.k_q4,   st.v_q4,   st.k_q4s, st.v_q4s, st.page_table};
}
lamina::kernels::QsaIndexerBuffers qsa_indexer_buffers(const QsaState& st) {
    return {st.idx_tail, st.idx_dead, st.idx_pooled};
}
void qsa_kv_append_steps(const QsaState& st, const ModelGeometry& g, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int n_tok, void* stream) {
    using namespace lamina::kernels;
    const QsaShapes s = qsa_shapes(g);
    switch (st.kv) {
        case KvFormat::Int8:
            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step, step_stride, kcur, vcur,
                               n_tok, s, stream);
            break;
        case KvFormat::Q4:
            kv_append_q4_steps(st.k_q4, st.k_q4s, st.v_q4, st.v_q4s, st.page_table, step, step_stride, kcur, vcur,
                               n_tok, s, stream);
            break;
        case KvFormat::K8V4:
            kv_append_q8_steps(st.k_q, nullptr, st.k_scale, nullptr, st.page_table, step, step_stride, kcur, vcur,
                               n_tok, s, stream);
            kv_append_q4_steps(nullptr, nullptr, st.v_q4, st.v_q4s, st.page_table, step, step_stride, kcur, vcur, n_tok,
                               s, stream);
            break;
        default: kv_append_steps(st.k_pool, st.v_pool, st.page_table, step, step_stride, kcur, vcur, n_tok, s, stream);
    }
}
void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    if (st.kv_elastic >= 0) {
        // an elastic state zeroes what is mapped, the K/V and the pooled keys (the rest is zeroed when it is mapped)
        const ElasticPool& p = *g_pools[(size_t) st.kv_elastic];
        for (size_t a = 0; a < p.off.size(); ++a)
            cudaMemsetAsync(p.range.base() + p.off[a], 0, (size_t) pool_mapped_bytes(p, a), cs);
    } else {
        const size_t rows = (size_t) st.n_pages * s.n_head_kv * s.page_size;
        for (const KvArray& a : qsa_kv_arrays(st, g)) cudaMemsetAsync(a.data, 0, rows * a.row_bytes, cs);
        if (st.idx_pooled != nullptr) cudaMemsetAsync(st.idx_pooled, 0, pooled_floats(st.max_cells, s) * 4, cs);
    }
    if (st.idx_tail == nullptr) return;   // (a prompt state without the indexer)
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
}

bool qsa_state_copy_cells(const QsaState& dst, const QsaState& src, const ModelGeometry& g, int64_t cells,
                          void* stream) {
    // [page][kv_head][page_size] rows with identity page tables: the whole pages that hold the cells, one range of each
    // array; the indexer's tail and spare key whole, its pooled rows of those pages and the two past them
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    if (dst.kv != src.kv || dst.max_cells != src.max_cells || cells < 0 || cells > src.max_cells) return false;
    const int64_t pages = std::min<int64_t>(kv_pages(std::max<int64_t>(cells, 1), s), src.n_pages);
    const std::vector<KvArray> a = qsa_kv_arrays(src, g), b = qsa_kv_arrays(dst, g);
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (cudaMemcpyAsync(b[i].data, a[i].data,
                            (size_t) ((uint64_t) pages * s.n_head_kv * s.page_size * a[i].row_bytes),
                            cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
            return false;
    const uint64_t key = (uint64_t) s.idx_dim * sizeof(float);
    if (src.idx_tail != nullptr && dst.idx_tail != nullptr &&
        (cudaMemcpyAsync(dst.idx_tail, src.idx_tail, (size_t) ((s.idx_block - 1) * key), cudaMemcpyDeviceToDevice,
                         cs) != cudaSuccess ||
         cudaMemcpyAsync(dst.idx_dead, src.idx_dead, (size_t) key, cudaMemcpyDeviceToDevice, cs) != cudaSuccess))
        return false;
    if (src.idx_pooled != nullptr && dst.idx_pooled != nullptr) {
        const int64_t rows = std::min<int64_t>(pages * s.page_size / s.idx_block + 2, src.max_cells / s.idx_block + 2);
        if (cudaMemcpyAsync(dst.idx_pooled, src.idx_pooled, (size_t) ((uint64_t) rows * key), cudaMemcpyDeviceToDevice,
                            cs) != cudaSuccess)
            return false;
    }
    return true;
}

bool qsa_state_copy_fixed(const QsaState& dst, const QsaState& src, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    const uint64_t key = (uint64_t) s.idx_dim * sizeof(float);
    if (dst.kv != src.kv || dst.max_cells != src.max_cells || (dst.idx_tail == nullptr) != (src.idx_tail == nullptr))
        return false;
    if (src.idx_tail == nullptr) return true;   // (a state without the indexer)
    return cudaMemcpyAsync(dst.idx_tail, src.idx_tail, (size_t) ((s.idx_block - 1) * key), cudaMemcpyDeviceToDevice,
                           cs) == cudaSuccess &&
           cudaMemcpyAsync(dst.idx_dead, src.idx_dead, (size_t) key, cudaMemcpyDeviceToDevice, cs) == cudaSuccess;
}

void qsa_state_zero_cells(const QsaState& st, const ModelGeometry& g, int64_t lo, int64_t hi, void* stream) {
    // [page][kv_head][page_size] rows with an identity page table: the whole pages one range of each array, a page the
    // range cuts a run of rows for each KV head
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    const int64_t ps = s.page_size, p0 = (lo + ps - 1) / ps, p1 = hi / ps;
    for (const KvArray& a : qsa_kv_arrays(st, g)) {
        uint8_t* const base = (uint8_t*) a.data;
        const uint64_t page = (uint64_t) (s.n_head_kv * ps) * a.row_bytes;
        const auto cut = [&](int64_t c0, int64_t c1) {   // cells of one page
            if (c1 > c0)
                cudaMemset2DAsync(base + (uint64_t) (c0 / ps) * page + (uint64_t) (c0 % ps) * a.row_bytes,
                                  (size_t) ((uint64_t) ps * a.row_bytes), 0,
                                  (size_t) ((uint64_t) (c1 - c0) * a.row_bytes), (size_t) s.n_head_kv, cs);
        };
        if (p0 > p1) {   // inside one page
            cut(lo, hi);
            continue;
        }
        cut(lo, p0 * ps);
        if (p1 > p0) cudaMemsetAsync(base + (uint64_t) p0 * page, 0, (size_t) ((uint64_t) (p1 - p0) * page), cs);
        cut(p1 * ps, hi);
    }
}

uint64_t qsa_kv_cell_bytes(const ModelGeometry& g, KvFormat kv) {
    uint64_t n = 0;
    for (const uint64_t b : kv_row_bytes(kv, (uint64_t) g.head_dim)) n += b;
    return n * (uint64_t) g.n_head_kv;
}

uint64_t qsa_state_prompt_bytes(const ModelGeometry& g, int64_t max_cells, int64_t first_page, bool indexer,
                                KvFormat kv) {
    QsaState st;
    st.kv = kv;
    Bump count;
    carve_prompt_state(count, qsa_shapes(g), max_cells, first_page, indexer, st);
    return count.used;
}

uint64_t qsa_state_prompt_init(const ModelGeometry& g, int64_t max_cells, int64_t first_page, bool indexer, KvFormat kv,
                               void* base, QsaState& st, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    st = QsaState{};
    st.kv = kv;
    Bump b;
    b.base = (uint8_t*) base;
    carve_prompt_state(b, s, max_cells, first_page, indexer, st);
    qsa_state_zero(st, g, stream);
    return write_page_table(st.page_table, kv_pages(max_cells, s), first_page, stream) ? b.used : 0;
}

// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_rows(const NativeEmbed& embed, const int32_t* tokens_dev, int64_t n, float* out_dev, void* stream,
                std::string& err) {
    if (n <= 0) return true;
    if (tokens_dev == nullptr || out_dev == nullptr) {
        err = "embed_rows: invalid tokens or output";
        return false;
    }
    embed.gather_dev(tokens_dev, n, out_dev, stream);
    return true;
}

}   // namespace lamina::core
