// src/nemochonk/nemochonk_engine.cpp - the NemoChonk engine's host methods: the cards' buffers, the attention
// blocks' cells and the DeltaProduct layers' states, the context the VRAM holds, a prompt's forwards, the logits and
// picks to the host, the drafts' steps.  The kernels' launches: nemochonk_engine.cu.
#include "nemochonk_engine.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_split.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/row_buffers.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>

namespace lamina::nemochonk {

using lamina::core::dzero;

namespace {

/// The text's last 32 tokens the draft head's subset may miss before it drafts over the whole vocabulary: Tekken's
/// ids are not ordered by frequency as closely as Qwen's (an English text holds about 6% of its tokens past 131,072,
/// a few in most 32), a text in another script about half
constexpr int kDraftVocabOutside = 4;
constexpr uint64_t kCardSlack = 256ull << 20;   // a card's VRAM past what card_bytes counts (MMQ's pool, the scratch
                                                // of a fixed size, the allocations' rounding)

/// The widest rows a forward's buffers take, by the geometry (before the layers load too)
struct Widths {
    size_t in = 0, ff = 0, ff_exp = 0;   // a product's input; the MLPs' hidden rows; an expert's
};
Widths widths(const Geometry& g) {
    Widths w;
    for (int64_t l = 0; l < g.n_blocks(); ++l) {
        w.ff_exp = std::max(w.ff_exp, (size_t) g.n_ff_exp[(size_t) l]);
        w.ff = std::max({w.ff, (size_t) g.n_ff[(size_t) l], w.ff_exp});
    }
    w.in = std::max({(size_t) g.n_embd, (size_t) g.q_width(), (size_t) g.ssm_inner, (size_t) g.n_latent, w.ff});
    return w;
}

size_t expert_image_bytes(const Geometry& g, int rows) {
    return MMQ::q8_bytes((int64_t) rows * g.top_k, (int64_t) widths(g).ff_exp);
}

/// The decode attention's partials: a window's rows' heads over the most blocks a row's cells take
size_t partials(const Geometry& g) {
    return (size_t) kMaxT * g.n_head * (size_t) ((g.idx_top_k + kAttnPer - 1) / kAttnPer);
}

/// A card's bytes a cell of context: its attention blocks' cells (the MTP block's with the last) and its row of the
/// indexer's scores a row
std::vector<uint64_t> cell_cost(const Engine& e) {
    const Model& m = *e.m;
    std::vector<uint64_t> c((size_t) e.n_cards(), 0);
    for (size_t li = 0; li < m.layers.size(); ++li)
        if (m.layers[li].attn) c[(size_t) m.stages.of((int64_t) li)] += cell_bytes(m.g, m.kv_q8);
    if (e.mtp()) c.back() += cell_bytes(m.g, m.kv_q8);
    for (uint64_t& b : c) b += card_cell_bytes(pass_rows(e.tmax, e.expert_split()));
    return c;
}

/// The context's cells every card's free VRAM above its reserve holds, up to the trained context; where a card holds
/// none the run ends, said
int64_t fitting_context(Engine& e, const std::vector<uint64_t>& reserve) {
    const std::vector<uint64_t> fr = e.free_vram();
    const std::vector<uint64_t> per = cell_cost(e);
    std::vector<uint64_t> chunk;
    for (const uint64_t b : per) chunk.push_back(b * (uint64_t) kCellGrain);
    int short_card = -1;
    const int64_t cells = lamina::core::context_cells(e.m->g.n_ctx, kCellGrain, fr, reserve, chunk, short_card);
    if (short_card < 0) return cells;
    const size_t s = (size_t) short_card;
    std::fprintf(stderr,
                 "lamina: the free VRAM of GPU %d (%.2f GiB above the %.2f GiB reserve) holds no context's cells "
                 "(--max-context N sets one)\n",
                 e.m->stages.dev[s], (double) (fr[s] > reserve[s] ? fr[s] - reserve[s] : 0) / lamina::kGiB,
                 (double) reserve[s] / lamina::kGiB);
    throw lamina::core::Fatal{1};
}

}   // namespace

template <class Take> void Engine::row_buffers(int rows, int64_t ncells, Take& take, bool split) {
    const Geometry& g = m->g;
    const Widths w = widths(g);
    // a pass's rows, and (what a paused one keeps) the chunk's
    const int T = pass_rows(rows, split);
    const size_t t = (size_t) T, all = (size_t) rows, N = (size_t) g.n_embd;
    const size_t Kp = (size_t) std::max<int64_t>(1, g.top_k), ne = t * Kp;
    const size_t LT = (size_t) g.n_latent, H3 = (size_t) kHouseholder;
    take(hs, all * g.hc * N);
    for (float** b : {&o, &hfin}) take(*b, all * N);
    for (float** b : {&x, &xr, &o2}) take(*b, t * N);
    // One stream per card runs either mixer, then the MLP, then the routed experts. Only the experts' latent input
    // and the router's logits are made before the MLP. Verification keeps its DeltaProduct inputs separately until
    // commit.
    const auto workspace = [&](uint8_t* base) {
        lamina::core::Bump attention{base}, delta{base}, experts{base}, mlp_rows{base};
        xln = attention.take<float>(t * N);
        for (float** b : {&aq, &att}) *b = attention.take<float>(t * g.q_width());
        for (float** b : {&ak, &av}) *b = attention.take<float>(t * g.head_dim);
        iq = attention.take<float>(t * g.idx_heads * g.idx_dim);
        ikr = attention.take<float>(t * g.idx_dim);
        iw = attention.take<float>(t * g.idx_heads);
        sel = attention.take<int32_t>(t * g.idx_top_k);

        gq = delta.take<float>(t * g.ssm_qk());
        gk = delta.take<float>(t * H3 * g.ssm_qk());
        gv = delta.take<float>(t * H3 * g.ssm_inner);
        for (float** b : {&gz, &gy}) *b = delta.take<float>(t * g.ssm_inner);
        ga = delta.take<float>(t * g.ssm_heads);
        gb = delta.take<float>(t * H3 * g.ssm_heads);
        gmix = delta.take<float>(t * g.ssm_channels());

        lat = experts.take<float>(t * LT);
        lg_r = experts.take<float>(t * g.n_expert);
        mlp_rows.take<float>(t * LT);   // (lat, which the experts read after the MLP, and lg_r)
        mlp_rows.take<float>(t * g.n_expert);
        erows = experts.take<float>(ne * LT);
        if (use_mmq) mq_u = experts.take<float>(ne * w.ff_exp);
        fu = mlp_rows.take<float>(t * w.ff);
        return std::max({attention.used, delta.used, experts.used, mlp_rows.used});
    };
    uint8_t* scratch = nullptr;
    take(scratch, workspace(nullptr));
    if (scratch) workspace(scratch);
    take(lsum, all * LT);
    take(ewts, all * Kp);
    take(ids, all * Kp);
    if (split) {   // (the experts' cards read them while the next pass runs)
        take(lat_rows, all * LT);
        lat = lat_rows;
    }
    for (int32_t** b : {&ent_dst, &ent_tok}) take(*b, ne);
    take(grp_ptr, ne + 1);
    take(grp_start, ne + 1);
    take(pr.xq, K::native_q8_1_bytes((int) w.in, 1) * t);   // (a chunk's rows on the MMVQ too)
    take(pos0, all + 1);
    take(scores, (size_t) held_score_rows(T) * (size_t) ncells);
    if (T <= kMaxT) return;
    // a prompt chunk's: the router's and the F16 / BF16 matrices' split sums on the tensor cores, those matrices'
    // input in 16 bits, MMQ's images and the experts' rows
    const int64_t widest = m->float_mats ? (int64_t) std::max({w.ff, (size_t) g.q_width(), H3 * g.ssm_qk()}) : 0;
    pr.gscr.bytes = K::gemm_scratch_bytes((int64_t) T, std::max<int64_t>(g.n_expert, widest));
    take(pr.gscr.p, pr.gscr.bytes);
    if (m->float_mats) take(pr.x16, t * w.in);
    if (!use_mmq) return;
    take(pr.mq_x, std::max(MMQ::q8_bytes(T, (int64_t) w.in), MMQ::q8_bytes((int64_t) ne, (int64_t) LT)));
    ident_rows = MMQ::ids_table_rows((int64_t) ne);
    take(ident, (size_t) ident_rows);
    take(rinv, ne);
    take(mq_hq, expert_image_bytes(g, T));
}

size_t Engine::window_slots(const Geometry& g, int rows) {
    // MMQ only runs for more than kMaxT rows. A verification window commits on this stream before the
    // next prompt. Index by trunk layer so the split planner and the allocation agree before placement.
    if (rows <= kMaxT || !MMQ::built()) return 0;
    return expert_image_bytes(g, rows) / gdp_window_bytes(g);
}

uint64_t Engine::card_bytes(const Model& m, int rows, int64_t ncells, bool split) {
    Engine probe;
    probe.m = &m;
    probe.use_mmq = rows > kMaxT && MMQ::built();
    lamina::core::CountBytes c;
    probe.row_buffers(rows, ncells, c, split);
    return c.bytes + partials(m.g) * (m.g.head_dim + 2) * sizeof(float) + kCardSlack;
}

template <class Take> void Engine::peer_buffers(ExpertCard& c, int T, Take& take) {
    const Geometry& g = m->g;
    const Widths w = widths(g);
    const size_t t = (size_t) T, Kp = (size_t) g.top_k, ne = t * Kp, LT = (size_t) g.n_latent, E = (size_t) g.n_expert;
    for (size_t h = 0; h < std::size(c.in); ++h) {
        take(c.in[h].ids, ne);
        take(c.in[h].wts, ne);
        take(c.in[h].x, t * LT);
        take(c.sum[h], t * LT);
    }
    take(c.erows, ne * LT);
    for (int32_t** b : {&c.ent_dst, &c.ent_tok}) take(*b, ne);
    // a window's: its groups, their input and scratch
    const size_t we = kMaxT * Kp;
    take(c.grp_ptr, we + 1);
    take(c.grp_start, we + 1);
    take(c.n_groups, 1);
    take(c.pr.xq, K::native_q8_1_bytes((int) LT, kMaxT));
    take(c.pr.xil, K::native_q8_1_il_bytes((int) LT, kMaxT));
    take(c.escr, K::native_expert_scratch_bytes((int64_t) we, w.ff_exp));
    for (int32_t** b : {&c.slot, &c.place}) take(*b, E);
    if (T <= kMaxT || !use_mmq) return;
    // a prompt chunk's half: its entries sorted, their images and rows
    for (int32_t** b : {&c.ent_place, &c.rinv}) take(*b, ne);
    for (int32_t** b : {&c.rcnt, &c.rcur}) take(*b, E + 1);
    take(c.rbounds, E + 2);
    take(c.rmax, 1);
    take(c.pr.mq_x, MMQ::q8_bytes((int64_t) ne, (int64_t) LT));
    c.ident_rows = MMQ::ids_table_rows((int64_t) ne);
    take(c.ident, (size_t) c.ident_rows);
    take(c.mq_u, ne * w.ff_exp);
    take(c.mq_hq, expert_image_bytes(g, T));
}

uint64_t Engine::peer_bytes(const Model& m, int rows) {
    Engine probe;
    probe.m = &m;
    probe.use_mmq = rows > kMaxT && MMQ::built();
    lamina::core::CountBytes c;
    ExpertCard peer;
    probe.peer_buffers(peer, pass_rows(rows, true), c);
    return c.bytes + kCardSlack;
}

void Engine::start_peers(int rows) {
    const Geometry& g = m->g;
    const auto places = [&](Card& c, int s) {   // where card s holds its share, c.n_held experts a layer
        c.n_held = (int) lamina::core::experts_of(m->expert_card, s).size();
        const std::vector<int32_t> slots = lamina::core::expert_places_on(m->expert_card, s, -1),
                                   at = lamina::core::expert_places_on(m->expert_card, s, c.n_held);
        CK(cudaMemcpyAsync(c.slot, slots.data(), slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice, c.st));
        CK(cudaMemcpyAsync(c.place, at.data(), at.size() * sizeof(int32_t), cudaMemcpyHostToDevice, c.st));
        CK(cudaStreamSynchronize(c.st));
    };
    slot = dzero<int32_t>((size_t) g.n_expert);
    place = dzero<int32_t>((size_t) g.n_expert);
    ent_place = dzero<int32_t>((size_t) rows * g.top_k);
    half_pos0 = dzero<int32_t>((size_t) rows + 1);
    half_stage.alloc(rows);
    places(*this, 0);
    std::vector<cudaStream_t> streams{st};
    for (size_t s = 1; s < m->expert_devs.size(); ++s) {
        ExpertCard& c = peers[s - 1];
        c.dev = m->expert_devs[s];
        const lamina::core::OnDevice on(c.dev);
        c.st = lamina::core::stream_new();
        lamina::core::AllocZero alloc;
        peer_buffers(c, rows, alloc);
        c.pr.window = kMaxT;
        c.pr.use_mmq = use_mmq;
        if (use_mmq) {
            c.pr.mctx = std::make_unique<MMQ::Context>();
            MMQ::iota(c.ident, c.ident_rows, c.st);
        }
        places(c, (int) s);
        streams.push_back(c.st);
    }
    exchange.start(m->expert_devs, streams, (int) g.n_latent, (int) g.top_k, kMaxT, rows);
}

void Engine::init(Model& model, int64_t max_ctx, int prefill, const std::vector<uint64_t>& reserve) {
    m = &model;
    const Geometry& g = m->g;
    const int S = m->stages.count();
    dev = m->stages.dev[0];
    CK(cudaSetDevice(dev));   // (use_card sets none for the card already current)
    if (S > 1) {              // (the current card's slot stays empty: use_card)
        cards.resize((size_t) S);
        for (int s = 1; s < S; ++s) cards[(size_t) s].dev = m->stages.dev[(size_t) s];
    }
    tmax = std::max(kMaxT, prefill);
    peers.resize(m->expert_devs.empty() ? 0 : m->expert_devs.size() - 1);
    const int pass = pass_rows(tmax, expert_split());
    use_mmq = tmax > kMaxT && MMQ::built();
    const Widths w = widths(g);
    const size_t Kp = (size_t) std::max<int64_t>(1, g.top_k);
    each_card([&](int s) {   // each card's stream and its buffers of a fixed size; the head's on the last
        st = lamina::core::stream_new();
        if (S > 1) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        kernels_setup((int) g.n_head, (int) g.n_embd);
        pr.window = kMaxT;
        pr.use_mmq = use_mmq;
        CK(lamina::core::dmalloc(&pr.xil, K::native_q8_1_il_bytes((int) w.in, kMaxT)));
        CK(lamina::core::dmalloc(&pr.xil2, K::native_q8_1_il_bytes((int) g.n_embd, kMaxT)));
        CK(lamina::core::dmalloc(&pr.xq2, K::native_q8_1_bytes((int) g.n_embd, kMaxT)));
        n_groups = dzero<int32_t>(1);
        CK(lamina::core::dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (kMaxT * Kp), w.ff_exp)));
        tok_stage.alloc(tmax);
        const size_t parts = partials(g);
        pacc = dzero<float>(parts * g.head_dim);
        pm = dzero<float>(parts);
        pl = dzero<float>(parts);
        if (s + 1 == S) {
            logits = dzero<float>((size_t) kMaxT * g.n_vocab);
            pick = dzero<int32_t>(kMaxT);
            argmax_scratch = dzero<uint8_t>(K::argmax_rows_scratch_bytes(kMaxT));
            pick_prob = dzero<float>(1);
            prob_scratch = dzero<uint8_t>(K::row_top_prob_scratch_bytes(1));
        }
        if (!use_mmq) return;
        pr.mctx = std::make_unique<MMQ::Context>();
        const int E = (int) g.n_expert + 1;   // (and a place for other cards': share_chunk)
        rcnt = dzero<int32_t>((size_t) E);
        rcur = dzero<int32_t>((size_t) E);
        rbounds = dzero<int32_t>((size_t) E + 1);
        rmax = dzero<int32_t>(1);
        rrel = dzero<int32_t>((size_t) E + 1);
    });
    for (size_t li = 0; li < m->layers.size(); ++li)   // the layers' experts in RAM
        if (m->layers[li].ex.split()) ram.add((int) li, m->stages.of((int64_t) li), m->layers[li].ex, m->layers[li].gl);
    if (ram.on()) {
        std::vector<cudaStream_t> streams;
        each_card([&](int) { streams.push_back(st); });
        ram.start(ram_opt, m->stages.dev, streams, (int) g.n_latent, (int) g.top_k, kMaxT);
    }
    // the context: --max-context's, else what each card's free VRAM above its reserve and its rows' buffers holds
    // (the verify windows' inputs, the MTP block's or the prompt lookup's; the drafts' buffers)
    std::vector<uint64_t> keep = reserve;
    each_card([&](int s) {
        lamina::core::CountBytes c;
        row_buffers(tmax, 0, c, expert_split());
        keep[(size_t) s] += c.bytes + kCardSlack;
    });
    const size_t slots = window_slots(g, pass);
    if (mtp()) keep.back() += mtp_buffer_bytes(g.n_embd, tmax);
    for (size_t li = slots; li < m->layers.size(); ++li)
        if (!m->layers[li].attn) keep[(size_t) m->stages.of((int64_t) li)] += gdp_window_bytes(g);
    if (expert_split()) start_peers(pass);
    if (max_ctx <= 0) max_ctx = fitting_context(*this, keep);
    ctx = std::max<int64_t>(kCellGrain, (std::min(max_ctx, g.n_ctx) + kCellGrain - 1) / kCellGrain * kCellGrain);
    score_rows = held_score_rows(pass);
    attn_parts = (int) ((std::min(g.idx_top_k, ctx) + kAttnPer - 1) / kAttnPer);
    each_card([&](int) {
        score_blocks = score_grid(ctx);
        lamina::core::AllocZero alloc;
        row_buffers(tmax, ctx, alloc, expert_split());
        if (use_mmq) MMQ::iota(ident, ident_rows, st);   // (after ident's zeros: dzero's landed)
    });
    // each attention block's cells (the MTP block's last) and each DeltaProduct layer's state on its card, its
    // verify windows' inputs
    cells.resize(m->layers.size() + (mtp() ? 1 : 0));
    states.resize(m->layers.size());
    wins.resize(m->layers.size());
    for (size_t li = 0; li < cells.size(); ++li) {
        use_card(cells_card(li));
        if (li == m->layers.size() || m->layers[li].attn) {
            AttnCells& c = cells[li];
            const size_t kv = (size_t) ctx * kv_row_bytes(g, m->kv_q8);   // (bytes)
            c.k = reinterpret_cast<__half*>(dzero<uint8_t>(kv));
            c.v = reinterpret_cast<__half*>(dzero<uint8_t>(kv));
            c.ik = dzero<__half>((size_t) ctx * g.idx_dim);
            continue;
        }
        GdpState& s = states[li];
        s.s = dzero<float>((size_t) g.ssm_heads * g.ssm_state * g.ssm_v());
        s.conv = dzero<float>((size_t) (g.ssm_conv - 1) * g.ssm_channels());
        const size_t count = gdp_window_bytes(g) / sizeof(float);
        wins[li] = gdp_window(g, li < slots ? static_cast<float*>(mq_hq) + li * count : dzero<float>(count));
    }
    each_card([&](int s) {   // pictures' row maps on the cards that embed tokens: the first, the last's MTP block
        if (!vision || (s != 0 && !(mtp() && s == n_cards() - 1))) return;
        d_map = lamina::core::dalloc<int32_t>((size_t) tmax);
        CK(lamina::core::hmalloc(&h_map, (size_t) tmax * sizeof(int32_t), cudaHostAllocDefault));
    });
    if (mtp()) {   // the MTP block's buffers (split.hpp's mtp_buffer_bytes) with the last card
        use_card(S - 1);
        const size_t N = (size_t) g.n_embd, R = (size_t) kMaxT;
        mcat = dzero<float>((size_t) tmax * 2 * N);
        mx = dzero<float>((size_t) tmax * N);
        hpend = dzero<float>((R + 1) * N);
        hseed = dzero<float>(N);
        mpos0 = dzero<int32_t>(R + 1);
        mtok_stage.alloc(kMaxT);
    }
    use_card(S - 1);
    std::vector<uint64_t> fr = free_vram();   // (every card's work done)
    for (const ExpertCard& c : peers) {
        const lamina::core::OnDevice on(c.dev);
        size_t left = 0, tot = 0;
        CK(cudaDeviceSynchronize());
        CK(lamina::core::device_mem_info(&left, &tot));
        fr.push_back(left);
    }
    for (size_t s = 0; fr.size() > 1 && s < fr.size(); ++s)
        std::fprintf(stderr, "lamina: GPU %d: %.2f GiB free\n", m->devs()[s], (double) fr[s] / lamina::kGiB);
    if (S > 1) {
        std::vector<std::pair<int, int>> crossings;   // (the hand-offs' peer copies: the pairs' access by --p2p)
        for (int s = 0; s + 1 < S; ++s)
            crossings.emplace_back(m->stages.dev[(size_t) s], m->stages.dev[(size_t) s + 1]);
        lamina::core::PeerLinks::get().setup(crossings, "the layer split's hand-offs between them");
    }
    if (tmax > kMaxT)
        std::fprintf(stderr, "lamina: prompt chunks of %d rows, their products on %s\n", tmax,
                     use_mmq ? "MMQ (int8)" : "the MMVQ");
    std::fprintf(stderr, "lamina: %lld cells of context\n", (long long) ctx);
    if (mtp()) std::fprintf(stderr, "lamina: up to %d drafts a step\n", drafts);
}

void Engine::reset() {
    pos = 0;
    seq.clear();
    unread.clear();
    const Geometry& g = m->g;
    for (size_t li = 0; li < states.size(); ++li) {
        if (states[li].s == nullptr) continue;
        use_card(m->stages.of((int64_t) li));
        CK(cudaMemsetAsync(states[li].s, 0, (size_t) g.ssm_heads * g.ssm_state * g.ssm_v() * sizeof(float), st));
        CK(cudaMemsetAsync(states[li].conv, 0, (size_t) (g.ssm_conv - 1) * g.ssm_channels() * sizeof(float), st));
    }
    use_card(n_cards() - 1);
    if (mtp()) CK(cudaMemsetAsync(hpend, 0, (size_t) g.n_embd * sizeof(float), st));   // (row 0 reads zeros)
}

void Engine::stage_pictures(int T) {
    each_card([&](int) {
        map_on = false;
        if (img == nullptr || img->pictures.empty() || h_map == nullptr) return;
        CK(cudaStreamSynchronize(st));   // (h_map's last copy read, d_img's last forward done)
        if (!img_held) {
            if (img->rows.size() > img_cap) {
                if (d_img != nullptr) CK(lamina::core::dfree(d_img));
                img_cap = img->rows.size();
                d_img = lamina::core::dalloc<float>(img_cap);
            }
            CK(cudaMemcpyAsync(d_img, img->rows.data(), img->rows.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            img_held = true;
        }
        for (int t = 0; t < T; ++t) {
            h_map[t] = img->row(pos + t);
            map_on = map_on || h_map[t] >= 0;
        }
        if (map_on) CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    });
}

int64_t Engine::feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk) {
    mtp_settle();
    each_card([&](int) { img_held = false; });
    ram.begin_feed((n + tmax - 1) / tmax);
    int64_t done = 0;
    while (done < n) {
        const int T = (int) std::min<int64_t>(tmax, n - done);
        put_tokens(toks + done, T);
        stage_pictures(T);
        forward(T, done + T == n ? 1 : 0);
        if (mtp()) mtp_after(T);
        seq.insert(seq.end(), toks + done, toks + done + T);
        advance(T);
        done += T;
        if (on_chunk && !on_chunk(done)) break;
    }
    each_card([&](int) { map_on = false; });   // (the decode's forwards are text)
    CK(cudaStreamSynchronize(st));             // (the last card's done after the others': the read's time counts them)
    ram.end_feed();
    return done;
}

void Engine::host_logits(int r, std::vector<float>& out) {
    const int64_t V = m->g.n_vocab;
    out.resize((size_t) V);
    CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * V, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::host_picks(int n, int32_t* out) {
    CK(cudaMemcpyAsync(out, pick, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::step(int32_t t) {
    mtp_settle();
    put_tokens(&t, 1);
    forward(1, 1);
    if (mtp()) mtp_after(1);
    seq.push_back(t);
    advance(1);
    ram.kept(1);
}

void Engine::mtp_settle() {
    if (unread.empty()) return;
    const int R = (int) unread.size();
    use_card(n_cards() - 1);
    mtok_stage.put(mpos0, pos - R, unread.data(), R, st);
    mtp_rows(pos - R, R, false);
    const size_t N = (size_t) m->g.n_embd;   // (hpend's last row: the next row's)
    CK(cudaMemcpyAsync(hpend, hpend + (size_t) R * N, N * sizeof(float), cudaMemcpyDeviceToDevice, st));
    unread.clear();
}

void Engine::draft_vocab(int64_t first) {
    vocab.set(first, m->g.n_vocab, m->file->meta().special_ids());
    vocab.outside_max = kDraftVocabOutside;
    use_card(n_cards() - 1);
    dtail = lamina::core::gather_draft_tail(m->head, vocab.tail, st);
}

std::vector<int32_t> Engine::draft(int32_t tok, int n) {
    // the subset or the whole vocabulary by the text's last tokens
    vocab.note_text(seq);
    vocab.note(tok);
    // the rows the block has yet to read and tok's, tok's draft the last's pick; then each draft's row in turn
    std::vector<int32_t> rows = unread, out;
    rows.push_back(tok);
    const int R = (int) rows.size();
    use_card(n_cards() - 1);
    mtok_stage.put(mpos0, pos - (R - 1), rows.data(), R, st);
    mtp_rows(pos - (R - 1), R, false);
    unread.clear();
    double joint = 1.0;
    for (int i = 0; i < n; ++i) {
        const int32_t t = next_draft(joint);
        if (t < 0) break;
        out.push_back(t);
        if (i + 1 == n) break;
        mtok_stage.put(mpos0, pos + 1 + i, &t, 1, st);
        mtp_rows(pos + 1 + i, 1, true);
    }
    return out;
}

int32_t Engine::next_draft(double& joint) {
    int32_t t = -1;
    float p = 1.f;
    CK(cudaMemcpyAsync(&t, pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    if (draft_min_p > 0.f) CK(cudaMemcpyAsync(&p, pick_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return t < 0 || (joint *= p) < draft_min_p ? -1 : t;
}

void Engine::commit(int n) {
    for (int s = 0; s < n_cards(); ++s) {
        use_card(s);
        if (use_graphs) lamina::core::graph_launch(st, gc[n], [&] { commit_part(n); });
        else commit_part(n);
    }
}

void Engine::keep_rows(const std::vector<int32_t>& win, int n) {
    commit(n);   // (the last card current after)
    seq.insert(seq.end(), win.begin(), win.begin() + n);
    advance(n);
    ram.kept(n);
    if (!mtp()) return;
    // the MTP block's rows of the kept drafts: their tokens, the trunk's outputs of the rows before them, and the
    // last kept row's (the next row's)
    unread.assign(win.begin() + 1, win.begin() + n);
    CK(cudaMemcpyAsync(hpend, hfin, (size_t) n * m->g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

int32_t Engine::pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist) {
    int32_t t = -1;
    const int64_t V = m->g.n_vocab;
    sampler.pick(sp, logits + (size_t) r * V, 1, (int) V, pos, hist.data(), (int64_t) hist.size(), nullptr, st, &t);
    return t;
}

// ---- the state the conversation cache keeps: each DeltaProduct layer's recurrence then its conv rows, in layer order,
// then the logits of a prompt's end
uint64_t Engine::state_bytes() const {
    const Geometry& g = m->g;
    uint64_t b = 0;
    for (const GdpState& s : states)
        if (s.s != nullptr) b += layer_state_bytes(g);
    if (mtp()) b += (uint64_t) g.n_embd * sizeof(float);
    return b + lamina::core::end_logits_bytes(g.n_vocab);
}

uint8_t* Engine::states_copy(uint8_t* host, bool to_host) {
    if (to_host) mtp_settle();
    const Geometry& g = m->g;
    const auto copy = [&](void* at, size_t n) {
        CK(to_host ? cudaMemcpyAsync(host, at, n, cudaMemcpyDeviceToHost, st)
                   : cudaMemcpyAsync(at, host, n, cudaMemcpyHostToDevice, st));
        host += n;
    };
    const size_t rec = (size_t) g.ssm_heads * g.ssm_state * g.ssm_v() * sizeof(float),
                 conv = (size_t) (g.ssm_conv - 1) * g.ssm_channels() * sizeof(float);
    for (size_t li = 0; li < states.size(); ++li) {
        if (states[li].s == nullptr) continue;
        use_card(m->stages.of((int64_t) li));
        copy(states[li].s, rec);
        copy(states[li].conv, conv);
    }
    use_card(n_cards() - 1);
    if (mtp()) copy(hpend, (size_t) g.n_embd * sizeof(float));
    return host;
}

bool Engine::state_out(uint8_t* host) {
    uint8_t* const end = states_copy(host, true);
    if (!sync_cards()) throw lamina::core::Fatal{1};
    lamina::core::end_logits_out(end, end_logits, m->g.n_vocab);
    return true;
}

bool Engine::state_in(int64_t p_at, const uint8_t* host) {
    const uint8_t* const end = states_copy(const_cast<uint8_t*>(host), false);   // (read alone)
    logits_held = lamina::core::end_logits_in(end, m->g.n_vocab, held_logits);
    if (!sync_cards()) throw lamina::core::Fatal{1};
    pos = p_at;
    unread.clear();
    return true;
}

uint64_t Engine::kv_bytes(int64_t n, int card) const {
    uint64_t b = 0;
    for (size_t li = 0; li < cells.size(); ++li)
        if (cells[li].k != nullptr && (card < 0 || cells_card(li) == card))
            b += cell_bytes(m->g, m->kv_q8) * (uint64_t) n;
    return b;
}

bool Engine::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host, int card) {
    const Geometry& g = m->g;
    const size_t kv = kv_row_bytes(g, m->kv_q8), ik = (size_t) g.idx_dim * sizeof(__half);
    if (to_host) mtp_settle();
    bool ok = true;
    for (size_t li = 0; li < cells.size(); ++li) {
        const AttnCells& c = cells[li];
        if (c.k == nullptr || (card >= 0 && cells_card(li) != card)) continue;
        use_card(cells_card(li));
        const size_t cap = (size_t) ctx;
        ok = ok && lamina::core::kv_rows_copy(c.k, 1, cap, kv, lo, hi, held, host, to_host, st) &&
             lamina::core::kv_rows_copy(c.v, 1, cap, kv, lo, hi, held, host, to_host, st) &&
             lamina::core::kv_rows_copy(c.ik, 1, cap, ik, lo, hi, held, host, to_host, st);
    }
    return sync_cards() && ok;
}

void Engine::kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    const Geometry& g = m->g;
    const size_t kv = kv_row_bytes(g, m->kv_q8), ik = (size_t) g.idx_dim * sizeof(__half);
    for (const AttnCells& c : cells) {
        if (c.k == nullptr) continue;
        lamina::core::kv_rows_pack(copy, 2, kv, lo, hi, held, out);
        lamina::core::kv_rows_pack(copy, 1, ik, lo, hi, held, out);
    }
}

}   // namespace lamina::nemochonk
