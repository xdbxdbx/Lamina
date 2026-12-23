// src/inkling2/inkling2_engine.cpp - the Inkling 2 engine's host methods (inkling2_engine.hpp): its start and its
// buffers, the full visits' mapped cells, a split's stages and crossings' host part, the checkpoints inside a chunk,
// the drafter's host part, the forwards' host part; env_on.
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/poll_wait.hpp"
#include "lamina/inkling2/prefill_budget.hpp"

namespace lamina::inkling2 {

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}

void Engine::seg_cut(Seg sg) {
    sg.exec = graph_end(st);
    cur_segs->push_back(sg);
    CK(cudaGraphLaunch(sg.exec, st));
}

void Engine::card_lock(const Card& c) {
    if (!(sat && (c.dev == main_dev || c.dev == sat->dev)) && !(xc && c.dev == xc->dev))
        clocks.sleep(c.dev, c.cells == 0);
}

void Engine::homes_sync() {
    CK(cudaStreamSynchronize(st));
    if (sat) {
        const OnDevice dv(sat->dev);
        CK(cudaStreamSynchronize(sat->st));
    }
}

void Engine::route_dump(int kind, int layer, int n, const int32_t* ids) {
    if (route_f == nullptr) return;
    const int32_t head[3] = {kind, layer, n};
    std::fwrite(head, 4, 3, route_f);
    if (n > 0) std::fwrite(ids, 4, (size_t) n, route_f);
}

Engine::~Engine() {
    if (stage_thread.joinable()) {
        {
            const std::lock_guard<std::mutex> lk(stage_mu);
            stage_quit = true;
        }
        stage_cv.notify_all();
        stage_thread.join();
    }
    if (route_f != nullptr) std::fclose(route_f);
    // (each card's lot images with that card current)
    if (cudaSetDevice(main_dev) == cudaSuccess)
        for (const LotImage& im : lot_img)
            if (im.here != nullptr) (void) cudaFree(im.here);
    if (sat && cudaSetDevice(sat->dev) == cudaSuccess) {
        for (const LotImage& im : lot_img)
            if (im.there != nullptr) (void) cudaFree(im.there);
    }
    (void) cudaSetDevice(main_dev);
    spare.release_all();
    for (Card& c : cards) card_free(c);
    if (!cards.empty()) (void) cudaSetDevice(main_dev);
    (void) cudaGetLastError();
}

bool Engine::mark_lost(const void* host) {
    const auto it = std::find(marks_lost.begin(), marks_lost.end(), host);
    if (it == marks_lost.end()) return false;
    marks_lost.erase(std::remove(marks_lost.begin(), marks_lost.end(), host), marks_lost.end());
    return true;
}

std::vector<Rows::Mark> Engine::marks_in(const std::vector<PartMark>& in, int64_t a, int64_t b) {
    std::vector<Rows::Mark> out;
    for (const PartMark& k : in)
        if (k.d > a && k.d <= b) out.push_back({(int) (k.d - a), k.host});
    return out;
}

Engine::SatSpan Engine::sat_span() const {
    const size_t per = 2 * (size_t) ring_cap * cell_bytes;
    return {(size_t) sat->w0 * per, (size_t) sat->w1 * per, (size_t) sat->v0 * conv_floats * 4,
            (size_t) sat->v1 * conv_floats * 4};
}

bool Engine::varying(int b) const {
    const Geometry& g = m->g;
    return g.n_pass > 1 && b * g.res_block > g.loop_start && b * g.res_block < g.loop_end;
}

float* Engine::blk_at(const Rows& R, int b, int pass) const {
    const size_t row = (size_t) R.cap * (size_t) m->g.n_embd;
    return varying(b) ? R.vblk + ((size_t) pass * ik::kBlk + (size_t) b) * row : R.sblk + (size_t) b * row;
}

void Engine::make_rows(Rows& R, int cap, bool batch) {
    const Geometry& g = m->g;
    R.cap = cap;
    R.batch = batch;
    const size_t N = (size_t) g.n_embd, H = (size_t) g.n_head, D_ = (size_t) g.head_dim, KV = (size_t) g.kv_width(),
                 Q = (size_t) g.q_width(), C = (size_t) g.n_conv, T = (size_t) cap, Rr = (size_t) g.n_rel,
                 F = (size_t) g.n_ff, E = (size_t) g.n_expert;
    const size_t ext_max = (size_t) std::max(g.rel_extent, g.n_swa);
    const size_t Th = (size_t) R.head_rows();   // rows the head and the q8_1 images serve
    R.x = dzero<float>(T * N);
    R.prelude = dzero<float>(T * N);
    R.pass_out = dzero<float>(T * N);
    R.sblk = dzero<float>(ik::kBlk * T * N);
    R.vblk = dzero<float>((size_t) g.n_pass * ik::kBlk * T * N);
    R.mixed = dzero<float>(4 * T * N);
    R.ctl = dzero<float>(3 * T * N);
    R.msg = dzero<float>(4 * T * N);
    const size_t n_ent = T * (size_t) g.top_k;
    if (batch) {
        R.nrm = dzero<float>(3 * T * N);
        R.ids = dzero<int32_t>(n_ent);
    } else {   // (the decode's: the routing and the MoE's input in a row, one copy to the host with experts in RAM)
        R.ids = dzero<int32_t>(n_ent + 3 * T * N);
        R.nrm = (float*) (R.ids + n_ent);
    }
    R.img = dzero<K::BlockQ8_1>(3 * Th * (N / 32));
    R.qraw = dzero<float>(T * Q);
    R.graw = dzero<float>(T * Q);
    R.rraw = dzero<float>(T * H * Rr);
    R.sink = dzero<float>(T * H);
    R.kraw = dzero<float>(T * KV);
    R.vraw = dzero<float>(T * KV);
    R.dynk = dzero<float>(T * (size_t) g.n_head_kv * C);
    R.dynv = dzero<float>(T * (size_t) g.n_head_kv * C);
    R.tau = dzero<float>(T);
    R.q = dzero<float>(T * Q);
    R.bias = dzero<float>(T * H * (ext_max + 1));
    R.kc = dzero<float>(T * KV);
    R.vc = dzero<float>(T * KV);
    R.aout = dzero<float>(T * Q);
    R.aimg = dzero<K::BlockQ8_1>(Th * (Q / 32));
    R.oraw = dzero<float>(T * N);
    R.fraw = dzero<float>(T * N);
    R.w = dzero<float>(n_ent);
    R.rows = dzero<float>(n_ent * N);
    R.probs = dzero<float>(T * E);
    R.ctl_h = dzero<float>(3 * T * (size_t) std::max<int64_t>(g.gate_rank, 1));
    R.logits = dzero<float>(Th * (size_t) g.n_vocab);
    R.bad = dzero<int32_t>(Th);
    if (sp != nullptr) {
        const size_t L = (size_t) sp->n_layer, KVs = (size_t) sp->HK * (size_t) sp->D;
        R.f_fused = dzero<float>((L + 1) * T * N);
        R.f_kc = dzero<float>(T * KVs);
        R.f_vc = dzero<float>(T * KVs);
        R.f_kn = dzero<float>(T * KVs);
        R.f_cs = dzero<float>(T * (size_t) sp->D);
        R.f_cs_h = hzero<float>(T * (size_t) sp->D);
        if (batch) R.f_q = dzero<uint8_t>(MMQ::q8_bytes((int64_t) T, (int64_t) N));
        else R.f_img = dzero<K::BlockQ8_1>(L * T * (N / 32));
    }
    R.step_d = dzero<int32_t>(T + 4);
    R.pos_d = R.step_d;
    R.live_d = R.step_d + T;
    R.dyn_d = R.step_d + T + 1;   // {the first cell in use, the stretches in use, the first one's number}
    R.emb_h = hzero<float>(T * N);
    R.step_h = hzero<int32_t>(T + 4);
    R.ns = dzero<float>(T * H);
    if (batch) R.spart = dzero<float>((size_t) seg_cap() * H * (D_ + 2));
    if (batch) R.qh = dzero<__half>(T * Q);   // (a chunk's q as halves for the cell cards)
    if (!batch) {
        R.grp_ptr = dzero<unsigned long long>(n_ent + 1);
        R.grp_start = dzero<int32_t>(n_ent + 1);
        R.n_groups = dzero<int32_t>(1);
        R.n_miss = dzero<int32_t>(1);
        R.ent_dst = dzero<int32_t>(n_ent);
        R.ent_tok = dzero<int32_t>(n_ent);
        R.scratch = dzero<uint8_t>(K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff));
        return;
    }
    for (int lay = 0; lay < 3; ++lay) {
        if (!lay_used[lay]) continue;
        for (int c = 0; c < 3; ++c) R.xq[c][lay] = dzero<uint8_t>(MMQ::q8_bytes((int64_t) T, (int64_t) N));
        R.aq[lay] = dzero<uint8_t>(MMQ::q8_bytes((int64_t) T, (int64_t) Q));
    }
    // (and on the NVFP4 tile path the down product's input, h's n_ent x F halves: a wider n_ff passes the image)
    R.tq = dzero<uint8_t>(std::max(MMQ::q8_bytes((int64_t) n_ent, (int64_t) N), n_ent * F * sizeof(uint16_t)));
    R.tqs = dzero<float>((size_t) MMQ::scale_rows((int64_t) n_ent));
    R.hqs = dzero<float>((size_t) MMQ::scale_rows((int64_t) n_ent));
    R.hq = dzero<uint8_t>(MMQ::q8_bytes((int64_t) n_ent, (int64_t) F));
    R.gu = dzero<float>(n_ent * 2 * F);
    R.h = dzero<float>(n_ent * F);
    R.cz = dzero<float>(T * 2 * N);
    if (bf16_chunks) R.wf = dzero<float>(std::max(Q * N, 2 * F * N));
    R.gsc_bytes = std::min<size_t>(lamina::kernels::gemm_scratch_bytes((int64_t) T, (int64_t) N), (size_t) 4 << 20);
    R.gsc = dzero<uint8_t>(R.gsc_bytes);
    R.cs1 = dzero<float>(T * N);
    R.cs2 = dzero<float>(T * N);
    R.ids_rows = MMQ::ids_table_rows((int64_t) n_ent);
    R.ent_dst = dzero<int32_t>((size_t) R.ids_rows);
    R.ident = dzero<int32_t>((size_t) R.ids_rows);
    MMQ::iota(R.ident, R.ids_rows, st);
    R.ent_row = dzero<int32_t>(n_ent);
    R.ent_exp = dzero<int32_t>(n_ent);
    R.bounds = dzero<int32_t>(E + 1);
    R.wk = dzero<uint8_t>((T + (size_t) g.n_swa) * cell_bytes);
    R.wv = dzero<uint8_t>((T + (size_t) g.n_swa) * cell_bytes);
    R.ids_h = hzero<int32_t>(n_ent);
    R.ent_row_h = hzero<int32_t>(n_ent);
    R.ent_dst_h = hzero<int32_t>(n_ent);
    R.ent_exp_h = hzero<int32_t>(n_ent);
    R.bounds_h = hzero<int32_t>(E + 1);
    const size_t n_tiles = n_ent / (size_t) K::kNvfp4GemmEntries + E;
    R.pptr = dzero<unsigned long long>(E);
    R.pptr_h = hzero<unsigned long long>(E);
    R.tiles = dzero<int32_t>(n_tiles);
    R.tiles_h = hzero<int32_t>(n_tiles);
    R.grp = dzero<int>((size_t) ik::kExpertMax + (size_t) E * (size_t) ((T + 31) / 32));
}

int Engine::main_sms() {
    if (main_sms_ == 0) {
        cudaDeviceProp prop{};
        int dev = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaGetDeviceProperties(&prop, dev));
        main_sms_ = std::max(1, prop.multiProcessorCount);
        main_arch_ = prop.major;
    }
    return main_sms_;
}

int Engine::tc_warps(int T, int arch, bool window) const {
    if (tc_prods(arch, window) > 0) return 8;
    return kv_q8 && arch < 10 && T >= 2048 ? 8 : 4;
}

int Engine::tc_segments(int T, long long cells, bool window, int arch, int sms, int seg_rows) const {
    const int rows = 16 * tc_warps(T, arch, window), blocks = (T + rows - 1) / rows * (int) m->g.n_head;
    const double fill = std::min(5.0, std::max(1.25, 5.0 * (double) cells / 16384.0));
    const long long want = tc_segs > 0 ? tc_segs : ((long long) (fill * std::max(sms, 1)) + blocks - 1) / blocks;
    return (int) std::max(
        1LL, std::min({want, (long long) ik::kTcSegs, cells / (8 * ik::kTcCells), (long long) (seg_rows / T)}));
}

int Engine::tc_segments(int T, long long cells, bool window) {
    return tc_segments(T, cells, window, main_arch(), main_sms(), seg_cap());
}

void Engine::chunk_parts(Rows& R, std::vector<void*>& devs) {
    const size_t d0 = owned_count(&Owned::dev);
    const size_t prow = (size_t) chunk_cap * (size_t) m->g.n_head, D_ = (size_t) m->g.head_dim;
    R.rpart = dzero<float>(cards.size() * prow * (D_ + 2));
    R.tpart = dzero<float>(prow * (D_ + 2));
    const std::vector<void*> made = owned_since(&Owned::dev, d0);
    devs.insert(devs.end(), made.begin(), made.end());
}

void Engine::chunk_alloc(int rows) {
    const lamina::core::WarmUp::Pause wp(warm);
    const size_t d0 = owned_count(&Owned::dev), h0 = owned_count(&Owned::pinned);
    P = Rows{};
    make_rows(P, rows, true);
    P2 = Rows{};
    if (chunk_sets() > 1 && rows <= kStageRows) make_rows(P2, rows, true);
    ck_dev = owned_since(&Owned::dev, d0);
    ck_pin = owned_since(&Owned::pinned, h0);
    chunk_cap = rows;
    chunk_rows = rows;
    if (!cards.empty()) {
        chunk_parts(P, ck_dev);
        if (P2.cap > 0) chunk_parts(P2, ck_dev);
    }
    if (sat) {   // the split's card: the same rows there, and the pinned rows between the two
        use_card(true);
        // (kept when the chunk shrinks: their pages are most of a resize's time; the way back is the stages')
        auto regrow = [&](float*& q, int& have, int want) {
            if (want <= have) return;
            if (q != nullptr) CK(hfree(q));
            q = hzero<float>((size_t) carry_n * (size_t) want * (size_t) m->g.n_embd);
            have = want;
        };
        regrow(sat->cpin, sat->carry_rows, rows);
        if (P2.cap > 0) regrow(sat->cpin_back, sat->back_rows, rows);
        const size_t s0 = owned_count(&Owned::dev), p0 = owned_count(&Owned::pinned);
        sat->P = Rows{};
        make_rows(sat->P, rows, true);
        if (!cards.empty()) {
            std::vector<void*> listed_below;
            chunk_parts(sat->P, listed_below);
        }
        sat->ck_dev = owned_since(&Owned::dev, s0);
        sat->ck_pin = owned_since(&Owned::pinned, p0);
        CK(cudaDeviceSynchronize());
        use_card(false);
    }
}

void Engine::chunk_free() {
    const lamina::core::WarmUp::Pause wp(warm);
    CK(cudaStreamSynchronize(st));
    if (lg_rows == &P || lg_rows == &P2) {
        CK(cudaMemcpy(D.logits, lg_rows->logits, (size_t) m->g.n_vocab * 4, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());   // (a copy on the device may return before it ran)
        lg_rows = &D;
    }
    bufs_free(ck_dev, ck_pin);
    P = Rows{};
    P2 = Rows{};
    chunk_cap = 0;
    if (sat) {
        const OnDevice dv(sat->dev);
        CK(cudaDeviceSynchronize());
        bufs_free(sat->ck_dev, sat->ck_pin);
        sat->P = Rows{};
    }
}

void Engine::bufs_free(std::vector<void*>& dev, std::vector<void*>& pin) {
    for (void* q : dev) CK(dfree(q));
    for (void* q : pin) CK(hfree(q));
    dev.clear();
    pin.clear();
}

void Engine::chunk_set(int rows) {
    if (rows == chunk_cap) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int was = chunk_cap;
    chunk_free();
    for (;;) {   // (the lots' images, an idle lot and the parked conversations' newest cells give way to them, as
                 // room_bytes counts the cells: without cell cards those of a conversation asked for lately too)
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        bool room = fr >= reserve + chunk_bytes_here(rows) + (256ull << 20);
        if (room && sat && room_bytes(true) > 0) {
            const OnDevice dv(sat->dev);
            size_t fs = 0, ts = 0;
            CK(lamina::core::device_mem_info(&fs, &ts));
            room = fs >= sat_keep + chunk_bytes(rows) + (256ull << 20);
        }
        if (room || !(image_give() || lot_give() || parked_room() || (cards.empty() && parked_room(true)))) break;
    }
    chunk_alloc(rows);
    if (stage_log)
        std::fprintf(stderr, "lamina: stages: the chunk's rows %d -> %d in %.0f ms\n", was, rows,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

int64_t Engine::cells_chunks(int64_t n, bool there) {
    if (n <= mapped) return 0;
    const int64_t G = (int64_t) lamina::core::vmm_granularity();
    auto chunks = [&](int64_t cells) { return ((int64_t) ((uint64_t) cells * cell_bytes) + G - 1) / G; };
    int64_t ranges = 0;
    for (size_t v = 0; v < visits.size(); ++v) ranges += visits[v].k_vm && on_sat((int) v) == there ? 2 : 0;
    return holes((int64_t) ((uint64_t) lo * cell_bytes / (uint64_t) G),
                 chunks(std::min<int64_t>(ctx, (n + kGrow - 1) / kGrow * kGrow)), there) *
           ranges;
}

bool Engine::cells_fit(int64_t n, int64_t extra) {
    const int64_t G = (int64_t) lamina::core::vmm_granularity();
    const int64_t need = cells_chunks(n, false);
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    // (the parked conversations' cells give way, and a lot no conversation is in)
    const int64_t above = (int64_t) fr + (int64_t) room_bytes(false) - (int64_t) reserve - extra;
    return above >= 0 && need <= (int64_t) spare.size() + above / G;
}

bool Engine::ram_room(uint64_t bytes) {
    const uint64_t G = lamina::core::vmm_granularity();
    for (int pass = 0; pass < 2; ++pass) {
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        if (fr >= reserve + bytes) return true;
        if (pass == 1) break;
        const int64_t need = (int64_t) ((reserve + bytes - fr + G - 1) / G);
        if ((int64_t) spare.size() < need && !give_way(need - (int64_t) spare.size())) return false;
        CK(cudaStreamSynchronize(st));
        spare.release_all();
    }
    return false;
}

void Engine::chunk_fit(int64_t left, bool whole) {
    if (!elastic()) return;
    if (m->in_ram) {
        // A chunk of more rows reads a token sooner and sends a layer's RAM experts for more tokens at once.  Its
        // buffers take the coldest experts' VRAM while the part is read (chunk_back returns it): for a part of
        // two such chunks or more, and kept to the part's end.
        int rows = std::max(chunk_cap, prefill);
        for (int r = prefill_max; r > rows; r /= 2)
            if (left >= 2 * (int64_t) r) rows = r;
        if (rows > chunk_cap && ram_room(chunk_bytes(rows) - chunk_bytes(chunk_cap) + (256ull << 20))) chunk_set(rows);
        return;
    }
    const int64_t p0 = pos();
    auto fits = [&](int rows) {   // the buffers of `rows` rows beside the cells of a chunk that long
        const int64_t more = (int64_t) chunk_bytes(rows) - (int64_t) chunk_bytes(chunk_cap);
        const int64_t n = std::min<int64_t>(ctx, p0 + (whole ? left : std::min<int64_t>(rows, left)));
        if (sat) {   // (the split's card takes the same buffers: beside
                     // its cells' next step, above what it leaves free)
            const int64_t need = cells_chunks(n, true) * (int64_t) lamina::core::vmm_granularity();
            const OnDevice dv(sat->dev);
            size_t fs = 0, ts = 0;
            CK(lamina::core::device_mem_info(&fs, &ts));
            if ((int64_t) fs + (int64_t) room_bytes(true) <
                need + (int64_t) sat_keep + (more > 0 ? more + (256ll << 20) : more))
                return false;
        }
        const int64_t here = (int64_t) chunk_bytes_here(rows) - (int64_t) chunk_bytes_here(chunk_cap);
        return cells_fit(n, here > 0 ? here + (256ll << 20) : here);
    };
    // The rows a chunk takes follow the part; buffers that hold more stay while the cells fit beside them (a
    // resize takes 100-200 ms, what 20K tokens gain: the next long part, or request, finds them made).
    auto holds = [&](int rows) { return (rows <= chunk_cap && fits(chunk_cap)) || fits(rows); };
    int want = prefill;
    // In stages the cards overlap whatever the rows, and a larger chunk gains little (the RTX 3090 with an RTX
    // 5070 Ti: 6% at 2,048 rows, 1% more at 4,096) for VRAM the cells do not get: 2,048 rows at most, for a
    // stretch of eight such chunks or more.
    if (whole) {   // (a size the second set exists at)
        for (int rows = std::min(prefill_max, kStageRows); rows > prefill && want == prefill; rows /= 2)
            if (left >= 8 * (int64_t) rows && (chunk_cap > kStageRows ? fits(rows) : holds(rows))) want = rows;
        if (chunk_cap > kStageRows || chunk_cap < want || !fits(chunk_cap)) chunk_set(want);
        chunk_rows = want;
        return;
    }
    for (int rows = prefill_max; rows > prefill && want == prefill; rows /= 2)
        if (left > rows / 2 && holds(rows)) want = rows;
    if (chunk_cap < want || !fits(chunk_cap)) chunk_set(want);
    chunk_rows = want;
}

bool Engine::chunk_give() {
    if (chunk_cap <= prefill || chunk_held || m->in_ram) return false;
    chunk_set(prefill);
    return true;
}

void Engine::chunk_back() {
    if (!m->in_ram || chunk_cap <= prefill) return;
    chunk_set(prefill);
    ahead_drop();
    settle();
}

std::string Engine::batch_problem() {
    if (!MMQ::built()) return "this build has no MMQ kernels";
    const Geometry& g = m->g;
    for (const Layer& L : m->layers) {
        for (const Mat* W : {&L.wq, &L.wk, &L.wv, &L.wrel, &L.wgate, &L.wo}) {
            if (W->type == GgmlType::BF16) {   // BF16: widened and through a GEMM
                bf16_chunks = true;
                continue;
            }
            if (!MMQ::fits(W->type, W->n_out)) return "a dense matrix's format has no MMQ kernel here";
            lay_used[MMQ::ds_layout(W->type)] = true;
        }
        if (L.gl.gu_type == GgmlType::BF16 || L.gl.d_type == GgmlType::BF16)
            bf16_chunks = true;   // (BF16 experts: a GEMM an expert)
        if ((L.gl.gu_type != GgmlType::BF16 && !MMQ::fits(L.gl.gu_type, 2 * g.n_ff)) ||
            (L.gl.d_type != GgmlType::BF16 && !MMQ::fits(L.gl.d_type, g.n_embd)))
            return "an expert format has no MMQ kernel here";
        // (a gate/up row that ends inside a kernel's step - FP4 rows on an RTX 50, whose step is 512 values - is
        // read on into the next row, the last one into the blob's down rows, against the zeros that pad the
        // activations: products of zero)
    }
    return {};
}

void Engine::init(const Model& model, int64_t max_ctx, bool q8, bool grow_cells, size_t reserve_bytes) {
    m = &model;
    kv_q8 = q8;
    reserve = reserve_bytes;
    read_switches();
    // (by the card: a chunk's NVFP4 experts on the FP16 tensor cores where the current one has no FP4 ones, but
    // with LAMINA_INK_TC=0; the projections' interleaved copy from 3 rows, on an RTX 50 from 8)
    const char* const tc_set = std::getenv("LAMINA_INK_TC");
    const bool tc_off = tc_set != nullptr && std::atoi(tc_set) == 0;
    auto tc_here = [tc_off] { return !tc_off && MMQ::built() && !MMQ::native_fp4(40); };
    const int il_set = il_proj_min;
    auto il_min = [il_set](int arch) { return il_set > 0 ? il_set : arch >= 10 ? 8 : 3; };
    tc_on = tc_here();
    if (const char* r = std::getenv("LAMINA_INK_TC_MIN")) tc_min = std::max(0, std::atoi(r));
    if (const char* r = std::getenv("LAMINA_INK_TC_SEGS")) tc_segs = std::max(0, std::atoi(r));
    if (prof || nan_probe || xrow_on) use_graphs = false;
    if (nan_probe) nan_at = dzero<long long>(1);
    const Geometry& g = m->g;
    const size_t N = (size_t) g.n_embd;
    st = stream_new();
    CK(cudaGetDevice(&main_dev));
    cell_bytes = (size_t) g.cell_bytes(kv_q8);
    make_rows(D, kMaxT, false);
    logits_h = hzero<float>((size_t) g.n_vocab);
    il_buf = dzero<uint8_t>(K::native_q8_1_il_bytes(kIlIn, kMaxT));   // (the drafter's start
                                                                      // multiplies through the head)
    for (void*& b : il_att) b = dzero<uint8_t>(K::native_q8_1_il_bytes((int) g.n_embd, kMaxT));
    il_proj_min = il_min(main_arch());
    if (const char* r = std::getenv("LAMINA_INK_STAGES")) {
        stages_on = std::atoi(r) != 0;
        stages_apart = std::atoi(r) == 2;
    }
    stage_log = env_on("LAMINA_INK_STAGE_LOG");
    if (const char* r = std::getenv("LAMINA_INK_CHAIN")) chain_cross = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_GROUP")) group_rows = std::max(0, std::atoi(r));
    if (const char* r = std::getenv("LAMINA_INK_TC_PROD")) tc_prod = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_GATE_FUSE")) gate_fuse = std::max(0, std::atoi(r));
    ev_q[0] = event_new();
    for (cudaEvent_t& ev : lag_ev[0]) ev = event_new();
    if (m->sat_dev >= 0) make_sat(tc_here, il_min);
    if (!main_clocks.empty() && main_clocks != "0") {
        // The first card's own lock, held through every request: a card that works a part of the time (a split's,
        // or beside the CPU's experts) is left by the driver at one clock or another.
        std::string why;
        const bool form = clocks.add(main_dev, main_clocks, why);
        main_locked = form && clocks.locks(main_dev);   // (one the driver refuses: said at the add)
        if (!form)
            std::fprintf(stderr, "lamina: --main-gpu-clocks %s: %s: GPU %d keeps the driver's clocks\n",
                         main_clocks.c_str(), why.c_str(), main_dev);
    }
    if (sat) {
        sat->pack_main = dzero<float>((size_t) ik::kCarry * kMaxT * N);
        sat->pin = hzero<float>((size_t) ik::kCarry * kMaxT * N);
        // the crossings both ways: the pair's peer access (LAMINA_P2P_INK_CROSS=0, an A/B: through pinned memory)
        lamina::core::PeerLinks::get().setup({{main_dev, sat->dev}, {sat->dev, main_dev}},
                                             "the layer split's crossings");
        const char* pv = std::getenv("LAMINA_P2P_INK_CROSS");
        const lamina::core::PeerLinks& pl = lamina::core::PeerLinks::get();
        cross_peer = (pv == nullptr || std::atoi(pv) != 0) && pl.maker(main_dev, sat->dev) >= 0;
        cross_pull[1] = pl.maker(main_dev, sat->dev) == sat->dev;   // to the split's card
        cross_pull[0] = pl.maker(sat->dev, main_dev) == main_dev;   // back
        use_card(true);   // (a rows' start-up work goes to the current card's stream)
        make_rows(sat->D, kMaxT, false);
        use_card(false);
    }
    if (sp != nullptr) spark_init();
    if (const char* f = std::getenv("LAMINA_INK_ROUTE")) {
        route_f = std::fopen(f, "wb");
        if (route_f != nullptr) {
            const int32_t head[3] = {(int32_t) g.n_layers, (int32_t) g.n_expert, (int32_t) g.top_k};
            std::fwrite("INKR", 1, 4, route_f);
            std::fwrite(head, 4, 3, route_f);
            for (const Layer& L : m->layers) {
                const int64_t b = (int64_t) L.stride;
                std::fwrite(&b, 8, 1, route_f);
            }
        }
    }
    if (m->in_ram) make_ram_experts();
    if (prefill > 0) make_chunks(max_ctx);
    make_visits();
    if (cache_on) make_cache_bufs();
    const int64_t fits = size_context(max_ctx, grow_cells);
    make_lots();
    if (!cards.empty()) make_card_bufs();
    mapped = grow ? 0 : ctx;
    if (!ensure(std::min<int64_t>(ctx, kGrow))) {
        std::fprintf(stderr, "lamina: no VRAM for the first cells\n");
        throw Fatal{1};
    }
    if (m->in_ram) {
        if (env_on("LAMINA_INK_POOLBENCH")) pool_bench();
        place();
        std::fprintf(
            stderr,
            "lamina: %lld of the %zu experts on the GPU (%.2f GiB), the others the CPU's (%d threads); "
            "they give way to the cells as the context grows%s\n",
            (long long) n_held, m->ranked.size(), (double) slot_bytes() / (double) (1ull << 30), pool->workers() + 1,
            m->n_fixed > 0 ? (", down to the " + std::to_string(m->n_fixed) + " that RAM has no room for").c_str()
                           : "");
    }
    const uint64_t per_all = (uint64_t) g.n_full_visits() * 2 * cell_bytes;
    std::string with;
    for (const Card& c : cards)
        with += ", " + std::to_string(c.cap) + (sat && (c.dev == main_dev || c.dev == sat->dev) ? " more" : "") +
                " on GPU " + std::to_string(c.dev) + " (" + c.name + ")";
    std::fprintf(
        stderr,
        "lamina: a context of %lld tokens (%s cells: %.1f KiB a token over %lld full-attention "
        "applications, %.0f MiB of window cells), %s%s%s; prompts %d rows a chunk%s\n",
        (long long) ctx, kv_q8 ? "q8_0" : "FP16", (double) per_all / 1024.0, (long long) g.n_full_visits(),
        (double) ring_bytes / kMiB, grow ? "mapped as it grows" : "allocated whole",
        cards.empty()
            ? ""
            : (": " + std::to_string(fits) + (sat ? " on the two cards with the layers" : " on this GPU")).c_str(),
        with.c_str(), prefill > 0 ? prefill : kMaxT,
        sat && P2.cap > 0 ? (std::string(", the two cards at once") +
                             (elastic() ? ", " + std::to_string(std::min(prefill_max, kStageRows)) + " for " +
                                              std::to_string(8 * std::min(prefill_max, kStageRows)) + " tokens or more"
                                        : ""))
                                .c_str()
        : !elastic()      ? ""
        : m->in_ram
            ? (", " + std::to_string(prefill_max) + " for a long part, in the VRAM of the experts used least").c_str()
            : (", " + std::to_string(prefill_max) + " while this GPU's free VRAM holds their buffers").c_str());
}

void Engine::read_switches() {
    prof_level = std::getenv("LAMINA_INK_PROF") ? std::max(0, std::atoi(std::getenv("LAMINA_INK_PROF"))) : 0;
    if (prof_level == 2 && m->sat_dev >= 0) {   // (its events are one card's)
        std::fprintf(stderr, "lamina: LAMINA_INK_PROF=2 times one card's launches: with a layer split, 1\n");
        prof_level = 1;
    }
    prof = prof_level > 0;
    if (const char* d = std::getenv("LAMINA_INK_DUP")) {
        const std::string t = d;
        const size_t c = t.rfind(':');
        dup_name = t.substr(0, c);
        dup_n = c == std::string::npos ? 1 : std::max(0, std::atoi(t.c_str() + c + 1));
    }
    nan_probe = env_on("LAMINA_INK_NAN");
    xrow_on = env_on("LAMINA_INK_XROW");
    if (const char* r = std::getenv("LAMINA_INK_ROWS")) feed_rows = std::max(1, std::min(kMaxT, std::atoi(r)));
    if (const char* r = std::getenv("LAMINA_INK_CHUNK_MIN")) chunk_min = std::max(1, std::atoi(r));
    if (const char* r = std::getenv("LAMINA_INK_FUSE")) fuse_products = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_MMA")) mma_q8 = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_QHALF")) q_half = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_LOT_IMAGE")) img_on = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_XFER")) xfer_mode = std::max(0, std::min(2, std::atoi(r)));
    if (const char* r = std::getenv("LAMINA_INK_AHEAD_NEXT")) ahead_across = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_MMA_ROWS")) mma_rows = std::max(2, std::min(8, std::atoi(r)));
    if (const char* r = std::getenv("LAMINA_INK_QKV")) fuse_qkv = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_MIXNORM")) fuse_mix = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_DRAW_RULE")) draw_rule = std::atoi(r) != 0;
    if (const char* r = std::getenv("LAMINA_INK_IL")) {   // bit 0: a product alone, bit 1: the projections
        il_on = (std::atoi(r) & 1) != 0;
        il_proj = (std::atoi(r) & 2) != 0;
    }
    if (const char* r = std::getenv("LAMINA_INK_ILP")) il_proj_min = std::max(2, std::atoi(r));
    if (const char* r = std::getenv("LAMINA_INK_AHEAD")) ahead_on = std::atoi(r) != 0;
}

void Engine::make_sat(const std::function<bool()>& tc_here, const std::function<int(int)>& il_min) {
    const Geometry& g = m->g;
    const size_t N = (size_t) g.n_embd;
    sat = std::make_unique<Sat>();
    sat->dev = m->sat_dev;
    for (cudaEvent_t* e : {&ev_out[0], &ev_out[1], &ev_home[0], &ev_home[1]}) *e = event_new();
    const OnDevice dv(sat->dev);
    for (cudaEvent_t* e : {&ev_took[0], &ev_took[1], &ev_back[0], &ev_back[1], &ev_q[1]}) *e = event_new();
    for (cudaEvent_t& ev : lag_ev[1]) ev = event_new();
    sat->st = stream_new();
    sat->il_buf = dzero<uint8_t>(K::native_q8_1_il_bytes(kIlIn, kMaxT));
    for (void*& b : sat->il_att) b = dzero<uint8_t>(K::native_q8_1_il_bytes((int) g.n_embd, kMaxT));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, sat->dev));
    sat->main_sms_ = std::max(1, prop.multiProcessorCount);
    sat->main_arch_ = prop.major;
    sat->il_proj_min = il_min(prop.major);
    carry_n = carry_most();
    if (carry_n > ik::kCarry) {
        std::fprintf(stderr,
                     "lamina: --layer-split: a crossing carries %d rows of each token, more than %d (a drafter "
                     "of %d layers among them)\n",
                     carry_n, ik::kCarry, sp != nullptr ? sp->n_layer : 0);
        throw Fatal{1};
    }
    sat->pack = dzero<float>((size_t) ik::kCarry * kMaxT * N);
    sat->tc_on = tc_here();
    if (nan_probe) sat->nan_at = dzero<long long>(1);
    std::string why;
    if (!sat_clocks.empty() && sat_clocks != "0" && !clocks.add(sat->dev, sat_clocks, why))
        std::fprintf(stderr, "lamina: --layer-split-clocks %s: %s: GPU %d keeps the driver's clocks\n",
                     sat_clocks.c_str(), why.c_str(), sat->dev);
}

void Engine::make_ram_experts() {
    const Geometry& g = m->g;
    const size_t N = (size_t) g.n_embd;
    const size_t nl = m->layers.size(), ne = (size_t) g.n_expert;
    on_card.resize(nl);
    slot_exp.resize(nl);
    slot_at.assign(nl, std::vector<int32_t>(ne, -1));
    heat.assign(nl, std::vector<float>(ne, 0.f));
    for (size_t l = 0; l < nl; ++l) {
        const Layer& L = m->layers[l];
        on_card[l] = L.n_slots;
        slot_exp[l].assign(L.order.begin(), L.order.begin() + L.n_slots);
        for (int k = 0; k < L.n_slots; ++k) slot_at[l][(size_t) L.order[(size_t) k]] = k;
    }
    // (the start's heat: the ranking's order, a few entries' worth - more of a profile given (a learned one:
    // the first request's routing then has to differ for
    // longer before the experts move); LAMINA_INK_START_HEAT)
    float h0 = m->ranking_given ? 64.f : 8.f;
    if (const char* e = std::getenv("LAMINA_INK_START_HEAT")) h0 = std::max(0.f, (float) std::atof(e));
    for (size_t r = 0; r < m->ranked.size(); ++r)
        heat[(size_t) m->ranked[r].first][(size_t) m->ranked[r].second] =
            h0 * (1.f - (float) r / (float) m->ranked.size());
    n_held = m->n_fixed;
    swap_h = hzero<int32_t>(2 * kSwaps);
    pool = std::make_unique<C::ExpertPool>(cpu_threads);
    const size_t n_ent = (size_t) kMaxT * (size_t) g.top_k;
    moe_h = hzero<int32_t>(n_ent + (size_t) kMaxT * N);
    bell_h = hzero<int32_t>(1);
    rows_h = hzero<float>(n_ent * N);
    D.crows = dzero<float>(n_ent * N);
    size_t xbytes = 0;   // (every expert with a RAM copy: one on the card of the RAM experts too)
    for (const Layer& L : m->layers)
        for (size_t x = 0; x < L.blob_h.size(); ++x) xbytes += L.blob_h[x] != nullptr ? L.stride : 0;
    const size_t xneed = xbytes + kWeightPad + (size_t) n_ent * (N * 8 + 64) +
                         K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff) + (size_t) kMaxT * N * 5 +
                         (256ull << 20);
    size_t xfree = 0, xtotal = 0;
    if (expert_gpu >= 0) {
        const OnDevice dv(expert_gpu);
        CK(lamina::core::device_mem_info(&xfree, &xtotal));
        if (xfree < xneed) {
            std::fprintf(stderr,
                         "lamina: --expert-gpu %d: %.2f GiB free, the RAM experts' copies take %.2f: the CPU "
                         "computes their entries\n",
                         expert_gpu, (double) xfree / (1 << 30), (double) xneed / (1 << 30));
            expert_gpu = -1;
        }
    }
    if (expert_gpu >= 0) {
        xc = std::make_unique<XCard>();
        xc->dev = expert_gpu;
        const OnDevice dv(xc->dev);
        xc->st = stream_new();
        xc->ev = event_new();
        const size_t bytes = xbytes;
        uint8_t* const at = dalloc<uint8_t>(bytes + kWeightPad);
        size_t off = 0;
        xc->blob.assign(nl, std::vector<unsigned long long>(ne, 0));
        // every copy queued at once (one submission where the arena is pinned in one block), then waited for
        std::vector<void*> to;
        std::vector<const void*> from;
        std::vector<size_t> sizes;
        for (size_t l = 0; l < nl; ++l) {
            const Layer& L = m->layers[l];
            for (size_t x = 0; x < L.blob_h.size(); ++x) {
                if (L.blob_h[x] == nullptr) continue;
                to.push_back(at + off);
                from.push_back(L.blob_h[x]);
                sizes.push_back(L.stride);
                xc->blob[l][x] = (unsigned long long) (uintptr_t) (at + off);
                off += L.stride;
            }
        }
        if (!lamina::core::copy_runs(to.data(), from.data(), sizes.data(), to.size(), m->arena_pages == nullptr,
                                     xc->st))
            CK(cudaGetLastError());
        CK(cudaStreamSynchronize(xc->st));
        CK(cudaMemset(at + bytes, 0, kWeightPad));
        xc->ptr_h = hzero<unsigned long long>(n_ent);
        xc->ptr_d = dzero<unsigned long long>(n_ent);
        xc->tab_h = hzero<int32_t>(3 * n_ent + 2);
        xc->tab_d = dzero<int32_t>(3 * n_ent + 2);
        int32_t* moe_d = nullptr;
        CK(cudaHostGetDevicePointer((void**) &moe_d, moe_h, 0));
        xc->nrm_d = (const float*) (moe_d + n_ent);
        CK(cudaHostGetDevicePointer((void**) &xc->rows_d, rows_h, 0));
        xc->xq_d = dzero<uint8_t>((size_t) kMaxT * (N / 32) * kQ8_1Bytes);
        xc->scratch = dzero<uint8_t>(K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff));
        std::fprintf(stderr,
                     "lamina: the RAM experts' copies on GPU %d too: %.2f GiB, a decode forward's entries without "
                     "a slot computed there\n",
                     xc->dev, (double) bytes / (1 << 30));
    }
    acts.resize((size_t) kMaxT * C::kNativeActBytes);
}

void Engine::make_chunks(int64_t max_ctx) {
    const Geometry& g = m->g;
    const size_t N = (size_t) g.n_embd;
    if (const std::string why = batch_problem(); !why.empty()) {
        std::fprintf(stderr, "lamina: prompts go through the decode's forwards, %d rows at a time: %s\n", kMaxT,
                     why.c_str());
        prefill = 0;
    } else {
        // A chunk's buffers are VRAM the cells do not get (~0.75 MiB a row): where this card alone holds the
        // context and would hold less than the one asked for (not set: the floor) with them, fewer rows.
        if (cell_devs.empty()) {
            // (a split's cards each: their full visits' cells, a chunk's rows - the first card two sets where
            // the chunks run in stages)
            int64_t full_sat = 0;
            for (int64_t v = 0; v < g.n_visits(); ++v) full_sat += g.full(g.visit_layer(v)) && m->sat_visit(v);
            const uint64_t per_sat = (uint64_t) full_sat * 2 * cell_bytes;
            const uint64_t per_pos = (uint64_t) g.n_full_visits() * 2 * cell_bytes - per_sat;
            // (with experts in RAM they give way to a longer context: the floor's cells are what must fit)
            const int64_t want_ctx = max_ctx > 0 ? std::min<int64_t>(max_ctx, m->trained_ctx) : kContextFloor;
            const uint64_t want = (uint64_t) (m->in_ram ? std::min(want_ctx, kContextFloor) : want_ctx);
            // (still to come beside the cells: the window rings, the cache's image of them and the buffers of
            // the checkpoints inside a chunk; a chunk's rows with the products' scratch and MMQ's buffers
            // beside them, as measured: 896 MiB at 1,024 rows)
            const uint64_t ring =
                (uint64_t) (g.n_visits() - g.n_full_visits()) * 2 * cell_bytes * (uint64_t) ring_cells(g);
            const uint64_t rest = (cache_on ? 2 * ring + mark_bytes(g, kv_q8) : ring) + (32ull << 20);
            size_t fr = 0, fs = 0, tot = 0;
            CK(lamina::core::device_mem_info(&fr, &tot));
            if (sat) {
                const OnDevice dv(sat->dev);
                CK(lamina::core::device_mem_info(&fs, &tot));
            }
            // The rule the context's sizing applies (size_context), told to a chunk's rows: a split's two cards
            // cover the same tokens, each only the full visits it runs, and the one with room past its share of
            // those takes the older cells of every full visit as a cell card - on one card.  A card is charged for
            // the tokens it carries itself, never for the pair's total, which no pair of unequal cards offers: that
            // demand left a 24 GB and a 16 GB card's split to the decode's forwards
            // (lamina/inkling2/prefill_budget.hpp).
            size_t x_most = 0;   // (the RAM experts give way to a chunk's buffers: their scratch)
            if (m->in_ram)
                for (const Layer& L : m->layers)
                    x_most = std::max(x_most, (size_t) (g.n_expert - L.n_slots) * L.stride + kWeightPad);
            lamina::inkling2::PrefillBudget budget;
            budget.per_pos = per_pos;
            budget.per_sat = per_sat;
            budget.per_all = (uint64_t) g.n_full_visits() * 2 * cell_bytes;
            budget.beside = rest + (125ull << 20);   // (the rings, their image, the products' scratch)
            budget.reserve = reserve;
            budget.sat_keep = sat_keep;
            budget.extra_main = (uint64_t) x_most + m->twin_bytes;   // (a twin's weights: VRAM twice)
            budget.free_main = fr;
            budget.free_sat = fs;
            budget.split = sat != nullptr;
            budget.trained_ctx = (uint64_t) m->trained_ctx;
            auto short_of = [&](int rows) {   // (with the drafter: the rows' mixes of the target's states too)
                budget.chunk_main = chunk_bytes_here(rows);
                budget.chunk_sat = chunk_bytes(rows);
                uint64_t fits = 0, more = 0, held = 0;
                return budget.short_of(want, fits, more, held);
            };
            const int asked = prefill;
            while (prefill >= 128 && short_of(prefill)) prefill /= 2;
            if (prefill < 128) prefill = 0;
            if (prefill != asked) {
                const int at = prefill > 0 ? prefill : 128;
                budget.chunk_main = chunk_bytes_here(at);
                budget.chunk_sat = chunk_bytes(at);
                uint64_t fits = 0, more = 0, held = 0;
                budget.short_of(want, fits, more, held);
                std::fprintf(
                    stderr,
                    "lamina: prompts %s: %s VRAM beside the model holds the cells of %lld tokens, under the %lld asked\n",
                    prefill > 0
                        ? ("in chunks of " + std::to_string(prefill) + " rows, not " + std::to_string(asked)).c_str()
                        : ("through the decode's forwards, " + std::to_string(kMaxT) + " rows at a time").c_str(),
                    sat ? "the cards'" : "this GPU's", (long long) held, (long long) want);
            }
        }
    }
    if (prefill > 0) {
        mmq = std::make_unique<MMQ::Context>();
        if (sat) {
            const OnDevice dv(sat->dev);
            sat->mmq = std::make_unique<MMQ::Context>();
        }
        chunk_alloc(prefill);
        if (m->in_ram) {   // the experts' scratch and its uploads, the start's rates for a chunk's split
            size_t most = 0;
            for (const Layer& L : m->layers) most = std::max(most, (size_t) g.n_expert * L.stride);
            x_vm = std::make_unique<lamina::core::VmmRange>();
            if (!x_vm->reserve(most + kWeightPad)) {
                std::fprintf(stderr, "lamina: the address range of a chunk's experts could not be reserved\n");
                throw Fatal{1};
            }
            st_up = stream_new();
            for (cudaEvent_t& e : up_ev) e = event_new(cudaEventDefault);
            rates();
            nrm_p = hzero<float>((size_t) chunk_most() * N);
            crow_p = hzero<float>((size_t) kChunkCpu * N);
            cdst_p = hzero<int32_t>(kChunkCpu);
            x_rows = dzero<float>((size_t) kChunkCpu * N);
            x_dst = dzero<int32_t>(kChunkCpu);
            cacts.resize((size_t) chunk_most() * C::kNativeActBytes);
            cact_of.assign((size_t) chunk_most(), -1);
        }
    }
}

void Engine::make_visits() {
    const Geometry& g = m->g;
    const size_t C = (size_t) g.n_conv;
    conv_floats = (C - 1) * (size_t) g.conv_channels();
    const int64_t nv = g.n_visits();
    conv_all = dzero<float>((size_t) nv * conv_floats);
    win_raw = dzero<float>((size_t) nv * win_raw_floats());
    ring_cap = ring_cells(g);
    int n_win = 0;
    for (int64_t v = 0; v < nv; ++v) n_win += !g.full(g.visit_layer(v));
    ring_bytes = (size_t) n_win * 2 * (size_t) ring_cap * cell_bytes;
    rings = dzero<uint8_t>(ring_bytes);
    if (sat) {   // (a visit's place in the three arrays is the same on either card)
        const OnDevice dv(sat->dev);
        sat->conv_all = dzero<float>((size_t) nv * conv_floats);
        sat->win_raw = dzero<float>((size_t) nv * win_raw_floats());
        sat->rings = dzero<uint8_t>(ring_bytes);
        sat->v0 = (int) nv;
        for (int64_t v = 0; v < nv; ++v)
            if (m->sat_visit(v)) {
                sat->v0 = std::min(sat->v0, (int) v);
                sat->v1 = (int) v + 1;
            }
        for (int64_t v = 0; v < nv; ++v) {
            const int win = g.full(g.visit_layer(v)) ? 0 : 1;
            sat->w0 += v < sat->v0 ? win : 0;
            sat->w1 += v < sat->v1 ? win : 0;
        }
    }
    visits.resize((size_t) nv);
    if (m->in_ram) sent_rows.assign((size_t) nv, std::vector<int32_t>((size_t) g.n_expert, 0));
    int wi = 0;
    for (int64_t v = 0; v < nv; ++v) {
        Visit& V = visits[(size_t) v];
        V.layer = (int) g.visit_layer(v);
        V.pass = (int) g.visit_pass(v);
        V.conv = (on_sat((int) v) ? sat->conv_all : conv_all) + (size_t) v * conv_floats;
        V.cells.q8 = kv_q8 ? 1 : 0;
        if (!g.full(V.layer)) {
            uint8_t* const of = on_sat((int) v) ? sat->rings : rings;
            V.ring_at = wi;
            V.cells.ring = 1;
            V.cells.cap = ring_cap;
            V.cells.k = of + (size_t) (2 * wi) * (size_t) ring_cap * cell_bytes;
            V.cells.v = of + (size_t) (2 * wi + 1) * (size_t) ring_cap * cell_bytes;
            ++wi;
        }
    }
}

void Engine::make_cache_bufs() {
    // get)
    auto mark_bufs_new = [&](MarkBufs& b) {   // (the card current)
        b.ring = dalloc<uint8_t>((size_t) kMarkRings * 2 * (size_t) ring_cap * cell_bytes);
        b.conv = dalloc<float>((size_t) kMaxMarks * conv_floats);
        b.ev_in = event_new();
        for (cudaEvent_t& e : b.ev_ring) e = event_new();
        for (cudaEvent_t& e : b.ev_conv) e = event_new();
    };
    snap = dalloc<uint8_t>(state_bytes());
    snap_via = hzero<uint8_t>(state_bytes());
    st_snap = stream_new();
    ev_snap = event_new();
    ev_landed = event_new();
    CK(cudaEventRecord(ev_landed, st_snap));
    mark_bufs_new(mk);
    if (sat) {   // (the split's card: its visits' part of the image, its marks' buffers)
        const OnDevice dv(sat->dev);
        const size_t per = 2 * (size_t) ring_cap * cell_bytes;
        sat->snap =
            dalloc<uint8_t>((size_t) (sat->w1 - sat->w0) * per + (size_t) (sat->v1 - sat->v0) * conv_floats * 4);
        sat->st_snap = stream_new();
        sat->ev_snap = event_new();
        sat->ev_landed = event_new();
        CK(cudaEventRecord(sat->ev_landed, sat->st_snap));
        mark_bufs_new(sat->mk);
    }
}

int64_t Engine::size_context(int64_t max_ctx, bool grow_cells) {
    const Geometry& g = m->g;
    const size_t D_ = (size_t) g.head_dim;
    const int64_t nv = g.n_visits();
    int64_t full_sat = 0;   // the full visits a split runs on its card: their cells are there
    for (int64_t v = 0; v < nv; ++v) full_sat += g.full(g.visit_layer(v)) && on_sat((int) v);
    const uint64_t per_pos = (uint64_t) (g.n_full_visits() - full_sat) * 2 * cell_bytes;
    auto held_by = [&](size_t free, uint64_t keep, uint64_t per) {   // (a card without full visits holds any)
        return per == 0 ? m->trained_ctx : (int64_t) ((free > keep ? free - keep : 0) / per);
    };
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    // (with experts in RAM what is free now is the cells' once every expert has given way: but a chunk's scratch
    // then holds a layer's)
    size_t x_most = 0;
    if (m->in_ram && prefill > 0) {
        for (const Layer& L : m->layers)
            x_most = std::max(x_most, (size_t) (g.n_expert - L.n_slots) * L.stride + kWeightPad);
        fr -= std::min(fr, x_most);
    }
    {   // (first the decode rows' partial sums, a stretch each of the cells this card may hold: VRAM too)
        const int64_t want = max_ctx > 0 ? max_ctx : m->trained_ctx;
        const int64_t cells = std::min<int64_t>(want, held_by(fr, reserve, per_pos));
        D.n_part = stretches(cells + 2 * 32768) + 2;
        D.part = dzero<float>((size_t) kMaxT * (size_t) g.n_head * (size_t) D.n_part * (D_ + 2));
        CK(lamina::core::device_mem_info(&fr, &tot));
        fr -= std::min(fr, x_most);
    }
    int64_t fits = held_by(fr, reserve, per_pos) / kGrow * kGrow;
    const uint64_t per_all = (uint64_t) g.n_full_visits() * 2 * cell_bytes, per_sat = per_all - per_pos;
    size_t sat_free = 0;
    if (sat) {   // the split's card: its rows' partial sums, and the cells its VRAM holds above what it leaves free
        const OnDevice dv(sat->dev);
        sat->D.n_part = D.n_part;
        sat->D.part = dzero<float>((size_t) kMaxT * (size_t) g.n_head * (size_t) D.n_part * (D_ + 2));
        size_t ts = 0;
        CK(lamina::core::device_mem_info(&sat_free, &ts));
        fits = std::min(fits, held_by(sat_free, sat_keep, per_sat) / kGrow * kGrow);
    }
    grow = grow_cells && lamina::core::vmm_available();
    full_of.assign(visits.size(), -1);
    int n_full = 0;
    for (size_t v = 0; v < visits.size(); ++v)
        if (!visits[v].cells.ring) full_of[v] = n_full++;
    {   // a unit: positions whose K (and V) are whole mapping chunks
        const uint64_t G = grow ? lamina::core::vmm_granularity() : 1;
        unit = (int64_t) (std::lcm<uint64_t>(G, cell_bytes) / cell_bytes);
        unit = (kGrow + unit - 1) / unit * unit;
    }
    if (!cell_devs.empty() && !grow) {
        std::fprintf(stderr, "lamina: --cell-gpus left out: cells move between cards only where they are mapped as the "
                             "context grows (--kv-grow, CUDA virtual memory)\n");
        cell_devs.clear();
    }
    int64_t on_cards = 0;
    if (sat && grow && fits >= 3 * unit) {
        // A split's two cards hold the cells of as many tokens as the fuller one has room for beside its layers.
        // The other has VRAM past its share of them: it holds older cells there, as a cell card does (all the
        // full visits', scored where they are) - less what a chunk's buffers grow by.
        // (and the buffers made after this: the cards' partial sums, the pinned rows' pages)
        const uint64_t growth = elastic() ? chunk_bytes(prefill_max) - chunk_bytes(prefill) : 0,
                       spare_mib = 256ull << 20;
        uint64_t most_here = chunk_bytes_here(prefill);   // (this card's rows at their largest:
                                                          // two sets up to the staged size)
        for (int r = prefill; elastic() && r <= prefill_max; r *= 2)
            most_here = std::max(most_here, chunk_bytes_here(r));
        const uint64_t own_here =
            (uint64_t) fits * per_pos + reserve + (most_here - chunk_bytes_here(prefill)) + spare_mib;
        const uint64_t own_there = (uint64_t) fits * per_sat + sat_keep + growth + spare_mib;
        const uint64_t more_here = fr > own_here ? fr - own_here : 0,
                       more_there = sat_free > own_there ? sat_free - own_there : 0;
        if (std::max(more_here, more_there) >= (uint64_t) (4 * unit) * per_all)
            cards_add(more_here >= more_there ? main_dev : sat->dev, SIZE_MAX, per_all, on_cards,
                      std::max(more_here, more_there));
        CK(cudaSetDevice(main_dev));
    }
    if (main_limit > 0) fits = std::min(fits, std::max(3 * unit, main_limit / unit * unit));
    if (!cell_devs.empty() && fits < 3 * unit)
        std::fprintf(stderr, "lamina: the cell cards are left out: this GPU keeps under %lld cells itself\n",
                     (long long) (3 * unit));
    else
        for (size_t i = 0; i < cell_devs.size(); ++i) cards_add(cell_devs[i], i, per_all, on_cards);
    // the cell cards' pairs with the cards whose cells they score (core::PeerLinks): with each one's peer access
    // every cell card reaches, a decode forward's rows cross by peer copies (LAMINA_P2P_INK_CELLS=0, an A/B: through
    // pinned memory)
    if (!cards.empty()) {
        std::vector<int> homes{main_dev};
        if (sat) homes.push_back(sat->dev);
        std::vector<std::pair<int, int>> crossings;
        for (const Card& c : cards)
            for (const int h : homes)
                if (c.dev != h) {
                    crossings.emplace_back(c.dev, h);
                    crossings.emplace_back(h, c.dev);
                }
        lamina::core::PeerLinks& pl = lamina::core::PeerLinks::get();
        if (!crossings.empty()) pl.setup(crossings, "the cell cards' rows");
        const char* pv = std::getenv("LAMINA_P2P_INK_CELLS");
        const bool on = pv == nullptr || std::atoi(pv) != 0;
        for (size_t k = 0; k < homes.size(); ++k) {
            bool all = on;
            for (const Card& c : cards) all = all && (c.dev == homes[k] || pl.reaches(c.dev, homes[k]));
            cells_peer[k] = all;
        }
    }
    CK(cudaSetDevice(main_dev));
    const int64_t trained = m->trained_ctx;
    const int64_t all = fits + on_cards;
    near_cap = fits;
    if (max_ctx > 0) {
        ctx = max_ctx;
        if (all < ctx && !grow) {   // (the cells allocated whole: they would not fit)
            std::fprintf(stderr,
                         "lamina: --max-context %lld is past the %lld tokens the free VRAM holds cells for, "
                         "allocated whole (--no-kv-grow)\n",
                         (long long) ctx, (long long) all);
            throw Fatal{1};
        }
        if (all < ctx)
            std::fprintf(stderr,
                         "lamina: --max-context %lld is past the %lld tokens the free VRAM holds cells for: a "
                         "sequence ends there\n",
                         (long long) ctx, (long long) all);
    } else {
        ctx = std::min(trained, all);
        if (ctx < kContextFloor) {
            std::fprintf(stderr,
                         "lamina: the free VRAM holds the cells of %lld tokens, under the %lld a context that is "
                         "not set starts at (--max-context N sets one)\n",
                         (long long) all, (long long) kContextFloor);
            throw Fatal{1};
        }
    }
    return fits;
}

void Engine::make_lots() {
    // A lot's ranges: the whole context where no cell card takes the older cells; else a window the layers' cards'
    // cells have room to move in - twice what the cards hold - that follows the sequence (window_for).  The
    // context's addresses a lot would not fit an RTX 3090's process at 1,048,576 tokens.
    lot_span = cards.empty() ? ctx : std::min<int64_t>(ctx, (2 * near_cap + 4 * unit + unit - 1) / unit * unit);
    if (const char* e = std::getenv("LAMINA_INK_LOT_SPAN"); e != nullptr && !cards.empty())   // (a test's: the
                                                                                              // window's moves)
        lot_span = std::min<int64_t>(ctx, std::max<int64_t>(4 * unit, std::atoll(e) / unit * unit));
    for (Visit& V : visits) {
        if (V.cells.ring) continue;
        const OnDevice dv(on_sat((int) (&V - visits.data())) ? sat->dev : -1);
        V.cells.cap = ctx;
        const uint64_t bytes = (uint64_t) ctx * cell_bytes;
        if (grow) {
            V.k_lot[0] = std::make_unique<CellRange>();
            V.v_lot[0] = std::make_unique<CellRange>();
            if (!V.k_lot[0]->vm.reserve((uint64_t) lot_span * cell_bytes) ||
                !V.v_lot[0]->vm.reserve((uint64_t) lot_span * cell_bytes)) {
                std::fprintf(stderr, "lamina: the cells' address range could not be reserved\n");
                throw Fatal{1};
            }
            V.k_vm = V.k_lot[0].get();
            V.v_vm = V.v_lot[0].get();
            V.cells.k = V.k_vm->ptr();
            V.cells.v = V.v_vm->ptr();
        } else {
            V.cells.k = dalloc<uint8_t>(bytes);
            V.cells.v = dalloc<uint8_t>(bytes);
        }
    }
    // The lots after the first (the conversations parked on the cards): addresses alone, of which a card has a
    // bound - an RTX 3090 under Windows reports its free VRAM less by what a process reserves past ~130 GiB with
    // its pinned host memory.  A lot stays where each card's free VRAM is what it was with kLotSpare of addresses
    // to spare (the pinned buffers made later: checkpoints).
    lots = 1;
    int lots_most = kLots;   // (LAMINA_INK_LOTS: a test's - 1: no conversation
                             // stays on the cards; 2: one beside the live)
    if (const char* e = std::getenv("LAMINA_INK_LOTS")) lots_most = std::max(1, std::min(kLots, std::atoi(e)));
    for (int l = 1; grow && cache_on && park_here && !m->in_ram && l < lots_most; ++l) {
        auto free_on = [&](bool there) {
            const OnDevice dv(there ? sat->dev : -1);
            size_t fr = 0, tot = 0;
            CK(lamina::core::device_mem_info(&fr, &tot));
            return fr;
        };
        const size_t f0 = free_on(false), f1 = sat ? free_on(true) : 0;
        bool ok = true;
        for (Visit& V : visits) {
            if (V.cells.ring) continue;
            const OnDevice dv(on_sat((int) (&V - visits.data())) ? sat->dev : -1);
            V.k_lot[l] = std::make_unique<CellRange>();
            V.v_lot[l] = std::make_unique<CellRange>();
            ok = ok && V.k_lot[l]->vm.reserve((uint64_t) lot_span * cell_bytes) &&
                 V.v_lot[l]->vm.reserve((uint64_t) lot_span * cell_bytes);
        }
        for (int there = 0; ok && there < (sat ? 2 : 1); ++there) {
            const OnDevice dv(there ? sat->dev : -1);
            lamina::core::VmmRange spare_addr;
            size_t fr_now = 0, tot_now = 0;
            ok = spare_addr.reserve(kLotSpare) && lamina::core::device_mem_info(&fr_now, &tot_now) == cudaSuccess &&
                 fr_now + (64ull << 20) >= (there ? f1 : f0);
        }
        if (!ok) {
            for (Visit& V : visits) {
                if (V.cells.ring) continue;
                const OnDevice dv(on_sat((int) (&V - visits.data())) ? sat->dev : -1);
                V.k_lot[l].reset();
                V.v_lot[l].reset();
            }
            break;
        }
        lots = l + 1;
    }
    if (stage_log) std::fprintf(stderr, "lamina: parked: %d lots of the cells' addresses\n", lots);
}

void Engine::make_card_bufs() {
    const Geometry& g = m->g;
    const size_t D_ = (size_t) g.head_dim;
    for (const Card& c : cards) card_lock(c);   // (every lock is known by now: none is added after the first of these)
    const size_t rows = (size_t) kMaxT * (size_t) g.n_head;
    xq_h = hzero<float>(rows * D_);
    xs_h = hzero<float>(rows);
    D.rpart = dzero<float>(cards.size() * rows * (D_ + 2));
    if (sat) {
        const OnDevice dv(sat->dev);
        sat->D.rpart = dzero<float>(cards.size() * rows * (D_ + 2));
    }
    if (prefill > 0) {   // a chunk's rows (the cards' and the pinned ones for the most a chunk grows to)
        const size_t prow = (size_t) chunk_most() * (size_t) g.n_head;
        pq_h = hzero<float>(prow * D_);
        ps_h = hzero<float>(prow);
        // (a staged run's second driver: its own, for the rows a staged chunk has at most)
        const size_t srow = chunk_sets() > 1 ? (size_t) std::min(chunk_most(), kStageRows) * (size_t) g.n_head : 0;
        if (srow > 0) {
            pq_h2 = hzero<float>(srow * D_);
            ps_h2 = hzero<float>(srow);
        }
        chunk_parts(P, ck_dev);
        if (P2.cap > 0) chunk_parts(P2, ck_dev);
        if (sat) {
            use_card(true);
            chunk_parts(sat->P, sat->ck_dev);
            CK(cudaDeviceSynchronize());
            use_card(false);
        }
        for (Card& c : cards) {
            CK(cudaSetDevice(c.dev));
            c.cq = (float*) c.dev_buf(prow * D_ * 4);
            c.cns = (float*) c.dev_buf(prow * 4);
            c.csum = (float*) c.dev_buf(prow * (D_ + 2) * 4);
            c.cseg = (float*) c.dev_buf((size_t) c.seg_rows * g.n_head * (D_ + 2) * 4);
            c.cpos = (int32_t*) c.dev_buf((size_t) chunk_most() * 4);
            const std::vector<int32_t> away((size_t) chunk_most(), kFar);
            CK(cudaMemcpy(c.cpos, away.data(), away.size() * 4, cudaMemcpyHostToDevice));
            c.csum_h = (float*) c.host_buf(prow * (D_ + 2) * 4);
            if (srow > 0) {
                c.cq2 = (float*) c.dev_buf(srow * D_ * 4);
                c.cns2 = (float*) c.dev_buf(srow * 4);
                c.csum2 = (float*) c.dev_buf(srow * (D_ + 2) * 4);
                c.cseg2 = (float*) c.dev_buf((size_t) c.seg_rows * g.n_head * (D_ + 2) * 4);
                c.csum_h2 = (float*) c.host_buf(srow * (D_ + 2) * 4);
                CK(cudaEventCreateWithFlags(&c.ev2, cudaEventDisableTiming));
            }
        }
        CK(cudaSetDevice(main_dev));
    }
    for (uint8_t*& h : stage_h) h = hzero<uint8_t>((size_t) unit * cell_bytes);
}

bool Engine::ensure(int64_t n) {
    if (n <= mapped) return true;
    if (n > ctx) return false;
    const int64_t target = std::min<int64_t>(ctx, (n + kGrow - 1) / kGrow * kGrow);
    const uint64_t G = lamina::core::vmm_granularity();
    auto chunks = [&](int64_t cells) { return (int64_t) (((uint64_t) cells * cell_bytes + G - 1) / G); };
    int64_t ranges = 0, ranges_sat = 0;
    for (size_t v = 0; v < visits.size(); ++v)
        if (visits[v].k_vm) (on_sat((int) v) ? ranges_sat : ranges) += 2;
    int64_t need = 0;
    for (;;) {
        // (the chunks the lot lacks from the first cell on: what a sequence before left mapped is this one's)
        const int64_t c_lo = (int64_t) ((uint64_t) lo * cell_bytes / G);
        need = holes(c_lo, chunks(target), false) * ranges;
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        const int64_t have = spare.room(fr, reserve);
        const bool room = need <= have;
        bool room_sat = true;
        if (ranges_sat > 0) {   // (the split's card: what is free above what it leaves so)
            const OnDevice dv(sat->dev);
            size_t fs = 0, ts = 0;
            CK(lamina::core::device_mem_info(&fs, &ts));
            room_sat = (uint64_t) (holes(c_lo, chunks(target), true) * ranges_sat) * G + sat_keep <= fs;
        }
        if (room && room_sat && (main_limit <= 0 || target - lo <= std::max(3 * unit, main_limit))) break;
        // (the lots' images go first, then a grown chunk's buffers, a lot no conversation is in, the newest cells
        // of the parked conversations not asked for lately; then this sequence's oldest cells go to the cell
        // cards, and where they take none, or it has none to give yet, the other parked conversations' cells go
        // to RAM)
        if ((!room || !room_sat) && (image_give() || chunk_give() || lot_give() || parked_room())) continue;
        if (!evict()) {
            if (evict_held) return false;   // (cells mapped ahead: this step is the sequence's own to take, later)
            if ((!room || !room_sat) && parked_room(true)) continue;
            if (room && room_sat)
                break;                                                      // (the test's limit alone:
                                                                            // the cards have the VRAM)
            if (room_sat && m->in_ram && give_way(need - have)) continue;   // (the experts the ranking puts last)
            return false;
        }
    }
    // cells on cards (or a sequence past --cell-spread): this card keeps no more than they do, a few units a step
    if (!cards.empty() && (lo > 0 || (spread > 0 && n > spread)))
        for (int i = 0; i < kBalance; ++i) {
            int64_t least = INT64_MAX;
            for (const Card& c : cards)
                if (card_held(c) + unit <= c.cap) least = std::min(least, c.cells);
            if (least == INT64_MAX || pos() - lo - unit < least + unit || !evict()) break;
        }
    if (evict_held) return false;
    if (!window_for(lo, target)) return false;
    CK(cudaStreamSynchronize(st));
    auto take = [&] { return spare.take(); };
    const int64_t from = (int64_t) ((uint64_t) lo * cell_bytes / G);
    for (Visit& V : visits) {
        if (!V.k_vm) continue;
        const bool there = on_sat((int) (&V - visits.data()));
        const OnDevice dv(there ? sat->dev : -1);
        auto fresh = [] { return (lamina::core::VmmChunk) 0; };   // (the spare chunks are this card's)
        if (there ? !V.k_vm->map_range(from, chunks(target), fresh) || !V.v_vm->map_range(from, chunks(target), fresh)
                  : !V.k_vm->map_range(from, chunks(target), take) || !V.v_vm->map_range(from, chunks(target), take))
            return false;
    }
    mapped = target;
    return true;
}

void Engine::xrow(const char* what, int v, const float* x, int T) {
    if (!xrow_on) return;
    const size_t N = (size_t) m->g.n_embd, n = (size_t) T * N;
    xrow_h.resize(n);
    CK(cudaMemcpyAsync(xrow_h.data(), x, n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    double sum = 0;
    for (const float f : xrow_h) sum += (double) f;
    const float* r = xrow_h.data() + (size_t) (T - 1) * N;
    std::fprintf(stderr, "xrow %s-%d rows %d: %.4f %.4f %.4f ... %.4f %.4f %.4f sum %.6f\n", what, v, T, r[0], r[1],
                 r[2], r[N - 3], r[N - 2], r[N - 1], sum);
}

void Engine::xten(const char* what, int v, const float* x, int T, int H, int W) {
    if (!xrow_on) return;
    const size_t n = (size_t) T * H * W;
    xrow_h.resize(n);
    CK(cudaMemcpyAsync(xrow_h.data(), x, n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    auto edge = [](int n_, std::vector<int>& out) {
        out.clear();
        for (int i = 0; i < n_; ++i)
            if (n_ <= 6 || i < 3 || i >= n_ - 3) out.push_back(i);
    };
    std::vector<int> ts, hs, ds;
    edge(T, ts);
    edge(H, hs);
    edge(W, ds);
    std::fprintf(stderr, "xten %s-%d %d %d %d:", what, v, T, H, W);
    for (const int t : ts)
        for (const int h : hs)
            for (const int d : ds) std::fprintf(stderr, " %.4f", xrow_h[((size_t) t * H + h) * W + d]);
    std::fprintf(stderr, "\n");
}

void Engine::prof_mark(const char* what) {
    if (prof_n == prof_ev.size()) {
        prof_ev.push_back(event_new(cudaEventDefault));
        prof_name.push_back(what);
    }
    prof_name[prof_n] = what;
    CK(cudaEventRecord(prof_ev[prof_n++], st));
}

void Engine::prof_start() {
    if (!prof) return;
    prof_t = Clock::now();
    if (prof_level == 2) {
        prof_n = 0;
        prof_mark("");
    }
}

void Engine::prof_collect() {
    if (prof_level != 2 || prof_n == 0) return;
    CK(cudaStreamSynchronize(st));
    for (size_t i = 1; i < prof_n; ++i) {
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, prof_ev[i - 1], prof_ev[i]));
        prof_ms[prof_name[i]] += (double) ms;
    }
    prof_n = 0;
}

void Engine::tick(const char* what) {
    if (!prof) return;
    if (prof_level == 2) {
        prof_mark(what);
        return;
    }
    CK(cudaStreamSynchronize(st));
    const auto now = Clock::now();
    prof_ms[what] += std::chrono::duration<double, std::milli>(now - prof_t).count();
    prof_t = now;
}

void Engine::tick_part(const char* what) {
    if (prof_level == 3) tick(what);
}

void Engine::copy(float* dst, const float* src, size_t n) {
    CK(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, st));
}

void Engine::mm(const Mat& W, const K::BlockQ8_1* xq, const float* xf, float* y, int T) {
    if (W.type == GgmlType::BF16) {
        K::bf16_gemv_fp32_mmvf_multi(xf, (const uint16_t*) W.d, y, W.n_in, W.n_out, T, st);
    } else if (mma_q8 && W.type == GgmlType::Q8_0 && T >= mma_rows && W.n_in <= kIlIn) {   // (Q8_0 of a window on
                                                                                           // the int8 tensor cores)
        K::native_q8_1_il_from(xq, il_buf, (int) W.n_in, T, st);
        const K::MmaJob j{W.d, il_buf, y, (int) W.n_out};
        if (!K::native_mma_q8_0(&j, 1, (int) W.n_in, T, st))
            K::native_mmvq_il(W.type, W.d, xq, il_buf, y, (int) W.n_in, (int) W.n_out, T, st, false);
    } else if (il_on && T >= (W.n_out >= 16384 ? 2 : 4) && W.n_in <= kIlIn &&
               K::native_mmvq_il_takes(W.type, (int) W.n_in, (int) W.n_out, T)) {   // (the copy is a launch: a small
                                                                                    // product pays it from 4 rows)
        K::native_q8_1_il_from(xq, il_buf, (int) W.n_in, T, st);
        K::native_mmvq_il(W.type, W.d, xq, il_buf, y, (int) W.n_in, (int) W.n_out, T, st, false);
    } else if (K::native_mmvq_supported(W.type)) {
        K::native_mmvq(W.type, W.d, xq, y, W.n_in, W.n_out, T, st);
    } else {
        K::iq_mmvq(W.type, W.d, xq, y, W.n_in, W.n_out, T, st);
    }
}

void Engine::gemm(Rows& R, const float* A, int m_, int k, const float* B, int T, float* C) {
    lamina::kernels::Gemm32 p;
    p.x = B;
    p.w = A;
    p.y = C;
    p.T = T;
    p.N = m_;
    p.K = k;
    lamina::kernels::gemm32(p, {R.gsc, R.gsc_bytes}, st);
}

int Engine::mark_ring(MarkBufs& b) {
    const int s = b.next;
    b.next = (b.next + 1) % kMarkRings;
    if (b.ring_used[s]) CK(cudaStreamWaitEvent(st, b.ev_ring[s], 0));
    return s;
}

float* Engine::mark_conv(MarkBufs& b, size_t k) {
    if (b.conv_used[k]) CK(cudaStreamWaitEvent(st, b.ev_conv[k], 0));
    return b.conv + k * conv_floats;
}

void Engine::mark_out(MarkBufs& b, uint8_t* host, size_t at, const void* from, size_t bytes, cudaEvent_t freed) {
    CK(cudaEventRecord(b.ev_in, st));
    const cudaStream_t ss = snap_stream();
    CK(cudaStreamWaitEvent(ss, b.ev_in, 0));
    if (!soft(cudaMemcpyAsync(host + at, from, bytes, cudaMemcpyDeviceToHost, ss))) marks_lost.push_back(host);
    CK(cudaEventRecord(freed, ss));
}

void Engine::ahead_drop() {
    if (st_up != nullptr) CK(cudaStreamSynchronize(st_up));
    ahead_v = -1;
    blk_lo = blk_hi = 0;
}

void Engine::up_rate() {
    float ms = 0;
    if (up_mb >= 24.0 && cudaEventElapsedTime(&ms, up_ev[0], up_ev[1]) == cudaSuccess && ms > 0)
        up_ms_mb = std::min(up_ms_mb, (double) ms / up_mb);
    if (gpu_timed && cudaEventElapsedTime(&ms, up_ev[2], up_ev[3]) == cudaSuccess && ms > 0)
        gpu_ms += (gpu_ms > 0 ? 0.25 : 1.0) * ((double) ms - gpu_ms);
    (void) cudaGetLastError();
    up_mb = 0;
    gpu_timed = false;
}

size_t Engine::scratch_cap(const Layer& L) const {
    const size_t have = (size_t) x_chunks * (size_t) lamina::core::vmm_granularity();
    return have > kWeightPad ? (have - kWeightPad) / L.stride : 0;
}

void Engine::ahead_send(int nv) {
    const Layer& L = m->layers[(size_t) visits[(size_t) nv].layer];
    const int E = (int) m->g.n_expert;
    const int32_t* const at_of = slot_at[(size_t) L.il].data();
    const std::vector<int32_t>& rows = sent_rows[(size_t) nv];
    int cand[ik::kExpertMax], nc = 0;
    for (int k = L.n_slots; k < E; ++k)   // (the ranking's order)
        if (at_of[L.order[(size_t) k]] < 0) cand[nc++] = L.order[(size_t) k];
    if (nc == 0 || gpu_ms <= 0) return;
    const double link = ahead_k * gpu_ms / (up_ms_mb * (double) L.stride / 1e6);
    std::stable_sort(cand, cand + nc, [&](int a, int b) { return rows[(size_t) a] > rows[(size_t) b]; });
    // (an odd visit's experts end at the scratch's end, past the current block; an even one's start at its start,
    // before the current block - or anywhere where that block is empty)
    const size_t cap = scratch_cap(L), used = (blk_hi + L.stride - 1) / L.stride;
    const size_t room = nv & 1 ? (cap > used ? cap - used : 0) : blk_hi > blk_lo ? blk_lo / L.stride : cap;
    const int n = (int) std::min<double>((double) std::min<size_t>((size_t) nc, room), link);
    if (n == 0) return;
    bool take[ik::kExpertMax] = {};
    for (int i = 0; i < n; ++i) take[cand[i]] = true;
    uint8_t* const at = x_vm->base() + (nv & 1 ? (cap - (size_t) n) * L.stride : 0);
    ahead_exp.clear();
    for (int k = L.n_slots; k < E;) {   // (runs of the order's experts: their blobs are in a row in RAM)
        if (!take[L.order[(size_t) k]]) {
            ++k;
            continue;
        }
        const int k0 = k;
        const size_t p0 = ahead_exp.size();
        for (; k < E && take[L.order[(size_t) k]]; ++k) ahead_exp.push_back(L.order[(size_t) k]);
        CK(cudaMemcpyAsync(at + p0 * L.stride, L.blob_h[(size_t) L.order[(size_t) k0]], (size_t) (k - k0) * L.stride,
                           cudaMemcpyHostToDevice, st_up));
    }
    ahead_v = nv;
    ahead_ns = on_card[(size_t) L.il];
}

void Engine::head(Rows& R, int r0, int n) {
    head_norm(R, r0, n, true, false);
    head_logits(R, R.img, R.nrm, n);
    tick("head");
}

void Engine::head_all(Rows& R, int T, int n) {
    head_norm(R, 0, T, !R.batch, R.batch);
    spark_tap(R, (int) sp->taps.size() - 1, T, R.nrm);
    spark_inject(R, T);
    if (n > 0) {
        const int N = (int) m->g.n_embd, r0 = T - n;
        const K::BlockQ8_1* rows_q8 = R.img + (size_t) r0 * (size_t) (N / 32);
        if (R.batch) {   // (a chunk's rows have no images: its last row's)
            K::native_quantize_q8_1(R.nrm + (size_t) r0 * N, R.img, N, n, st);
            rows_q8 = R.img;
        }
        head_logits(R, rows_q8, R.nrm + (size_t) r0 * N, n);
    }
    tick("head");
}

void Engine::embed_row(int32_t tok, float* row) {
    const Geometry& g = m->g;
    const size_t N = (size_t) g.n_embd;
    // (a type the file check took: floats_readable)
    lamina::core::read_floats((uint32_t) m->embd_type, m->embd.get() + (size_t) tok * m->embd_row, N, row);
    double ss = 0;
    for (size_t i = 0; i < N; ++i) ss += (double) row[i] * (double) row[i];
    const float inv = 1.0f / std::sqrt((float) (ss / (double) N) + g.eps);
    for (size_t i = 0; i < N; ++i) row[i] = row[i] * inv * m->tok_norm[i];
}

void Engine::embed(Rows& R, const int32_t* tok, int T, int64_t p0) {
    const size_t N = (size_t) m->g.n_embd;
    for (int t = 0; t < T; ++t) {
        const int32_t r = img != nullptr ? img->row(p0 + t) : -1;
        if (r >= 0) std::memcpy(R.emb_h + (size_t) t * N, img->rows.data() + (size_t) r * N, N * 4);
        else embed_row(tok[t], R.emb_h + (size_t) t * N);
    }
}

void Engine::rope_rows(float* cs_h, int64_t p0, int T) {
    const size_t half = sp_theta.size();
    for (int t = 0; t < T; ++t)
        for (size_t k = 0; k < half; ++k) {
            const double th = std::fmod((double) (p0 + t) * sp_theta[k], 6.283185307179586476925);
            cs_h[((size_t) t * half + k) * 2] = (float) std::cos(th);
            cs_h[((size_t) t * half + k) * 2 + 1] = (float) std::sin(th);
        }
}

void Engine::spark_wrote(int64_t p0, int T, bool is_chunk) {
    if (sp == nullptr) return;
    if (p0 > sp_vhi || p0 < sp_vlo) {   // not on from what the rings hold: they start again here
        sp_vlo = p0;
        sp_whi = 0;
    }
    sp_vhi = p0 + T;
    sp_whi = std::max(sp_whi, p0 + T);
    frnn_p0 = is_chunk ? p0 + T - 1 : p0;
    frnn_n = is_chunk ? 1 : T;
}

void Engine::spark_cut(int64_t at) {
    sp_vhi = std::min(sp_vhi, at);
    sp_vlo = std::min(sp_vlo, sp_vhi);
    frnn_n = 0;
}

std::vector<int32_t> Engine::spark_draft(int32_t x, int n, float min_p) {
    std::vector<int32_t> out;
    const int64_t pn = pos();
    n = std::min(n, kMaxT - 1);
    if (sp == nullptr || n <= 0 || sp_vhi != pn || pn < 1 || frnn_n <= 0 || pn - 1 < frnn_p0 ||
        pn - 1 >= frnn_p0 + frnn_n)
        return out;
    const auto t0 = Clock::now();
    const Spark& s = *sp;
    SparkBlock& b = sb;
    const int T = kMaxT;
    CK(cudaStreamSynchronize(st));   // (the last block has read the pinned rows)
    prof_start();
    CK(cudaMemcpyAsync(b.ctx, frnn + (size_t) (pn - 1 - frnn_p0) * (size_t) s.N, (size_t) s.N * 4,
                       cudaMemcpyDeviceToDevice, st));
    embed_row(x, b.emb_h);
    rope_rows(b.cs_h, pn, T);
    for (int t = 0; t < T; ++t) {
        b.step_h[t] = (int32_t) (pn + T - 1);
        b.step_h[T + 1 + t] = (int32_t) (pn + t);
    }
    b.step_h[T] = (int32_t) (pn + T);
    for (int l = 0; l < s.n_layer; ++l) {
        const SparkRing& r = sp_ring[(size_t) l];
        // the context cells in use: within the layer's reach, of the text the rings hold, not yet written over
        const int64_t lo_cell =
            std::min(pn, std::max({(int64_t) 0, pn - r.see, sp_vlo, sp_whi - r.cells.cap + r.chunk}));
        // (the stretches by the cells in use: whole tiles, three at least, about 64 stretches while the ring's
        // largest allows - a short context is not left to a few blocks of a long reach's stretches)
        const int64_t used = pn + T - lo_cell;
        int64_t c = std::max<int64_t>(3, (used + 64 * ik::kTcCells - 1) / (64 * ik::kTcCells)) * ik::kTcCells;
        c = std::min<int64_t>(c, r.chunk);
        c = std::max<int64_t>(c, (used + r.n_chunks - 1) / r.n_chunks);   // (the grid's blocks hold them)
        c = (c + ik::kTcCells - 1) / ik::kTcCells * ik::kTcCells;
        int32_t* d = b.step_h + 2 * T + 1 + 3 * l;
        d[0] = (int32_t) c;
        d[1] = (int32_t) ((used + c - 1) / c);
        d[2] = (int32_t) (lo_cell % r.cells.cap);
    }
    {
        int32_t* ctl = b.step_h + 2 * T + 1 + 3 * s.n_layer;
        const float one = 1.0f;
        ctl[0] = x;
        std::memcpy(&ctl[1], &one, 4);
        // (a sampled request: the drafts' joint chance to pass under their positions' draws, its floor
        // kSampledFloor of the configs' 0.5 - LAMINA_INK_DRAW_RULE=0: the joint probability as for greedy)
        const bool by_draw = !smp.greedy && draw_rule;
        const float floor = by_draw ? min_p * kSampledFloor : min_p;
        std::memcpy(&ctl[2], &floor, 4);
        ctl[3] = 0;
        ctl[4] = by_draw ? 1 : 0;
        ctl[5] = (int32_t) (uint32_t) smp.seed;
        ctl[6] = (int32_t) (uint32_t) (smp.seed >> 32);
        ctl[7] = (int32_t) (uint32_t) (uint64_t) (pn + 1);
        ctl[8] = (int32_t) (uint32_t) ((uint64_t) (pn + 1) >> 32);
        std::memcpy(&ctl[9], &smp.temperature, 4);
    }
    // the layers and the first draft; the others (their rows of the target's head first) where it is at the floor
    auto issue = [&](cudaGraphExec_t& exec, const std::function<void()>& launches) {
        if (!use_graphs) {
            launches();
        } else {
            if (exec == nullptr) exec = graph_capture(st, launches);
            CK(cudaGraphLaunch(exec, st));
        }
        CK(cudaStreamSynchronize(st));
    };
    // (the head is its bytes: one product of the block's rows reads them once, 0.7 ms where the first row's takes
    // 0.5 and the others' 0.7 - which a block that ends at its first draft does not pay)
    const bool whole = n > 1 && sp_on >= kSparkWhole;
    if (whole) {
        issue(sp_whole[n], [&] { spark_launches(n); });
    } else {
        issue(sp_graph, [&] { spark_launches(); });
        if (n > 1 && b.out_h[0] >= 0) issue(sp_graphs[n], [&] { spark_steps(2, n); });
    }
    if (n > 1) {
        const bool went = b.out_h[0] >= 0;   // (a first draft at the floor: the others' rows are scored)
        sp_on += 0.05f * ((went ? 1.f : 0.f) - sp_on);
    }
    sp_whi = std::max(sp_whi, pn + T);
    for (int i = 0; i < n && b.out_h[2 * i] >= 0 && b.out_h[2 * i] < s.V; ++i) {
        out.push_back(b.out_h[2 * i]);
        std::memcpy(&sp_q[i], &b.out_h[2 * i + 1], 4);
    }
    prof_collect();
    ++sp_blocks;
    sp_ms += ms_since(t0);
    return out;
}

void Engine::steps(Rows& R, int64_t p0, int T) {
    const int64_t live = p0 + T;
    for (int t = 0; t < R.cap; ++t) R.step_h[t] = (int32_t) (p0 + std::min(t, T - 1));
    // the main card's cells, from `lo`: {the first, the stretches in use, the first one's number}
    R.step_h[R.cap] = (int32_t) live;
    R.step_h[R.cap + 1] = (int32_t) lo;
    R.step_h[R.cap + 2] = (int32_t) (stretches(live) - stretch_of(lo));
    R.step_h[R.cap + 3] = (int32_t) stretch_of(lo);
}

void Engine::use_card(bool there) {
    if (!sat || there == at_sat) return;
    std::swap(static_cast<CardState&>(*this), static_cast<CardState&>(*sat));
    at_sat = there;
    CK(cudaSetDevice(there ? sat->dev : main_dev));
}

int Engine::carry_list(const Rows& R, int v, float** buf) const {
    const Geometry& g = m->g;
    const int l = (int) g.visit_layer(v), pass = (int) g.visit_pass(v), res = (int) g.res_block;
    const bool looped = g.looped(l);
    const int use_pass = l >= g.loop_end ? (int) g.n_pass - 1 : pass;
    int n = 0;
    buf[n++] = R.x;
    for (int j = 0; j < (l + res - 1) / res; ++j) buf[n++] = blk_at(R, j, use_pass);
    if (looped && pass > 0) {
        for (int b = 0; b < nblocks(); ++b)
            if (varying(b)) buf[n++] = blk_at(R, b, pass - 1);
        if (l > g.loop_start) buf[n++] = R.pass_out;
    }
    if (looped && (l == g.loop_start ? pass > 0 : pass + 1 < g.n_pass)) buf[n++] = R.prelude;
    // (the drafter's mixes of the target's states, where a tap of the split's card adds to them and one has begun
    // them: else they stay on this card)
    bool taps_there = false;
    for (size_t k = 0; sp != nullptr && k + 1 < sp->taps.size(); ++k)
        taps_there = taps_there || m->sat_visit(sp->taps[k]);
    if (taps_there && sp->taps.front() < v)
        for (int r = 0; r <= sp->n_layer; ++r)
            buf[n++] = R.f_fused + (size_t) r * (size_t) R.cap * (size_t) m->g.n_embd;
    return n;
}

int Engine::carry_most() const {
    float* buf[ik::kCarry + 16];
    int most = 0;
    for (int64_t v = 1; v < m->g.n_visits(); ++v)
        if (m->sat_visit(v) != m->sat_visit(v - 1)) most = std::max(most, carry_list(D, (int) v, buf));
    return most;
}

void Engine::event_wait(cudaEvent_t ev) {
    if (!staging) {
        CK(lamina::core::wait_event(ev));
        return;
    }
    const bool mine = at_sat;
    cudaError_t r;
    {
        const HostTurn turn(stage_mu);
        r = lamina::core::wait_event(ev);
    }
    use_card(mine);
    CK(r);
}

void Engine::stream_wait() {
    if (!staging) {
        CK(lamina::core::wait_stream(st));
        return;
    }
    const bool mine = at_sat;
    const cudaStream_t s = st;
    cudaError_t e;
    {
        const HostTurn turn(stage_mu);
        e = lamina::core::wait_stream(s);
    }
    use_card(mine);
    CK(e);
}

void Engine::ensure_ahead(int64_t n) {
    const int64_t real = n_pos, end = std::min(ctx, real + n);
    evict_end = real;
    evict_held = false;
    while (mapped < end) {
        n_pos = std::max(real, mapped);
        const bool grew = ensure(std::min(ctx, mapped + unit));
        n_pos = real;
        if (!grew) break;
    }
    n_pos = real;
    evict_end = INT64_MAX;
    evict_held = false;
}

void Engine::stage_a(Rows& R, int T, int64_t p0, int par) {
    const size_t row = (size_t) T * (size_t) m->g.n_embd;
    CK(cudaMemcpyAsync(R.x, R.emb_h, row * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.step_d, R.step_h, (size_t) (R.cap + 4) * 4, cudaMemcpyHostToDevice, st));
    if (sp != nullptr)
        CK(cudaMemcpyAsync(R.f_cs, R.f_cs_h, (size_t) T * (size_t) sp->D * 4, cudaMemcpyHostToDevice, st));
    for (int v = 0; v < sat->v0; ++v) visit(v, T, R, p0);
    float* buf[ik::kCarry];
    const int nb = carry_list(R, sat->v0, buf);
    CK(cudaStreamWaitEvent(st, ev_took[par ^ 1], 0));
    for (int i = 0; i < nb; ++i)
        CK(cudaMemcpyAsync(sat->cpin + (size_t) i * row, buf[i], row * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(ev_out[par], st));
    (void) cudaStreamQuery(st);   // (submitted now: the other card waits for it)
}

void Engine::stage_b(const Rows& Rm, int T, int64_t p0, int par) {
    Rows& R = sat->P;
    R.marks = Rm.marks;
    const size_t row = (size_t) T * (size_t) m->g.n_embd;
    float* buf[ik::kCarry];
    int nb = carry_list(R, sat->v0, buf);
    CK(cudaStreamWaitEvent(st, ev_out[par], 0));
    for (int i = 0; i < nb; ++i)
        CK(cudaMemcpyAsync(buf[i], sat->cpin + (size_t) i * row, row * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.step_d, Rm.step_h, (size_t) (R.cap + 4) * 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(ev_took[par], st));
    (void) cudaStreamQuery(st);
    stage_started = true;   // (the events this stage's start records exist: the first card's driver goes on)
    stage_cv.notify_all();
    for (int v = sat->v0; v < sat->v1; ++v) visit(v, T, R, p0);
    nb = carry_list(R, sat->v1, buf);
    CK(cudaStreamWaitEvent(st, ev_home[par ^ 1], 0));
    for (int i = 0; i < nb; ++i)
        CK(cudaMemcpyAsync(sat->cpin_back + (size_t) i * row, buf[i], row * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(ev_back[par], st));
    (void) cudaStreamQuery(st);
}

void Engine::stage_c_in(Rows& R, int T, int par) {
    const size_t row = (size_t) T * (size_t) m->g.n_embd;
    float* buf[ik::kCarry];
    const int nb = carry_list(R, sat->v1, buf);
    CK(cudaStreamWaitEvent(st, ev_back[par], 0));
    for (int i = 0; i < nb; ++i)
        CK(cudaMemcpyAsync(buf[i], sat->cpin_back + (size_t) i * row, row * 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(ev_home[par], st));
    (void) cudaStreamQuery(st);
}

void Engine::stage_c_rest(Rows& R, int T, int64_t p0, int n_head) {
    for (int v = sat->v1; v < (int) visits.size(); ++v) visit(v, T, R, p0);
    if (sp != nullptr) head_all(R, T, n_head);
    else if (n_head > 0) head(R, T - n_head, n_head);
}

void Engine::stage_worker() {
    std::unique_lock<std::mutex> lk(stage_mu);
    for (;;) {
        stage_cv.wait(lk, [&] { return stage_quit || stage_job; });
        if (stage_quit) return;
        const std::function<void()> job = std::move(stage_job);
        stage_job = nullptr;
        use_card(true);
        try {
            job();
        } catch (const Fatal& f) {   // (said where it was thrown)
            stage_failed = f.code != 0 ? f.code : 1;
            stage_started = true;
        }
        stage_busy = false;
        stage_cv.notify_all();
    }
}

int64_t Engine::stage_span(int64_t left) {
    if (!sat || !staged()) return 0;
    const int64_t p0 = pos(), own = std::min(ctx, near_cap) - p0;   // (what the layers' cards
                                                                    // still take themselves)
    const int64_t n = std::min({left, ctx - p0, lo == 0 && own > prefill ? own : kFarStretch});
    return n > prefill ? n : 0;
}

int Engine::stage_run(const int32_t* tok, int64_t n, int64_t at0, int64_t total,
                      const std::function<bool(int64_t)>& progress, const std::function<bool(int64_t)>* settles,
                      const std::vector<PartMark>& inside, int64_t& done) {
    const int64_t first_pos = pos();
    const int rows = chunk_rows, n_chunks = (int) ((n + rows - 1) / rows);
    auto size = [&](int k) { return (int) std::min<int64_t>(rows, n - (int64_t) k * rows); };
    auto p0_of = [&](int k) { return first_pos + (int64_t) k * rows; };
    auto end_of = [&](int k) { return at0 + (int64_t) k * rows + size(k); };
    auto marks_of = [&](int k) { return marks_in(inside, end_of(k) - size(k), end_of(k)); };
    CK(cudaStreamSynchronize(st));
    if (stages_apart) {
        done = 0;
        for (int k = 0; k < n_chunks; ++k) {
            P.marks = marks_of(k);
            sat->P.marks = P.marks;
            if (!chunk(tok + (int64_t) k * rows, size(k), end_of(k) == total)) return -2;
            done = end_of(k) - at0;
            CK(lamina::core::wait_stream(st));
            if (progress && !progress(end_of(k))) return -1;
        }
        return 0;
    }
    far_mode = false;
    std::unique_lock<std::mutex> lk(stage_mu);
    staging = true;
    if (!stage_thread.joinable()) stage_thread = std::thread([this] { stage_worker(); });
    auto begin = [&](int k) {   // chunk k's rows, and its visits before the split
        Rows& R = stage_rows(k);
        R.marks = marks_of(k);   // (stage_b's rows there take them from these)
        embed(R, tok + (int64_t) k * rows, size(k), p0_of(k));
        steps(R, p0_of(k), size(k));
        if (sp != nullptr) rope_rows(R.f_cs_h, p0_of(k), size(k));
        stage_a(R, size(k), p0_of(k), k & 1);
    };
    auto post = [&](int k) {   // its visits on the split's card: posted, and begun (the events its start records)
        const Rows* const Rm = &stage_rows(k);
        const int T = size(k), par = k & 1;
        const int64_t p0 = p0_of(k);
        stage_started = false;
        stage_busy = true;
        stage_job = [this, Rm, T, p0, par] { stage_b(*Rm, T, p0, par); };
        stage_cv.notify_all();
        stage_cv.wait(lk, [&] { return stage_started; });
        use_card(false);
        if (stage_failed != 0) throw Fatal{stage_failed};
    };
    int begun = -1, posted = -1, rc = 0, waited = 0;
    bool stop = false;
    done = 0;
    const auto t_run = std::chrono::steady_clock::now();
    for (int k = 0; k < n_chunks; ++k) {
        if (begun < k) begin(begun = k);
        if (posted < k) post(posted = k);
        const bool mark = settles != nullptr && (*settles)(end_of(k));
        const bool ahead = k + 1 < n_chunks && !stop && !(mark && snap == nullptr);
        const bool image = ahead && mark;
        waited += !ahead && k + 1 < n_chunks;
        if (image) image_part(0);
        if (ahead) begin(begun = k + 1);
        stage_cv.wait(lk, [&] { return !stage_busy; });   // the split's card's stage is queued whole
        use_card(false);
        if (stage_failed != 0) throw Fatal{stage_failed};
        if (image) image_part(1);
        stage_c_in(stage_rows(k), size(k), k & 1);
        if (ahead) post(posted = k + 1);
        stage_c_rest(stage_rows(k), size(k), p0_of(k), end_of(k) == total ? 1 : 0);
        if (image) image_part(2);
        stream_wait();   // chunk k is through
        n_pos += size(k);
        logits_held = false;
        spark_wrote(p0_of(k), size(k), true);
        done = end_of(k) - at0;
        imaged = image;   // (the state after chunk k is the image's: the cards are past it)
        const bool go = !progress || progress(end_of(k));
        imaged = false;
        if (!go) stop = true;
        if (stop && !ahead) {
            rc = -1;
            break;
        }
    }
    staging = false;
    if (stage_log) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run).count();
        std::fprintf(stderr,
                     "lamina: stages: %lld tokens from %lld in %d chunks of %d rows, %d of them after a whole state, "
                     "%.0f ms (%.0f tok/s)\n",
                     (long long) done, (long long) first_pos, n_chunks, rows, waited, ms,
                     1000.0 * (double) done / std::max(ms, 1e-9));
    }
    return rc;
}

void Engine::image_part(int part) {
    const auto [r0, r1, c0, c1] = sat_span();
    const size_t cb = conv_bytes();
    if (part == 1) {
        const OnDevice dv(sat->dev);
        CK(cudaStreamWaitEvent(sat->st, sat->ev_landed, 0));   // (the image before is in its buffer)
        CK(cudaMemcpyAsync(sat->snap, sat->rings + r0, r1 - r0, cudaMemcpyDeviceToDevice, sat->st));
        CK(cudaMemcpyAsync(sat->snap + (r1 - r0), (const uint8_t*) sat->conv_all + c0, c1 - c0,
                           cudaMemcpyDeviceToDevice, sat->st));
        CK(cudaEventRecord(sat->ev_snap, sat->st));
        (void) cudaStreamQuery(sat->st);
        return;
    }
    const uint8_t* const cv = (const uint8_t*) conv_all;
    auto keep_ = [&](size_t at, const uint8_t* from, size_t n) {
        if (n > 0) CK(cudaMemcpyAsync(snap + at, from, n, cudaMemcpyDeviceToDevice, st));
    };
    if (part == 0) {
        snap_dst = nullptr;   // (the image holds no checkpoint's until snap_state sends it)
        snap_pos = -1;
        CK(cudaStreamWaitEvent(st, ev_landed, 0));
        keep_(0, rings, r0);
        keep_(ring_bytes, cv, c0);
    } else {
        keep_(r1, rings + r1, ring_bytes - r1);
        keep_(ring_bytes + c1, cv + c1, cb - c1);
        CK(cudaEventRecord(ev_snap, st));
    }
}

void Engine::carry(bool there) {
    CK(cudaStreamSynchronize(st));
    use_card(there);
}

void Engine::launches(Rows& R, int T, int n_head, int64_t p0, bool commit) {
    CK(cudaMemcpyAsync(R.x, R.emb_h, (size_t) T * (size_t) m->g.n_embd * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.step_d, R.step_h, (size_t) (R.cap + 4) * 4, cudaMemcpyHostToDevice, st));
    tick("embedding");
    if (sp != nullptr)
        CK(cudaMemcpyAsync(R.f_cs, R.f_cs_h, (size_t) T * (size_t) sp->D * 4, cudaMemcpyHostToDevice, st));
    for (int v = 0; v < (int) visits.size(); ++v) {
        if (sat && on_sat(v) != at_sat) {
            // (a card's visits are through: its convolutions' states of a forward of several rows)
            if (at_sat && commit && !R.batch && T > 1) run("states kept", [&] { conv_commit(T); });
            cross(R, T, v);
        }
        visit(v, T, at_sat ? sat_rows(R) : R, p0);
    }
    if (sp != nullptr) head_all(R, T, n_head);
    else if (n_head > 0) head(R, T - n_head, n_head);
    if (commit && !R.batch && T > 1) run("states kept", [&] { conv_commit(T); });
}

void Engine::keep(int a) {
    if (win_p0 < 0) return;
    if (win_T > 1) {
        conv_commit(a);
        if (sat) {   // (the split's card: its visits' states)
            use_card(true);
            conv_commit(a);
            use_card(false);
        }
    }
    n_pos = win_p0 + a;
    win_p0 = -1;
    if (sp != nullptr) {   // (the rows after: their context cells are written over by the next forward's)
        sp_vhi = n_pos;
        frnn_n = std::min(frnn_n, a);
    }
}

bool Engine::forward(const int32_t* tok, int T, int n_head, bool window) {
    const int64_t p0 = pos();
    // (the cells grow, and move to the cards, where a forward of kMaxT rows would make them: at the same positions
    // whatever the forwards' rows)
    if (p0 + T > ctx || !ensure(std::min<int64_t>(p0 + kMaxT, ctx))) return false;
    const bool waits = window && T > 1;   // (a window of one row: its states as any forward's)
    const GraphKey key{T, n_head, waits, false, false, lot};
    CK(cudaStreamSynchronize(st));   // the last forward has read the pinned rows
    prof_start();
    embed(D, tok, T, p0);
    steps(D, p0, T);
    if (sp != nullptr) rope_rows(D.f_cs_h, p0, T);
    far_mode = lo > 0;
    moe_cuts = m->in_ram && n_held < (int64_t) m->ranked.size();
    if (moe_cuts) adapt();
    if (!use_graphs) {
        launches(D, T, n_head, p0, !waits);
        prof_collect();
    } else if (far_mode || moe_cuts || sat) {   // cells on cards, experts in RAM, a
                                                // layer split: the graph in segments
        std::vector<Seg>& segs = seg_graphs[{T, n_head, waits, far_mode, moe_cuts, lot}];
        if (segs.empty()) {
            cur_segs = &segs;
            capturing = true;
            try {
                capture_begin(st);
                launches(D, T, n_head, p0, !waits);
                seg_cut(Seg{});   // (the last)
            } catch (...) {       // a recording that throws: the segment it records ended, the ones made dropped
                capture_abandon(st);
                capturing = false;
                for (const Seg& sg : segs) graph_drop(sg.exec);
                segs.clear();
                throw;
            }
            capturing = false;
        } else {
            for (Seg& sg : segs) {
                if (sg.moe >= 0) *bell_h = -1;
                CK(cudaGraphLaunch(sg.exec, st));
                if (sg.moe >= 0) moe_host(sg.moe, T);
                if (sg.cross >= 0 && !chain_cross) carry(sg.cross == 1);
                if (sg.cross >= 0 && chain_cross) {
                    // (the other card's segment is queued behind this one's end: an event, no host between them)
                    const cudaEvent_t ev = sg.cross == 1 ? ev_out[0] : ev_back[0];
                    CK(cudaEventRecord(ev, st));
                    (void) cudaStreamQuery(st);
                    use_card(sg.cross == 1);
                    CK(cudaStreamWaitEvent(st, ev, 0));
                }
                if (sg.fi < 0) continue;
                cell_q = sg.q;   // (the rows the cell cards take, and where their sums go: cards_scan)
                cell_ns = sg.ns;
                cell_sums = sg.sums;
                cell_home = sg.home;
                if (chain_cross) {
                    // (the cards' scans behind this segment's end, this card's own beside them, the next segment
                    // behind the cards' sums: events, no host between)
                    const cudaEvent_t evq = ev_q[at_sat ? 1 : 0];
                    CK(cudaEventRecord(evq, st));
                    cards_scan(sg.fi, T, evq);
                    scan(sg.at, T, st);
                    (void) cudaStreamQuery(st);
                    for (Card& c : cards)   // (with cells_peer an empty card's push too)
                        if (c.cells > 0 || cell_peer_now()) CK(cudaStreamWaitEvent(st, c.ev, 0));
                    continue;
                }
                CK(cudaStreamSynchronize(st));
                cards_scan(sg.fi, T);
                scan(sg.at, T, st);
                (void) cudaStreamQuery(st);   // (this card's scan runs beside theirs)
                cards_wait();
            }
        }
        if (n_head > 0) lg_rows = &D;
    } else {
        cudaGraphExec_t& exec = graphs[key];
        if (exec == nullptr) exec = graph_capture(st, [&] { launches(D, T, n_head, p0, !waits); });
        CK(cudaGraphLaunch(exec, st));
        if (n_head > 0) lg_rows = &D;
    }
    n_pos += T;
    logits_held = false;
    win_p0 = window ? p0 : -1;
    win_T = T;
    spark_wrote(p0, T, false);
    return true;
}

bool Engine::chunk(const int32_t* tok, int T, bool logits) {
    const int64_t p0 = pos();
    if (p0 + T > ctx || !ensure(p0 + T)) return false;
    if (m->in_ram && !scratch_fit()) return false;
    CK(cudaStreamSynchronize(st));
    // (what went ahead for its first application stays: a scratch that moved dropped it, experts that gave way in
    // that layer make it another layer's set - experts_batch checks)
    if (m->in_ram && !(ahead_sent_next && ahead_v == 0)) ahead_drop();
    ahead_sent_next = false;
    prof_start();
    embed(P, tok, T, p0);
    steps(P, p0, T);
    if (sp != nullptr) rope_rows(P.f_cs_h, p0, T);
    far_mode = false;
    launches(P, T, logits ? 1 : 0, p0, true);
    prof_collect();
    n_pos += T;
    logits_held = false;
    spark_wrote(p0, T, true);
    return true;
}

int Engine::feed(const int32_t* tok, int64_t n, const std::function<bool(int64_t)>& progress,
                 const std::vector<int64_t>* marks, const MarkTake* take, const std::function<bool(int64_t)>* settles) {
    std::vector<int64_t> cuts;      // the marks a chunk (or a decode forward) ends at
    std::vector<PartMark> inside;   // the ones inside chunks
    size_t mi = 0;                  // the marks decided so far
    auto end = [&](int rc) {        // (read, stopped or without cells: with experts
                                    // in RAM a grown chunk's VRAM is theirs)
        chunk_back();
        for (Rows* R : {&P, &P2, sat ? &sat->P : nullptr})
            if (R != nullptr) R->marks.clear();
        return rc;
    };
    for (int64_t at = 0; at < n;) {
        // the marks before the next cut, in order: inside the chunks that read them where `take` gives a buffer
        int64_t left = 0;
        for (;;) {
            const auto c = std::upper_bound(cuts.begin(), cuts.end(), at);
            left = (c != cuts.end() ? *c : n) - at;
            if (marks == nullptr || mi >= marks->size() || (*marks)[mi] >= at + left) break;
            const int64_t d = (*marks)[mi++];
            if (d <= at) continue;
            uint8_t* host = nullptr;
            const bool chunks = prefill > 0 && left >= chunk_min && mk.ring != nullptr;
            const int how = chunks && take != nullptr && inside.size() < (size_t) kMaxMarks ? (*take)(d, host) : 0;
            if (how > 0) {
                std::memset(host + state_bytes() - 8, 0, 8);   // (no logits in it)
                inside.push_back({d, host});
            } else if (how == 0) {
                cuts.insert(std::upper_bound(cuts.begin(), cuts.end(), d), d);
            }
        }
        int T;
        bool ok;
        struct Hold {   // (the buffers stay as chunk_fit left them while the part's chunks run)
            bool& held;
            explicit Hold(bool& h) : held(h) { held = true; }
            ~Hold() { held = false; }
        };
        if (const int64_t staged = prefill > 0 && left >= chunk_min ? stage_span(left) : 0; staged > 0) {
            chunk_fit(staged, true);   // (the rows that fit beside the stretch's cells: those are mapped first)
            const Hold hold(chunk_held);
            // (whole chunks where the segment goes on past them, and as far as the cells are mapped ahead)
            int64_t run = staged < left ? staged / chunk_rows * chunk_rows : staged;
            if (P2.cap == chunk_cap && run > chunk_rows) {
                ensure_ahead(run);
                if (mapped - pos() < run) run = std::max<int64_t>(0, mapped - pos()) / chunk_rows * chunk_rows;
            }
            const bool go = P2.cap == chunk_cap && run > chunk_rows;
            if (stage_log && !go)
                std::fprintf(stderr,
                             "lamina: stages: none at %lld for %lld tokens (%lld of them within the layers' cards' "
                             "%lld cells, chunks of %d rows, %lld cells on cards)\n",
                             (long long) pos(), (long long) left, (long long) run, (long long) near_cap, chunk_rows,
                             (long long) lo);
            if (go) {   // two chunks or more: the cards at once
                int64_t read = 0;
                const int rc = stage_run(tok + at, run, at, n, progress, settles, inside, read);
                at += read;
                if (rc != 0) return end(rc);
                continue;
            }
        }
        if (prefill > 0 && left >= chunk_min) {
            chunk_fit(left);
            const Hold hold(chunk_held);
            T = (int) std::min<int64_t>(chunk_rows, left);
            P.marks = marks_in(inside, at, at + T);
            if (sat) sat->P.marks = P.marks;
            ahead_next = ahead_across && at + T < n;   // (more of the part follows: a chunk mostly)
            ok = chunk(tok + at, T, at + T == n);
            ahead_next = false;
            P.marks.clear();
            if (sat) sat->P.marks.clear();
        } else {
            // (the decode forwards of a short piece end at a checkpoint taken inside the chunks before, which
            // gets the state there as a chunk's end does)
            T = (int) std::min<int64_t>(feed_rows, left);
            for (const PartMark& k : inside)
                if (k.d > at && k.d < at + T) T = (int) std::min<int64_t>(T, k.d - at);
            ok = forward(tok + at, T, at + T == n ? 1 : 0);
            for (const PartMark& k : inside)
                if (ok && k.d == at + T && !snap_state(k.host, true, false, pos())) marks_lost.push_back(k.host);
        }
        if (!ok) return end(-2);
        at += T;
        if (progress) {
            CK(lamina::core::wait_stream(st));
            if (!progress(at)) return end(-1);
        }
    }
    end(0);
    if (stage_log && moved_n > 0) {
        std::fprintf(stderr, "lamina: stages: %d units of cells to the cards in %.0f ms\n", moved_n, moved_ms);
        moved_n = 0;
        moved_ms = 0;
    }
    return 0;
}

void Engine::host_logits(int row, std::vector<float>& lg) {
    const size_t V = (size_t) m->g.n_vocab;
    CK(cudaMemcpyAsync(logits_h, lg_rows->logits + (size_t) row * V, V * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    lg.assign(logits_h, logits_h + V);
}

void Engine::pick(int rows, int64_t at, const int32_t* tail, int64_t n_tail, const int32_t* win, int32_t* out) {
    Rows& R = *lg_rows;
    sampler.pick(smp, R.logits, rows, (int) m->g.n_vocab, at, tail, n_tail, win, st, out, R.bad);
}

}   // namespace lamina::inkling2
