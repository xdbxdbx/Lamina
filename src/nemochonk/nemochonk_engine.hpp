// src/nemochonk/nemochonk_engine.hpp - the engine path of NemoChonk (GGUF architecture nemochonk: Mistral 5 Nano
// Preview), a driver of its own built from the engine's kernels and src/nemochonk/nemochonk_kernels.cuh:
//
//   * the model as lamina/nemochonk/geometry.hpp reads it (llama.cpp's src/models/nemochonk.cpp is the reference);
//     every weight but the embedding in VRAM in its GGUF blocks: the products on the native MMVQ (a decode or verify
//     window: q8_1 activations) and on llama.cpp's MMQ (a prompt chunk), F16 and BF16 matrices on float activations
//     (prefill/products.hpp); the routed experts as native blobs [up | down], grouped per expert in a window, sorted by
//     expert for MMQ in a prompt chunk;
//   * a layer split: each GPU its stage's layers, their cells, states and buffers of its own (a Card), the residual
//     streams handed from one to the next by a peer copy; the last holds the head;
//   * T rows at consecutive positions through every layer: the streams read and written by each layer's parts (a
//     pending write applied with the next part's read); the attention layers' K, V and indexer keys in cells by
//     position, a row's queries over its cells, or over the indexer's top-k of them once it sees more; the gated
//     DeltaProduct's conv and recurrent state carried from one forward to the next; the latent experts beside the
//     shared one;
//   * drafts (llama.cpp's MTP speculation): the MTP block reads every row the trunk keeps, token p beside the trunk's
//     normed output of row p - 1, into cells of its own; a step drafts by chaining it from the token after the last
//     kept row, then verifies [token, drafts] in one window, whose DeltaProduct layers leave their state and replay the
//     kept rows into it after;
//   * generate mode: --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (parity runs against llama.cpp);
//     --serve: lamina's engine protocol with its conversation cache (lamina/program/split_serve.hpp).
// The engine's methods: nemochonk_engine.cu holds those that launch kernels (it alone includes the kernel header),
// nemochonk_engine.cpp the host's; the model and its loading: nemochonk_model.hpp, nemochonk_load.cpp; the command
// line: nemochonk_serve.cpp.
#pragma once

#include "nemochonk_model.hpp"

#include "lamina/artifact/model_family.hpp"
#include "lamina/core/draft_tail.hpp"
#include "lamina/core/expert_exchange.hpp"
#include "lamina/core/ram_experts.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/split_cards.hpp"
#include "lamina/core/token_stage.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/nemochonk/chat_tags.hpp"
#include "lamina/nemochonk/engine.hpp"
#include "lamina/nemochonk/split.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/prefill/products.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/accept_drafts.hpp"
#include "lamina/spec/draft_vocab.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace MMQ = lamina::prefill::mmq;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

/// An attention block's cells on its card: K and V [cap][head_dim] (F16, or q8_0 rows with --kv q8_0), the indexer's
/// keys [cap][idx_dim] in F16
struct AttnCells {
    __half *k = nullptr, *v = nullptr, *ik = nullptr;
};
/// A DeltaProduct layer's state on its card: the recurrence [heads][state][values] and the conv's last rows
/// [ssm_conv - 1][channels]
struct GdpState {
    float *s = nullptr, *conv = nullptr;
};

constexpr int kAttnPer = 256;   // a decode block's cells of a row's (k_attn's split)

/// What a forward works with on one GPU: its stream, its rows' buffers ([tmax] rows), its products' and attention's
/// scratch.  One GPU: the engine's own; a layer split: a card a stage (Engine::cards), the one the engine works on
/// swapped into it (use_card).  The last card's alone: the logits and the picks.
struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;   // a layer split: the point a hand-off waits for
    lamina::prefill::Products pr;

    // ---- the rows: the streams [T][hc][n_embd], a part's input and output, the routed input
    float *hs = nullptr, *x = nullptr, *xr = nullptr, *o = nullptr, *o2 = nullptr, *hfin = nullptr;
    // attention: q, k, v, the heads' output; the indexer's query input (layer-normed), query, key and heads' weights
    float *aq = nullptr, *ak = nullptr, *av = nullptr, *att = nullptr, *xln = nullptr, *iq = nullptr, *ikr = nullptr,
          *iw = nullptr;
    // the DeltaProduct: q, the steps' k and v, the output gate, the decay's and betas' inputs, the conv's output, y
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *gz = nullptr, *ga = nullptr, *gb = nullptr, *gmix = nullptr,
          *gy = nullptr;
    // FFN: the MLP's hidden rows; MoE: the latent, its experts' sum, the router's logits, the entries' rows and weights
    float *fu = nullptr, *lat = nullptr, *lsum = nullptr, *lg_r = nullptr, *erows = nullptr, *ewts = nullptr;
    int32_t* ids = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    void* escr = nullptr;   // the grouped experts' scratch
    // the indexer's scores [Engine::score_rows][ctx] and picks [tmax][top_k]; the decode attention's partials
    float* scores = nullptr;
    int32_t* sel = nullptr;
    float *pm = nullptr, *pl = nullptr, *pacc = nullptr;
    int score_blocks = 1;      // k_scores' blocks a row: the context's tiles, a full wave of the card at most
    int32_t* pos0 = nullptr;   // [0] the position, [1..] the tokens
    lamina::core::TokenStage tok_stage;   // their pinned staging
    // the head (the last card's)
    float* logits = nullptr;
    int32_t* pick = nullptr;
    void* argmax_scratch = nullptr;
    float* pick_prob = nullptr;     // the draft head's pick's probability under it (--spec-min-p) ...
    void* prob_scratch = nullptr;   // ... and its sums' scratch
    // the MTP block (the last card's): its rows' input [embedding | h] and x, the trunk's normed output of the rows it
    // has yet to read and of the last kept row (hpend), the draft chain's seed (its last row's normed output); its
    // rows' position and tokens
    float *mcat = nullptr, *mx = nullptr, *hpend = nullptr, *hseed = nullptr;
    int32_t* mpos0 = nullptr;
    lamina::core::TokenStage mtok_stage;
    // pictures (the first card's, and the last's for the MTP block): the request's rows [n][n_embd], a chunk's rows'
    // picture row (-1: text) on the device and in pinned memory, whether the chunk has any
    float* d_img = nullptr;
    size_t img_cap = 0;
    bool img_held = false;   // d_img holds the request's rows
    int32_t *d_map = nullptr, *h_map = nullptr;
    bool map_on = false;
    // a prompt chunk's experts on MMQ: the entries sorted by expert (expert_groups.cuh's sort_entries), MMQ's row
    // map, their up and hidden rows
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int32_t* rrel = nullptr;   // the bounds of a part of the experts (MMQ::Context::run_part's)
    // an expert split: each expert's place among the card's (-1: another card's), with those last in one place past
    // them, the entries' places; the experts it holds
    int32_t *slot = nullptr, *place = nullptr, *ent_place = nullptr;
    int n_held = 0;
    float* lat_rows = nullptr;   // the first card's: every row's latent, which the experts' cards read
    int64_t ident_rows = 0;
    float *mq_u = nullptr, *mq_h = nullptr;
    void* mq_hq = nullptr;
    cudaGraphExec_t gx[2][2][kMaxT + 1] = {};   // a window's part: [verify][the indexer picks][rows]
    cudaGraphExec_t gc[kMaxT + 1] = {};         // a verify window's kept rows into its DeltaProduct states: [rows]
    // the MTP block's rows: [chained][the indexer picks][the draft head over the whole vocabulary][the floor's
    // probability][rows]
    cudaGraphExec_t gm[2][2][2][2][kMaxT + 1] = {};
};

/// Another card of an expert split: what it computes its share of the experts with, each half of a prompt chunk's rows
/// in, and its sums (a window's in the first half's)
struct ExpertCard : Card {
    lamina::core::ExpertRows in[lamina::core::ExpertExchange::kHalves];
    float* sum[lamina::core::ExpertExchange::kHalves] = {};
};

/// A forward's rows on their way through the current card's layers (Engine::advance)
struct Pass;

struct Engine : Card, lamina::core::SplitCards<Engine, Card> {
    // what lamina/program/split_serve.hpp's templates read: the family, a window's rows, the cells the state goes back
    // without a checkpoint (none: the DeltaProduct layers' state goes back by checkpoints alone), drafts, pictures
    static constexpr ModelFamily kFamily = ModelFamily::NemoChonk;
    static constexpr int kWindow = kMaxT;
    static constexpr int64_t kRewind = 0;
    // (pictures: a picture's rows read in as many chunks as the text's, the attention causal over them, as mtmd
    // decodes Pixtral's)
    static constexpr bool kDrafts = true, kPictures = true, kWholePictures = false;
    bool vision = false;                                // --vision: GENI requests' pictures
    const lamina::program::ImageCells* img = nullptr;   // the request's pictures (null: none)
    int drafts = 0;                                     // drafts a step (the MTP block's: 0 without it)
    float spec_min_p = 0.f;                             // --spec-min-p: a sampled request's draft_min_p
    float draft_min_p = 0.f;   // the request's: the chain ends where the drafts' joint probability falls below it
    const Model* m = nullptr;
    int64_t ctx = 0;            // the attention layers' cells
    int tmax = kMaxT;           // rows a forward takes: a prompt chunk's, at least a window's
    int score_rows = 0;         // the rows of the indexer's scores a card holds at once
    int attn_parts = 1;         // a window's attention blocks a row: the most cells a row attends, kAttnPer a block
    bool use_graphs = true;     // windows through CUDA graphs
    int64_t pos = 0;            // cells holding a processed token
    std::vector<int32_t> seq;   // the tokens in the state, in order
    bool use_mmq = false;       // a prompt chunk's products and experts on MMQ
    lamina::core::RamOptions ram_opt;        // (set before init)
    lamina::core::RamExperts ram;            // the layers' experts in RAM (Layer::ex)
    std::vector<ExpertCard> peers;           // an expert split's cards after the first (Model::expert_devs)
    lamina::core::ExpertExchange exchange;   // ... and what they pass each other
    int half = 0;                            // the half of a prompt chunk the pass at work has
    // this forward's cards wait for each other inside their graphs, which hold no kernel left to load (a load waits
    // for the card's running kernels: one that waits itself would never end); else behind events
    bool by_flags = false;
    int32_t* half_pos0 = nullptr;   // the second half's pos0
    lamina::core::TokenStage half_stage;
    std::vector<AttnCells> cells;     // an attention block's (else empty), the MTP block's last
    std::vector<GdpState> states;     // a DeltaProduct layer's (else empty)
    std::vector<GdpWindow> wins;      // ... its verify-window inputs (where the MTP block drafts)
    bool verifying = false;           // the forward is a verify window's: the DeltaProduct states stay
    std::vector<int32_t> unread;      // the rows the MTP block has yet to read: positions pos - size .. pos - 1
    lamina::spec::DraftVocab vocab;   // the draft head's tokens (--draft-vocab) ...
    lamina::core::DraftTail dtail;    // ... and the special tokens' rows past them (the last card's)

    // ---- a layer split (SplitCards): the current card's streams' T rows to card `to`'s
    void hand(int to, int T) {
        hand_off(to, cards[(size_t) to].hs, hs, (size_t) T * m->g.hc * m->g.n_embd * sizeof(float));
    }

    /// The buffers, cells and states on each card for `max_ctx` cells (0: what every card's free VRAM above its
    /// `reserve` holds, up to the trained context) and prompt chunks of `prefill` rows (kMaxT or fewer: the decode's
    /// forwards)
    void init(Model& model, int64_t max_ctx, int prefill, const std::vector<uint64_t>& reserve);
    /// The VRAM a card's part of the engine takes beside its weights, cells and states at a prompt chunk of `rows`
    /// and `ctx` cells (nemochonk_load.cpp's plan; the MTP block's: split.hpp's)
    static uint64_t card_bytes(const Model& m, int rows, int64_t ctx, bool expert_split = false);
    /// ... an expert split's cards after the first
    static uint64_t peer_bytes(const Model& m, int rows);
    /// Layer indices below this limit can keep their verification inputs in the prompt's MMQ buffer.
    static size_t window_slots(const Geometry& g, int rows);
    bool mtp() const { return m->mtp.on(); }
    /// The card of cells[li] (the MTP block's: the last)
    int cells_card(size_t li) const { return li < m->layers.size() ? m->stages.of((int64_t) li) : n_cards() - 1; }
    /// The kernels' launch settings on the current device (k_attn's shared memory for `heads`, k_hc's for `n_embd`)
    static void kernels_setup(int heads, int n_embd);
    /// k_scores' blocks a row on the current device over `cells`
    static int score_grid(int64_t cells);
    /// The buffers a forward of T rows takes, each through take(buffer, count) (core/row_buffers.hpp's passes)
    template <class Take> void row_buffers(int T, int64_t cells, Take& take, bool expert_split);
    void reset();   // a fresh sequence: the states zeroed

    /// The rows' tokens and position on the device (pinned staging)
    void put_tokens(const int32_t* toks, int T);
    /// T <= tmax rows (put_tokens' tokens) at the position `pos` through every layer; the last `heads` rows' logits
    /// in `logits` and their greedy picks in `pick` (the last card's, current after).  The position does not move;
    /// with `verify` (a window) neither do the DeltaProduct states (commit).
    void forward(int T, int heads, bool verify = false);
    /// The current card's part of it: its layers (forward_part: through a graph where it takes one)
    void forward_part(int T, int heads);
    /// The forward runs as a graph: a window's, every row's logits read (a picture's rows run eagerly)
    bool graphed(int T, int heads) const;
    void part_body(int T, int heads);
    /// `p`'s T rows through the current card's layers, to the end (true), or with `pause` to the next layer whose
    /// experts other cards compute (false: under way there, the next call takes their sums)
    bool advance(Pass& p, int T, int heads, bool pause);
    /// A forward of T rows at the position (at `at`) picks cells by the indexer: a row sees more than its top-k
    bool picks(int T) const { return picks_at(pos, T); }
    bool picks_at(int64_t at, int T) const { return at + T > m->g.idx_top_k; }
    void advance(int T) { pos += T; }
    /// The tokens at the position, in forwards of up to tmax rows; the last row's logits stay.  on_chunk(done) after
    /// each forward is queued, false: the read ends there (the tokens read are returned).  The forwards are not
    /// waited for in between: a layer split's cards run consecutive ones at once.
    int64_t feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk = nullptr);
    /// Logits row r (host)
    void host_logits(int r, std::vector<float>& out);
    /// The greedy picks of the last forward's head rows (host)
    void host_picks(int n, int32_t* out);
    /// One token at the position through the model: its logits in row 0
    void step(int32_t t);

    // ---- drafts (the last card's MTP block)
    /// The MTP block's rows after the trunk's forward of T rows at the position (the last card's tokens): row t reads
    /// the trunk's output of the row before (hpend's last kept row for the first), and hpend takes the last row's
    void mtp_after(int T);
    /// The MTP block over R rows at the position `at` (from p0: [0] the position, [1..] the tokens), row t reading
    /// h0's row t for t < nh, else h1's row t - nh; with `head` the last row's normed output in hseed, its logits and
    /// greedy pick in `logits` and `pick`
    void mtp_body(const int32_t* p0, int64_t at, int R, const float* h0, int nh, const float* h1, bool head);
    /// mtp_body on mpos0's rows: hpend's (`chained` false: the rows it has yet to read, then the next) or the chain's
    /// seed, through a graph where it takes one
    void mtp_rows(int64_t at, int R, bool chained);
    /// The rows the MTP block has yet to read, read (before a forward of the trunk, or a copy of the state)
    void mtp_settle();
    /// Up to n drafts after token `tok` (decided, not processed: its position is pos), the MTP block's greedy chain
    /// while their joint probability stays at draft_min_p or above; the block reads the rows it has yet to read and
    /// tok's whatever n (0: none drafted)
    std::vector<int32_t> draft(int32_t tok, int n);
    /// The chain's next draft (host): its pick, -1 where the floor ends the chain (`joint`: the drafts' so far)
    int32_t next_draft(double& joint);
    /// The draft head over the first `first` token ids and the special tokens (0: the whole vocabulary)
    void draft_vocab(int64_t first);
    /// The draft head on the chain's seed: its pick among `vocab`'s tokens
    void draft_head();
    /// img's rows for the T rows from position pos on the cards that embed tokens (the first; the last's MTP block):
    /// d_img (the request's, once), d_map, map_on
    void stage_pictures(int T);
    /// T rows of embeddings that take a picture's row instead where the chunk's map says (map_on: it has one)
    void picture_rows(float* rows, int T);
    /// A verify window's first n rows into the DeltaProduct states (each card's layers: commit_part)
    void commit(int n);
    void commit_part(int n);
    /// A window after `tok`, the token at `pos` (decided, not processed; draft(tok, n) called for it): [tok, drafts]
    /// through the model, row k's token by the request's chain `sp` at position pos + 1 + k (after tail[0..n_tail),
    /// the text before tok, and the window's tokens before it) while it matches draft k, each kept one passed to
    /// `keep` (false: stop there).  The state then ends after tok and the kept drafts; `next` is the token after them
    /// (the first pick that is no draft, -1 for a non-finite row, -2 where `keep` stopped).
    struct Window {
        int kept = 0;
        int32_t next = -1;
    };
    template <class Keep>
    Window verify(int32_t tok, const std::vector<int32_t>& drafts, const lamina::kernels::SamplerParams& sp,
                  const int32_t* tail, int64_t n_tail, Keep keep) {
        Window w;
        const int64_t P = pos;
        std::vector<int32_t> win{tok};
        win.insert(win.end(), drafts.begin(), drafts.end());
        const int T = (int) win.size();
        put_tokens(win.data(), T);
        forward(T, T, true);
        int32_t picks[kMaxT];
        sampler.pick(sp, logits, T, (int) m->g.n_vocab, P + 1, tail, n_tail, win.data(), st, picks);
        const lamina::spec::Accepted a = lamina::spec::accept_drafts(picks, drafts, keep);
        w.kept = a.kept;
        w.next = a.stopped ? -2 : a.next;
        keep_rows(win, w.kept + 1);
        return w;
    }
    /// After a window: its first n rows kept (the DeltaProduct states take them, the position moves past them), the
    /// MTP block's rows of them pending where it drafts (mtp_settle, or the next draft's first forward)
    void keep_rows(const std::vector<int32_t>& win, int n);

    // ---- sampling (the last card's)
    lamina::program::HeadSampler sampler{kMaxT};
    lamina::program::BiasRow logit_bias;
    /// The next token by a request's chain from logits row r
    int32_t pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist);

    // ---- the state the conversation cache keeps beside the cells: each DeltaProduct layer's recurrence and conv
    // rows, the trunk's normed output of the last row (the MTP block's next input), then a prompt end's logits
    uint64_t state_bytes() const;
    bool state_out(uint8_t* host);
    bool state_in(int64_t p, const uint8_t* host);
    /// The states to or from `host` in state_bytes' layout, queued on each card's stream: the end of them in `host`
    uint8_t* states_copy(uint8_t* host, bool to_host);
    /// The attention blocks' cells: a copy of cells [lo, held) holds each block's K, V and indexer keys in turn
    /// A parked copy's bytes for `cells` cells, card `card`'s share alone where given
    uint64_t kv_bytes(int64_t cells, int card = -1) const;
    /// Cells [lo, hi) between the cards and `host` (or another card's memory) in a parked copy's layout of `held`
    /// cells, card `card`'s layers alone where given (the cards' shares one after another: the whole copy's layout)
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host, int card = -1);
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;
    const std::vector<float>* end_logits = nullptr;   // a prompt's end's logits, which its checkpoint keeps
    bool logits_held = false;                         // the state brought back held them ...
    std::vector<float> held_logits;                   // ... these

    // ---- the forward's parts (the current card's rows)
    /// Attention layer L over cells c: T rows at the position `at` (p0: [0] the position, [1..] the tokens)
    void attention(const Layer& L, const AttnCells& c, const int32_t* p0, int64_t at, int T);
    void deltaproduct(size_t li, int T);
    /// The dense FFN of x's rows into o
    void mlp(const Layer& L, int T);
    /// Its second half, a shared expert's too: o = down . relu^2(fu)
    void mlp_down(const Mat& down, int T);
    /// The shared expert of x's rows into o, the routed experts of xr's into o2: their sum is the part's output
    /// (li: the trunk's layer, -1 the MTP block's)
    void moe(const Layer& L, int li, int T) {
        moe_start(L, li, T);
        moe_end(L, li, T);
    }
    /// Its products up to the routed experts' sum in lsum (or, in an expert split, the first card's share of it, the
    /// others' under way), and those after it
    void moe_start(const Layer& L, int li, int T);
    void moe_end(const Layer& L, int li, int T);

    // ---- an expert split: this card runs the layers, each of m->expert_devs its share of a trunk layer's experts
    bool expert_split() const { return !peers.empty(); }
    bool shared(int li) const { return expert_split() && li >= 0; }
    /// A prompt chunk of T rows goes through the layers as two halves, one at the first card's products while the other
    /// cards have the other's experts: the first half's rows (T: a single pass)
    int first_half(int T) const;
    void forward_halves(int T, int heads);
    /// The card after the first, `s` = 1..: its part of a window (a graph), a layer of its half h of a chunk
    void peer_window(int s, int T);
    void peer_half(int s, int h, const Layer& L, int T);
    /// Card s's share of the experts `r` picks, on its `c`: their weighted sum in `sum`
    void share(Card& c, int s, const Layer& L, const lamina::core::ExpertRows& r, float* sum, int T);
    void share_rows(Card& c, int s, const Layer& L, const lamina::core::ExpertRows& r, float* sum, int T);
    void share_chunk(Card& c, int s, const Layer& L, const lamina::core::ExpertRows& r, float* sum, int T);
    /// The buffers another card takes for halves of up to T rows
    template <class Take> void peer_buffers(ExpertCard& c, int T, Take& take);
    void start_peers(int rows);
    /// The experts of rows r0 .. r0 + T - 1 (T <= kMaxT): grouped by expert on the native kernels, into erows
    void experts_rows(const Layer& L, int li, int r0, int T);
    /// Card c's `n_ent` picks grouped by expert, their blobs among `blobs` at their `cell` (those without one left
    /// out; null: every expert at its own), and the groups' products of quant()'s input into `rows`
    void group(Card& c, const Layer& L, const int32_t* picks, int n_ent, const int32_t* cell, const uint8_t* blobs);
    void grouped(Card& c, const Layer& L, const unsigned long long* blobs, int n_ent, float* rows);
    /// A prompt chunk's entries as sorted on card c, their rows of `in` quantized: the up product of its `n` experts
    lamina::prefill::mmq::Product up_product(Card& c, const Layer& L, const uint8_t* blobs, int n, const float* in,
                                             int T);
    /// ... the activation after it (`used` on the card: of the rows before *used) and the down product
    lamina::prefill::mmq::Context::Act activation(Card& c, const Layer& L, const int32_t* used);
    lamina::prefill::mmq::Context::Down down_product(Card& c, const Layer& L);
    /// A prompt chunk's experts on MMQ: the entries sorted by expert (by its place where some are in RAM:
    /// RamExperts::plan_chunk), up and down a launch each, into erows
    void experts_mmq(const Layer& L, int li, int T);
    /// The head over n normed rows: their logits in `logits`, their greedy picks in `pick`
    void head(const float* rows, int n);
    /// The current card's products: their input, then out [T][w.n_out] = w . it
    void quant(const float* in, int n, int T) { pr.quant(in, n, T, st); }
    void mm(const Mat& w, float* out, int T) { pr.mm(w, out, T, st); }
    void mm_group(std::initializer_list<lamina::prefill::Products::Out> outs, int T) { pr.mm_group(outs, T, st); }
};

}   // namespace lamina::nemochonk
