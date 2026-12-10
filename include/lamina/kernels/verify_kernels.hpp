// include/lamina/kernels/verify_kernels.hpp - kernels for the speculative VERIFY window, where T
// tokens (the last accepted token and T-1 drafts) go through a layer at once.
//
// The GDN recurrence is the one piece of state that cannot simply be overwritten by the next window, so its
// kernels come in two halves:
//
//   * the verify half reads the conv history and the recurrent state, runs all T tokens in order (each token bitwise
//     a one-token window's) and writes ONLY the per-token outputs - the state is left untouched;
//   * the commit half, launched once acceptance is known, replays the first `n_keep` tokens from the inputs the
//     verify half stored and writes the state.  Rejected tokens therefore never touch the state and there is no
//     snapshot of the 113 MB recurrent state to keep.
//
// Everything that varies per window (token ids, `n_keep`) is read from DEVICE memory so the kernels can be captured.
#pragma once

#include "lamina/kernels/hd.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cstdint>

namespace lamina::kernels {

inline constexpr int kVerifyMaxT = kMmvqMaxCols;

/// A verify window's plan block (one a token group) for `cap` entries (the window's T x k), its fields' offsets in
/// int32 words: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1),
/// the u64 arrays 8-byte aligned.  The main GPU's hits (the router's plan, verify_hit_plan) fill counts [groups,
/// entries], start, dst, tok and ptr; the pool's PCIe share (core::GpuPlanSink) counts [-, entries, groups], dst, tok,
/// ptr2 and start2.
struct PlanLayout {
    int64_t cap;
    LAMINA_HD constexpr int64_t start() const { return 4; }
    LAMINA_HD constexpr int64_t dst() const { return start() + cap + 1; }
    LAMINA_HD constexpr int64_t tok() const { return dst() + cap; }
    LAMINA_HD constexpr int64_t ptr() const { return (tok() + cap + 1) & ~1ll; }
    LAMINA_HD constexpr int64_t ptr2() const { return ptr() + 2 * cap; }
    LAMINA_HD constexpr int64_t start2() const { return ptr() + 4 * cap; }
    /// The block's words (an even count)
    LAMINA_HD constexpr int64_t words() const { return (start2() + cap + 1 + 2) & ~1ll; }
};

/// For token t of T: the 4-tap conv over [history(3) | qkv_0 .. qkv_t] -> SiLU -> L2 norm of the q/k heads -> h[t].
/// The history [channel][3], oldest first; conv_w [channel][4] (ggml's ne = [4, channels]), tap 0 on the oldest entry;
/// the norm x / sqrt(sum(x^2) + eps) over each of the first qk_heads 128-channel heads (q then k).  `history` is NOT
/// written, but with `commit` (one token): it then keeps the token, as gdn_conv_commit.  Token t bitwise a one-token
/// window's after tokens < t were kept.  Up to 65535 tokens (the prompt path runs a whole chunk through it).
void gdn_conv_l2_multi(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, void* stream, int t_begin = 0, bool commit = false);
/// history <- the last 3 entries of [history | qkv_0 .. qkv_{n-1}], n = *n_keep (0 leaves it as it was).
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream);
/// alpha and beta for T columns of x (T, n_embd), w_alpha and w_beta (h_v, n_embd) BF16: gate (T, h_v) =
/// softplus(w_alpha x + dt) * ssm_a, beta (T, h_v) = sigmoid(w_beta x).  A warp a row; each column bitwise a one-column
/// launch's.
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
/// The recurrence + output norm for T tokens (h = (T, conv_channels) as q|k|v, gate/beta (T, h_v), z/y
/// (T, value_dim)).  With `n_keep == nullptr` the state is read and NOT written (verify); otherwise the first
/// *n_keep tokens are run and the state is written (commit; `y` may be scratch).  Each token's y and the state after it
/// bitwise a one-token commit's in turn, and fused_gdn_seq's with the sigmoid gate (Flash-Next's).
/// With `y_q8_1` the output tokens' y rows also as native_quantize_q8_1 writes them (token t_out_begin + c in column
/// c), with 2+ of them and `y_il` their interleaved copy (native_quantize_q8_1_il's).
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin = 0, void* y_q8_1 = nullptr,
                         void* y_il = nullptr);
/// The commit's replay: the state after the first *n_keep of n_tok tokens, no outputs.  Bitwise gdn_step_norm_multi's
/// state.
void gdn_step_commit(float* state, const float* h, int conv_channels, const float* gate, const float* beta, int h_k,
                     int h_v, int n_tok, const int32_t* n_keep, void* stream);
/// Spin until *flag >= value (a mapped host flag).  The value is fixed at capture, so several rings can be
/// outstanding at once (the split verify window keeps two).
void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream);
/// A failed window's release: the `n` mapped host flags its graph on `stream` waits on (wait_flag_ge) set to their top
/// until that stream's work has ended, so every wait passes and the graph runs to its end.  Set again and again
/// meanwhile: a writer still under way (a GPU tier's late share stores its ring there) cannot lower one for good.
void release_flags(uint32_t* const* flags, int n, void* stream);
/// *dst = the GPU's global nanosecond timer when the stream reaches this point (`--window-profile`).
void gpu_stamp(unsigned long long* dst, void* stream);

/// R[t][c][:] = x[t][:] for the hc streams.
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// dst[:n] = src[(*index) * stride + :n]  (index read from device memory; a negative index copies nothing).
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream);

/// Copy *n (device memory) blobs of `blob_bytes` from mapped host memory (src[k], device aliases)
/// into dst + k * blob_bytes with coalesced 16-byte loads - the PCIe share of a layer's missed experts, staged
/// into VRAM before the grouped expert kernel reads them.  At most `cap` blobs (the staging's capacity).
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream);
/// fetch_listed_rows' list: the count, then the end of each part
constexpr int kListedParts = 3;
constexpr int kListedHeader = 1 + kListedParts;
/// A list in mapped host memory, [n, end of part 0, of part 1, of part 2, rows...]: each listed row of `src` (mapped,
/// n_embd floats, a multiple of 4) to the same row of `dst`, and the list to `list_dev` (device, the same layout; its
/// words 1-3 unwritten).  At most `cap` rows; rows outside [0, cap) are not copied.  `part` >= 0 takes only that
/// part's entries, [end of the part before (0 for part 0), its end), and their list words: the GPU tiers' rows of a
/// verify window's layer, each tier's taken on a branch of its own once its flag rises, while the CPU works.  -1: the
/// whole list.  `src` null: the list words alone (a tier that stored its rows into `dst` itself, over peer access).
void fetch_listed_rows(const int32_t* list, const float* src, float* dst, int32_t* list_dev, int cap, int64_t n_embd,
                       void* stream, int part = -1);
/// ptr[k] = base + k * blob_bytes for k < min(*n, cap) (the staged copies `fetch_blobs` made).
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, int cap, uint8_t* base, int64_t blob_bytes, void* stream);
/// The main GPU's share of a verify window's layer, decided on the device: the entries of `ids` (n = tokens * k,
/// n <= 128) whose expert its VRAM tier holds (`res[e]` = slot, else < 0; `slot_ptr[slot]` = the slot's address).  One
/// group per distinct resident expert, in the order of their first entries, its entries in routing order; written in
/// PlanLayout{cap}'s fields: counts [groups, entries, 0, 0], start, dst, tok and ptr.
void verify_hit_plan(const int32_t* ids, int n, int k, const int32_t* res, int n_expert,
                     const unsigned long long* slot_ptr, int32_t* plan, int64_t cap, void* stream);

// ---- the MTP draft layer (src/core/mtp.cpp)
/// R[t][c][:] = h[t][c][:] + e[t][:]  (the embedding branch added to every stream).
void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// The draft chain's next input: R_dst[:] = R_src[row], tok_dst[0] = ids[row], out[j] = ids[row], with
/// row = *row_dev (device memory).  `out` may be mapped host memory.
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs = nullptr,
                float* out_p = nullptr);
/// Row *row_dev of a, b and c (a_n, b_n, c_n floats a row) copied to their row 0 (the draft layer's rest runs on
/// row 0).  Graph-capturable: the row is read on the device.
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream);
/// dst row i = src row ids[i] (row_bytes each, a multiple of 4), for n rows.
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream);
/// ids[t] = table[ids[t]] for n entries (a subset index back to a token id).
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream);
/// probs[t] = softmax(logits[t])[ids[t]] for n_rows rows of n_vocab (the probability of each row's argmax).
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);
/// out[t] = the argmax of row t (n floats a row; ties to the lowest index, NaN never picked, 0 when no value is above
/// -inf): bitwise sample_tokens' greedy pick.  Up to 128 blocks a row scan slices of it, the row's last block merges
/// their picks.  `scratch`: argmax_rows_scratch_bytes(n_rows), zero before the first launch (each launch leaves it
/// so).  Graph-capturable.
/// With `out_val` each pick's logit too (-inf when no value is above it).  With `nonfinite`, nonfinite[t] = 1 when
/// row t holds a NaN or an infinity, else 0 (written on every launch: it can be mapped memory read after the sync).
uint64_t argmax_rows_scratch_bytes(int n_rows);
void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream,
                 float* out_val = nullptr, uint32_t* nonfinite = nullptr);
/// *flag += 1 once the stream's earlier work is visible to the host (mapped memory).  Graph-capturable.
void mapped_bump(uint32_t* flag, void* stream);
/// dst row t (n floats) = a row t (na floats) then b row t (n - na floats), for `rows` rows.
void join_rows(float* dst, int64_t n, const float* a, int64_t na, const float* b, int rows, void* stream);
/// row_top_prob over 8 blocks a row, each computing 4 of its 32 warps' sums, the row's last block adding the 32 in
/// order: bitwise row_top_prob.  `scratch`: row_top_prob_scratch_bytes(n_rows), zero before the first launch.
uint64_t row_top_prob_scratch_bytes(int n_rows);
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream);
/// A sliding attention window: for `n` step records (kStepCount ints each, n_kv at [1]) the selection becomes the
/// last `window` cells: ids[q * ids_stride + j] = max(0, n_kv - window) + j and the record's width = the count.
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream);

}   // namespace lamina::kernels
