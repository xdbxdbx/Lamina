// src/program/prompt_path.cpp - the batched prompt path on the start's GPUs, a part's chunk and buffers, and its lent
// slots given back (prompt_path.hpp).
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/platform/units.hpp"

#include "prompt_path.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <new>

namespace lamina::program {
namespace {

using Clock = std::chrono::steady_clock;

/// The chunk size a batched prompt of `len` tokens reads in: as few chunks of at most `cap` tokens as it takes, of one
/// size (a multiple of 256, the last one shorter), not whole `cap` chunks and the rest.  Every chunk streams each
/// expert its tokens use, so a short last one costs nearly a whole one's copies, and under --prompt-split it leaves the
/// pipeline's last stage alone (UD-Q4_K_XL at 20K tokens: 4.33 -> 4.01 s).
int64_t even_chunk(int64_t len, int64_t cap) {
    if (len <= cap) return len;
    const int64_t k = (len + cap - 1) / cap;
    return std::min(cap, ((len + k - 1) / k + 255) / 256 * 256);
}
/// --prompt-split-from: the chunk that reads a part of `len` tokens in two of one size (a multiple of 256).
int64_t half_chunk(int64_t len) { return even_chunk(len, ((len + 1) / 2 + 255) / 256 * 256); }
// A prompt's chunk: of one size where a second GPU takes the experts the first lacks (a short last chunk streams
// nearly every expert of every layer, and under --prompt-split runs its second stage alone after the first's); whole
// chunks on one GPU, whose copy-ahead area grows with a chunk's tokens (UD-Q4_K_XL's 64K prompt on the 3090 alone
// 45.6 s in whole chunks, 52.4 in chunks of one size)
int64_t prompt_chunk(int64_t len, int64_t cap, bool second_gpu) {
    return second_gpu ? even_chunk(len, cap) : std::min(len, cap);
}

}   // namespace

bool PromptPath::setup(const Options& o, const Resolved& rv, const Inputs& in, std::string& e) {
    o_ = &o;
    rv_ = &rv;
    src_ = in.src;
    adapt_[0] = in.main.adapt;
    adapt_[1] = in.tiers[0].adapt;
    adapt_[2] = in.tiers[1].adapt;
    // the start's parts, as its code names them
    const lamina::core::WeightTable& wt = *in.wt;
    const lamina::core::ModelGeometry& g = *in.g;
    lamina::core::SessionState& ss = *in.ss;
    lamina::core::ExpertSource* const srcp = in.src;
    const lamina::kernels::cpu::ExpertLayout& xlay = *in.lay;
    const std::vector<std::pair<int32_t, int32_t>>& profile = *in.profile;
    void* const main_cs = in.stream;
    lamina::core::ExpertCache& xcache = *in.main.cache;
    std::vector<int32_t>& host_res = *in.main.res;
    const std::vector<std::pair<int32_t, int32_t>>& pin1 = *in.main.pins;
    int32_t* const d_res = in.d_res;
    lamina::core::ExpertCache& cache2 = *in.tiers[0].cache;   // the second GPU's
    std::vector<int32_t>& host_res2 = *in.tiers[0].res;
    const std::vector<std::pair<int32_t, int32_t>>& pins2 = *in.tiers[0].pins;
    lamina::core::ExpertCache& cache3 = *in.tiers[1].cache;   // the tier after it
    std::vector<int32_t>& res3 = *in.tiers[1].res;
    const std::vector<std::pair<int32_t, int32_t>>& pins3 = *in.tiers[1].pins;
    const int n_tiers = in.n_tiers;
    MropeTables& mrope = *in.mrope;
    const std::vector<int32_t>& mrope_host = *in.mrope_host;
    PromptBuffers& pbuf = buf;

    const bool off = rv.second_gpu >= 0 && !rv.no_prompt_offload;
    prefill.set_transfer(rv.transfer_for(rv.main_gpu));
    offload.set_transfer(rv.transfer_for(rv.second_gpu));
    pbuf.offload_mid.set_transfer(rv.transfer_for(rv.second_gpu));
    if (off && !offload.init(rv.second_gpu, rv.main_gpu, nullptr, srcp, &cache2,
                             host_res2.empty() ? nullptr : host_res2.data(), g.n_expert, rv.prefill_chunk, true, e))
        return false;
    if (!prefill.init(wt, *in.embed, g, ss, srcp, rv.expert_cache > 0 ? &xcache : nullptr,
                      host_res.empty() ? nullptr : host_res.data(), rv.prefill_chunk, main_cs, off ? &offload : nullptr,
                      e))
        return false;
    if (!profile.empty()) {   // the experts a layer streams are copied ahead in the profile's order
        const size_t ne = (size_t) g.n_expert;
        std::vector<int32_t> order((size_t) g.n_layers * ne);
        std::vector<size_t> at((size_t) g.n_layers, 0);
        std::vector<uint8_t> seen(order.size(), 0);
        for (const auto& [l, x] : profile)
            if (!seen[(size_t) l * ne + (size_t) x]) {
                seen[(size_t) l * ne + (size_t) x] = 1;
                order[(size_t) l * ne + at[(size_t) l]++] = x;
            }
        for (size_t l = 0; l < (size_t) g.n_layers; ++l)
            for (size_t x = 0; x < ne; ++x)
                if (!seen[l * ne + x]) order[l * ne + at[l]++] = (int32_t) x;
        split.set_order(order);   // (kept for its stages, which init makes)
        prefill.set_order(std::move(order));
    }
    if (off) {   // --prompt-shift (without a profile the order is by id)
        prefill.set_shift(o.prompt_shift);
        offload.set_shift(o.prompt_shift);
    }
    pbuf.prefill = &prefill;
    pbuf.offload = off ? &offload : nullptr;
    // --prompt-tiers 2: the tier after the first computes the experts its cache holds, for the main GPU's stage
    if (off && rv.prompt_tiers >= 2 && n_tiers >= 2) {
        std::string he;
        if (pbuf.helper.init(rv.tier_gpus[1], rv.main_gpu, nullptr, srcp, &cache3, res3.data(), g.n_expert,
                             rv.prefill_chunk, false, he)) {
            pbuf.help = true;
            prefill.set_helpers({&pbuf.helper});
        } else {
            std::fprintf(stderr, "lamina: --prompt-tiers: the %s GPU's share of prompts is off: %s\n", kTierName[1],
                         he.c_str());
            pbuf.helper = lamina::prefill::ExpertRunner();
        }
    }
    if (off && rv.prompt_split > 0) {
        const auto ts = Clock::now();
        std::string se;
        // three stages with a later layer and a tier after the first: that tier's GPU runs the middle layers.
        // Without that tier (a card left out at the start), two stages split halfway between the two layers: the
        // middle stage's layers go to its neighbours
        const bool ordered = o.prompt_split2 > rv.prompt_split;
        const bool three = ordered && n_tiers >= 2;
        const int64_t split_at =
            ordered && !three ? ((int64_t) rv.prompt_split + (int64_t) o.prompt_split2) / 2 : (int64_t) rv.prompt_split;
        if (o.prompt_split2 > 0 && !three)
            std::fprintf(stderr, "lamina: --prompt-split %lld,%lld: %s: two stages, split at %lld\n",
                         (long long) rv.prompt_split, (long long) o.prompt_split2,
                         ordered ? "no GPU tier after the first" : "the second layer is not after the first",
                         (long long) split_at);
        // the vision path: a later stage's rope kernels read the image positions from their GPU's copy of the
        // table, set before any graph there captures one
        std::vector<int> stage_devs;
        if (three) stage_devs.push_back(rv.tier_gpus[1]);
        stage_devs.push_back(rv.second_gpu);
        for (const int dev : stage_devs) {
            if (mrope.empty() || mrope.on(dev) || !se.empty()) continue;
            if (!mrope.add(dev, mrope_host)) se = "no VRAM for the image position table on a stage's GPU";
        }
        // a stage's QSA layers select their cells on its GPU, whose shared memory may hold fewer than the main GPU's
        for (const int dev : stage_devs) {
            if (!se.empty()) break;
            const lamina::core::OnDevice on(dev);
            if (!on.ok) {
                se = lamina::core::device_refused(dev);
                break;
            }
            const int64_t cells = lamina::kernels::qsa_select_max_cells(lamina::kernels::qsa_shapes(g));
            if (cells < rv.max_context)
                se = "GPU " + std::to_string(dev) + "'s QSA selection takes " + std::to_string(cells) +
                     " cells, fewer than --max-context's " + std::to_string(rv.max_context);
        }
        std::vector<lamina::prefill::PromptSplit::Stage> stages;
        const int32_t* const res2 = host_res2.empty() ? nullptr : host_res2.data();
        if (three && se.empty()) {
            // the middle stage's missing experts: a runner of the second GPU's, driven from that stage's thread
            if (pbuf.offload_mid.init(rv.second_gpu, rv.tier_gpus[1], nullptr, srcp, &cache2, res2, g.n_expert,
                                      rv.prefill_chunk, true, se)) {
                stages.push_back({(int64_t) rv.prompt_split, rv.tier_gpus[1], &cache3, res3.data(), &pbuf.offload_mid,
                                  rv.transfer_for(rv.tier_gpus[1])});
                stages.push_back(
                    {(int64_t) o.prompt_split2, rv.second_gpu, &cache2, res2, nullptr, rv.transfer_for(rv.second_gpu)});
            }
        } else if (se.empty()) {
            stages.push_back({split_at, rv.second_gpu, &cache2, res2, nullptr, rv.transfer_for(rv.second_gpu)});
        }
        if (se.empty() && split.init(prefill, wt, g, ss, rv.mtp.empty() ? nullptr : in.mtp, stages, rv.main_gpu, srcp,
                                     rv.prefill_chunk, se)) {
            pbuf.split = &split;
            pbuf.mid = three;
            if (three)
                std::fprintf(stderr,
                             "lamina: --prompt-split: the %s GPU runs layers %lld-%lld of a prompt's chunks "
                             "and the second GPU layers %lld-%lld, their %.0f MiB of weights copied from this "
                             "GPU at each prompt (%.0f ms)\n",
                             kTierName[1], (long long) split.at(0), (long long) split.at(1) - 1,
                             (long long) split.at(1), (long long) g.n_layers - 1, (double) split.weight_bytes / kMiB,
                             std::chrono::duration<double, std::milli>(Clock::now() - ts).count());
            else
                std::fprintf(stderr,
                             "lamina: --prompt-split: the second GPU runs layers %lld-%lld of a prompt's "
                             "chunks, their %.0f MiB of weights copied from this GPU at each prompt (%.0f ms)\n",
                             (long long) split.at(), (long long) g.n_layers - 1, (double) split.weight_bytes / kMiB,
                             std::chrono::duration<double, std::milli>(Clock::now() - ts).count());
        } else {
            std::fprintf(stderr, "lamina: --prompt-split off: %s\n", se.c_str());
        }
    }
    pbuf.g = &g;
    pbuf.lay = &xlay;
    pbuf.ss = &ss;
    if (d_res != nullptr) {
        pbuf.loan.cache = &xcache;
        pbuf.loan.res = &host_res;
        pbuf.loan.d_res = d_res;
        pbuf.loan.device = pbuf.loan.main_device = rv.main_gpu;
        pbuf.loan.keep = (int64_t) pin1.size();
    }
    if (off) {
        pbuf.loan2.cache = &cache2;
        pbuf.loan2.res = &host_res2;
        pbuf.loan2.device = rv.second_gpu;
        pbuf.loan2.main_device = rv.main_gpu;
        pbuf.loan2.keep = (int64_t) pins2.size();
    }
    if (pbuf.help || pbuf.mid) {
        pbuf.loan3.cache = &cache3;
        pbuf.loan3.res = &res3;
        pbuf.loan3.device = rv.tier_gpus[1];
        pbuf.loan3.main_device = rv.main_gpu;
        pbuf.loan3.keep = (int64_t) pins3.size();
    }
    if (pbuf.help) {
        // its own buffers where the card has the room beside its cache and its reserve: nothing to refill
        size_t free3 = 0, total3 = 0;
        {
            const lamina::core::OnDevice on(rv.tier_gpus[1]);
            lamina::core::device_mem_info(&free3, &total3);
        }
        const uint64_t need3 = pbuf.helper_bytes(rv.prefill_chunk);
        pbuf.own3 = free3 >= need3 + ((uint64_t) 512 << 20);
        std::fprintf(stderr,
                     "lamina: --prompt-tiers: the %s GPU computes the experts it holds for the main GPU's "
                     "layers of a prompt%s, %.2f GiB of buffers %s\n",
                     kTierName[1], pbuf.mid ? " that runs unsplit" : "", (double) need3 / kGiB,
                     pbuf.own3 ? "of its own" : "in its cache's last slots");
    }
    if (!pbuf.init(rv.prefill_chunk, rv.prefill_borrow, e)) return false;
    if (pin1.empty() && pins2.empty() && pins3.empty()) return true;
    if (!pins2.empty() && !off) {   // the main GPU's share would stream them from RAM
        e = "the second GPU's vram-only experts need the prompt path's share there";
        return false;
    }
    if (!pins3.empty() && !pbuf.help) {   // the main GPU's stage would stream them to the second GPU
        e = std::string("the ") + kTierName[1] +
            " GPU's vram-only experts need its share of prompts "
            "(--prompt-tiers 2), which is off";
        return false;
    }
    // Fixed buffers must fit above pinned experts. Optional prefetch is clipped to the lendable slots.
    auto check = [&](bool lent, lamina::core::ExpertCache& cache, int64_t keep, uint64_t worst, const char* gpu,
                     const char* flag) {
        SlotLoan probe;
        probe.cache = &cache;
        probe.keep = keep;
        if (lent && probe.plan(worst)) return true;
        const double left = (double) (cache.bytes() - (int64_t) probe.offset(keep)) / kGiB;
        char text[400];
        std::snprintf(text, sizeof text,
                      "the prompt path needs %.2f GiB of the %s cache above its pinned experts, "
                      "which leave %.2f GiB: lower %s by %.2f",
                      (double) worst / kGiB, gpu, left, flag, (double) worst / kGiB - left + 0.05);
        e = text;
        return false;
    };
    if (rv.prefill_borrow && !pin1.empty() &&
        !check(pbuf.lend, xcache, (int64_t) pin1.size(),
               lamina::prefill::Prefill::bytes_needed(g, xlay, ss, rv.prefill_chunk, off), "main GPU's",
               "its vram-only"))
        return false;
    if (!o.no_prefill_borrow && !pins2.empty() &&
        !check(pbuf.lend2, cache2, (int64_t) pins2.size(),
               lamina::prefill::ExpertRunner::bytes_needed(xlay, rv.prefill_chunk, g.n_expert, true, true),
               "second GPU's", "its vram-only"))
        return false;
    return true;
}

bool PromptPath::take_for(int64_t part, int64_t end, std::string& err) {
    const Options& o = *o_;
    const Resolved& rv = *rv_;
    halves = buf.split != nullptr && o.prompt_split_from > 0 && part <= rv.prefill_chunk &&
             part >= (int64_t) o.prompt_split_from;
    chunk = halves ? half_chunk(part) : prompt_chunk(part, rv.prefill_chunk, buf.offload != nullptr);
    split_try = buf.split != nullptr && (part > rv.prefill_chunk || halves);
    buf.use_helper(!(split_try && buf.mid));   // (that tier runs a stage of its own then)
    std::vector<uint64_t> split_need;
    for (int st = 0; split_try && st < split.stages(); ++st) split_need.push_back(split.bytes_for(st, chunk, end));
    if (!buf.take(chunk, err, split_need)) return false;
    if (halves && !split_on()) {   // one chunk then, as without the switch (the loans grow to its size)
        chunk = part;
        if (!buf.take(chunk, err)) return false;
    }
    return true;
}

bool PromptPath::give_back(std::string& err) {
    return through_tiers() ? buf.give_back_tiers(
                                 adapt_[0], adapt_[1], adapt_[2], &prefill.routed(), *src_,
                                 [this](int dev) { return rv_->transfer_for(dev).gbps; }, err)
                           : buf.give_back(*src_, err);
}

}   // namespace lamina::program
