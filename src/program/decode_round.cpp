// src/program/decode_round.cpp - Flash-Next's decode a verify window at a time (decode_round.hpp).

#include "decode_round.hpp"

#include <algorithm>

namespace lamina::program {

DecodeRound::DecodeRound(lamina::core::Verifier& ver, lamina::core::Drafter* drafter, Drive& drive,
                         lamina::spec::SuffixDrafter& lookup, int64_t& rounds, const Options& o,
                         const std::vector<int64_t>& eos_ids, int64_t max_context, int adapt_every)
    : window((size_t) o.max_window()), outv((size_t) o.max_window()), drafts((size_t) o.max_window(), 0),
      ldrafts((size_t) o.max_window(), 0), ver_(ver), drafter_(drafter), drive_(drive), lookup_(lookup),
      rounds_(rounds), eos_ids_(eos_ids), W_(o.max_window()), S_(o.spec), spec_lookup_(o.spec_lookup),
      adapt_every_(adapt_every), max_context_(max_context) {}

DecodeRound::~DecodeRound() {
    drive_.join_adapt();
    if (drafter_ != nullptr) drafter_->on_draft = nullptr;
}

void DecodeRound::set_drafter(lamina::core::Drafter& drafter) {
    if (drafter_ != nullptr) drafter_->on_draft = nullptr;
    drafter_ = &drafter;
}

void DecodeRound::begin(int64_t p0, int32_t x0, int64_t max_out, const DecodeRules& r) {
    p = p0;
    x = x0;
    max_new = max_out;
    r_ = r;
    first_window = true;
    produced = 0;
    lk = 0;
    if (drafter_ != nullptr)
        drafter_->on_draft = [this](int j, int32_t tok, bool keeps) {   // the drafts the next window will verify
            if (lk == 0 && keeps) ver_.ple_ahead(j + 1, tok);
        };
}

bool DecodeRound::is_eos(int64_t id) const { return std::find(eos_ids_.begin(), eos_ids_.end(), id) != eos_ids_.end(); }

DecodeRound::Fail DecodeRound::run_window(int T, int64_t pos, bool prompt, std::string& err) {
    drive_.d.failed = false;
    if (!prompt) drive_.pos = pos;
    drive_window(&drive_, T, prompt);
    // an update of the adaptive tiers ranked at this window's tail; the next window's tail ranks one: this gap the rest
    drive_.adapt_next = !prompt && !drive_.d.usage.empty() && ((rounds_ + 1) % adapt_every_) == 0;
    drive_.flush_next = !prompt && !drive_.d.usage.empty() && ((rounds_ + 2) % adapt_every_) == 0;
    if (!ver_.run(T, window.data(), pos, &drive_pool_multi, &drive_, outv.data(), err)) return Fail::Run;
    return drive_.d.failed ? Fail::Pool : Fail::None;
}

DecodeRound::Step DecodeRound::step(std::string& err) {
    auto failed = [&](Fail f, bool join) {
        if (join) drive_.join_adapt();
        fail = f;
        return Step::Failed;
    };
    int T = drafter_ != nullptr ? 1 + kept : r_.bare_T;
    if (lk > 0) T = 1 + lk;
    if (first_window) T = r_.first_T;
    const std::vector<int32_t>& dr = lk > 0 ? ldrafts : drafts;
    // never verify past what the request emits: the committed cells then hold exactly the tokens the client saw, so
    // its next turn continues from them.  So the window stops at the output limit and at a drafted end-of-turn token.
    if (r_.cut && !first_window) {
        T = (int) std::min<int64_t>(T, max_new - produced);
        for (int i = 1; i < T; ++i)
            if (is_eos(dr[(size_t) i - 1])) {
                T = i + 1;
                break;
            }
    }
    if (r_.clamp) T = (int) std::min<int64_t>(T, max_context_ - p);   // near the context's end, the rows that fit
    else if (p + T > max_context_) return Step::Context;
    window[0] = x;
    for (int i = 1; i < T; ++i) window[(size_t) i] = first_window ? (int32_t) r_.first[i] : dr[(size_t) i - 1];
    if (before_run && !before_run(T, err)) return failed(Fail::Hook, true);
    if (const Fail f = run_window(T, p, false, err); f != Fail::None) return failed(f, true);
    if (r_.nonfinite)
        if (const int k = ver_.nonfinite(T); k >= 0) {
            drive_.join_adapt();
            nonfinite_at = p + k;
            return Step::Nonfinite;
        }
    if (after_run && !after_run(T, err)) return failed(Fail::Hook, true);
    const bool fw = first_window;
    int a = fw ? T - 1 : 0;   // the first window's prompt tokens are all committed
    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
    if (on_accept) on_accept(T, a);
    if (!ver_.commit(a + 1, err, false)) return failed(Fail::Commit, true);   // beside the draft
    if (on_commit) on_commit(T, a);
    ver_.ple_ahead(0, outv[(size_t) a]);
    first_window = false;
    bool eos = false;
    for (int i = fw ? a : 0; i <= a && produced < max_new && !eos; ++i) {
        if (on_token) on_token(i, outv[(size_t) i]);
        if (spec_lookup_ > 0) lookup_.append(outv[(size_t) i]);
        ++produced;
        eos = r_.eos && is_eos(outv[(size_t) i]);
    }
    ++rounds_;
    // the next window's drafts: the lookup's when they are more than the drafter's chain allows (the drafter keeps
    // up with the accepted rows then: Drafter::Round::lookup); none after an end of turn
    lk = 0;
    if (spec_lookup_ > 0 && !eos && produced < max_new) {
        lk = lookup_.propose(W_ - 1, ldrafts.data());
        if (lk < S_) lk = 0;
        for (int j = 0; j < lk; ++j) ver_.ple_ahead(j + 1, ldrafts[(size_t) j]);
    }
    if (fw)   // the drafter catches up on the prompt tokens: each position's next token is the prompt's
        for (int i = 0; i < T - 1; ++i) outv[(size_t) i] = (int32_t) r_.first[i + 1];
    bool drafted = true;
    if (!eos && produced < max_new && drafter_ != nullptr) {   // (no drafter: kept stays 0)
        const int k = drafter_->draft({outv.data(), p, a, S_ - 1, r_.min_p, lk > 0}, drafts.data(), r_.dprob, err);
        drafted = k >= 0;
        if (drafted) kept = k;
    }
    drafted = drafted && ver_.wait_commit(err);
    if (!drive_.join_adapt()) return failed(Fail::Adapt, false);
    if (!drafted) return failed(Fail::Draft, false);
    if (after_drafts && !after_drafts(T, a, eos, err)) return failed(Fail::Hook, false);
    if (eos) return Step::Eos;
    x = outv[(size_t) a];
    p += a + 1;
    return Step::Go;
}

}   // namespace lamina::program
