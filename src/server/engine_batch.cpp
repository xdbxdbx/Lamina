// src/server/engine_batch.cpp - --batch: several requests at once in the engine's batch slots
// (LaminaEngine::generate_batched and its helpers).
//
// Alone (no slot busy, nobody waiting) a request takes the solo path (GEN, with MTP drafts: the fastest stream); when
// another arrives meanwhile it is STOPped and continues in a slot (BGEN with its prompt and what it generated: the
// engine reuses that prefix). Otherwise BGEN admits it into a free slot, whose own BT lines follow until BDONE. The
// control lines (prompt reading, admission) are one request's at a time, and a free slot one request's: each is a line
// in the order the requests came (fifo.hpp). A consumer that stops early leaves the engine in step: a solo request is
// STOPped and read to its DONE, an admission to its BADM, a slot is BSTOPped and freed at its BDONE.
#include "engine.hpp"

#include "lamina/program/serve_protocol.hpp"
#include "log.hpp"
#include "vision.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace lamina {
namespace {

namespace proto = program::proto;

using Clock = std::chrono::steady_clock;

double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

constexpr int kSoloAgainMax = 2;   // how often a request left alone in a slot goes back to solo
constexpr int64_t kSoloAgainMinLeft = 32;
constexpr int kBgenRefusalsMax = 6;   // #1994: tries of other slots after the engine refused a BGEN
constexpr double kSlotParkS = 2.0;
constexpr double kOrphanSlotS = 3.0;                          // #1603: a busy flag nobody owns this long is a leak
constexpr double kReleaseWaitS = 600.0, kReleasePopS = 5.0;   // a released slot's BDONE, read in the background
constexpr double kSlotWaitS = 1.0;   // a request waiting for a slot looks again this often (its cancel, orphans)

const std::optional<double> kEngineStallS = timeout_env("LAMINA_ENGINE_STALL_S", 90.0);
const std::optional<double> kAdmitMaxWaitS = timeout_env("LAMINA_ADMIT_MAX_WAIT_S", 30.0);

int64_t admit_short_first() {
    const char* v = std::getenv("LAMINA_ADMIT_SHORT_FIRST");
    try {
        return v != nullptr && *v ? std::max<int64_t>(0, std::stoll(v)) : 0;
    } catch (const std::exception&) {
        return 0;
    }
}

/// the consumer stopped reading (a stop token, a stop string, a client that left): the request ends early
struct ConsumerLeft {};

/// an engine line's field of digits alone as a T: false for anything else, a number past T's range too (no throw:
/// these lines are read on threads where one would end the server)
template <class T> bool whole(const std::string& s, T& v) {
    return digits(s) && std::from_chars(s.data(), s.data() + s.size(), v).ec == std::errc();
}

thread_local DoneFigures tl_last;
thread_local uint64_t tl_dones = 0;

std::string join_ids(const std::vector<int32_t>& v) {
    std::string out;
    for (size_t k = 0; k < v.size(); ++k) {
        if (k) out += ',';
        out += std::to_string(v[k]);
    }
    return out;
}

/// #1869: a request that decoded in a slot and went back to the solo path ends with the solo DONE, which replaces the
/// figures: the slot leg's decode time, tokens and prompt figures are kept to add to it
struct Carry {
    bool any = false;
    double decode_ms = 0;
    int64_t generated = 0;
    std::optional<double> prompt_ms;      ///< the first leg's
    std::optional<int64_t> prompt_read;   ///< the first leg's that had one
};

void carry_leg(Carry& carry, const DoneFigures& leg) {
    carry.any = true;
    carry.decode_ms += leg.decode_ms.value_or(0.0);
    carry.generated += leg.generated.value_or(0);
    if (!carry.prompt_ms) carry.prompt_ms = leg.prompt_ms.value_or(0.0);
    if (leg.prompt_read && !carry.prompt_read) carry.prompt_read = leg.prompt_read;
}

void add_carry(const Carry& carry, DoneFigures& last) {
    last.decode_ms = last.decode_ms.value_or(0.0) + carry.decode_ms;
    last.generated = last.generated.value_or(0) + carry.generated;
    last.prompt_ms = std::max(last.prompt_ms.value_or(0.0), carry.prompt_ms.value_or(0.0));
    if (carry.prompt_read) last.prompt_read = carry.prompt_read;
}

}   // namespace

DoneFigures& LaminaEngine::figures() { return batch_ ? tl_last : last; }
void LaminaEngine::count_done() {
    if (batch_) ++tl_dones;
    else ++dones;
}
DoneFigures LaminaEngine::last_figures() const { return batch_ ? tl_last : last; }
uint64_t LaminaEngine::done_count() const { return batch_ ? tl_dones : dones.load(); }

void LaminaEngine::start_batch(int n) {
    // the count with the slots' state, under slot_mu_: a request waiting for a slot claims from the new run's state,
    // never half of it, and the slots' view reads the slots of the count it reads
    std::lock_guard<std::mutex> lk(slot_mu_);
    batch_ = n;
    if (!n) return;
    slot_order_.clear();
    for (int b = 0; b < batch_; ++b) slot_order_.push_back(b);
    slot_q_.clear();
    for (int b = 0; b < batch_; ++b) slot_q_.push_back(std::make_shared<LineChannel>());
    slot_busy_ = std::make_shared<std::vector<bool>>((size_t) batch_, false);
    // #1603: who owns a busy flag: slot_claims_ (picked, not given back), slot_releasing_ (the background
    // BDONE wait); a busy slot in neither has leaked
    slot_claims_.clear();
    slot_releasing_ = std::make_shared<std::set<int>>();
    slot_waiters_.assign((size_t) batch_, {});
    orphan_seen_.clear();
    slot_held_ = std::make_shared<std::vector<std::vector<int32_t>>>((size_t) batch_);
    slot_used_.assign((size_t) batch_, 0.0);
    slot_live_.assign((size_t) batch_, nullptr);
    ++gen_;   // which engine run this is (a request notes its own)
    ctl_erred_ = false;
    ctl_lines_ = std::make_shared<LineChannel>();
    loan_lines_ = std::make_shared<LineChannel>();
}

void LaminaEngine::start_pump() {
    pump_ = std::thread([this] { pump(); });
    slot_cv_.notify_all();   // the engine is up and its slots free: the slot line's front claims one
}

void LaminaEngine::pump() {
    // the engine's lines: a slot's own (BT, BDONE) to its queue, the answers to the image encoder's LEND / UNLEND
    // (which the engine gives beside a request's lines) to theirs, the rest to the control lines
    std::shared_ptr<LineChannel> out = out_, ctl = ctl_lines_, loan = loan_lines_;
    std::vector<std::shared_ptr<LineChannel>> qs = slot_q_;
    std::string line;
    while (out->pop(line, -1) == 1) {
        if (proto::has_fields(line, proto::kBToken) || proto::has_fields(line, proto::kBDone)) {
            const std::vector<std::string> f = split_ws(line);
            if (size_t b = 0; f.size() > proto::kBtSlot && whole(f[proto::kBtSlot], b) && b < qs.size()) {
                qs[b]->push(line);
                continue;
            }
        }
        if (proto::has_fields(line, proto::kLent) || line == proto::kUnlent ||
            (proto::has_fields(line, proto::kErr) &&
             starts_with(proto::fields_of(line, proto::kErr), proto::kNoLoan))) {
            loan->push(line);
            continue;
        }
        if (proto::has_fields(line, proto::kFault)) {   // a CUDA fault: every slot's request ends with it
                                                        // (throw_stopped)
            ended_ = true;
            for (const auto& q : qs) q->close();
        }
        ctl->push(line);
    }
    ctl->close();
    loan->close();
    for (auto& q : qs) q->close();
}

json LaminaEngine::slots_view() {
    if (!batch_) return nullptr;
    const double now = wall();
    json view = json::array();
    std::lock_guard<std::mutex> lk(slot_mu_);
    for (int b = 0; b < batch_; ++b) {
        const json& r = slot_live_[(size_t) b];
        if (r.is_null()) {
            view.push_back({{"slot", b}, {"state", kSlotIdle}, {"held_tokens", (*slot_held_)[(size_t) b].size()}});
            continue;
        }
        const json& ft = r["first_token"];
        view.push_back({{"slot", b},
                        {"state", r["state"]},
                        {"prompt_tokens", r["prompt_tokens"]},
                        {"prompt_read", r["state"] == kSlotReading ? r["prompt_read"] : json(nullptr)},
                        {"generated", r["generated"]},
                        {"elapsed_s", std::round((now - r["started"].get<double>()) * 10) / 10},
                        {"tok_s", ft.is_number() ? json(std::round(r["generated"].get<double>() /
                                                                   std::max(kRateFloorS, now - ft.get<double>()) * 10) /
                                                        10)
                                                 : json(nullptr)}});
    }
    return view;
}

std::pair<int, int> LaminaEngine::admission() {
    std::lock_guard<std::mutex> lk(slot_mu_);
    size_t waiters = slots_.depth();
    for (const auto& q : slot_waiters_) waiters += q.size();
    return {(int) ctl_.depth(), (int) waiters};
}

FifoGate::Tier LaminaEngine::admit_tier() {
    // LAMINA_ADMIT_SHORT_FIRST=N: prompts of N tokens or fewer go first, a longer one with them once it has waited
    // LAMINA_ADMIT_MAX_WAIT_S, so the knob starves none it puts back; a re-admission waits behind every first ask
    // until that age, then at its own place (it passes nobody who waited when it joined). Unset: the arrival order
    const int64_t short_first = admit_short_first();
    if (short_first <= 0) return nullptr;
    return [short_first](const Ticket& t) {
        const bool aged = kAdmitMaxWaitS && mono() - t.since() >= *kAdmitMaxWaitS;
        if (!t.ranked()) return aged ? 0 : FifoGate::kUnrankedTier;
        return t.meta() <= short_first || aged ? 0 : 1;
    };
}

bool LaminaEngine::take_control(Cancel& cancel, size_t plen, Hold& ctl, bool re_admission,
                                const std::function<bool()>& beat) {
    // still waiting: the client is there (false: it left), and the engine runs or starts again (#1012: else this
    // request, not sent, ends now)
    auto waiting = [&] {
        if (!alive() && !starting()) throw EngineDied("the engine stopped while this request waited; it was not sent");
        return !cancel.is_set();
    };
    Ticket place{ctl_, cancel.queue_deadline, (int64_t) plen, !re_admission};
    auto [lines, why] = ctl_.acquire(place, {.tick_s = kPollS, .beat_s = queue_beat_s_, .tick = waiting, .beat = beat});
    if (why == Abort::kExpired) throw QueueWaitExpired();
    if (why == Abort::kGone) return false;
    // the engine (re)starting as the lines came: they are kept, and so this request's place, until it is up
    for (double beat_at = mono(); !alive();) {
        if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
        {
            std::unique_lock<std::mutex> lk(slot_mu_);
            slot_cv_.wait_for(lk, std::chrono::duration<double>(kPollS));
        }
        if (!waiting()) return false;
        if (mono() - beat_at >= queue_beat_s_) {
            beat_at = mono();
            if (!beat()) return false;
        }
    }
    ctl = std::move(lines);
    return true;
}

void LaminaEngine::control(Cancel& cancel, const std::function<void(int32_t)>& on_token,
                           const std::function<bool()>& stop_when, const std::function<void()>& on_quiet,
                           const std::function<void()>& beat) {
    // the control lines of the request on them (GEN / BGEN) up to its DONE (solo) or BADM (an admission); `stop_when`
    // true sends STOP once; `on_quiet` whenever the engine has been quiet for half a second
    bool stopped = false;
    double beat_at = mono();
    for (;;) {
        std::string line;
        const int got = ctl_lines_->pop(line, kPollS);
        if (got == 0) {
            // a client can leave before the first PP or token: its cancel is polled as often as take_control's
            if (cancel.is_set() && !stopped) {
                send("STOP");
                stopped = true;
            }
            if (on_quiet) on_quiet();
            if (mono() - beat_at >= kBeatS) {
                beat_at = mono();
                beat();
            }
            continue;
        }
        beat_at = mono();
        if (got < 0) {
            ended_ = true;
            throw_stopped();
        }
        if (proto::has_fields(line, proto::kToken)) {
            on_token((int32_t) std::atoi(line.c_str() + proto::kToken.size() + 1));
            if (!stopped && (cancel.is_set() || (stop_when && stop_when()))) {
                send("STOP");
                stopped = true;
            }
        } else if (proto::has_fields(line, proto::kPrompt)) {
            progress_line(line);
            if (!stopped && cancel.is_set()) {   // #879: a Stop during the prompt read goes out at once
                send("STOP");
                stopped = true;
            }
            beat();
        } else if (proto::is_line(line, proto::kDone)) {
            parse_done(line);
            last_done_ = line;
        } else if (proto::has_fields(line, proto::kBAdmit)) {
            const std::vector<std::string> f = split_ws(line);
            ctl_result_ = f.size() > proto::kBadmAdmitted && f[proto::kBadmAdmitted] == "1";
            return;
        } else if (proto::has_fields(line, proto::kCache)) {   // the prompt cache's state: the Monitor's Conversation
                                                               // cache card
            cache_line(line);
        } else if (proto::is_line(line, proto::kErr)) {
            ctl_erred_ = true;   // #1059: the engine refused it and is idle: no DONE follows
            throw_engine_err(std::string(strip(line.substr(std::min<size_t>(4, line.size())))));
        } else {
            note_line(line);
        }
        if (proto::is_line(line, proto::kDone) && ctl_solo_) {
            ctl_result_ = false;
            return;
        }
    }
}

std::string LaminaEngine::done_finish() const {
    const std::vector<std::string> f = split_ws(last_done_);
    return f.size() > proto::kDoneFinish ? f[proto::kDoneFinish] : "";
}

std::string LaminaEngine::drain_control(std::string_view until, int born, double timeout_s) {
    // after a consumer left early: the control lines up to the next `until` line, so the next request does not read
    // this one's leftovers; "" when the engine ended (or is another one: #1012) or never answered
    const double end = mono() + timeout_s;
    while (mono() < end) {
        if (gen_ != born || !alive()) return "";
        std::string line;
        const int got = ctl_lines_->pop(line, std::max(kPopFloorS, std::min(kPopSliceS, end - mono())));
        if (got == 0) continue;
        if (got < 0) return "";
        if (proto::is_line(line, proto::kDone)) parse_done(line);
        if (proto::has_fields(line, proto::kCache))
            cache_line(line);   // the card keeps the state a left-early request left
        if (proto::is_line(line, until) || proto::is_line(line, proto::kErr)) return line;
    }
    return "";
}

void LaminaEngine::apply_bdone(const std::vector<std::string>& f) {
    // BDONE <slot> <produced> <finish> <ms> into this request's figures; a count past int64 leaves its figure unset
    // (no throw: the cleanup that reads it frees the slot after)
    if (f.size() <= proto::kBdoneMs) return;
    DoneFigures& l = figures();
    l.finish = f[proto::kBdoneFinish];
    l.decode_ms = std::atof(f[proto::kBdoneMs].c_str());
    if (int64_t produced = 0; whole(f[proto::kBdoneProduced], produced)) l.generated = produced;
}

std::string LaminaEngine::bdone_after_eos(int slot, double wait_s) {
    // #1869: a slot whose consumer left at the stop token has its BDONE right behind it: read here, so the figures are
    // the slot leg's; "" when it does not come in wait_s (the background wait takes over)
    if (slot >= (int) slot_q_.size()) return "";
    const double end = mono() + wait_s;
    while (mono() < end) {
        std::string line;
        const int got = slot_q_[(size_t) slot]->pop(line, std::max(0.05, end - mono()));
        if (got <= 0) return "";
        if (proto::has_fields(line, proto::kBDone)) return line;
    }
    return "";
}

void LaminaEngine::release_slot_when_done(int slot, std::optional<std::vector<int32_t>> stream) {
    // a slot whose consumer left: BSTOP it, and free it at its BDONE (in the background); `stream` (the prompt and its
    // tokens so far) with the ones still to come, all but the last, are what the slot holds then
    if (slot >= (int) slot_q_.size()) return;   // the engine restarted with fewer slots: this one is gone
    try {
        send("BSTOP " + std::to_string(slot));
    } catch (const EngineDied&) {}
    auto q = slot_q_[(size_t) slot];
    auto busy = slot_busy_;
    auto holds = slot_held_;
    auto releasing = slot_releasing_;
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        releasing->insert(slot);
    }
    ++bg_;
    std::thread([this, slot, q, busy, holds, releasing, stream] {
        const double end = mono() + kReleaseWaitS;
        std::vector<int32_t> tail = stream.value_or(std::vector<int32_t>{});
        while (mono() < end) {
            std::string line;
            const int got = q->pop(line, kReleasePopS);
            if (got == 0) continue;
            if (got < 0) {
                tail.clear();
                break;
            }
            if (proto::has_fields(line, proto::kBToken)) {
                const std::vector<std::string> f = split_ws(line);
                if (int32_t t = 0; f.size() > proto::kBtToken && whole(f[proto::kBtToken], t)) tail.push_back(t);
                else tail.clear();   // (what the slot holds is not known)
            }
            if (proto::has_fields(line, proto::kBDone)) {
                const std::vector<std::string> f = split_ws(line);
                if (f.size() > proto::kBdoneFinish &&
                    (f[proto::kBdoneFinish] == proto::kFinishNonfinite || f[proto::kBdoneFinish] == proto::kFinishPool))
                    tail.clear();   // #879: the engine dropped the slot's state (and a full K/V pool's lane its K/V)
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            (*holds)[(size_t) slot] =
                stream && !tail.empty() ? std::vector<int32_t>(tail.begin(), tail.end() - 1) : std::vector<int32_t>{};
            (*busy)[(size_t) slot] = false;
            releasing->erase(slot);
        }
        slot_cv_.notify_all();
        --bg_;
    }).detach();
}

void LaminaEngine::park_slot(int slot) {
    // #1994: the engine refused a BGEN for this slot: busy here (owned by nobody) for kSlotParkS, then given back
    auto busy = slot_busy_;
    auto releasing = slot_releasing_;
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        slot_claims_.erase(slot);
        (*busy)[(size_t) slot] = true;
    }
    ++bg_;
    std::thread([this, slot, busy, releasing] {
        std::this_thread::sleep_for(std::chrono::duration<double>(kSlotParkS));
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            if (!slot_claims_.count(slot) && !releasing->count(slot)) (*busy)[(size_t) slot] = false;
        }
        slot_cv_.notify_all();
        --bg_;
    }).detach();
}

std::vector<int> LaminaEngine::reap_orphan_slots() {
    // #1603 (the caller holds slot_mu_): a busy flag nobody owns for kOrphanSlotS is given back
    const double now = mono();
    std::vector<int> freed;
    for (int b = 0; b < batch_; ++b) {
        if ((*slot_busy_)[(size_t) b] && !slot_claims_.count(b) && !slot_releasing_->count(b)) {
            const double first = orphan_seen_.emplace(b, now).first->second;
            if (now - first >= kOrphanSlotS) {
                (*slot_busy_)[(size_t) b] = false;
                orphan_seen_.erase(b);
                freed.push_back(b);
            }
        } else {
            orphan_seen_.erase(b);
        }
    }
    if (!freed.empty()) {
        std::string list;
        for (const int b : freed) list += (list.empty() ? "" : ", ") + std::to_string(b);
        log_line("parallel: slot(s) " + list +
                 " were marked busy with no request using them (issue #1603); freed, the "
                 "waiting request goes on");
        slot_cv_.notify_all();
    }
    return freed;
}

std::optional<int> LaminaEngine::pick_slot(const std::vector<int32_t>& prompt) {
    // a free slot (the caller holds slot_mu_): the one whose held tokens are the longest start of the prompt, else an
    // empty one, else the one used longest ago - the conversations other slots hold stay for their next turns.
    // Slots with an explicit id_slot waiter queued are reserved for it.
    std::vector<int> free;
    for (const int b : slot_order_)
        if (!(*slot_busy_)[(size_t) b] && (b >= (int) slot_waiters_.size() || slot_waiters_[(size_t) b].empty()))
            free.push_back(b);
    if (free.empty()) return std::nullopt;
    auto held_prefix = [&](int b) -> size_t {
        // what of the prompt the slot's cache serves: its whole held stream when this prompt continues it, else its
        // turn checkpoint (the last <|im_start|>: the chat's next turn agrees with it up to there, #2518)
        const std::vector<int32_t>& h = (*slot_held_)[(size_t) b];
        if (h.empty()) return 0;
        if (h.size() < prompt.size() && std::equal(h.begin(), h.end(), prompt.begin())) return h.size();
        const auto rit = std::find(h.rbegin(), h.rend(), turn_id_);
        const size_t k = rit == h.rend() ? 0 : (size_t) (h.rend() - rit) - 1;
        return k > 0 && k < prompt.size() && std::equal(h.begin(), h.begin() + (ptrdiff_t) k, prompt.begin()) ? k : 0;
    };
    int best = free[0];
    for (const int b : free)
        if (held_prefix(b) > held_prefix(best)) best = b;
    if (held_prefix(best) >= 1) return best;
    auto key = [&](int b) {
        return std::make_pair(!(*slot_held_)[(size_t) b].empty(), slot_used_[(size_t) b]);
    };   // empty, then least recent
    return *std::min_element(free.begin(), free.end(), [&](int a, int b) { return key(a) < key(b); });
}

std::optional<LaminaEngine::SlotClaim> LaminaEngine::wait_for_slot(Cancel& cancel, Hold& ctl,
                                                                   const std::vector<int32_t>& prompt, bool re_entry,
                                                                   const std::function<bool()>& beat,
                                                                   std::optional<int> wanted_slot) {
    // a slot frees itself at its BDONE, which needs no control lines. Explicit id_slot waiters queue per slot in FIFO
    // order (never blocked behind auto waiters on other slots); auto waiters claim only from the line's front and skip
    // slots with an explicit waiter queued.
    if (wanted_slot) {
        const int target = *wanted_slot;
        int my_gen = 0;
        uint64_t my_seq = 0;
        auto leave_waiter = [&] {
            if (target >= 0 && target < (int) slot_waiters_.size() && my_gen == gen_) {
                auto& q = slot_waiters_[(size_t) target];
                q.erase(std::remove(q.begin(), q.end(), my_seq), q.end());
                slot_cv_.notify_all();
            }
        };
        struct WaitGuard {
            std::mutex& mu;
            std::function<void()> fn;
            bool active = true;
            ~WaitGuard() {
                if (!active) return;
                std::lock_guard<std::mutex> lk(mu);
                fn();
            }
        } guard{slot_mu_, leave_waiter};
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            if (target < 0 || target >= batch_)
                throw EngineError("id_slot " + std::to_string(target) + " is out of range");
            my_gen = gen_;
            my_seq = next_explicit_seq_++;
            slot_waiters_[(size_t) target].push_back(my_seq);
        }
        double beat_at = mono();
        for (;;) {
            if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
            {
                std::lock_guard<std::mutex> lk(slot_mu_);
                if (my_gen != gen_) {
                    if (target < 0 || target >= batch_)
                        throw EngineError("id_slot " + std::to_string(target) + " is out of range after engine restart");
                    my_gen = gen_;
                    my_seq = next_explicit_seq_++;
                    slot_waiters_[(size_t) target].push_back(my_seq);
                }
                auto& q = slot_waiters_[(size_t) target];
                if (!q.empty() && q.front() == my_seq && !(*slot_busy_)[(size_t) target] &&
                    !slot_releasing_->count(target) && !slot_claims_.count(target)) {
                    q.pop_front();
                    (*slot_busy_)[(size_t) target] = true;
                    slot_claims_.insert(target);
                    guard.active = false;
                    return SlotClaim{target, gen_};
                }
            }
            ctl.release();
            {
                std::unique_lock<std::mutex> lk(slot_mu_);
                if (target < batch_ && (*slot_busy_)[(size_t) target] && !slot_releasing_->count(target) &&
                    !slot_claims_.count(target))
                    reap_orphan_slots();
                const double left = cancel.queue_deadline ? *cancel.queue_deadline - mono() : kSlotWaitS;
                slot_cv_.wait_for(lk, std::chrono::duration<double>(std::clamp(left, 0.0, kSlotWaitS)));
            }
            if (cancel.is_set()) return std::nullopt;
            if (mono() - beat_at >= queue_beat_s_) {
                beat_at = mono();
                if (!beat()) return std::nullopt;
            }
        }
    }
    Ticket place{slots_, std::nullopt, (int64_t) prompt.size(), !re_entry};   // (its deadline: the request's, below)
    bool said = false;
    double beat_at = mono();
    for (;;) {
        if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            if (slots_.front(place))
                if (const std::optional<int> b = pick_slot(prompt)) {
                    (*slot_busy_)[(size_t) *b] = true;
                    slot_claims_.insert(*b);
                    return SlotClaim{*b, gen_};
                }
        }
        ctl.release();   // (outside slot_mu_, which the release takes)
        {
            std::unique_lock<std::mutex> lk(slot_mu_);
            if (!pick_slot(prompt)) {
                if (kEngineStallS && !said && slots_.front(place) && slots_.front_wait_s(mono()) >= *kEngineStallS) {
                    // #1603, said once by the line's front; LAMINA_ADMIT_SHORT_FIRST can put a younger place in front
                    // of a longer wait, which it names too
                    said = true;
                    std::string busy, claims, ending;
                    for (int b = 0; b < batch_; ++b)
                        if ((*slot_busy_)[(size_t) b]) busy += (busy.empty() ? "" : ", ") + std::to_string(b);
                    for (const int b : slot_claims_) claims += (claims.empty() ? "" : ", ") + std::to_string(b);
                    for (const int b : *slot_releasing_) ending += (ending.empty() ? "" : ", ") + std::to_string(b);
                    const double now = mono(), front_s = slots_.front_wait_s(now), oldest_s = slots_.oldest_wait_s(now);
                    char buf[96];
                    if (oldest_s >= front_s + 1)
                        std::snprintf(buf, sizeof buf, "%.0f s (the line's longest wait %.0f s)", front_s, oldest_s);
                    else std::snprintf(buf, sizeof buf, "%.0f s", front_s);
                    log_line(std::string("parallel: a request has waited ") + buf + " for a free slot (busy: [" + busy +
                             "], in use: [" + claims + "], ending: [" + ending + "]) (issue #1603)");
                }
                reap_orphan_slots();
            }
            const double left = cancel.queue_deadline ? *cancel.queue_deadline - mono() : kSlotWaitS;
            slot_cv_.wait_for(lk, std::chrono::duration<double>(std::clamp(left, 0.0, kSlotWaitS)));
        }
        if (cancel.is_set()) return std::nullopt;
        if (mono() - beat_at >= queue_beat_s_) {
            beat_at = mono();
            if (!beat()) return std::nullopt;
        }
    }
}

void LaminaEngine::free_slot(int b) {
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        (*slot_busy_)[(size_t) b] = false;
        slot_claims_.erase(b);
    }
    slot_cv_.notify_all();
}

bool LaminaEngine::may_go_solo(int64_t left, int times, const std::string& embeddings) {
    // a request decoding in a slot that is alone now goes back to the solo path with its MTP drafts (the engine
    // continues it from the slot's sessions: INFO slot_cache=1); LAMINA_PARALLEL_SOLO=0 keeps it in the slot
    const char* off = std::getenv("LAMINA_PARALLEL_SOLO");
    if (!embeddings.empty() || times >= kSoloAgainMax || left < kSoloAgainMinLeft ||
        !truthy(jget(info(), "slot_cache")) || (off != nullptr && std::string(off) == "0"))
        return false;
    std::lock_guard<std::mutex> lk(slot_mu_);
    return std::count(slot_busy_->begin(), slot_busy_->end(), true) == 1 && ctl_.depth() + slots_.depth() == 0;
}

/// One request through the batch slots: its state, and its steps - the solo leg while it is alone (GEN), a free slot
/// claimed, its admission (BGEN), the slot's tokens up to its BDONE, and the cleanup that keeps the engine and this
/// server in step when it ends early. The engine's state it reads and changes is its LaminaEngine's (`eng`).
class LaminaEngine::BatchRequest {
public:
    BatchRequest(LaminaEngine& e, const std::vector<int32_t>& ids_, int64_t max_new_, const json& sampling,
                 Cancel& cancel_, const std::string& embeddings_, const std::function<bool(int32_t)>& on_token_,
                 const std::function<bool()>& on_beat_)
        : eng(e), ids(ids_), max_new(max_new_), cancel(cancel_), embeddings(embeddings_), on_token(on_token_),
          on_beat(on_beat_), born(e.gen_), keys(sampling_keys(sampling)), prompt(ids_), left(max_new_) {
        if (const json& s = jget(sampling, LaminaEngine::kSlotKey); is_int(s)) {
            const int64_t v = s.get<int64_t>();
            if (v >= 0) {
                if (v >= e.batch()) throw EngineError("id_slot " + std::to_string(v) + " is out of range");
                wanted_slot = (int) v;
            }
        }
    }
    void run();

private:
    enum class Phase {
        kNone,
        kSolo,
        kAdmit,
        kSlot
    };   // solo -> (admit -> slot); none once the engine has finished
         // with this request
    LaminaEngine& eng;
    const std::vector<int32_t>& ids;
    const int64_t max_new;
    Cancel& cancel;
    const std::string& embeddings;
    const std::function<bool(int32_t)>& on_token;
    const std::function<bool()>& on_beat;
    int born;
    const std::string keys;
    std::vector<int32_t> out, prompt;
    int64_t left;
    std::optional<int64_t> reused0;   // the first read's reused tokens (a continued
                                      // leg's count includes this request's own output)
    Carry carry;                      // #1869: the legs that ended in a hand-back to the solo path
    Hold ctl;                         // the control lines, while this request has them
    std::optional<int> wanted_slot;   // explicit id_slot: bypasses solo_leg() and pins to this slot
    std::optional<int> slot;
    int slot_run = 0;           // the engine run the slot is of (a restart's slots are new ones)
    bool slot_rejoin = false;   // it waited for a slot before: it comes back
    std::optional<size_t> gen0;
    Phase phase = Phase::kNone;
    bool stop_sent = false, cont = false;
    int solo_again = 0, refused = 0;
    json* live = nullptr;   // the slot's record (slot_live_) while this request has one

    void beat();
    void emit(int32_t t);
    /// A K/V pool refusal (kv_pool_full or kv_no_vram) of a request that has answered already: true, it ends there with
    /// the finish "pool"; false, the refusal is the request's
    bool pool_ends(const GpuBusy& b);
    void mark_sent();
    void check_deadline();
    void cleanup();
    void body();
    bool solo_leg();     // false: the request has ended
    bool claim_slot();   // false: it was cancelled while it waited
    bool admit();        // false: the engine refused the slot (parked), another one is tried
    bool decode();       // true: alone now, it goes back to the solo path
};

void LaminaEngine::BatchRequest::beat() {
    if (!on_beat()) throw ConsumerLeft();
}

void LaminaEngine::BatchRequest::emit(int32_t t) {
    out.push_back(t);
    if (!on_token(t)) throw ConsumerLeft();
}

void LaminaEngine::BatchRequest::mark_sent() {
    cancel.queue_deadline.reset();
    if (cancel.queue_started) cancel.queue_started();
}

void LaminaEngine::BatchRequest::check_deadline() {
    if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
}

void LaminaEngine::BatchRequest::cleanup() {
    // a consumer that left early (or an error): the engine and this server stay in step
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        if (slot && slot_run != eng.gen_) slot.reset();   // #1012: its slot ended with the engine run it was of
    }
    try {
        if ((phase == Phase::kSolo || phase == Phase::kAdmit) && (eng.gen_ != born || !eng.alive()))
            phase = Phase::kNone;   // #1012: gone
        if ((phase == Phase::kSolo || phase == Phase::kAdmit) && eng.ctl_erred_)
            phase = Phase::kNone;   // #1059: no DONE follows an ERR
        if (phase == Phase::kSolo) {
            eng.send("STOP");
            eng.drain_control(proto::kDone, born);
        } else if (phase == Phase::kAdmit) {
            const std::string line = eng.drain_control(proto::kBAdmit, born);
            const std::vector<std::string> f = split_ws(line);
            if (proto::has_fields(line, proto::kBAdmit) && f.size() > proto::kBadmAdmitted &&
                f[proto::kBadmAdmitted] == "1")
                phase = Phase::kSlot;
        }
    } catch (const EngineDied&) {}
    bool bdone_in = false;
    if (phase == Phase::kSlot && slot && !out.empty() && eng.end_ids_.count(out.back()) && eng.gen_ == born) {
        const std::string bd = eng.bdone_after_eos(*slot);   // (#1869) the slot's figures, not the admission's
        if (!bd.empty()) {
            eng.apply_bdone(split_ws(bd));
            bdone_in = true;
        }
    }
    if (reused0) tl_last.reused = reused0;
    if (carry.any) add_carry(carry, tl_last);
    ctl.release();
    if (slot) {
        std::optional<std::vector<int32_t>> stream;
        if (gen0 && out.size() > *gen0) {
            std::vector<int32_t> s = prompt;
            s.insert(s.end(), out.begin() + (ptrdiff_t) *gen0, out.end());
            stream = std::move(s);
        }
        {
            std::lock_guard<std::mutex> lk(eng.slot_mu_);
            eng.slot_live_[(size_t) *slot] = nullptr;
            eng.slot_used_[(size_t) *slot] = wall();
        }
        if (phase == Phase::kSlot && bdone_in) {
            {
                std::lock_guard<std::mutex> lk(eng.slot_mu_);   // as the BDONE wait leaves it
                (*eng.slot_held_)[(size_t) *slot] = stream && !stream->empty()
                                                        ? std::vector<int32_t>(stream->begin(), stream->end() - 1)
                                                        : std::vector<int32_t>{};
            }
            eng.free_slot(*slot);
        } else if (phase == Phase::kSlot) {
            {
                std::lock_guard<std::mutex> lk(eng.slot_mu_);
                (*eng.slot_held_)[(size_t) *slot].clear();
                eng.slot_claims_.erase(*slot);   // the BDONE wait owns it now
            }
            eng.release_slot_when_done(*slot, stream);
        } else {
            eng.free_slot(*slot);
        }
    }
}

void LaminaEngine::BatchRequest::body() {
    for (;;) {   // a request in a slot that is left alone goes back to the solo path
        if (!ctl) {
            if (!eng.take_control(cancel, prompt.size(), ctl, true, on_beat)) return;
            born = eng.gen_;
        }
        bool alone;
        {
            std::lock_guard<std::mutex> lk(eng.slot_mu_);
            alone = std::none_of(eng.slot_busy_->begin(), eng.slot_busy_->end(), [](bool b) { return b; }) &&
                    eng.ctl_.depth() + eng.slots_.depth() == 0;
        }
        if (!wanted_slot && alone && left > 1 && !solo_leg()) return;
        live = nullptr;
        for (;;) {
            if (!slot && !claim_slot()) return;
            if (admit()) break;
        }
        ctl.release();
        if (!cont) return;
        if (!decode()) return;
    }
}

bool LaminaEngine::BatchRequest::solo_leg() {
    const std::string head = embeddings.empty() ? "GEN " + std::to_string(left) + keys
                                                : "GENI " + std::to_string(left) + keys + " " + embeddings;
    eng.last_done_.clear();   // (#879: this request's DONE decides below)
    check_deadline();
    eng.send(head + " " + join_ids(prompt));
    mark_sent();
    phase = Phase::kSolo;
    eng.ctl_solo_ = true;
    eng.ctl_result_.reset();
    eng.ctl_erred_ = false;
    auto others = [&] {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        return eng.ctl_.depth() + eng.slots_.depth() > 0;
    };
    try {
        eng.control(cancel, [this](int32_t t) { emit(t); }, others, nullptr, [this] { beat(); });
    } catch (const GpuBusy& b) {
        if (!pool_ends(b)) throw;
        return false;
    }
    phase = Phase::kNone;   // its DONE is read
    if (eng.done_finish() == proto::kFinishNonfinite) throw EngineNonFinite();
    const std::string finish = tl_last.finish;
    left = max_new - (int64_t) out.size();
    // (a full K/V pool's "pool" ends there too: never promoted to a slot)
    if (cancel.is_set() || left <= 0 || finish == proto::kFinishStop || finish == proto::kFinishLength ||
        finish == proto::kFinishPool || (!out.empty() && eng.end_ids_.count(out.back())))
        return false;
    if (!reused0) reused0 = tl_last.reused;
    carry_leg(carry, tl_last);   // #1869: the slot's admission and BDONE replace these figures
    prompt = ids;                // promoted: it continues in a batch slot from here
    prompt.insert(prompt.end(), out.begin(), out.end());
    return true;
}

bool LaminaEngine::BatchRequest::claim_slot() {
    // a free slot in the slot line's order: the one that holds this prompt's start, else the one used longest ago. The
    // control lines are given back while it waits, for the others' prompt reads and admissions, and taken again for
    // the BGEN
    for (;;) {
        const std::optional<SlotClaim> claim =
            eng.wait_for_slot(cancel, ctl, prompt, slot_rejoin, on_beat, wanted_slot);
        slot_rejoin = true;
        if (!claim) return false;
        slot = claim->slot;
        slot_run = claim->run;
        if (!ctl) {
            if (!eng.take_control(cancel, prompt.size(), ctl, true, on_beat)) return false;
            born = eng.gen_;
        }
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        if (slot_run == eng.gen_) return true;
        slot.reset();   // the engine restarted meanwhile: the slot ended with its run (#1012)
    }
}

bool LaminaEngine::BatchRequest::pool_ends(const GpuBusy& b) {
    // Do not refuse a request that has already emitted output (a promoted leg returning to solo or entering a slot);
    // end it with finish "pool" ("length", truncated) like a lane that the pool cannot back.
    if ((b.code != proto::kKvPoolFull && b.code != proto::kKvNoVram) || out.empty()) return false;
    phase = Phase::kNone;
    eng.ctl_erred_ = false;
    tl_last.finish = std::string(proto::kFinishPool);
    log_line("parallel: the K/V pool cannot back the rest of a request that has answered: it ends at " +
             std::to_string(out.size()) + " tokens, truncated");
    return true;
}

bool LaminaEngine::BatchRequest::admit() {
    eng.slot_q_[(size_t) *slot]->clear();
    const std::string head =
        embeddings.empty() ? "BGEN " + std::to_string(*slot) + " " + std::to_string(left) + keys
                           : "BGENI " + std::to_string(*slot) + " " + std::to_string(left) + keys + " " + embeddings;
    check_deadline();
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        eng.slot_live_[(size_t) *slot] = {{"slot", *slot},         {"request_id", cancel.request_id},
                                          {"state", kSlotReading}, {"prompt_tokens", prompt.size()},
                                          {"prompt_read", 0},      {"generated", 0},
                                          {"started", wall()},     {"first_token", nullptr}};
        live = &eng.slot_live_[(size_t) *slot];
    }
    eng.last_done_.clear();   // (#879: this admission's DONE decides below)
    eng.send(head + " " + join_ids(prompt));
    mark_sent();
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        (*eng.slot_held_)[(size_t) *slot].clear();   // the admission overwrites what the slot held
    }
    phase = Phase::kAdmit;
    eng.ctl_solo_ = false;
    eng.ctl_result_.reset();
    eng.ctl_erred_ = false;
    auto note_progress = [&] {   // the live prompt counter of the admission
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        const auto read = eng.progress().read;
        if (read && live != nullptr && (*live)["state"] == kSlotReading) (*live)["prompt_read"] = read->first;
    };
    try {
        eng.control(
            cancel, [this](int32_t t) { emit(t); }, nullptr, note_progress,
            [&] {
                note_progress();
                beat();
            });
    } catch (const GpuBusy& b) {
        if (!pool_ends(b)) throw;
        {
            std::lock_guard<std::mutex> lk(eng.slot_mu_);
            eng.slot_live_[(size_t) *slot] = nullptr;
        }
        live = nullptr;
        eng.free_slot(*slot);
        slot.reset();
        cont = false;
        return true;
    } catch (const EngineError& e) {
        // #1994: the engine says the slot is not free (its view and ours differ for a moment): nothing was read, so
        // on auto-pick the slot is parked and another one tried. For an explicit id_slot, refuse with 503 instead of
        // silently switching slots.
        if (!(eng.ctl_erred_ && starts_with(e.what(), "BGEN:") && left >= 1 && !cancel.is_set())) throw;
        if (wanted_slot) {
            {
                std::lock_guard<std::mutex> lk(eng.slot_mu_);
                eng.slot_live_[(size_t) *slot] = nullptr;
                (*eng.slot_held_)[(size_t) *slot].clear();
            }
            live = nullptr;
            phase = Phase::kNone;
            eng.ctl_erred_ = false;
            eng.free_slot(*slot);
            slot.reset();
            throw GpuBusy("the requested batch slot is not free right now; try again in a moment", kSlotsBusyRetryS);
        }
        ++refused;
        log_line("parallel: the engine refused slot " + std::to_string(*slot) + " (" + e.what() +
                 "); trying another slot (" + std::to_string(refused) + "/" + std::to_string(kBgenRefusalsMax) +
                 ") (issue #1994)");
        if (refused > kBgenRefusalsMax)
            throw GpuBusy("the engine's batch slots are not free right now; try again in a moment", kSlotsBusyRetryS);
        {
            std::lock_guard<std::mutex> lk(eng.slot_mu_);
            eng.slot_live_[(size_t) *slot] = nullptr;
            (*eng.slot_held_)[(size_t) *slot].clear();
        }
        live = nullptr;
        phase = Phase::kNone;
        eng.ctl_erred_ = false;
        eng.park_slot(*slot);
        slot.reset();
        return false;
    }
    cont = eng.ctl_result_.value_or(false);
    phase = cont ? Phase::kSlot : Phase::kNone;
    if (!cont && eng.done_finish() == proto::kFinishNonfinite) throw EngineNonFinite();
    return true;
}

bool LaminaEngine::BatchRequest::decode() {
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        if (live != nullptr) {
            (*live)["state"] = kSlotDecoding;
            (*live)["first_token"] = wall();
            (*live)["generated"] = out.size();
        }
    }
    gen0 = out.empty() ? 0 : out.size() - 1;   // the admission's own token: the slot feeds it first
    bool going_solo = false;
    for (;;) {
        std::string line;
        const int got = eng.slot_q_[(size_t) *slot]->pop(line, kBeatS);
        if (got == 0) {
            if (cancel.is_set() && !stop_sent) {
                eng.send("BSTOP " + std::to_string(*slot));
                stop_sent = true;
            }
            beat();
            continue;
        }
        if (got < 0) {
            phase = Phase::kNone;
            eng.ended_ = true;
            eng.throw_stopped();
        }
        if (proto::has_fields(line, proto::kBToken)) {
            const std::vector<std::string> f = split_ws(line);
            const int32_t t = f.size() > proto::kBtToken ? (int32_t) std::atoi(f[proto::kBtToken].c_str()) : 0;
            {
                std::lock_guard<std::mutex> lk(eng.slot_mu_);
                if (live != nullptr) (*live)["generated"] = out.size() + 1;
            }
            if (cancel.is_set()) {
                out.push_back(t);
                if (!stop_sent) {
                    eng.send("BSTOP " + std::to_string(*slot));
                    stop_sent = true;
                }
                continue;
            }
            emit(t);
            if (!wanted_slot && !going_solo && !stop_sent &&
                eng.may_go_solo(max_new - (int64_t) out.size(), solo_again, embeddings)) {
                eng.send("BSTOP " + std::to_string(*slot));   // alone now: on with the drafts (below)
                going_solo = true;
            }
        } else if (proto::has_fields(line, proto::kBDone)) {
            phase = Phase::kNone;
            const std::vector<std::string> f = split_ws(line);
            eng.apply_bdone(f);
            {
                // what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                std::lock_guard<std::mutex> lk(eng.slot_mu_);
                std::vector<int32_t> h;
                if (out.size() > *gen0) {
                    h = prompt;
                    h.insert(h.end(), out.begin() + (ptrdiff_t) *gen0, out.end() - 1);
                }
                (*eng.slot_held_)[(size_t) *slot] =
                    f.size() > proto::kBdoneFinish && (f[proto::kBdoneFinish] == proto::kFinishNonfinite ||
                                                       f[proto::kBdoneFinish] == proto::kFinishPool)
                        ? std::vector<int32_t>{}
                        : h;
            }
            if (f.size() > proto::kBdoneFinish && f[proto::kBdoneFinish] == proto::kFinishNonfinite)
                throw EngineNonFinite();
            if (going_solo && f.size() > proto::kBdoneFinish && f[proto::kBdoneFinish] == proto::kFinishCancel &&
                !cancel.is_set() && (int64_t) out.size() < max_new &&
                !(!out.empty() && eng.end_ids_.count(out.back()))) {
                // the solo path continues it: the engine copies
                // the slot's sessions back and decodes with drafts
                carry_leg(carry, tl_last);   // #1869: the solo DONE replaces these figures
                {
                    std::lock_guard<std::mutex> lk(eng.slot_mu_);
                    eng.slot_live_[(size_t) *slot] = nullptr;
                    eng.slot_used_[(size_t) *slot] = wall();
                }
                live = nullptr;
                eng.free_slot(*slot);
                slot.reset();
                gen0.reset();
                if (!reused0) reused0 = tl_last.reused;
                prompt = ids;
                prompt.insert(prompt.end(), out.begin(), out.end());
                left = max_new - (int64_t) out.size();
                ++solo_again;
                return true;
            }
            return false;
        }
    }
}

void LaminaEngine::BatchRequest::run() {
    if (!eng.take_control(cancel, prompt.size(), ctl, false, on_beat)) return;
    born = eng.gen_;
    try {
        body();
    } catch (const ConsumerLeft&) {
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    eng.held.reset();
}

void LaminaEngine::generate_batched(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling,
                                    Cancel& cancel, const std::string& embeddings,
                                    const std::function<bool(int32_t)>& on_token,
                                    const std::function<bool()>& on_beat) {
    if (!alive()) throw EngineDied();
    update_progress([](Progress& p) {
        p.read.reset();
        p.ms = 0;
        p.reused = 0;
    });
    tl_last = DoneFigures{};
    BatchRequest(*this, ids, max_new, sampling, cancel, embeddings, on_token, on_beat).run();
}

}   // namespace lamina
