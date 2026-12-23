// tests/server/queue_slot_test.cpp - the batch path's line for a free slot (LaminaEngine::wait_for_slot,
// src/server/engine_batch.cpp), against a scripted engine with batch slots: a slot that frees goes to the line's front
// while the control lines stay busy, the waiters behind it sleep rather than spin, and /metrics' admitting is the
// line's length; LAMINA_ADMIT_SHORT_FIRST keeps a request that comes back for a slot behind a first ask; the wait's
// heartbeat, and a client found gone by it; a BDONE whose count is past int64 read without a throw (its cleanup frees
// the slot after it) (CPU only).
#include "check.hpp"
#include "engine.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/program/serve_io.hpp"
#include "thread_cpu.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;
namespace P = lamina::program;

namespace {

using lamina::platform::set_env;

/// the scripted engine: `slots` batch slots, READY, and nothing more until QUIT
int slot_peer(int slots) {
    P::serve_print("INFO engine=peer batch_slots=%d\nREADY 32768 stop\n", slots);
    std::string line;
    while (P::serve_io().read_line(line))
        if (line == "QUIT") return 0;
    return 0;
}

/// the engine adapter over it, its waits driven by the test; a heartbeat every `beat_s`
class Slots : public LaminaEngine {
public:
    explicit Slots(int n, double beat_s = kBeatS)
        : LaminaEngine({"--max-context", "4096"}, "", false, [n](int, char**) { return slot_peer(n); }) {
        queue_beat_s_ = beat_s;
    }
    bool lines(Cancel& cancel, Hold& ctl) {
        return take_control(cancel, 10, ctl, false, [] { return true; });
    }
    void give_back(int b) { free_slot(b); }

    /// one waiter's stay in the slot line: the slot it claimed, when, and the CPU its thread spent
    bool get_slot(int& slot, double& cpu, double& at, size_t plen = 10, bool re_entry = false,
                  std::optional<int> wanted_slot = std::nullopt) {
        Cancel cancel;
        cancel.queue_deadline = mono() + 120.0;   // (a wait that reaches it has failed already)
        Hold ctl;                                 // a promoted request's are given back by now
        const double c0 = thread_cpu_ms();
        std::optional<SlotClaim> claim;
        try {
            claim = wait_for_slot(cancel, ctl, std::vector<int32_t>(plen, 1), re_entry, [] { return true; },
                                  wanted_slot);
        } catch (const std::exception& e) {
            std::printf("queue_slot_test: a waiter ended in an error: %s\n", e.what());
        }
        cpu = thread_cpu_ms() - c0;
        at = mono();
        if (claim) slot = claim->slot;
        return claim.has_value();
    }

    /// the wait with a heartbeat that counts itself, and says the client left when `gone`
    bool beating(std::atomic<int>& beats, bool gone) {
        Cancel cancel;
        cancel.queue_deadline = mono() + 5.0;
        Hold ctl;
        try {
            return wait_for_slot(cancel, ctl, std::vector<int32_t>(40, 1), false,
                                 [&] {
                                     ++beats;
                                     return !gone;
                                 })
                .has_value();
        } catch (const std::exception& e) {
            std::printf("queue_slot_test: a beating waiter ended in an error: %s\n", e.what());
            return false;
        }
    }

    /// an engine line into this thread's figures, as the slot's reader hands it over
    void bdone(const std::string& line) {
        std::vector<std::string> f;
        std::istringstream in(line);
        for (std::string w; in >> w;) f.push_back(w);
        apply_bdone(f);
    }
    int64_t generated() { return figures().generated.value_or(-1); }
};

}   // namespace

int main() {
    {   // two slots, the control lines busy throughout (a long prompt being read)
        Slots eng(2);
        Cancel holder;
        Hold lines;
        CHECK(eng.lines(holder, lines));

        int s0 = -1, s1 = -1;   // two waiters take the two free slots at once, without the control lines
        double c = 0.0, at = 0.0;
        CHECK(eng.get_slot(s0, c, at) && eng.get_slot(s1, c, at) && s0 != s1);

        std::atomic<bool> front_claimed{false};   // the line's front waits now: both slots are busy
        int front_slot = -1;
        double front_cpu = 0.0, front_at = 0.0;
        std::thread front([&] { front_claimed = eng.get_slot(front_slot, front_cpu, front_at); });
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        CHECK(eng.admission().second == 1);   // the slot line's length

        const int freed = s0 == 0 || s1 == 0 ? 0 : 1;   // one frees, the lines still busy: it goes to the front, and a
        const double freed_at = mono();                 // later arrival that cannot have it sleeps meanwhile
        eng.give_back(freed);
        std::atomic<bool> late_claimed{false};
        int late_slot = -1;
        double late_cpu = 0.0, late_at = 0.0;
        std::thread late([&] { late_claimed = eng.get_slot(late_slot, late_cpu, late_at); });
        std::this_thread::sleep_for(std::chrono::seconds(2));
        const bool in_window = front_claimed.load();
        lines.release();
        front.join();
        eng.give_back(0);
        eng.give_back(1);
        late.join();
        CHECK(in_window && front_slot == freed && front_at - freed_at < 1.5);
        CHECK(late_claimed && late_slot >= 0);
        CHECK(late_cpu < 200.0 && front_cpu < 200.0);
        std::printf("queue_slot_test: the freed slot reached the front in %.2f s; CPU of the waits: front %.0f ms, the "
                    "later arrival %.0f ms\n",
                    front_at - freed_at, front_cpu, late_cpu);
    }

    {   // LAMINA_ADMIT_SHORT_FIRST (read as the adapter is made): a request coming back for a slot waits behind a
        // first ask, a long one too
        set_env("LAMINA_ADMIT_SHORT_FIRST", "5");
        Slots eng(1);
        set_env("LAMINA_ADMIT_SHORT_FIRST", "");
        int s = -1;
        double c = 0.0, at = 0.0;
        CHECK(eng.get_slot(s, c, at, 40));   // the one slot taken
        std::atomic<bool> back_done{false}, first_done{false};
        double back_c = 0.0, back_at = 0.0, first_c = 0.0, first_at = 0.0;
        int back_s = -1, first_s = -1;
        std::thread back([&] { back_done = eng.get_slot(back_s, back_c, back_at, 40, true); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));   // it joins first
        std::thread first([&] { first_done = eng.get_slot(first_s, first_c, first_at, 40); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        eng.give_back(0);   // one at a time: whoever the line puts first takes it
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        eng.give_back(0);
        back.join();
        first.join();
        CHECK(back_done && first_done && back_at > first_at);
    }

    {   // the wait's heartbeat: a client queued behind busy slots hears from the server, and one gone is noticed
        Slots eng(1, 0.2);
        int s = -1;
        double c = 0.0, at = 0.0;
        CHECK(eng.get_slot(s, c, at));
        std::atomic<int> beats{0};
        std::atomic<bool> got{false};
        std::thread w([&] { got = eng.beating(beats, false); });
        std::this_thread::sleep_for(std::chrono::milliseconds(2200));   // (it looks again each second)
        eng.give_back(0);
        w.join();
        CHECK(got && beats >= 2);
        std::atomic<int> beats2{0};
        CHECK(!eng.beating(beats2, true) && beats2 == 1);   // the first heartbeat finds the client gone
        CHECK(eng.admission().second == 0);
    }

    {   // a BDONE's count past int64: its figure left as it was, no throw
        Slots eng(1);
        eng.bdone("BDONE 0 12 stop 340.5");
        CHECK(eng.generated() == 12);
        bool threw = false;
        try {
            eng.bdone("BDONE 0 99999999999999999999 stop 1.0");
        } catch (...) {
            threw = true;
        }
        CHECK(!threw && eng.generated() == 12);
    }

    {   // explicit id_slot waiter is not blocked behind auto waiter, and auto waiter does not steal its reserved slot
        Slots eng(2);
        int s0 = -1, s1 = -1;
        double c = 0.0, at = 0.0;
        CHECK(eng.get_slot(s0, c, at, 10, false, 0));
        CHECK(eng.get_slot(s1, c, at, 10, false, 1));

        std::atomic<bool> exp_claimed{false}, auto_claimed{false};
        int exp_slot = -1, auto_slot = -1;
        double ec = 0.0, eat = 0.0, ac = 0.0, aat = 0.0;
        std::thread auto_w([&] { auto_claimed = eng.get_slot(auto_slot, ac, aat); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std::thread exp_w([&] { exp_claimed = eng.get_slot(exp_slot, ec, eat, 10, false, 1); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(eng.admission().second == 2);
        eng.give_back(1);
        exp_w.join();
        CHECK(exp_claimed && exp_slot == 1 && !auto_claimed);
        eng.give_back(0);
        auto_w.join();
        CHECK(auto_claimed && auto_slot == 0);
        CHECK(eng.admission().second == 0);
    }

    if (fails) return 1;
    std::printf("queue_slot_test: ok\n");
    return 0;
}
