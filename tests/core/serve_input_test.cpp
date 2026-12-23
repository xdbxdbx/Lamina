// tests/core/serve_input_test.cpp - the serve loop's input (program/serve_io.hpp, ServeInput): a STOP read while a
// request's line waits in the queue is that request's at its start; one read before the line, between requests, is
// stale; a line taken out of turn changes neither. CPU only.
#include "lamina/program/serve_io.hpp"

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>

using lamina::program::ServeInput;
using lamina::program::ServeIo;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

/// In-process input, a line at a time: feed() returns once the reader asks for the line after it, so the line fed is
/// queued (or taken as a STOP) by then
struct Script {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool ended = false;
    int asked = 0, fed = 0;

    bool read(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        ++asked;
        cv.notify_all();
        cv.wait(lk, [&] { return ended || !lines.empty(); });
        if (lines.empty()) return false;
        l = std::move(lines.front());
        lines.pop_front();
        return true;
    }
    void feed(const std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        lines.push_back(l);
        ++fed;
        cv.notify_all();
        cv.wait(lk, [&] { return asked > fed; });
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        ended = true;
        cv.notify_all();
    }
};

}   // namespace

int main() {
    Script s;
    ServeIo io;
    io.read_line = [&s](std::string& l) { return s.read(l); };
    io.write = [](std::string_view) {};
    io.in_process = true;
    io.end_input = [&s] { s.end(); };
    lamina::program::set_serve_io(io);
    {
        ServeInput in(false);
        std::string l;
        s.feed("GEN 1");
        s.feed("STOP");
        in.next(l);
        in.start_request();
        check(l == "GEN 1" && in.stop.load(), "a STOP read while its request's line waited: the request's");
        s.feed("GEN 2");
        in.next(l);
        in.start_request();
        check(l == "GEN 2" && !in.stop.load(), "the request after it: that STOP is stale");
        s.feed("STOP");
        s.feed("GEN 3");
        in.next(l);
        in.start_request();
        check(l == "GEN 3" && !in.stop.load(), "a STOP between requests: stale");
        s.feed("GEN 4");
        s.feed("BSTOP 0");
        s.feed("STOP");
        in.locked([](auto& q) { q.lines.pop_back(); });   // BSTOP 0, out of turn
        in.next(l);
        in.start_request();
        check(l == "GEN 4" && in.stop.load(), "a line taken out of turn: the STOP after GEN 4 is still its");
        s.feed("GEN 5");
        in.poll(l);
        in.start_request();
        check(l == "GEN 5" && !in.stop.load(), "poll()'s line as next()'s");
        check(!in.ended(), "ended() is false before EOF");
        // Strict FIFO ordering between BSTOP and BGEN
        s.feed("BSTOP 0");
        s.feed("BGEN 0 10 1");
        int slot = -1;
        in.locked([&](auto& q) {
            check(!q.lines.empty() && lamina::program::parse_bstop_slot(q.lines.front().text, 4, slot) && slot == 0,
                  "leading BSTOP 0 parsed at front of queue");
            q.lines.pop_front();
        });
        in.poll(l);
        check(l == "BGEN 0 10 1", "BGEN 0 stays behind BSTOP 0 in FIFO order");
        s.feed("BGEN 0 10 1");
        s.feed("BSTOP 0");
        in.locked([&](auto& q) {
            check(!q.lines.empty() && !lamina::program::parse_bstop_slot(q.lines.front().text, 4, slot),
                  "leading BGEN stops BSTOP drain so trailing BSTOP stays behind it");
        });
        in.poll(l);
        check(l == "BGEN 0 10 1", "BGEN 0 dequeued before its trailing BSTOP 0");
        in.poll(l);
        check(lamina::program::parse_bstop_slot(l, 4, slot) && slot == 0, "trailing BSTOP 0 dequeued after BGEN 0");
        // Strict parse_bstop_slot validation (no std::atoi)
        check(!lamina::program::parse_bstop_slot("BSTOP", 4, slot), "BSTOP with no slot refused");
        check(!lamina::program::parse_bstop_slot("BSTOP ", 4, slot), "BSTOP with empty slot refused");
        check(!lamina::program::parse_bstop_slot("BSTOP -1", 4, slot), "BSTOP negative slot refused");
        check(!lamina::program::parse_bstop_slot("BSTOP +0", 4, slot), "BSTOP signed slot refused");
        check(!lamina::program::parse_bstop_slot("BSTOP 0abc", 4, slot), "BSTOP trailing text refused");
        check(!lamina::program::parse_bstop_slot("BSTOP  0", 4, slot), "BSTOP leading space refused");
        check(!lamina::program::parse_bstop_slot("BSTOP 4", 4, slot), "BSTOP out-of-range slot refused");
        check(!lamina::program::parse_bstop_slot("BSTOP 99999999999999999999999", 4, slot), "BSTOP overflow refused");
        check(!lamina::program::parse_bstop_slot("BSTOP 0", 0, slot), "BSTOP with zero slots refused");
        check(lamina::program::parse_bstop_slot("BSTOP 3", 4, slot) && slot == 3, "BSTOP 3 accepted for 4 slots");
        in.quit();
        check(in.ended(), "ended() is true after quit() with empty queue");
    }
    std::printf("serve_input_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
