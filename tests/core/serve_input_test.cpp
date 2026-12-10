// tests/core/serve_input_test.cpp - the serve loop's input (program/serve_io.hpp, ServeInput): a STOP read while a
// request's line waits in the queue is that request's at its start; one read before the line, between requests, is
// stale; a line taken out of turn changes neither; a polling loop sees the input's end only once nothing is queued.
// CPU only.
#include "lamina/program/serve_io.hpp"

#include <chrono>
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
        // a loop that polls (the lanes decoding) ends only at the input's real end: a line queued is no end
        check(!in.ended() && !in.poll(l), "nothing queued, the input open: not ended");
        s.feed("BSTOP 1");
        check(in.ready() && !in.ended(), "a line queued: ready, not ended");
        in.poll(l);
        s.end();
        for (int i = 0; i < 1000 && !in.ended(); ++i)
            in.wait_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(5));
        check(l == "BSTOP 1" && in.ended() && !in.poll(l), "the input's end with nothing queued: ended");
    }
    std::printf("serve_input_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
