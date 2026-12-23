// src/core/poll_wait.cpp - see include/lamina/core/poll_wait.hpp.
#include "lamina/core/poll_wait.hpp"

#include "lamina/platform/cpu_wait.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <thread>

namespace lamina::core {
namespace {

/// The rest between two questions, in TSC ticks: 13-33 us at 2-5 GHz, a fraction of the shortest step waited for (a
/// copied piece, 0.6 ms).  LAMINA_POLL_TICKS=N (an A/B): another, 0 the thread's time slice given up alone.
constexpr uint32_t kPollTicks = 1u << 16;

uint32_t poll_ticks() {
    static const uint32_t ticks = [] {
        const char* v = std::getenv("LAMINA_POLL_TICKS");
        return v != nullptr ? (uint32_t) std::max(0, std::atoi(v)) : kPollTicks;
    }();
    return ticks;
}

template <class Query> cudaError_t wait_until_done(Query query) {
    cudaError_t q;
    while ((q = query()) == cudaErrorNotReady) poll_pause();
    return q;
}

}   // namespace

void poll_pause() {
    const platform::CpuWait kind = platform::cpu_wait();
    if (poll_ticks() == 0 || kind == platform::CpuWait::None) {
        std::this_thread::yield();
        return;
    }
    alignas(64) static thread_local char line[64];   // (nothing stores to it: the timer ends the wait)
    platform::cpu_wait_on(kind, line, poll_ticks(), [] { return true; });
}

cudaError_t wait_event(cudaEvent_t e) {
    return wait_until_done([e] { return cudaEventQuery(e); });
}
cudaError_t wait_stream(cudaStream_t s) {
    return wait_until_done([s] { return cudaStreamQuery(s); });
}

}   // namespace lamina::core
