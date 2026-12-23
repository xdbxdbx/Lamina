// include/lamina/core/poll_wait.hpp - how a prompt's host threads wait for a GPU: they ask the driver, which hands
// it the queued work as it is asked (WDDM), and rest the core between two questions.
#pragma once

#include <cuda_runtime.h>

namespace lamina::core {

/// One rest of a loop that asks the driver: ~13-33 us in the CPU's low-power wait (platform/cpu_wait.hpp), or where it
/// has none the thread's time slice given up
void poll_pause();

/// cudaEventSynchronize and cudaStreamSynchronize, whose own waits spin on a core, for steps of a millisecond and more
cudaError_t wait_event(cudaEvent_t e);
cudaError_t wait_stream(cudaStream_t s);

}   // namespace lamina::core
