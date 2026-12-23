// include/lamina/kernels/cpu/pool.hpp - the CPU expert pool.
//
// A layer runs its routed experts' rows on the CPU, and the expert kernels are DRAM-bound, tracking core count
// almost exactly.  So the pool's job is not to be clever - it is to keep every physical core reading expert bytes
// for the whole layer, and to be cheap enough that a layer's phases cost less than one expert.
//
// WHY A FLAT BATCH AND NOT A RING.  A "lock-free SPMC ring" is what you need when jobs arrive while others
// are still being computed.  Here they cannot: the host must SUM all the experts' outputs
// before the next layer starts, so a layer is a barrier by construction and the queue never holds more than
// one batch.  A ring would add a wrap-around to get wrong and buy nothing.  What is kept from the ring is
// the part that matters: `head`/`done` are single fetch_add counters, one claim per task, no lock.
//
// THE PHASE PROTOCOL, because this is where a pool usually goes wrong.  One atomic word holds the phase's
// epoch, whether it is open, and how many workers are parked.  The host writes a phase's jobs while the
// previous phase is closed, then opens the next epoch; a worker joins with a compare-exchange on the whole
// word, so it can only join the phase it saw open.  The host closes a phase once `done == n` AND every
// worker that joined has parked again.  Waiting only for `done` is not enough: a worker can still be inside
// the drain loop after its last `done` increment, and the host resetting `head` underneath it would let it
// claim a job from the NEXT batch.  Closing is what makes a late worker harmless: one that notices a phase
// only after the host finished it (it was asleep, or descheduled) finds it closed and waits for the next.
//
// HOW A PARKED WORKER WAITS.  It spins on the word (`cpu_relax`: PAUSE, arm64's YIELD) for `kParkSpinTicks`, which
// covers a layer's phases, opened microseconds apart.  Past that, where the CPU has MONITORX / MWAITX (AMD) or
// UMONITOR / UMWAIT (Intel's WAITPKG: the same wait, in C0.1, its deadline `kWaitTicks` on; platform/cpu_wait.hpp),
// it waits in them for the next store to the word: through a round a worker is parked most of the time (a layer's
// phases are a fraction of the main GPU's part of it), and the wait costs a Ryzen 7 9700X's package 4-7 W less than
// the spin at the same speed: a wake takes 0.23 us instead of 0.04-0.10, and the host, which opens the phase, starts
// on its tasks at once.  MWAITX's timer (`kWaitTicks`) ends a wait whose store was missed (about one in 40,000 under
// a hypervisor): that worker joins late or not at all, which the protocol above allows.  Other CPUs keep the spin.
// (UMWAIT was built without an Intel CPU of WAITPKG to time it on: the same protocol, a wait that ends at its deadline
// or the OS's limit at the latest.)
//
// IDLE WORKERS SLEEP.  After `kIdleSpin` parked, a worker blocks on the word (`std::atomic::wait`: WaitOnAddress,
// a futex) until the host opens a phase; the host wakes them only when one sleeps.  Generation opens phases every
// few hundred microseconds, and a round's longest gap (head, drafts, the first layer) is a few ms, so they sleep
// only between requests and while a prompt runs on the GPUs.
#pragma once

#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/cpu_wait.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace lamina::kernels::cpu {

/// One expert for the `nt` tokens (1 .. MAXT: check_group) of a verify window that were routed to it.  The activations
/// are shared read-only across the batch (one per token, quantized once a layer); each token's output is written by the
/// threads that run its rows, unweighted: the caller applies the router weights where it sums the experts.
struct ExpertJobMulti {
    const uint8_t* blob = nullptr;
    int nt = 0;
    /// The Q2_0 kernels' activations, one per token, where the caller makes them for a Q2_0 gate/up layer
    /// (q2_native_kernels; expert_source): its gate/up rows run on those kernels, else on ggml-cpu's dot (`nact`).
    const ActQ* act[MAXT] = {};
    float* out[MAXT] = {};
    /// A native pack's activations (the layer's `vec_dot_type`), one per token.
    const void* nact[MAXT] = {};
};

/// Each PHYSICAL core's logical processors (SMT siblings together), in the OS's order.  The pool runs one thread
/// per physical core, so a worker is never scheduled onto an SMT sibling of another worker.  On a 6-core/12-thread
/// CPU that numbers each core's siblings together, `hardware_concurrency()/2` workers on logical processors 0..5
/// would share three cores in sibling pairs and halve the useful bandwidth - an error that shows only as a CPU path
/// slower than the model says.  Only the processors the process may run on (its affinity: Linux's, and Windows'
/// where it is of one processor group).
std::vector<std::vector<int>> physical_cores();

/// The threads' places at the start: the host's logical processor and the workers', in order
struct Placement {
    int host = -1;
    std::vector<int> workers;
};
/// The host on the last of `cores` (physical_cores' lists) of the fastest class (`classes`, a core's performance
/// class: higher faster, as Windows' EfficiencyClass and Linux's cpu_capacity, the latter ranked within by the
/// firmware's preferred cores, acpi_cppc/highest_perf; all alike on a CPU of one kind without a ranking), so a hybrid
/// CPU's host loop runs on a performance core and a ranked CPU's on its best; the workers on the others (the
/// efficiency cores among them: they claim fewer jobs).  With `spare_first` and more than four cores the first core
/// takes no thread.
Placement place_threads(const std::vector<std::vector<int>>& cores, const std::vector<int>& classes, bool spare_first);

class ExpertPool;

/// Where the host loop and the pool's workers run - one logical processor each, one thread per physical core - and
/// how they move off the processors that take interrupts.  A GPU's copies and launches interrupt the CPU when they
/// complete (~10-40 us each in the ISR and a DPC, thousands a second during generation), on processors Windows picks
/// and moves as the load shifts (the power plan's interrupt steering; here the first few).  So `tick`, called on the
/// host thread between windows, reads each processor's interrupt and DPC time once a second, and a thread whose
/// processor spent over 5% there two seconds in a row moves to a quiet processor: a free core's, else its own core's
/// other one.  Without the counters (not Windows) the threads stay where they started.
class CorePlacement {
public:
    /// The start (place_threads): the host on the last physical core of the fastest class, the workers on the others;
    /// under Windows with `spare_first` (a second GPU, whose work raises most of the interrupts) and more than four
    /// cores, the first core stays free: where Windows sends interrupts first, and a place to move to.
    explicit CorePlacement(bool spare_first);
    int host() const { return host_; }
    /// The workers' logical processors, by worker (the pool pins worker i to `workers()[i]`; a pool of fewer workers
    /// leaves the rest free).
    const std::vector<int>& workers() const { return workers_; }
    /// At most once a second: samples each processor's interrupt and DPC time and moves the threads whose processors
    /// took them (`pool`'s workers; the calling thread for the host's).  Returns what moved, or an empty string.
    std::string tick(ExpertPool& pool);
    int64_t moves = 0;

private:
    int quiet_processor(int from, const std::vector<double>& load, int n_workers) const;
    std::vector<std::vector<int>> cores_;
    std::vector<int> core_of_;   // logical processor -> physical core, -1 when unknown
    int host_ = -1;
    std::vector<int> workers_;
    std::vector<uint64_t> busy_;   // each processor's interrupt and DPC time at the last sample (100 ns units)
    std::vector<int> hot_;         // the samples in a row a processor spent over 5% there
    std::chrono::steady_clock::time_point at_{};
};

/// A thread's affinity as it was: Windows its processor group and that group's mask, elsewhere every processor's
/// bit (64 a word); `valid` false when it could not be read or changed.
struct ThreadAffinity {
    bool valid = false;
    uint16_t group = 0;
    std::vector<uint64_t> mask;
};

/// **THE RESERVATION IS A FICTION UNLESS THE HOST IS ACTUALLY PUT THERE.**
///
/// `CorePlacement` keeps the workers off the host's core so that the host loop can spin on `cudaEventQuery`
/// without stealing a worker's cycles.  Nothing in the pool can enforce the other half of that, so this is it:
/// the host loop calls this on entry and restores on exit (`HostPin`).
///
/// MEASURED on a 6-core CPU, and this is why it exists: the pool ran at **36.32 GB/s on 5 workers with nothing else
/// running** - 5/6 of the 44.14 GB/s six cores read - and at **26.9 GB/s inside the host loop**, where the unpinned
/// spinning host is free to land on a worker's core or its SMT sibling.  That 1.35x is not the kernel.
///
/// Pins the calling thread to `core` (a processor as physical_cores numbers them: Windows Group * 64 + bit) and
/// returns the PREVIOUS affinity; pass it to `restore_thread_affinity`.
ThreadAffinity pin_current_thread(int core);
void restore_thread_affinity(const ThreadAffinity& previous);

/// The host loop's thread on `core` (CorePlacement::host()) for this object's life, its mask restored at the end;
/// made and destroyed on the thread that runs the loop.
class HostPin {
public:
    explicit HostPin(int core) : prev_(core >= 0 ? pin_current_thread(core) : ThreadAffinity{}) {}
    ~HostPin() { restore_thread_affinity(prev_); }
    HostPin(const HostPin&) = delete;
    HostPin& operator=(const HostPin&) = delete;

private:
    ThreadAffinity prev_;
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)   // the alignas(64) members pad the class on purpose (one cache line each)
#endif
class ExpertPool {
public:
    /// Worker i is pinned to `cores[i]` (none of `cores`: `CorePlacement(false).workers()`); `n_workers <= 0` means
    /// one on each.  The per-expert buffers are allocated here, so nothing in the token path allocates.
    ///
    /// The host thread drains a phase's tasks beside the workers: its core, left to the host loop so that the
    /// doorbell spin takes no worker's cycles, would otherwise idle while a phase runs.
    explicit ExpertPool(int n_workers = 0, std::vector<int> cores = {});
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    int workers() const { return n_; }
    /// The threads a phase runs on: the workers and the host.
    int threads() const { return n_ + 1; }
    /// Moves worker `i` to logical processor `core` (CorePlacement::tick).
    void pin_worker(int i, int core);

    /// A native pack's layer for multi-token jobs, every expert split by rows across all threads: the gate/up
    /// rows, then the intermediate's quantization on the host, then the down rows, each phase blocking until
    /// every task is done AND the phase is closed.  The rows of each expert are read once for all of its tokens;
    /// with fewer experts than threads every expert still streams at all of them.  More than `kMaxSplitMulti`
    /// jobs run in batches of it.  `jobs` must outlive the call (the workers never touch it afterwards).
    /// `first`, when given, runs once on the host: after the workers have started on the first phase, before it
    /// joins them (or alone when there are no jobs).
    void run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, void (*first)(void*) = nullptr,
                                void* ctx = nullptr);
    static constexpr int kMaxSplitMulti = 96;
    /// Parts a thread over a layer's experts (the two-phase path's, and the one phase's in each half)
    static constexpr int kPartsPerThread = 3;
    /// The same layer as ONE phase (mode 7): every expert's gate/up parts, then every expert's down parts; the thread
    /// that finishes an expert's last gate/up part quantizes its h, and that expert's down parts wait for it.  No
    /// barrier between the halves and no serial quantization on the host in between.  The same bytes as
    /// `run_split_multi_native`.  (After Hardin22/Strata-DualGPU 11b1f25.)
    void run_fused_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, void (*first)(void*) = nullptr,
                          void* ctx = nullptr);
    /// A native layer's jobs as the engines run them: `run_fused_native`, or with LAMINA_POOL_FUSED=0 (a kill switch)
    /// `run_split_multi_native`.
    void run_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, void (*first)(void*) = nullptr,
                    void* ctx = nullptr);
    /// The native runs' phases, accumulated ms: gate/up rows, the intermediate quantization, down rows; the fused
    /// layers' one phase.
    double ms_multi_gu = 0, ms_multi_q = 0, ms_multi_down = 0, ms_multi_fused = 0;
    int64_t multi_bytes = 0;

    /// How long a parked worker waits awake (spinning, then in MWAITX or UMWAIT where the CPU has one) before it
    /// sleeps.
    static constexpr std::chrono::milliseconds kIdleSpin{50};
    /// A parked worker's spin before it waits in MWAITX or UMWAIT, and the wait's timer, in TSC ticks (their unit):
    /// 13-33 us and 0.4-1 ms at 2-5 GHz.  Neither needs the TSC's rate: the first only has to outlast a layer's
    /// phases, the second to end a wait whose store was missed.
    static constexpr uint64_t kParkSpinTicks = 1ull << 16;
    static constexpr uint32_t kWaitTicks = 1u << 21;
    /// What parked workers wait in past the spin (platform::cpu_wait; nothing: they spin).  Reported at startup
    /// ("MWAITX", "UMWAIT", or empty).
    const char* park_wait() const {
        return wait_ == platform::CpuWait::Mwaitx ? "MWAITX" : wait_ == platform::CpuWait::Umwait ? "UMWAIT" : "";
    }
    /// How many times a worker has gone to sleep (each worker counts once per idle stretch).
    uint32_t sleeps() const { return sleeps_.load(std::memory_order_relaxed); }

    /// The native runs' time, in milliseconds accumulated over the pool's lifetime: their phases and the host's
    /// work between them.  Only the host thread touches it, so it needs no atomic.
    double drain_ms() const { return ms_drain_; }

private:
    void worker();
    /// The phase's tasks this thread claims: nothing in them throws (a worker's error would end the process, and the
    /// host's would leave the phase open while the workers write into the caller's jobs)
    void drain() noexcept;
    /// One phase: opened, `first(ctx)` on the host (its work beside the workers'), the host's share of the tasks, the
    /// wait for the rest, closed; an error of `first` thrown once the phase is closed.
    void run_phase(int mode, int n_tasks, void (*first)(void*) = nullptr, void* ctx = nullptr);
    void open_phase();
    void close_phase();

    int n_ = 0;
    platform::CpuWait wait_ = platform::CpuWait::None;
    int njobs_ = 0;
    double ms_drain_ = 0.0;
    // ---- EACH ATOMIC GETS ITS OWN CACHE LINE, AND THE PARK LOOP WRITES NOTHING SHARED.
    //
    // Adjacent atomics that workers and the host contend on invalidate each other on every access, and a
    // diagnostic counter the park loop once incremented on every iteration hammered the very line the host
    // writes to publish work.  `alignas(64)` keeps them apart; the park loop only reads `state_` (a worker
    // writes it once to join a phase and once to park again, and `sleepers_` only when it goes to sleep).
    alignas(64) std::atomic<uint32_t> head_{0};
    alignas(64) std::atomic<uint32_t> done_{0};
    /// epoch << 32 | kClosed (bit 31) | parked workers
    alignas(64) std::atomic<uint64_t> state_{0};
    alignas(64) std::atomic<uint32_t> sleepers_{0};
    std::atomic<uint32_t> sleeps_{0};
    alignas(64) std::atomic<bool> stop_{false};
    std::vector<std::thread> threads_;
    // the open phase's tasks: 5 = gate/up row parts, 6 = down row parts, 7 = both (run_fused_native)
    int mode_ = 0;
    ExpertJobMulti* mjobs_ = nullptr;
    int64_t mrows_ = 0;   // rows of the current multi phase across all its experts (n * n_ff, then n * n_embd)
    int mtasks_ = 1;      // equal row ranges the phase is cut into
    struct SplitBufMulti {
        alignas(64) float ff[MAXT][kNativeFF];
        ActQ a2[MAXT];
        alignas(64) uint8_t hq[MAXT][kNativeHBytes];   // native down activations
    };
    const NativeFmt* nfmt_ = nullptr;
    std::vector<SplitBufMulti> split_multi_;
    // run_fused_native state (mode 7): per expert, its gate/up parts done and whether its h is quantized
    struct FusedState {
        alignas(64) std::atomic<int> gu_done{0};
        std::atomic<int> ready{0};
    };
    std::unique_ptr<FusedState[]> fstate_;
    int fn_ = 0, fa_ = 1, fb_ = 1;   // experts, gate/up parts and down parts per expert
    void native_gu_part(int e, int r0, int r1);
    void native_quant_part(int e);
    void native_down_part(int e, int r0, int r1);
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

}   // namespace lamina::kernels::cpu
