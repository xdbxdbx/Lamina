// lamina/platform/cpu_wait.hpp - a core's low-power waits: MONITORX / MWAITX (AMD) and UMONITOR / UMWAIT (Intel's
// WAITPKG), user-mode instructions that rest the core until a store to a watched cache line, an interrupt or a timer.
#pragma once

#include "lamina/platform/cpu_arch.hpp"

#include <cstdint>
#if LAMINA_X86 && defined(_MSC_VER)
#include <intrin.h>
#elif LAMINA_X86
#include <x86intrin.h>
#endif

namespace lamina::platform {

/// Which of them this CPU has: MWAITX (CPUID 8000_0001h ECX[29]) unless LAMINA_NO_MWAITX=1, else UMWAIT (CPUID 7h
/// ECX[5]) unless LAMINA_NO_UMWAIT=1, else none (arm64 too).
enum class CpuWait { None, Mwaitx, Umwait };
CpuWait cpu_wait();

namespace detail {
// MSVC takes the intrinsics; GCC and clang, clang-cl too (_MSC_VER, but its intrinsics want a non-const pointer and a
// function of their target), the instructions' bytes.
#if LAMINA_X86
#if defined(_MSC_VER) && !defined(__clang__)
#define LAMINA_WAIT_INTRINSICS 1
#else
#define LAMINA_WAIT_INTRINSICS 0
#endif
inline void monitorx(const void* word) {
#if LAMINA_WAIT_INTRINSICS
    _mm_monitorx(word, 0, 0);
#else
    __asm__ volatile(".byte 0x0f, 0x01, 0xfa" : : "a"(word), "c"(0u), "d"(0u));
#endif
}
// in C1, the timer on (ECX bit 1: EBX holds its ticks)
inline void mwaitx(uint32_t ticks) {
#if LAMINA_WAIT_INTRINSICS
    _mm_mwaitx(2, 0, ticks);
#else
    __asm__ volatile(".byte 0x0f, 0x01, 0xfb" : : "a"(0u), "b"(ticks), "c"(2u));
#endif
}
inline void umonitor(const void* word) {
#if LAMINA_WAIT_INTRINSICS
    _umonitor(const_cast<void*>(word));
#else
    __asm__ volatile(".byte 0xf3, 0x0f, 0xae, 0xf0" : : "a"(word));   // umonitor %rax
#endif
}
// in C0.1 (the lighter state, the quicker wake: control bit 0), until the deadline or the OS's limit
// (IA32_UMWAIT_CONTROL) at the latest
inline void umwait(uint64_t deadline) {
#if LAMINA_WAIT_INTRINSICS
    (void) _umwait(1, deadline);
#else
    __asm__ volatile(".byte 0xf2, 0x0f, 0xae, 0xf1"   // umwait %ecx, the deadline in edx:eax
                     :
                     : "c"(1u), "a"((uint32_t) deadline), "d"((uint32_t) (deadline >> 32))
                     : "cc");
#endif
}
#undef LAMINA_WAIT_INTRINSICS
#endif
}   // namespace detail

/// The time stamp counter (0 on arm64)
inline uint64_t tsc() {
#if LAMINA_X86
    return __rdtsc();
#else
    return 0;
#endif
}

/// One wait in `kind` (not None) of `ticks` TSC ticks at most, ended by a store to `word`'s cache line; `still()`,
/// asked once the line is watched, false where the store has come already: no wait then.
template <class Still> void cpu_wait_on(CpuWait kind, const void* word, uint32_t ticks, Still still) {
#if LAMINA_X86
    if (kind == CpuWait::Mwaitx) {
        detail::monitorx(word);
        if (still()) detail::mwaitx(ticks);
    } else {
        detail::umonitor(word);
        if (still()) detail::umwait(tsc() + ticks);
    }
#else
    (void) kind, (void) word, (void) ticks, (void) still;
#endif
}

}   // namespace lamina::platform
