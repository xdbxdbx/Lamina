// lamina/platform/cpuid.hpp - CPUID's registers (EAX, EBX, ECX, EDX) of a leaf, on x86-64 alone.
#pragma once

#include "lamina/platform/cpu_arch.hpp"

#if LAMINA_X86
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace lamina::platform {

inline void cpuid_regs(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

}   // namespace lamina::platform
#endif
