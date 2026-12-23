// src/platform/cpu_wait.cpp - see include/lamina/platform/cpu_wait.hpp.
#include "lamina/platform/cpu_wait.hpp"

#include "lamina/platform/cpuid.hpp"

#include <cstdlib>

namespace lamina::platform {

#if LAMINA_X86
namespace {

bool switched_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}

/// CPUID `leaf`'s ECX bit `n`, false where the CPU's leaves of that kind (from `base` on) end before it
bool ecx_bit(unsigned base, unsigned leaf, int n) {
    unsigned r[4];
    cpuid_regs(base, 0, r);
    if (r[0] < leaf) return false;
    cpuid_regs(leaf, 0, r);
    return ((r[2] >> n) & 1u) != 0;
}

}   // namespace

CpuWait cpu_wait() {
    static const CpuWait kind = [] {
        if (!switched_off("LAMINA_NO_MWAITX") && ecx_bit(0x80000000u, 0x80000001u, 29)) return CpuWait::Mwaitx;
        if (!switched_off("LAMINA_NO_UMWAIT") && ecx_bit(0, 7, 5)) return CpuWait::Umwait;
        return CpuWait::None;
    }();
    return kind;
}
#else
CpuWait cpu_wait() { return CpuWait::None; }
#endif

}   // namespace lamina::platform
