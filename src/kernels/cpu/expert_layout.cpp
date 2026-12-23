// src/kernels/cpu/expert_layout.cpp - the per-layer expert table.  See the header.
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/cpuid.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace lamina::kernels::cpu {

int iq256_gather_setting() {
    static const int s = [] {
        const char* v = std::getenv("LAMINA_IQ256_GATHER");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return s;
}

void refuse_group(int nt, const char* who) {
    std::fprintf(stderr, "lamina: %s given %d tokens (a group takes 1 .. %d)\n", who, nt, MAXT);
    std::abort();
}

namespace {
bool bit(unsigned reg, int n) { return ((reg >> n) & 1u) != 0; }
}   // namespace

IsaLevels isa_levels_of(const CpuidWords& w) {
    IsaLevels l;
    if (w.max_leaf < 7 || !bit(w.ecx1, 27)) return l;   // OSXSAVE: XCR0 says what the OS saves
    // FMA (1:ECX 12), AVX (28), F16C (29), AVX2 (7:EBX 5), BMI1 (3), BMI2 (8); the OS saves the SSE and AVX state
    l.avx2 = bit(w.ecx1, 12) && bit(w.ecx1, 28) && bit(w.ecx1, 29) && bit(w.ebx7, 5) && bit(w.ebx7, 3) &&
             bit(w.ebx7, 8) && (w.xcr0 & 0x6) == 0x6;
    // F (7:EBX 16), DQ (17), CD (28), BW (30), VL (31), VNNI (7:ECX 11), VBMI (1); the OS saves the AVX-512 state
    l.avx512 = l.avx2 && bit(w.ebx7, 16) && bit(w.ebx7, 17) && bit(w.ebx7, 28) && bit(w.ebx7, 30) && bit(w.ebx7, 31) &&
               bit(w.ecx7, 11) && bit(w.ecx7, 1) && (w.xcr0 & 0xE6) == 0xE6;
    return l;
}

#if LAMINA_X86
namespace {
using platform::cpuid_regs;

// LAMINA_FORCE_ISA=avx2 (tests): the engine's own dispatch acts as if this CPU stopped at AVX2 - no AVX-512 kernels,
// no AVX-VNNI forms, no gathered decode.  ggml-cpu is not affected: it runs what the build compiled it for.
bool isa_capped_at_avx2() {
    static const bool capped = [] {
        const char* f = std::getenv("LAMINA_FORCE_ISA");
        if (f == nullptr || f[0] == '\0') return false;
        if (std::strcmp(f, "avx2") == 0) return true;
        std::fprintf(stderr, "lamina: LAMINA_FORCE_ISA=%s is not avx2; ignored\n", f);
        return false;
    }();
    return capped;
}

// XCR0, the register state the OS saves; XGETBV runs only where CPUID 1 reports OSXSAVE
unsigned long long xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long) hi << 32) | lo;
#endif
}

// What this CPU and its OS run, read once: the CPU's own answer, which no switch caps
const IsaLevels& isa_levels() {
    static const IsaLevels levels = [] {
        CpuidWords w;
        unsigned r[4];
        cpuid_regs(0, 0, r);
        w.max_leaf = r[0];
        if (w.max_leaf < 7) return isa_levels_of(w);
        cpuid_regs(1, 0, r);
        w.ecx1 = r[2];
        if (bit(w.ecx1, 27)) w.xcr0 = xcr0();   // OSXSAVE
        cpuid_regs(7, 0, r);
        w.ebx7 = r[1];
        w.ecx7 = r[2];
        return isa_levels_of(w);
    }();
    return levels;
}
}   // namespace

// ---- the AVX-512 probe (#795) ----
//
// expert.cpp and iq_avx512.cpp are compiled for AVX-512, and a TU compiled that way may use AVX-512 in ANY of its
// code.  The code that decides whether this CPU has AVX-512 therefore lives here, in a file compiled for the
// x86-64 baseline.
bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (const char* f = std::getenv("LAMINA_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        return !isa_capped_at_avx2() && isa_levels().avx512;
    }();
    return ok;
}

bool cpu_avx2_ok() { return isa_levels().avx2; }

const char* cpu_floor_missing() { return isa_levels().avx2 ? nullptr : "AVX2 (with FMA, F16C, BMI1 and BMI2)"; }

bool cpu_gather_fast() {
    static const bool ok = [] {
        if (isa_capped_at_avx2()) return false;
        unsigned r[4];
        cpuid_regs(0, 0, r);
        const unsigned max_leaf = r[0];
        if (!(r[1] == 0x756e6547u && r[3] == 0x49656e69u && r[2] == 0x6c65746eu)) return false;   // "GenuineIntel"
        if (max_leaf < 7) return false;
        cpuid_regs(7, 0, r);
        if (r[0] < 1) return false;   // no sub-leaf 1
        cpuid_regs(7, 1, r);
        if (!bit(r[0], 4)) return false;   // AVX-VNNI: Alder Lake, Sapphire Rapids and later
        // The E-core-only parts with AVX-VNNI are not hybrid, so the core type below may not tell them apart: Alder
        // Lake-N / Twin Lake (6/BEh), Grand Ridge (6/B6h), Sierra Forest (6/AFh), Clearwater Forest (6/DDh).
        cpuid_regs(1, 0, r);
        const unsigned family = (r[0] >> 8) & 0xf, model = ((r[0] >> 4) & 0xf) | (((r[0] >> 16) & 0xf) << 4);
        if (family == 6 && (model == 0xBE || model == 0xB6 || model == 0xAF || model == 0xDD)) return false;
        return true;
    }();
    return ok;
}

bool cpu_gather_fast_here() {
    if (!cpu_gather_fast()) return false;
    static const unsigned max_leaf = [] {
        unsigned r[4];
        cpuid_regs(0, 0, r);
        return r[0];
    }();
    static const bool hybrid = [] {
        unsigned r[4];
        cpuid_regs(7, 0, r);
        return bit(r[3], 15);   // hybrid
    }();
    // A CPUID can cost a microsecond under a hypervisor (Windows with VBS), so once per thread.
    thread_local int here = -1;
    if (here < 0) {
        unsigned type = 0;
        if (max_leaf >= 0x1A) {
            unsigned r[4];
            cpuid_regs(0x1A, 0, r);
            type = r[0] >> 24;
        }
        // 40h a performance core, 20h an E-core; no core type is a non-hybrid part (P-cores, see cpu_gather_fast)
        here = type == 0x40 || (type == 0 && !hybrid) ? 1 : 0;
    }
    return here == 1;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (const char* v = std::getenv("LAMINA_NO_AVXVNNI"); v != nullptr && std::atoi(v) != 0) return false;
        if (isa_capped_at_avx2() || !cpu_avx2_ok()) return false;
        unsigned r[4];
        cpuid_regs(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_regs(7, 0, r);
        if (r[0] < 1) return false;   // no sub-leaf 1
        cpuid_regs(7, 1, r);
        return bit(r[0], 4);   // AVX-VNNI; VEX-encoded, so the OS state is AVX's (cpu_avx2_ok)
    }();
    return ok;
}

std::string cpu_name() {
    unsigned r[12] = {};
    cpuid_regs(0x80000000u, 0, r);
    if (r[0] < 0x80000004u) return "unknown";
    for (unsigned i = 0; i < 3; ++i) cpuid_regs(0x80000002u + i, 0, r + 4 * i);
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    check_group(nt, "q2_rows_any");
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if (cpu_avx512_ok()) act_quant(x, n, a);
    else act_quant_avx2(x, n, a);
}
#else
// arm64: none of the x86 kernels exist, so every probe answers no and the experts run on ggml-cpu's dot products
// (native_expert.cpp) or the scalar references (tq_cpu.cpp)
bool cpu_avx512_ok() { return false; }
bool cpu_avx2_ok() { return false; }
const char* cpu_floor_missing() { return nullptr; }
bool cpu_gather_fast() { return false; }
bool cpu_gather_fast_here() { return false; }
bool cpu_avxvnni_ok() { return false; }
std::string cpu_name() { return "unknown"; }
// q2_native_kernels() is false here: a Q2_0 layer runs on ggml-cpu's Q2_0 dot
void q2_rows_any(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void act_quant_any(const float*, int, ActQ&) { std::abort(); }
#endif

bool expert_layout_of(const ExpertTable& table, int64_t n_layers, const HadamardSpec& h, ExpertLayout& L,
                      std::string& err) {
    if ((int64_t) table.layers.size() != n_layers) {
        err = "the pack's experts span " + std::to_string(table.layers.size()) + " layers, the model " +
              std::to_string(n_layers);
        return false;
    }
    L = ExpertLayout{};
    L.n_layers = n_layers;
    L.n_expert = table.n_expert;
    L.hadamard = &h;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, 0);
    L.bytes.assign((size_t) n_layers, 0);
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        const ExpertTable::Layer& e = table.layers[(size_t) l];
        NativeFmt f;
        if (!native_fmt(e.gu_type, e.d_type, table.n_embd, table.n_ff, f, err)) return false;
        if (h.any()) {
            f.had_block = h.block;
            f.had_gu = h.gu(l);
            f.had_d = h.down(l);
            f.gu_signs = f.had_gu ? h.signs_of((int) f.n_embd) : nullptr;
            f.d_signs = f.had_d ? h.signs_of((int) f.n_ff) : nullptr;
        }
        if (f.bytes != e.blob) {
            err = "layer " + std::to_string(l) + "'s experts are " + std::to_string(e.blob) +
                  " B each, but their formats make " + std::to_string(f.bytes);
            return false;
        }
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = at;
        L.bytes[(size_t) l] = e.blob;
        if (e.blob > L.max_blob) L.max_blob = e.blob;
        at += e.blob * (uint64_t) L.n_expert;
    }
    L.total = at;
    return true;
}

}   // namespace lamina::kernels::cpu
