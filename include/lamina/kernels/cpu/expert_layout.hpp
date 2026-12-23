// include/lamina/kernels/cpu/expert_layout.hpp - where each routed expert lives in the arena.
//
// The pack computed from a model's GGUF (core::PackImage) keeps each expert's raw GGUF slices, so the blob size and
// the formats change from layer to layer; its expert table says how (expert_layout_of).  Everything
// that touches an expert blob - the arena, the VRAM tier, the prompt path, the CPU pool, the GPU window - takes the
// model's table, which its run reads from the pack (core::ExpertSource::layout() hands it on).
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::kernels::cpu {

struct ExpertLayout {
    int64_t n_layers = 0, n_expert = 0;
    std::vector<NativeFmt> fmt;            ///< per layer
    std::vector<uint64_t> offset, bytes;   ///< per layer: where its n_expert blobs start, bytes per blob
    uint64_t max_blob = 0;                 ///< the largest layer's blob
    uint64_t total = 0;                    ///< every layer's blobs
    /// The Hadamard spec the layout was made with (expert_layout_of's, which its caller keeps while the layout is
    /// used): the layers' sign vectors point into it.  Null: none given.
    const HadamardSpec* hadamard = nullptr;

    uint64_t blob_bytes(int64_t layer) const { return bytes[(size_t) layer]; }
    /// The experts' rotation: that spec, or an empty one (none folded)
    const HadamardSpec& rotation() const {
        static const HadamardSpec none;
        return hadamard != nullptr ? *hadamard : none;
    }
};

/// The CPUID words the ISA levels are read from: leaf 0's EAX (the highest leaf), leaf 1's ECX, leaf 7's EBX and ECX,
/// and XCR0, the register state the OS saves (0 where leaf 1 reports no OSXSAVE)
struct CpuidWords {
    unsigned max_leaf = 0, ecx1 = 0, ebx7 = 0, ecx7 = 0;
    unsigned long long xcr0 = 0;
};
/// What a CPU runs of what the kernels' files are compiled for, the OS's saved state included: `avx2` AVX2 with FMA,
/// F16C, BMI1 and BMI2 (/arch:AVX2 emits BMI instructions, and the portable ggml-cpu takes BMI2); `avx512` that and F,
/// CD, BW, DQ and VL (/arch:AVX512's), VNNI and VBMI (the kernels' intrinsics)
struct IsaLevels {
    bool avx2 = false, avx512 = false;
};
IsaLevels isa_levels_of(const CpuidWords& w);

/// Whether this CPU (and its OS) runs the AVX-512 kernels (isa_levels_of's avx512).  Probed in a file compiled
/// without AVX-512, so asking is safe everywhere; LAMINA_FORCE_AVX2=1 and LAMINA_FORCE_ISA=avx2 answer no (tests: the
/// second also keeps the AVX2 kernels off their AVX-VNNI forms and gathered decode).
bool cpu_avx512_ok();
/// Whether this CPU (and its OS) runs the AVX2 kernels (isa_levels_of's avx2): the floor of every expert kernel
/// (q2_avx2.cpp, iq_avx2.cpp, and ggml-cpu in the portable build).  LAMINA_FORCE_AVX2 does not change it.
bool cpu_avx2_ok();
/// What this build needs of the CPU and this one (with its OS) lacks: "AVX2 (with FMA, F16C, BMI1 and BMI2)"; nullptr
/// when it has it, and on arm64. The CPU's own answer: LAMINA_FORCE_ISA does not cap it. The programs ask it before
/// anything else of theirs runs (src/platform/cpu_floor.cpp).
const char* cpu_floor_missing();
/// LAMINA_IQ256_GATHER, the AVX-2 i-quant kernels' gathered grid decode (iq_avx2.cpp): -1 unset (auto, see
/// cpu_gather_fast_here), 0 the scalar decode on every core, 1 the gathered one on every core.
int iq256_gather_setting();
/// Whether this CPU's performance cores gather the IQ grid entries faster than they assemble them from scalar loads:
/// an Intel CPU with AVX-VNNI, i.e. Alder Lake / Sapphire Rapids or newer, and not one of the E-core-only parts.
/// The older Intel cores gather slowly (Haswell, Broadwell) or under the Downfall (GDS) microcode (Skylake to Tiger
/// Lake), AMD Zen 2/3 gather slowly, and Zen 4/5 run the AVX-512 kernels.  LAMINA_FORCE_ISA=avx2 answers no.
bool cpu_gather_fast();
/// cpu_gather_fast() and the CALLING THREAD runs on a performance core: CPUID 1Ah core type 40h on a hybrid CPU (its
/// E-cores, 20h, gather slower than they assemble).  Probed once per thread: the pool pins each worker to one core.
bool cpu_gather_fast_here();
/// Whether the AVX-2 expert kernels take their AVX-VNNI forms (vpdpwssd / vpdpbusd: Alder Lake, Sapphire Rapids and
/// later, P- and E-cores alike; the same integer sums): cpu_avx2_ok() and CPUID 7.1:EAX[4].  LAMINA_NO_AVXVNNI=1 and
/// LAMINA_FORCE_ISA=avx2 answer no.
bool cpu_avxvnni_ok();
/// Whether a native pack's matrices of this ggml type and input width `n_in` run on Lamina's own Q2_0 kernels
/// (q2_rows_any's AVX-512 and AVX2 rows; the AVX2 rows pair 64-value blocks, so a width that is not a multiple of 128
/// takes ggml-cpu's dot there), up to the H values an ActQ holds.  On arm64 a Q2_0 layer takes ggml-cpu's own Q2_0
/// vec_dot like every other native type.
inline bool q2_native_kernels(int type, int64_t n_in) {
    return type == GgmlType::Q2_0 && n_in <= H && cpu_avx2_ok() && (cpu_avx512_ok() || n_in % (2 * QK) == 0);
}
/// The CPU's brand string (CPUID 0x80000002..4), for messages; "unknown" when it has none.
std::string cpu_name();
/// Q2_0 GGUF rows (`nt` tokens, 1 .. MAXT: check_group) / activation quantizer on the kernels this CPU has.
void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1);
void act_quant_any(const float* x, int n, ActQ& a);

/// The model's routed experts as its GGUF holds them (core::PackImage reads them off the tensor directory): their count
/// and widths, each layer's gate/up and down GGML types and an expert's blob (its three matrices' bytes).
struct ExpertTable {
    struct Layer {
        int gu_type = 0, d_type = 0;
        uint64_t blob = 0;
    };
    int64_t n_expert = 0, n_embd = 0, n_ff = 0;
    std::vector<Layer> layers;
};

/// The layout of `table`'s experts in the arena, each layer's blobs after the layer before's, for a model of
/// `n_layers` (its run's, and core::model_file_problem's check of a file), its layers folded as `hadamard` says (the
/// pack's: kept while `out` is used); false, with the reason, for formats without kernels, a blob its formats do not
/// make, another layer count.
bool expert_layout_of(const ExpertTable& table, int64_t n_layers, const HadamardSpec& hadamard, ExpertLayout& out,
                      std::string& err);

}   // namespace lamina::kernels::cpu
