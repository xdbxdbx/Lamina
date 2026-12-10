// include/lamina/kernels/s2_expert_grouped.hpp - routed experts on the GPU, grouped, from Q2_0 blobs (cpu/expert.hpp's
// layout): the draft layer's experts where its file holds them in that layout (core/mtp.cpp).
//
// The hits are grouped into one launch per projection, not launches per expert, and the hit list is passed as data
// (a device-side count over the maximum grid), so one captured graph serves any routing: gate and up for every hit in
// one launch, SwiGLU with the intermediate's Q8_0 in one (two with LAMINA_S2_SWIGLU_Q8=0), down in one.
#pragma once

#include "lamina/core/geometry.hpp"

#include <cstdint>

namespace lamina::kernels {

/// Bytes of caller-owned scratch `moe_grouped_s2` needs for `n_hits` experts.
///
/// Three regions, in this order and each from a 16-byte boundary, an entry's rows in the groups' order: the gate/up
/// activations (`n_hits x 2 x FF` floats: every entry's gate, then every entry's up), the quantized intermediate
/// (`n_hits x (FF/32) x 34` bytes) and its fp32 scales (`n_hits x (FF/32)`).  Carved from the caller's arena rather
/// than allocated - the token path allocates nothing, and a `cudaMalloc` is illegal during stream capture; this is
/// called from both.
uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_ff);

/// Routed experts GROUPED.  Group g's blob is at device address grp_ptr[g] (a VRAM slot, or a mapped
/// host blob the kernel reads over PCIe); its entries are [grp_start[g], grp_start[g+1]) with ent_tok (the token
/// whose activation row of x_q8_0/x_scales it reads) and ent_dst (its row of `out`).  Each row of a blob is read
/// once for all of its entries.  Counts are read from device memory; an entry's result does not depend on its group.
/// x_q8_0 and x_scales as quantize_q8_0_scaled writes them (the kernels multiply by the fp32 scales; null scales are
/// refused).  x_q8_0 and scratch 4-byte aligned, every blob 8-byte aligned (the activations are read as aligned
/// words, the codes as uint2); unaligned activations or scratch are refused.
/// Flash-Next's widths alone (n_embd 2560, n_ff 640): another `shape` (core::kCompiledShapes) is refused.
/// A refusal throws std::invalid_argument.
void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream,
                    int shape = lamina::core::kShapeFlashNext);
/// One Q2_0 expert's GGUF blocks -> its blob, the layout `moe_grouped_s2` reads (cpu/expert.hpp; tools/mtp_rt.py's
/// blob_of).  `gu`: 2*FF rows of H/64 blocks, the gate's rows then the up's; `dn`: H rows of FF/64 blocks; a block is
/// its fp16 scale and 16 bytes of codes.  The blob interleaves the gate/up rows (2r = gate r, 2r + 1 = up r) and keeps
/// every row's codes in one plane, its scales in another: [gate/up codes | down codes | gate/up scales | down scales].
void q2_blob(const uint8_t* gu, const uint8_t* dn, uint8_t* blob);
/// The groups for `moe_grouped_s2` when every expert id is resident at base + id * blob (the MTP
/// layer's 512 experts): counts[0] groups, counts[1] entries; entry dst = routing index, tok = index / k_per_tok.
void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream);

}   // namespace lamina::kernels
