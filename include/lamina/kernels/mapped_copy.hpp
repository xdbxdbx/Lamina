// include/lamina/kernels/mapped_copy.hpp - copies between mapped pinned host memory and device memory made by
// kernels, so a handoff stays on the compute queue: a memcpy node is a copy-engine operation, which WDDM submits
// separately (it measured 67 flushes per token).
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// Copies `words` 4-byte words from MAPPED pinned host memory (`src` is its device pointer) into device memory, or from
/// device memory into mapped memory: copy_from_mapped_multi's one copy.
void copy_from_mapped(void* dst, const void* src, int64_t words, void* stream);

/// The doorbell's payload and its ring in ONE kernel.  Copies `x` (n floats), `ids` and `weights`
/// (k each) into the mapped host regions, fences, and increments the mapped sequence number - replacing three
/// device-to-host memcpy nodes (copy-engine operations in the middle of the layer chain) and the ring kernel.
/// verify_parity's reference for verify_router, which publishes inside its own kernel.
void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream);

/// Up to 8 copies from (or into) mapped host memory in one launch, `words` 4-byte words each: 16 bytes a load over the
/// whole float4s where both ends are 16-byte aligned, the rest (all of an unaligned copy) a word a thread, the copies
/// over up to 64 blocks each (a mapped read is a PCIe round trip: a thread's reads one after another cost one each).
/// Graph-capturable.
struct MappedCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    int64_t words = 0;
};
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream);

}   // namespace lamina::kernels
