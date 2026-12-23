// include/lamina/core/card_loader.hpp - the shared loader (gguf_loader.hpp) for the engine paths that place every
// weight on the GPUs of a layer split (Gemma 4, NemoChonk): a matrix's GGUF blocks on the current device, its upload
// queued in that device's list for the load's end; a vector as floats; the bytes placed counted.
#pragma once

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_store.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace lamina::core {

struct CardLoader : GgufLoader {
    std::map<int, std::vector<Upload>> jobs;   ///< each device's uploads to send
    uint64_t bytes = 0;                        ///< the bytes placed so far
    using GgufLoader::GgufLoader;

    static int current_device() {
        int dev = 0;
        LAMINA_CK(cudaGetDevice(&dev));
        return dev;
    }
    /// The matrix's GGUF blocks on the current device (with the arena's zeroed tail), its upload queued
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        const uint8_t* d = device_room(name, jobs[current_device()], &t);
        Mat w = mat_shape(*t);
        w.d = d;
        bytes += lamina::tensor_payload_bytes(*t);
        return w;
    }
    /// The tensor's values as floats on the current device
    const float* vec(const std::string& name) {
        bytes += find(name)->elements() * sizeof(float);
        return f32(name);
    }

private:
    /// Writes expert e's blob: tensor a's part, tensor b's, zeros to the stride (before its callers: they need its
    /// deduced type)
    auto expert_filler(const std::string& a, size_t a_bytes, const std::string& b, size_t b_bytes, size_t stride) {
        return [pa = host(a), pb = host(b), a_bytes, b_bytes, stride](size_t e, uint8_t* blob) {
            std::memcpy(blob, pa + e * a_bytes, a_bytes);
            std::memcpy(blob + a_bytes, pb + e * b_bytes, b_bytes);
            std::memset(blob + a_bytes + b_bytes, 0, stride - a_bytes - b_bytes);
        };
    }

public:
    /// A layer's routed experts as blobs `x.stride` bytes apart, blob e tensor a's e-th `a_bytes` then b's e-th
    /// `b_bytes`, zeros to the stride and kWeightPad zeros after the last (MMQ's k loop reads past its rows): the first
    /// x.on_card uploaded to the current device as they are filled, their bytes counted, the others into `ram`, pinned
    /// and mapped for every card.  x's addresses set; false with why in `err`.
    bool expert_blobs(const std::string& a, size_t a_bytes, const std::string& b, size_t b_bytes, ExpertStore& x,
                      Mapped<uint8_t>& ram, const char* what, std::string& err) {
        const auto fill = expert_filler(a, a_bytes, b, b_bytes, x.stride);
        const size_t held = (size_t) x.on_card, rest = (size_t) x.n - held;
        if (rest > 0) {
            const size_t all = rest * x.stride + lamina::kWeightPad;
            if (!ram.alloc(all, cudaHostAllocMapped | cudaHostAllocPortable)) {
                char text[96];
                std::snprintf(text, sizeof text, "the pinned RAM for a layer's experts (%.2f GiB) was refused",
                              (double) all / (double) lamina::kGiB);
                err = text;
                return false;
            }
            for (size_t e = 0; e < rest; ++e) fill(held + e, ram.h + e * x.stride);
            x.ram = ram.d;
            x.ram_h = ram.h;
        }
        return held == 0 || (x.card = blobs_on_card(held, x.stride, fill, what, err)) != nullptr;
    }
    /// The experts `which` alone, in their order, as expert_blobs lays them out, on the current device: their address,
    /// null with why in `err`
    uint8_t* expert_share(const std::string& a, size_t a_bytes, const std::string& b, size_t b_bytes, size_t stride,
                          const std::vector<int32_t>& which, const char* what, std::string& err) {
        const auto fill = expert_filler(a, a_bytes, b, b_bytes, stride);
        return blobs_on_card(
            which.size(), stride, [&](size_t i, uint8_t* blob) { fill((size_t) which[i], blob); }, what, err);
    }
    /// The queued uploads sent, each device's from it (the current one current again after); false with why in `err`
    bool send(const char* what, std::string& err) {
        const int here = current_device();
        bool ok = true;
        for (auto& [dev, list] : jobs) {
            LAMINA_CK(cudaSetDevice(dev));
            ok = ok && upload_parallel(list, what, err);
        }
        jobs.clear();
        LAMINA_CK(cudaSetDevice(here));
        return ok;
    }

private:
    /// `n` blobs, blob i written by fill(i, blob), on the current device: their address, null with why in `err`
    template <class Fill>
    uint8_t* blobs_on_card(size_t n, size_t stride, const Fill& fill, const char* what, std::string& err) {
        uint8_t* const d = arena.take((uint64_t) (n * stride + lamina::kWeightPad));
        LAMINA_CK(cudaMemset(d + n * stride, 0, lamina::kWeightPad));
        bytes += (uint64_t) (n * stride);
        const bool ok = upload_filled(
            d, n, stride,
            [&](size_t i, uint8_t* stage, std::string&) {
                fill(i, stage);
                return true;
            },
            what, err);
        return ok ? d : nullptr;
    }
};

}   // namespace lamina::core
