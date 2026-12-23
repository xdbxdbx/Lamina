// src/program/device_owners.hpp - what Flash-Next's engine holds outside its objects, each given back when its owner
// ends, on every return: the vision path's position tables, the elastic K/V's ranges (a device allocation and a
// stream: core/cuda_owners.hpp's).  The engine may run in the server's process (lamina), which starts it again after
// an unload.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/kernels/mrope.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace lamina::program {

/// The vision path's position table (kernels/mrope.hpp: a cell's (t, h, w), which every rope kernel of the GPU reads)
/// on each GPU that runs the model's layers: the main GPU's, then --prompt-split's later stages'.  At the owner's end
/// each GPU's table is unset, then freed there.  The current device stays, through every call.
class MropeTables {
public:
    MropeTables() = default;
    MropeTables(const MropeTables&) = delete;
    MropeTables& operator=(const MropeTables&) = delete;
    ~MropeTables() {
        for (const Table& t : tables_) {
            const lamina::core::OnDevice scope(t.dev);
            lamina::kernels::mrope_table_set(nullptr);
        }
    }
    /// `host` (3 positions a cell) copied to a table on `dev`, set as that GPU's; false when the GPU or the VRAM for it
    /// cannot be had (nothing held then, no CUDA error left).
    bool add(int dev, const std::vector<int32_t>& host) {
        const size_t bytes = host.size() * sizeof(int32_t);
        const lamina::core::OnDevice scope(dev);
        Table t{{}, dev};
        if (!scope.ok || !t.table.alloc(bytes) ||
            cudaMemcpy(t.table, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        lamina::kernels::mrope_table_set(t.table.as<int32_t>());
        tables_.push_back(std::move(t));
        return true;
    }
    /// No table: the run has no vision path.
    bool empty() const { return tables_.empty(); }
    /// Whether `dev` holds one.
    bool on(int dev) const {
        for (const Table& t : tables_)
            if (t.dev == dev) return true;
        return false;
    }
    /// `host` into every GPU's table (but `skip`'s), landed when it returns: a pageable copy may return before its
    /// DMA lands, and the rope kernels read the table from non-blocking streams.
    bool upload(const std::vector<int32_t>& host, int skip = -1) const {
        const size_t bytes = host.size() * sizeof(int32_t);
        bool ok = true;
        for (const Table& t : tables_) {
            if (!ok) break;
            if (t.dev == skip) continue;
            const lamina::core::OnDevice scope(t.dev);
            ok = cudaMemcpy(t.table, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaDeviceSynchronize() == cudaSuccess;
        }
        return ok;
    }

private:
    struct Table {
        lamina::core::DeviceBuffer table;   // int32_t
        int dev = -1;
    };
    std::vector<Table> tables_;   // the main GPU's first
};

/// The elastic K/V's ranges (the session's and the drafter's, core/layer.hpp's qsa_kv_elastic_*), unmapped and freed
/// at the owner's end.
struct ElasticKvPools {
    ElasticKvPools() = default;
    ElasticKvPools(const ElasticKvPools&) = delete;
    ElasticKvPools& operator=(const ElasticKvPools&) = delete;
    ~ElasticKvPools() { lamina::core::qsa_kv_elastic_release(); }
};

}   // namespace lamina::program
