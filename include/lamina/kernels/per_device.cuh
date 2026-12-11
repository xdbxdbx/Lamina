// include/lamina/kernels/per_device.cuh - what the kernels' host code keeps for each CUDA device: the current
// device's entry of a table, a value each device computes once, its compute capability and multiprocessors, a kernel's
// shared memory opted in once a device.
#pragma once

#include "lamina/kernels/launch.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace lamina::kernels {

/// The current device's ordinal as a per-device table's index: past kMaxDevices refused, a runtime that names none an
/// error (both under `what`)
inline int table_device(const char* what) {
    int dev = -1;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) {
        (void) cudaGetLastError();
        cuda_failed("%s: the current device: %s", what, cudaGetErrorString(e));
    }
    if (dev < 0 || dev >= kMaxDevices) refuse("%s: device %d (the tables take %d)", what, dev, kMaxDevices);
    return dev;
}

/// A value each device computes once (a capability read, an attribute set), for any host thread: two may compute a
/// device's first value at once, which agree.  T{} marks an entry not yet computed: a `compute` that returns it (a
/// failed query) runs again the next time.
template <class T> class PerDevice {
public:
    /// The current device's value; compute(device) the first time
    template <class F> T get(const char* what, F&& compute) {
        const int dev = table_device(what);
        T v = of_[dev].load(std::memory_order_acquire);
        if (v == T{}) {
            v = compute(dev);
            of_[dev].store(v, std::memory_order_release);
        }
        return v;
    }

private:
    std::atomic<T> of_[kMaxDevices] = {};
};

/// Compute capabilities as device_cc gives them, where a kernel's tuning takes its own: the RTX 30s', the RTX 50s'
constexpr int kCcRtx30 = 86, kCcRtx50 = 120;
/// The current device's compute capability as 10 major + minor, read once a device (a failure thrown under `what`)
inline int device_cc(const char* what) {
    static PerDevice<int16_t> of_device;
    return of_device.get(what, [what](int dev) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            cuda_failed("%s: the card's compute capability", what);
        }
        return (int16_t) (10 * major + minor);
    });
}

/// The current device's multiprocessors, read once a device (a failure thrown under `what`)
inline int device_sms(const char* what) {
    static PerDevice<int16_t> of_device;
    return of_device.get(what, [what](int dev) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            cuda_failed("%s: the card's multiprocessors", what);
        }
        return (int16_t) sms;
    });
}

/// A kernel's dynamic shared memory past the default limit, opted in once a device (a function attribute, not a
/// stream operation: a capture may be under way), a failure thrown under `what`.  One a kernel instance.
class SmemOnce {
public:
    template <class K> void operator()(K* kernel, int bytes, const char* what) {
        (void) done_.get(what, [&](int) {
            if (const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                e != cudaSuccess) {
                (void) cudaGetLastError();   // (reported here, not by the next launch's check)
                cuda_failed("%s: a kernel's %d bytes of shared memory: %s", what, bytes, cudaGetErrorString(e));
            }
            return true;
        });
    }

private:
    PerDevice<bool> done_;
};

}   // namespace lamina::kernels
