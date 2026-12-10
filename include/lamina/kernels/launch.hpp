// include/lamina/kernels/launch.hpp - launch limits and errors the kernels' host code shares.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <stdexcept>
#include <string>

#if defined(__GNUC__)
#define LAMINA_PRINTF_LIKE(fmt, args) __attribute__((format(printf, fmt, args)))
#else
#define LAMINA_PRINTF_LIKE(fmt, args)
#endif

namespace lamina::kernels {

inline constexpr int kMaxGridYZ = 65535;   ///< a grid's y and z extent at most (CUDA's limit)
inline constexpr int kMaxDevices = 64;     ///< the per-device tables' size: the device ordinals they take
static_assert((kMaxDevices & (kMaxDevices - 1)) == 0, "a table's index may be masked");

// A wrapper's error is thrown to its caller, never the process's end (lamina's server runs the engine on a thread of
// its own, and an error ends that engine alone): an argument it refuses as std::invalid_argument, before it launches
// anything, and a CUDA error (a launch's, which cudaGetLastError takes off the thread) as std::runtime_error.  The
// message in printf's form.  A wrapper checks after its launches and never clears the thread's error before them: an
// error an earlier unchecked call left is thrown under the next wrapper's name rather than lost.
namespace launch_detail {
inline std::string vformat(const char* fmt, va_list ap) {
    va_list again;
    va_copy(again, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, again);
    va_end(again);
    std::string s(n > 0 ? (size_t) n : 0, '\0');
    if (n > 0) std::vsnprintf(s.data(), (size_t) n + 1, fmt, ap);
    return s;
}
}   // namespace launch_detail

[[noreturn]] inline void refuse(const char* fmt, ...) LAMINA_PRINTF_LIKE(1, 2);
[[noreturn]] inline void cuda_failed(const char* fmt, ...) LAMINA_PRINTF_LIKE(1, 2);

/// An argument the wrapper refuses: std::invalid_argument
[[noreturn]] inline void refuse(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::string what = launch_detail::vformat(fmt, ap);
    va_end(ap);
    throw std::invalid_argument(what);
}
/// A CUDA error: std::runtime_error
[[noreturn]] inline void cuda_failed(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::string what = launch_detail::vformat(fmt, ap);
    va_end(ap);
    throw std::runtime_error(what);
}

}   // namespace lamina::kernels
