// include/lamina/kernels/launch.hpp - launch limits and errors the kernels' host code shares.
#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#if defined(__GNUC__)
#define LAMINA_PRINTF_LIKE(fmt, args) __attribute__((format(printf, fmt, args)))
#else
#define LAMINA_PRINTF_LIKE(fmt, args)
#endif

namespace lamina::kernels {

inline constexpr int kMaxGridYZ = 65535;   ///< a grid's y and z extent at most (CUDA's limit)
inline constexpr int kMaxDevices = 64;     ///< the per-device tables' size: the device ordinals they take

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
template <int LO, class F, int... I> bool with_count(int n, F& f, std::integer_sequence<int, I...>) {
    return ((n == LO + I && (f(std::integral_constant<int, LO + I>{}), true)) || ...);
}
}   // namespace launch_detail

/// f(std::integral_constant<int, N>{}) at N = n, for kernels compiled for each count from LO to HI (a window's tokens,
/// a block's warps): false, nothing called, for another n
template <int LO, int HI, class F> bool with_count(int n, F&& f) {
    static_assert(LO <= HI, "with_count: an empty range");
    return launch_detail::with_count<LO>(n, f, std::make_integer_sequence<int, HI - LO + 1>{});
}

[[noreturn]] inline void refuse(const char* fmt, ...) LAMINA_PRINTF_LIKE(1, 2);
[[noreturn]] inline void cuda_failed(const char* fmt, ...) LAMINA_PRINTF_LIKE(1, 2);

/// A caller's buffer as a wrapper checks it: its first byte, its length and the alignment its kernels read it at
struct Span {
    const void* p;
    size_t bytes;
    size_t align = 4;
};
/// Non-null, aligned, and its end within the address space
inline bool span_ok(Span s) {
    const auto x = reinterpret_cast<uintptr_t>(s.p);
    return s.p != nullptr && x % s.align == 0 && s.bytes <= UINTPTR_MAX - x;
}
/// Whether two spans share a byte (an empty span shares none)
inline bool spans_overlap(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return a.bytes != 0 && b.bytes != 0 && (x <= y ? y - x < a.bytes : x - y < b.bytes);
}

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
