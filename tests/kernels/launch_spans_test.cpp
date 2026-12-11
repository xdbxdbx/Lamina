// tests/kernels/launch_spans_test.cpp - the wrappers' buffer checks (lamina/kernels/launch.hpp): span_ok takes a
// non-null span at its alignment that ends within the address space, spans_overlap counts a shared byte alone (touching
// ends, empty spans and either order: apart), with spans at the address space's top.  No GPU.
#include "lamina/kernels/launch.hpp"

#include <cstdint>
#include <cstdio>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

const void* at(uintptr_t x) { return reinterpret_cast<const void*>(x); }

}   // namespace

int main() {
    using lamina::kernels::Span;
    using lamina::kernels::span_ok;
    using lamina::kernels::spans_overlap;
    std::printf("launch_spans_test\n");
    constexpr uintptr_t kBase = 0x10000, kTop = UINTPTR_MAX - 15;   // kTop: 16 bytes below the end, 16-byte aligned
    check(span_ok({at(kBase), 64}) && span_ok({at(kBase), 0}), "an aligned span, an empty one");
    check(!span_ok({nullptr, 0}) && !span_ok({nullptr, 4}), "null refused, empty or not");
    check(!span_ok({at(kBase + 2), 8}) && span_ok({at(kBase + 2), 8, 2}), "the alignment the kernels read at");
    check(span_ok({at(kTop), 15, 16}) && !span_ok({at(kTop), 16, 16}), "a span past the address space's end refused");
    for (const bool swap : {false, true}) {
        auto both = [&](Span a, Span b) { return swap ? spans_overlap(b, a) : spans_overlap(a, b); };
        check(both({at(kBase), 64}, {at(kBase + 63), 1}) && both({at(kBase), 64}, {at(kBase + 8), 8}) &&
                  both({at(kBase), 64}, {at(kBase), 64}),
              swap ? "a shared byte, contained, the same span (swapped)" : "a shared byte, contained, the same span");
        check(!both({at(kBase), 64}, {at(kBase + 64), 64}),
              swap ? "touching ends apart (swapped)" : "touching ends apart");
        check(!both({at(kBase), 64}, {at(kBase + 8), 0}) && !both({at(kBase), 0}, {at(kBase), 64}),
              swap ? "an empty span overlaps nothing, inside or at the start (swapped)"
                   : "an empty span overlaps nothing, inside or at the start");
        check(both({at(kTop), 15}, {at(kTop + 14), 1}) && !both({at(kTop), 8}, {at(kTop + 8), 7}),
              swap ? "spans at the address space's top (swapped)" : "spans at the address space's top");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
