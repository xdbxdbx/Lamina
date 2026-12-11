// tests/kernels/rope_scaling_test.cpp - rope scaling's host constants (lamina/kernels/rope_scaling.hpp) against the
// build's ggml: no GPU.
//
//   * YaRN's correction dims (kernel_args' corr_low and corr_high) are ggml_rope_yarn_corr_dims' (truncated, as the
//     rope ops take them), bit for bit, over bases, trained contexts and betas; among the bases, ones whose dims lie
//     within float32's rounding of an integer, where float64 floors or ceils a pair off ggml's
#include "lamina/kernels/rope_scaling.hpp"

#include <cstdio>
#include <cstring>

// ggml-impl.h's, exported by ggml-base
extern "C" void ggml_rope_yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow,
                                         bool truncate, float dims[2]);

int main() {
    namespace kn = lamina::kernels;
    constexpr int kRot = 64;
    // the files' 1e7 and other common bases, then bases a dim of float32 lands on an integer at 262,144 cells
    const float bases[] = {1e4f, 5e5f, 1e6f, 1e7f, 13197151.0f, 46581068.0f, 1699887.5f, 96457.53125f, 55845.3203125f};
    const int contexts[] = {4096, 32768, 262144, 1048576};
    const float betas[][2] = {{32.0f, 1.0f}, {16.0f, 2.0f}};
    int fails = 0, n = 0;
    for (const float base : bases)
        for (const int ctx : contexts)
            for (const auto& beta : betas) {
                kn::RopeScaling s;
                s.type = kn::RopeScalingType::YaRN;
                s.factor = 4.0;
                s.ext_factor = 1.0;
                s.freq_base = base;
                s.orig_ctx = ctx;
                s.beta_fast = beta[0];
                s.beta_slow = beta[1];
                const kn::RopeKernelArgs a = s.kernel_args(kRot);
                float want[2];
                ggml_rope_yarn_corr_dims(kRot, ctx, base, beta[0], beta[1], true, want);
                ++n;
                if (std::memcmp(&a.corr_low, &want[0], 4) != 0 || std::memcmp(&a.corr_high, &want[1], 4) != 0) {
                    std::printf("  base %.9g, %d cells, betas %g / %g: %g / %g, ggml's %g / %g  FAIL\n", base, ctx,
                                beta[0], beta[1], a.corr_low, a.corr_high, want[0], want[1]);
                    ++fails;
                }
            }
    std::printf("  YaRN's correction dims as ggml's over %d configurations %s\n", n, fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
