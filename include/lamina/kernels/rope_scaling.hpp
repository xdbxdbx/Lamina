// include/lamina/kernels/rope_scaling.hpp - rope scaling: extending the context past the trained one.
//
// WHAT IT IS.  The model's RoPE is trained over `orig_ctx` positions (the file's context length unless
// --yarn-orig-ctx names another).  Scaling re-uses positions past that by rescaling the rotation angles; the
// Flash-Next path's command line sets it (it reads no `rope.scaling` keys).  Three types, the llama.cpp set:
//
//   none    freq_scale 1, no correction                      - the unscaled rotation, exactly
//   linear  Position Interpolation: angles shrunk by 1/factor - every position fits again, all
//           frequencies compressed uniformly
//   yarn    YaRN: high-frequency pairs keep their trained angles (extrapolate), low-frequency
//           pairs are interpolated, and the pairs in between blend - plus a magnitude correction
//           `mscale` that keeps the attention temperature where training put it
//
// THE MATH IS GGML'S, TRANSCRIBED, NOT RE-DERIVED.  ggml (ggml.c, ggml-cuda/rope.cu; transcribed at llama.cpp
// 3cf03257, the same in the build's ggml, which truncates the correction dims by default as that commit always did)
// is the numerical contract (the same standing `native_rope.cu` declares): ramp, correction dims, the
// interpolation mix and the mscale formula below are line-for-line that source, with the MIT
// attribution at each helper.  The one deliberate deviation is bookkeeping: ggml's device kernel
// speaks in even dim indices (`i0`) and halves them inside the ramp, while every Lamina rope kernel
// speaks in PAIR indices - so `rope_yarn_ramp` here takes the pair index and compares it against
// `corr_dims` directly.  Same numbers, one less division per call site.
//
// HOW IT REACHES THE ROPE.  Every rope kernel takes the resolved constants as kernel arguments
// (`RopeKernelArgs`, through `rope_scaled_angle`), in an instance of its own: the unscaled kernels carry no scaling.
//
// **A RUN'S CONSTANTS, SET BEFORE CAPTURE.**  A CUDA graph bakes kernel ARGUMENTS at capture
// time, so the scaling must be fixed before `session_init` captures the layers - which is exactly
// the constraint the per-token positions already respect by living in device memory (the window's staging).
// `rope_scaling_set()` is called at each run's start (lamina's server runs one model after another in its process),
// after CLI and GGUF defaults meet, before any of the run's graphs exist and with no kernel of an earlier run in
// flight.  There is deliberately no way to change it within a run: the K already in the cache is stored POST-RoPE,
// so a change would mix two scalings in one cache.
#pragma once

#include "lamina/kernels/hd.hpp"

#include <cmath>

namespace lamina::kernels {

enum class RopeScalingType { None, Linear, YaRN };

/// The float32 constants the rope kernels take: the angle's step `theta_scale` and `rope_scaled_angle`'s arguments.
/// Those default to the identity: freq_scale 1, no correction, magnitude 1 - with them the helper computes
/// `cosf(theta) * 1.0f` on `1.0f * theta`, which is the unscaled `cosf(theta)` bit for bit.
struct RopeKernelArgs {
    float theta_scale = 0.0f;   ///< freq_base^(-2 / n_rot): pair i turns by position * theta_scale^i
    float freq_scale = 1.0f;
    float corr_low = 0.0f;
    float corr_high = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
};

/// The Flash-Next path's rope configuration, as its command line resolves it (--rope-scaling and its knobs).
///
/// Default-constructed: no scaling (freq_scale 1, mscale 1, no correction).
struct RopeScaling {
    RopeScalingType type = RopeScalingType::None;
    double freq_base = 1e7;     ///< `--rope-freq-base`, else the file's rope.freq_base
    double factor = 1.0;        ///< `--rope-scale`: how far past the trained context the run goes
    double freq_scale_in = 0;   ///< `--rope-freq-scale`: the raw ggml knob; 0 = 1/factor
    double orig_ctx = 262144;   ///< `--yarn-orig-ctx`: the context the model was trained over (core::kTrainedContext)
    double ext_factor = 0;      ///< `--yarn-ext-factor`: correction depth; 0 = off, 1 = full YaRN
    double attn_factor = 1.0;   ///< `--yarn-attn-factor`: extra magnitude scale (ggml's attn_factor)
    double beta_fast = 32.0;    ///< `--yarn-beta-fast`
    double beta_slow = 1.0;     ///< `--yarn-beta-slow`

    /// The angle shrink.  ggml's `freq_scale`: 1 means "the trained angles", 1/factor squeezes
    /// `factor` positions into the trained range.
    double freq_scale() const {
        if (type == RopeScalingType::None) return 1.0;
        return freq_scale_in > 0 ? freq_scale_in : 1.0 / factor;
    }

    /// The magnitude correction.  ggml's `rope_yarn` multiplies cos and sin by this; the log term
    /// rides on `ext_factor != 0` (not on the type), exactly as that source has it.  With the
    /// default knobs YaRN factor F gives `1 + 0.1*ln(F)` - YaRN's temperature correction.
    double mscale() const {
        if (ext_factor == 0) return attn_factor;
        return attn_factor * (1.0 + 0.1 * std::log(1.0 / freq_scale()));
    }

    /// The correction window, in PAIR indices: below `out[0]` pairs extrapolate (keep the trained
    /// angles), above `out[1]` they interpolate, in between they blend.  Transcribed from ggml's
    /// `ggml_rope_yarn_corr_dims` in its float32 (see the derivation comment at `rope_yarn_corr_dim` below).
    void corr_dims(int n_rot, float out[2]) const {
        const float start = std::floor(rope_yarn_corr_dim(n_rot, (int) orig_ctx, (float) beta_fast, (float) freq_base));
        const float end = std::ceil(rope_yarn_corr_dim(n_rot, (int) orig_ctx, (float) beta_slow, (float) freq_base));
        out[0] = start < 0 ? 0 : start;
        out[1] = end > (float) (n_rot - 1) ? (float) (n_rot - 1) : end;
    }

    /// The rope kernels' constants: theta_scale in the host's float powf, as ggml computes it before its kernels'
    /// powf; `none` the identity scaling WHATEVER the other knobs hold, so an unscaled run computes the unscaled
    /// rotation exactly.  Linear/YaRN: ggml's `rope_yarn` arguments (`attn_factor` is the raw knob; the helper
    /// applies the log term when correcting).
    RopeKernelArgs kernel_args(int n_rot) const {
        RopeKernelArgs a;
        a.theta_scale = std::pow((float) freq_base, -2.0f / (float) n_rot);
        if (type == RopeScalingType::None) return a;
        float cd[2];
        corr_dims(n_rot, cd);
        a.freq_scale = (float) freq_scale();
        a.corr_low = cd[0];
        a.corr_high = cd[1];
        a.ext_factor = (float) ext_factor;
        a.attn_factor = (float) attn_factor;
        return a;
    }

private:
    /// ggml/src/ggml.c: "Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)`
    /// for x, we get `corr_dim(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`".
    /// float32 as ggml's: a dim within float32's rounding of an integer floors or ceils to ggml's pair (in float64,
    /// base 13,197,151 over 262,144 cells puts the low bound at 13, ggml's at 14).
    static float rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
        return (float) n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) /
               (2.0f * std::log(base));
    }
};

/// The ramp between extrapolation (1) and interpolation (0).
///
/// ggml/src/ggml-cuda/rope.cu `rope_yarn_ramp`: `1 - clamp(y, 0, 1)` with
/// `y = (i0 / 2 - low) / max(0.001, high - low)`.  ggml passes the even dim index `i0`; this takes
/// the pair index (ggml's `i0/2`) so Lamina's pair-indexed kernels don't re-derive the mapping.  The
/// 0.001 floor on the denominator is ggml's, kept verbatim: `corr_dims` can produce low == high.
LAMINA_HD inline float rope_yarn_ramp(float low, float high, int pair) {
    const float y = ((float) pair - low) / (high - low > 0.001f ? high - low : 0.001f);
    const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    return 1.0f - clamped;
}

/// The scaled angle for one pair, float32, the rope kernels' contract (pinned ggml arithmetic).
///
/// Takes `theta_extrap` - the position times that pair's trained `inv_freq` - and returns the angle
/// to take cos/sin of, with ggml's mscale already folded in.  `mscale_in` must be `attn_factor`
/// (ggml's kernels receive the raw knob and apply the log term here, where it is per-pair constant;
/// this helper keeps that shape so the native path reads against ggml line by line).
LAMINA_HD inline void rope_scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high,
                                        float ext_factor, float mscale_in, int pair, float& cos_out, float& sin_out) {
    // The interpolation, always applied; the correction mixed in on top (ggml-cuda/rope.cu rope_yarn).
    float theta = freq_scale * theta_extrap;
    float mscale = mscale_in;
    if (ext_factor != 0.0f) {
        const float ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        // "Get n-d magnitude scaling corrected for interpolation" - the log term only when correcting.
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_out = cosf(theta) * mscale;
    sin_out = sinf(theta) * mscale;
}

/// The ONE validity rule for a resolved configuration, shared by the engine's startup check and every rotation
/// site that takes the struct, so a bad knob cannot pass one site and trip (or silently NaN) another.  Returns
/// nullptr when the configuration is usable, else what is wrong.  Every value is tested with `std::isfinite`
/// FIRST: a NaN passes every `<`/`<=` range comparison, which is how a `--rope-scale nan` would otherwise slip
/// through.  `none` passes with any knob values - the knobs are inert there (the resolution resets them).
inline const char* rope_scaling_invalid(const RopeScaling& s) {
    if (!std::isfinite(s.freq_base) || s.freq_base <= 1.0) return "the frequency base must be a finite value above 1";
    if (s.type == RopeScalingType::None) return nullptr;
    if (!std::isfinite(s.factor) || s.factor < 1.0) return "the scaling factor must be a finite value >= 1";
    if (!std::isfinite(s.freq_scale_in) || s.freq_scale_in < 0.0)
        return "the frequency scale must be finite and positive (0 = 1/factor)";
    const double fs = s.freq_scale();
    if (!std::isfinite(fs) || fs <= 0.0) return "the resolved frequency scale must be a finite positive value";
    if (!std::isfinite(s.orig_ctx) || s.orig_ctx < 1.0) return "the original (trained) context must be finite and > 0";
    if (!std::isfinite(s.ext_factor) || s.ext_factor < 0.0) return "the YaRN ext factor must be finite and >= 0";
    if (!std::isfinite(s.attn_factor) || s.attn_factor <= 0.0) return "the attention factor must be finite and > 0";
    if (!std::isfinite(s.beta_fast) || s.beta_fast <= 0.0 || !std::isfinite(s.beta_slow) || s.beta_slow <= 0.0)
        return "the YaRN betas must be finite and > 0";
    if (!std::isfinite(s.mscale()) || s.mscale() <= 0.0)
        return "the resolved magnitude correction must be finite and > 0";
    return nullptr;
}

/// The running engine's rope configuration.  Set at each run's start, after the CLI and the model file
/// have agreed on the values and BEFORE `session_init` (which captures the graphs); read it when launching
/// the rope kernels.  Plain storage, no atomics: one writer on the starting thread, every reader after it.
void rope_scaling_set(const RopeScaling& scaling);
const RopeScaling& rope_scaling();

}   // namespace lamina::kernels
