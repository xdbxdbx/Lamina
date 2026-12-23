// include/lamina/kernels/expert_act.hpp - a routed expert's activation of its gate and up rows, as the GPU's layouts
// (iq_kernels.hpp's NativeExpertLayout) and the CPU's formats (cpu/native_expert.hpp's NativeFmt) name it.
#pragma once

#include <cstdint>

namespace lamina::kernels {

enum class ExpertAct : int32_t {
    swiglu,    ///< silu(g) * u (Hy4-flash's clamped: swiglu_limit)
    inkling,   ///< Inkling 2's: beta tanh(g / beta) sigmoid(g) * lbeta tanh(u / lbeta)
    gelu,      ///< Gemma 4's: ggml's tanh GELU of g, times u
    relu2,     ///< NemoChonk's: relu(c tanh(u / c))^2 of the up rows alone, c the layout's act_beta; its blob has no
               ///< gate rows ([up | down]: ungated_layout, ungated_fmt)
};

}   // namespace lamina::kernels
