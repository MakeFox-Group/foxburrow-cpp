#pragma once

// The one rotate-half of every split-half rotary embedding (HF `rotate_half`): Qwen3, Qwen3.5, Gemma 3 and 4,
// the H3 text encoder's vision tower.

#include "foxburrow/plan_access.hpp"

#include <ATen/ATen.h>

namespace foxburrow {

// cat([-x2, x1], -1) for the halves x1, x2 of the last dimension (a head's width: a constant of the model).
inline at::Tensor rotate_half(const at::Tensor& x) {
    const auto half = fb::raw_size(x, -1) / 2;
    return at::cat({-x.narrow(-1, half, half), x.narrow(-1, 0, half)}, -1);
}

// x * cos + rotate_half(x) * sin, with cos and sin broadcast to x.
// (each step its own statement: the operands of + are unsequenced, so one expression would leave the allocation
// order to the compiler; callers make cos and sin as named values first, for the same reason)
// x * cos + rotated * sin for an already rotated x (a rotation of its own: Gemma 4 vision's per-axis halves).
inline at::Tensor apply_rotated_rope(const at::Tensor& x, const at::Tensor& rotated, const at::Tensor& cos,
                                     const at::Tensor& sin) {
    const auto straight = x * cos;
    const auto turned = rotated * sin;
    return straight + turned;
}

inline at::Tensor apply_split_half_rope(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin) {
    const auto rotated = rotate_half(x);
    return apply_rotated_rope(x, rotated, cos, sin);
}

}  // namespace foxburrow
