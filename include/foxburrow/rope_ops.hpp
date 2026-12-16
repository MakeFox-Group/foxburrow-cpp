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
// (the rotation is made first, as every copy this replaced did: the allocation order is fixed, not the
// compiler's order of evaluating the two products)
inline at::Tensor apply_split_half_rope(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin) {
    const auto rotated = rotate_half(x);
    return x * cos + rotated * sin;
}

}  // namespace foxburrow
