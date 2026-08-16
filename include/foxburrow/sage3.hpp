#pragma once
// SageAttention3 (thu-ml, Apache-2.0) -- microscaling FP4 attention on
// Blackwell's fp4 tensor cores, vendored from sageattention3_blackwell at
// their repo HEAD (2026-08). The kernels are unmodified except for guarding
// out the pybind module; the orchestration below re-implements their
// api.py preprocess (K mean-centering, 128-pad, per-128-group Q smoothing,
// the delta_s correction) in C++/CUDA.
//
// Numerics: FP4 attention is MORE aggressive than the sm89 int8 path; the
// authors' lossless recipe is hybrid -- keep int8 attention for the first
// and last denoise steps, FP4 for the rest. The H3 wiring does exactly that
// (see minimax_h3_dit.cpp), gated by [minimax_h3] sage3 in the tuning ini.

#include <torch/torch.h>

namespace foxburrow::sage3 {

// True iff the device can run the fp4 attention kernel (sm120/sm121).
bool available(torch::Device device);

// q, k, v: [B, H, L, D] (D <= 128, bf16 or f16). Returns [B, H, L, D] in the
// input dtype. Not causal (H3 is bidirectional).
torch::Tensor attention(const torch::Tensor& q, const torch::Tensor& k,
                        const torch::Tensor& v);

}  // namespace foxburrow::sage3
