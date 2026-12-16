#pragma once
// SageAttention3 (thu-ml, Apache-2.0) -- microscaling FP4 attention on
// Blackwell's fp4 tensor cores, vendored from sageattention3_blackwell at
// their repo HEAD (2026-08). The kernels are unmodified except for guarding
// out the pybind module and mha_fwd honouring its output argument (reserved
// and ignored upstream); the orchestration below re-implements their
// api.py preprocess (K mean-centering, 128-pad, per-128-group Q smoothing,
// the delta_s correction) in C++/CUDA.
//
// Numerics: FP4 attention is MORE aggressive than the sm89 int8 path; the
// authors' lossless recipe is hybrid -- keep int8 attention for the first
// and last denoise steps, FP4 for the rest. The H3 wiring does exactly that
// (see minimax_h3_dit.cpp), gated by [minimax_h3] sage3 in the tuning ini.

#include "foxburrow/plan_dim.hpp"
#include <torch/torch.h>

namespace foxburrow::sage3 {

// True iff the device can run the fp4 attention kernel (sm120/sm121).
bool available(torch::Device device);

// q, k, v: [B, H, L, D] (D <= 128, bf16 or f16). Returns [B, H, L, D] in the
// input dtype. Not causal (H3 is bidirectional).
torch::Tensor attention(const torch::Tensor& q, const torch::Tensor& k,
                        const torch::Tensor& v);

// The same attention for inputs the caller hands over, with nothing copied
// (ComfyUI's attention takes single-owner inputs the same way). q, k, v:
// contiguous [B, H, L, D] with L a multiple of 128; the first `tokens` rows
// are the sequence and the rest are zero. All three are modified in place and
// RESET: Q and V once quantised, K at the end. Returns [B, H, L, D]; rows from
// `tokens` on mean nothing.
torch::Tensor attention_owned(torch::Tensor& q, torch::Tensor& k,
                              torch::Tensor& v, const plan::Dim& tokens);

}  // namespace foxburrow::sage3
