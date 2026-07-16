#pragma once

#include <torch/torch.h>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Primitives shared by every diffusion backbone (SDXL UNet, Cosmos/Anima DiT,
// Z-Image S3 DiT, Flux2 DiT).
// ---------------------------------------------------------------------------

// Canonical sinusoidal timestep embedding.
//
//   freqs = exp(-log(max_period) * arange(half) / half)        , half = dim/2
//   emb   = cat[ cos(t_scaled ⊗ freqs), sin(t_scaled ⊗ freqs) ]
//
// cos FIRST — the OpenAI guided-diffusion / ComfyUI convention every checkpoint in
// this tree was trained against. Do NOT reorder: it silently changes every model's
// conditioning.
//
// `t` is cast to fp32 BEFORE the `time_factor` scale, and the whole sinusoid is
// computed and returned in fp32; callers downcast to the model dtype. This matters:
// bf16 carries ~3 significant digits, so scaling a bf16 timestep by 1000 (Flux2 /
// Z-Image) would quantise adjacent sampling steps onto the SAME embedding.
//
// `time_factor` scales the timestep, not the frequency table. Z-Image and Flux2 pass
// 1000.0 (their models are trained on a [0,1000] range); SDXL and Cosmos/Anima leave
// it at 1.0, where the multiply is skipped entirely.
//
// `cache`: the frequency table depends only on (half, max_period, device) — it is
// invariant across denoise steps and shapes, yet was rebuilt (arange + exp) on every
// call in three of the four backbones this replaces. It is memoised per key; the
// cached tensor is only ever read (the multiply is out-of-place), so sharing is safe.
// time_factor is correctly absent from the key since it scales t, not the freqs.
//
// An odd `dim` is zero-padded to `dim` (the OpenAI convention) rather than throwing.
torch::Tensor sinusoidal_timestep_embedding(const torch::Tensor& t,
                                            int dim,
                                            double max_period = 10000.0,
                                            double time_factor = 1.0,
                                            bool cache = true);

// Affine-free LayerNorm (elementwise_affine=false) over the last dim, eps 1e-6.
//
// Explicit implementation rather than at::layer_norm with an empty weight, so the
// normalisation is unambiguous; the reduction runs in fp32 and the result is cast back
// to x's dtype.
//
// Shared by the Cosmos/Anima DiT and the Z-Image S3 DiT, which had the same maths in two
// spellings (var() vs centered.pow(2).mean()) — identical in exact arithmetic, <=1 ULP
// apart in practice. Flux2 deliberately stays on nn::LayerNorm(affine=false): it is the
// idiomatic library module and converging it would change its reduction for zero benefit
// (these norms have no parameters, so there are no safetensors keys at stake).
torch::Tensor layer_norm_no_affine(const torch::Tensor& x, double eps = 1e-6);

}  // namespace foxburrow
