// Byte-faithful port of the BrownianTreeNoiseSampler stack used by
// AUTOMATIC1111 / Forge for DPM++ SDE family samplers (DPM++ 2M SDE,
// DPM++ SDE). Reproduces, at the same user seed:
//
//   modules.sd_samplers_common: BrownianTreeNoiseSampler(x, sigma_min, sigma_max,
//                                                        seed=current_iter_seeds)
//   k_diffusion.sampling.BatchedBrownianTree → torchsde.BrownianTree(entropy=s)
//   torchsde._brownian.derived.BrownianTree(...) → BrownianInterval(halfway_tree=True,
//                                                                   tol=1e-6,
//                                                                   pool_size=24)
//
// The only Gaussian primitive is `torch::randn(size, options.device(dev),
// torch::Generator(dev).manual_seed(int(seed)))`, with `seed` a uint32 from a
// NumPy-compatible `SeedSequence`. That makes the output bit-identical to A1111
// (libtorch CPU/CUDA `randn` IS the same code PyTorch uses).
//
// Public surface:
//   make_brownian_tree_noise_sampler(x, sigma_min, sigma_max, seeds)
//     returns a callable (sigma_a, sigma_b) -> tensor with x's shape/dtype/device.
//
// Everything else (SeedSequence, BrownianInterval, BatchedBrownianTree) is in
// the implementation file — exposed via the `noise_sampler` typedef.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace foxburrow {

// Functor returned by make_brownian_tree_noise_sampler. Called by the SDE
// samplers as `noise(sigma_a, sigma_b)` per step — returns a tensor with the
// same shape / dtype / device as the latent the sampler was built around, with
// the canonical Brownian-tree-bridge increment normalised by sqrt(|s_a − s_b|).
using BrownianNoiseSampler =
    std::function<torch::Tensor(double sigma_a, double sigma_b)>;

// Construct an A1111/Forge-compatible BrownianTreeNoiseSampler. `seeds` is the
// per-batch-image seed list (`p.all_seeds[i]` in A1111); when its length equals
// `x.size(0)` we run one tree per batch element and stack (== A1111's
// `BatchedBrownianTree` batched path), otherwise we run a single tree shared
// across the batch (== the non-batched path). An empty `seeds` falls back to a
// single random 63-bit seed, matching k-diffusion's
// `torch.randint(0, 2**63 - 1, []).item()` default.
//
// `sigma_min` / `sigma_max` should be `sigmas[sigmas > 0].min()` and
// `sigmas.max()` (exactly k-diffusion lines 545 / 617).
BrownianNoiseSampler make_brownian_tree_noise_sampler(
    const torch::Tensor& x,
    double sigma_min, double sigma_max,
    const std::vector<std::int64_t>& seeds);

// Test hook: NumPy-compatible SeedSequence.generate_state(n_words). Exposed
// purely so the byte-equivalence test can compare against the reference
// NumPy output. Not part of the production API.
std::vector<std::uint32_t> seed_sequence_generate_state(
    std::uint64_t entropy,
    const std::vector<std::uint64_t>& spawn_key,
    std::size_t pool_size,
    std::size_t n_words);

}  // namespace foxburrow
