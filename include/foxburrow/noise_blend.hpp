#pragma once

// Variation-seed noise blend, A1111/Forge compatible.
//
// Mirrors stable-diffusion-webui-forge `modules/rng.py` ImageRNG + slerp:
// generate the main noise from `seed`, optionally a second noise from
// `subseed`, and spherically interpolate between them by `subseed_strength`.
// Shape-agnostic — works for SDXL ([1,4,H,W]), Z-Image ([1,16,H,W]),
// Flux2 ([1, L, C]) and anything else.
//
// Behavior matches A1111 bit-for-bit: same seed + zero subseed_strength
// produces identical noise to a single-seed build; the slerp formula and
// its (intentionally asymmetric) colinear-fallback branch are copied
// from forge so reproducing a prompt+seed+subseed combination across
// implementations gives the same image.

#include "foxburrow/plan_dim.hpp"

#include <c10/core/Device.h>
#include <c10/util/ArrayRef.h>
#include <torch/torch.h>

#include <cstdint>

namespace foxburrow {

// Returns a per-device generator seeded with `seed`. Concurrency-safe —
// each call returns a fresh independent generator (does NOT touch the
// global manual_seed state).
at::Generator make_job_generator(c10::Device device, uint64_t seed);

// Spherical interpolation between two noise tensors. Verbatim port of
// forge's slerp; dim=2 corresponds to forge's dim=1 on a 3-D [C,H,W]
// noise tensor (we use 4-D [B,C,H,W] internally).
torch::Tensor slerp_noise(float val,
                          const torch::Tensor& low,
                          const torch::Tensor& high);

// Build initial noise of `shape` at `device`. The primary draw is taken
// from `gen` (which IS ADVANCED — important: many callers reuse `gen`
// for ancestral noise inside the sampler loop, and the old per-call
// `torch::randn(shape, gen, opts)` advanced its Philox state; mismatching
// that produces correlated noise streams and visible artifacts in regions
// where the prompt is weak). The subseed branch uses its OWN per-device
// generator so it's independent of `gen`.
//
//   subseed_strength = 0      → noise from `gen` only (single randn,
//                                advances gen, no subnoise allocated).
//                                `subseed` is ignored.
//   subseed_strength > 0      → blend in noise from `subseed`'s generator.
//                                `subseed` can be ANY int (incl. negative —
//                                bot's GetRandomInt32() returns signed
//                                int32 and 50% of those are negative).
// `shape` as Dims: formulas inside a plan trace (a latent sized by the job's symbols).
torch::Tensor build_init_noise_for(at::Generator&   gen,
                                   int64_t          subseed,
                                   float            subseed_strength,
                                   const plan::Shape& shape,
                                   c10::Device      device);

}  // namespace foxburrow
