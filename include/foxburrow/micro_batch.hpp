#pragma once

// micro_batch.hpp — denoise micro-batching / fusion (spec §7.10.7, §7.8.6).
//
// All that survives here is the hard ceiling. The rest of this header was a
// SECOND, never-wired implementation of fusion, and one piece of it was an
// active trap:
//
//   * `FusionSignature` compared model payload + dims + steps + sampler and
//     called that "identical signature". The AUTHORITATIVE predicate is
//     generate_params_can_batch() (pipeline.cpp), which additionally requires
//     scheduler, prediction type, zsnr, vae-tiles, the lora stack and the vae
//     override to match — because the batched forward enforces exactly those.
//     Anything wired to FusionSignature would have fused genuinely incompatible
//     jobs into one UNet pass and rendered them with each other's settings: no
//     crash, no log line, wrong images. It had zero users, so it never fired;
//     it was deleted rather than corrected because a duplicate definition of a
//     rule is a defect even when the copy is right. (Same shape as the
//     TailComponent grouping API removed in round 5, whose key disagreed with
//     the one the grouper actually used.)
//
//   * `max_fuse_width` / `Broker::fuse_width` bounded width by
//     free-bytes ÷ per-member-marginal. Also unused: the live coalescer in
//     scheduler_driver.cpp bounds width by the per-GPU `batch_max`, then shrinks
//     to the widest formation that actually PLACES — and FusedGenerateJob's
//     expected_vram_cost is N-wide (weights once + N marginal activations), so
//     the VRAM ledger is what admits a width, not an open-coded division.
//
//   * `Formation` accumulated members against a width bound. Unused; the
//     coalescer builds its groups directly.

#include <cstdint>

namespace foxburrow {

inline constexpr int kMaxFusedWidth = 16;   // code-design MAX_FUSED_WIDTH

}  // namespace foxburrow
