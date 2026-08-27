#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <unordered_set>

namespace foxburrow {

class Gpu;   // admission/eviction is reached through the card, not the ledger

struct EsrganTiledResult {
    torch::Tensor img01;        // upscaled, clamped to [0,1], on `dev`
    int           tile_size = 0;  // the tile size actually used (auto-picked unless overridden)
};

// The ESRGAN tile-select + OOM-recovered forward core, shared by every caller
// (SDXL hires, Anima hires, and the standalone upscale op). It is ONLY the core:
//
//     pick tile → RrdbnetTiledOptions → (rrdbnet_tiled_forward(...).clamp(0,1))()
//
// Everything policy-shaped stays with the caller ON PURPOSE, because the three
// callers genuinely disagree and those differences are deliberate:
//   * budget   — SDXL reads available_bytes()/cudaMemGetInfo*0.85 directly and does NOT
//                evict; Anima uses (avail+evictable)*0.90 behind a reserve_aux RAII hold.
//                Pass a RESOLVED budget (not a callback) so the caller keeps that hold
//                alive across the forward.
//   * keep     — SDXL keeps every resident family=="sdxl" component so a backstop OOM
//                evicts only stale models, never the components its hires denoise still
//                needs; the others keep nothing but the upscaler.
//   * channels_last — SDXL passes true, Anima leaves it FALSE, the upscale op takes it
//                from request params. There is deliberately NO default here: defaulting
//                it (either way) would silently flip a caller.
//
// `keep` is copied and the upscaler's own registry token is added, so the weights can
// never be evicted out from under the forward. `reg` may be null / `dev` non-CUDA, in
// which case the forward runs without OOM recovery (same as every caller did inline).
// `self_pin`: the caller's OWN pin on slot.registry_token, if it holds one
// (upscale op and Anima do; SDXL hires does not). The output sanity check
// must release it before retiring a corrupt copy — CardResidency::forget()
// declines while pins > 0, so retiring under the caller's own pin was a
// guaranteed no-op and the "copy evicted" claim in the throw was false.
EsrganTiledResult esrgan_tiled_upscale(torch::Device dev,
                                       Gpu* card,
                                       const UpscalerSlot& slot,
                                       RRDBNet& net,
                                       const torch::Tensor& img01,
                                       const std::unordered_set<TenantId>& keep,
                                       std::size_t budget,
                                       int tile_batch,
                                       int tile_pad,
                                       bool channels_last,
                                       int tile_size_override = 0,
                                       TenancyPins* self_pin = nullptr);

}  // namespace foxburrow
