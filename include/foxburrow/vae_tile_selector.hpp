#pragma once

// VRAM-aware tile-size selector for SDXL VAE decode + encode.
//
// Picks the (tile_size, tile_batch) tuple that maximizes wall-clock
// throughput given current free VRAM and the cost of evicting other
// resident components.
//
// The trade-off:
//   • Bigger tiles  → fewer kernel launches → faster, but more peak VRAM
//   • Smaller tiles → more launches → slower, but always fits
//   • Eviction      → frees VRAM for bigger tile, but pays reload cost
//                     on the NEXT request that needs the evicted component
//
// Picks the option whose total wall-time (this request + amortized
// reload-on-next) is minimum. Resident-component reload costs are
// estimated from bytes / PCIe-Gen3 ceiling + a fixed dispatch latency,
// or overridden via the empirical table baked in at module init.
//
// Caller flow:
//   auto choice = pick_vae_tile_decode(reg, free_vram, out_h, out_w,
//                                       requested_tile_batch,
//                                       /*active_tokens=*/{vae_token});
//   for (auto t : choice.components_to_evict) reg.unload(t);
//   tiled_vae_decode(vae, z, choice.tile_size, overlap, choice.tile_batch);

#include "foxburrow/cost_model.hpp"   // vram_coeff::* (the ONE coefficient home)
#include "foxburrow/gpu.hpp"          // Gpu (pulls ledger::Token with it)

#include <cstddef>
#include <unordered_set>
#include <vector>

namespace foxburrow {

struct VAETileChoice {
    // tile_size in LATENT units (0 = full-image decode, no tiling).
    int tile_size = 0;
    int tile_batch = 1;

    // Components the caller should unload before running the decode.
    // Pre-eviction here is preferable to reactive eviction during the
    // decode (which can't free in-flight conv activations).
    std::vector<ledger::Token> components_to_evict;

    // Diagnostic: predicted peak bytes for the chosen (tile_size,tile_batch).
    // Mostly for logging.
    std::size_t predicted_peak_bytes = 0;

    // Diagnostic: predicted decode time in ms for the chosen choice.
    double      predicted_decode_ms = 0.0;
};

// Pick tile_size+tile_batch for a VAE DECODE at the given output
// resolution. The chosen `tile_size` is guaranteed to fit in
// `free_vram + bytes_freed_by_eviction(components_to_evict)`.
//
// `requested_tile_batch` is the user's preferred batch (e.g. from
// foxburrow.ini's vae_tile_batch per-card setting). The selector may
// reduce it if even tile_batch=K won't fit.
//
// `active_tokens` is the set of currently-resident components that
// MUST stay loaded (e.g. the VAE itself when it's already on the
// target device). The selector won't propose evicting them.
VAETileChoice pick_vae_tile_decode(
    const Gpu&          card,
    std::size_t         free_vram,
    int                 output_h,
    int                 output_w,
    int                 requested_tile_batch,
    const std::unordered_set<ledger::Token>& active_tokens,
    int                 max_tile_latent = 128,     // latent cap (128 = 1024 px)
    bool                allow_whole_frame = true,  // false ⇒ never untiled (encode safety)
    // Per-tile-pixel decode cost. Defaults to the SDXL-calibrated figure, which
    // is what every caller used to get implicitly — including Anima, whose own
    // reservation twelve lines later charges 2048 B/px for the SAME tile. The
    // selector was therefore sizing against a budget ~1.9x looser than the one
    // admission would then enforce. A caller whose VAE is not SDXL's must pass
    // its own coefficient so the two agree.
    double              bytes_per_tile_px = vram_coeff::kSdxlVaeDecodeTilePxBpp);

// Encode variant — input resolution is the IMAGE size, output is latent.
// VAE encoder has different per-pixel memory profile than decoder
// (encoder is ~30% lighter at peak because the deep layers are at the
// smaller latent resolution, not the image resolution).
VAETileChoice pick_vae_tile_encode(
    const Gpu&          card,
    std::size_t         free_vram,
    int                 input_h,
    int                 input_w,
    int                 requested_tile_batch,
    const std::unordered_set<ledger::Token>& active_tokens,
    int                 max_tile_latent = 128,     // latent cap (128 = 1024 px)
    bool                allow_whole_frame = true); // false ⇒ never untiled (encode safety)

}  // namespace foxburrow
