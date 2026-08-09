#include "foxburrow/cost_model.hpp"


namespace foxburrow {

// ============================================================================
// Helpers
// ============================================================================

std::size_t scalar_type_size(c10::ScalarType dtype) {
    switch (dtype) {
        case c10::ScalarType::Float:    return 4;
        case c10::ScalarType::Half:     return 2;
        case c10::ScalarType::BFloat16: return 2;
        case c10::ScalarType::Double:   return 8;
        case c10::ScalarType::Int:      return 4;
        case c10::ScalarType::Long:     return 8;
        case c10::ScalarType::Short:    return 2;
        case c10::ScalarType::Byte:     return 1;
        case c10::ScalarType::Char:     return 1;
        case c10::ScalarType::Bool:     return 1;
        default:                        return 2;  // fp16 / bf16 default
    }
}

// ============================================================================
// Formulas
//
// Each formula is intentionally pessimistic (overshoots actual peak by
// ~1.5-2x) so a never-before-seen (op, shape) tuple does not OOM. After
// the first run, StagePeakMeter records the true peak and the formula's
// pessimism is replaced by reality for that tuple.
// ============================================================================

namespace cost_formulas {

std::size_t sdxl_unet_activation_bytes(int batch, int height, int width,
                                       c10::ScalarType dtype, bool hires) {
    // Linear-in-pixels with a per-pixel constant (vram_coeff::kSdxlUnetSeedBpp,
    // ≈2.6 GiB at 1024² fp16). Pessimistic on purpose — this is the
    // first-run reservation SEED; the measured max supersedes it via ratchet.
    // bf16/fp16 same size; fp32 doubles.
    std::size_t bytes_per_pixel =
        static_cast<std::size_t>(vram_coeff::kSdxlUnetSeedBpp);
    if (scalar_type_size(dtype) == 4) bytes_per_pixel *= 2;
    std::size_t pixels = static_cast<std::size_t>(batch)
                       * static_cast<std::size_t>(height)
                       * static_cast<std::size_t>(width);
    std::size_t base = pixels * bytes_per_pixel;
    // Hires: larger spatial extent + bigger keep-alive of skip connections.
    if (hires) base = (base * 3) / 2;
    return base;
}

std::size_t sdxl_vae_decode_activation_bytes(
    int latent_h, int latent_w, int tile_size, int tile_batch,
    c10::ScalarType dtype) {
    // VAE decode upsamples 8x. Empirical 1024² output (latent 128²) full-tile
    // peak ≈ 700 MiB fp16. That's ~700 bytes per output pixel for the full
    // image. Tile-batched, scale by tile_batch.
    int effective_tile = std::min(tile_size, std::max(latent_h, latent_w));
    if (effective_tile <= 0) effective_tile = std::max(latent_h, latent_w);
    std::size_t output_pixels = static_cast<std::size_t>(effective_tile) * 8
                              * static_cast<std::size_t>(effective_tile) * 8;
    std::size_t bytes_per_output_pixel =
        static_cast<std::size_t>(vram_coeff::kSdxlVaeDecodeSeedBpp);
    if (scalar_type_size(dtype) == 4) bytes_per_output_pixel *= 2;
    std::size_t batch = (tile_batch <= 0 ? 1 : static_cast<std::size_t>(tile_batch));
    return output_pixels * bytes_per_output_pixel * batch;
}

std::size_t ltx_vae_decode_activation_bytes(
    int px_frames, int latent_h, int latent_w, c10::ScalarType dtype) {
    // Peak scales with the decoded volume: output frames x output area. The
    // spatial scale is 32 (LtxVideoVAEImpl::kSpatialScale) -- not hardcoded 8
    // like SDXL, which is why this needs its own formula rather than reusing
    // the image path.
    constexpr std::size_t kScale = 32;
    if (px_frames <= 0 || latent_h <= 0 || latent_w <= 0) return 0;
    const std::size_t out_px = static_cast<std::size_t>(px_frames)
                             * static_cast<std::size_t>(latent_h) * kScale
                             * static_cast<std::size_t>(latent_w) * kScale;
    std::size_t bpp = static_cast<std::size_t>(vram_coeff::kLtxVaeDecodeSeedBpp);
    if (scalar_type_size(dtype) == 4) bpp *= 2;
    return out_px * bpp;
}

std::size_t clip_text_encode_activation_bytes(int batch, int seq,
                                              c10::ScalarType dtype,
                                              bool is_clip_g) {
    // CLIP-L: 12 layers × 768 channels × seq tokens × bf16. CLIP-G: 32 ×
    // 1280. Plus attention KV (heads × seq² for self-attention, but
    // flash-attention skips materialising it; assume flash-attention).
    int channels = is_clip_g ? 1280 : 768;
    int layers   = is_clip_g ? 32   : 12;
    std::size_t bytes_per_value = scalar_type_size(dtype);
    std::size_t base = static_cast<std::size_t>(batch)
                     * static_cast<std::size_t>(seq)
                     * static_cast<std::size_t>(channels)
                     * static_cast<std::size_t>(layers)
                     * bytes_per_value;
    // 2x for residual stream + workspace headroom
    return base * 2;
}

}  // namespace cost_formulas

}  // namespace foxburrow
