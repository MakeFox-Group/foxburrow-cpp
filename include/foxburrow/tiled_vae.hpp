#pragma once

#include "foxburrow/vae.hpp"
#include "foxburrow/flux_vae.hpp"
#include "foxburrow/qwenimage_vae.hpp"   // Anima (Wan/Qwen 16-ch VAE) tiled decode+encode
#include "foxburrow/flux2_vae.hpp"       // MOSS-Image (FLUX.2 VAE) tiled decode+encode

#include <torch/torch.h>

namespace foxburrow {

// Decode latents through a VAE with optional tiling.
//   z: [B, C, H, W] in latent space (HxW; image is 8x).
//   tile_size: tile edge in latent units. 0 disables tiling (decode whole input).
//   overlap:   latent-unit overlap between adjacent tiles. Linear feather blend.
//
// Always feeds VAE in fp32. Output: [B, 3, 8H, 8W] in [-1, 1] range.
// Callers must apply any VAE-specific latent scaling/shift before calling this.
torch::Tensor tiled_vae_decode(
    AutoencoderKL& vae,
    const torch::Tensor& z,
    int tile_size = 64,
    int overlap   = 8,
    int tile_batch = 1);

torch::Tensor tiled_vae_decode(
    FluxAutoencoderKL& vae,
    const torch::Tensor& z,
    int tile_size = 64,
    int overlap   = 8,
    int tile_batch = 1);

// Anima's Wan/Qwen VAE — 16-channel latent, spatial /8, still-image (T=1). Same
// latent-unit tiling + feather blend as the AutoencoderKL path (the decode core is
// channel-agnostic on its 3-channel RGB output).
torch::Tensor tiled_vae_decode(
    QwenImageVAE& vae,
    const torch::Tensor& z,
    int tile_size = 64,
    int overlap   = 8,
    int tile_batch = 1);

// The FLUX.2 VAE (MOSS-Image) on its 32-channel /8 latent: the caller undoes
// the batch norm and the 2x2 patch first (Flux2VAE::decode's first half), so the
// tiles are the decoder's own input. Tile/overlap in /8 latent units.
torch::Tensor tiled_vae_decode(
    Flux2VAE& vae,
    const torch::Tensor& z32,
    int tile_size = 64,
    int overlap   = 8,
    int tile_batch = 1);

// Encode an image with optional tiling. tile_size is in IMAGE pixels (image
// shape [B, 3, H, W]; output latent [B, 4, H/8, W/8]). Overlap is in image
// pixels as well; the latent-space overlap is overlap/8 (rounded). Returns
// the mean of the posterior (img2img convention). Always feeds VAE in fp32.
//   tile_batch > 1 packs that many tiles into a single VAE forward, trading
//   VRAM for fewer kernel launches / weight re-reads (same idea as decode).
torch::Tensor tiled_vae_encode_mean(
    AutoencoderKL& vae,
    const torch::Tensor& img,
    int tile_size = 512,
    int overlap   = 64,
    int tile_batch = 1);

// Anima's Wan/Qwen VAE encode (16-channel latent mean). tile_size/overlap are LATENT
// units, same contract as the AutoencoderKL overload.
torch::Tensor tiled_vae_encode_mean(
    QwenImageVAE& vae,
    const torch::Tensor& img,
    int tile_size = 64,
    int overlap   = 8,
    int tile_batch = 1);

// The FLUX.2 VAE's encoder mean on the 32-channel /8 latent (before its 2x2
// patch and batch norm, which the caller applies to the whole latent).
torch::Tensor tiled_vae_encode_mean(
    Flux2VAE& vae,
    const torch::Tensor& img,
    int tile_size = 64,
    int overlap   = 8,
    int tile_batch = 1);

}  // namespace foxburrow
