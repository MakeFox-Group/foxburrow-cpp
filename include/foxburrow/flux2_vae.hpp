#pragma once

// foxburrow::Flux2VAE — Black Forest Labs FLUX.2 autoencoder, in the
// **diffusers** key naming convention (matches Comfy-Org/flux2-klein-9b's
// split_files/vae/flux2-vae.safetensors).
//
// Pipeline (encode):    img[B,3,H,W]
//   → encoder        → [B, 64, H/8, W/8]            (moments)
//   → quant_conv 1x1 → [B, 64, ...]
//   → take mean      → [B, 32, ...]
//   → pixel-shuffle  → [B, 128, H/16, W/16]         (2×2 patch)
//   → bn.normalize   → z [B, 128, H/16, W/16]
//
// Pipeline (decode):    z[B, 128, H/16, W/16]
//   → bn.inv_normalize
//   → pixel-unshuffle → [B, 32, H/8, W/8]
//   → post_quant_conv → [B, 32, ...]
//   → decoder         → img[B, 3, H, W]
//
// Effective downsample factor: 16× in image space (8× from convs +
// 2× from the patch shuffle). DiT consumes the 128-channel z directly
// (Klein9B's in_channels = 128 = z_channels(32) × patch(2×2)).
//
// All weights are stored fp32 in the file. Norms use eps=1e-6 (decoder)
// and eps=1e-4 (the post-shuffle BatchNorm), momentum=0.1, affine=false.

#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <vector>

namespace foxburrow {

// ---------------------------------------------------------------------------
// ResnetBlock2D — diffusers naming:
//   norm1 → conv1 → norm2 → conv2  with optional conv_shortcut on the residual
// ---------------------------------------------------------------------------
struct Flux2VAEResnetImpl : torch::nn::Cloneable<Flux2VAEResnetImpl> {
    Flux2VAEResnetImpl(int in_ch, int out_ch)
        : in_ch_(in_ch), out_ch_(out_ch) { Flux2VAEResnetImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::GroupNorm norm1{nullptr};
    foxburrow::nn::Conv2d    conv1{nullptr};
    foxburrow::nn::GroupNorm norm2{nullptr};
    foxburrow::nn::Conv2d    conv2{nullptr};
    foxburrow::nn::Conv2d    conv_shortcut{nullptr};   // null when in==out
    int in_ch_, out_ch_;
};
TORCH_MODULE(Flux2VAEResnet);

// ---------------------------------------------------------------------------
// AttentionBlock (diffusers style, Linear-based instead of Conv1x1).
// Submodules: group_norm + to_q + to_k + to_v + to_out.0 (Linear w/ bias).
// to_out is a Sequential whose only param is index 0 (the Linear); the
// reference includes a Dropout at index 1 with no weights.
// ---------------------------------------------------------------------------
struct Flux2VAEAttentionImpl : torch::nn::Cloneable<Flux2VAEAttentionImpl> {
    Flux2VAEAttentionImpl(int channels)
        : channels_(channels) { Flux2VAEAttentionImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::GroupNorm group_norm{nullptr};
    foxburrow::nn::Linear    to_q{nullptr};
    foxburrow::nn::Linear    to_k{nullptr};
    foxburrow::nn::Linear    to_v{nullptr};
    torch::nn::ModuleList    to_out{nullptr};   // [Linear at index 0]
    int channels_;
};
TORCH_MODULE(Flux2VAEAttention);

// ---------------------------------------------------------------------------
// MidBlock2D — diffusers: resnets[0] → attentions[0] → resnets[1].
// ---------------------------------------------------------------------------
struct Flux2VAEMidBlockImpl : torch::nn::Cloneable<Flux2VAEMidBlockImpl> {
    Flux2VAEMidBlockImpl(int channels)
        : channels_(channels) { Flux2VAEMidBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList resnets{nullptr};
    torch::nn::ModuleList attentions{nullptr};
    int channels_;
};
TORCH_MODULE(Flux2VAEMidBlock);

// ---------------------------------------------------------------------------
// DownBlock2D — N resnets (typically 2) + optional downsampler.
// down_blocks.0..3 in the file. resnets count per block = num_res_blocks.
// downsamplers.0.conv is a stride-2 conv3x3 (no bias=false: it has bias).
// ---------------------------------------------------------------------------
struct Flux2VAEDownBlockImpl : torch::nn::Cloneable<Flux2VAEDownBlockImpl> {
    Flux2VAEDownBlockImpl(int in_ch, int out_ch, int num_resnets, bool with_downsample)
        : in_ch_(in_ch), out_ch_(out_ch),
          num_resnets_(num_resnets), with_downsample_(with_downsample)
    {
        Flux2VAEDownBlockImpl::reset();
    }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList resnets{nullptr};
    torch::nn::ModuleList downsamplers{nullptr};   // null when !with_downsample_
    int in_ch_, out_ch_, num_resnets_;
    bool with_downsample_;
};
TORCH_MODULE(Flux2VAEDownBlock);

// ---------------------------------------------------------------------------
// UpBlock2D — N resnets (typically 3) + optional upsampler.
// up_blocks.0..3. upsamplers.0.conv is conv3x3 applied after nearest-2×
// interpolation.
// ---------------------------------------------------------------------------
struct Flux2VAEUpBlockImpl : torch::nn::Cloneable<Flux2VAEUpBlockImpl> {
    Flux2VAEUpBlockImpl(int in_ch, int out_ch, int num_resnets, bool with_upsample)
        : in_ch_(in_ch), out_ch_(out_ch),
          num_resnets_(num_resnets), with_upsample_(with_upsample)
    {
        Flux2VAEUpBlockImpl::reset();
    }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList resnets{nullptr};
    torch::nn::ModuleList upsamplers{nullptr};   // null when !with_upsample_
    int in_ch_, out_ch_, num_resnets_;
    bool with_upsample_;
};
TORCH_MODULE(Flux2VAEUpBlock);

// ---------------------------------------------------------------------------
// Flux2VAE — full encoder + decoder + bn + quant convs.
//
// Channel layout (diffusers ch_mult = [1, 2, 4, 4], ch=128, num_res_blocks=2):
//   encoder: 3 → 128 → down0(128→128, ds) → down1(128→256, ds)
//                    → down2(256→512, ds) → down3(512→512, no ds)
//                    → mid(512) → conv_norm_out(GN512) → conv_out(512→64)
//   decoder: 32 → conv_in(32→512) → mid(512)
//                    → up0(512→512, us) → up1(512→512, us)
//                    → up2(512→256, us) → up3(256→128, no us)
//                    → conv_norm_out(GN128) → conv_out(128→3)
// ---------------------------------------------------------------------------
// Tiny submodule for the post-pixel-shuffle BatchNorm's running stats.
// register_parameter / register_buffer at the parent disallow names with
// dots; the file has keys `bn.running_mean` / `bn.running_var`, so we
// stash a submodule named "bn" with bare-name buffers.
struct Flux2VAEBnImpl : torch::nn::Cloneable<Flux2VAEBnImpl> {
    Flux2VAEBnImpl(int channels) : channels_(channels) {
        Flux2VAEBnImpl::reset();
    }
    void reset() override {
        // construction_empty: shape-only (Meta) inside a shape-construction
        // scope, as every other layer of the module, so a metadata replay can
        // build the VAE without host storage.
        running_mean = register_parameter("running_mean",
            nn::construction_empty({channels_}), /*requires_grad=*/false);
        running_var  = register_parameter("running_var",
            nn::construction_empty({channels_}), /*requires_grad=*/false);
    }
    torch::Tensor running_mean;
    torch::Tensor running_var;
    int channels_;
};
TORCH_MODULE(Flux2VAEBn);

// ---------------------------------------------------------------------------
// Encoder + Decoder are full submodules so the safetensors keys
// `encoder.conv_in.weight` / `decoder.up_blocks.0...` land via the
// standard recursive named_parameters() walk. Torch refuses dots in
// register_module() names, so the indirection is unavoidable.
// ---------------------------------------------------------------------------
struct Flux2VAEEncoderImpl : torch::nn::Cloneable<Flux2VAEEncoderImpl> {
    Flux2VAEEncoderImpl(int ch, std::vector<int> ch_mult, int num_res_blocks,
                        int z_channels)
        : ch_(ch), ch_mult_(std::move(ch_mult)),
          num_res_blocks_(num_res_blocks), z_channels_(z_channels)
    { Flux2VAEEncoderImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    // forward's result (up to rounding) with only about two full activations
    // alive at once: layer by layer, convolutions in row strips, GroupNorms
    // with whole-tensor statistics (row_streaming.hpp). No tile seams.
    torch::Tensor forward_streamed(const torch::Tensor& x);

    foxburrow::nn::Conv2d    conv_in{nullptr};
    torch::nn::ModuleList    down_blocks{nullptr};
    Flux2VAEMidBlock         mid_block{nullptr};
    foxburrow::nn::GroupNorm conv_norm_out{nullptr};
    foxburrow::nn::Conv2d    conv_out{nullptr};

    // Declaration order matches the constructor's init list so
    // -Wreorder stays clean.
    int                      ch_;
    std::vector<int>         ch_mult_;
    int                      num_res_blocks_;
    int                      z_channels_;
};
TORCH_MODULE(Flux2VAEEncoder);

struct Flux2VAEDecoderImpl : torch::nn::Cloneable<Flux2VAEDecoderImpl> {
    Flux2VAEDecoderImpl(int ch, std::vector<int> ch_mult, int num_res_blocks,
                        int z_channels)
        : ch_(ch), ch_mult_(std::move(ch_mult)),
          num_res_blocks_(num_res_blocks), z_channels_(z_channels)
    { Flux2VAEDecoderImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& z);
    // As the encoder's forward_streamed: forward's result, streamed.
    torch::Tensor forward_streamed(const torch::Tensor& z);

    foxburrow::nn::Conv2d    conv_in{nullptr};
    Flux2VAEMidBlock         mid_block{nullptr};
    torch::nn::ModuleList    up_blocks{nullptr};
    foxburrow::nn::GroupNorm conv_norm_out{nullptr};
    foxburrow::nn::Conv2d    conv_out{nullptr};

    // Declaration order matches the constructor's init list so
    // -Wreorder stays clean.
    int                      ch_;
    std::vector<int>         ch_mult_;
    int                      num_res_blocks_;
    int                      z_channels_;
};
TORCH_MODULE(Flux2VAEDecoder);

struct Flux2VAEImpl : torch::nn::Cloneable<Flux2VAEImpl> {
    Flux2VAEImpl() { Flux2VAEImpl::reset(); }
    void reset() override;

    // Pre-loaded image [B, 3, H, W] in [-1, 1] → latent z [B, 128, H/16, W/16].
    torch::Tensor encode(const torch::Tensor& x);

    // Latent z [B, 128, H/16, W/16] → image [B, 3, H, W] in [-1, 1].
    torch::Tensor decode(const torch::Tensor& z);
    // decode()'s first half: the batch norm undone and the 2x2 patch unshuffled, [B,128,h,w] → the decoder's own
    // [B,32,2h,2w] latent, which a tiled decode (tiled_vae_decode(Flux2VAE&)) tiles. In z's dtype.
    torch::Tensor decoder_latent(const torch::Tensor& z);
    // encode()'s last half: the encoder's [B,32,H/8,W/8] mean latent patched 2x2 and batch-normalised, → the
    // [B,128,H/16,W/16] latent. In the latent's dtype.
    torch::Tensor patched_latent(const torch::Tensor& mean);

    Flux2VAEBn                 bn{nullptr};
    static constexpr double    bn_eps = 1e-4;
    foxburrow::nn::Conv2d      post_quant_conv{nullptr};   // 32 → 32, 1×1
    foxburrow::nn::Conv2d      quant_conv{nullptr};        // 64 → 64, 1×1
    Flux2VAEEncoder            encoder{nullptr};
    Flux2VAEDecoder            decoder{nullptr};
};
TORCH_MODULE(Flux2VAE);

// The FLUX.2 VAE's 2x2 patch: [B,32,2h,2w] (the decoder's latent) <-> [B,128,h,w] (the patched latent).
torch::Tensor flux2_patch(const torch::Tensor& z);
torch::Tensor flux2_unpatch(const torch::Tensor& z);
// The smallest tile edge a FLUX.2 VAE decode or encode tries (vae_tile_halvings), /8 latent units (256 px):
// every tile still has its own GroupNorm statistics and middle block, so many small tiles show more seams
// (MOSS and Flux2 alike).
inline constexpr int kFlux2VaeMinTile = 32;
// The tile overlap for a FLUX.2 VAE tile edge, latent units.
constexpr int flux2_vae_tile_overlap(int tile) { return tile / 4 > 8 ? tile / 4 : 8; }

}  // namespace foxburrow
