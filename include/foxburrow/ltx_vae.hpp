#pragma once

// LtxVideoVAE — the FULL LTX-2.3 CausalVideoAutoencoder decoder.
//
// Reference: comfy/ldm/lightricks/vae/causal_video_autoencoder.py. This replaces
// the TAE (ltx_tae.hpp), which is a 23 MB preview stand-in for this 1.45 GB
// model: the TAE has almost no temporal capacity, so each frame reconstructs
// independently and the clip shimmers and shows small inter-frame artifacts.
// Same latent space, so it is a drop-in swap on the decode side.
//
// Architecture is fully determined by the `config` JSON in the checkpoint's
// safetensors metadata plus the tensor shapes. What the checkpoint does NOT
// contain is as informative as what it does:
//
//   no scale_shift_table / last_time_embedder -> timestep conditioning is OFF
//   no norm1/norm2 parameters                 -> norms are parameter-free PixelNorm
//   no conv_shortcut                          -> every res block is in==out
//   no per_channel_scale                      -> noise injection is OFF
//
// so the decoder reduces to conv_in, nine up_blocks, and conv_out:
//
//   conv_in   [1024,128,3,3,3]
//   0: 2x res @1024   1: up (2,2,2) /2 -> 512    2: 2x res @512
//   3: up (2,2,2) /1 -> 512               4: 4x res @512
//   5: up (2,1,1) /2 -> 256               6: 6x res @256
//   7: up (1,2,2) /2 -> 128               8: 4x res @128
//   conv_out  [48,128,3,3,3]   48 = 3 * patch^2, patch 4
//
// Temporal 2*2*2 = 8x and spatial 2*2*2*4 = 32x, matching the DiT's latent grid.
//
// TWO THINGS THAT ARE NOT THE OBVIOUS CHOICE:
//
// 1. Causal convolution pads the time axis by REPLICATING THE FIRST FRAME
//    (kernel-1 = 2 copies), not with zeros. Zero-padding here darkens and
//    destabilises the opening frames instead of failing.
//
// 2. Latents arriving from the DiT are NORMALISED. decode() must un-normalise
//    with per_channel_statistics (x * std + mean) before the decoder runs;
//    skipping it yields a washed-out clip, not an error.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/plan_template.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"

#include <torch/torch.h>

#include <deque>
#include <string>
#include <vector>

namespace foxburrow {

class ModelSource;
class Gpu;
class Weights;
Weights ltx_vae_host_weights(const ModelSource& source, c10::ScalarType dtype);
struct LtxVaeBlockSpec { int res; int64_t ch; int64_t up_in, up_out, st, sh, sw; };
const std::vector<LtxVaeBlockSpec>& ltx_vae_decoder_spec();
const std::vector<LtxVaeBlockSpec>& ltx_vae_encoder_spec();
std::int64_t ltx_vae_spatial_halo();
// Frames a window of the decoder's last stage needs beyond the ones it keeps,
// at each end.
std::int64_t ltx_vae_tail_halo();
at::Tensor ltx_pixel_norm_silu(const at::Tensor& input, int front = 0, int back = 0);
// Decoded frames [T, 3, H, W] cut to out_height x out_width about their
// centre, in place: the result is a view of the same storage and `frames`
// must not be read afterwards (the frames themselves when the size is already
// that, or when either is 0). The decode stage and its plan both run this.
torch::Tensor ltx_crop_frames(const torch::Tensor& frames, const plan::Dim& out_height, const plan::Dim& out_width);

// Planning (ltx_vae_resource_plan.cpp). The VAE on Meta, built once per planning call (only when some candidate
// is traced): the module and its resident bytes.
struct LtxVaeShape {
    LtxVideoVAE model{nullptr};
    std::size_t resident = 0;
};
LtxVaeShape ltx_vae_shape(const ModelSource& source, c10::ScalarType dtype);
// A decode's tiling candidates for `latent` ([1, T, 128, h, w], the job's: plain arithmetic per job, §5.2a), the
// whole decode first: spatial tiles of `tile` latents (0: none), the last stage in windows keeping `frames`
// frames (0: none). Each is looked up on its own, the tiling in its key.
struct LtxVaeTiling { int tile = 0, frames = 0; };
std::vector<LtxVaeTiling> ltx_vae_tilings(const torch::Tensor& latent);
// One alternative, filling `plan` (which outlives the plan_stage call: draft_of). `input`: the trace's Meta
// input (fb::meta_input with the template's sizes, or fb::meta_like); `retained`: the bytes the stage retains of
// its input. An encode (`base_guide`: also the half-size guide of a two-stage request, ltx_encode_guide) takes
// no tiling and no crop; a decode's frames are cropped to out_height x out_width (ltx_crop_frames; 0: not).
plan::PlanDraft ltx_vae_plan_draft(const LtxVaeShape& shape, const Gpu& card, const torch::Tensor& input,
    const plan::Dim& retained, bool encode, bool base_guide, const plan::Dim& out_height, const plan::Dim& out_width,
    LtxVaeTiling tiling, StageResourcePlan& plan);


// act-free residual pair: PixelNorm -> SiLU -> conv -> PixelNorm -> SiLU -> conv,
// added to the input. in == out for every block in this checkpoint.
// Storage is filled from the prepared checkpoint; structure construction must
// not initialize several GiB of random CPU parameters on every device reload.
struct LtxVaeConvImpl : torch::nn::Module {
    LtxVaeConvImpl(std::int64_t in_channels, std::int64_t out_channels) {
        weight = register_parameter("weight", nn::construction_empty({out_channels, in_channels, 3, 3, 3}));
        bias = register_parameter("bias", nn::construction_empty({out_channels}));
    }
    torch::Tensor forward(const torch::Tensor& input) {
        return torch::conv3d(input, weight, bias, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}, 1);
    }
    torch::Tensor weight, bias;
};
TORCH_MODULE(LtxVaeConv);

struct LtxVaeResBlockImpl : torch::nn::Module {
    // `causal` follows the half of the model this block belongs to: the encoder
    // is causal, the decoder is NOT (checkpoint config causal_decoder=false).
    LtxVaeResBlockImpl(int64_t channels, bool causal = false);
    torch::Tensor forward(const torch::Tensor& x);
    LtxVaeConv conv1{nullptr}, conv2{nullptr};
    bool causal_ = false;
};
TORCH_MODULE(LtxVaeResBlock);

// Causal conv, then fold the channel axis back out into (t,h,w) — the inverse of
// a space-to-depth compression. When the temporal stride is 2 the first output
// frame is DROPPED: it is the one the causal padding invented.
struct LtxVaeUpsampleImpl : torch::nn::Module {
    LtxVaeUpsampleImpl(int64_t in_ch, int64_t out_ch, int64_t st, int64_t sh, int64_t sw);
    torch::Tensor forward(const torch::Tensor& x);
    // The conv and the fold alone, every frame kept: [B, C, T*st, H*sh, W*sw].
    torch::Tensor expand(const torch::Tensor& x);
    LtxVaeConv conv{nullptr};
    int64_t st_, sh_, sw_;
};
TORCH_MODULE(LtxVaeUpsample);

// Encoder counterpart: causal conv, space-to-depth, plus a grouped-mean skip.
// The skip is NOT optional — add_exchange_cache adds it on the first (and for a
// non-streaming decode, only) call.
struct LtxVaeDownsampleImpl : torch::nn::Module {
    LtxVaeDownsampleImpl(int64_t in_ch, int64_t out_ch, int64_t st, int64_t sh, int64_t sw);
    torch::Tensor forward(const torch::Tensor& x);
    LtxVaeConv conv{nullptr};
    int64_t st_, sh_, sw_, out_ch_, group_size_;
};
TORCH_MODULE(LtxVaeDownsample);

class LtxVideoVAEImpl : public torch::nn::Module {
public:
    LtxVideoVAEImpl();

    // latent [B,T,128,h,w] in the DiT's NORMALISED space
    //   -> pixels [B, 8T, 3, h*32, w*32] in [0,1]
    // The caller trims the temporal warm-up; see ltx_pipeline.
    // `tail_frames` > 0 runs the last stage window by window, that many
    // frames kept from each: the same pixels for less memory and more
    // arithmetic (ltx_vae.cpp has the account).
    torch::Tensor decode(const torch::Tensor& z, int64_t tail_frames = 0);

    // Spatial tiles of `tile_lat` latent pixels, each expanded by the full
    // receptive-field halo and only its valid centre copied (zero = the frame
    // whole), every one decoded with `tail_frames`.
    torch::Tensor decode_tiled(const torch::Tensor& z,
                               int64_t tile_lat, int64_t tail_frames = 0);

    // pixels [B,T,3,H,W] in [0,1] -> latent [B,ceil(T/8),128,H/32,W/32],
    // NORMALISED (per_channel_statistics applied), i.e. the DiT's space.
    torch::Tensor encode(const torch::Tensor& x);


    static constexpr int64_t kLatentChannels = 128;
    static constexpr int64_t kPatch          = 4;
    static constexpr int64_t kSpatialScale   = 32;
    static constexpr int64_t kTemporalScale  = 8;

private:
    // The last stage's activation [B, 128, T, H, W] -> pixels [B, T, 3, 4H, 4W]
    // in [0,1], in windows of time (ltx_vae.cpp has the account).
    torch::Tensor pixels_by_time(const torch::Tensor& x);
    // conv_out's result [B, 48, T, H, W] -> pixels [B, T, 3, 4H, 4W] in [0,1].
    torch::Tensor to_pixels(const torch::Tensor& y);
    // The last stage's INPUT -> pixels, window by window.
    torch::Tensor tail_by_time(const torch::Tensor& x, int64_t core_frames);

    LtxVaeConv conv_in{nullptr}, conv_out{nullptr};
    LtxVaeConv enc_conv_in{nullptr}, enc_conv_out{nullptr};
    std::vector<std::pair<int, torch::nn::AnyModule>> enc_blocks_;
    // Flat, in checkpoint order, so up_blocks.<i> maps straight on.
    std::vector<std::pair<int, torch::nn::AnyModule>> blocks_;
    torch::Tensor mean_of_means_, std_of_means_;
};
TORCH_MODULE(LtxVideoVAE);

// The image-to-video guide of a prepared picture [1, 1, 3, H, W]: the first
// latent frame of its encode, flattened. A two-stage request (`base_too`)
// needs the guide at both sizes: the picture is halved (each 2x2 block
// averaged) and encoded again, and the result is the half-size guide followed
// by the full-size one. The stage and its plan both run this.
torch::Tensor ltx_encode_guide(LtxVideoVAEImpl& vae, const torch::Tensor& image, bool base_too);


}  // namespace foxburrow
