#pragma once

// MiniMaxH3VideoVAE — decode half of H3's visual autoencoder.
//
// Reference: ~/dev/comfyui-ref/comfy/ldm/minimax/vae.py (ComfyUI 563b98e).
// Verified against minimax_h3_video_vae_fp16.safetensors (562 tensors, all F16):
//
//   decoder: 36 transformer blocks, dim 2048 (32 heads x 64), ff inner 8192
//            x_embedder  [2048, 24]      <- 24 latent channels in
//            proj_out    [3072, 2048]    <- 3 * 4 * 16 * 16 pixels out
//            register_tokens [1, 4, 2048]
//   16x spatial / 4x temporal compression, so one latent token becomes a
//   4-frame 16x16 RGB block.
//
// ONLY THE DECODER IS BUILT HERE. fl2va conditions on pixel keyframes, which
// DO need encoding — but that is the small conv encoder (EncoderFCN3D, 116
// tensors), added separately. The 440-tensor ViT decoder is what stands between
// a finished latent and a video file, so it comes first.
//
// THREE THINGS THAT LOOK ORDINARY AND ARE NOT:
//
// 1. TWO NORM FLAVOURS IN ONE MODEL. The blocks use RMSNorm with weight only;
//    norm_out is a real LayerNorm with weight AND bias. The checkpoint proves
//    it — decoder.norm_out.bias exists, block norm1.bias does not. Treating
//    them alike silently shifts the output level.
//
// 2. RESIDUALS ARE SCALED, NOT PLAIN. Each block carries learned scale1/scale2
//    vectors: x += attn(...) * scale1, x += ff(...) * scale2. Dropping them
//    (the usual `x = x + attn(x)`) makes a decoder that runs and produces mush.
//
// 3. FIVE SUFFIX TOKENS THAT ARE NOT PIXELS. The sequence is
//    [T*H*W patches | 4 register tokens | 1 zero token], all attending freely,
//    and the last five rows are DISCARDED before unpatchify. They exist to give
//    attention a sink; decoding them as pixels shifts every frame by 5 patches.
//
// Temporal chunking: the decoder runs on token chunks of ceil(17/4)=5 with a
// token_drop of 3, so long clips decode in overlapping windows rather than one
// allocation. clip_length 17 is the same 17n+5 constraint the sampler enforces.

#include "foxburrow/weight_source.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct MinimaxH3VaeConfig {
    int64_t latent_ch   = 24;
    int64_t out_ch      = 3;
    int64_t in_ch       = 3;
    // 3D CNN encoder. The two ladders are NOT the same shape: space halves four
    // times (16x) and time halves twice (4x), and they halve at DIFFERENT levels,
    // so one combined "downsample" list would be wrong at every level.
    int64_t ch          = 128;
    int     num_res_blocks = 2;
    std::vector<int64_t> ch_mult    {1, 2, 2, 4, 4, 8};
    std::vector<int64_t> space_down {2, 2, 2, 2, 1, 1};
    std::vector<int64_t> time_down  {1, 2, 2, 1, 1, 1};
    int64_t dim         = 2048;
    int     heads       = 32;
    int64_t dim_head    = 64;
    int     num_layers  = 36;
    int64_t ff_inner    = 8192;
    int64_t patch       = 16;    // spatial
    int64_t patch_t     = 4;     // temporal
    int     register_tokens = 4;
    double  rope_theta      = 100.0;
    double  rope_dim_ratio  = 0.75;   // rope covers 48 of 64 head channels
    double  eps             = 1e-5;
    // Temporal chunking (see header note).
    int64_t clip_length = 17;
    int64_t token_drop  = 3;
    int64_t vae_ratio_t = 4;
    // Spatial windows are part of the trained decoder, not a memory option.
    //
    // The ViT's positions are LENGTH-NORMALISED: create_token_ids spans [-1, 1]
    // across whatever grid it is handed. Tiled, the decoder always sees a
    // 256px / 16-cell tile across that range, which is the density it was
    // trained at. Decoding a 768px frame in one piece spans the same [-1, 1]
    // across 48 cells — 3x finer — and rope can no longer separate neighbouring
    // cells, which shows up as a fine hatch at the latent-cell pitch on an
    // otherwise correct image.
    //
    // Match the reference decoder's window geometry. Only a frame that fits
    // within one window can be decoded directly without spatial splitting.
    int64_t vae_ratio        = 16;   // spatial compression
    int64_t tile_size        = 256;  // PIXEL units
    int64_t tile_overlap_min = 64;   // PIXEL units

    int64_t tokens_chunk() const { return (clip_length + vae_ratio_t - 1) / vae_ratio_t; }
    int64_t token_overlap() const {
        const int64_t c = tokens_chunk();
        return ((-token_drop) % c + c) % c;
    }
    // clip_length is 17 and the temporal ratio is 4, so a clip does not divide
    // evenly: the decoder emits 20 frames per chunk and the first 3 are warm-up
    // that must be dropped. Getting this wrong shifts every frame boundary.
    int64_t frame_pre_padding() const {
        return ((-clip_length) % vae_ratio_t + vae_ratio_t) % vae_ratio_t;
    }
    int64_t frame_overlap() const {
        return std::max<int64_t>(token_overlap() * vae_ratio_t - frame_pre_padding(), 0);
    }
};

// Conv3d with REFLECT spatial padding and CAUSAL (front-only, zero) temporal
// padding — the encoder's only convolution type.
//
// The single-frame case is not a degenerate version of the general one. With
// T=1 the causal front padding is entirely zeros, so the reference truncates
// the kernel's temporal taps instead of convolving them: weight[:, :, -T:].
// Convolving the zeros instead is not equivalent — it applies the whole kernel
// to a frame that has no history, and every keyframe encode goes through this
// path.
struct H3CausalConv3dImpl : torch::nn::Cloneable<H3CausalConv3dImpl> {
    // Strides and paddings are (temporal, spatial) PAIRS rather than triples:
    // the two spatial axes are always treated alike here, and the temporal one
    // never is.
    H3CausalConv3dImpl(int64_t in_ch, int64_t out_ch, int64_t kernel,
                       int64_t stride_t = 1, int64_t stride_s = 1,
                       int64_t pad_t = 0, int64_t pad_s = 0);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::Tensor weight, bias;
    int64_t in_ch_, out_ch_, kernel_;
    int64_t stride_t_, stride_s_, pad_t_, pad_s_;
};
TORCH_MODULE(H3CausalConv3d);

// GroupNorm with per-FRAME statistics: time is folded into the batch so no
// frame's normalisation depends on its neighbours. Plain 3D GroupNorm would
// couple them and make a single-frame encode disagree with the same frame
// inside a clip.
torch::Tensor h3_temporal_isolated_group_norm(const torch::Tensor& x,
                                              const torch::Tensor& w,
                                              const torch::Tensor& b,
                                              int64_t groups, double eps);

struct H3VaeResnetBlockImpl : torch::nn::Cloneable<H3VaeResnetBlockImpl> {
    H3VaeResnetBlockImpl(int64_t in_ch, int64_t out_ch);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    H3CausalConv3d conv1{nullptr}, conv2{nullptr}, nin_shortcut{nullptr};
    torch::Tensor norm1_w, norm1_b, norm2_w, norm2_b;
    int64_t in_ch_, out_ch_;
};
TORCH_MODULE(H3VaeResnetBlock);

// One resolution level: N residual blocks, then an optional strided conv.
struct H3VaeDownLevelImpl : torch::nn::Cloneable<H3VaeDownLevelImpl> {
    H3VaeDownLevelImpl(int64_t in_ch, int64_t mid_ch, int n_blocks,
                       int64_t time_stride, int64_t space_stride);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    std::vector<H3VaeResnetBlock> blocks_;
    H3CausalConv3d downsample{nullptr};   // null when this level does not shrink
    int64_t in_ch_, mid_ch_, time_stride_, space_stride_;
    int     n_blocks_;
};
TORCH_MODULE(H3VaeDownLevel);

// The 3D CNN encoder. fl2va needs it: keyframes arrive as PIXELS and the DiT
// conditions on latents, so without this half the model has nothing to anchor
// the first and last frame to.
struct H3VaeEncoderImpl : torch::nn::Cloneable<H3VaeEncoderImpl> {
    explicit H3VaeEncoderImpl(const MinimaxH3VaeConfig& cfg);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);   // -> [B, 2*z, T', H/16, W/16]
    H3CausalConv3d conv_in{nullptr}, conv_out{nullptr};
    std::vector<H3VaeDownLevel> levels_;
    torch::Tensor norm_out_w, norm_out_b;
    MinimaxH3VaeConfig cfg_;
};
TORCH_MODULE(H3VaeEncoder);

// Gated-SiLU FFN: w1 emits 2*inner, split into gate and value.
struct H3VaeFeedForwardImpl : torch::nn::Cloneable<H3VaeFeedForwardImpl> {
    H3VaeFeedForwardImpl(int64_t dim, int64_t inner);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    nn::Linear w1{nullptr}, w2{nullptr};
    int64_t dim_, inner_;
};
TORCH_MODULE(H3VaeFeedForward);

// q/k RMSNorm WITHOUT affine (elementwise_affine=False in the reference — there
// are no norm_q/norm_k weights in the checkpoint to load), then split-half rope
// over the first 48 of 64 head channels.
struct H3VaeAttentionImpl : torch::nn::Cloneable<H3VaeAttentionImpl> {
    H3VaeAttentionImpl(int heads, int64_t dim_head, double eps);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x, const std::vector<torch::Tensor>& rope);
    nn::Linear to_qkv{nullptr}, to_out{nullptr};
    int     heads_;
    int64_t dim_head_;
    double  eps_;
};
TORCH_MODULE(H3VaeAttention);

struct H3VaeBlockImpl : torch::nn::Cloneable<H3VaeBlockImpl> {
    H3VaeBlockImpl(const MinimaxH3VaeConfig& cfg);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x, const std::vector<torch::Tensor>& rope);
    H3VaeAttention  attn{nullptr};
    H3VaeFeedForward ff{nullptr};
    torch::Tensor norm1_w, norm2_w, scale1, scale2;
    MinimaxH3VaeConfig cfg_;
};
TORCH_MODULE(H3VaeBlock);

class MinimaxH3VideoVAEImpl : public torch::nn::Cloneable<MinimaxH3VideoVAEImpl> {
public:
    explicit MinimaxH3VideoVAEImpl(const MinimaxH3VaeConfig& cfg = {});
    void reset() override;

    // Both read through a WeightSource: the file on the cold load, the host
    // master on every re-materialise.
    static MinimaxH3VaeConfig config_from_file(const WeightSource& f);
    static MinimaxH3VaeConfig config_from_file(const SafetensorsFile& f) {
        return config_from_file(WeightSource(const_cast<SafetensorsFile&>(f)));
    }
    void load(const WeightSource& f, torch::Device device, c10::ScalarType dtype);

    // z: [B, 24, T_lat, H_lat, W_lat] NORMALISED latents (the sampler's output
    // space) -> pixels [B, 3, T, H, W] in [-1, 1].
    // spatial_tile_pixels == 0 selects one full-frame spatial pass. A positive
    // value selects explicit spatial tiling at that pixel extent.
    torch::Tensor decode(const torch::Tensor& z, int64_t spatial_tile_pixels);

    // One full-frame ViT pass over a latent chunk -> [B, 3, T*4, H*16, W*16].
    torch::Tensor decode_chunk(const torch::Tensor& z);

    // Spatially tiled decode with blended overlaps, matching the reference's
    // split_tiles/tiled_decode for the supplied tile geometry.
    torch::Tensor decode_tiles(const torch::Tensor& z, int64_t tile_size_pixels);

    // Tile starts / lengths / overlaps along one PIXEL axis.
    struct TileSplit {
        std::vector<int64_t> start, len, overlap;
    };
    TileSplit split_tiles(int64_t input_len, int64_t tile_size_pixels) const;

    // Overlapping-window decode for multi-frame latents. The window bookkeeping
    // is the reference's exactly, because it is not a smoothing heuristic: the
    // encoder DROPS 3 tokens off the tail and clip_length (17) does not divide
    // the temporal ratio (4), so a plainer scheme lands the frame boundaries in
    // the wrong places and the clip stutters rather than failing.
    torch::Tensor decode_temporal(const torch::Tensor& z, int64_t spatial_tile_pixels);

    // pixels [B, 3, T, H, W] (or [B,3,H,W] for a single frame) in [-1, 1] ->
    // NORMALISED latents [B, 24, T_lat, H/16, W/16]. Only the posterior MEAN is
    // kept: conditioning on a sample would make the same keyframe give a
    // different clip every run for no gain.
    torch::Tensor encode(const torch::Tensor& x);

    const MinimaxH3VaeConfig& config() const { return cfg_; }

    H3VaeEncoder encoder{nullptr};
    // 1x1x1 convs either side of the latent space. post_quant_conv is easy to
    // skip because the decoder "works" without it — it just decodes the wrong
    // basis, which reads as washed-out colour rather than as an error.
    H3CausalConv3d quant_conv{nullptr}, post_quant_conv{nullptr};
    nn::Linear x_embedder{nullptr}, proj_out{nullptr};
    torch::Tensor register_tokens;          // [1, 4, dim]
    torch::Tensor norm_out_w, norm_out_b;   // LayerNorm, affine
    std::vector<H3VaeBlock> blocks_;
    // Latent and pixel normalisation constants, both from the checkpoint.
    torch::Tensor latents_mean, latents_std;
    torch::Tensor pixel_mean, pixel_std;

private:
    // Frame-count bookkeeping for decode_temporal. Split out because the output
    // buffer must be sized BEFORE the first chunk is decoded.
    int64_t temporal_pad_frames(int64_t z_len, int64_t pad_tokens) const;
    int64_t temporal_frame_plan(int64_t z_len, int64_t num_chunks, int64_t pad_tokens) const;

    MinimaxH3VaeConfig cfg_;
};
TORCH_MODULE(MinimaxH3VideoVAE);

// [T,H,W] patch grid -> normalised [-1,1] coords, then the 3D rope pair.
// Coordinates are cell CENTRES (arange(0.5, n) / n), not corners.
std::vector<torch::Tensor> minimax_h3_vae_rope(int64_t t, int64_t h, int64_t w,
                                               int64_t suffix, int64_t rope_dim,
                                               double theta, torch::Device dev,
                                               c10::ScalarType dt);

}  // namespace foxburrow
