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

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct MinimaxH3VaeConfig {
    int64_t latent_ch   = 24;
    int64_t out_ch      = 3;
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

    int64_t tokens_chunk() const { return (clip_length + vae_ratio_t - 1) / vae_ratio_t; }
    int64_t token_overlap() const {
        const int64_t c = tokens_chunk();
        return ((-token_drop) % c + c) % c;
    }
};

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

    static MinimaxH3VaeConfig config_from_file(SafetensorsFile& f);
    void load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype);

    // z: [B, 24, T_lat, H_lat, W_lat] NORMALISED latents (the sampler's output
    // space) -> pixels [B, 3, T, H, W] in [-1, 1].
    torch::Tensor decode(const torch::Tensor& z);

    // One ViT pass over a latent chunk -> [B, 3, T*4, H*16, W*16].
    torch::Tensor decode_chunk(const torch::Tensor& z);

    const MinimaxH3VaeConfig& config() const { return cfg_; }

    nn::Linear x_embedder{nullptr}, proj_out{nullptr};
    torch::Tensor register_tokens;          // [1, 4, dim]
    torch::Tensor norm_out_w, norm_out_b;   // LayerNorm, affine
    std::vector<H3VaeBlock> blocks_;
    // Latent and pixel normalisation constants, both from the checkpoint.
    torch::Tensor latents_mean, latents_std;
    torch::Tensor pixel_mean, pixel_std;

private:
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
