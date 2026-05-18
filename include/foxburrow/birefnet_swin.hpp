#pragma once

// Swin Transformer V1 Large — BiRefNet's encoder backbone.
//
//   embed_dim=192, depths=[2,2,18,2], heads=[6,12,24,48], window=12, patch=4
//   Stages produce features at strides 4/8/16/32 with channels
//     [192, 384, 768, 1536].
//
// Reference: birefnet.py L640..L1226 (window_partition, SwinTransformerBlock,
// PatchMerging, BasicLayer, PatchEmbed, SwinTransformer, swin_v1_l).
//
// We omit the absolute-position-embedding branch (`ape=False` for BiRefNet),
// stochastic depth (`drop_path=0` at inference), and dropout — all no-ops in
// eval mode.

#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <vector>

namespace foxburrow {

// 2-hidden-layer MLP with GELU (matches timm Mlp).
struct SwinMlpImpl : torch::nn::Module {
    SwinMlpImpl(int dim, int hidden);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear fc1{nullptr};
    foxburrow::nn::Linear fc2{nullptr};
};
TORCH_MODULE(SwinMlp);

// Window MSA with relative position bias.
struct WindowAttentionImpl : torch::nn::Module {
    WindowAttentionImpl(int dim, int window_size, int num_heads);
    // x: [B*nW, Wh*Ww, C]; mask: [nW, Wh*Ww, Wh*Ww] additive or undefined.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& mask);

    foxburrow::nn::Linear qkv{nullptr};
    foxburrow::nn::Linear proj{nullptr};
    torch::Tensor relative_position_bias_table;   // [(2W-1)*(2W-1), heads]
    torch::Tensor relative_position_index;        // [Wh*Ww, Wh*Ww] long buffer

    int dim_;
    int num_heads_;
    int head_dim_;
    int window_size_;
    double scale_;
};
TORCH_MODULE(WindowAttention);

// One transformer block: pre-norm window attention (with optional cyclic
// shift) + pre-norm MLP, both residual.
struct SwinBlockImpl : torch::nn::Module {
    SwinBlockImpl(int dim, int num_heads, int window_size,
                  int shift_size, double mlp_ratio = 4.0);
    // x: [B, L=H*W, C]. H, W set on the module before each call.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& attn_mask);

    foxburrow::nn::LayerNorm norm1{nullptr};
    WindowAttention attn{nullptr};
    foxburrow::nn::LayerNorm norm2{nullptr};
    SwinMlp mlp{nullptr};

    int dim_;
    int num_heads_;
    int window_size_;
    int shift_size_;
    int H_ = 0;
    int W_ = 0;
};
TORCH_MODULE(SwinBlock);

// 2× spatial downsample via 4-way patch concat + Linear reduction.
struct PatchMergingImpl : torch::nn::Module {
    explicit PatchMergingImpl(int dim);
    // x: [B, H*W, C] → [B, ceil(H/2)*ceil(W/2), 2C].
    torch::Tensor forward(const torch::Tensor& x, int H, int W);

    foxburrow::nn::Linear reduction{nullptr};   // 4C → 2C, no bias
    foxburrow::nn::LayerNorm norm{nullptr};     // on 4C
    int dim_;
};
TORCH_MODULE(PatchMerging);

// One stage: a sequence of SwinBlocks with shifted/unshifted windows + an
// optional PatchMerging at the end. Returns the pre-downsample features
// (used as the stage output) and the post-downsample features + grid sizes
// (passed to the next stage).
struct BasicLayerImpl : torch::nn::Module {
    BasicLayerImpl(int dim, int depth, int num_heads, int window_size,
                   bool downsample);
    struct Out {
        torch::Tensor x_out;       // [B, H*W, C] pre-downsample
        int H, W;                   // for x_out
        torch::Tensor x_next;      // [B, H'*W', 2C] post-downsample, or same as x_out
        int Hn, Wn;                 // for x_next
    };
    Out forward(const torch::Tensor& x, int H, int W);

    torch::nn::ModuleList blocks{nullptr};   // ModuleList of SwinBlock
    PatchMerging downsample{nullptr};        // may be null

    int window_size_;
    int shift_size_;
};
TORCH_MODULE(BasicLayer);

// Image → first-stage tokens: Conv2d(patch_size) + optional LayerNorm.
struct SwinPatchEmbedImpl : torch::nn::Module {
    SwinPatchEmbedImpl(int patch_size, int in_channels, int embed_dim, bool with_norm);
    // x: [B, 3, H, W] → [B, embed_dim, H/p, W/p]. Pads inputs that aren't a
    // multiple of patch_size (BiRefNet feeds 1024×1024 → patch=4 → 256×256
    // tokens, divides cleanly).
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d proj{nullptr};
    foxburrow::nn::LayerNorm norm{nullptr};   // null if !patch_norm
    int patch_size_;
    int embed_dim_;
    bool has_norm_;
};
TORCH_MODULE(SwinPatchEmbed);

// Full Swin V1 Large backbone. Outputs 4 feature maps in (B, C, H, W) format.
struct SwinTransformerImpl : torch::nn::Module {
    SwinTransformerImpl(int patch_size = 4,
                        int in_channels = 3,
                        int embed_dim = 192,
                        std::vector<int> depths = {2, 2, 18, 2},
                        std::vector<int> num_heads = {6, 12, 24, 48},
                        int window_size = 12);
    std::vector<torch::Tensor> forward(const torch::Tensor& x);

    SwinPatchEmbed         patch_embed{nullptr};
    torch::nn::ModuleList  layers{nullptr};   // ModuleList of BasicLayer
    foxburrow::nn::LayerNorm norm0{nullptr};
    foxburrow::nn::LayerNorm norm1{nullptr};
    foxburrow::nn::LayerNorm norm2{nullptr};
    foxburrow::nn::LayerNorm norm3{nullptr};

    int embed_dim_;
    std::vector<int> num_features_;   // [C0, C1, C2, C3]
};
TORCH_MODULE(SwinTransformer);

}  // namespace foxburrow
