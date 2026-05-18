#pragma once

// SigLIP2 so400m vision encoder (google/siglip2-so400m-patch14-384) — the
// image tower of JoyCaption's LLaVA stack.
//
// Configuration (matches HF SiglipVisionModel):
//   - image_size 384, patch_size 14 → 27×27 = 729 patches per image
//   - hidden_size 1152, intermediate_size 4304
//   - 27 encoder layers, 16 attention heads, head_dim 72
//   - layer_norm_eps 1e-6, hidden_act gelu_pytorch_tanh
//   - No CLS token; positional embedding is a learned table [729, 1152]
//   - Patch embedding: Conv2d(3 → 1152, kernel=14, stride=14, bias=True)
//
// Output for LLaVA: penultimate hidden state, shape [B, 729, 1152]
// (no post_layernorm — matches vision_feature_layer=-2 in HF). The
// multimodal projector takes this directly.
//
// Weights are bf16 on disk (not quantized) — fits comfortably in VRAM.

#include "foxburrow/nf4.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <memory>
#include <vector>

namespace foxburrow {

struct SigLIP2Config {
    int image_size      = 384;
    int patch_size      = 14;
    int num_channels    = 3;
    int hidden_size     = 1152;
    int intermediate    = 4304;
    int num_layers      = 27;
    int num_heads       = 16;
    int head_dim        = 72;     // 1152 / 16
    double layer_norm_eps = 1e-6;

    int num_patches() const {
        const int g = image_size / patch_size;
        return g * g;
    }
};

// SigLIP MLP: fc1 → gelu_pytorch_tanh → fc2. Both linears NF4-quantized
// (bnb) with bf16 bias.
class SigLIPMLPImpl : public torch::nn::Module {
public:
    SigLIPMLPImpl(const SigLIP2Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);
    LinearNF4 fc1{nullptr};
    LinearNF4 fc2{nullptr};
};
TORCH_MODULE(SigLIPMLP);

// SigLIP attention — standard MHA with q/k/v/out_proj (all NF4 + bf16 bias).
// No RoPE, no causal mask, no GQA.
class SigLIPAttentionImpl : public torch::nn::Module {
public:
    SigLIPAttentionImpl(const SigLIP2Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);
    LinearNF4 q_proj{nullptr};
    LinearNF4 k_proj{nullptr};
    LinearNF4 v_proj{nullptr};
    LinearNF4 out_proj{nullptr};
    SigLIP2Config cfg_;
};
TORCH_MODULE(SigLIPAttention);

class SigLIPEncoderLayerImpl : public torch::nn::Module {
public:
    SigLIPEncoderLayerImpl(const SigLIP2Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::LayerNorm layer_norm1{nullptr};
    foxburrow::nn::LayerNorm layer_norm2{nullptr};
    SigLIPAttention self_attn{nullptr};
    SigLIPMLP       mlp{nullptr};
};
TORCH_MODULE(SigLIPEncoderLayer);

class SigLIP2VisionImpl : public torch::nn::Module {
public:
    explicit SigLIP2VisionImpl(const SigLIP2Config& cfg);

    // Load all weights from a sequence of safetensors shards. Looks up keys
    // with "vision_tower.vision_model." prefix (LLaVA on-disk convention).
    void load_from(
        const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
        torch::Device device);

    // Forward.
    //   pixel_values: [B, 3, 384, 384] bf16, already normalized to [-1, 1]
    //                 (mean=0.5, std=0.5 ImageNet → x*2 - 1).
    //   Returns: [B, 729, 1152] — penultimate hidden state (vision_feature_layer=-2).
    torch::Tensor forward_features(const torch::Tensor& pixel_values);

    const SigLIP2Config& config() const { return cfg_; }

    foxburrow::nn::Conv2d           patch_embed{nullptr};
    foxburrow::nn::Embedding        position_embedding{nullptr};
    std::vector<SigLIPEncoderLayer> layers;

private:
    SigLIP2Config cfg_;
};
TORCH_MODULE(SigLIP2Vision);

}  // namespace foxburrow
