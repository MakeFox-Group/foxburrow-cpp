#pragma once

// JTP PILOT2 SigLIP tagger — C++ libtorch port.
//
//   Architecture (timm `vit_so400m_patch14_siglip_384.webli`):
//     patch_size=14, image_size=384, embed_dim=1152, depth=27, num_heads=16
//     mlp_ratio=3.7362 → mlp_hidden=4304
//     NO class token, NO qk_norm, NO LayerScale, GELU (plain)
//     global_pool='map' → AttentionPoolLatent with single latent query
//
//   Custom head (JTP-specific): GatedHead replaces the default Linear head.
//     out = sigmoid(linear(x)[:, :N]) * sigmoid(linear(x)[:, N:])
//   where linear: Linear(1152, 2*N) and N is the number of tags.
//
//   Reference Python:
//     https://huggingface.co/RedRocket/JointTaggerProject/tree/main/JTP_PILOT2
//
//   Preprocessing (matches inference_gradio.py):
//     1. Aspect-preserving resize via Lanczos to fit in 384x384
//     2. Composite alpha channel over gray 0.5 (RGBA → RGB)
//     3. Normalize mean=[0.5]*3 std=[0.5]*3   (i.e. (x*2 - 1))
//     4. Center crop to 384x384

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/versioned_file_cache.hpp"   // FileVersion
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <string>
#include <vector>

namespace foxburrow {

constexpr int kJTPImageSize = 384;
constexpr int kJTPPatchSize = 14;
constexpr int kJTPEmbedDim  = 1152;
constexpr int kJTPDepth     = 27;
constexpr int kJTPNumHeads  = 16;
constexpr int kJTPMlpHidden = 4304;     // int(1152 * 3.7362)
constexpr int kJTPNumPatches = (kJTPImageSize / kJTPPatchSize) *
                               (kJTPImageSize / kJTPPatchSize);  // 27*27 = 729

// Standard ViT block: pre-norm attention + pre-norm MLP, both residual.
struct SigLIPBlockImpl : torch::nn::Module {
    SigLIPBlockImpl(int dim, int num_heads, int mlp_hidden);
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::LayerNorm norm1{nullptr};
    foxburrow::nn::Linear    qkv{nullptr};      // dim → 3*dim
    foxburrow::nn::Linear    proj{nullptr};     // dim → dim
    foxburrow::nn::LayerNorm norm2{nullptr};
    foxburrow::nn::Linear    mlp_fc1{nullptr};  // dim → hidden
    foxburrow::nn::Linear    mlp_fc2{nullptr};  // hidden → dim

    int num_heads_;
    int head_dim_;
};
TORCH_MODULE(SigLIPBlock);

// timm's AttentionPoolLatent (single-latent attention pool used by `global_pool='map'`).
// Trainable latent q, projected from x as kv, post-norm + small MLP. Returns
// the single latent token's output as [B, dim].
struct AttentionPoolLatentImpl : torch::nn::Module {
    AttentionPoolLatentImpl(int dim, int num_heads, int mlp_hidden);
    torch::Tensor forward(const torch::Tensor& x);   // [B, T, dim] → [B, dim]

    torch::Tensor            latent;               // [1, 1, dim] (registered as parameter)
    foxburrow::nn::Linear    q{nullptr};           // dim → dim
    foxburrow::nn::Linear    kv{nullptr};          // dim → 2*dim
    foxburrow::nn::Linear    proj{nullptr};        // dim → dim
    foxburrow::nn::LayerNorm norm{nullptr};        // post-attn, pre-MLP norm
    foxburrow::nn::Linear    mlp_fc1{nullptr};
    foxburrow::nn::Linear    mlp_fc2{nullptr};

    int num_heads_;
    int head_dim_;
};
TORCH_MODULE(AttentionPoolLatent);

struct GatedHeadImpl : torch::nn::Module {
    GatedHeadImpl(int in_dim, int num_classes);
    torch::Tensor forward(const torch::Tensor& x);   // [B, in] → [B, num_classes]
    foxburrow::nn::Linear linear{nullptr};           // in → 2 * num_classes
    int num_classes_;
};
TORCH_MODULE(GatedHead);

struct SigLIPViTTaggerImpl : torch::nn::Module {
    explicit SigLIPViTTaggerImpl(int num_classes);
    torch::Tensor forward(const torch::Tensor& x);   // [B, 3, 384, 384] → [B, num_classes]

    foxburrow::nn::Conv2d  patch_embed_proj{nullptr};  // 3 → dim, k=14, s=14
    torch::Tensor          pos_embed;                  // [1, 729, dim] (parameter)
    torch::nn::ModuleList  blocks{nullptr};            // 27 × SigLIPBlock
    foxburrow::nn::LayerNorm norm{nullptr};
    AttentionPoolLatent    attn_pool{nullptr};
    GatedHead              head{nullptr};

    int num_classes_;
};
TORCH_MODULE(SigLIPViTTagger);

// Bind a CPU JTP PILOT2 module to already-prepared source storage. The
// companion tags.json maps display names to class indices. The source must
// provide final dtype views before this function is called.
struct LoadedTagger {
    SigLIPViTTagger model{nullptr};
    std::vector<std::string> tags;   // indexed by class id
};

// `tags_version`: the labels file's version the job resolved (read at it: a changed file is typed).
LoadedTagger prepare_jtp_tagger(
    SafetensorsFile& weights,
    const std::filesystem::path& tags_json_path,
    const FileVersion& tags_version,
    c10::ScalarType dtype = c10::kHalf);

// Preprocess a CPU RGBA tensor (uint8, shape [H, W, 4]) into the model's
// expected input [1, 3, 384, 384] on `device` with dtype `dtype`. Implements
// the inference_gradio.py pipeline: Lanczos-fit → composite-on-gray →
// normalize → center crop.
torch::Tensor jtp_preprocess(const torch::Tensor& rgba_u8_hwc,
                             torch::Device device,
                             c10::ScalarType dtype = c10::kHalf);

// Top-K tag extraction. Returns pairs of (tag, score) sorted by score
// descending, only including scores >= threshold.
struct TagResult {
    std::string tag;
    float score;
};
std::vector<TagResult> jtp_top_tags(const torch::Tensor& probs,    // [num_classes] fp32 on CPU
                                    const std::vector<std::string>& tags,
                                    float threshold = 0.2f,
                                    int top_k = 250);

}  // namespace foxburrow
