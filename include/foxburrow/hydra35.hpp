#pragma once

// Hydra 3.5 tagger — C++ libtorch port. Successor to JTP-3 Hydra.
//
// Architecture: `naflexvit_so400m_patch16_siglip+rr_hydra2`
//   Base: identical SigLIP 2 NaFleX ViT-SO400M-16 backbone as JTP-3
//         (patch 16, embed 1152, depth 27 — the jtp3.hpp NaFlex* modules are
//         reused as-is; tensor names match byte-for-byte).
//   Head: HydraPool v2 (pool.py in RedRocket/Hydra):
//     q: [32, 8886, 64] per-class queries, RMSNorm baked into the saved state
//     kv: Linear(1152 → 2*2048, no bias); k gets RMSNorm(64, no affine)
//     pooled = sdpa(q, k, v) → [B, 8886, 2048]
//     ff: LayerNorm(2048, NO affine) → SpGLU(2048 → 5120; softplus gate)
//         → Linear(5120 → 2048, no bias), residual
//     mid_blocks.0: q_proj(2048→2048) + RMSNorm → sdpa against the SAME k/v
//         → o_proj(2048→2048), residual; then another ff, residual
//     head: per-class dot product with head.weight [8886, 2048] → logits
//
//   Scores: `classifier.output = logit`. We return plain sigmoid(logit) in
//   [0, 1] — 3.5's own calibration (classification.py) computes per-tag
//   thresholds on exactly that axis, so unlike JTP-3 there is NO 2σ−1
//   display rescale. A caller's threshold is interpreted in THIS convention.
//
//   Preprocessing differs from JTP-3 in kernel and compositing only
//   (`classifier.resize = mks2013-linear`, `classifier.background = white`):
//     1. Same NaFleX grid search (Hp*Wp ≤ 1024).
//     2. Alpha flattened over WHITE in sRGB space (vips flatten order).
//     3. Resize with Magic Kernel Sharp 2013 in LINEAR light
//        (sRGB → linear float → separable scaled-kernel resample → sRGB).
//     4. Same patchify + /127.5 − 1 normalization.
//
//   Reference: https://huggingface.co/RedRocket/Hydra
//     hydra/{pool,head,glu,siglip2,model,image}.py

#include "foxburrow/jtp3.hpp"   // NaFlex backbone modules + JTP3Patches

namespace foxburrow {

// _FeedForward from pool.py with mid_blocks>0 settings: LayerNorm without
// affine, SpGLU (softplus-gated GLU), no-bias projections.
struct Hydra35FeedForwardImpl : torch::nn::Module {
    Hydra35FeedForwardImpl(int input_dim, int hidden_dim);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::LayerNorm norm{nullptr};      // no affine
    foxburrow::nn::Linear    proj_in{nullptr};   // input → 2*hidden (GLU weight)
    foxburrow::nn::Linear    proj_out{nullptr};  // hidden → input
};
TORCH_MODULE(Hydra35FeedForward);

struct Hydra35MidBlockImpl : torch::nn::Module {
    Hydra35MidBlockImpl(int attn_dim, int head_dim, int ff_dim);
    // x: [B, C, attn_dim]; k/v: [B, H, S, E] (the pool's, shared);
    // attn_mask: [B, 1, 1, S] bool.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& k,
                          const torch::Tensor& v, const torch::Tensor& attn_mask);
    foxburrow::nn::Linear q_proj{nullptr};
    foxburrow::nn::Linear o_proj{nullptr};
    Hydra35FeedForward    ff{nullptr};
    int head_dim_;
};
TORCH_MODULE(Hydra35MidBlock);

struct Hydra35PoolConfig {
    int attn_dim;     // 2048
    int head_dim;     // 64
    int n_classes;    // 8886
    int input_dim;    // 1152
    int ff_dim;       // 5120
    int mid_blocks;   // 1
};

struct Hydra35PoolImpl : torch::nn::Module {
    explicit Hydra35PoolImpl(const Hydra35PoolConfig& cfg);
    // x: [B, S, input_dim]; attn_mask: [B, 1, 1, S] bool. → [B, C, attn_dim]
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& attn_mask);

    torch::Tensor           q;            // [H, C, E]; RMSNorm pre-baked
    foxburrow::nn::Linear   kv{nullptr};
    Hydra35FeedForward      ff{nullptr};
    torch::nn::ModuleList   mid_blocks{nullptr};
    Hydra35PoolConfig cfg_;
    int n_heads_;
};
TORCH_MODULE(Hydra35Pool);

// LinearHead (head.py): logits[c] = pooled[c] · weight[c].
struct Hydra35HeadImpl : torch::nn::Module {
    Hydra35HeadImpl(int n_classes, int input_dim);
    torch::Tensor forward(const torch::Tensor& x);   // [B, C, D] → [B, C]
    torch::Tensor weight;                            // [C, D]
};
TORCH_MODULE(Hydra35Head);

struct Hydra35Impl : torch::nn::Module {
    explicit Hydra35Impl(const Hydra35PoolConfig& pool_cfg);
    // Same inputs as NaFlexViTHydra. Returns logits [B, n_classes].
    torch::Tensor forward(const torch::Tensor& patches,
                          const torch::Tensor& patch_coord,
                          const torch::Tensor& patch_valid,
                          int grid_h = -1,
                          int grid_w = -1);
    NaFlexEmbeds              embeds{nullptr};
    torch::nn::ModuleList     blocks{nullptr};   // 27 × NaFlexBlock
    foxburrow::nn::LayerNorm  norm{nullptr};
    Hydra35Pool               attn_pool{nullptr};
    Hydra35Head               head{nullptr};
};
TORCH_MODULE(Hydra35);

struct LoadedHydra35 {
    Hydra35 model{nullptr};
    std::vector<std::string> tags;
};

LoadedHydra35 build_hydra35_tagger(
    const std::filesystem::path& weights_path,
    torch::Device device,
    c10::ScalarType dtype = c10::kBFloat16);

// MKS2013 linear-light preprocessing (grid/patchify shared with JTP-3).
JTP3Patches hydra35_preprocess(const torch::Tensor& rgba_or_rgb_u8_hwc,
                               torch::Device device,
                               c10::ScalarType dtype = c10::kBFloat16,
                               int max_seq_len = kJTP3MaxSeqLen,
                               int patch_size = kJTP3PatchSize);

}  // namespace foxburrow
