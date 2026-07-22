#pragma once

// Qwen2.5-VL vision tower. Takes preprocessed patch pixels + a grid (t,h,w in
// patch units) and returns merged vision embeddings [num_merged, out_hidden=3584]
// ready to splice into the LLM at the image_pad positions.
//
// Architecture (from the checkpoint): Conv3d patch embed (14×14, temporal 2) →
// 32 blocks of {RMSNorm → attn(qkv+bias, 2D-RoPE, window OR full) → RMSNorm →
// SwiGLU MLP(+bias)} → PatchMerger (RMSNorm → 2×2 spatial merge → MLP→3584).
//
// Windowing: full attention on blocks {7,15,23,31}; all others attend only
// within a window_size×window_size region (112px = 8×8 patches). Implemented as
// an SDPA additive mask keyed on each patch's window id (raster order preserved),
// avoiding the reorder/cu_seqlens dance — numerically identical under SDPA.

#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <array>
#include <memory>
#include <vector>

namespace foxburrow {

namespace vnn = torch::nn;

struct Qwen25VLVisionConfig {
    int depth             = 32;
    int hidden_size       = 1280;
    int num_heads         = 16;
    int head_dim          = 80;      // 1280 / 16
    int intermediate_size = 3420;    // SwiGLU
    int patch_size        = 14;
    int temporal_patch    = 2;
    int spatial_merge     = 2;
    int window_size       = 112;     // px → 8 patches
    int out_hidden        = 3584;    // == LLM hidden
    int in_channels       = 3;
    double rms_norm_eps   = 1e-6;
    double rope_theta     = 10000.0;
    std::array<int, 4> fullatt_blocks = {7, 15, 23, 31};
};

class Qwen25VLVisionImpl : public torch::nn::Module {
public:
    explicit Qwen25VLVisionImpl(const Qwen25VLVisionConfig& cfg = {});

    // Load all visual.* tensors from the shards onto device in dtype dt.
    void load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                   torch::Device device, c10::ScalarType dt);

    // pixel_values: [num_patches, in_channels*temporal*patch*patch] (=1176) bf16
    // grid: (t, h, w) in patch units (t=1 for a single image; num_patches=t*h*w)
    // Returns [num_patches/(merge^2), out_hidden] = merged vision embeddings.
    torch::Tensor forward(const torch::Tensor& pixel_values,
                          int64_t t, int64_t h, int64_t w);

    const Qwen25VLVisionConfig& config() const { return cfg_; }

private:
    Qwen25VLVisionConfig cfg_;
    torch::Device        device_{torch::kCPU};
    c10::ScalarType      dt_ = at::kBFloat16;

    // patch_embed (Conv3d as a matmul on flattened patches)
    torch::Tensor patch_w_;   // [1280, 1176] (flattened conv weight); no bias
    // per-block params (bf16 tensors, applied functionally to keep it simple)
    struct Block {
        torch::Tensor norm1_w, norm2_w;             // RMSNorm weights
        torch::Tensor qkv_w, qkv_b;                 // [3840,1280],[3840]
        torch::Tensor proj_w, proj_b;               // [1280,1280],[1280]
        torch::Tensor gate_w, gate_b, up_w, up_b, down_w, down_b;
    };
    std::vector<Block> blocks_;
    // merger
    torch::Tensor merger_ln_w_;                     // RMSNorm [1280]
    torch::Tensor m0_w_, m0_b_, m2_w_, m2_b_;       // [5120,5120],[5120],[3584,5120],[3584]

    torch::Tensor rms_(const torch::Tensor& x, const torch::Tensor& w) const;
    // 2D vision RoPE cos/sin for the (h,w) grid → [num_patches, head_dim]
    std::pair<torch::Tensor, torch::Tensor> rope_(int64_t h, int64_t w) const;
    // additive window mask [1,1,N,N] (0 same-window, -inf otherwise), or {} full
    torch::Tensor window_mask_(int64_t h, int64_t w) const;
};
TORCH_MODULE(Qwen25VLVision);

}  // namespace foxburrow
