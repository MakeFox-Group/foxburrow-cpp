#pragma once

// JTP-3 "Hydra" tagger — C++ libtorch port.
//
// Architecture: `naflexvit_so400m_patch16_siglip+rr_hydra`
//   Base: SigLIP 2 NaFleX ViT-SO400M-16 (variable native resolution)
//   Head: HydraPool — per-class learned queries with cross-attention
//
//   Backbone:
//     patch_size=16, embed_dim=1152, depth=27, num_heads=16, head_dim=72
//     mlp_ratio=3.7362 → mlp_hidden=4304, mlp uses GELU-tanh approximation
//     Linear patch embed: [1, S, 16*16*3=768] → [1, S, 1152]
//     2D learned pos_embed [1, 16, 16, 1152], bilinear-interpolated to (Hp, Wp)
//     final LayerNorm
//
//   HydraPool head:
//     n_heads=32, head_dim=64, attn_dim=2048
//     q: [32, 7504, 64] (per-class learned queries, already RMSNorm'd in weights)
//     kv: Linear(1152, 4096) (no tie_kv)
//     RMSNorm on q and k
//     ff_norm: LayerNorm(2048)
//     ff_in: Linear(2048, 12288) + SwiGLU → 6144
//     ff_out: Linear(6144, 2048) → residual
//     out_proj: per-class BatchLinear weight [7504, 2048, 2]
//     out_act: SwiGLU → [7504, 1]
//     head: Flatten(-2) → [B, 7504]
//
//   Reference: https://huggingface.co/RedRocket/JTP-3
//   Weights:   https://huggingface.co/RedRocket/JTP-3/resolve/main/models/jtp-3-hydra.safetensors
//   Tags CSV:  https://huggingface.co/RedRocket/JTP-3/resolve/main/data/jtp-3-hydra-tags.csv
//
//   Preprocessing (matches model.py + image.py):
//     1. ICC convert + EXIF rotate (we skip ICC for v1; most images are sRGB)
//     2. Compute target grid (Hp, Wp) via binary search so Hp*Wp ≤ 1024
//        and Hp*16 / Wp*16 is the largest size matching input aspect.
//     3. Lanczos resize to (Hp*16, Wp*16) — PIL-compatible
//     4. Premultiply RGBA → RGB (composite on transparent background)
//     5. Patchify into [N=Hp*Wp, 768] uint8 + coords + valid mask
//     6. Convert to fp, normalize uint8 [0,255] → [-1,1] via x/127.5-1
//        (matches the reference `div_(127.5).sub_(1.0)` step on bf16).
//        No separate mean/std normalize — the (127.5, 127.5) shift IS
//        the equivalent of SigLIP 2's mean=[0.5]*3, std=[0.5]*3 applied
//        to a [0,1]-range input.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/tagger.hpp"   // for TagResult

#include <torch/torch.h>

#include <filesystem>
#include <string>
#include <vector>

namespace foxburrow {

constexpr int kJTP3PatchSize    = 16;
constexpr int kJTP3PatchInDim   = 16 * 16 * 3;   // 768
constexpr int kJTP3EmbedDim     = 1152;
constexpr int kJTP3Depth        = 27;
constexpr int kJTP3NumHeads     = 16;
constexpr int kJTP3MlpHidden    = 4304;
constexpr int kJTP3PosEmbedH    = 16;            // base pos_embed grid
constexpr int kJTP3PosEmbedW    = 16;
constexpr int kJTP3MaxSeqLen    = 1024;          // upper bound on patches per image

// ---------- NaFleX backbone ----------

struct NaFlexEmbedsImpl : torch::nn::Module {
    NaFlexEmbedsImpl();
    // patches: [B, S, 768] (fp/bf16) or [B, S, 16, 16, 3] (rearranged)
    // patch_coord: [B, S, 2] int (y, x) coordinates
    // Returns positionally-embedded patches [B, S, 1152].
    // Bilinearly interpolates pos_embed from 16×16 to (max_y+1, max_x+1) grid.
    // grid_h/grid_w: if both > 0, the per-batch (Hp, Wp) grid is taken as
    // given (the host already knows it from preprocess), skipping the device
    // amax + D2H sync. Equivalent: Hp==amax_y+1, Wp==amax_x+1 by construction.
    // Only valid for B==1 (the single-image tagger path); pass <=0 for the
    // generic device-derived path.
    torch::Tensor forward(const torch::Tensor& patches,
                          const torch::Tensor& patch_coord,
                          int grid_h = -1,
                          int grid_w = -1);

    torch::Tensor               pos_embed;       // [1, 16, 16, 1152] parameter
    foxburrow::nn::Linear       proj{nullptr};   // 768 → 1152
};
TORCH_MODULE(NaFlexEmbeds);

struct NaFlexAttentionImpl : torch::nn::Module {
    NaFlexAttentionImpl();
    // x: [B, S, 1152]. attn_mask: [B, 1, 1, S] bool, true = keep.
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& attn_mask);
    foxburrow::nn::Linear qkv{nullptr};
    foxburrow::nn::Linear proj{nullptr};
};
TORCH_MODULE(NaFlexAttention);

struct NaFlexMlpImpl : torch::nn::Module {
    NaFlexMlpImpl();
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear fc1{nullptr};
    foxburrow::nn::Linear fc2{nullptr};
};
TORCH_MODULE(NaFlexMlp);

struct NaFlexBlockImpl : torch::nn::Module {
    NaFlexBlockImpl();
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& attn_mask);
    foxburrow::nn::LayerNorm norm1{nullptr};
    NaFlexAttention          attn{nullptr};
    foxburrow::nn::LayerNorm norm2{nullptr};
    NaFlexMlp                mlp{nullptr};
};
TORCH_MODULE(NaFlexBlock);

// ---------- HydraPool head ----------

// Config derived from the saved state_dict's shapes (see HydraPool.for_state in
// the reference Python). For JTP-3 Hydra specifically:
//   attn_dim=2048, head_dim=64, n_classes=7504, mid_blocks=0,
//   ff_ratio=3.0, output_dim=1, tie_kv=false
struct HydraPoolConfig {
    int attn_dim;
    int head_dim;
    int n_classes;
    int input_dim;
    int mid_blocks;
    double ff_ratio;
    int output_dim;
    bool tie_kv;
};

struct HydraPoolImpl : torch::nn::Module {
    explicit HydraPoolImpl(const HydraPoolConfig& cfg);

    // x: [B, S, input_dim] — backbone features
    // attn_mask: [B, 1, 1, S] bool, true = keep
    // Returns [B, n_classes, output_dim] post-SwiGLU
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& attn_mask);

    // After loading, the saved q is ALREADY RMSNorm'd (saved state has
    // `q_normed=True`). So we just store it raw and don't re-apply RMSNorm.

    // Per-class learned queries [n_heads, n_classes, head_dim].
    torch::Tensor q;
    foxburrow::nn::Linear   kv{nullptr};

    // RMSNorm with elementwise_affine=False (no params): we just compute it
    // inline at forward time. Apply to K only at runtime (Q is pre-normed).
    // (qk_norm in the python code is shared but for inference we only use it on K.)

    // Optional feedforward block
    bool has_ff = false;
    foxburrow::nn::LayerNorm ff_norm{nullptr};
    foxburrow::nn::Linear    ff_in{nullptr};    // attn_dim → hidden*2
    foxburrow::nn::Linear    ff_out{nullptr};   // hidden → attn_dim

    // Mid-blocks (zero for JTP-3 Hydra; supported for completeness).
    // Each mid-block: q_proj Linear, q_cls param [n_classes, attn_dim],
    // ff_norm LayerNorm(2*attn_dim, no affine), ff_in Linear(2*attn_dim, 2*hidden),
    // ff_out Linear(hidden, attn_dim).
    // (Not implemented in this minimal port — throw if cfg.mid_blocks > 0.)

    // BatchLinear per-class output projection.
    //   weight: [n_classes, attn_dim, output_dim*2]
    //   bias:   not present in saved state (BatchLinear default bias=False).
    torch::Tensor out_proj_weight;

    HydraPoolConfig cfg_;
    int n_heads_;
};
TORCH_MODULE(HydraPool);

// ---------- Full JTP-3 model ----------

struct NaFlexViTHydraImpl : torch::nn::Module {
    explicit NaFlexViTHydraImpl(const HydraPoolConfig& head_cfg);

    // patches: [B, S, 768] uint8 OR [B, S, 768] float — the model accepts uint8
    //         in the python code (np.copyto into a u8 tensor); for the C++
    //         port we accept the model's native fp16/bf16 dtype and assume
    //         the caller has already converted [0, 1] floats.
    // patch_coord: [B, S, 2] int (y, x) of each patch within the source grid
    // patch_valid: [B, S] bool, true = real patch, false = padding
    // grid_h/grid_w: optional host-known (Hp, Wp) for B==1 — lets the embed
    // skip the device amax + D2H. Pass <=0 to derive from patch_coord.
    // Returns logits [B, n_classes]. Apply sigmoid externally.
    torch::Tensor forward(const torch::Tensor& patches,
                          const torch::Tensor& patch_coord,
                          const torch::Tensor& patch_valid,
                          int grid_h = -1,
                          int grid_w = -1);

    NaFlexEmbeds              embeds{nullptr};
    torch::nn::ModuleList     blocks{nullptr};   // 27 × NaFlexBlock
    foxburrow::nn::LayerNorm  norm{nullptr};
    HydraPool                 attn_pool{nullptr};
};
TORCH_MODULE(NaFlexViTHydra);

// ---------- Loader ----------

struct LoadedJTP3 {
    NaFlexViTHydra model{nullptr};
    std::vector<std::string> tags;
};

LoadedJTP3 build_jtp3_tagger(
    const std::filesystem::path& weights_path,
    torch::Device device,
    c10::ScalarType dtype = c10::kBFloat16);

// ---------- Preprocessing ----------

// Patchify pipeline output: three tensors describing one image.
struct JTP3Patches {
    torch::Tensor patches;       // [1, max_seq_len, 768] dtype/device
    torch::Tensor patch_coord;   // [1, max_seq_len, 2]    int64
    torch::Tensor patch_valid;   // [1, max_seq_len]        bool
    int Hp;                      // number of patch rows (= actual H / 16)
    int Wp;                      // number of patch cols
};

// Run the full preprocessing on a CPU RGBA uint8 [H, W, 4] tensor (or RGB
// [H, W, 3]). Steps:
//   1. Determine target patch grid (Hp, Wp) such that Hp*Wp ≤ max_seq_len and
//      Hp*16 / Wp*16 best matches the source aspect ratio.
//   2. Lanczos-3 resize to (Hp*16, Wp*16).
//   3. Composite alpha over a (configurable, default transparent) background.
//   4. Patchify to [N, 768] uint8.
//   5. Convert to dtype/device. Patches are normalized to [0, 1] in float
//      (consistent with siglip2 inference path).
JTP3Patches jtp3_preprocess(const torch::Tensor& rgba_or_rgb_u8_hwc,
                            torch::Device device,
                            c10::ScalarType dtype = c10::kBFloat16,
                            int max_seq_len = kJTP3MaxSeqLen,
                            int patch_size = kJTP3PatchSize);

// NaFleX sizing rule (get_image_size_for_seq): the largest (Hp, Wp) patch grid
// with Hp*Wp <= max_seq_len preserving the source aspect. Shared by JTP-3 and
// Hydra 3.5, whose preprocessing differs only in kernel and compositing.
std::pair<int, int> jtp3_grid_for_image(int h, int w,
                                        int patch_size, int max_seq_len);

}  // namespace foxburrow
