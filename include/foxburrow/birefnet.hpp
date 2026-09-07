#pragma once

// BiRefNet — the rest of the architecture: ASPP modules, decoder blocks,
// lateral blocks, the Decoder, and the BiRefNet wrapper that ties Swin V1 L
// + multi-scale-input + cxt + squeeze_module + decoder together.
//
// Reference: /tmp/bgremove/birefnet.py (the Bria-AI/RMBG-2.0 vendored fork).
// All channel counts here derive from the actual model.safetensors shapes
// inspected earlier, so the layout is exact for RMBG-2.0 (Swin-L backbone,
// mul_scl_ipt='cat', dec_ipt=True/split=True, out_ref=True, ms_supervision=True,
// squeeze_block='BasicDecBlk_x1', dec_att='ASPPDeformable').
//
// Output: list of 4 tensors at strides {32, 16, 8, 1}; the last one is the
// full-resolution raw logit (apply sigmoid externally → alpha matte).

#include "foxburrow/birefnet_deform.hpp"
#include "foxburrow/birefnet_swin.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

// ---------- ASPP ----------

// One branch of ASPPDeformable: DeformableConv2d (varying kernel) + BN + ReLU.
struct ASPPModuleDeformableImpl : torch::nn::Module {
    ASPPModuleDeformableImpl(int in_channels, int planes,
                             int kernel_size, int padding);
    torch::Tensor forward(const torch::Tensor& x);
    DeformableConv2d        atrous_conv{nullptr};
    torch::nn::BatchNorm2d  bn{nullptr};
};
TORCH_MODULE(ASPPModuleDeformable);

// ASPPDeformable from BiRefNet:
//   - 4 deformable branches (k=1, 1, 3, 7)
//   - global-avg-pool + 1×1 conv branch (BN + ReLU)
//   - concat all 5 → 1×1 conv → BN → ReLU → Dropout
struct ASPPDeformableImpl : torch::nn::Module {
    ASPPDeformableImpl(int in_channels, int out_channels);
    torch::Tensor forward(const torch::Tensor& x);

    ASPPModuleDeformable aspp1{nullptr};
    torch::nn::ModuleList aspp_deforms{nullptr};
    torch::nn::Sequential global_avg_pool{nullptr};
    foxburrow::nn::Conv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};

    int inter_channels_;
};
TORCH_MODULE(ASPPDeformable);

// ---------- Decoder blocks ----------

// BasicDecBlk = Conv3x3 → BN → ReLU → ASPPDeformable → Conv3x3 → BN.
// Note: the BiRefNet python applies ReLU between conv_in and dec_att (line
// 1452, "x = self.relu(self.bn_in(self.conv_in(x)))"), so the order is:
//   x = relu(bn_in(conv_in(x)))
//   x = dec_att(x)
//   x = bn_out(conv_out(x))
struct BasicDecBlkImpl : torch::nn::Module {
    BasicDecBlkImpl(int in_channels, int out_channels, int inter_channels = 64);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d  conv_in{nullptr};
    torch::nn::BatchNorm2d bn_in{nullptr};
    ASPPDeformable         dec_att{nullptr};
    foxburrow::nn::Conv2d  conv_out{nullptr};
    torch::nn::BatchNorm2d bn_out{nullptr};
};
TORCH_MODULE(BasicDecBlk);

// BasicLatBlk = 1×1 Conv (identity-style lateral projection).
struct BasicLatBlkImpl : torch::nn::Module {
    BasicLatBlkImpl(int in_channels, int out_channels);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d conv{nullptr};
};
TORCH_MODULE(BasicLatBlk);

// SimpleConvs (ipt_blk): Conv3x3 → Conv3x3.
struct SimpleConvsImpl : torch::nn::Module {
    SimpleConvsImpl(int in_channels, int out_channels, int inter_channels = 64);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d conv1{nullptr};
    foxburrow::nn::Conv2d conv_out{nullptr};
};
TORCH_MODULE(SimpleConvs);

// ---------- Decoder ----------

// BiRefNet's full decoder (the second class definition in birefnet.py, the
// one that USES the config flags above).
struct BiRefNetDecoderImpl : torch::nn::Module {
    // channels in paper order [stage4, stage3, stage2, stage1]. For Swin-L
    // with mul_scl_ipt='cat' that's [3072, 1536, 768, 384].
    explicit BiRefNetDecoderImpl(const std::vector<int>& channels);

    // features = (x, x1, x2, x3, x4) — x is the raw input image (for
    // input-injection), x1..x4 are the backbone outputs (after squeeze on x4).
    // Returns 4 tensors: [m4, m3, m2, p1_out] at strides 32/16/8/1.
    std::vector<torch::Tensor> forward(const std::vector<torch::Tensor>& features);

    // ipt_blk1..5 (SimpleConvs at progressively coarser strides).
    SimpleConvs ipt_blk1{nullptr}, ipt_blk2{nullptr}, ipt_blk3{nullptr},
                ipt_blk4{nullptr}, ipt_blk5{nullptr};

    BasicDecBlk decoder_block1{nullptr}, decoder_block2{nullptr},
                decoder_block3{nullptr}, decoder_block4{nullptr};
    BasicLatBlk lateral_block2{nullptr}, lateral_block3{nullptr},
                lateral_block4{nullptr};

    foxburrow::nn::Conv2d conv_ms_spvn_2{nullptr};
    foxburrow::nn::Conv2d conv_ms_spvn_3{nullptr};
    foxburrow::nn::Conv2d conv_ms_spvn_4{nullptr};

    // gradient-guided attention (out_ref=True). The "pred" branches are
    // training-only outputs, but their weights live in the saved state, so
    // we still construct/register them (and ignore their outputs).
    torch::nn::Sequential gdt_convs_2{nullptr}, gdt_convs_3{nullptr}, gdt_convs_4{nullptr};
    foxburrow::nn::Conv2d gdt_convs_pred_2_0{nullptr};
    foxburrow::nn::Conv2d gdt_convs_pred_3_0{nullptr};
    foxburrow::nn::Conv2d gdt_convs_pred_4_0{nullptr};
    foxburrow::nn::Conv2d gdt_convs_attn_2_0{nullptr};
    foxburrow::nn::Conv2d gdt_convs_attn_3_0{nullptr};
    foxburrow::nn::Conv2d gdt_convs_attn_4_0{nullptr};

    // conv_out1: Sequential containing a single 1×1 Conv (to mirror the
    // python's nn.Sequential(nn.Conv2d(...))).
    foxburrow::nn::Conv2d conv_out1_0{nullptr};

    std::vector<int> channels_;
};
TORCH_MODULE(BiRefNetDecoder);

// ---------- Full BiRefNet model ----------

struct BiRefNetImpl : torch::nn::Module {
    BiRefNetImpl();
    // x: [B, 3, 1024, 1024] in normalized [-imagenet, +imagenet] range.
    // Returns 4 tensors; take outs[-1].sigmoid() for the alpha matte.
    std::vector<torch::Tensor> forward(const torch::Tensor& x);

    SwinTransformer  bb{nullptr};                  // Swin V1 L backbone
    torch::nn::Sequential squeeze_module{nullptr}; // a single BasicDecBlk
    BiRefNetDecoder  decoder{nullptr};
};
TORCH_MODULE(BiRefNet);

// ---------- Loader ----------

struct LoadedBiRefNet {
    BiRefNet model{nullptr};
    // Total parameter + buffer bytes on the device, recorded at load time.
    // Used by BgremoverCache for residency accounting (bytes_on_device).
    std::size_t bytes = 0;
};

// Construct a correctly-shaped BiRefNet on `device` at `dtype`, with NO weights
// loaded and NO file access.
//
// Split out because construction is not just `BiRefNet(); to(device, dtype)` --
// libtorch's Module::to casts integer buffers too, so the Swin attention's
// relative_position_index must be restored to int64 or index_select raises
// "gather(): Expected dtype int32/int64 for index". Any second path that builds
// the module (the host-master phase B in bgremover_cache) MUST come through
// here rather than re-implementing it; doing otherwise reproduced that exact
// crash.
BiRefNet build_birefnet_structure(torch::Device device,
                                  c10::ScalarType dtype = c10::kHalf);

LoadedBiRefNet build_birefnet(const std::filesystem::path& weights_path,
                              torch::Device device,
                              c10::ScalarType dtype = c10::kHalf,
                              std::optional<FileVersion> expected_version = std::nullopt);

// ---------- Preprocessing / postprocessing ----------

// Preprocess a CPU RGBA/RGB uint8 [H, W, C] tensor for the model:
//   1. BILINEAR resize to 1024×1024 (PIL.Resampling.BILINEAR convention)
//   2. ToFloat /255
//   3. ImageNet normalize  (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
// Returns [1, 3, 1024, 1024] on `device` in `dtype`.
torch::Tensor birefnet_preprocess(const torch::Tensor& rgba_or_rgb_u8_hwc,
                                  torch::Device device,
                                  c10::ScalarType dtype);

// Convert a raw logit map [H_lat, W_lat] (whatever the model emits) to a
// uint8 alpha [orig_h, orig_w] resized BILINEAR to the original image size.
// Applies sigmoid + clamp(0..1) + scale to 0..255.
torch::Tensor birefnet_postprocess_alpha(const torch::Tensor& logit_2d,
                                         int orig_h, int orig_w);

}  // namespace foxburrow
