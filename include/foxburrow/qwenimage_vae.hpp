#pragma once

// foxburrow::QwenImageVAE — the "Qwen-Image VAE" used by the Anima base model.
//
// This is ComfyUI's Wan 2.1 3D-causal autoencoder (comfy/ldm/wan/vae.py):
// a 16-latent-channel, 8× spatial-downsample VAE built from CausalConv3d +
// RMS_norm + single-head spatial attention. It is video-capable, but Anima
// generates single images (T=1), so this port implements ONLY the T=1 path:
// with no temporal frame-cache the up/down-sample `time_conv`s are never
// exercised and the temporal dimension stays 1 throughout. We still construct
// every submodule (incl. the unused time_convs) so the state dict loads whole.
//
// Pipeline (decode):  z[B,16,h,w]  → conv2(1×1) → decoder → img[B,3,8h,8w] in ~[-1,1]
// Pipeline (encode):  img[B,3,H,W] → encoder → conv1(1×1) → mean[B,16,H/8,W/8]
//
// The DiT-space latent normalization (per-channel Wan2.1 mean/std,
// scale_factor = 1.0) is applied by the CALLER (the pipeline), NOT here —
// decode() expects raw VAE latents and encode() returns raw VAE latents.
//
// Weights are stored bf16 in the file but the VAE runs fp32 in foxburrow
// (cf. zimage load_vae); load() forces fp32. Keys are bare:
//   conv1.*, conv2.*, encoder.*, decoder.*

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/state_dict_loader.hpp"   // LoadStats

#include <torch/torch.h>

#include <vector>

namespace foxburrow {

class Weights;
class StreamedBlockSequence;

// ---------------------------------------------------------------------------
// CausalConv3d — Conv3d with causal temporal padding.
// The reference sets the conv's own temporal padding to 0 and front-pads the
// time axis by 2*padding_t zeros (causal). For T=1 image latents this leaves
// T unchanged. Holds bare `weight`/`bias` params (no-init idiom).
// ---------------------------------------------------------------------------
struct CausalConv3dImpl : torch::nn::Cloneable<CausalConv3dImpl> {
    CausalConv3dImpl(int64_t in_ch, int64_t out_ch,
                     std::vector<int64_t> kernel,           // {kt,kh,kw}
                     std::vector<int64_t> stride = {1, 1, 1},
                     std::vector<int64_t> padding = {0, 0, 0},
                     bool with_bias = true)
        : in_ch_(in_ch), out_ch_(out_ch),
          kernel_(std::move(kernel)), stride_(std::move(stride)),
          padding_(std::move(padding)), with_bias_(with_bias)
    {
        CausalConv3dImpl::reset();
    }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::Tensor weight;
    torch::Tensor bias;
    int64_t in_ch_, out_ch_;
    std::vector<int64_t> kernel_, stride_, padding_;
    bool with_bias_;
};
TORCH_MODULE(CausalConv3d);

// ---------------------------------------------------------------------------
// RMS_norm — Wan VAE channel-wise RMS normalization:
//   F.normalize(x, dim=1) * sqrt(dim) * gamma   (no bias in this checkpoint)
// gamma is stored with the checkpoint's broadcast shape:
//   images=false → [C,1,1,1] (5D tensors),  images=true → [C,1,1] (4D tensors).
// ---------------------------------------------------------------------------
struct WanRMSNormImpl : torch::nn::Cloneable<WanRMSNormImpl> {
    WanRMSNormImpl(int64_t dim, bool images)
        : dim_(dim), images_(images) { WanRMSNormImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::Tensor gamma;
    int64_t dim_;
    bool images_;
};
TORCH_MODULE(WanRMSNorm);

// ---------------------------------------------------------------------------
// ResidualBlock — residual = Sequential(RMS,SiLU,Conv,RMS,SiLU,Dropout,Conv);
// shortcut = CausalConv3d(1) when in!=out else Identity. The SiLU and an Identity
// for the reference's Dropout(0) keep the indices, so keys land at residual.{0,2,3,6}.
// ---------------------------------------------------------------------------
struct WanResidualBlockImpl : torch::nn::Cloneable<WanResidualBlockImpl> {
    WanResidualBlockImpl(int64_t in_dim, int64_t out_dim)
        : in_dim_(in_dim), out_dim_(out_dim) { WanResidualBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList residual{nullptr};
    CausalConv3d          shortcut{nullptr};   // null when in==out (Identity)
    int64_t in_dim_, out_dim_;
};
TORCH_MODULE(WanResidualBlock);

// ---------------------------------------------------------------------------
// AttentionBlock — single-head spatial self-attention over H*W per frame.
//   norm(RMS images=true) → to_qkv(Conv2d 1×1) → sdpa → proj(Conv2d 1×1) + res
// ---------------------------------------------------------------------------
struct WanAttentionBlockImpl : torch::nn::Cloneable<WanAttentionBlockImpl> {
    WanAttentionBlockImpl(int64_t dim) : dim_(dim) { WanAttentionBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    WanRMSNorm          norm{nullptr};
    foxburrow::nn::Conv2d to_qkv{nullptr};
    foxburrow::nn::Conv2d proj{nullptr};
    int64_t dim_;
};
TORCH_MODULE(WanAttentionBlock);

// ---------------------------------------------------------------------------
// Resample — resample = [placeholder(0), Conv2d(1)] (+ time_conv for 3d modes,
// constructed for loading but unused on the T=1 image path).
// mode: 0=upsample2d 1=upsample3d 2=downsample2d 3=downsample3d
// ---------------------------------------------------------------------------
struct WanResampleImpl : torch::nn::Cloneable<WanResampleImpl> {
    WanResampleImpl(int64_t dim, int mode) : dim_(dim), mode_(mode) { WanResampleImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList resample{nullptr};   // [Identity/placeholder, Conv2d]
    CausalConv3d          time_conv{nullptr};  // only for 3d modes; unused (T=1)
    int64_t dim_;
    int     mode_;
};
TORCH_MODULE(WanResample);

// ---------------------------------------------------------------------------
// Encoder3d / Decoder3d — heterogeneous ModuleLists (downsamples/upsamples/
// middle/head) dispatched by dynamic_pointer_cast in forward.
// ---------------------------------------------------------------------------
struct WanEncoderImpl : torch::nn::Cloneable<WanEncoderImpl> {
    WanEncoderImpl(int64_t dim, int64_t z_dim, int64_t image_channels,
                   std::vector<int64_t> dim_mult, int64_t num_res_blocks,
                   std::vector<bool> temperal_downsample)
        : dim_(dim), z_dim_(z_dim), image_channels_(image_channels),
          dim_mult_(std::move(dim_mult)), num_res_blocks_(num_res_blocks),
          temperal_downsample_(std::move(temperal_downsample))
    { WanEncoderImpl::reset(); }
    void reset() override;

    CausalConv3d          conv1{nullptr};
    torch::nn::ModuleList downsamples{nullptr};
    torch::nn::ModuleList middle{nullptr};
    torch::nn::ModuleList head{nullptr};
    int64_t dim_, z_dim_, image_channels_;
    std::vector<int64_t> dim_mult_;
    int64_t num_res_blocks_;
    std::vector<bool> temperal_downsample_;
};
TORCH_MODULE(WanEncoder);

struct WanDecoderImpl : torch::nn::Cloneable<WanDecoderImpl> {
    WanDecoderImpl(int64_t dim, int64_t z_dim, int64_t out_channels,
                   std::vector<int64_t> dim_mult, int64_t num_res_blocks,
                   std::vector<bool> temperal_upsample)
        : dim_(dim), z_dim_(z_dim), out_channels_(out_channels),
          dim_mult_(std::move(dim_mult)), num_res_blocks_(num_res_blocks),
          temperal_upsample_(std::move(temperal_upsample))
    { WanDecoderImpl::reset(); }
    void reset() override;

    CausalConv3d          conv1{nullptr};
    torch::nn::ModuleList middle{nullptr};
    torch::nn::ModuleList upsamples{nullptr};
    torch::nn::ModuleList head{nullptr};
    int64_t dim_, z_dim_, out_channels_;
    std::vector<int64_t> dim_mult_;
    int64_t num_res_blocks_;
    std::vector<bool> temperal_upsample_;
};
TORCH_MODULE(WanDecoder);

// ---------------------------------------------------------------------------
// QwenImageVAE — top-level (= WanVAE). encoder + conv1(1×1) + conv2(1×1) + decoder.
// ---------------------------------------------------------------------------
struct QwenImageVAEImpl : torch::nn::Cloneable<QwenImageVAEImpl> {
    // Anima defaults: dim=96, z_dim=16, dim_mult=[1,2,4,4], num_res_blocks=2,
    // temperal_downsample=[false,true,true], image_channels=3.
    QwenImageVAEImpl(int64_t dim = 96, int64_t z_dim = 16,
                     std::vector<int64_t> dim_mult = {1, 2, 4, 4},
                     int64_t num_res_blocks = 2,
                     std::vector<bool> temperal_downsample = {false, true, true},
                     int64_t image_channels = 3);
    void reset() override {}   // constructed in the ctor body

    // z[B,16,h,w] → image[B,3,8h,8w] in ~[-1,1]. Raw VAE latents (no Wan2.1 norm).
    torch::Tensor decode(const torch::Tensor& z);
    // image[B,3,H,W] in [-1,1] → raw latent MEAN [B,16,H/8,W/8] (no Wan2.1 norm).
    torch::Tensor encode(const torch::Tensor& x);

    // Load bare-key weights; VAE runs fp32 in foxburrow.
    LoadStats load(SafetensorsFile& weights, torch::Device device,
                   c10::ScalarType dtype = torch::kFloat32);

    using StreamBlock = std::pair<std::string, std::shared_ptr<torch::nn::Module>>;
    const std::vector<StreamBlock>& stream_blocks(bool encode) const;
    void begin_stream_session(bool encode, torch::Device device);
    std::shared_ptr<const Weights> stream_host;
    std::shared_ptr<StreamedBlockSequence> stream_session;
    std::string stream_tenant;
    torch::Device execution_device{torch::kCPU};
    std::vector<StreamBlock> encode_blocks_, decode_blocks_;

    WanEncoder   encoder{nullptr};
    CausalConv3d conv1{nullptr};   // z_dim*2 → z_dim*2, 1×1×1 (on moments)
    CausalConv3d conv2{nullptr};   // z_dim   → z_dim,   1×1×1 (pre-decoder)
    WanDecoder   decoder{nullptr};
    int64_t z_dim_;
};
TORCH_MODULE(QwenImageVAE);

}  // namespace foxburrow
