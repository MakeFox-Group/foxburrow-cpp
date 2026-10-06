#include "foxburrow/attention_plan.hpp"
// foxburrow::QwenImageVAE — ComfyUI Wan 2.1 3D-causal VAE, T=1 (image) path.
// Reference: comfy/ldm/wan/vae.py. See qwenimage_vae.hpp for the overview.

#include "foxburrow/qwenimage_vae.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/reduction_plan.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include "foxburrow/state_dict_loader.hpp"

#include <cmath>
#include <memory>

namespace foxburrow {

namespace {

// Run a Sequential-style ModuleList of {WanRMSNorm, CausalConv3d, SiLU, Dropout}
// (used by ResidualBlock.residual and Encoder/Decoder.head). SiLU applies the
// activation; Dropout is identity at inference; both are index placeholders.
torch::Tensor run_seq(const torch::nn::ModuleList& ml, torch::Tensor x) {
    for (const auto& m : *ml) {
        if (auto n = std::dynamic_pointer_cast<WanRMSNormImpl>(m)) {
            x = n->forward(x);
        } else if (auto c = std::dynamic_pointer_cast<CausalConv3dImpl>(m)) {
            x = c->forward(x);
        } else if (std::dynamic_pointer_cast<torch::nn::SiLUImpl>(m)) {
            x = torch::silu(x);
        }
        // Dropout / Identity → no-op at inference.
    }
    return x;
}

// Build a CausalConv3d holder. Wrapping construction in a helper whose params
// are concrete std::vector types lets call sites keep brace-init (`{3,3,3}`):
// libtorch's ModuleHolder perfect-forwarding ctor cannot deduce a braced-init-
// list, but an ordinary function parameter converts one to std::vector fine.
CausalConv3d cconv(int64_t in_ch, int64_t out_ch,
                   std::vector<int64_t> kernel,
                   std::vector<int64_t> stride = {1, 1, 1},
                   std::vector<int64_t> padding = {0, 0, 0}) {
    return std::make_shared<CausalConv3dImpl>(in_ch, out_ch, std::move(kernel),
                                              std::move(stride), std::move(padding));
}

}  // namespace

// ---------------------------------------------------------------------------
// CausalConv3d
// ---------------------------------------------------------------------------
void CausalConv3dImpl::reset() {
    weight = register_parameter(
        "weight", nn::construction_empty({out_ch_, in_ch_, kernel_[0], kernel_[1], kernel_[2]}), /*requires_grad=*/false);
    if (with_bias_)
        bias = register_parameter("bias", nn::construction_empty({out_ch_}), /*requires_grad=*/false);
    else
        bias = register_parameter("bias", {}, /*requires_grad=*/false);
}

torch::Tensor CausalConv3dImpl::forward(const torch::Tensor& x) {
    // T=1 (single-frame image) fast path. Causal front-padding by 2*padding_t
    // zeros followed by a Conv3d (temporal padding 0) collapses, for a single
    // frame, to a Conv2d that uses ONLY the last temporal kernel tap: the two
    // front-padded zeros null taps 0..kt-2, leaving w[:, :, -1]. This is exactly
    // ComfyUI's own `autopad="causal_zero"` fast path and is mathematically
    // identical to the general path below, but avoids materializing the padded
    // [B,C,3,H,W] tensor (a ~1.2 GB transient at the decoder's 96ch/1024² tail)
    // and the heavier 3D conv. Valid only for "same-padding" causal convs
    // (front == kt-1); the stride-2 temporal `time_conv`s never reach here — they
    // are never invoked on the image pipeline.
    if (x.size(2) == 1) {
        TORCH_INTERNAL_ASSERT(2 * padding_[0] == kernel_[0] - 1,
            "CausalConv3d T=1 fast path requires a same-padding causal conv");
        auto w2d = weight.select(2, -1).contiguous();        // [O,I,kh,kw]
        auto x2d = x.select(2, 0);                           // [B,C,H,W]
        auto out = at::conv2d(x2d, w2d, with_bias_ ? bias : torch::Tensor(),
                              /*stride=*/{stride_[1], stride_[2]},
                              /*padding=*/{padding_[1], padding_[2]});
        return out.unsqueeze(2);                             // [B,C,1,H',W']
    }
    // General causal path (any T): front-pad the T axis by 2*padding_t zeros; the
    // conv itself uses temporal padding 0 (spatial padding kept).
    const int64_t front = 2 * padding_[0];
    torch::Tensor xp = x;
    if (front > 0)
        xp = torch::constant_pad_nd(x, {0, 0, 0, 0, front, 0});  // pad T-front
    return at::conv3d(xp, weight, with_bias_ ? bias : torch::Tensor(),
                      /*stride=*/{stride_[0], stride_[1], stride_[2]},
                      /*padding=*/{0, padding_[1], padding_[2]},
                      /*dilation=*/{1, 1, 1}, /*groups=*/1);
}

// ---------------------------------------------------------------------------
// WanRMSNorm — F.normalize(x, dim=1) * sqrt(dim) * gamma
// ---------------------------------------------------------------------------
void WanRMSNormImpl::reset() {
    std::vector<int64_t> shape = images_ ? std::vector<int64_t>{dim_, 1, 1}
                                         : std::vector<int64_t>{dim_, 1, 1, 1};
    gamma = register_parameter("gamma", nn::construction_empty(shape), /*requires_grad=*/false);
}

torch::Tensor WanRMSNormImpl::forward(const torch::Tensor& x) {
    auto norm = reduce_fp32(x.contiguous(), 1, Fp32Reduction::NormTwo, true).clamp_min(1e-12);
    const double scale = std::sqrt(static_cast<double>(dim_));
    return x / norm * scale * gamma;
}

// ---------------------------------------------------------------------------
// WanResidualBlock
// ---------------------------------------------------------------------------
void WanResidualBlockImpl::reset() {
    // residual = Sequential(RMS, SiLU, Conv3, RMS, SiLU, Dropout, Conv3)
    residual = register_module("residual", torch::nn::ModuleList());
    residual->push_back(WanRMSNorm(in_dim_, /*images=*/false));
    residual->push_back(torch::nn::SiLU());
    residual->push_back(cconv(in_dim_, out_dim_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
    residual->push_back(WanRMSNorm(out_dim_, /*images=*/false));
    residual->push_back(torch::nn::SiLU());
    residual->push_back(torch::nn::Dropout(0.0));
    residual->push_back(cconv(out_dim_, out_dim_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));

    if (in_dim_ != out_dim_)
        shortcut = register_module(
            "shortcut", cconv(in_dim_, out_dim_, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}));
}

torch::Tensor WanResidualBlockImpl::forward(const torch::Tensor& x) {
    auto h = run_seq(residual, x);
    auto sc = shortcut ? shortcut->forward(x) : x;
    return h + sc;
}

// ---------------------------------------------------------------------------
// WanAttentionBlock — single-head spatial self-attention per frame.
// ---------------------------------------------------------------------------
void WanAttentionBlockImpl::reset() {
    norm = register_module("norm", WanRMSNorm(dim_, /*images=*/true));
    to_qkv = register_module("to_qkv", foxburrow::nn::Conv2d(dim_, dim_ * 3, 1));
    proj = register_module("proj", foxburrow::nn::Conv2d(dim_, dim_, 1));
}

torch::Tensor WanAttentionBlockImpl::forward(const torch::Tensor& x) {
    auto id = x;
    const int64_t B = x.size(0), C = x.size(1), T = x.size(2), H = x.size(3), W = x.size(4);
    // 'b c t h w -> (b t) c h w'
    auto y = x.permute({0, 2, 1, 3, 4}).reshape({B * T, C, H, W});
    y = norm->forward(y);
    auto qkv = to_qkv->forward(y);              // [BT, 3C, H, W]
    auto parts = qkv.chunk(3, /*dim=*/1);
    const int64_t BT = B * T, HW = H * W;
    auto to_heads = [&](const torch::Tensor& t) {
        // [BT, C, H, W] -> [BT, 1, HW, C]  (single head, head_dim=C)
        return t.reshape({BT, C, HW}).permute({0, 2, 1}).unsqueeze(1).contiguous();
    };
    auto q = to_heads(parts[0]), k = to_heads(parts[1]), v = to_heads(parts[2]);
    auto out = foxburrow::managed_attention(q, k, v);   // [BT,1,HW,C], scale 1/sqrt(C)
    out = out.squeeze(1).permute({0, 2, 1}).reshape({BT, C, H, W});
    out = proj->forward(out);
    out = out.reshape({B, T, C, H, W}).permute({0, 2, 1, 3, 4});
    return out + id;
}

// ---------------------------------------------------------------------------
// WanResample — modes: 0=up2d 1=up3d 2=down2d 3=down3d
// ---------------------------------------------------------------------------
void WanResampleImpl::reset() {
    resample = register_module("resample", torch::nn::ModuleList());
    resample->push_back(torch::nn::Identity());   // index 0: nn.Upsample / ZeroPad2d (no params)
    if (mode_ == 0 || mode_ == 1) {
        // upsample: Conv2d(dim, dim/2, 3, padding=1)
        resample->push_back(foxburrow::nn::Conv2d(dim_, dim_ / 2, 3, /*stride=*/1, /*pad=*/1));
    } else {
        // downsample: Conv2d(dim, dim, 3, stride=2, padding=0) after ZeroPad2d((0,1,0,1))
        resample->push_back(foxburrow::nn::Conv2d(dim_, dim_, 3, /*stride=*/2, /*pad=*/0));
    }
    // time_conv exists only for the 3d modes (unused on the T=1 image path, but
    // present in the checkpoint so it must be constructed for loading).
    if (mode_ == 1)
        time_conv = register_module(
            "time_conv", cconv(dim_, dim_ * 2, {3, 1, 1}, {1, 1, 1}, {1, 0, 0}));
    else if (mode_ == 3)
        time_conv = register_module(
            "time_conv", cconv(dim_, dim_, {3, 1, 1}, {2, 1, 1}, {0, 0, 0}));
}

torch::Tensor WanResampleImpl::forward(const torch::Tensor& x) {
    const int64_t B = x.size(0), C = x.size(1), T = x.size(2), H = x.size(3), W = x.size(4);
    auto conv = std::dynamic_pointer_cast<foxburrow::nn::Conv2dImpl>(resample->ptr(1));
    // 'b c t h w -> (b t) c h w'   (time_conv skipped: T=1 image path)
    auto y = x.permute({0, 2, 1, 3, 4}).reshape({B * T, C, H, W});
    if (mode_ == 0 || mode_ == 1) {
        y = at::upsample_nearest2d(y, {2 * H, 2 * W});   // nearest == nearest-exact for 2×
        y = conv->forward(y);
        const int64_t C2 = C / 2;
        y = y.reshape({B, T, C2, 2 * H, 2 * W}).permute({0, 2, 1, 3, 4});
    } else {
        y = torch::constant_pad_nd(y, {0, 1, 0, 1});     // ZeroPad2d((0,1,0,1))
        y = conv->forward(y);
        const int64_t Ho = y.size(2), Wo = y.size(3);
        y = y.reshape({B, T, C, Ho, Wo}).permute({0, 2, 1, 3, 4});
    }
    return y;
}

// ---------------------------------------------------------------------------
// WanEncoder
// ---------------------------------------------------------------------------
void WanEncoderImpl::reset() {
    std::vector<int64_t> dims{dim_};                       // [dim*1, dim*mult...]
    for (auto u : dim_mult_) dims.push_back(dim_ * u);     // dims = [96,96,192,384,384]

    conv1 = register_module("conv1", cconv(image_channels_, dims[0], {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));

    downsamples = register_module("downsamples", torch::nn::ModuleList());
    int64_t out_dim = dims[0];
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        int64_t in_dim = dims[i];
        out_dim = dims[i + 1];
        for (int64_t r = 0; r < num_res_blocks_; ++r) {
            downsamples->push_back(WanResidualBlock(in_dim, out_dim));
            in_dim = out_dim;
        }
        if (i != dim_mult_.size() - 1) {
            int mode = temperal_downsample_[i] ? 3 /*down3d*/ : 2 /*down2d*/;
            downsamples->push_back(WanResample(out_dim, mode));
        }
    }

    middle = register_module("middle", torch::nn::ModuleList());
    middle->push_back(WanResidualBlock(out_dim, out_dim));
    middle->push_back(WanAttentionBlock(out_dim));
    middle->push_back(WanResidualBlock(out_dim, out_dim));

    head = register_module("head", torch::nn::ModuleList());
    head->push_back(WanRMSNorm(out_dim, /*images=*/false));
    head->push_back(torch::nn::SiLU());
    head->push_back(cconv(out_dim, z_dim_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
}

// ---------------------------------------------------------------------------
// WanDecoder
// ---------------------------------------------------------------------------
void WanDecoderImpl::reset() {
    // dims = [dim*dim_mult[-1]] + dim*reversed(dim_mult) = [384,384,384,192,96]
    std::vector<int64_t> dims{dim_ * dim_mult_.back()};
    for (auto it = dim_mult_.rbegin(); it != dim_mult_.rend(); ++it)
        dims.push_back(dim_ * (*it));

    conv1 = register_module("conv1", cconv(z_dim_, dims[0], {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));

    middle = register_module("middle", torch::nn::ModuleList());
    middle->push_back(WanResidualBlock(dims[0], dims[0]));
    middle->push_back(WanAttentionBlock(dims[0]));
    middle->push_back(WanResidualBlock(dims[0], dims[0]));

    upsamples = register_module("upsamples", torch::nn::ModuleList());
    int64_t out_dim = dims[0];
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        int64_t in_dim = dims[i];
        out_dim = dims[i + 1];
        if (i == 1 || i == 2 || i == 3) in_dim /= 2;   // compensate the upsample channel halving
        for (int64_t r = 0; r < num_res_blocks_ + 1; ++r) {
            upsamples->push_back(WanResidualBlock(in_dim, out_dim));
            in_dim = out_dim;
        }
        if (i != dim_mult_.size() - 1) {
            int mode = temperal_upsample_[i] ? 1 /*up3d*/ : 0 /*up2d*/;
            upsamples->push_back(WanResample(out_dim, mode));
        }
    }

    head = register_module("head", torch::nn::ModuleList());
    head->push_back(WanRMSNorm(out_dim, /*images=*/false));
    head->push_back(torch::nn::SiLU());
    head->push_back(cconv(out_dim, out_channels_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
}

// ---------------------------------------------------------------------------
// QwenImageVAE (top-level WanVAE)
// ---------------------------------------------------------------------------
QwenImageVAEImpl::QwenImageVAEImpl(int64_t dim, int64_t z_dim,
                                   std::vector<int64_t> dim_mult, int64_t num_res_blocks,
                                   std::vector<bool> temperal_downsample, int64_t image_channels)
    : z_dim_(z_dim) {
    std::vector<bool> temperal_upsample(temperal_downsample.rbegin(), temperal_downsample.rend());

    encoder = register_module("encoder",
        WanEncoder(dim, z_dim * 2, image_channels, dim_mult, num_res_blocks, temperal_downsample));
    conv1 = register_module("conv1", cconv(z_dim * 2, z_dim * 2, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}));
    conv2 = register_module("conv2", cconv(z_dim, z_dim, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}));
    decoder = register_module("decoder",
        WanDecoder(dim, z_dim, image_channels, dim_mult, num_res_blocks, temperal_upsample));
    const auto append = [](std::vector<StreamBlock>& blocks, const std::string& prefix,
                           const torch::nn::ModuleList& modules) {
        for (std::size_t i = 0; i < modules->size(); ++i)
            blocks.emplace_back(prefix + std::to_string(i) + ".", modules->ptr(i));
    };
    encode_blocks_ = {{"encoder.conv1.", encoder->conv1.ptr()}};
    append(encode_blocks_, "encoder.downsamples.", encoder->downsamples);
    append(encode_blocks_, "encoder.middle.", encoder->middle);
    encode_blocks_.emplace_back("encoder.head.", encoder->head.ptr());
    encode_blocks_.emplace_back("conv1.", conv1.ptr());
    decode_blocks_ = {{"conv2.", conv2.ptr()}, {"decoder.conv1.", decoder->conv1.ptr()}};
    append(decode_blocks_, "decoder.middle.", decoder->middle);
    append(decode_blocks_, "decoder.upsamples.", decoder->upsamples);
    decode_blocks_.emplace_back("decoder.head.", decoder->head.ptr());
}

const std::vector<QwenImageVAEImpl::StreamBlock>& QwenImageVAEImpl::stream_blocks(bool encode) const {
    return encode ? encode_blocks_ : decode_blocks_;
}

void QwenImageVAEImpl::begin_stream_session(bool encode, torch::Device device) {
    if (!stream_host || stream_session)
        throw std::logic_error("Qwen VAE streaming requires an idle prepared representation");
    std::vector<StreamedBlockSequence::Block> blocks;
    for (const auto& [prefix, module] : stream_blocks(encode)) {
        std::vector<std::pair<torch::Tensor, std::string>> tensors;
        const auto collect = [&](auto entries) {
            for (const auto& entry : entries) {
                const auto& target = entry.value();
                if (!target.defined() || !target.numel()) continue;
                const auto* source = stream_host->get(prefix + entry.key());
                if (!source || source->sizes() != target.sizes() || source->scalar_type() != target.scalar_type())
                    throw std::logic_error("Qwen VAE prepared source differs: " + prefix + entry.key());
                tensors.emplace_back(target, prefix + entry.key());
            }
        };
        collect(module->named_parameters(true)); collect(module->named_buffers(true));
        blocks.push_back({prefix, module, "anima-vae-block",
            [tensors, device](const Weights& weights) {
                for (const auto& [target, key] : tensors) {
                    const auto* source = weights.get(key);
                    if (!source || source->sizes() != target.sizes() || source->scalar_type() != target.scalar_type())
                        throw std::logic_error("stream block lease differs from its exact representation: " + key);
                    bind_inference_tensor(target, transfer_prepared_tensor(*source, device));
                }
            },
            [tensors] {
                for (const auto& [target, key] : tensors) {
                    (void)key;
                    bind_inference_tensor(target, at::empty_strided(target.sizes(), target.strides(),
                        target.options().device(at::kMeta)));
                }
            }});
    }
    stream_session = std::make_shared<StreamedBlockSequence>(stream_host, device,
        stream_host->dtype(), stream_tenant, std::move(blocks));
}

namespace {
torch::Tensor run_vae_block(const std::shared_ptr<torch::nn::Module>& block, const torch::Tensor& x) {
    if (const auto conv = std::dynamic_pointer_cast<CausalConv3dImpl>(block)) return conv->forward(x);
    if (const auto residual = std::dynamic_pointer_cast<WanResidualBlockImpl>(block)) return residual->forward(x);
    if (const auto attention = std::dynamic_pointer_cast<WanAttentionBlockImpl>(block)) return attention->forward(x);
    if (const auto resample = std::dynamic_pointer_cast<WanResampleImpl>(block)) return resample->forward(x);
    if (const auto head = std::dynamic_pointer_cast<torch::nn::ModuleListImpl>(block))
        return run_seq(torch::nn::ModuleList(head), x);
    throw std::logic_error("Qwen VAE execution encountered an undeclared block");
}
}

torch::Tensor QwenImageVAEImpl::decode(const torch::Tensor& z) {
    // Accept [B,16,h,w] (T=1 image) or [B,16,1,h,w]; promote 4D → 5D with T=1.
    torch::NoGradGuard ng;
    torch::Tensor z5;
    if (z.dim() == 4) {
        z5 = z.unsqueeze(2);                       // [B,16,1,h,w]
    } else if (z.dim() == 5) {
        // T > 1 is VIDEO (Wan 2.1 VAE, 4x temporal / 8x spatial). Every conv here is
        // a genuine causal Conv3d, so a whole-clip forward is correct as written —
        // frame t only ever sees frames <= t. The per-chunk feature cache the 2.2
        // VAE carries is a MEMORY optimisation for decoding a clip in pieces, not a
        // correctness requirement for decoding it in one pass.
        z5 = z;
    } else {
        TORCH_CHECK(false, "QwenImageVAE::decode expects a 4D or 5D latent; got dim=", z.dim());
    }
    if (stream_host && !stream_session) throw std::logic_error("Qwen VAE decode has no streaming session");
    auto x = z5;
    const auto& blocks = stream_blocks(false);
    const auto step = [&](std::size_t i) { x = run_vae_block(blocks[i].second, x); };
    if (stream_session) stream_session->run(0, blocks.size(), step);
    else for (std::size_t i = 0; i < blocks.size(); ++i) step(i);
    // Preserve the still-image contract (4D in -> 4D out) and hand video back 5D.
    return (z.dim() == 4 || x.size(2) == 1) ? x.squeeze(2) : x;
}

torch::Tensor QwenImageVAEImpl::encode(const torch::Tensor& x) {
    // Accept [B,3,H,W] (T=1 image) or [B,3,1,H,W]; promote 4D → 5D with T=1.
    torch::NoGradGuard ng;
    torch::Tensor x5;
    if (x.dim() == 4) {
        x5 = x.unsqueeze(2);                       // [B,3,1,H,W]
    } else if (x.dim() == 5) {
        // T > 1 = video; see decode() for why a single causal pass is correct.
        x5 = x;
    } else {
        TORCH_CHECK(false, "QwenImageVAE::encode expects a 4D or 5D image; got dim=", x.dim());
    }
    if (stream_host && !stream_session) throw std::logic_error("Qwen VAE encode has no streaming session");
    auto h = x5;
    const auto& blocks = stream_blocks(true);
    const auto step = [&](std::size_t i) { h = run_vae_block(blocks[i].second, h); };
    if (stream_session) stream_session->run(0, blocks.size(), step);
    else for (std::size_t i = 0; i < blocks.size(); ++i) step(i);
    auto mu = h.chunk(2, /*dim=*/1)[0]; // first 16 channels = mean (deterministic)
    // Still image in -> 4D out (Anima's contract); video in -> keep the time axis.
    return (x.dim() == 4 || mu.size(2) == 1) ? mu.squeeze(2) : mu;
}

LoadStats QwenImageVAEImpl::load(SafetensorsFile& weights, torch::Device device,
                                 c10::ScalarType /*dtype*/) {
    // VAEs are numerically sensitive → always fp32 (the dtype arg is ignored on
    // purpose). The streamed loader writes each param via cudaMemcpyAsync into
    // dst.data_ptr(), so the module must already live on the target device in
    // the destination dtype before the copy — move it here first.
    //
    // WEIGHTS, not Transient (section 0.1), and it must cover the .to() as well
    // as the copy: the .to() is what actually ALLOCATES here (the streamed
    // loader only writes into storage that already exists), so scoping just the
    // copy would tag nothing. An fp32 VAE is the largest-per-parameter resident
    // the fleet holds, which makes landing it outside the arena expensive.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    this->to(device, torch::kFloat32);
    // Keys are bare (top-level conv1/conv2/encoder./decoder.), no prefix.
    return load_state_dict_with_prefix(*this, weights, /*prefix=*/"", device, torch::kFloat32);
}

}  // namespace foxburrow
