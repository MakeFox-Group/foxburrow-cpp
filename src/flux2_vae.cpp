#include "foxburrow/attention_plan.hpp"
// Flux2VAE — Black Forest Labs FLUX.2 autoencoder, diffusers-format weights.
//
// The file we load (Comfy-Org/flux2-klein-9b/split_files/vae/flux2-vae.safetensors)
// uses the diffusers key convention:
//   encoder.{conv_in, conv_norm_out, conv_out}
//   encoder.down_blocks.{0..3}.resnets.{0..1}.{norm1,conv1,norm2,conv2,conv_shortcut}
//   encoder.down_blocks.{0..2}.downsamplers.0.conv
//   encoder.mid_block.{resnets.{0,1}, attentions.0}
//   decoder.{conv_in, conv_norm_out, conv_out}
//   decoder.up_blocks.{0..3}.resnets.{0..2}.{...}
//   decoder.up_blocks.{0..2}.upsamplers.0.conv
//   decoder.mid_block.{resnets.{0,1}, attentions.0}
//   {quant_conv, post_quant_conv}
//   bn.{running_mean, running_var, num_batches_tracked}
//
// Channel topology (ch=128, ch_mult=[1,2,4,4], num_res_blocks=2):
//   • encoder downsample levels:
//       L0: 128→128 (2 resnets), then downsample
//       L1: 128→256 (resnet0 shorts 128→256), 256→256; downsample
//       L2: 256→512 (resnet0 shorts 256→512), 512→512; downsample
//       L3: 512→512 (no shortcut, no downsample)
//   • decoder upsample levels (storage order = reversed encoder):
//       L0: 512→512 (3 resnets), upsample
//       L1: 512→512, upsample
//       L2: 512→256 (resnet0 shorts), 256→256, 256→256, upsample
//       L3: 256→128 (resnet0 shorts), 128→128, 128→128, NO upsample

#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/vae_common.hpp"
#include "foxburrow/row_streaming.hpp"
#include "foxburrow/plan_access.hpp"

#include <functional>
#include <stdexcept>
#include <utility>

#include <spdlog/spdlog.h>

namespace foxburrow {

using plan::Dim;

namespace {

// SiLU (swish) activation used by the resnet/attention pre-norms.
inline torch::Tensor swish(const torch::Tensor& x) { return torch::silu(x); }

// Factories shared via vae_common (they construct, never name — key parity is unaffected).
using vae_common::conv3x3;
using vae_common::conv1x1;

// diffusers VAE uses 32 groups everywhere, eps=1e-6.
foxburrow::nn::GroupNorm gn32(int channels) {
    return foxburrow::nn::GroupNorm(/*num_groups=*/32, channels,
                                    /*eps=*/1e-6, /*affine=*/true);
}

}  // namespace

// ---------------------------------------------------------------------------
// ResnetBlock2D
// ---------------------------------------------------------------------------
void Flux2VAEResnetImpl::reset() {
    norm1 = register_module("norm1", gn32(in_ch_));
    conv1 = register_module("conv1", conv3x3(in_ch_, out_ch_));
    norm2 = register_module("norm2", gn32(out_ch_));
    conv2 = register_module("conv2", conv3x3(out_ch_, out_ch_));
    if (in_ch_ != out_ch_) {
        conv_shortcut = register_module("conv_shortcut", conv1x1(in_ch_, out_ch_));
    }
}
torch::Tensor Flux2VAEResnetImpl::forward(const torch::Tensor& x) {
    auto h = conv1->forward(swish(norm1->forward(x)));
    h = conv2->forward(swish(norm2->forward(h)));
    auto residual = (in_ch_ != out_ch_) ? conv_shortcut->forward(x) : x;
    return h + residual;
}

// ---------------------------------------------------------------------------
// AttentionBlock (Linear-based, diffusers convention)
// Single-head full attention across spatial positions: q, k, v are
// [B, C, H, W] → flattened to [B, H*W, C] → linear → SDPA → linear out.
// ---------------------------------------------------------------------------
void Flux2VAEAttentionImpl::reset() {
    group_norm = register_module("group_norm", gn32(channels_));
    to_q       = register_module("to_q",
        foxburrow::nn::Linear(channels_, channels_, /*bias=*/true));
    to_k       = register_module("to_k",
        foxburrow::nn::Linear(channels_, channels_, /*bias=*/true));
    to_v       = register_module("to_v",
        foxburrow::nn::Linear(channels_, channels_, /*bias=*/true));
    // to_out is a Sequential(Linear, Dropout) in diffusers. The Linear lives
    // at index 0; we expose it via a ModuleList so the key becomes
    // `to_out.0.weight` to match the safetensors file.
    to_out = register_module("to_out", torch::nn::ModuleList());
    to_out->push_back(foxburrow::nn::Linear(channels_, channels_, /*bias=*/true));
}
torch::Tensor Flux2VAEAttentionImpl::forward(const torch::Tensor& x) {
    // x: [B, C, H, W]
    const auto B = fb::dim(x, 0), C = fb::dim(x, 1), H = fb::dim(x, 2), W = fb::dim(x, 3);
    auto h = group_norm->forward(x);
    // [B, C, H, W] → [B, H*W, C]
    auto flat = fb::reshape(h, {B, C, H * W}).transpose(1, 2).contiguous();
    auto q = to_q->forward(flat);
    auto k = to_k->forward(flat);
    auto v = to_v->forward(flat);
    // Reshape to [B, 1, H*W, C] so SDPA treats this as single-head.
    auto qh = q.unsqueeze(1);
    auto kh = k.unsqueeze(1);
    auto vh = v.unsqueeze(1);
    auto attn = foxburrow::managed_attention(
        qh, kh, vh, /*attn_mask=*/std::nullopt,
        /*dropout_p=*/0.0, /*is_causal=*/false);
    // [B, 1, H*W, C] → [B, H*W, C]
    auto out = attn.squeeze(1);
    auto* to_out_lin = to_out[0]->as<foxburrow::nn::LinearImpl>();
    out = to_out_lin->forward(out);
    // back to [B, C, H, W] and add the input residual.
    out = fb::reshape(out.transpose(1, 2).contiguous(), {B, C, H, W});
    return x + out;
}

// ---------------------------------------------------------------------------
// MidBlock — diffusers groups resnets and attentions into ModuleLists.
// File keys: resnets.{0,1}.{...}, attentions.0.{...}.
// ---------------------------------------------------------------------------
void Flux2VAEMidBlockImpl::reset() {
    resnets    = register_module("resnets",    torch::nn::ModuleList());
    resnets->push_back(Flux2VAEResnet(channels_, channels_));
    resnets->push_back(Flux2VAEResnet(channels_, channels_));
    attentions = register_module("attentions", torch::nn::ModuleList());
    attentions->push_back(Flux2VAEAttention(channels_));
}
torch::Tensor Flux2VAEMidBlockImpl::forward(const torch::Tensor& x) {
    auto* r0 = resnets[0]->as<Flux2VAEResnetImpl>();
    auto* a0 = attentions[0]->as<Flux2VAEAttentionImpl>();
    auto* r1 = resnets[1]->as<Flux2VAEResnetImpl>();
    auto h = r0->forward(x);
    h = a0->forward(h);
    h = r1->forward(h);
    return h;
}

// ---------------------------------------------------------------------------
// DownBlock2D + UpBlock2D — diffusers' downsamplers/upsamplers are
// ModuleLists with a single element, each containing a `conv`. Torch
// disallows dots in register_module() names so we have to mirror that
// nesting exactly: ModuleList → Conv-wrapper → conv.
// ---------------------------------------------------------------------------
namespace {
struct ConvWrapImpl : torch::nn::Cloneable<ConvWrapImpl> {
    ConvWrapImpl(int in_ch, int out_ch, int stride = 1)
        : in_ch_(in_ch), out_ch_(out_ch), stride_(stride)
    { ConvWrapImpl::reset(); }
    void reset() override {
        // The encoder's stride-2 downsample is diffusers' Downsample2D with
        // padding 0: the input is zero-padded on the right and bottom only, then
        // convolved unpadded. Symmetric padding 1 samples a grid one pixel off
        // and corrupts the latent's borders (seen as a frame on every MOSS
        // hires/img2img pass, the first users of this encoder).
        conv = register_module("conv",
            foxburrow::nn::Conv2d(in_ch_, out_ch_,
                                  /*kernel_size=*/3,
                                  /*stride=*/stride_,
                                  /*padding=*/stride_ == 2 ? 0 : 1));
    }
    torch::Tensor forward(const torch::Tensor& x) {
        if (stride_ == 2)
            return conv->forward(torch::nn::functional::pad(x,
                torch::nn::functional::PadFuncOptions({0, 1, 0, 1}).mode(torch::kConstant).value(0)));
        return conv->forward(x);
    }
    foxburrow::nn::Conv2d conv{nullptr};
    int in_ch_, out_ch_, stride_;
};
TORCH_MODULE(ConvWrap);
}  // namespace

void Flux2VAEDownBlockImpl::reset() {
    resnets = register_module("resnets", torch::nn::ModuleList());
    int ch = in_ch_;
    for (int i = 0; i < num_resnets_; ++i) {
        resnets->push_back(Flux2VAEResnet(ch, out_ch_));
        ch = out_ch_;
    }
    if (with_downsample_) {
        downsamplers = register_module("downsamplers", torch::nn::ModuleList());
        downsamplers->push_back(ConvWrap(out_ch_, out_ch_, /*stride=*/2));
    }
}
torch::Tensor Flux2VAEDownBlockImpl::forward(const torch::Tensor& x) {
    auto h = x;
    for (size_t i = 0; i < resnets->size(); ++i) {
        auto* r = resnets[i]->as<Flux2VAEResnetImpl>();
        h = r->forward(h);
    }
    if (with_downsample_) {
        auto* d = downsamplers[0]->as<ConvWrapImpl>();
        h = d->forward(h);
    }
    return h;
}

void Flux2VAEUpBlockImpl::reset() {
    resnets = register_module("resnets", torch::nn::ModuleList());
    int ch = in_ch_;
    for (int i = 0; i < num_resnets_; ++i) {
        resnets->push_back(Flux2VAEResnet(ch, out_ch_));
        ch = out_ch_;
    }
    if (with_upsample_) {
        upsamplers = register_module("upsamplers", torch::nn::ModuleList());
        upsamplers->push_back(ConvWrap(out_ch_, out_ch_));
    }
}
torch::Tensor Flux2VAEUpBlockImpl::forward(const torch::Tensor& x) {
    auto h = x;
    for (size_t i = 0; i < resnets->size(); ++i) {
        auto* r = resnets[i]->as<Flux2VAEResnetImpl>();
        h = r->forward(h);
    }
    if (with_upsample_) {
        h = at::upsample_nearest2d(h, /*output_size=*/c10::nullopt,
                                   /*scale_factors=*/std::vector<double>{2.0, 2.0});
        auto* u = upsamplers[0]->as<ConvWrapImpl>();
        h = u->forward(h);
    }
    return h;
}

// ---------------------------------------------------------------------------
// Streamed forwards (row_streaming.hpp): the untiled network, layer by layer,
// each convolution in strips and each GroupNorm with whole-tensor statistics.
// ---------------------------------------------------------------------------
namespace {
namespace rs = row_streaming;

// A streamed layer's input: a tensor held whole, or one produced strip by
// strip on demand (`produce(a, b)`: rows [a, b)) and never held.
struct RowSource {
    Dim B, C, H, W;
    torch::Tensor whole;
    std::function<torch::Tensor(const Dim&, const Dim&)> produce;

    static RowSource held(torch::Tensor x) {
        RowSource source{fb::dim(x, 0), fb::dim(x, 1), fb::dim(x, 2), fb::dim(x, 3), torch::Tensor(), nullptr};
        source.whole = std::move(x);
        return source;
    }
    torch::Tensor rows(const Dim& a, const Dim& b) const {
        return whole.defined() ? fb::narrow(whole, 2, a, b - a) : produce(a, b);
    }
    // Drops this source's hold on its tensor (or on what produces it).
    void release() { whole = torch::Tensor(); produce = nullptr; }
};

// One resnet over the whole of `x`. With no shortcut the residual is x
// itself, which must be held: its tensor is updated in place and returned.
// With a shortcut the input is read in one pass (conv1 and conv_shortcut
// together) and released before the second: it may be produced on demand.
torch::Tensor resnet_streamed(Flux2VAEResnetImpl& r, RowSource x) {
    const auto B = x.B, H = x.H, W = x.W;
    const bool shortcut = r.in_ch_ != r.out_ch_;
    if (!shortcut && !x.whole.defined())
        throw std::logic_error("flux2 resnet_streamed: a resnet without a shortcut needs its input held");
    const auto stats1 = rs::group_stats(B, x.C, H, W, *r.norm1, [&](const Dim& a, const Dim& b) { return x.rows(a, b); });
    auto h = fb::empty({B, r.out_ch_, H, W}, x.whole.defined() ? x.whole.options() : stats1.mean.options());
    auto out = shortcut ? fb::empty({B, r.out_ch_, H, W}, h.options()) : x.whole;
    rs::for_strips("flux2_resnet_conv1", H, [&](const rs::Strip& s) {
        torch::Tensor input;
        Dim first;
        fb::narrow(h, 2, s.r0, s.r1 - s.r0).copy_(rs::conv_rows(*r.conv1, H, s, 1, [&](const Dim& a, const Dim& b) {
            input = x.rows(a, b);
            first = a;
            return rs::group_norm_rows(input, *r.norm1, stats1, /*silu=*/true);
        }));
        // (conv2(h) is added to this below: shortcut + h, the same sum as forward's h + shortcut)
        if (shortcut)
            fb::narrow(out, 2, s.r0, s.r1 - s.r0).copy_(
                r.conv_shortcut->forward(fb::narrow(input, 2, s.r0 - first, s.r1 - s.r0)));
    });
    if (shortcut) x.release();
    const auto stats2 = rs::group_stats(h, *r.norm2);
    rs::for_strips("flux2_resnet_conv2", H, [&](const rs::Strip& s) {
        fb::narrow(out, 2, s.r0, s.r1 - s.r0).add_(rs::conv_rows(*r.conv2, H, s, 1, [&](const Dim& a, const Dim& b) {
            return rs::group_norm_rows(fb::narrow(h, 2, a, b - a), *r.norm2, stats2, /*silu=*/true);
        }));
    });
    return out;
}

// conv_norm_out → SiLU → conv_out over the whole of `x`.
torch::Tensor norm_out_streamed(nn::GroupNormImpl& norm, nn::Conv2dImpl& conv, int out_ch, const torch::Tensor& x) {
    const auto B = fb::dim(x, 0), H = fb::dim(x, 2), W = fb::dim(x, 3);
    const auto stats = rs::group_stats(x, norm);
    auto out = fb::empty({B, out_ch, H, W}, x.options());
    rs::for_strips("flux2_norm_out", H, [&](const rs::Strip& s) {
        fb::narrow(out, 2, s.r0, s.r1 - s.r0).copy_(rs::conv_rows(conv, H, s, 1, [&](const Dim& a, const Dim& b) {
            return rs::group_norm_rows(fb::narrow(x, 2, a, b - a), norm, stats, /*silu=*/true);
        }));
    });
    return out;
}

// Rows [a, b) of the nearest 2x upsample of `x`: only the source rows they
// repeat are upsampled.
torch::Tensor upsampled_rows(const torch::Tensor& x, const Dim& a, const Dim& b) {
    const auto s0 = plan::floordiv(a, Dim(2)), s1 = plan::floordiv(b + Dim(1), Dim(2));
    auto doubled = at::upsample_nearest2d(fb::narrow(x, 2, s0, s1 - s0), c10::nullopt,
                                          std::vector<double>{2.0, 2.0});
    return fb::narrow(doubled, 2, a - Dim(2) * s0, b - a);
}

// Output rows `s` of the nearest 2x upsample → conv3x3 of `x`: only the
// source rows its halo reaches are upsampled.
torch::Tensor upsample_rows(ConvWrapImpl& up, const torch::Tensor& x, const rs::Strip& s) {
    return rs::conv_rows(*up.conv, fb::dim(x, 2) * Dim(2), s, 1,
                         [&](const Dim& a, const Dim& b) { return upsampled_rows(x, a, b); });
}

// Nearest 2x upsample → conv3x3 over the whole of `x`, never holding the
// upsampled (pre-conv) tensor whole.
torch::Tensor upsample_streamed(ConvWrapImpl& up, const torch::Tensor& x) {
    const auto B = fb::dim(x, 0), H2 = fb::dim(x, 2) * Dim(2), W = fb::dim(x, 3);
    auto out = fb::empty({B, up.out_ch_, H2, W * Dim(2)}, x.options());
    rs::for_strips("flux2_upsample", H2, [&](const rs::Strip& s) {
        fb::narrow(out, 2, s.r0, s.r1 - s.r0).copy_(upsample_rows(up, x, s));
    });
    return out;
}

// The upsample (2x nearest, then conv3x3) of `x` as a source produced on demand,
// never held: each strip is recomputed from `x` (half the rows, a quarter of
// the size) when read --
// twice, by the reading resnet's stats pass and its conv1 pass (about +10
// TFLOP over a 2048^2 decode, roughly a third more, for about 3 GiB less
// peak). The two passes read different row ranges, so cuDNN may pick another
// algorithm for each: the statistics and the values they normalise can differ
// by rounding (~1e-6 relative), far below what GroupNorm itself resolves.
RowSource upsampled_source(ConvWrapImpl& up, torch::Tensor x) {
    RowSource source{fb::dim(x, 0), up.out_ch_, fb::dim(x, 2) * Dim(2), fb::dim(x, 3) * Dim(2), torch::Tensor(), nullptr};
    // (the reader asks for rows [a, b) already clamped to the tensor: the conv's own halo on each side that is
    // not an edge of [a, b) is the source's edge exactly when a or b is)
    source.produce = [&up, x = std::move(x), rows = source.H](const Dim& a, const Dim& b) {
        const bool first = a == Dim(0), last = b == rows;   // (guards: the reader's strips decide them)
        return upsample_rows(up, x, rs::Strip{a, b, first, last});
    };
    return source;
}

// The encoder's stride-2 downsample (zero row/column added at the bottom and
// right, then an unpadded conv3x3) over the whole of `x`: output row i reads
// input rows 2i..2i+2, the last of them the added zero row at the bottom edge.
torch::Tensor downsample_streamed(ConvWrapImpl& down, const torch::Tensor& x) {
    const auto B = fb::dim(x, 0), H = fb::dim(x, 2), W = fb::dim(x, 3);
    const auto Ho = plan::floordiv(H, Dim(2)), Wo = plan::floordiv(W, Dim(2));
    auto out = fb::empty({B, down.out_ch_, Ho, Wo}, x.options());
    rs::for_strips("flux2_downsample", Ho, [&](const rs::Strip& s) {
        // Rows [2 r0, 2 r1 + 1): ConvWrap's own bottom pad is past them and
        // unread, but for the last strip, where it IS the picture's edge (the
        // rest of the tensor: 2 r1 or 2 r1 + 1 rows).
        const auto a = Dim(2) * s.r0, b = s.last ? H : Dim(2) * s.r1 + Dim(1);
        fb::narrow(out, 2, s.r0, s.r1 - s.r0).copy_(
            fb::narrow(down.forward(fb::narrow(x, 2, a, b - a)), 2, 0, s.r1 - s.r0));
    });
    return out;
}

// A plain stride-1 conv3x3 with no norm in front (conv_in) over the whole of `x`.
torch::Tensor conv_streamed(nn::Conv2dImpl& conv, int out_ch, const torch::Tensor& x) {
    const auto B = fb::dim(x, 0), H = fb::dim(x, 2), W = fb::dim(x, 3);
    auto out = fb::empty({B, out_ch, H, W}, x.options());
    rs::for_strips("flux2_conv_in", H, [&](const rs::Strip& s) {
        fb::narrow(out, 2, s.r0, s.r1 - s.r0).copy_(rs::conv_rows(conv, H, s, 1, [&](const Dim& a, const Dim& b) {
            return fb::narrow(x, 2, a, b - a);
        }));
    });
    return out;
}
}  // namespace

torch::Tensor Flux2VAEEncoderImpl::forward_streamed(const torch::Tensor& x) {
    auto h = conv_streamed(*conv_in, ch_ * ch_mult_[0], x);
    for (size_t i = 0; i < down_blocks->size(); ++i) {
        auto* blk = down_blocks[i]->as<Flux2VAEDownBlockImpl>();
        for (size_t j = 0; j < blk->resnets->size(); ++j)
            h = resnet_streamed(*blk->resnets[j]->as<Flux2VAEResnetImpl>(), RowSource::held(std::move(h)));
        if (blk->with_downsample_) h = downsample_streamed(*blk->downsamplers[0]->as<ConvWrapImpl>(), h);
    }
    // The middle block on the whole /8 latent, as forward: its attention sees
    // the whole picture (it is small at this level).
    h = mid_block->forward(h);
    h = conv_norm_out->forward(h);
    h = swish(h);
    return conv_out->forward(h);
}

torch::Tensor Flux2VAEDecoderImpl::forward_streamed(const torch::Tensor& z) {
    auto h = conv_in->forward(z);
    // The middle block on the whole /8 latent, as forward (global attention).
    h = mid_block->forward(h);
    // An upsample is made only when the next layer needs it held: a resnet
    // that changes the channels reads it strip by strip as it is produced
    // (at the last level that is the largest tensor the decoder would hold).
    ConvWrapImpl* upsample = nullptr;
    for (size_t i = 0; i < up_blocks->size(); ++i) {
        auto* blk = up_blocks[i]->as<Flux2VAEUpBlockImpl>();
        for (size_t j = 0; j < blk->resnets->size(); ++j) {
            auto& resnet = *blk->resnets[j]->as<Flux2VAEResnetImpl>();
            if (upsample && resnet.in_ch_ != resnet.out_ch_) {
                h = resnet_streamed(resnet, upsampled_source(*upsample, std::move(h)));
                upsample = nullptr;
                continue;
            }
            if (upsample) h = upsample_streamed(*std::exchange(upsample, nullptr), h);
            h = resnet_streamed(resnet, RowSource::held(std::move(h)));
        }
        if (blk->with_upsample_) upsample = blk->upsamplers[0]->as<ConvWrapImpl>();
    }
    if (upsample) h = upsample_streamed(*upsample, h);
    return norm_out_streamed(*conv_norm_out, *conv_out, 3, h);
}

// ---------------------------------------------------------------------------
// Flux2VAE — top-level
// ---------------------------------------------------------------------------
void Flux2VAEEncoderImpl::reset() {
    const int n_levels = static_cast<int>(ch_mult_.size());
    conv_in = register_module("conv_in", conv3x3(3, ch_ * ch_mult_[0]));
    down_blocks = register_module("down_blocks", torch::nn::ModuleList());
    {
        int in_ch = ch_ * ch_mult_[0];
        for (int i = 0; i < n_levels; ++i) {
            const int out_ch = ch_ * ch_mult_[i];
            const bool with_ds = (i != n_levels - 1);
            down_blocks->push_back(
                Flux2VAEDownBlock(in_ch, out_ch, num_res_blocks_, with_ds));
            in_ch = out_ch;
        }
    }
    mid_block     = register_module("mid_block",
        Flux2VAEMidBlock(ch_ * ch_mult_.back()));
    conv_norm_out = register_module("conv_norm_out",
        gn32(ch_ * ch_mult_.back()));
    conv_out = register_module("conv_out",
        conv3x3(ch_ * ch_mult_.back(), 2 * z_channels_));
}
torch::Tensor Flux2VAEEncoderImpl::forward(const torch::Tensor& x) {
    auto h = conv_in->forward(x);
    for (size_t i = 0; i < down_blocks->size(); ++i) {
        auto* blk = down_blocks[i]->as<Flux2VAEDownBlockImpl>();
        h = blk->forward(h);
    }
    h = mid_block->forward(h);
    h = conv_norm_out->forward(h);
    h = swish(h);
    return conv_out->forward(h);
}

void Flux2VAEDecoderImpl::reset() {
    const int n_levels = static_cast<int>(ch_mult_.size());
    conv_in   = register_module("conv_in",
        conv3x3(z_channels_, ch_ * ch_mult_.back()));
    mid_block = register_module("mid_block",
        Flux2VAEMidBlock(ch_ * ch_mult_.back()));
    up_blocks = register_module("up_blocks", torch::nn::ModuleList());
    {
        // up_blocks.0 is the deepest level (mirrors reversed encoder).
        int in_ch = ch_ * ch_mult_.back();
        for (int i = 0; i < n_levels; ++i) {
            const int rev = n_levels - 1 - i;
            const int out_ch = ch_ * ch_mult_[rev];
            const bool with_us = (i != n_levels - 1);
            up_blocks->push_back(
                Flux2VAEUpBlock(in_ch, out_ch, num_res_blocks_, with_us));
            in_ch = out_ch;
        }
    }
    conv_norm_out = register_module("conv_norm_out", gn32(ch_ * ch_mult_[0]));
    conv_out      = register_module("conv_out", conv3x3(ch_ * ch_mult_[0], 3));
}
torch::Tensor Flux2VAEDecoderImpl::forward(const torch::Tensor& z) {
    auto h = conv_in->forward(z);
    h = mid_block->forward(h);
    for (size_t i = 0; i < up_blocks->size(); ++i) {
        auto* blk = up_blocks[i]->as<Flux2VAEUpBlockImpl>();
        h = blk->forward(h);
    }
    h = conv_norm_out->forward(h);
    h = swish(h);
    return conv_out->forward(h);
}

void Flux2VAEImpl::reset() {
    constexpr int kCh         = 128;
    constexpr int kZChannels  = 32;
    constexpr int kNumResEnc  = 2;     // encoder
    constexpr int kNumResDec  = 3;     // decoder (= num_res_blocks + 1)
    const std::vector<int> ch_mult = {1, 2, 4, 4};

    bn              = register_module("bn",              Flux2VAEBn(128));
    quant_conv      = register_module("quant_conv",      foxburrow::nn::Conv2d(64, 64, 1));
    post_quant_conv = register_module("post_quant_conv", foxburrow::nn::Conv2d(kZChannels, kZChannels, 1));
    encoder         = register_module("encoder",
        Flux2VAEEncoder(kCh, ch_mult, kNumResEnc, kZChannels));
    decoder         = register_module("decoder",
        Flux2VAEDecoder(kCh, ch_mult, kNumResDec, kZChannels));
}

torch::Tensor Flux2VAEImpl::encode(const torch::Tensor& x_in) {
    auto h = encoder->forward(x_in);             // [B, 64, H/8, W/8]
    h = quant_conv->forward(h);                  // 64 → 64 (1×1)
    // Take mean only (drop logvar half).
    auto mean = h.chunk(2, /*dim=*/1)[0];        // [B, 32, H/8, W/8]
    // Pixel-shuffle 2×2: [B, 32, H/8, W/8] → [B, 128, H/16, W/16].
    // einops: "... c (i pi) (j pj) -> ... (c pi pj) i j"  with pi=pj=2.
    TORCH_CHECK(mean.size(2) % 2 == 0 && mean.size(3) % 2 == 0,
        "Flux2VAE::encode: encoder output spatial dims must be even (got ",
        mean.size(2), "x", mean.size(3), ")");
    const auto B = fb::dim(mean, 0), C = fb::dim(mean, 1);
    const auto half_h = plan::floordiv(fb::dim(mean, 2), Dim(2)), half_w = plan::floordiv(fb::dim(mean, 3), Dim(2));
    auto z = fb::reshape(fb::reshape(mean, {B, C, half_h, 2, half_w, 2})
                 .permute({0, 1, 3, 5, 2, 4}),      // B, C, 2, 2, h, w
                 {B, C * Dim(4), half_h, half_w});
    // BN normalize: (x - mean) / sqrt(var + eps). affine=false → no scale/bias.
    auto m = bn->running_mean.reshape({1, -1, 1, 1});
    auto s = torch::sqrt(bn->running_var.reshape({1, -1, 1, 1}) + bn_eps);
    return (z - m) / s;
}

torch::Tensor Flux2VAEImpl::decode(const torch::Tensor& z_in) {
    // BN inv_normalize: x = z * sqrt(var + eps) + mean.
    auto s = torch::sqrt(bn->running_var.reshape({1, -1, 1, 1}) + bn_eps);
    auto m = bn->running_mean.reshape({1, -1, 1, 1});
    auto z = z_in * s + m;
    // Pixel-unshuffle 2×2: [B, 128, h, w] → [B, 32, h*2, w*2].
    // Inverse of: B, C', h, w  with C' = C * 4 → reshape (B, C, 2, 2, h, w)
    // then permute back to (B, C, h, 2, w, 2) → (B, C, h*2, w*2).
    TORCH_CHECK(z.size(1) % 4 == 0,
        "Flux2VAE::decode: z must have C divisible by 4 (got ", z.size(1), ")");
    const auto B = fb::dim(z, 0), C = plan::floordiv(fb::dim(z, 1), Dim(4));
    const auto hf = fb::dim(z, 2), wf = fb::dim(z, 3);
    z = fb::reshape(fb::reshape(z, {B, C, 2, 2, hf, wf})
         .permute({0, 1, 4, 2, 5, 3}),       // B, C, h, 2, w, 2
         {B, C, hf * Dim(2), wf * Dim(2)});
    auto h = post_quant_conv->forward(z);
    return decoder->forward(h);
}

}  // namespace foxburrow
