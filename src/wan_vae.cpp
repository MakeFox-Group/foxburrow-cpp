// foxburrow::WanVAE — Wan 2.2 3D-causal video autoencoder (48ch latent,
// 16× spatial / 4× temporal). Reference: comfy/ldm/wan/vae2_2.py (+ the
// CausalConv3d / RMS_norm / AttentionBlock primitives in comfy/ldm/wan/vae.py).
// See wan_vae.hpp for the architecture / cache overview.

#include "foxburrow/wan_vae.hpp"

#include "foxburrow/state_dict_loader.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <utility>

namespace foxburrow {

namespace {

// Build a Wan22CausalConv3d holder. Wrapping construction in a helper whose
// params are concrete std::vector types lets call sites keep brace-init
// (`{3,3,3}`): libtorch's ModuleHolder perfect-forwarding ctor cannot deduce a
// braced-init-list, but an ordinary function parameter converts one fine.
Wan22CausalConv3d cconv(int64_t in_ch, int64_t out_ch,
                        std::vector<int64_t> kernel,
                        std::vector<int64_t> stride  = {1, 1, 1},
                        std::vector<int64_t> padding = {0, 0, 0}) {
    return std::make_shared<Wan22CausalConv3dImpl>(
        in_ch, out_ch, std::move(kernel), std::move(stride), std::move(padding));
}

// The cache-write protocol shared by every cached CausalConv3d call site:
// snapshot the last ≤CACHE_T frames of the conv's INPUT *before* the conv runs.
// When the chunk is a single frame and a real tensor is already cached, the
// previous cache's LAST frame is prepended so the stored snapshot is always two
// frames deep (the reference's "cache last frame of last two chunk").
//
// `rep_zero_pad` covers Resample::upsample3d's extra branch: when the existing
// slot is the "Rep" sentinel the prepended frame is zeros instead.
torch::Tensor snapshot_cache(const torch::Tensor& x,
                             const Wan22FeatSlot& slot,
                             bool rep_zero_pad = false) {
    const int64_t t = x.size(2);
    const int64_t keep = std::min<int64_t>(kWan22CacheT, t);
    auto cache_x = x.narrow(2, t - keep, keep).clone();
    if (cache_x.size(2) < 2) {
        if (slot.kind == Wan22FeatSlot::Kind::Data) {
            auto last = slot.data.narrow(2, slot.data.size(2) - 1, 1).to(cache_x.device());
            cache_x = torch::cat({last, cache_x}, /*dim=*/2);
        } else if (rep_zero_pad && slot.kind == Wan22FeatSlot::Kind::Rep) {
            cache_x = torch::cat({torch::zeros_like(cache_x), cache_x}, /*dim=*/2);
        }
    }
    return cache_x;
}

// Fetch the left-context tensor a cached conv should consume. "Rep"/Empty slots
// contribute no context (the conv falls back to zero front-padding).
const torch::Tensor& slot_data(const Wan22FeatSlot& slot) {
    static const torch::Tensor kNone;
    return slot.kind == Wan22FeatSlot::Kind::Data ? slot.data : kNone;
}

// Bounds-checked slot access. The list is sized by count_conv3d(), which counts
// residual `shortcut` convs that never consume a slot — so it is always a
// little larger than the number of cached calls. An overrun would mean the
// execution order diverged from the reference.
Wan22FeatSlot& slot_at(Wan22FeatCache& cache, int64_t idx) {
    TORCH_CHECK(idx >= 0 && static_cast<std::size_t>(idx) < cache.size(),
                "Wan2.2 VAE feat_cache overrun: idx=", idx, " size=", cache.size());
    return cache[static_cast<std::size_t>(idx)];
}

void store_slot(Wan22FeatCache& cache, int64_t idx, torch::Tensor t) {
    cache[static_cast<std::size_t>(idx)].kind = Wan22FeatSlot::Kind::Data;
    cache[static_cast<std::size_t>(idx)].data = std::move(t);
}

// Run one cached CausalConv3d: snapshot → conv (old cache as left context) →
// store the snapshot → bump the execution-order counter. Uncached when
// `cache == nullptr`.
torch::Tensor run_cached_conv(Wan22CausalConv3dImpl& conv, const torch::Tensor& x,
                              Wan22FeatCache* cache, int64_t* idx) {
    if (cache == nullptr) return conv.forward(x);
    const int64_t i = *idx;
    auto& slot = slot_at(*cache, i);
    auto cache_x = snapshot_cache(x, slot);
    auto out = conv.forward(x, slot_data(slot));
    store_slot(*cache, i, std::move(cache_x));
    ++(*idx);
    return out;
}

// Sequential-style ModuleList of {Wan22RMSNorm, Wan22CausalConv3d, SiLU,
// Dropout} — Wan22ResidualBlock::residual and Encoder/Decoder::head. SiLU
// applies the activation; Dropout/Identity are inference no-ops kept purely as
// index placeholders so checkpoint keys line up.
torch::Tensor run_seq(const torch::nn::ModuleList& ml, torch::Tensor x,
                      Wan22FeatCache* cache, int64_t* idx) {
    for (const auto& m : *ml) {
        if (auto n = std::dynamic_pointer_cast<Wan22RMSNormImpl>(m)) {
            x = n->forward(x);
        } else if (auto c = std::dynamic_pointer_cast<Wan22CausalConv3dImpl>(m)) {
            x = run_cached_conv(*c, x, cache, idx);
        } else if (std::dynamic_pointer_cast<torch::nn::SiLUImpl>(m)) {
            x = torch::silu(x);
        }
        // Dropout / Identity → no-op at inference.
    }
    return x;
}

// Block-level ModuleList of {Wan22ResidualBlock, Wan22AttentionBlock,
// Wan22Resample} — the `middle` stacks and the inner down/upsample stacks.
torch::Tensor run_blocks(const torch::nn::ModuleList& ml, torch::Tensor x,
                         Wan22FeatCache* cache, int64_t* idx) {
    for (const auto& m : *ml) {
        if (auto rb = std::dynamic_pointer_cast<Wan22ResidualBlockImpl>(m)) {
            x = rb->forward(x, cache, idx);
        } else if (auto at = std::dynamic_pointer_cast<Wan22AttentionBlockImpl>(m)) {
            x = at->forward(x);
        } else if (auto rs = std::dynamic_pointer_cast<Wan22ResampleImpl>(m)) {
            x = rs->forward(x, cache, idx);
        }
    }
    return x;
}

}  // namespace

// ---------------------------------------------------------------------------
// Wan22CausalConv3d
// ---------------------------------------------------------------------------
void Wan22CausalConv3dImpl::reset() {
    weight = register_parameter(
        "weight", torch::empty({out_ch_, in_ch_, kernel_[0], kernel_[1], kernel_[2]}));
    if (with_bias_)
        bias = register_parameter("bias", torch::empty({out_ch_}));
    else
        bias = register_parameter("bias", {}, /*requires_grad=*/false);
}

torch::Tensor Wan22CausalConv3dImpl::forward(const torch::Tensor& x,
                                             const torch::Tensor& cache_x) {
    // Fast path, byte-for-byte ComfyUI's `autopad="causal_zero"`: with no left
    // context and a single frame, every temporal tap but the last is multiplied
    // by a padded zero frame, so the op is a Conv2d on w[:, :, -1]. This avoids
    // materializing the padded [B,C,kt,H,W] transient (huge at 1024²+ decoder
    // widths) and the heavier 3D conv.
    if (!cache_x.defined() && x.size(2) == 1) {
        auto w2d = weight.select(2, kernel_[0] - 1).contiguous();   // [O,I,kh,kw]
        auto x2d = x.select(2, 0);                                  // [B,C,H,W]
        auto out = at::conv2d(x2d, w2d, with_bias_ ? bias : torch::Tensor(),
                              /*stride=*/{stride_[1], stride_[2]},
                              /*padding=*/{padding_[1], padding_[2]});
        return out.unsqueeze(2);                                    // [B,C,1,H',W']
    }

    // General causal path. `_padding = 2 * padding_t` frames of left context are
    // required; whatever the cache supplies is consumed first, the remainder is
    // zeros. The conv itself runs with temporal padding 0 (spatial kept).
    torch::Tensor xp = x;
    // NB: the reference gates the whole prepend on `_padding > 0` — a conv with
    // zero temporal padding (the downsample3d time_conv) ignores any cache and
    // is fed a pre-concatenated tensor by its caller instead.
    const int64_t front_total = 2 * padding_[0];
    if (front_total > 0) {
        int64_t zeros_needed = front_total;
        if (cache_x.defined())
            zeros_needed = std::max<int64_t>(0, front_total - cache_x.size(2));
        std::vector<torch::Tensor> parts;
        if (zeros_needed > 0) {
            auto shape = x.sizes().vec();
            shape[2] = zeros_needed;
            parts.push_back(torch::zeros(shape, x.options()));
        }
        if (cache_x.defined()) parts.push_back(cache_x.to(x.device()));
        parts.push_back(x);
        xp = parts.size() == 1 ? parts[0] : torch::cat(parts, /*dim=*/2);
    }
    return at::conv3d(xp, weight, with_bias_ ? bias : torch::Tensor(),
                      /*stride=*/{stride_[0], stride_[1], stride_[2]},
                      /*padding=*/{0, padding_[1], padding_[2]},
                      /*dilation=*/{1, 1, 1}, /*groups=*/1);
}

// ---------------------------------------------------------------------------
// Wan22RMSNorm — F.normalize(x, dim=1) * sqrt(dim) * gamma
// ---------------------------------------------------------------------------
void Wan22RMSNormImpl::reset() {
    std::vector<int64_t> shape = images_ ? std::vector<int64_t>{dim_, 1, 1}
                                         : std::vector<int64_t>{dim_, 1, 1, 1};
    gamma = register_parameter("gamma", torch::empty(shape));
}

torch::Tensor Wan22RMSNormImpl::forward(const torch::Tensor& x) {
    auto norm = x.norm(2, /*dim=*/1, /*keepdim=*/true).clamp_min(1e-12);
    const double scale = std::sqrt(static_cast<double>(dim_));
    return x / norm * scale * gamma;
}

// ---------------------------------------------------------------------------
// Wan22ResidualBlock
// ---------------------------------------------------------------------------
void Wan22ResidualBlockImpl::reset() {
    // residual = Sequential(RMS, SiLU, Conv3, RMS, SiLU, Dropout, Conv3)
    // → checkpoint keys residual.{0,3}.gamma and residual.{2,6}.{weight,bias}.
    residual = register_module("residual", torch::nn::ModuleList());
    residual->push_back(Wan22RMSNorm(in_dim_, /*images=*/false));
    residual->push_back(torch::nn::SiLU());
    residual->push_back(cconv(in_dim_, out_dim_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
    residual->push_back(Wan22RMSNorm(out_dim_, /*images=*/false));
    residual->push_back(torch::nn::SiLU());
    residual->push_back(torch::nn::Dropout(0.0));
    residual->push_back(cconv(out_dim_, out_dim_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));

    if (in_dim_ != out_dim_)
        shortcut = register_module(
            "shortcut", cconv(in_dim_, out_dim_, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}));
}

torch::Tensor Wan22ResidualBlockImpl::forward(const torch::Tensor& x,
                                              Wan22FeatCache* cache, int64_t* idx) {
    auto h = run_seq(residual, x, cache, idx);
    // The shortcut conv is invoked UNCACHED in the reference (plain module call
    // with no cache_list), so it consumes no feat_idx slot.
    auto sc = shortcut ? shortcut->forward(x) : x;
    return h + sc;
}

// ---------------------------------------------------------------------------
// Wan22AttentionBlock — single-head spatial self-attention per frame.
// ---------------------------------------------------------------------------
void Wan22AttentionBlockImpl::reset() {
    norm   = register_module("norm", Wan22RMSNorm(dim_, /*images=*/true));
    to_qkv = register_module("to_qkv", foxburrow::nn::Conv2d(dim_, dim_ * 3, 1));
    proj   = register_module("proj", foxburrow::nn::Conv2d(dim_, dim_, 1));
}

torch::Tensor Wan22AttentionBlockImpl::forward(const torch::Tensor& x) {
    auto id = x;
    const int64_t B = x.size(0), C = x.size(1), T = x.size(2),
                  H = x.size(3), W = x.size(4);
    // 'b c t h w -> (b t) c h w'
    auto y = x.permute({0, 2, 1, 3, 4}).reshape({B * T, C, H, W});
    y = norm->forward(y);
    auto qkv   = to_qkv->forward(y);            // [BT, 3C, H, W]
    auto parts = qkv.chunk(3, /*dim=*/1);
    const int64_t BT = B * T, HW = H * W;
    auto to_heads = [&](const torch::Tensor& t) {
        // [BT, C, H, W] → [BT, 1, HW, C]  (single head, head_dim = C)
        return t.reshape({BT, C, HW}).permute({0, 2, 1}).unsqueeze(1).contiguous();
    };
    auto q = to_heads(parts[0]), k = to_heads(parts[1]), v = to_heads(parts[2]);
    auto out = at::scaled_dot_product_attention(q, k, v);   // scale 1/sqrt(C)
    out = out.squeeze(1).permute({0, 2, 1}).reshape({BT, C, H, W});
    out = proj->forward(out);
    out = out.reshape({B, T, C, H, W}).permute({0, 2, 1, 3, 4});
    return out + id;
}

// ---------------------------------------------------------------------------
// Wan22Resample
// ---------------------------------------------------------------------------
void Wan22ResampleImpl::reset() {
    resample = register_module("resample", torch::nn::ModuleList());
    // index 0 is nn.Upsample (up) or nn.ZeroPad2d (down) — parameter-free.
    resample->push_back(torch::nn::Identity());
    if (mode_ == Wan22ResampleMode::Upsample2D || mode_ == Wan22ResampleMode::Upsample3D) {
        // Wan 2.2 keeps the channel count here (Wan 2.1 halved it).
        resample->push_back(foxburrow::nn::Conv2d(dim_, dim_, 3, /*stride=*/1, /*pad=*/1));
    } else {
        resample->push_back(foxburrow::nn::Conv2d(dim_, dim_, 3, /*stride=*/2, /*pad=*/0));
    }
    if (mode_ == Wan22ResampleMode::Upsample3D)
        time_conv = register_module(
            "time_conv", cconv(dim_, dim_ * 2, {3, 1, 1}, {1, 1, 1}, {1, 0, 0}));
    else if (mode_ == Wan22ResampleMode::Downsample3D)
        time_conv = register_module(
            "time_conv", cconv(dim_, dim_, {3, 1, 1}, {2, 1, 1}, {0, 0, 0}));
}

torch::Tensor Wan22ResampleImpl::forward(const torch::Tensor& x_in,
                                         Wan22FeatCache* cache, int64_t* idx) {
    // b/c/t/h/w are snapshot at ENTRY — the upsample3d reshape below uses the
    // PRE-time_conv temporal size, exactly as the reference does.
    const int64_t B = x_in.size(0), C = x_in.size(1), T0 = x_in.size(2),
                  H = x_in.size(3), W = x_in.size(4);
    auto x = x_in;

    if (mode_ == Wan22ResampleMode::Upsample3D && cache != nullptr) {
        const int64_t i = *idx;
        auto& slot = slot_at(*cache, i);
        if (slot.kind == Wan22FeatSlot::Kind::Empty) {
            // FIRST call: plant the "Rep" sentinel and skip time_conv entirely,
            // so this chunk's temporal size is left untouched.
            slot.kind = Wan22FeatSlot::Kind::Rep;
            slot.data = torch::Tensor();
            ++(*idx);
        } else {
            auto cache_x = snapshot_cache(x, slot, /*rep_zero_pad=*/true);
            // "Rep" → run time_conv with zero front-padding only.
            x = (slot.kind == Wan22FeatSlot::Kind::Rep)
                    ? time_conv->forward(x)
                    : time_conv->forward(x, slot.data);
            store_slot(*cache, i, std::move(cache_x));
            ++(*idx);
            // Interleave the doubled channel axis into doubled frames:
            //   [B, 2C, T, H, W] → [B, 2, C, T, H, W] → stack@3 → [B, C, 2T, H, W]
            x = x.reshape({B, 2, C, T0, H, W});
            x = torch::stack({x.select(1, 0), x.select(1, 1)}, /*dim=*/3);
            x = x.reshape({B, C, T0 * 2, H, W});
        }
    }

    const int64_t T = x.size(2);
    // 'b c t h w -> (b t) c h w'
    auto y = x.permute({0, 2, 1, 3, 4}).reshape({B * T, C, x.size(3), x.size(4)});
    auto conv = std::dynamic_pointer_cast<foxburrow::nn::Conv2dImpl>(resample->ptr(1));
    if (mode_ == Wan22ResampleMode::Upsample2D || mode_ == Wan22ResampleMode::Upsample3D) {
        // nearest-exact == nearest for an exact 2× integer scale.
        y = at::upsample_nearest2d(y, {2 * y.size(2), 2 * y.size(3)});
        y = conv->forward(y);
    } else {
        y = torch::constant_pad_nd(y, {0, 1, 0, 1});   // ZeroPad2d((0,1,0,1))
        y = conv->forward(y);
    }
    const int64_t Co = y.size(1), Ho = y.size(2), Wo = y.size(3);
    x = y.reshape({B, T, Co, Ho, Wo}).permute({0, 2, 1, 3, 4});

    if (mode_ == Wan22ResampleMode::Downsample3D && cache != nullptr) {
        const int64_t i = *idx;
        auto& slot = slot_at(*cache, i);
        if (slot.kind == Wan22FeatSlot::Kind::Empty) {
            // FIRST call: cache the whole tensor, perform NO temporal conv.
            store_slot(*cache, i, x.clone());
            ++(*idx);
        } else {
            auto cache_x = x.narrow(2, x.size(2) - 1, 1).clone();
            auto prev    = slot.data.narrow(2, slot.data.size(2) - 1, 1);
            x = time_conv->forward(torch::cat({prev, x}, /*dim=*/2));
            store_slot(*cache, i, std::move(cache_x));
            ++(*idx);
        }
    }
    return x;
}

// ---------------------------------------------------------------------------
// Wan22AvgDown3D / Wan22DupUp3D — parameter-free residual shortcuts.
// ---------------------------------------------------------------------------
Wan22AvgDown3DImpl::Wan22AvgDown3DImpl(int64_t in_channels, int64_t out_channels,
                                       int64_t factor_t, int64_t factor_s)
    : in_channels_(in_channels), out_channels_(out_channels),
      factor_t_(factor_t), factor_s_(factor_s),
      factor_(factor_t * factor_s * factor_s), group_size_(0) {
    TORCH_CHECK(in_channels_ * factor_ % out_channels_ == 0,
                "Wan22AvgDown3D: in_channels*factor must be divisible by out_channels");
    group_size_ = in_channels_ * factor_ / out_channels_;
}

torch::Tensor Wan22AvgDown3DImpl::forward(const torch::Tensor& x_in) {
    // Front-pad T up to a multiple of factor_t (causal: pad at the FRONT).
    const int64_t pad_t = (factor_t_ - x_in.size(2) % factor_t_) % factor_t_;
    auto x = pad_t > 0 ? torch::constant_pad_nd(x_in, {0, 0, 0, 0, pad_t, 0}) : x_in;
    const int64_t B = x.size(0), C = x.size(1), T = x.size(2),
                  H = x.size(3), W = x.size(4);
    x = x.view({B, C, T / factor_t_, factor_t_,
                H / factor_s_, factor_s_, W / factor_s_, factor_s_});
    x = x.permute({0, 1, 3, 5, 7, 2, 4, 6}).contiguous();
    x = x.view({B, C * factor_, T / factor_t_, H / factor_s_, W / factor_s_});
    x = x.view({B, out_channels_, group_size_,
                T / factor_t_, H / factor_s_, W / factor_s_});
    return x.mean(/*dim=*/2);
}

Wan22DupUp3DImpl::Wan22DupUp3DImpl(int64_t in_channels, int64_t out_channels,
                                   int64_t factor_t, int64_t factor_s)
    : in_channels_(in_channels), out_channels_(out_channels),
      factor_t_(factor_t), factor_s_(factor_s),
      factor_(factor_t * factor_s * factor_s), repeats_(0) {
    TORCH_CHECK(out_channels_ * factor_ % in_channels_ == 0,
                "Wan22DupUp3D: out_channels*factor must be divisible by in_channels");
    repeats_ = out_channels_ * factor_ / in_channels_;
}

torch::Tensor Wan22DupUp3DImpl::forward(const torch::Tensor& x_in, bool first_chunk) {
    auto x = x_in.repeat_interleave(repeats_, /*dim=*/1);
    // Sizes are taken from the 5D tensor BEFORE the view (Python evaluates the
    // view() arguments first) — B, T, H, W of the repeat_interleave result.
    const int64_t B = x.size(0), T = x.size(2), H = x.size(3), W = x.size(4);
    x = x.view({B, out_channels_, factor_t_, factor_s_, factor_s_, T, H, W});
    // → [B, out, T, factor_t, H, factor_s, W, factor_s]
    x = x.permute({0, 1, 5, 2, 6, 3, 7, 4}).contiguous();
    x = x.view({B, out_channels_, T * factor_t_, H * factor_s_, W * factor_s_});
    if (first_chunk)
        x = x.narrow(2, factor_t_ - 1, x.size(2) - (factor_t_ - 1));
    return x;
}

// ---------------------------------------------------------------------------
// Wan22DownResidualBlock / Wan22UpResidualBlock
// ---------------------------------------------------------------------------
void Wan22DownResidualBlockImpl::reset() {
    avg_shortcut = register_module("avg_shortcut",
        Wan22AvgDown3D(in_dim_, out_dim_,
                       /*factor_t=*/temperal_downsample_ ? 2 : 1,
                       /*factor_s=*/down_flag_ ? 2 : 1));

    downsamples = register_module("downsamples", torch::nn::ModuleList());
    int64_t in_dim = in_dim_;
    for (int64_t i = 0; i < mult_; ++i) {
        downsamples->push_back(Wan22ResidualBlock(in_dim, out_dim_));
        in_dim = out_dim_;
    }
    if (down_flag_) {
        downsamples->push_back(Wan22Resample(
            out_dim_, temperal_downsample_ ? Wan22ResampleMode::Downsample3D
                                           : Wan22ResampleMode::Downsample2D));
    }
}

torch::Tensor Wan22DownResidualBlockImpl::forward(const torch::Tensor& x,
                                                  Wan22FeatCache* cache, int64_t* idx) {
    auto main = run_blocks(downsamples, x, cache, idx);
    return main + avg_shortcut->forward(x);
}

void Wan22UpResidualBlockImpl::reset() {
    if (up_flag_) {
        avg_shortcut = register_module("avg_shortcut",
            Wan22DupUp3D(in_dim_, out_dim_,
                         /*factor_t=*/temperal_upsample_ ? 2 : 1,
                         /*factor_s=*/2));
    }
    upsamples = register_module("upsamples", torch::nn::ModuleList());
    int64_t in_dim = in_dim_;
    for (int64_t i = 0; i < mult_; ++i) {
        upsamples->push_back(Wan22ResidualBlock(in_dim, out_dim_));
        in_dim = out_dim_;
    }
    if (up_flag_) {
        upsamples->push_back(Wan22Resample(
            out_dim_, temperal_upsample_ ? Wan22ResampleMode::Upsample3D
                                         : Wan22ResampleMode::Upsample2D));
    }
}

torch::Tensor Wan22UpResidualBlockImpl::forward(const torch::Tensor& x,
                                                Wan22FeatCache* cache, int64_t* idx,
                                                bool first_chunk) {
    // NOTE: first_chunk is consumed ONLY by the DupUp3D shortcut — the main
    // path's submodules never see it (matching the reference).
    auto main = run_blocks(upsamples, x, cache, idx);
    if (!avg_shortcut) return main;
    return main + avg_shortcut->forward(x, first_chunk);
}

// ---------------------------------------------------------------------------
// Wan22Encoder3d
// ---------------------------------------------------------------------------
void Wan22Encoder3dImpl::reset() {
    // dims = [dim*u for u in [1] + dim_mult] → 160,160,320,640,640
    std::vector<int64_t> dims{dim_};
    for (auto u : dim_mult_) dims.push_back(dim_ * u);

    // Input is the patchified image: 3 * 2 * 2 = 12 channels.
    conv1 = register_module("conv1", cconv(12, dims[0], {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));

    downsamples = register_module("downsamples", torch::nn::ModuleList());
    int64_t out_dim = dims[0];
    for (std::size_t i = 0; i + 1 < dims.size(); ++i) {
        const int64_t in_dim = dims[i];
        out_dim = dims[i + 1];
        const bool t_down = i < temperal_downsample_.size() ? temperal_downsample_[i] : false;
        const bool down   = i != dim_mult_.size() - 1;
        downsamples->push_back(
            Wan22DownResidualBlock(in_dim, out_dim, num_res_blocks_, t_down, down));
    }

    middle = register_module("middle", torch::nn::ModuleList());
    middle->push_back(Wan22ResidualBlock(out_dim, out_dim));
    middle->push_back(Wan22AttentionBlock(out_dim));
    middle->push_back(Wan22ResidualBlock(out_dim, out_dim));

    head = register_module("head", torch::nn::ModuleList());
    head->push_back(Wan22RMSNorm(out_dim, /*images=*/false));
    head->push_back(torch::nn::SiLU());
    head->push_back(cconv(out_dim, z_dim_, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
}

torch::Tensor Wan22Encoder3dImpl::forward(const torch::Tensor& x,
                                          Wan22FeatCache* cache, int64_t* idx) {
    auto y = run_cached_conv(*conv1, x, cache, idx);
    for (const auto& m : *downsamples) {
        auto blk = std::dynamic_pointer_cast<Wan22DownResidualBlockImpl>(m);
        y = blk->forward(y, cache, idx);
    }
    y = run_blocks(middle, y, cache, idx);
    y = run_seq(head, y, cache, idx);
    return y;
}

// ---------------------------------------------------------------------------
// Wan22Decoder3d
// ---------------------------------------------------------------------------
void Wan22Decoder3dImpl::reset() {
    // dims = [dim*dim_mult[-1]] + [dim*u for u in reversed(dim_mult)]
    //      = 1024, 1024, 1024, 512, 256   (dec_dim = 256)
    std::vector<int64_t> dims{dim_ * dim_mult_.back()};
    for (auto it = dim_mult_.rbegin(); it != dim_mult_.rend(); ++it)
        dims.push_back(dim_ * (*it));

    conv1 = register_module("conv1", cconv(z_dim_, dims[0], {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));

    middle = register_module("middle", torch::nn::ModuleList());
    middle->push_back(Wan22ResidualBlock(dims[0], dims[0]));
    middle->push_back(Wan22AttentionBlock(dims[0]));
    middle->push_back(Wan22ResidualBlock(dims[0], dims[0]));

    upsamples = register_module("upsamples", torch::nn::ModuleList());
    int64_t out_dim = dims[0];
    for (std::size_t i = 0; i + 1 < dims.size(); ++i) {
        const int64_t in_dim = dims[i];
        out_dim = dims[i + 1];
        const bool t_up = i < temperal_upsample_.size() ? temperal_upsample_[i] : false;
        const bool up   = i != dim_mult_.size() - 1;
        // mult = num_res_blocks + 1 on the decoder side.
        upsamples->push_back(
            Wan22UpResidualBlock(in_dim, out_dim, num_res_blocks_ + 1, t_up, up));
    }

    head = register_module("head", torch::nn::ModuleList());
    head->push_back(Wan22RMSNorm(out_dim, /*images=*/false));
    head->push_back(torch::nn::SiLU());
    // 12 = 3 * 2 * 2 patchified pixel channels.
    head->push_back(cconv(out_dim, 12, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
}

torch::Tensor Wan22Decoder3dImpl::forward(const torch::Tensor& x,
                                          Wan22FeatCache* cache, int64_t* idx,
                                          bool first_chunk) {
    auto y = run_cached_conv(*conv1, x, cache, idx);
    y = run_blocks(middle, y, cache, idx);
    for (const auto& m : *upsamples) {
        auto blk = std::dynamic_pointer_cast<Wan22UpResidualBlockImpl>(m);
        y = blk->forward(y, cache, idx, first_chunk);
    }
    y = run_seq(head, y, cache, idx);
    return y;
}

// ---------------------------------------------------------------------------
// count_conv3d
// ---------------------------------------------------------------------------
std::size_t wan22_count_conv3d(const torch::nn::Module& m) {
    std::size_t count = 0;
    for (const auto& sub : m.modules(/*include_self=*/true)) {
        if (std::dynamic_pointer_cast<Wan22CausalConv3dImpl>(sub)) ++count;
    }
    return count;
}

// ---------------------------------------------------------------------------
// WanVAE
// ---------------------------------------------------------------------------
WanVAEImpl::WanVAEImpl(int64_t dim, int64_t dec_dim, int64_t z_dim,
                       std::vector<int64_t> dim_mult, int64_t num_res_blocks,
                       std::vector<bool> temperal_downsample)
    : z_dim_(z_dim) {
    std::vector<bool> temperal_upsample(temperal_downsample.rbegin(),
                                        temperal_downsample.rend());

    encoder = register_module("encoder",
        Wan22Encoder3d(dim, z_dim * 2, dim_mult, num_res_blocks, temperal_downsample));
    conv1   = register_module("conv1",
        cconv(z_dim * 2, z_dim * 2, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}));
    conv2   = register_module("conv2",
        cconv(z_dim, z_dim, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}));
    decoder = register_module("decoder",
        Wan22Decoder3d(dec_dim, z_dim, dim_mult, num_res_blocks, temperal_upsample));
}

// --- patchify / unpatchify -------------------------------------------------
// einops: "b c f (h q) (w r) -> b (c r q) f h w" with q = r = patch_size.
// q indexes HEIGHT, r indexes WIDTH, and the packed channel index is
//   c * (r_max * q_max) + r * q_max + q   =   c*4 + r*2 + q  for patch_size 2.
// Swapping q and r here is a silent transpose bug — do not "simplify" it.
torch::Tensor WanVAEImpl::patchify(const torch::Tensor& x_in, int64_t patch_size) {
    if (patch_size == 1) return x_in;
    TORCH_CHECK(x_in.dim() == 5,
                "WanVAE::patchify expects [B,C,F,H,W]; got dim=", x_in.dim());
    const int64_t B = x_in.size(0), C = x_in.size(1), F = x_in.size(2),
                  H = x_in.size(3), W = x_in.size(4);
    const int64_t p = patch_size;
    TORCH_CHECK(H % p == 0 && W % p == 0,
                "WanVAE::patchify: H and W must be divisible by ", p,
                " (got ", H, "x", W, ")");
    // [B, C, F, h, q, w, r]
    auto x = x_in.reshape({B, C, F, H / p, p, W / p, p});
    //  dims:  0=B 1=C 2=F 3=h 4=q 5=w 6=r   →   B, C, r, q, F, h, w
    x = x.permute({0, 1, 6, 4, 2, 3, 5}).contiguous();
    return x.reshape({B, C * p * p, F, H / p, W / p});
}

// einops: "b (c r q) f h w -> b c f (h q) (w r)"
torch::Tensor WanVAEImpl::unpatchify(const torch::Tensor& x_in, int64_t patch_size) {
    if (patch_size == 1) return x_in;
    TORCH_CHECK(x_in.dim() == 5,
                "WanVAE::unpatchify expects [B,C,F,H,W]; got dim=", x_in.dim());
    const int64_t p = patch_size;
    const int64_t B = x_in.size(0), CP = x_in.size(1), F = x_in.size(2),
                  H = x_in.size(3), W = x_in.size(4);
    TORCH_CHECK(CP % (p * p) == 0,
                "WanVAE::unpatchify: channel count ", CP,
                " not divisible by ", p * p);
    const int64_t C = CP / (p * p);
    // [B, c, r, q, F, h, w]
    auto x = x_in.reshape({B, C, p, p, F, H, W});
    //  dims: 0=B 1=c 2=r 3=q 4=F 5=h 6=w   →   B, c, F, h, q, w, r
    x = x.permute({0, 1, 4, 5, 3, 6, 2}).contiguous();
    return x.reshape({B, C, F, H * p, W * p});
}

// --- encode ----------------------------------------------------------------
torch::Tensor WanVAEImpl::encode(const torch::Tensor& x_in) {
    torch::NoGradGuard ng;
    torch::Tensor x5;
    if (x_in.dim() == 4)      x5 = x_in.unsqueeze(2);        // [B,3,1,H,W]
    else if (x_in.dim() == 5) x5 = x_in;
    else TORCH_CHECK(false, "WanVAE::encode expects a 4D or 5D image; got dim=",
                     x_in.dim());

    auto x = patchify(x5, /*patch_size=*/2);                 // [B,12,T,H/2,W/2]

    Wan22FeatCache cache(wan22_count_conv3d(*encoder));
    const int64_t t = x.size(2);
    const int64_t iters = 1 + (t - 1) / 4;

    torch::Tensor out;
    for (int64_t i = 0; i < iters; ++i) {
        // The feature cache PERSISTS across chunks; the execution-order counter
        // is reset for every chunk.
        int64_t conv_idx = 0;
        // Chunk 0 is the single leading frame; every later chunk is 4 frames.
        const int64_t begin = (i == 0) ? 0 : 1 + 4 * (i - 1);
        const int64_t end   = (i == 0) ? 1 : std::min<int64_t>(t, 1 + 4 * i);
        auto chunk = x.narrow(2, begin, end - begin);
        auto piece = encoder->forward(chunk, &cache, &conv_idx);
        out = i == 0 ? piece : torch::cat({out, piece}, /*dim=*/2);
    }

    out = conv1->forward(out);                               // [B, 2*z, Tl, h, w]
    auto mu = out.chunk(2, /*dim=*/1)[0];                    // RAW mean, no norm
    return mu;
}

// --- decode: spatial tiling -------------------------------------------------
namespace {

// The VAE's spatial compression. ONE LATENT SAMPLE IS SIXTEEN PIXELS. Every
// tiling quantity below is named _latent or _px so the unit is never in doubt;
// the only place the two meet is a multiply by this constant.
constexpr int64_t kLatentToPixel = 16;

// Cover [0, dim_latent) with equal, evenly-spaced, overlapping spans.
//
// `tile_latent` is a MAXIMUM, not a literal size. Laying tiles of exactly that
// size and clamping the last one wastes work: at 44 latent with a 32 tile it
// takes two spans covering 64 samples, 1.45× the axis. Instead, fix the tile
// COUNT from the maximum, then shrink the tiles to the smallest equal size that
// still covers the axis with at least `overlap_latent` between neighbours —
// two spans of 26 for that same case, 1.18×. Fewer redundant latent samples is
// less VRAM AND less compute, and equal tiles keep the allocator and cuDNN's
// algo cache on one shape.
//
// Returns {start_latent, extent_latent} pairs.
std::vector<std::pair<int64_t, int64_t>>
tile_spans_latent(int64_t dim_latent, int64_t tile_latent, int64_t overlap_latent) {
    std::vector<std::pair<int64_t, int64_t>> spans;
    if (tile_latent <= 0 || dim_latent <= tile_latent) {
        spans.emplace_back(0, dim_latent);
        return spans;
    }
    const int64_t step_latent = std::max<int64_t>(1, tile_latent - overlap_latent);
    // Smallest tile count whose spans of the MAXIMUM size still reach the end.
    const int64_t n = std::max<int64_t>(
        2, (dim_latent - overlap_latent + step_latent - 1) / step_latent);
    // Smallest equal tile that n of them can cover the axis with, keeping at
    // least `overlap_latent` between neighbours:  n*t - (n-1)*ov >= dim.
    const int64_t t = std::min(tile_latent,
                               (dim_latent + (n - 1) * overlap_latent + n - 1) / n);
    for (int64_t j = 0; j < n; ++j) {
        // Evenly spaced starts, first at 0 and last at dim-t by construction.
        const int64_t s = (j * (dim_latent - t) + (n - 1) / 2) / (n - 1);
        spans.emplace_back(s, t);
    }
    return spans;
}

// A raised-cosine feather over `feather_px` samples at whichever ends of a tile
// have a neighbour. The +0.5 sample offset keeps the weight STRICTLY positive
// everywhere, so the reciprocal of the accumulated weight can never divide by
// zero at a tile's outermost column.
torch::Tensor feather_1d_px(int64_t extent_px, bool ramp_lo, bool ramp_hi,
                            int64_t feather_px, torch::Device device) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    auto w = torch::ones({extent_px}, opts);
    const int64_t f = std::min<int64_t>(feather_px, extent_px / 2);
    if (f <= 0 || (!ramp_lo && !ramp_hi)) return w;
    auto k    = torch::arange(f, opts).add_(0.5f).div_(static_cast<float>(f));
    auto ramp = k.mul_(static_cast<float>(M_PI)).cos_().mul_(-0.5f).add_(0.5f);
    if (ramp_lo) w.narrow(0, 0, f).copy_(ramp);
    if (ramp_hi) w.narrow(0, extent_px - f, f).mul_(ramp.flip(0));
    return w;
}

// ---- cost model -----------------------------------------------------------
// Fitted against instrumented bf16 decodes at three geometries (30x52, 36x64,
// 44x80 latent), reading the caching allocator's live-bytes high-water rather
// than the driver's number — the driver's saturates once the card is nearly
// full and the allocator starts recycling instead of reserving. The fit is
// dead linear in latent AREA: 2.69 MB per latent sample, of which
//
//   • kCacheBytesPerLatentPx — the Wan22FeatCache, PERSISTENT for a tile's
//     whole temporal walk (measured 0.983 MB/sample: 1.43 / 2.11 / 3.22 GiB at
//     the three geometries, three significant figures apart), and
//   • kActBytesPerLatentPx — the decoder's transient activation pyramid for one
//     chunk.
//
// The split is what forced the tile-outer loop nest: hold N caches at once and
// the persistent term scales with the SUM of the (overlapping, hence inflated)
// tile areas. Tile-outer holds one, so BOTH terms scale with the largest single
// tile — and the model needs only their sum.
//
// Quoted per latent sample at bf16 and scaled linearly with the element size.
constexpr double kCacheBytesPerLatentPx = 0.983e6;
constexpr double kActBytesPerLatentPx   = 1.711e6;

// Live bytes are not what OOMs — RESERVED bytes are, and the caching allocator
// reserves more than it hands out because the decoder cycles through several
// distinct block shapes (the causal first chunk is 1 pixel frame, every later
// one is 4). Measured driver-visible / live ratios: 1.57, 2.10 and 1.47 for the
// three untiled geometries, and 1.49 for the tiled path. Tiling is the tighter
// of the two because every tile is the same shape, so the allocator recycles
// the same blocks instead of reserving a new family per geometry.
// MEASURED, not guessed: a full 1280x704x121f untiled decode peaked at 15.24 GiB
// on a 5080 against a (cache+act) base of 8.41 GiB — a ratio of ~1.6 once the
// resident VAE and the retained clip are taken out. 2.1 was ~30% above that and,
// combined with the budget haircut below, forced a 6-tile split on a card where a
// 2-tile split is comfortable. Tiling redundancy is pure wasted compute, so an
// inflated factor here is not "free safety" — it costs wall-clock on every decode.
constexpr double kReservationFactorUntiled = 1.75;
// The TILED factor must err HIGH, like the untiled one. Measured at
// 1280x704x61f with a 1x2 split: predicted +8.75 GiB against an actual +10.53
// GiB — 20% UNDER. An admission gate that under-predicts is wrong in the only
// direction that matters; it is precisely how the original over-admission OOMs
// happened. 1.6 -> 2.05 puts the same geometry at ~+11.2 GiB predicted, above
// the measured peak with a little margin.
//
// Why tiled needs a BIGGER factor than untiled, counter-intuitively: the tiled
// path holds a full-clip blend accumulator alongside the per-tile working set,
// and emptyCache() between tiles leaves the allocator repeatedly re-growing, so
// the driver-side high-water mark runs further above the live bytes than it does
// for one continuous untiled pass.
constexpr double kReservationFactorTiled   = 2.05;

// Full-clip fp32 accumulator the tiled path blends into: 3 channels x T_px
// pixel frames x 256 pixels per latent sample x 4 bytes.
constexpr double kAccBytesPerLatentPxPerPixelFrame =
    4.0 * 3.0 * kLatentToPixel * kLatentToPixel;
// Weight sum + its reciprocal, one fp32 plane each, in pixel space.
constexpr double kWeightBytesPerLatentPx = 4.0 * kLatentToPixel * kLatentToPixel * 2.0;

// Live (not reserved) bytes the torch allocator is currently holding on `device`.
// Used only for the debug instrumentation that keeps the cost-model constants
// above honest: sampled with the transients alive it reads the activation peak,
// sampled between chunks it reads the resident feature caches.
std::size_t allocated_bytes_now(torch::Device device) {
    if (!device.is_cuda()) return 0;
    const int dev = device.index() < 0 ? 0 : static_cast<int>(device.index());
    const auto st = c10::cuda::CUDACachingAllocator::getDeviceStats(dev);
    return static_cast<std::size_t>(
        st.allocated_bytes[static_cast<std::size_t>(
            c10::CachingAllocator::StatType::AGGREGATE)].current);
}

// High-water of live allocation since the last peak reset. Unlike the
// driver-visible number this does NOT saturate when the card is nearly full —
// the caching allocator starts recycling instead of reserving — so it is the
// measurement the cost model is fitted against. Enabled by
// FOXBURROW_WAN_VAE_PROFILE=1 because reading it honestly means resetting the
// peak counters, which is not something a library should do behind the caller.
bool profile_enabled() {
    const char* e = std::getenv("FOXBURROW_WAN_VAE_PROFILE");
    return e != nullptr && *e != '\0' && *e != '0';
}

std::size_t allocated_peak_now(torch::Device device) {
    if (!device.is_cuda()) return 0;
    const int dev = device.index() < 0 ? 0 : static_cast<int>(device.index());
    const auto st = c10::cuda::CUDACachingAllocator::getDeviceStats(dev);
    return static_cast<std::size_t>(
        st.allocated_bytes[static_cast<std::size_t>(
            c10::CachingAllocator::StatType::AGGREGATE)].peak);
}

// Driver-visible bytes in use on `device`. Never falls during a decode (the
// caching allocator keeps what it reserves), so sampling it between ops reads
// the true reservation high-water — which is what actually OOMs.
std::size_t used_bytes_now(torch::Device device) {
    if (!device.is_cuda()) return 0;
    const int dev = device.index() < 0 ? 0 : static_cast<int>(device.index());
    std::size_t free_b = 0, total_b = 0;
    c10::cuda::CUDAGuard g(dev);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

// Bytes the caching allocator can hand out without asking the driver: what the
// driver still has free, PLUS the blocks torch has already reserved but is not
// using. Ignoring the second term is how a decode that would have fit gets
// needlessly tiled.
std::size_t decode_budget_bytes(torch::Device device) {
    if (!device.is_cuda()) return 0;
    const int dev = device.index() < 0 ? 0 : static_cast<int>(device.index());
    std::size_t free_b = 0, total_b = 0;
    {
        c10::cuda::CUDAGuard g(dev);
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    }
    const auto st = c10::cuda::CUDACachingAllocator::getDeviceStats(dev);
    const auto reserved  = st.reserved_bytes[static_cast<std::size_t>(
                               c10::CachingAllocator::StatType::AGGREGATE)].current;
    const auto allocated = st.allocated_bytes[static_cast<std::size_t>(
                               c10::CachingAllocator::StatType::AGGREGATE)].current;
    const std::size_t slack = reserved > allocated
                                  ? static_cast<std::size_t>(reserved - allocated) : 0;
    return free_b + slack;
}

// Headroom for what the PREDICTION cannot see: allocator fragmentation and cuDNN
// workspaces. It deliberately no longer covers the retained clip — every caller
// now passes that in as `reserve_bytes` and already adds it to its own VRAM
// reservation, so folding it in here charged for the same 0.33-0.64 GiB twice and
// shrank the budget to 64% of a nearly-empty card. Double-counting safety reads as
// prudence and spends itself as redundant tile work.
constexpr double kBudgetFraction = 0.92;

// Tile ladder, largest first. Anything above ~48 latent (768 px) stops being a
// meaningful reduction over the common frame sizes.
constexpr int64_t kTileLadderLatent[] = {48, 40, 32, 24, 16};

int64_t auto_overlap_latent(int64_t tile_latent) {
    // The decoder's spatial receptive field measured back at latent scale is
    // ~10 samples (4 through the middle blocks, then a halving series through
    // the three upsample levels). A quarter of the tile, floored at 8, keeps
    // the feather wider than the region a tile actually gets wrong.
    return std::clamp<int64_t>(tile_latent / 4, 8, 16);
}

}  // namespace

std::size_t WanVAEImpl::predict_decode_bytes(int64_t lh, int64_t lw,
                                             int64_t latent_frames,
                                             int64_t tile_latent,
                                             int64_t overlap_latent,
                                             c10::ScalarType dtype) {
    const auto hs = tile_spans_latent(lh, tile_latent, overlap_latent);
    const auto ws = tile_spans_latent(lw, tile_latent, overlap_latent);
    double max_area = 0.0;
    for (const auto& h : hs)
        for (const auto& w : ws)
            max_area = std::max(max_area, static_cast<double>(h.second) *
                                          static_cast<double>(w.second));

    const bool tiled = hs.size() * ws.size() > 1;
    const double elem_scale =
        static_cast<double>(c10::elementSize(dtype)) / 2.0;   // constants are bf16
    // Decoder working set: cache + activations, both for the LARGEST single
    // tile because tile-outer keeps exactly one alive.
    double bytes = (tiled ? kReservationFactorTiled : kReservationFactorUntiled) *
                   elem_scale *
                   (kCacheBytesPerLatentPx + kActBytesPerLatentPx) * max_area;

    if (tiled) {
        // Plus the blend buffers, which are frame-shaped, not tile-shaped, and
        // are plain steady allocations that the allocator does not churn — so
        // no reservation factor on them.
        const double frame_area = static_cast<double>(lh) * static_cast<double>(lw);
        const double t_px = static_cast<double>(1 + 4 * std::max<int64_t>(0, latent_frames - 1));
        bytes += kAccBytesPerLatentPxPerPixelFrame * frame_area * t_px;
        bytes += kWeightBytesPerLatentPx * frame_area;
    }
    return static_cast<std::size_t>(bytes);
}

// The SMALLEST VRAM this decode can possibly need, over the untiled path and
// every rung of the tile ladder.
//
// This is the figure the scheduler's admission gate must use, and it is NOT the
// untiled prediction. Admission asks "can this stage ever run on this card?",
// and at run time choose_tiling() adapts to whatever VRAM is actually free — so
// quoting the untiled upper bound rejects jobs that would have tiled and fitted
// comfortably. Measured: a 832x480x49f decode advertised 10879 MiB untiled and
// was refused as cold_infeasible on cards where it actually ran in well under
// that once tiled.
//
// Note the floor is not "the smallest tile": when tiling, a full-clip blend
// accumulator scaling with frame area x clip length dominates and is completely
// insensitive to tile size, so past a point smaller tiles buy nothing. Taking
// the true minimum over the ladder rather than assuming monotonicity is what
// keeps this honest.
std::size_t WanVAEImpl::predict_decode_floor_bytes(int64_t lh, int64_t lw,
                                                   int64_t latent_frames,
                                                   c10::ScalarType dtype) {
    std::size_t floor_b = predict_decode_bytes(lh, lw, latent_frames, 0, 0, dtype);
    for (const int64_t tile_latent : kTileLadderLatent) {
        if (tile_latent >= std::max(lh, lw)) continue;   // would not split anything
        const std::size_t cost = predict_decode_bytes(
            lh, lw, latent_frames, tile_latent, auto_overlap_latent(tile_latent), dtype);
        floor_b = std::min(floor_b, cost);
    }
    return floor_b;
}

WanVAEImpl::DecodeTiling WanVAEImpl::choose_tiling(int64_t lh, int64_t lw,
                                                   int64_t latent_frames,
                                                   torch::Device device,
                                                   c10::ScalarType dtype,
                                                   std::size_t reserve_bytes) {
    DecodeTiling off{0, 0};
    if (!device.is_cuda()) return off;

    const std::size_t raw = decode_budget_bytes(device);
    const std::size_t avail = raw > reserve_bytes ? raw - reserve_bytes : 0;
    const std::size_t budget =
        static_cast<std::size_t>(static_cast<double>(avail) * kBudgetFraction);
    if (budget == 0) return off;

    const std::size_t full = predict_decode_bytes(lh, lw, latent_frames, 0, 0, dtype);
    if (full <= budget) {
        spdlog::info("[wan-vae] tiling off: predicted {:.2f} GiB <= budget {:.2f} GiB",
                     full / 1073741824.0, budget / 1073741824.0);
        return off;
    }

    // Among the rungs that FIT, take the one that does the least work — the sum
    // of the tile areas, i.e. how much latent the decoder runs over in total.
    // "Biggest tile that fits" is the intuitive rule and it is wrong: because
    // tile_latent is a maximum that the span layout then shrinks to fit, a
    // bigger maximum can land on the same tile COUNT with fatter tiles and more
    // redundant overlap. At 44x80 the 40-rung costs 1.56x the frame in redundant
    // latent area where the 32-rung costs 1.42x.
    DecodeTiling best{0, 0};          // cheapest by VRAM, used when nothing fits
    std::size_t  best_cost = 0;
    DecodeTiling pick{0, 0};          // least work among those that fit
    std::size_t  pick_cost = 0;
    double       pick_work = 0.0;
    for (const int64_t tile_latent : kTileLadderLatent) {
        if (tile_latent >= std::max(lh, lw)) continue;   // would not split anything
        const int64_t ov = auto_overlap_latent(tile_latent);
        const std::size_t cost =
            predict_decode_bytes(lh, lw, latent_frames, tile_latent, ov, dtype);
        if (best.tile_latent == 0 || cost < best_cost) {
            best = {tile_latent, ov};
            best_cost = cost;
        }
        if (cost > budget) continue;
        double work = 0.0;
        for (const auto& h : tile_spans_latent(lh, tile_latent, ov))
            for (const auto& w : tile_spans_latent(lw, tile_latent, ov))
                work += static_cast<double>(h.second) * static_cast<double>(w.second);
        if (pick.tile_latent == 0 || work < pick_work) {
            pick = {tile_latent, ov};
            pick_work = work;
            pick_cost = cost;
        }
    }
    if (pick.tile_latent != 0) {
        spdlog::info("[wan-vae] auto tiling {} latent (overlap {}): predicted {:.2f} GiB "
                     "vs {:.2f} GiB untiled, budget {:.2f} GiB, {:.2f}x redundant latent",
                     pick.tile_latent, pick.overlap_latent, pick_cost / 1073741824.0,
                     full / 1073741824.0, budget / 1073741824.0,
                     pick_work / (static_cast<double>(lh) * static_cast<double>(lw)));
        return pick;
    }
    if (best.tile_latent != 0) {
        // Every rung costs more than the budget. That means the frame-shaped
        // accumulator alone does not fit, and no tile size can fix it — the
        // clip is simply too long for this card. Take the cheapest rung and say
        // so loudly rather than pretending.
        spdlog::warn("[wan-vae] no tile size fits the {:.2f} GiB budget for a {}x{} "
                     "latent x{} frames; using {} latent (predicted {:.2f} GiB) — the "
                     "full-clip accumulator, not the tiles, is the binding term",
                     budget / 1073741824.0, lh, lw, latent_frames,
                     best.tile_latent, best_cost / 1073741824.0);
    }
    return best;
}

// --- decode ----------------------------------------------------------------
void WanVAEImpl::decode_streaming(const torch::Tensor& z_in, const DecodeSink& sink,
                                  DecodeTiling tiling) {
    torch::NoGradGuard ng;
    torch::Tensor z5;
    if (z_in.dim() == 4)      z5 = z_in.unsqueeze(2);        // [B,48,1,h,w]
    else if (z_in.dim() == 5) z5 = z_in;
    else TORCH_CHECK(false, "WanVAE::decode expects a 4D or 5D latent; got dim=",
                     z_in.dim());
    TORCH_CHECK(z5.size(1) == z_dim_,
                "WanVAE::decode expects ", z_dim_, " latent channels; got ", z5.size(1));

    const int64_t lh = z5.size(3), lw = z5.size(4);

    // Runtime knobs beat the auto-picker, for benchmarking and for operators who
    // know something the predictor does not. Both are LATENT samples.
    if (const char* e = std::getenv("FOXBURROW_WAN_VAE_TILE_LATENT"))
        tiling.tile_latent = std::atol(e);
    if (const char* e = std::getenv("FOXBURROW_WAN_VAE_OVERLAP_LATENT"))
        tiling.overlap_latent = std::atol(e);

    if (tiling.tile_latent < 0)
        tiling = choose_tiling(lh, lw, z5.size(2), z5.device(), z5.scalar_type());
    if (tiling.tile_latent > 0 && tiling.overlap_latent < 0)
        tiling.overlap_latent = auto_overlap_latent(tiling.tile_latent);
    if (tiling.overlap_latent < 0) tiling.overlap_latent = 0;
    TORCH_CHECK(tiling.tile_latent <= 0 || tiling.overlap_latent < tiling.tile_latent,
                "WanVAE::decode_streaming: overlap_latent (", tiling.overlap_latent,
                ") must be smaller than tile_latent (", tiling.tile_latent, ")");

    // conv2 is 1x1x1 — spatially independent, so it runs ONCE over the whole
    // latent whether or not we tile, before the per-frame loop.
    auto x = conv2->forward(z5);
    const int64_t iters = x.size(2);

    const auto hs = tile_spans_latent(lh, tiling.tile_latent, tiling.overlap_latent);
    const auto ws = tile_spans_latent(lw, tiling.tile_latent, tiling.overlap_latent);
    const std::size_t n_tiles = hs.size() * ws.size();

    // Start from a clean allocator. Whatever ran before this (the DiT, in the
    // video path) leaves segments reserved-but-free, and those are invisible to
    // the caller's free-VRAM check while being very much counted by the driver.
    // Releasing them here means the budget the tiling decision was made against
    // is the budget the decode actually gets.
    if (x.device().is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();

    // Cost-model instrumentation: `peak_used` is the driver-visible high-water
    // (what OOMs), `peak_resident` is sampled between tiles and reads the
    // feature caches alone, and the alloc-peak in the summary is the live-bytes
    // high-water the constants above were fitted to.
    const bool profile = profile_enabled();
    if (profile && x.device().is_cuda())
        c10::cuda::CUDACachingAllocator::resetPeakStats(
            x.device().index() < 0 ? 0 : static_cast<int>(x.device().index()));
    const std::size_t alloc_entry = allocated_bytes_now(x.device());
    const std::size_t used_entry  = used_bytes_now(x.device());
    std::size_t peak_used = used_entry, peak_resident = alloc_entry;
    spdlog::debug("[wan-vae] decode entry: {:.2f} GiB used, {:.2f} GiB live",
                  used_entry / 1073741824.0, alloc_entry / 1073741824.0);

    if (n_tiles == 1) {
        // Untiled fast path — bit-identical to the pre-tiling decoder.
        Wan22FeatCache cache(wan22_count_conv3d(*decoder));
        for (int64_t i = 0; i < iters; ++i) {
            peak_resident = std::max(peak_resident, allocated_bytes_now(x.device()));
            int64_t conv_idx = 0;
            auto frame = x.narrow(2, i, 1);                  // one latent frame
            auto piece = decoder->forward(frame, &cache, &conv_idx,
                                          /*first_chunk=*/i == 0);
            peak_used = std::max(peak_used, used_bytes_now(x.device()));
            // Unpatchify PER CHUNK rather than once at the end. It is a spatial
            // pixel-shuffle, so it is independent across frames and the result
            // is identical — but it means the caller never has to hold a
            // patchified full-length buffer.
            sink(unpatchify(piece, /*patch_size=*/2), i);    // [B,3,t,16h,16w]
        }
        spdlog::info("[wan-vae] untiled decode {}x{}: peak {:.2f} GiB abs / +{:.2f} "
                     "GiB (alloc-peak +{:.2f} GiB), caches +{:.2f} GiB, predicted "
                     "+{:.2f} GiB",
                     lh, lw, peak_used / 1073741824.0,
                     (peak_used - used_entry) / 1073741824.0,
                     (allocated_peak_now(x.device()) - alloc_entry) / 1073741824.0,
                     (peak_resident - alloc_entry) / 1073741824.0,
                     predict_decode_bytes(lh, lw, iters, 0, 0, x.scalar_type()) / 1073741824.0);
        return;
    }

    // ---- tiled path --------------------------------------------------------
    // EVERY tile gets its own Wan22FeatCache, and that cache must live across
    // the WHOLE temporal loop for its tile: the cache is the decoder's causal
    // memory of the previous latent frame FOR THAT SPATIAL REGION. Sharing one
    // across tiles would feed tile A's history into tile B and corrupt the
    // picture.
    //
    // The loop nest is TILE-OUTER / TIME-INNER, which is not the obvious choice
    // and is worth spelling out. Time-outer would let us stream each blended
    // frame to the sink as it is finished, but it needs ALL the tiles' caches
    // resident at once — and the caches are not small. Measured on this VAE at
    // bf16 they are 0.98 MB per latent sample, ~36% of the whole untiled decode
    // peak. Tiles overlap, so N tiles cover MORE latent area than the frame
    // does (1.75× at 32/8), and time-outer therefore INFLATES the biggest
    // single term while only shrinking the transient one. Measured at
    // 44×80 latent: untiled 8.82 GiB live, time-outer 32/8 still 7.26 GiB.
    // Tile-outer keeps exactly ONE cache alive and pays instead for a
    // full-clip fp32 accumulator — 2.57 GiB + 1.21 GiB = 3.78 GiB for the same
    // clip. That is the difference between fitting on a 12 GiB card and not.
    //
    // The price is that the sink is driven from the accumulator AFTER the last
    // tile rather than as each frame is produced. The contract is unchanged —
    // one full blended [B,3,t,H,W] chunk per latent index, in order — but a
    // caller that was relying on the callback to overlap work with the decode
    // gets that overlap only on the untiled path.
    const int64_t H_px = lh * kLatentToPixel, W_px = lw * kLatentToPixel;
    const int64_t feather_px = tiling.overlap_latent * kLatentToPixel;
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(x.device());

    // Per-tile pixel-space blend weights, and the accumulated weight sum. Both
    // are frame-independent, so they are built once and reused for every chunk.
    std::vector<torch::Tensor> weights(n_tiles);
    auto weight_sum = torch::zeros({1, 1, 1, H_px, W_px}, fopts);
    for (std::size_t a = 0; a < hs.size(); ++a) {
        auto wh = feather_1d_px(hs[a].second * kLatentToPixel,
                                /*ramp_lo=*/a > 0, /*ramp_hi=*/a + 1 < hs.size(),
                                feather_px, x.device());
        for (std::size_t b = 0; b < ws.size(); ++b) {
            auto ww = feather_1d_px(ws[b].second * kLatentToPixel,
                                    /*ramp_lo=*/b > 0, /*ramp_hi=*/b + 1 < ws.size(),
                                    feather_px, x.device());
            auto w2 = wh.unsqueeze(1) * ww.unsqueeze(0);     // [ph,pw]
            weights[a * ws.size() + b] = w2.view({1, 1, 1, w2.size(0), w2.size(1)});
            weight_sum.narrow(3, hs[a].first * kLatentToPixel, w2.size(0))
                      .narrow(4, ws[b].first * kLatentToPixel, w2.size(1))
                      .add_(weights[a * ws.size() + b]);
        }
    }
    // Every pixel must be covered by at least one tile at a strictly positive
    // weight, or the normalise below divides by zero and the frame gets a hole.
    // That is an invariant of the span layout, so assert it once rather than
    // trusting the arithmetic.
    TORCH_CHECK(weight_sum.min().item<float>() > 0.0f,
                "WanVAE tiled decode: tile layout left an uncovered pixel "
                "(tile_latent=", tiling.tile_latent,
                ", overlap_latent=", tiling.overlap_latent,
                ", latent ", lh, "x", lw, ")");
    // Strictly positive, so this is safe and turns the per-chunk normalise into
    // a multiply.
    auto inv_weight_sum = weight_sum.reciprocal_();

    // Pixel-frame layout of the clip: the causal first latent frame expands to
    // ONE pixel frame, every later one to four.
    const int64_t T_px = 1 + 4 * (iters - 1);

    // Report the ACTUAL span sizes, not tiling.tile_latent — that is only the
    // maximum the layout was allowed to use, and it usually shrinks it.
    spdlog::info("[wan-vae] tiled decode: {}x{} latent -> {}x{} tiles of {}x{} latent "
                 "(max {}, feather {} latent / {} px), {} latent frames -> {} px frames",
                 lh, lw, hs.size(), ws.size(), hs[0].second, ws[0].second,
                 tiling.tile_latent, tiling.overlap_latent, feather_px, iters, T_px);

    // Full-clip weighted accumulator, kept as ONE TENSOR PER LATENT INDEX rather
    // than a single [B,3,T_px,H,W] block. Same total bytes, two advantages: the
    // emit loop below can drop each chunk the moment the sink has taken it,
    // instead of holding the whole clip while the caller builds its own copy of
    // it; and it never asks the allocator for one 1.3 GiB slab.
    // fp32 deliberately: the feather sums up to four contributions per pixel and
    // a half-precision accumulator would put its rounding error (~1e-3) right at
    // the 8-bit output quantum.
    std::vector<torch::Tensor> acc(static_cast<std::size_t>(iters));
    for (int64_t i = 0; i < iters; ++i)
        acc[static_cast<std::size_t>(i)] =
            torch::zeros({x.size(0), 3, i == 0 ? 1 : 4, H_px, W_px}, fopts);

    for (std::size_t a = 0; a < hs.size(); ++a) {
        for (std::size_t b = 0; b < ws.size(); ++b) {
            const std::size_t k = a * ws.size() + b;
            // Fresh cache per tile, alive for this tile's whole temporal walk
            // and dropped before the next tile starts. This is the ONE cache
            // that is resident at any moment.
            Wan22FeatCache cache(wan22_count_conv3d(*decoder));
            for (int64_t i = 0; i < iters; ++i) {
                torch::Tensor px;
                {
                    // Contiguous, not a strided view: the decoder's first conv
                    // would otherwise run on a non-contiguous input and drop off
                    // cuDNN's fast path. The latent is tiny, so the copy is free.
                    auto sub = x.narrow(2, i, 1)
                                .narrow(3, hs[a].first, hs[a].second)
                                .narrow(4, ws[b].first, ws[b].second)
                                .contiguous();
                    int64_t conv_idx = 0;
                    auto piece = decoder->forward(sub, &cache, &conv_idx,
                                                  /*first_chunk=*/i == 0);
                    px = unpatchify(piece, /*patch_size=*/2);
                }                                            // piece dies here
                peak_used = std::max(peak_used, used_bytes_now(x.device()));
                TORCH_CHECK(px.size(2) == (i == 0 ? 1 : 4),
                            "WanVAE tiled decode: latent frame ", i, " produced ",
                            px.size(2), " pixel frames, expected ", i == 0 ? 1 : 4);
                acc[static_cast<std::size_t>(i)]
                    .narrow(3, hs[a].first * kLatentToPixel, px.size(3))
                    .narrow(4, ws[b].first * kLatentToPixel, px.size(4))
                    .add_(px.to(torch::kFloat32).mul_(weights[k]));
            }
            peak_resident = std::max(peak_resident, allocated_bytes_now(x.device()));
            // The tile's feature cache and activation blocks are dead now.
            // Hand the freed SEGMENTS back to the driver rather than letting
            // them sit reserved: what OOMs is reserved bytes, not live ones,
            // and without this the reservation high-water drifts up tile after
            // tile (measured driver/live ratios of 1.25 to 1.93 across
            // geometries — an unpredictable spread is exactly what a predictive
            // admission model cannot work with). Six extra cudaFree rounds
            // against a 30-plus second decode is not a cost worth measuring.
            if (x.device().is_cuda())
                c10::cuda::CUDACachingAllocator::emptyCache();
        }
    }

    // Normalise and hand out. The sink contract is unchanged: one FULL frame
    // chunk per latent index, in order, tiles already blended. Callers never
    // learn that tiling happened.
    weights.clear();
    for (int64_t i = 0; i < iters; ++i) {
        auto& slot = acc[static_cast<std::size_t>(i)];
        auto chunk = slot.mul(inv_weight_sum).to(x.scalar_type());
        slot = torch::Tensor();          // drop the fp32 copy before handing over
        sink(std::move(chunk), i);
    }
    spdlog::info("[wan-vae] tiled decode done: peak {:.2f} GiB abs / +{:.2f} GiB "
                 "(alloc-peak +{:.2f} GiB), caches +{:.2f} GiB, predicted +{:.2f} GiB",
                 peak_used / 1073741824.0,
                 (peak_used - used_entry) / 1073741824.0,
                 (allocated_peak_now(x.device()) - alloc_entry) / 1073741824.0,
                 (peak_resident - alloc_entry) / 1073741824.0,
                 predict_decode_bytes(lh, lw, iters, tiling.tile_latent,
                                      tiling.overlap_latent, x.scalar_type()) / 1073741824.0);
}

torch::Tensor WanVAEImpl::decode(const torch::Tensor& z_in) {
    // Convenience wrapper: materialise the whole clip. Correct, and fine for
    // short probes, but it defeats the point of the streaming decode — the
    // concatenated pixel buffer is the single largest allocation in the entire
    // video path (121 frames of 1280x704 RGB is 1.2 GiB at fp16 on TOP of the
    // decoder's activation pyramid). Production callers should use
    // decode_streaming and hand each chunk straight to the encoder.
    std::vector<torch::Tensor> chunks;
    decode_streaming(z_in, [&](torch::Tensor px, int64_t) {
        chunks.push_back(std::move(px));
    });
    TORCH_CHECK(!chunks.empty(), "WanVAE::decode produced no frames");
    return chunks.size() == 1 ? chunks.front() : torch::cat(chunks, /*dim=*/2);
}

// --- load ------------------------------------------------------------------
LoadStats WanVAEImpl::load(SafetensorsFile& weights, torch::Device device,
                           c10::ScalarType dtype) {
    // The dtype argument is HONOURED, unlike QwenImageVAE which pins itself to
    // fp32. That is a deliberate divergence: this VAE is 16x spatial and only 4x
    // temporal, so a full-length decode holds an activation pyramid over T*H*W
    // rather than H*W, and fp32 doubles a peak that is already the binding
    // constraint on a 12 GiB card. Measured: 3 latent frames at 640^2 reached
    // 15.1 of 15.5 GiB. Half precision is what makes the real geometry fit.
    //
    // ComfyUI agrees — it runs this VAE at model_management.vae_dtype(), which
    // prefers bf16 on anything modern, not fp32. Prefer bf16 over fp16 here: the
    // decoder's residual trunk accumulates across 30+ blocks and its late
    // upsample stages carry values that fp16 can overflow, whereas bf16 keeps
    // fp32's exponent range and only loses mantissa the VAE never needed.
    //
    // The streamed loader writes each param via cudaMemcpyAsync straight into
    // dst.data_ptr(), so the module must ALREADY be on the target device in the
    // destination dtype before the copy — a post-hoc .to() would silently leave
    // anything the file did not cover at its constructed default, which is how
    // the "196 fp32 stragglers" warning arose.
    this->to(device, dtype);
    auto stats = load_state_dict_with_prefix(*this, weights, /*prefix=*/"",
                                             device, dtype);
    spdlog::info("[{}] Wan2.2 VAE loaded: {} params, {} buffers, {:.1f} MiB"
                 " ({} missing, {} unused)",
                 device.str(), stats.params_loaded, stats.buffers_loaded,
                 static_cast<double>(stats.bytes_copied) / (1024.0 * 1024.0),
                 stats.missing.size(), stats.unused.size());
    for (const auto& miss : stats.missing)
        spdlog::warn("Wan2.2 VAE missing: {}", miss);
    return stats;
}

// --- latent statistics (comfy/latent_formats.py, class Wan22) ---------------
const std::array<float, 48> WanVAEImpl::kLatentsMean = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f,  0.0174f,  0.1838f,  0.1557f,
    -0.1382f,  0.0542f,  0.2813f,  0.0891f,  0.1570f, -0.0098f,  0.0375f, -0.1825f,
    -0.2246f, -0.1207f, -0.0698f,  0.5109f,  0.2665f, -0.2108f, -0.2158f,  0.2502f,
    -0.2055f, -0.0322f,  0.1109f,  0.1567f, -0.0729f,  0.0899f, -0.2799f, -0.1230f,
    -0.0313f, -0.1649f,  0.0117f,  0.0723f, -0.2839f, -0.2083f, -0.0520f,  0.3748f,
     0.0152f,  0.1957f,  0.1433f, -0.2944f,  0.3573f, -0.0548f, -0.1681f, -0.0667f,
};

const std::array<float, 48> WanVAEImpl::kLatentsStd = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
};

namespace {
// Build a [1,48,1,1,1] (5D latent) or [1,48,1,1] (4D latent) broadcast view.
torch::Tensor latent_stat(const std::array<float, 48>& v, const torch::Tensor& like) {
    auto t = torch::from_blob(const_cast<float*>(v.data()),
                              {static_cast<int64_t>(v.size())},
                              torch::TensorOptions().dtype(torch::kFloat32))
                 .clone()
                 .to(like.device(), like.scalar_type());
    std::vector<int64_t> shape(static_cast<std::size_t>(like.dim()), 1);
    shape[1] = static_cast<int64_t>(v.size());
    return t.view(shape);
}
}  // namespace

torch::Tensor WanVAEImpl::process_in(const torch::Tensor& latent) {
    // Wan22 scale_factor == 1.0, so this is exactly (x - mean) / std.
    auto mean = latent_stat(kLatentsMean, latent);
    auto std  = latent_stat(kLatentsStd, latent);
    return (latent - mean) * kScaleFactor / std;
}

torch::Tensor WanVAEImpl::process_out(const torch::Tensor& latent) {
    auto mean = latent_stat(kLatentsMean, latent);
    auto std  = latent_stat(kLatentsStd, latent);
    return latent * std / kScaleFactor + mean;
}

}  // namespace foxburrow
