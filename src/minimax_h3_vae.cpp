#include "foxburrow/weights.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/minimax_h3_vae.hpp"
#include "foxburrow/tile_starts.hpp"
#include "foxburrow/h3_vae_load.hpp"
#include "foxburrow/int8_convrot.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <ATen/ATen.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace foxburrow {

namespace {

using torch::indexing::Slice;

torch::Tensor rms_norm_affine(const torch::Tensor& x, const torch::Tensor& w, double eps) {
    auto f = x.to(torch::kFloat32);
    auto n = f * torch::rsqrt(reduce_fp32(f.pow(2), static_cast<int>(f.dim()) - 1, Fp32Reduction::Mean, true) + eps);
    if (w.defined() && w.numel() > 0) n = n * w.to(torch::kFloat32);
    return n.to(x.scalar_type());
}

torch::Tensor layer_norm_affine(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& b, double eps) {
    const auto f = x.to(torch::kFloat32);
    const auto weight = w.to(torch::kFloat32);
    const auto bias = b.to(torch::kFloat32);
    const auto normalized = [&] {
        if (f.is_meta()) {
            const auto input = f.contiguous();
            const auto output = at::empty(input.sizes(), input.options());
            const auto rows = input.numel() / input.size(-1);
            [[maybe_unused]] const auto mean = at::empty({rows}, input.options());
            [[maybe_unused]] const auto rstd = at::empty({rows}, input.options());
            return output;
        }
        return at::layer_norm(f, {f.size(-1)}, weight, bias, eps, /*cudnn_enable=*/true);
    }();
    return normalized.to(x.scalar_type());
}

}  // namespace

std::vector<torch::Tensor> minimax_h3_vae_rope(int64_t t, int64_t h, int64_t w,
                                               int64_t suffix, int64_t rope_dim,
                                               double theta, torch::Device dev,
                                               c10::ScalarType dt) {
    // create_token_ids: cell CENTRES normalised to [-1, 1] per axis.
    auto axis = [&](int64_t n) {
        auto c = torch::arange(0.5, static_cast<double>(n), 1.0,
                               torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        return 2.0 * (c / static_cast<double>(n)) - 1.0;
    };
    auto mesh = torch::meshgrid({axis(t), axis(h), axis(w)}, "ij");
    auto ids = torch::stack({mesh[0].reshape(-1), mesh[1].reshape(-1), mesh[2].reshape(-1)}, -1);
    if (suffix > 0) {
        // Register/sink tokens sit at the origin — they are not spatial, and
        // giving them real coordinates would let rope rotate a sink.
        ids = torch::cat({ids, torch::zeros({suffix, 3},
                                            torch::TensorOptions().dtype(torch::kFloat32).device(dev))}, 0);
    }
    // inv_freq = 1 / theta ** arange(0, 1, 2*n_dim/rope_dim)
    const int64_t n_dim = 3;
    const double step = 2.0 * static_cast<double>(n_dim) / static_cast<double>(rope_dim);
    std::vector<float> exps;
    for (double e = 0.0; e < 1.0 - 1e-12; e += step) exps.push_back(static_cast<float>(e));
    auto ex = torch::tensor(exps, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto inv = torch::pow(theta, -ex);                        // [rope_dim/(2*3)]

    // angle_scale 2*pi, then flatten (axis, freq) -> a single angle vector
    auto ang = (2.0 * M_PI) * ids.unsqueeze(-1) * inv.view({1, 1, -1});  // [S,3,F]
    ang = ang.flatten(1, 2);                                             // [S, 3F]
    return {ang.cos().to(dt), ang.sin().to(dt)};
}

// ---------------------------------------------------------------------------
H3VaeFeedForwardImpl::H3VaeFeedForwardImpl(int64_t dim, int64_t inner)
    : dim_(dim), inner_(inner) { H3VaeFeedForwardImpl::reset(); }

void H3VaeFeedForwardImpl::reset() {
    w1 = register_module("w1", nn::Linear(dim_, inner_ * 2, true));
    w2 = register_module("w2", nn::Linear(inner_, dim_, true));
}

torch::Tensor H3VaeFeedForwardImpl::forward(const torch::Tensor& x) {
    auto h = w1->forward(x);
    auto gate = h.narrow(-1, 0, inner_);
    auto val  = h.narrow(-1, inner_, inner_);
    // Same fix as the DiT MLP: silu(gate) * val allocated twice, once for the
    // activation and once for the product. `val` is a disjoint slice of w1's
    // output, so the product can be written back over the activation. 36 blocks
    // per chunk, every chunk, at ff inner 8192.
    auto act = torch::silu(gate);
    act.mul_(val);
    return w2->forward(act);
}

// ---------------------------------------------------------------------------
H3VaeAttentionImpl::H3VaeAttentionImpl(int heads, int64_t dim_head, double eps)
    : heads_(heads), dim_head_(dim_head), eps_(eps) { H3VaeAttentionImpl::reset(); }

void H3VaeAttentionImpl::reset() {
    const int64_t inner = heads_ * dim_head_;
    to_qkv = register_module("to_qkv", nn::Linear(inner, inner * 3, true));
    to_out = register_module("to_out", nn::Linear(inner, inner, true));
}

torch::Tensor H3VaeAttentionImpl::forward(const torch::Tensor& x,
                                          const std::vector<torch::Tensor>& rope) {
    const int64_t b = x.size(0), s = x.size(1);
    // The reference views qkv as [B, S, heads, 3*dim_head] and chunks the LAST
    // dim — so q/k/v are interleaved PER HEAD, not three contiguous blocks.
    auto qkv = to_qkv->forward(x).view({b, s, heads_, 3 * dim_head_});
    auto q = qkv.narrow(-1, 0, dim_head_);
    auto k = qkv.narrow(-1, dim_head_, dim_head_);
    auto v = qkv.narrow(-1, 2 * dim_head_, dim_head_);

    // No affine: elementwise_affine=False, and the checkpoint has no weights.
    q = rms_norm_affine(q, torch::Tensor{}, eps_);
    k = rms_norm_affine(k, torch::Tensor{}, eps_);

    if (rope.size() == 2 && rope[0].defined()) {
        const int64_t half = rope[0].size(-1);      // rope covers 2*half channels
        auto c  = rope[0].view({1, s, 1, half});
        auto sn = rope[1].view({1, s, 1, half});
        // Same fix as the DiT's RoPE: write the rotation straight into the
        // destination with fused multiply-adds rather than building both halves
        // and cat()ing them with the tail. Four half-width temporaries plus a
        // full-width result, per tensor, per block, 36 blocks per chunk.
        // Identical ops in identical order -- bit-identical output.
        auto apply = [&](const torch::Tensor& t) {
            auto out  = torch::empty_like(t);
            auto a    = t.narrow(-1, 0, half);
            auto bb   = t.narrow(-1, half, half);
            auto o_ra = out.narrow(-1, 0, half);
            auto o_rb = out.narrow(-1, half, half);
            torch::mul_out(o_ra, a, c);
            o_ra.addcmul_(bb, sn, -1.0);          // a*c - bb*sn
            torch::mul_out(o_rb, a, sn);
            o_rb.addcmul_(bb, c, 1.0);            // a*sn + bb*c
            if (dim_head_ > half * 2) {
                out.narrow(-1, half * 2, dim_head_ - half * 2)
                   .copy_(t.narrow(-1, half * 2, dim_head_ - half * 2));
            }
            return out;
        };
        q = apply(q);
        k = apply(k);
    }

    auto o = foxburrow::managed_attention(q.transpose(1, 2), k.transpose(1, 2),
                                              v.transpose(1, 2));
    o = o.transpose(1, 2).reshape({b, s, heads_ * dim_head_});
    // The reference nan_to_num_s here: the zero sink row can produce NaN under
    // some attention kernels, and one NaN propagates to the whole frame.
    return to_out->forward(torch::nan_to_num(o, 0.0));
}

// ---------------------------------------------------------------------------
H3VaeBlockImpl::H3VaeBlockImpl(const MinimaxH3VaeConfig& cfg) : cfg_(cfg) {
    H3VaeBlockImpl::reset();
}

void H3VaeBlockImpl::reset() {
    attn = register_module("attn", H3VaeAttention(cfg_.heads, cfg_.dim_head, cfg_.eps));
    ff   = register_module("ff", H3VaeFeedForward(cfg_.dim, cfg_.ff_inner));
    norm1_w = register_parameter("norm1_w", nn::construction_empty({cfg_.dim}));
    norm2_w = register_parameter("norm2_w", nn::construction_empty({cfg_.dim}));
    scale1  = register_parameter("scale1",  nn::construction_empty({cfg_.dim}));
    scale2  = register_parameter("scale2",  nn::construction_empty({cfg_.dim}));
}

torch::Tensor H3VaeBlockImpl::forward(const torch::Tensor& x_in,
                                      const std::vector<torch::Tensor>& rope) {
    // Residuals are SCALED by learned per-channel vectors, not added plain.
    auto x = x_in + attn->forward(rms_norm_affine(x_in, norm1_w, cfg_.eps), rope)
                        * scale1.to(x_in.dtype());
    return x + ff->forward(rms_norm_affine(x, norm2_w, cfg_.eps)) * scale2.to(x.dtype());
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 3D causal CNN encoder
// ---------------------------------------------------------------------------
H3CausalConv3dImpl::H3CausalConv3dImpl(int64_t in_ch, int64_t out_ch, int64_t kernel,
                                       int64_t stride_t, int64_t stride_s,
                                       int64_t pad_t, int64_t pad_s)
    : in_ch_(in_ch), out_ch_(out_ch), kernel_(kernel),
      stride_t_(stride_t), stride_s_(stride_s), pad_t_(pad_t), pad_s_(pad_s) {
    H3CausalConv3dImpl::reset();
}

void H3CausalConv3dImpl::reset() {
    weight = register_parameter("weight",
        nn::construction_empty({out_ch_, in_ch_, kernel_, kernel_, kernel_}));
    bias = register_parameter("bias", nn::construction_empty({out_ch_}));
}

torch::Tensor H3CausalConv3dImpl::forward(const torch::Tensor& x_in) {
    const std::vector<int64_t> s{stride_t_, stride_s_, stride_s_};
    if (pad_t_ == 0 && pad_s_ == 0) return at::conv3d(x_in, weight, bias, s);

    // Spatial reflect first: it is a property of the frame, not of time.
    auto x = at::pad(x_in, {pad_s_, pad_s_, pad_s_, pad_s_, 0, 0}, "reflect");
    if (x.size(2) == 1) {
        // Single frame: every causal tap but the last would read zeros, so drop
        // them rather than convolving padding.
        return at::conv3d(x, weight.narrow(2, weight.size(2) - 1, 1), bias, s);
    }
    x = at::pad(x, {0, 0, 0, 0, pad_t_ * 2, 0}, "constant", 0);
    return at::conv3d(x, weight, bias, s);
}

torch::Tensor h3_temporal_isolated_group_norm(const torch::Tensor& x,
                                              const torch::Tensor& w,
                                              const torch::Tensor& b,
                                              int64_t groups, double eps) {
    if (x.dim() != 5) return at::group_norm(x, groups, w, b, eps);
    const int64_t B = x.size(0), C = x.size(1), T = x.size(2),
                  H = x.size(3), W = x.size(4);
    auto f = x.permute({0, 2, 1, 3, 4}).contiguous().view({B * T, C, 1, H, W});
    f = at::group_norm(f, groups, w, b, eps);
    return f.view({B, T, C, H, W}).permute({0, 2, 1, 3, 4}).contiguous();
}

H3VaeResnetBlockImpl::H3VaeResnetBlockImpl(int64_t in_ch, int64_t out_ch)
    : in_ch_(in_ch), out_ch_(out_ch) {
    H3VaeResnetBlockImpl::reset();
}

void H3VaeResnetBlockImpl::reset() {
    conv1 = register_module("conv1", H3CausalConv3d(in_ch_,  out_ch_, 3, 1, 1, 1, 1));
    conv2 = register_module("conv2", H3CausalConv3d(out_ch_, out_ch_, 3, 1, 1, 1, 1));
    norm1_w = register_parameter("norm1_w", nn::construction_empty({in_ch_}));
    norm1_b = register_parameter("norm1_b", nn::construction_empty({in_ch_}));
    norm2_w = register_parameter("norm2_w", nn::construction_empty({out_ch_}));
    norm2_b = register_parameter("norm2_b", nn::construction_empty({out_ch_}));
    if (in_ch_ != out_ch_)
        nin_shortcut = register_module("nin_shortcut",
            H3CausalConv3d(in_ch_, out_ch_, 1, 1, 1, 0, 0));
}

torch::Tensor H3VaeResnetBlockImpl::forward(const torch::Tensor& x_in) {
    constexpr int64_t kGroups = 32;
    constexpr double  kEps    = 1e-6;
    auto h = conv1->forward(
        torch::silu(h3_temporal_isolated_group_norm(x_in, norm1_w, norm1_b, kGroups, kEps)));
    h = conv2->forward(
        torch::silu(h3_temporal_isolated_group_norm(h, norm2_w, norm2_b, kGroups, kEps)));
    auto skip = (in_ch_ != out_ch_) ? nin_shortcut->forward(x_in) : x_in;
    return h + skip;
}

H3VaeDownLevelImpl::H3VaeDownLevelImpl(int64_t in_ch, int64_t mid_ch, int n_blocks,
                                       int64_t time_stride, int64_t space_stride)
    : in_ch_(in_ch), mid_ch_(mid_ch), time_stride_(time_stride),
      space_stride_(space_stride), n_blocks_(n_blocks) {
    H3VaeDownLevelImpl::reset();
}

void H3VaeDownLevelImpl::reset() {
    blocks_.clear();
    for (int i = 0; i < n_blocks_; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i),
            H3VaeResnetBlock(i == 0 ? in_ch_ : mid_ch_, mid_ch_)));
    if (time_stride_ * space_stride_ > 1)
        downsample = register_module("downsample",
            H3CausalConv3d(mid_ch_, mid_ch_, 3, time_stride_, space_stride_, 1, 0));
}

torch::Tensor H3VaeDownLevelImpl::forward(const torch::Tensor& x_in) {
    auto x = x_in;
    for (auto& b : blocks_) x = b->forward(x);
    if (!downsample) return x;
    // The strided conv has NO spatial padding, so an odd-sized bottom/right edge
    // would be dropped; the reference reflect-pads one row and column first.
    if (space_stride_ == 2) x = at::pad(x, {0, 1, 0, 1, 0, 0}, "reflect");
    return downsample->forward(x);
}

H3VaeEncoderImpl::H3VaeEncoderImpl(const MinimaxH3VaeConfig& cfg) : cfg_(cfg) {
    H3VaeEncoderImpl::reset();
}

void H3VaeEncoderImpl::reset() {
    const std::size_t n = cfg_.ch_mult.size();
    std::vector<int64_t> mid(n);
    for (std::size_t i = 0; i < n; ++i) mid[i] = cfg_.ch * cfg_.ch_mult[i];
    // block_in[0] is the stem width; every later level enters at the previous
    // level's width.
    conv_in = register_module("conv_in",
        H3CausalConv3d(cfg_.in_ch, mid[0], 3, 1, 1, 1, 1));
    levels_.clear();
    for (std::size_t i = 0; i < n; ++i)
        levels_.push_back(register_module("level" + std::to_string(i),
            H3VaeDownLevel(i == 0 ? mid[0] : mid[i - 1], mid[i], cfg_.num_res_blocks,
                           cfg_.time_down[i], cfg_.space_down[i])));
    norm_out_w = register_parameter("norm_out_w", nn::construction_empty({mid[n - 1]}));
    norm_out_b = register_parameter("norm_out_b", nn::construction_empty({mid[n - 1]}));
    // double_z: the head emits mean and logvar interleaved on the channel axis.
    conv_out = register_module("conv_out",
        H3CausalConv3d(mid[n - 1], 2 * cfg_.latent_ch, 3, 1, 1, 1, 1));
}

torch::Tensor H3VaeEncoderImpl::forward(const torch::Tensor& x) {
    auto h = conv_in->forward(x);
    for (auto& l : levels_) h = l->forward(h);
    h = torch::silu(h3_temporal_isolated_group_norm(h, norm_out_w, norm_out_b, 32, 1e-6));
    return conv_out->forward(h);
}

// ---------------------------------------------------------------------------
MinimaxH3VideoVAEImpl::MinimaxH3VideoVAEImpl(const MinimaxH3VaeConfig& cfg) : cfg_(cfg) {
    MinimaxH3VideoVAEImpl::reset();
}

void MinimaxH3VideoVAEImpl::reset() {
    x_embedder = register_module("x_embedder", nn::Linear(cfg_.latent_ch, cfg_.dim, true));
    proj_out   = register_module("proj_out",
        nn::Linear(cfg_.dim, cfg_.out_ch * cfg_.patch_t * cfg_.patch * cfg_.patch, true));
    register_tokens = register_parameter("register_tokens",
        nn::construction_empty({1, cfg_.register_tokens, cfg_.dim}));
    norm_out_w = register_parameter("norm_out_w", nn::construction_empty({cfg_.dim}));
    norm_out_b = register_parameter("norm_out_b", nn::construction_empty({cfg_.dim}));
    blocks_.clear();
    for (int i = 0; i < cfg_.num_layers; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i), H3VaeBlock(cfg_)));
    encoder = register_module("encoder", H3VaeEncoder(cfg_));
    quant_conv = register_module("quant_conv",
        H3CausalConv3d(cfg_.latent_ch * 2, cfg_.latent_ch * 2, 1, 1, 1, 0, 0));
    post_quant_conv = register_module("post_quant_conv",
        H3CausalConv3d(cfg_.latent_ch, cfg_.latent_ch, 1, 1, 1, 0, 0));
    latents_mean = register_buffer("latents_mean", torch::zeros({cfg_.latent_ch}, nn::construction_options()));
    latents_std  = register_buffer("latents_std",  torch::ones({cfg_.latent_ch}, nn::construction_options()));
    // PIXEL NORMALISATION IS IMAGENET, NOT [-1,1]. These are plain constants in
    // the reference rather than checkpoint tensors, so they must be right here —
    // nothing in the file will correct them, and a symmetric 0.5/0.5 pair
    // decodes to a colour-cast video that still looks like a video.
    pixel_mean = register_buffer("pixel_mean",
        torch::tensor({0.485, 0.456, 0.406}, torch::kFloat32).view({1, 3, 1, 1, 1}));
    pixel_std = register_buffer("pixel_std",
        torch::tensor({0.229, 0.224, 0.225}, torch::kFloat32).view({1, 3, 1, 1, 1}));
}

MinimaxH3VaeConfig MinimaxH3VideoVAEImpl::config_from_file(const WeightSource& f) {
    MinimaxH3VaeConfig c;
    auto dim = [&](const std::string& k, int axis) -> int64_t {
        auto e = f.get(k);
        if (!e) throw std::runtime_error("minimax-h3 vae: missing '" + k + "'");
        return static_cast<int64_t>(e->shape.at(static_cast<std::size_t>(axis)));
    };
    c.dim        = dim("decoder.x_embedder.weight", 0);
    c.latent_ch  = dim("decoder.x_embedder.weight", 1);
    c.dim_head   = 64;
    c.heads      = static_cast<int>(c.dim / c.dim_head);
    c.ff_inner   = dim("decoder.transformer_blocks.0.ff.w2.weight", 1);
    // proj_out = out_ch * patch_t * patch^2; out_ch and patch_t are fixed by
    // the VAE's 16x/4x compression, so patch follows.
    const int64_t po = dim("decoder.proj_out.weight", 0);
    c.patch = static_cast<int64_t>(std::llround(std::sqrt(
        static_cast<double>(po) / static_cast<double>(c.out_ch * c.patch_t))));
    c.register_tokens = static_cast<int>(dim("decoder.register_tokens", 1));
    int layers = 0;
    for (const auto& k : f.keys()) {
        const std::string pre = "decoder.transformer_blocks.";
        if (k.rfind(pre, 0) == 0) {
            const auto rest = k.substr(pre.size());
            const auto dot = rest.find('.');
            if (dot != std::string::npos)
                layers = std::max(layers, std::stoi(rest.substr(0, dot)) + 1);
        }
    }
    c.num_layers = layers;
    return c;
}

void MinimaxH3VideoVAEImpl::load(const WeightSource& f, torch::Device device,
                                 c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1) -- see ltx_vae.cpp for the failure
    // this class of bug produced in production. A per-tensor loader with no
    // declared lifetime inherits the stage's Transient bracket and is served
    // from a lane band sized in hundreds of MiB.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    H3VaeLoadScope load_scope(device, "h3-video-vae");
    int loaded = 0, missing = 0;
    auto put = [&](torch::Tensor dst, const std::string& key, c10::ScalarType dt) {
        auto e = f.get(key);
        if (!e) { ++missing; return; }
        bind_inference_tensor(dst, upload_h3_vae_weight(f.materialize_ready(key, dt), device));
        ++loaded;
    };
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        // INT8+ConvRot VAE (minimax_h3_video_vae_int8_convrot): the decoder's
        // 144 transformer-block linears ship as int8_tensorwise + convrot --
        // the same format the Qwen3VL text encoder runs in prod, on the same
        // machinery. Convs and everything else stay at their stored dtype.
        auto we = f.get(base + ".weight");
        auto se = f.get(base + ".weight_scale");
        if (we && se && we->dtype == "I8"
            && foxburrow::int8cr::has_int8_tensorcores(device)) {
            int64_t gs = foxburrow::int8cr::kGroupSize;
            if (f.get(base + ".comfy_quant")) {
                auto blob = f.materialize(base + ".comfy_quant")
                                .to(torch::kCPU).contiguous();
                gs = foxburrow::int8cr::convrot_group_from_json(
                    reinterpret_cast<const char*>(blob.data_ptr<uint8_t>()),
                    static_cast<std::size_t>(blob.numel()), base);
            }
            l->use_int8_convrot(upload_h3_vae_weight(f.materialize(base + ".weight"), device),
                                upload_h3_vae_weight(f.materialize(base + ".weight_scale").to(torch::kFloat32), device), gs);
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            if (l->bias.defined()) put(l->bias, base + ".bias", dtype);
            ++loaded;
            return;
        }
        put(l->weight, base + ".weight", dtype);
        if (l->bias.defined()) put(l->bias, base + ".bias", dtype);
    };

    auto put_conv = [&](H3CausalConv3d& c, const std::string& base) {
        put(c->weight, base + ".weight", dtype);
        put(c->bias,   base + ".bias",   dtype);
    };
    auto put_gn = [&](torch::Tensor w, torch::Tensor b, const std::string& base) {
        put(w, base + ".weight", dtype);
        put(b, base + ".bias",   dtype);
    };

    // ---- 3D CNN encoder --------------------------------------------------
    put_conv(encoder->conv_in,  "encoder.conv_in");
    put_conv(encoder->conv_out, "encoder.conv_out");
    put_gn(encoder->norm_out_w, encoder->norm_out_b, "encoder.norm_out");
    for (std::size_t i = 0; i < encoder->levels_.size(); ++i) {
        const std::string lp = "encoder.down." + std::to_string(i) + ".";
        auto& lv = encoder->levels_[i];
        for (std::size_t j = 0; j < lv->blocks_.size(); ++j) {
            const std::string bp = lp + "block." + std::to_string(j) + ".";
            auto& b = lv->blocks_[j];
            put_conv(b->conv1, bp + "conv1");
            put_conv(b->conv2, bp + "conv2");
            put_gn(b->norm1_w, b->norm1_b, bp + "norm1");
            put_gn(b->norm2_w, b->norm2_b, bp + "norm2");
            if (b->nin_shortcut) put_conv(b->nin_shortcut, bp + "nin_shortcut");
        }
        if (lv->downsample) put_conv(lv->downsample, lp + "downsample.conv");
    }
    put_conv(quant_conv,      "quant_conv");
    put_conv(post_quant_conv, "post_quant_conv");

    put_lin(x_embedder, "decoder.x_embedder");
    put_lin(proj_out,   "decoder.proj_out");
    put(register_tokens, "decoder.register_tokens", dtype);
    put(norm_out_w, "decoder.norm_out.weight", dtype);
    put(norm_out_b, "decoder.norm_out.bias", dtype);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
        auto& b = blocks_[static_cast<std::size_t>(i)];
        put_lin(b->attn->to_qkv, p + "attn.to_qkv");
        put_lin(b->attn->to_out, p + "attn.to_out");
        put_lin(b->ff->w1, p + "ff.w1");
        put_lin(b->ff->w2, p + "ff.w2");
        put(b->norm1_w, p + "norm1.weight", dtype);
        put(b->norm2_w, p + "norm2.weight", dtype);
        put(b->scale1,  p + "scale1", dtype);
        put(b->scale2,  p + "scale2", dtype);
    }
    // Latent normalisation is NOT optional: the sampler works in normalised
    // space and these undo it. A missing pair decodes to grey.
    put(latents_mean, "latents_mean", torch::kFloat32);
    put(latents_std,  "latents_std",  torch::kFloat32);

    spdlog::info("[minimax-h3-vae] decoder loaded: {} tensors ({} missing), "
                 "{} blocks dim {} on {}",
                 loaded, missing, cfg_.num_layers, cfg_.dim, device.str());
    if (missing > 0)
        throw std::runtime_error("minimax-h3 vae: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
    load_scope.validate(*this);
}

torch::Tensor MinimaxH3VideoVAEImpl::decode_chunk(const torch::Tensor& z_raw) {
    torch::NoGradGuard ng;
    auto z = post_quant_conv->forward(z_raw.to(post_quant_conv->weight.scalar_type()));
    const int64_t B = z.size(0), T = z.size(2), H = z.size(3), W = z.size(4);
    const int64_t patches = T * H * W;
    const int64_t suffix = cfg_.register_tokens + 1;   // registers + one zero sink

    // [B,C,T,H,W] -> [B, T*H*W, C]
    auto h = x_embedder->forward(z.flatten(2).transpose(1, 2));
    auto regs = register_tokens.to(h.dtype()).expand({B, -1, -1});
    auto sink = torch::zeros_like(h.narrow(1, 0, 1));
    h = torch::cat({h, regs, sink}, 1);

    const int64_t rope_dim = static_cast<int64_t>(
        std::llround(static_cast<double>(cfg_.dim_head) * cfg_.rope_dim_ratio));
    auto rope = minimax_h3_vae_rope(T, H, W, suffix, rope_dim, cfg_.rope_theta,
                                    z.device(), h.scalar_type());

    for (auto& b : blocks_) h = b->forward(h, rope);

    auto out = proj_out->forward(layer_norm_affine(h, norm_out_w, norm_out_b, cfg_.eps));
    out = out.narrow(1, 0, patches);   // drop the 5 non-pixel rows

    // [B, T,H,W, C, pt, ph, pw] -> [B, C, T*pt, H*ph, W*pw]
    out = out.view({B, T, H, W, cfg_.out_ch, cfg_.patch_t, cfg_.patch, cfg_.patch});
    out = out.permute({0, 4, 1, 5, 2, 6, 3, 7}).contiguous();
    return out.reshape({B, cfg_.out_ch, T * cfg_.patch_t, H * cfg_.patch, W * cfg_.patch});
}

namespace {
// Scoped cuDNN autotune for the H3 VAE only. main.cpp disables benchmark mode
// GLOBALLY because SDXL-hires convs under full residency picked multi-GB
// workspaces and OOM'd; that policy stands. H3's temporal chunk shapes repeat,
// and the tiled alternative also repeats its 256px spatial shapes, so autotune
// pays once for each committed decode geometry. Profiling showed the heuristic
// choice landing on sm80-era cutlass f16 kernels on a Blackwell card.
}  // namespace

torch::Tensor MinimaxH3VideoVAEImpl::decode(const torch::Tensor& z_in,
                                            int64_t spatial_tile_pixels) {
    torch::NoGradGuard ng;
    TORCH_CHECK(spatial_tile_pixels >= 0,
                "minimax-h3 vae spatial tile must be non-negative");
    const bool needs_windows = z_in.size(3) * cfg_.vae_ratio > cfg_.tile_size
                            || z_in.size(4) * cfg_.vae_ratio > cfg_.tile_size;
    TORCH_CHECK(spatial_tile_pixels == cfg_.tile_size
                || (!needs_windows && spatial_tile_pixels == 0),
                "minimax-h3 vae requires its trained spatial window geometry");
    // Undo the sampler's normalisation before the decoder sees the latents.
    auto lm = latents_mean.view({1, -1, 1, 1, 1}).to(z_in.options());
    auto ls = latents_std.view({1, -1, 1, 1, 1}).to(z_in.options());
    auto z = z_in * ls + lm;

    torch::Tensor dec;
    if (z.size(2) == 1) {
        dec = (spatial_tile_pixels
            ? decode_tiles(z, spatial_tile_pixels)
            : decode_chunk(z)).narrow(2, -1, 1);
    } else {
        dec = decode_temporal(z, spatial_tile_pixels);
    }

    dec = dec.to(torch::kFloat32);
    dec.mul_(transfer_prepared_tensor(pixel_std, dec.device()))
       .add_(transfer_prepared_tensor(pixel_mean, dec.device()))
       .clamp_(0.0, 1.0)
       .mul_(2.0)
       .sub_(1.0);
    return dec;
}

// Linear cross-fade of `extent` rows along `dim`: the tail of `a` into the head
// of `b`, returning the blended head followed by the rest of `b`.
static torch::Tensor h3_blend(const torch::Tensor& a, const torch::Tensor& b,
                              int64_t extent, int64_t dim) {
    extent = std::min({a.size(dim), b.size(dim), extent});
    if (extent <= 0) return b;
    auto pos = torch::arange(extent, b.options().dtype(b.scalar_type()));
    std::vector<int64_t> shape(static_cast<std::size_t>(a.dim()), 1);
    shape[static_cast<std::size_t>(dim < 0 ? a.dim() + dim : dim)] = extent;
    auto wa = (1.0 - pos / static_cast<double>(extent)).view(shape);
    auto wb = (pos / static_cast<double>(extent)).view(shape);
    auto blended = a.narrow(dim, a.size(dim) - extent, extent) * wa
                 + b.narrow(dim, 0, extent) * wb;
    if (extent < b.size(dim))
        return torch::cat({blended, b.narrow(dim, extent, b.size(dim) - extent)}, dim);
    return blended;
}

int64_t MinimaxH3VideoVAEImpl::temporal_pad_frames(int64_t z_len, int64_t pad_tokens) const {
    if (pad_tokens <= 0) return 0;
    const int64_t intra_tail = cfg_.clip_length % cfg_.vae_ratio_t;
    if (intra_tail == 0) return pad_tokens * cfg_.vae_ratio_t;
    const int64_t before = z_len - pad_tokens;
    const int64_t chunk  = cfg_.tokens_chunk();
    int64_t total = 0;
    for (int64_t k = 0; k < pad_tokens; ++k)
        total += ((before + k) % chunk == 0) ? intra_tail : cfg_.vae_ratio_t;
    return total;
}

int64_t MinimaxH3VideoVAEImpl::temporal_frame_plan(int64_t z_len, int64_t num_chunks,
                                                  int64_t pad_tokens) const {
    const int64_t chunk    = cfg_.tokens_chunk();
    const int64_t ov       = cfg_.token_overlap();
    const int64_t pre      = cfg_.frame_pre_padding();
    const int64_t chunk_dec = chunk * cfg_.vae_ratio_t;
    const int64_t splits   = (cfg_.token_drop > 0) ? 2 : 1;
    int64_t total = 0, final_overlap = 0;
    for (int64_t i = 0; i < num_chunks; ++i) {
        const int64_t t0 = i * chunk;
        const int64_t t1 = t0 + chunk + ov;
        const int64_t clip_tokens = std::max<int64_t>(
            0, std::min(t1, z_len) - std::min(t0, z_len));
        const int64_t clip_frames = clip_tokens * cfg_.vae_ratio_t;
        for (int64_t j = 0; j < splits; ++j) {
            const int64_t f0 = j * chunk_dec;
            const int64_t f1 = std::min(f0 + chunk_dec, clip_frames);
            const int64_t n  = std::max<int64_t>(0, f1 - f0 - pre);
            if (j == 0) total += n; else final_overlap = n;
        }
    }
    return total + final_overlap - temporal_pad_frames(z_len, pad_tokens);
}

static torch::Tensor h3_blend(const torch::Tensor&, const torch::Tensor&, int64_t, int64_t);

// The spatial tiles follow the one tiling rule of every tiled decode (tile_starts.hpp): every tile
// `tile_size_pixels` long, a stride of `tile - tile_overlap_min`, the last tile moved back to end on
// the edge. overlap[i] is how far tile i+1 reaches back into tile i: `tile_overlap_min` at every
// seam but the last, which overlaps more. Every tile but the edge ones is then the same work, which
// a plan can hold as one repeated body (design Q-H, accepted 2026-12-16 subject to a visual A/B).
// It replaced a split that spread the slack over the seams (unequal overlaps, every tile's tails a
// different size).
MinimaxH3VideoVAEImpl::TileSplit
MinimaxH3VideoVAEImpl::split_tiles(int64_t input_len, int64_t tile_size_pixels) const {
    TileSplit s;
    const int64_t ts = tile_size_pixels;
    TORCH_CHECK(ts >= cfg_.vae_ratio && ts % cfg_.vae_ratio == 0,
                "minimax-h3 vae tile must align to the latent grid");
    if (ts >= input_len) {
        s.start = {0};
        s.len   = {input_len};
        return s;                       // single tile, no overlaps
    }
    s.start = tile_starts(input_len, ts, cfg_.tile_overlap_min, cfg_.vae_ratio);
    s.len.assign(s.start.size(), ts);
    for (std::size_t i = 0; i + 1 < s.start.size(); ++i)
        s.overlap.push_back(s.start[i] + ts - s.start[i + 1]);
    return s;
}

torch::Tensor MinimaxH3VideoVAEImpl::decode_tiles(const torch::Tensor& z,
                                                  int64_t tile_size_pixels) {
    torch::NoGradGuard ng;
    const int64_t R = cfg_.vae_ratio;
    const int64_t height = z.size(3) * R, width = z.size(4) * R;
    const auto ys = split_tiles(height, tile_size_pixels);
    const auto xs = split_tiles(width, tile_size_pixels);
    if (ys.start.size() == 1 && xs.start.size() == 1) return decode_chunk(z);

    torch::Tensor canvas;
    std::vector<torch::Tensor> row_tails, new_tails;
    int64_t out_y = 0;
    for (std::size_t i = 0; i < ys.start.size(); ++i) {
        const int64_t zi = ys.start[i] / R, zl = ys.len[i] / R;
        new_tails.clear();
        torch::Tensor left_tail;
        int64_t out_x = 0;
        torch::Tensor tile;
        for (std::size_t j = 0; j < xs.start.size(); ++j) {
            const int64_t zj = xs.start[j] / R, zw = xs.len[j] / R;
            tile = decode_chunk(z.narrow(3, zi, zl).narrow(4, zj, zw));
            // Stash the tails BEFORE blending trims them — they are what the
            // next row/column blends against.
            if (i + 1 < ys.start.size())
                new_tails.push_back(tile.narrow(3, tile.size(3) - ys.overlap[i],
                                                ys.overlap[i]).clone());
            torch::Tensor next_left;
            if (j + 1 < xs.start.size())
                next_left = tile.narrow(4, tile.size(4) - xs.overlap[j], xs.overlap[j]).clone();
            if (i > 0) tile = h3_blend(row_tails[j], tile, ys.overlap[i - 1], 3);
            if (j > 0) tile = h3_blend(left_tail, tile, xs.overlap[j - 1], 4);
            left_tail = next_left;
            if (i + 1 < ys.start.size()) tile = tile.narrow(3, 0, tile.size(3) - ys.overlap[i]);
            if (j + 1 < xs.start.size()) tile = tile.narrow(4, 0, tile.size(4) - xs.overlap[j]);
            if (!canvas.defined()) {
                auto shape = tile.sizes().vec();
                shape[3] = height;
                shape[4] = width;
                canvas = nn::construction_empty(shape, tile.options());
            }
            canvas.narrow(3, out_y, tile.size(3)).narrow(4, out_x, tile.size(4)).copy_(tile);
            out_x += tile.size(4);
        }
        row_tails = new_tails;
        out_y += tile.size(3);
    }
    return canvas;
}

torch::Tensor MinimaxH3VideoVAEImpl::decode_temporal(const torch::Tensor& z_in,
                                                     int64_t spatial_tile_pixels) {
    torch::NoGradGuard ng;
    const int64_t chunk     = cfg_.tokens_chunk();
    const int64_t ov        = cfg_.token_overlap();
    const int64_t pre       = cfg_.frame_pre_padding();
    const int64_t chunk_dec = chunk * cfg_.vae_ratio_t;
    const int64_t splits    = (cfg_.token_drop > 0) ? 2 : 1;

    // The encoder dropped `token_drop` tokens off the tail, so the chunk grid is
    // aligned against the PRE-drop length; ignoring that shifts every boundary.
    int64_t pseudo = z_in.size(2) + cfg_.token_drop;
    int64_t pad_tokens = 0;
    if (const int64_t rem = pseudo % chunk; rem != 0) {
        pad_tokens = chunk - rem;
        pseudo += pad_tokens;
    }
    int64_t num_chunks = pseudo / chunk - (cfg_.token_drop > 0 ? 1 : 0);
    if (num_chunks < 1) {          // too few tokens for one chunk (T_lat == 2)
        pad_tokens += chunk;
        num_chunks += 1;
    }
    auto z = z_in;
    if (pad_tokens > 0)
        z = torch::cat({z, z.narrow(2, z.size(2) - 1, 1).repeat({1, 1, pad_tokens, 1, 1})}, 2);

    const int64_t out_frames = temporal_frame_plan(z.size(2), num_chunks, pad_tokens);

    torch::Tensor dec, dec_overlap;
    int64_t write_pos = 0;
    auto write_part = [&](const torch::Tensor& part) {
        if (part.size(2) <= 0) return;
        if (!dec.defined()) {
            auto shape = part.sizes().vec();
            shape[2] = out_frames;
            dec = nn::construction_empty(shape, part.options());
        }
        const int64_t n = std::min(part.size(2), std::max<int64_t>(0, out_frames - write_pos));
        if (n <= 0) return;
        dec.narrow(2, write_pos, n).copy_(part.narrow(2, 0, n));
        write_pos += n;
    };

    for (int64_t i = 0; i < num_chunks; ++i) {
        const int64_t t0 = std::min(i * chunk, z.size(2));
        const int64_t t1 = std::min(t0 + chunk + ov, z.size(2));
        auto clip_latent = z.narrow(2, t0, t1 - t0);
        auto clip_dec = spatial_tile_pixels
            ? decode_tiles(clip_latent, spatial_tile_pixels)
            : decode_chunk(clip_latent);
        for (int64_t j = 0; j < splits; ++j) {
            const int64_t f0 = j * chunk_dec;
            const int64_t f1 = std::min(f0 + chunk_dec, clip_dec.size(2));
            if (f1 - f0 <= pre) continue;
            auto part = clip_dec.narrow(2, f0 + pre, f1 - f0 - pre);
            if (j == 0) {
                if (dec_overlap.defined()) {
                    part = h3_blend(dec_overlap, part, cfg_.frame_overlap(), 2);
                    dec_overlap = torch::Tensor();
                }
                write_part(part);
            } else {
                dec_overlap = part.contiguous();
            }
        }
        if (i == num_chunks - 1 && dec_overlap.defined()) {
            write_part(dec_overlap);
            dec_overlap = torch::Tensor();
        }
    }
    return dec;
}

torch::Tensor MinimaxH3VideoVAEImpl::encode(const torch::Tensor& x_in) {
    torch::NoGradGuard ng;
    auto x = x_in.dim() == 4 ? x_in.unsqueeze(2) : x_in;
    const auto wdt = encoder->conv_in->weight.scalar_type();
    // [-1,1] -> [0,1] -> ImageNet-normalised, in the encoder's own dtype.
    x = ((x.to(torch::kFloat32) + 1.0) * 0.5 - transfer_prepared_tensor(pixel_mean, x.device()))
            / transfer_prepared_tensor(pixel_std, x.device());
    x = x.to(wdt);

    torch::Tensor moments;
    if (x.size(2) == 1) {
        // Single frame — the keyframe path. Taking the LAST temporal row is not
        // cosmetic: the causal stack emits one row here and the reference reads
        // it from the end, which is what makes a keyframe latent line up with
        // the same frame seen inside a clip.
        moments = quant_conv->forward(encoder->forward(x));
        moments = moments.narrow(2, moments.size(2) - 1, 1);
    } else {
        // Whole clips encode in clip_length windows, repeat-padded to a multiple.
        auto xs = x;
        if (const int64_t rem = xs.size(2) % cfg_.clip_length; rem != 0) {
            const int64_t pad = cfg_.clip_length - rem;
            xs = torch::cat({xs, xs.narrow(2, xs.size(2) - 1, 1).repeat({1, 1, pad, 1, 1})}, 2);
        }
        std::vector<torch::Tensor> zs;
        for (int64_t s = 0; s < xs.size(2); s += cfg_.clip_length)
            zs.push_back(quant_conv->forward(
                encoder->forward(xs.narrow(2, s, cfg_.clip_length))));
        moments = zs.size() == 1 ? zs[0] : torch::cat(zs, 2);
        if (cfg_.token_drop > 0)
            moments = moments.narrow(2, 0, moments.size(2) - cfg_.token_drop);
    }

    // Posterior MEAN only — the first half of the doubled channel axis.
    auto mean = moments.to(torch::kFloat32).narrow(1, 0, cfg_.latent_ch);
    auto lm = latents_mean.view({1, -1, 1, 1, 1}).to(mean.options());
    auto ls = latents_std.view({1, -1, 1, 1, 1}).to(mean.options());
    return (mean - lm) / ls;
}

}  // namespace foxburrow
