#include "foxburrow/weights.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/minimax_h3_audio_vae.hpp"
#include "foxburrow/h3_vae_load.hpp"
#include "foxburrow/resident_layout.hpp"
#include "foxburrow/plan_access.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <ATen/ATen.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

namespace {

// The reference's get_padding: keeps the length under a dilated odd kernel.
int64_t same_padding(int64_t kernel, int64_t dilation) {
    return (kernel * dilation - dilation) / 2;
}

}  // namespace

// ---------------------------------------------------------------------------
H3Conv1dImpl::H3Conv1dImpl(int64_t in_ch, int64_t out_ch, int64_t kernel,
                           int64_t stride, int64_t padding, int64_t dilation,
                           bool with_bias, bool transposed)
    : in_ch_(in_ch), out_ch_(out_ch), kernel_(kernel), stride_(stride),
      padding_(padding), dilation_(dilation), with_bias_(with_bias),
      transposed_(transposed) {
    H3Conv1dImpl::reset();
}

void H3Conv1dImpl::reset() {
    // ConvTranspose1d stores [in, out, k]; Conv1d stores [out, in, k].
    weight = register_parameter("weight", transposed_
        ? nn::construction_empty({in_ch_, out_ch_, kernel_})
        : nn::construction_empty({out_ch_, in_ch_, kernel_}));
    bias = with_bias_ ? register_parameter("bias", nn::construction_empty({out_ch_}))
                      : register_parameter("bias", {}, /*requires_grad=*/false);
}

torch::Tensor H3Conv1dImpl::forward(const torch::Tensor& x) {
    if (transposed_)
        return at::conv_transpose1d(x, weight, bias, stride_, padding_,
                                    /*output_padding=*/0, /*groups=*/1, dilation_);
    return at::conv1d(x, weight, bias, stride_, padding_, dilation_, /*groups=*/1);
}

// ---------------------------------------------------------------------------
H3SnakeBetaImpl::H3SnakeBetaImpl(int64_t channels) : channels_(channels) {
    H3SnakeBetaImpl::reset();
}

void H3SnakeBetaImpl::reset() {
    alpha = register_parameter("alpha", nn::construction_empty({channels_}));
    beta  = register_parameter("beta",  nn::construction_empty({channels_}));
}

torch::Tensor H3SnakeBetaImpl::forward(const torch::Tensor& x) {
    // LOG scale on disk. exp() is not a normalisation nicety here — reading the
    // stored values as linear leaves alpha near 1 and flattens the activation.
    auto a = torch::exp(alpha.to(x.dtype())).view({1, -1, 1});
    auto b = torch::exp(beta.to(x.dtype())).view({1, -1, 1});
    auto s = torch::sin(a * x);
    return x + s * s / (b + 1e-9);
}

// ---------------------------------------------------------------------------
H3Activation1dImpl::H3Activation1dImpl(int64_t channels, int64_t kernel_size,
                                       int64_t ratio)
    : channels_(channels), kernel_(kernel_size), ratio_(ratio) {
    H3Activation1dImpl::reset();
}

void H3Activation1dImpl::reset() {
    act = register_module("act", H3SnakeBeta(channels_));
    up_filter   = register_buffer("up_filter",   nn::construction_empty({1, 1, kernel_}));
    down_filter = register_buffer("down_filter", nn::construction_empty({1, 1, kernel_}));
}

torch::Tensor H3Activation1dImpl::forward(const torch::Tensor& x_in) {
    const int64_t C = fb::raw_size(x_in, 1);   // (the channels: a constant of the layout)
    // ---- upsample x ratio (transposed conv with the sinc kernel) ----
    const int64_t pad       = kernel_ / ratio_ - 1;
    const int64_t pad_left  = pad * ratio_ + (kernel_ - ratio_) / 2;
    const int64_t pad_right = pad * ratio_ + (kernel_ - ratio_ + 1) / 2;
    auto x = at::pad(x_in, {pad, pad}, "replicate");
    x = at::conv_transpose1d(x, up_filter.to(x.dtype()).expand({C, -1, -1}),
                             /*bias=*/{}, /*stride=*/ratio_, /*padding=*/0,
                             /*output_padding=*/0, /*groups=*/C, /*dilation=*/1)
            * static_cast<double>(ratio_);
    x = fb::narrow(x, -1, pad_left, fb::dim(x, -1) - pad_left - pad_right);

    x = act->forward(x);

    // ---- downsample x ratio (strided low-pass) ----
    const int64_t dl = kernel_ / 2 - (kernel_ % 2 == 0 ? 1 : 0);
    const int64_t dr = kernel_ / 2;
    x = at::pad(x, {dl, dr}, "replicate");
    const std::vector<int64_t> st{ratio_}, pd{0}, dl1{1};
    return at::conv1d(x, down_filter.to(x.dtype()).expand({C, -1, -1}),
                      torch::Tensor{}, st, pd, dl1, /*groups=*/C);
}

// ---------------------------------------------------------------------------
H3AmpBlockImpl::H3AmpBlockImpl(int64_t channels, int64_t kernel,
                               std::vector<int64_t> dilations)
    : channels_(channels), kernel_(kernel), dilations_(std::move(dilations)) {
    H3AmpBlockImpl::reset();
}

void H3AmpBlockImpl::reset() {
    convs1_.clear();
    convs2_.clear();
    acts_.clear();
    for (std::size_t i = 0; i < dilations_.size(); ++i) {
        const int64_t d = dilations_[i];
        convs1_.push_back(register_module("convs1_" + std::to_string(i),
            H3Conv1d(channels_, channels_, kernel_, 1, same_padding(kernel_, d), d)));
        convs2_.push_back(register_module("convs2_" + std::to_string(i),
            H3Conv1d(channels_, channels_, kernel_, 1, same_padding(kernel_, 1), 1)));
    }
    for (std::size_t i = 0; i < dilations_.size() * 2; ++i)
        acts_.push_back(register_module("act_" + std::to_string(i),
                                        H3Activation1d(channels_)));
}

torch::Tensor H3AmpBlockImpl::forward(const torch::Tensor& x_in) {
    // activations[::2] pair with convs1 and activations[1::2] with convs2 — the
    // list is interleaved, not two contiguous halves.
    auto x = x_in;
    for (std::size_t i = 0; i < convs1_.size(); ++i) {
        auto xt = convs1_[i]->forward(acts_[i * 2]->forward(x));
        xt = convs2_[i]->forward(acts_[i * 2 + 1]->forward(xt));
        x = xt + x;
    }
    return x;
}

// ---------------------------------------------------------------------------
H3BigVGANImpl::H3BigVGANImpl(const MinimaxH3AudioVaeConfig& cfg) : cfg_(cfg) {
    H3BigVGANImpl::reset();
}

void H3BigVGANImpl::reset() {
    conv_pre = register_module("conv_pre",
        H3Conv1d(cfg_.latent_dim, cfg_.decoder_dim, 7, 1, 3));

    ups_.clear();
    resblocks_.clear();
    int64_t ch = cfg_.decoder_dim;
    for (std::size_t i = 0; i < cfg_.upsample_rates.size(); ++i) {
        const int64_t u = cfg_.upsample_rates[i];
        const int64_t k = cfg_.upsample_kernel_sizes[i];
        const int64_t in_ch  = cfg_.decoder_dim >> i;
        const int64_t out_ch = cfg_.decoder_dim >> (i + 1);
        ups_.push_back(register_module("up_" + std::to_string(i),
            H3Conv1d(in_ch, out_ch, k, u, (k - u) / 2, 1, true, /*transposed=*/true)));
        for (std::size_t j = 0; j < cfg_.resblock_kernels.size(); ++j)
            resblocks_.push_back(register_module(
                "resblock_" + std::to_string(i) + "_" + std::to_string(j),
                H3AmpBlock(out_ch, cfg_.resblock_kernels[j], cfg_.resblock_dilations[j])));
        ch = out_ch;
    }
    activation_post = register_module("activation_post", H3Activation1d(ch));
    // No bias on the final projection, and no tanh: the output is clamped.
    conv_post = register_module("conv_post",
        H3Conv1d(ch, 1, 7, 1, 3, 1, /*with_bias=*/false));
}

torch::Tensor H3BigVGANImpl::forward(const torch::Tensor& x_in) {
    auto x = conv_pre->forward(x_in);
    const std::size_t nk = cfg_.resblock_kernels.size();
    for (std::size_t i = 0; i < ups_.size(); ++i) {
        x = ups_[i]->forward(x);
        torch::Tensor xs;
        for (std::size_t j = 0; j < nk; ++j) {
            auto y = resblocks_[i * nk + j]->forward(x);
            xs = xs.defined() ? xs + y : y;
        }
        x = xs / static_cast<double>(nk);
    }
    x = activation_post->forward(x);
    return conv_post->forward(x).clamp(-1.0, 1.0);
}

// ---------------------------------------------------------------------------
MinimaxH3AudioVAEImpl::MinimaxH3AudioVAEImpl(const MinimaxH3AudioVaeConfig& cfg)
    : cfg_(cfg) {
    MinimaxH3AudioVAEImpl::reset();
}

void MinimaxH3AudioVAEImpl::reset() {
    dec_in_proj = register_module("dec_in_proj",
        H3Conv1d(cfg_.latent_ch, cfg_.latent_dim, 1));
    decoder = register_module("decoder", H3BigVGAN(cfg_));
    latents_mean = register_buffer("latents_mean", torch::zeros({cfg_.latent_ch}, nn::construction_options()));
    latents_std  = register_buffer("latents_std",  torch::ones({cfg_.latent_ch}, nn::construction_options()));
}

MinimaxH3AudioVaeConfig MinimaxH3AudioVAEImpl::config_from_file(const WeightSource& f) {
    MinimaxH3AudioVaeConfig c;
    auto dim = [&](const std::string& k, int axis) -> int64_t {
        auto e = f.get(k);
        if (!e) throw std::runtime_error("minimax-h3 audio vae: missing '" + k + "'");
        return static_cast<int64_t>(e->shape.at(static_cast<std::size_t>(axis)));
    };
    c.latent_dim  = dim("dec_in_proj.weight", 0);
    c.latent_ch   = dim("dec_in_proj.weight", 1);
    c.decoder_dim = dim("decoder.conv_pre.weight", 0);
    // The upsample ladder is fixed by the 800-sample hop; read the kernel sizes
    // back so a differently-tuned export does not silently mis-shape.
    for (std::size_t i = 0; i < c.upsample_kernel_sizes.size(); ++i) {
        const std::string k = "decoder.ups." + std::to_string(i) + ".0.weight";
        if (f.get(k)) c.upsample_kernel_sizes[i] = dim(k, 2);
    }
    return c;
}

void MinimaxH3AudioVAEImpl::load(const WeightSource& f, torch::Device device,
                                 c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1) -- same rule as the video VAE beside
    // it. Lifetime is a property of the ALLOCATION, not of the enclosing scope.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    DeclaredWeightFill load_scope(device, "h3-audio-vae", DeclaredWeightFill::Covers::stage,
                                  DeclaredWeightFill::Key::layout);
    int loaded = 0, missing = 0;
    auto put = [&](torch::Tensor dst, const std::string& key, c10::ScalarType dt) {
        auto e = f.get(key);
        if (!e) { ++missing; return; }
        bind_inference_tensor(dst, upload_h3_vae_weight(f.materialize_ready(key, dt), device));
        ++loaded;
    };
    auto put_conv = [&](H3Conv1d& c, const std::string& base) {
        put(c->weight, base + ".weight", dtype);
        if (c->with_bias_) put(c->bias, base + ".bias", dtype);
    };
    auto put_act = [&](H3Activation1d& a, const std::string& base) {
        put(a->act->alpha, base + ".act.alpha", torch::kFloat32);
        put(a->act->beta,  base + ".act.beta",  torch::kFloat32);
        // The kaiser-sinc windows come from the file rather than being rederived
        // here; see the header note.
        put(a->up_filter,   base + ".upsample.filter", dtype);
        put(a->down_filter, base + ".downsample.lowpass.filter", dtype);
    };

    put_conv(dec_in_proj, "dec_in_proj");
    put_conv(decoder->conv_pre,  "decoder.conv_pre");
    put_conv(decoder->conv_post, "decoder.conv_post");
    put_act(decoder->activation_post, "decoder.activation_post");
    for (std::size_t i = 0; i < decoder->ups_.size(); ++i)
        put_conv(decoder->ups_[i], "decoder.ups." + std::to_string(i) + ".0");
    for (std::size_t r = 0; r < decoder->resblocks_.size(); ++r) {
        const std::string p = "decoder.resblocks." + std::to_string(r) + ".";
        auto& b = decoder->resblocks_[r];
        for (std::size_t i = 0; i < b->convs1_.size(); ++i) {
            put_conv(b->convs1_[i], p + "convs1." + std::to_string(i));
            put_conv(b->convs2_[i], p + "convs2." + std::to_string(i));
        }
        for (std::size_t i = 0; i < b->acts_.size(); ++i)
            put_act(b->acts_[i], p + "activations." + std::to_string(i));
    }
    put(latents_mean, "latents_mean", torch::kFloat32);
    put(latents_std,  "latents_std",  torch::kFloat32);

    spdlog::info("[minimax-h3-audio-vae] loaded {} tensors ({} missing) on {} — "
                 "{} Hz, {} latent fps",
                 loaded, missing, device.str(), cfg_.sample_rate,
                 cfg_.latents_per_second());
    if (missing > 0)
        throw std::runtime_error("minimax-h3 audio vae: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
    load_scope.validate(*this);
}

torch::Tensor MinimaxH3AudioVAEImpl::decode(const torch::Tensor& z_in) {
    torch::NoGradGuard ng;
    const auto B = fb::dim(z_in, 0), C = fb::dim(z_in, 1), S = fb::dim(z_in, 2), T = fb::dim(z_in, 3);
    // The two stereo channels fold into the BATCH: the vocoder is mono.
    auto z = fb::reshape(z_in.permute({0, 2, 1, 3}), {B * S, C, T}).to(torch::kFloat32);
    auto m = latents_mean.view({1, -1, 1}).to(z.options());
    auto s = latents_std.view({1, -1, 1}).to(z.options());
    z = z * s + m;

    auto wdt = dec_in_proj->weight.scalar_type();
    auto x = decoder->forward(dec_in_proj->forward(z.to(wdt)));   // [B*S, 1, L]
    return fb::reshape(x, {B, S, fb::dim(x, 1) * fb::dim(x, 2)}).to(torch::kFloat32);
}

}  // namespace foxburrow
