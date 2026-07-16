#include "foxburrow/flux_vae.hpp"
#include "foxburrow/vae_common.hpp"

#include "foxburrow/state_dict_loader.hpp"

namespace foxburrow {

namespace {

constexpr int kGroupNormGroups = 32;
constexpr double kGroupNormEps = 1e-6;

// Factories shared via vae_common (they construct, never name — key parity is unaffected).
foxburrow::nn::GroupNorm make_gn(int channels) { return vae_common::gn32(channels); }

foxburrow::nn::Conv2d make_conv3x3(int in_ch, int out_ch) { return vae_common::conv3x3(in_ch, out_ch); }

}  // namespace

// ---------- FluxVAEDecoder ----------

FluxVAEDecoderImpl::FluxVAEDecoderImpl() {
    const int ch = 128;
    const std::vector<int> ch_mult = {1, 2, 4, 4};
    const int num_res_blocks = 2;
    const int z_channels = 16;          // <-- Flux delta (SDXL = 4)
    const int out_channels = 3;
    const int blocks_per_stage = num_res_blocks + 1;

    const int n_stages = static_cast<int>(ch_mult.size());
    int block_in = ch * ch_mult.back();   // 512

    conv_in = register_module("conv_in", make_conv3x3(z_channels, block_in));
    mid     = register_module("mid", VAEDecoderMid(block_in));

    up = register_module("up", torch::nn::ModuleList());
    for (int i = 0; i < n_stages; ++i) {
        const int out_ch = ch * ch_mult[i];
        const int in_ch  = (i == n_stages - 1) ? block_in : (ch * ch_mult[i + 1]);
        const bool has_upsample = (i > 0);
        up->push_back(VAEUpStage(in_ch, out_ch, blocks_per_stage, has_upsample));
    }

    const int final_ch = ch * ch_mult[0];  // 128
    norm_out = register_module("norm_out", make_gn(final_ch));
    conv_out = register_module("conv_out", make_conv3x3(final_ch, out_channels));
}

torch::Tensor FluxVAEDecoderImpl::forward(const torch::Tensor& z) {
    auto h = conv_in->forward(z);
    h = mid->forward(h);
    // Execute stages from highest index DOWN to 0 (mirror of encoder).
    for (int i = static_cast<int>(up->size()) - 1; i >= 0; --i) {
        h = up[i]->as<VAEUpStageImpl>()->forward(h);
    }
    h = torch::silu(norm_out->forward(h));
    h = conv_out->forward(h);
    return h;
}

// ---------- FluxAutoencoderKL ----------

FluxAutoencoderKLImpl::FluxAutoencoderKLImpl() {
    decoder = register_module("decoder", FluxVAEDecoder());
}

torch::Tensor FluxAutoencoderKLImpl::decode(const torch::Tensor& latents) {
    // Flux convention: image = decoder((latents / scaling_factor) + shift_factor).
    // Diffusers source: `latents = (latents / scaling_factor) + shift_factor` then decode.
    auto z = (latents / static_cast<double>(kFluxVAEScalingFactor)) +
             static_cast<double>(kFluxVAEShiftFactor);
    return decoder->forward(z);
}

}  // namespace foxburrow
