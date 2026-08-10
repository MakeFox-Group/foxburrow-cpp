#include "foxburrow/ltx_upsampler.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDAGuard.h>

#include <fstream>
#include <stdexcept>

namespace foxburrow {
namespace {

torch::nn::Conv3d conv3d_k3(int64_t in_c, int64_t out_c) {
    // Ordinary zero padding on all three axes — this model is NOT causal,
    // unlike the VAE.
    return torch::nn::Conv3d(
        torch::nn::Conv3dOptions(in_c, out_c, {3, 3, 3}).padding({1, 1, 1}).bias(true));
}

}  // namespace

LtxUpResBlockImpl::LtxUpResBlockImpl(int64_t ch) {
    conv1 = register_module("conv1", conv3d_k3(ch, ch));
    norm1 = register_module("norm1", torch::nn::GroupNorm(
                torch::nn::GroupNormOptions(32, ch)));
    conv2 = register_module("conv2", conv3d_k3(ch, ch));
    norm2 = register_module("norm2", torch::nn::GroupNorm(
                torch::nn::GroupNormOptions(32, ch)));
}

torch::Tensor LtxUpResBlockImpl::forward(const torch::Tensor& x) {
    auto h = norm1->forward(conv1->forward(x));
    h = torch::silu(h);
    h = norm2->forward(conv2->forward(h));
    // SiLU AFTER the residual add.
    return torch::silu(h + x);
}

// ---------------------------------------------------------------------------
LtxLatentUpsamplerImpl::LtxLatentUpsamplerImpl(int64_t in_ch, int64_t mid, int blocks)
    : mid_(mid) {
    initial_conv = register_module("initial_conv", conv3d_k3(in_ch, mid));
    initial_norm = register_module("initial_norm",
                     torch::nn::GroupNorm(torch::nn::GroupNormOptions(32, mid)));
    for (int i = 0; i < blocks; ++i)
        res_.push_back(register_module("res" + std::to_string(i), LtxUpResBlock(mid)));
    // Conv2d: the spatial upsample runs per frame.
    upsampler = register_module("upsampler",
                  torch::nn::Conv2d(torch::nn::Conv2dOptions(mid, 4 * mid, 3)
                                        .padding(1).bias(true)));
    for (int i = 0; i < blocks; ++i)
        post_.push_back(register_module("post" + std::to_string(i), LtxUpResBlock(mid)));
    final_conv = register_module("final_conv", conv3d_k3(mid, in_ch));
}

torch::Tensor LtxLatentUpsamplerImpl::forward(const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    TORCH_CHECK(latent.dim() == 5, "ltx-upsampler: expected [B,T,C,h,w]");
    // [B,T,C,h,w] -> [B,C,T,h,w]
    auto x = latent.permute({0, 2, 1, 3, 4}).contiguous();
    const int64_t B = x.size(0), T = x.size(2);

    x = torch::silu(initial_norm->forward(initial_conv->forward(x)));
    for (auto& b : res_) x = b->forward(x);

    // Per-frame Conv2d then a 2D pixel shuffle:
    //   "b (c p1 p2) h w -> b c (h p1) (w p2)"
    {
        auto f = x.permute({0, 2, 1, 3, 4}).reshape({B * T, mid_, x.size(3), x.size(4)});
        f = upsampler->forward(f);                       // [B*T, 4*mid, h, w]
        const int64_t h = f.size(2), w = f.size(3);
        f = f.view({B * T, mid_, 2, 2, h, w})
             .permute({0, 1, 4, 2, 5, 3})                // b c h p1 w p2
             .reshape({B * T, mid_, h * 2, w * 2});
        x = f.view({B, T, mid_, h * 2, w * 2}).permute({0, 2, 1, 3, 4}).contiguous();
    }

    for (auto& b : post_) x = b->forward(x);
    x = final_conv->forward(x);
    return x.permute({0, 2, 1, 3, 4}).contiguous();      // back to [B,T,C,h,w]
}

void LtxLatentUpsamplerImpl::load(SafetensorsFile& f, torch::Device device,
                                  c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). This loader allocates explicitly --
    // at::empty(sizes, device) per parameter -- so an undeclared lifetime sends
    // every one of them to the stage's Transient lane band.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    int loaded = 0, missing = 0;
    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[ltx-ups] missing {}", key); ++missing; return; }
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        dst.set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        dst.data().copy_(f.materialize(key).to(dtype), /*non_blocking=*/true);
        ++loaded;
    };
    auto put_wb = [&](auto& m, const std::string& base) {
        put(m->weight, base + ".weight");
        put(m->bias,   base + ".bias");
    };
    auto put_block = [&](LtxUpResBlock& b, const std::string& base) {
        put_wb(b->conv1, base + ".conv1"); put_wb(b->norm1, base + ".norm1");
        put_wb(b->conv2, base + ".conv2"); put_wb(b->norm2, base + ".norm2");
    };

    put_wb(initial_conv, "initial_conv");
    put_wb(initial_norm, "initial_norm");
    for (std::size_t i = 0; i < res_.size(); ++i)
        put_block(res_[i], "res_blocks." + std::to_string(i));
    put_wb(upsampler, "upsampler.0");
    for (std::size_t i = 0; i < post_.size(); ++i)
        put_block(post_[i], "post_upsample_res_blocks." + std::to_string(i));
    put_wb(final_conv, "final_conv");

    spdlog::info("[ltx-ups] loaded {} tensors ({} missing) onto {} as {}",
                 loaded, missing, device.str(), c10::toString(dtype));
    if (missing) throw std::runtime_error("ltx-ups: missing tensors");
}


}  // namespace foxburrow
