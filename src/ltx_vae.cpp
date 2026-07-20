#include "foxburrow/ltx_vae.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace foxburrow {
namespace {

// Conv3d with SPATIAL padding only — the temporal axis is padded causally by the
// caller, so padding here is (0, 1, 1).
torch::nn::Conv3d conv3d_k3(int64_t in_ch, int64_t out_ch) {
    return torch::nn::Conv3d(
        torch::nn::Conv3dOptions(in_ch, out_ch, {3, 3, 3})
            .stride({1, 1, 1})
            .padding({0, 1, 1})
            .bias(true));
}

// Causal temporal padding: REPLICATE the first frame (kernel-1 = 2 copies).
// Zero-padding here does not fail — it just darkens and destabilises the
// opening frames, which is exactly the class of bug that survives a smoke test.
torch::Tensor causal_pad_t(const torch::Tensor& x, int64_t pad = 2) {
    if (pad <= 0 || x.size(2) == 0) return x;
    auto first = x.narrow(2, 0, 1);
    auto rep = first.repeat({1, 1, pad, 1, 1});
    return torch::cat({rep, x}, 2);
}

torch::Tensor causal_conv(torch::nn::Conv3d& c, const torch::Tensor& x) {
    return c->forward(causal_pad_t(x));
}

// x / sqrt(mean(x^2, dim=1) + 1e-8) — parameter-free, over the CHANNEL axis.
torch::Tensor pixel_norm(const torch::Tensor& x) {
    auto x32 = x.to(torch::kFloat32);
    auto d = torch::sqrt(x32.pow(2).mean(1, /*keepdim=*/true) + 1e-8);
    return (x32 / d).to(x.scalar_type());
}

}  // namespace

// ---------------------------------------------------------------------------
LtxVaeResBlockImpl::LtxVaeResBlockImpl(int64_t ch) {
    conv1 = register_module("conv1", conv3d_k3(ch, ch));
    conv2 = register_module("conv2", conv3d_k3(ch, ch));
}

torch::Tensor LtxVaeResBlockImpl::forward(const torch::Tensor& x) {
    auto h = causal_conv(conv1, torch::silu(pixel_norm(x)));
    h = causal_conv(conv2, torch::silu(pixel_norm(h)));
    // norm3 is Identity and there is no conv_shortcut (in == out), so the
    // residual is the raw input.
    return x + h;
}

// ---------------------------------------------------------------------------
LtxVaeUpsampleImpl::LtxVaeUpsampleImpl(int64_t in_ch, int64_t out_ch,
                                       int64_t st, int64_t sh, int64_t sw)
    : st_(st), sh_(sh), sw_(sw) {
    conv = register_module("conv", conv3d_k3(in_ch, out_ch));
}

torch::Tensor LtxVaeUpsampleImpl::forward(const torch::Tensor& x) {
    auto y = causal_conv(conv, x);                       // [B, C*st*sh*sw, T, H, W]
    const int64_t B = y.size(0), T = y.size(2), H = y.size(3), W = y.size(4);
    const int64_t C = y.size(1) / (st_ * sh_ * sw_);

    // "b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)"
    y = y.view({B, C, st_, sh_, sw_, T, H, W})
         .permute({0, 1, 5, 2, 6, 3, 7, 4})              // b c d p1 h p2 w p3
         .reshape({B, C, T * st_, H * sh_, W * sw_});

    // The first temporal frame is the one the causal padding invented.
    if (st_ == 2 && y.size(2) > 0) y = y.narrow(2, 1, y.size(2) - 1);
    return y.contiguous();
}

// ---------------------------------------------------------------------------
namespace {
// (res_count, up: in, out, st, sh, sw) in checkpoint order. Derived from the
// config's decoder_blocks read in reverse, and cross-checked against every
// tensor shape in the file.
struct BlockSpec { int res; int64_t ch; int64_t up_in, up_out, st, sh, sw; };
const std::vector<BlockSpec>& decoder_spec() {
    static const std::vector<BlockSpec> spec = {
        {2, 1024, 0, 0, 0, 0, 0},              // 0: res x2 @1024
        {0, 0, 1024, 4096, 2, 2, 2},           // 1: up  -> 512
        {2,  512, 0, 0, 0, 0, 0},              // 2
        {0, 0,  512, 4096, 2, 2, 2},           // 3: up  -> 512
        {4,  512, 0, 0, 0, 0, 0},              // 4
        {0, 0,  512,  512, 2, 1, 1},           // 5: up  -> 256 (temporal)
        {6,  256, 0, 0, 0, 0, 0},              // 6
        {0, 0,  256,  512, 1, 2, 2},           // 7: up  -> 128 (spatial)
        {4,  128, 0, 0, 0, 0, 0},              // 8
    };
    return spec;
}
}  // namespace

LtxVideoVAEImpl::LtxVideoVAEImpl() {
    conv_in  = register_module("conv_in",  conv3d_k3(kLatentChannels, 1024));
    int i = 0;
    for (const auto& b : decoder_spec()) {
        if (b.res > 0) {
            for (int r = 0; r < b.res; ++r) {
                auto m = LtxVaeResBlock(b.ch);
                register_module("b" + std::to_string(i) + "_r" + std::to_string(r), m);
                blocks_.emplace_back(i, torch::nn::AnyModule(m));
            }
        } else {
            auto m = LtxVaeUpsample(b.up_in, b.up_out, b.st, b.sh, b.sw);
            register_module("b" + std::to_string(i) + "_up", m);
            blocks_.emplace_back(i, torch::nn::AnyModule(m));
        }
        ++i;
    }
    // 48 = 3 * patch^2; the pixel-unshuffle to RGB happens after this conv.
    conv_out = register_module("conv_out", conv3d_k3(128, 3 * kPatch * kPatch));
}

torch::Tensor LtxVideoVAEImpl::decode(const torch::Tensor& z) {
    torch::NoGradGuard ng;
    TORCH_CHECK(z.dim() == 5, "ltx-vae: expected [B,T,C,h,w]");

    // [B,T,C,h,w] -> [B,C,T,h,w]; the decoder is channel-first in 3D.
    auto x = z.permute({0, 2, 1, 3, 4}).contiguous();

    // Latents arrive NORMALISED from the DiT. x*std + mean, per channel.
    if (mean_of_means_.defined()) {
        auto m = mean_of_means_.view({1, -1, 1, 1, 1}).to(x.options());
        auto s = std_of_means_.view({1, -1, 1, 1, 1}).to(x.options());
        x = x * s + m;
    }

    x = causal_conv(conv_in, x);
    for (auto& [idx, m] : blocks_) {
        (void)idx;
        x = m.forward<torch::Tensor>(x);
    }
    x = causal_conv(conv_out, torch::silu(pixel_norm(x)));   // [B,48,T,H,W]

    // 48 -> 3 by pixel-unshuffle of 4. The channel axis decomposes as
    // (c p r q) with p the temporal patch (1 here), and the output pairs
    // h with q — the FASTEST index — and w with r, the middle one.
    // Swapping those two is shape-compatible (both are 4) and transposes the
    // pixels inside every 4x4 patch, which reads as a checkerboard dither over
    // an otherwise plausible image.
    const int64_t B = x.size(0), T = x.size(2), H = x.size(3), W = x.size(4);
    x = x.view({B, 3, kPatch, kPatch, T, H, W})              // dim2 = r, dim3 = q
         .permute({0, 4, 1, 5, 3, 6, 2})                     // b f c h q w r
         .reshape({B, T, 3, H * kPatch, W * kPatch});

    // The decoder emits in [-1,1]; the encoder's input convention.
    return (x + 1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
}

void LtxVideoVAEImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    int loaded = 0, missing = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[ltx-vae] missing {}", key); ++missing; return; }
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        dst.set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        dst.data().copy_(f.materialize(key).to(dtype), /*non_blocking=*/true);
        ++loaded;
    };
    auto put_conv = [&](torch::nn::Conv3d& c, const std::string& base) {
        put(c->weight, base + ".weight");
        put(c->bias,   base + ".bias");
    };

    put_conv(conv_in,  "decoder.conv_in.conv");
    put_conv(conv_out, "decoder.conv_out.conv");

    // blocks_ is in checkpoint order and carries its up_block index, so the
    // per-block key prefix reconstructs directly.
    std::vector<int> res_seen(decoder_spec().size(), 0);
    for (auto& [idx, m] : blocks_) {
        const std::string p = "decoder.up_blocks." + std::to_string(idx);
        if (auto* rb = m.ptr()->as<LtxVaeResBlockImpl>()) {
            const int r = res_seen[static_cast<std::size_t>(idx)]++;
            put_conv(rb->conv1, p + ".res_blocks." + std::to_string(r) + ".conv1.conv");
            put_conv(rb->conv2, p + ".res_blocks." + std::to_string(r) + ".conv2.conv");
        } else if (auto* ub = m.ptr()->as<LtxVaeUpsampleImpl>()) {
            put_conv(ub->conv, p + ".conv.conv");
        }
    }

    // Per-channel latent statistics. Kept in fp32: they are a whitening
    // transform, and rounding them into bf16 shifts the decoded range.
    if (f.get("per_channel_statistics.mean-of-means")) {
        mean_of_means_ = f.materialize("per_channel_statistics.mean-of-means")
                             .to(torch::kFloat32).to(device);
        std_of_means_  = f.materialize("per_channel_statistics.std-of-means")
                             .to(torch::kFloat32).to(device);
        loaded += 2;
    } else {
        spdlog::warn("[ltx-vae] no per_channel_statistics — latents will NOT be "
                     "un-normalised and the clip will look washed out");
    }

    spdlog::info("[ltx-vae] loaded {} tensors ({} missing) onto {} as {}",
                 loaded, missing, device.str(), c10::toString(dtype));
    if (missing) throw std::runtime_error("ltx-vae: " + std::to_string(missing) +
                                          " missing tensors");
}


int ltx_vae_selftest(const std::string& ckpt, const std::string&,
                     int device_index, const std::string& dump_dir) {
    torch::NoGradGuard ng;
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);

    auto f = SafetensorsFile::open(ckpt);
    LtxVideoVAE vae;
    vae->load(*f, dev, torch::kBFloat16);

    // A small latent, shaped exactly as the DiT emits: [B,T,128,h,w].
    const int64_t T = 4, h = 8, w = 12;
    auto z = torch::randn({1, T, LtxVideoVAEImpl::kLatentChannels, h, w},
                          torch::TensorOptions().device(dev).dtype(torch::kBFloat16));

    auto t0 = std::chrono::steady_clock::now();
    auto px = vae->decode(z);
    torch::cuda::synchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    spdlog::info("[ltx-vae] decode [1,{},128,{},{}] -> [{},{},{},{},{}] in {:.0f} ms",
                 T, h, w, px.size(0), px.size(1), px.size(2), px.size(3), px.size(4), ms);

    const int64_t want_t = T * LtxVideoVAEImpl::kTemporalScale;
    const bool shape_ok = px.size(2) == 3 &&
                          px.size(3) == h * LtxVideoVAEImpl::kSpatialScale &&
                          px.size(4) == w * LtxVideoVAEImpl::kSpatialScale;
    const bool finite = torch::isfinite(px.to(torch::kFloat32)).all().item<bool>();
    auto p32 = px.to(torch::kFloat32);
    spdlog::info("[ltx-vae] frames {} (temporal x{} of {} would be {}), "
                 "mean {:.4f} std {:.4f}",
                 px.size(1), LtxVideoVAEImpl::kTemporalScale, T, want_t,
                 p32.mean().item<float>(), p32.std().item<float>());

    if (!dump_dir.empty()) {
        std::filesystem::create_directories(dump_dir);
        auto u8 = p32.squeeze(0).mul(255.0f).clamp(0, 255).to(torch::kUInt8)
                     .permute({0, 2, 3, 1}).contiguous().cpu();
        for (int64_t i = 0; i < std::min<int64_t>(u8.size(0), 4); ++i) {
            auto fr = u8[i].contiguous();
            auto png = encode_png_rgb(static_cast<int>(fr.size(1)), static_cast<int>(fr.size(0)),
                std::span<const uint8_t>(fr.data_ptr<uint8_t>(),
                                         static_cast<std::size_t>(fr.numel())));
            char name[64];
            std::snprintf(name, sizeof name, "vae_%02ld.png", static_cast<long>(i));
            std::ofstream fo(std::filesystem::path(dump_dir) / name, std::ios::binary);
            fo.write(reinterpret_cast<const char*>(png.data()),
                     static_cast<std::streamsize>(png.size()));
        }
    }

    const bool pass = shape_ok && finite;
    if (!shape_ok) spdlog::error("[ltx-vae] unexpected output shape");
    if (!finite)   spdlog::error("[ltx-vae] non-finite output");
    spdlog::info("[ltx-vae] selftest {}", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace foxburrow
