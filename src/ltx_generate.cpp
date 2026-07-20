#include "foxburrow/ltx_generate.hpp"

#include "foxburrow/ltx_dit.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/ltx_tae.hpp"
#include "foxburrow/ltx_upsampler.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/ltx_text.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/video_encoder.hpp"

#include <spdlog/spdlog.h>

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>

namespace foxburrow {
namespace {

// Same as the Wan debug dumper; duplicated rather than shared because that one
// lives in wan_generate.cpp's anonymous namespace and this is 15 lines.
int64_t dump_png_chunk(const torch::Tensor& chunk, const std::string& dir, int64_t start) {
    std::filesystem::create_directories(dir);
    auto u8 = chunk.mul(255.0f).clamp(0, 255).to(torch::kUInt8)
                   .permute({0, 2, 3, 1}).contiguous().cpu();          // [t,H,W,3]
    const int H = static_cast<int>(u8.size(1)), W = static_cast<int>(u8.size(2));
    for (int64_t i = 0; i < u8.size(0); ++i) {
        auto fr  = u8[i].contiguous();
        auto png = encode_png_rgb(W, H,
            std::span<const uint8_t>(fr.data_ptr<uint8_t>(),
                                     static_cast<std::size_t>(fr.numel())));
        char name[64];
        std::snprintf(name, sizeof name, "frame_%04ld.png", static_cast<long>(start + i));
        std::ofstream fo(std::filesystem::path(dir) / name, std::ios::binary);
        fo.write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
    }
    return u8.size(0);
}

struct Timer {
    const char* what;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
};

double gib(std::size_t b) { return static_cast<double>(b) / 1073741824.0; }

std::size_t vram_used(int dev) {
    c10::cuda::CUDAGuard g(dev);
    std::size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    return tot - fr;
}

}  // namespace

int ltx_generate(const LtxGenerateArgs& in) {
    torch::NoGradGuard ng;
    LtxGenerateArgs a = in;

    const torch::Device dev(torch::kCUDA, a.device_index);
    c10::cuda::CUDAGuard guard(a.device_index);
    const auto dt = torch::kBFloat16;
    const std::filesystem::path dir(a.model_dir);

    ltx_snap_geometry(a.width, a.height, a.frames);
    const int64_t T = ltx_latent_frames(a.frames);
    // TWO-STAGE, as the official blueprint does it: sample at HALF resolution,
    // upsample the LATENT x2, then refine. Generating straight at full
    // resolution is a different operation and the distilled model is markedly
    // worse at it — that is where the incoherence came from.
    int bw = a.width / 2, bh = a.height / 2, bf = a.frames;
    ltx_snap_geometry(bw, bh, bf);
    const int64_t blh = bh / LtxVideoVAEImpl::kSpatialScale;
    const int64_t blw = bw / LtxVideoVAEImpl::kSpatialScale;
    const int64_t lh = a.height / LtxVideoVAEImpl::kSpatialScale;
    const int64_t lw = a.width  / LtxVideoVAEImpl::kSpatialScale;
    const int64_t L  = T * blh * blw;
    spdlog::info("[ltx] two-stage: base {}x{} ({}x{} latent) -> refine {}x{} ({}x{})",
                 bw, bh, blw, blh, a.width, a.height, lw, lh);

    // -1 is the ONLY sentinel for "pick one" — every other negative value is a
    // seed a user can legitimately ask for twice.
    int64_t seed = a.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}()) & 0x7fffffff;

    spdlog::info("[ltx] {}x{} {}f ({} latent frames, {}x{} latent, {} tokens) "
                 "steps {} cfg {:.2f} seed {}",
                 a.width, a.height, a.frames, T, lh, lw, L, a.steps, a.cfg, seed);

    // ---- 1. Text conditioning -------------------------------------------
    // Gemma (10.9 GiB) and the DiT (13.5 GiB) cannot both be resident on a
    // 16 GiB card, so the encoder is loaded, used, and destroyed before the
    // DiT is touched. This is the same ordering the staged path gets for free
    // from the eviction ledger.
    torch::Tensor ctx, ctx_neg;
    {
        Timer t{"text"};
        auto gf = SafetensorsFile::open(dir / "gemma_3_12B_it_fp8_scaled.safetensors");
        auto pf = SafetensorsFile::open(dir / "ltx-2.3_text_projection_bf16.safetensors");
        LtxTextEncoder te;
        te->load(*gf, *pf, dev, dt);
        ctx = te->encode(a.prompt, dev, dt);
        if (a.cfg > 1.0) ctx_neg = te->encode(a.negative, dev, dt);
        spdlog::info("[ltx] text encoded -> [{},{},{}] in {:.1f}s",
                     ctx.size(0), ctx.size(1), ctx.size(2), t.ms() / 1000.0);
    }
    c10::cuda::CUDACachingAllocator::emptyCache();

    // The DiT cross-attends to the CONNECTOR's output, not to the raw text
    // projection. It runs once and is then released — keeping its ~1.9 GiB
    // resident alongside the 13.5 GiB DiT does not fit on a 16 GiB card.
    {
        Timer t{"connector"};
        auto df = SafetensorsFile::open(dir / a.checkpoint);
        LtxConnector conn(LtxDiTImpl::config_from(df ? *df : *df));
        conn->load(*df, dev, dt);
        ctx = conn->forward(ctx);
        if (ctx_neg.defined()) ctx_neg = conn->forward(ctx_neg);
        spdlog::info("[ltx] connector -> [{},{},{}] in {:.1f}s",
                     ctx.size(0), ctx.size(1), ctx.size(2), t.ms() / 1000.0);
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    spdlog::info("[ltx] after text encoder + connector release: {:.2f} GiB in use",
                 gib(vram_used(a.device_index)));

    // ---- 1b. I2V conditioning -------------------------------------------
    // Encoded here, before the DiT's 13.9 GiB lands, because the TAE is 0.1 GiB
    // and doing it later would mean holding both.
    torch::Tensor cond, cond_full;
    if (!a.image.empty()) {
        auto tf = SafetensorsFile::open(dir / "LTX23_video_vae_bf16.safetensors");
        LtxVideoVAE tae;
        tae->load(*tf, dev, dt);
        std::ifstream f(a.image, std::ios::binary);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                         std::istreambuf_iterator<char>());
        auto hwc = decode_image_bytes(bytes, /*prefer_rgba=*/false);
        if (hwc.size(2) == 4) hwc = hwc.narrow(2, 0, 3).contiguous();
        if (hwc.size(0) != bh || hwc.size(1) != bw)
            hwc = lanczos_resize_u8(hwc, bh, bw);   // (h, w) — height first
        // encode() takes [0,1] and converts internally.
        auto img = hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f);
        cond = tae->encode(img.unsqueeze(0).unsqueeze(0).to(dev).to(dt))
                   .narrow(1, 0, 1).contiguous();
        // The refinement pass re-applies the guide at FULL resolution
        // (the blueprint's second LTXVImgToVideoInplace, strength 1.0), so
        // encode it here too while the VAE is already resident.
        auto hwc2 = decode_image_bytes(bytes, /*prefer_rgba=*/false);
        if (hwc2.size(2) == 4) hwc2 = hwc2.narrow(2, 0, 3).contiguous();
        if (hwc2.size(0) != a.height || hwc2.size(1) != a.width)
            hwc2 = lanczos_resize_u8(hwc2, a.height, a.width);
        auto img2 = hwc2.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f);
        cond_full = tae->encode(img2.unsqueeze(0).unsqueeze(0).to(dev).to(dt))
                        .narrow(1, 0, 1).contiguous();
        spdlog::info("[ltx] guide encoded: base [{}x{}] refine [{}x{}]",
                     cond.size(4), cond.size(3), cond_full.size(4), cond_full.size(3));
    }
    c10::cuda::CUDACachingAllocator::emptyCache();

    // ---- 2. Denoise ------------------------------------------------------
    torch::Tensor latent;
    {
        auto df = SafetensorsFile::open(dir / a.checkpoint);
        auto cfgd = LtxDiTImpl::config_from(*df);
        LtxDiT dit(cfgd);
        Timer tl{"load"};
        dit->load(*df, dev, dt);
        spdlog::info("[ltx] DiT loaded in {:.1f}s, {:.2f} GiB resident",
                     tl.ms() / 1000.0, gib(vram_used(a.device_index)));

        if (!a.lora.empty()) {
            auto lf = SafetensorsFile::open(a.lora);
            const int n = ltx_apply_lora(*dit, *lf, static_cast<float>(a.lora_scale), dev, dt);
            spdlog::info("[ltx] applied LoRA {} ({} modules, scale {:.2f})",
                         a.lora, n, a.lora_scale);
        }

        auto gen = at::cuda::detail::createCUDAGenerator(a.device_index);
        gen.set_current_seed(static_cast<uint64_t>(seed));
        auto x5 = torch::randn({1, T, LtxVideoVAEImpl::kLatentChannels, blh, blw}, gen,
                               torch::TensorOptions().device(dev).dtype(torch::kFloat32));

        auto tok = ltx_patchify(x5.to(dt));
        auto x = tok.tokens.to(torch::kFloat32);   // integrate in fp32
        auto pos = tok.pos;

        const auto sigmas = ltx_sigmas(a.steps, L);
        {
            std::string s;
            for (double v : sigmas) s += fmt::format("{:.3f} ", v);
            spdlog::info("[ltx] sigmas: {}", s);
        }

        // I2V: latent frame 0 is the first lh*lw tokens (token order is
        // t-major). Hold them clean across every step.
        const int64_t n0 = blh * blw;
        torch::Tensor cond_tok;
        if (cond.defined()) {
            cond_tok = cond.to(torch::kFloat32)
                           .permute({0, 1, 3, 4, 2})
                           .reshape({1, n0, LtxTinyAEImpl::kLatentChannels});
            // Blend at the blueprint's base-pass strength rather than pinning.
            const double gm = 1.0 - LtxPipeline::kGuideStrength;
            x.narrow(1, 0, n0).mul_(gm).add_(cond_tok * (1.0 - gm));
        }

        Timer ts{"sample"};
        for (int i = 0; i < a.steps; ++i) {
            Timer tstep{"step"};
            auto v = dit->forward(x.to(dt), ctx, sigmas[static_cast<std::size_t>(i)], pos,
                                      static_cast<double>(a.fps),
                                      cond_tok.defined() ? n0 : 0,
                                      (1.0 - LtxPipeline::kGuideStrength) *
                                          sigmas[static_cast<std::size_t>(i)])
                         .to(torch::kFloat32);
            if (a.cfg > 1.0) {
                auto vu = dit->forward(x.to(dt), ctx_neg, sigmas[static_cast<std::size_t>(i)], pos,
                                           static_cast<double>(a.fps))
                              .to(torch::kFloat32);
                v = vu + (v - vu) * a.cfg;
            }
            // Ancestral Euler (CONST), matching the blueprint's base pass.
            const double s_i = sigmas[static_cast<std::size_t>(i)];
            const double s_n = sigmas[static_cast<std::size_t>(i) + 1];
            auto denoised = x - v * s_i;
            if (s_n <= 0.0) {
                x = denoised;
            } else {
                const auto an = ltx_ancestral_step(s_i, s_n, 1.0);
                auto dd = (x - denoised * an.alpha_s) / s_i;
                x = denoised * an.alpha_t + dd * an.sigma_down;
                if (an.sigma_up > 0.0)
                    x = x + torch::randn_like(x, gen) * (an.alpha_t * an.sigma_up);
            }
            if (cond_tok.defined()) {
                const double gm = 1.0 - LtxPipeline::kGuideStrength;
                x.narrow(1, 0, n0).mul_(gm).add_(cond_tok * (1.0 - gm));
            }
            spdlog::info("[ltx] step {}/{} sigma {:.3f} -> {:.3f} ({:.0f} ms)",
                         i + 1, a.steps, sigmas[static_cast<std::size_t>(i)],
                         sigmas[static_cast<std::size_t>(i) + 1], tstep.ms());
        }
        spdlog::info("[ltx] denoise complete in {:.1f}s ({:.2f} s/step), peak {:.2f} GiB",
                     ts.ms() / 1000.0, ts.ms() / 1000.0 / a.steps,
                     gib(vram_used(a.device_index)));

        latent = ltx_unpatchify(x.to(dt), T, blh, blw);

    }
    // ---- Stage 2: x2 latent upsample, then a 3-step refinement -----------
    // Sequenced in separate scopes because none of these fit together: the DiT
    // is 13.9 GiB, the upsampler 1.0, and the refine activation ~1.2 at 720p.
    // Reloading the DiT costs ~1.7 s and is cheaper than not fitting.
    c10::cuda::CUDACachingAllocator::emptyCache();
    {
        Timer tu{"upsample"};
        auto uf = SafetensorsFile::open(dir / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors");
        LtxLatentUpsampler ups;
        ups->load(*uf, dev, dt);
        latent = ups->forward(latent);
        spdlog::info("[ltx] latent upsampled to [{}x{}] in {:.1f}s",
                     latent.size(4), latent.size(3), tu.ms() / 1000.0);
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    {
        auto df = SafetensorsFile::open(dir / a.checkpoint);
        LtxDiT dit(LtxDiTImpl::config_from(*df));
        dit->load(*df, dev, dt);
        if (!a.lora.empty()) {
            auto lf = SafetensorsFile::open(a.lora);
            ltx_apply_lora(*dit, *lf, static_cast<float>(a.lora_scale), dev, dt);
        }
        auto gen2 = at::cuda::detail::createCUDAGenerator(a.device_index);
        gen2.set_current_seed(static_cast<uint64_t>(seed) ^ 0x9e3779b9ull);

        const auto rs = ltx_refine_sigmas();
        auto rtok = ltx_patchify(latent.to(dt));
        auto rx = rtok.tokens.to(torch::kFloat32);
        // Guide at full resolution, strength 1.0 on this pass.
        const int64_t rn0 = lh * lw;
        torch::Tensor rcond;
        if (cond_full.defined()) {
            rcond = cond_full.to(dev).to(torch::kFloat32)
                        .permute({0, 1, 3, 4, 2})
                        .reshape({1, rn0, LtxVideoVAEImpl::kLatentChannels});
        }
        // Re-noise the upsampled latent to the first refine sigma: this is a
        // refinement of existing content, not a fresh generation.
        const double s0 = rs[0];
        rx = rx * (1.0 - s0) + torch::randn_like(rx, gen2) * s0;
        if (rcond.defined()) rx.narrow(1, 0, rn0).copy_(rcond);

        Timer tr{"refine"};
        for (std::size_t i = 0; i + 1 < rs.size(); ++i) {
            auto v = dit->forward(rx.to(dt), ctx, rs[i], rtok.pos,
                                  static_cast<double>(a.fps),
                                  rcond.defined() ? rn0 : 0, 0.0).to(torch::kFloat32);
            auto den = rx - v * rs[i];
            if (rs[i + 1] <= 0.0) {
                rx = den;                        // euler_cfg_pp is eta = 0
            } else {
                const auto an = ltx_ancestral_step(rs[i], rs[i + 1], 0.0);
                auto dd = (rx - den * an.alpha_s) / rs[i];
                rx = den * an.alpha_t + dd * an.sigma_down;
            }
            if (rcond.defined()) rx.narrow(1, 0, rn0).copy_(rcond);
        }
        spdlog::info("[ltx] refine ({} steps) in {:.1f}s, peak {:.2f} GiB",
                     rs.size() - 1, tr.ms() / 1000.0, gib(vram_used(a.device_index)));
        latent = ltx_unpatchify(rx.to(dt), T, lh, lw);
    }
    ctx = torch::Tensor();
    ctx_neg = torch::Tensor();
    c10::cuda::CUDACachingAllocator::emptyCache();

    // ---- 3. Decode + encode ---------------------------------------------
    std::vector<std::uint8_t> mp4;
    {
        // Full VAE, not the TAE preview decoder.
        auto tf = SafetensorsFile::open(dir / "LTX23_video_vae_bf16.safetensors");
        LtxVideoVAE vae;
        vae->load(*tf, dev, dt);

        VideoEncodeParams vp;
        vp.width   = a.width;
        vp.height  = a.height;
        vp.fps_num = a.fps;
        vp.cq      = a.cq;
        VideoEncoderSession enc(vp, a.device_index);

        Timer td{"decode"};
        auto px = vae->decode(latent);          // [1, 8T-7, 3, H, W] in [0,1]
        latent = torch::Tensor();
        spdlog::info("[ltx] decoded {} frames in {:.1f}s, peak {:.2f} GiB",
                     px.size(1), td.ms() / 1000.0, gib(vram_used(a.device_index)));

        auto chunk = px.squeeze(0).clamp(0.0f, 1.0f).contiguous();   // [t,3,H,W]
        px = torch::Tensor();
        if (!a.dump_frames.empty()) {
            std::filesystem::create_directories(a.dump_frames);
            dump_png_chunk(chunk, a.dump_frames, 0);
        }
        enc.submit(chunk);
        chunk = torch::Tensor();

        Timer te{"encode"};
        mp4 = enc.finish();
        spdlog::info("[ltx] NVENC {} frames -> {:.2f} MiB ({:.0f} ms)",
                     enc.frames_submitted(), mp4.size() / (1024.0 * 1024.0), te.ms());
    }

    std::ofstream f(a.out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(mp4.data()),
            static_cast<std::streamsize>(mp4.size()));
    f.close();
    spdlog::info("[ltx] wrote {} ({:.2f} MiB)", a.out, mp4.size() / (1024.0 * 1024.0));
    return 0;
}

}  // namespace foxburrow
