#include "foxburrow/wan14b.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/qwenimage_vae.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/t5_tokenizer.hpp"
#include "foxburrow/umt5.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/wan_pipeline.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <fstream>

#include <spdlog/spdlog.h>

#include <algorithm>

namespace foxburrow {

WanExpertPolicy wan_expert_policy_from(const std::string& s) {
    if (s == "both" || s == "resident") return WanExpertPolicy::Both;
    if (s == "swap" || s == "one")      return WanExpertPolicy::Swap;
    return WanExpertPolicy::Auto;
}

// ---------------------------------------------------------------------------
// Wan 2.1 latent statistics (comfy/latent_formats.py, class Wan21). SIXTEEN
// channels — a different set from the 5B's 48, and using the wrong one silently
// shifts every colour and contrast in the output rather than failing.
// ---------------------------------------------------------------------------
const std::vector<float>& wan21_latents_mean() {
    static const std::vector<float> m = {
        -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f, 1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f};
    return m;
}

const std::vector<float>& wan21_latents_std() {
    static const std::vector<float> s = {
        2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};
    return s;
}

namespace {
torch::Tensor stat_view16(const std::vector<float>& v, const torch::Tensor& like) {
    auto t = torch::from_blob(const_cast<float*>(v.data()),
                              {1, static_cast<int64_t>(v.size()), 1, 1, 1},
                              torch::TensorOptions().dtype(torch::kFloat32)).clone();
    return t.to(like.device()).to(like.scalar_type());
}
}  // namespace

torch::Tensor wan21_process_in(const torch::Tensor& raw) {
    return (raw - stat_view16(wan21_latents_mean(), raw)) / stat_view16(wan21_latents_std(), raw);
}

torch::Tensor wan21_process_out(const torch::Tensor& norm) {
    return norm * stat_view16(wan21_latents_std(), norm) + stat_view16(wan21_latents_mean(), norm);
}

// ---------------------------------------------------------------------------

torch::Tensor wan14b_concat_cond(const torch::Tensor& noisy,
                                 const torch::Tensor& cond_latent,
                                 const torch::Tensor& mask) {
    TORCH_CHECK(noisy.dim() == 5, "wan14b: noisy must be [B,16,T,h,w]");
    TORCH_CHECK(cond_latent.sizes() == noisy.sizes(),
                "wan14b: cond_latent must match the noisy latent shape");

    // The mask is ONE channel conceptually (given vs generate) but the model takes
    // four, because the VAE compresses time 4x and each latent frame stands for
    // four pixel frames. ComfyUI repeats rather than encoding anything per-frame.
    auto m = mask.to(noisy.device()).to(noisy.scalar_type());
    if (m.size(1) == 1) m = m.repeat({1, 4, 1, 1, 1});
    TORCH_CHECK(m.size(1) == 4, "wan14b: mask must broadcast to 4 channels");

    // Order is MASK FIRST, then the conditioning latent, then the noisy latent —
    // comfy/model_base.py WAN21::concat_cond returns cat((mask, image), dim=1)
    // and the sampler passes the noisy latent as the base. Getting this order
    // wrong does not crash: the model reads garbage in each slot and produces
    // plausible-looking rubbish, which is the worst failure mode available.
    return torch::cat({m, cond_latent.to(noisy.dtype()), noisy}, /*dim=*/1);
}

void wan14b_snap_geometry(int& width, int& height, int& frames) {
    const int w0 = width, h0 = height, f0 = frames;

    // /16, not the 5B's /32: the Wan 2.1 VAE is 8x spatial and the DiT patch is
    // 2x2 on top. Carrying the 5B's rule here would silently halve the usable
    // resolution granularity.
    auto snap16 = [](int v) { return std::max(16, (v / 16) * 16); };
    width  = snap16(width);
    height = snap16(height);

    if (frames < 1) frames = 1;
    frames = ((frames - 1) / 4) * 4 + 1;      // 4x temporal, causal first frame

    if (w0 != width || h0 != height || f0 != frames) {
        spdlog::info("[wan14b] geometry snapped {}x{}x{}f -> {}x{}x{}f "
                     "(dims /16, frames 4n+1)", w0, h0, f0, width, height, frames);
    }
}

// ---------------------------------------------------------------------------
// End-to-end A14B I2V
// ---------------------------------------------------------------------------
namespace {

double gib_(std::size_t b) { return b / (1024.0 * 1024.0 * 1024.0); }

void report_(int dev, const char* tag) {
    std::size_t f = 0, t = 0;
    c10::cuda::CUDAGuard g(dev);
    cudaMemGetInfo(&f, &t);
    spdlog::info("[wan14b] VRAM {:<24} {:.2f} / {:.2f} GiB", tag, gib_(t - f), gib_(t));
}

void drop_(int dev) {
    c10::cuda::CUDAGuard g(dev);
    c10::cuda::CUDACachingAllocator::emptyCache();
}

struct Clock {
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    double s() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

}  // namespace

int wan14b_generate(const Wan14BGenerateArgs& a) {
    torch::NoGradGuard ng;
    const std::filesystem::path dir(a.models_dir);
    const torch::Device dev(torch::kCUDA, a.device_index);
    c10::cuda::CUDAGuard guard(a.device_index);

    int W = a.width, H = a.height, F = a.frames;
    wan14b_snap_geometry(W, H, F);

    // Wan 2.1 VAE: 8x spatial, 4x temporal, 16 channels.
    const int64_t lh = H / 8, lw = W / 8, lt = (F - 1) / 4 + 1;
    spdlog::info("[wan14b] {}x{} x{}f @ {} steps, shift {:.1f}, cfg {:.1f} -> latent [1,16,{},{},{}]",
                 W, H, F, a.steps, a.shift, a.cfg, lt, lh, lw);

    const auto vdt = torch::kFloat32;    // the 2.1 VAE port runs fp32
    const auto ddt = torch::kBFloat16;   // fp8 GEMM emits bf16

    // ---- text ------------------------------------------------------------
    torch::Tensor ctx_pos, ctx_neg;
    {
        Clock c;
        auto tok = T5Tokenizer::load(std::filesystem::path("assets/umt5_tokenizer/tokenizer.json"));
        UmT5Config ucfg;
        UmT5Encoder enc(ucfg);
        auto uf = SafetensorsFile::open(std::filesystem::path(a.umt5_dir) /
                                        "umt5_xxl_fp8_e4m3fn_scaled.safetensors");
        enc->load(*uf, dev, torch::kBFloat16);
        auto run = [&](const std::string& text) {
            auto ids = tok.encode(text);
            if (static_cast<int>(ids.size()) > 512) ids.resize(512);
            const int64_t n = static_cast<int64_t>(ids.size());
            auto id_t = torch::zeros({1, 512}, torch::kInt64);
            auto mk_t = torch::zeros({1, 512}, torch::kInt64);
            for (int64_t i = 0; i < n; ++i) { id_t[0][i] = ids[(size_t)i]; mk_t[0][i] = 1; }
            auto out = enc->forward(id_t.to(dev), mk_t.to(dev));
            out.slice(1, n, 512).zero_();
            return out.contiguous();
        };
        ctx_pos = run(a.prompt);
        ctx_neg = run(a.negative);
        spdlog::info("[wan14b] prompts encoded in {:.1f}s", c.s());
    }
    drop_(a.device_index);
    report_(a.device_index, "after umT5 freed");

    // ---- conditioning latent + mask --------------------------------------
    //
    // ComfyUI builds a clip whose leading frames are the input image and whose
    // remainder is mid-grey (0.5), VAE-encodes the WHOLE clip, and marks the
    // given frames in the mask. The grey tail matters: the model is conditioned
    // on "nothing known here", not on a repeat of frame 0.
    torch::Tensor cond_latent, mask;
    {
        auto vf = SafetensorsFile::open(dir / a.vae);
        QwenImageVAE vae;
        vae->load(*vf, dev, vdt);
        report_(a.device_index, "VAE loaded (encode)");

        torch::Tensor clip = torch::full({1, 3, F, H, W}, 0.5f,
                                torch::TensorOptions().dtype(vdt).device(dev));
        int given_px = 0;
        if (!a.init_image.empty()) {
            std::ifstream in(a.init_image, std::ios::binary);
            if (!in) throw std::runtime_error("wan14b: cannot open " + a.init_image);
            std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                             std::istreambuf_iterator<char>());
            auto hwc = decode_image_bytes(bytes, false);
            if (hwc.size(2) == 4) hwc = hwc.narrow(2, 0, 3).contiguous();
            if (hwc.size(0) != H || hwc.size(1) != W)
                hwc = lanczos_resize_u8(hwc, H, W);     // (new_h, new_w)
            auto img = hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(127.5f).sub_(1.0f);
            // The VAE takes [-1,1]; the grey fill above is 0.5 in [0,1] terms, so
            // convert it to the same space rather than mixing conventions.
            clip.fill_(0.0f);
            clip.select(2, 0).copy_(img.unsqueeze(0).to(dev).to(vdt));
            given_px = 1;
        }
        Clock c;
        cond_latent = wan21_process_in(vae->encode(clip));      // [1,16,lt,lh,lw]
        spdlog::info("[wan14b] conditioning encoded in {:.1f}s -> [{},{},{},{},{}]",
                     c.s(), cond_latent.size(0), cond_latent.size(1),
                     cond_latent.size(2), cond_latent.size(3), cond_latent.size(4));

        // 1 = generate, 0 = given. The first ((given-1)/4)+1 latent frames cover
        // the supplied pixel frames.
        mask = torch::ones({1, 1, lt, lh, lw}, torch::TensorOptions().dtype(ddt).device(dev));
        if (given_px > 0) mask.narrow(2, 0, (given_px - 1) / 4 + 1).zero_();
    }
    drop_(a.device_index);
    report_(a.device_index, "after VAE freed");

    // ---- sample with the two experts -------------------------------------
    torch::Tensor latent;
    {
        auto opts = torch::TensorOptions().dtype(ddt).device(dev);
        auto gen = at::cuda::detail::createCUDAGenerator(a.device_index);
        gen.set_current_seed(static_cast<uint64_t>(a.seed));
        latent = torch::randn({1, 16, lt, lh, lw}, gen, opts);

        const auto sigmas = wan_sigmas(a.steps, a.shift);
        const bool do_cfg = a.cfg > 1.0 + 1e-3;

        // Which expert covers which steps. The pair is 28.6 GiB at fp8, so unless
        // the card can hold both we load one, run its whole span, then swap once —
        // one transfer per job rather than per step.
        auto expert_for = [&](double sigma) { return sigma > a.moe.boundary_sigma ? 0 : 1; };
        int loaded_expert = -1;
        WanDiT dit{nullptr};

        auto ensure_expert = [&](int which) {
            if (loaded_expert == which) return;
            if (dit) { dit = WanDiT{nullptr}; drop_(a.device_index); }
            const auto path = dir / (which == 0 ? a.high_noise : a.low_noise);
            Clock c;
            auto f = SafetensorsFile::open(path);
            auto cfg = wan_dit_config_from(*f);
            cfg.ffn_chunk_tokens = 0;
            dit = WanDiT(cfg);
            dit->load(*f, dev, ddt);
            loaded_expert = which;
            spdlog::info("[wan14b] {} expert resident in {:.1f}s",
                         which == 0 ? "HIGH-noise" : "LOW-noise", c.s());
            report_(a.device_index, which == 0 ? "high expert" : "low expert");
        };

        WanStepper stepper(WanSampler::Euler);
        for (int i = 0; i < a.steps; ++i) {
            const double s_cur = sigmas[(size_t)i], s_nxt = sigmas[(size_t)i + 1];
            ensure_expert(expert_for(s_cur));

            auto x36 = wan14b_concat_cond(latent, cond_latent, mask);
            auto tt  = torch::full({1, lt}, (float)(s_cur * 1000.0),
                                   torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            Clock c;
            torch::Tensor v;
            if (do_cfg) {
                auto v2 = dit->forward(torch::cat({x36, x36}, 0),
                                       torch::cat({tt, tt}, 0),
                                       torch::cat({ctx_pos, ctx_neg}, 0));
                auto vp = v2.narrow(0, 0, 1), vn = v2.narrow(0, 1, 1);
                v = vn + (vp - vn) * static_cast<float>(a.cfg);
            } else {
                v = dit->forward(x36, tt, ctx_pos);
            }
            latent = stepper.step(latent, v.to(latent.scalar_type()), s_cur, s_nxt, i);
            spdlog::info("[wan14b] step {}/{} sigma {:.4f}->{:.4f} [{}] {:.0f} ms",
                         i + 1, a.steps, s_cur, s_nxt,
                         loaded_expert == 0 ? "high" : "low", c.s() * 1000.0);
        }
        report_(a.device_index, "after sampling");
        latent = wan21_process_out(latent.to(vdt));
    }
    drop_(a.device_index);
    report_(a.device_index, "after DiT freed");

    // ---- decode + encode -------------------------------------------------
    std::vector<std::uint8_t> mp4;
    {
        auto vf = SafetensorsFile::open(dir / a.vae);
        QwenImageVAE vae;
        vae->load(*vf, dev, vdt);
        report_(a.device_index, "VAE loaded (decode)");

        Clock c;
        auto px = vae->decode(latent);                       // [1,3,F,H,W]
        latent = torch::Tensor();
        px = px.add(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
        auto clip = px.squeeze(0).permute({1, 0, 2, 3}).contiguous();   // [F,3,H,W]
        spdlog::info("[wan14b] decoded {} frames in {:.1f}s", clip.size(0), c.s());
        report_(a.device_index, "after decode");

        if (!a.dump_frames.empty()) {
            std::filesystem::create_directories(a.dump_frames);
            auto u8 = clip.mul(255.0f).clamp(0, 255).to(torch::kUInt8)
                          .permute({0, 2, 3, 1}).contiguous().cpu();
            for (int64_t i = 0; i < u8.size(0); ++i) {
                auto fr = u8[i].contiguous();
                auto png = encode_png_rgb((int)u8.size(2), (int)u8.size(1),
                    std::span<const uint8_t>(fr.data_ptr<uint8_t>(), (size_t)fr.numel()));
                char nm[64];
                std::snprintf(nm, sizeof nm, "frame_%04ld.png", (long)i);
                std::ofstream fo(std::filesystem::path(a.dump_frames) / nm, std::ios::binary);
                fo.write(reinterpret_cast<const char*>(png.data()), (std::streamsize)png.size());
            }
            spdlog::info("[wan14b] dumped {} PNGs", u8.size(0));
        }

        VideoEncodeParams vp;
        vp.width = W; vp.height = H; vp.fps_num = a.fps; vp.cq = a.cq;
        mp4 = encode_video_h264(clip, vp);
        spdlog::info("[wan14b] NVENC {} frames -> {:.2f} MiB",
                     clip.size(0), mp4.size() / (1024.0 * 1024.0));
    }
    drop_(a.device_index);

    std::ofstream out(a.output, std::ios::binary);
    out.write(reinterpret_cast<const char*>(mp4.data()), (std::streamsize)mp4.size());
    spdlog::info("[wan14b] wrote {} ({:.2f} MiB)", a.output, mp4.size() / (1024.0 * 1024.0));
    report_(a.device_index, "final");
    return 0;
}

}  // namespace foxburrow
