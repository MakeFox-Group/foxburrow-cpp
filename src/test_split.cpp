// test_split — runs SDXL with CLIP+UNet on cuda:0 and VAE+ESRGAN on cuda:1.
//
// Measures every stage AND every cross-GPU tensor handoff so we can see
// whether splitting the pipeline across cards is viable as a primary/aux
// architecture. Runs:
//   1. Base /generate (denoise on 0, transfer latent to 1, decode on 1)
//   2. Hires-fix /generate (decode + ESRGAN + encode on 1, hires denoise
//      back on 0, final decode on 1)
//
// Usage:
//   ./test_split <ckpt.safetensors> <tokenizer_dir> <upscaler_dir> "prompt"

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/component_manager.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

using foxburrow::CLIPLEncoder;
using foxburrow::CLIPGEncoder;
using foxburrow::ComponentManager;
using foxburrow::SDXLUNet;
using foxburrow::ClipBPE;
using foxburrow::PromptChunk;
using foxburrow::PadTokenPolicy;
using foxburrow::SafetensorsFile;

namespace {

constexpr double kSDXLScalingFactor = 0.13025;

using clk = std::chrono::steady_clock;
double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void sync(torch::Device d) {
    if (d.is_cuda()) {
        c10::cuda::CUDAGuard g(d);
        torch::cuda::synchronize(d.index());
    }
}

torch::Tensor ids_to_tensor(const std::vector<int32_t>& ids, torch::Device device) {
    std::vector<int64_t> v(ids.begin(), ids.end());
    auto t = torch::from_blob(v.data(), {1, static_cast<int64_t>(v.size())},
                              torch::TensorOptions().dtype(torch::kLong)).clone();
    return t.to(device);
}

torch::Tensor encode_clip_l_chunk(CLIPLEncoder& clip, const PromptChunk& chunk,
                                   torch::Device device) {
    return clip->forward(ids_to_tensor(chunk.tokens, device), /*return_layer=*/-2);
}
std::pair<torch::Tensor, torch::Tensor>
encode_clip_g_chunk(CLIPGEncoder& clip, const PromptChunk& chunk,
                    torch::Device device) {
    return clip->forward(ids_to_tensor(chunk.tokens, device), /*return_layer=*/-2);
}

torch::Tensor apply_emphasis(const torch::Tensor& z, const std::vector<float>& weights) {
    auto w = torch::from_blob(const_cast<float*>(weights.data()),
                              {static_cast<int64_t>(weights.size())},
                              torch::TensorOptions().dtype(torch::kFloat32))
                 .clone().to(z.device()).to(z.dtype());
    return z * w.unsqueeze(0).unsqueeze(-1);
}

struct EncodedSide {
    torch::Tensor sequence;   // [1, 77*N, 2048]
    torch::Tensor pooled;     // [1, 1280]
    int num_chunks = 0;
};

EncodedSide encode_prompt(CLIPLEncoder& clip_l, CLIPGEncoder& clip_g,
                          const ClipBPE& bpe, const std::string& prompt,
                          torch::Device device)
{
    auto frags = foxburrow::parse_attention(prompt);
    auto chunks_l = foxburrow::build_chunks(frags, bpe, PadTokenPolicy::EOS);
    auto chunks_g = foxburrow::build_chunks(frags, bpe, PadTokenPolicy::Zero);
    const int N = static_cast<int>(chunks_l.size());
    std::vector<torch::Tensor> ls, gs;
    torch::Tensor pooled;
    for (int i = 0; i < N; ++i) {
        auto z_l = encode_clip_l_chunk(clip_l, chunks_l[i], device);
        auto [z_g, p_g] = encode_clip_g_chunk(clip_g, chunks_g[i], device);
        z_l = apply_emphasis(z_l, chunks_l[i].weights);
        z_g = apply_emphasis(z_g, chunks_g[i].weights);
        ls.push_back(z_l); gs.push_back(z_g);
        if (i == 0) pooled = p_g;
    }
    auto seq_l = torch::cat(ls, 1);
    auto seq_g = torch::cat(gs, 1);
    return {torch::cat({seq_l, seq_g}, -1), pooled, N};
}

void save_png_from_image(const torch::Tensor& img, const std::string& path) {
    // img: [1, 3, H, W] in [-1, 1] (or [0, 1] post-clamp) on any device.
    auto x = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    auto u8 = (x * 255.0f).round().to(torch::kUInt8).cpu()
                  .squeeze(0).permute({1, 2, 0}).contiguous();
    const int H = u8.size(0), W = u8.size(1);
    std::vector<uint8_t> rgb(u8.data_ptr<uint8_t>(),
                             u8.data_ptr<uint8_t>() + W * H * 3);
    auto png = foxburrow::encode_png_rgb(W, H, rgb);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(png.data()), png.size());
    spdlog::info("wrote {} ({} bytes)", path, png.size());
}

// Wall-clock + bytes for a cross-GPU transfer.
struct XferStats {
    double ms;
    std::size_t bytes;
    double mbs() const { return bytes / (1024.0 * 1024.0) / (ms / 1000.0); }
};

XferStats xfer(torch::Tensor& dst_out, const torch::Tensor& src, torch::Device dst) {
    sync(src.device());
    auto t0 = clk::now();
    dst_out = src.to(dst, /*non_blocking=*/true);
    sync(dst);
    auto t1 = clk::now();
    return {ms(t0, t1), static_cast<std::size_t>(src.numel()) * src.element_size()};
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    if (argc < 5) {
        std::fprintf(stderr,
            "usage: test_split <ckpt.safetensors> <tokenizer_dir> "
            "<upscaler_dir> \"prompt\" [neg=\"\"] [seed=42] [W=1024] [H=1024]\n");
        return 2;
    }
    const std::string ckpt          = argv[1];
    const std::string tokenizer_dir = argv[2];
    const std::string upscaler_dir  = argv[3];
    const std::string prompt        = argv[4];
    const std::string negative      = argc > 5 ? argv[5] : "";
    const int64_t seed              = argc > 6 ? std::stoll(argv[6]) : 42;
    const int W                     = argc > 7 ? std::stoi(argv[7]) : 1024;
    const int H                     = argc > 8 ? std::stoi(argv[8]) : 1024;

    if (!torch::cuda::is_available() || torch::cuda::device_count() < 2) {
        std::fprintf(stderr, "need 2 CUDA devices\n");
        return 1;
    }
    const torch::Device d0(torch::kCUDA, 0);   // CLIP + UNet
    const torch::Device d1(torch::kCUDA, 1);   // VAE + ESRGAN

    // --- Load tokenizer + checkpoint ---
    auto bpe = ClipBPE::load(tokenizer_dir + "/vocab.json",
                              tokenizer_dir + "/merges.txt");
    auto sdxl_ckpt = std::make_shared<const foxburrow::SDXLCheckpoint>(
        foxburrow::load_sdxl_checkpoint(ckpt, c10::kHalf,
                                        /*want_embedded_vae=*/true));

    // Standalone test — give each manager its own local VRAMRegistry (not
    // installed globally; aux caches in this test only run on the same
    // process and don't share state).
    auto reg0 = std::make_unique<foxburrow::VRAMRegistry>(d0);
    auto reg1 = std::make_unique<foxburrow::VRAMRegistry>(d1);
    auto mgr0 = std::make_unique<ComponentManager>(d0, c10::kHalf, reg0.get());
    mgr0->set_sdxl_checkpoint(sdxl_ckpt);
    auto mgr1 = std::make_unique<ComponentManager>(d1, c10::kHalf, reg1.get());
    mgr1->set_sdxl_checkpoint(sdxl_ckpt);

    spdlog::info("loading CLIPs + UNet on {}", d0.str());
    auto _h0 = mgr0->ensure_vram_for_stage(0, {foxburrow::ComponentKind::CLIP_L,
                                    foxburrow::ComponentKind::CLIP_G,
                                    foxburrow::ComponentKind::UNet});
    auto& clip_l = mgr0->get_clip_l();
    auto& clip_g = mgr0->get_clip_g();
    auto& unet   = mgr0->get_unet();

    spdlog::info("loading VAE on {}", d1.str());
    auto _h1 = mgr1->ensure_vram_for_stage(0, {foxburrow::ComponentKind::VAE});
    auto vae = mgr1->get_vae();

    foxburrow::global_upscaler_cache().set_dirs({std::filesystem::path(upscaler_dir)});

    torch::NoGradGuard ng;

    // --- Stage 1: text encode on cuda:0 ---
    auto t = clk::now();
    auto pos = encode_prompt(clip_l, clip_g, bpe, prompt,   d0);
    auto neg = encode_prompt(clip_l, clip_g, bpe, negative, d0);
    sync(d0);
    const double t_encode = ms(t, clk::now());

    // --- Stage 2: denoise loop on cuda:0 ---
    foxburrow::DDPMSchedule sched;
    const int steps = 20;
    const double sigma_min = 0.0292, sigma_max = 14.6146;
    auto sigmas = foxburrow::karras_sigmas(steps, sigma_min, sigma_max).to(d0);

    auto x = torch::randn({1, 4, H/8, W/8},
        torch::TensorOptions().dtype(torch::kFloat32).device(d0));
    x = x.to(c10::kHalf) * sigmas[0].item<float>();

    auto added_pos = foxburrow::make_added_cond(pos.pooled, H, W, 0, 0, H, W).to(d0);
    auto added_neg = foxburrow::make_added_cond(neg.pooled, H, W, 0, 0, H, W).to(d0);
    auto context_batch    = torch::cat({neg.sequence, pos.sequence}, 0);
    auto added_cond_batch = torch::cat({added_neg, added_pos}, 0);

    const float cfg_scale = 5.0f;
    auto denoise = [&](const torch::Tensor& x_in, double sigma) {
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_in * c_in;
        auto x_batched = torch::cat({x_scaled, x_scaled}, 0);
        auto sigma_t = torch::tensor({sigma}, torch::kFloat32);
        auto t_val = sched.sigma_to_t(sigma_t).item<float>();
        auto t_batched = torch::full({2}, t_val,
            torch::TensorOptions().dtype(torch::kLong).device(d0));
        auto out = unet->forward(x_batched, t_batched, context_batch, added_cond_batch);
        auto chunks = out.chunk(2, 0);
        auto eps = chunks[0] + cfg_scale * (chunks[1] - chunks[0]);
        return x_in - sigma * eps.to(x_in.dtype());
    };

    t = clk::now();
    auto x_final = foxburrow::sample_euler_ancestral(
        x, sigmas, denoise, /*generator=*/nullptr, /*eta=*/1.0, /*s_noise=*/1.0);
    sync(d0);
    const double t_denoise = ms(t, clk::now());

    // --- Stage 3: latent transfer cuda:0 → cuda:1 ---
    auto z_for_vae_d0 = (x_final.to(torch::kFloat32) / kSDXLScalingFactor);
    torch::Tensor z_for_vae;
    auto xfer_latent = xfer(z_for_vae, z_for_vae_d0, d1);

    // --- Stage 4: VAE decode on cuda:1 ---
    t = clk::now();
    auto img_d1 = vae->decode(z_for_vae);   // [1, 3, H, W] in [-1, 1]
    sync(d1);
    const double t_vae_dec = ms(t, clk::now());

    save_png_from_image(img_d1, "/tmp/split_base.png");

    std::printf("\n=== BASE GENERATE (split: CLIP+UNet@cuda:0, VAE@cuda:1) ===\n");
    std::printf("  text encode   (cuda:0)   : %7.1f ms\n", t_encode);
    std::printf("  denoise loop  (cuda:0)   : %7.1f ms  (%d steps)\n", t_denoise, steps);
    std::printf("  latent xfer   (0→1)      : %7.2f ms  (%.3f MB @ %.0f MB/s)\n",
                xfer_latent.ms, xfer_latent.bytes / 1024.0 / 1024.0, xfer_latent.mbs());
    std::printf("  VAE decode    (cuda:1)   : %7.1f ms\n", t_vae_dec);
    std::printf("  TOTAL (split)            : %7.1f ms\n",
                t_encode + t_denoise + xfer_latent.ms + t_vae_dec);

    // ---- HIRES-FIX PASS ----
    const float hires_upscale  = 2.0f;
    const int hr_W = static_cast<int>(W * hires_upscale);
    const int hr_H = static_cast<int>(H * hires_upscale);
    const float hires_denoise  = 0.4f;
    const int hires_steps      = 15;

    spdlog::info("hires-fix: {}x{} → {}x{} (esrgan x2plus)", W, H, hr_W, hr_H);

    // (A) Convert decoded image [-1,1] → [0,1] for ESRGAN, on cuda:1.
    auto img01_d1 = ((img_d1 + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    img_d1 = torch::Tensor();   // free

    // (B) ESRGAN on cuda:1 (libtorch path).
    auto slot = foxburrow::global_upscaler_cache().get_slot("RealESRGAN_x2plus", d1);
    foxburrow::RrdbnetTiledOptions up_opts;
    up_opts.tile_size     = std::max(H, W);
    up_opts.tile_pad      = 10;
    up_opts.tile_batch    = 1;
    up_opts.channels_last = true;
    t = clk::now();
    auto up_d1 = foxburrow::rrdbnet_tiled_forward(slot.net, img01_d1, up_opts)
                     .clamp(0.0f, 1.0f);
    sync(d1);
    const double t_esrgan = ms(t, clk::now());

    // (C) Resize ESRGAN output to exact hires res (bicubic, on cuda:1).
    if (up_d1.size(2) != hr_H || up_d1.size(3) != hr_W) {
        namespace F = torch::nn::functional;
        up_d1 = F::interpolate(up_d1,
            F::InterpolateFuncOptions()
                .size(std::vector<int64_t>{hr_H, hr_W})
                .mode(torch::kBicubic)
                .align_corners(false)).clamp(0.0f, 1.0f);
    }
    auto img_pm1_d1 = up_d1.mul(2.0f).sub(1.0f);
    up_d1 = torch::Tensor();

    // (D) VAE encode (tiled) on cuda:1.
    t = clk::now();
    const int enc_tile = (hr_W > 1024 || hr_H > 1024) ? 64 : 0;  // latent units (64 == 512 px tile)
    auto z_hr_d1 = foxburrow::tiled_vae_encode_mean(vae, img_pm1_d1,
        enc_tile, /*overlap=*/8, /*tile_batch=*/1);
    sync(d1);
    const double t_vae_enc = ms(t, clk::now());
    auto x_hr_d1 = (z_hr_d1 * kSDXLScalingFactor).to(c10::kHalf);

    // (E) Latent transfer cuda:1 → cuda:0 for hires denoise.
    torch::Tensor x_hr_d0;
    auto xfer_hr_latent = xfer(x_hr_d0, x_hr_d1, d0);

    // (F) Build hires sigma slice and denoise on cuda:0.
    auto sigmas_full = foxburrow::karras_sigmas(hires_steps, sigma_min, sigma_max).to(d0);
    const int start_idx = static_cast<int>(
        std::floor((1.0 - hires_denoise) * (hires_steps - 1)));
    auto sigmas_hr = sigmas_full.slice(0, start_idx, hires_steps);
    const double sigma_start = sigmas_hr[0].item<float>();
    spdlog::info("hires-fix: sigma_start={:.3f} (idx {}/{}), {} sigmas",
                 sigma_start, start_idx, hires_steps, sigmas_hr.size(0));

    // Re-noise (img2img init): add gaussian noise scaled to sigma_start.
    auto noise = torch::randn(x_hr_d0.sizes(),
        torch::TensorOptions().dtype(torch::kFloat32).device(d0)).to(c10::kHalf);
    auto x_hr_in = x_hr_d0 + noise * static_cast<float>(sigma_start);

    // Rebuild added_cond for hires resolution.
    added_pos = foxburrow::make_added_cond(pos.pooled, H, W, 0, 0, hr_H, hr_W).to(d0);
    added_neg = foxburrow::make_added_cond(neg.pooled, H, W, 0, 0, hr_H, hr_W).to(d0);
    added_cond_batch = torch::cat({added_neg, added_pos}, 0);

    t = clk::now();
    auto x_hr_final = foxburrow::sample_euler_ancestral(
        x_hr_in, sigmas_hr, denoise, nullptr, 1.0, 1.0);
    sync(d0);
    const double t_hr_denoise = ms(t, clk::now());

    // (G) Latent transfer cuda:0 → cuda:1 for final VAE decode.
    auto z_final_d0 = (x_hr_final.to(torch::kFloat32) / kSDXLScalingFactor);
    torch::Tensor z_final_d1;
    auto xfer_final_latent = xfer(z_final_d1, z_final_d0, d1);

    // (H) Tiled VAE decode on cuda:1.
    t = clk::now();
    const int dec_tile = 64;   // latent units
    auto hr_img = foxburrow::tiled_vae_decode(vae, z_final_d1, dec_tile, 8, 1);
    sync(d1);
    const double t_vae_dec_hr = ms(t, clk::now());

    save_png_from_image(hr_img, "/tmp/split_hires.png");

    std::printf("\n=== HIRES-FIX (split) ===\n");
    std::printf("  ESRGAN        (cuda:1)   : %7.1f ms\n", t_esrgan);
    std::printf("  VAE encode    (cuda:1)   : %7.1f ms  (tiled %dpx)\n", t_vae_enc, enc_tile);
    std::printf("  latent xfer   (1→0)      : %7.2f ms  (%.3f MB @ %.0f MB/s)\n",
                xfer_hr_latent.ms, xfer_hr_latent.bytes / 1024.0 / 1024.0,
                xfer_hr_latent.mbs());
    std::printf("  hires denoise (cuda:0)   : %7.1f ms  (%d sigmas)\n",
                t_hr_denoise, static_cast<int>(sigmas_hr.size(0)));
    std::printf("  latent xfer   (0→1)      : %7.2f ms  (%.3f MB @ %.0f MB/s)\n",
                xfer_final_latent.ms, xfer_final_latent.bytes / 1024.0 / 1024.0,
                xfer_final_latent.mbs());
    std::printf("  VAE decode    (cuda:1)   : %7.1f ms  (tiled %dpx lat → %dx%d)\n",
                t_vae_dec_hr, dec_tile, hr_W, hr_H);
    const double t_hr_total = t_esrgan + t_vae_enc + xfer_hr_latent.ms
                            + t_hr_denoise + xfer_final_latent.ms + t_vae_dec_hr;
    std::printf("  TOTAL HIRES (split)      : %7.1f ms\n", t_hr_total);
    std::printf("  CROSS-GPU XFER (3 total) : %7.2f ms  (%.1f%% of hires total)\n",
                xfer_latent.ms + xfer_hr_latent.ms + xfer_final_latent.ms,
                100.0 * (xfer_latent.ms + xfer_hr_latent.ms + xfer_final_latent.ms)
                       / (t_encode + t_denoise + t_hr_total + xfer_latent.ms + t_vae_dec));
    std::printf("  END-TO-END (split)       : %7.1f ms  (base %0.1f + hires %0.1f + xfer %.2f)\n",
                t_encode + t_denoise + xfer_latent.ms + t_vae_dec + t_hr_total,
                t_encode + t_denoise + t_vae_dec, t_hr_total,
                xfer_latent.ms + xfer_hr_latent.ms + xfer_final_latent.ms);
    return 0;
}
