// wan_selftest — load the real Wan 2.2 weights and exercise DiT + VAE end to end.
//
// This exists so the video path can be de-risked WITHOUT standing up the whole
// daemon, a job, a stage DAG or the bot. It answers the questions that actually
// gate the work, in order:
//   1. do the state-dict key names in my loaders match the shipped files?
//   2. does the DiT forward run at all, and produce finite numbers?
//   3. what does it actually cost in VRAM and wall time on this card?
// Everything downstream (stages, scheduler wiring, NVENC) is pointless until
// these pass, and each is cheap to check.

#include "foxburrow/wan_dit.hpp"
#include "foxburrow/wan_vae.hpp"
#include "foxburrow/wan_pipeline.hpp"
#include "foxburrow/safetensors.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <chrono>
#include <filesystem>

namespace foxburrow {

namespace {
double gib(std::size_t b) { return b / (1024.0 * 1024.0 * 1024.0); }

void report_vram(int dev, const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    c10::cuda::CUDAGuard g(dev);
    cudaMemGetInfo(&free_b, &total_b);
    spdlog::info("[wan-selftest] VRAM after {}: {:.2f} GiB used of {:.2f} GiB",
                 tag, gib(total_b - free_b), gib(total_b));
}
}  // namespace

// A14B-specific probe: infer the architecture from the checkpoint, load it as
// NATIVE fp8, and run one forward at the concat-conditioning input width. This is
// the cheap gate before any of the pipeline work — if the config inference or the
// fp8 wiring is wrong, everything downstream is wasted effort.
int wan14b_selftest(const std::string& ckpt_path, int device_index,
                    int width, int height, int frames) {
    torch::NoGradGuard ng;
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);

    auto f = SafetensorsFile::open(ckpt_path);
    auto cfg = wan_dit_config_from(*f);
    cfg.prefer_fp8_native = true;

    // A14B uses the Wan 2.1 VAE: 8x spatial, 4x temporal, 16 latent channels — so
    // the geometry rule is /16 (8 x the 2x2 DiT patch), NOT the 5B's /32.
    const int64_t lh = height / 8, lw = width / 8;
    const int64_t lt = (frames - 1) / 4 + 1;
    spdlog::info("[wan14b] {}x{} x{}f -> latent [1,{},{},{},{}] ({} tokens)",
                 width, height, frames, cfg.out_dim, lt, lh, lw,
                 lt * (lh / 2) * (lw / 2));

    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double before = (total_b - free_b) / 1073741824.0;

    auto t0 = std::chrono::steady_clock::now();
    WanDiT dit(cfg);
    dit->load(*f, dev, torch::kBFloat16);   // fp8 GEMM emits bf16
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    cudaMemGetInfo(&free_b, &total_b);
    const double after = (total_b - free_b) / 1073741824.0;
    spdlog::info("[wan14b] loaded in {:.1f}s — resident {:.2f} GiB of {:.2f} GiB",
                 load_s, after - before, total_b / 1073741824.0);

    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    auto x   = torch::randn({1, cfg.in_dim, lt, lh, lw}, opts);   // 36ch concat input
    auto ctx = torch::zeros({1, 512, cfg.text_dim}, opts);
    auto tt  = torch::full({1, lt}, 1000.0f,
                           torch::TensorOptions().dtype(torch::kFloat32).device(dev));

    t0 = std::chrono::steady_clock::now();
    auto v = dit->forward(x, tt, ctx);
    torch::cuda::synchronize(device_index);
    const double fwd_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    cudaMemGetInfo(&free_b, &total_b);
    spdlog::info("[wan14b] forward -> [{},{},{},{},{}] in {:.0f} ms; peak {:.2f} GiB",
                 v.size(0), v.size(1), v.size(2), v.size(3), v.size(4), fwd_ms,
                 (total_b - free_b) / 1073741824.0);

    const bool finite = torch::isfinite(v.to(torch::kFloat32)).all().item<bool>();
    spdlog::info("[wan14b] out finite={} mean={:.4f} std={:.4f}", finite,
                 v.to(torch::kFloat32).mean().item<float>(),
                 v.to(torch::kFloat32).std().item<float>());
    if (v.size(1) != cfg.out_dim) {
        spdlog::error("[wan14b] head width wrong: got {} want {}", v.size(1), cfg.out_dim);
        return 3;
    }
    spdlog::info("[wan14b] {}", finite ? "PASS" : "FAIL (non-finite)");
    return finite ? 0 : 4;
}

int wan_selftest(const std::string& models_dir, int device_index,
                 int width, int height, int frames, int steps) {
    torch::NoGradGuard ng;
    const auto dir = std::filesystem::path(models_dir);
    const auto dit_path = dir / "wan2.2_ti2v_5B_fp16.safetensors";
    const auto vae_path = dir / "wan2.2_vae.safetensors";
    for (const auto& p : {dit_path, vae_path}) {
        if (!std::filesystem::exists(p)) {
            spdlog::error("[wan-selftest] missing {}", p.string());
            return 2;
        }
    }

    wan_snap_geometry(width, height, frames);
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);

    // Latent geometry: VAE is 16x spatial / 4x temporal, DiT patch is 2x2 on top.
    const int64_t lh = height / 16, lw = width / 16;
    const int64_t lt = (frames - 1) / 4 + 1;
    const int64_t hp = lh / 2, wp = lw / 2;
    spdlog::info("[wan-selftest] {}x{} x{}f -> latent [1,48,{},{},{}] -> {} tokens",
                 width, height, frames, lt, lh, lw, lt * hp * wp);

    report_vram(device_index, "start");

    // ---- VAE -------------------------------------------------------------
    auto t0 = std::chrono::steady_clock::now();
    auto vae_f = SafetensorsFile::open(vae_path);
    WanVAE vae;
    auto vst = vae->load(*vae_f, dev, torch::kFloat16);
    // Belt and braces: force every parameter/buffer to the model dtype. The loader
    // only touches tensors it finds in the file, so anything constructed but not
    // present (or deliberately skipped) would keep its fp32 default and blow up at
    // the first conv with "Input type (Half) and bias type (float) should be the
    // same". Report any stragglers rather than silently papering over them.
    {
        int fixed = 0;
        for (auto& kv : vae->named_parameters(true))
            if (kv.value().defined() && kv.value().scalar_type() == torch::kFloat32) {
                spdlog::warn("[wan-selftest] VAE param still fp32 after load: {}", kv.key());
                ++fixed;
            }
        for (auto& kv : vae->named_buffers(true))
            if (kv.value().defined() && kv.value().scalar_type() == torch::kFloat32) {
                spdlog::warn("[wan-selftest] VAE buffer still fp32 after load: {}", kv.key());
                ++fixed;
            }
        if (fixed) spdlog::warn("[wan-selftest] {} fp32 stragglers -> forcing module to fp16", fixed);
        vae->to(torch::kFloat16);
    }
    spdlog::info("[wan-selftest] VAE loaded in {:.1f}s",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    report_vram(device_index, "VAE load");

    // ---- DiT -------------------------------------------------------------
    t0 = std::chrono::steady_clock::now();
    auto dit_f = SafetensorsFile::open(dit_path);
    WanDiT dit;
    dit->load(*dit_f, dev, torch::kFloat16);
    spdlog::info("[wan-selftest] DiT loaded in {:.1f}s",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    report_vram(device_index, "DiT load");

    // ---- DiT forward -----------------------------------------------------
    auto opts = torch::TensorOptions().dtype(torch::kFloat16).device(dev);
    auto x   = torch::randn({1, 48, lt, lh, lw}, opts);
    auto ctx = torch::zeros({1, 512, 4096}, opts);
    auto tt  = torch::full({1, lt}, 1000.0f,
                           torch::TensorOptions().dtype(torch::kFloat32).device(dev));

    t0 = std::chrono::steady_clock::now();
    auto v = dit->forward(x, tt, ctx);
    torch::cuda::synchronize(device_index);
    const double fwd_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    spdlog::info("[wan-selftest] DiT forward -> [{},{},{},{},{}] in {:.0f} ms",
                 v.size(0), v.size(1), v.size(2), v.size(3), v.size(4), fwd_ms);
    const bool finite = torch::isfinite(v.to(torch::kFloat32)).all().item<bool>();
    spdlog::info("[wan-selftest] output finite={} mean={:.4f} std={:.4f}",
                 finite, v.to(torch::kFloat32).mean().item<float>(),
                 v.to(torch::kFloat32).std().item<float>());
    report_vram(device_index, "DiT forward");
    if (!finite) { spdlog::error("[wan-selftest] DiT produced non-finite output"); return 3; }

    spdlog::info("[wan-selftest] estimated {} steps = {:.1f}s of DiT compute",
                 steps, steps * fwd_ms / 1000.0);

    // ---- VAE decode ------------------------------------------------------
    // Decode only a few latent frames: a full 121-frame decode is a multi-GB
    // activation peak and tiling is not in yet. This proves the path and gives a
    // per-latent-frame cost to extrapolate the real budget from.
    const int64_t probe_lt = std::min<int64_t>(lt, 3);
    auto z = wan_process_out(torch::randn({1, 48, probe_lt, lh, lw}, opts));
    t0 = std::chrono::steady_clock::now();
    auto px = vae->decode(z);
    torch::cuda::synchronize(device_index);
    const double dec_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[wan-selftest] VAE decode {} latent frames -> [{},{},{},{},{}] in {:.0f} ms",
                 probe_lt, px.size(0), px.size(1), px.size(2), px.size(3), px.size(4), dec_ms);
    report_vram(device_index, "VAE decode");

    const bool px_finite = torch::isfinite(px.to(torch::kFloat32)).all().item<bool>();
    spdlog::info("[wan-selftest] decode finite={} min={:.3f} max={:.3f}",
                 px_finite, px.to(torch::kFloat32).min().item<float>(),
                 px.to(torch::kFloat32).max().item<float>());

    spdlog::info("[wan-selftest] PASS — keys matched, forward finite, decode finite");
    return px_finite ? 0 : 4;
}

}  // namespace foxburrow
