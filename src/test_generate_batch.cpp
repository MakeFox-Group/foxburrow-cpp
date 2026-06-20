// Validation harness for the B>1 FUSED forward (§7.10.7 micro-batch). Runs TWO
// same-signature requests through SDXLPipeline::generate_batch in ONE batched
// UNet+VAE pass and writes both images, so the fused output can be VIEWED for
// correctness. Run: ./test_generate_batch <ckpt.safetensors> <out_prefix> [device]
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/vram_registry.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static void write_ppm(const foxburrow::GeneratedImage& img, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << img.width << " " << img.height << "\n255\n";
    f.write(reinterpret_cast<const char*>(img.rgb.data()),
            static_cast<std::streamsize>(img.rgb.size()));
}

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    if (argc < 3) {
        std::cerr << "usage: test_generate_batch <ckpt.safetensors> <out_prefix> [device]\n";
        return 1;
    }
    const std::filesystem::path ckpt = argv[1];
    const std::string out_prefix = argv[2];
    const torch::Device device(argc >= 4 ? argv[3] : "cuda:0");
    const auto dtype = device.is_cuda() ? c10::kHalf : c10::kFloat;

    // Daemon does this at startup (main.cpp); the standalone harness must too.
    if (torch::cuda::is_available())
        c10::cuda::CUDACachingAllocator::init(torch::cuda::device_count());

    auto sdxl_ckpt = std::make_shared<const foxburrow::SDXLCheckpoint>(
        foxburrow::load_sdxl_checkpoint(ckpt, dtype, /*want_embedded_vae=*/true));
    const std::filesystem::path asset_dir = "/home/makefoxbot/dev/foxburrow-cpp/assets/tokenizer";
    auto bpe = foxburrow::ClipBPE::load(asset_dir / "vocab.json", asset_dir / "merges.txt");

    auto reg = std::make_unique<foxburrow::VRAMRegistry>(device);
    foxburrow::SDXLPipeline pipe(device, dtype, bpe, reg.get());
    foxburrow::Pipeline::Bundle bundle;
    bundle.sdxl_ckpt = sdxl_ckpt;
    pipe.set_bundle(bundle);

    // Two SAME-SIGNATURE requests (same dims/steps/sampler/cfg) but different
    // prompts + seeds — the fusion case.
    auto base = []() {
        foxburrow::GenerateParams r;
        r.negative_prompt = "low quality, blurry, deformed, watermark";
        r.width = 1024; r.height = 1024; r.steps = 20; r.cfg_scale = 7.0f;
        r.vae_tile_size = 64; r.vae_tile_overlap = 8;
        return r;
    };
    std::vector<foxburrow::GenerateParams> reqs;
    { auto r = base(); r.positive_prompt = "a red fox sitting in a sunny meadow, detailed"; r.seed = 42; reqs.push_back(r); }
    { auto r = base(); r.positive_prompt = "a blue robot standing in a neon city, detailed"; r.seed = 99; reqs.push_back(r); }

    spdlog::info("can_batch(req0,req1) = {}", pipe.can_batch(reqs[0], reqs[1]));
    spdlog::info("FUSED batch generate: N={} in one UNet+VAE pass", reqs.size());
    auto t0 = std::chrono::steady_clock::now();
    auto imgs = pipe.generate_batch(reqs);
    auto secs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count() / 1000.0;
    spdlog::info("fused batch of {} done in {:.2f}s ({:.2f}s/img)", imgs.size(), secs, secs / imgs.size());

    if (imgs.size() != reqs.size()) {
        spdlog::error("FAIL: expected {} images, got {}", reqs.size(), imgs.size());
        return 2;
    }
    for (std::size_t i = 0; i < imgs.size(); ++i) {
        const std::string p = out_prefix + std::to_string(i) + ".ppm";
        write_ppm(imgs[i], p);
        spdlog::info("wrote {} ({}x{})", p, imgs[i].width, imgs[i].height);
    }
    spdlog::info("RESULT: fused forward produced {} images", imgs.size());
    return 0;
}
