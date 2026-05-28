// End-to-end test: load Xavier, run a generate, save a PPM.
// Run: ./test_generate <checkpoint.safetensors> <out.ppm> [prompt] [device]

#include "foxburrow/component_manager.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/tokenization.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");

    if (argc < 3) {
        std::cerr <<
            "usage: test_generate <ckpt.safetensors> <out.ppm> [prompt] [device]\n";
        return EXIT_FAILURE;
    }
    const std::filesystem::path ckpt   = argv[1];
    const std::filesystem::path outpath = argv[2];
    const std::string prompt    = argc >= 4 ? argv[3] : "a photo of a cat sitting on a chair";
    const std::string device_s  = argc >= 5 ? argv[4] : "cuda:0";

    const torch::Device device(device_s);
    const auto dtype = device.is_cuda() ? c10::kHalf : c10::kFloat;

    spdlog::info("device: {}, dtype: {}", device.str(), c10::toString(dtype));
    spdlog::info("opening checkpoint: {}", ckpt.string());
    auto sdxl_ckpt = std::make_shared<const foxburrow::SDXLCheckpoint>(
        foxburrow::load_sdxl_checkpoint(ckpt, dtype, /*want_embedded_vae=*/true));

    const std::filesystem::path asset_dir = "/home/makefoxbot/foxburrow-cpp/assets/tokenizer";
    auto bpe = foxburrow::ClipBPE::load(asset_dir / "vocab.json", asset_dir / "merges.txt");

    auto reg = std::make_unique<foxburrow::VRAMRegistry>(device);
    foxburrow::ComponentManager mgr(device, dtype, reg.get());
    mgr.set_sdxl_checkpoint(sdxl_ckpt);

    foxburrow::GenerateParams req;
    req.positive_prompt = prompt;
    req.negative_prompt = "low quality, blurry, deformed, watermark";
    req.width  = 1024;
    req.height = 1024;
    req.steps  = 20;
    req.cfg_scale = 7.0f;
    req.seed = 42;
    req.vae_tile_size = 64;
    req.vae_tile_overlap = 8;

    spdlog::info("generating: '{}'", req.positive_prompt);
    auto t0 = std::chrono::steady_clock::now();
    auto img = foxburrow::generate(mgr, bpe, req);
    auto t1 = std::chrono::steady_clock::now();
    auto secs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count() / 1000.0;
    spdlog::info("generate done in {:.2f}s", secs);

    // Write PPM (P6 raw).
    {
        std::ofstream f(outpath, std::ios::binary);
        if (!f) { spdlog::error("cannot write {}", outpath.string()); return EXIT_FAILURE; }
        f << "P6\n" << img.width << " " << img.height << "\n255\n";
        f.write(reinterpret_cast<const char*>(img.rgb.data()),
                static_cast<std::streamsize>(img.rgb.size()));
    }
    spdlog::info("wrote {} ({} x {}, {} bytes)", outpath.string(),
                 img.width, img.height, img.rgb.size());
    return EXIT_SUCCESS;
}
