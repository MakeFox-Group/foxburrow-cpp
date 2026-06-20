// Fusion benchmark: run SDXLPipeline::generate_batch at B = 1,2,4,8 and report
// wall time, per-image time, and images/sec. Same params per row (distinct seeds),
// one warmup pass first so timings measure COMPUTE not model load.
// Run: ./test_fusion_bench <ckpt.safetensors> [device]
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
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    spdlog::set_level(spdlog::level::warn);   // quiet per-step logs; keep the table clean
    if (argc < 2) { std::cerr << "usage: test_fusion_bench <ckpt> [device]\n"; return 1; }
    const std::filesystem::path ckpt = argv[1];
    const torch::Device device(argc >= 3 ? argv[2] : "cuda:0");
    const auto dtype = device.is_cuda() ? c10::kHalf : c10::kFloat;
    if (torch::cuda::is_available())
        c10::cuda::CUDACachingAllocator::init(torch::cuda::device_count());

    auto sdxl_ckpt = std::make_shared<const foxburrow::SDXLCheckpoint>(
        foxburrow::load_sdxl_checkpoint(ckpt, dtype, /*want_embedded_vae=*/true));
    const std::filesystem::path asset_dir = "/home/makefoxbot/dev/foxburrow-cpp/assets/tokenizer";
    auto bpe = foxburrow::ClipBPE::load(asset_dir / "vocab.json", asset_dir / "merges.txt");
    auto reg = std::make_unique<foxburrow::VRAMRegistry>(device);
    foxburrow::SDXLPipeline pipe(device, dtype, bpe, reg.get());
    foxburrow::Pipeline::Bundle bundle; bundle.sdxl_ckpt = sdxl_ckpt;
    pipe.set_bundle(bundle);

    auto make_reqs = [&](int B) {
        std::vector<foxburrow::GenerateParams> reqs;
        for (int i = 0; i < B; ++i) {
            foxburrow::GenerateParams r;
            r.positive_prompt = "a detailed portrait of a fox knight in armor, intricate";
            r.negative_prompt = "low quality, blurry";
            r.width = 640; r.height = 768; r.steps = 20; r.cfg_scale = 3.5f;
            r.seed = 1000 + i;
            r.hires_upscale = 1.0f;   // pure BASE generate — no hires path
            r.vae_tile_size = 64; r.vae_tile_overlap = 8;
            reqs.push_back(r);
        }
        return reqs;
    };

    auto run_ms = [&](int B) -> double {
        auto reqs = make_reqs(B);
        try {
            auto t0 = std::chrono::steady_clock::now();
            auto imgs = pipe.generate_batch(reqs);
            if (device.is_cuda()) torch::cuda::synchronize(device.index());
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (static_cast<int>(imgs.size()) != B) return -1.0;
            return ms;
        } catch (const c10::OutOfMemoryError&) {
            if (device.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
            return -2.0;   // OOM sentinel
        } catch (const std::exception& e) {
            spdlog::error("B={} threw: {}", B, e.what());
            return -1.0;
        }
    };

    spdlog::warn("warmup (B=1) ...");
    run_ms(1);   // warm model + caches; discard

    printf("\n=== FUSION BENCHMARK  xavier_v10  640x768  steps=20  cfg=3.5  %s ===\n", device.str().c_str());
    printf("%-6s %12s %14s %14s\n", "batch", "total(s)", "per-image(s)", "img/s");
    for (int B : {1, 2, 4, 8}) {
        if (device.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();  // each B starts clean
        double best = 1e18; bool oom = false;
        for (int rep = 0; rep < 2; ++rep) {   // best of 2 to drop noise
            double ms = run_ms(B);
            if (ms == -2.0) { oom = true; break; }
            if (ms < 0)     { best = -1;  break; }
            if (ms < best) best = ms;
        }
        if (oom)        { printf("%-6d %12s  (exceeds 4070S VRAM at this res)\n", B, "OOM"); continue; }
        if (best < 0)   { printf("%-6d  FAILED\n", B); continue; }
        double s = best / 1000.0;
        printf("%-6d %12.2f %14.3f %14.2f\n", B, s, s / B, B / s);
    }
    printf("\n");
    return 0;
}
