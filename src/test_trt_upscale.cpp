// First-cut TRT upscaler test:
//   ./test_trt_upscale <model.pth> <input.png>
// Builds the engine (or loads cached plan), runs forward on `input.png`,
// writes /tmp/trt_up.png and /tmp/libtorch_up.png from both backends, and
// prints per-tile timings + a numerical-diff stat between them.

#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/trt_rrdbnet.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <vector>

namespace {
std::vector<std::uint8_t> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
void write_file(const std::filesystem::path& p, const std::vector<std::uint8_t>& d) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(d.data()),
            static_cast<std::streamsize>(d.size()));
}
}  // namespace

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    spdlog::set_level(spdlog::level::info);
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_trt_upscale <model.pth> <input.png>\n");
        return 2;
    }
    std::filesystem::path model_path = argv[1];
    std::filesystem::path img_path   = argv[2];

    torch::Device device(torch::kCUDA, 0);

    // Build libtorch net (also serves as the weight source for TRT build).
    auto net_lt = foxburrow::build_rrdbnet_from_pth(model_path);
    net_lt->to(device);
    net_lt->eval();
    net_lt->to(torch::kHalf);
    for (auto& kv : net_lt->named_parameters()) {
        if (kv.value().dim() == 4) {
            kv.value().set_data(kv.value().contiguous(at::MemoryFormat::ChannelsLast));
        }
    }

    // Build/load TRT engine (uses fresh contiguous params, NOT channels_last —
    // we pull weights from a clone before the channels-last conversion above
    // would matter; the build_rrdbnet_network helper does .contiguous() per copy).
    auto trt = foxburrow::TrtRrdbnet::build_or_load(
        net_lt, model_path, device,
        std::filesystem::path("/home/makefoxbot/foxburrow-cpp/models/upscalers/trt_cache"),
        {});
    spdlog::info("scale={} weight_bytes={:.1f} MiB scratch={:.1f} MiB",
                 trt->scale(),
                 trt->weight_bytes() / (1024.0 * 1024.0),
                 trt->device_memory_bytes() / (1024.0 * 1024.0));

    // Decode input.
    auto img_bytes = read_file(img_path);
    auto img = foxburrow::decode_image_bytes(img_bytes, /*prefer_rgba=*/false);
    const int H = img.size(0), W = img.size(1);
    spdlog::info("input: {}×{}", W, H);

    auto x01 = img.slice(2, 0, 3).to(torch::kFloat32).div_(255.0f)
                  .permute({2, 0, 1}).unsqueeze(0).contiguous()
                  .to(device).to(torch::kHalf);

    // Warmup both backends, then time 3 runs each.
    auto run_lt = [&]() {
        torch::NoGradGuard ng;
        auto y = net_lt->forward(x01);
        torch::cuda::synchronize();
        return y;
    };
    auto run_trt = [&]() {
        torch::NoGradGuard ng;
        auto y = trt->forward(x01);
        torch::cuda::synchronize();
        return y;
    };
    spdlog::info("warming up...");
    run_lt(); run_lt();
    run_trt(); run_trt();

    auto best = [](auto fn) {
        long b = 999999;
        torch::Tensor y;
        for (int i = 0; i < 3; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            y = fn();
            auto t1 = std::chrono::steady_clock::now();
            long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            if (ms < b) b = ms;
        }
        return std::pair{b, y};
    };
    auto [ms_lt, y_lt] = best(run_lt);
    auto [ms_tr, y_tr] = best(run_trt);
    spdlog::info("libtorch: {} ms", ms_lt);
    spdlog::info("trt:      {} ms  ({:.2f}× vs libtorch)",
                 ms_tr, double(ms_lt) / double(std::max<long>(1, ms_tr)));

    // Compare numerically: max |Δ| and mean |Δ| in [0, 1] space.
    auto diff = (y_lt.to(torch::kFloat32) - y_tr.to(torch::kFloat32)).abs();
    spdlog::info("|Δ| max={:.4f} mean={:.6f}",
                 diff.max().item<float>(), diff.mean().item<float>());

    // Save both PNGs for visual A/B.
    auto to_png = [&](torch::Tensor y, const std::filesystem::path& out) {
        auto u8 = (y.clamp(0.0f, 1.0f) * 255.0f).round().to(torch::kUInt8).cpu()
                    .squeeze(0).permute({1, 2, 0}).contiguous();
        std::vector<std::uint8_t> rgb(u8.data_ptr<std::uint8_t>(),
                                      u8.data_ptr<std::uint8_t>() + u8.numel());
        auto png = foxburrow::encode_png_rgb(u8.size(1), u8.size(0), rgb);
        write_file(out, png);
        spdlog::info("wrote {} ({} bytes)", out.string(), png.size());
    };
    to_png(y_lt, "/tmp/libtorch_up.png");
    to_png(y_tr, "/tmp/trt_up.png");
    return 0;
}
