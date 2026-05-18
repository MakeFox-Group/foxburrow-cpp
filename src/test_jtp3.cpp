// Smoke test for JTP-3 Hydra tagger.
//   ./test_jtp3 <weights.safetensors> <image.png> [device] [threshold] [top_k]
// Decodes via magick → preprocesses (Lanczos + patchify) → forward → top tags.

#include "foxburrow/image_io.hpp"
#include "foxburrow/jtp3.hpp"
#include "foxburrow/tagger.hpp"

#include <spdlog/spdlog.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<std::uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: test_jtp3 <weights.safetensors> <image.png> [device] [threshold] [top_k]\n";
        return 2;
    }
    const std::string weights = argv[1];
    const std::string image   = argv[2];
    torch::Device device(argc > 3 ? argv[3] : "cpu");
    const float threshold = (argc > 4) ? std::atof(argv[4]) : 0.10f;
    const int top_k = (argc > 5) ? std::atoi(argv[5]) : 100;

    spdlog::info("device: {}, threshold: {:.2f}, top_k: {}", device.str(), threshold, top_k);

    auto t0 = std::chrono::steady_clock::now();
    auto tagger = foxburrow::build_jtp3_tagger(weights, device, c10::kBFloat16);
    auto t1 = std::chrono::steady_clock::now();
    spdlog::info("model load: {} ms",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    auto bytes = read_file_bytes(image);
    auto img_hwc = foxburrow::decode_image_bytes(bytes, /*prefer_rgba=*/true);
    spdlog::info("input image: {}x{} (RGBA)", img_hwc.size(1), img_hwc.size(0));

    auto t2 = std::chrono::steady_clock::now();
    auto p = foxburrow::jtp3_preprocess(img_hwc, device, c10::kBFloat16);
    auto t3 = std::chrono::steady_clock::now();
    spdlog::info("preprocess: {} ms (patch grid {}x{} = {} valid patches)",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count(),
                 p.Hp, p.Wp, p.Hp * p.Wp);

    auto t4 = std::chrono::steady_clock::now();
    torch::Tensor logits;
    {
        torch::NoGradGuard ng;
        logits = tagger.model->forward(p.patches, p.patch_coord, p.patch_valid)[0];
        if (device.is_cuda()) torch::cuda::synchronize();
    }
    auto t5 = std::chrono::steady_clock::now();
    spdlog::info("forward: {} ms",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t5 - t4).count());

    auto probs = logits.to(torch::kFloat32).sigmoid();
    auto top = foxburrow::jtp_top_tags(probs, tagger.tags, threshold, top_k);
    std::cout << "\n=== top " << top.size() << " tags (≥ " << threshold << ") ===\n";
    for (const auto& r : top) {
        std::cout << "  " << r.score << "   " << r.tag << "\n";
    }
    return 0;
}
