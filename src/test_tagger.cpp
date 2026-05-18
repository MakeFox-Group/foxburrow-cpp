// Smoke test for the JTP PILOT2 tagger.
//   ./test_tagger <weights.safetensors> <tags.json> <image.png> [device] [threshold]
// Decodes the PNG via `magick`, preprocesses, runs forward, prints top tags.

#include "foxburrow/tagger.hpp"

#include <spdlog/spdlog.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<uint8_t> read_png_to_rgba(const std::string& path, int& W, int& H) {
    std::string cmd = "magick \"" + path + "\" -depth 8 RGBA:-";
    std::FILE* p = popen(cmd.c_str(), "r");
    if (!p) throw std::runtime_error("magick popen failed");
    std::vector<uint8_t> rgba;
    std::array<uint8_t, 1 << 16> buf;
    size_t n;
    while ((n = std::fread(buf.data(), 1, buf.size(), p)) > 0) {
        rgba.insert(rgba.end(), buf.begin(), buf.begin() + n);
    }
    pclose(p);
    std::string id = "magick identify -format \"%w %h\" \"" + path + "\"";
    std::FILE* q = popen(id.c_str(), "r");
    int w = 0, h = 0;
    if (q) { std::fscanf(q, "%d %d", &w, &h); pclose(q); }
    W = w; H = h;
    if (rgba.size() != size_t(W) * H * 4) {
        throw std::runtime_error("png decode size mismatch: expected " +
            std::to_string(W * H * 4) + " got " + std::to_string(rgba.size()));
    }
    return rgba;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: test_tagger <weights.safetensors> <tags.json> <image.png> [device] [threshold]\n";
        return 2;
    }
    const std::string weights = argv[1];
    const std::string tags    = argv[2];
    const std::string image   = argv[3];
    torch::Device device(argc > 4 ? argv[4] : "cpu");
    const float threshold = (argc > 5) ? std::atof(argv[5]) : 0.20f;

    spdlog::info("device: {}, threshold: {:.2f}", device.str(), threshold);

    auto t0 = std::chrono::steady_clock::now();
    auto tagger = foxburrow::build_jtp_tagger(weights, tags, device, c10::kHalf);
    auto t1 = std::chrono::steady_clock::now();
    spdlog::info("model load: {} ms",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    int W = 0, H = 0;
    auto rgba = read_png_to_rgba(image, W, H);
    spdlog::info("input image: {}x{} (RGBA)", W, H);

    auto rgba_t = torch::from_blob(rgba.data(), {H, W, 4},
                                   torch::TensorOptions().dtype(torch::kByte)).clone();
    auto x = foxburrow::jtp_preprocess(rgba_t, device, c10::kHalf);
    spdlog::info("preprocessed: shape [{}, {}, {}, {}] dtype={}",
                 x.size(0), x.size(1), x.size(2), x.size(3),
                 c10::toString(x.scalar_type()));

    auto t2 = std::chrono::steady_clock::now();
    torch::Tensor probs;
    {
        torch::NoGradGuard ng;
        probs = tagger.model->forward(x)[0];   // [num_tags]
        if (device.is_cuda()) torch::cuda::synchronize();
    }
    auto t3 = std::chrono::steady_clock::now();
    spdlog::info("forward: {} ms",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count());

    auto top = foxburrow::jtp_top_tags(probs, tagger.tags, threshold, /*top_k=*/250);
    std::cout << "\n=== top " << top.size() << " tags (≥ " << threshold << ") ===\n";
    for (const auto& r : top) {
        std::cout << "  " << r.score << "   " << r.tag << "\n";
    }
    return 0;
}
