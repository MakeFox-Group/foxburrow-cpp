// Standalone test for BiRefNet (RMBG-2.0) background remover.
//   Usage: ./test_bgremove <image-path>  [model-dir]
//
// Loads <model-dir>/model.safetensors (default: ../models/bgremovers/RMBG-2.0),
// runs preprocess → forward → postprocess, and writes:
//   /tmp/bgremove_alpha.png   — full-resolution alpha map (grayscale-as-RGB)
//   /tmp/bgremove_rgba.png    — original RGB with the alpha channel attached

#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

std::vector<std::uint8_t> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("can't open " + p.string());
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void write_file(const std::filesystem::path& p, const std::vector<std::uint8_t>& data) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("can't write " + p.string());
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    spdlog::set_level(spdlog::level::debug);

    if (argc < 2) {
        std::fprintf(stderr, "usage: test_bgremove <image-path> [model-safetensors-path]\n");
        return 2;
    }
    std::filesystem::path image_path = argv[1];
    std::filesystem::path model_path =
        argc >= 3 ? std::filesystem::path(argv[2])
                  : std::filesystem::path("/home/makefoxbot/foxburrow-cpp/models/bgremovers/RMBG-2.0/model.safetensors");

    if (!torch::cuda::is_available()) {
        spdlog::error("CUDA not available");
        return 1;
    }
    torch::Device device(torch::kCUDA, 0);

    spdlog::info("loading {}", model_path.string());
    auto t0 = std::chrono::steady_clock::now();
    const auto dtype = (std::getenv("FB_FP32") != nullptr) ? c10::kFloat : c10::kHalf;
    spdlog::info("dtype: {}", c10::toString(dtype));
    auto loaded = foxburrow::build_birefnet(model_path, device, dtype);
    auto t1 = std::chrono::steady_clock::now();
    spdlog::info("BiRefNet loaded in {} ms",
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    spdlog::info("decoding {}", image_path.string());
    auto img_bytes = read_file(image_path);
    auto img = foxburrow::decode_image_bytes(img_bytes, /*prefer_rgba=*/false);
    const int H = static_cast<int>(img.size(0));
    const int W = static_cast<int>(img.size(1));
    const int C = static_cast<int>(img.size(2));
    spdlog::info("input image: {}x{}x{}", H, W, C);

    auto inp = foxburrow::birefnet_preprocess(img, device, dtype);
    spdlog::info("preprocess: shape=[{}, {}, {}, {}], dtype={}",
        inp.size(0), inp.size(1), inp.size(2), inp.size(3),
        c10::toString(inp.scalar_type()));

    torch::Tensor logit;
    {
        torch::NoGradGuard ng;
        auto t2 = std::chrono::steady_clock::now();
        auto outs = loaded.model->forward(inp);
        if (device.is_cuda()) torch::cuda::synchronize();
        auto t3 = std::chrono::steady_clock::now();
        spdlog::info("forward: {} ms", std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count());

        // outs[-1] is the full-res raw logit: [1, 1, 1024, 1024]
        logit = outs.back();
        spdlog::info("logit shape: [{}, {}, {}, {}] dtype={}",
            logit.size(0), logit.size(1), logit.size(2), logit.size(3),
            c10::toString(logit.scalar_type()));
    }

    // Drop batch+channel dims → [Hp, Wp]
    auto logit_2d = logit.squeeze(0).squeeze(0);
    auto alpha_u8 = foxburrow::birefnet_postprocess_alpha(logit_2d, H, W);
    spdlog::info("alpha: [{}, {}]", alpha_u8.size(0), alpha_u8.size(1));

    // Save grayscale-as-RGB preview (so any PNG viewer can show it).
    {
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(H) * W * 3);
        const std::uint8_t* a = alpha_u8.data_ptr<std::uint8_t>();
        for (std::size_t i = 0; i < static_cast<std::size_t>(H) * W; ++i) {
            rgb[3 * i + 0] = a[i];
            rgb[3 * i + 1] = a[i];
            rgb[3 * i + 2] = a[i];
        }
        auto png = foxburrow::encode_png_rgb(W, H, rgb);
        write_file("/tmp/bgremove_alpha.png", png);
        spdlog::info("wrote /tmp/bgremove_alpha.png ({} bytes)", png.size());
    }

    // Save RGBA with original RGB + alpha mask.
    {
        std::vector<std::uint8_t> rgba(static_cast<std::size_t>(H) * W * 4);
        const std::uint8_t* a = alpha_u8.data_ptr<std::uint8_t>();
        const std::uint8_t* src = img.data_ptr<std::uint8_t>();   // [H, W, C]
        for (std::size_t i = 0; i < static_cast<std::size_t>(H) * W; ++i) {
            if (C >= 3) {
                rgba[4 * i + 0] = src[C * i + 0];
                rgba[4 * i + 1] = src[C * i + 1];
                rgba[4 * i + 2] = src[C * i + 2];
            } else {
                rgba[4 * i + 0] = src[i];
                rgba[4 * i + 1] = src[i];
                rgba[4 * i + 2] = src[i];
            }
            rgba[4 * i + 3] = a[i];
        }
        auto png = foxburrow::encode_png_rgba(W, H, rgba);
        write_file("/tmp/bgremove_rgba.png", png);
        spdlog::info("wrote /tmp/bgremove_rgba.png ({} bytes)", png.size());
    }
    return 0;
}
