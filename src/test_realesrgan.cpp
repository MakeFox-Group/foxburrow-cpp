// Smoke test for RRDBNet + .pth loader.
//   ./test_realesrgan <path/to/model.pth> <input.png> <output.png> [device]
// Loads the model, decodes the PNG to a [1,3,H,W] tensor in [0,1], runs the
// net (tiled), writes the upscaled PNG.

#include "foxburrow/png_writer.hpp"
#include "foxburrow/realesrgan.hpp"

#include <spdlog/spdlog.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Minimal PNG reader (decodes via libpng since png_writer.hpp doesn't expose
// a reader). Use ImageMagick fallback: read raw RGB via `magick`.
// To keep the test trivial we shell out to `magick` to convert PNG → raw RGB.
// (Test-only convenience — production path generates images itself.)

#include <array>
#include <cstdio>

static std::vector<uint8_t> read_png_to_rgb(const std::string& path, int& W, int& H) {
    std::string cmd = "magick \"" + path + "\" -depth 8 RGB:-";
    std::FILE* p = popen(cmd.c_str(), "r");
    if (!p) throw std::runtime_error("magick popen failed");
    std::vector<uint8_t> rgb;
    std::array<uint8_t, 1 << 16> buf;
    size_t n;
    while ((n = std::fread(buf.data(), 1, buf.size(), p)) > 0) {
        rgb.insert(rgb.end(), buf.begin(), buf.begin() + n);
    }
    pclose(p);

    // Get dims via `identify`.
    std::string id = "magick identify -format \"%w %h\" \"" + path + "\"";
    std::FILE* q = popen(id.c_str(), "r");
    int w = 0, h = 0;
    if (q) { std::fscanf(q, "%d %d", &w, &h); pclose(q); }
    W = w; H = h;
    if (rgb.size() != size_t(W) * H * 3)
        throw std::runtime_error("png decode size mismatch");
    return rgb;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: test_realesrgan <model.pth> <in.png> <out.png> [device]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string in_path    = argv[2];
    const std::string out_path   = argv[3];
    torch::Device device(argc > 4 ? argv[4] : "cpu");

    auto net = foxburrow::build_rrdbnet_from_pth(model_path);
    net->to(device);
    net->eval();

    int W = 0, H = 0;
    auto rgb = read_png_to_rgb(in_path, W, H);
    spdlog::info("input: {}x{}", W, H);

    auto img = torch::from_blob(rgb.data(), {H, W, 3},
                                torch::TensorOptions().dtype(torch::kByte))
                   .to(torch::kFloat32)
                   .div_(255.0f)
                   .permute({2, 0, 1})    // HWC → CHW
                   .unsqueeze(0)          // [1,3,H,W]
                   .contiguous()
                   .to(device);

    auto t0 = std::chrono::steady_clock::now();
    auto out = foxburrow::rrdbnet_tiled_forward(net, img, /*tile=*/256, /*pad=*/10)
                   .clamp(0.0f, 1.0f);
    auto t1 = std::chrono::steady_clock::now();
    spdlog::info("upscale done: out shape [{},{},{},{}] in {} ms",
                 out.size(0), out.size(1), out.size(2), out.size(3),
                 std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    auto out_u8 = (out * 255.0f).round().to(torch::kUInt8).cpu()
                      .squeeze(0).permute({1, 2, 0}).contiguous();
    const int Wo = out_u8.size(1), Ho = out_u8.size(0);
    std::vector<uint8_t> rgb_out(out_u8.data_ptr<uint8_t>(),
                                 out_u8.data_ptr<uint8_t>() + Wo * Ho * 3);
    auto png = foxburrow::encode_png_rgb(Wo, Ho, rgb_out);
    std::ofstream f(out_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(png.data()), png.size());
    spdlog::info("wrote {} ({} bytes)", out_path, png.size());
    return 0;
}
