// End-to-end JoyCaption test: load model, caption an image, print result.
//
// Usage:
//   test_joycaption <image_path> [device_index=0] [user_prompt]
//
// Defaults to GPU 0 and the JoyCaption "descriptive caption (formal)" prompt.

#include "foxburrow/joycaption.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    spdlog::set_level(spdlog::level::info);

    if (argc < 2) {
        std::fprintf(stderr,
            "usage: %s <image_path> [device_index=0] [user_prompt]\n",
            argv[0]);
        return 1;
    }
    const std::string image_path = argv[1];
    const int device_idx = (argc > 2) ? std::atoi(argv[2]) : 0;
    const std::string user_prompt = (argc > 3)
        ? argv[3]
        : "Write a descriptive caption for this image in a formal tone.";
    const std::string system_prompt = "You are a helpful image captioner.";

    // Read image bytes.
    std::ifstream f(image_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "can't open image: %s\n", image_path.c_str());
        return 1;
    }
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                    std::istreambuf_iterator<char>());

    spdlog::info("loaded image: {} bytes", bytes.size());

    torch::Device device(torch::kCUDA, device_idx);

    // Load the model.
    auto load_t0 = std::chrono::steady_clock::now();
    auto jc = foxburrow::JoyCaption::load(
        "/home/makefoxbot/foxburrow-cpp/models/vlm", device);
    auto load_t1 = std::chrono::steady_clock::now();
    auto load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(load_t1 - load_t0).count();
    spdlog::info("JoyCaption load took {} ms", load_ms);

    // Caption.
    foxburrow::JoyCaptionOptions opts;
    opts.max_new_tokens = 200;
    opts.temperature = 0.6;
    opts.top_p = 0.9;
    opts.seed = 42;

    auto cap_t0 = std::chrono::steady_clock::now();
    auto caption = jc->caption(bytes, system_prompt, user_prompt, opts);
    auto cap_t1 = std::chrono::steady_clock::now();
    auto cap_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cap_t1 - cap_t0).count();

    std::printf("\n--- CAPTION (%lld ms) ---\n%s\n--- END ---\n",
                static_cast<long long>(cap_ms), caption.c_str());

    return 0;
}
