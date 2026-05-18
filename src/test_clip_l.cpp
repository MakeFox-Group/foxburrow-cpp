// Standalone test: tokenize a prompt, run it through CLIP-L on GPU,
// verify shape + numerical sanity. Validates the full path from
// safetensors -> torch::nn::Module -> forward pass.

#include "foxburrow/clip_l.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/tokenization.hpp"

#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

namespace {
std::string fmt_shape(c10::IntArrayRef sizes) {
    std::ostringstream oss; oss << "[";
    for (std::size_t i = 0; i < sizes.size(); ++i) { if (i) oss << ", "; oss << sizes[i]; }
    oss << "]"; return oss.str();
}
}

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");

    if (argc < 2) {
        std::cerr << "usage: test_clip_l <path/to/sdxl.safetensors> [device]\n"
                  << "       device: cuda:0 (default) | cuda:1 | cpu\n";
        return EXIT_FAILURE;
    }
    const std::filesystem::path ckpt = argv[1];
    const std::string device_str = argc >= 3 ? argv[2] : "cuda:0";
    torch::Device device(device_str);

    spdlog::info("device: {}", device.str());

    // Load tokenizer.
    const std::filesystem::path asset_dir = "/home/makefoxbot/foxburrow-cpp/assets/tokenizer";
    auto bpe = foxburrow::ClipBPE::load(asset_dir / "vocab.json", asset_dir / "merges.txt");
    spdlog::info("loaded CLIP BPE: vocab=49408");

    // Parse + tokenize a sample prompt with A1111 emphasis to exercise that path.
    const std::string prompt = "a photo of a (cat:1.3) sitting on a chair, soft lighting";
    auto frags = foxburrow::parse_attention(prompt);
    spdlog::info("parsed prompt into {} fragments:", frags.size());
    for (const auto& f : frags) {
        spdlog::info("  text='{}' weight={:.3f}", f.text, f.weight);
    }

    auto chunks = foxburrow::build_chunks(frags, bpe, foxburrow::PadTokenPolicy::EOS);
    spdlog::info("built {} chunk(s) of 77 tokens", chunks.size());
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const auto& c = chunks[i];
        std::string ids;
        for (std::size_t k = 0; k < std::min<std::size_t>(20, c.tokens.size()); ++k) {
            if (k) ids += ",";
            ids += std::to_string(c.tokens[k]);
        }
        spdlog::info("  chunk[{}] first 20 ids: {}...", i, ids);
    }

    // Convert first chunk to a torch tensor [1, 77].
    std::vector<int64_t> ids64(chunks[0].tokens.begin(), chunks[0].tokens.end());
    auto input_ids = torch::from_blob(
        ids64.data(), {1, static_cast<int64_t>(ids64.size())},
        torch::TensorOptions().dtype(torch::kLong)).clone().to(device);

    // Load + build CLIP-L.
    spdlog::info("opening checkpoint: {}", ckpt.string());
    auto sf = foxburrow::SafetensorsFile::open(ckpt);
    spdlog::info("building CLIP-L on {}", device.str());
    auto clip_l = foxburrow::build_clip_l_from_safetensors(*sf, device, c10::kHalf);

    // Forward pass (penultimate hidden state).
    torch::NoGradGuard no_grad;
    auto t0 = std::chrono::steady_clock::now();
    auto out = clip_l->forward(input_ids, /*return_layer=*/-2);
    if (device.is_cuda()) torch::cuda::synchronize(device.index());
    auto t1 = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    spdlog::info("CLIP-L forward done in {} ms", ms);
    spdlog::info("output shape: {}", fmt_shape(out.sizes()));
    spdlog::info("output dtype: {}", c10::toString(out.scalar_type()));

    auto out_f32 = out.to(torch::kCPU).to(torch::kFloat);
    auto out_mean = out_f32.mean().item<float>();
    auto out_std  = out_f32.std().item<float>();
    auto out_min  = out_f32.min().item<float>();
    auto out_max  = out_f32.max().item<float>();
    spdlog::info("output stats: mean={:.4f}  std={:.4f}  min={:.4f}  max={:.4f}",
                 out_mean, out_std, out_min, out_max);

    if (!std::isfinite(out_mean)) {
        spdlog::error("output contains non-finite values");
        return EXIT_FAILURE;
    }

    spdlog::info("CLIP-L smoke OK");
    return EXIT_SUCCESS;
}
