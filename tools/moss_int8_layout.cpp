// moss_int8_layout — converts a MOSS-Image INT8 ConvRot file (the DiT or the
// Qwen3.5 text encoder) into the layout the engine's GEMM reads: every INT8
// linear weight [N, K] becomes [Kp, Np] (transposed, zero-padded to multiples
// of 8), and the file's __metadata__ records it. Run once per file, offline;
// the engine reads the result as it is and refuses an unconverted file.
//
//   moss_int8_layout IN.safetensors OUT.safetensors
//
// Every other tensor and metadata entry is copied unchanged. The output is
// written atomically (a sibling .tmp renamed into place). IN and OUT must
// differ: keep the published file until the converted one is checked.

#include "foxburrow/moss_int8_layout.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <filesystem>
#include <map>
#include <string>

int main(int argc, char** argv) {
    using namespace foxburrow;
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s IN.safetensors OUT.safetensors\n", argv[0]);
        return 2;
    }
    // Absolute: the durable write syncs the output's directory, which a bare
    // file name would leave empty.
    const std::filesystem::path in = argv[1], out = std::filesystem::absolute(argv[2]);
    std::error_code ec;
    if (std::filesystem::equivalent(in, out, ec)) {
        std::fprintf(stderr, "IN and OUT are the same file\n");
        return 2;
    }
    try {
        auto file = SafetensorsFile::open(in);
        const auto& source_meta = file->metadata();
        if (auto it = source_meta.find(std::string(kMossInt8LayoutKey)); it != source_meta.end()) {
            std::fprintf(stderr, "%s is already converted (%s=%s)\n", in.c_str(), it->first.c_str(),
                         it->second.c_str());
            return 1;
        }
        std::map<std::string, torch::Tensor> tensors;
        std::size_t converted = 0;
        for (const auto& key : file->keys()) {
            const auto entry = file->get(key);
            auto tensor = file->materialize(key);
            const bool has_scale = key.ends_with(".weight") &&
                file->get(key.substr(0, key.size() - std::string(".weight").size()) + ".weight_scale").has_value();
            if (entry && entry->dtype == "I8" && entry->shape.size() == 2 &&
                moss_int8_layout_transposes(key, has_scale)) {
                const auto n = entry->shape[0], k = entry->shape[1];
                // Readers take a converted weight's [N, K] as its stored shape
                // reversed, which holds only without padding.
                if (n % 8 || k % 8)
                    throw std::runtime_error(key + " is [" + std::to_string(n) + ", " + std::to_string(k) +
                                             "]: a dimension is not a multiple of 8");
                auto target = torch::zeros({moss_int8_pad8(k), moss_int8_pad8(n)}, torch::kInt8);
                target.narrow(0, 0, k).narrow(1, 0, n).copy_(tensor.t());
                tensors.emplace(key, std::move(target));
                ++converted;
            } else {
                tensors.emplace(key, tensor);
            }
        }
        if (!converted) {
            std::fprintf(stderr, "%s has no INT8 linear weight to convert\n", in.c_str());
            return 1;
        }
        std::map<std::string, std::string> meta(source_meta.begin(), source_meta.end());
        meta[std::string(kMossInt8LayoutKey)] = std::string(kMossInt8LayoutValue);
        safetensors_write(out, tensors, meta, /*durable=*/true);
        std::printf("%s -> %s: %zu INT8 weights transposed to [Kp, Np], %zu tensors\n", in.c_str(), out.c_str(),
                    converted, tensors.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moss_int8_layout: %s\n", e.what());
        return 1;
    }
}
