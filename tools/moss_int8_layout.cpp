// moss_int8_layout — restores a MOSS-Image INT8 ConvRot file (the DiT or the
// Qwen3.5 text encoder) from the retired transposed layout to the published
// one, which is what the engine reads (moss_int8_layout.hpp): every INT8 linear
// weight stored [Kp, Np] becomes [N, K] again and the layout mark leaves the
// file's __metadata__. Run once per converted file, offline; the engine refuses
// a file that still carries the mark.
//
//   moss_int8_layout --published IN.safetensors OUT.safetensors
//
// (The other direction, published to transposed, went with cuBLASLt's GEMM on
// 2026-11-26.) Every other tensor and metadata entry is copied unchanged. The
// output is written atomically (a sibling .tmp renamed into place). IN and OUT
// must differ: keep the input until the output is checked.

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
    if (argc != 4 || std::string(argv[1]) != "--published") {
        std::fprintf(stderr, "usage: %s --published IN.safetensors OUT.safetensors\n", argv[0]);
        return 2;
    }
    // Absolute: the durable write syncs the output's directory, which a bare
    // file name would leave empty.
    const std::filesystem::path in = argv[2], out = std::filesystem::absolute(argv[3]);
    std::error_code ec;
    if (std::filesystem::equivalent(in, out, ec)) {
        std::fprintf(stderr, "IN and OUT are the same file\n");
        return 2;
    }
    try {
        auto file = SafetensorsFile::open(in);
        const auto& source_meta = file->metadata();
        const auto mark = source_meta.find(std::string(kMossInt8LayoutKey));
        if (mark == source_meta.end()) {
            std::fprintf(stderr, "%s is already in the published layout\n", in.c_str());
            return 1;
        }
        if (mark->second != kMossInt8TransposedValue) {
            std::fprintf(stderr, "%s carries an unknown layout mark (%s=%s)\n", in.c_str(), mark->first.c_str(),
                         mark->second.c_str());
            return 1;
        }
        std::map<std::string, torch::Tensor> tensors;
        std::size_t restored = 0;
        for (const auto& key : file->keys()) {
            const auto entry = file->get(key);
            auto tensor = file->materialize(key);
            const auto scale = key.ends_with(".weight")
                ? file->get(key.substr(0, key.size() - std::string(".weight").size()) + ".weight_scale")
                : std::nullopt;
            if (entry && entry->dtype == "I8" && entry->shape.size() == 2 &&
                moss_int8_gemm_weight(key, scale.has_value())) {
                // Stored [Kp, Np]; the converter refused any weight it would
                // have had to pad, so that is [K, N] exactly, and N is the
                // scale's length.
                std::int64_t n = 1;
                for (const auto d : scale->shape) n *= d;
                const auto k = entry->shape[0];
                if (entry->shape[1] != n)
                    throw std::runtime_error(key + " is [" + std::to_string(k) + ", " +
                                             std::to_string(entry->shape[1]) + "] with " + std::to_string(n) +
                                             " row scales: not a transposed weight of this layout");
                tensors.emplace(key, tensor.t().contiguous());
                ++restored;
            } else {
                tensors.emplace(key, tensor);
            }
        }
        if (!restored) {
            std::fprintf(stderr, "%s has no INT8 linear weight to restore\n", in.c_str());
            return 1;
        }
        std::map<std::string, std::string> meta(source_meta.begin(), source_meta.end());
        meta.erase(std::string(kMossInt8LayoutKey));
        safetensors_write(out, tensors, meta, /*durable=*/true);
        std::printf("%s -> %s: %zu INT8 weights restored to [N, K], %zu tensors\n", in.c_str(), out.c_str(),
                    restored, tensors.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moss_int8_layout: %s\n", e.what());
        return 1;
    }
}
