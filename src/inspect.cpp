#include "foxburrow/safetensors.hpp"

#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace {

// Categorize a tensor key into a coarse component bucket.
const char* component_of(const std::string& k) {
    if (k.rfind("conditioner.embedders.0.", 0) == 0) return "CLIP_L";
    if (k.rfind("conditioner.embedders.1.", 0) == 0) return "CLIP_G";
    if (k.rfind("model.diffusion_model.", 0) == 0)   return "UNet";
    if (k.rfind("first_stage_model.", 0) == 0)        return "VAE";
    return "OTHER";
}

// fmt 12 (bundled with libtorch) lacks a formatter for c10::IntArrayRef.
std::string fmt_shape(c10::IntArrayRef sizes) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (i) oss << ", ";
        oss << sizes[i];
    }
    oss << "]";
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");

    if (argc != 2) {
        std::cerr << "usage: inspect <path/to/checkpoint.safetensors>\n";
        return EXIT_FAILURE;
    }

    const std::filesystem::path path = argv[1];
    spdlog::info("opening {}", path.string());

    auto st = foxburrow::SafetensorsFile::open(path);
    spdlog::info("mmap size: {:.2f} MiB", st->file_size() / (1024.0 * 1024.0));
    spdlog::info("tensor count: {}", st->tensor_count());

    if (!st->metadata().empty()) {
        spdlog::info("metadata:");
        for (const auto& [k, v] : st->metadata()) {
            spdlog::info("  {} = {}", k, v);
        }
    }

    // Group by component, summarize counts and bytes.
    struct Stats { std::size_t count = 0; std::size_t bytes = 0; };
    std::unordered_map<std::string, Stats> by_component;
    std::unordered_map<std::string, Stats> by_dtype;

    auto keys = st->keys();
    for (const auto& k : keys) {
        const auto entry = *st->get(k);
        auto& cs = by_component[component_of(k)];
        cs.count++;
        cs.bytes += entry.bytes;
        auto& ds = by_dtype[entry.dtype];
        ds.count++;
        ds.bytes += entry.bytes;
    }

    spdlog::info("by component:");
    for (const auto& [comp, s] : by_component) {
        spdlog::info("  {:<8}  {:>5} tensors  {:>8.1f} MiB",
                     comp, s.count, s.bytes / (1024.0 * 1024.0));
    }

    spdlog::info("by dtype:");
    for (const auto& [dt, s] : by_dtype) {
        spdlog::info("  {:<5}  {:>5} tensors  {:>8.1f} MiB",
                     dt, s.count, s.bytes / (1024.0 * 1024.0));
    }

    // Materialize a sample tensor and verify torch can see it correctly.
    std::sort(keys.begin(), keys.end());
    const auto& sample_key = keys.front();
    auto sample = st->materialize(sample_key);
    spdlog::info("sample tensor '{}': shape={}, dtype={}, device={}",
                 sample_key,
                 fmt_shape(sample.sizes()),
                 c10::toString(sample.scalar_type()),
                 sample.device().str());

    // Verify a known CLIP-L tensor (proves we can read into a real tensor).
    const std::string tok_emb = "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight";
    if (auto e = st->get(tok_emb); e) {
        auto t = st->materialize(tok_emb);
        spdlog::info("CLIP-L token embedding: shape={}, dtype={}, sum={:.4f}",
                     fmt_shape(t.sizes()),
                     c10::toString(t.scalar_type()),
                     t.to(c10::kFloat).sum().item<float>());
    }

    return EXIT_SUCCESS;
}
