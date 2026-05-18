#pragma once

#include "foxburrow/birefnet.hpp"
#include "foxburrow/evictable_cache.hpp"
#include "foxburrow/vram_registry.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// Process-wide cache of loaded background-remover models. Currently the only
// supported architecture is BiRefNet (RMBG-2.0). Models are discovered by
// directory layout:
//   <root>/<name>/model.safetensors    (BiRefNet single-file)
// Lazy-loaded on first /bgremove request; one copy per (name, device).
class BgremoverCache : public EvictableCache {
public:
    // EvictableCache surface.
    std::string cache_name() const override     { return "bgremover"; }
    int         eviction_priority() const override { return 10; }
    std::size_t bytes_on_device(torch::Device device) const override;
    std::size_t evict_from(torch::Device device) override;

    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    // Names of all discoverable bgremover models.
    std::vector<std::string> available_names() const;

    // Get (loading on first use) the model for `name` on `device`.
    // Throws std::runtime_error if not found.
    LoadedBiRefNet get(const std::string& name, torch::Device device,
                       c10::ScalarType dtype = c10::kHalf);

    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

private:
    struct Entry {
        LoadedBiRefNet loaded;
        VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    };

    mutable std::shared_mutex mu_;
    std::vector<std::filesystem::path> dirs_;
    std::unordered_map<std::string, Entry> by_key_;
    std::unordered_map<std::string, std::shared_ptr<std::mutex>> load_locks_;
    std::unordered_set<std::string> pinned_;
};

BgremoverCache& global_bgremover_cache();

}  // namespace foxburrow
