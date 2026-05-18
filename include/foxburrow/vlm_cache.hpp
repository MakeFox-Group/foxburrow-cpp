#pragma once

// Process-wide cache for the JoyCaption VLM (one instance per device).
// Lazy-loaded on first use. Fits the same EvictableCache contract as
// TaggerCache / BgremoverCache / UpscalerCache so the cross-cache evictor
// can reclaim VLM weights under VRAM pressure (cheap to reload from pinned
// host RAM — the safetensors are mmap'd & cudaHostRegister'd).
//
// v1: single hardcoded model name "joycaption-beta-one-nf4". The model
// directory is wired in at startup via set_model_dir().

#include "foxburrow/evictable_cache.hpp"
#include "foxburrow/joycaption.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace foxburrow {

class VLMCache : public EvictableCache {
public:
    // EvictableCache surface.
    std::string cache_name() const override     { return "vlm"; }
    int         eviction_priority() const override { return 25; }
    std::size_t bytes_on_device(torch::Device device) const override;
    std::size_t evict_from(torch::Device device) override;

    void set_model_dir(std::filesystem::path dir);
    std::filesystem::path model_dir() const;

    static constexpr const char* kModelName = "joycaption-beta-one-nf4";

    // Get (loading on first use) the captioner on `device`.
    std::shared_ptr<JoyCaption> get(torch::Device device);

    // Pin the (name, device) so eviction skips it.
    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

private:
    static std::string make_key(torch::Device device) {
        return std::string(kModelName) + "@" + device.str();
    }

    mutable std::shared_mutex mu_;
    std::filesystem::path     dir_;
    std::unordered_map<std::string, std::shared_ptr<JoyCaption>> entries_;
    std::unordered_map<std::string, std::size_t>                 bytes_;
    std::unordered_set<std::string>                              pinned_;
};

VLMCache& global_vlm_cache();

}  // namespace foxburrow
