#include "foxburrow/vlm_cache.hpp"

#include "foxburrow/vram_registry.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (LOAD_VLM timing)

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <stdexcept>

namespace foxburrow {

void VLMCache::set_model_dir(std::filesystem::path dir) {
    std::unique_lock wl(mu_);
    dir_ = std::move(dir);
}

std::filesystem::path VLMCache::model_dir() const {
    std::shared_lock rl(mu_);
    return dir_;
}

std::shared_ptr<JoyCaption> VLMCache::get(torch::Device device) {
    const auto key = make_key(device);
    {
        std::shared_lock rl(mu_);
        auto it = entries_.find(key);
        if (it != entries_.end()) return it->second;
        if (dir_.empty()) {
            throw std::runtime_error("VLMCache: model_dir not set");
        }
    }
    std::unique_lock wl(mu_);
    auto it = entries_.find(key);
    if (it != entries_.end()) return it->second;

    spdlog::info("VLMCache: loading {} on {}", kModelName, device.str());
    ComponentLoadScope load_scope(StageKind::LOAD_VLM, stage_model_or(kModelName));
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
    }
    auto jc_unique = JoyCaption::load(dir_, device);
    std::shared_ptr<JoyCaption> jc(jc_unique.release());

    // VRAM footprint: NF4 packed weights + bf16 embed/lm_head/norms +
    // RoPE cache + ~LLM activations. Loaded shards total ~5.66 GiB on
    // disk; on GPU we add the bf16 embed_tokens/lm_head copies (~2 GiB)
    // and RoPE precompute (~4 MiB). Round to a budget that lets the
    // placement planner reason about residency.
    const std::size_t total_bytes = (std::size_t)6 * 1024 * 1024 * 1024;

    entries_[key] = jc;
    bytes_[key]   = total_bytes;

    if (device.is_cuda()) {
        if (auto* reg = vram_registry_for(device)) {
            const bool is_pinned = pinned_.count(key) > 0;
            VRAMRegistry::Entry re;
            re.family  = "vlm";
            re.subkind = "joycaption";
            re.label   = kModelName;
            re.bytes   = total_bytes;
            re.pinned  = is_pinned;
            re.unload  = [this, device]() -> bool {   // single-owner: always frees
                this->evict_from(device);
                return true;
            };
            reg->register_entry(std::move(re));
        }
    }

    spdlog::info("VLMCache: {} on {} resident ({} MiB)", kModelName,
                 device.str(), total_bytes / (1024 * 1024));
    return jc;
}

std::size_t VLMCache::bytes_on_device(torch::Device device) const {
    std::shared_lock rl(mu_);
    auto it = bytes_.find(make_key(device));
    return it == bytes_.end() ? 0 : it->second;
}

std::size_t VLMCache::evict_from(torch::Device device) {
    std::unique_lock wl(mu_);
    const auto key = make_key(device);
    if (pinned_.count(key)) return 0;
    auto it = entries_.find(key);
    if (it == entries_.end()) return 0;
    std::size_t freed = bytes_[key];
    entries_.erase(it);
    bytes_.erase(key);
    if (device.is_cuda()) {
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    spdlog::info("VLMCache: evicted {} from {} ({} MiB)", kModelName,
                 device.str(), freed / (1024 * 1024));
    return freed;
}

void VLMCache::pin_model(const std::string& /*name*/, torch::Device device) {
    std::unique_lock wl(mu_);
    pinned_.insert(make_key(device));
}

bool VLMCache::is_pinned(const std::string& /*name*/, torch::Device device) const {
    std::shared_lock rl(mu_);
    return pinned_.count(make_key(device)) > 0;
}

VLMCache& global_vlm_cache() {
    static VLMCache inst;
    return inst;
}

}  // namespace foxburrow
