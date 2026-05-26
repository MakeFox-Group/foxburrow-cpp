#include "foxburrow/vae_cache.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

namespace {

template <typename Module>
std::size_t module_total_bytes(const Module& m) {
    if (!m) return 0;
    std::size_t total = 0;
    for (const auto& kv : m->named_parameters(/*recurse=*/true)) {
        if (kv.value().defined()) total += kv.value().nbytes();
    }
    for (const auto& kv : m->named_buffers(/*recurse=*/true)) {
        if (kv.value().defined()) total += kv.value().nbytes();
    }
    return total;
}

void allocate_storage_on(torch::nn::Module& m,
                         torch::Device dev,
                         c10::ScalarType float_dtype)
{
    torch::NoGradGuard no_grad;
    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target)));
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target)));
    }
}

std::size_t free_vram_on(torch::Device device) {
    if (!device.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

}  // namespace

LoadedVAE VAECache::get(const std::shared_ptr<SafetensorsFile>& weights,
                        const std::string& prefix,
                        torch::Device device,
                        std::string label,
                        std::optional<c10::ScalarType> dtype_override)
{
    // Resolve the compute dtype: per-request override wins, else the
    // configured default for this prefix (standalone vs embedded).
    const c10::ScalarType vae_dtype = dtype_override.has_value()
        ? *dtype_override
        : (prefix.empty() ? standalone_dtype_ : embedded_dtype_);
    Key k{weights.get(), prefix, device.str(), static_cast<int>(vae_dtype)};

    // Fast path: already loaded.
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) {
            if (auto* reg = vram_registry_for(device); reg && it->second.token) {
                reg->touch(it->second.token);
            }
            return {it->second.model, it->second.token, device, it->second.label};
        }
    }

    // Per-key load lock so two concurrent requests serialize on the load.
    std::shared_ptr<std::mutex> lock_ptr;
    {
        std::unique_lock wl(mu_);
        auto& slot = load_locks_[k];
        if (!slot) slot = std::make_shared<std::mutex>();
        lock_ptr = slot;
    }
    std::lock_guard load_guard(*lock_ptr);

    // Re-check under load_guard (another thread may have loaded already).
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) {
            if (auto* reg = vram_registry_for(device); reg && it->second.token) {
                reg->touch(it->second.token);
            }
            return {it->second.model, it->second.token, device, it->second.label};
        }
    }

    spdlog::info("VAECache: loading VAE on {} prefix='{}' label='{}'",
                 device.str(), prefix.empty() ? "<bare>" : prefix, label);

    // vae_dtype resolved at the top of get() (per-request override or the
    // configured standalone/embedded default).
    spdlog::info("VAECache: dtype={} for label='{}' (prefix='{}')",
                 vae_dtype == c10::kFloat ? "fp32"
                   : vae_dtype == c10::kHalf ? "fp16" : "bf16",
                 label, prefix.empty() ? "<bare>" : prefix);
    AutoencoderKL model(/*include_encoder=*/true);
    const auto before = free_vram_on(device);
    allocate_storage_on(*model, device, vae_dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    auto stats = load_state_dict_with_prefix(*model, *weights, prefix,
                                             device, vae_dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    const auto after = free_vram_on(device);

    const std::size_t delta_bytes  = (before > after) ? (before - after) : 0;
    const std::size_t module_bytes = module_total_bytes(model);
    const std::size_t measured     = std::max(delta_bytes, module_bytes);

    spdlog::info("  [VAECache] loaded {} params, {} buffers ({:.1f} MiB on {}) "
                 "missing={} mismatched={}",
                 stats.params_loaded, stats.buffers_loaded,
                 measured / (1024.0 * 1024.0),
                 device.str(), stats.missing.size(), stats.shape_mismatches.size());

    VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    if (auto* reg = vram_registry_for(device)) {
        VRAMRegistry::Entry re;
        re.family  = "vae";
        re.subkind = prefix.empty() ? "standalone" : "embedded";
        re.label   = label;
        re.bytes   = measured;
        re.unload  = [this, k]() {
            // Drop our map entry. The torch::nn module ref-count goes to
            // zero when no caller holds it; the parameters get freed at
            // that point. We also call empty_cache to push freed allocator
            // chunks back to the OS.
            std::unique_lock wl(mu_);
            auto it = by_key_.find(k);
            if (it == by_key_.end()) return;
            spdlog::info("VAECache: registry-unload VAE on {} label='{}'",
                         k.device_str, it->second.label);
            by_key_.erase(it);
        };
        token = reg->register_entry(std::move(re));
    }

    {
        std::unique_lock wl(mu_);
        Entry ent;
        ent.model   = model;
        ent.token   = token;
        ent.label   = label;
        ent.weights = weights;   // pin the SafetensorsFile alive
        by_key_[k]  = std::move(ent);
    }

    return {model, token, device, label};
}

bool VAECache::has_entry(SafetensorsFile* file_ptr, const std::string& prefix,
                          torch::Device device) const
{
    // Match on (file, prefix, device) across any dtype variant.
    const std::string dev = device.str();
    std::shared_lock rl(mu_);
    for (const auto& [k, e] : by_key_) {
        if (k.file == file_ptr && k.prefix == prefix && k.device_str == dev)
            return true;
    }
    return false;
}

void VAECache::drop(SafetensorsFile* file_ptr, const std::string& prefix,
                    torch::Device device)
{
    // Drop every dtype variant of (file, prefix, device).
    const std::string dev = device.str();
    std::vector<VRAMRegistry::Token> toks;
    std::vector<Key> dead;
    {
        std::shared_lock rl(mu_);
        for (const auto& [k, e] : by_key_) {
            if (k.file == file_ptr && k.prefix == prefix && k.device_str == dev) {
                if (e.token != VRAMRegistry::kInvalidToken) toks.push_back(e.token);
                else dead.push_back(k);
            }
        }
    }
    for (auto tok : toks) {
        if (auto* reg = vram_registry_for(device)) reg->unload(tok);
    }
    if (!dead.empty()) {
        std::unique_lock wl(mu_);
        for (const auto& k : dead) by_key_.erase(k);
    }
}

VAECache& global_vae_cache() {
    static VAECache inst;
    return inst;
}

}  // namespace foxburrow
