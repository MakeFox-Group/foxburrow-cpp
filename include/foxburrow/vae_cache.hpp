#pragma once

// VAECache — global, per-(file, prefix, device) cache of loaded AutoencoderKL
// modules. Centralises VAE residency so that:
//
//   • Multiple SDXL checkpoints using the SAME override VAE (e.g.
//     sdxl-vae-fp16-fix) only load it ONCE per device, not once per
//     checkpoint.
//   • Cross-GPU VAE handoff is trivial — request the VAE on any target
//     device and the cache loads it there if not already resident.
//   • VRAMRegistry sees every loaded VAE as a first-class entry with
//     measured bytes, last_used, access_count, score.
//
// Every load registers with the per-device VRAMRegistry (looked up via the
// global table) so the registry's LRU eviction can drop the VAE when
// memory pressure rises. The unload hook clears the cache entry.

#include "foxburrow/device_module_cache.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vram_registry.hpp"

#include "foxburrow/state_dict_loader.hpp"   // LoadStats

#include <torch/torch.h>

#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct SDXLCheckpoint;

// A handle to a loaded VAE. Both fields are valid for the lifetime of the
// returned struct; the underlying AutoencoderKL is held by the cache (the
// torch::nn module is internally reference-counted, so passing this around
// is cheap).
struct LoadedVAE {
    AutoencoderKL          model{nullptr};
    VRAMRegistry::Token    token = VRAMRegistry::kInvalidToken;
    torch::Device          device{torch::kCPU};
    std::string            label;   // operator-friendly id (file stem)
};

class VAECache {
public:
    // Get-or-load the VAE encoded under `prefix` in `weights`, on `device`.
    // `prefix == ""` is the standalone-file convention (encoder.*, decoder.*);
    // `prefix == "first_stage_model."` is the embedded-in-SDXL convention.
    // `label` is the human-readable id shown in /vram (typically the
    // checkpoint short-name for embedded, the override file stem otherwise).
    //
    // Threadsafe. Repeated calls with the same (weights_ptr, prefix, device)
    // return the same module without reloading; the registry's last_used is
    // touched on every hit.
    // `dtype_override` (nullopt = use configured default for the prefix)
    // selects the compute dtype; cache entries are keyed by dtype so
    // fp16/fp32/bf16 variants of the same VAE coexist.
    LoadedVAE get(const std::shared_ptr<SafetensorsFile>& weights,
                  const std::string& prefix,
                  torch::Device device,
                  std::string label,
                  std::optional<c10::ScalarType> dtype_override = std::nullopt);

    // Embedded-VAE flavor: the VAE Weights bag lives inside a cached
    // SDXLCheckpoint (when no standalone override is in play). Shares the
    // same underlying cache (keyed by opaque identity = address of the
    // checkpoint's Weights bag) so cross-GPU dispatch, hires-fix, and the
    // ComponentManager paths all hit a single entry per device per dtype.
    // Pinning the shared_ptr<const SDXLCheckpoint> in the cache entry keeps
    // the Weights bag alive even if the dispatcher's Cache<SDXLCheckpoint>
    // evicts the source checkpoint while this VAE is still resident.
    LoadedVAE get_embedded(const std::shared_ptr<const SDXLCheckpoint>& ckpt,
                           torch::Device device,
                           std::string label,
                           std::optional<c10::ScalarType> dtype_override = std::nullopt);

    // Force-drop a specific entry (used by the registry's unload hook when
    // it evicts). The opaque-identity overload covers both the
    // SafetensorsFile (qualifier == prefix) and SDXLCheckpoint embedded
    // (qualifier == "embedded") flavors.
    void drop(const void* identity, const std::string& qualifier,
              torch::Device device);
    void drop(SafetensorsFile* file_ptr, const std::string& prefix,
              torch::Device device) {
        drop(static_cast<const void*>(file_ptr), prefix, device);
    }

    // Cheap query: is the (identity, qualifier, device) entry currently
    // loaded? The cross-GPU VAE handoff picker uses this to prefer aux
    // devices that already have the requested VAE resident — saving the
    // 320 MiB load that would otherwise hit PCIe.
    bool has_entry(const void* identity, const std::string& qualifier,
                   torch::Device device) const;
    bool has_entry(SafetensorsFile* file_ptr, const std::string& prefix,
                   torch::Device device) const {
        return has_entry(static_cast<const void*>(file_ptr), prefix, device);
    }

    // Configure the compute dtype for loaded VAEs. `standalone` applies
    // to override VAE files (prefix == ""), `embedded` to the SDXL
    // checkpoint's bundled VAE (prefix != ""). Set once at startup from
    // [vae] standalone_dtype / embedded_dtype. Defaults preserve the
    // historical all-fp32 behavior until configured.
    void set_dtypes(c10::ScalarType standalone, c10::ScalarType embedded) {
        standalone_dtype_ = standalone;
        embedded_dtype_   = embedded;
    }

private:
    // Cache key — keyed by (identity, qualifier, device, dtype) so fp16/fp32/
    // bf16 variants of the same VAE coexist. `==`/hash are EXACTLY the
    // pre-template definitions (identity void* + qualifier + device_str + dtype);
    // a keying change risks a double-load (PCIe ~320 MiB) or serving the
    // wrong-dtype/wrong-identity VAE.
    struct Key {
        const void*            identity;   // SafetensorsFile* OR &SDXLCheckpoint::vae
        std::string            qualifier;  // safetensors prefix OR "embedded"
        std::string            device_str;
        int                    dtype;      // static_cast<int>(ScalarType)
        bool operator==(const Key& o) const {
            return identity == o.identity && qualifier == o.qualifier
                && device_str == o.device_str && dtype == o.dtype;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<const void*>{}(k.identity)
                 ^ (std::hash<std::string>{}(k.qualifier) << 1)
                 ^ (std::hash<std::string>{}(k.device_str) << 2)
                 ^ (std::hash<int>{}(k.dtype) << 3);
        }
    };

    // The cached Value the DeviceModuleCache holds (one shared_ptr<Cached> per
    // key). Callers take a COPY of `model` (an internally-refcounted torch
    // module) out of this, so the template's outer-shared_ptr use_count stays 1
    // and an in_use predicate over model.ptr().use_count() drives the keep
    // decision — see get()/get_embedded() in the .cpp.
    struct Cached {
        AutoencoderKL model{nullptr};
        std::string   label;
        // Pin the upstream identity owner so it can't be deallocated while we
        // hold its raw pointer in the key. Exactly one is set, by overload.
        std::shared_ptr<SafetensorsFile>      sft_pin;
        std::shared_ptr<const SDXLCheckpoint> ckpt_pin;
    };

    using VaeLoadFn = std::function<LoadStats(AutoencoderKL&,
                                              torch::Device,
                                              c10::ScalarType)>;

    // Unified get-or-load. Both public overloads route here; the loader
    // closure encapsulates which source (SafetensorsFile vs Weights bag)
    // the caller is loading from.
    LoadedVAE load_or_get_internal(
        const void* identity,
        const std::string& qualifier,
        torch::Device device,
        std::string label,
        c10::ScalarType vae_dtype,
        std::shared_ptr<SafetensorsFile> sft_pin,
        std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
        const VaeLoadFn& loader);

    c10::ScalarType standalone_dtype_ = c10::kFloat;
    c10::ScalarType embedded_dtype_   = c10::kFloat;

    // GPU-resident load/register/evict bookkeeping (single-flight + register-
    // before-publish DECLINE + in-flight-keep). Struct Key ⇒ pass KeyHash as the
    // template's hasher.
    DeviceModuleCache<Key, Cached, KeyHash> cache_;
};

VAECache& global_vae_cache();

}  // namespace foxburrow
