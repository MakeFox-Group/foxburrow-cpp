#pragma once

// VAECache — global, per-(file, prefix, device) cache of loaded AutoencoderKL
// modules. Centralises VAE residency so that:
//
//   • Multiple SDXL checkpoints using the SAME override VAE (e.g.
//     sdxl-vae-fp16-fix) only load it ONCE per device, not once per
//     checkpoint.
//   • Cross-GPU VAE handoff is trivial — request the VAE on any target
//     device and the cache loads it there if not already resident.
//   • GpuLedger sees every loaded VAE as a first-class entry with
//     measured bytes, last_used, access_count, score.
//
// Every load registers with the per-device GpuLedger (looked up via the
// global table) so the registry's LRU eviction can drop the VAE when
// memory pressure rises. The unload hook clears the cache entry.

#include "foxburrow/residency.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/vae.hpp"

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

ComponentPayloadHash vae_residency_payload(const ComponentPayloadHash& weights,
    const std::string& qualifier, c10::ScalarType dtype);

// A handle to a loaded VAE. Both fields are valid for the lifetime of the
// returned struct; the underlying AutoencoderKL is held by the cache (the
// torch::nn module is internally reference-counted, so passing this around
// is cheap).
struct LoadedVAE {
    AutoencoderKL          model{nullptr};
    TenantId    token = kNoTenant;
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
    // `weights` is a ModelSource: a PATH plus header, never bytes. The loader
    // reads the file transiently on a cold load and drops it. Identity is the
    // path, so the same override VAE asked for by fifty checkpoints across a
    // thousand jobs is ONE entry per (device, dtype) -- pointer identity on a
    // per-job SafetensorsFile never matched itself, and each miss pinned another
    // full copy of the file in RAM (fifty resident copies of one 161 MiB VAE).
    LoadedVAE get(const ModelSource& weights,
                  const std::string& prefix,
                  torch::Device device,
                  std::string label,
                  std::optional<c10::ScalarType> dtype_override = std::nullopt);

    // Embedded-VAE flavor: the VAE Weights bag lives inside a cached
    // SDXLCheckpoint (when no standalone override is in play). Shares the
    // same underlying cache (keyed by opaque identity = address of the
    // checkpoint's Weights bag) so cross-GPU dispatch, hires-fix, and the
    // SdxlComponentOwner paths all hit a single entry per device per dtype.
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
    void drop(const std::string& identity, const std::string& qualifier,
              torch::Device device);
    void drop(const ModelSource& file, const std::string& prefix,
              torch::Device device) {
        drop(identity_of(file), prefix, device);
    }
    // Embedded flavour: identity is the checkpoint's VAE bag address, spelled
    // as a string so both flavours share one key type. Stable for the life of
    // the cached SDXLCheckpoint, which the entry pins.
    static std::string identity_of(const void* embedded_bag) {
        return "embedded@" + std::to_string(reinterpret_cast<std::uintptr_t>(embedded_bag));
    }
    static std::string identity_of(const ModelSource& file) {
        return file.path().string();
    }

    // Cheap query: is the (identity, qualifier, device) entry currently
    // loaded? The cross-GPU VAE handoff picker uses this to prefer aux
    // devices that already have the requested VAE resident — saving the
    // 320 MiB load that would otherwise hit PCIe.
    bool has_entry(const std::string& identity, const std::string& qualifier,
                   torch::Device device) const;
    bool has_entry(const ModelSource& file, const std::string& prefix,
                   torch::Device device) const {
        return has_entry(identity_of(file), prefix, device);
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
    c10::ScalarType effective_dtype(bool standalone,
        std::optional<c10::ScalarType> override_dtype = std::nullopt) const {
        return override_dtype.value_or(standalone ? standalone_dtype_ : embedded_dtype_);
    }

private:
    // Cache key — keyed by (identity, qualifier, device, dtype) so fp16/fp32/
    // bf16 variants of the same VAE coexist. `==`/hash are EXACTLY the
    // pre-template definitions (identity void* + qualifier + device_str + dtype);
    // a keying change risks a double-load (PCIe ~320 MiB) or serving the
    // wrong-dtype/wrong-identity VAE.
    struct Key {
        std::string            identity;   // override: file path; embedded: identity_of(bag)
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
            return std::hash<std::string>{}(k.identity)
                 ^ (std::hash<std::string>{}(k.qualifier) << 1)
                 ^ (std::hash<std::string>{}(k.device_str) << 2)
                 ^ (std::hash<int>{}(k.dtype) << 3);
        }
    };

    // (The Cached value type went with the DeviceModuleCache. The module now
    // lives in a DeviceCopy under Model<AutoencoderKL>, and the upstream pins
    // that kept the source alive -- sft_pin / ckpt_pin -- are members of
    // VaeModel, which outlives every device copy hanging off it.)

public:
    using VaeLoadFn = std::function<LoadStats(AutoencoderKL&,
                                              torch::Device,
                                              c10::ScalarType)>;

    // Unified get-or-load. Both public overloads route here; the loader
    // closure encapsulates which source (SafetensorsFile vs Weights bag)
    // the caller is loading from.
    LoadedVAE load_or_get_internal(
        const std::string& identity,
        const std::string& qualifier,
        torch::Device device,
        std::string label,
        c10::ScalarType vae_dtype,
        // Captured content source for the override flavour.
        // Empty for embedded. Nothing is pinned by this.
        const ModelSource& source,
        std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
        const VaeLoadFn& loader);

    c10::ScalarType standalone_dtype_ = c10::kFloat;
    c10::ScalarType embedded_dtype_   = c10::kFloat;

    // Residency and single-flight belong to ModelPool + Model<AutoencoderKL>.
    // What remains here is an INDEX, not a second store: has_entry() and drop()
    // are addressed by the caller's pointer identity (the SafetensorsFile it
    // holds, or the checkpoint's Weights bag) and a ContentKey cannot be derived
    // from a bare pointer -- only from the pin that owns it, which those callers
    // do not pass. This maps one to the other. It holds keys, never modules.
    mutable std::shared_mutex                        meta_mu_;
    std::unordered_map<Key, ContentKey, KeyHash>     key_index_;
};

VAECache& global_vae_cache();

}  // namespace foxburrow
