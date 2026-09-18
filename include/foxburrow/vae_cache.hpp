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
class Weights;
ContentKey sdxl_vae_streamed_key(ContentKey key);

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
    // Get the exact prepared inference-dtype host representation on a device.
    // CPU preparation owns conversion and storage. Execution never rereads a
    // file or captures device weights back to the host. Streamed and resident
    // representations have distinct keys; dtype remains part of both keys.
    LoadedVAE get(const ModelSource& weights,
                  const std::string& prefix,
                  torch::Device device,
                  std::string label,
                  std::optional<c10::ScalarType> dtype_override,
                  std::shared_ptr<const Weights> prepared, bool streamed);

    // Embedded identity comes from the checkpoint payload. `prepared` may
    // alias its VAE bag or own the funded inference-dtype conversion.
    LoadedVAE get_embedded(const std::shared_ptr<const SDXLCheckpoint>& ckpt,
                           torch::Device device,
                           std::string label,
                           std::optional<c10::ScalarType> dtype_override,
                  std::shared_ptr<const Weights> prepared, bool streamed);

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
    // Index only: physical copies and single-flight belong to ModelPool.
    struct Key {
        std::string            identity;   // override: file path; embedded: identity_of(bag)
        std::string            qualifier;  // safetensors prefix OR "embedded"
        std::string            device_str;
        bool                   streamed;
        int                    dtype;      // static_cast<int>(ScalarType)
        bool operator==(const Key& o) const {
            return identity == o.identity && qualifier == o.qualifier
                && device_str == o.device_str && dtype == o.dtype && streamed == o.streamed;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::string>{}(k.identity)
                 ^ (std::hash<std::string>{}(k.qualifier) << 1)
                 ^ (std::hash<std::string>{}(k.device_str) << 2)
                 ^ (std::hash<int>{}(k.dtype) << 3) ^ (std::hash<bool>{}(k.streamed) << 4);
        }
    };

    // (The Cached value type went with the DeviceModuleCache. The module now
    // lives in a DeviceCopy under Model<AutoencoderKL>, and the upstream pins
    // that kept the source alive -- sft_pin / ckpt_pin -- are members of
    // VaeModel, which outlives every device copy hanging off it.)

public:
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
        std::shared_ptr<const Weights> prepared, bool streamed);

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
