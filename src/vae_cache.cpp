#include "foxburrow/vae_cache.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/stage_bus.hpp"       // notify_component_load (loading VAE event)
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/pcie_topology.hpp"   // §7.6.3 GPU → switch resolution
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/weights.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

namespace {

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

    return load_or_get_internal(
        /*identity=*/ weights.get(),
        /*qualifier=*/ prefix,
        device,
        std::move(label),
        vae_dtype,
        /*sft_pin=*/ weights,
        /*ckpt_pin=*/ nullptr,
        [&](AutoencoderKL& model, torch::Device dev, c10::ScalarType dt) {
            return load_state_dict_with_prefix(*model, *weights, prefix, dev, dt);
        });
}

LoadedVAE VAECache::get_embedded(const std::shared_ptr<const SDXLCheckpoint>& ckpt,
                                  torch::Device device,
                                  std::string label,
                                  std::optional<c10::ScalarType> dtype_override)
{
    // Embedded VAE always carries the SDXLCheckpoint's "embedded" qualifier
    // and uses the embedded_dtype_ default (standalone_dtype_ is for
    // override VAE files only).
    const c10::ScalarType vae_dtype = dtype_override.has_value()
        ? *dtype_override
        : embedded_dtype_;
    if (!ckpt || !ckpt->vae.has_value()) {
        throw std::runtime_error(
            "VAECache::get_embedded: SDXLCheckpoint has no embedded VAE "
            "(cached without it under an override; rare-case slow path NYI)");
    }
    const Weights* vae_bag = &ckpt->vae.value();
    return load_or_get_internal(
        /*identity=*/ vae_bag,
        /*qualifier=*/ "embedded",
        device,
        std::move(label),
        vae_dtype,
        /*sft_pin=*/ nullptr,
        /*ckpt_pin=*/ ckpt,
        [vae_bag](AutoencoderKL& model, torch::Device dev, c10::ScalarType dt) {
            return vae_bag->load_into(*model, dev, dt);
        });
}

LoadedVAE VAECache::load_or_get_internal(
    const void* identity,
    const std::string& qualifier,
    torch::Device device,
    std::string label,
    c10::ScalarType vae_dtype,
    std::shared_ptr<SafetensorsFile> sft_pin,
    std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
    const VaeLoadFn& loader)
{
    Key k{identity, qualifier, device.str(), static_cast<int>(vae_dtype)};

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

    // Bound load_locks_ (raw-pointer Key churns a new entry per evict/reload)
    // WITHOUT breaking per-key serialization. On the SUCCESS path the lock is
    // erased inside the by_key_ publish critical section below, so a new
    // entrant's fast path sees either the published entry or this lock —
    // never neither. This guard covers only the throw / early-return paths.
    bool load_published = false;
    struct LoadLockGuard {
        VAECache* self; const Key& key; const bool& published;
        ~LoadLockGuard() {
            if (published) return;   // success path already erased under mu_
            std::unique_lock wl(self->mu_);
            self->load_locks_.erase(key);
        }
    } load_lock_guard{this, k, load_published};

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

    const bool is_standalone = qualifier.empty();
    const bool is_embedded   = (qualifier == "embedded" || qualifier == "first_stage_model.");
    const char* subkind = is_standalone ? "standalone" : (is_embedded ? "embedded" : "?");
    spdlog::info("VAECache: loading VAE on {} subkind={} label='{}'",
                 device.str(), subkind, label);
    ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or(std::string(label)));
    spdlog::info("VAECache: dtype={} for label='{}' subkind={}",
                 vae_dtype == c10::kFloat ? "fp32"
                   : vae_dtype == c10::kHalf ? "fp16" : "bf16",
                 label, subkind);

    AutoencoderKL model(/*include_encoder=*/true);
    // Bracket the load with the caching allocator's per-process allocated_bytes
    // counter (NOT cudaMemGetInfo, which is system-wide and races other procs).
    // allocated_bytes RISES as the load hands tensors to the module, so the
    // delta is after − before. Floor it with the exact storage footprint so a
    // pool that already had free blocks (delta < real weights) can't undercount.
    const auto t0_load = std::chrono::steady_clock::now();
    const auto before = allocated_bytes_on(device);
    allocate_storage_on(*model, device, vae_dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    auto stats = loader(model, device, vae_dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    const auto after = allocated_bytes_on(device);

    const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
    const std::size_t module_bytes = resident_module_bytes(*model, device);
    const std::size_t measured     = std::max(delta_bytes, module_bytes);

    // §7.6.4 bandwidth-ledger feed — the VAE's H2D load is a real upstream-PCIe
    // throughput sample, exactly like the UNet/CLIP loads (component_manager).
    // Closes the "only 3 components feed the ledger" gap so VAE-card switches
    // calibrate the link too. Fed under the broker lock (add_switch_sample).
    if (device.is_cuda() && measured > 0) {
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0_load).count();
        if (load_ms > 0.5) {   // ignore sub-ms loads (timer noise dominates)
            const int sw = PcieTopology::instance().switch_of(device.index());
            broker_instance().add_switch_sample(
                sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
        }
    }

    spdlog::info("  [VAECache] loaded {} params, {} buffers ({:.1f} MiB on {}) "
                 "missing={} mismatched={}",
                 stats.params_loaded, stats.buffers_loaded,
                 measured / (1024.0 * 1024.0),
                 device.str(), stats.missing.size(), stats.shape_mismatches.size());

    VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    if (auto* reg = vram_registry_for(device)) {
        VRAMRegistry::Entry re;
        re.family  = "vae";
        re.subkind = subkind;
        re.label   = label;
        re.bytes   = measured;
        // §7.6.2 stamp the EMBEDDED VAE's content payload (from the bound checkpoint)
        // so a resident embedded VAE is cross-checkpoint content-creditable by the
        // scheduler. The standalone-override VAE (sft_pin set, ckpt_pin null) is
        // already shared by file pointer across checkpoints, so it is left unstamped.
        if (ckpt_pin && ckpt_pin->vae_payload.valid()) re.payload = ckpt_pin->vae_payload;
        re.unload  = [this, k, device]() -> bool {
            // Returns true iff physically freed; false iff a live caller still holds it
            // (the registry then KEEPS the entry tracked — #1/#2). Registry-driven
            // eviction. Drop our map entry so the AutoencoderKL
            // holder releases the cache's reference. If a caller still holds a
            // live copy (an in-flight decode), the module's tensors survive
            // until that copy is released — Honest-Ledger step-2 verified-freed
            // eviction already credits this correctly (it measures the real
            // `live` delta, so a no-op free contributes 0 and the loop moves
            // on). Then ACTUALLY return the freed blocks to the driver: the
            // original code's comment claimed an empty_cache but never made the
            // call, so `pool` (reserved_bytes — the step-1 admission
            // denominator) never shrank and the freed VAE didn't widen
            // available(). Fixed here.
            {
                std::unique_lock wl(mu_);
                auto it = by_key_.find(k);
                // audit: slot not yet published (register_entry runs before the by_key_ insert below) —
                // the model IS still resident, so DECLINE; returning true here orphaned the
                // about-to-be-inserted entry's token (under-count + un-evictable). (The "still shared"
                // case below already declines for the same keep-it-resident reason.)
                if (it == by_key_.end()) return false;
                // Recheck under the lock: if a live caller adopted this module
                // after the registry picked it as a victim (TOCTOU between the
                // candidate-collection and this hook firing), DON'T erase — the
                // module's tensors stay physically resident held by the live
                // copy, so leaving the cache entry lets the next get() hit the
                // still-resident module instead of reloading a second copy over
                // PCIe. The verified-freed eviction loop credits 0 bytes for
                // this no-op free, so the registry just moves on.
                if (it->second.model.ptr().use_count() > 1) return false;  // still shared — keep
                spdlog::info("VAECache: registry-unload VAE on {} label='{}'",
                             k.device_str, it->second.label);
                by_key_.erase(it);
            }
            if (device.is_cuda()) {
                c10::cuda::CUDAGuard g(device);
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
            return true;
        };
        token = reg->register_entry(std::move(re));
    }

    {
        std::unique_lock wl(mu_);
        Entry ent;
        ent.model   = model;
        ent.token   = token;
        ent.label   = label;
        ent.sft_pin  = std::move(sft_pin);
        ent.ckpt_pin = std::move(ckpt_pin);
        by_key_[k]  = std::move(ent);
        // Erase the load lock atomically with the publish: a new entrant's
        // fast path now sees by_key_[k] and never re-creates the lock.
        load_locks_.erase(k);
    }
    load_published = true;

    return {model, token, device, label};
}

bool VAECache::has_entry(const void* identity, const std::string& qualifier,
                          torch::Device device) const
{
    // Match on (identity, qualifier, device) across any dtype variant.
    const std::string dev = device.str();
    std::shared_lock rl(mu_);
    for (const auto& [k, e] : by_key_) {
        if (k.identity == identity && k.qualifier == qualifier && k.device_str == dev)
            return true;
    }
    return false;
}

void VAECache::drop(const void* identity, const std::string& qualifier,
                    torch::Device device)
{
    // Drop every dtype variant of (identity, qualifier, device).
    const std::string dev = device.str();
    std::vector<VRAMRegistry::Token> toks;
    std::vector<Key> dead;
    {
        std::shared_lock rl(mu_);
        for (const auto& [k, e] : by_key_) {
            if (k.identity == identity && k.qualifier == qualifier && k.device_str == dev) {
                // The authoritative use_count recheck happens INSIDE the
                // registry-unload hook, under the same mu_ lock that erases the
                // entry — that closes the TOCTOU window for both this drop()
                // path and registry-driven eviction. Don't pre-check here under
                // the shared lock (that window can race a concurrent get() that
                // adopts the module after the check). Just route every matching
                // entry to its unload hook (or erase directly if it has no
                // token), and let the hook decide atomically whether to erase.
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
    // emptyCache so the freed VAE actually returns to the driver and `pool`
    // (the admission denominator) shrinks. Skipped when nothing was dropped.
    if (!toks.empty() || !dead.empty()) {
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
    }
}

VAECache& global_vae_cache() {
    static VAECache inst;
    return inst;
}

}  // namespace foxburrow
