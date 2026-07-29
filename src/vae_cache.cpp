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

    const bool is_standalone = qualifier.empty();
    const bool is_embedded   = (qualifier == "embedded" || qualifier == "first_stage_model.");
    const char* subkind = is_standalone ? "standalone" : (is_embedded ? "embedded" : "?");

    // Registry-entry identity/accounting. bytes + the unload hook are filled in
    // by DeviceModuleCache::get(); we only stamp family/subkind/label/payload.
    auto meta = [&]() -> VRAMRegistry::Entry {
        VRAMRegistry::Entry re;
        re.family  = "vae";
        re.subkind = subkind;
        re.label   = label;
        // §7.6.2 content-residency identity, stamped for BOTH forms.
        //
        // The embedded VAE takes the bound checkpoint's payload. The standalone
        // OVERRIDE used to be left deliberately unstamped, on the reasoning that
        // it is already shared by file pointer inside this cache -- which is true
        // of the CACHE and false of everything downstream. The registry entry
        // carries the REQUESTING CHECKPOINT'S label, so with no payload the
        // eviction planner sees a same-model component of that one checkpoint and
        // drops it as collateral on every pipeline shed. Measured in production:
        // 1384 loads / 218 GiB in 110 minutes, for one 161 MiB file that never
        // changes, appearing under 40+ labels.
        //
        // Stamping it from the FILE makes it what it actually is -- one shared
        // object -- so the planner can content-credit it across checkpoints and
        // /vram reports it as shared instead of as N separate models. The
        // size+mtime fingerprint is the same convention component_id.hpp
        // documents for the Z-Image / Flux2 VAEs, so keys minted here match
        // those.
        if (ckpt_pin && ckpt_pin->vae_payload.valid()) {
            re.payload = ckpt_pin->vae_payload;
        } else if (sft_pin && !sft_pin->path().empty()) {
            re.payload = payload_hash_of(content_tag(sft_pin->path()) + ":vae");
        }
        return re;
    };

    // The loader runs OUT OF the template's per-key load lock. It builds the
    // AutoencoderKL, allocates storage on `device`, loads the weights, and feeds
    // the §7.6.4 bandwidth ledger. `footprint` is the exact resident weight
    // floor the template floors its measured allocator delta with — identical to
    // the pre-template `std::max(delta_bytes, module_bytes)`.
    auto load = [&](torch::Device dev, std::size_t& footprint)
        -> std::shared_ptr<Cached>
    {
        spdlog::info("VAECache: loading VAE on {} subkind={} label='{}'",
                     dev.str(), subkind, label);
        ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or(std::string(label)));
        spdlog::info("VAECache: dtype={} for label='{}' subkind={}",
                     vae_dtype == c10::kFloat ? "fp32"
                       : vae_dtype == c10::kHalf ? "fp16" : "bf16",
                     label, subkind);

        AutoencoderKL model(/*include_encoder=*/true);
        // Bracket the load with the caching allocator's per-process
        // allocated_bytes counter (NOT cudaMemGetInfo, which is system-wide and
        // races other procs). allocated_bytes RISES as the load hands tensors to
        // the module, so the delta is after − before. Floor it with the exact
        // storage footprint so a pool that already had free blocks (delta < real
        // weights) can't undercount. The template ALSO measures the delta and
        // floors with `footprint`; we measure here only to feed the broker the
        // same `measured` the registry will record.
        const auto t0_load = std::chrono::steady_clock::now();
        const auto before = allocated_bytes_on(dev);
        allocate_storage_on(*model, dev, vae_dtype);
        if (dev.is_cuda()) {
            c10::cuda::CUDAGuard g(dev);
            torch::cuda::synchronize(dev.index());
        }
        auto stats = loader(model, dev, vae_dtype);
        if (dev.is_cuda()) {
            c10::cuda::CUDAGuard g(dev);
            torch::cuda::synchronize(dev.index());
        }
        const auto after = allocated_bytes_on(dev);

        const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
        const std::size_t module_bytes = resident_module_bytes(*model, dev);
        const std::size_t measured     = std::max(delta_bytes, module_bytes);
        footprint = module_bytes;   // template floors its own delta with this

        // §7.6.4 bandwidth-ledger feed — the VAE's H2D load is a real upstream-
        // PCIe throughput sample, exactly like the UNet/CLIP loads
        // (component_manager). Closes the "only 3 components feed the ledger" gap
        // so VAE-card switches calibrate the link too. Fed under the broker lock.
        if (dev.is_cuda() && measured > 0) {
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0_load).count();
            if (load_ms > 0.5) {   // ignore sub-ms loads (timer noise dominates)
                const int sw = PcieTopology::instance().switch_of(dev.index());
                broker_instance().add_switch_sample(
                    sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
            }
        }

        spdlog::info("  [VAECache] loaded {} params, {} buffers ({:.1f} MiB on {}) "
                     "missing={} mismatched={}",
                     stats.params_loaded, stats.buffers_loaded,
                     measured / (1024.0 * 1024.0),
                     dev.str(), stats.missing.size(), stats.shape_mismatches.size());

        auto cached = std::make_shared<Cached>();
        cached->model    = model;
        cached->label    = label;
        cached->sft_pin  = sft_pin;
        cached->ckpt_pin = ckpt_pin;
        return cached;
    };

    // In-flight-keep: VAE callers retain only the INNER torch module
    // (AutoencoderKL, internally refcounted) out of the cached Value, so the
    // template's outer shared_ptr<Cached> is always unique. Drive the
    // still-shared DECLINE off the inner module's refcount instead — BYTE-
    // IDENTICAL to the pre-template `it->second.model.ptr().use_count() > 1`
    // keep. If a live caller adopted this module after the registry picked it as
    // a victim (TOCTOU), the hook leaves the entry so the next get() hits the
    // still-resident module instead of reloading a second copy over PCIe.
    auto in_use = [](const Cached& c) {
        return c.model.ptr().use_count() > 1;
    };

    std::shared_ptr<Cached> cached = cache_.get(k, device, meta, load, in_use);
    VRAMRegistry::Token token = cache_.token_of(k);
    return {cached->model, token, device, cached->label};
}

bool VAECache::has_entry(const void* identity, const std::string& qualifier,
                          torch::Device device) const
{
    // Match on (identity, qualifier, device) across any dtype variant.
    const std::string dev = device.str();
    return cache_.has_matching([&](const Key& k) {
        return k.identity == identity && k.qualifier == qualifier
            && k.device_str == dev;
    });
}

void VAECache::drop(const void* identity, const std::string& qualifier,
                    torch::Device device)
{
    // Drop every dtype variant of (identity, qualifier, device). The
    // authoritative in-flight recheck happens INSIDE the template's registry-
    // unload hook, under the same mu_ that erases the entry — that closes the
    // TOCTOU window for both this drop() path and registry-driven eviction.
    // Don't pre-check here (that window can race a concurrent get() that adopts
    // the module after the check). Just route every matching tokened entry to
    // its unload hook, erase tokenless ones directly, and let the hook decide
    // atomically whether to erase.
    const std::string dev = device.str();
    std::vector<VRAMRegistry::Token> toks;
    std::vector<Key> dead;
    cache_.collect_matching(
        [&](const Key& k) {
            return k.identity == identity && k.qualifier == qualifier
                && k.device_str == dev;
        },
        toks, dead);

    for (auto tok : toks) {
        if (auto* reg = vram_registry_for(device)) reg->unload(tok);
    }
    if (!dead.empty()) cache_.erase_keys(dead);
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
