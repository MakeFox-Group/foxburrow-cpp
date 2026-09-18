#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache for the drop path

#include "foxburrow/dtype.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/stage_bus.hpp"       // notify_component_load (loading VAE event)
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/module_load.hpp"     // allocate_storage_on
#include "foxburrow/pcie_topology.hpp"   // §7.6.3 GPU → switch resolution
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/shape_module_construction.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

ComponentPayloadHash vae_residency_payload(const ComponentPayloadHash& weights,
    const std::string& qualifier, c10::ScalarType dtype) {
    if (!weights.valid()) return {};
    return payload_hash_of(weights.digest.hex() + ":" + qualifier + ":" +
                           std::to_string(static_cast<int>(dtype)));
}


ContentKey sdxl_vae_streamed_key(ContentKey key) {
    key.hash = payload_hash_of(key.hash.digest.hex() + ":vae-streamed");
    return key;
}

LoadedVAE VAECache::get(const ModelSource& weights,
                        const std::string& prefix,
                        torch::Device device,
                        std::string label,
                        std::optional<c10::ScalarType> dtype_override,
                        std::shared_ptr<const Weights> prepared, bool streamed)
{
    // Resolve the compute dtype: per-request override wins, else the
    // configured default for this prefix (standalone vs embedded).
    const c10::ScalarType vae_dtype = effective_dtype(prefix.empty(), dtype_override);

    return load_or_get_internal(
        /*identity=*/ identity_of(weights),
        /*qualifier=*/ prefix,
        device,
        std::move(label),
        vae_dtype,
        /*source=*/ weights,
        /*ckpt_pin=*/ nullptr,
        std::move(prepared), streamed);
}

LoadedVAE VAECache::get_embedded(const std::shared_ptr<const SDXLCheckpoint>& ckpt,
                                  torch::Device device,
                                  std::string label,
                                  std::optional<c10::ScalarType> dtype_override,
                        std::shared_ptr<const Weights> prepared, bool streamed)
{
    // Embedded VAE always carries the SDXLCheckpoint's "embedded" qualifier
    // and uses the embedded_dtype_ default (standalone_dtype_ is for
    // override VAE files only).
    const c10::ScalarType vae_dtype = effective_dtype(false, dtype_override);
    if (!ckpt || !ckpt->vae) {
        throw std::runtime_error(
            "VAECache::get_embedded: SDXLCheckpoint has no embedded VAE "
            "(cached without it under an override; rare-case slow path NYI)");
    }
    const Weights* vae_bag = ckpt->vae.get();
    return load_or_get_internal(
        /*identity=*/ identity_of(vae_bag),
        /*qualifier=*/ "embedded",
        device,
        std::move(label),
        vae_dtype,
        /*source=*/ {},
        /*ckpt_pin=*/ ckpt,
        std::move(prepared), streamed);
}

// The VAE master. One per (identity, qualifier, dtype); the per-card
// AutoencoderKL is a DeviceCopy underneath it.
//
// DTYPE IS IN THE KEY, deliberately, and this is the one place the "quantization
// does not change the identity" rule is bent. That rule is about a per-CARD fork
// of one master (fp8 on Ada, bf16 on Ampere), which DeviceCopy handles. Here the
// dtype is a per-REQUEST choice -- [vae] standalone_dtype/embedded_dtype, and a
// per-call override -- and the pre-existing contract is that fp16/bf16/fp32
// variants of one file COEXIST (vae_cache.hpp:60-62). Folding dtype into the key
// preserves that exactly; dropping it would silently hand back whichever
// materialisation loaded first.
class VaeModel final : public Model<AutoencoderKL> {
public:
    VaeModel(ContentKey key, std::string label, c10::ScalarType dtype,
             const char* subkind, std::shared_ptr<const Weights> prepared, bool streamed)
        : Model<AutoencoderKL>(std::move(key)), label_(std::move(label)),
          dtype_(dtype),
          subkind_(subkind), streamed_(streamed) {
        if (!prepared) throw std::logic_error("VAE requires its committed prepared host representation");
        this->set_master(std::move(prepared));
    }

    [[nodiscard]] bool streamed() const noexcept override { return streamed_; }
    std::size_t host_bytes() const noexcept override {
        const auto m = this->master();
        return m ? m->bytes() : 0;
    }
    const std::string& label() const noexcept { return label_; }
    c10::ScalarType    dtype() const noexcept { return dtype_; }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(alloc_owner_ref());
        const torch::Device dev = g.device();
        // `label_` is fixed when the cache ENTRY is constructed, so for a
        // SHARED standalone VAE it names whichever checkpoint first
        // materialised it — not the pipeline loading it now. That read as a
        // wrong-model bug during the 2026-08-29 lactose NaN hunt: the line
        // said label='novaFurryXL_V120' while the live pipeline was
        // yiffInHell_VANTABLACK, and an investigator had to prove it was
        // harmless before moving on. Say which it is instead of implying
        // ownership.
        if (std::string_view(subkind_) == "standalone")
            spdlog::info("VAE: loading on {} subkind={} shared entry "
                         "(first materialised by '{}'; NOT the current "
                         "pipeline's checkpoint)",
                         dev.str(), subkind_, label_);
        else
            spdlog::info("VAE: loading on {} subkind={} label='{}'",
                         dev.str(), subkind_, label_);
        // label_ DIRECTLY: a LOAD row names the component being loaded, never the stage's model
        // override (which the gpu_runner sets to the job's gen model at stage start — so
        // stage_model_or(label_) here labeled LOAD_VAE rows with the checkpoint, or with whatever
        // a previous override left behind).
        ComponentLoadScope load_scope(StageKind::LOAD_VAE, label_);

        torch::NoGradGuard no_grad;
        std::shared_ptr<AutoencoderKL> model;
        { ShapeModuleConstructionScope shape; model = std::make_shared<AutoencoderKL>(true); }
        const auto t0_load = std::chrono::steady_clock::now();
        const auto host = this->master();
        const auto tenant = component_tenant(label_, subkind_) +
            (streamed_ ? ":streamed:" + key().hash.digest.hex() : "");
        if (streamed_) {
            const auto bind = [&](auto entries) {
                for (const auto& entry : entries) {
                    const auto& target = entry.value();
                    const auto* source = host->get(entry.key());
                    if (!source || source->sizes() != target.sizes() || source->scalar_type() != dtype_)
                        throw std::logic_error("VAE prepared streaming tensor differs: " + entry.key());
                    bind_inference_tensor(target, at::empty_strided(source->sizes(), source->strides(),
                        source->options().device(at::kMeta)));
                }
            };
            bind((*model)->named_parameters(true)); bind((*model)->named_buffers(true));
            (*model)->stream_host = host;
            (*model)->stream_tenant = tenant;
        } else load_module_from_weights(*model, *host, dev, dtype_, "VAE", tenant);
        (*model)->execution_device = dev;
        (*model)->eval();
        const std::size_t measured = resident_module_bytes(**model, dev);

        // 7.6.4 bandwidth-ledger feed -- the VAE's H2D load is a real upstream
        // PCIe sample, exactly like the UNet/CLIP loads. Preserved verbatim.
        if (dev.is_cuda() && measured > 0) {
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0_load).count();
            if (load_ms > 0.5) {
                const int sw = PcieTopology::instance().switch_of(dev.index());
                broker_instance().add_switch_sample(
                    sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
            }
        }
        spdlog::info("  [VAE] ready {:.1f} MiB on {} streamed={}",
            measured / (1024.0 * 1024.0), dev.str(), streamed_);
        DeviceCopy copy(model, measured, streamed_ ? DeviceCopy::Form::Streamed : DeviceCopy::Form::Full,
            streamed_ ? host->bytes() : measured);
        (*model)->mutation_mu = copy.mutation_mu_ptr();
        publish_writer_fence((*model)->mutation_mu, dev);
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family  = "vae";
            re.subkind = subkind_;
            re.label   = label_;
            re.bytes   = measured;
            re.payload = key().hash;
            re.tenant = tenant;
            // KEEP-BIAS for the standalone override VAE, from [type-sdxl-vae].
            //
            // It is a FLEET CONSTANT: one ~161 MiB sdxl-vae-fp16-fix that [vae]
            // sdxl forces for every checkpoint. It is also the smallest and
            // cheapest-to-reload resident (~41 ms), so a planner ranking by
            // bytes-freed-per-reload-cost picks it FIRST — measured on Glucose
            // at 108 reloads across 125 jobs, and in prod at 1384 loads / 218
            // GiB of the same file in 110 minutes. Evicting the single most
            // shared object on the card is exactly backwards; >1.0 lengthens
            // its effective lifetime so it is reached LAST.
            //
            // Only the standalone form gets this. The embedded VAE is one
            // checkpoint's own component and should age normally, but both
            // share the "sdxl-vae" ModelType, so the subkind is what selects.
            re.evict_priority =
                (std::string_view(subkind_) == "standalone")
                    ? ModelCache::system().policy_for(key().type()).evict_priority
                    : 1.0;
            // DECLINE on the INNER module's refcount, not the outer handle.
            // VAE callers retain only the AutoencoderKL holder out of the copy,
            // so the outer shared_ptr is always unique and the generic
            // "use_count() <= 1 on the wrapper" test used by the upscaler and
            // bgremover ports would free a module still in use mid-decode.
            // weak_from_this(), not `this` — the pool can now reap a master, so a
            // raw capture would leave this hook calling into freed memory.
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload = [wself, idx = g.cuda_index()]() -> bool {
                const auto self = wself.lock();
                return !self || self->drop_copy_idx(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        return copy;
    }

private:
    std::string                           label_;
    c10::ScalarType                       dtype_;
    const char*                           subkind_;
    bool streamed_;
};

LoadedVAE VAECache::load_or_get_internal(
    const std::string& identity,
    const std::string& qualifier,
    torch::Device device,
    std::string label,
    c10::ScalarType vae_dtype,
    const ModelSource& source,
    std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
    std::shared_ptr<const Weights> prepared, bool streamed)
{
    Key k{identity, qualifier, device.str(), streamed, static_cast<int>(vae_dtype)};

    const bool is_standalone = qualifier.empty();
    const bool is_embedded   = (qualifier == "embedded" || qualifier == "first_stage_model.");
    const char* subkind = is_standalone ? "standalone" : (is_embedded ? "embedded" : "?");

    // Identity is the FILE (or the checkpoint's VAE payload), qualified by
    // subkind and dtype -- never the requesting checkpoint's label. That is what
    // makes one shared sdxl-vae-fp16-fix.safetensors ONE master instead of one
    // per checkpoint that asks for it.
    ComponentPayloadHash payload;
    if (ckpt_pin && ckpt_pin->vae_payload.valid()) {
        payload = ckpt_pin->vae_payload;
    } else if (ckpt_pin && ckpt_pin->vae) {
        payload = component_payload(*ckpt_pin->vae);
    } else if (!source.empty()) {
        payload = payload_hash_of(source.content_tag() + ":vae");
    } else {
        throw std::invalid_argument("VAE cache requires verified content identity");
    }
    ContentKey ckey;
    ckey.ref  = ModelRef{ModelFamily::SDXL, ModelSubkind::VaeOverride, label};
    ckey.hash = vae_residency_payload(payload, qualifier, vae_dtype);
    if (streamed) ckey = sdxl_vae_streamed_key(ckey);

    auto& gpu = Gpus::instance().card(device.index());
    auto master = ModelCache::system().pool_for(ckey.type()).get_or_produce(
        ckey, [&]() -> std::shared_ptr<ModelBase> {
            return std::make_shared<VaeModel>(ckey, label, vae_dtype,
                                              subkind, prepared, streamed);
        });

    // Index the pointer-identity the cross-GPU picker and the CM drop path still
    // address by, so has_entry()/drop() can resolve without a second store.
    {
        std::unique_lock wl(meta_mu_);
        key_index_[k] = ckey;
    }

    // OWNING copy, not `auto& copy = master->on(gpu)`. on() hands back a
    // reference into the master's map and releases its lock at return, so the
    // touch_model() below (which blocks on the ledger lock) and the as<>() read
    // after it both race a concurrent eviction erasing that node. Nothing
    // declines in that window either: the unload hook keys on the module's
    // refcount, and this caller has not adopted the holder yet. Taking the copy
    // under the master's lock both removes the dangle and makes the refcount test
    // honest for the rest of this function.
    const DeviceCopy copy = master->copy_on(gpu);

    // TOUCH ON USE. Without this the VAE was the ONE component used by every
    // job that never updated last_used, so recency_factor decayed forever and
    // the scorer ranked the most-shared object on the card as its coldest
    // resident. Measured: vae:standalone idle=79.6s while the UNet and CLIP
    // beside it read ~6s -- not because they are hotter, but because they had
    // just been RELOADED. A component that survives checkpoint switches (as the
    // shared VAE does) only ever ages, while components that churn look
    // permanently fresh. That is backwards, and it is what produced the plan's
    // "1384 loads / 218 GiB of the same 161 MiB file in 110 minutes".
    //
    // Every other path already does this -- SdxlComponentOwner touches clip_l /
    // clip_g / unet on get, ComponentStore touches in get(). The VAE was simply
    // missed when it moved off the old cache.
    if (copy.token()) gpu.touch_model(copy.token());

    return LoadedVAE{copy.as<AutoencoderKL>(), copy.token(), device,
                     static_cast<VaeModel*>(master.get())->label()};
}


bool VAECache::has_entry(const std::string& identity, const std::string& qualifier,
                          torch::Device device) const
{
    // Resident on THIS card, for any dtype variant of (identity, qualifier).
    // Answered from the pool + the model's own copies, so there is no second
    // residency map that can disagree with the registry.
    const std::string dev = device.str();
    std::shared_lock rl(meta_mu_);
    for (const auto& [k, ckey] : key_index_) {
        if (k.streamed || k.identity != identity || k.qualifier != qualifier || k.device_str != dev) continue;
        auto m = ModelCache::system().pool_for(ckey.type()).get(ckey);
        if (m && m->resident_on(Gpus::instance().card(device.index()))) return true;
    }
    return false;
}

void VAECache::drop(const std::string& identity, const std::string& qualifier,
                    torch::Device device)
{
    // Drop every dtype variant of (identity, qualifier) on this device. Route
    // through the registry's unload hook rather than erasing directly: the hook
    // re-checks the inner module's refcount under the registry lock, which is
    // what closes the TOCTOU against a concurrent get() that adopted the module
    // after we picked it.
    const std::string dev = device.str();
    std::vector<ContentKey> hits;
    {
        std::shared_lock rl(meta_mu_);
        for (const auto& [k, ckey] : key_index_) {
            if (k.identity == identity && k.qualifier == qualifier && k.device_str == dev)
                hits.push_back(ckey);
        }
    }
    bool dropped = false;
    for (const auto& ckey : hits) {
        auto m = ModelCache::system().pool_for(ckey.type()).get(ckey);
        if (!m) continue;
        auto& gpu = Gpus::instance().card(device.index());
        if (!m->resident_on(gpu)) continue;
        const std::uint64_t tok = m->device_token_on(gpu);
        if (tok != 0) gpu.unload_model(tok);
        else          m->drop_from(gpu);
        dropped = true;
    }
    if (dropped && device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        // STOCK only — the fleet-wide arena sweep here was a banded-era
        // no-op turned steady-state churn (see lora.cpp bake flush).
        fb::FbCudaAllocator::instance().emptyStockCache();
    }
}

VAECache& global_vae_cache() {
    static VAECache inst;
    return inst;
}

}  // namespace foxburrow
