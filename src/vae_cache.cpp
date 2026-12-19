#include "foxburrow/vae_cache.hpp"
#include "foxburrow/model_loader.hpp"
#include "foxburrow/plan_access.hpp"     // fb::meta_like

#include "foxburrow/dtype.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/module_load.hpp"     // load_module_from_weights
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/shape_module_construction.hpp"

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

// THE SDXL VAE KIND (plan 9.1): one master per (weights, standalone or embedded, dtype, streamed), its host form
// the funded inference-dtype bag CPU preparation made; every device copy is made by the one loader
// (model_loader.hpp). The standalone file is one master shared by every checkpoint that names it (its
// VaeOverride type carries the shared file's eviction weight); an embedded VAE is its checkpoint's component
// (SdxlVae: the checkpoint's pool and the plain weight).
//
// DTYPE IS IN THE KEY: the dtype is a per-request choice ([vae] standalone_dtype / embedded_dtype and the
// request's vae_dtype), and fp16/bf16/fp32 forms of one file coexist; dropping it would hand back whichever
// loaded first.
LoadedVAE vae_on(const ComponentPayloadHash& weights, bool standalone, torch::Device device, std::string label,
                 c10::ScalarType dtype, std::shared_ptr<const Weights> prepared, bool streamed, int lane_slot) {
    if (!weights.valid()) throw std::invalid_argument("the VAE requires verified content identity");
    if (!prepared) throw std::logic_error("the VAE requires its committed prepared host representation");
    const auto kind = standalone ? ModelSubkind::VaeOverride : ModelSubkind::SdxlVae;
    ContentKey key;
    key.ref = ModelRef{ModelFamily::SDXL, kind, label};
    key.hash = vae_residency_payload(weights, standalone ? std::string{} : std::string("embedded"), dtype);
    if (streamed) key = sdxl_vae_streamed_key(key);

    auto model = pooled_model<AutoencoderKL>(key, [&] {
        LoadRecipe<AutoencoderKL> recipe;
        recipe.build = [](AutoencoderKL& vae, const LoadContext&) {
            ShapeModuleConstructionScope shape;
            vae = AutoencoderKL(true);
        };
        recipe.pour = [streamed](AutoencoderKL& vae, const LoadContext& ctx) {
            if (!streamed) {
                load_module_from_weights(vae, *ctx.master, ctx.device, ctx.dtype, "VAE", ctx.tenant);
                return LoadStats{};
            }
            // STREAMED: the module's tensors stay meta and each block's weights come from the host bag as the
            // decode reaches them, under this copy's tenant.
            const auto bind = [&](auto entries) {
                for (const auto& entry : entries) {
                    const auto& target = entry.value();
                    const auto* source = ctx.master->get(entry.key());
                    if (!source || source->sizes() != target.sizes() || source->scalar_type() != ctx.dtype)
                        throw std::logic_error("VAE prepared streaming tensor differs: " + entry.key());
                    bind_inference_tensor(target, fb::meta_like(*source));
                }
            };
            bind(vae->named_parameters(true));
            bind(vae->named_buffers(true));
            vae->stream_host = ctx.master;
            vae->stream_tenant = ctx.tenant;
            return LoadStats{};
        };
        recipe.finish = [](AutoencoderKL& vae, const LoadContext& ctx) {
            vae->execution_device = ctx.device;
            vae->eval();
        };
        recipe.bind_copy = [](AutoencoderKL& vae, DeviceCopy& copy) { vae->mutation_mu = copy.mutation_mu_ptr(); };
        auto made = std::make_shared<Model<AutoencoderKL>>(key,
            LoadSpec{.subkind = kind, .label = label, .dtype = dtype, .load_stage = StageKind::LOAD_VAE,
                     .streamed = streamed, .stream_total_bytes = streamed ? prepared->bytes() : 0,
                     .private_copy = streamed},
            std::move(recipe));
        made->set_master(prepared);
        return made;
    });
    // (the label is the master's: a shared standalone VAE names whichever checkpoint first made it, which is why
    // the loader's line names the kind and payload beside it)
    const DeviceCopy copy = device_copy(model, Gpus::instance().card(device.index()), lane_slot);
    return LoadedVAE{copy.as<AutoencoderKL>(), copy.token(), device, model->spec().label};
}

}  // namespace foxburrow
