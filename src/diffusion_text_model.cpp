#include "foxburrow/diffusion_text_model.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/resident_layout.hpp"   // DeclaredWeightFill: the text load's one slot
#include "foxburrow/safetensors.hpp"   // master_from_file

#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/qwen3_geometry.hpp"
#include "foxburrow/qwen_host_weights.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/shape_module_construction.hpp"

#include <ATen/cuda/CUDAContext.h>

namespace foxburrow {

ComponentPayloadHash diffusion_qwen3_payload(const ModelSource& source,
                                            const StageResourcePlan& plan,
                                            const PreparedLoraFactors* factors) {
    const auto representation = plan.streamed
        ? ":streamed:" + std::to_string(plan.prefetch_depth) : std::string(":resident");
    const auto adapters = factors && !factors->records.empty()
        ? ":adapters:" + factors->key().hash.digest.hex() : std::string{};
    return payload_hash_of(source.content_tag() + ":qwen" + representation + adapters);
}

namespace {
ModelSubkind diffusion_qwen3_kind(ModelFamily family) {
    switch (family) {
        case ModelFamily::ZImage: return ModelSubkind::ZImageQwen3;
        case ModelFamily::Flux2:  return ModelSubkind::Flux2Qwen3;
        case ModelFamily::Anima:  return ModelSubkind::AnimaQwen3;
        default: throw std::logic_error("no diffusion Qwen3 text encoder for family " +
                                        std::string(family_to_string(family)));
    }
}
}  // namespace

ComponentLoaded<Qwen3Model> load_diffusion_qwen3(
    const ModelSource& source, ModelFamily family, torch::Device device,
    c10::ScalarType dtype, const std::string& label, int copy_lane) {
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete)
        throw std::logic_error("diffusion text loading requires a committed resource plan");
    const auto geometry = diffusion_qwen3_geometry(family);
    std::shared_ptr<const PreparedLoraFactors> factors;
    for (const auto& owner : plan->prepared_models)
        if (const auto candidate = std::dynamic_pointer_cast<const PreparedLoraFactors>(owner)) {
            if (factors) throw std::logic_error("diffusion text plan has multiple adapter stacks");
            factors = candidate;
        }
    if (family == ModelFamily::Anima && !factors)
        throw std::logic_error("Anima text loading requires its prepared adapter stack");
    const auto payload = diffusion_qwen3_payload(source, *plan, factors.get());
    const bool streamed = plan->streamed;
    const int depth = plan->prefetch_depth;
    std::size_t total_layers = 0;
    for (const auto& layout : plan->streaming_layouts)
        if (layout.name == "qwen3-layer")
            total_layers = checked_resource_mul(layout.entry_bytes, geometry.layers);
    if (streamed && (!total_layers || depth < 1))
        throw std::logic_error("diffusion text streaming layout is absent from committed plan");
    LoadRecipe<Qwen3Model> recipe;
    recipe.cold_load = [geometry, streamed, depth, needs_factors = family == ModelFamily::Anima,
                        factor_owner = std::weak_ptr<const PreparedLoraFactors>(factors)]
                       (Qwen3Model& model, const LoadContext& ctx) {
            const auto target = ctx.device;
            const auto target_dtype = ctx.dtype;
            const auto& prepared = ctx.master;
            if (!prepared) throw std::logic_error("diffusion text loading has no prepared host master");
            ShapeModuleConstructionScope shape;
            model = Qwen3Model(geometry.vocabulary, geometry.hidden, geometry.layers,
                geometry.heads, geometry.kv_heads, geometry.head_width, geometry.intermediate);
            const auto upload = [&](torch::Tensor& destination, const std::string& key) {
                const auto* value = prepared->get(key);
                if (!value || !value->defined() || value->sizes() != destination.sizes() ||
                    value->scalar_type() != target_dtype || !value->is_contiguous())
                    throw std::logic_error("diffusion text host representation differs from model: " + key);
                bind_inference_tensor(destination, at::empty(value->sizes(), value->options().device(target)));
                PinnedStagingRing::instance().copy_h2d(destination.data_ptr(), value->const_data_ptr(),
                    value->nbytes(), at::cuda::getCurrentCUDAStream(target.index()).stream(), target.index());
            };
            {
                // ONE weight slot for the resident tensors (E29), at the plan's declared layout ("diffusion-text":
                // the whole model, or the embedding and norm when the layers stream), validated after (E57); the
                // adapters attach after it closes.
                const DeclaredWeightFill fill(target, "diffusion-text", DeclaredWeightFill::Covers::part,
                                              DeclaredWeightFill::Key::tenant);
                upload(model->embed_tokens->weight, "model.embed_tokens.weight");
                upload(model->norm->weight, "model.norm.weight");
                Qwen3StreamingSource blocks;
                blocks.host = prepared;
                blocks.device = target;
                blocks.dtype = target_dtype;
                blocks.prefetch_depth = depth;
                blocks.is_fp8_mixed = prepared->get("model.layers.0.mlp.gate_proj.weight_scale") != nullptr;
                if (streamed) model->set_streaming_source(std::move(blocks));
                else model->materialize_diffusion_layers(blocks);
                if (fill.active()) {
                    ResidentTensors resident(target);
                    if (streamed) {
                        // (the layers' parameters are the ring's, bound per forward: not the slot's)
                        resident.add(kQwen3EmbeddingWeight, model->embed_tokens->weight);
                        resident.add(kQwen3NormWeight, model->norm->weight);
                    } else {
                        resident.module(*model);
                    }
                    fill.validate(resident);
                }
            }
            const auto factors = factor_owner.lock();
            if (needs_factors && !factors) throw std::logic_error("Anima text factors expired before loading");
            if (factors && !factors->records.empty()) {
                ComponentLoadScope adapters_scope(StageKind::APPLY_LORA, "diffusion-text");
                attach_prepared_lora(*model, *factors, target);
                // Immutable adapter buffers belong to this exact component.
                // Register aliases for residency and stream-lifetime traversal.
                std::size_t index = 0;
                for (const auto& entry : model->named_modules())
                    if (const auto* linear = dynamic_cast<const nn::LinearImpl*>(entry.value().get()))
                        for (const auto& record : linear->loras)
                            for (const auto& tensor : {record.A, record.B, record.D, record.bias_delta})
                                if (tensor.defined())
                                    model->register_buffer("adapter_storage_" + std::to_string(index++), tensor);
            }
        };
    // (finalized, as every file master is: this one was not, and its bytes() read 0)
    recipe.host = [source](const LoadContext& ctx) {
            const auto file = source.read();
            return master_from_file(*file, "diffusion-qwen3", "model.", ctx.dtype,
                {.dtype = [&f = *file, dtype = ctx.dtype](const std::string& key, c10::ScalarType) {
                    return qwen_host_tensor_dtype(f, key, dtype);
                }});
        };
    return component_on<Qwen3Model>(payload, device,
        LoadSpec{.subkind = diffusion_qwen3_kind(family), .label = label, .dtype = dtype,
                 .load_stage = StageKind::LOAD_TEXT_ENCODER, .streamed = streamed,
                 .stream_total_bytes = streamed ? total_layers : 0},
        std::move(recipe), copy_lane);
}

Qwen3Model make_diffusion_qwen3_shape(ModelFamily family, c10::ScalarType dtype) {
    const auto geometry = diffusion_qwen3_geometry(family);
    ShapeModuleConstructionScope shape;
    Qwen3Model model(geometry.vocabulary, geometry.hidden, geometry.layers,
        geometry.heads, geometry.kv_heads, geometry.head_width, geometry.intermediate);
    model->to(torch::kMeta, dtype);
    return model;
}

}  // namespace foxburrow
