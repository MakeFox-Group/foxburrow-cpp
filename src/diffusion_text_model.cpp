#include "foxburrow/diffusion_text_model.hpp"

#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/qwen3_resource_plan.hpp"
#include "foxburrow/qwen_host_weights.hpp"
#include "foxburrow/stage_bus.hpp"

#include <ATen/cuda/CUDAContext.h>

namespace foxburrow {

ComponentPayloadHash diffusion_qwen3_payload(const ModelSource& source,
                                            const StageResourcePlan& plan) {
    const auto representation = plan.streamed
        ? ":streamed:" + std::to_string(plan.prefetch_depth) : std::string(":resident");
    return payload_hash_of(source.content_tag() + ":qwen" + representation);
}

ComponentStore<Qwen3Model>::Loaded load_diffusion_qwen3(
    const ModelSource& source, ModelFamily family, torch::Device device,
    c10::ScalarType dtype, const std::string& label, int copy_lane) {
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete)
        throw std::logic_error("diffusion text loading requires a committed resource plan");
    const auto geometry = diffusion_qwen3_geometry(family);
    const auto payload = diffusion_qwen3_payload(source, *plan);
    const bool streamed = plan->streamed;
    const int depth = plan->prefetch_depth;
    std::size_t total_layers = 0;
    for (const auto& layout : plan->streaming_layouts)
        if (layout.name == "qwen3-layer")
            total_layers = checked_resource_mul(layout.entry_bytes, geometry.layers);
    if (streamed && (!total_layers || depth < 1))
        throw std::logic_error("diffusion text streaming layout is absent from committed plan");
    ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER, label);
    return qwen_module_cache().get(payload, device, dtype, "qwen3", label, 1.0, source.path(),
        [geometry, streamed, depth](Qwen3Model& model, torch::Device target, c10::ScalarType target_dtype,
                                   const std::shared_ptr<const Weights>& prepared) {
            if (!prepared) throw std::logic_error("diffusion text loading has no prepared host master");
            model = Qwen3Model(geometry.vocabulary, geometry.hidden, geometry.layers,
                geometry.heads, geometry.kv_heads, geometry.head_width, geometry.intermediate);
            const auto upload = [&](torch::Tensor& destination, const std::string& key) {
                const auto* value = prepared->get(key);
                if (!value || !value->defined() || value->sizes() != destination.sizes() ||
                    value->scalar_type() != target_dtype || !value->is_contiguous())
                    throw std::logic_error("diffusion text host representation differs from model: " + key);
                destination.set_data(at::empty(value->sizes(), value->options().device(target)));
                PinnedStagingRing::instance().copy_h2d(destination.data_ptr(), value->const_data_ptr(),
                    value->nbytes(), at::cuda::getCurrentCUDAStream(target.index()).stream(), target.index());
            };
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
        }, std::string(family_to_string(family)).c_str(), nullptr, {}, {},
        streamed ? total_layers : 0,
        [source](torch::Device, c10::ScalarType target_dtype) {
            const auto file = source.read();
            Weights prepared("diffusion-qwen3", "model.", target_dtype, file->home_node());
            prepared.set_storage_allocator(file->storage_allocator());
            for (const auto& key : file->keys()) {
                if (!key.starts_with("model.")) continue;
                auto tensor = file->materialize_ready(key, qwen_host_tensor_dtype(*file, key, target_dtype));
                prepared.retain_storage(file->storage_for(tensor.const_data_ptr()));
                prepared.insert(key, std::move(tensor));
            }
            return prepared;
        }, copy_lane);
}

}  // namespace foxburrow
