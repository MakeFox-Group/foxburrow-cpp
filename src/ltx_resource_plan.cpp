#include "foxburrow/ltx_resource_plan.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"
#include <sstream>
namespace foxburrow {
std::vector<StageResourcePlan> ltx_resource_plans(const Stage& stage, const Gpu& card,
                                                const std::vector<torch::Tensor>& inputs) {
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    const auto* dispatcher = dispatcher_for_generate();
    if (!prepared || !dispatcher) throw std::logic_error("LTX resource planning has no prepared source metadata");
    const auto dtype = dispatcher->config().inference_dtype;
    std::ostringstream key;
    key << stage.op_tag() << ':' << card.cuda_index() << ':' << static_cast<int>(dtype)
        << ':' << prepared->request_signature << ':'
        << fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    for (const auto& source : {prepared->bundle.primary, prepared->bundle.text_encoder,
                              prepared->bundle.text_projection, prepared->bundle.text_connectors,
                              prepared->bundle.vae})
        if (source) key << ':' << source.content_tag();
    for (const auto& input : inputs) {
        key << ':' << static_cast<int>(input.scalar_type());
        for (const auto extent : input.sizes()) key << ',' << extent;
    }
    return stage.cached_resource_plans(key.str(), [&] {
        if (stage.op_tag() == "ltx_image_encode" || stage.op_tag() == "ltx_vae_decode") {
            if (inputs.size() != 1 || !inputs.front().defined())
                throw std::logic_error("LTX VAE plan has no declared tensor input");
            const auto& source = prepared->bundle.vae;
            auto reference = stage.model_ref(); reference.subkind = ModelSubkind::LtxTae;
            const auto payload = payload_hash_of(source.content_tag() + ":ltx_vae");
            const ContentKey component{reference, component_representation_hash(payload, dtype, "ltx_tae")};
            return ltx_vae_resource_plans(source, card, {component}, inputs.front().sizes().vec(), dtype,
                                          stage.op_tag() == "ltx_image_encode");
        }
        StageResourcePlan pending;
        pending.representation = "ltx-operator-migration";
        return std::vector<StageResourcePlan>{std::move(pending)};
    });
}
}
