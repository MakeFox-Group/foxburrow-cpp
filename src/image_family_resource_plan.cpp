#include "foxburrow/image_family_resource_plan.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/qwen3_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"

#include <algorithm>
#include <sstream>

namespace foxburrow {
namespace {
using Shape = std::vector<std::int64_t>;

Qwen3Geometry text_geometry(ModelFamily family) {
    Qwen3Geometry geometry;
    if (family == ModelFamily::Flux2) {
        geometry.hidden = 4096;
        geometry.intermediate = 12288;
    } else if (family == ModelFamily::Anima) {
        geometry.hidden = 1024;
        geometry.intermediate = 3072;
        geometry.layers = 28;
        geometry.heads = 16;
    } else if (family != ModelFamily::ZImage) {
        throw std::invalid_argument("unsupported diffusion text family");
    }
    return geometry;
}

std::vector<SlotTensor> text_layer_layout(const Qwen3Geometry& geometry, c10::ScalarType dtype) {
    const auto hidden = geometry.hidden;
    const auto q = geometry.heads * geometry.head_width;
    const auto kv = geometry.kv_heads * geometry.head_width;
    const auto intermediate = geometry.intermediate;
    // Same registration/parameter order as Qwen3DecoderLayerImpl.
    return {
        {"self_attn.q_proj.weight", dtype, {q, hidden}},
        {"self_attn.k_proj.weight", dtype, {kv, hidden}},
        {"self_attn.v_proj.weight", dtype, {kv, hidden}},
        {"self_attn.o_proj.weight", dtype, {hidden, q}},
        {"self_attn.q_norm.weight", dtype, {geometry.head_width}},
        {"self_attn.k_norm.weight", dtype, {geometry.head_width}},
        {"mlp.gate_proj.weight", dtype, {intermediate, hidden}},
        {"mlp.up_proj.weight", dtype, {intermediate, hidden}},
        {"mlp.down_proj.weight", dtype, {hidden, intermediate}},
        {"input_layernorm.weight", dtype, {hidden}},
        {"post_attention_layernorm.weight", dtype, {hidden}}
    };
}

struct TextStorage {
    std::size_t resident = 0;
    std::size_t initial_upload = 0;
    std::size_t layer_upload = 0;
    std::size_t conversion_peak = 0;
    ModuleLayout block;
};

TextStorage text_storage(const ModelSource& source, const Qwen3Geometry& geometry,
                         c10::ScalarType dtype) {
    if (!source) throw std::logic_error("diffusion text plan has no prepared source");
    TextStorage storage;
    const auto layout = text_layer_layout(geometry, dtype);
    storage.block = tensor_layout(layout);
    const auto validate = [&](const std::string& name, const Shape& shape) {
        const auto entry = source.get(name);
        if (!entry || entry->shape != shape)
            throw std::logic_error("diffusion text weight geometry differs from source: " + name);
        return *entry;
    };
    const auto add_resident = [&](const std::string& name, const Shape& shape) {
        const auto entry = validate(name, shape);
        if (entry.dtype != "BF16" && entry.dtype != "F16" && entry.dtype != "F32")
            throw std::logic_error("diffusion text embedding/norm requires its prepared floating representation");
        const auto bytes = ResourceLiveness::bytes(shape, dtype);
        storage.resident = checked_resource_add(storage.resident, aligned_device_tensor_bytes(bytes));
        storage.initial_upload = checked_resource_add(storage.initial_upload, bytes);
    };
    add_resident("model.embed_tokens.weight", {geometry.vocabulary, geometry.hidden});
    add_resident("model.norm.weight", {geometry.hidden});
    for (int layer = 0; layer < geometry.layers; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        for (const auto& tensor : layout) {
            const auto name = prefix + tensor.name;
            const auto entry = validate(name, tensor.sizes);
            storage.layer_upload = checked_resource_add(storage.layer_upload, entry.bytes);
            if (entry.dtype == "F8_E4M3") {
                const auto scale = source.get(name + "_scale");
                if (!scale || ResourceLiveness::bytes(scale->shape, c10::kByte) != 1)
                    throw std::logic_error("diffusion text FP8 weight requires one prepared scalar scale");
                ResourceLiveness conversion;
                auto packed = conversion.tensor(tensor.sizes, c10::kFloat8_e4m3fn);
                auto fp32 = conversion.cast(packed, c10::kFloat);
                auto bf16 = conversion.cast(fp32, c10::kBFloat16);
                storage.conversion_peak = std::max(storage.conversion_peak, conversion.peak_bytes());
            } else if (entry.dtype != "BF16" && entry.dtype != "F16" && entry.dtype != "F32") {
                throw std::logic_error("diffusion text weight representation has no declared conversion: " + name);
            }
        }
    }
    return storage;
}

std::vector<StageResourcePlan> text_plans(const Stage& stage, const Gpu& card,
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, int max_depth) {
    if (prepared.text_tokens.empty()) {
        StageResourcePlan pending;
        pending.representation = "image-text-preparation-incomplete";
        return {std::move(pending)};
    }
    const auto model = text_geometry(prepared.family);
    const auto storage = text_storage(prepared.bundle.text_encoder, model, dtype);
    const auto payload = payload_hash_of(prepared.bundle.text_encoder.content_tag() + ":qwen");
    auto reference = stage.model_ref();
    if (prepared.family == ModelFamily::ZImage) reference.subkind = ModelSubkind::ZImageQwen3;
    else if (prepared.family == ModelFamily::Flux2) reference.subkind = ModelSubkind::Flux2Qwen3;
    else reference.subkind = ModelSubkind::AnimaQwen3;
    const auto component = ContentKey{reference, component_representation_hash(payload, dtype, "qwen3")};
    std::vector<StageResourcePlan> alternatives;
    for (int depth = 1; depth <= std::min(max_depth, model.layers); ++depth) {
        StageResourcePlan plan;
        plan.representation = "diffusion-qwen3-" + std::to_string(static_cast<int>(dtype));
        plan.retained_components = {component};
        plan.streamed = true;
        plan.prefetch_depth = depth;
        plan.resident_weights_bytes = storage.resident;
        plan.streaming_layouts.push_back({"qwen3-layer", storage.block.hash, storage.block.bytes});
        plan.streaming_ring_bytes = checked_resource_mul(static_cast<std::size_t>(depth + 1),
            fb::align_up(storage.block.bytes, fb::kSlotAlign));
        plan.initial_h2d_bytes = storage.initial_upload;
        plan.h2d_bytes_per_forward = storage.layer_upload;
        plan.transient_load_bytes = storage.conversion_peak;
        ResourceLiveness memory;
        const auto tokens = static_cast<std::int64_t>(prepared.text_tokens.size());
        auto ids = memory.tensor({1, tokens}, c10::kLong);
        const auto output = plan_qwen3_text_forward(memory, plan, card.cuda_index(), model,
            1, tokens, dtype, prepared.family == ModelFamily::Flux2
                ? std::vector<int>{8, 17, 26} : std::vector<int>{});
        plan.output_bytes = output.bytes();
        plan.activation_bytes = memory.peak_bytes() - plan.output_bytes;
        // Resident alternatives and exact per-lane copy selection are still
        // being integrated; this metadata must not enable partial execution.
        plan.complete = false;
        alternatives.push_back(std::move(plan));
    }
    return alternatives;
}
}

std::vector<StageResourcePlan> image_family_resource_plans(
    const Stage& stage, const Gpu& card, const std::vector<torch::Tensor>& inputs,
    int width, int height) {
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    if (!prepared) throw std::logic_error("image resource planning preceded host metadata preparation");
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("image resource planning has no dispatcher");
    const auto dtype = dispatcher->config().inference_dtype;
    const int max_depth = std::max(1, dispatcher->defaults().prefetch_depth);
    std::ostringstream key;
    key << card.cuda_index() << ':' << static_cast<int>(dtype) << ':' << max_depth
        << ':' << width << ':' << height << ':' << stage.op_tag()
        << ':' << prepared->request_signature;
    for (const auto& source : {prepared->bundle.primary, prepared->bundle.text_encoder, prepared->bundle.vae})
        if (source) key << ':' << source.content_tag();
    key << ':' << prepared->text_tokens.size();
    for (const auto& tensor : inputs) {
        key << ':' << static_cast<int>(tensor.scalar_type());
        for (const auto extent : tensor.sizes()) key << ',' << extent;
    }
    return stage.cached_resource_plans(key.str(), [&] {
        if (stage.op_tag().find("text_encode") != std::string::npos)
            return text_plans(stage, card, *prepared, dtype, max_depth);
        StageResourcePlan pending;
        pending.representation = "image-family-operator-migration";
        return std::vector<StageResourcePlan>{std::move(pending)};
    });
}

}  // namespace foxburrow
