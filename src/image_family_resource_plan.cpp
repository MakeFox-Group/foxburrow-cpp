#include "foxburrow/image_family_resource_plan.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/anima_text.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/diffusion_text_model.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/qwen3_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/lora.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace foxburrow {
namespace {
using Shape = std::vector<std::int64_t>;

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
            if (entry.dtype == "F8_E4M3") {
                storage.layer_upload = checked_resource_add(storage.layer_upload, entry.bytes);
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
            } else {
                storage.layer_upload = checked_resource_add(storage.layer_upload,
                    ResourceLiveness::bytes(tensor.sizes, dtype));
            }
        }
    }
    return storage;
}

std::vector<StageResourcePlan> text_plans(const Stage& stage, const Gpu& card,
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, int max_depth,
    const PreparedLoraFactors* factors) {
    const bool anima = prepared.family == ModelFamily::Anima;
    if ((anima && !prepared.anima_text) || (!anima && prepared.text_tokens.empty()))
        throw std::logic_error("diffusion text resource planning preceded prompt preparation");
    const auto model = diffusion_qwen3_geometry(prepared.family);
    const auto storage = text_storage(prepared.bundle.text_encoder, model, dtype);
    auto reference = stage.model_ref();
    if (prepared.family == ModelFamily::ZImage) reference.subkind = ModelSubkind::ZImageQwen3;
    else if (prepared.family == ModelFamily::Flux2) reference.subkind = ModelSubkind::Flux2Qwen3;
    else reference.subkind = ModelSubkind::AnimaQwen3;
    std::vector<std::pair<std::int64_t, std::int64_t>> prompt_lengths;
    if (anima) {
        for (const auto& prompt : prepared.anima_text->prompts)
            prompt_lengths.emplace_back(prompt.qwen_ids.size(), prompt.t5_ids.size());
    } else prompt_lengths.emplace_back(prepared.text_tokens.size(), 0);
    std::int64_t longest = 0;
    std::uint64_t forwards = 0;
    for (const auto& [tokens, unused] : prompt_lengths) {
        longest = std::max(longest, tokens);
        if (tokens) ++forwards;
    }
    std::vector<std::int64_t> query_tiles{0};
    for (auto tile = longest / 2; tile > 0; tile /= 2)
        query_tiles.push_back(tile);
    std::vector<StageResourcePlan> alternatives;
    std::size_t untiled_workspace = 0;
    for (const auto query_tile : query_tiles) {
        StageResourcePlan operators;
        operators.attention_query_tile = query_tile;
        operators.forward_count = forwards;
        ResourceLiveness memory(true);
        std::vector<ResourceLiveness::Value> packed;
        if (anima) {
            packed.push_back(memory.tensor({1, prepared.anima_text->qwen_tokens, model.hidden}, dtype));
            packed.push_back(memory.tensor({1, prepared.anima_text->t5_tokens}, c10::kLong));
            packed.push_back(memory.tensor({1, prepared.anima_text->t5_tokens}, c10::kFloat));
            for (const auto& tensor : packed)
                operators.output_bytes = checked_resource_add(operators.output_bytes, tensor.bytes());
        }
        for (const auto& [tokens, t5_tokens] : prompt_lengths) {
            auto ids = memory.tensor({1, tokens}, c10::kLong);
            const auto output = tokens
                ? plan_qwen3_text_forward(memory, operators, card.cuda_index(), model,
                    1, tokens, dtype, prepared.family == ModelFamily::Flux2
                        ? std::vector<int>{8, 17, 26} : std::vector<int>{}, anima, query_tile, factors)
                : memory.tensor({1, 0, model.hidden}, dtype);
            if (anima) {
                const auto ids = memory.tensor({1, t5_tokens}, c10::kLong);
                const auto weights = memory.tensor({1, t5_tokens}, c10::kFloat);
            } else operators.output_bytes = output.bytes();
        }
        operators.activation_bytes = memory.peak_bytes() - operators.output_bytes;
        operators.workspace_reuse_bytes = memory.graph_pool_bytes();
        if (!query_tile) {
            untiled_workspace = operators.workspace_bytes();
        } else if (operators.workspace_bytes() >= untiled_workspace) {
            // Query slicing replaces fused attention with explicit math. It is
            // a memory fallback, not an interchangeable faster kernel: the
            // reduction order differs. Do not let timing noise select it when
            // its exact trace saves no memory. Weight/ring ownership and load
            // scratch are identical for the same residency depth below.
            continue;
        }
        // At-output factors add both retained storage and forward operators;
        // their CPU preparation is integrated separately from base weights.
        operators.complete = !anima || factors;
        // Replay operators once per tile geometry, independent of residency.
        // Depth zero materializes every layer; streamed alternatives retain
        // only their declared ring slots.
        for (int depth = 0; depth <= std::min(max_depth, model.layers); ++depth) {
            auto plan = operators;
            plan.representation = "diffusion-qwen3-" + std::to_string(static_cast<int>(dtype)) +
                (depth ? ":streamed:" + std::to_string(depth) : ":resident") +
                ":query-tile:" + std::to_string(query_tile);
            plan.streamed = depth > 0;
            plan.prefetch_depth = depth;
            const auto payload = diffusion_qwen3_payload(prepared.bundle.text_encoder, plan, factors);
            plan.retained_components = {{reference, component_representation_hash(payload, dtype, "qwen3")}};
            plan.resident_weights_bytes = storage.resident;
            plan.initial_h2d_bytes = storage.initial_upload;
            if (plan.streamed) {
                plan.streaming_layouts.push_back({"qwen3-layer", storage.block.hash, storage.block.bytes});
                plan.streaming_ring_bytes = checked_resource_mul(static_cast<std::size_t>(depth + 1),
                    aligned_device_tensor_bytes(storage.block.bytes));
                plan.h2d_bytes_per_forward = storage.layer_upload;
            } else {
                plan.resident_weights_bytes = checked_resource_add(storage.resident,
                    checked_resource_mul(storage.block.bytes, model.layers));
                plan.initial_h2d_bytes = checked_resource_add(storage.initial_upload, storage.layer_upload);
            }
            plan.transient_load_bytes = storage.conversion_peak;
            if (factors) {
                plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, factors->device_bytes);
                for (const auto& record : factors->records)
                    for (const auto& tensor : {record.A, record.B, record.D, record.bias_delta})
                        if (tensor.defined()) plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, tensor.nbytes());
            }
            alternatives.push_back(std::move(plan));
        }
    }
    return alternatives;
}
}

std::vector<StageResourcePlan> diffusion_text_resource_plans(
    const Stage& stage, const Gpu& card, const PreparedGenerateHost& prepared) {
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("text resource planning has no dispatcher");
    const auto dtype = prepared.family == ModelFamily::Anima ? c10::kBFloat16 : dispatcher->config().inference_dtype;
    const int max_depth = std::max(1, dispatcher->defaults().prefetch_depth);
    const auto factors = prepared.text_lora_factors ? prepared.text_lora_factors->snapshot() : nullptr;
    // The replay is cached per card and prompt layout; prepared host owners
    // are attached to the returned copies, never retained by the cache.
    std::ostringstream key;
    key << card.cuda_index() << ":explicit-text:" << static_cast<int>(dtype) << ':' << max_depth
        << ':' << prepared.bundle.text_encoder.content_tag();
    if (prepared.anima_text)
        key << ':' << prepared.anima_text->prompts.size() << ':' << prepared.anima_text->qwen_tokens
            << ':' << prepared.anima_text->t5_tokens;
    if (factors) key << ':' << factors->key().hash.digest.hex();
    auto plans = stage.cached_resource_plans(key.str(), [&] {
        return text_plans(stage, card, prepared, dtype, max_depth, factors.get());
    });
    if (factors)
        for (auto& plan : plans) plan.prepared_models.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors));
    return plans;
}

std::vector<StageResourcePlan> image_family_resource_plans(
    const Stage& stage, const Gpu& card, const std::vector<torch::Tensor>& inputs,
    int width, int height) {
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    if (!prepared) throw std::logic_error("image resource planning preceded host metadata preparation");
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("image resource planning has no dispatcher");
    const auto dtype = prepared->family == ModelFamily::Anima || prepared->family == ModelFamily::Moss
        ? c10::kBFloat16 : dispatcher->config().inference_dtype;
    const int max_depth = std::max(1, dispatcher->defaults().prefetch_depth);
    const auto factors = prepared->text_lora_factors ? prepared->text_lora_factors->snapshot() : nullptr;
    std::ostringstream key;
    key << card.cuda_index() << ':' << static_cast<int>(dtype) << ':' << max_depth
        << ':' << width << ':' << height << ':' << stage.op_tag()
        << ':' << prepared->request_signature
        << ":anima-stream=" << runtime_tuning().stream_always("anima_dit")
        << ":anima-vae-stream=" << runtime_tuning().stream_always("anima_vae")
        << ":prefetch-override=" << runtime_tuning().prefetch_depth_override
        << ":vae-batch=" << dispatcher->defaults().vae_tile_batch
        << ":anima-fp8=" << runtime_tuning().anima.fp8_enabled;
    for (const auto& source : {prepared->bundle.primary, prepared->bundle.text_encoder, prepared->bundle.vae})
        if (source) key << ':' << source.content_tag();
    key << ':' << prepared->text_tokens.size();
    if (factors) key << ':' << factors->key().hash.digest.hex();
    for (const auto& tensor : inputs) {
        key << ':' << static_cast<int>(tensor.scalar_type());
        for (const auto extent : tensor.sizes()) key << ',' << extent;
    }
    if (prepared->family == ModelFamily::Moss) {
        // The prepared masters and factors identify the representation; the
        // geometry, prompt layout and inputs are in the key above.
        const auto factors_moss = prepared->dit_lora_factors ? prepared->dit_lora_factors->snapshot() : nullptr;
        if (factors_moss) key << ":moss-lora:" << factors_moss->key().hash.digest.hex();
        // (a baked DiT master is its stack's own: its identity keys the plans
        // too, as does a stack this stage merges on its card)
        if (const auto master = prepared->moss_dit_weights ? prepared->moss_dit_weights->snapshot() : nullptr)
            key << ":moss-dit:" << master->key().hash.digest.hex();
        if (const auto pending = prepared->moss_bake ? prepared->moss_bake->pending() : nullptr)
            key << ":moss-merge:" << pending->plan.key.hash.digest.hex();
        if (prepared->moss_text) key << ":moss-text:" << prepared->moss_text->tokens << ':'
                                     << prepared->moss_text->prompts.size();
        key << ":moss-stream=" << runtime_tuning().stream_always("moss_dit");
        // The daemon's MOSS settings shape the replay (attention path, negative
        // branch skip, guided steps) and the distilled variant swaps the sampler.
        const auto settings = moss_settings();
        key << std::setprecision(17);
        key << ":moss-sage=" << settings.sage << ":moss-cfg=" << settings.cfg_interval_low << ','
            << settings.cfg_interval_high << ":moss-skip=";
        for (const int layer : settings.uncond_skip_layers) key << layer << ',';
        key << ":moss-edit-skip=";
        for (const int layer : settings.edit_uncond_skip_layers) key << layer << ',';
        key << ":moss-distill=" << (prepared->bundle.moss_distill_time ? prepared->bundle.moss_distill_time.content_tag()
                                                                       : std::string{});
        if (prepared->moss_text) {
            const auto& text = *prepared->moss_text;
            key << ":moss-layout=" << text.positive << ',' << text.negative << ',' << text.composable;
            for (const auto& schedule : {&text.base, &text.hires}) {
                key << '|' << schedule->steps;
                for (const auto& [end, index] : schedule->positive) key << ",p" << end << '/' << index;
                for (const auto& [end, index] : schedule->negative) key << ",n" << end << '/' << index;
                for (std::size_t part = 0; part < schedule->composed.size(); ++part)
                    for (const auto& [end, index] : schedule->composed[part])
                        key << ",a" << part << ':' << end << '/' << index;
            }
            for (const auto& [weight, index] : text.composable_prompts) key << ",c" << weight << '/' << index;
            for (const auto& prompt : text.prompts) key << ",t" << prompt.ids.size() << (prompt.bias.empty() ? "" : "b");
        }
        auto moss_plans = stage.cached_resource_plans(key.str(), [&] {
            const auto owner = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
            if (!owner) throw std::logic_error("MOSS resource planning lost its owning job");
            auto request = owner->params();
            request.prepared_host = prepared;
            request.resolved_loras = prepared->loras;
            if (const auto storage = stage.retain_host_preparation())
                request.prepared_anima_image = storage->anima_image;
            return MossPipeline::resource_plans(stage, card, inputs, request, width, height);
        });
        // The prepared masters (and the DiT's LoRA factors) ride each attempt's
        // plans; the loaders read them from the committed plan.
        const auto& op = stage.op_tag();
        std::vector<std::shared_ptr<ModelBase>> owners;
        if (op == "moss_text_encode") {
            const auto master = prepared->moss_text_weights ? prepared->moss_text_weights->snapshot() : nullptr;
            if (!master) throw std::logic_error("MOSS plan lost prepared text ownership");
            owners.push_back(master);
        } else if (op.find("dit_sample") != std::string::npos) {
            const auto master = prepared->moss_dit_weights ? prepared->moss_dit_weights->snapshot() : nullptr;
            if (!master) throw std::logic_error("MOSS plan lost prepared DiT ownership");
            owners.push_back(master);
            if (factors_moss) owners.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors_moss));
        }
        for (auto& plan : moss_plans)
            for (const auto& owner : owners) plan.prepared_models.push_back(owner);
        return moss_plans;
    }
    auto plans = stage.cached_resource_plans(key.str(), [&] {
        if (stage.op_tag().find("text_encode") != std::string::npos)
            return text_plans(stage, card, *prepared, dtype, max_depth, factors.get());
        if (prepared->family == ModelFamily::Anima) {
            const auto owner = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
            if (!owner) throw std::logic_error("Anima resource planning lost its owning job");
            auto request = owner->params();
            request.prepared_host = prepared;
            request.resolved_loras = prepared->loras;
            // The image stages' plans replay the VAE encode over the CPU-
            // prepared pixels, exactly as execution does (params_copy_for).
            // Planning without them threw "Anima image GPU stage has no
            // CPU-prepared inputs" for EVERY Anima img2img: 0 of 29 finished
            // across the fleet on 2026-09-22.
            if (const auto storage = stage.retain_host_preparation())
                request.prepared_anima_image = storage->anima_image;
            return AnimaPipeline::resource_plans(stage, card, inputs, request, width, height);
        }
        StageResourcePlan pending;
        pending.representation = "image-family-operator-migration";
        return std::vector<StageResourcePlan>{std::move(pending)};
    });
    if (factors && stage.op_tag().find("text_encode") != std::string::npos)
        for (auto& plan : plans) plan.prepared_models.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors));
    if (prepared->family == ModelFamily::Anima && stage.op_tag().find("dit_sample") != std::string::npos) {
        const auto weights = prepared->anima_dit_weights ? prepared->anima_dit_weights->snapshot() : nullptr;
        if (!weights) throw std::logic_error("Anima plan lost prepared DiT ownership");
        for (auto& plan : plans) plan.prepared_models.push_back(weights);
    }
    return plans;
}

}  // namespace foxburrow
