#include "foxburrow/image_family_resource_plan.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/anima_image.hpp"
#include "foxburrow/anima_text.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/diffusion_text_model.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/fbcache.hpp"
#include <ATen/Context.h>
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/qwen3_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/plan_cache.hpp"

#include <algorithm>
#include <deque>

namespace foxburrow {
namespace {

// What an image plan's key adds for the parts of a job the builders read beyond its settings
// (key_generate_request): the prepared Anima or MOSS prompt layout (every prompt's lengths, the schedules,
// the regions), the prepared source picture (its size, crop box and tensors), the stage's model reference.
// A step schedule ((end step, prompt) pairs) in the key.
void key_schedule(plan::PlanKey& key, const std::string& name, const std::vector<std::pair<int, std::size_t>>& entries) {
    key.count(name, static_cast<std::int64_t>(entries.size()));
    for (std::size_t i = 0; i < entries.size(); ++i)
        key.count(name + "." + std::to_string(i) + ".end", entries[i].first)
           .count(name + "." + std::to_string(i) + ".prompt", static_cast<std::int64_t>(entries[i].second));
}
void key_composable(plan::PlanKey& key, const std::vector<std::pair<float, std::size_t>>& prompts) {
    key.count("composable_prompts", static_cast<std::int64_t>(prompts.size()));
    for (std::size_t i = 0; i < prompts.size(); ++i)
        key.real("composable." + std::to_string(i) + ".weight", prompts[i].first)
           .count("composable." + std::to_string(i) + ".prompt", static_cast<std::int64_t>(prompts[i].second));
}
void key_anima_text(plan::PlanKey& key, const PreparedAnimaText& text) {
    key.count("anima.prompts", static_cast<std::int64_t>(text.prompts.size()))
       .count("anima.positive", static_cast<std::int64_t>(text.positive))
       .count("anima.negative", static_cast<std::int64_t>(text.negative))
       .count("anima.qwen_tokens", text.qwen_tokens).count("anima.t5_tokens", text.t5_tokens)
       .flag("anima.regional", text.regional).flag("anima.composable", text.composable);
    for (std::size_t i = 0; i < text.prompts.size(); ++i) {
        const auto& prompt = text.prompts[i];
        const auto name = "anima.prompt." + std::to_string(i);
        key.count(name + ".qwen", static_cast<std::int64_t>(prompt.qwen_ids.size()))
           .count(name + ".t5", static_cast<std::int64_t>(prompt.t5_ids.size()))
           .count(name + ".t5_weights", static_cast<std::int64_t>(prompt.t5_weights.size()))
           .count(name + ".qwen_offset", prompt.qwen_offset).count(name + ".t5_offset", prompt.t5_offset);
    }
    for (const auto& [name, schedule] : {std::pair{"anima.base", &text.base}, std::pair{"anima.hires", &text.hires}}) {
        key.count(std::string(name) + ".steps", schedule->steps);
        key_schedule(key, std::string(name) + ".positive", schedule->positive);
        key_schedule(key, std::string(name) + ".negative", schedule->negative);
    }
    key.count("anima.regions", static_cast<std::int64_t>(text.regions.regions.size()))
       .flag("anima.region_negatives", text.regions.has_per_region_neg)
       .flag("anima.region_base", !text.regions.base_prompt.empty())
       .real("anima.region_base_ratio", text.regions.base_ratio);
    for (std::size_t i = 0; i < text.regions.regions.size(); ++i) {
        const auto& region = text.regions.regions[i];
        const auto name = "anima.region." + std::to_string(i);
        key.real(name + ".x0", region.x0).real(name + ".y0", region.y0).real(name + ".x1", region.x1)
           .real(name + ".y1", region.y1).flag(name + ".negative", !region.negative.empty());
    }
    key.count("anima.region_prompts", static_cast<std::int64_t>(text.region_prompts.size()));
    for (std::size_t i = 0; i < text.region_prompts.size(); ++i)
        key.count("anima.region_prompt." + std::to_string(i), static_cast<std::int64_t>(text.region_prompts[i]));
    key.count("anima.base_prompt", text.base_prompt ? static_cast<std::int64_t>(*text.base_prompt) : -1);
    key_composable(key, text.composable_prompts);
}
// `lengths` false: the prompts' token counts are the template's symbols (MossStageSizes), not the key's.
void key_moss_text(plan::PlanKey& key, const PreparedMossText& text, bool lengths) {
    key.flag("moss.lengths", lengths);
    if (lengths) key.count("moss.tokens", text.tokens);
    key.count("moss.prompts", static_cast<std::int64_t>(text.prompts.size()))
       .count("moss.positive", static_cast<std::int64_t>(text.positive))
       .count("moss.negative", static_cast<std::int64_t>(text.negative)).flag("moss.composable", text.composable)
       .count("moss.fixed_steps", text.fixed_steps);
    for (const auto& [name, schedule] : {std::pair{"moss.base", &text.base}, std::pair{"moss.hires", &text.hires}}) {
        key.count(std::string(name) + ".steps", schedule->steps);
        key_schedule(key, std::string(name) + ".positive", schedule->positive);
        key_schedule(key, std::string(name) + ".negative", schedule->negative);
        key.count(std::string(name) + ".composed", static_cast<std::int64_t>(schedule->composed.size()));
        for (std::size_t part = 0; part < schedule->composed.size(); ++part)
            key_schedule(key, std::string(name) + ".composed." + std::to_string(part), schedule->composed[part]);
    }
    key_composable(key, text.composable_prompts);
    for (std::size_t i = 0; i < text.prompts.size(); ++i) {
        if (lengths)
            key.count("moss.prompt." + std::to_string(i) + ".tokens", static_cast<std::int64_t>(text.prompts[i].ids.size()));
        key.flag("moss.prompt." + std::to_string(i) + ".bias", !text.prompts[i].bias.empty());
    }
}
// The MOSS operations whose plan is a template (design §11, MOSS): which MossStageSizes they read, and their
// inputs' sizes in them. Not templated when the op is the exact tier's for this request (a source or reference
// picture, CPU-prepared at the job's own size; an inpaint paste; a DiT with reference pictures or inpaint
// conditioning). `real`: the stage's inputs (a decode's latent says which pass it decodes: the base's first).
struct MossTemplateInputs {
    bool templated = false, latent = false, hires = false, prompts = false;
    std::vector<plan::Shape> inputs;
};
MossTemplateInputs moss_template_inputs(const std::string& op, const GenerateParams& request,
                                        const std::vector<torch::Tensor>& real, const MossStageSizes& s) {
    const plan::Shape base{1, 128, s.latent_h, s.latent_w}, hires{1, 128, s.hires_h, s.hires_w};
    const auto text = [&] {
        return plan::Shape{1, s.offset(s.prompt_tokens.size()), real.at(0).size(2)};
    };
    if (op == "moss_text_encode") return {true, false, false, true, {}};
    if (op == "moss_init_latent") return {request.init_image.empty(), true, false, false, {}};
    if (op == "moss_dit_sample" || op == "moss_dit_sample_hires") {
        if (!request.ref_images.empty() || real.size() != 2 || real[0].dim() != 3) return {};
        return op == "moss_dit_sample" ? MossTemplateInputs{true, true, false, true, {text(), base}}
                                       : MossTemplateInputs{true, false, true, true, {text(), hires}};
    }
    if (op == "moss_vae_decode") {
        if (MossPipeline::decode_pastes_inpaint(request) || real.size() != 1) return {};
        if (plan::traced_values(base) == real[0].sizes().vec()) return {true, true, false, false, {base}};
        return {true, false, true, false, {hires}};
    }
    if (op == "moss_hires_encode") return {true, false, true, false, {{1, 3, s.hires_h * 16, s.hires_w * 16}}};
    if (op == "moss_hires_latent") return {true, true, true, false, {base}};
    return {};
}
void key_anima_image(plan::PlanRequest& request, const PreparedAnimaImage* image) {
    auto& key = request.key;
    key.flag("anima_image", image != nullptr);
    if (!image) return;
    key.count("anima_image.width", image->width).count("anima_image.height", image->height)
       .flag("anima_image.full_res", image->box.full_res).count("anima_image.x1", image->box.x1)
       .count("anima_image.y1", image->box.y1).count("anima_image.x2", image->box.x2)
       .count("anima_image.y2", image->box.y2);
    for (const auto& [name, tensor] : {std::pair{"anima_image.original", &image->original},
                                       std::pair{"anima_image.cropped", &image->cropped},
                                       std::pair{"anima_image.mask_original", &image->mask_original},
                                       std::pair{"anima_image.mask_cropped", &image->mask_cropped}})
        (void)request.strided_tensor(name, *tensor);
}
// The stage's model reference: the builders name it in their component keys. (The label is the requesting
// checkpoint's name: free text, its digest.)
void key_reference(plan::PlanKey& key, const Stage& stage) {
    const auto reference = stage.model_ref();
    ContentDigest label;
    label.field(reference.label);
    key.count("ref.family", static_cast<int>(reference.family)).count("ref.subkind", static_cast<int>(reference.subkind))
       .digest("ref.label", label.finish());
}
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
        memory.finish(operators, operators.output_bytes);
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
    // text_plans reads the family, the text encoder (its layout; its contents and the stage's model reference
    // name the plans' components), the prompt lengths (every Anima prompt's, or the one prompt's tokens) and
    // the LoRA factors. Prepared host owners are attached to the returned copies, never kept by the cache.
    plan::PlanRequest request{plan::PlanKey("image", stage.op_tag(), card.cuda_index(), 0)};
    auto& key = request.key;
    request.templated = false;   // (replayed by ResourceLiveness, not on Dims: the exact tier)
    key.count("dtype", static_cast<std::int64_t>(dtype)).count("max_depth", max_depth)
       .count("family", static_cast<std::int64_t>(prepared.family))
       .count("tokens", static_cast<std::int64_t>(prepared.text_tokens.size()));
    plan::key_content(key, "text_encoder", prepared.bundle.text_encoder);
    key_reference(key, stage);
    key.flag("anima_text", prepared.anima_text != nullptr);
    if (prepared.anima_text) key_anima_text(key, *prepared.anima_text);
    key.digest("text_lora_factors", factors ? factors->key().hash.digest.hex() : std::string());
    request.trace = [&](std::span<const plan::Dim>) {
        return plan::drafts_of(text_plans(stage, card, prepared, dtype, max_depth, factors.get()));
    };
    request.finish = [&](std::vector<StageResourcePlan>& plans) {
        if (factors)
            for (auto& plan : plans) plan.prepared_models.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors));
    };
    return plan::plan_stage(request);
}

std::vector<StageResourcePlan> image_family_resource_plans(
    const Stage& stage, const Gpu& card, const std::vector<torch::Tensor>& inputs,
    int width, int height) {
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    if (!prepared) throw std::logic_error("image resource planning preceded host metadata preparation");
    const auto& op = stage.op_tag();
    const bool text_op = op.find("text_encode") != std::string::npos;
    // (a text stage of every family but MOSS, whose replay is its own: the one text entry, one cached plan)
    if (text_op && prepared->family != ModelFamily::Moss) return diffusion_text_resource_plans(stage, card, *prepared);
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("image resource planning has no dispatcher");
    const auto dtype = prepared->family == ModelFamily::Anima || prepared->family == ModelFamily::Moss
        ? c10::kBFloat16 : dispatcher->config().inference_dtype;
    const int max_depth = std::max(1, dispatcher->defaults().prefetch_depth);
    const auto factors = prepared->text_lora_factors ? prepared->text_lora_factors->snapshot() : nullptr;
    const bool dit_op = op.find("dit_sample") != std::string::npos;
    // The key names what the builders read: the settings below, the weights (their layouts; their contents
    // and the stage's model reference, which the builders name in their component keys), the prepared prompt
    // layout and source picture, the stage's inputs, and the job's settings for the replays that read the job.
    // (The Anima and MOSS replays size their operators against the card's whole memory: the key's workspace.)
    plan::PlanRequest plan_request{plan::PlanKey("image", op, card.cuda_index(), card.total_vram_bytes())};
    auto& key = plan_request.key;
    plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height);
    key.count("dtype", static_cast<std::int64_t>(dtype)).count("max_depth", max_depth)
       .count("family", static_cast<std::int64_t>(prepared->family))
       .flag("anima_stream", runtime_tuning().stream_always("anima_dit"))
       .flag("anima_vae_stream", runtime_tuning().stream_always("anima_vae"))
       .count("prefetch_override", runtime_tuning().prefetch_depth_override)
       .count("vae_tile_batch_default", dispatcher->defaults().vae_tile_batch)
       .flag("anima_fp8", runtime_tuning().anima.fp8_enabled);
    plan::key_content(key, "primary", prepared->bundle.primary);
    plan::key_content(key, "text_encoder", prepared->bundle.text_encoder);
    plan::key_content(key, "vae", prepared->bundle.vae);
    key.count("tokens", static_cast<std::int64_t>(prepared->text_tokens.size()));
    key.digest("text_lora_factors", factors ? factors->key().hash.digest.hex() : std::string());
    key.count("inputs", static_cast<std::int64_t>(inputs.size()));
    key_reference(key, stage);
    // (the LoRAs: their layouts and contents, which the plans' component keys name)
    plan::key_loras(key, prepared->loras);
    key.digest("lora_stack", resolved_stack_sig(prepared->loras));
    // (each only for the stages whose plans read it: another stage's key would change, and miss, as the
    // master is published or released mid-job)
    if (dit_op)
        if (const auto master = prepared->anima_dit_weights ? prepared->anima_dit_weights->snapshot() : nullptr)
            key.digest("anima_dit", master->key().hash.digest.hex());
    if (text_op)
        if (const auto master = prepared->moss_text_weights ? prepared->moss_text_weights->snapshot() : nullptr)
            key.digest("moss_text_master", master->key().hash.digest.hex());
    // (the [anima] settings the replay reads, reloadable live)
    const auto& anima = runtime_tuning().anima;
    key.flag("anima_sage", anima.sage_enabled).flag("anima_fused", anima.fused_kernels)
       .flag("anima_cfg_interval", anima.cfg_interval_enabled).flag("fbcache", fbcache_enabled());
    // The job's settings. Only the Anima and MOSS replays read the job itself; the other families' text
    // and placeholder plans, asked for after their job is gone (a cancel racing a claim), are keyed without it.
    const auto owner = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
    const bool reads_job = prepared->family == ModelFamily::Moss
        || (prepared->family == ModelFamily::Anima && !text_op);
    if (!owner && reads_job) throw std::logic_error("image resource planning lost its owning job");
    // A templated MOSS op (moss_template_inputs): its sizes are symbols, its inputs made at them, checked here
    // against the stage's real inputs (a difference: the exact tier, logged).
    MossTemplateInputs moss_template;
    std::vector<plan::PlanSize> moss_symbols;   // latent h, w, hires h, w, then each prompt's tokens
    if (prepared->family == ModelFamily::Moss) {
        auto own = owner->params();
        own.prepared_host = prepared;
        const auto sizes = MossPipeline::request_sizes(own);
        moss_template = moss_template_inputs(op, own, inputs, sizes);
        if (moss_template.templated) {
            bool matches = moss_template.inputs.size() == inputs.size();
            for (std::size_t i = 0; matches && i < inputs.size(); ++i)
                matches = inputs[i].is_contiguous()
                    && plan::traced_values(moss_template.inputs[i]) == inputs[i].sizes().vec();
            if (!matches) {
                spdlog::warn("[plan] MOSS {}: the stage's inputs differ from the request's sizes; planned exactly", op);
                moss_template = {};
            }
        }
        if (moss_template.templated) {
            // The sizes the op reads are symbols (PlanRequest::size: a 0 or 1 a key count); the rest key counts
            // and constants, so a stray read of one is never unsound.
            const auto add = [&](const std::string& name, const plan::Dim& value, bool symbol) {
                if (symbol) moss_symbols.push_back(plan_request.size(name, value.value()));
                else {
                    key.count(name, value.value());
                    moss_symbols.push_back({-1, value.value()});
                }
            };
            add("moss.latent_h", sizes.latent_h, moss_template.latent);
            add("moss.latent_w", sizes.latent_w, moss_template.latent);
            add("moss.hires_h", sizes.hires_h, moss_template.hires);
            add("moss.hires_w", sizes.hires_w, moss_template.hires);
            for (std::size_t i = 0; i < sizes.prompt_tokens.size(); ++i)
                add("moss.prompt." + std::to_string(i) + ".tokens", sizes.prompt_tokens[i], moss_template.prompts);
            // (each input's dtype, and the sizes no symbol holds: the decode's pass, the text's width)
            key.flag("moss.decode_hires", op == "moss_vae_decode" && moss_template.hires);
            for (std::size_t i = 0; i < inputs.size(); ++i)
                key.count("input." + std::to_string(i) + ".dtype", static_cast<std::int64_t>(inputs[i].scalar_type()))
                   .count("input." + std::to_string(i) + ".rank", inputs[i].dim());
            if (!inputs.empty() && op.find("dit_sample") != std::string::npos)
                key.count("moss.text_hidden", inputs[0].size(2));
            // (the VAE's tile candidates follow the picture's size: their list is structure)
            if (op == "moss_vae_decode" || op == "moss_hires_encode") {
                const auto tiles = MossPipeline::vae_tiles(own, width, height);
                key.count("moss_tiles", static_cast<std::int64_t>(tiles.size()));
                for (std::size_t i = 0; i < tiles.size(); ++i) key.count("moss_tile." + std::to_string(i), tiles[i]);
            }
        }
    }
    // Every other plan is the exact tier's (the Anima and SDXL-family model code is not on Dims yet): its
    // sizes and inputs in the key.
    plan_request.templated = moss_template.templated;
    key.flag("sized_by_symbols", moss_template.templated);
    if (!moss_template.templated) {
        key.count("width", width).count("height", height);
        for (std::size_t i = 0; i < inputs.size(); ++i)
            (void)plan_request.strided_tensor("input." + std::to_string(i), inputs[i]);
    }
    key.flag("reads_job", reads_job);
    if (reads_job) key_generate_request(key, owner->params(), !moss_template.templated);
    key.flag("anima_text", prepared->anima_text != nullptr);
    if (prepared->anima_text) key_anima_text(key, *prepared->anima_text);
    const auto storage = stage.retain_host_preparation();
    key_anima_image(plan_request, storage ? storage->anima_image.get() : nullptr);
    const auto plans_for = [&](const std::function<std::vector<StageResourcePlan>()>& build) {
        plan_request.trace = [&](std::span<const plan::Dim>) { return plan::drafts_of(build()); };
        return plan::plan_stage(plan_request);
    };
    if (prepared->family == ModelFamily::Moss) {
        // The prepared masters and factors identify the representation; the
        // geometry, prompt layout and inputs are in the key above.
        const auto factors_moss = prepared->dit_lora_factors ? prepared->dit_lora_factors->snapshot() : nullptr;
        key.digest("moss_lora", factors_moss ? factors_moss->key().hash.digest.hex() : std::string());
        // (a baked DiT master is its stack's own: its identity keys the plans
        // too, as does a stack this stage merges on its card)
        const auto dit_master = prepared->moss_dit_weights ? prepared->moss_dit_weights->snapshot() : nullptr;
        key.digest("moss_dit", dit_master ? dit_master->key().hash.digest.hex() : std::string());
        const auto pending = prepared->moss_bake ? prepared->moss_bake->pending() : nullptr;
        key.digest("moss_merge", pending ? pending->plan.key.hash.digest.hex() : std::string());
        key.flag("moss_text", prepared->moss_text != nullptr);
        if (prepared->moss_text) key_moss_text(key, *prepared->moss_text, !moss_template.templated);
        key.flag("moss_stream", runtime_tuning().stream_always("moss_dit"));
        // The daemon's MOSS settings shape the replay (attention path, negative
        // branch skip, guided steps) and the distilled variant swaps the sampler.
        const auto settings = moss_settings();
        key.flag("moss_sage", settings.sage).real("moss_cfg_low", settings.cfg_interval_low)
           .real("moss_cfg_high", settings.cfg_interval_high);
        const auto key_layers = [&](const std::string& name, const std::vector<int>& layers) {
            key.count(name, static_cast<std::int64_t>(layers.size()));
            for (std::size_t i = 0; i < layers.size(); ++i) key.count(name + "." + std::to_string(i), layers[i]);
        };
        key_layers("moss_skip", settings.uncond_skip_layers);
        key_layers("moss_edit_skip", settings.edit_uncond_skip_layers);
        // (the First-Block-Cache changes how many steps the replay walks; the edit layout and adapter how
        // the references are prepared)
        key.flag("moss_fbcache", settings.fbcache).real("moss_fbcache_threshold", settings.fbcache_threshold)
           .count("moss_fbcache_warmup", settings.fbcache_warmup)
           .count("moss_fbcache_max_skips", settings.fbcache_max_consec_skips)
           .count("moss_fbcache_taylor", settings.fbcache_taylor_order)
           .choice("moss_edit_layout", settings.edit_layout).flag("moss_edit_adapter", moss_edit_available());   // (the replay's own test)
        plan::key_content(key, "moss_distill", prepared->bundle.moss_distill_time);
        auto request = owner->params();
        request.prepared_host = prepared;
        request.resolved_loras = prepared->loras;
        if (storage) request.prepared_anima_image = storage->anima_image;
        std::deque<StageResourcePlan> traced;   // (the drafts' plans, alive until plan_stage returns)
        plan_request.trace = [&](std::span<const plan::Dim> symbols) {
            if (!moss_template.templated) {
                std::vector<torch::Tensor> metadata;
                for (const auto& input : inputs) metadata.push_back(fb::meta_like(input));
                return MossPipeline::resource_plans(stage, card, metadata, nullptr, request, width, height, traced);
            }
            MossStageSizes sizes;
            sizes.latent_h = moss_symbols[0].in(symbols);
            sizes.latent_w = moss_symbols[1].in(symbols);
            sizes.hires_h = moss_symbols[2].in(symbols);
            sizes.hires_w = moss_symbols[3].in(symbols);
            for (std::size_t i = 4; i < moss_symbols.size(); ++i) sizes.prompt_tokens.push_back(moss_symbols[i].in(symbols));
            const auto shapes = moss_template_inputs(op, request, inputs, sizes).inputs;
            std::vector<torch::Tensor> metadata;
            for (std::size_t i = 0; i < inputs.size(); ++i) metadata.push_back(fb::meta_input(inputs[i], shapes.at(i)));
            return MossPipeline::resource_plans(stage, card, metadata, &sizes, request, width, height, traced);
        };
        // A denoise draft is its replay's work: scaled to the run's forwards on every answer (with reference
        // pictures the builder scales it, as the exact tier's).
        if (dit_op && request.ref_images.empty())
            plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
                MossPipeline::scale_denoise_plans(plans, request, op == "moss_dit_sample_hires");
            };
        auto moss_plans = plan::plan_stage(plan_request);
        // The prepared masters (and the DiT's LoRA factors) ride each attempt's
        // plans; the loaders read them from the committed plan.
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
            for (const auto& held : owners) plan.prepared_models.push_back(held);
        return moss_plans;
    }
    auto plans = plans_for([&] {
        if (prepared->family == ModelFamily::Anima) {
            auto request = owner->params();
            request.prepared_host = prepared;
            request.resolved_loras = prepared->loras;
            // The image stages' plans replay the VAE encode over the CPU-
            // prepared pixels, exactly as execution does (params_copy_for).
            // Planning without them threw "Anima image GPU stage has no
            // CPU-prepared inputs" for EVERY Anima img2img: 0 of 29 finished
            // across the fleet on 2026-09-22.
            if (storage) request.prepared_anima_image = storage->anima_image;
            return AnimaPipeline::resource_plans(stage, card, inputs, request, width, height);
        }
        StageResourcePlan pending;
        pending.representation = "image-family-operator-migration";
        return std::vector<StageResourcePlan>{std::move(pending)};
    });
    if (prepared->family == ModelFamily::Anima && dit_op) {
        const auto weights = prepared->anima_dit_weights ? prepared->anima_dit_weights->snapshot() : nullptr;
        if (!weights) throw std::logic_error("Anima plan lost prepared DiT ownership");
        for (auto& plan : plans) plan.prepared_models.push_back(weights);
    }
    return plans;
}

}  // namespace foxburrow
