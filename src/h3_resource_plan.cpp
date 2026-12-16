#include "foxburrow/h3_attn_profile.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/h3_latent_upscaler.hpp"
#include "foxburrow/h3_resource_plan.hpp"
#include "foxburrow/h3_vae_load.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/fbcache.hpp"
#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/work_queue.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

namespace foxburrow {
namespace {
const torch::Device meta(torch::kMeta);
struct Storage {
    std::vector<SlotTensor> tensors;
    std::unordered_set<const c10::StorageImpl*> allocations;
    void add(const std::string& name, const torch::Tensor& tensor) {
        if (!tensor.defined() || !tensor.is_meta() || !tensor.numel()) return;
        if (!allocations.insert(tensor.storage().unsafeGetStorageImpl()).second) return;
        auto shape = tensor.sizes().vec();
        if (tensor.storage().nbytes() != tensor.nbytes())
            shape = {static_cast<int64_t>(tensor.storage().nbytes() / tensor.element_size())};
        tensors.push_back({name, tensor.scalar_type(), std::move(shape), 0, 0});
    }
    void module(torch::nn::Module& model, const std::string& prefix = {}) {
        for (const auto& item : model.named_parameters(true)) add(prefix + item.key(), item.value());
        for (const auto& item : model.named_buffers(true)) add(prefix + item.key(), item.value());
        for (const auto& item : model.named_modules()) {
            if (const auto linear = std::dynamic_pointer_cast<nn::LinearImpl>(item.value())) {
                add(prefix + item.key() + ".pre_quant_scale", linear->pre_quant_scale);
                std::size_t index = 0;
                for (const auto& factor : linear->loras) {
                    const auto key = prefix + item.key() + ".lora." + std::to_string(index++);
                    add(key + ".A", factor.A); add(key + ".B", factor.B);
                    add(key + ".D", factor.D); add(key + ".bias", factor.bias_delta);
                }
            }
            if (const auto adaln = std::dynamic_pointer_cast<H3AdalnProjImpl>(item.value())) {
                add(prefix + item.key() + ".lora_a", adaln->lora_a);
                add(prefix + item.key() + ".lora_b", adaln->lora_b);
            }
        }
    }
    std::size_t bytes() const { return tensor_layout(tensors).bytes; }
};
void add_branch(Storage& storage, const std::string& prefix, const H3VdnBranchImpl& branch) {
    const std::vector<std::pair<std::string, torch::Tensor>> values = {
        {"softmax_gate_w",branch.softmax_gate_w},{"softmax_gate_b",branch.softmax_gate_b},
        {"to_out_linear_w",branch.to_out_linear_w},{"to_out_linear_fp8",branch.to_out_linear_fp8},
        {"to_out_linear_scale",branch.to_out_linear_scale},{"alpha_down_w",branch.alpha_down_w},
        {"alpha_up_w",branch.alpha_up_w},{"alpha_A_log",branch.alpha_A_log},{"alpha_dt_bias",branch.alpha_dt_bias},
        {"beta_w",branch.beta_w},{"gate_down_w",branch.gate_down_w},{"gate_up_w",branch.gate_up_w},
        {"gate_up_b",branch.gate_up_b},{"norm_w",branch.norm_w},{"k_sp_w",branch.k_sp_w},
        {"k_tm_w",branch.k_tm_w},{"v_sp_w",branch.v_sp_w},{"v_tm_w",branch.v_tm_w}};
    for (const auto& [name, tensor] : values) storage.add(prefix + name, tensor);
}
std::size_t output_storage(const std::vector<torch::Tensor>& outputs) {
    Storage storage;
    for (std::size_t i = 0; i < outputs.size(); ++i) storage.add(std::to_string(i), outputs[i]);
    return storage.bytes();
}
void finish_trace(StageResourcePlan& plan, const MetaAllocationTraceScope& trace,
                  const std::vector<torch::Tensor>& outputs) {
    plan.output_bytes = output_storage(outputs);
    plan.workspace_reuse_bytes = trace.graph_pool_bytes();
    const auto assigned = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
    plan.activation_bytes = trace.peak_bytes() > assigned ? trace.peak_bytes() - assigned : 0;
    plan.complete = true;
}
std::string component_kind(ModelSubkind component) {
    switch(component) {
        case ModelSubkind::H3Text: return "h3_text";
        case ModelSubkind::H3Dit: return "h3_dit";
        case ModelSubkind::H3VideoVae: return "h3_video_vae";
        case ModelSubkind::H3AudioVae: return "h3_audio_vae";
        default: throw std::logic_error("invalid H3 representation component");
    }
}
void identify(StageResourcePlan& plan, const Stage& stage, const PreparedGenerateHost& prepared,
              ModelSubkind component, c10::ScalarType dtype) {
    auto reference = stage.model_ref(); reference.subkind = component;
    plan.retained_components = {{reference, component_representation_hash(
        h3_component_payload(prepared, component, plan.streamed, plan.prefetch_depth),
        dtype, component_kind(component))}};
}
std::vector<StageResourcePlan> modes(StageResourcePlan resident, const Stage& stage,
    const PreparedGenerateHost& prepared, ModelSubkind component, c10::ScalarType dtype,
    const std::vector<Storage>& blocks, int maximum_depth, bool force_stream,
    std::size_t loader_entry_bytes = 0,
    const StageResourcePlan* streamed_workspace = nullptr) {
    std::size_t streamed_bytes = 0;
    ModuleLayout maximum;
    for (const auto& block : blocks) {
        const auto layout = tensor_layout(block.tensors);
        streamed_bytes = checked_resource_add(streamed_bytes, layout.bytes);
        if (layout.bytes > maximum.bytes) maximum = layout;
    }
    if (loader_entry_bytes > maximum.bytes)
        maximum = tensor_layout({{"loader-storage", torch::kUInt8,
                                  {static_cast<std::int64_t>(loader_entry_bytes)}}});
    std::vector<StageResourcePlan> alternatives;
    resident.initial_h2d_bytes = resident.resident_weights_bytes;
    identify(resident, stage, prepared, component, dtype);
    if (!force_stream) alternatives.push_back(resident);
    for (int depth = 1; depth <= std::min<int>(maximum_depth, blocks.size()); ++depth) {
        if (!maximum.bytes || streamed_bytes > resident.resident_weights_bytes) break;
        auto streamed = resident;
        if (streamed_workspace) {
            streamed.workspace_reuse_bytes = streamed_workspace->workspace_reuse_bytes;
            streamed.activation_bytes = streamed_workspace->activation_bytes;
            streamed.output_bytes = streamed_workspace->output_bytes;
        }
        streamed.streamed = true; streamed.prefetch_depth = depth;
        streamed.representation += ":stream:" + std::to_string(depth);
        streamed.resident_weights_bytes -= streamed_bytes;
        streamed.resident_load_layouts.clear();
        streamed.streaming_layouts = {{component == ModelSubkind::H3Text ? "qwen3-layer" : "h3-block",
                                        maximum.hash, maximum.bytes}};
        streamed.streaming_ring_bytes = checked_resource_mul(maximum.bytes, static_cast<std::size_t>(depth + 1));
        streamed.initial_h2d_bytes = streamed.resident_weights_bytes;
        streamed.h2d_bytes_per_forward = streamed_bytes;
        identify(streamed, stage, prepared, component, dtype);
        alternatives.push_back(std::move(streamed));
    }
    return alternatives;
}

}

// THE DiT's PLAN IS MADE FOR A BUCKET OF PROMPT LENGTHS. The prompt's text
// rows are part of the DiT's joint sequence: 0.35-0.6 MiB of planned peak per
// token at 480x608 (60 tokens 1,713 MiB, 6,000 tokens 4,395 MiB; glucose,
// 2026-12-16), so a plan for the longest prompt would hold gigabytes for an
// ordinary one -- and keyed on the exact count, nearly every job built its own
// (~0.46 s on the stage's path). The plan is traced at the length rounded up
// to a multiple of this, so it holds at most 127 tokens more than the step
// uses (~64 MiB) and every prompt in the bucket shares it. The step itself
// runs at its real length. (Owner, 2026-12-16: 128.)
constexpr int64_t kH3DitTextBucket = 128;

std::vector<StageResourcePlan> h3_resource_plans(const Stage& stage, const Gpu& card,
                                               const std::vector<torch::Tensor>& given_inputs) {
    // (the encoder's plan reads the card's live NVENC pool -- an idle session, the measured session size --
    // so it is never a shared plan; it costs nothing to make)
    if (stage.op_tag() == "h3_encode_video")
        return std::vector<StageResourcePlan>{video_encoder_resource_plan(inputs, card.cuda_index())};
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    const auto job = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
    const auto* dispatcher = dispatcher_for_generate();
    if (!prepared || !prepared->h3_inputs || !job || !dispatcher)
        throw std::logic_error("H3 resource planning requires prepared source and input metadata");
    const auto& req = job->params();
    const auto geometry = MinimaxH3Pipeline::geometry_for(req);
    // The DiT's inputs at its bucket's text length (kH3DitTextBucket): the
    // packs rebuilt for that many text rows, the text states and tags padded
    // to it. Everything below, key and trace, reads these.
    const bool dit = stage.op_tag() == "h3_dit_sample";
    const int64_t text_tokens = prepared->h3_inputs->text->tokens;
    const int64_t text_bucket = (text_tokens + kH3DitTextBucket - 1) / kH3DitTextBucket * kH3DitTextBucket;
    std::shared_ptr<PreparedH3Inputs> bucketed;
    std::vector<torch::Tensor> bucketed_inputs;
    if (dit) {
        const auto& exact = *prepared->h3_inputs;
        const auto config = MinimaxH3DiTImpl::config_from_file(prepared->bundle.primary.header());
        bucketed = std::make_shared<PreparedH3Inputs>(exact);
        bucketed->pack = h3_build_pack(config, req, MinimaxH3Pipeline::base_geometry_for(req), {}, text_bucket,
                                       exact.references);
        if (exact.refine) {
            auto refine = std::make_shared<PreparedH3Inputs>(*exact.refine);
            refine->pack = h3_build_pack(config, req, geometry, {}, text_bucket, exact.refine->references);
            bucketed->refine = std::move(refine);
        }
        bucketed_inputs = given_inputs;
        // (the text states [1, tokens, hidden] and tags [.., tokens]: only their shapes are read)
        const auto padded = [&](const torch::Tensor& tensor, int64_t dim) {
            if (!tensor.defined() || tensor.dim() <= dim || tensor.size(dim) != text_tokens)
                throw std::logic_error("H3 DiT plan: a text input does not have the prompt's length");
            auto sizes = tensor.sizes().vec();
            sizes[static_cast<std::size_t>(dim)] = text_bucket;
            return torch::empty(sizes, tensor.options().device(torch::kMeta));
        };
        if (bucketed_inputs.size() < 2) throw std::logic_error("H3 DiT text inputs missing");
        bucketed_inputs[0] = padded(bucketed_inputs[0], 1);
        bucketed_inputs[1] = padded(bucketed_inputs[1], bucketed_inputs[1].dim() - 1);
    }
    const auto& cpu = bucketed ? *bucketed : *prepared->h3_inputs;
    const auto& inputs = bucketed ? bucketed_inputs : given_inputs;
    const auto dtype = torch::kBFloat16;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    std::ostringstream key;
    key << std::setprecision(std::numeric_limits<double>::max_digits10);
    key << stage.op_tag() << ':' << card.cuda_index() << ':' << static_cast<int>(dtype) << ':' << workspace;
    // The short-video resident-only choice depends on what the card can give
    // a stage (its budget, less what its tagger holds). Read ONCE: the key
    // and the choices below must be of the same figure.
    const auto placeable = card.placeable_vram();
    key << ':' << placeable;
    key << ':' << std::quoted(stage.model_ref().label);
    // (the LoRAs' contents too, not only their names: a file replaced under its name changes the plan)
    key << ':' << prepared->request_signature << ':' << resolved_stack_sig(prepared->loras)
        << ':' << geometry.width << ':' << geometry.height
        << ':' << geometry.frames << ':' << geometry.output_frames << ':' << geometry.fps
        << ':' << (dit ? text_bucket : text_tokens) << ':' << req.steps << ':' << req.sampler;
    key << ':' << req.scheduler << ':' << req.fbcache_override
        << ':' << !req.init_image.empty() << ':' << !req.end_image.empty()
        << ':' << prepared->bundle.h3_auxiliary_identity;
    const auto tensor_key = [&](const torch::Tensor& tensor) {
        key << ":tensor:" << tensor.defined();
        if (!tensor.defined()) return;
        // Operator metadata depends on layout, not where the ready tensor is
        // currently stored. Omitting device and storage offset lets an exact
        // CPU shape forecast populate the same template while its producer is
        // still running; execution input transfer remains priced separately.
        key << ':' << static_cast<int>(tensor.scalar_type()) << ':' << tensor.dim();
        for (const auto value : tensor.sizes()) key << ':' << value;
        key << ":strides";
        for (const auto value : tensor.strides()) key << ':' << value;
    };
    // Equal total token counts do not imply equal vision or embedding graphs.
    // Key the actual prepared structure without retaining its host storage.
    // (Not the DiT's: it reads the text only as its states, keyed below at
    // the bucket's length.)
    if (!dit) {
        key << ":images:" << cpu.text->images.size();
        for (const auto& image : cpu.text->images) {
            key << ':' << image.grid_h << ':' << image.grid_w;
            tensor_key(image.patches);
        }
        key << ":pieces:" << cpu.text->pieces.size();
        for (const auto& piece : cpu.text->pieces) {
            key << ':' << piece.image;
            tensor_key(piece.ids);
        }
        tensor_key(cpu.text->positions); tensor_key(cpu.text->tags); tensor_key(cpu.text->visual_mask);
    }
    tensor_key(cpu.pack.position_ids); tensor_key(cpu.pack.mod_tag); tensor_key(cpu.pack.t_class);
    key << ":segments:" << cpu.pack.segments.size();
    for (const auto& segment : cpu.pack.segments)
        for (const auto value : segment) key << ':' << value;
    key << ":pack:" << cpu.pack.text_len << ':' << cpu.pack.cond_rows << ':' << cpu.pack.audio_rows
        << ':' << cpu.pack.video_rows << ':' << cpu.pack.audio_start << ':' << cpu.pack.video_start
        << ':' << cpu.pack.total << ':' << cpu.pack.lat_t << ':' << cpu.pack.lat_h
        << ':' << cpu.pack.lat_w << ':' << cpu.pack.audio_t << ':' << cpu.pack.has_visual_cond
        << ':' << cpu.pack.has_audio_cond << ":keyframes:" << cpu.keyframes.size();
    for (const auto& frame : cpu.keyframes) tensor_key(frame);
    key << ":references:" << cpu.references.size() << ':' << cpu.pack.ref_rows;
    for (const auto& reference : cpu.references) tensor_key(reference);
    tensor_key(cpu.condition_noise); tensor_key(cpu.video_noise); tensor_key(cpu.audio_noise);
    // A two-pass request's second pass: its own layout, pictures and steps,
    // and the upscaler between the two.
    key << ":refine:" << static_cast<bool>(cpu.refine)
        << (dynamic_cast<const H3RefinePass*>(&stage) != nullptr ? ":second-pass" : ":first-pass");
    if (cpu.refine) {
        const auto& refine = *cpu.refine;
        key << ':' << runtime_tuning().h3_upscaler << ':' << refine.sigmas.size();
        tensor_key(refine.pack.position_ids); tensor_key(refine.pack.mod_tag); tensor_key(refine.pack.t_class);
        for (const auto& segment : refine.pack.segments)
            for (const auto value : segment) key << ':' << value;
        key << ':' << refine.pack.cond_rows << ':' << refine.pack.ref_rows << ':' << refine.pack.video_rows
            << ':' << refine.pack.total << ':' << refine.pack.lat_h << ':' << refine.pack.lat_w;
        for (const auto& frame : refine.keyframes) tensor_key(frame);
        for (const auto& reference : refine.references) tensor_key(reference);
        tensor_key(refine.condition_noise); tensor_key(refine.video_noise);
    }
    // FPS controls the mandatory resident-only <=5s alternatives. Runtime
    // settings change operators, cache storage and streaming representations;
    // a template from the previous policy must never survive those changes.
    const auto& tuning = runtime_tuning();
    key << ":runtime:" << tuning.h3_sage << ':' << tuning.h3_sage3
        << ':' << tuning.h3_attn_window << ':' << tuning.h3_vdn
        << ':' << tuning.h3_vdn_fp8_out << ':' << tuning.h3_vdn_split_window
        << ':' << tuning.h3_vdn_fused_window << ':' << tuning.h3_vdn_min_frames
        << ":veda:" << tuning.h3_veda_for(req.model) << ':' << tuning.h3_veda_predictor
        << ':' << tuning.h3_fbcache << ':' << tuning.h3_fbcache_threshold
        << ':' << tuning.h3_fbcache_warmup << ':' << tuning.h3_fbcache_max_consec_skips
        << ':' << tuning.h3_fbcache_taylor_order << ':' << tuning.h3_stream_text_encoder
        << ':' << tuning.h3_attn_profile << ':' << tuning.h3_attn_profile_block
        << ':' << tuning.h3_text_prefetch_depth << ':' << tuning.prefetch_depth_override
        << ':' << tuning.stream_always("h3_dit") << ':' << req.flow_shift
        << ':' << at::globalContext().deterministicCuDNN()
        << ':' << at::globalContext().allowTF32CuDNN()
        << ':' << at::globalContext().allowTF32CuBLAS();
    for (const auto& source : {prepared->bundle.primary, prepared->bundle.text_encoder,
                              prepared->bundle.vae, prepared->bundle.audio_vae})
        if (source) key << ':' << source.content_tag();
    for (const auto& [weights, scale] : prepared->loras)
        key << ":lora:" << weights->content_payload().digest.hex() << '@' << scale;
    if (stage.op_tag() == "h3_text_encode") {
        const auto& cached = cpu.cached_text;
        key << ":embedding-cache=" << cached.has_value();
        if (cached) key << ':' << cached->states.nbytes() << ':'
                        << (cached->tags.defined() ? cached->tags.nbytes() : 0);
    }
    // Decode graphs depend on their actual latent and VAE representation, not
    // the prompt layout, sampler or DiT factors which produced that latent.
    // Keep the model label because the cached plan also carries its retention
    // reference, and keep operator policy and workspace in the trace identity.
    if (stage.op_tag() == "h3_vae_decode" || stage.op_tag() == "h3_audio_decode") {
        const bool video = stage.op_tag() == "h3_vae_decode";
        const auto& source = video ? prepared->bundle.vae : prepared->bundle.audio_vae;
        key.str(std::string{});
        key.clear();
        key << stage.op_tag() << ':' << card.cuda_index() << ':' << static_cast<int>(dtype)
            << ':' << workspace << ':' << std::quoted(stage.model_ref().label)
            << ':' << source.content_tag()
            << ':' << at::globalContext().deterministicCuDNN()
            << ':' << at::globalContext().allowTF32CuDNN()
            << ':' << at::globalContext().allowTF32CuBLAS();
        if (video) key << ":output_frames:" << geometry.output_frames
                       << ':' << geometry.out_width << ':' << geometry.out_height;
    }
    key << ":inputs:" << inputs.size();
    for (const auto& input : inputs) tensor_key(input);
    // H3's exact Meta trace is expensive enough that rebuilding it for every reroll cost almost a second on the
    // placement path: the key above is complete across jobs, so the plans are the burrow's, not the attempt's.
    return shared_resource_plans({"h3", stage.op_tag(), card.cuda_index(),
                                  "width=" + std::to_string(geometry.width) + " height=" + std::to_string(geometry.height)},
                                 key.str(), [&] {
        torch::NoGradGuard no_grad;
        if (stage.op_tag() == "h3_vae_decode") {
            if (inputs.size() != 1)
                throw std::logic_error("H3 video decode input geometry missing");
            const auto& source = prepared->bundle.vae;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3VideoVae, dtype);
            const WeightSource weights(host);
            const auto config = MinimaxH3VideoVAEImpl::config_from_file(weights);
            const auto latent = inputs.front().to(meta);
            const auto build = [&](int64_t tile) {
                StageResourcePlan candidate;
                candidate.representation = tile
                    ? "h3_vae_decode:prepared:tile=" + std::to_string(tile)
                    : "h3_vae_decode:prepared:untiled";
                candidate.tile_width = candidate.tile_height = static_cast<int>(tile);
                MetaOperatorPlanningScope operators(card.cuda_index(), candidate, workspace);
                MinimaxH3VideoVAE model{nullptr};
                { ShapeModuleConstructionScope shape; model = MinimaxH3VideoVAE(config); }
                MetaAllocationTraceScope trace(512, true);
                model->load(weights, meta, torch::kFloat16);
                const auto layout = h3_vae_resident_layout(*model);
                candidate.resident_weights_bytes = layout.bytes;
                candidate.resident_load_layouts.push_back(
                    {"h3-video-vae", layout.hash, layout.bytes});
                auto pixels = model->decode(latent, tile);
                auto clip = pixels.squeeze(0).permute({1, 0, 2, 3})
                    .add_(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
                if (clip.size(0) > geometry.output_frames)
                    clip = clip.narrow(0, 0, geometry.output_frames);
                if (geometry.out_height != geometry.height || geometry.out_width != geometry.width)
                    clip = clip.narrow(2, (geometry.height - geometry.out_height) / 2, geometry.out_height)
                               .narrow(3, (geometry.width - geometry.out_width) / 2, geometry.out_width);
                auto output = clip.contiguous();
                finish_trace(candidate, trace, {output});
                candidate.initial_h2d_bytes = candidate.resident_weights_bytes;
                identify(candidate, stage, *prepared, ModelSubkind::H3VideoVae, dtype);
                return candidate;
            };
            // This decoder normalizes positions within each spatial window.
            // Its trained 256px window is part of the model, not an optional
            // memory optimization. Full-frame attention changes the output.
            const bool needs_windows = config.tile_size < geometry.width
                                    || config.tile_size < geometry.height;
            return std::vector<StageResourcePlan>{
                build(needs_windows ? config.tile_size : 0)};
        }
        StageResourcePlan plan;
        plan.representation = stage.op_tag() + ":prepared";
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
        if (stage.op_tag() == "h3_text_encode") {
            const auto& source = prepared->bundle.text_encoder;
            if (const auto& cached = cpu.cached_text) {
                const auto state_bytes = cached->states.nbytes();
                const auto tag_bytes = cached->tags.defined() ? cached->tags.nbytes() : 0;
                plan.representation = "h3-text-embedding-cache";
                plan.output_bytes = checked_resource_add(
                    aligned_device_tensor_bytes(state_bytes),
                    aligned_device_tensor_bytes(tag_bytes));
                plan.initial_h2d_bytes = checked_resource_add(state_bytes, tag_bytes);
                plan.complete = true;
                return std::vector<StageResourcePlan>{std::move(plan)};
            }
            plan.required_absent_subkinds = {"h3_dit"};
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3Text, dtype);
            const WeightSource weights(host);
            MinimaxH3TextEncoder model{nullptr};
            auto config = MinimaxH3TextEncoderImpl::config_from_file(weights);
            config.include_vision = !cpu.text->images.empty();
            plan.representation += config.include_vision ? ":vision" : ":text-only";
            { ShapeModuleConstructionScope shape; model = MinimaxH3TextEncoder(config); }
            // Trace load scratch and the forward in the same execution pool.
            // Final weight allocations are excluded by the loader and declared
            // separately below; freed conversion buffers may be reused by the
            // forward exactly as they are during physical execution.
            MetaAllocationTraceScope trace(512, true);
            model->load(weights, source.path(), meta, dtype, false, 0);
            const auto resident_layout = h3_text_resident_layout(*model);
            plan.resident_weights_bytes = resident_layout.bytes;
            plan.resident_load_layouts.push_back({"h3-text", resident_layout.hash,
                                                  resident_layout.bytes});
            std::vector<Storage> blocks;
            for (const auto& layer : *model->llm->layers) { Storage block; block.module(*layer); blocks.push_back(std::move(block)); }
            const auto output = model->encode(*cpu.text);
            finish_trace(plan, trace, {output.states, output.tags});
            // A short video keeps the encoder resident -- but only when it CAN
            // be resident. Streaming is for when it is required, and a text
            // encoder larger than the card requires it at any length: the bf16
            // 32B encoder (HIGH quality) is ~64 GiB, so every 5 s HIGH job
            // offered only this resident plan, no card could hold it, and the
            // scheduler refused the job as structurally too large while the
            // same request at 10 s ran streamed (sucrose/glucose 2026-09-22..25:
            // five image-to-video HIGH jobs retried to cancellation). Same
            // capacity test the scheduler's structural check applies.
            const bool short_video = geometry.output_frames <= geometry.fps * 5 + 1;
            const auto capacity = placeable;
            if (short_video && (capacity == 0 || plan.total_bytes() <= capacity)) {
                plan.initial_h2d_bytes = plan.resident_weights_bytes;
                identify(plan, stage, *prepared, ModelSubkind::H3Text, dtype);
                return std::vector<StageResourcePlan>{std::move(plan)};
            }
            // Ring loaders never seed the execution workspace with resident
            // scale-conversion buffers. Trace the forward from an empty pool;
            // best-fit reuse depends on that initial allocation history.
            auto streamed_workspace = plan;
            {
                MetaOperatorPlanningScope forward_operators(card.cuda_index(), streamed_workspace, workspace);
                MetaAllocationTraceScope forward_trace(512, true);
                const auto streamed_output = model->encode(*cpu.text);
                finish_trace(streamed_workspace, forward_trace,
                             {streamed_output.states, streamed_output.tags});
            }
            Qwen3StreamingSource streamed_source;
            streamed_source.host = std::make_shared<Weights>(host);
            streamed_source.device = meta;
            streamed_source.dtype = dtype;
            const auto first = weights.get("model.layers.0.self_attn.q_proj.weight");
            streamed_source.nvfp4_weight_only = first && first->dtype == "U8";
            streamed_source.int8_convrot = first && first->dtype == "I8";
            std::size_t loader_entry_bytes = 0;
            for (std::size_t index = 0; index < model->llm->layers->size(); ++index)
                loader_entry_bytes = std::max(loader_entry_bytes,
                    qwen3_stream_layer_bytes(*model->llm->layers[index],
                        static_cast<int>(index), streamed_source));
            return modes(plan, stage, *prepared, ModelSubkind::H3Text, dtype, blocks,
                std::max(1, runtime_tuning().h3_text_prefetch_depth),
                runtime_tuning().h3_stream_text_encoder, loader_entry_bytes, &streamed_workspace);
        }
        if (stage.op_tag() == "h3_image_encode") {
            const auto& source = prepared->bundle.vae;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3VideoVae, dtype);
            const WeightSource weights(host);
            MinimaxH3VideoVAE model{nullptr};
            { ShapeModuleConstructionScope shape; model = MinimaxH3VideoVAE(MinimaxH3VideoVAEImpl::config_from_file(weights)); }
            MetaAllocationTraceScope trace(512, true);
            model->load(weights, meta, torch::kFloat16);
            const auto layout = h3_vae_resident_layout(*model);
            plan.resident_weights_bytes = layout.bytes;
            plan.resident_load_layouts.push_back({"h3-video-vae", layout.hash, layout.bytes});
            std::vector<torch::Tensor> rows;
            const auto config = MinimaxH3DiTImpl::config_from_file(prepared->bundle.primary.header());
            // Each pass's keyframes, then its ref2va references, as
            // stage_image_encode runs them.
            const auto encode_pass = [&](const PreparedH3Inputs& pass) {
                for (const auto& frame : pass.keyframes) {
                    auto encoded = model->encode(frame.to(meta));
                    auto row = minimax_h3_patchify_video(encoded.to(torch::kFloat32), config);
                    auto noise = pass.condition_noise.to(meta, row.scalar_type());
                    rows.push_back(row * MinimaxH3Geom::kVisualCondTimestep + noise * (1.0 - MinimaxH3Geom::kVisualCondTimestep));
                }
                for (std::size_t i = 0; i < pass.references.size(); ++i) {
                    auto encoded = model->encode(pass.references[i].to(meta));
                    auto row = minimax_h3_patchify_video(encoded.to(torch::kFloat32), config);
                    auto noise = pass.reference_noise.at(i).to(meta, row.scalar_type());
                    rows.push_back(row * MinimaxH3Geom::kVisualCondTimestep + noise * (1.0 - MinimaxH3Geom::kVisualCondTimestep));
                }
            };
            encode_pass(cpu);
            if (cpu.refine) encode_pass(*cpu.refine);
            auto output = rows.size() == 1 ? rows.front() : torch::cat(rows, 0);
            finish_trace(plan, trace, {output});
            plan.initial_h2d_bytes = plan.resident_weights_bytes;
            identify(plan, stage, *prepared, ModelSubkind::H3VideoVae, dtype);
            return std::vector<StageResourcePlan>{std::move(plan)};
        }
        if (stage.op_tag() == "h3_audio_decode") {
            const auto& source = prepared->bundle.audio_vae;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3AudioVae, dtype);
            const WeightSource weights(host);
            MinimaxH3AudioVAE model{nullptr};
            { ShapeModuleConstructionScope shape; model = MinimaxH3AudioVAE(MinimaxH3AudioVAEImpl::config_from_file(weights)); }
            if (inputs.size() != 1) throw std::logic_error("H3 audio decode input geometry missing");
            auto latent = inputs.front().to(meta);
            MetaAllocationTraceScope trace(512, true);
            model->load(weights, meta, torch::kFloat32);
            const auto layout = h3_vae_resident_layout(*model);
            plan.resident_weights_bytes = layout.bytes;
            plan.resident_load_layouts.push_back({"h3-audio-vae", layout.hash, layout.bytes});
            auto output = model->decode(latent).squeeze(0);
            finish_trace(plan, trace, {output});
            plan.initial_h2d_bytes = plan.resident_weights_bytes;
            identify(plan, stage, *prepared, ModelSubkind::H3AudioVae, dtype);
            return std::vector<StageResourcePlan>{std::move(plan)};
        }
        if (stage.op_tag() == "h3_dit_sample") {
            plan.required_absent_subkinds = {"h3_text"};
            const auto& source = prepared->bundle.primary;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3Dit, dtype);
            const WeightSource weights(host);
            const auto config = MinimaxH3DiTImpl::config_from_file(weights);
            MinimaxH3DiT model{nullptr};
            { ShapeModuleConstructionScope shape; model = MinimaxH3DiT(config); }
            model->load(weights, source.path(), meta, dtype);
            Storage base_storage;
            base_storage.module(*model);
            const auto base_layout = tensor_layout(base_storage.tensors);
            plan.resident_load_layouts.push_back({"h3-dit-base", base_layout.hash,
                                                   base_layout.bytes});
            if (runtime_tuning().h3_vdn)
                load_h3_vdn(*model, prepared->bundle.h3_vdn_branch, prepared->bundle.h3_vdn_adapter, meta, dtype);
            torch::Tensor grid;
            // (as the pipeline: the checkpoint's own curve when it carries one, else the grid file)
            if (!prepared->loras.empty()) {
                const auto table = weights.get("adaln_t_table"), mean = weights.get("adaln_mean"),
                           basis = weights.get("adaln_basis");
                if (table && mean && basis) {
                    // (the same fit the loader demands, so a checkpoint that cannot load is refused here)
                    if (table->shape.size() != 2 || basis->shape.size() != 2 || mean->shape.size() != 1
                        || table->shape[1] != basis->shape[0] || basis->shape[1] != mean->shape[0])
                        throw std::runtime_error("minimax-h3: adaln_basis/adaln_mean/adaln_t_table do not fit together");
                    // (its shape only: the planner traces, and minimax_h3_curve_grid_from_dit's product is
                    // [table rows, mean width])
                    grid = torch::empty({table->shape.front(), mean->shape.front()},
                                        torch::TensorOptions().dtype(torch::kFloat32).device(meta));
                } else if (prepared->bundle.h3_adaln_curve_grid) {
                    const auto file = prepared->bundle.h3_adaln_curve_grid.read();
                    const auto keys = file->keys();
                    if (keys.size() != 1) throw std::logic_error("H3 adaLN grid must contain one tensor");
                    grid = file->materialize_ready(keys.front(), torch::kFloat32).to(meta);
                }
            }
            {
                // The kept LoRA records are counted below with the module;
                // what attaching them costs on the way -- factor uploads and
                // a full-delta adapter's fp32 reconstruction -- is load
                // workspace, measured here (the LTX plan does the same).
                MetaAllocationTraceScope lora_trace(512);
                for (const auto& [factors, scale] : prepared->loras)
                    model->apply_lora(WeightSource(*factors), scale, meta, dtype, grid);
                plan.transient_load_bytes = checked_resource_add(plan.transient_load_bytes,
                    lora_trace.peak_bytes() - lora_trace.live_bytes());
            }
            Storage resident; resident.module(*model); resident.add("adaln_curve_grid", model->adaln_curve_grid_);
            std::vector<Storage> blocks;
            for (std::size_t i = 0; i < model->blocks_.size(); ++i) {
                const auto& block = model->blocks_[i];
                if (block->attn->vdn) add_branch(resident, "vdn." + std::to_string(i) + ".", *block->attn->vdn);
                Storage streamed;
                for (const auto& linear : {block->attn->qkv_proj, block->attn->out_proj, block->mlp->fc1, block->mlp->fc2}) {
                    for (const auto& value : linear->named_parameters()) streamed.add(std::to_string(streamed.tensors.size()), value.value());
                    for (const auto& value : linear->named_buffers()) streamed.add(std::to_string(streamed.tensors.size()), value.value());
                }
                blocks.push_back(std::move(streamed));
            }
            plan.resident_weights_bytes = resident.bytes();
            // One pass of the sampler, as MinimaxH3Pipeline::sample_pass runs
            // it: the request's steps at the base geometry, or (the second
            // pass's own stage) the upscaler's copy and forward, the mix, and
            // the few forwards at the full size.
            const bool refining = dynamic_cast<const H3RefinePass*>(&stage) != nullptr;
            if (refining && (!cpu.refine || inputs.size() < 4))
                throw std::logic_error("H3 second pass has no prepared inputs or no first-pass latent");
            const auto& stage_inputs = refining ? *cpu.refine : cpu;
            plan.forward_count = stage_inputs.sigmas.size() - 1;
            const double shift_v = req.flow_shift > 0 ? req.flow_shift : MinimaxH3Geom::kSigmaShiftVideo;
            if (inputs.size() < 2) throw std::logic_error("H3 DiT text inputs missing");
            const auto states = inputs[0].to(meta);
            const std::size_t condition_input = refining ? 4 : 2;
            const auto all_condition = inputs.size() > condition_input ? inputs[condition_input].to(meta) : torch::Tensor{};
            const auto base = MinimaxH3Pipeline::base_geometry_for(req);
            MetaAllocationTraceScope trace(512, true);
            torch::Tensor text, kept_audio;
            auto video = refining ? inputs[2].to(meta) : cpu.video_noise.to(meta);
            auto audio = refining ? inputs[3].to(meta) : cpu.audio_noise.to(meta);
            bool veda_planned = false;
            {
                const auto& grid = refining ? geometry : base;
                auto pack = stage_inputs.pack;
                const auto condition = pack.cond_rows > 0
                    ? all_condition.narrow(0, refining ? cpu.pack.cond_rows : 0, pack.cond_rows) : torch::Tensor{};
                FBCache cache;
                cache.active = refining ? false
                    : req.fbcache_override >= 0 ? req.fbcache_override == 1 : runtime_tuning().h3_fbcache;
                cache.threshold = runtime_tuning().h3_fbcache_threshold;
                cache.warmup_steps = runtime_tuning().h3_fbcache_warmup;
                cache.max_consec_skips = runtime_tuning().h3_fbcache_max_consec_skips;
                cache.taylor_order = runtime_tuning().h3_fbcache_taylor_order;
                cache.total_steps = static_cast<int>(stage_inputs.sigmas.size()) - 1;
                FBCacheScope cache_scope(&cache);
                H3AttnProfileCtx profile;
                profile.active = runtime_tuning().h3_attn_profile;
                profile.report_block = runtime_tuning().h3_attn_profile_block;
                profile.video_start = pack.video_start;
                profile.video_rows = pack.video_rows;
                profile.frame_rows = grid.lat_h * grid.lat_w / (config.patch_h * config.patch_w);
                profile.sim_window = runtime_tuning().h3_attn_window;
                H3AttnProfileScope profile_scope(&profile);
                H3VdnCtx vdn;
                vdn.enabled = runtime_tuning().h3_vdn && model->has_vdn() && grid.lat_t >= runtime_tuning().h3_vdn_min_frames;
                vdn.text_len = pack.text_len; vdn.video_start = pack.video_start; vdn.num_frames = grid.lat_t;
                vdn.tokens_per_frame = grid.frame_rows(); vdn.grid_h = grid.lat_h / config.patch_h;
                vdn.grid_w = grid.lat_w / config.patch_w;
                H3VdnScope vdn_scope(&vdn);
                pack.mod_tag = pack.mod_tag.to(meta); pack.t_class = pack.t_class.to(meta);
                auto rope = minimax_h3_rope(pack.position_ids, model->rope_inv_freq, meta, dtype);
                if (!text.defined()) text = model->refine_text(states[0].to(dtype));
                if (refining) {
                    const auto upscaler = H3LatentUpscaler::load(h3_dir() / runtime_tuning().h3_upscaler, meta);
                    const auto upscaled = upscaler->forward(video.to(torch::kFloat32)).to(video.scalar_type());
                    kept_audio = audio;
                    const auto noise = stage_inputs.video_noise.to(meta).to(upscaled.scalar_type());
                    video = noise * stage_inputs.sigmas.front() + upscaled * (1.0 - stage_inputs.sigmas.front());
                }
                // Veda sparse attention, under the pipeline's own conditions
                // (minimax_h3_pipeline.cpp): the predictor's device copy and every
                // tensor of the sparse path are part of this trace.
                H3VedaCtx veda;
                if (runtime_tuning().h3_veda_for(req.model)) {
                    H3VedaGeometry vg;
                    vg.seq_len = pack.total; vg.text_len = pack.text_len; vg.cond_rows = pack.cond_rows - pack.ref_rows;
                    vg.video_start = pack.video_start; vg.lat_t = grid.lat_t;
                    vg.grid_h = grid.lat_h / config.patch_h; vg.grid_w = grid.lat_w / config.patch_w;
                    (void)h3_veda_prepare(veda, h3_dir() / runtime_tuning().h3_veda_predictor, vg,
                                          config.num_heads, config.head_dim, config.num_layers, meta);
                }
                H3VedaScope veda_scope(&veda);
                veda_planned = veda_planned || veda.enabled;
                auto output = h3_integrate_latents(video, refining ? kept_audio : audio, stage_inputs.sigmas,
                    req.sampler, refining ? 1.0 : 4.0, h3_seed_plus(req.seed, refining ? 4 : 3), refining,
                    [&](const torch::Tensor& v, const torch::Tensor& a, double sigma, int step) {
                        cache.step = step;
                        profile.step = step;
                        return model->forward(v, refining ? kept_audio : a, condition, text, pack, rope,
                                              sigma, shift_v, shift_v / 4.0, refining);
                    });
                video = output.first;
                audio = refining ? kept_audio : output.second;
            }
            finish_trace(plan, trace, {video, audio});
            // What the forward holds at its fullest against what the reuse pool
            // grows to holding it (the pool hands a request the smallest free
            // block that fits and never splits one): the gap is what tensor
            // sizes that do not recur cost.
            {
                // The pool's blocks by size, largest total first.
                std::map<std::size_t, std::size_t> by_size;
                for (const auto bytes : current_meta_pool_slot_sizes()) ++by_size[bytes];
                std::vector<std::pair<std::size_t, std::size_t>> ranked(by_size.begin(), by_size.end());
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                    return a.first * a.second > b.first * b.second;
                });
                std::string blocks;
                for (std::size_t i = 0; i < ranked.size() && i < 12; ++i)
                    blocks += fmt::format("{}{}x{:.0f}", i ? " " : "", ranked[i].second, ranked[i].first / 1048576.0);
                spdlog::info("[minimax-h3] DiT plan on cuda:{}: {}x{} {} frames, live peak {:.1f} MiB, reuse pool {:.1f} MiB "
                             "in {} blocks (count x MiB: {})",
                             card.cuda_index(), refining ? geometry.width : base.width,
                             refining ? geometry.height : base.height, geometry.frames,
                             trace.peak_bytes() / 1048576.0, trace.graph_pool_bytes() / 1048576.0,
                             current_meta_pool_slot_sizes().size(), blocks);
            }
            if (veda_planned)
                spdlog::info("[minimax-h3] Veda plan on cuda:{}: workspace {:.1f} MiB, with weights {:.1f} MiB, card places {:.1f} MiB",
                             card.cuda_index(), plan.workspace_bytes() / 1048576.0, plan.total_bytes() / 1048576.0,
                             placeable / 1048576.0);
            if (cpu.refine)
                spdlog::info("[minimax-h3] two-pass plan on cuda:{}: {} pass at {}x{}, workspace {:.1f} MiB, with weights {:.1f} MiB, card places {:.1f} MiB",
                             card.cuda_index(), refining ? "second" : "first",
                             refining ? geometry.width : base.width, refining ? geometry.height : base.height,
                             plan.workspace_bytes() / 1048576.0, plan.total_bytes() / 1048576.0, placeable / 1048576.0);
            // As for the text encoder: resident-only for a short video only
            // when a resident DiT fits this card at all.
            const bool short_video = geometry.output_frames <= geometry.fps * 5 + 1;
            const auto capacity = placeable;
            if (short_video && (capacity == 0 || plan.total_bytes() <= capacity)) {
                plan.initial_h2d_bytes = plan.resident_weights_bytes;
                identify(plan, stage, *prepared, ModelSubkind::H3Dit, dtype);
                return std::vector<StageResourcePlan>{std::move(plan)};
            }
            return modes(plan, stage, *prepared, ModelSubkind::H3Dit, dtype, blocks,
                config.prefetch_depth, runtime_tuning().stream_always("h3_dit"));
        }
        throw std::logic_error("unknown H3 stage resource declaration: " + stage.op_tag());
    });
}

void prewarm_h3_dit_resource_plan(const Stage& stage, const Gpu& card) {
    // Sage's Meta kernels still consult the selected device's capabilities.
    // The prewarm runs on a plain host worker, so establish the same owning
    // context that the scheduler runner has before entering the exact trace.
    // cudaSetDevice must precede CUDAGuard on a fresh std::async thread:
    // CUDAGuard first queries the thread's current runtime device, and the
    // driver's diagnostic layer rejects that query while no context exists.
    C10_CUDA_CHECK(cudaSetDevice(card.cuda_index()));
    const c10::cuda::CUDAGuard device_guard(
        static_cast<c10::DeviceIndex>(card.cuda_index()));
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(
        stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    if (!prepared || !prepared->h3_inputs || !prepared->h3_inputs->text)
        return;
    const auto& cpu = *prepared->h3_inputs;
    // A request whose conditioning rows this cannot forecast (reference
    // pictures; the two sets of a two-pass request) builds its plan when the
    // rows exist.
    if (cpu.refine || !cpu.references.empty()) return;
    const auto text_config = MinimaxH3TextEncoderImpl::config_from_file(
        prepared->bundle.text_encoder.header());
    auto states = torch::empty({1, cpu.text->tokens, text_config.hidden},
        torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));
    auto tags = torch::empty(cpu.text->tags.sizes(), cpu.text->tags.options().device(torch::kCPU));
    std::vector<torch::Tensor> inputs{std::move(states), std::move(tags)};
    if (!cpu.keyframes.empty())
        inputs.push_back(torch::empty(cpu.condition_noise.sizes(),
            cpu.condition_noise.options().device(torch::kCPU)));
    (void)h3_resource_plans(stage, card, inputs);
}
}
