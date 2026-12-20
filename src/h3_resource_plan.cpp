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
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/fbcache.hpp"
#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/h3_veda.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/tile_starts.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/work_queue.hpp"
#include <algorithm>
#include <chrono>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <map>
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
// The resident alternative first, then the streamed ones (each block streamed through a ring `depth + 1`
// deep). Their shape-dependent fields are the resident trace's, or `streamed_workspace`'s (a forward traced
// from an empty pool, as a ring loader runs it). Which of them a job is offered is finish's (short videos).
std::vector<plan::PlanDraft> modes(plan::PlanDraft resident, ModelSubkind component,
    const std::vector<Storage>& blocks, StreamingDepths depths, std::size_t loader_entry_bytes = 0,
    const plan::PlanDraft* streamed_workspace = nullptr) {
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
    std::vector<plan::PlanDraft> alternatives;
    resident.plan.initial_h2d_bytes = resident.plan.resident_weights_bytes;
    alternatives.push_back(resident);
    const int maximum_depth = std::min<int>(depths.maximum, blocks.size());
    for (int depth = std::min(depths.first(), maximum_depth); depth <= maximum_depth; ++depth) {
        if (!maximum.bytes || streamed_bytes > resident.plan.resident_weights_bytes) break;
        auto streamed = resident;
        if (streamed_workspace) {
            for (const auto field : {plan::PlanField::workspace_reuse_bytes, plan::PlanField::activation_bytes,
                                     plan::PlanField::output_bytes})
                streamed.set(field, streamed_workspace->get(field));
        }
        auto& p = streamed.plan;
        p.streamed = true; p.prefetch_depth = depth;
        p.representation += ":stream:" + std::to_string(depth);
        p.resident_weights_bytes -= streamed_bytes;
        p.resident_load_layouts.clear();
        p.streaming_layouts = {{component == ModelSubkind::H3Text ? "qwen3-layer" : "h3-block",
                                maximum.hash, maximum.bytes}};
        p.streaming_ring_bytes = streaming_ring_bytes(p.streaming_layouts, depth, depths.ring_granule);
        p.initial_h2d_bytes = p.resident_weights_bytes;
        p.h2d_bytes_per_forward = streamed_bytes;
        alternatives.push_back(std::move(streamed));
    }
    return alternatives;
}

// A templated input: a Meta tensor sized by the declared sizes in the job's layout (checked against the job's
// tensor; PlanRequest::tensor keyed the layout).
torch::Tensor plan_input(const torch::Tensor& like, const std::vector<plan::PlanSize>& sizes,
                         std::span<const plan::Dim> symbols) {
    if (!like.defined()) return {};
    return fb::meta_input(like, plan::dims_of(sizes, symbols));
}

}

std::vector<StageResourcePlan> h3_resource_plans(const Stage& stage, const Gpu& card,
                                               const std::vector<torch::Tensor>& inputs) {
    // (the encoder's plan reads the card's live NVENC pool -- an idle session, the measured session size --
    // so it is never a shared plan; it costs nothing to make)
    if (stage.op().step == StageStep::EncodeVideo)
        return std::vector<StageResourcePlan>{video_encoder_resource_plan(inputs, card.cuda_index())};
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    const auto job = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
    const auto* dispatcher = dispatcher_for_generate();
    if (!prepared || !prepared->h3_inputs || !job || !dispatcher)
        throw std::logic_error("H3 resource planning requires prepared source and input metadata");
    const auto& req = job->params();
    const auto& cpu = *prepared->h3_inputs;
    const auto geometry = MinimaxH3Pipeline::geometry_for(req);
    const auto base = MinimaxH3Pipeline::base_geometry_for(req);
    const auto dtype = family_compute_dtype(ModelFamily::MinimaxH3, dispatcher->config().inference_dtype);
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto& op = stage.op_tag();
    const auto step = stage.op().step;
    const auto& tuning = runtime_tuning();
    const bool refining = dynamic_cast<const H3RefinePass*>(&stage) != nullptr;

    // The text encoder's cached embedding is plain arithmetic: no trace.
    if (step == StageStep::TextEncode && cpu.cached_text) {
        const auto& cached = *cpu.cached_text;
        const auto state_bytes = cached.states.nbytes();
        const auto tag_bytes = cached.tags.defined() ? cached.tags.nbytes() : 0;
        StageResourcePlan plan;
        plan.representation = "h3-text-embedding-cache";
        plan.output_bytes = checked_resource_add(aligned_device_tensor_bytes(state_bytes),
                                                 aligned_device_tensor_bytes(tag_bytes));
        plan.initial_h2d_bytes = checked_resource_add(state_bytes, tag_bytes);
        plan.complete = true;
        return std::vector<StageResourcePlan>{std::move(plan)};
    }

    plan::PlanRequest request{plan::PlanKey("h3", op, card.cuda_index(), workspace)};
    // (what each trace finishes with is what its stage publishes, stage_decomposers.cpp kSlotH3*: the decodes'
    //  clip and wave and the keyframe rows at slot 0; the text encoder's states and tags, and a sampling
    //  pass's video and audio latents, at slots 0 and 1)
    request.output_slots =
        step == StageStep::VaeDecode || step == StageStep::AudioDecode || step == StageStep::ImageEncode
            ? std::vector<int>{0}
            : std::vector<int>{0, 1};
    // The traces' plan objects: their drafts point at them (draft_of), and PlanVariant::compile reads those
    // pointers after the trace returns, so they live until plan_stage does.
    std::deque<StageResourcePlan> traced;
    auto& key = request.key;
    request.detail = "width=" + std::to_string(refining ? geometry.width : base.width) +
                     " height=" + std::to_string(refining ? geometry.height : base.height);
    key.flag("refine_pass", refining);

    // Which component a plan retains, and the short-video rule: a video of at most five seconds keeps the
    // component resident when a resident plan fits this card at all (read ONCE: placeable is the card's
    // budget less what its tagger holds), else streams it. A text encoder larger than the card requires
    // streaming at any length: the bf16 32B encoder (HIGH quality) is ~64 GiB, so every 5 s HIGH job offered
    // only a resident plan, no card could hold it, and the scheduler refused the job as structurally too
    // large while the same request at 10 s ran streamed (sucrose/glucose 2026-09-22..25).
    const auto placeable = card.placeable_vram();
    const auto finish_component = [&](ModelSubkind component, bool short_rule, bool force_stream) {
        request.finish = [&, component, short_rule, force_stream](std::vector<StageResourcePlan>& plans) {
            if (short_rule && !plans.empty()) {
                const bool short_video = geometry.output_frames <= geometry.fps * 5 + 1;
                if (short_video && (placeable == 0 || plans.front().total_bytes() <= placeable)) plans.resize(1);
                else if (force_stream) plans.erase(plans.begin());
            }
            for (auto& p : plans) identify(p, stage, *prepared, component, dtype);
        };
    };

    if (step == StageStep::VaeDecode) {
        // Decode graphs depend on their latent and the VAE's layout, not the prompt, sampler or DiT factors
        // which produced that latent.
        if (inputs.size() != 1) throw std::logic_error("H3 video decode input geometry missing");
        plan::key_source(key, "video_vae", prepared->bundle.vae);
        // (the latent's frames are structure: the decoder's temporal windows loop over them in plain numbers)
        const auto latent_sizes = request.tensor("latent", inputs.front(), {2});
        const auto output_frames = request.size("output_frames", geometry.output_frames);
        const auto out_width = request.size("out_width", geometry.out_width);
        const auto out_height = request.size("out_height", geometry.out_height);
        const auto width = request.size("width", geometry.width);
        const auto height = request.size("height", geometry.height);
        {
            // Each axis's tile count is structure, from the latent's own sides as the decoder reads them (decode,
            // decode_tiles: the latent's sides times vae_ratio; the windows are the config's, never read from the
            // file). MEASURED, not derived: every stored h3_vae_decode template on glucose (12-17) is exact by tile
            // count up to 4 tiles ("head 3 no middle" at 4), and with two rows or more each column's stashed tail
            // is freed in the next row, outside the columns loop, which pins it (plan_template.cpp bound_free) at
            // any count (a single row's columns loop, or the rows loop, could fold from five tiles: keyed, exact).
            // As one key the two axes' counts multiplied past the 8 variants it holds (design E14).
            const MinimaxH3VaeConfig windows;
            const auto& latent = inputs.front();
            if (fb::rank(latent) != 5) throw std::logic_error("H3 video decode latent must be [B, C, T, H, W]");
            const auto pixels_h = fb::raw_size(latent, 3) * windows.vae_ratio;
            const auto pixels_w = fb::raw_size(latent, 4) * windows.vae_ratio;
            // (the trace decides its windows from the canvas symbols: they must be the latent's sides, or the key
            //  and the plan would disagree on tiling)
            // (snap_canvas never makes a side under 32, so this also refuses a zero or negative side)
            if (pixels_h != geometry.height || pixels_w != geometry.width)
                throw std::logic_error("H3 video decode latent " + std::to_string(pixels_w) + "x" +
                                       std::to_string(pixels_h) + " px is not the canvas " +
                                       std::to_string(geometry.width) + "x" + std::to_string(geometry.height));
            const bool tiled = pixels_w > windows.tile_size || pixels_h > windows.tile_size;
            const auto tiles = [&](std::int64_t extent) {
                return tiled ? static_cast<std::int64_t>(tile_starts(extent, windows.tile_size,
                                                                     windows.tile_overlap_min, windows.vae_ratio).size())
                             : std::int64_t{0};
            };
            key.count("tile_rows", tiles(pixels_h)).count("tile_columns", tiles(pixels_w));
        }
        request.alignment = 512;
        request.graph_pool = true;
        finish_component(ModelSubkind::H3VideoVae, false, false);
        request.trace = [&](std::span<const plan::Dim> symbols) {
            torch::NoGradGuard no_grad;
            const auto& source = prepared->bundle.vae;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3VideoVae, dtype);
            const WeightSource weights(host);
            const auto config = MinimaxH3VideoVAEImpl::config_from_file(weights);
            const auto latent = plan_input(inputs.front(), latent_sizes, symbols);
            const auto frames = output_frames.in(symbols), ow = out_width.in(symbols), oh = out_height.in(symbols),
                       w = width.in(symbols), h = height.in(symbols);
            // This decoder normalizes positions within each spatial window. Its trained 256px window is part
            // of the model, not an optional memory optimization: full-frame attention changes the output.
            const bool needs_windows = w > config.tile_size || h > config.tile_size;
            const int64_t tile = needs_windows ? config.tile_size : 0;
            StageResourcePlan candidate;
            candidate.representation = tile ? "h3_vae_decode:prepared:tile=" + std::to_string(tile)
                                            : "h3_vae_decode:prepared:untiled";
            candidate.tile_width = candidate.tile_height = static_cast<int>(tile);
            MetaOperatorPlanningScope operators(card.cuda_index(), candidate, workspace);
            MinimaxH3VideoVAE model{nullptr};
            { ShapeModuleConstructionScope shape; model = MinimaxH3VideoVAE(config); }
            MetaAllocationTraceScope trace(512, true);
            model->load(weights, meta, torch::kFloat16);
            const auto layout = h3_vae_resident_layout(*model);
            candidate.resident_weights_bytes = layout.bytes;
            candidate.resident_load_layouts.push_back({"h3-video-vae", layout.hash, layout.bytes});
            auto pixels = model->decode(latent, tile);
            auto clip = pixels.squeeze(0).permute({1, 0, 2, 3}).add_(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
            if (fb::dim(clip, 0) > frames) clip = fb::narrow(clip, 0, 0, frames);
            if (oh != h || ow != w)
                clip = fb::narrow(fb::narrow(clip, 2, plan::floordiv(h - oh, 2), oh), 3, plan::floordiv(w - ow, 2), ow);
            auto output = clip.contiguous();
            candidate.initial_h2d_bytes = candidate.resident_weights_bytes;
            auto draft = fb::draft_of(candidate);
            fb::finish_trace(draft, trace, {output});
            return std::vector<plan::PlanDraft>{std::move(draft)};
        };
        return plan::plan_stage(request);
    }

    if (step == StageStep::AudioDecode) {
        if (inputs.size() != 1) throw std::logic_error("H3 audio decode input geometry missing");
        plan::key_source(key, "audio_vae", prepared->bundle.audio_vae);
        const auto latent_sizes = request.tensor("latent", inputs.front());
        request.alignment = 512;
        request.graph_pool = true;
        finish_component(ModelSubkind::H3AudioVae, false, false);
        request.trace = [&](std::span<const plan::Dim> symbols) {
            torch::NoGradGuard no_grad;
            auto& plan = traced.emplace_back();
            plan.representation = op + ":prepared";
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
            const auto& source = prepared->bundle.audio_vae;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3AudioVae, dtype);
            const WeightSource weights(host);
            MinimaxH3AudioVAE model{nullptr};
            { ShapeModuleConstructionScope shape; model = MinimaxH3AudioVAE(MinimaxH3AudioVAEImpl::config_from_file(weights)); }
            auto latent = plan_input(inputs.front(), latent_sizes, symbols);
            MetaAllocationTraceScope trace(512, true);
            model->load(weights, meta, torch::kFloat32);
            const auto layout = h3_vae_resident_layout(*model);
            plan.resident_weights_bytes = layout.bytes;
            plan.resident_load_layouts.push_back({"h3-audio-vae", layout.hash, layout.bytes});
            auto output = model->decode(latent).squeeze(0);
            plan.initial_h2d_bytes = plan.resident_weights_bytes;
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            return std::vector<plan::PlanDraft>{std::move(draft)};
        };
        return plan::plan_stage(request);
    }

    if (step == StageStep::ImageEncode) {
        // Each pass's keyframes, then its ref2va references, as stage_image_encode runs them.
        plan::key_source(key, "video_vae", prepared->bundle.vae);
        plan::key_source(key, "dit", prepared->bundle.primary);
        key.flag("two_pass", static_cast<bool>(cpu.refine));
        struct PassSizes {
            std::vector<std::vector<plan::PlanSize>> keyframes, references, reference_noise;
            std::vector<plan::PlanSize> condition_noise;
        };
        const auto declare_pass = [&](const PreparedH3Inputs& pass, const std::string& name) {
            PassSizes sizes;
            key.count(name + ".keyframes", static_cast<std::int64_t>(pass.keyframes.size()));
            for (std::size_t i = 0; i < pass.keyframes.size(); ++i)
                sizes.keyframes.push_back(request.tensor(name + ".keyframe." + std::to_string(i), pass.keyframes[i]));
            sizes.condition_noise = request.tensor(name + ".condition_noise", pass.condition_noise);
            key.count(name + ".references", static_cast<std::int64_t>(pass.references.size()));
            for (std::size_t i = 0; i < pass.references.size(); ++i) {
                sizes.references.push_back(request.tensor(name + ".reference." + std::to_string(i), pass.references[i]));
                sizes.reference_noise.push_back(
                    request.tensor(name + ".reference_noise." + std::to_string(i), pass.reference_noise.at(i)));
            }
            return sizes;
        };
        const auto first_sizes = declare_pass(cpu, "first");
        const auto second_sizes = cpu.refine ? declare_pass(*cpu.refine, "second") : PassSizes{};
        request.alignment = 512;
        request.graph_pool = true;
        finish_component(ModelSubkind::H3VideoVae, false, false);
        request.trace = [&](std::span<const plan::Dim> symbols) {
            torch::NoGradGuard no_grad;
            auto& plan = traced.emplace_back();
            plan.representation = op + ":prepared";
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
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
            const auto config = MinimaxH3DiTImpl::config_from_source(prepared->bundle.primary);
            const auto encode_pass = [&](const PreparedH3Inputs& pass, const PassSizes& sizes) {
                for (std::size_t i = 0; i < pass.keyframes.size(); ++i) {
                    auto encoded = model->encode(plan_input(pass.keyframes[i], sizes.keyframes[i], symbols));
                    auto row = minimax_h3_patchify_video(encoded.to(torch::kFloat32), config);
                    auto noise = plan_input(pass.condition_noise, sizes.condition_noise, symbols).to(row.scalar_type());
                    rows.push_back(row * MinimaxH3Geom::kVisualCondTimestep + noise * (1.0 - MinimaxH3Geom::kVisualCondTimestep));
                }
                for (std::size_t i = 0; i < pass.references.size(); ++i) {
                    auto encoded = model->encode(plan_input(pass.references[i], sizes.references[i], symbols));
                    auto row = minimax_h3_patchify_video(encoded.to(torch::kFloat32), config);
                    auto noise = plan_input(pass.reference_noise.at(i), sizes.reference_noise[i], symbols).to(row.scalar_type());
                    rows.push_back(row * MinimaxH3Geom::kVisualCondTimestep + noise * (1.0 - MinimaxH3Geom::kVisualCondTimestep));
                }
            };
            encode_pass(cpu, first_sizes);
            if (cpu.refine) encode_pass(*cpu.refine, second_sizes);
            auto output = rows.size() == 1 ? rows.front() : torch::cat(rows, 0);
            plan.initial_h2d_bytes = plan.resident_weights_bytes;
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            return std::vector<plan::PlanDraft>{std::move(draft)};
        };
        return plan::plan_stage(request);
    }

    if (step == StageStep::TextEncode) {
        const auto& text = *cpu.text;
        plan::key_source(key, "text_encoder", prepared->bundle.text_encoder);
        key.flag("stream_text_encoder", tuning.h3_stream_text_encoder);
        const auto text_depths = card_streaming_depths(card, tuning.h3_text_prefetch_depth);
        key.count("text_prefetch_depth", text_depths.maximum).flag("text_prefetch_forced", text_depths.forced);
        // Equal token counts do not imply equal vision or embedding graphs: the prepared structure. A shown
        // picture's grid is structure (the vision tower loops over it in plain numbers; the canvas sizes it),
        // so its sizes and the visual rows they make are key counts; the text pieces and the token count are
        // symbols.
        key.count("images", static_cast<std::int64_t>(text.images.size()));
        std::vector<std::vector<plan::PlanSize>> patch_sizes, id_sizes;
        for (std::size_t i = 0; i < text.images.size(); ++i) {
            key.count("image." + std::to_string(i) + ".grid_h", text.images[i].grid_h);
            key.count("image." + std::to_string(i) + ".grid_w", text.images[i].grid_w);
            patch_sizes.push_back(request.tensor("image." + std::to_string(i) + ".patches", text.images[i].patches, {0, 1}));
        }
        key.count("pieces", static_cast<std::int64_t>(text.pieces.size()));
        for (std::size_t i = 0; i < text.pieces.size(); ++i) {
            key.count("piece." + std::to_string(i) + ".image", text.pieces[i].image);
            id_sizes.push_back(request.tensor("piece." + std::to_string(i) + ".ids", text.pieces[i].ids));
        }
        const auto position_sizes = request.tensor("positions", text.positions, {0});
        const auto tag_sizes = request.tensor("tags", text.tags);
        const auto mask_sizes = request.tensor("visual_mask", text.visual_mask, {0});
        request.alignment = 512;
        request.graph_pool = true;
        finish_component(ModelSubkind::H3Text, true, tuning.h3_stream_text_encoder);
        request.trace = [&](std::span<const plan::Dim> symbols) {
            // The prepared text at the symbols' sizes (a plan has no contents).
            PreparedH3Text meta_text;
            meta_text.tokens = text.tokens;
            for (std::size_t i = 0; i < text.images.size(); ++i)
                meta_text.images.push_back({plan_input(text.images[i].patches, patch_sizes[i], symbols),
                                            text.images[i].grid_h, text.images[i].grid_w});
            for (std::size_t i = 0; i < text.pieces.size(); ++i)
                meta_text.pieces.push_back({plan_input(text.pieces[i].ids, id_sizes[i], symbols), text.pieces[i].image});
            meta_text.positions = plan_input(text.positions, position_sizes, symbols);
            meta_text.tags = plan_input(text.tags, tag_sizes, symbols);
            meta_text.visual_mask = plan_input(text.visual_mask, mask_sizes, symbols);
            torch::NoGradGuard no_grad;
            auto& plan = traced.emplace_back();
            plan.representation = op + ":prepared";
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
            plan.required_absent_subkinds = {"h3_dit"};
            const auto& source = prepared->bundle.text_encoder;
            auto host = h3_prepared_host_weights(source, ModelSubkind::H3Text, dtype);
            const WeightSource weights(host);
            MinimaxH3TextEncoder model{nullptr};
            auto config = MinimaxH3TextEncoderImpl::config_from_file(weights);
            config.include_vision = !text.images.empty();
            plan.representation += config.include_vision ? ":vision" : ":text-only";
            { ShapeModuleConstructionScope shape; model = MinimaxH3TextEncoder(config); }
            // Trace load scratch and the forward in the same execution pool. Final weight allocations are
            // excluded by the loader and declared separately below; freed conversion buffers may be reused
            // by the forward exactly as they are during physical execution.
            MetaAllocationTraceScope trace(512, true);
            model->load(weights, meta, dtype, false, 0);
            const auto resident_layout = h3_text_resident_layout(*model);
            plan.resident_weights_bytes = resident_layout.bytes;
            plan.resident_load_layouts.push_back({"h3-text", resident_layout.hash, resident_layout.bytes});
            std::vector<Storage> blocks;
            for (const auto& layer : *model->llm->layers) { Storage block; block.module(*layer); blocks.push_back(std::move(block)); }
            const auto output = model->encode(meta_text);
            auto resident = fb::draft_of(plan);
            fb::finish_trace(resident, trace, {output.states, output.tags});
            // Ring loaders never seed the execution workspace with resident scale-conversion buffers. Trace
            // the forward from an empty pool; best-fit reuse depends on that initial allocation history.
            auto& streamed_plan = traced.emplace_back(plan);
            std::optional<plan::PlanDraft> streamed_workspace;
            {
                MetaOperatorPlanningScope forward_operators(card.cuda_index(), streamed_plan, workspace);
                MetaAllocationTraceScope forward_trace(512, true);
                const auto streamed_output = model->encode(meta_text);
                streamed_workspace = fb::draft_of(streamed_plan);
                fb::finish_trace(*streamed_workspace, forward_trace, {streamed_output.states, streamed_output.tags});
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
                    qwen3_stream_layer_bytes(*model->llm->layers[index], static_cast<int>(index), streamed_source));
            return modes(std::move(resident), ModelSubkind::H3Text, blocks, text_depths,
                         loader_entry_bytes, &*streamed_workspace);
        };
        return plan::plan_stage(request);
    }

    if (step != StageStep::DitSample) throw std::logic_error("unknown H3 stage resource declaration: " + op);

    // ---- the DiT: one pass of the sampler, as MinimaxH3Pipeline::sample_pass runs it: the request's steps
    // at the base geometry, or (the second pass's own stage) the upscaler's copy and forward, the mix, and
    // the few forwards at the full size.
    if (refining && (!cpu.refine || inputs.size() < 4))
        throw std::logic_error("H3 second pass has no prepared inputs or no first-pass latent");
    if (inputs.size() < 2) throw std::logic_error("H3 DiT text inputs missing");
    const auto& pass = refining ? *cpu.refine : cpu;
    const auto& grid = refining ? geometry : base;
    const std::size_t condition_input = refining ? 4 : 2;
    const auto& condition_like = inputs.size() > condition_input ? inputs[condition_input] : torch::Tensor{};
    const auto config = MinimaxH3DiTImpl::config_from_source(prepared->bundle.primary);

    // Structure: the weights' layouts, the code the settings select, the sampler.
    plan::key_source(key, "dit", prepared->bundle.primary);
    plan::key_loras(key, prepared->loras);
    plan::key_source(key, "adaln_curve_grid", prepared->bundle.h3_adaln_curve_grid);
    if (refining) {
        plan::key_file(key, "upscaler", h3_dir() / tuning.h3_upscaler);
    }
    const bool fbcache_on = !refining && (req.fbcache_override >= 0 ? req.fbcache_override == 1 : tuning.h3_fbcache);
    key.flag("fbcache", fbcache_on);
    if (fbcache_on) {
        key.count("fbcache_warmup", tuning.h3_fbcache_warmup);
        key.count("fbcache_max_skips", tuning.h3_fbcache_max_consec_skips);
        key.count("fbcache_taylor", tuning.h3_fbcache_taylor_order);
    }
    key.flag("sage", tuning.h3_sage).flag("sage3", tuning.h3_sage3);
    key.count("attn_window", tuning.h3_attn_window);
    key.flag("attn_profile", tuning.h3_attn_profile);
    if (tuning.h3_attn_profile) key.count("attn_profile_block", tuning.h3_attn_profile_block);
    key.flag("vdn", tuning.h3_vdn);
    if (tuning.h3_vdn) {
        plan::key_source(key, "vdn_branch", prepared->bundle.h3_vdn_branch);
        plan::key_source(key, "vdn_adapter", prepared->bundle.h3_vdn_adapter);
        key.flag("vdn_fp8_out", tuning.h3_vdn_fp8_out).flag("vdn_split_window", tuning.h3_vdn_split_window)
           .flag("vdn_fused_window", tuning.h3_vdn_fused_window).count("vdn_min_frames", tuning.h3_vdn_min_frames);
    }
    const bool veda_on = tuning.h3_veda_for(req.model);
    key.flag("veda", veda_on);
    if (veda_on) {
        plan::key_file(key, "veda_predictor", h3_dir() / tuning.h3_veda_predictor);
    }
    key.choice("sampler", to_string(h3_sampler(req)));
    // (the steps are structure: FBCache's warmup and final-step rails make the passes differ, so the step
    // loop is not one repeated body; which sigmas are zero picks the samplers' branches)
    const auto& sigmas = pass.sigmas;
    key.count("steps", static_cast<std::int64_t>(sigmas.size()) - 1);
    std::string zero_sigmas;
    for (const auto sigma : sigmas) zero_sigmas += sigma == 0.0 ? '0' : '1';
    key.choice("zero_sigmas", zero_sigmas);
    key.flag("stream_always", tuning.stream_always("h3_dit"));
    // (the DiT's own measured ceiling, unless the card's INI or the override names one)
    const auto dit_depths = card_streaming_depths(card, config.prefetch_depth);
    key.count("prefetch_depth", dit_depths.maximum).flag("prefetch_forced", dit_depths.forced);

    // Symbols: the text and its runs, the pass's latents, the references' grids, the conditioning rows.
    const auto states_sizes = request.tensor("states", inputs[0]);
    if (states_sizes.size() != 3) throw std::logic_error("H3 DiT text states are not [1, tokens, hidden]");
    const auto& tokens = states_sizes[1];
    const auto runs = MinimaxH3Pack::text_runs(cpu.text->tags, tokens.value);
    key.count("text_runs", static_cast<std::int64_t>(runs.size()));
    std::vector<plan::PlanSize> run_ends;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        key.count("text_run." + std::to_string(i) + ".tag", runs[i][1]);
        run_ends.push_back(i + 1 == runs.size() ? tokens : request.size("text_run." + std::to_string(i), runs[i][0]));
    }
    const auto video_sizes = request.tensor("video", refining ? inputs[2] : cpu.video_noise);
    const auto audio_sizes = request.tensor("audio", refining ? inputs[3] : cpu.audio_noise);
    const auto refine_noise_sizes = refining ? request.tensor("refine_noise", pass.video_noise) : std::vector<plan::PlanSize>{};
    const auto& latent_sizes = refining ? refine_noise_sizes : video_sizes;   // [1, C, LT, LH, LW] of the pass
    if (latent_sizes.size() != 5 || audio_sizes.size() != 4) throw std::logic_error("H3 DiT latents have an unexpected rank");
    const auto declare_refs = [&](const PreparedH3Inputs& p, const std::string& name) {
        std::vector<std::array<plan::PlanSize, 2>> grids;
        key.count(name + ".references", static_cast<std::int64_t>(p.references.size()));
        for (std::size_t i = 0; i < p.references.size(); ++i) {
            const auto& r = p.references[i];
            if (r.dim() != 4) throw std::logic_error("minimax-h3: a reference picture is not [1, 3, h, w]");
            grids.push_back({request.size(name + ".ref." + std::to_string(i) + ".h", r.size(2) / 16),
                             request.size(name + ".ref." + std::to_string(i) + ".w", r.size(3) / 16)});
        }
        return grids;
    };
    const auto pass_refs = declare_refs(pass, "pass");
    const auto first_refs = refining ? declare_refs(cpu, "first") : std::vector<std::array<plan::PlanSize, 2>>{};
    const auto condition_sizes = request.tensor("condition", condition_like);
    const auto keyframes = h3_keyframe_frames(req, geometry.frames);
    key.flag("init_image", !req.init_image.empty()).flag("end_image", !req.end_image.empty());
    // Veda (design B12): its plan and layout numbers, computed per job by the run's own functions from the
    // pass's pack at the job's sizes (the trace builds the same pack at the symbols). The chosen plan and the
    // flags are structure; the tile counts and list widths are derived symbols.
    struct VedaShapeSymbols {
        VedaTileShape shape;
        plan::PlanSize n_video, n_ref, n_global;
        bool padding, empty;
        std::vector<plan::PlanSize> widths;
    };
    std::vector<VedaShapeSymbols> veda_symbols;
    H3VedaGeometry veda_geometry;
    if (veda_on) {
        const auto plain_grids = [](const std::vector<std::array<plan::PlanSize, 2>>& refs) {
            std::vector<std::array<plan::Dim, 2>> out;
            for (const auto& r : refs) out.push_back({r[0].value, r[1].value});
            return out;
        };
        std::vector<plan::Dim> plain_ends;
        for (const auto& e : run_ends) plain_ends.push_back(e.value);
        const auto plain = MinimaxH3Pack::build(config, cpu.text->tags, tokens.value, latent_sizes[2].value,
                                                latent_sizes[3].value, latent_sizes[4].value, audio_sizes[3].value,
                                                keyframes, geometry.frames, meta, plain_grids(pass_refs), plain_ends);
        veda_geometry = h3_veda_geometry(plain, config);
        const auto numbers = veda_numbers(h3_dir() / tuning.h3_veda_predictor, veda_geometry, config.num_heads,
                                          config.head_dim, config.num_layers);
        key.choice("veda.plan", numbers.plan).count("veda.shapes", static_cast<std::int64_t>(numbers.shapes.size()));
        for (const auto& entry : numbers.shapes) {
            const auto name = "veda." + entry.shape.str();
            // (.slack: whether pad_slots has a row; an empty one is no allocation, so it is structure)
            key.flag(name + ".padding", entry.padding).flag(name + ".empty", entry.empty)
               .flag(name + ".slack", entry.slack)
               .count(name + ".blocks", static_cast<std::int64_t>(entry.widths.size()));
            VedaShapeSymbols declared{entry.shape, request.size(name + ".n_video", entry.n_video),
                                      request.size(name + ".n_ref", entry.n_ref),
                                      request.size(name + ".n_global", entry.n_global), entry.padding, entry.empty, {}};
            for (std::size_t b = 0; b < entry.widths.size(); ++b)
                declared.widths.push_back(request.size(name + ".width." + std::to_string(b), entry.widths[b]));
            veda_symbols.push_back(std::move(declared));
        }
    }
    request.alignment = 512;
    request.graph_pool = true;

    finish_component(ModelSubkind::H3Dit, true, tuning.stream_always("h3_dit"));
    request.trace = [&](std::span<const plan::Dim> symbols) {
        torch::NoGradGuard no_grad;
        auto& plan = traced.emplace_back();
        plan.representation = op + ":prepared";
        plan.required_absent_subkinds = {"h3_text"};
        // The weights and LoRAs: constant work of the key's layouts, out of the plan trace (its load was
        // never part of the stage's execution pool).
        const auto& source = prepared->bundle.primary;
        auto host = h3_prepared_host_weights(source, ModelSubkind::H3Dit, dtype);
        const WeightSource weights(host);
        MinimaxH3DiT model{nullptr};
        {
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            // (the load asks the card's hardware, NVFP4 tensor cores, through a planning scope; its operators
            // are not the forward's, so they go to a plan of their own that is dropped)
            StageResourcePlan load_plan;
            MetaOperatorPlanningScope load_operators(card.cuda_index(), load_plan, workspace);
            { ShapeModuleConstructionScope shape; model = MinimaxH3DiT(MinimaxH3DiTImpl::config_from_file(weights)); }
            model->load(weights, source.path(), meta, dtype);
            Storage base_storage;
            base_storage.module(*model);
            const auto base_layout = tensor_layout(base_storage.tensors);
            plan.resident_load_layouts.push_back({"h3-dit-base", base_layout.hash, base_layout.bytes});
            if (tuning.h3_vdn)
                load_h3_vdn(*model, prepared->bundle.h3_vdn_branch, prepared->bundle.h3_vdn_adapter, meta, dtype);
            torch::Tensor curve;
            // (as the pipeline: the checkpoint's own curve when it carries one, else the grid file)
            if (!prepared->loras.empty()) {
                const auto table = weights.get("adaln_t_table"), mean = weights.get("adaln_mean"),
                           basis = weights.get("adaln_basis");
                if (table && mean && basis) {
                    // (the same fit the loader demands, so a checkpoint that cannot load is refused here)
                    if (table->shape.size() != 2 || basis->shape.size() != 2 || mean->shape.size() != 1
                        || table->shape[1] != basis->shape[0] || basis->shape[1] != mean->shape[0])
                        throw std::runtime_error("minimax-h3: adaln_basis/adaln_mean/adaln_t_table do not fit together");
                    // (its shape only: minimax_h3_curve_grid_from_dit's product is [table rows, mean width])
                    curve = torch::empty({table->shape.front(), mean->shape.front()},
                                         torch::TensorOptions().dtype(torch::kFloat32).device(meta));
                } else if (prepared->bundle.h3_adaln_curve_grid) {
                    const auto file = prepared->bundle.h3_adaln_curve_grid.read();
                    const auto keys = file->keys();
                    if (keys.size() != 1) throw std::logic_error("H3 adaLN grid must contain one tensor");
                    curve = file->materialize_ready(keys.front(), torch::kFloat32).to(meta);
                }
            }
            // The kept LoRA records are counted below with the module; what attaching them costs on the way
            // -- factor uploads and a full-delta adapter's fp32 reconstruction -- is load workspace, measured
            // here (the LTX plan does the same).
            MetaAllocationTraceScope lora_trace(512);
            for (const auto& [factors, scale] : prepared->loras)
                model->apply_lora(WeightSource(*factors), scale, meta, dtype, curve);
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
        plan.forward_count = static_cast<int>(sigmas.size()) - 1;
        const double shift_v = req.flow_shift > 0 ? req.flow_shift : MinimaxH3Geom::kSigmaShiftVideo;

        // (the library operators of the forward: the load's are not the stage's workspace)
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
        // The job's tensors at the symbols' sizes.
        const auto T = tokens.in(symbols);
        const auto latent = plan::dims_of(latent_sizes, symbols);
        const auto audio_dims = plan::dims_of(audio_sizes, symbols);
        const auto LT = latent[2], LH = latent[3], LW = latent[4], A = audio_dims[3];
        std::vector<plan::Dim> ends;
        for (const auto& e : run_ends) ends.push_back(e.in(symbols));
        const auto grids_of = [&](const std::vector<std::array<plan::PlanSize, 2>>& refs) {
            std::vector<std::array<plan::Dim, 2>> out;
            for (const auto& r : refs) out.push_back({r[0].in(symbols), r[1].in(symbols)});
            return out;
        };
        auto pack = MinimaxH3Pack::build(config, cpu.text->tags, T, LT, LH, LW, A, keyframes, geometry.frames,
                                         meta, grids_of(pass_refs), ends);
        plan::Dim first_cond_rows(0);
        if (refining) {
            const auto base_video = plan::dims_of(video_sizes, symbols);
            first_cond_rows = MinimaxH3Pack::build(config, cpu.text->tags, T, base_video[2], base_video[3],
                                                   base_video[4], A, keyframes, geometry.frames, meta,
                                                   grids_of(first_refs), ends).cond_rows;
        }
        const auto states = plan_input(inputs[0], states_sizes, symbols);
        const auto all_condition = plan_input(condition_like, condition_sizes, symbols);

        MetaAllocationTraceScope trace(512, true);
        torch::Tensor text, kept_audio;
        auto video = plan_input(refining ? inputs[2] : cpu.video_noise, video_sizes, symbols);
        auto audio = plan_input(refining ? inputs[3] : cpu.audio_noise, audio_sizes, symbols);
        bool veda_planned = false;
        {
            const auto condition = pack.cond_rows > 0
                ? fb::narrow(all_condition, 0, first_cond_rows, pack.cond_rows) : torch::Tensor{};
            FBCache cache;
            cache.active = fbcache_on;
            cache.threshold = tuning.h3_fbcache_threshold;
            cache.warmup_steps = tuning.h3_fbcache_warmup;
            cache.max_consec_skips = tuning.h3_fbcache_max_consec_skips;
            cache.taylor_order = tuning.h3_fbcache_taylor_order;
            cache.total_steps = static_cast<int>(sigmas.size()) - 1;
            FBCacheScope cache_scope(&cache);
            // The measurement contexts read plain numbers: a key with one on is the exact tier's (design B10).
            H3AttnProfileCtx profile;
            profile.active = tuning.h3_attn_profile;
            profile.report_block = tuning.h3_attn_profile_block;
            profile.sim_window = tuning.h3_attn_window;
            if (profile.active || profile.sim_window > 0) {
                fb::exact_only("H3 attention profile or window simulation");
                profile.video_start = pack.video_start.value();
                profile.video_rows = pack.video_rows.value();
                profile.frame_rows = grid.lat_h * grid.lat_w / (config.patch_h * config.patch_w);
            }
            H3AttnProfileScope profile_scope(&profile);
            // VDN at the pack's Dims (design B11): its frame count is pinned by a guard, its rows follow the
            // symbols.
            H3VdnCtx vdn;
            if (tuning.h3_vdn) vdn = h3_vdn_context(pack, config, model->has_vdn(), tuning.h3_vdn_min_frames);
            H3VdnScope vdn_scope(&vdn);
            auto rope = minimax_h3_rope(pack.position_ids, model->rope_inv_freq, meta, dtype);
            text = model->refine_text(states[0].to(dtype));
            if (refining) {
                const auto upscaler = H3LatentUpscaler::load(h3_dir() / tuning.h3_upscaler, meta);
                const auto upscaled = upscaler->forward(video.to(torch::kFloat32)).to(video.scalar_type());
                kept_audio = audio;
                const auto noise = plan_input(pass.video_noise, refine_noise_sizes, symbols).to(upscaled.scalar_type());
                video = noise * sigmas.front() + upscaled * (1.0 - sigmas.front());
            }
            // Veda sparse attention, under the pipeline's own conditions (minimax_h3_pipeline.cpp): the
            // predictor's device copy and every tensor of the sparse path are part of this trace, at the
            // planner's derived symbols (design B12; the plan's choice is the key's).
            H3VedaCtx veda;
            if (veda_on) {
                for (const auto& declared : veda_symbols) {
                    VedaPlannedLayout planned;
                    planned.n_video = declared.n_video.in(symbols);
                    planned.n_ref = declared.n_ref.in(symbols);
                    planned.n_global = declared.n_global.in(symbols);
                    planned.seq_len = pack.total;
                    planned.padding = declared.padding;
                    planned.empty = declared.empty;
                    for (const auto& width : declared.widths) planned.widths.push_back(width.in(symbols));
                    veda.planned.emplace(std::make_tuple(declared.shape.t, declared.shape.h, declared.shape.w),
                                         std::move(planned));
                }
                (void)h3_veda_prepare(veda, h3_dir() / tuning.h3_veda_predictor, veda_geometry,
                                      config.num_heads, config.head_dim, config.num_layers, meta);
            }
            H3VedaScope veda_scope(&veda);
            veda_planned = veda.enabled;
            auto output = h3_integrate_latents(video, refining ? kept_audio : audio, sigmas,
                h3_sampler(req), refining ? 1.0 : 4.0, h3_seed_plus(req.seed, refining ? 4 : 3), refining,
                [&](const torch::Tensor& v, const torch::Tensor& a, double sigma, int step) {
                    cache.step = step;
                    profile.step = step;
                    return model->forward(v, refining ? kept_audio : a, condition, text, pack, rope,
                                          sigma, shift_v, shift_v / 4.0, refining);
                });
            video = output.first;
            audio = refining ? kept_audio : output.second;
        }
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, {video, audio});
        // What the forward holds at its fullest against what the reuse pool grows to holding it (the pool
        // hands a request the smallest free block that fits within four times its size and never splits one,
        // plan::pool_block_serves): the gap is what tensor sizes that do not recur cost.
        {
            std::map<std::size_t, std::size_t> by_size;
            for (const auto bytes : current_meta_pool_slot_sizes()) ++by_size[bytes];
            std::vector<std::pair<std::size_t, std::size_t>> ranked(by_size.begin(), by_size.end());
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first * a.second > b.first * b.second;
            });
            std::string pool_blocks;
            for (std::size_t i = 0; i < ranked.size() && i < 12; ++i)
                pool_blocks += fmt::format("{}{}x{:.0f}", i ? " " : "", ranked[i].second, ranked[i].first / 1048576.0);
            spdlog::info("[minimax-h3] DiT plan traced on cuda:{}: {}x{} {} frames, live peak {:.1f} MiB, reuse pool "
                         "{:.1f} MiB in {} blocks (count x MiB: {}){}{}",
                         card.cuda_index(), grid.width, grid.height, geometry.frames,
                         trace.peak_bytes() / 1048576.0, trace.graph_pool_bytes() / 1048576.0,
                         current_meta_pool_slot_sizes().size(), pool_blocks,
                         veda_planned ? ", Veda sparse attention" : "",
                         cpu.refine ? (refining ? ", second pass" : ", first pass") : "");
        }
        return modes(std::move(draft), ModelSubkind::H3Dit, blocks, dit_depths);
    };
    return plan::plan_stage(request);
}
}
