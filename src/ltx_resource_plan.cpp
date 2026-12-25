#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/ltx_resource_plan.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_graph_session.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/ltx_text.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/resident_layout.hpp"
#include "foxburrow/content_digest.hpp"
#include <optional>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <bit>
#include <deque>

namespace foxburrow {
namespace {
constexpr torch::DeviceType meta_device = torch::kMeta;
ContentKey component_key(const Stage& stage, const std::string& payload,
                         c10::ScalarType dtype, ModelSubkind subkind, const std::string& slot) {
    auto reference = stage.model_ref(); reference.subkind = subkind;
    return {reference, component_representation_hash(payload_hash_of(payload), dtype, slot)};
}
// The resident load of a model's weights, measured on Meta.
template <class Load>
void measure_load(StageResourcePlan& plan, Load&& load) {
    const auto weights = measure_meta_load(std::forward<Load>(load));
    plan.resident_weights_bytes = weights.live;
    plan.transient_load_bytes = weights.transient();
    plan.initial_h2d_bytes = weights.allocated;
}

// `positive`, `negative`: the prompts as the trace reads them (Meta stand-ins at the template's sizes).
std::vector<plan::PlanDraft> text_drafts(const Gpu& card, const PreparedGenerateHost& prepared,
    const LtxPromptTensors& positive, const LtxPromptTensors* negative, c10::ScalarType dtype, std::size_t workspace,
    std::deque<StageResourcePlan>& traced) {
    const auto gemma_file = prepared.bundle.text_encoder.read();
    const auto projection_file = prepared.bundle.text_projection.read();
    std::vector<plan::PlanDraft> drafts;
    // All alternatives use the same resident Gemma representation. The two
    // output projections can stay resident or use the shared streaming ring.
    for (const std::int64_t rows : {0, 512, 256, 128, 64}) {
        auto& plan = traced.emplace_back();
        plan.representation = "ltx-text";
        plan.linear_output_tile = rows;
        plan.streamed = rows != 0;
        plan.prefetch_depth = rows ? 1 : 0;
        // (before the load, as ever: the load's library work is the plan's constant, untraced under the pause)
        MetaOperatorPlanningScope operations(card.cuda_index(), plan, workspace);
        LtxTextEncoder model{nullptr};
        {
            // (the weights: constant work of the key's layouts, never the stage's trace or pool)
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            ShapeModuleConstructionScope shapes;
            model = LtxTextEncoder();
            measure_load(plan, [&] {
                model->load(WeightSource(*gemma_file), WeightSource(*projection_file), meta_device, dtype);
            });
            // (the run's one slot: Gemma and, when resident, both projections -- E57; the stage's resident weights
            //  are that layout's bytes, the slot it carves)
            ResidentTensors resident(meta_device);
            model->add_resident(resident, rows == 0);
            const auto layout = resident.layout();
            plan.resident_weights_bytes = layout.bytes;
            plan.resident_load_layouts.push_back({"ltx-text", layout.hash, layout.bytes});
        }
        if (rows) {
            const auto columns = fb::weight_sizes(model->video_aggregate_embed->weight)[1];
            const auto layout = tensor_layout({{"weight", dtype, {rows, columns}}, {"bias", dtype, {rows}}});
            plan.streaming_layouts.push_back({"ltx-projection", layout.hash, layout.bytes});
            plan.streaming_ring_bytes = streaming_ring_bytes(plan.streaming_layouts, plan.prefetch_depth,
                                                             card_ring_granule(card));
            for (const auto& head : {model->video_aggregate_embed, model->audio_aggregate_embed})
                plan.h2d_bytes_per_forward = checked_resource_add(plan.h2d_bytes_per_forward,
                    checked_resource_add(fb::weight_bytes(head->weight), fb::weight_bytes(head->bias)));
            plan.forward_count = negative ? 2 : 1;
        }
        MetaAllocationTraceScope trace(512, true);
        const auto output = model->encode_context(positive, negative, meta_device, dtype, nullptr);
        const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, {output});
        drafts.push_back(std::move(draft));
    }
    return drafts;
}

// `context`: the trace's Meta input (fb::meta_input at the template's sizes).
std::vector<plan::PlanDraft> connector_drafts(const Gpu& card, const PreparedGenerateHost& prepared,
    const torch::Tensor& context, c10::ScalarType dtype, std::size_t workspace, StageResourcePlan& plan) {
    plan.representation = "ltx-connectors";
    const auto file = prepared.bundle.text_connectors.read();
    // (before the load, as ever: the load's library work is the plan's constant, untraced under the pause)
    MetaOperatorPlanningScope operations(card.cuda_index(), plan, workspace);
    std::optional<LtxConnector> video_model, audio_model;
    {
        // (the weights: constant work of the key's layouts, never the stage's trace or pool)
        const plan::PlanTracePause untraced;
        const MetaAllocationTracePause unpooled;
        ShapeModuleConstructionScope shapes;
        const auto config = LtxDiTImpl::config_from(WeightSource(*file));
        video_model.emplace(config);
        audio_model.emplace(config, 2048, true);
        measure_load(plan, [&] {
            (*video_model)->load(WeightSource(*file), meta_device, dtype);
            (*audio_model)->load(WeightSource(*file), meta_device, dtype);
        });
    }
    MetaAllocationTraceScope trace(512, true);
    auto video = context.narrow(2, 0, 4096).contiguous();
    auto audio = context.narrow(2, 4096, 2048).contiguous();
    video = (*video_model)->forward(video);
    audio = (*audio_model)->forward(audio);
    const auto output = torch::cat({video, audio}, 2).contiguous();
    const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
    auto draft = fb::draft_of(plan);
    fb::finish_trace(draft, trace, {output});
    return {std::move(draft)};
}

struct DitChoices {
    bool graph = false;      // a captured-graph alternative is offered
    bool resident_only = false;
    bool stream_gated = false;
    bool stream_forced = false;   // [defaults] always_stream = ltx_dit: only the streamed alternatives (H3's rule)
    StreamingDepths depths;       // the streamed alternatives' prefetch depths (card_streaming_depths)
};

// `context`, `guide`: the trace's Meta inputs (fb::meta_input at the template's sizes; the guide undefined
// without one); `dims`: the latent's sizes (the template's symbols).
std::vector<plan::PlanDraft> dit_drafts(const Gpu& card, const PreparedGenerateHost& prepared,
    const GenerateParams& request, const LtxPipeline::Geometry& geometry, const LtxPipeline::LatentDims& dims,
    const torch::Tensor& context, const torch::Tensor& guide, c10::ScalarType dtype,
    std::size_t workspace, const DitChoices& choices, StageResourcePlan& plan) {
    plan.representation = "ltx-dit";
    const auto source = prepared.bundle.primary;
    const auto file = source.read();
    // (before the load: its NVFP4 residency choice asks the planning scope for the card; the load's library
    // work is the plan's constant, untraced under the pause)
    MetaOperatorPlanningScope operations(card.cuda_index(), plan, workspace);
    LtxDiTConfig config;
    LtxDiT model{nullptr};
    {
        // (the weights and LoRAs: constant work of the key's layouts, never the stage's trace or pool)
        const plan::PlanTracePause untraced;
        const MetaAllocationTracePause unpooled;
        ShapeModuleConstructionScope shapes;
        config = LtxDiTImpl::config_from(WeightSource(*file));
        config.stream_blocks = false;
        model = LtxDiT(config);
        measure_load(plan, [&] {
            model->load(WeightSource(*file), meta_device, dtype);
            // (the base load's storage, the run's one weight slot: the LoRAs attach after it closes)
            const auto base = resident_layout(*model, meta_device);
            plan.resident_load_layouts.push_back({"ltx-dit-base", base.hash, base.bytes});
            for (const auto& [lora, scale] : prepared.loras)
                model->apply_lora(WeightSource(*lora), scale, meta_device, dtype);
            if (prepared.loras.size() > 1)
                for (const auto& module : model->modules(false))
                    if (auto* linear = dynamic_cast<nn::LinearImpl*>(module.get())) linear->compact_loras();
        });
    }
    std::optional<plan::PlanDraft> traced;
    {
        MetaAllocationTraceScope trace(512, true);
        // As stage_dit_sample: a two-stage request's upsampler and latent
        // statistics are loaded inside the stage and are part of its trace.
        std::optional<LtxPipeline::Refine> refine;
        if (geometry.two_stage()) refine = LtxPipeline::load_refine(prepared.bundle.vae, meta_device, dtype);
        const auto output = LtxPipeline::sample_dit(request, geometry, dims, context, guide, model, meta_device,
            dtype, refine ? &*refine : nullptr);
        const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
        traced = fb::draft_of(plan);
        fb::finish_trace(*traced, trace, {output});
        // What the run holds at its fullest against what the reuse pool grows
        // to holding it (the pool never splits a block).
        spdlog::info("[ltx] DiT plan on cuda:{}: {}x{} latent, {} latent frames{}, live peak {:.1f} MiB, "
                     "reuse pool {:.1f} MiB in {} blocks",
                     card.cuda_index(), geometry.lw, geometry.lh, geometry.lt,
                     geometry.two_stage() ? ", two stages" : "",
                     trace.peak_bytes() / 1048576.0, trace.graph_pool_bytes() / 1048576.0,
                     current_meta_pool_slot_sizes().size());
    }
    std::vector<plan::PlanDraft> drafts;
    // A captured forward retains one complete execution pool at stable virtual
    // addresses for the lifetime of the DiT copy.  The metadata trace's
    // best-fit pool high-water is the conservative byte-exact bound for that
    // storage: it covers every tensor allocation made by the same forward plus
    // the sampler's surrounding tensors.  Charge a distinct alternative so a
    // card may select graph replay only when it can own both the ordinary stage
    // workspace and the captured pool.  The eager resident alternative remains
    // available when that additional durable storage does not fit.
    // (Whether it is offered, DitChoices::graph, mirrors forward_av_graphed's
    // eligibility: no first-block cache, one geometry.)
    if (choices.graph) {
        auto graph = *traced;
        graph.plan.representation = "ltx-dit-cuda-graph";
        // (E40: and the session stream's BLAS workspace, its pool's first allocation, held to its end: a block of
        //  its own beside the eager pool's)
        graph.set(plan::PlanField::graph_storage_bytes,
                  graph.get(plan::PlanField::workspace_reuse_bytes) +
                      plan::Dim(static_cast<std::int64_t>(fb::align_up(CudaGraphSession::library_workspace_bytes()))));
        // (its captured graph's component is named per job by finish, from the job's capture geometry)
        // Graph replay submits the captured forward as one driver operation per
        // diffusion step.  Arithmetic is unchanged; only the thousands of
        // eager launches represented by operator_invocations are collapsed.
        // This distinction lets measured launch cost select the graph while
        // preserving the ordinary compute-operation price.
        graph.plan.operator_invocations = static_cast<std::uint64_t>(std::max(1, request.steps));
        drafts.push_back(std::move(graph));
    }
    drafts.push_back(*traced);
    // A card whose [GPU-…] resident_stages lists this stage is offered no
    // streamed alternative: what does not fit it resident goes elsewhere. One
    // whose stream_when_best lists it is offered them gated: used only when
    // streaming there is clearly best (stream_clearly_best).
    if (choices.resident_only) return drafts;
    // Replay each actual block loader once to measure its bump allocation
    // sequence. A ring retains temporary load storage until that block retires.
    // (constant work of the key's layouts, as the load)
    const plan::PlanTracePause untraced;
    const MetaAllocationTracePause unpooled;
    std::size_t maximum_entry = 0, block_live = 0, block_h2d = 0;
    for (int index = 0; index < config.num_layers; ++index) {
        model->free_block(index);
        MetaAllocationTraceScope block(512);
        model->load_block(file.get(), index, meta_device, dtype);
        maximum_entry = std::max(maximum_entry, block.allocated_bytes());
        block_live = checked_resource_add(block_live, block.live_bytes());
        block_h2d = checked_resource_add(block_h2d, block.allocated_bytes());
    }
    TORCH_CHECK(block_live <= plan.resident_weights_bytes, "LTX block ownership exceeds resident representation");
    const auto layout = tensor_layout({{"ltx-block", torch::kUInt8, {static_cast<std::int64_t>(maximum_entry)}}});
    const int maximum_depth = std::min(choices.depths.maximum, config.num_layers);
    for (int depth = std::min(choices.depths.first(), maximum_depth); depth <= maximum_depth; ++depth) {
        auto streamed = *traced;
        auto& p = streamed.plan;
        p.streamed = true; p.prefetch_depth = depth;
        p.stream_when_best = choices.stream_gated;
        p.representation = "ltx-dit-stream-" + std::to_string(depth);
        p.resident_weights_bytes -= block_live;
        p.streaming_layouts = {{"ltx-block", layout.hash, maximum_entry}};
        p.streaming_ring_bytes = streaming_ring_bytes(p.streaming_layouts, depth, choices.depths.ring_granule);
        p.h2d_bytes_per_forward = block_h2d;
        p.forward_count = request.steps +
            (geometry.two_stage() ? static_cast<int>(ltx_refine_sigmas().size()) - 1 : 0);
        p.initial_h2d_bytes = plan.initial_h2d_bytes > block_h2d ? plan.initial_h2d_bytes - block_h2d : 0;
        drafts.push_back(std::move(streamed));
    }
    if (choices.stream_forced) {
        // (forcing overrides the card's stream_when_best gate: a gated, forced stage would otherwise be left
        //  with no plan whenever the gate declines)
        std::erase_if(drafts, [](const plan::PlanDraft& d) { return !d.plan.streamed; });
        for (auto& d : drafts) d.plan.stream_when_best = false;
    }
    return drafts;
}
}
std::vector<StageResourcePlan> ltx_resource_plans(const Stage& stage, const Gpu& card,
                                                const std::vector<torch::Tensor>& inputs) {
    // (the encoder's plan reads the card's live NVENC pool -- an idle session, the measured session size --
    // so it is never a shared plan; it costs nothing to make)
    if (stage.op().step == StageStep::EncodeVideo)
        return std::vector<StageResourcePlan>{video_encoder_resource_plan(inputs, card.cuda_index())};
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    const auto* dispatcher = dispatcher_for_generate();
    if (!prepared || !dispatcher) throw std::logic_error("LTX resource planning has no prepared source metadata");
    const auto job = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
    TORCH_CHECK(job, "LTX stage lost its admitted generation attempt");
    auto request = job->params(); request.resolved_loras = prepared->loras;
    const auto dtype = family_compute_dtype(ModelFamily::LTX, dispatcher->config().inference_dtype);
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto& op = stage.op_tag();
    const auto step = stage.op().step;
    const auto geometry = LtxPipeline::geometry_for(request);
    // The plans are the burrow's, shared by every job whose key matches (plan_stage): the key names what the
    // builders read. The weights through their layouts (the component keys, which name the contents and the
    // stage's model reference, are finish's, per job); the stage's inputs (sizes, dtypes, strides); the
    // settings each op's code reads. (What a stage retains of its inputs is the stage layer's, per job:
    // Stage::resource_plans_for_inputs.) The exact tier unless an op says otherwise.
    plan::PlanRequest plan_request{plan::PlanKey("ltx", op, card.cuda_index(), workspace)};
    // (every LTX stage publishes what its trace finishes with, at slot 0: stage_decomposers.cpp kSlotLtx*)
    plan_request.output_slots = {0};
    auto& key = plan_request.key;
    plan_request.templated = false;
    plan_request.detail = "width=" + std::to_string(geometry.out_width) + " height=" +
                          std::to_string(geometry.out_height) + " frames=" + std::to_string(request.frames);
    key.count("dtype", static_cast<std::int64_t>(dtype));
    key.count("inputs", static_cast<std::int64_t>(inputs.size()));
    // (the templated ops and the image encode key their inputs themselves: their sizes are the symbols)
    if (step != StageStep::VaeDecode && step != StageStep::ImageEncode && step != StageStep::Connect &&
        step != StageStep::DitSample)
        for (std::size_t i = 0; i < inputs.size(); ++i) (void)plan_request.tensor("input." + std::to_string(i), inputs[i]);
    std::deque<StageResourcePlan> traced;   // (alive until plan_stage returns: draft_of)
    // Each op's trace and finish capture its own block's locals by reference: plan_stage runs inside that
    // block (a call after it would read them dead: the 12-16 testset's garbage shapes and SIGSEGV).
    const auto run = [&] {
        torch::NoGradGuard no_grad;
        return plan::plan_stage(plan_request);
    };

    if (step == StageStep::TextEncode) {
        const auto storage = stage.retain_host_preparation();
        if (!storage || storage->prepared_inputs.size() != 1)
            throw PlannedBeforePreparation("LTX text plan requires CPU-prepared embeddings");
        const auto prompt = std::static_pointer_cast<const PreparedLtxText>(storage->prepared_inputs.front());
        plan::key_source(key, "text_encoder", prepared->bundle.text_encoder);
        plan::key_source(key, "text_projection", prepared->bundle.text_projection);
        // Templated on each prompt's padded length and real-token count (Gemma and the projections are on
        // Dims): [1, T, H] embeddings, [1, T] masks (the embedding's sizes: checked by meta_input).
        struct PromptSizes { std::vector<plan::PlanSize> embedding; plan::PlanSize real_tokens; };
        // A prompt under the encoder's floor pads to it (Gemma3Tokenizer::encode's min_length, kMinTokens), so
        // every such job has the same padded length: a key count (S3), never a symbol R3 would wait forever to
        // see at eight values. A longer prompt (no padding) keeps the length a symbol, under its own key (tensor()
        // writes a keyed size as its count and a symbol as such, so the two never share a key).
        const auto key_prompt = [&](const std::string& name, const PreparedLtxPrompt& p) {
            plan_request.key_layout(name + ".mask", p.mask);   // (its sizes are the embedding's: meta_input checks)
            const bool floor = fb::raw_size(p.embedding, 1) == LtxTextEncoderImpl::kMinTokens;
            auto embedding = floor ? plan_request.tensor(name + ".embedding", p.embedding, {0, 1, 2})
                                   : plan_request.tensor(name + ".embedding", p.embedding, {0, 2});
            return PromptSizes{std::move(embedding), plan_request.size(name + ".real_tokens", p.real_tokens)};
        };
        const auto positive_sizes = key_prompt("positive", prompt->positive);
        key.flag("negative", prompt->negative.has_value());
        std::optional<PromptSizes> negative_sizes;
        if (prompt->negative) negative_sizes = key_prompt("negative", *prompt->negative);
        plan_request.templated = true;
        plan_request.trace = [&](std::span<const plan::Dim> symbols) {
            // (the prepared prompt at the symbols' sizes: a plan has no contents)
            const auto meta_prompt = [&](const PreparedLtxPrompt& p, const PromptSizes& sizes) {
                const auto embedding = plan::dims_of(sizes.embedding, symbols);
                return LtxPromptTensors{fb::meta_input(p.embedding, embedding),
                                        fb::meta_input(p.mask, {embedding[0], embedding[1]}),
                                        sizes.real_tokens.in(symbols)};
            };
            const auto positive = meta_prompt(prompt->positive, positive_sizes);
            std::optional<LtxPromptTensors> negative;
            if (prompt->negative) negative = meta_prompt(*prompt->negative, *negative_sizes);
            return text_drafts(card, *prepared, positive, negative ? &*negative : nullptr, dtype, workspace, traced);
        };
        plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
            for (auto& plan : plans) {
                const auto mode = std::to_string(plan.linear_output_tile) + ":" + std::to_string(plan.prefetch_depth);
                plan.retained_components = {component_key(stage,
                    prepared->bundle.text_encoder.content_tag() + ":" + prepared->bundle.text_projection.content_tag() +
                        ":ltx_text:" + mode, dtype, ModelSubkind::LtxGemma, "ltx_gemma")};
            }
        };
        return run();
    } else if (step == StageStep::Connect) {
        TORCH_CHECK(inputs.size() == 1, "LTX connectors require one context");
        plan::key_source(key, "text_connectors", prepared->bundle.text_connectors);
        key.flag("sage", runtime_tuning().ltx_sage);   // (LtxAttention: long self-attention)
        // Templated on the context's length ([B, T, 6144]: the rows and the width are structure).
        const auto& input = inputs.front();
        const auto sizes = plan_request.tensor("input.0", input, {0, 2});
        plan_request.templated = true;
        plan_request.trace = [&](std::span<const plan::Dim> symbols) {
            const auto context = fb::meta_input(input, plan::dims_of(sizes, symbols));
            return connector_drafts(card, *prepared, context, dtype, workspace, traced.emplace_back());
        };
        plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
            const auto& source = prepared->bundle.text_connectors;
            for (auto& plan : plans)
                plan.retained_components = {
                    component_key(stage, source.content_tag() + ":ltx_conn", dtype, ModelSubkind::LtxConnector, "ltx_connector"),
                    component_key(stage, source.content_tag() + ":ltx_aconn", dtype, ModelSubkind::LtxAudioConnector, "ltx_audio_connector")};
        };
        return run();
    } else if (step == StageStep::DitSample) {
        TORCH_CHECK(!inputs.empty() && inputs.size() <= 2, "LTX DiT plan takes a context and an optional guide");
        const auto& tuning = runtime_tuning();
        plan::key_source(key, "dit", prepared->bundle.primary);
        plan::key_loras(key, prepared->loras);
        // Templated: the latent's sizes, the audio latents and the context's length are the symbols (the
        // model code and sample_dit are on Dims); the guide's packed length is their formula. The frame rate
        // only scales the rotary's values. The schedule's values follow the token count (arithmetic); the
        // branches it takes on them are the key's (schedule_branches). (The CFG scale is a multiplier only:
        // whether a negative branch runs is the context's row count, a key count.)
        const auto& context = inputs.front();
        const auto context_sizes = plan_request.tensor("input.0", context, {0, 2});
        const bool has_guide = inputs.size() > 1 && inputs[1].defined() && inputs[1].numel() > 0;
        key.flag("guide", has_guide);
        // (the packed guide's length is a formula of the latent symbols: only its layout is keyed)
        if (has_guide) plan_request.key_layout("input.1", inputs[1]);
        // (a single-stage job's base latent IS the latent: one symbol each, never two of equal value)
        const auto lt = plan_request.size("lt", geometry.lt), lh = plan_request.size("lh", geometry.lh),
                   lw = plan_request.size("lw", geometry.lw),
                   blh = geometry.two_stage() ? plan_request.size("blh", geometry.blh) : lh,
                   blw = geometry.two_stage() ? plan_request.size("blw", geometry.blw) : lw,
                   audio = plan_request.size("audio", LtxAudioGeom::num_latents(geometry.frames, geometry.fps));
        key.count("passes", request.passes);
        key.count("steps", request.steps).flag("scheduler_ltxv", request.scheduler == SigmaScheduler::Ltxv);
        {
            // (which steps end at sigma 0, and which add ancestral noise: sample_dit's branches)
            std::string branches;
            for (int stage = 0; stage < (geometry.two_stage() ? 2 : 1); ++stage) {
                const auto sig = LtxPipeline::stage_sigmas(request, geometry, stage == 1);
                for (std::size_t i = 0; i + 1 < sig.size(); ++i)
                    branches += sig[i + 1] <= 0.0 ? '0'
                        : ltx_ancestral_step(sig[i], sig[i + 1], ltx_eta_for(request)).sigma_up > 0.0 ? 'n' : 's';
                branches += '|';
            }
            key.choice("schedule_branches", branches);
        }
        key.flag("variation", request.subseed_strength > 0.0f);
        key.flag("two_stage", geometry.two_stage());
        if (geometry.two_stage()) {
            plan::key_source(key, "vae", prepared->bundle.vae);   // (the latent statistics)
            plan::key_file(key, "upsampler", ltx_dir() / tuning.ltx_upsampler);
            key.count("refine_sigmas", static_cast<std::int64_t>(ltx_refine_sigmas().size()));
        }
        key.flag("cuda_graph", ltx_cuda_graph_enabled()).flag("sage", tuning.ltx_sage).real("eta", ltx_eta_for(request))
           .flag("audio", tuning.ltx_audio);
        key.flag("fbcache", tuning.ltx_fbcache).real("fbcache_threshold", tuning.ltx_fbcache_threshold)
           .count("fbcache_warmup", tuning.ltx_fbcache_warmup)
           .count("fbcache_max_skips", tuning.ltx_fbcache_max_consec_skips)
           .count("fbcache_taylor", tuning.ltx_fbcache_taylor_order);
        key.real("sched_base_shift", tuning.ltx_sched_base_shift).real("sched_max_shift", tuning.ltx_sched_max_shift)
           .real("sched_terminal", tuning.ltx_sched_terminal).flag("sched_stretch", tuning.ltx_sched_stretch);
        DitChoices choices;
        // First-block cache changes which blocks execute on every step and cannot
        // replay a fixed graph; a two-stage request runs the forward at two
        // geometries, and one captured graph serves one.
        choices.graph = ltx_cuda_graph_enabled() && !geometry.two_stage() && !(tuning.ltx_fbcache && request.steps > 12);
        {
            const auto gpu_config = card_gpu_config(card);
            choices.resident_only = gpu_config.resident_stages.count(stage.op()) > 0;
            choices.stream_gated = gpu_config.stream_when_best.count(stage.op()) > 0;
        }
        // (LTX's own measured ceiling, 4, unless the card's INI or the override names one)
        choices.depths = card_streaming_depths(card, 4);
        // (a card that keeps this stage resident is not overridden: resident_only wins, as it returns first)
        choices.stream_forced = tuning.stream_always("ltx_dit") && !choices.resident_only;
        // (a captured graph replays a resident forward: not offered when only streamed plans are)
        choices.graph = choices.graph && !choices.stream_forced;
        key.flag("graph", choices.graph).flag("resident_only", choices.resident_only)
           .flag("stream_gated", choices.stream_gated).flag("stream_forced", choices.stream_forced)
           .count("prefetch_depth", choices.depths.maximum).flag("prefetch_forced", choices.depths.forced);
        plan_request.templated = true;
        plan_request.trace = [&](std::span<const plan::Dim> symbols) {
            const LtxPipeline::LatentDims dims{lt.in(symbols), lh.in(symbols), lw.in(symbols), blh.in(symbols),
                                               blw.in(symbols), audio.in(symbols)};
            const auto meta_context = fb::meta_input(context, plan::dims_of(context_sizes, symbols));
            torch::Tensor meta_guide;
            if (has_guide) {
                // (stage_image_encode's packing: the base guide, then the full-size one of a two-stage request)
                const int64_t C = LtxVideoVAEImpl::kLatentChannels;
                const auto packed = dims.blh * dims.blw * C
                                  + (geometry.two_stage() ? dims.lh * dims.lw * C : plan::Dim(0));
                meta_guide = fb::meta_input(inputs[1], {packed});
            }
            return dit_drafts(card, *prepared, request, geometry, dims, meta_context, meta_guide, dtype, workspace,
                              choices, traced.emplace_back());
        };
        // The captured graph's identity (design B13), and the run's (forward_av_graphed clears a capture made
        // under another): what fixes the capture's tensors, baked scalars and kernels -- the latent's sizes,
        // the context's layout and sizes, the guide, the audio stream, the frame rate, the dtype and the Sage
        // switch. Per job, from plain numbers: a template serves every geometry, each graph its own.
        ContentDigest capture;
        capture.field("ltx-cuda-graph-capture-v3");
        for (const auto value : {geometry.lt, geometry.lh, geometry.lw, geometry.blh, geometry.blw})
            capture.integer(static_cast<std::uint64_t>(value));
        capture.integer(static_cast<std::uint64_t>(LtxAudioGeom::num_latents(geometry.frames, geometry.fps)));
        capture.integer(std::bit_cast<std::uint64_t>(static_cast<double>(geometry.fps)));
        capture.integer(static_cast<std::uint64_t>(dtype));
        capture.integer(static_cast<std::uint64_t>(context.scalar_type()));
        for (const auto size : fb::weight_sizes(context)) capture.integer(static_cast<std::uint64_t>(size));
        capture.integer(has_guide);
        capture.integer(tuning.ltx_audio);
        capture.integer(tuning.ltx_sage);
        const auto capture_geometry = payload_hash_of(capture.finish());
        plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
            const auto stack = resolved_stack_sig(prepared->loras);
            const auto& source = prepared->bundle.primary;
            for (auto& plan : plans) {
                const auto mode = plan.streamed ? "stream:" + std::to_string(plan.prefetch_depth) : std::string("resident");
                const auto weights = component_key(stage, source.content_tag() + ":ltx_dit" + stack + ":" + mode,
                                                   dtype, ModelSubkind::LtxDit, "ltx_dit");
                if (plan.representation == "ltx-dit-cuda-graph")
                    plan.retained_components = {weights, ltx_graph_content_key(weights, capture_geometry)};
                else plan.retained_components = {weights};
            }
        };
        return run();
    } else if (step == StageStep::ImageEncode || step == StageStep::VaeDecode) {
        if (inputs.size() != 1 || !inputs.front().defined())
            throw std::logic_error("LTX VAE plan has no declared tensor input");
        const bool encode = step == StageStep::ImageEncode;
        const auto& input = inputs.front();
        const auto shape = fb::weight_sizes(input);   // (the job's tensor)
        if (input.dim() != 5 || shape[0] <= 0 || shape[1] <= 0 || shape[3] <= 0 || shape[4] <= 0 ||
            shape[2] != (encode ? 3 : LtxVideoVAEImpl::kLatentChannels) || input.scalar_type() != dtype)
            throw std::invalid_argument("invalid LTX VAE input declaration");
        plan::key_source(key, "vae", prepared->bundle.vae);
        const bool base_guide = encode && geometry.two_stage();
        key.flag("base_guide", base_guide);
        torch::NoGradGuard no_grad;
        std::optional<LtxVaeShape> vae;   // (made once per call, only when some lookup traces)
        const auto model = [&]() -> const LtxVaeShape& {
            if (!vae) {
                // (the weights: constant work of the key's layouts, never the stage's trace or pool)
                const plan::PlanTracePause untraced;
                const MetaAllocationTracePause unpooled;
                vae.emplace(ltx_vae_shape(prepared->bundle.vae, dtype));
            }
            return *vae;
        };
        const auto finish = [&](std::vector<StageResourcePlan>& plans) {
            const auto component = component_key(stage, prepared->bundle.vae.content_tag() + ":ltx_vae", dtype,
                                                 ModelSubkind::LtxTae, "ltx_tae");
            for (auto& plan : plans) plan.retained_components = {component};
        };
        if (encode) {
            // The guide encode, templated on the picture's height and width (B16): [1, 1, 3, H, W], the batch,
            // the frame and the channels structure; ltx_encode_guide and the encoder are on Dims (S1-checked).
            const auto sizes = plan_request.tensor("input.0", input, {0, 1, 2});
            plan_request.templated = true;
            plan_request.finish = finish;
            plan_request.trace = [&](std::span<const plan::Dim> symbols) {
                const auto meta = fb::meta_input(input, plan::dims_of(sizes, symbols));
                return std::vector<plan::PlanDraft>{ltx_vae_plan_draft(model(), card, meta, true,
                                                                       base_guide, 0, 0, {}, traced.emplace_back())};
            };
            return plan::plan_stage(plan_request);
        }
        // The decode: each tiling candidate looked up on its own (the tiling in its key), templated on the
        // latent's spatial sizes and the crop (the model code is on Dims; the frames are the key's, as H3's).
        // The candidates are planned at once (plan::plan_each): each request owns the plan its trace records
        // against, and each trace makes its own module from the one master (a forward on a module shared by
        // several threads is not shown safe for this VAE); what they share of this call none of them changes.
        std::vector<plan::PlanRequest> requests;
        for (const auto tiling : ltx_vae_tilings(input)) {
            auto tiling_request = plan_request;
            tiling_request.key.count("tile", tiling.tile).count("tail_frames", tiling.frames);
            tiling_request.detail += " tile=" + std::to_string(tiling.tile) + " tail=" + std::to_string(tiling.frames);
            // ([1, T, 128, h, w]: the batch, the frames and the channels are structure)
            const auto sizes = tiling_request.tensor("input.0", input, {0, 1, 2});
            const auto out_height = tiling_request.size("out_height", geometry.out_height);
            const auto out_width = tiling_request.size("out_width", geometry.out_width);
            tiling_request.templated = true;
            tiling_request.finish = finish;
            const auto traced_plan = std::make_shared<StageResourcePlan>();
            tiling_request.trace = [&prepared, &card, &input, dtype, sizes, out_height, out_width, tiling,
                                    traced_plan](std::span<const plan::Dim> symbols) {
                std::optional<LtxVaeShape> own;
                {
                    // (the weights: constant work of the key's layouts, never the stage's trace or pool)
                    const plan::PlanTracePause untraced;
                    const MetaAllocationTracePause unpooled;
                    own.emplace(ltx_vae_shape(prepared->bundle.vae, dtype));
                }
                *traced_plan = StageResourcePlan{};   // (each trace of the request from nothing)
                const auto meta = fb::meta_input(input, plan::dims_of(sizes, symbols));
                return std::vector<plan::PlanDraft>{ltx_vae_plan_draft(*own, card, meta, false,
                    false, out_height.in(symbols), out_width.in(symbols), tiling, *traced_plan)};
            };
            requests.push_back(std::move(tiling_request));
        }
        std::vector<StageResourcePlan> alternatives;
        for (auto& plans : plan::plan_each(requests))
            for (auto& plan : plans) alternatives.push_back(std::move(plan));
        return alternatives;
    }
    throw std::logic_error("unknown LTX stage resource plan: " + op);
}
}
