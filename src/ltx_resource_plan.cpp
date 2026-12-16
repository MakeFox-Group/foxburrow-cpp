#include "foxburrow/ltx_resource_plan.hpp"
#include <ATen/Context.h>
#include "foxburrow/component_id.hpp"
#include "foxburrow/cuda_allocator.hpp"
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
#include <spdlog/spdlog.h>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>

namespace foxburrow {
namespace {
constexpr torch::DeviceType meta_device = torch::kMeta;
std::size_t tensor_bytes(const torch::Tensor& tensor) {
    return tensor.defined() ? aligned_device_tensor_bytes(tensor.nbytes()) : 0;
}
std::size_t ring_bytes(std::size_t entry, int depth) {
    const auto rounded = aligned_device_tensor_bytes(entry);
    return checked_resource_mul(rounded, static_cast<std::size_t>(depth + 1));
}
ContentKey component_key(const Stage& stage, const std::string& payload,
                         c10::ScalarType dtype, ModelSubkind subkind, const std::string& slot) {
    auto reference = stage.model_ref(); reference.subkind = subkind;
    return {reference, component_representation_hash(payload_hash_of(payload), dtype, slot)};
}
void finish_trace(StageResourcePlan& plan, const MetaAllocationTraceScope& trace,
                  const torch::Tensor& output, std::size_t input_bytes = 0) {
    plan.retained_input_bytes = input_bytes;
    plan.output_bytes = tensor_bytes(output);
    plan.workspace_reuse_bytes = trace.graph_pool_bytes();
    const auto named = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
    plan.activation_bytes = trace.peak_bytes() > named ? trace.peak_bytes() - named : 0;
    plan.complete = true;
}
std::vector<StageResourcePlan> text_plans(const Stage& stage, const Gpu& card,
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, std::size_t workspace) {
    const auto storage = stage.retain_host_preparation();
    TORCH_CHECK(storage && storage->prepared_inputs.size() == 1,
                "LTX text plan requires CPU-prepared embeddings");
    const auto prompt = std::static_pointer_cast<const PreparedLtxText>(storage->prepared_inputs.front());
    const auto gemma_file = prepared.bundle.text_encoder.read();
    const auto projection_file = prepared.bundle.text_projection.read();
    std::vector<StageResourcePlan> plans;
    // All alternatives use the same resident Gemma representation. The two
    // output projections can stay resident or use the shared streaming ring.
    for (const std::int64_t rows : {0, 512, 256, 128, 64}) {
        StageResourcePlan plan;
        plan.representation = "ltx-text";
        plan.linear_output_tile = rows;
        plan.streamed = rows != 0;
        plan.prefetch_depth = rows ? 1 : 0;
        const auto mode = std::to_string(rows) + ":" + std::to_string(plan.prefetch_depth);
        plan.retained_components = {component_key(stage,
            prepared.bundle.text_encoder.content_tag() + ":" + prepared.bundle.text_projection.content_tag() +
                ":ltx_text:" + mode, dtype, ModelSubkind::LtxGemma, "ltx_gemma")};
        ShapeModuleConstructionScope shapes;
        MetaOperatorPlanningScope operations(card.cuda_index(), plan, workspace);
        LtxTextEncoder model;
        {
            MetaAllocationTraceScope weights(512);
            model->load(WeightSource(*gemma_file), WeightSource(*projection_file), meta_device, dtype);
            plan.resident_weights_bytes = weights.live_bytes();
            plan.transient_load_bytes = weights.peak_bytes() - weights.live_bytes();
            plan.initial_h2d_bytes = weights.allocated_bytes();
        }
        if (rows) {
            const auto columns = model->video_aggregate_embed->weight.size(1);
            const auto layout = tensor_layout({{"weight", dtype, {rows, columns}}, {"bias", dtype, {rows}}});
            plan.streaming_layouts.push_back({"ltx-projection", layout.hash, layout.bytes});
            plan.streaming_ring_bytes = ring_bytes(layout.bytes, plan.prefetch_depth);
            for (const auto& head : {model->video_aggregate_embed, model->audio_aggregate_embed})
                plan.h2d_bytes_per_forward = checked_resource_add(plan.h2d_bytes_per_forward,
                    checked_resource_add(head->weight.nbytes(), head->bias.nbytes()));
            plan.forward_count = prompt->negative ? 2 : 1;
        }
        MetaAllocationTraceScope trace(512, true);
        torch::Tensor video, audio;
        {
            auto encoded = model->encode(prompt->positive, meta_device, dtype, nullptr);
            video = std::move(encoded.first);
            audio = model->encode_audio(encoded.second, dtype, nullptr);
        }
        if (prompt->negative) {
            torch::Tensor negative_video, negative_audio;
            {
                auto encoded = model->encode(*prompt->negative, meta_device, dtype, nullptr);
                negative_video = std::move(encoded.first);
                negative_audio = model->encode_audio(encoded.second, dtype, nullptr);
            }
            const auto tokens = std::max(video.size(1), negative_video.size(1));
            const auto pad = [tokens](const torch::Tensor& tensor) {
                return tensor.size(1) == tokens ? tensor :
                    torch::constant_pad_nd(tensor, {0, 0, 0, tokens - tensor.size(1)}, 0.0);
            };
            video = torch::cat({pad(video), pad(negative_video)}, 0);
            audio = torch::cat({pad(audio), pad(negative_audio)}, 0);
        }
        const auto output = torch::cat({video, audio}, 2).contiguous();
        const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
        finish_trace(plan, trace, output);
        plans.push_back(std::move(plan));
    }
    return plans;
}
std::vector<StageResourcePlan> connector_plans(const Stage& stage, const Gpu& card,
    const PreparedGenerateHost& prepared, const torch::Tensor& input,
    c10::ScalarType dtype, std::size_t workspace) {
    StageResourcePlan plan; plan.representation = "ltx-connectors";
    const auto source = prepared.bundle.text_connectors;
    plan.retained_components = {
        component_key(stage, source.content_tag() + ":ltx_conn", dtype, ModelSubkind::LtxConnector, "ltx_connector"),
        component_key(stage, source.content_tag() + ":ltx_aconn", dtype, ModelSubkind::LtxConnector, "ltx_audio_connector")};
    const auto file = source.read();
    ShapeModuleConstructionScope shapes;
    auto config = LtxDiTImpl::config_from(WeightSource(*file));
    LtxConnector video_model(config), audio_model(config, 2048, true);
    MetaOperatorPlanningScope operations(card.cuda_index(), plan, workspace);
    {
        MetaAllocationTraceScope weights(512);
        video_model->load(WeightSource(*file), meta_device, dtype);
        audio_model->load(WeightSource(*file), meta_device, dtype);
        plan.resident_weights_bytes = weights.live_bytes();
        plan.transient_load_bytes = weights.peak_bytes() - weights.live_bytes();
        plan.initial_h2d_bytes = weights.allocated_bytes();
    }
    const auto context = torch::empty_strided(input.sizes(), input.strides(), input.options().device(meta_device));
    MetaAllocationTraceScope trace(512, true);
    auto video = context.narrow(2, 0, 4096).contiguous();
    auto audio = context.narrow(2, 4096, 2048).contiguous();
    video = video_model->forward(video);
    audio = audio_model->forward(audio);
    const auto output = torch::cat({video, audio}, 2).contiguous();
    const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
    finish_trace(plan, trace, output, tensor_bytes(input));
    return {std::move(plan)};
}
std::vector<StageResourcePlan> dit_plans(const Stage& stage, const Gpu& card,
    const PreparedGenerateHost& prepared, const GenerateParams& request,
    const std::vector<torch::Tensor>& inputs, c10::ScalarType dtype, std::size_t workspace) {
    TORCH_CHECK(!inputs.empty(), "LTX DiT plan has no context input");
    StageResourcePlan plan; plan.representation = "ltx-dit";
    const auto source = prepared.bundle.primary;
    const auto file = source.read();
    ShapeModuleConstructionScope shapes;
    MetaOperatorPlanningScope operations(card.cuda_index(), plan, workspace);
    auto config = LtxDiTImpl::config_from(WeightSource(*file));
    config.stream_blocks = false;
    LtxDiT model(config);
    {
        MetaAllocationTraceScope weights(512);
        model->load(WeightSource(*file), source.path(), meta_device, dtype);
        for (const auto& [lora, scale] : prepared.loras)
            model->apply_lora(WeightSource(*lora), scale, meta_device, dtype);
        if (prepared.loras.size() > 1)
            for (const auto& module : model->modules(false))
                if (auto* linear = dynamic_cast<nn::LinearImpl*>(module.get())) linear->compact_loras();
        plan.resident_weights_bytes = weights.live_bytes();
        plan.transient_load_bytes = weights.peak_bytes() - weights.live_bytes();
        plan.initial_h2d_bytes = weights.allocated_bytes();
    }
    std::vector<torch::Tensor> meta_inputs;
    std::size_t retained = 0;
    for (const auto& input : inputs) {
        meta_inputs.push_back(input.defined() ? torch::empty_strided(input.sizes(), input.strides(),
            input.options().device(meta_device)) : torch::Tensor{});
        retained = checked_resource_add(retained, tensor_bytes(input));
    }
    const auto geometry = LtxPipeline::geometry_for(request);
    {
        MetaAllocationTraceScope trace(512, true);
        // As stage_dit_sample: a two-stage request's upsampler and latent
        // statistics are loaded inside the stage and are part of its trace.
        std::optional<LtxPipeline::Refine> refine;
        if (geometry.two_stage()) refine = LtxPipeline::load_refine(prepared.bundle.vae, meta_device, dtype);
        const auto output = LtxPipeline::sample_dit(request, geometry,
            meta_inputs.front(), meta_inputs.size() > 1 ? meta_inputs[1] : torch::Tensor{}, model, meta_device, dtype,
            refine ? &*refine : nullptr);
        const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
        finish_trace(plan, trace, output, retained);
        // What the run holds at its fullest against what the reuse pool grows
        // to holding it (the pool never splits a block).
        spdlog::info("[ltx] DiT plan on cuda:{}: {}x{} latent, {} latent frames{}, live peak {:.1f} MiB, "
                     "reuse pool {:.1f} MiB in {} blocks",
                     card.cuda_index(), geometry.lw, geometry.lh, geometry.lt,
                     geometry.two_stage() ? ", two stages" : "",
                     trace.peak_bytes() / 1048576.0, trace.graph_pool_bytes() / 1048576.0,
                     current_meta_pool_slot_sizes().size());
    }
    const auto lora_key = resolved_stack_sig(prepared.loras);
    const auto make_identity = [&](StageResourcePlan& alternative) {
        const auto mode = alternative.streamed ? "stream:" + std::to_string(alternative.prefetch_depth) : "resident";
        alternative.retained_components = {component_key(stage, source.content_tag() + ":ltx_dit" +
            lora_key + ":" + mode, dtype, ModelSubkind::LtxDit, "ltx_dit")};
    };
    make_identity(plan);
    std::vector<StageResourcePlan> plans;
    // A captured forward retains one complete execution pool at stable virtual
    // addresses for the lifetime of the DiT copy.  The metadata trace's
    // best-fit pool high-water is the conservative byte-exact bound for that
    // storage: it covers every tensor allocation made by the same forward plus
    // the sampler's surrounding tensors.  Charge a distinct alternative so a
    // card may select graph replay only when it can own both the ordinary stage
    // workspace and the captured pool.  The eager resident alternative remains
    // available when that additional durable storage does not fit.
    //
    // First-block cache changes which blocks execute on every step and cannot
    // replay a fixed graph.  Mirror forward_av_graphed's eligibility rule here
    // so the scheduler never buys graph storage for an execution that must use
    // eager forwards.
    // A two-stage request runs the forward at two geometries; one captured
    // graph serves one, so it stays on eager forwards.
    if (ltx_cuda_graph_enabled() && !geometry.two_stage()
        && !(runtime_tuning().ltx_fbcache && request.steps > 12)) {
        auto graph = plan;
        graph.representation = "ltx-dit-cuda-graph";
        graph.graph_storage_bytes = graph.workspace_reuse_bytes;
        if (model->graph_geometry_signature().empty())
            throw std::logic_error("LTX graph metadata did not record a capture layout");
        graph.retained_components.push_back(ltx_graph_content_key(
            graph.retained_components.front(), model->graph_geometry_signature()));
        // Graph replay submits the captured forward as one driver operation per
        // diffusion step.  Arithmetic is unchanged; only the thousands of
        // eager launches represented by operator_invocations are collapsed.
        // This distinction lets measured launch cost select the graph while
        // preserving the ordinary compute-operation price.
        graph.operator_invocations = static_cast<std::uint64_t>(
            std::max(1, request.steps));
        plans.push_back(std::move(graph));
    }
    plans.push_back(plan);
    // A card whose [GPU-…] resident_stages lists this stage is offered no
    // streamed alternative: what does not fit it resident goes elsewhere. One
    // whose stream_when_best lists it is offered them gated: used only when
    // streaming there is clearly best (stream_clearly_best).
    bool gated = false;
    if (const auto* dispatcher = dispatcher_for_generate(); dispatcher && !card.lane_indices().empty()) {
        const auto& gpu_config = dispatcher->gpu_config(card.lane_indices().front());
        if (gpu_config.resident_stages.count(stage.op_tag())) return plans;
        gated = gpu_config.stream_when_best.count(stage.op_tag()) > 0;
    }
    // Replay each actual block loader once to measure its bump allocation
    // sequence. A ring retains temporary load storage until that block retires.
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
    for (int depth = 1; depth <= std::min(4, config.num_layers); ++depth) {
        auto streamed = plan;
        streamed.streamed = true; streamed.prefetch_depth = depth;
        streamed.stream_when_best = gated;
        streamed.representation = "ltx-dit-stream-" + std::to_string(depth);
        streamed.resident_weights_bytes -= block_live;
        streamed.streaming_layouts = {{"ltx-block", layout.hash, maximum_entry}};
        streamed.streaming_ring_bytes = ring_bytes(maximum_entry, depth);
        streamed.h2d_bytes_per_forward = block_h2d;
        streamed.forward_count = request.steps +
            (geometry.two_stage() ? static_cast<int>(ltx_refine_sigmas().size()) - 1 : 0);
        streamed.initial_h2d_bytes = plan.initial_h2d_bytes > block_h2d ? plan.initial_h2d_bytes - block_h2d : 0;
        make_identity(streamed);
        plans.push_back(std::move(streamed));
    }
    return plans;
}
}
// THE DiT's PLAN IS MADE FOR A BUCKET OF CONTEXT LENGTHS. The text encoder
// pads every prompt to about 1,024 tokens, so ordinary prompts already share
// one plan; past that the context grows the plan ~0.034 MiB a token (6,000
// tokens 484 MiB against 315 MiB, glucose 2026-12-16) and, keyed on the exact
// length, each long prompt built its own. The plan is traced at the context
// length rounded up to a multiple of this; the step runs at its real length.
// (Owner, 2026-12-16: 1,024.)
constexpr int64_t kLtxDitContextBucket = 1024;

std::vector<StageResourcePlan> ltx_resource_plans(const Stage& stage, const Gpu& card,
                                                const std::vector<torch::Tensor>& given_inputs) {
    // (the DiT's context [batch, tokens, channels] at its bucket's length: only its shape is read)
    std::vector<torch::Tensor> bucketed;
    if (stage.op_tag() == "ltx_dit_sample") {
        if (given_inputs.empty() || !given_inputs.front().defined() || given_inputs.front().dim() != 3)
            throw std::logic_error("LTX DiT plan has no [batch, tokens, channels] context input");
        bucketed = given_inputs;
        const auto& context = given_inputs.front();
        const auto tokens = context.size(1);
        const auto bucket = (tokens + kLtxDitContextBucket - 1) / kLtxDitContextBucket * kLtxDitContextBucket;
        bucketed.front() = torch::empty({context.size(0), bucket, context.size(2)},
                                        context.options().device(torch::kMeta));
    }
    const auto& inputs = bucketed.empty() ? given_inputs : bucketed;
    // (the encoder's plan reads the card's live NVENC pool -- an idle session, the measured session size --
    // so it is never a shared plan; it costs nothing to make)
    if (stage.op_tag() == "ltx_encode_video")
        return std::vector<StageResourcePlan>{video_encoder_resource_plan(inputs, card.cuda_index())};
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    const auto* dispatcher = dispatcher_for_generate();
    if (!prepared || !dispatcher) throw std::logic_error("LTX resource planning has no prepared source metadata");
    const auto job = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
    TORCH_CHECK(job, "LTX stage lost its admitted generation attempt");
    auto request = job->params(); request.resolved_loras = prepared->loras;
    const auto dtype = torch::kBFloat16;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    // A SHARED key (2026-12-16): the plans are the burrow's, reused by every job whose key matches, so the key
    // names everything the builders below read. Before, the cache was the stage's own and its key could leave
    // out what one job never changes (the step count, the output size): every job replanned, 13-16 s for a
    // large LTX decode. What they read: the job's settings (generate_plan_signature: all but prompt, seeds,
    // picture bytes) and the LoRAs' contents; the prompt only through its prepared shapes (text) or the stage's inputs (the rest);
    // the model contents and the stage's model reference (named in the plans' component keys); the card,
    // its workspace grant and its per-card stage lists; the LTX runtime settings.
    std::ostringstream key;
    key << std::setprecision(std::numeric_limits<double>::max_digits10);
    key << stage.op_tag() << ':' << card.cuda_index() << ':' << static_cast<int>(dtype)
        << ':' << prepared->request_signature << ':' << workspace
        << ":request:" << generate_plan_signature(request)
        // (the LoRAs' contents, not their names: a file replaced under its name has another rank and shape,
        // and the DiT plan's bytes and component key follow them)
        << ":loras:" << resolved_stack_sig(prepared->loras);
    const auto reference = stage.model_ref();
    key << ":ref:" << static_cast<int>(reference.family) << ':' << static_cast<int>(reference.subkind)
        << ':' << std::quoted(reference.label);
    for (const auto& source : {prepared->bundle.primary, prepared->bundle.text_encoder,
                              prepared->bundle.text_projection, prepared->bundle.text_connectors,
                              prepared->bundle.vae, prepared->bundle.audio_vae})
        key << ':' << (source ? source.content_tag() : std::string("-"));
    if (!card.lane_indices().empty()) {
        const auto& gpu_config = dispatcher->gpu_config(card.lane_indices().front());
        key << ":resident:" << gpu_config.resident_stages.count(stage.op_tag())
            << ":stream-best:" << gpu_config.stream_when_best.count(stage.op_tag());
    }
    const auto& tuning = runtime_tuning();
    key << ":runtime:" << ltx_cuda_graph_enabled() << ':' << tuning.ltx_sage << ':' << tuning.ltx_eta
        << ':' << tuning.ltx_audio << ':' << tuning.ltx_upsampler << ':' << tuning.ltx_fbcache
        << ':' << tuning.ltx_fbcache_threshold << ':' << tuning.ltx_fbcache_warmup
        << ':' << tuning.ltx_fbcache_max_consec_skips << ':' << tuning.ltx_fbcache_taylor_order
        << ':' << tuning.ltx_sched_base_shift << ':' << tuning.ltx_sched_max_shift
        << ':' << tuning.ltx_sched_terminal << ':' << tuning.ltx_sched_stretch
        << ":cudnn:" << at::globalContext().deterministicCuDNN() << ':' << at::globalContext().allowTF32CuDNN()
        << ':' << at::globalContext().allowTF32CuBLAS();
    const auto layout = [&](const torch::Tensor& input) {
        if (!input.defined()) { key << ":undefined"; return; }
        key << ':' << static_cast<int>(input.scalar_type());
        for (const auto extent : input.sizes()) key << ',' << extent;
        for (const auto stride : input.strides()) key << '/' << stride;
    };
    for (const auto& input : inputs) layout(input);
    if (stage.op_tag() == "ltx_text_encode") {
        // (the text plan's shapes follow the prompt: its prepared embeddings, positive and negative)
        const auto storage = stage.retain_host_preparation();
        TORCH_CHECK(storage && storage->prepared_inputs.size() == 1,
                    "LTX text plan requires CPU-prepared embeddings");
        const auto prompt = std::static_pointer_cast<const PreparedLtxText>(storage->prepared_inputs.front());
        key << ":positive:" << prompt->positive.real_tokens;
        layout(prompt->positive.embedding); layout(prompt->positive.mask);
        key << ":negative:" << prompt->negative.has_value();
        if (prompt->negative) {
            key << ':' << prompt->negative->real_tokens;
            layout(prompt->negative->embedding); layout(prompt->negative->mask);
        }
    }
    const auto geometry_detail = [&] {
        const auto geometry = LtxPipeline::geometry_for(request);
        return "width=" + std::to_string(geometry.out_width) + " height=" + std::to_string(geometry.out_height)
            + " frames=" + std::to_string(request.frames);
    }();
    return shared_resource_plans({"ltx", stage.op_tag(), card.cuda_index(), geometry_detail},
                                 key.str(), [&] {
        torch::NoGradGuard no_grad;
        if (stage.op_tag() == "ltx_text_encode") return text_plans(stage, card, *prepared, dtype, workspace);
        if (stage.op_tag() == "ltx_connect") {
            TORCH_CHECK(inputs.size() == 1, "LTX connectors require one context");
            return connector_plans(stage, card, *prepared, inputs.front(), dtype, workspace);
        }
        if (stage.op_tag() == "ltx_dit_sample") return dit_plans(stage, card, *prepared, request, inputs, dtype, workspace);
        if (stage.op_tag() == "ltx_image_encode" || stage.op_tag() == "ltx_vae_decode") {
            if (inputs.size() != 1 || !inputs.front().defined())
                throw std::logic_error("LTX VAE plan has no declared tensor input");
            const auto& source = prepared->bundle.vae;
            const auto component = component_key(stage, source.content_tag() + ":ltx_vae", dtype, ModelSubkind::LtxTae, "ltx_tae");
            const bool encode = stage.op_tag() == "ltx_image_encode";
            const auto geometry = LtxPipeline::geometry_for(request);
            return ltx_vae_resource_plans(source, card, {component}, inputs.front(), dtype, encode,
                                          encode && geometry.two_stage(),
                                          encode ? 0 : geometry.out_height, encode ? 0 : geometry.out_width);
        }
        throw std::logic_error("unknown LTX stage resource plan: " + stage.op_tag());
    });
}
}
