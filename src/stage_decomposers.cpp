#include "foxburrow/vae_cache.hpp"
#include "foxburrow/h3_resource_plan.hpp"
#include "foxburrow/stage_decomposers.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/sdxl_resource_plan.hpp"
#include "foxburrow/sdxl_stage_fusion.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/image_family_resource_plan.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/image_io.hpp"     // decode_image_bytes (Enhance source stage)
#include "foxburrow/flux2_pipeline.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/pixel_ceiling.hpp"
#include "foxburrow/zimage_pipeline.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/anima_image.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/ltx_resource_plan.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include "foxburrow/lora_bake.hpp"   // bake_backend / BakeDeviceScope (SDXL GPU LoRA bake stage)
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace foxburrow {

namespace {

// A video is encoded at its output size on the card's retained NVENC session, whose geometry is fixed at boot
// ([defaults] nvenc_max_width/height). A video larger than that would fail at the encoder after its whole render
// (H3 caps only the area, so a long, thin request keeps its long edge): it is refused here, when the job is taken.
// (WontFitForever, see classify_error: never here again, while a burrow configured larger may still take it.)
//
// A video smaller than the floor ([defaults] nvenc_min_width/height) is refused here too, as an invalid request
// (ParamInvalid: no burrow makes it). NVENC's own minimum would otherwise fail it after the whole render, and
// the failure was retried on every attempt.
void require_encodable(int out_width, int out_height) {
    const auto& tuning = runtime_tuning();
    if (out_width < tuning.nvenc_min_width || out_height < tuning.nvenc_min_height)
        throw std::invalid_argument("video size " + std::to_string(out_width) + "x" + std::to_string(out_height)
            + " out of range: a video is at least " + std::to_string(tuning.nvenc_min_width) + "x"
            + std::to_string(tuning.nvenc_min_height));
    if (out_width > tuning.nvenc_max_width || out_height > tuning.nvenc_max_height)
        throw std::invalid_argument("video size " + std::to_string(out_width) + "x" + std::to_string(out_height)
            + " out of range for the video encoder (at most " + std::to_string(tuning.nvenc_max_width) + "x"
            + std::to_string(tuning.nvenc_max_height) + ")");
}

const GenerateJob& as_generate(const Job& job) {
    auto* g = dynamic_cast<const GenerateJob*>(&job);
    if (!g) {
        throw std::logic_error("StageDecomposer::decompose: job is not a GenerateJob");
    }
    return *g;
}

// A Stage needs a mutable copy of the Job's canonical GenerateParams so
// the Dispatcher can enrich it in-place (resolve_loras + per-card tile/
// cache defaults) without mutating the Job's authoritative copy. Each
// stage independently copies + enriches; the enrichment is idempotent
// given identical params.
inline foxburrow::GenerateParams params_copy_for(const GenerateJob& g, const Stage* stage)
{
    auto req = g.params();
    if (const auto* dispatcher = dispatcher_for_generate())
        dispatcher->apply_generate_defaults(req);
    if (req.prepared_sdxl) {
        req.prepared_inpaint = req.prepared_sdxl->image_inputs();
        req.prepared_prompts = req.prepared_sdxl->prompt_inputs();
    }
    if (stage) {
        if (const auto storage = stage->retain_host_preparation()) req.prepared_anima_image = storage->anima_image;
        if (const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage->model_identity())) {
            req.prepared_host = identity->snapshot();
            if (!req.prepared_host && stage->role() != StageRole::Prep)
                throw std::logic_error("GPU stage reached execution before host preparation publication");
            if (req.prepared_host) req.resolved_loras = req.prepared_host->loras;
        }
    }
    return req;
}

// Resolve the attempt bound at DAG admission. A stale stage must never read
// parameters or publish output through a new job that reused the public ID.
std::shared_ptr<GenerateJob> generate_job_for(const Stage& s)
{
    auto job = WorkQueue::instance().get_job_for_stage(s.id());
    if (!job) {
        throw std::runtime_error(
            std::string("stage ") + s.id() +
            ": parent Job " + s.job_id() + " not in queue");
    }
    auto gj = std::dynamic_pointer_cast<GenerateJob>(job);
    if (!gj) {
        throw std::runtime_error(
            std::string("stage ") + s.id() +
            ": parent Job is not a GenerateJob");
    }
    return gj;
}

std::size_t tensor_storage_bytes(const std::vector<std::int64_t>& shape,
                                 c10::ScalarType dtype) {
    std::size_t elements = 1;
    for (const auto extent : shape) {
        if (extent <= 0) throw std::invalid_argument("nonpositive stage tensor extent");
        elements = checked_resource_mul(elements, static_cast<std::size_t>(extent));
    }
    return checked_resource_mul(elements, c10::elementSize(dtype));
}

StageResourcePlan noise_resource_plan(const Stage& stage, const Gpu& card,
    const std::vector<std::int64_t>& shape, c10::ScalarType output_dtype) {
    const auto job = generate_job_for(stage);
    const auto fp32 = tensor_storage_bytes(shape, c10::kFloat);
    StageResourcePlan plan;
    plan.representation = "seeded-noise";
    plan.output_bytes = tensor_storage_bytes(shape, output_dtype);
    if (job->params().subseed_strength > 0.0f) {
        auto reduced_shape = shape;
        reduced_shape.erase(reduced_shape.begin() + 2);
        const auto reduced = tensor_storage_bytes(reduced_shape, c10::kFloat);
        // slerp holds low/high, both normalized tensors, two scaled products,
        // and their sum; dot, omega, sine and both blend factors stay live.
        const auto blend_peak = checked_resource_add(checked_resource_mul(fp32, 7),
            checked_resource_mul(reduced, 5));
        plan.activation_bytes = blend_peak - plan.output_bytes;
        plan.library_workspace_bytes = std::max(
            fp32_reduction_workspace(card.cuda_index(), shape, 2),
            fp32_reduction_workspace(card.cuda_index(), reduced_shape, -1));
        if (output_dtype != c10::kFloat)
            plan.activation_bytes = std::max(plan.activation_bytes, fp32);
    } else if (output_dtype != c10::kFloat) {
        plan.activation_bytes = fp32;
    }
    plan.complete = true;
    return plan;
}

StageResourcePlan image_pack_resource_plan(const std::vector<torch::Tensor>& inputs,
                                          std::size_t simultaneous_float_buffers) {
    if (inputs.size() != 1 || !inputs.front().defined())
        throw std::logic_error("image packing plan has no source image");
    const auto& image = inputs.front();
    if (!at::isFloatingType(image.scalar_type()))
        throw std::logic_error("image packing requires floating point image input");
    StageResourcePlan plan;
    plan.representation = "rgb-u8-pack";
    // Pointwise transforms preserve input dtype. The converted byte image
    // remains live until its blocking host transfer has completed.
    plan.activation_bytes = checked_resource_mul(image.nbytes(), simultaneous_float_buffers);
    plan.output_bytes = static_cast<std::size_t>(image.numel());
    plan.complete = true;
    return plan;
}

class GenerateHostPrepStage final : public Stage {
public:
    GenerateHostPrepStage(JobId job, SchedulingClass sc, ModelRef model,
                         std::shared_ptr<PreparedGenerateModel> prepared)
        : Stage(std::move(job), std::string(family_to_string(model.family)) + "_load", sc, model),
          prepared_(std::move(prepared)) { set_model_identity(prepared_); }
    StageRole role() const override { return StageRole::Prep; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&, const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-preparation";
        plan.complete = true;
        return {std::move(plan)};
    }
    void run(Lane&, StageBus&) override {
        auto job = generate_job_for(*this);
        auto req = params_copy_for(*job, this);
        auto* dispatcher = dispatcher_for_generate();
        if (!dispatcher) throw std::logic_error("host preparation has no dispatcher");
        dispatcher->prepare_generate_host(req, *job);
        prepared_->publish(std::move(req.prepared_host));
    }
private:
    std::shared_ptr<PreparedGenerateModel> prepared_;
};

class GenerateStageStoragePrep final : public Stage {
public:
    GenerateStageStoragePrep(const std::shared_ptr<Stage>& target,
                             std::shared_ptr<PreparedGenerateModel> prepared)
        : Stage(target->job_id(), target->op_tag() + "_load", target->sched_class(), target->model_ref()),
          target_(target), prepared_(std::move(prepared)) {
        declare_after(OutputRef{0, 0});
        for (const auto& ref : target->inputs()) declare_after(ref);
        for (const auto& ref : target->after()) declare_after(ref);
        if (target->op_tag() == "ltx_image_encode") declare_output({0, 1});
        set_model_identity(prepared_);
    }
    StageRole role() const override { return StageRole::Prep; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&, const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "stage-host-storage";
        plan.complete = true;
        return {std::move(plan)};
    }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("host storage preparation lost its target stage");
        const auto prepared = prepared_->snapshot();
        if (!prepared) throw std::logic_error("host storage preparation has no source metadata");
        std::vector<ModelSubkind> components;
        const auto& card = Gpus::instance().lane(0).card();
        for (const auto& key : target->keep_set(card))
            if (std::find(components.begin(), components.end(), key.ref.subkind) == components.end())
                components.push_back(key.ref.subkind);
        // Init-latent stages perform VAE encoding only for image conditioning.
        const auto job = generate_job_for(*this);
        if (!job->params().init_image.empty() && target->op_tag().find("init_latent") != std::string::npos) {
            switch (prepared->family) {
                case ModelFamily::ZImage: components.push_back(ModelSubkind::ZImageVae); break;
                case ModelFamily::Flux2: components.push_back(ModelSubkind::Flux2Vae); break;
                case ModelFamily::Anima: components.push_back(ModelSubkind::AnimaVae); break;
                case ModelFamily::Moss: components.push_back(ModelSubkind::MossVae); break;
                default: break;
            }
        }
        auto* dispatcher = dispatcher_for_generate();
        if (!dispatcher) throw std::logic_error("stage host preparation has no dispatcher");
        std::optional<LtxTextPreparationPlan> ltx_text_plan;
        if (target->op_tag() == "ltx_text_encode") {
            const auto& req = job->params();
            const auto negative = req.cfg_scale > 1.0 && !req.negative_prompt.empty()
                ? std::optional<std::string>(req.negative_prompt) : std::nullopt;
            ltx_text_plan = plan_ltx_text(prepared->bundle.text_encoder, req.positive_prompt, negative);
        }
        std::optional<LtxImagePreparationPlan> image_plan;
        std::optional<HostPreparationStep> image_step;
        std::shared_ptr<const PreparedLtxImage> prepared_image;
        if (target->op_tag() == "ltx_image_encode") {
            image_plan = LtxPipeline::plan_image(job->params(),
                LtxPipeline::geometry_for(job->params()), torch::kBFloat16);
            image_step = HostPreparationStep{
                {image_plan->key, image_plan->destination_bytes, image_plan->peak_bytes},
                [&](PreparedHostStorage& result) {
                    prepared_image = LtxPipeline::prepare_image(job->params(), *image_plan);
                    result.prepared_inputs.push_back(prepared_image);
                }};
        }
        std::optional<AnimaImagePreparationPlan> anima_image_plan;
        const bool moss = prepared->family == ModelFamily::Moss;
        if ((prepared->family == ModelFamily::Anima || moss) && !job->params().init_image.empty()) {
            const auto& req = job->params();
            const auto& op = target->op_tag();
            const std::string family = moss ? "moss_" : "anima_";
            const bool image_input = op == family + "init_latent" || op == family + "inpaint_encode" ||
                op == family + "enhance_encode" || op == family + "enhance_source" ||
                (op == family + "vae_decode" && !req.init_mask.empty() && req.inpaint_full_res && req.hires_upscale <= 1.001f);
            if (image_input) {
                // Both families' latents are /16 pixels (the DiT's 2x2 patch; MOSS's VAE patches).
                int height = moss ? std::max(1, (req.height + 8) / 16) * 16 : ((req.height / 8 + 1) / 2) * 16;
                int width = moss ? std::max(1, (req.width + 8) / 16) * 16 : ((req.width / 8 + 1) / 2) * 16;
                if (op == family + "enhance_source") width = height = 0;
                if (op == family + "inpaint_encode" || op == family + "vae_decode") {
                    auto refs = target->inputs();
                    refs.insert(refs.end(),target->after().begin(),target->after().end());
                    const auto retained = bus.retained_inputs(refs);
                    const auto channels = moss ? 128 : 16;
                    const auto stride = moss ? 16 : 8;
                    const auto found = std::find_if(retained.begin(),retained.end(),[channels](const auto& tensor) {
                        return tensor.defined() && tensor.dim() == 4 && tensor.size(1) == channels;
                    });
                    if (found == retained.end()) throw std::logic_error("image preparation lost its latent geometry");
                    height = found->size(2) * stride; width = found->size(3) * stride;
                }
                anima_image_plan = plan_anima_image(req,width,height);
                image_step = HostPreparationStep{
                    {anima_image_plan->key,anima_image_plan->destination_bytes,anima_image_plan->peak_bytes},
                    [&](PreparedHostStorage& result) {
                        result.anima_image = prepare_anima_image(req,*anima_image_plan);
                    }};
            }
        }
        if (const int reference = moss ? MossPipeline::reference_index(target->op_tag()) : -1; reference >= 0) {
            // A MOSS reference picture: decoded and resized here, at the size its
            // own dimensions give (MossPipeline::reference_size), for its encode stage.
            const auto& req = job->params();
            const auto& source = req.ref_images.at(static_cast<std::size_t>(reference));
            const auto header = plan_image_decode(source.data(), source.size());
            const auto [width, height] = MossPipeline::reference_size(header.width, header.height, req.ref_max_edge);
            anima_image_plan = plan_anima_image(req, width, height, reference);
            image_step = HostPreparationStep{
                {anima_image_plan->key,anima_image_plan->destination_bytes,anima_image_plan->peak_bytes},
                [&](PreparedHostStorage& result) {
                    result.anima_image = prepare_anima_image(req,*anima_image_plan);
                }};
        }
        auto storage = dispatcher->prepare_generate_stage_host(*prepared, components,
            ltx_text_plan ? &*ltx_text_plan : nullptr, image_step ? &*image_step : nullptr);
        if (prepared_image)
            bus.publish(id(), 0, prepared_image->pixels, torch::Device(torch::kCPU));
        try {
            if (target->op_tag().find("esrgan") != std::string::npos) {
                const auto& requested = job->params().hires_upscaler;
                const auto name = requested.empty() || requested == "latent"
                    ? std::string("RealESRGAN_x2plus") : requested;
                storage->owners.push_back(global_upscaler_cache().prepare(name));
            }
        } catch (const HostCapacityUnavailable& blocked) {
            if (!storage->can_admit_additional) throw;
            // The shared predicate retains metadata only between retries and
            // rechecks both source prerequisites and any published derivation.
            rethrow_host_transaction(blocked, storage->can_admit_additional);
        }
        target->set_host_preparation(std::move(storage));
    }
private:
    std::weak_ptr<Stage> target_;
    std::shared_ptr<PreparedGenerateModel> prepared_;
};

class UpscalerSourcePrep final : public Stage {
public:
    explicit UpscalerSourcePrep(const std::shared_ptr<Stage>& target)
        : Stage(target->job_id(), target->op_tag() + "_load", target->sched_class(), target->model_ref()),
          target_(target) {
        declare_after(OutputRef{0, 0});
        for (const auto& ref : target->inputs()) declare_after(ref);
        for (const auto& ref : target->after()) declare_after(ref);
    }
    StageRole role() const override { return StageRole::Prep; }
    bool prep_is_warm() const override {
        return global_upscaler_cache().is_warm(model_ref().label);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "upscaler-source";
        plan.complete = true;
        return {std::move(plan)};
    }
    void run(Lane&, StageBus&) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("upscaler preparation lost its stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(global_upscaler_cache().prepare(target->model_ref().label));
        target->set_host_preparation(std::move(storage));
    }
private:
    std::weak_ptr<Stage> target_;
};

std::shared_ptr<ModelBase> prepared_upscaler_for(const Stage& stage) {
    const auto storage = stage.retain_host_preparation();
    if (storage)
        for (const auto& owner : storage->owners)
            if (owner && owner->key().ref.subkind == ModelSubkind::Upscaler) return owner;
    throw std::logic_error("hires upscaler resource plan has no prepared source");
}

foxburrow::ZImagePipeline*
ensure_zimage_pipeline_for(Lane& lane, foxburrow::GenerateParams& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "Z-Image stage: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    foxburrow::Pipeline* p = disp->prepare_pipeline_for_generate(lane.index(), req);
    auto* zi = dynamic_cast<foxburrow::ZImagePipeline*>(p);
    if (!zi) {
        throw std::runtime_error(
            "Z-Image stage: prepared pipeline is not a ZImageStageDecomposer");
    }
    // STAMP THE LANE. Streamed components key their device copy by it, so a
    // pipeline that never learned its lane would silently share one module
    // across every lane of the card -- the corruption this exists to stop.
    if (zi) zi->set_lane_slot(lane.split_slot());
    return zi;
}

// ---- Stage::keep_set() helpers ------------------------------------------
//
// SDXL preparation publishes exact component payloads. A pending identity
// supplies no credit; placement never reads a checkpoint or guesses a bake.
//
// Stages with no components to keep return {} — they still have to SAY so,
// because keep_set() is pure virtual precisely to stop a new stage silently
// declaring nothing and being admitted with its weights unprotected.
enum class SdxlComp : std::uint8_t { Unet, ClipL, ClipG, Vae };

std::vector<foxburrow::ContentKey>
sdxl_keep_keys(const Stage& stage, std::initializer_list<SdxlComp> comps)
{
    if (const auto& identity = stage.model_identity()) {
        std::vector<ModelSubkind> kinds;
        for (auto component : comps) {
            switch (component) {
                case SdxlComp::Unet: kinds.push_back(ModelSubkind::SdxlUnet); break;
                case SdxlComp::ClipL: kinds.push_back(ModelSubkind::SdxlClipL); break;
                case SdxlComp::ClipG: kinds.push_back(ModelSubkind::SdxlClipG); break;
                case SdxlComp::Vae: kinds.push_back(ModelSubkind::SdxlVae); break;
            }
        }
        return identity->component_keys(kinds);
    }
    return {};
}

// KEEP-SET KEYS BY REFERENCE — "pin MY components", the question a keep set asks.
//
// sdxl_keep_keys() above answers it by CONTENT, which it can only do because the
// dispatcher caches per-component payloads for SDXL alone. Every other family
// computes its payloads inside the pipeline from content_tag(file), so a stage
// has nothing to consult -- which is exactly why 39 of these bodies were empty
// stubs and the keep_set -> tokens_for -> reserve chain was unjoinable.
//
// A key with no payload resolves through Gpu::key_matches_entry's REFERENCE arm
// (family, subkind, label). That is the right predicate here: a stage is not
// asking whether someone else's byte-identical copy would do, it is asking not
// to have its own weights evicted mid-forward.
inline std::vector<foxburrow::ContentKey>
ref_keep_keys(const foxburrow::ModelRef& m,
              std::initializer_list<foxburrow::ModelSubkind> sks)
{
    std::vector<foxburrow::ContentKey> out;
    if (m.label.empty()) return out;      // unnamed stage -> nothing to pin
    for (auto sk : sks) {
        foxburrow::ContentKey k;
        k.ref = foxburrow::ModelRef{m.family, sk, m.label};
        out.push_back(k);                 // hash deliberately left invalid
    }
    return out;
}

foxburrow::SDXLPipeline*
ensure_sdxl_pipeline_for(Lane& lane, foxburrow::GenerateParams& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "SDXL stage: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    foxburrow::Pipeline* p = disp->prepare_pipeline_for_generate(lane.index(), req);
    auto* sx = dynamic_cast<foxburrow::SDXLPipeline*>(p);
    if (!sx) {
        throw std::runtime_error(
            "SDXL stage: prepared pipeline is not a SDXLPipeline");
    }
    // STAMP THE LANE. Streamed components key their device copy by it, so a
    // pipeline that never learned its lane would silently share one module
    // across every lane of the card -- the corruption this exists to stop.
    if (sx) sx->set_lane_slot(lane.split_slot());
    return sx;
}

foxburrow::Flux2Pipeline*
ensure_flux2_pipeline_for(Lane& lane, foxburrow::GenerateParams& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "Flux2 stage: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    foxburrow::Pipeline* p = disp->prepare_pipeline_for_generate(lane.index(), req);
    auto* f2 = dynamic_cast<foxburrow::Flux2Pipeline*>(p);
    if (!f2) {
        throw std::runtime_error(
            "Flux2 stage: prepared pipeline is not a Flux2StageDecomposer");
    }
    // STAMP THE LANE. Streamed components key their device copy by it, so a
    // pipeline that never learned its lane would silently share one module
    // across every lane of the card -- the corruption this exists to stop.
    if (f2) f2->set_lane_slot(lane.split_slot());
    return f2;
}

foxburrow::AnimaPipeline*
ensure_anima_pipeline_for(Lane& lane, foxburrow::GenerateParams& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "Anima stage: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    foxburrow::Pipeline* p = disp->prepare_pipeline_for_generate(lane.index(), req);
    auto* an = dynamic_cast<foxburrow::AnimaPipeline*>(p);
    if (!an) {
        throw std::runtime_error(
            "Anima stage: prepared pipeline is not an AnimaPipeline");
    }
    // STAMP THE LANE. Streamed components key their device copy by it, so a
    // pipeline that never learned its lane would silently share one module
    // across every lane of the card -- the corruption this exists to stop.
    if (an) an->set_lane_slot(lane.split_slot());
    return an;
}

// Pack a GeneratedImage (H*W*3 packed uint8 RGB) into a CPU uint8
// tensor [H, W, 3] for transit through the StageBus.
torch::Tensor tensor_from_image(const foxburrow::GeneratedImage& img) {
    auto t = torch::from_blob(
        const_cast<std::uint8_t*>(img.rgb.data()),
        {img.height, img.width, 3},
        torch::TensorOptions().dtype(torch::kUInt8)).clone();
    return t;
}

// Inverse: unpack a [H, W, 3] uint8 CPU tensor back into a GeneratedImage.
foxburrow::GeneratedImage image_from_tensor(const torch::Tensor& t) {
    auto cpu = t.to(torch::kCPU, torch::kUInt8).contiguous();
    foxburrow::GeneratedImage img;
    img.height = static_cast<int>(cpu.size(0));
    img.width  = static_cast<int>(cpu.size(1));
    img.rgb.assign(cpu.data_ptr<std::uint8_t>(),
                   cpu.data_ptr<std::uint8_t>() + (img.height * img.width * 3));
    return img;
}


}  // namespace

// ============================================================================
// SDXL — real Stage subclasses (coarse-phase variant: each Stage maps
// onto one of SDXLPipeline's existing per-phase entry points —
// generate_base_only / generate_hires_pre / generate_hires_post.
// Finer-grained stage splits (separate text_encode / denoise / VAE
// subclasses per ARCHITECTURE.md §1.6) are a follow-up that requires
// carving sdxl_generate_impl into reusable phase functions.)
// ============================================================================

namespace {

// Forward decl for the placeholder used by Flux2 below.
class ScaffoldStage;

constexpr int kSlotImageBytes = 0;  // shared slot id for image tensors

// ---------------------------------------------------------------------------
// SDXL base generation is split into four spec-named stages per
// EXPECTATIONS.md §1.3:
//   SdxlTextEncodeStage  → encoded prompts
//   SdxlInitLatentStage  → init noise / latent
//   SdxlDenoiseStage → denoised x_final
//   SdxlVaeDecodeFinalStage → RGB image
// followed by the SDXL family FinalizeStage that writes the JobResult.
//
// The runtime work today happens inside a single `sdxl_generate_impl`
// call in the TextEncode stage; subsequent stages consume the cached
// per-job context via SdxlBaseContext::take_phase. Each stage is still
// a real scheduling unit — own op_tag, own VRAM cost, own
// SchedulingClass — and the DAG matches the spec, which means future
// commits can replace the front-loaded execution with phase-by-phase
// kernels (separate prompt-encode-on-GPU-A, denoise-on-GPU-B etc.)
// without touching the decomposer.
// ---------------------------------------------------------------------------

struct SdxlBaseContext {
    SDXLPipeline::EncodedPrompts encoded;
};

class SdxlBaseContextRegistry {
public:
    static SdxlBaseContextRegistry& instance() {
        static SdxlBaseContextRegistry inst;
        return inst;
    }

    // First stage in the chain creates; subsequent stages move state in
    // and out without holding the mu across long compute.
    std::shared_ptr<SdxlBaseContext> get_or_create(const std::shared_ptr<Job>& job) {
        std::lock_guard lk(mu_);
        const auto state = job->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
            throw std::runtime_error("SDXL context requested by terminal attempt " + job->id());
        auto& slot = ctxs_[job->attempt_id()];
        if (!slot) slot = std::make_shared<SdxlBaseContext>();
        return slot;
    }
    std::shared_ptr<SdxlBaseContext> get(std::uint64_t attempt_id) {
        std::lock_guard lk(mu_);
        auto it = ctxs_.find(attempt_id);
        return it == ctxs_.end() ? nullptr : it->second;
    }
    void release(std::uint64_t attempt_id) {
        std::lock_guard lk(mu_);
        ctxs_.erase(attempt_id);
    }
private:
    std::mutex mu_;
    std::unordered_map<std::uint64_t, std::shared_ptr<SdxlBaseContext>> ctxs_;
};

constexpr int kSlotSdxlPrompts   = 0;
constexpr int kSlotSdxlLatent    = 0;
constexpr int kSlotSdxlXFinal    = 0;
constexpr int kSlotSdxlImage     = 0;
constexpr int kSlotSdxlBakeReady = 0;
constexpr int kSlotSdxlLoadReady = 0;

// CPU-only LoRA host-bake, run as a DAG-ROOT prep stage AHEAD of text_encode for baked-LoRA jobs.
// It NEVER touches the GPU (g is ignored): the bake is pure CPU and lands the baked SDXLCheckpoint in
// the cache under the same composite key text_encode's prepare_pipeline_for_generate looks up, so the
// GPU chain hits it warm — byte-identical output. classify_stage routes it to StageRole::Prep, the
// bounded off-GPU bake lane, so the home card reads Idle during the bake and the scheduler fills it.
class SdxlBakePrepStage : public Stage {
public:
    // Off-GPU LoRA merge prep — produces a host-side baked bag, keeps no
    // resident component. Declared empty rather than defaulted, so a later edit
    // that gives this stage GPU work has to state what it needs.
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    SdxlBakePrepStage(JobId jid, SchedulingClass sc, ModelRef m, int /*consumers*/)
        : Stage(jid, "sdxl_bake", sc, std::move(m)) {}
    StageRole role() const override { return StageRole::Prep; }   // off-GPU cpu_bake lane
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-tensor-operation";
        plan.complete = true;
        return {std::move(plan)};
    }

    std::size_t footprint_pixels() const override { return 0; }
    void run(Lane&, foxburrow::StageBus&) override {
        auto gj  = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        // (before the LoRAs are baked: a request no picture can come of)
        require_computable_guidance(req);
        if (auto* disp = dispatcher_for_generate())
            disp->bake_loras_for(req, job_id());
        if (req.prepared_sdxl)
            req.prepared_sdxl->prepare_image_inputs(*gj, req, dispatcher_for_generate()->clip_tokenizer());
    }
};

// Plain SDXL source and final representations are admitted together on the
// bounded CPU-load lane. LoRA jobs use one compound bake preparation instead.
class SdxlLoadPrepStage : public Stage {
public:
    // This stage IS the load. Nothing is resident to keep yet, and declaring
    // the components here would ask admission to protect bytes that do not
    // exist.
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    // `prepare_inputs` false: the GPU-bake chain's first stage, which only
    // warms the clean checkpoint and the LoRA masters -- the final weights do
    // not exist yet, so image/prompt inputs are prepared by a second load
    // stage ordered after the GPU bake (`after`).
    SdxlLoadPrepStage(JobId jid, SchedulingClass sc, ModelRef m, int /*consumers*/,
                      bool prepare_inputs = true, std::optional<OutputRef> after = std::nullopt)
        : Stage(jid, "sdxl_load", sc, std::move(m)), prepare_inputs_(prepare_inputs)
    {
        // No bus output: downstream preps / text_encode order after us via control `after` edges (the warm
        // cache is the real handoff). Roots the DAG unless `after` orders it behind a GPU bake.
        if (after) declare_after(*after);
    }
    StageRole role() const override { return StageRole::Prep; }   // off-GPU cpu_load lane
    // Ordered after a GPU bake, this stage re-enters an already published
    // preparation (checkpoint and bake both pooled) and prepares image and
    // prompt inputs: no disk read, so no cpu_load slot.
    bool prep_is_warm() const override { return !after().empty(); }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-tensor-operation";
        plan.complete = true;
        return {std::move(plan)};
    }

    std::size_t footprint_pixels() const override { return 0; }
    void run(Lane&, foxburrow::StageBus&) override {
        auto gj  = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        // (before the checkpoint is read and, for a job with LoRAs, before
        // they are baked on a card: a request no picture can come of)
        require_computable_guidance(req);
        if (auto* disp = dispatcher_for_generate())
            disp->load_checkpoint_for(req, job_id());
        if (prepare_inputs_ && req.prepared_sdxl)
            req.prepared_sdxl->prepare_image_inputs(*gj, req, dispatcher_for_generate()->clip_tokenizer());
    }
private:
    bool prepare_inputs_ = true;
};

// GPU LoRA bake (bake_backend = gpu). The merge ARITHMETIC runs on this
// stage's admitted card; the baked checkpoint lands in the host RAM pool as
// the same master the CPU bake produces, and every later stage loads it from
// there. Declares the card scratch and row uploads the CPU load stage planned
// (PreparedSdxlModel::gpu_bake_plan). Host-side preparation stays on CPU
// stages: the clean checkpoint and LoRA masters are warm before it runs, the
// baked master's host RAM is already funded by that warm stage (a full pool
// defers there, on the cpu_load lane, never here holding a card), and
// image/prompt inputs are prepared after it.
class SdxlGpuBakeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    SdxlGpuBakeStage(JobId jid, SchedulingClass sc, ModelRef m, OutputRef after)
        : Stage(jid, "sdxl_gpu_bake", sc, std::move(m)) { declare_after(after); }
    // Single-shot GPU work with no resident component of its own.
    StageRole role() const override { return StageRole::Atomic; }
    // Consumes nothing (control edges only); a repeat run hits the pooled bake.
    bool retriable() const override { return true; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto req = params_copy_for(*generate_job_for(*this), this);
        if (!req.prepared_sdxl) throw std::logic_error("SDXL GPU bake has no prepared model identity");
        const auto bake = req.prepared_sdxl->gpu_bake_plan();
        if (!bake.ready) throw std::logic_error("SDXL GPU bake resource plan preceded CPU preparation");
        StageResourcePlan plan;
        plan.representation = kRepresentations[0];
        plan.complete = true;
        // The CPU warm stage already published a baked master found warm in
        // the pool: run() only re-enters that published result, touching no
        // device memory, so declare none rather than quote a merge.
        if (const auto prepared = req.prepared_sdxl->snapshot(); prepared && prepared->baked)
            return {std::move(plan)};
        // Best-fit reuse high-water of the whole bake, like the denoise plans,
        // once per mirror mode in preference order: a large stack whose fp32
        // mirror only the biggest card holds still runs on the others
        // (maltose 2026-09-25: a 15.6 GiB 7-LoRA bake waited 16 s for the one
        // 3090 Ti while 8 of 9 lanes were idle).
        //
        // A smaller mode is offered ONLY when every larger one cannot fit this
        // card at all (the scheduler's structural test). The modes declare
        // the same transfer, so the selector would otherwise pick the smallest
        // workspace on any busy card for its lower eviction cost, and a
        // mirrorless bake is 3-5x slower (glucose: 11-15 s against ~3 s).
        const auto capacity = card.placeable_vram();
        std::vector<StageResourcePlan> plans;
        for (std::size_t mode = 0; mode < kBakeMirrorModes; ++mode) {
            auto alternative = plan;
            alternative.representation = kRepresentations[mode];
            alternative.workspace_reuse_bytes = bake.device_scratch_bytes[mode];
            alternative.initial_h2d_bytes = bake.upload_bytes;
            const bool fits = capacity == 0 || alternative.total_bytes() <= capacity;
            if (fits || mode + 1 == kBakeMirrorModes) {
                plans.push_back(std::move(alternative));
                break;
            }
        }
        return plans;
    }
    std::size_t footprint_pixels() const override { return 0; }
    void run(Lane& lane, foxburrow::StageBus&) override {
        auto gj  = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        // The mirror mode is the one the admitted plan funded.
        auto mirror = BakeMirror::Fp32;
        if (const auto admitted = StageResourcePlanScope::current())
            for (std::size_t mode = 0; mode < kBakeMirrorModes; ++mode)
                if (admitted->representation == kRepresentations[mode]) mirror = static_cast<BakeMirror>(mode);
        BakeDeviceScope device(lane.card().device(), mirror);
        if (auto* disp = dispatcher_for_generate())
            disp->bake_loras_for(req, job_id());
    }
private:
    static constexpr const char* kRepresentations[kBakeMirrorModes] = {
        "sdxl-gpu-lora-bake", "sdxl-gpu-lora-bake:native-mirror", "sdxl-gpu-lora-bake:no-mirror"};
};

class SdxlTextEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return sdxl_keep_keys(*this, {SdxlComp::ClipL, SdxlComp::ClipG});
    }
    SdxlTextEncodeStage(JobId jid, SchedulingClass sc, ModelRef m,
                        int /*consumers*/, int width, int height,
                        std::optional<OutputRef> prep_ref = std::nullopt)
        : Stage(jid, "sdxl_text_encode",
                sc, std::move(m)),
          width_(width), height_(height)
    {
        // Order AFTER the last CPU prep (bake, else load) so the whole GPU chain stays Pending until the
        // prep warms the cache (control-only — the warm cache is the handoff). No bus output: the encoded
        // prompts ride the side-channel ctx, and the denoise stages order after us via control `after`.
        if (prep_ref) declare_after(*prep_ref);
    }
    StageRole role() const override { return StageRole::Head; }
    // RETRIABLE — the same trivially-safe case as LtxTextEncodeStage (0a73fd6),
    // and for the same measured reason. The runner's backstop frees real memory
    // for this stage and then discards the job:
    //   OOM on stage sdxl_text_encode — hard-evicted (N MiB freed);
    //   NOT retrying in place (retriable=false)
    // Across the fleet on 2026-08-25 that pattern threw away 367 GiB of
    // successful evictions in 101 events; sdxl_text_encode is 2 of them.
    //
    // Nothing here is consumed. run() takes NO StageBus argument by name — it
    // never calls take() or publish() — and the stage declares no data input,
    // only a control `after` edge, which consumes nothing. Its one side effect
    // is writing ctx->encoded into SdxlBaseContextRegistry keyed by immutable attempt_id, and
    // re-encoding the same prompt from the same request is idempotent, so a
    // second attempt rewrites an identical value.
    //
    // All bus-taking stages now cache via take_or_cached (universal-retry
    // series, 2026-09); the census caveat above is resolved — no run() body
    // in this file may call bus.take() directly (build tripwire enforces it).
    bool retriable() const override { return true; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto req = params_copy_for(*generate_job_for(*this), this);
        const auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || !req.prepared_prompts)
            throw std::logic_error("CLIP resource plan preceded CPU preparation");
        return cached_resource_plans(card.uuid() + ":" + req.prepared_sdxl->commitment()
            + ":clip-stream=" + std::to_string(runtime_tuning().stream_always("sdxl_clip"))
            + ":prefetch=" + std::to_string(dispatcher_for_generate()->defaults().prefetch_depth)
            + ":prefetch-override=" + std::to_string(runtime_tuning().prefetch_depth_override), [&] {
            return sdxl_text_resource_plans(*prepared, *req.prepared_prompts, card, keep_set(card));
        });
    }
    void run(Lane& lane, foxburrow::StageBus&) override {
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // Run JUST CLIP encoding on THIS GPU. Result moves to CPU
        // so SdxlDenoiseStage on a possibly-different GPU can
        // .to(its_device). encode_prompts_only unloads CLIPs +
        // emptyCache before returning so the next-stage UNet load
        // on the same GPU isn't blocked.
        auto ctx = SdxlBaseContextRegistry::instance()
                       .get_or_create(generate_job_for(*this));
        try {
            ctx->encoded = pipe->encode_prompts_only(req);
        } catch (const NonFiniteConditioning&) {
            // Force a COLD reacquire on the job re-run. Releasing the handles
            // is deliberately NOT enough: that keeps the module in the
            // content-addressed cache, so the retry hits the SAME device copy
            // and reproduces the same NaN -- which is exactly what job
            // 31823940's 23:35:31 re-run did, with the allocator quiescent.
            // unload_clip_* releases the handle AND asks the cache to drop the
            // payload-keyed entry; the hook rechecks use_count, so a copy
            // another pipeline still holds survives.
            //
            // Done HERE, not inside encode_prompts_only, so that function's
            // LoraScope guards and vram_hold have already unwound before
            // card().unload_model() runs the unload hook SYNCHRONOUSLY and
            // that hook takes life_->m -- calling it under the guard deadlocked
            // the thread against itself and wedged a lane on glucose
            // 2026-08-26 02:24 (see sdxl_component_owner.cpp:212-217).
            //
            // THIS IS ALSO THE EXPERIMENT, and it is why this mitigation is
            // worth landing before the root cause is known. In the log as it
            // stands, warm/cold and prompt-content are PERFECTLY CONFOUNDED:
            // the failing prompt was only ever encoded on a warm resident copy
            // and the clean prompt only ever on freshly loaded weights, so
            // "the warm copy was corrupted" and "this prompt deterministically
            // NaNs CLIP-G" predict the observed log identically. Forcing the
            // re-run cold breaks the confound. Clean on reload => the resident
            // copy was corrupt (residency/allocator). NaN again on fresh
            // weights => deterministic content-dependent CLIP-G arithmetic.
            pipe->unload_clip_l();
            pipe->unload_clip_g();
            throw;
        }
    }
private:
    int width_, height_;
};

// ONE denoise stage for both the base pass (txt2img — denoise rolls its own seeded noise) AND the hires
// refine (img2img / hires-fix — a SUPPLIED vae-encoded latent). The discriminator is latent_ref: present →
// hires (run hires_denoise_only on ctx->hires_x_pre_noise, consuming the supplied-latent marker); absent →
// base (generate_base_no_decode rolls noise). Both write x_final to the ctx + publish a marker for the
// downstream vae_decode. The op_tag carries the base/hires split (sdxl_denoise_base / sdxl_denoise_hires)
// so queue_stages timing AND the live label stay exactly as before — stage_kind_from_op_tag strips the
// family prefix and maps each — with no runtime kind override needed (hires is known at decompose time,
// unlike the VRAM-driven VAE_DECODE_TILED).
class SdxlDenoiseStage : public Stage {
public:
    bool fusion_plain() const { return !initial_latent_; }
    bool fusion_hires() const { return hires_; }
    torch::Tensor consume_fusion_input(StageBus& bus, torch::Device device) {
        if (!hires_ || inputs().empty()) return {};
        return take_or_cached(bus, 0, device);
    }
    int fusion_width() const { return width_; }
    int fusion_height() const { return height_; }
    // UNet only. The CLIPs are deliberately NOT kept: text_encode has already
    // run and its output is on the CPU, so a card holding only the CLIP pair
    // saves this stage nothing -- which is exactly the over-credit the
    // label-only warmth scorer used to hand out.
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return sdxl_keep_keys(*this, {SdxlComp::Unet});
    }
    SdxlDenoiseStage(JobId jid, SchedulingClass sc, ModelRef m,
                     OutputRef te_ref, std::optional<OutputRef> latent_ref,
                     int consumers, int width, int height, std::optional<OutputRef> initial_latent = std::nullopt)
        : Stage(jid, latent_ref ? "sdxl_denoise_hires" : "sdxl_denoise_base",
                sc, std::move(m)),
          width_(width), height_(height), hires_(latent_ref.has_value()), initial_latent_(initial_latent.has_value())
    {
        // The supplied vae-encoded latent (from vae_encode_hires) is a real bus data input — its presence
        // is what makes this the hires pass. text_encode is always a control-only `after` edge (denoise
        // reuses ctx->encoded; nothing rides the bus from it). We publish an x_final marker so the
        // downstream vae_decode (a real stage handoff) wakes.
        if (latent_ref) declare_input(*latent_ref);
        if (initial_latent) declare_input(*initial_latent);
        declare_after(te_ref);
        declare_output({kSlotSdxlXFinal, consumers});   // == kSlotImageBytes == 0; vae_decode takes slot 0
    }
    StageRole role() const override { return StageRole::Denoise; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(std::max(0, width_))
             * static_cast<std::size_t>(std::max(0, height_));
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, width_, height_}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        auto job = generate_job_for(*this);
        auto request = params_copy_for(*job, this);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        const auto context = SdxlBaseContextRegistry::instance().get(job->attempt_id());
        if (!prepared || !context || !context->encoded.valid()) return {};
        const auto key = card.uuid() + ":" + request.prepared_sdxl->commitment()
            + ":stream=" + std::to_string(runtime_tuning().stream_always("sdxl_unet"))
            + ":prefetch=" + std::to_string(dispatcher_for_generate()->defaults().prefetch_depth)
            + ":prefetch-override=" + std::to_string(runtime_tuning().prefetch_depth_override)
            + ":" + std::to_string(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()))
            + ":" + std::to_string(at::globalContext().deterministicCuDNN())
            + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
        // (the card's exact picture ceiling is replayed off this build's weights
        // and prompts the first time a card sees a UNet architecture)
        sdxl_request_pixel_ceiling(prepared, context->encoded, request, card,
            request.prepared_sdxl->commitment(), dispatcher_for_generate()->clip_tokenizer());
        return cached_resource_plans(key, [&] {
            return sdxl_denoise_resource_plans(*prepared, context->encoded, request,
                card, hires_, width_, height_, inputs, dispatcher_for_generate()->clip_tokenizer());
        });
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        torch::Tensor latent;
        if (!inputs().empty()) latent = take_or_cached(bus, 0, g.device());
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // Reuse the prompts SdxlTextEncodeStage produced (CPU tensors; .to(device) inside the pipeline).
        // Empty encoded → regional / CLIP-LoRA path re-encodes locally.
        auto ctx = SdxlBaseContextRegistry::instance()
                       .get_or_create(generate_job_for(*this));
        const SDXLPipeline::EncodedPrompts* pre =
            ctx->encoded.valid() ? &ctx->encoded : nullptr;
        auto result = hires_
            ? pipe->hires_denoise_only(latent, width_, height_, req, pre)
            : pipe->generate_base_no_decode(req, pre, latent);
        bus.publish(id(), kSlotSdxlXFinal, std::move(result.x_final), g.device());
    }
private:
    int width_, height_;
    bool hires_, initial_latent_;
};

class SdxlDenoiseComposite final : public Stage {
public:
    SdxlDenoiseComposite(std::vector<std::shared_ptr<SdxlDenoiseStage>> members,
                         std::vector<std::uint64_t> epochs)
        : Stage(members.front()->job_id(), members.front()->op_tag(),
                members.front()->sched_class(), members.front()->model_ref()),
          members_(std::move(members)), epochs_(std::move(epochs)) {
        if (members_.size() < 2 || members_.size() != epochs_.size())
            throw std::invalid_argument("invalid SDXL denoise composite");
        std::string cohort_id = members_.front()->id() + "~sdxl-cohort";
        for (const auto& member : members_) cohort_id += ":" + member->id();
        set_id(std::move(cohort_id));
        set_attempt_id(members_.front()->attempt_id());
        set_service_tier(members_.front()->service_tier());
        set_model_identity(members_.front()->model_identity());
        requests_.reserve(members_.size());
        contexts_.reserve(members_.size());
        for (const auto& member : members_) {
            const auto job = generate_job_for(*member);
            const auto job_state = job->state();
            if (job_state == JobState::Done || job_state == JobState::Failed
                || job_state == JobState::Cancelled)
                throw SdxlCohortUnavailable("SDXL cohort member became terminal");
            requests_.push_back(params_copy_for(*job, member.get()));
            auto context = SdxlBaseContextRegistry::instance().get(job->attempt_id());
            if (!context || !context->encoded.valid())
                throw SdxlCohortUnavailable("SDXL cohort member lost prepared conditioning");
            contexts_.push_back(std::move(context));
        }
        if (!set_state(StageState::Ready))
            throw std::logic_error("cannot ready SDXL denoise composite");
    }
    std::vector<std::shared_ptr<Stage>> composite_members() const override {
        return {members_.begin(), members_.end()};
    }
    std::vector<std::uint64_t> composite_claim_epochs() const override { return epochs_; }
    std::vector<StageExecutionMember> execution_members() const override {
        std::vector<StageExecutionMember> result;
        for (const auto& member : members_)
            result.push_back({member->id(), member->job_id(), member->attempt_id()});
        return result;
    }
    std::vector<torch::Tensor> retained_inputs(const StageBus& bus) const override {
        std::vector<torch::Tensor> result;
        for (const auto& member : members_) {
            auto inputs = member->retained_inputs(bus);
            result.insert(result.end(), inputs.begin(), inputs.end());
        }
        return result;
    }
    std::vector<std::shared_ptr<PreparedHostStorage>>
    retain_host_preparations() const override {
        std::vector<std::shared_ptr<PreparedHostStorage>> result;
        std::unordered_set<const PreparedHostStorage*> seen;
        for (const auto& member : members_)
            for (auto& storage : member->retain_host_preparations())
                if (storage && seen.insert(storage.get()).second)
                    result.push_back(std::move(storage));
        return result;
    }
    void bind_execution_inputs(std::vector<torch::Tensor> inputs) override {
        execution_inputs_ = std::move(inputs);
    }
    std::vector<std::pair<StageId, std::string>>
    take_execution_member_failures() override {
        return std::exchange(deferred_failures_, {});
    }
    std::vector<ContentKey> keep_set(const Gpu& card) const override {
        return members_.front()->keep_set(card);
    }
    StageRole role() const override { return StageRole::Denoise; }
    std::size_t footprint_pixels() const override {
        return members_.front()->footprint_pixels();
    }
    std::size_t footprint_edge() const override {
        return members_.front()->footprint_edge();
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        const auto& request = requests_.front();
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        const auto& context = contexts_.front();
        if (!prepared || !context || !context->encoded.valid()) return {};
        auto plans = sdxl_denoise_resource_plans(*prepared, context->encoded, request,
            card, members_.front()->fusion_hires(), members_.front()->fusion_width(),
            members_.front()->fusion_height(),
            inputs, dispatcher_for_generate()->clip_tokenizer(), static_cast<int>(members_.size()));
        plans.erase(std::remove_if(plans.begin(), plans.end(),
            [](const auto& plan) { return plan.streamed; }), plans.end());
        return plans;
    }
    void run(Lane& lane, StageBus& bus) override {
        deferred_failures_.clear();
        spdlog::info("[sdxl-cohort] physical_stage={} width={} cuda={} pass={}",
                     id(), members_.size(), lane.card().cuda_index(),
                     members_.front()->fusion_hires() ? "hires" : "base");
        auto* pipe = ensure_sdxl_pipeline_for(lane, requests_.front());
        pipe->set_stage_keep(keep_tokens(lane.card()));
        std::vector<SDXLPipeline::BaseDenoiseBatchItem> items;
        items.reserve(members_.size());
        for (std::size_t i = 0; i < members_.size(); ++i) {
            std::weak_ptr<Stage> weak = members_[i];
            items.push_back({&requests_[i], &contexts_[i]->encoded,
                [weak](int step, int total) {
                    if (auto member = weak.lock(); member && total > 0)
                        member->set_progress(100.0 * step / total);
                },
                [weak] {
                    const auto member = weak.lock();
                    return !member || member->withdrawn();
                }});
        }
        std::vector<torch::Tensor> latents;
        if (members_.front()->fusion_hires()) {
            if (execution_inputs_.size() != members_.size())
                throw std::logic_error("SDXL hires cohort lost its claimed inputs");
            latents.resize(members_.size());
            // Retire every live member's authored bus edge.  Computation uses
            // the tensors retained by the physical claim, so a concurrent
            // cancellation can clear its own slot without invalidating peers.
            for (std::size_t i = 0; i < members_.size(); ++i) {
                const auto& member = members_[i];
                try { latents[i] = member->consume_fusion_input(bus, lane.card().device()); }
                catch (...) {
                    if (!member->withdrawn()) throw;
                    latents[i] = execution_inputs_[i];
                }
            }
        }
        auto results = members_.front()->fusion_hires()
            ? pipe->generate_hires_batch_no_decode(items, latents)
            : pipe->generate_base_batch_no_decode(items);
        for (std::size_t i = 0; i < members_.size(); ++i) {
            if (members_[i]->withdrawn()) continue;
            const auto owner = WorkQueue::instance().get_job_for_stage(members_[i]->id());
            if (!owner || owner->state() == JobState::Cancelled
                || owner->state() == JobState::Failed) continue;
            if (!results[i].error.empty()) {
                deferred_failures_.emplace_back(members_[i]->id(), results[i].error);
                continue;
            }
            bus.publish(members_[i]->id(), kSlotSdxlXFinal,
                        std::move(results[i].x_final), lane.card().device());
        }
    }
private:
    std::vector<std::shared_ptr<SdxlDenoiseStage>> members_;
    std::vector<std::uint64_t> epochs_;
    std::vector<GenerateParams> requests_;
    std::vector<std::shared_ptr<SdxlBaseContext>> contexts_;
    std::vector<torch::Tensor> execution_inputs_;
    std::vector<std::pair<StageId, std::string>> deferred_failures_;
};

// ONE final-decode stage for both the base decode (non-hires final, or the base->ESRGAN feed inside a
// hires job) AND the hires final decode. Both run the IDENTICAL vae_decode_x_final(ctx->x_final, ...) on
// the context's final latent; only the unique id suffix (a hires job carries BOTH), the output slot, and
// the output dims (which drive the VRAM activation estimate) differ — out_slot/hires default to the base
// decode so its call sites are unchanged. The decode reports VAE_DECODE_TILED at runtime (set_stage_kind)
// when it actually tiled.
std::vector<ComponentTransferDemand> sdxl_vae_transfer_demand(const Stage& stage, bool encode) {
    const auto identity = std::dynamic_pointer_cast<const PreparedSdxlModel>(stage.model_identity());
    if (!identity) return {};
    const auto prepared = identity->snapshot();
    if (!prepared || !prepared->metadata_ready || !prepared->vae_representation) return {};
    const bool resident_allowed = !runtime_tuning().stream_always("sdxl_vae");
    const auto keys = sdxl_keep_keys(stage, {SdxlComp::Vae});
    if (keys.size() != 1 || !keys.front().valid()) return {};
    const auto signature = keys.front().hash.digest.hex() + ":" + std::to_string(encode)
        + ":" + std::to_string(static_cast<int>(prepared->vae_dtype))
        + ":" + std::to_string(resident_allowed);
    return stage.cached_component_transfer_demand(signature, [&] {
        ComponentTransferDemand demand;
        demand.resident_key = keys.front();
        demand.resident_allowed = resident_allowed;
        const auto transfer = sdxl_vae_transfer_bytes(*prepared, encode);
        demand.resident_upload_bytes = transfer.resident_upload;
        demand.streamed_forward_bytes = transfer.streamed_forward;
        // Until inputs exist, tiling is unknown. One real branch forward is a
        // conservative demand bound, never an executable memory declaration.
        return std::vector<ComponentTransferDemand>{std::move(demand)};
    });
}

std::vector<StageResourcePlan> sdxl_vae_plans_for(const Stage& stage, const Gpu& card,
    int width, int height, bool encode, bool source_prepared_pixels = false,
    const std::vector<torch::Tensor>& inputs = {}) {
    const auto job = generate_job_for(stage);
    const auto req = params_copy_for(*job, &stage);
    const auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
    if (!prepared || !prepared->metadata_ready)
        throw std::logic_error("VAE resource planning preceded prepared component metadata");
    auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("VAE planner has no dispatcher configuration");
    int max_batch = req.vae_tile_batch;
    if (max_batch <= 0) {
        max_batch = dispatcher->defaults().vae_tile_batch;
        for (const auto* lane : Gpus::instance().all_lanes()) {
            if (lane->card().cuda_index() != card.cuda_index()) continue;
            max_batch = eff_vae_tile_batch(dispatcher->gpu_config(lane->index()), dispatcher->defaults());
            break;
        }
    }
    if (encode && req.vae_enc_tile_batch > 0) max_batch = req.vae_enc_tile_batch;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    std::string input_key = ":encode=" + std::to_string(encode)
        + ":prepared-pixels=" + std::to_string(source_prepared_pixels);
    const auto append_input_layout = [&](const torch::Tensor& input) {
        input_key += ":dtype=" + std::to_string(static_cast<int>(input.scalar_type()))
            + ":layout=" + std::to_string(static_cast<int>(input.layout()))
            + ":device=" + input.device().str()
            + ":local=" + std::to_string(input.device() == card.device())
            + ":offset=" + std::to_string(input.storage_offset());
        for (const auto size : input.sizes()) input_key += ":d" + std::to_string(size);
        for (const auto stride : input.strides()) input_key += ":s" + std::to_string(stride);
    };
    if (encode && source_prepared_pixels) {
        if (!req.prepared_inpaint || !req.prepared_inpaint->encode_image.defined())
            throw std::logic_error("VAE encode planning preceded CPU image preparation");
        append_input_layout(req.prepared_inpaint->encode_image);
    } else if (!encode) {
        if (inputs.size() != 1 || !inputs.front().defined())
            throw std::logic_error("VAE decode planning requires one retained latent");
        append_input_layout(inputs.front());
    }
    const auto stream_key = ":stream=" + std::to_string(runtime_tuning().stream_always("sdxl_vae"))
        + ":depth=" + std::to_string(runtime_tuning().prefetch_depth_override)
        + ":default-depth=" + std::to_string(dispatcher_for_generate() ? dispatcher_for_generate()->defaults().prefetch_depth : 1);
    const auto key = card.uuid() + input_key + stream_key + ":" + req.prepared_sdxl->commitment() + ":" +
        std::to_string(width) + ":" + std::to_string(height) + ":" + std::to_string(max_batch) + ":" +
        std::to_string(req.vae_tile_size) + ":" + std::to_string(req.vae_tile_overlap) + ":" +
        std::to_string(workspace) + ":" + std::to_string(at::globalContext().deterministicCuDNN()) + ":" +
        std::to_string(at::globalContext().allowTF32CuDNN());
    return stage.cached_resource_plans(key, [&] {
        // Metadata replay constructs the complete VAE and exercises every
        // candidate tile through Meta. Four identical large-image jobs used to
        // repeat that CPU-heavy work serially on the scheduler thread, leaving
        // an already-idle card unused for several seconds. The allocation and
        // native-operator plan is immutable for this exact device, VAE contents,
        // geometry, input layout and library configuration. Content ownership
        // is deliberately absent from the shared template and attached below
        // for this exact attempt.
        static std::mutex template_mu;
        using VaeTemplates = std::vector<StageResourcePlan>;
        struct TemplateEntry {
            std::shared_future<std::shared_ptr<const VaeTemplates>> ready;
        };
        static std::unordered_map<std::string, std::shared_ptr<TemplateEntry>> templates;
        constexpr std::size_t kMaxTemplates = 128;
        // Plain encode replay consumes only encode_image's layout (initial
        // img2img) or a fixed HWC byte source of width/height (hires). Resize
        // and image preparation have already happened on the CPU; pixel
        // values cannot change the VAE operator graph. Masked/cropped requests
        // retain per-attempt replay, including decode overlay allocations.
        const bool plain_request = req.init_mask.empty()
            && (!req.prepared_inpaint ||
                (!req.prepared_inpaint->active && !req.prepared_inpaint->full_res));
        const bool share_template = plain_request &&
            (!encode || !source_prepared_pixels || req.prepared_inpaint->encode_image.device().is_cpu());
        const auto template_key = card.uuid() + input_key + stream_key + ":vae=" + prepared->vae_commitment
            + ":encode=" + std::to_string(encode)
            + ":prepared-pixels=" + std::to_string(source_prepared_pixels)
            + ":dtype=" + std::to_string(static_cast<int>(prepared->vae_dtype))
            + ":infer=" + std::to_string(static_cast<int>(prepared->inference_dtype))
            + ":w=" + std::to_string(width) + ":h=" + std::to_string(height)
            + ":batch=" + std::to_string(max_batch) + ":tile=" + std::to_string(req.vae_tile_size)
            + ":overlap=" + std::to_string(req.vae_tile_overlap)
            + ":workspace=" + std::to_string(workspace)
            + ":det=" + std::to_string(at::globalContext().deterministicCuDNN())
            + ":tf32=" + std::to_string(at::globalContext().allowTF32CuDNN());
        std::vector<StageResourcePlan> plans;
        if (share_template) {
            const auto started = std::chrono::steady_clock::now();
            std::shared_ptr<TemplateEntry> entry;
            std::shared_ptr<std::promise<std::shared_ptr<const VaeTemplates>>> producer;
            {
                std::lock_guard lock(template_mu);
                if (const auto found = templates.find(template_key); found != templates.end()) entry = found->second;
                else {
                    producer = std::make_shared<std::promise<std::shared_ptr<const VaeTemplates>>>();
                    entry = std::make_shared<TemplateEntry>();
                    entry->ready = producer->get_future().share();
                    if (templates.size() == kMaxTemplates) {
                        const auto victim = std::find_if(templates.begin(), templates.end(), [](const auto& candidate) {
                            return candidate.second->ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
                        });
                        if (victim != templates.end()) templates.erase(victim);
                    }
                    // Never evict a producer or grow the cache without bound.
                    // At a fully busy ceiling this call builds uncached.
                    if (templates.size() < kMaxTemplates) templates.emplace(template_key, entry);
                }
            }
            if (producer) {
                try {
                    auto built = sdxl_vae_resource_plans(*prepared, card, {}, width, height,
                        encode, req.vae_tile_overlap, max_batch, req.vae_tile_size, req,
                        source_prepared_pixels, encode ? torch::Tensor{} : inputs.front());
                    for (const auto& plan : built) {
                        if (!plan.retained_components.empty() || !plan.prepared_models.empty()
                            || plan.retained_input_bytes || plan.input_copy_bytes)
                            throw std::logic_error("shared VAE plan template captured request ownership");
                    }
                    producer->set_value(std::make_shared<const VaeTemplates>(std::move(built)));
                } catch (...) {
                    producer->set_exception(std::current_exception());
                    std::lock_guard lock(template_mu);
                    const auto found = templates.find(template_key);
                    if (found != templates.end() && found->second == entry) templates.erase(found);
                    throw;
                }
            }
            plans = *entry->ready.get();
            spdlog::info("[resource-template] family=sdxl op=vae_{} cuda={} width={} height={} plans={} outcome={} elapsed_ms={:.3f}",
                encode ? "encode" : "decode", card.cuda_index(), width, height, plans.size(),
                producer ? "build" : "reuse", std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started).count());
        } else {
            plans = sdxl_vae_resource_plans(*prepared, card, {}, width, height,
                encode, req.vae_tile_overlap, max_batch, req.vae_tile_size, req,
                source_prepared_pixels, encode ? torch::Tensor{} : inputs.front());
        }
        const auto components = stage.keep_set(card);
        for (auto& plan : plans) {
            plan.retained_components = components;
            if (plan.streamed)
                for (auto& key : plan.retained_components) key = sdxl_vae_streamed_key(key);
        }
        return plans;
    });
}

class SdxlInitialVaeEncodeStage final : public Stage {
public:
    std::vector<ComponentTransferDemand> component_transfer_demand() const override {
        return sdxl_vae_transfer_demand(*this, true);
    }

    SdxlInitialVaeEncodeStage(JobId job, SchedulingClass scheduling, ModelRef model,
        OutputRef preparation, int width, int height)
        : Stage(std::move(job), "sdxl_vae_encode", scheduling, std::move(model)),
          width_(width), height_(height) {
        declare_after(preparation);
        declare_output({0, 1});
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return sdxl_keep_keys(*this, {SdxlComp::Vae});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        return sdxl_vae_plans_for(*this, card, width_, height_, true, true);
    }
    void run(Lane& lane, StageBus& bus) override {
        auto req = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_sdxl_pipeline_for(lane, req);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        bus.publish(id(), 0, pipeline->initial_vae_encode_only(req), lane.card().device());
    }
private:
    int width_, height_;
};

class SdxlVaeDecodeFinalStage : public Stage {
public:
    std::vector<ComponentTransferDemand> component_transfer_demand() const override {
        return sdxl_vae_transfer_demand(*this, false);
    }

    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return sdxl_keep_keys(*this, {SdxlComp::Vae});
    }
    SdxlVaeDecodeFinalStage(JobId jid, SchedulingClass sc, ModelRef m,
                            OutputRef dep_ref, int consumers,
                            int width, int height,
                            int out_slot = kSlotSdxlImage)
        // id is positional now; the base + hires decode instances are simply different indices in the DAG.
        : Stage(jid, "sdxl_vae_decode_final", sc, std::move(m)),
          out_slot_(out_slot), width_(width), height_(height)
    {
        declare_input(dep_ref);
        declare_output({out_slot, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return sdxl_vae_plans_for(*this, card, width_, height_, false, false, inputs);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto latent = take_or_cached(bus, 0, g.device());
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto img = pipe->vae_decode_x_final(
            latent, width_, height_, req);
        bus.publish(id(), out_slot_, tensor_from_image(img), torch::Device(torch::kCPU));
    }
private:
    int out_slot_, width_, height_;
};

// Enhance / hires-on-a-supplied-image source. When the request carries an
// init_image (and no inpaint mask) AND hires is on, the supplied image IS the
// base — there is NO base generation. This stage decodes init_image and hands
// it straight to ESRGAN, replacing init_latent → denoise_base → vae_decode
// entirely (no re-roll, no VAE round-trip). It needs NOTHING from TextEncode,
// so it's an independent root that runs in parallel with it; DenoiseHires holds
// the control `after` edge that guarantees ctx->encoded before it reads it.
class SdxlEnhanceSourceStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    SdxlEnhanceSourceStage(JobId jid, SchedulingClass sc, ModelRef m,
                           int consumers)
        : Stage(jid, "sdxl_enhance_source",
                sc, std::move(m))
    {
        // Independent DAG root: decodes req.init_image and consumes NOTHING from text_encode, so the two run
        // in PARALLEL on idle GPUs. (DenoiseHires, which DOES need ctx->encoded, carries the control `after`
        // edge to text_encode instead — see the decompose.)
        declare_output({kSlotImageBytes, consumers});
    }
    StageRole role() const override { return StageRole::Atomic; }   // single-shot CPU decode, home-stapled
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-tensor-operation";
        plan.complete = true;
        return {std::move(plan)};
    }

    void run(Lane&, foxburrow::StageBus& bus) override {
        auto gj  = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        if (req.init_image.empty())
            throw std::runtime_error("sdxl_enhance_source: no init_image");
        auto hwc = foxburrow::decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
        if (hwc.dim() != 3)
            throw std::runtime_error("sdxl_enhance_source: bad init_image decode");
        // `> 3` ONLY was a heap out-of-bounds read: a greyscale (C=1) or
        // grey+alpha (C=2) upload passed straight through, and the assign below
        // reads H*W*3 bytes from an H*W*C buffer — 2 MiB past a 1 MiB allocation
        // for a 1024² greyscale. Nothing upstream validates channel count; the
        // HTTP/WS layers store the uploaded bytes verbatim.
        hwc = foxburrow::to_rgb_hwc(hwc);
        // The DAG below (generate_hires_pre) requires the request grid; an
        // upload of another size failed the job mid-DAG. Resize as img2img does.
        if (hwc.size(0) != req.height || hwc.size(1) != req.width) {
            // Centre-crop to the target aspect FIRST (comfy common_upscale "center",
            // as the H3 image path does), then resize: a bare resize squashed a
            // 16:9 upload onto a square grid.
            const int64_t H = hwc.size(0), W = hwc.size(1);
            const double want = static_cast<double>(req.width) / static_cast<double>(req.height);
            const double have = static_cast<double>(W) / static_cast<double>(H);
            if (have > want) {          // too wide: trim columns
                const int64_t nw = std::max<int64_t>(1, static_cast<int64_t>(std::llround(H * want)));
                hwc = hwc.narrow(1, (W - nw) / 2, nw).contiguous();
            } else if (have < want) {   // too tall: trim rows
                const int64_t nh = std::max<int64_t>(1, static_cast<int64_t>(std::llround(W / want)));
                hwc = hwc.narrow(0, (H - nh) / 2, nh).contiguous();
            }
            hwc = foxburrow::lanczos_resize_u8(hwc, req.height, req.width);
        }
        foxburrow::GeneratedImage img;
        img.height = static_cast<int>(hwc.size(0));
        img.width  = static_cast<int>(hwc.size(1));
        auto c = hwc.to(torch::kCPU, torch::kUInt8).contiguous();
        const std::size_t n = static_cast<std::size_t>(img.height) * img.width * 3;
        img.rgb.assign(c.data_ptr<std::uint8_t>(), c.data_ptr<std::uint8_t>() + n);
        bus.publish(id(), kSlotImageBytes, tensor_from_image(img), torch::Device(torch::kCPU));
    }
};

// EXPECTATIONS.md §1.3 names this SdxlEsrganStage — it runs the
// RealESRGAN tile-batched upscale on the base image and bicubic-
// resizes to the hires target. Pixel-space work; required
// capability is `upscale` (not `sdxl_hires`).
class SdxlEsrganStage : public Stage {
public:
    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::kCPU; }

    // The upscaler is not an SDXL component and is addressed by its own file
    // identity, so it is not expressible through sdxl_keep_keys(). Its
    // residency is protected at the forward by esrgan_common's keep-set. See
    // the note at sdxl_keep_keys() on extending content keys per family.
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    // (hires_width, hires_height): the size the upscaled picture is resized
    // to, which the plan's resize/round/byte tensors are sized by -- not the
    // base size (passing the base size planned them 4x too small: maltose
    // 2026-12-08, small-tile plans ran 4-6 MiB over).
    SdxlEsrganStage(JobId jid, SchedulingClass sc, ModelRef m,
                    OutputRef base_ref, int consumers,
                    int hires_width, int hires_height)
        : Stage(jid, "sdxl_esrgan",
                sc, std::move(m)),
          width_(hires_width), height_(hires_height)
    {
        declare_input(base_ref);
        declare_output({kSlotImageBytes, consumers});
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = generate_job_for(*this);
        const auto& req = job->params();
        const auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
        if (!prepared) return {};
        auto alternatives = upscaler_resource_plans(prepared_upscaler_for(*this), card,
            {1, 3, req.height, req.width}, prepared->inference_dtype,
            10, std::max(1, req.upscale_tile_batch), 0, true);
        const auto input = aligned_device_tensor_bytes(tensor_storage_bytes({1, 3, req.height, req.width}, prepared->inference_dtype));
        const auto resized = aligned_device_tensor_bytes(tensor_storage_bytes({1, 3, height_, width_}, prepared->inference_dtype));
        for (auto& plan : alternatives) {
            // uint8 upload cast/divide/clamp; later bicubic, clamp, scale,
            // round and byte conversion coexist with the RRDB result.
            plan.input_copy_bytes = checked_resource_add(plan.input_copy_bytes, input);
            plan.workspace_reuse_bytes = checked_resource_add(plan.workspace_reuse_bytes,
                checked_resource_add(checked_resource_mul(input, 2),
                    checked_resource_add(checked_resource_mul(resized, 4),
                        aligned_device_tensor_bytes(tensor_storage_bytes({1, 3, height_, width_}, c10::kByte)))));
        }
        return alternatives;
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override {
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto base_t = take_or_cached(bus, 0, torch::kCPU);
        auto base   = image_from_tensor(base_t);
        auto up     = pipe->generate_hires_pre(base, req);
        bus.publish(id(), kSlotImageBytes, tensor_from_image(up), torch::Device(torch::kCPU));
    }
private:
    int width_, height_;
};

// EXPECTATIONS.md §1.3 SdxlVaeEncodeHiresStage. Now runs JUST the
// VAE-encode on the upscaled image (via SDXLPipeline::hires_vae_encode_only)
// and hands x_hr off to SdxlDenoiseStage on a possibly-different
// GPU through SdxlBaseContext.
class SdxlVaeEncodeHiresStage : public Stage {
public:
    std::vector<ComponentTransferDemand> component_transfer_demand() const override {
        return sdxl_vae_transfer_demand(*this, true);
    }

    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::kCPU; }

    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return sdxl_keep_keys(*this, {SdxlComp::Vae});
    }
    // `te_ref` (round-6 audit): this stage READS ctx->encoded (the pre-encoded
    // prompts, to skip the local CLIP encode) while SdxlTextEncodeStage
    // WRITES it on another lane thread. In the enhance DAG the two were
    // independent roots with no ordering edge — a data race whose benign
    // outcome (te not finished -> pre==nullptr) silently re-ran the full
    // CLIP load+encode this plumbing exists to eliminate. A control-only
    // `after` edge to text_encode orders it, exactly as SdxlDenoiseStage
    // does. nullopt where the ordering is already transitive (the non-
    // enhance DAG: te -> denoise -> decode -> esrgan -> here).
    SdxlVaeEncodeHiresStage(JobId jid, SchedulingClass sc, ModelRef m,
                            OutputRef up_ref, std::optional<OutputRef> te_ref,
                            int consumers, int hires_width, int hires_height)
        : Stage(jid, "sdxl_vae_encode_hires",
                sc, std::move(m)),
          width_(hires_width), height_(hires_height)
    {
        declare_input(up_ref);
        if (te_ref) declare_after(*te_ref);
        declare_output({kSlotImageBytes, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        return sdxl_vae_plans_for(*this, card, width_, height_, true);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        const auto image = image_from_tensor(take_or_cached(bus, 0, torch::kCPU));
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto encoded = pipe->hires_vae_encode_only(image, req);
        bus.publish(id(), kSlotImageBytes, std::move(encoded.x_hr_pre_noise), g.device());
    }
private:
    int width_, height_;
};

// LATENT hires: bilinear-upscale the base latent straight to the hires grid,
// replacing the ESRGAN + VAE-encode pair. This is the A1111 "Latent" upscaler
// and the mode the HTTP layer selects by DEFAULT, since hires_upscaler defaults
// to "" with no fallback.
//
// Without this stage the SDXL decomposer emitted SdxlEsrganStage for EVERY hires
// job, and its run() calls generate_hires_pre, which throws
// "requires a pixel-space upscaler" on an empty or "latent" upscaler — so a
// default-parameter hires request failed mid-DAG. The monolithic path has
// supported latent hires all along (sdxl_generate_impl branches on use_esrgan),
// and the Anima decomposer branches the same way; SDXL's decomposer was the only
// place that did not.
//
// Touches no model weights: the latent is [1,4,H/8,W/8] on the CPU and the
// interpolate is microseconds, so keep_set is empty and the cost is the tensor.
class SdxlLatentUpscaleHiresStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    SdxlLatentUpscaleHiresStage(JobId jid, SchedulingClass sc, ModelRef m,
                                OutputRef base_ref, int consumers,
                                int hires_width, int hires_height)
        // Op tag "hires_latent", not a new spelling: stage_kind_from_op_tag
        // already maps that to StageKind::UPSCALE with a comment describing
        // exactly this stage, and Anima's equivalent is "anima_hires_latent".
        // An unmapped tag reports StageKind::UNKNOWN, which loses the stage's
        // identity in queue_stages and its progress reporting — and the mapping
        // table deliberately does not mint new kinds, because StageKind must
        // stay in lockstep with the bot's DB enum.
        : Stage(jid, "sdxl_hires_latent", sc, std::move(m)),
          width_(hires_width), height_(hires_height)
    {
        declare_input(base_ref);
        // Same slot the VAE-encode variant publishes, so SdxlDenoiseStage's
        // hires `latent` input is wired identically either way.
        declare_output({kSlotImageBytes, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 1 || !inputs[0].defined()) return {};
        StageResourcePlan plan;
        plan.representation = "sdxl-latent-bilinear";
        plan.output_bytes = aligned_device_tensor_bytes(tensor_storage_bytes(
            {1, 4, height_ / 8, width_ / 8}, inputs[0].scalar_type()));
        plan.compute_operations = double(height_ / 8) * double(width_ / 8) * 4 * 7;
        plan.operator_invocations = 1;
        plan.complete = true;
        return {std::move(plan)};
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override {
        const auto latent = take_or_cached(bus, 0, lane.card().device());
        auto resized = torch::nn::functional::interpolate(latent,
            torch::nn::functional::InterpolateFuncOptions()
                .size(std::vector<int64_t>{height_ / 8, width_ / 8})
                .mode(torch::kBilinear).align_corners(false));
        bus.publish(id(), kSlotImageBytes, std::move(resized), lane.card().device());
    }
private:
    int width_, height_;
};

class SdxlFinalizeStage : public Stage {
public:
    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::kCPU; }

    // Touches no GPU weights (expected_vram_cost is ~16 MiB of image buffer).
    // NOTE: this stage inherits the job's ModelRef including the UNet subkind,
    // which is what earned it a phantom full-UNet affinity bonus under the old
    // label scorer. Returning {} here is what makes warm_bytes() tell the truth
    // about it -- see the plan's note that the phantom bonus was load-bearing
    // ONLY because no input-locality term exists yet.
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    SdxlFinalizeStage(JobId jid, SchedulingClass sc, ModelRef m,
                      OutputRef img_ref, int output_width = 0,
                      int output_height = 0)
        : Stage(jid, "sdxl_finalize",
                sc, std::move(m)),
          output_width_(output_width), output_height_(output_height)
    {
        declare_input(img_ref);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-tensor-operation";
        plan.complete = true;
        return {std::move(plan)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto img_t = take_or_cached(bus, 0, torch::kCPU);
        (void)g;
        if (output_width_ > 0 && output_height_ > 0 &&
            (img_t.size(1) != output_width_ || img_t.size(0) != output_height_)) {
            if (img_t.size(1) < output_width_ || img_t.size(0) < output_height_)
                throw std::runtime_error("SDXL working canvas is smaller than requested output");
            const auto left = (img_t.size(1) - output_width_) / 2;
            const auto top = (img_t.size(0) - output_height_) / 2;
            img_t = img_t.narrow(0, top, output_height_)
                         .narrow(1, left, output_width_).contiguous();
        }
        auto img = image_from_tensor(img_t);

        JobResult r;
        r.content_type = "image/png";
        r.bytes = foxburrow::encode_png_rgb(
            img.width, img.height,
            std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
        set_job_result(std::move(r));
        // Release any cached per-job state from the four-stage chain.
        SdxlBaseContextRegistry::instance().release(gj->attempt_id());
    }
private:
    int output_width_, output_height_;
};

}  // namespace

bool sdxl_denoise_fusion_candidate(const std::shared_ptr<Stage>& stage) {
    const auto denoise = std::dynamic_pointer_cast<SdxlDenoiseStage>(stage);
    if (!denoise || !denoise->fusion_plain()) return false;
    const auto job = generate_job_for(*denoise);
    const auto request = params_copy_for(*job, denoise.get());
    const auto sampler = request.sampler.empty()
        ? std::optional<Sampler>{Sampler::EulerA} : parse_sampler(request.sampler);
    return sampler && *sampler == Sampler::EulerA
        && request.init_mask.empty()
        && request.subseed_strength == 0.0f && request.cache_interval <= 1
        && (!denoise->fusion_hires() || request.hires_cache_interval <= 1)
        && !generate_needs_advanced_cond(request);
}

// Two fusion candidates' own pass and size: compared first, before either's
// job is looked up (most pairs that differ, differ here).
static bool sdxl_denoise_stages_match(const SdxlDenoiseStage& a, const SdxlDenoiseStage& b) {
    return a.fusion_hires() == b.fusion_hires()
        && a.fusion_width() == b.fusion_width() && a.fusion_height() == b.fusion_height();
}

// The rest of two fusion candidates' structure, from their requests as read once.
static bool sdxl_denoise_structure_matches(const GenerateParams& ar, const GenerateParams& br) {
    if (!ar.prepared_sdxl || !br.prepared_sdxl
        || ar.prepared_sdxl->commitment() != br.prepared_sdxl->commitment()) return false;
    const auto as = ar.sampler.empty() ? std::optional<Sampler>{Sampler::EulerA} : parse_sampler(ar.sampler);
    const auto bs = br.sampler.empty() ? std::optional<Sampler>{Sampler::EulerA} : parse_sampler(br.sampler);
    const auto ac = ar.scheduler.empty() ? std::optional<SigmaScheduler>{SigmaScheduler::Karras} : parse_scheduler(ar.scheduler);
    const auto bc = br.scheduler.empty() ? std::optional<SigmaScheduler>{SigmaScheduler::Karras} : parse_scheduler(br.scheduler);
    return as && bs && ac && bc && *as == *bs && *ac == *bc
        && ar.width == br.width && ar.height == br.height && ar.steps == br.steps
        && ar.prediction == br.prediction && ar.zsnr == br.zsnr
        && ar.cache_interval == br.cache_interval && ar.cache_branch_id == br.cache_branch_id
        && ar.hires_upscale == br.hires_upscale && ar.hires_steps == br.hires_steps
        && ar.hires_denoise == br.hires_denoise
        && ar.hires_cache_interval == br.hires_cache_interval
        && ar.denoising_strength == br.denoising_strength
        && ar.resolved_loras.empty() && br.resolved_loras.empty();
}

// A member's padded prompt chunk count (the longer of its positive and
// negative, as the single path pads them), once its conditioning is encoded
// (with the "" padding prompt); none before.
//
// Fused members must share it. The cohort's plan is its first member's,
// while the fused run pads every member to the longest across the cohort: a
// member with more chunks made a cross-attention geometry the plan never
// declared ("attention geometry was not declared before stage admission").
// Comparing each member with the first suffices: equal counts are equal to
// each other.
static std::optional<int> sdxl_padded_chunks(std::uint64_t attempt, const GenerateParams& request) {
    const auto context = SdxlBaseContextRegistry::instance().get(attempt);
    if (!context) return std::nullopt;
    const auto& by_text = context->encoded.by_text;
    const auto positive = by_text.find(request.positive_prompt);
    const auto negative = by_text.find(request.negative_prompt);
    if (positive == by_text.end() || negative == by_text.end() || !by_text.contains(""))
        return std::nullopt;
    return std::max(positive->second.num_chunks, negative->second.num_chunks);
}

bool sdxl_denoise_fusion_structurally_compatible(
    const std::shared_ptr<Stage>& left, const std::shared_ptr<Stage>& right) {
    if (!sdxl_denoise_fusion_candidate(left) || !sdxl_denoise_fusion_candidate(right))
        return false;
    const auto a = std::dynamic_pointer_cast<SdxlDenoiseStage>(left);
    const auto b = std::dynamic_pointer_cast<SdxlDenoiseStage>(right);
    if (!sdxl_denoise_stages_match(*a, *b)) return false;
    const auto aj = generate_job_for(*a), bj = generate_job_for(*b);
    return sdxl_denoise_structure_matches(params_copy_for(*aj, a.get()), params_copy_for(*bj, b.get()));
}

bool sdxl_denoise_fusion_could_join(const std::shared_ptr<Stage>& left,
                                    const std::shared_ptr<Stage>& right) {
    if (!sdxl_denoise_fusion_candidate(left) || !sdxl_denoise_fusion_candidate(right))
        return false;
    const auto a = std::dynamic_pointer_cast<SdxlDenoiseStage>(left);
    const auto b = std::dynamic_pointer_cast<SdxlDenoiseStage>(right);
    if (!sdxl_denoise_stages_match(*a, *b)) return false;
    const auto aj = generate_job_for(*a), bj = generate_job_for(*b);
    const auto ar = params_copy_for(*aj, a.get()), br = params_copy_for(*bj, b.get());
    if (!sdxl_denoise_structure_matches(ar, br)) return false;
    // (a count not yet known may still match; a known one that differs never will)
    const auto ac = sdxl_padded_chunks(aj->attempt_id(), ar), bc = sdxl_padded_chunks(bj->attempt_id(), br);
    return !ac || !bc || *ac == *bc;
}

bool sdxl_denoise_fusion_compatible(const std::shared_ptr<Stage>& left,
                                    const std::shared_ptr<Stage>& right) {
    if (!sdxl_denoise_fusion_candidate(left) || !sdxl_denoise_fusion_candidate(right))
        return false;
    const auto a = std::dynamic_pointer_cast<SdxlDenoiseStage>(left);
    const auto b = std::dynamic_pointer_cast<SdxlDenoiseStage>(right);
    if (!sdxl_denoise_stages_match(*a, *b)) return false;
    const auto aj = generate_job_for(*a), bj = generate_job_for(*b);
    const auto ar = params_copy_for(*aj, a.get()), br = params_copy_for(*bj, b.get());
    if (!sdxl_denoise_structure_matches(ar, br)) return false;
    const auto ac = sdxl_padded_chunks(aj->attempt_id(), ar), bc = sdxl_padded_chunks(bj->attempt_id(), br);
    return ac && bc && *ac == *bc;
}

std::shared_ptr<Stage> make_sdxl_denoise_composite(
    std::vector<std::shared_ptr<Stage>> members,
    std::vector<std::uint64_t> claim_epochs) {
    std::vector<std::shared_ptr<SdxlDenoiseStage>> denoise;
    denoise.reserve(members.size());
    for (auto& member : members) {
        auto cast = std::dynamic_pointer_cast<SdxlDenoiseStage>(member);
        if (!cast) throw std::invalid_argument("non-SDXL stage in denoise cohort");
        denoise.push_back(std::move(cast));
    }
    return std::make_shared<SdxlDenoiseComposite>(std::move(denoise),
                                                   std::move(claim_epochs));
}

std::vector<std::shared_ptr<Stage>>
SdxlStageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    // Decomposition only wires the identity provider. Warm lookup and cold
    // preparation happen outside this combinatorial operation.
    const std::string label = g.params().model;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::SDXL, sk, label};
    };
    // One CPU preparation owns the complete source-plus-derived transaction.
    // LoRA work uses bake concurrency; payload reads still take disk permits.
    // Consumers reference positional stage indices resolved at DAG admission.
    std::vector<std::shared_ptr<Stage>> stages;
    auto push = [&](std::shared_ptr<Stage> s) {
        if (s->model_ref().family == ModelFamily::SDXL)
            s->set_model_identity(g.params().prepared_sdxl);
        if (s->model_ref().subkind == ModelSubkind::Upscaler) {
            const int preparation = static_cast<int>(stages.size());
            stages.push_back(std::make_shared<UpscalerSourcePrep>(s));
            s->require_preparation(OutputRef{preparation, 0});
        }
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };
    const bool baked = !g.params().loras.empty();
    OutputRef prep_ref;
    if (baked && bake_backend() == BakeBackend::Gpu) {
        // CPU warm (clean checkpoint + LoRA masters) -> GPU bake into the host
        // RAM pool -> CPU input preparation. Every GPU stage orders after the
        // last of these, exactly as it orders after the single CPU bake.
        const int warm = push(std::make_shared<SdxlLoadPrepStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), /*consumers=*/1, /*prepare_inputs=*/false));
        const int bake = push(std::make_shared<SdxlGpuBakeStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), OutputRef{warm, kSlotSdxlLoadReady}));
        const int inputs = push(std::make_shared<SdxlLoadPrepStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), /*consumers=*/1, /*prepare_inputs=*/true,
            OutputRef{bake, 0}));
        prep_ref = OutputRef{inputs, kSlotSdxlLoadReady};
    } else if (baked) {
        const int prep = push(std::make_shared<SdxlBakePrepStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), /*consumers=*/1));
        prep_ref = OutputRef{prep, kSlotSdxlBakeReady};
    } else {
        const int prep = push(std::make_shared<SdxlLoadPrepStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), /*consumers=*/1));
        prep_ref = OutputRef{prep, kSlotSdxlLoadReady};
    }
    const bool hires = g.params().hires_upscale > 1.001;
    // Enhance = hires applied to a SUPPLIED image: the input IS the base, so
    // there's no base generation — decode it, ESRGAN-upscale, hires-refine.
    // (Inpaint+hires keeps the masked base pass.) A txt2img+hires request has
    // no init_image → the normal base-gen + ESRGAN + hires DAG runs (A1111
    // hires-fix). The discriminator is purely the presence of an input image.
    const bool enhance = hires
        && !g.params().init_image.empty()
        && g.params().init_mask.empty();

    const int w = g.params().width;
    const int h = g.params().height;
    // Round the hires target to a multiple of 64, NOT 8: the SDXL UNet
    // downsamples the latent 3× (/2 each), so the latent (image/8) must be
    // divisible by 8 — i.e. the IMAGE divisible by 64 — or the skip-connection
    // cat on the upsample path hits an odd/even size mismatch (e.g. 168 vs
    // 167) and crashes. /8 rounding let through odd latents at non-2×
    // upscales (e.g. 2048×1.3 = 2664 → latent 333).
    const int hw = static_cast<int>(std::round(w * g.params().hires_upscale / 64.0)) * 64;
    const int hh = static_cast<int>(std::round(h * g.params().hires_upscale / 64.0)) * 64;

    std::optional<OutputRef> initial_latent;
    if (!enhance && !g.params().init_image.empty()) {
        const auto encode = push(std::make_shared<SdxlInitialVaeEncodeStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlVae), prep_ref, w, h));
        initial_latent = OutputRef{encode, 0};
    }
    if (!hires) {
        // Stage decomposition per EXPECTATIONS.md §1.3:
        // text_encode → denoise_base → vae_decode_final → finalize.
        // init_latent FOLDED into denoise_base: for SDXL it produced nothing real — denoise_base rolls
        // its own seeded noise and reads the encoded prompts from the side-channel context — so it only
        // forwarded a placeholder latent for ordering AND forced a needless extra GPU schedule (it
        // argmax'd onto a different, idle card → a pointless cross-card hop). denoise now orders directly
        // after text_encode. Zero pixel change.
        const int te = push(std::make_shared<SdxlTextEncodeStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlClipL),
            /*consumers=*/1, w, h, prep_ref));
        const int dn = push(std::make_shared<SdxlDenoiseStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet),
            OutputRef{te, kSlotSdxlPrompts}, /*latent=*/std::nullopt, /*consumers=*/1, w, h, initial_latent));
        const int vd = push(std::make_shared<SdxlVaeDecodeFinalStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlVae),
            OutputRef{dn, kSlotSdxlXFinal}, /*consumers=*/1, w, h));
        push(std::make_shared<SdxlFinalizeStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet),
            OutputRef{vd, kSlotSdxlImage},
            g.requested_width(), g.requested_height()));
        return stages;
    }

    if (enhance) {
        // Enhance DAG: the supplied image IS the base. NO init_latent /
        // denoise_base / vae_decode — decode the input, ESRGAN-upscale it,
        // then run the hires refine. Matches the old A1111 Enhance exactly
        // (RealESRGAN_x2plus upscale → img2img refine at hires_denoise).
        // TextEncode still runs (DenoiseHires reuses its prompts via
        // ctx->encoded); the source stage orders after it.
        const int te = push(std::make_shared<SdxlTextEncodeStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlClipL),
            /*consumers=*/1, w, h, prep_ref));
        // enhance_source is an independent root (no text_encode edge) → runs ∥ text_encode.
        const int src = push(std::make_shared<SdxlEnhanceSourceStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet),
            /*consumers=*/1));
        const int esrgan = push(std::make_shared<SdxlEsrganStage>(
            jid, SchedulingClass::GenerateHires,
            ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler,
                     g.params().hires_upscaler},
            OutputRef{src, kSlotImageBytes},
            /*consumers=*/1, hw, hh));
        // vae_encode_hires reads ctx->encoded too, and here te is an
        // independent root: the control `after` edge orders the read behind
        // the write (round-6).
        const int veh = push(std::make_shared<SdxlVaeEncodeHiresStage>(
            jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlVae),
            OutputRef{esrgan, kSlotImageBytes},
            /*te_ref=*/OutputRef{te, kSlotSdxlPrompts},
            /*consumers=*/1, hw, hh));
        // denoise_hires carries the control `after` edge to text_encode (it reuses ctx->encoded).
        const int dnh = push(std::make_shared<SdxlDenoiseStage>(
            jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlUnet),
            OutputRef{te, kSlotSdxlPrompts},
            /*latent=*/OutputRef{veh, kSlotImageBytes},
            /*consumers=*/1, hw, hh));
        const int vdf = push(std::make_shared<SdxlVaeDecodeFinalStage>(
            jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlVae),
            OutputRef{dnh, kSlotImageBytes},
            /*consumers=*/1, hw, hh, kSlotImageBytes));
        push(std::make_shared<SdxlFinalizeStage>(
            jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlUnet),
            OutputRef{vdf, kSlotImageBytes}));
        return stages;
    }

    // Unified hires DAG (EXPECTATIONS §1.3 base chain + hires
    // extension). The base portion is the SAME stages the no-hires
    // path uses (text_encode → denoise_base → vae_decode_final),
    // giving hires:
    //   - prompt reuse end-to-end (te's encoded prompts flow to
    //     both denoise_base AND denoise_hires)
    //   - eviction-aware placement on every base phase, not just
    //     post-base hires phases
    //   - the legacy front-loaded SdxlGenerateBaseStage retires from
    //     hires too (was the last consumer)
    // The base VaeDecodeFinal's RGB image becomes ESRGAN's input
    // (kSlotSdxlImage == kSlotImageBytes == 0; both are CPU image
    // tensors).
    const int te = push(std::make_shared<SdxlTextEncodeStage>(
        jid, g.sched_class(), mk(ModelSubkind::SdxlClipL),
        /*consumers=*/1, w, h, prep_ref));
    // init_latent folded into the base denoise (see the no-hires path) — denoise orders after text_encode.
    const int dn = push(std::make_shared<SdxlDenoiseStage>(
        jid, g.sched_class(), mk(ModelSubkind::SdxlUnet),
        OutputRef{te, kSlotSdxlPrompts}, /*latent=*/std::nullopt, /*consumers=*/1, w, h, initial_latent));
    // PIXEL vs LATENT upscale, branched exactly as the Anima decomposer does.
    // The bot always sends RealESRGAN_x2plus, so the pixel path is primary; the
    // latent path is the cheaper/softer fallback AND what an empty hires_upscaler
    // means, which is the HTTP default. Emitting SdxlEsrganStage unconditionally
    // made every such request throw "requires a pixel-space upscaler" from inside
    // generate_hires_pre, mid-DAG, after the base image had already been produced.
    const bool use_esrgan = !g.params().hires_upscaler.empty()
                         &&  g.params().hires_upscaler != "latent";
    int veh;
    if (use_esrgan) {
        // Base PIXELS: decode the base latent, ESRGAN it, re-encode at hires.
        const int vd = push(std::make_shared<SdxlVaeDecodeFinalStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlVae),
            OutputRef{dn, kSlotSdxlXFinal}, /*consumers=*/1, w, h));
        const int esrgan = push(std::make_shared<SdxlEsrganStage>(
            jid, SchedulingClass::GenerateHires,
            ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler,
                     g.params().hires_upscaler},
            OutputRef{vd, kSlotSdxlImage},
            /*consumers=*/1, hw, hh));
        veh = push(std::make_shared<SdxlVaeEncodeHiresStage>(
            jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlVae),
            OutputRef{esrgan, kSlotImageBytes},
            /*te_ref=*/std::nullopt,   // transitively ordered: te -> dn -> vd -> esrgan
            /*consumers=*/1, hw, hh));
    } else {
        // LATENT: interpolate the base latent straight to the hires grid. No
        // base decode, no ESRGAN, no re-encode — three stages and two model
        // loads that the pixel path needs and this one does not.
        veh = push(std::make_shared<SdxlLatentUpscaleHiresStage>(
            jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlUnet),
            OutputRef{dn, kSlotSdxlXFinal},
            /*consumers=*/1, hw, hh));
    }
    // denoise_hires carries the control `after` edge to text_encode (it reuses ctx->encoded); redundant
    // with the transitive base-chain ordering here, but it makes the prompt dependency explicit + matches
    // the enhance DAG where text_encode is a parallel root.
    const int dnh = push(std::make_shared<SdxlDenoiseStage>(
        jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlUnet),
        OutputRef{te, kSlotSdxlPrompts},
        /*latent=*/OutputRef{veh, kSlotImageBytes},
        /*consumers=*/1, hw, hh));
    const int vdf = push(std::make_shared<SdxlVaeDecodeFinalStage>(
        jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlVae),
        OutputRef{dnh, kSlotImageBytes},
        /*consumers=*/1, hw, hh, kSlotImageBytes));
    push(std::make_shared<SdxlFinalizeStage>(
        jid, SchedulingClass::GenerateHires, mk(ModelSubkind::SdxlUnet),
        OutputRef{vdf, kSlotImageBytes}));
    return stages;
}


// ============================================================================
// Z-Image — real Stage subclasses
// ============================================================================

namespace {

constexpr int kSlotTextHidden = 0;
constexpr int kSlotInitLatent = 0;
constexpr int kSlotXFinal     = 0;
constexpr int kSlotImageFp32  = 0;

class ZImageTextEncodeStage : public Stage {
public:
    // Non-SDXL families keep their components by LIVE TOKEN through
    // reserve_for_stage(), which is where their hard/soft active sets are built
    // today. Expressing them as content keys needs each family's per-component
    // payload resolvable from disk the way sdxl_payloads_for() does it -- the
    // paths exist (ltx_gemma_path() and friends), so this is extendable, but it
    // is a separate landing per family and is NOT done by returning a guess.
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::ZImageQwen3});
    }
    ZImageTextEncodeStage(JobId jid, OpTag op, SchedulingClass sc,
                          ModelRef m, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotTextHidden, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, 0, 0);
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_zimage_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto text_hidden = pipe->stage_text_encode(req);
        bus.publish(id(), kSlotTextHidden,
                    std::move(text_hidden), g.device());
    }
};

class ZImageInitLatentStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    ZImageInitLatentStage(JobId jid, OpTag op, SchedulingClass sc,
                          ModelRef m, int consumers, int width, int height)
        : Stage(jid, std::move(op), sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_output({kSlotInitLatent, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        if (width_ <= 0 || height_ <= 0 || width_ % 16 || height_ % 16)
            throw std::invalid_argument("Z-Image noise geometry must be divisible by 16");
        return {noise_resource_plan(*this, card, {1, 16, height_ / 8, width_ / 8}, c10::kFloat)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_zimage_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto x = pipe->stage_init_latent(req);
        bus.publish(id(), kSlotInitLatent, std::move(x), g.device());
    }
private:
    int width_, height_;
};

class ZImageDitSampleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::ZImageS3Dit});
    }
    ZImageDitSampleStage(JobId jid, OpTag op, SchedulingClass sc,
                         ModelRef m,
                         OutputRef text_hidden_ref,
                         OutputRef init_latent_ref,
                         int consumers, int width, int height)
        : Stage(jid, std::move(op), sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_input(text_hidden_ref);
        declare_input(init_latent_ref);
        declare_output({kSlotXFinal, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(std::max(0, width_))
             * static_cast<std::size_t>(std::max(0, height_));
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, width_, height_}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }

private:
    int width_, height_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_zimage_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto text_hidden = take_or_cached(bus, 0, g.device());
        auto x_init      = take_or_cached(bus, 1, g.device());
        auto x_final = pipe->stage_dit_sample(req, text_hidden, x_init);
        bus.publish(id(), kSlotXFinal, std::move(x_final), g.device());
    }
};

class ZImageVaeDecodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::ZImageVae});
    }
    ZImageVaeDecodeStage(JobId jid, OpTag op, SchedulingClass sc,
                         ModelRef m, OutputRef x_final_ref, int consumers,
                         int width, int height)
        : Stage(jid, std::move(op), sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_input(x_final_ref);
        declare_output({kSlotImageFp32, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }

private:
    int width_, height_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_zimage_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto x_final = take_or_cached(bus, 0, g.device());
        auto img = pipe->stage_vae_decode(req, x_final);
        bus.publish(id(), kSlotImageFp32, std::move(img), g.device());
    }
};

class ZImageFinalizeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    ZImageFinalizeStage(JobId jid, OpTag op, SchedulingClass sc,
                        ModelRef m, OutputRef img_ref)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_input(img_ref);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>& inputs) const override {
        return {image_pack_resource_plan(inputs, 3)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        // The finalize stage doesn't touch the GPU but still uses the
        // pipeline to keep req in its "post-prepare" shape (per-card
        // defaults are folded in, matching what stage_pack_image expects).
        auto* pipe = ensure_zimage_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto img_t = take_or_cached(bus, 0, g.device());
        auto img = pipe->stage_pack_image(req, img_t);

        JobResult r;
        r.content_type = "image/png";
        r.bytes = foxburrow::encode_png_rgb(
            img.width, img.height,
            std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
        set_job_result(std::move(r));
    }
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
ZImageStageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::ZImage, sk, label};
    };

    // Z-Image hires dims are applied once at GenerateJob construction
    // (params.width/height already hold the upscaled, /16-rounded target),
    // so the stages — and the run() path that reads params — stay consistent.
    const int w = g.params().width;
    const int h = g.params().height;
    // Honest real-IO DAG: text_encode and init_latent are independent roots (run ∥); dit_sample
    // data-depends on both. push() returns each stage's positional index; edges reference those.
    const auto prepared = std::make_shared<PreparedGenerateModel>(mk(ModelSubkind::Unknown));
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<GenerateHostPrepStage>(
        jid, g.sched_class(), mk(ModelSubkind::Unknown), prepared));
    auto push = [&](std::shared_ptr<Stage> s) {
        s->set_model_identity(prepared);
        const auto preparation = static_cast<int>(stages.size());
        stages.push_back(std::make_shared<GenerateStageStoragePrep>(s, prepared));
        s->require_preparation(OutputRef{preparation, 0});
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };
    const int te  = push(std::make_shared<ZImageTextEncodeStage>(
        jid, "zimage_text_encode", g.sched_class(),
        mk(ModelSubkind::ZImageQwen3), /*consumers=*/1));
    const int il  = push(std::make_shared<ZImageInitLatentStage>(
        jid, "zimage_init_latent", g.sched_class(),
        mk(ModelSubkind::ZImageS3Dit), /*consumers=*/1, w, h));
    const int dit = push(std::make_shared<ZImageDitSampleStage>(
        jid, "zimage_dit_sample", g.sched_class(),
        mk(ModelSubkind::ZImageS3Dit),
        OutputRef{te, kSlotTextHidden},
        OutputRef{il, kSlotInitLatent},
        /*consumers=*/1, w, h));
    const int vae = push(std::make_shared<ZImageVaeDecodeStage>(
        jid, "zimage_vae_decode", g.sched_class(),
        mk(ModelSubkind::ZImageVae),
        OutputRef{dit, kSlotXFinal},
        /*consumers=*/1, w, h));
    push(std::make_shared<ZImageFinalizeStage>(
        jid, "zimage_finalize", g.sched_class(),
        mk(ModelSubkind::ZImageS3Dit),
        OutputRef{vae, kSlotImageFp32}));
    return stages;
}

// ============================================================================
// Flux2 — real Stage subclasses (mirror Z-Image: text_encode →
// init_latent → dit_sample → vae_decode → finalize, each dispatching
// to the matching Flux2StageDecomposer::stage_* method).
// ============================================================================

namespace {

constexpr int kSlotF2TextHidden = 0;
constexpr int kSlotF2InitNoise  = 0;
constexpr int kSlotF2ImgLat     = 0;
constexpr int kSlotF2ImageFp32  = 0;

class Flux2TextEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::Flux2Qwen3});
    }
    Flux2TextEncodeStage(JobId jid, SchedulingClass sc, ModelRef m, int consumers)
        : Stage(jid, "flux2_text_encode",
                sc, std::move(m))
    {
        declare_output({kSlotF2TextHidden, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, 0, 0);
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_flux2_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto ctx = pipe->stage_text_encode(req);
        bus.publish(id(), kSlotF2TextHidden, std::move(ctx), g.device());
    }
};

class Flux2InitLatentStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    Flux2InitLatentStage(JobId jid, SchedulingClass sc, ModelRef m,
                         int consumers, int width, int height)
        : Stage(jid, "flux2_init_latent",
                sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_output({kSlotF2InitNoise, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        if (width_ <= 0 || height_ <= 0 || width_ % 16 || height_ % 16)
            throw std::invalid_argument("Flux2 noise geometry must be divisible by 16");
        const auto tokens = checked_resource_mul(height_ / 16, width_ / 16);
        return {noise_resource_plan(*this, card, {1, static_cast<std::int64_t>(tokens), 128}, c10::kBFloat16)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_flux2_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto noise = pipe->stage_init_latent(req);
        bus.publish(id(), kSlotF2InitNoise, std::move(noise), g.device());
    }
private:
    int width_, height_;
};

class Flux2DitSampleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::Flux2Dit});
    }
    Flux2DitSampleStage(JobId jid, SchedulingClass sc, ModelRef m,
                        OutputRef text_ref, OutputRef noise_ref,
                        int consumers, int width, int height)
        : Stage(jid, "flux2_dit_sample",
                sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_input(text_ref);
        declare_input(noise_ref);
        declare_output({kSlotF2ImgLat, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(std::max(0, width_))
             * static_cast<std::size_t>(std::max(0, height_));
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, width_, height_}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }

private:
    int width_, height_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_flux2_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto text_ctx = take_or_cached(bus, 0, g.device());
        auto noise    = take_or_cached(bus, 1, g.device());
        auto img_lat = pipe->stage_dit_sample(req, text_ctx, noise);
        bus.publish(id(), kSlotF2ImgLat, std::move(img_lat), g.device());
    }
};

class Flux2VaeDecodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::Flux2Vae});
    }
    Flux2VaeDecodeStage(JobId jid, SchedulingClass sc, ModelRef m,
                        OutputRef lat_ref, int consumers,
                        int width, int height)
        : Stage(jid, "flux2_vae_decode",
                sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_input(lat_ref);
        declare_output({kSlotF2ImageFp32, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }

private:
    int width_, height_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_flux2_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto img_lat = take_or_cached(bus, 0, g.device());
        auto img_out = pipe->stage_vae_decode(req, img_lat);
        bus.publish(id(), kSlotF2ImageFp32, std::move(img_out), g.device());
    }
};

class Flux2FinalizeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    Flux2FinalizeStage(JobId jid, SchedulingClass sc, ModelRef m,
                       OutputRef img_ref)
        : Stage(jid, "flux2_finalize",
                sc, std::move(m))
    {
        declare_input(img_ref);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>& inputs) const override {
        return {image_pack_resource_plan(inputs, 3)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_flux2_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto img_t = take_or_cached(bus, 0, g.device());
        auto img = pipe->stage_pack_image(req, img_t);

        JobResult r;
        r.content_type = "image/png";
        r.bytes = foxburrow::encode_png_rgb(
            img.width, img.height,
            std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
        set_job_result(std::move(r));
    }
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
Flux2StageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::Flux2, sk, label};
    };

    const int w = g.params().width;
    const int h = g.params().height;
    // Honest real-IO DAG (mirrors Z-Image): text_encode and init_latent are independent parallel roots;
    // dit_sample data-depends on both. push() returns each stage's positional index.
    const auto prepared = std::make_shared<PreparedGenerateModel>(mk(ModelSubkind::Unknown));
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<GenerateHostPrepStage>(
        jid, g.sched_class(), mk(ModelSubkind::Unknown), prepared));
    auto push = [&](std::shared_ptr<Stage> s) {
        s->set_model_identity(prepared);
        const auto preparation = static_cast<int>(stages.size());
        stages.push_back(std::make_shared<GenerateStageStoragePrep>(s, prepared));
        s->require_preparation(OutputRef{preparation, 0});
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };
    const int te  = push(std::make_shared<Flux2TextEncodeStage>(
        jid, g.sched_class(), mk(ModelSubkind::Flux2Qwen3), 1));
    const int il  = push(std::make_shared<Flux2InitLatentStage>(
        jid, g.sched_class(), mk(ModelSubkind::Flux2Dit), 1, w, h));
    const int dit = push(std::make_shared<Flux2DitSampleStage>(
        jid, g.sched_class(), mk(ModelSubkind::Flux2Dit),
        OutputRef{te, kSlotF2TextHidden},
        OutputRef{il, kSlotF2InitNoise}, 1, w, h));
    const int vae = push(std::make_shared<Flux2VaeDecodeStage>(
        jid, g.sched_class(), mk(ModelSubkind::Flux2Vae),
        OutputRef{dit, kSlotF2ImgLat}, 1, w, h));
    push(std::make_shared<Flux2FinalizeStage>(
        jid, g.sched_class(), mk(ModelSubkind::Flux2Dit),
        OutputRef{vae, kSlotF2ImageFp32}));
    return stages;
}

// ============================================================================
// Anima (Cosmos-Predict2-2B) — real Stage subclasses. Mirrors Z-Image
// (text_encode → init_latent → dit_sample → vae_decode → finalize) but the
// text stage publishes packed Qwen3 hidden states, T5 ids and token weights
// for every unique scheduled, regional and composable prompt.
// The AnimaPipeline is resident-load (no streaming); costs reflect the resident
// footprint (~5.5 GB) so the VRAM gate reserves enough on the sampling stage.
// ============================================================================
namespace {

constexpr int kSlotAnimaQh = 0;
constexpr int kSlotAnimaT5 = 1;
constexpr int kSlotAnimaT5w = 2;
constexpr int kSlotAnimaInit    = 0;   // init_latent output
constexpr int kSlotAnimaClean = 1;
constexpr int kSlotAnimaKeep = 2;
constexpr int kSlotAnimaXFinal  = 0;   // dit_sample output
constexpr int kSlotAnimaImage   = 0;   // vae_decode output
constexpr int kSlotAnimaBasePix  = 0;  // enhance-source / base-decode pixels [-1,1]
constexpr int kSlotAnimaUpPix    = 0;  // esrgan upscaled pixels [-1,1]
constexpr int kSlotAnimaXHrInit  = 0;  // hires_encode output (re-noised hires latent)
constexpr int kSlotAnimaXFinalHr = 0;  // dit_sample_hires output


class AnimaTextEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaQwen3});
    }
    AnimaTextEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotAnimaQh, consumers});
        declare_output({kSlotAnimaT5, consumers});
        declare_output({kSlotAnimaT5w, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, 0, 0);
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto cond = pipe->stage_text_encode(req);
        bus.publish(id(), kSlotAnimaQh, std::move(cond.qh), g.device());
        bus.publish(id(), kSlotAnimaT5, std::move(cond.t5), g.device());
        bus.publish(id(), kSlotAnimaT5w, std::move(cond.t5w), g.device());
    }
};

class AnimaInitLatentStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    AnimaInitLatentStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                         int consumers, int width, int height, bool inpaint)
        : Stage(jid, std::move(op), sc, std::move(m)), width_(width), height_(height), inpaint_(inpaint)
    {
        declare_output({kSlotAnimaInit, consumers});
        if (inpaint_) {
            declare_output({kSlotAnimaClean, consumers});
            declare_output({kSlotAnimaKeep, consumers});
        }
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        int h = height_ / 8, w = width_ / 8;
        h += h & 1; w += w & 1;
        auto plan = noise_resource_plan(*this, card, {1, 16, h, w}, c10::kFloat);
        if (!generate_job_for(*this)->params().init_image.empty())
            return image_family_resource_plans(*this, card, {}, width_, height_);
        return {std::move(plan)};
    }

    // img2img/enhance VAE-encodes the init image here (can allocate ~3 GiB); the cheap txt2img
    // noise path can't OOM. Retriable so a fragmentation OOM re-runs deterministically (no bus
    // input — re-reads req) instead of failing the job outright.
    bool retriable() const override { return true; }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto output = pipe->stage_init_latent(req);
        bus.publish(id(), kSlotAnimaInit, std::move(output.noise), g.device());
        if (inpaint_) {
            bus.publish(id(), kSlotAnimaClean, std::move(output.inpaint.clean), g.device());
            bus.publish(id(), kSlotAnimaKeep, std::move(output.inpaint.keep), g.device());
        }
    }
private:
    int width_, height_;
    bool inpaint_;
};

// Asks for the card's exact Anima picture ceiling (pixel_ceiling.hpp) with what
// a plain DiT sample stage's plan build has in hand: taken up only for the
// lightest denoise (text to image, no regions or composition, no LoRA).
// Nothing here throws into the plan build.
static void request_anima_pixel_ceiling(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& inputs, int width, int height) {
    try {
        if (inputs.size() != 4 || width < 8 || height < 8) return;
        for (const auto& input : inputs)
            if (!input.defined()) return;
        const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
        const auto prepared = identity ? identity->snapshot() : nullptr;
        if (!prepared || prepared->family != ModelFamily::Anima || !prepared->bundle.primary
            || !prepared->loras.empty()) return;
        const auto owner = std::dynamic_pointer_cast<GenerateJob>(
            WorkQueue::instance().get_job_for_stage(stage.id()));
        if (!owner) return;
        auto request = owner->params();
        if (!request.init_image.empty() || !request.init_mask.empty() || !request.end_image.empty()
            || generate_needs_advanced_cond(request)) return;
        // The starting latent is the picture's: an eighth a side, last two extents.
        const auto latent = inputs[3].sizes().vec();
        if (latent.size() < 2 || latent[latent.size() - 2] != height / 8
            || latent[latent.size() - 1] != width / 8) return;
        std::size_t text = 0;
        for (std::size_t index = 0; index < 3; ++index) text += static_cast<std::size_t>(inputs[index].numel());
        const auto architecture = prepared->bundle.primary.content_tag()
            + ":fp8=" + std::to_string(runtime_tuning().anima.fp8_enabled)
            + ":stream=" + std::to_string(runtime_tuning().stream_always("anima_dit"));
        // (asked before anything a request holds is gathered: this runs in every
        // plain sample stage's plan build)
        if (!pixel_ceiling_wanted(ModelFamily::Anima, /*hires=*/false, architecture, text)) return;
        // The stage is read on a background thread: held for as long as that takes.
        std::shared_ptr<Stage> held;
        for (const auto& candidate : WorkQueue::instance().stages_of(stage.job_id()))
            if (candidate && candidate->id() == stage.id()) held = candidate;
        if (!held) return;
        struct Shape {
            std::vector<std::int64_t> sizes;
            c10::ScalarType dtype;
        };
        std::vector<Shape> shapes;
        for (const auto& input : inputs)
            shapes.push_back({input.sizes().vec(), input.scalar_type()});
        request.prepared_host = prepared;
        request.resolved_loras = prepared->loras;
        request.hires_upscale = 1.0f;
        PixelCeilingRequest asking;
        asking.family = ModelFamily::Anima;
        asking.op = stage.op_tag();
        asking.weights = architecture;
        asking.text_weight = text;
        asking.step = 16;   // an eighth for the latent, two more for the DiT's patch
        asking.architecture = [architecture] { return architecture; };
        asking.smallest_plan = [held, prepared, request, shapes](const Gpu& on, int w, int h) {
            auto sized = request;
            sized.width = w;
            sized.height = h;
            std::vector<torch::Tensor> metadata;
            for (std::size_t index = 0; index < shapes.size(); ++index) {
                auto sizes = shapes[index].sizes;
                if (index == 3) {
                    sizes[sizes.size() - 2] = h / 8;
                    sizes[sizes.size() - 1] = w / 8;
                }
                metadata.push_back(torch::empty(sizes,
                    torch::TensorOptions().dtype(shapes[index].dtype).device(torch::kMeta)));
            }
            const auto plans = AnimaPipeline::resource_plans(*held, on, metadata, sized, w, h);
            std::size_t smallest = 0;
            for (const auto& plan : plans)
                if (plan.complete && (smallest == 0 || plan.total_bytes() < smallest)) smallest = plan.total_bytes();
            return smallest;
        };
        request_pixel_ceiling(std::move(asking));
    } catch (const std::exception& error) {
        spdlog::warn("[pixel-ceiling] cuda={} family=anima: asking failed: {}", card.cuda_index(), error.what());
    }
}

class AnimaDitSampleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaDit});
    }
    AnimaDitSampleStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                        OutputRef qh,
                        OutputRef t5,
                        OutputRef t5w,
                        OutputRef init_latent, int consumers, int width, int height, bool inpaint)
        : Stage(jid, std::move(op), sc, std::move(m)), width_(width), height_(height)
    {
        declare_input(qh);

        declare_input(t5);

        declare_input(t5w);

        declare_input(init_latent);
        if (inpaint) {
            declare_input({init_latent.producer_index, kSlotAnimaClean});
            declare_input({init_latent.producer_index, kSlotAnimaKeep});
        }
        declare_output({kSlotAnimaXFinal, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    // OOM-retriable: run() takes inputs via take_or_cached, so the runner can re-run
    // this stage in place after a hard-evict instead of failing + re-running the DAG.
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(std::max(0, width_))
             * static_cast<std::size_t>(std::max(0, height_));
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, width_, height_}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        request_anima_pixel_ceiling(*this, card, inputs, width_, height_);
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }

private:
    int width_, height_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        foxburrow::AnimaPipeline::TextCond cond;
        cond.qh  = take_or_cached(bus, 0, g.device());

        cond.t5  = take_or_cached(bus, 1, g.device());

        cond.t5w = take_or_cached(bus, 2, g.device());

        auto x_init  = take_or_cached(bus, 3, g.device());
        foxburrow::AnimaPipeline::InpaintConditioning inpaint;
        if (inputs().size() == 6)
            inpaint = {take_or_cached(bus, 4, g.device()), take_or_cached(bus, 5, g.device())};
        auto x_final = pipe->stage_dit_sample(req, cond, x_init, inpaint);
        bus.publish(id(), kSlotAnimaXFinal, std::move(x_final), g.device());
    }
};

class AnimaVaeDecodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaVae});
    }
    AnimaVaeDecodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                        OutputRef x_final, int consumers, int width, int height)
        : Stage(jid, std::move(op), sc, std::move(m)), width_(width), height_(height)
    {
        declare_input(x_final);
        declare_output({kSlotAnimaImage, consumers});
    }
    // Full-frame VAE decode can OOM against a fragmented pool; retry in place.
    bool retriable() const override { return true; }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }

private:
    int width_, height_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto x_final = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotAnimaImage, pipe->stage_vae_decode(req, x_final), g.device());
    }
};

class AnimaFinalizeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    AnimaFinalizeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m, OutputRef img)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_input(img);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>& inputs) const override {
        return {image_pack_resource_plan(inputs, 1)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto img_t = take_or_cached(bus, 0, g.device());
        auto img = pipe->stage_pack_image(req, img_t);
        JobResult r;
        r.content_type = "image/png";
        r.bytes = foxburrow::encode_png_rgb(
            img.width, img.height,
            std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
        set_job_result(std::move(r));
    }
};

// ─────────────────────────── hires / enhance stages ─────────────────────────
// Enhance-source: the supplied image IS the base (no base sampling). Independent
// DAG root — decodes req.init_image to pixels and runs in PARALLEL with text_encode.
class AnimaEnhanceSourceStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaVae});
    }
    AnimaEnhanceSourceStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotAnimaBasePix, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, 0, 0);
    }
  // CPU decode
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        bus.publish(id(), kSlotAnimaBasePix, pipe->stage_decode_init_pixels(req), g.device());
    }
};

// RealESRGAN pixel upscale of the base image + resize to the hires target. Tiles to
// fit (activation bounded by ONE tile, not the full frame), so cost a single ~1024²
// tile — else a 2048²+ hires would be falsely rejected even though it runs tiled.
class AnimaEsrganStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    AnimaEsrganStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                     OutputRef base_pix, int consumers, int hr_width, int hr_height)
        : Stage(jid, std::move(op), sc, std::move(m)), hr_w_(hr_width), hr_h_(hr_height)
    {
        declare_input(base_pix);
        declare_output({kSlotAnimaUpPix, consumers});
    }
    // Backstop retriable: an OOM in the forward propagates here (there is no in-forward recovery wrapper).
    bool retriable() const override { return true; }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 1 || !inputs.front().defined()) return {};
        auto alternatives = upscaler_resource_plans(prepared_upscaler_for(*this), card,
            inputs.front().sizes().vec(), c10::kFloat, 10, 1, 0, false);
        const auto input = tensor_storage_bytes(inputs.front().sizes().vec(), c10::kFloat);
        const auto resized = tensor_storage_bytes({1, 3, hr_h_, hr_w_}, c10::kFloat);
        for (auto& plan : alternatives) {
            plan.workspace_reuse_bytes = checked_resource_add(plan.workspace_reuse_bytes,
                checked_resource_add(checked_resource_mul(input, 3), checked_resource_mul(resized, 3)));
        }
        return alternatives;
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto base = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotAnimaUpPix, pipe->stage_esrgan_upscale(req, base), g.device());
    }
private:
    int hr_w_, hr_h_;
};

// VAE-encode the upscaled image back to the DiT latent + re-noise at the hires start
// sigma (stage_hires_encode). Sized by the hires pixels (fp32 encode activation).
class AnimaHiresEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaVae});
    }
    AnimaHiresEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                          OutputRef up_pix, int consumers, int hr_width, int hr_height)
        : Stage(jid, std::move(op), sc, std::move(m)), hr_w_(hr_width), hr_h_(hr_height)
    {
        declare_input(up_pix);
        declare_output({kSlotAnimaXHrInit, consumers});
    }
    // VAE encode can OOM against a fragmented pool; retry in place (teardown frees the
    // pool) instead of failing the whole job. Takes its input via take_or_cached.
    bool retriable() const override { return true; }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, hr_w_, hr_h_);
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto up = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotAnimaXHrInit, pipe->stage_hires_encode(req, up), g.device());
    }
private:
    int hr_w_, hr_h_;
};

class AnimaInpaintEncodeStage final : public Stage {
public:
    AnimaInpaintEncodeStage(JobId jid, SchedulingClass sc, ModelRef model,
                           OutputRef after, int width, int height)
        : Stage(jid, "anima_inpaint_encode", sc, std::move(model)), width_(width), height_(height) {
        declare_after(after);
        declare_output({kSlotAnimaClean, 1});
        declare_output({kSlotAnimaKeep, 1});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {ModelSubkind::AnimaVae});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }
    void run(Lane& lane, StageBus& bus) override {
        auto job = generate_job_for(*this);
        auto request = params_copy_for(*job, this);
        auto* pipeline = ensure_anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        auto output = pipeline->stage_inpaint_encode(request, width_, height_);
        bus.publish(id(), kSlotAnimaClean, std::move(output.clean), lane.card().device());
        bus.publish(id(), kSlotAnimaKeep, std::move(output.keep), lane.card().device());
    }
private:
    int width_, height_;
};

// Hires denoise: identical to AnimaDitSampleStage but at hires dims and reading the
// re-noised hires latent (stage_dit_sample_hires walks the hires_denoise-truncated
// schedule from the mix's sigma_start).
class AnimaDitSampleHiresStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaDit});
    }
    AnimaDitSampleHiresStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                             OutputRef qh,
                             OutputRef t5,
                             OutputRef t5w,
                             OutputRef x_hr_init, int consumers, int hr_width, int hr_height, int inpaint_stage)
        : Stage(jid, std::move(op), sc, std::move(m)), hr_w_(hr_width), hr_h_(hr_height)
    {
        declare_input(qh);

        declare_input(t5);

        declare_input(t5w);

        declare_input(x_hr_init);
        if (inpaint_stage >= 0) {
            declare_input({inpaint_stage, kSlotAnimaClean});
            declare_input({inpaint_stage, kSlotAnimaKeep});
        }
        declare_output({kSlotAnimaXFinalHr, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    // OOM-retriable: run() takes inputs via take_or_cached, so the runner can re-run
    // this stage in place after a hard-evict instead of failing + re-running the DAG.
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(std::max(0, hr_w_))
             * static_cast<std::size_t>(std::max(0, hr_h_));
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, hr_w_, hr_h_}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, hr_w_, hr_h_);
    }

private:
    int hr_w_, hr_h_;
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        foxburrow::AnimaPipeline::TextCond cond;
        cond.qh  = take_or_cached(bus, 0, g.device());

        cond.t5  = take_or_cached(bus, 1, g.device());

        cond.t5w = take_or_cached(bus, 2, g.device());

        auto x_hr_init = take_or_cached(bus, 3, g.device());
        foxburrow::AnimaPipeline::InpaintConditioning inpaint;
        if (inputs().size() == 6)
            inpaint = {take_or_cached(bus, 4, g.device()), take_or_cached(bus, 5, g.device())};
        auto x_final = pipe->stage_dit_sample_hires(req, cond, x_hr_init, inpaint);
        bus.publish(id(), kSlotAnimaXFinalHr, std::move(x_final), g.device());
    }
};

// ─────────────────────── LATENT-upscale hires stages ────────────────────────
// Enhance base (LATENT path): encode req.init_image → z0 latent (no denoise). Independent
// DAG root — runs in PARALLEL with text_encode. AnimaHiresLatentStage then interpolates z0.
class AnimaEnhanceEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaVae});
    }
    AnimaEnhanceEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotAnimaInit, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, 0, 0);
    }

    bool retriable() const override { return true; }   // VAE encode of the init image can OOM
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        bus.publish(id(), kSlotAnimaInit, pipe->stage_encode_init_only(req), g.device());
    }
};

// LATENT hires: bilinear-upscale a base latent (txt2img x_base OR enhance z0) to hires
// dims + re-noise (stage_hires_init). Cheap latent op — the ESRGAN alternative is
// AnimaEsrganStage + AnimaHiresEncodeStage.
class AnimaHiresLatentStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    AnimaHiresLatentStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                          OutputRef base_latent, int consumers, int hr_width, int hr_height)
        : Stage(jid, std::move(op), sc, std::move(m)), hr_w_(hr_width), hr_h_(hr_height)
    {
        declare_input(base_latent);
        declare_output({kSlotAnimaXHrInit, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return image_family_resource_plans(*this, card, inputs, hr_w_, hr_h_);
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto x_base = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotAnimaXHrInit, pipe->stage_hires_init(req, x_base), g.device());
    }
private:
    int hr_w_, hr_h_;
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
AnimaStageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model;
    auto mk = [&](ModelSubkind sk) { return ModelRef{ModelFamily::Anima, sk, label}; };
    // The DiT-sample stage BAKES the LoRA stack into a per-stack DiT variant, so its residency
    // identity is the checkpoint PLUS the LoRA stack — NOT the bare checkpoint. Without a distinct
    // label the scheduler credits the CLEAN DiT (same label) to a LoRA job → routes it onto whichever
    // card already holds the clean DiT and then evicts+re-bakes there, instead of an idle/roomy card
    // where nothing has to move. Mirrors SDXL's baked_label(sig). A REPEAT of the same stack still
    // matches its own warm variant (dit_label unchanged), so residency reuse is preserved.
    std::string dit_label = label;
    for (const auto& lr : g.params().loras)
        dit_label += "#lora:" + lr.name + "@" + std::to_string(lr.scale);
    auto mk_dit = [&](ModelSubkind sk) { return ModelRef{ModelFamily::Anima, sk, dit_label}; };
    const int w = g.params().width;
    const int h = g.params().height;
    const bool inpaint = !g.params().init_image.empty() && !g.params().init_mask.empty();
    const auto prepared = std::make_shared<PreparedGenerateModel>(mk(ModelSubkind::Unknown));
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<GenerateHostPrepStage>(
        jid, g.sched_class(), mk(ModelSubkind::Unknown), prepared));
    auto push = [&](std::shared_ptr<Stage> s) {
        s->set_model_identity(prepared);
        const auto preparation = static_cast<int>(stages.size());
        stages.push_back(std::make_shared<GenerateStageStoragePrep>(s, prepared));
        s->require_preparation(OutputRef{preparation, 0});
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };
    // Hires / enhance discriminators (mirror SDXL): hires adds an ESRGAN-upscale +
    // re-denoise pass above native res; enhance is hires where the SUPPLIED image is
    // the base (no base sampling). hr dims snap to /16 pixels (even latent).
    const bool hires   = g.params().hires_upscale > 1.001f;
    const bool enhance = hires && !g.params().init_image.empty()
                               &&  g.params().init_mask.empty();
    const int hr_w = static_cast<int>(std::lround(w * g.params().hires_upscale / 16.0) * 16);
    const int hr_h = static_cast<int>(std::lround(h * g.params().hires_upscale / 16.0) * 16);

    // text_encode conditioning is consumed by the base dit_sample AND, in txt2img-hires,
    // the hires dit_sample (2 consumers); enhance has no base pass (1).
    const int te_consumers = (hires && !enhance) ? 2 : 1;
    const int te = push(std::make_shared<AnimaTextEncodeStage>(
        jid, "anima_text_encode", g.sched_class(), mk(ModelSubkind::AnimaQwen3), te_consumers));

    if (!hires) {
        // txt2img / img2img base — init_latent + dit_sample read req.init_image
        // themselves, so one linear chain serves both (no branch).
        const int il  = push(std::make_shared<AnimaInitLatentStage>(
            jid, "anima_init_latent", g.sched_class(), mk(ModelSubkind::AnimaDit), /*consumers=*/1, w, h, inpaint));
        const int dit = push(std::make_shared<AnimaDitSampleStage>(
            jid, "anima_dit_sample", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
            OutputRef{te, kSlotAnimaQh},
            OutputRef{te, kSlotAnimaT5},
            OutputRef{te, kSlotAnimaT5w},
            OutputRef{il, kSlotAnimaInit}, /*consumers=*/1, w, h, inpaint));
        const int vae = push(std::make_shared<AnimaVaeDecodeStage>(
            jid, "anima_vae_decode", g.sched_class(), mk(ModelSubkind::AnimaVae),
            OutputRef{dit, kSlotAnimaXFinal}, /*consumers=*/1, w, h));
        push(std::make_shared<AnimaFinalizeStage>(
            jid, "anima_finalize", g.sched_class(), mk(ModelSubkind::AnimaDit),
            OutputRef{vae, kSlotAnimaImage}));
        return stages;
    }

    // Upscale mode (mirror SDXL): ESRGAN pixel-upscale unless hires_upscaler is empty or
    // "latent". The bot always sends RealESRGAN_x2plus, so ESRGAN is the primary path; the
    // latent path (bilinear-interpolate the base LATENT) is the cheaper/softer fallback.
    const bool use_esrgan = !g.params().hires_upscaler.empty()
                          &&  g.params().hires_upscaler != "latent";

    // Build the x_hr_init producer (slot kSlotAnimaXHrInit) for the shared hires tail.
    int hr_init;
    if (use_esrgan) {
        // Base PIXELS: enhance decodes the supplied image (no base sampling); txt2img-hires
        // generates a base image then VAE-decodes it. Then ESRGAN → hires VAE-encode + re-noise.
        int base_pix, base_pix_slot;
        if (enhance) {
            base_pix = push(std::make_shared<AnimaEnhanceSourceStage>(
                jid, "anima_enhance_source", g.sched_class(), mk(ModelSubkind::AnimaVae), /*consumers=*/1));
            base_pix_slot = kSlotAnimaBasePix;
        } else {
            const int il  = push(std::make_shared<AnimaInitLatentStage>(
                jid, "anima_init_latent", g.sched_class(), mk(ModelSubkind::AnimaDit), /*consumers=*/1, w, h, inpaint));
            const int dit = push(std::make_shared<AnimaDitSampleStage>(
                jid, "anima_dit_sample", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
                OutputRef{te, kSlotAnimaQh},
                OutputRef{te, kSlotAnimaT5},
                OutputRef{te, kSlotAnimaT5w},
                OutputRef{il, kSlotAnimaInit}, /*consumers=*/1, w, h, inpaint));
            base_pix = push(std::make_shared<AnimaVaeDecodeStage>(
                jid, "anima_vae_decode", g.sched_class(), mk(ModelSubkind::AnimaVae),
                OutputRef{dit, kSlotAnimaXFinal}, /*consumers=*/1, w, h));
            base_pix_slot = kSlotAnimaImage;
        }
        const int esr = push(std::make_shared<AnimaEsrganStage>(
            jid, "anima_esrgan", g.sched_class(), mk(ModelSubkind::AnimaVae),
            OutputRef{base_pix, base_pix_slot}, /*consumers=*/1, hr_w, hr_h));
        hr_init = push(std::make_shared<AnimaHiresEncodeStage>(
            jid, "anima_hires_encode", g.sched_class(), mk(ModelSubkind::AnimaVae),
            OutputRef{esr, kSlotAnimaUpPix}, /*consumers=*/1, hr_w, hr_h));
    } else {
        // Base LATENT: enhance encodes the supplied image → z0; txt2img-hires uses the base
        // dit_sample latent. Then bilinear-interpolate to hires dims + re-noise.
        int base_lat, base_lat_slot;
        if (enhance) {
            base_lat = push(std::make_shared<AnimaEnhanceEncodeStage>(
                jid, "anima_enhance_encode", g.sched_class(), mk(ModelSubkind::AnimaVae), /*consumers=*/1));
            base_lat_slot = kSlotAnimaInit;
        } else {
            const int il  = push(std::make_shared<AnimaInitLatentStage>(
                jid, "anima_init_latent", g.sched_class(), mk(ModelSubkind::AnimaDit), /*consumers=*/1, w, h, inpaint));
            base_lat = push(std::make_shared<AnimaDitSampleStage>(
                jid, "anima_dit_sample", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
                OutputRef{te, kSlotAnimaQh},
                OutputRef{te, kSlotAnimaT5},
                OutputRef{te, kSlotAnimaT5w},
                OutputRef{il, kSlotAnimaInit}, /*consumers=*/1, w, h, inpaint));
            base_lat_slot = kSlotAnimaXFinal;
        }
        hr_init = push(std::make_shared<AnimaHiresLatentStage>(
            jid, "anima_hires_latent", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
            OutputRef{base_lat, base_lat_slot}, /*consumers=*/1, hr_w, hr_h));
    }

    const int inpaint_stage = inpaint
        ? push(std::make_shared<AnimaInpaintEncodeStage>(jid, g.sched_class(),
            mk(ModelSubkind::AnimaVae), OutputRef{hr_init, kSlotAnimaXHrInit}, hr_w, hr_h))
        : -1;
    // Shared hires tail: all clean conditioning is already published before denoise.
    const int dh = push(std::make_shared<AnimaDitSampleHiresStage>(
        jid, "anima_dit_sample_hires", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
        OutputRef{te, kSlotAnimaQh},
        OutputRef{te, kSlotAnimaT5},
        OutputRef{te, kSlotAnimaT5w},
        OutputRef{hr_init, kSlotAnimaXHrInit}, /*consumers=*/1, hr_w, hr_h, inpaint_stage));
    const int fvae = push(std::make_shared<AnimaVaeDecodeStage>(
        jid, "anima_vae_decode", g.sched_class(), mk(ModelSubkind::AnimaVae),
        OutputRef{dh, kSlotAnimaXFinalHr}, /*consumers=*/1, hr_w, hr_h));
    push(std::make_shared<AnimaFinalizeStage>(
        jid, "anima_finalize", g.sched_class(), mk(ModelSubkind::AnimaDit),
        OutputRef{fvae, kSlotAnimaImage}));
    return stages;
}


// ============================================================================
// MOSS-Image — real Stage subclasses. Anima's DAG (text_encode → init_latent →
// dit_sample → vae_decode → finalize, plus hires / enhance / inpaint), each stage
// naming only its own component so the ledger sequences the 12 GiB cards: the
// Qwen3.5 encoder and the DiT are separate residents, evicted as needed.
// ============================================================================
namespace {

constexpr int kSlotMossText   = 0;   // text_encode output [1, tokens, 4096]
constexpr int kSlotMossInit   = 0;   // init_latent / hires latent output [1, 128, h, w]
constexpr int kSlotMossClean  = 1;   // inpaint clean latent
constexpr int kSlotMossKeep   = 2;   // inpaint keep mask
constexpr int kSlotMossLatent = 0;   // dit_sample output
constexpr int kSlotMossImage  = 0;   // vae_decode / pixel outputs [1, 3, H, W]
constexpr int kSlotMossRef    = 0;   // ref_encode output: one reference's clean latent [1, 128, h, w]

foxburrow::MossPipeline* ensure_moss_pipeline_for(Lane& lane, foxburrow::GenerateParams& req) {
    auto* disp = dispatcher_for_generate();
    if (!disp) throw std::runtime_error("MOSS stage: no Dispatcher set");
    auto* pipeline = dynamic_cast<foxburrow::MossPipeline*>(disp->prepare_pipeline_for_generate(lane.index(), req));
    if (!pipeline) throw std::runtime_error("MOSS stage: prepared pipeline is not a MossPipeline");
    pipeline->set_lane_slot(lane.split_slot());
    return pipeline;
}

// Asks for the card's exact MOSS picture ceiling (pixel_ceiling.hpp) with what a
// plain first-pass DiT sample stage's plan build has in hand: taken up only for
// the lightest denoise (text to image, no source image or mask, no LoRA). A
// 12 GB card cannot plan 2 MP of MOSS (maltose 2026-11-25: 1152x1792 refused on
// every 4070 SUPER), and without this the burrow advertised the generic 8 MP, so
// the bot sent work no card could take. Nothing here throws into the plan build.
static void request_moss_pixel_ceiling(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& inputs, int width, int height) {
    try {
        if (stage.op_tag() != "moss_dit_sample" || inputs.size() != 2 || width < 16 || height < 16) return;
        for (const auto& input : inputs)
            if (!input.defined()) return;
        const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
        const auto prepared = identity ? identity->snapshot() : nullptr;
        if (!prepared || prepared->family != ModelFamily::Moss || !prepared->bundle.primary
            || !prepared->loras.empty()) return;
        const auto owner = std::dynamic_pointer_cast<GenerateJob>(
            WorkQueue::instance().get_job_for_stage(stage.id()));
        if (!owner) return;
        {
            // (read in place: nothing of the request is copied unless the asking is taken up)
            const auto& peek = owner->params();
            if (!peek.init_image.empty() || !peek.init_mask.empty() || peek.hires_upscale > 1.001f) return;
        }
        // The starting latent: 128 channels, a sixteenth of the picture a side,
        // exactly as the pipeline rounds it.
        const auto latent = inputs[1].sizes().vec();
        if (latent.size() < 2 || latent[latent.size() - 2] != (height + 8) / 16
            || latent[latent.size() - 1] != (width + 8) / 16) return;
        const std::size_t text = static_cast<std::size_t>(inputs[0].numel());
        // The settings that shape the plans are in the key (as the MOSS plan cache
        // key has them): attention path, weight streaming, guidance interval, the
        // negative branch's skipped layers, the distilled variant. The replay
        // samples with Euler and CFG 3 (a typical guided job): a job that plans
        // heavier is judged at placement by its own exact plan.
        const auto settings = moss_settings();
        std::string skip;
        for (const int layer : settings.uncond_skip_layers) skip += std::to_string(layer) + ',';
        const auto architecture = prepared->bundle.primary.content_tag()
            + ":moss-sage=" + std::to_string(settings.sage)
            + ":stream=" + std::to_string(runtime_tuning().stream_always("moss_dit"))
            + ":cfg=" + std::to_string(settings.cfg_interval_low) + ',' + std::to_string(settings.cfg_interval_high)
            + ":skip=" + skip
            + ":distill=" + (prepared->bundle.moss_distill_time ? prepared->bundle.moss_distill_time.content_tag()
                                                                : std::string{});
        // (asked before anything a request holds is gathered: this runs in every
        // plain sample stage's plan build)
        if (!pixel_ceiling_wanted(ModelFamily::Moss, /*hires=*/false, architecture, text)) return;
        // The stage is read on a background thread: held for as long as that takes.
        std::shared_ptr<Stage> held;
        for (const auto& candidate : WorkQueue::instance().stages_of(stage.job_id()))
            if (candidate && candidate->id() == stage.id()) held = candidate;
        if (!held) return;
        struct Shape {
            std::vector<std::int64_t> sizes;
            c10::ScalarType dtype;
        };
        std::vector<Shape> shapes;
        for (const auto& input : inputs)
            shapes.push_back({input.sizes().vec(), input.scalar_type()});
        // The DiT master is published weakly; the replay runs later on the ceiling
        // thread, so it keeps it alive itself (a master gone by then would throw,
        // and three throws drop the card for the key). Held only while the asking
        // waits in the ceiling queue and is worked out.
        // (the replay plans the denoise op only, which reads the DiT master; the text
        // master is consulted by the text-encode op's plan, never by this one)
        const auto dit_keep = prepared->moss_dit_weights ? prepared->moss_dit_weights->snapshot() : nullptr;
        if (!dit_keep) return;
        auto request = owner->params();
        request.prepared_host = prepared;
        request.resolved_loras = prepared->loras;
        request.hires_upscale = 1.0f;
        request.hires_width = request.hires_height = 0;
        request.sampler = "euler";
        // A full MOSS job runs guided (any CFG but 1, negative branch on): the figure is for such a
        // job, so a CFG 1 request asking first does not set a ceiling no guided job reaches. (The
        // distilled variant never guides; its own key.)
        if (!prepared->bundle.moss_distill_time) request.cfg_scale = 3.0f;
        PixelCeilingRequest asking;
        asking.family = ModelFamily::Moss;
        asking.op = stage.op_tag();
        asking.weights = architecture;
        asking.text_weight = text;
        asking.step = 16;   // the latent is a sixteenth of the picture a side
        asking.architecture = [architecture] { return architecture; };
        asking.smallest_plan = [held, prepared, dit_keep, request, shapes](const Gpu& on, int w, int h) {
            auto sized = request;
            sized.width = w;
            sized.height = h;
            std::vector<torch::Tensor> metadata;
            for (std::size_t index = 0; index < shapes.size(); ++index) {
                auto sizes = shapes[index].sizes;
                if (index == 1) {
                    sizes[sizes.size() - 2] = h / 16;
                    sizes[sizes.size() - 1] = w / 16;
                }
                metadata.push_back(torch::empty(sizes,
                    torch::TensorOptions().dtype(shapes[index].dtype).device(torch::kMeta)));
            }
            const auto plans = MossPipeline::resource_plans(*held, on, metadata, sized, w, h);
            std::size_t smallest = 0;
            for (const auto& plan : plans)
                if (plan.complete && (smallest == 0 || plan.total_bytes() < smallest)) smallest = plan.total_bytes();
            return smallest;
        };
        request_pixel_ceiling(std::move(asking));
    } catch (const std::exception& error) {
        spdlog::warn("[pixel-ceiling] cuda={} family=moss: asking failed: {}", card.cuda_index(), error.what());
    }
}

// The common shape of every MOSS GPU stage: one component, the family's
// planner, and a body that runs against the lane's pipeline.
class MossStage : public Stage {
public:
    using Body = std::function<void(MossPipeline&, GenerateParams&, StageBus&, MossStage&, torch::Device)>;
    MossStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model, StageRole role,
              std::vector<ModelSubkind> components, int width, int height, bool retriable, Body body)
        : Stage(std::move(jid), std::move(op), sc, std::move(model)), role_(role),
          components_(std::move(components)), width_(width), height_(height), retriable_(retriable),
          body_(std::move(body)) {}
    StageRole role() const override { return role_; }
    bool retriable() const override { return retriable_; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        std::vector<ContentKey> keys;
        for (const auto component : components_)
            for (auto& key : ref_keep_keys(model_ref(), {component})) keys.push_back(std::move(key));
        return keys;
    }
    std::size_t footprint_pixels() const override {
        return role_ == StageRole::Denoise
            ? static_cast<std::size_t>(std::max(0, width_)) * std::max(0, height_) + reference_pixels_ : 0;
    }
    std::size_t footprint_edge() const override {
        return role_ == StageRole::Denoise ? static_cast<std::size_t>(std::max({0, width_, height_})) : 0;
    }
    // The pixels of the reference pictures a denoise reads beside the picture
    // it makes: its forwards attend to their tokens too.
    void reference_pixels(std::size_t pixels) { reference_pixels_ = pixels; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        if (role_ == StageRole::Denoise)
            request_moss_pixel_ceiling(*this, card, inputs, width_, height_);
        return image_family_resource_plans(*this, card, inputs, width_, height_);
    }
    void run(Lane& lane, StageBus& bus) override {
        auto job = generate_job_for(*this);
        auto request = params_copy_for(*job, this);
        auto* pipeline = ensure_moss_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        body_(*pipeline, request, bus, *this, lane.card().device());
    }
    void input(OutputRef ref) { declare_input(ref); }
    void output(int slot, int consumers) { declare_output({slot, consumers}); }
    void after(OutputRef ref) { declare_after(ref); }
    torch::Tensor take(StageBus& bus, int index, torch::Device device) { return take_or_cached(bus, index, device); }
    void publish(StageBus& bus, int slot, torch::Tensor value, torch::Device device) {
        bus.publish(id(), slot, std::move(value), device);
    }
    int width() const { return width_; }
    int height() const { return height_; }
private:
    StageRole role_;
    std::vector<ModelSubkind> components_;
    int width_, height_;
    std::size_t reference_pixels_ = 0;
    bool retriable_;
    Body body_;
};

class MossFinalizeStage final : public Stage {
public:
    MossFinalizeStage(JobId jid, SchedulingClass sc, ModelRef m, OutputRef image)
        : Stage(std::move(jid), "moss_finalize", sc, std::move(m)) { declare_input(image); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&, const std::vector<torch::Tensor>& inputs) const override {
        return {image_pack_resource_plan(inputs, 1)};
    }
    void run(Lane& lane, StageBus& bus) override {
        auto job = generate_job_for(*this);
        auto request = params_copy_for(*job, this);
        auto* pipeline = ensure_moss_pipeline_for(lane, request);
        auto image = pipeline->stage_pack_image(request, take_or_cached(bus, 0, lane.card().device()));
        JobResult result;
        result.content_type = "image/png";
        result.bytes = foxburrow::encode_png_rgb(image.width, image.height,
            std::span<const std::uint8_t>(image.rgb.data(), image.rgb.size()));
        set_job_result(std::move(result));
    }
};

class MossEsrganStage final : public Stage {
public:
    MossEsrganStage(JobId jid, SchedulingClass sc, ModelRef m, OutputRef base, int hr_w, int hr_h)
        : Stage(std::move(jid), "moss_esrgan", sc, std::move(m)), hr_w_(hr_w), hr_h_(hr_h) {
        declare_input(base);
        declare_output({kSlotMossImage, 1});
    }
    bool retriable() const override { return true; }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card, const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 1 || !inputs.front().defined()) return {};
        auto alternatives = upscaler_resource_plans(prepared_upscaler_for(*this), card,
            inputs.front().sizes().vec(), c10::kFloat, 10, 1, 0, false);
        const auto input = tensor_storage_bytes(inputs.front().sizes().vec(), c10::kFloat);
        const auto resized = tensor_storage_bytes({1, 3, hr_h_, hr_w_}, c10::kFloat);
        for (auto& plan : alternatives)
            plan.workspace_reuse_bytes = checked_resource_add(plan.workspace_reuse_bytes,
                checked_resource_add(checked_resource_mul(input, 3), checked_resource_mul(resized, 3)));
        return alternatives;
    }
    void run(Lane& lane, StageBus& bus) override {
        auto job = generate_job_for(*this);
        auto request = params_copy_for(*job, this);
        auto* pipeline = ensure_moss_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        auto base = take_or_cached(bus, 0, lane.card().device());
        bus.publish(id(), kSlotMossImage, pipeline->stage_esrgan_upscale(request, base), lane.card().device());
    }
private:
    int hr_w_, hr_h_;
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
MossStageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& params = g.params();
    const auto& label = params.model;
    using S = ModelSubkind;
    auto mk = [&](ModelSubkind sk) { return ModelRef{ModelFamily::Moss, sk, label}; };
    // LoRA factors attach for a stage, never mutating the shared DiT, so the
    // DiT's residency identity is the bare checkpoint: a LoRA job is credited
    // the card that holds it.
    const int w = std::max(1, (params.width + 8) / 16) * 16;
    const int h = std::max(1, (params.height + 8) / 16) * 16;
    const bool inpaint = !params.init_image.empty() && !params.init_mask.empty();
    const bool hires = params.hires_upscale > 1.001f;
    const bool enhance = hires && !params.init_image.empty() && params.init_mask.empty();
    const auto [hr_w, hr_h] = MossPipeline::hires_size(params);
    const auto prepared = std::make_shared<PreparedGenerateModel>(mk(S::Unknown));
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<GenerateHostPrepStage>(jid, g.sched_class(), mk(S::Unknown), prepared));
    auto push = [&](std::shared_ptr<Stage> s) {
        s->set_model_identity(prepared);
        const auto preparation = static_cast<int>(stages.size());
        stages.push_back(std::make_shared<GenerateStageStoragePrep>(s, prepared));
        s->require_preparation(OutputRef{preparation, 0});
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };
    auto stage = [&](const char* op, ModelSubkind component, StageRole role, int width, int height,
                     bool retriable, MossStage::Body body) {
        return std::make_shared<MossStage>(jid, op, g.sched_class(), mk(component), role,
            component == S::Unknown ? std::vector<ModelSubkind>{} : std::vector<ModelSubkind>{component},
            width, height, retriable, std::move(body));
    };

    const int text_consumers = (hires && !enhance) ? 2 : 1;
    auto text = stage("moss_text_encode", S::MossText, StageRole::Head, 0, 0, true,
        [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
            s.publish(bus, kSlotMossText, p.stage_text_encode(r), d);
        });
    text->output(kSlotMossText, text_consumers);
    const int te = push(text);

    // The reference pictures (an edit LoRA's): each encoded by its own stage,
    // at its own size, and read by every denoise of the job.
    const int denoises = hires && !enhance ? 2 : 1;
    std::vector<int> reference_stages;
    std::size_t reference_pixels = 0;
    for (std::size_t index = 0; index < params.ref_images.size(); ++index) {
        // (the size it will be encoded at, from its header: the denoise's footprint counts it)
        const auto header = plan_image_decode(params.ref_images[index].data(), params.ref_images[index].size());
        const auto [reference_width, reference_height] =
            MossPipeline::reference_size(header.width, header.height, params.ref_max_edge);
        reference_pixels += static_cast<std::size_t>(reference_width) * static_cast<std::size_t>(reference_height);
        auto encode = stage(MossPipeline::reference_op(index).c_str(), S::MossVae, StageRole::Head, 0, 0, true,
            [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                s.publish(bus, kSlotMossRef, p.stage_ref_encode(r), d);
            });
        encode->output(kSlotMossRef, denoises);
        reference_stages.push_back(push(encode));
    }

    const auto init_latent = [&]() {
        auto il = stage("moss_init_latent", params.init_image.empty() ? S::Unknown : S::MossVae, StageRole::Head, w, h, true,
            [inpaint](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                auto out = p.stage_init_latent(r);
                s.publish(bus, kSlotMossInit, std::move(out.noise), d);
                if (inpaint) {
                    s.publish(bus, kSlotMossClean, std::move(out.inpaint.clean), d);
                    s.publish(bus, kSlotMossKeep, std::move(out.inpaint.keep), d);
                }
            });
        il->output(kSlotMossInit, 1);
        if (inpaint) { il->output(kSlotMossClean, 1); il->output(kSlotMossKeep, 1); }
        return push(il);
    };
    const auto denoise = [&](const char* op, int init_stage, int init_slot, int width, int height,
                             int inpaint_stage, bool hires_pass) {
        const bool with_inpaint = inpaint_stage >= 0;
        auto dit = stage(op, S::MossDit, StageRole::Denoise, width, height, true,
            [with_inpaint, hires_pass, reference_count = reference_stages.size()](
                    MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                auto text_states = s.take(bus, 0, d);
                auto x = s.take(bus, 1, d);
                MossPipeline::InpaintConditioning conditioning;
                if (with_inpaint) conditioning = {s.take(bus, 2, d), s.take(bus, 3, d)};
                std::vector<torch::Tensor> references;
                for (std::size_t index = 0; index < reference_count; ++index)
                    references.push_back(s.take(bus, static_cast<int>((with_inpaint ? 4 : 2) + index), d));
                s.publish(bus, kSlotMossLatent,
                    hires_pass ? p.stage_dit_sample_hires(r, text_states, x, conditioning, references)
                               : p.stage_dit_sample(r, text_states, x, conditioning, references), d);
            });
        dit->input({te, kSlotMossText});
        dit->input({init_stage, init_slot});
        if (with_inpaint) { dit->input({inpaint_stage, kSlotMossClean}); dit->input({inpaint_stage, kSlotMossKeep}); }
        for (const int reference : reference_stages) dit->input({reference, kSlotMossRef});
        dit->reference_pixels(reference_pixels);
        dit->output(kSlotMossLatent, 1);
        return push(dit);
    };
    const auto decode = [&](int latent_stage, int width, int height) {
        auto vae = stage("moss_vae_decode", S::MossVae, StageRole::TailDrain, width, height, true,
            [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                s.publish(bus, kSlotMossImage, p.stage_vae_decode(r, s.take(bus, 0, d)), d);
            });
        vae->input({latent_stage, kSlotMossLatent});
        vae->output(kSlotMossImage, 1);
        return push(vae);
    };
    const auto finalize = [&](int image_stage) {
        push(std::make_shared<MossFinalizeStage>(jid, g.sched_class(), mk(S::MossDit),
                                                 OutputRef{image_stage, kSlotMossImage}));
    };

    if (!hires) {
        const int il = init_latent();
        const int dit = denoise("moss_dit_sample", il, kSlotMossInit, w, h, inpaint ? il : -1, false);
        finalize(decode(dit, w, h));
        return stages;
    }

    const bool use_esrgan = !params.hires_upscaler.empty() && params.hires_upscaler != "latent";
    int hr_init;
    if (use_esrgan) {
        int base_pixels;
        if (enhance) {
            auto source = stage("moss_enhance_source", S::Unknown, StageRole::Head, 0, 0, false,
                [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                    s.publish(bus, kSlotMossImage, p.stage_decode_init_pixels(r), d);
                });
            source->output(kSlotMossImage, 1);
            base_pixels = push(source);
        } else {
            const int il = init_latent();
            const int dit = denoise("moss_dit_sample", il, kSlotMossInit, w, h, inpaint ? il : -1, false);
            base_pixels = decode(dit, w, h);
        }
        const int esrgan = push(std::make_shared<MossEsrganStage>(jid, g.sched_class(), mk(S::MossVae),
            OutputRef{base_pixels, kSlotMossImage}, hr_w, hr_h));
        auto encode = stage("moss_hires_encode", S::MossVae, StageRole::TailDrain, hr_w, hr_h, true,
            [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                s.publish(bus, kSlotMossInit, p.stage_hires_encode(r, s.take(bus, 0, d)), d);
            });
        encode->input({esrgan, kSlotMossImage});
        encode->output(kSlotMossInit, 1);
        hr_init = push(encode);
    } else {
        int base_latent, base_slot;
        if (enhance) {
            auto source = stage("moss_enhance_encode", S::MossVae, StageRole::Head, w, h, true,
                [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                    s.publish(bus, kSlotMossInit, p.stage_encode_init_only(r), d);
                });
            source->output(kSlotMossInit, 1);
            base_latent = push(source);
            base_slot = kSlotMossInit;
        } else {
            const int il = init_latent();
            base_latent = denoise("moss_dit_sample", il, kSlotMossInit, w, h, inpaint ? il : -1, false);
            base_slot = kSlotMossLatent;
        }
        auto upscale = stage("moss_hires_latent", S::Unknown, StageRole::Head, hr_w, hr_h, false,
            [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                s.publish(bus, kSlotMossInit, p.stage_hires_init(r, s.take(bus, 0, d)), d);
            });
        upscale->input({base_latent, base_slot});
        upscale->output(kSlotMossInit, 1);
        hr_init = push(upscale);
    }
    int inpaint_stage = -1;
    if (inpaint) {
        auto conditioning = stage("moss_inpaint_encode", S::MossVae, StageRole::TailDrain, hr_w, hr_h, true,
            [](MossPipeline& p, GenerateParams& r, StageBus& bus, MossStage& s, torch::Device d) {
                auto out = p.stage_inpaint_encode(r, s.width(), s.height());
                s.publish(bus, kSlotMossClean, std::move(out.clean), d);
                s.publish(bus, kSlotMossKeep, std::move(out.keep), d);
            });
        conditioning->after({hr_init, kSlotMossInit});
        conditioning->output(kSlotMossClean, 1);
        conditioning->output(kSlotMossKeep, 1);
        inpaint_stage = push(conditioning);
    }
    const int dh = denoise("moss_dit_sample_hires", hr_init, kSlotMossInit, hr_w, hr_h, inpaint_stage, true);
    finalize(decode(dh, hr_w, hr_h));
    return stages;
}

// ============================================================================
// Wan 2.2 TI2V-5B (video) — real Stage subclasses.
//
// SIX stages, not one, and the split is load-bearing rather than cosmetic. The
// three components — umT5 (6.2 GiB), the DiT (9.6 GiB fp16 / 5.2 fp8) and the
// 3D VAE (1.35 GiB) — DO NOT FIT TOGETHER on a 16 GiB card, and the decode peaks
// past 15 GiB on its own at 1280×704×121f. wan_generate.cpp handles that by
// hand, dropping each model before the next loads. Here each stage declares only
// ITS component as its ModelRef and reserves only ITS working set, so:
//   • the VRAM ledger evicts the previous component exactly when the next one's
//     reservation demands it (no hand-written free, no over-eviction),
//   • the placement scorer credits a card for holding the RIGHT component, and
//   • every stage is independently placeable — a card that cannot host the DiT
//     can still run the text encode or the NVENC mux.
//
// COST BASIS. Nothing here is a constant of convenience. Wan's working set is a
// function of TOKENS (T_latent × H/32 × W/32), not image area, so every formula
// is written over "effective pixels" = width × height × T_latent = 1024 × tokens
// — the same unit the scheduler's per-card ceiling uses (kWanDitGateBpp), so the
// gate and the stage can never disagree. The decode's cost comes from the
// decoder's OWN predictor (WanVAEImpl::predict_decode_bytes), which already
// models the persistent per-tile feature caches separately from the transient
// activation pyramid.
// ============================================================================
namespace {

constexpr int kSlotWanCtxPos   = 0;   // wan_text_encode outputs
constexpr int kSlotWanCtxNeg   = 1;
constexpr int kSlotWanCondLat  = 0;   // wan_image_encode output (I2V only)
constexpr int kSlotWanInit     = 0;   // wan_init_latent output
constexpr int kSlotWanLatent   = 0;   // wan_dit_sample output (raw, VAE-space)
constexpr int kSlotWanClip     = 0;   // wan_vae_decode output ([T,H,W,3] uint8)

// Bytes of the decoded clip while it sits on the bus between the decode and the
// NVENC stage: uint8 NHWC, so 3 B per output pixel. At 1280×704×121 that is
// 327 MiB — half what the decoder's bf16 chunks would cost, which is why
// stage_vae_decode converts on the way out.

// ============================================================================
// LTX-2.3 (video)
// ============================================================================

constexpr int kSlotLtxCtx    = 0;   // ltx_text_encode / ltx_connect output
constexpr int kSlotLtxCond   = 0;   // ltx_image_encode output (I2V only)
constexpr int kSlotLtxLatent = 0;   // ltx_dit_sample output
constexpr int kSlotLtxClip   = 0;   // ltx_vae_decode output ([t,3,H,W] in [0,1])

foxburrow::LtxPipeline*
ensure_ltx_pipeline_for(Lane& lane, foxburrow::GenerateParams& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "LTX stage: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    foxburrow::Pipeline* p = disp->prepare_pipeline_for_generate(lane.index(), req);
    auto* lp = dynamic_cast<foxburrow::LtxPipeline*>(p);
    if (!lp) {
        throw std::runtime_error("LTX stage: prepared pipeline is not an LtxPipeline");
    }
    // STAMP THE LANE. Streamed components key their device copy by it, so a
    // pipeline that never learned its lane would silently share one module
    // across every lane of the card -- the corruption this exists to stop.
    if (lp) lp->set_lane_slot(lane.split_slot());
    return lp;
}

class LtxStage : public Stage {
public:
    using Stage::Stage;
    bool retriable() const override { return true; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return ltx_resource_plans(*this, card, inputs);
    }
};

class LtxTextEncodeStage final : public LtxStage {
public:
    LtxTextEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model, int consumers)
        : LtxStage(std::move(jid), std::move(op), sc, std::move(model)) {
        declare_output({kSlotLtxCtx, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {ModelSubkind::LtxGemma});
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto storage = retain_host_preparation();
        if (!storage || storage->prepared_inputs.size() != 1)
            throw std::logic_error("LTX text stage has no prepared token embeddings");
        const auto text = std::static_pointer_cast<const PreparedLtxText>(storage->prepared_inputs.front());
        auto request = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_ltx_pipeline_for(lane, request);
        bus.publish(id(), kSlotLtxCtx, pipeline->stage_text_encode(request, *text), lane.card().device());
    }
};

class LtxConnectStage final : public LtxStage {
public:
    LtxConnectStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model, OutputRef context, int consumers)
        : LtxStage(std::move(jid), std::move(op), sc, std::move(model)) {
        declare_input(context); declare_output({kSlotLtxCtx, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {ModelSubkind::LtxConnector});
    }
    void run(Lane& lane, StageBus& bus) override {
        auto request = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_ltx_pipeline_for(lane, request);
        const auto context = take_or_cached(bus, 0, lane.card().device());
        bus.publish(id(), kSlotLtxCtx, pipeline->stage_connect(request, context), lane.card().device());
    }
};

class LtxImageEncodeStage final : public LtxStage {
public:
    LtxImageEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model,
        int consumers, LtxPipeline::Geometry geometry)
        : LtxStage(std::move(jid), std::move(op), sc, std::move(model)), geometry_(geometry) {
        declare_output({kSlotLtxCond, consumers});
    }
    void set_prepared_image(OutputRef image) { declare_input(image); }
    StageRole role() const override { return StageRole::Head; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {ModelSubkind::LtxTae});
    }
    void run(Lane& lane, StageBus& bus) override {
        auto request = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_ltx_pipeline_for(lane, request);
        const auto image = take_or_cached(bus, 0, lane.card().device());
        bus.publish(id(), kSlotLtxCond, pipeline->stage_image_encode(request, geometry_, image), lane.card().device());
    }
private:
    LtxPipeline::Geometry geometry_;
};

class LtxDitSampleStage final : public LtxStage {
public:
    LtxDitSampleStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model,
        OutputRef context, std::optional<OutputRef> condition, int consumers, LtxPipeline::Geometry geometry)
        : LtxStage(std::move(jid), std::move(op), sc, std::move(model)), geometry_(geometry),
          has_condition_(condition.has_value()) {
        declare_input(context); if (condition) declare_input(*condition);
        declare_output({kSlotLtxLatent, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {ModelSubkind::LtxDit});
    }
    std::size_t footprint_pixels() const override { return static_cast<std::size_t>(geometry_.tokens()) * 1024; }
    std::size_t footprint_edge() const override { return std::max(geometry_.width, geometry_.height); }
    void run(Lane& lane, StageBus& bus) override {
        auto request = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_ltx_pipeline_for(lane, request);
        const auto context = take_or_cached(bus, 0, lane.card().device());
        const auto condition = has_condition_ ? take_or_cached(bus, 1, lane.card().device()) : torch::Tensor();
        bus.publish(id(), kSlotLtxLatent, pipeline->stage_dit_sample(request, geometry_, context, condition),
                    lane.card().device());
    }
private:
    LtxPipeline::Geometry geometry_;
    bool has_condition_;
};

class LtxVaeDecodeStage final : public LtxStage {
public:
    LtxVaeDecodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model,
        OutputRef latent, int consumers, LtxPipeline::Geometry geometry)
        : LtxStage(std::move(jid), std::move(op), sc, std::move(model)), geometry_(geometry) {
        declare_input(latent); declare_output({kSlotLtxClip, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {ModelSubkind::LtxTae});
    }
    std::size_t footprint_pixels() const override { return static_cast<std::size_t>(geometry_.tokens()) * 1024; }
    std::size_t footprint_edge() const override { return std::max(geometry_.width, geometry_.height); }
    void run(Lane& lane, StageBus& bus) override {
        auto request = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_ltx_pipeline_for(lane, request);
        const auto latent = take_or_cached(bus, 0, lane.card().device());
        bus.publish(id(), kSlotLtxClip, pipeline->stage_vae_decode(request, geometry_, latent), lane.card().device());
    }
private:
    LtxPipeline::Geometry geometry_;
};

class LtxEncodeVideoStage final : public LtxStage {
public:
    LtxEncodeVideoStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef model,
        OutputRef clip, LtxPipeline::Geometry geometry)
        : LtxStage(std::move(jid), std::move(op), sc, std::move(model)), geometry_(geometry) { declare_input(clip); }
    StageRole role() const override { return StageRole::TailDrain; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane& lane, StageBus& bus) override {
        auto request = params_copy_for(*generate_job_for(*this), this);
        auto* pipeline = ensure_ltx_pipeline_for(lane, request);
        const auto clip = take_or_cached(bus, 0, lane.card().device());
        JobResult result;
        result.content_type = "video/mp4";
        result.bytes = pipeline->stage_encode_video(request, geometry_, clip);
        set_job_result(std::move(result));
    }
private:
    LtxPipeline::Geometry geometry_;
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
LtxStageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g   = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model;
    auto mk = [&](ModelSubkind sk) { return ModelRef{ModelFamily::LTX, sk, label}; };

    // A LoRA'd DiT is a DISTINCT residency identity — the deltas attach
    // at-output on the module, so crediting a clean resident DiT to a LoRA job
    // would route it onto that card and then load a second 13.5 GiB variant
    // there. A repeat of the SAME stack still matches its own warm variant.
    std::string dit_label = label;
    for (const auto& lr : g.params().loras)
        dit_label += "#lora:" + lr.name + "@" + std::to_string(lr.scale);
    auto mk_dit = [&]() { return ModelRef{ModelFamily::LTX, ModelSubkind::LtxDit, dit_label}; };

    // Snap ONCE so every cost formula and the run itself see the same legal
    // geometry (dims /32, frames 8N-7).
    const auto geo = LtxPipeline::geometry_for(g.params());
    require_encodable(geo.out_width, geo.out_height);

    const auto prepared = std::make_shared<PreparedGenerateModel>(mk(ModelSubkind::Unknown));
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<GenerateHostPrepStage>(
        jid, g.sched_class(), mk(ModelSubkind::Unknown), prepared));
    auto push = [&](std::shared_ptr<Stage> s) {
        s->set_model_identity(prepared);
        const auto preparation = static_cast<int>(stages.size());
        stages.push_back(std::make_shared<GenerateStageStoragePrep>(s, prepared));
        s->require_preparation(OutputRef{preparation, 0});
        if (const auto image = std::dynamic_pointer_cast<LtxImageEncodeStage>(s))
            image->set_prepared_image(OutputRef{preparation, 0});
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };

    const bool i2v = !g.params().init_image.empty();

    const int te = push(std::make_shared<LtxTextEncodeStage>(
        jid, "ltx_text_encode", g.sched_class(), mk(ModelSubkind::LtxGemma), 1));

    std::optional<OutputRef> cond_ref;
    if (i2v) {
        const int ie = push(std::make_shared<LtxImageEncodeStage>(
            jid, "ltx_image_encode", g.sched_class(), mk(ModelSubkind::LtxTae), 1, geo));
        cond_ref = OutputRef{ie, kSlotLtxCond};
    }
    const int cn = push(std::make_shared<LtxConnectStage>(
        jid, "ltx_connect", g.sched_class(), mk(ModelSubkind::LtxConnector),
        OutputRef{te, kSlotLtxCtx}, 1));
    const int dit = push(std::make_shared<LtxDitSampleStage>(
        jid, "ltx_dit_sample", g.sched_class(), mk_dit(),
        OutputRef{cn, kSlotLtxCtx}, cond_ref, 1, geo));
    const int vae = push(std::make_shared<LtxVaeDecodeStage>(
        jid, "ltx_vae_decode", g.sched_class(), mk(ModelSubkind::LtxTae),
        OutputRef{dit, kSlotLtxLatent}, 1, geo));
    push(std::make_shared<LtxEncodeVideoStage>(
        jid, "ltx_encode_video", g.sched_class(), mk(ModelSubkind::LtxTae),
        OutputRef{vae, kSlotLtxClip}, geo));
    return stages;
}

namespace {
}  // namespace

// ============================================================================
// Registration
// ============================================================================


// ============================================================================
// MiniMax-H3 fl2va (video + audio)
// ============================================================================

namespace {

constexpr int kSlotH3States  = 0;   // h3_text_encode: Qwen3-VL layer-50 states
constexpr int kSlotH3Tags    = 1;   // h3_text_encode: per-token modality tags
constexpr int kSlotH3Cond    = 0;   // h3_image_encode: keyframe conditioning rows
constexpr int kSlotH3Video   = 0;   // h3_dit_sample: video latent
constexpr int kSlotH3Audio   = 1;   // h3_dit_sample: audio latent
constexpr int kSlotH3Clip    = 0;   // h3_vae_decode: [T,3,H,W] in [0,1]
constexpr int kSlotH3Wave    = 0;   // h3_audio_decode: [2,L] fp32

foxburrow::MinimaxH3Pipeline*
ensure_h3_pipeline_for(Lane& lane, foxburrow::GenerateParams& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp)
        throw std::runtime_error("H3 stage: no Dispatcher set "
                                 "(set_dispatcher_for_generate not called from main)");
    auto* hp = dynamic_cast<foxburrow::MinimaxH3Pipeline*>(
        disp->prepare_pipeline_for_generate(lane.index(), req));
    if (!hp) throw std::runtime_error("H3 stage: prepared pipeline is not a MinimaxH3Pipeline");
    // STAMP THE LANE, so a streamed component keys its device copy correctly
    // rather than silently sharing one module across every lane of the card.
    hp->set_lane_slot(lane.split_slot());
    return hp;
}

// Qwen3-VL-32B -> [1, L, 5120] plus the token tags. The 50 decoder layers stream,
// so what this stage actually holds is the prefetch window, not the file.
class H3TextEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::H3Text});
    }
    H3TextEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotH3States, consumers});
        declare_output({kSlotH3Tags, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    bool retriable() const override { return true; }
    void set_dit_successor(const std::shared_ptr<Stage>& successor) {
        dit_successor_ = successor;
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        if (auto successor = dit_successor_.lock()) {
            auto* card = &lane.card();
            metadata_prewarm_ = std::async(std::launch::async,
                [successor = std::move(successor), card] {
                    try { prewarm_h3_dit_resource_plan(*successor, *card); }
                    catch (const std::exception& e) {
                        spdlog::warn("[h3-plan-prewarm] exact DiT template build failed: {}", e.what());
                    }
                });
        }
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // The H3 text encoder is 14,956 MiB — the single largest resident the
        // fleet holds, and therefore reclaim's first choice every time it is
        // left unpinned. See LtxDitSampleStage::run.
        auto out = pipe->stage_text_encode(req);
        bus.publish(id(), kSlotH3States, out.states, g.device());
        bus.publish(id(), kSlotH3Tags,   out.tags,   g.device());
    }
private:
    std::weak_ptr<Stage> dit_successor_;
    std::future<void> metadata_prewarm_;
};

// fl2va ONLY. An INDEPENDENT DAG root: it reads the request's keyframes, not the
// text context, so it runs in PARALLEL with the 32B text encode — and, being
// video-VAE-resident (5.2 GiB) rather than encoder-resident, happily on a
// DIFFERENT card.
class H3ImageEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::H3VideoVae});
    }
    H3ImageEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                       int consumers, foxburrow::MinimaxH3Pipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_output({kSlotH3Cond, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    bool retriable() const override { return true; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        bus.publish(id(), kSlotH3Cond, pipe->stage_image_encode(req, geo_), g.device());
    }
private:
    foxburrow::MinimaxH3Pipeline::Geometry geo_;
};

// The joint denoise — the stage the per-card ceiling is really gating on.
class H3DitSampleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::H3Dit});
    }
    H3DitSampleStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                     OutputRef states, OutputRef tags, std::optional<OutputRef> cond,
                     int consumers, foxburrow::MinimaxH3Pipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo),
          has_cond_(cond.has_value())
    {
        declare_input(states);
        declare_input(tags);
        if (cond) declare_input(*cond);          // input 2, fl2va only
        declare_output({kSlotH3Video, consumers});
        declare_output({kSlotH3Audio, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(geo_.video_tokens()) * 1024ull;
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, geo_.width, geo_.height}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void prepare_for_claim(Lane& lane) override {
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        ensure_h3_pipeline_for(lane, req)->release_for_dit_sample();
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // RELEASE BEFORE RESERVE. The pipeline sheds THE JOB'S text encoder
        // (~25.9 GiB), both VAEs, and the other engine's warm DiT, then
        // settles the fences — so the reserve below prices a card that
        // actually has the room. "The job's", not "its just-used": stages
        // hop lanes and pipelines are per lane, so the encoder was usually
        // loaded by a SIBLING lane's pipeline; unload_* derive the store
        // entry from the bundle, not from lane-local memory (round-6).
        // actually has the room. Run only inside stage_dit_sample (i.e.
        // after this reserve), the encoder was still a RESIDENT tenant at
        // reserve time, the backstop hot-veto spared it (idle 0.3 s < 5 s),
        // and the torch gate counted the job's OWN encoder as an
        // unreachable 11,388 MiB shortfall — second torch in 27 s, TORCH
        // COOLDOWN, job bounced (glucose 04:27:01, 0f0d005).
        auto states = take_or_cached(bus, 0, g.device());
        auto tags   = take_or_cached(bus, 1, g.device());
        auto cond   = has_cond_ ? take_or_cached(bus, 2, g.device()) : torch::Tensor();
        auto out = pipe->stage_dit_sample(req, geo_, states, tags, cond);
        bus.publish(id(), kSlotH3Video, out.video, g.device());
        bus.publish(id(), kSlotH3Audio, out.audio, g.device());
    }
private:
    foxburrow::MinimaxH3Pipeline::Geometry geo_;
    bool has_cond_ = false;
};

// The second pass of a two-pass request: the first pass's clean latent, doubled
// by the learned upscaler and finished at the full size by the same DiT. A
// stage of its own so that the first pass's workspace is handed back before
// the full-size forwards begin (a stage's pool keeps every block it grows),
// and so that each pass is placed and budgeted for what it is: the first can
// keep the DiT resident where the second has to stream it. It carries the
// first pass's op tag, so every per-card rule written for the denoise covers
// it; H3RefinePass is how the plan tells the two apart.
class H3DitRefineStage : public Stage, public foxburrow::H3RefinePass {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::H3Dit});
    }
    H3DitRefineStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                     OutputRef states, OutputRef tags, OutputRef video, OutputRef audio,
                     std::optional<OutputRef> cond, int consumers,
                     foxburrow::MinimaxH3Pipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo),
          has_cond_(cond.has_value())
    {
        declare_input(states);
        declare_input(tags);
        declare_input(video);
        declare_input(audio);
        if (cond) declare_input(*cond);          // input 4, with keyframes or references
        declare_output({kSlotH3Video, consumers});
        declare_output({kSlotH3Audio, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(geo_.video_tokens()) * 1024ull;
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, geo_.width, geo_.height}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void prepare_for_claim(Lane& lane) override {
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        ensure_h3_pipeline_for(lane, req)->release_for_dit_sample();
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto states = take_or_cached(bus, 0, g.device());
        (void)take_or_cached(bus, 1, g.device());
        auto video  = take_or_cached(bus, 2, g.device());
        auto audio  = take_or_cached(bus, 3, g.device());
        auto cond   = has_cond_ ? take_or_cached(bus, 4, g.device()) : torch::Tensor();
        auto out = pipe->stage_dit_refine(req, geo_, states, cond, video, audio);
        bus.publish(id(), kSlotH3Video, out.video, g.device());
        bus.publish(id(), kSlotH3Audio, out.audio, g.device());
    }
private:
    foxburrow::MinimaxH3Pipeline::Geometry geo_;
    bool has_cond_ = false;
};

class H3VaeDecodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::H3VideoVae});
    }
    H3VaeDecodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                     OutputRef latent, int consumers,
                     foxburrow::MinimaxH3Pipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_input(latent);
        declare_output({kSlotH3Clip, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(geo_.video_tokens()) * 1024ull;
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, geo_.width, geo_.height}));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto latent = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotH3Clip,
                    pipe->stage_vae_decode(req, geo_, latent), g.device());
    }
private:
    foxburrow::MinimaxH3Pipeline::Geometry geo_;
};

// The vocoder. A SIBLING of the video decode, not a link in a chain — it reads
// the sampler's other output and a different model, so nothing orders them.
class H3AudioDecodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::H3AudioVae});
    }
    H3AudioDecodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                       OutputRef latent, int consumers,
                       foxburrow::MinimaxH3Pipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_input(latent);
        declare_output({kSlotH3Wave, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    bool retriable() const override { return true; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto latent = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotH3Wave,
                    pipe->stage_audio_decode(req, geo_, latent), g.device());
    }
private:
    foxburrow::MinimaxH3Pipeline::Geometry geo_;
};

// NVENC -> MP4 with an AAC soundtrack, and the job's finalize. Only the
// compressed bitstream crosses PCIe; the raw frames never leave VRAM.
class H3EncodeVideoStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    H3EncodeVideoStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                       OutputRef clip, OutputRef wave,
                       foxburrow::MinimaxH3Pipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_input(clip);
        declare_input(wave);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    // Retain decoded clip and audio through a bounded retry of this stage.
    bool retriable() const override { return true; }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        return h3_resource_plans(*this, card, inputs);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // ADMISSION, like every other stage: NVENC allocates outside the torch
        // allocator, so without a reservation here nothing evicts the DiT/VAE
        // still resident from sampling and the session opens against scraps.
        // keep_set() is empty BY DESIGN — the encode needs no model weights.

        auto clip = take_or_cached(bus, 0, g.device());
        auto wave = take_or_cached(bus, 1, g.device());
        JobResult r;
        r.content_type = "video/mp4";
        r.bytes = pipe->stage_encode_video(req, geo_, clip, wave);
        set_job_result(std::move(r));
    }
private:
    foxburrow::MinimaxH3Pipeline::Geometry geo_;
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
MinimaxH3StageDecomposer::decompose(const Job& job, const StageDecomposerCtx& ctx) {
    const auto& g   = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::MinimaxH3, sk, label};
    };

    // Snap ONCE so every cost formula and the run itself see the same legal
    // geometry (canvas /32 under the area cap, frames on the 17k+5 grid).
    const auto geo = MinimaxH3Pipeline::geometry_for(g.params());
    require_encodable(geo.out_width, geo.out_height);

    const auto prepared = std::make_shared<PreparedGenerateModel>(mk(ModelSubkind::Unknown));
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<GenerateHostPrepStage>(
        jid, g.sched_class(), mk(ModelSubkind::Unknown), prepared));
    auto push = [&](std::shared_ptr<Stage> s) {
        s->set_model_identity(prepared);
        const auto preparation = static_cast<int>(stages.size());
        stages.push_back(std::make_shared<GenerateStageStoragePrep>(s, prepared));
        s->require_preparation(OutputRef{preparation, 0});
        stages.push_back(std::move(s));
        return static_cast<int>(stages.size()) - 1;
    };

    // Keyframes (fl2va) and reference pictures (ref2va) are both encoded by the
    // image stage into the conditioning rows the DiT consumes.
    const bool fl2va = !g.params().init_image.empty() || !g.params().end_image.empty()
                    || !g.params().ref_images.empty();

    // A two-pass request's second pass is a second denoise stage: it reads the
    // text and the conditioning rows as the first does, and the first's latents.
    const bool two_pass = MinimaxH3Pipeline::two_pass_for(g.params());
    const int denoises = two_pass ? 2 : 1;

    auto text_stage = std::make_shared<H3TextEncodeStage>(
        jid, "h3_text_encode", g.sched_class(), mk(ModelSubkind::H3Text), denoises);
    const int te = push(text_stage);

    std::optional<OutputRef> cond_ref;
    if (fl2va) {
        const int ie = push(std::make_shared<H3ImageEncodeStage>(
            jid, "h3_image_encode", g.sched_class(),
            mk(ModelSubkind::H3VideoVae), denoises, geo));
        cond_ref = OutputRef{ie, kSlotH3Cond};
    }
    auto dit_stage = std::make_shared<H3DitSampleStage>(
        jid, "h3_dit_sample", g.sched_class(), mk(ModelSubkind::H3Dit),
        OutputRef{te, kSlotH3States}, OutputRef{te, kSlotH3Tags}, cond_ref, 1, geo);
    int dit = push(dit_stage);
    text_stage->set_dit_successor(dit_stage);
    if (two_pass)
        dit = push(std::make_shared<H3DitRefineStage>(
            jid, "h3_dit_sample", g.sched_class(), mk(ModelSubkind::H3Dit),
            OutputRef{te, kSlotH3States}, OutputRef{te, kSlotH3Tags},
            OutputRef{dit, kSlotH3Video}, OutputRef{dit, kSlotH3Audio}, cond_ref, 1, geo));
    const int vae = push(std::make_shared<H3VaeDecodeStage>(
        jid, "h3_vae_decode", g.sched_class(), mk(ModelSubkind::H3VideoVae),
        OutputRef{dit, kSlotH3Video}, 1, geo));
    const int aud = push(std::make_shared<H3AudioDecodeStage>(
        jid, "h3_audio_decode", g.sched_class(), mk(ModelSubkind::H3AudioVae),
        OutputRef{dit, kSlotH3Audio}, 1, geo));
    push(std::make_shared<H3EncodeVideoStage>(
        jid, "h3_encode_video", g.sched_class(), mk(ModelSubkind::H3VideoVae),
        OutputRef{vae, kSlotH3Clip}, OutputRef{aud, kSlotH3Wave}, geo));
    return stages;
}

void register_all_stage_decomposers() {
    auto& reg = StageDecomposerRegistry::instance();
    reg.register_pipeline(std::make_shared<SdxlStageDecomposer>());
    reg.register_pipeline(std::make_shared<ZImageStageDecomposer>());
    reg.register_pipeline(std::make_shared<Flux2StageDecomposer>());
    reg.register_pipeline(std::make_shared<AnimaStageDecomposer>());
    reg.register_pipeline(std::make_shared<MossStageDecomposer>());
    reg.register_pipeline(std::make_shared<LtxStageDecomposer>());
    reg.register_pipeline(std::make_shared<MinimaxH3StageDecomposer>());
}

void sdxl_release_base_context(std::uint64_t attempt_id) {
    // SdxlBaseContextRegistry has internal linkage (anon namespace above)
    // but is visible here in the same TU. release() no-ops on missing ids,
    // so calling this on every terminal path (incl. non-SDXL jobs) is safe.
    SdxlBaseContextRegistry::instance().release(attempt_id);
}

std::shared_ptr<Stage> make_sdxl_load_prep_stage(JobId job, SchedulingClass scheduling,
                                                 ModelRef model) {
    return std::make_shared<SdxlLoadPrepStage>(std::move(job), scheduling, std::move(model),
                                               /*consumers=*/1);
}

std::shared_ptr<Stage> make_generate_host_prep_stage(JobId job, SchedulingClass scheduling,
    ModelRef model, std::shared_ptr<PreparedGenerateModel> prepared) {
    return std::make_shared<GenerateHostPrepStage>(std::move(job), scheduling, std::move(model),
                                                   std::move(prepared));
}

std::shared_ptr<Stage> make_generate_stage_storage_prep(const std::shared_ptr<Stage>& target,
    std::shared_ptr<PreparedGenerateModel> prepared) {
    return std::make_shared<GenerateStageStoragePrep>(target, std::move(prepared));
}

}  // namespace foxburrow
