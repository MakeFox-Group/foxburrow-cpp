#include "foxburrow/stage_decomposers.hpp"

#include "foxburrow/cost_model.hpp"   // vram_coeff coefficient home
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/sdxl_resource_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/image_family_resource_plan.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/image_io.hpp"     // decode_image_bytes (Enhance source stage)
#include "foxburrow/lora_bake.hpp"    // bake_on_gpu (gate the off-GPU CPU bake prep stage)
#include "foxburrow/flux2_pipeline.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/zimage_pipeline.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>

namespace foxburrow {

namespace {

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
    if (req.prepared_sdxl) {
        req.prepared_inpaint = req.prepared_sdxl->image_inputs();
        req.prepared_prompts = req.prepared_sdxl->prompt_inputs();
    }
    if (stage) {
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
    std::size_t expected_vram_cost(const Gpu&) const override { return 0; }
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
        set_model_identity(prepared_);
    }
    StageRole role() const override { return StageRole::Prep; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::size_t expected_vram_cost(const Gpu&) const override { return 0; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&, const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "stage-host-storage";
        plan.complete = true;
        return {std::move(plan)};
    }
    void run(Lane&, StageBus&) override {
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
                default: break;
            }
        }
        auto* dispatcher = dispatcher_for_generate();
        if (!dispatcher) throw std::logic_error("stage host preparation has no dispatcher");
        auto storage = dispatcher->prepare_generate_stage_host(*prepared, components);
        if (target->op_tag().find("esrgan") != std::string::npos) {
            const auto& requested = job->params().hires_upscaler;
            const auto name = requested.empty() || requested == "latent"
                ? std::string("RealESRGAN_x2plus") : requested;
            storage->owners.push_back(global_upscaler_cache().prepare(name));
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
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::size_t expected_vram_cost(const Gpu&) const override { return 0; }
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

std::size_t sdxl_component_storage(const Stage& stage, const Gpu& gpu,
                                   std::initializer_list<ModelSubkind> components) {
    const auto prepared = std::dynamic_pointer_cast<const PreparedSdxlModel>(stage.model_identity());
    if (!prepared) throw std::logic_error("SDXL stage has no prepared model identity");
    std::size_t total = 0;
    for (const auto component : components) {
        const auto bytes = prepared->component_bytes(component, gpu.device());
        if (bytes > SIZE_MAX - total) throw std::overflow_error("SDXL stage weight byte overflow");
        total += bytes;
    }
    return total;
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

constexpr std::size_t kMiB = 1024ull * 1024ull;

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

// ---- VRAM cost formulas (EXPECTATIONS.md §2.2) -----------------------------
//
// `expected_vram_cost` returns a TRUE value derived from the activation
// memory model rather than a constant of convenience. The figures
// below combine: (model weights resident on the card) + (per-pixel
// activation footprint × image area × peak_multiplier).
//
// bytes/pixel calibrations come from prior empirical measurements (see
// memory: project_foxburrow_session_2026_05_19). Once the model is
// resident the GpuLedger's measured `bytes` supersedes our estimate
// (per §2 "real residency must be measured via cudaMemGetInfo delta").

// Placement-GATE coefficients sourced from the ONE coefficient home
// (vram_coeff). These are the capability/advertise gate (steady-state) — the
// scheduler decides "can this card host the job?"; real run-time safety is
// enforced by the ledger reservation + eviction, which use the pessimistic
// *_seed_bpp. Sourcing both from vram_coeff guarantees gate and seed can't
// silently drift into an "advertise a fit the reservation can't honor" gap.
constexpr double kSdxlActivationBytesPerPixel  = vram_coeff::kSdxlUnetGateBpp;
constexpr double kEsrganActivationBytesPerPixel = vram_coeff::kEsrganGateBpp;
constexpr double kZImageActivationBytesPerPixel = vram_coeff::kZImageDitGateBpp;
constexpr double kFlux2ActivationBytesPerPixel  = vram_coeff::kFlux2DitGateBpp;
// Placement-gate activation multiplier. MUST match what the runtime
// actually reserves (pipeline.cpp ensure_vram_for_stage uses the raw
// per-pixel coefficient with NO peak multiplier) and what pixel_limits
// advertises — otherwise the scheduler gate is stricter than reality and
// falsely rejects jobs that fit and that the bot was told to send. The
// transient activation peak above this is absorbed by the caching
// allocator + the OOM-recovery escalation, NOT by inflating the gate.
constexpr double kPeakMultiplier = 1.0;

constexpr std::size_t kEsrganWeightsBytes     = 67ull   * kMiB;   // x4-UltraSharp
// Shared with FamilyTraits::keep_estimate via cost_model.hpp — see the note
// there. Keeping a second copy here is what let the two disagree by 3x.
constexpr std::size_t kZImageQwen3WeightsBytes = vram_coeff::kZImageQwen3WeightsBytes;
constexpr std::size_t kZImageDitWeightsBytes  = 1057ull * kMiB;
constexpr std::size_t kZImageVaeWeightsBytes  = 189ull  * kMiB;
// Flux2 streamed-RESIDENT-PEAK footprints (NOT the full model file size).
//
// Both the Qwen3-8B text encoder and the klein-9b DiT are BLOCK-STREAMED via
// the BlockPrefetcher: only the persistent head/tail params stay resident, plus
// a window of (prefetch_depth + 1) in-flight blocks (default depth 2 -> conc 3).
// The full file is NEVER co-resident, so the placement GATE must size by the
// streamed peak — sizing it by the full ~27/34 GiB file made EVERY card fail
// whole-DAG feasibility and the scheduler returned cold_infeasible for a job
// that actually runs in ~3-4 GiB and has run on a 12 GiB card. The runtime
// ledger now measures the real resident footprint via the content-addressed
// caches (qwen_module_cache() / flux2_dit_cache(), 3c), and the never-OOM runner
// backstop is the real safety net; this gate just has to reflect the true
// streamed peak, not the file size.
//
//   Qwen3-8B fp8-mixed: resident ~1187 MiB x2 (bf16 inflate) + 3 x ~232 MiB x2
//                       per-layer (fp8->bf16) ~= 3766 MiB -> 4000 with margin.
//   klein-9b DiT (bf16): resident ~676 MiB + 3 x ~832 MiB (largest double block)
//                       ~= 3172 MiB -> 3400 with margin.
constexpr std::size_t kFlux2Qwen3StreamPeakBytes = 4000ull * kMiB;  // streamed Qwen3-8B resident peak
constexpr std::size_t kFlux2DitStreamPeakBytes   = 3400ull * kMiB;  // streamed klein-9b DiT resident peak
constexpr std::size_t kFlux2VaeWeightsBytes      = 330ull  * kMiB;

std::size_t activation_bytes_for(int width, int height, double bpp) {
    return static_cast<std::size_t>(
        kPeakMultiplier * bpp *
        static_cast<double>(std::max(0, width)) *
        static_cast<double>(std::max(0, height)));
}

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
    // Per-phase state across the SDXL 5- (base) or 6-stage (hires) DAG:
    //   TextEncodeStage     → encoded (CLIPs run on its GPU; CPU tensors)
    //   InitLatentStage     → pass-through
    //   DenoiseBaseStage    → x_final (UNet runs on its GPU)
    //   VaeDecodeFinalStage → image bytes (VAE runs on its GPU)
    //   FinalizeStage       → PNG encode
    //
    // Hires extension after DenoiseBase produces x_final:
    //   EsrganStage             → upscaled RGB GeneratedImage
    //   VaeEncodeHiresStage     → x_hr_pre_noise (CPU latent)
    //   DenoiseHiresStage       → x_final_hires (CPU latent) + hires dims
    //   VaeDecodeFinalHiresStage→ image bytes (VAE runs on its GPU)
    //   FinalizeStage           → PNG encode
    //
    // encoded may be empty (regional / CLIP-LoRA path); DenoiseBase
    // re-encodes locally as fallback.
    SDXLPipeline::EncodedPrompts encoded;
    torch::Tensor                x_final;     // CPU [1, 4, H/8, W/8]
    int                          width  = 0;
    int                          height = 0;
    bool                         produced = false;
    // Hires intermediates (only populated when hires_upscale > 1).
    foxburrow::GeneratedImage    hires_upscaled;     // after Esrgan
    torch::Tensor                hires_x_pre_noise;  // CPU [1,4,hr_h/8,hr_w/8]
    int                          hires_width  = 0;
    int                          hires_height = 0;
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
    SdxlBakePrepStage(JobId jid, SchedulingClass sc, ModelRef m, int /*consumers*/,
                      std::optional<OutputRef> load_ref = std::nullopt)
        : Stage(jid, "sdxl_bake", sc, std::move(m))
    {
        // Order AFTER the clean-checkpoint load prep (when present) so the cold disk read runs on the
        // cpu_load lane FIRST and this bake's get_or_load(clean) then hits warm — keeping the disk read
        // off the cpu_bake lane. Control-only edge: the warm cache is the handoff, nothing rides the bus.
        if (load_ref) declare_after(*load_ref);
    }
    StageRole role() const override { return StageRole::Prep; }   // off-GPU cpu_bake lane
    std::size_t expected_vram_cost(const Gpu&) const override { return 0; }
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
        if (auto* disp = dispatcher_for_generate())
            disp->bake_loras_for(req, job_id());   // CPU resolve + host-bake; the job HOLDS the baked bag
    }
};

// CPU-only clean-checkpoint disk LOAD, run as a DAG-ROOT prep stage AHEAD of the bake (or text_encode)
// for EVERY SDXL job. Like the bake prep it NEVER touches the GPU: it warms the clean SDXLCheckpoint in
// the host cache so the downstream get_or_load(clean) — in the bake prep, then in text_encode's prepare
// — hits warm. A WARM checkpoint makes this a ~instant cache hit (barely holds the permit); only a COLD
// disk read holds a cpu_load slot. classify_stage routes it to StageRole::Prep, the bounded cpu_load lane.
class SdxlLoadPrepStage : public Stage {
public:
    // This stage IS the load. Nothing is resident to keep yet, and declaring
    // the components here would ask admission to protect bytes that do not
    // exist.
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    SdxlLoadPrepStage(JobId jid, SchedulingClass sc, ModelRef m, int /*consumers*/)
        : Stage(jid, "sdxl_load", sc, std::move(m))
    {
        // No bus output: downstream preps / text_encode order after us via control `after` edges (the warm
        // cache is the real handoff). Roots the DAG — no inputs, no `after`.
    }
    StageRole role() const override { return StageRole::Prep; }   // off-GPU cpu_load lane
    std::size_t expected_vram_cost(const Gpu&) const override { return 0; }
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
        if (auto* disp = dispatcher_for_generate())
            disp->load_checkpoint_for(req, job_id());   // CPU resolve + disk read; the job HOLDS the clean bag
        if (req.prepared_sdxl) req.prepared_sdxl->prepare_image_inputs(*gj, req, dispatcher_for_generate()->clip_tokenizer());
    }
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
    std::size_t expected_vram_cost(const Gpu& gpu) const override {
        return sdxl_component_storage(*this, gpu, {ModelSubkind::SdxlClipL, ModelSubkind::SdxlClipG});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto req = params_copy_for(*generate_job_for(*this), this);
        const auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || !req.prepared_prompts)
            throw std::logic_error("CLIP resource plan preceded CPU preparation");
        return cached_resource_plans(card.uuid() + ":" + req.prepared_sdxl->commitment(), [&] {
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
    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::kCPU; }

    // UNet only. The CLIPs are deliberately NOT kept: text_encode has already
    // run and its output is on the CPU, so a card holding only the CLIP pair
    // saves this stage nothing -- which is exactly the over-credit the
    // label-only warmth scorer used to hand out.
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return sdxl_keep_keys(*this, {SdxlComp::Unet});
    }
    SdxlDenoiseStage(JobId jid, SchedulingClass sc, ModelRef m,
                     OutputRef te_ref, std::optional<OutputRef> latent_ref,
                     int consumers, int width, int height)
        : Stage(jid, latent_ref ? "sdxl_denoise_hires" : "sdxl_denoise_base",
                sc, std::move(m)),
          width_(width), height_(height), hires_(latent_ref.has_value())
    {
        // The supplied vae-encoded latent (from vae_encode_hires) is a real bus data input — its presence
        // is what makes this the hires pass. text_encode is always a control-only `after` edge (denoise
        // reuses ctx->encoded; nothing rides the bus from it). We publish an x_final marker so the
        // downstream vae_decode (a real stage handoff) wakes.
        if (latent_ref) declare_input(*latent_ref);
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
    std::size_t expected_vram_cost(const Gpu& gpu) const override {
        // UNet + activations at this pass's resolution. CLIPs are NOT counted: the denoise reservation
        // keeps only {UNet}, so the CLIPs used by a local re-encode are evicted before the activation peak.
        return sdxl_component_storage(*this, gpu, {ModelSubkind::SdxlUnet})
             + activation_bytes_for(width_, height_,
                                    kSdxlActivationBytesPerPixel);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        if (!inputs().empty())   // consume the supplied-latent marker (vae_encode_hires), hires only
            (void)take_or_cached(bus, 0, torch::kCPU);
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
        try {
        if (hires_) {
            // Hires refine: noise-add + UNet denoise on the SUPPLIED upscaled+encoded latent (x_hr). The
            // ctx x_final/width/height are overwritten with the post-hires result for the final decode.
            auto pd = pipe->hires_denoise_only(ctx->hires_x_pre_noise,
                                               ctx->hires_width, ctx->hires_height, req, pre);
            ctx->x_final = pd.x_final;
            ctx->width   = pd.width;
            ctx->height  = pd.height;
        } else {
            // Base: roll seeded noise + UNet denoise (no decode here — vae_decode is its own stage).
            auto pd = pipe->generate_base_no_decode(req, pre);
            ctx->x_final = pd.x_final;
            ctx->width   = pd.width;
            ctx->height  = pd.height;
        }
        } catch (const NonFiniteConditioning&) {
            // IDENTICAL to SdxlTextEncodeStage's catch, and for the identical
            // reason: the LOCAL encode paths reached from here (regional,
            // advanced-cond, the plain !can_use_pre fallback) use the SAME shared
            // content-keyed CLIP copies, so releasing handles is not enough — the
            // retry would hit the same device copy and reproduce the NaN.
            // unload_clip_* drops the payload-keyed entry; the hook rechecks
            // use_count so a copy another pipeline still holds survives.
            //
            // Done HERE, not inside sdxl_generate_impl, so that function's
            // LoraScope guards and vram_hold have already unwound before
            // card().unload_model() runs the unload hook SYNCHRONOUSLY — that
            // hook takes life_->m, and calling it under the guard is what
            // deadlocked a lane on glucose 2026-08-26 02:24.
            pipe->unload_clip_l();
            pipe->unload_clip_g();
            throw;
        }
        ctx->produced = true;
        bus.publish(id(), kSlotSdxlXFinal,
                    torch::zeros({1}, torch::TensorOptions().device(g.device())),
                    g.device());
    }
private:
    int width_, height_;
    bool hires_;
};

// ONE final-decode stage for both the base decode (non-hires final, or the base->ESRGAN feed inside a
// hires job) AND the hires final decode. Both run the IDENTICAL vae_decode_x_final(ctx->x_final, ...) on
// the context's final latent; only the unique id suffix (a hires job carries BOTH), the output slot, and
// the output dims (which drive the VRAM activation estimate) differ — out_slot/hires default to the base
// decode so its call sites are unchanged. The decode reports VAE_DECODE_TILED at runtime (set_stage_kind)
// when it actually tiled.
std::vector<StageResourcePlan> sdxl_vae_plans_for(const Stage& stage, const Gpu& card,
    int width, int height, bool encode) {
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
    const auto key = card.uuid() + ":" + req.prepared_sdxl->commitment() + ":" +
        std::to_string(width) + ":" + std::to_string(height) + ":" + std::to_string(max_batch) + ":" +
        std::to_string(req.vae_tile_size) + ":" + std::to_string(req.vae_tile_overlap) + ":" +
        std::to_string(workspace) + ":" + std::to_string(at::globalContext().deterministicCuDNN()) + ":" +
        std::to_string(at::globalContext().allowTF32CuDNN());
    return stage.cached_resource_plans(key, [&] {
        return sdxl_vae_resource_plans(*prepared, card, stage.keep_set(card), width, height,
            encode, req.vae_tile_overlap, max_batch, req.vae_tile_size, req);
    });
}

class SdxlVaeDecodeFinalStage : public Stage {
public:
    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::kCPU; }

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
    std::size_t expected_vram_cost(const Gpu& gpu) const override {
        // weights + the activation for THIS decode's output resolution (base OR hires). The old separate
        // hires stage dropped the activation term entirely because it never carried its dims — fixed by
        // passing the hires dims through, so the larger hires decode is no longer footprint-under-counted.
        return sdxl_component_storage(*this, gpu, {ModelSubkind::SdxlVae})
             + activation_bytes_for(width_, height_,
                                    kSdxlActivationBytesPerPixel / 4.0);
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        return sdxl_vae_plans_for(*this, card, width_, height_, false);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        (void)take_or_cached(bus, 0, torch::kCPU);
        auto ctx = SdxlBaseContextRegistry::instance().get(generate_job_for(*this)->attempt_id());
        if (!ctx || !ctx->produced) {
            throw std::runtime_error(
                "sdxl_vae_decode_final: no context for job " + job_id());
        }
        // Run the VAE decode on THIS GPU — possibly different from
        // where TextEncode/Denoise ran. ensure_sdxl_pipeline_for
        // builds a pipeline rooted on this Gpu's device; VAE weights
        // load here lazily. Eviction-aware placement steered the
        // scheduler here precisely because either (a) free room is
        // ample, or (b) evictable headroom makes it the best option.
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto img = pipe->vae_decode_x_final(
            ctx->x_final, ctx->width, ctx->height, req);
        bus.publish(id(), out_slot_, tensor_from_image(img), g.device());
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 16ull * kMiB;                            // CPU decode; negligible
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-tensor-operation";
        plan.complete = true;
        return {std::move(plan)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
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
        bus.publish(id(), kSlotImageBytes, tensor_from_image(img), g.device());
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
    SdxlEsrganStage(JobId jid, SchedulingClass sc, ModelRef m,
                    OutputRef base_ref, int consumers,
                    int width, int height)
        : Stage(jid, "sdxl_esrgan",
                sc, std::move(m)),
          width_(width), height_(height)
    {
        declare_input(base_ref);
        declare_output({kSlotImageBytes, consumers});
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::size_t expected_vram_cost(const Gpu&) const override {
        // ESRGAN tiles to fit: pick_rrdbnet_tile_size adapts the tile to the
        // free VRAM budget and never OOMs, so its activation peak is bounded
        // by ONE tile — NOT the full frame. Costing width×height estimated a
        // 2048²+ hires/Enhance at ~18 GiB and falsely rejected it, even though
        // ESRGAN runs it tiled in a few GiB on any card. Cost a single ~1024²
        // tile (the size the runtime picks when there's room); on tighter
        // cards the runtime tiler simply uses a smaller tile.
        constexpr long long kEsrganTilePx = 1024LL * 1024LL;
        const long long px = std::min<long long>(
            1LL * width_ * height_, kEsrganTilePx);
        return kEsrganWeightsBytes
             + static_cast<std::size_t>(kPeakMultiplier
                   * kEsrganActivationBytesPerPixel
                   * static_cast<double>(px));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = generate_job_for(*this);
        const auto& req = job->params();
        const auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
        if (!prepared) return {};
        auto alternatives = upscaler_resource_plans(prepared_upscaler_for(*this), card,
            {1, 3, req.height, req.width}, prepared->inference_dtype,
            10, std::max(1, req.upscale_tile_batch), 0, true);
        const auto input = tensor_storage_bytes({1, 3, req.height, req.width}, prepared->inference_dtype);
        const auto resized = tensor_storage_bytes({1, 3, height_, width_}, prepared->inference_dtype);
        for (auto& plan : alternatives) {
            // uint8 upload cast/divide/clamp; later bicubic, clamp, scale,
            // round and byte conversion coexist with the RRDB result.
            plan.input_copy_bytes = checked_resource_add(plan.input_copy_bytes, input);
            plan.activation_bytes = checked_resource_add(plan.activation_bytes,
                checked_resource_add(checked_resource_mul(input, 2),
                    checked_resource_add(checked_resource_mul(resized, 4),
                        tensor_storage_bytes({1, 3, height_, width_}, c10::kByte))));
        }
        return alternatives;
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto base_t = take_or_cached(bus, 0, torch::kCPU);
        auto base   = image_from_tensor(base_t);
        auto up     = pipe->generate_hires_pre(base, req);
        // Stash the upscaled image in shared context so downstream
        // hires stages can pull it (VaeEncodeHires consumes it).
        // Still publish a marker tensor so the StageBus dependency
        // chain wakes the next stage.
        auto ctx = SdxlBaseContextRegistry::instance()
                       .get_or_create(generate_job_for(*this));
        ctx->hires_upscaled = up;
        bus.publish(id(), kSlotImageBytes,
                    torch::zeros({1}, torch::TensorOptions().device(g.device())),
                    g.device());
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
    std::size_t expected_vram_cost(const Gpu& gpu) const override {
        // VAE weights + per-pixel activation at hires resolution.
        return sdxl_component_storage(*this, gpu, {ModelSubkind::SdxlVae})
             + activation_bytes_for(width_, height_,
                                    kSdxlActivationBytesPerPixel / 4.0);
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        return sdxl_vae_plans_for(*this, card, width_, height_, true);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        (void)take_or_cached(bus, 0, torch::kCPU);
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_sdxl_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        auto ctx = SdxlBaseContextRegistry::instance()
                       .get_or_create(generate_job_for(*this));
        auto enc = pipe->hires_vae_encode_only(ctx->hires_upscaled, req);
        ctx->hires_x_pre_noise = enc.x_hr_pre_noise;
        ctx->hires_width       = enc.hr_width;
        ctx->hires_height      = enc.hr_height;
        bus.publish(id(), kSlotImageBytes,
                    torch::zeros({1}, torch::TensorOptions().device(g.device())),
                    g.device());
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
    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::kCPU; }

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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Two latents (source + resized) at hires: 4 channels, 2 bytes, /8 grid.
        const std::size_t lat = static_cast<std::size_t>(std::max(0, width_) / 8)
                              * static_cast<std::size_t>(std::max(0, height_) / 8)
                              * 4 * 2;
        return 2 * lat;
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override {
        StageResourcePlan plan;
        plan.representation = "host-latent-resize";
        plan.output_bytes = sizeof(float); // Completion marker; resize itself is on the host.
        plan.complete = true;
        return {std::move(plan)};
    }

    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        (void)take_or_cached(bus, 0, torch::kCPU);
        auto ctx = SdxlBaseContextRegistry::instance().get_or_create(generate_job_for(*this));
        if (!ctx->x_final.defined()) {
            throw std::runtime_error(
                "sdxl_hires_latent: base denoise produced no latent");
        }
        const int64_t H_lat_hr = height_ / 8;
        const int64_t W_lat_hr = width_  / 8;
        // Identical to sdxl_generate_impl's latent branch: bilinear, no corner
        // alignment. Kept on the CPU — ctx->x_final already is, the tensor is a
        // few hundred KiB, and a device round-trip would buy nothing.
        ctx->hires_x_pre_noise = torch::nn::functional::interpolate(
            ctx->x_final,
            torch::nn::functional::InterpolateFuncOptions()
                .size(std::vector<int64_t>{H_lat_hr, W_lat_hr})
                .mode(torch::kBilinear)
                .align_corners(false));
        ctx->hires_width  = width_;
        ctx->hires_height = height_;
        spdlog::info("hires-fix (latent): base latent [{},{}] -> [{},{}] ({}x{} px)",
                     ctx->x_final.size(2), ctx->x_final.size(3),
                     H_lat_hr, W_lat_hr, width_, height_);
        bus.publish(id(), kSlotImageBytes,
                    torch::zeros({1}, torch::TensorOptions().device(g.device())),
                    g.device());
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
                      OutputRef img_ref)
        : Stage(jid, "sdxl_finalize",
                sc, std::move(m))
    {
        declare_input(img_ref);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 16ull * kMiB;
    }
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
};

}  // namespace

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
    // Every SDXL job gets a DAG-root off-GPU LOAD prep (the cold clean-checkpoint disk read on the
    // cpu_load lane). Baked-LoRA jobs additionally get a BAKE prep that depends on the load prep (so its
    // clean read is warm) on the cpu_bake lane. text_encode declares_input on whichever prep is last in
    // the chain → the GPU chain waits for the CPU prep(s), the card stays Idle, the scheduler fills it.
    // Output is byte-identical (the preps only warm the same cache keys the GPU chain looks up).
    // Stages collect into one ordered vector; push() returns each stage's INDEX — its positional identity.
    // Edges reference producer INDICES (admit mints job_id + "#" + index and resolves them). Push order must
    // be topological — every producer before its consumers — which admit lints.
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
    const int load_prep = push(std::make_shared<SdxlLoadPrepStage>(
        jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), /*consumers=*/1));
    const OutputRef load_ref{load_prep, kSlotSdxlLoadReady};
    OutputRef prep_ref = load_ref;   // non-LoRA: text_encode orders after the load prep directly
    // The off-GPU CPU bake prep is emitted ONLY when this host CPU-bakes. On a GPU-bake host the merge
    // runs INLINE on the job's own busy card (prepare_pipeline_for_generate on w->device) — a fast burst
    // that needs no pre-warm ahead of text_encode — so the cpu_bake lane stays entirely free and
    // text_encode orders after the load prep directly.
    if (baked && !foxburrow::bake_on_gpu()) {
        const int prep = push(std::make_shared<SdxlBakePrepStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet), /*consumers=*/1, load_ref));
        prep_ref = OutputRef{prep, kSlotSdxlBakeReady};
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
            OutputRef{te, kSlotSdxlPrompts}, /*latent=*/std::nullopt, /*consumers=*/1, w, h));
        const int vd = push(std::make_shared<SdxlVaeDecodeFinalStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlVae),
            OutputRef{dn, kSlotSdxlXFinal}, /*consumers=*/1, w, h));
        push(std::make_shared<SdxlFinalizeStage>(
            jid, g.sched_class(), mk(ModelSubkind::SdxlUnet),
            OutputRef{vd, kSlotSdxlImage}));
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
            /*consumers=*/1, w, h));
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
        OutputRef{te, kSlotSdxlPrompts}, /*latent=*/std::nullopt, /*consumers=*/1, w, h));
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
            /*consumers=*/1, w, h));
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Qwen3-4B streamed weights + ~200 MiB activations (length-bounded;
        // no per-pixel scaling because text encode is sequence-length
        // bounded, not image-area bounded).
        return kZImageQwen3WeightsBytes + 200ull * kMiB;
    }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // 16 channels × (H/8) × (W/8) × fp32 = ~3 MiB per megapixel.
        // Tiny — bounded to a floor for the allocator overhead.
        const std::size_t latent_bytes =
            static_cast<std::size_t>(16) *
            static_cast<std::size_t>(std::max(1, width_) / 8) *
            static_cast<std::size_t>(std::max(1, height_) / 8) * 4;
        return std::max<std::size_t>(latent_bytes * 2, 16ull * kMiB);
    }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // S3-DiT streamed weights + block-streaming activations
        // (per-pixel coefficient calibrated empirically).
        return kZImageDitWeightsBytes
             + activation_bytes_for(width_, height_,
                                    kZImageActivationBytesPerPixel);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Flux VAE weights + decode activation (~4500 bytes/pixel for
        // the fp32 decode path; tiled when budget tight).
        return kZImageVaeWeightsBytes
             + activation_bytes_for(width_, height_,
                                    kEsrganActivationBytesPerPixel);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 16ull * kMiB;
    }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Qwen3-8B is BLOCK-STREAMED (only embed/norm resident + a window of
        // in-flight layers), so gate by the streamed peak, not the ~27 GiB file.
        return kFlux2Qwen3StreamPeakBytes + 400ull * kMiB;
    }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Flux2 latent: B × (H/16 × W/16) × 128 channels × fp16.
        const std::size_t lat_bytes =
            128ull *
            static_cast<std::size_t>(std::max(1, width_) / 16) *
            static_cast<std::size_t>(std::max(1, height_) / 16) * 2;
        return std::max<std::size_t>(lat_bytes * 2, 16ull * kMiB);
    }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // klein-9b DiT is BLOCK-STREAMED: only the persistent head/tail params
        // plus a (prefetch_depth + 1)-deep window of in-flight blocks are ever
        // co-resident, NOT the whole ~34 GiB file. Gate by the streamed peak so a
        // job that runs in ~3 GiB is not falsely rejected cold_infeasible.
        return kFlux2DitStreamPeakBytes
             + activation_bytes_for(width_, height_,
                                    kFlux2ActivationBytesPerPixel);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Flux2 VAE weights + per-pixel decode activations.
        return kFlux2VaeWeightsBytes
             + activation_bytes_for(width_, height_,
                                    kEsrganActivationBytesPerPixel);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 16ull * kMiB;
    }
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
constexpr int kSlotAnimaXFinal  = 0;   // dit_sample output
constexpr int kSlotAnimaImage   = 0;   // vae_decode output
constexpr int kSlotAnimaBasePix  = 0;  // enhance-source / base-decode pixels [-1,1]
constexpr int kSlotAnimaUpPix    = 0;  // esrgan upscaled pixels [-1,1]
constexpr int kSlotAnimaXHrInit  = 0;  // hires_encode output (re-noised hires latent)
constexpr int kSlotAnimaXFinalHr = 0;  // dit_sample_hires output

constexpr std::size_t kAnimaQwenBytes = 1400ull * kMiB;   // Qwen3-0.6B bf16 + activations
constexpr std::size_t kAnimaDitBytes  = 4400ull * kMiB;   // Anima DiT bf16 (incl. llm_adapter)
constexpr std::size_t kAnimaVaeBytes  =  600ull * kMiB;   // Qwen-Image VAE fp32 + decode scratch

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
    std::size_t expected_vram_cost(const Gpu&) const override {
        return kAnimaQwenBytes;   // sequence-bounded; no per-pixel scaling
    }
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
                         int consumers, int width, int height)
        : Stage(jid, std::move(op), sc, std::move(m)), width_(width), height_(height)
    {
        declare_output({kSlotAnimaInit, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    std::size_t expected_vram_cost(const Gpu&) const override {
        const std::size_t latent_bytes =
            static_cast<std::size_t>(16) *
            static_cast<std::size_t>(std::max(1, width_) / 8) *
            static_cast<std::size_t>(std::max(1, height_) / 8) * 4;
        return std::max<std::size_t>(latent_bytes * 2, 16ull * kMiB);
    }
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
        bus.publish(id(), kSlotAnimaInit, pipe->stage_init_latent(req), g.device());
    }
private:
    int width_, height_;
};

class AnimaDitSampleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::AnimaDit});
    }
    AnimaDitSampleStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                        OutputRef qh,
                        OutputRef t5,
                        OutputRef t5w,
                        OutputRef init_latent, int consumers, int width, int height)
        : Stage(jid, std::move(op), sc, std::move(m)), width_(width), height_(height)
    {
        declare_input(qh);

        declare_input(t5);

        declare_input(t5w);

        declare_input(init_latent);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Whole resident stack is live during sampling (qwen hidden held for CFG,
        // DiT resident, VAE loads next); plus modest per-pixel activations.
        return kAnimaQwenBytes + kAnimaDitBytes + kAnimaVaeBytes
             + activation_bytes_for(width_, height_, vram_coeff::kAnimaDitGateBpp);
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
        auto* pipe = ensure_anima_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        foxburrow::AnimaPipeline::TextCond cond;
        cond.qh  = take_or_cached(bus, 0, g.device());

        cond.t5  = take_or_cached(bus, 1, g.device());

        cond.t5w = take_or_cached(bus, 2, g.device());

        auto x_init  = take_or_cached(bus, 3, g.device());
        auto x_final = pipe->stage_dit_sample(req, cond, x_init);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // The Wan/Qwen VAE decode is NOT tiled (full-frame decoder->forward), so the activation
        // scales with the frame: the decoder tail is ~1.2 GB at a 1024² image (~1150 B/px). 2048
        // B/px (~1.8× that, generous margin) is realistic; the old 4500 B/px estimated ~18 GB at
        // 2048² and false-rejected (cold_infeasible) a decode that actually peaks near ~5 GB. The
        // gate over-reserves at every size (gate > real), and run_dit_sampler's ensure_stage_vram
        // + the never-OOM runner backstop catch any surprise, so this can't drive a hard OOM.
        return kAnimaVaeBytes + activation_bytes_for(width_, height_, 2048.0);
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
    std::size_t expected_vram_cost(const Gpu&) const override { return 16ull * kMiB; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>& inputs) const override {
        return {image_pack_resource_plan(inputs, 2)};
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
    std::size_t expected_vram_cost(const Gpu&) const override { return 16ull * kMiB; }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        constexpr long long kTilePx = 1024LL * 1024LL;
        const long long px = std::min<long long>(
            1LL * std::max(1, hr_w_) * std::max(1, hr_h_), kTilePx);
        return 512ull * kMiB   // RRDBNet weights + cuDNN scratch (kept resident by token)
             + static_cast<std::size_t>(64.0 * static_cast<double>(px));  // ~one-tile activation
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 1 || !inputs.front().defined()) return {};
        auto alternatives = upscaler_resource_plans(prepared_upscaler_for(*this), card,
            inputs.front().sizes().vec(), c10::kFloat, 10, 1, 0, false);
        const auto input = tensor_storage_bytes(inputs.front().sizes().vec(), c10::kFloat);
        const auto resized = tensor_storage_bytes({1, 3, hr_h_, hr_w_}, c10::kFloat);
        for (auto& plan : alternatives) {
            plan.activation_bytes = checked_resource_add(plan.activation_bytes,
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        return kAnimaVaeBytes + activation_bytes_for(hr_w_, hr_h_, 4500.0 / 4.0);
    }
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
                             OutputRef x_hr_init, int consumers, int hr_width, int hr_height)
        : Stage(jid, std::move(op), sc, std::move(m)), hr_w_(hr_width), hr_h_(hr_height)
    {
        declare_input(qh);

        declare_input(t5);

        declare_input(t5w);

        declare_input(x_hr_init);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Resident-during-denoise working set = DiT + VAE (the VAE is kept warm for the very
        // next stage, the final decode). The Qwen MODEL is NOT counted: it's used only in
        // text_encode, and run_dit_sampler drops it from the keep-set so the allocator evicts it
        // IFF the big-latent activation needs the room (base gens keep it warm — no reload). The
        // full ~6.4 GB stack (as the base stage counts for its fast small DAG) made 2048² hires
        // fail whole-DAG feasibility (cold_infeasible) on a 15 GB card after its ~1.4 GB pinned
        // tagger — the "size by the real working set, not the whole pipeline" rule the Flux2
        // stream-peak gate follows.
        return kAnimaDitBytes + kAnimaVaeBytes
             + activation_bytes_for(hr_w_, hr_h_, vram_coeff::kAnimaDitGateBpp);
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
        auto x_final = pipe->stage_dit_sample_hires(req, cond, x_hr_init);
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
    std::size_t expected_vram_cost(const Gpu&) const override { return kAnimaVaeBytes; }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        const std::size_t latent_bytes =
            static_cast<std::size_t>(16) *
            static_cast<std::size_t>(std::max(1, hr_w_) / 8) *
            static_cast<std::size_t>(std::max(1, hr_h_) / 8) * 4;
        return std::max<std::size_t>(latent_bytes * 4, 16ull * kMiB);
    }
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
            jid, "anima_init_latent", g.sched_class(), mk(ModelSubkind::AnimaDit), /*consumers=*/1, w, h));
        const int dit = push(std::make_shared<AnimaDitSampleStage>(
            jid, "anima_dit_sample", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
            OutputRef{te, kSlotAnimaQh},
            OutputRef{te, kSlotAnimaT5},
            OutputRef{te, kSlotAnimaT5w},
            OutputRef{il, kSlotAnimaInit}, /*consumers=*/1, w, h));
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
                jid, "anima_init_latent", g.sched_class(), mk(ModelSubkind::AnimaDit), /*consumers=*/1, w, h));
            const int dit = push(std::make_shared<AnimaDitSampleStage>(
                jid, "anima_dit_sample", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
                OutputRef{te, kSlotAnimaQh},
                OutputRef{te, kSlotAnimaT5},
                OutputRef{te, kSlotAnimaT5w},
                OutputRef{il, kSlotAnimaInit}, /*consumers=*/1, w, h));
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
                jid, "anima_init_latent", g.sched_class(), mk(ModelSubkind::AnimaDit), /*consumers=*/1, w, h));
            base_lat = push(std::make_shared<AnimaDitSampleStage>(
                jid, "anima_dit_sample", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
                OutputRef{te, kSlotAnimaQh},
                OutputRef{te, kSlotAnimaT5},
                OutputRef{te, kSlotAnimaT5w},
                OutputRef{il, kSlotAnimaInit}, /*consumers=*/1, w, h));
            base_lat_slot = kSlotAnimaXFinal;
        }
        hr_init = push(std::make_shared<AnimaHiresLatentStage>(
            jid, "anima_hires_latent", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
            OutputRef{base_lat, base_lat_slot}, /*consumers=*/1, hr_w, hr_h));
    }

    // Shared hires tail: hires denoise (reads text cond + x_hr_init) → decode → finalize.
    const int dh = push(std::make_shared<AnimaDitSampleHiresStage>(
        jid, "anima_dit_sample_hires", g.sched_class(), mk_dit(ModelSubkind::AnimaDit),
        OutputRef{te, kSlotAnimaQh},
        OutputRef{te, kSlotAnimaT5},
        OutputRef{te, kSlotAnimaT5w},
        OutputRef{hr_init, kSlotAnimaXHrInit}, /*consumers=*/1, hr_w, hr_h));
    const int fvae = push(std::make_shared<AnimaVaeDecodeStage>(
        jid, "anima_vae_decode", g.sched_class(), mk(ModelSubkind::AnimaVae),
        OutputRef{dh, kSlotAnimaXFinalHr}, /*consumers=*/1, hr_w, hr_h));
    push(std::make_shared<AnimaFinalizeStage>(
        jid, "anima_finalize", g.sched_class(), mk(ModelSubkind::AnimaDit),
        OutputRef{fvae, kSlotAnimaImage}));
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

// ---- LTX cost helpers ------------------------------------------------------

// The decoded clip, [t,3,H,W] at 4 B/px (fp32 after the TAE's [0,1] clamp).
std::size_t ltx_clip_bytes(const foxburrow::LtxPipeline::Geometry& g) {
    return static_cast<std::size_t>(g.frames)
         * static_cast<std::size_t>(g.width)
         * static_cast<std::size_t>(g.height) * 3ull * 4ull;
}

// Denoise activation, calibrated against measured peaks (total minus the
// 13.87 GiB resident DiT):
//   1320 tokens (704x480x25f)  peak 14.33 GiB => ~0.46 GiB
//   5280 tokens (1280x704x25f) peak 14.99 GiB => ~1.12 GiB
// ~200 KiB per token, linear: attention runs through a flash kernel and never
// materialises the L x L score matrix, so a quadratic term here is wrong AND
// refuses 720p outright.
//
// This estimate feeds the ACCEPT GATE, so over-quoting is not free caution — at
// 720p the DiT genuinely needs ~15.0 GiB of a 15.36 GiB fence, and an earlier
// 297 KiB/token + 256 MiB floor put the quote at ~16 GiB and returned
// cold_infeasible for work that runs fine.
std::size_t ltx_dit_activation_bytes(const foxburrow::LtxPipeline::Geometry& g) {
    return static_cast<std::size_t>(g.tokens()) * 200ull * 1024ull
         + 64ull * kMiB;
}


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

// Gemma 3 12B -> the 49-state aggregation -> [1,1024,4096].
class LtxTextEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::LtxGemma});
    }
    LtxTextEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotLtxCtx, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    // RETRIABLE, and the absence of this override was costing whole jobs.
    //
    // The runner's OOM backstop already frees exactly the right memory here —
    // on lactose it logs "hard-evicted (1385 MiB freed)", the idle LTX-VAE that
    // this stage does not use — and then throws the job away anyway with
    // "NOT retrying in place (retriable=false)". The eviction that would have
    // let the stage succeed happens, and is then wasted, and the job bounces to
    // another burrow with error_class=capacity.
    //
    // Nothing here is consumed. This is a Head with NO declared input: run()
    // never calls bus.take(), it reads the job's own request and calls
    // bus.publish() as its last statement, so an OOM inside the encode leaves
    // nothing published and nothing taken. The retriable() contract's
    // requirement — inputs via take_or_cached — is vacuous for a stage with no
    // inputs. LtxConnectStage, which DOES consume an input, has been marked
    // retriable all along; this one was simply missed.
    bool retriable() const override { return true; }
    std::size_t expected_vram_cost(const Gpu& g) const override {
        // Device-aware: the installed Gemma build costs a different amount on a
        // Blackwell card (NVFP4 stays packed) than on Ada (dequantised to BF16).
        // The old flat kLtxGemmaBytes over-declared the packed case by ~2 GiB,
        // which put this stage over the whole 12 GiB card and made every LTX DAG
        // cold_infeasible there.
        return foxburrow::ltx_gemma_resident_bytes(g.device()) + vram_coeff::kLtxTextActBytes;
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_ltx_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // Pin the Gemma encoder for the duration — see LtxDitSampleStage::run
        // for why set_stage_keep alone leaves these weights evictable mid-use.
        // SACRIFICIAL: every warm LTX row but Gemma (the previous job's
        // connectors/tae/DiT — the torch this rung replaces would drop them
        // after killing peers). See LtxDitSampleStage for the class. Handles
        // dropped FIRST (drop_handles_except): a handle is an adopted holder
        // the store's unload hook declines on, so a sacrifice named while
        // this pipeline still holds it is a torch with extra steps.
        pipe->drop_handles_except({"ltx_gemma"});
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "ltx", "text_encode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0,
            foxburrow::ltx_sacrificial_for_stage(g.cuda_index(), {"ltx_gemma"}));
        bus.publish(id(), kSlotLtxCtx, pipe->stage_text_encode(req), g.device());
    }
};

// video_embeddings_connector. Its OWN stage, not a tail of the text encode:
// it is a distinct 1.9 GiB component, so splitting it lets the ledger drop
// Gemma's 10.9 GiB before the 13.5 GiB DiT loads. It is timestep-independent,
// so it runs exactly once per job rather than once per step.
class LtxConnectStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::LtxConnector});
    }
    LtxConnectStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                    OutputRef ctx, int consumers)
        : Stage(jid, std::move(op), sc, std::move(m))
    {
        declare_input(ctx);
        declare_output({kSlotLtxCtx, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    bool retriable() const override { return true; }
    std::size_t expected_vram_cost(const Gpu&) const override {
        // Gemma is NOT counted: it ran in the previous stage and is expected to
        // be evicted here. Only its output, already on the bus, is needed.
        return vram_coeff::kLtxConnBytes + vram_coeff::kLtxAudioConnBytes +
               vram_coeff::kLtxTextActBytes;
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_ltx_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // SACRIFICIAL: everything but the two connectors this stage forwards
        // through. The lactose 05:57:37 torch was THIS reserve hot-vetoing
        // the job's own just-finished Gemma (8845 MiB, idle 4.4 s) and the
        // tae image_encode had just used (1385 MiB) — 10230 MiB "reachable
        // only by the torch" for a 1604 MiB shortfall, on a card where the
        // torch then dropped exactly those two rows with 0 peers killed.
        pipe->drop_handles_except({"ltx_connector", "ltx_audio_connector"});
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "ltx", "connect", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0,
            foxburrow::ltx_sacrificial_for_stage(
                g.cuda_index(), {"ltx_connector", "ltx_audio_connector"}));
        auto ctx = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotLtxCtx, pipe->stage_connect(req, ctx), g.device());
    }
};

// I2V ONLY. TAE-encodes the reference image into the single clean conditioning
// latent frame. An INDEPENDENT DAG root: it needs nothing from the text encode
// and runs in PARALLEL with it — and, being TAE-resident (0.1 GiB) rather than
// Gemma-resident (10.9), happily on a DIFFERENT card.
class LtxImageEncodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::LtxTae});
    }
    LtxImageEncodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                        int consumers, foxburrow::LtxPipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_output({kSlotLtxCond, consumers});
    }
    StageRole role() const override { return StageRole::Head; }
    bool retriable() const override { return true; }
    std::size_t expected_vram_cost(const Gpu&) const override {
        // ONE pixel frame through the encoder — scales with image AREA alone,
        // unlike every other LTX stage, which scale with area x frames.
        return vram_coeff::kLtxTaeBytes
             + static_cast<std::size_t>(geo_.width) * static_cast<std::size_t>(geo_.height) * 64ull;
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_ltx_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // SACRIFICIAL: everything but the tae. Gemma may be mid-text_encode
        // on a sibling lane (the two roots run in parallel) — its stage pin
        // and the store's handout count make that unload DECLINE; a Gemma
        // that is merely warm costs a restore the torch would force anyway.
        pipe->drop_handles_except({"ltx_tae"});
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "ltx", "image_encode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0,
            foxburrow::ltx_sacrificial_for_stage(g.cuda_index(), {"ltx_tae"}));
        bus.publish(id(), kSlotLtxCond, pipe->stage_image_encode(req, geo_), g.device());
    }
private:
    foxburrow::LtxPipeline::Geometry geo_;
};

// The denoise loop — the pixel-bound stage the per-card ceiling is really
// gating on.
class LtxDitSampleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::LtxDit});
    }
    LtxDitSampleStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                      OutputRef ctx, std::optional<OutputRef> cond, int consumers,
                      foxburrow::LtxPipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo),
          has_cond_(cond.has_value())
    {
        declare_input(ctx);
        if (cond) declare_input(*cond);          // input 1, I2V only
        declare_output({kSlotLtxLatent, consumers});
    }
    StageRole role() const override { return StageRole::Denoise; }
    // Takes its input via take_or_cached, so the runner can hard-evict and
    // re-run THIS stage rather than failing the job and redoing an 11 GiB
    // text encode to rebuild the context.
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(geo_.tokens()) * 1024ull;
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, geo_.width, geo_.height}));
    }
    std::size_t expected_vram_cost(const Gpu& g) const override {
        // COST WHAT THIS CARD WILL ACTUALLY DO, not the cheapest thing the DiT
        // is capable of.
        //
        // load_dit() prefers a RESIDENT load and streams only when the blocks do
        // not fit; this signature has always taken the Gpu and always ignored
        // it, so every card was costed as if it were streaming. On a 32 GiB card
        // that under-declares by 10x (1 GiB declared, 10011 MiB measured), and
        // the co-residency gate then admitted four concurrent LTX jobs onto a
        // card that holds two — 37984.7 MiB "resident" on 31855 MiB of silicon,
        // followed by the OOM cascade and the evict/reload thrash.
        //
        // Mirror the loader's own rule against the card's BUDGET (its steady
        // ceiling) rather than available_bytes(): admission is asking "will this
        // card run it this way once it has room", which is the same question
        // stage_feasible_at_D asks, and available_bytes() at accept time is a
        // transient that would flap the declared cost job to job.
        const std::size_t act = ltx_dit_activation_bytes(geo_);
        const std::size_t resident_total = vram_coeff::kLtxDitResidentBytes + act;
        const std::size_t budget = g.arena_total_vram();
        if (budget == 0 || resident_total <= budget) return resident_total;
        // Too small to hold the blocks — it really will stream, and declaring
        // the resident figure here would make every LTX DAG cold_infeasible on a
        // 16 GiB card, which is the regression kLtxDitBytes exists to avoid.
        return vram_coeff::kLtxDitBytes + act;
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_ltx_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // PIN THE DiT WE ARE ABOUT TO SAMPLE THROUGH.
        //
        // set_stage_keep only TELLS THE PIPELINE what the keep set is; it takes
        // no pin, so residency still reported these weights as evictable while
        // the forward was reading them. The evictable lister offers anything
        // unpinned, plan_reclaim sorts victims LARGEST FIRST, and the LTX DiT at
        // 10,826 MiB is the largest thing on the card -- so a concurrent
        // allocation reclaimed the very weights this stage was sampling through.
        //
        // MEASURED on Glucose (job 31122967, six consecutive failures): ltx_dit
        // loaded NINETEEN times in seven minutes, `reclaimed for 2092 MiB: 1
        // tenant(s) evicted, 10827 MiB of slot span returned` -- that 10,827 MiB
        // is the DiT being thrown out mid-stage -- then OOM at 17.7 GiB of live
        // activations with the card thrashing reload against sample.
        //
        // Every other family already does this (Anima at four sites, Flux2 via
        // reserve_for_stage). LTX and H3 pinned ONLY in encode_video, where the
        // keep set is deliberately EMPTY, so the one place a pin was taken was
        // the one place it could not matter.
        // SACRIFICIAL SET (the 04:09-04:26 glucose torch class): this job's
        // own just-used, store-warm components — gemma, connectors, tae,
        // upsampler. On a tight card the dit_sample reserve used to find
        // them hot-vetoed (idle < 5 s, because THIS job just used them),
        // count 14 GiB as reachable only by the torch, and torch — 5 of
        // that hour's 6 torches, each dropping exactly these rows with 0
        // peers killed. Unlike H3 (which releases before the reserve,
        // 9360f75), LTX keeps them store-warm ON PURPOSE (tae is reused at
        // this very job's decode, gemma by the next job), so instead of
        // releasing them the stage NAMES them: reserve_stage_run's
        // self-sacrifice rung evicts them only when the alternative was the
        // torch, after the torch's own lane-stream drain. Roomy cards keep
        // full warmth; other jobs' reserves still hot-veto them. Every LTX
        // stage now passes its own set (all warm "ltx" rows but the subkinds
        // it uses) — lactose 05:57:37 showed the connect reserve torching on
        // the same shape one stage earlier, then this one hitting the torch
        // cooldown because its own connectors (idle 0.0 s) sat inside the
        // rung's since-removed 1 s idle floor.
        pipe->drop_handles_except({"ltx_dit"});
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "ltx", "dit_sample", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0,
            foxburrow::ltx_sacrificial_for_stage(g.cuda_index(), {"ltx_dit"}));
        auto ctx  = take_or_cached(bus, 0, g.device());
        auto cond = has_cond_ ? take_or_cached(bus, 1, g.device()) : torch::Tensor();
        bus.publish(id(), kSlotLtxLatent,
                    pipe->stage_dit_sample(req, geo_, ctx, cond), g.device());
    }
private:
    foxburrow::LtxPipeline::Geometry geo_;
    bool has_cond_ = false;
};

class LtxVaeDecodeStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return ref_keep_keys(model_ref(), {foxburrow::ModelSubkind::LtxTae});
    }
    LtxVaeDecodeStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                      OutputRef latent, int consumers,
                      foxburrow::LtxPipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_input(latent);
        declare_output({kSlotLtxClip, consumers});
    }
    StageRole role() const override { return StageRole::TailDrain; }
    bool retriable() const override { return true; }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(geo_.tokens()) * 1024ull;
    }
    std::size_t footprint_edge() const override {
        return static_cast<std::size_t>(std::max({0, geo_.width, geo_.height}));
    }
    std::size_t expected_vram_cost(const Gpu& g) const override {
        const std::size_t untiled = vram_coeff::kLtxTaeBytes + ltx_clip_bytes(geo_) * 3;
        // COST WHAT THE STAGE WILL DO, NOT ITS UPPER BOUND.
        //
        // This declared the UNTILED decode unconditionally — up to 49 GiB on the
        // largest clips. But the stage TILES when untiled does not fit, so that
        // figure is a bound the job never actually demands in one piece, and
        // admission is the wrong place to pay for it.
        //
        // It is the max over a job's stages, so it became the job's whole PEAK:
        // one video committed `activations 12.3 + weights 24.0 = 36.2 GiB` on a
        // 31.1 GiB card. The empty-card guard let it in, and then every later
        // job was refused against a commitment larger than the card — so a
        // 2-lane LTX burrow ran STRICTLY SEQUENTIALLY, one video at a time,
        // with the second lane permanently idle.
        //
        // Cap at what this card can actually give the decode: past that it
        // tiles, and the tiled working set is bounded by the tile, not the clip.
        const std::size_t ceiling = g.arena_total_vram();
        if (ceiling == 0 || untiled <= ceiling) return untiled;
        // Tiled: the TAE plus a bounded per-tile working set. Two thirds of the
        // card is a deliberate over-estimate of the tile peak — admission should
        // still be conservative, just not by a factor the card cannot express.
        return std::min(untiled, vram_coeff::kLtxTaeBytes + (ceiling / 3) * 2);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_ltx_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // The decode's own VAE/TAE, pinned. This stage asks for ~10 GiB of
        // contiguous activation on the untiled path, so it is the LAST place
        // that should be racing an eviction of the weights it decodes with.
        // SACRIFICIAL: everything but the tae — the DiT this job just sampled
        // through (idle ~0 s, hot-vetoed) is the row the untiled decode
        // needs gone, and stage_vae_decode's own comment already says the
        // DiT/connectors/encoder are all done with this job. The DiT HANDLE
        // is still held here (stage_dit_sample keeps dit_; load_tae drops it
        // only inside the stage, after this reserve), and a held handle makes
        // the unload hook decline — so drop it first, exactly what load_tae's
        // first line does moments later.
        pipe->drop_handles_except({"ltx_tae"});
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "ltx", "vae_decode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0,
            foxburrow::ltx_sacrificial_for_stage(g.cuda_index(), {"ltx_tae"}));
        auto latent = take_or_cached(bus, 0, g.device());
        bus.publish(id(), kSlotLtxClip,
                    pipe->stage_vae_decode(req, geo_, latent), g.device());
    }
private:
    foxburrow::LtxPipeline::Geometry geo_;
};

// NVENC -> MP4, and the job's finalize. Only the compressed bitstream crosses
// PCIe, never the raw frames.
class LtxEncodeVideoStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    LtxEncodeVideoStage(JobId jid, OpTag op, SchedulingClass sc, ModelRef m,
                        OutputRef clip, foxburrow::LtxPipeline::Geometry geo)
        : Stage(jid, std::move(op), sc, std::move(m)), geo_(geo)
    {
        declare_input(clip);
    }
    StageRole role() const override { return StageRole::TailDrain; }
    // OOM-retriable: the session's driver-side surfaces can fail to fit the
    // foreign region (measured: InitializeEncoder status 10 at 12 MiB
    // driver-free), and the backstop's hard-evict + emptyCache returns
    // stock-held segments to the DRIVER — exactly the pool NVENC draws from —
    // so the in-place retry genuinely succeeds. Inputs via take_or_cached so
    // the re-run reuses the decoded frames instead of re-taking a consumed
    // bus slot.
    bool retriable() const override { return true; }
    std::size_t expected_vram_cost(const Gpu& gpu) const override {
        // NVENC ALLOCATES OUTSIDE THE TORCH CACHING ALLOCATOR, so none of this is
        // visible to the ledger unless the stage declares it. The old figure was
        // 3 B/px -- one RGB frame -- which ignored everything the session itself
        // needs: the NV12 input surface (1.5 B/px), the decoded-picture buffer
        // (several reference frames), and the driver-side session working set.
        //
        // Measured symptom of under-declaring: a 5090 sat at 30568/32607 MiB with
        // the DiT+VAE resident and NvEncOpenEncodeSessionEx returned
        // NV_ENC_ERR_UNSUPPORTED_DEVICE (2) -- which reads like "this GPU cannot
        // encode" and actually means "could not stand up the session here".
        //
        // 16 B/px ~= NV12 input + an 8-frame DPB, plus a flat session floor.
        // Deliberately generous: over-declaring costs one eviction, under-declaring
        // costs the whole job after minutes of sampling.
        constexpr std::size_t kNvencBppFloor = 16ull;
        // MEASURED (2026-08-10, sucrose, 2,837 encode windows / 2.7 h prod
        // video, §5.1 amendment): driver-side session cost at ~0.8 MP is
        // bounded <= 20 MiB — the old 320 MiB floor was ~16x over and cost
        // a needless eviction per encode. 32 MiB keeps a 60%% margin over
        // the measurement; the per-pixel term above carries the
        // frame-size-scaled share (DPB grows with resolution).
        constexpr std::size_t kNvencSessionFloor = 32ull * 1024 * 1024;
        return ltx_clip_bytes(geo_)
             + static_cast<std::size_t>(geo_.width) * static_cast<std::size_t>(geo_.height)
               * kNvencBppFloor
             + kNvencSessionFloor
             + video_encoder_surface_bytes(geo_.width, geo_.height, gpu.cuda_index());
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_ltx_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // ADMISSION, like every other stage. NVENC allocates outside the torch
        // allocator, so if this stage does not reserve, nothing ever evicts the
        // DiT/VAE still resident from sampling and the session opens against
        // whatever scraps are left. keep_set() is empty here BY DESIGN -- the
        // encode needs no model weights, so eviction is free to drop all of them.
        // SACRIFICIAL: every warm LTX row — the encode needs no weights, so
        // the same "all of them" the empty keep set already offers cold.
        pipe->drop_handles_except({});
        TenancyPins enc_hold = reserve_stage_run(
            g.device(), "ltx", "encode_video", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0,
            foxburrow::ltx_sacrificial_for_stage(g.cuda_index(), {}));

        auto clip = take_or_cached(bus, 0, g.device());
        JobResult r;
        r.content_type = "video/mp4";
        r.bytes = pipe->stage_encode_video(req, geo_, clip);
        set_job_result(std::move(r));
    }
private:
    foxburrow::LtxPipeline::Geometry geo_;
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

// Bytes the decoded clip occupies as fp32 RGB.
std::size_t h3_clip_bytes(const foxburrow::MinimaxH3Pipeline::Geometry& g) {
    return static_cast<std::size_t>(g.frames) * static_cast<std::size_t>(g.width) *
           static_cast<std::size_t>(g.height) * 3ull * 4ull;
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
    std::size_t expected_vram_cost(const Gpu& g) const override {
        // The override travels on the request, so the cost has to be asked for
        // the encoder THIS job named -- see h3_text_resident_bytes.
        // Look the job up directly: generate_job_for THROWS when the parent has
        // left the queue, and a cost query must not throw into the scheduler.
        auto gj = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(id()));
        return foxburrow::h3_text_resident_bytes(
            g.device(), gj ? params_copy_for(*gj, this).text_encoder_override : std::string());
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        // The H3 text encoder is 14,956 MiB — the single largest resident the
        // fleet holds, and therefore reclaim's first choice every time it is
        // left unpinned. See LtxDitSampleStage::run.
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "h3", "text_encode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0);
        auto out = pipe->stage_text_encode(req);
        bus.publish(id(), kSlotH3States, out.states, g.device());
        bus.publish(id(), kSlotH3Tags,   out.tags,   g.device());
    }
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // One or two still frames through the encoder: scales with AREA alone,
        // unlike every other H3 stage, which scale with area x frames.
        return vram_coeff::kH3VideoVaeBytes
             + static_cast<std::size_t>(geo_.width) *
               static_cast<std::size_t>(geo_.height) * 96ull;
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "h3", "image_encode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0);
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
    std::size_t expected_vram_cost(const Gpu& g) const override {
        // COST WHAT THIS CARD WILL ACTUALLY DO. The DiT stays PACKED at ~4 bits
        // only where there are fp4 tensor cores; elsewhere it dequantises on
        // load, which COSTS four times the VRAM rather than saving any.
        const bool fp4 = foxburrow::nvfp4::has_nvfp4_tensorcores(g.device());
        // THE CHECKPOINT THIS JOB NAMED, not a constant picked from silicon.
        //
        // kH3DitBytesNvfp4 describes the ~11.7 GiB quantised builds. The bf16 HQ
        // checkpoint is 37.5 GiB -- 3.2x larger -- and choosing between the two
        // constants on `has_nvfp4_tensorcores` asks about the CARD when the
        // question is about the FILE. On a 5090 (fp4-capable) a bf16 job was
        // costed at 12200 MiB, which then passed can_ever_fit and reserved the
        // resident price for a job that was always going to stream: measured
        // `stage reserve (h3/dit_sample): need=23093 MiB ... available=16374`,
        // and the job died on an OOM it did not have to hit.
        //
        // MEASURED FROM THE FILE, both the resident form and the streamed one.
        // The header gives the whole checkpoint and the per-block share, which
        // is all the streamed footprint is: everything that is not a block,
        // plus the two blocks a minimum window holds.
        std::size_t resident_w = 0, streamed_w = 0;
        {
            struct Sizes { std::size_t resident, streamed; };
            static std::mutex mu;
            static std::unordered_map<std::string, Sizes> cache;
            const std::string& label = model_ref().label;
            bool have = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (auto it = cache.find(label); it != cache.end()) {
                    resident_w = it->second.resident;
                    streamed_w = it->second.streamed;
                    have = true;
                }
            }
            if (!have) {
                try {
                    const auto p = foxburrow::h3_dir() / (label + ".safetensors");
                    auto h = foxburrow::SafetensorsFile::open_header(p);
                    const std::size_t file_b   = h->sum_bytes_with_prefix("");
                    const std::size_t blocks_b = h->sum_bytes_with_prefix("blocks.");
                    const int layers =
                        foxburrow::MinimaxH3DiTImpl::config_from_file(*h).num_layers;
                    const std::size_t per_block =
                        blocks_b / static_cast<std::size_t>(std::max(1, layers));
                    resident_w = file_b;
                    streamed_w = (file_b > blocks_b ? file_b - blocks_b : 0)
                               + per_block * 2;   // in-use + in-flight
                } catch (const std::exception&) {
                    resident_w = 0; streamed_w = 0;
                }
                std::lock_guard<std::mutex> lk(mu);
                cache[label] = {resident_w, streamed_w};
            }
        }
        if (resident_w == 0) {
            // Header unreadable: fall back to the family constants rather than
            // guessing zero, which would read as "free".
            resident_w = fp4 ? vram_coeff::kH3DitBytesNvfp4
                             : vram_coeff::kH3DitBytesDequant;
            streamed_w = resident_w;
        }
        // No dequantisation factor: an NVFP4 checkpoint on a card without fp4
        // cores is refused by the loader, so the bytes that load are the bytes
        // in the file (same rule as h3_measured_keep_bytes and load_dit).
        std::size_t weights = resident_w;
        // Attention over the packed sequence dominates, and the pack is one
        // sequence: text + 2*audio_t + video_tokens rows at hidden 5376.
        const std::size_t rows = static_cast<std::size_t>(geo_.video_tokens())
                               + static_cast<std::size_t>(geo_.audio_t) * 2ull + 2048ull;
        const std::size_t act = rows * 5376ull * 2ull * 24ull;
        // A DiT THAT CANNOT BE RESIDENT DOES NOT COST THE RESIDENT PRICE.
        //
        // Both constants above are whole-checkpoint footprints. When the
        // resident form does not fit the card, the pipeline streams the blocks
        // (minimax_h3_pipeline.cpp: stream_component), and what stays on the
        // card is the residue plus a two-block window -- about 3.2 GiB, not
        // 12.2 or 48.8. Costing the resident price anyway made this a gate on
        // a configuration the job was never going to use: a 12 GiB card was
        // refused at placement (12200 > 10496 ceiling) for a five-frame clip
        // that streams comfortably in ~2.1 GiB plus activation.
        //
        // Asked of the card, not assumed: if the resident form fits, that is
        // what will run and that is what is charged.
        if (!g.can_ever_fit(weights + act))
            weights = streamed_w;
        return weights + act;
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
        pipe->release_for_dit_sample();
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "h3", "dit_sample", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0);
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
    std::size_t expected_vram_cost(const Gpu& g) const override {
        // COST WHAT THE STAGE WILL DO, NOT ITS UPPER BOUND. The ViT decoder runs
        // in overlapping temporal WINDOWS, so its working set is bounded by the
        // window rather than by the clip; only the output buffer scales with the
        // whole thing. Declaring the untiled peak here would make it the job's
        // whole admission cost and serialise a multi-lane card for nothing.
        const std::size_t window = vram_coeff::kH3VideoVaeBytes
            + static_cast<std::size_t>(geo_.width) *
              static_cast<std::size_t>(geo_.height) * 20ull * 6ull;
        const std::size_t total = window + h3_clip_bytes(geo_);
        const std::size_t ceiling = g.arena_total_vram();
        if (ceiling == 0 || total <= ceiling) return total;
        return std::min(total, vram_coeff::kH3VideoVaeBytes + (ceiling / 3) * 2);
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "h3", "vae_decode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0);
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
    std::size_t expected_vram_cost(const Gpu&) const override {
        // BigVGAN upsamples 800x, so the widest intermediate is ~1024 channels
        // at the latent rate and the final one is 8 channels at 32 kHz. Both are
        // small; the vocoder's cost is its weights plus a few seconds of audio.
        const std::size_t samples =
            static_cast<std::size_t>(geo_.audio_t) * 800ull * 2ull;
        return vram_coeff::kH3AudioVaeBytes + samples * 4ull * 40ull;
    }
    void run(Lane& lane, foxburrow::StageBus& bus) override { Gpu& g = lane.card();
        auto gj = generate_job_for(*this);
        auto req = params_copy_for(*gj, this);
        auto* pipe = ensure_h3_pipeline_for(lane, req);
        pipe->set_stage_keep(keep_tokens(lane.card()));
        TenancyPins stage_hold = reserve_stage_run(
            g.device(), "h3", "audio_decode", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0);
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
    std::size_t expected_vram_cost(const Gpu& gpu) const override {
        // NVENC ALLOCATES OUTSIDE THE TORCH CACHING ALLOCATOR, so none of this is
        // visible to the ledger unless the stage declares it: the NV12 input
        // surface, the decoded-picture buffer, and the driver-side session.
        // Under-declaring costs the whole job after minutes of sampling; over-
        // declaring costs one eviction.
        constexpr std::size_t kNvencBppFloor     = 16ull;
        // MEASURED (2026-08-10, sucrose, 2,837 encode windows / 2.7 h prod
        // video, §5.1 amendment): driver-side session cost at ~0.8 MP is
        // bounded <= 20 MiB — the old 320 MiB floor was ~16x over and cost
        // a needless eviction per encode. 32 MiB keeps a 60%% margin over
        // the measurement; the per-pixel term above carries the
        // frame-size-scaled share (DPB grows with resolution).
        constexpr std::size_t kNvencSessionFloor = 32ull * 1024 * 1024;
        return h3_clip_bytes(geo_)
             + static_cast<std::size_t>(geo_.width) *
               static_cast<std::size_t>(geo_.height) * kNvencBppFloor
             + kNvencSessionFloor
             + video_encoder_surface_bytes(geo_.width, geo_.height, gpu.cuda_index());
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
        TenancyPins enc_hold = reserve_stage_run(
            g.device(), "h3", "encode_video", expected_vram_cost(g),
            pipe->stage_keep(), /*churn_floor=*/0);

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

    const bool fl2va = !g.params().init_image.empty() || !g.params().end_image.empty();

    const int te = push(std::make_shared<H3TextEncodeStage>(
        jid, "h3_text_encode", g.sched_class(), mk(ModelSubkind::H3Text), 1));

    std::optional<OutputRef> cond_ref;
    if (fl2va) {
        const int ie = push(std::make_shared<H3ImageEncodeStage>(
            jid, "h3_image_encode", g.sched_class(),
            mk(ModelSubkind::H3VideoVae), 1, geo));
        cond_ref = OutputRef{ie, kSlotH3Cond};
    }
    const int dit = push(std::make_shared<H3DitSampleStage>(
        jid, "h3_dit_sample", g.sched_class(), mk(ModelSubkind::H3Dit),
        OutputRef{te, kSlotH3States}, OutputRef{te, kSlotH3Tags}, cond_ref, 1, geo));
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
    reg.register_pipeline(std::make_shared<LtxStageDecomposer>());
    reg.register_pipeline(std::make_shared<MinimaxH3StageDecomposer>());
}

void sdxl_release_base_context(std::uint64_t attempt_id) {
    // SdxlBaseContextRegistry has internal linkage (anon namespace above)
    // but is visible here in the same TU. release() no-ops on missing ids,
    // so calling this on every terminal path (incl. non-SDXL jobs) is safe.
    SdxlBaseContextRegistry::instance().release(attempt_id);
}

}  // namespace foxburrow
