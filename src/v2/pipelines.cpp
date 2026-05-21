#include "foxburrow/v2/pipelines.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/stage.hpp"
#include "foxburrow/v2/work_queue.hpp"
#include "foxburrow/zimage_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <span>
#include <stdexcept>

namespace foxburrow::v2 {

namespace {

const GenerateJob& as_generate(const Job& job) {
    auto* g = dynamic_cast<const GenerateJob*>(&job);
    if (!g) {
        throw std::logic_error("Pipeline::decompose: job is not a GenerateJob");
    }
    return *g;
}

// Build a legacy foxburrow::GenerateRequest from the v2 GenerateParams,
// matching what HttpServer + GenerateJob::run already did. Used by each
// Stage to call into the per-phase entry points on the legacy Pipeline.
foxburrow::GenerateRequest legacy_request_for(const GenerateJob& g)
{
    foxburrow::GenerateRequest req;
    const auto& p = g.params();
    req.positive_prompt = p.positive_prompt;
    req.negative_prompt = p.negative_prompt;
    req.model           = p.model_label;
    req.width           = p.width;
    req.height          = p.height;
    req.steps           = p.steps;
    req.cfg_scale       = static_cast<float>(p.cfg);
    req.seed            = p.seed;
    req.subseed         = p.subseed;
    req.subseed_strength= static_cast<float>(p.subseed_strength);
    req.init_image      = p.init_image;
    req.init_mask       = p.init_mask;
    req.denoising_strength = static_cast<float>(p.denoising_strength);
    req.hires_upscale   = static_cast<float>(p.hires_upscale);
    req.hires_steps     = p.hires_steps;
    req.hires_denoise   = static_cast<float>(p.hires_denoise);
    req.hires_upscaler  = p.hires_upscaler;
    req.soft_inpainting = p.soft_inpainting;
    req.soft_mask_blend_power =
        static_cast<float>(p.soft_mask_blend_power);
    req.soft_mask_blend_scale =
        static_cast<float>(p.soft_mask_blend_scale);
    req.soft_inpaint_detail_preservation =
        static_cast<float>(p.soft_inpaint_detail_preservation);
    req.vae_override = p.vae_override;
    return req;
}

// Pull the GenerateJob shared_ptr off the WorkQueue. Stages don't hold
// a direct ref to the Job to avoid a circular shared_ptr cycle — the
// Job owns the Stages indirectly through stages_by_job_, and each
// Stage looks the Job up by id.
std::shared_ptr<GenerateJob> generate_job_for(const Stage& s)
{
    auto job = WorkQueue::instance().get_job(s.job_id());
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

foxburrow::ZImagePipeline*
ensure_zimage_pipeline_for(Gpu& g, foxburrow::GenerateRequest& req)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "v2 Z-Image stage: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    foxburrow::Pipeline* p = disp->prepare_pipeline_for_generate(g.index(), req);
    auto* zi = dynamic_cast<foxburrow::ZImagePipeline*>(p);
    if (!zi) {
        throw std::runtime_error(
            "v2 Z-Image stage: prepared pipeline is not a ZImagePipeline");
    }
    return zi;
}

constexpr std::size_t kMiB = 1024ull * 1024ull;

}  // namespace

// ============================================================================
// SDXL  (still scaffold; will be filled in alongside the SDXL stage commit)
// ============================================================================

namespace {

// Temporary placeholder. SDXL stages land in the next commit, which
// also exposes per-phase entry points on foxburrow::SDXLPipeline.
class ScaffoldStage : public Stage {
public:
    ScaffoldStage(StageId id, JobId job_id, OpTag op_tag,
                  SchedulingClass sc, ModelRef model,
                  std::size_t activation_bytes)
        : Stage(std::move(id), std::move(job_id), std::move(op_tag),
                sc, std::move(model)),
          activation_bytes_(activation_bytes) {}

    std::size_t expected_vram_cost(const Gpu&) const override {
        return activation_bytes_;
    }

    void run(Gpu&, foxburrow::StageBus&) override {
        throw std::logic_error(
            "ScaffoldStage::run not yet wired (this family's real "
            "Stage subclasses land in a follow-up commit)");
    }

private:
    std::size_t activation_bytes_;
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
SdxlPipeline::decompose(const Job& job, const PipelineCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model_label;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::SDXL, sk, label};
    };
    std::vector<std::shared_ptr<Stage>> out;

    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".text_encode_pos", jid, "sdxl_text_encode_pos",
        g.sched_class(), mk(ModelSubkind::SdxlClipL), 256 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".text_encode_neg", jid, "sdxl_text_encode_neg",
        g.sched_class(), mk(ModelSubkind::SdxlClipG), 256 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".init_latent", jid, "sdxl_init_latent",
        g.sched_class(), mk(ModelSubkind::SdxlVae), 64 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".denoise_base", jid, "sdxl_denoise_base",
        g.sched_class(), mk(ModelSubkind::SdxlUnet), 2500 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".vae_decode_final", jid, "sdxl_vae_decode_final",
        g.sched_class(), mk(ModelSubkind::SdxlVae), 700 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".finalize", jid, "sdxl_finalize",
        g.sched_class(), mk(ModelSubkind::SdxlUnet), 16 * kMiB));
    return out;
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
    ZImageTextEncodeStage(JobId jid, OpTag op, SchedulingClass sc,
                          ModelRef m, int consumers)
        : Stage(jid + ".text_encode", jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotTextHidden, consumers});
    }
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 1500ull * kMiB;
    }
    void run(Gpu& g, foxburrow::StageBus& bus) override {
        auto gj = generate_job_for(*this);
        auto req = legacy_request_for(*gj);
        auto* pipe = ensure_zimage_pipeline_for(g, req);
        auto text_hidden = pipe->stage_text_encode(req);
        bus.publish(id(), kSlotTextHidden,
                    std::move(text_hidden), g.device());
        set_state(StageState::Done);
    }
};

class ZImageInitLatentStage : public Stage {
public:
    ZImageInitLatentStage(JobId jid, OpTag op, SchedulingClass sc,
                          ModelRef m, int consumers)
        : Stage(jid + ".init_latent", jid, std::move(op), sc, std::move(m))
    {
        declare_output({kSlotInitLatent, consumers});
    }
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 64ull * kMiB;
    }
    void run(Gpu& g, foxburrow::StageBus& bus) override {
        auto gj = generate_job_for(*this);
        auto req = legacy_request_for(*gj);
        auto* pipe = ensure_zimage_pipeline_for(g, req);
        auto x = pipe->stage_init_latent(req);
        bus.publish(id(), kSlotInitLatent, std::move(x), g.device());
        set_state(StageState::Done);
    }
};

class ZImageDitSampleStage : public Stage {
public:
    ZImageDitSampleStage(JobId jid, OpTag op, SchedulingClass sc,
                         ModelRef m,
                         OutputRef text_hidden_ref,
                         OutputRef init_latent_ref,
                         int consumers)
        : Stage(jid + ".dit_sample", jid, std::move(op), sc, std::move(m))
    {
        declare_input(text_hidden_ref);
        declare_input(init_latent_ref);
        declare_output({kSlotXFinal, consumers});
    }
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 2000ull * kMiB;
    }
    void run(Gpu& g, foxburrow::StageBus& bus) override {
        auto gj = generate_job_for(*this);
        auto req = legacy_request_for(*gj);
        auto* pipe = ensure_zimage_pipeline_for(g, req);
        auto text_hidden = bus.take(inputs()[0].producer_stage_id,
                                    inputs()[0].slot, g.device());
        auto x_init      = bus.take(inputs()[1].producer_stage_id,
                                    inputs()[1].slot, g.device());
        auto x_final = pipe->stage_dit_sample(req, text_hidden, x_init);
        bus.publish(id(), kSlotXFinal, std::move(x_final), g.device());
        set_state(StageState::Done);
    }
};

class ZImageVaeDecodeStage : public Stage {
public:
    ZImageVaeDecodeStage(JobId jid, OpTag op, SchedulingClass sc,
                         ModelRef m, OutputRef x_final_ref, int consumers)
        : Stage(jid + ".vae_decode", jid, std::move(op), sc, std::move(m))
    {
        declare_input(x_final_ref);
        declare_output({kSlotImageFp32, consumers});
    }
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 800ull * kMiB;
    }
    void run(Gpu& g, foxburrow::StageBus& bus) override {
        auto gj = generate_job_for(*this);
        auto req = legacy_request_for(*gj);
        auto* pipe = ensure_zimage_pipeline_for(g, req);
        auto x_final = bus.take(inputs()[0].producer_stage_id,
                                inputs()[0].slot, g.device());
        auto img = pipe->stage_vae_decode(req, x_final);
        bus.publish(id(), kSlotImageFp32, std::move(img), g.device());
        set_state(StageState::Done);
    }
};

class ZImageFinalizeStage : public Stage {
public:
    ZImageFinalizeStage(JobId jid, OpTag op, SchedulingClass sc,
                        ModelRef m, OutputRef img_ref)
        : Stage(jid + ".finalize", jid, std::move(op), sc, std::move(m))
    {
        declare_input(img_ref);
    }
    std::size_t expected_vram_cost(const Gpu&) const override {
        return 16ull * kMiB;
    }
    void run(Gpu& g, foxburrow::StageBus& bus) override {
        auto gj = generate_job_for(*this);
        auto req = legacy_request_for(*gj);
        // The finalize stage doesn't touch the GPU but still uses the
        // pipeline to keep req in its "post-prepare" shape (per-card
        // defaults are folded in, matching what stage_pack_image expects).
        auto* pipe = ensure_zimage_pipeline_for(g, req);
        auto img_t = bus.take(inputs()[0].producer_stage_id,
                              inputs()[0].slot, g.device());
        auto img = pipe->stage_pack_image(req, img_t);

        JobResult r;
        r.content_type = "image/png";
        r.bytes = foxburrow::encode_png_rgb(
            img.width, img.height,
            std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
        WorkQueue::instance().on_job_complete(gj->id(), std::move(r));
        set_state(StageState::Done);
    }
};

}  // namespace

std::vector<std::shared_ptr<Stage>>
ZImagePipeline::decompose(const Job& job, const PipelineCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model_label;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::ZImage, sk, label};
    };

    auto te  = std::make_shared<ZImageTextEncodeStage>(
        jid, "zimage_text_encode", g.sched_class(),
        mk(ModelSubkind::ZImageQwen3), /*consumers=*/1);
    auto il  = std::make_shared<ZImageInitLatentStage>(
        jid, "zimage_init_latent", g.sched_class(),
        mk(ModelSubkind::ZImageS3Dit), /*consumers=*/1);
    auto dit = std::make_shared<ZImageDitSampleStage>(
        jid, "zimage_dit_sample", g.sched_class(),
        mk(ModelSubkind::ZImageS3Dit),
        OutputRef{te->id(), kSlotTextHidden},
        OutputRef{il->id(), kSlotInitLatent},
        /*consumers=*/1);
    auto vae = std::make_shared<ZImageVaeDecodeStage>(
        jid, "zimage_vae_decode", g.sched_class(),
        mk(ModelSubkind::ZImageVae),
        OutputRef{dit->id(), kSlotXFinal},
        /*consumers=*/1);
    auto fin = std::make_shared<ZImageFinalizeStage>(
        jid, "zimage_finalize", g.sched_class(),
        mk(ModelSubkind::ZImageS3Dit),
        OutputRef{vae->id(), kSlotImageFp32});

    return {te, il, dit, vae, fin};
}

// ============================================================================
// Flux2  (still scaffold; will be filled in alongside the Flux2 stage commit)
// ============================================================================

std::vector<std::shared_ptr<Stage>>
Flux2Pipeline::decompose(const Job& job, const PipelineCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model_label;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::Flux2, sk, label};
    };
    std::vector<std::shared_ptr<Stage>> out;

    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".text_encode", jid, "flux2_text_encode",
        g.sched_class(), mk(ModelSubkind::Flux2Qwen3), 2500 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".dit_sample", jid, "flux2_dit_sample",
        g.sched_class(), mk(ModelSubkind::Flux2Dit), 9000 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".vae_decode", jid, "flux2_vae_decode",
        g.sched_class(), mk(ModelSubkind::Flux2Vae), 1200 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".finalize", jid, "flux2_finalize",
        g.sched_class(), mk(ModelSubkind::Flux2Dit), 16 * kMiB));
    return out;
}

// ============================================================================
// Registration
// ============================================================================

void register_all_v2_pipelines() {
    auto& reg = PipelineRegistry::instance();
    reg.register_pipeline(std::make_shared<SdxlPipeline>());
    reg.register_pipeline(std::make_shared<ZImagePipeline>());
    reg.register_pipeline(std::make_shared<Flux2Pipeline>());
}

}  // namespace foxburrow::v2
