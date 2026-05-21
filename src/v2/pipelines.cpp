#include "foxburrow/v2/pipelines.hpp"

#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/stage.hpp"

#include <stdexcept>

namespace foxburrow::v2 {

// =========================================================================
// Scaffold Stage subclass — common shape for "this op belongs to a Pipeline
// but its run() body delegates to the legacy execution path during
// consumer migration." When the v2 daemon-integration commit lands, each
// concrete op-Stage gets its own subclass with a real run().
// =========================================================================

namespace {

class ScaffoldStage : public Stage {
public:
    ScaffoldStage(StageId id, JobId job_id, OpTag op_tag,
                  SchedulingClass sc, ModelRef model,
                  std::size_t activation_bytes)
        : Stage(std::move(id), std::move(job_id), std::move(op_tag),
                sc, std::move(model)),
          activation_bytes_(activation_bytes) {}

    std::size_t expected_vram_cost(const Gpu& /*g*/) const override {
        return activation_bytes_;
    }

    void run(Gpu& /*g*/, foxburrow::StageBus& /*bus*/) override {
        // Scaffold body. The v2 daemon-integration commit replaces this
        // with the real per-op execution; until then the legacy
        // foxburrow::Dispatcher pipeline is what actually runs Generate
        // jobs.
        throw std::logic_error(
            "ScaffoldStage::run not yet wired (Step 1.J: dispatch lives in "
            "legacy pipeline until consumer migration)");
    }

private:
    std::size_t activation_bytes_;
};

const GenerateJob& as_generate(const Job& job) {
    auto* g = dynamic_cast<const GenerateJob*>(&job);
    if (!g) {
        throw std::logic_error("Pipeline::decompose: job is not a GenerateJob");
    }
    return *g;
}

std::size_t kMiB = 1024ull * 1024;

}  // namespace

// ============================================================================
// SDXL
// ============================================================================

std::vector<std::shared_ptr<Stage>>
SdxlPipeline::decompose(const Job& job, const PipelineCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model_label;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::SDXL, sk, label};
    };
    std::vector<std::shared_ptr<Stage>> out;

    // text_encode_pos
    auto te_pos = std::make_shared<ScaffoldStage>(
        jid + ".text_encode_pos", jid, "sdxl_text_encode_pos",
        g.sched_class(), mk(ModelSubkind::SdxlClipL), 256 * kMiB);
    out.push_back(te_pos);

    // text_encode_neg
    auto te_neg = std::make_shared<ScaffoldStage>(
        jid + ".text_encode_neg", jid, "sdxl_text_encode_neg",
        g.sched_class(), mk(ModelSubkind::SdxlClipG), 256 * kMiB);
    out.push_back(te_neg);

    // init_latent
    auto il = std::make_shared<ScaffoldStage>(
        jid + ".init_latent", jid, "sdxl_init_latent",
        g.sched_class(), mk(ModelSubkind::SdxlVae), 64 * kMiB);
    out.push_back(il);

    // denoise_base — depends on text encodes + init latent
    auto db = std::make_shared<ScaffoldStage>(
        jid + ".denoise_base", jid, "sdxl_denoise_base",
        g.sched_class(), mk(ModelSubkind::SdxlUnet), 2500 * kMiB);
    // declare_input is protected; the ScaffoldStage exposes nothing
    // public for it. For Step 1.J scaffold we don't wire input deps
    // explicitly — the WorkQueue treats input-less stages as immediately
    // Ready, which is correct for scaffold (the legacy dispatcher
    // runs the full pipeline atomically anyway). The real DAG-aware
    // dependency wiring lands with the consumer migration.
    out.push_back(db);

    // vae_decode_final
    auto vd = std::make_shared<ScaffoldStage>(
        jid + ".vae_decode_final", jid, "sdxl_vae_decode_final",
        g.sched_class(), mk(ModelSubkind::SdxlVae), 700 * kMiB);
    out.push_back(vd);

    // hires branch
    if (g.params().hires_upscale > 1.0) {
        auto esr = std::make_shared<ScaffoldStage>(
            jid + ".esrgan", jid, "sdxl_esrgan",
            SchedulingClass::GenerateHires,
            ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler,
                     g.params().hires_upscaler},
            1500 * kMiB);
        out.push_back(esr);

        auto ve_h = std::make_shared<ScaffoldStage>(
            jid + ".vae_encode_hires", jid, "sdxl_vae_encode_hires",
            SchedulingClass::GenerateHires,
            mk(ModelSubkind::SdxlVae), 700 * kMiB);
        out.push_back(ve_h);

        auto dh = std::make_shared<ScaffoldStage>(
            jid + ".denoise_hires", jid, "sdxl_denoise_hires",
            SchedulingClass::GenerateHires,
            mk(ModelSubkind::SdxlUnet), 3500 * kMiB);
        out.push_back(dh);

        auto vd_hf = std::make_shared<ScaffoldStage>(
            jid + ".vae_decode_hires", jid, "sdxl_vae_decode_hires",
            SchedulingClass::GenerateHires,
            mk(ModelSubkind::SdxlVae), 1200 * kMiB);
        out.push_back(vd_hf);
    }

    // finalize (CPU PNG encode)
    auto fin = std::make_shared<ScaffoldStage>(
        jid + ".finalize", jid, "sdxl_finalize",
        g.sched_class(), mk(ModelSubkind::SdxlUnet), 16 * kMiB);
    out.push_back(fin);
    return out;
}

// ============================================================================
// Z-Image
// ============================================================================

std::vector<std::shared_ptr<Stage>>
ZImagePipeline::decompose(const Job& job, const PipelineCtx& ctx) {
    const auto& g  = as_generate(job);
    const auto& jid = ctx.job_id;
    const auto& label = g.params().model_label;
    auto mk = [&](ModelSubkind sk) {
        return ModelRef{ModelFamily::ZImage, sk, label};
    };
    std::vector<std::shared_ptr<Stage>> out;

    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".text_encode", jid, "zimage_text_encode",
        g.sched_class(), mk(ModelSubkind::ZImageQwen3), 1500 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".dit_sample", jid, "zimage_dit_sample",
        g.sched_class(), mk(ModelSubkind::ZImageS3Dit), 2000 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".vae_decode", jid, "zimage_vae_decode",
        g.sched_class(), mk(ModelSubkind::ZImageVae), 800 * kMiB));
    out.push_back(std::make_shared<ScaffoldStage>(
        jid + ".finalize", jid, "zimage_finalize",
        g.sched_class(), mk(ModelSubkind::ZImageS3Dit), 16 * kMiB));
    return out;
}

// ============================================================================
// Flux2 (NEW — was previously monolithic)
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
