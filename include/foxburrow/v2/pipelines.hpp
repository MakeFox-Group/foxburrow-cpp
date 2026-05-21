// v2::pipelines — concrete Pipeline subclasses per family.
//
// Per ARCHITECTURE.md §1.5 + COMPONENTS.md §C/§J. Each Pipeline knows
// how to decompose a GenerateJob into a Stage DAG. The Stage subclasses
// here are SCAFFOLD: they declare the right op_tag + dependencies so
// the WorkQueue + Scheduler exercise the right shape, but their run()
// bodies delegate to the legacy execution path (the existing
// foxburrow::SDXLPipeline / ZImagePipeline / Flux2Pipeline that the
// dispatcher already owns per-worker).
//
// Each family's DAG matches the audit-documented topology:
//   SDXL:    text_encode_pos → text_encode_neg → init_latent →
//            denoise_base    → vae_decode_final → finalize
//   ZImage:  text_encode → dit_sample → vae_decode → finalize
//   Flux2:   text_encode → dit_sample → vae_decode → finalize
//
// register_all_v2_pipelines() registers all three with PipelineRegistry.
// Call once at startup (idempotent).

#pragma once

#include "foxburrow/v2/pipeline.hpp"

namespace foxburrow::v2 {

class SdxlPipeline : public Pipeline {
public:
    ModelFamily family() const override { return ModelFamily::SDXL; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const PipelineCtx& ctx) override;
};

class ZImagePipeline : public Pipeline {
public:
    ModelFamily family() const override { return ModelFamily::ZImage; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const PipelineCtx& ctx) override;
};

class Flux2Pipeline : public Pipeline {
public:
    ModelFamily family() const override { return ModelFamily::Flux2; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const PipelineCtx& ctx) override;
};

void register_all_v2_pipelines();

}  // namespace foxburrow::v2
