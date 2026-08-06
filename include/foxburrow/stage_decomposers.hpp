// pipelines — concrete StageDecomposer subclasses per family.
//
// Per ARCHITECTURE.md §1.5 + COMPONENTS.md §C/§J. Each StageDecomposer knows
// how to decompose a GenerateJob into a Stage DAG. The Stage subclasses
// here are SCAFFOLD: they declare the right op_tag + dependencies so
// the WorkQueue + Scheduler exercise the right shape, but their run()
// bodies delegate to the legacy execution path (the existing
// foxburrow::SDXLPipeline / ZImageStageDecomposer / Flux2StageDecomposer that the
// dispatcher already owns per-worker).
//
// Each family's DAG matches the audit-documented topology:
//   SDXL:    text_encode_pos → text_encode_neg → init_latent →
//            denoise_base    → vae_decode_final → finalize
//   ZImage:  text_encode → dit_sample → vae_decode → finalize
//   Flux2:   text_encode → dit_sample → vae_decode → finalize
//
// register_all_stage_decomposers() registers all three with StageDecomposerRegistry.
// Call once at startup (idempotent).

#pragma once

#include "foxburrow/stage_decomposer.hpp"

namespace foxburrow {

class SdxlStageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::SDXL; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

class ZImageStageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::ZImage; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

class Flux2StageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::Flux2; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

class AnimaStageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::Anima; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

// Wan 2.2 TI2V-5B (video). Six stages, each declaring its OWN component as its
// ModelRef so the VRAM ledger sees the true per-stage residency and can evict
// between them — umT5 (6.2 GiB), the DiT (9.6/5.2 GiB) and the VAE (1.35 GiB)
// do not co-fit on a 16 GiB card:
//   wan_text_encode → [wan_image_encode (I2V only)] → wan_init_latent →
//   wan_dit_sample  → wan_vae_decode → wan_encode_video
class WanStageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::Wan; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

// LTX-2.3 22B (video). Five stages, each naming its OWN component so the VRAM
// ledger sees true per-stage residency and can evict between them — Gemma 3
// (10.9 GiB), the connector (1.9 GiB) and the DiT (13.5 GiB) do not co-fit on a
// 16 GiB card:
//   ltx_text_encode -> ltx_connect -> ltx_dit_sample -> ltx_vae_decode ->
//   ltx_encode_video
class LtxStageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::LTX; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

// MiniMax-H3 fl2va. Six stages. The two decodes are SIBLINGS, not a chain:
// video and audio come out of one sampler but go through different models, so on
// a multi-lane card they genuinely overlap.
//   h3_text_encode ─┐
//   h3_image_encode ┴─> h3_dit_sample ─┬─> h3_vae_decode ──┐
//                                      └─> h3_audio_decode ┴─> h3_encode_video
class MinimaxH3StageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::MinimaxH3; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

void register_all_stage_decomposers();

// Release the per-job SDXL base context (CPU latents + hires host RGB)
// held by the SDXL decomposer's process-lifetime registry. The happy path
// frees it at FinalizeStage; the terminal JobFailed/JobCancelled handlers
// call this so OOM / error / cancel paths free it too (else it leaks one
// context per failed SDXL job). No-op for unknown / already-freed ids.
void sdxl_release_base_context(const JobId& jid);

}  // namespace foxburrow
