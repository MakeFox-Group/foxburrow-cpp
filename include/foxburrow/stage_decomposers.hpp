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

#include <cstdint>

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

// MOSS-Image: Qwen3.5 text encode, init latent, DiT sample, FLUX.2 decode,
// finalize, with Anima's hires / enhance / inpaint branches.
class MossStageDecomposer : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::Moss; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) override;
};

// WanStageDecomposer is REMOVED with the Wan family (plan section 0.7).
//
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
// context per failed SDXL job). The immutable attempt ID prevents an old
// terminal event from deleting a retry's context. Unknown IDs are a no-op.
void sdxl_release_base_context(std::uint64_t attempt_id);

// Host preparation stages a training job shares with generation, so the base
// model is read, identified and held exactly as a generation job's is.
class PreparedGenerateModel;
std::shared_ptr<Stage> make_sdxl_load_prep_stage(JobId job, SchedulingClass scheduling,
                                                 ModelRef model);
std::shared_ptr<Stage> make_generate_host_prep_stage(JobId job, SchedulingClass scheduling,
    ModelRef model, std::shared_ptr<PreparedGenerateModel> prepared);
std::shared_ptr<Stage> make_generate_stage_storage_prep(const std::shared_ptr<Stage>& target,
    std::shared_ptr<PreparedGenerateModel> prepared);

}  // namespace foxburrow
