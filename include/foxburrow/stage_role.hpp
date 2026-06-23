#pragma once

// stage_role.hpp — classifies a DAG stage into the role that drives its lifecycle
// (spec §7.2.2 ACCEPT/CLAIM split + the stage-DAG / tail-drain handling):
//   Head      — cheap pre-denoise (text_encode, init_latent): runs under the
//               provisional ACCEPT, no per-stage CLAIM CAS needed.
//   Denoise   — the expensive stage (denoise_base / hires denoise): gated by a
//               SEPARATE per-stage CLAIM CAS (§7.2.2), the real commit point.
//   TailDrain — post-denoise (vae_decode*, finalize): drains on a retiring
//               executor at cutover (§L.16); never re-floated once latent exists.
//   Atomic    — single-shot jobs (upscale, bgremove, tag, caption): self-finalize
//               Done in run() before on_job_complete; no denoise CLAIM phase.

#include <string>
#include <string_view>

namespace foxburrow {

enum class StageRole { Prep, Head, Denoise, TailDrain, Atomic };

inline StageRole classify_stage(std::string_view stage) {
    auto has = [&](std::string_view k) { return stage.find(k) != std::string_view::npos; };
    // Prep — CPU-only off-GPU work: the LoRA host-bake (op_tag "*_bake") and the cold clean-checkpoint
    // disk load (op_tag "*_load"). Runs on its bounded CPU lane, never marks a card Busy. Checked FIRST
    // so it can't fall through to a GPU role.
    if (has("bake") || has("_load")) return StageRole::Prep;
    if (has("denoise") || has("dit_sample") || has("sample")) return StageRole::Denoise;
    if (has("text_encode") || has("init_latent") || has("clip") || has("encode_prompt"))
        return StageRole::Head;
    if (has("vae_decode") || has("finalize") || has("decode") || has("vae_encode"))
        return StageRole::TailDrain;
    // upscale / bgremove / tag / caption / esrgan — single-shot atomic ops.
    return StageRole::Atomic;
}

// Only the Denoise role needs the per-stage CLAIM CAS (§7.2.2): everything else
// runs under the cheap provisional ACCEPT.
inline bool needs_claim_cas(StageRole r) { return r == StageRole::Denoise; }

// TailDrain stages are drained (not re-floated) by a retiring executor at cutover
// — the latent already exists, so re-running would discard warm work.
inline bool drains_on_retire(StageRole r) { return r == StageRole::TailDrain; }

// SUPERSEDED by all-stage mobility (and UNUSED on the live path): the driver tick routes via the
// classify_stage switch — Head + Denoise -> ReadyPool (residency-placed), TailDrain -> TailDrainGrouper
// (residency-placed), Atomic -> local-staple on home. These role predicates (is_pooled/is_local_staple/
// needs_claim_cas/drains_on_retire) encode the OLD denoise-only routing (Head+TailDrain local-stapled,
// only Denoise pooled) and are retained for reference/tests only — they are NOT called by the tick.
inline bool is_local_staple(StageRole r) {
    return r == StageRole::Head || r == StageRole::TailDrain;
}

// Component-group key (§S.2.4 tail-drain grouping + §S.2.5 residency dedup): stages
// sharing a model component (same checkpoint / VAE identity) group together so the
// component loads ONCE and the tail bucket drains as one. The model label is the stable
// group key here; a precise per-component content-hash is a switch-cost-residency refinement.
inline std::string component_group(std::string_view model_label) {
    return std::string(model_label);
}

}  // namespace foxburrow
