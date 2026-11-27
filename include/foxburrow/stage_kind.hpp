#pragma once

#include <string>
#include <string_view>

namespace foxburrow {

// Canonical, family-agnostic stage taxonomy. The ALL_CAPS to_string() names MUST stay in lockstep
// with the `queue_stages.stage` MariaDB ENUM (bot side) — adding a stage means updating both the
// enum here and `ALTER TABLE queue_stages MODIFY stage ENUM(...)`. UNKNOWN is the catch-all for an
// op_tag we don't recognise, so an insert never fails.
enum class StageKind {
    // model loads (cold checkpoint disk read / component H2D / LoRA file open) — own timed rows
    LOAD_CHECKPOINT, LOAD_UNET, LOAD_VAE, LOAD_CLIP_L, LOAD_CLIP_G, LOAD_LORA, LOAD_ESRGAN,
    // Z-Image / Flux2 / atomic component loads (DiT, Qwen3 text encoder, bgremover)
    LOAD_DIT, LOAD_TEXT_ENCODER, LOAD_BGREMOVE,
    // LTX video/audio embeddings connector (cold disk read + H2D of the ~3 GiB connector).
    LOAD_CONNECTOR,
    // LoRA application onto resident weights (SDXL bake-into-variant; at-output apply)
    BAKE_LORA, APPLY_LORA,
    // diffusion pipeline stages
    TEXT_ENCODE, CONNECT, INIT_LATENT, DENOISE_BASE, DENOISE_HIRES, DIT_SAMPLE,
    VAE_ENCODE, VAE_DECODE, VAE_DECODE_TILED, ESRGAN, FINALIZE, ENHANCE_SOURCE,
    // VRAM eviction performed to make room for a stage. Previously invisible AND
    // uncharged: unlike a load (ComponentLoadScope) the time was billed to
    // whichever stage happened to trigger it, which is why TEXT_ENCODE measured
    // 3176 ms on a pressured card when the encode itself is ~30 ms. One row per
    // evicted component, named for the model being dropped.
    EVICT,
    // Cross-GPU latent handoff, reported as a PAIR so the cost is attributed to
    // both cards: XFER_OUT on the source, XFER_IN on the destination. The copy
    // itself is one operation, so its elapsed time is split evenly between the
    // two rows rather than double-counted.
    XFER_OUT, XFER_IN,
    // atomic jobs (whole job is one operation)
    UPSCALE, TAG, BGREMOVE,
    // LoRA training: dataset preparation, and a segment of optimizer steps.
    // Only training jobs emit these. The bot's queue_stages ENUM needs both
    // before the bot submits a training job (its cache, preview and export
    // stages report the existing encode / denoise / decode / finalize kinds).
    TRAIN_PREP, TRAIN,
    // The file work of a training job, each file its own row and none of it
    // on a card (the row's device is CPU): the dataset's pictures decoded
    // (one row for the batch, which is read on every core at once), a LoRA
    // written or put among the private LoRAs, the run's state written, the
    // result exported, a preview picture written.
    TRAIN_DECODE, TRAIN_SAVE, TRAIN_STATE, TRAIN_EXPORT, TRAIN_PREVIEW,
    // EMBED (LLM_DESIGN §6.1): the vision tower's load and one image's
    // encoding. The bot's queue_stages ENUM needs both before it submits one.
    LOAD_EMBED, EMBED,
    UNKNOWN
};

// ALL_CAPS name matching the queue_stages ENUM. Never throws; total over the enum.
const char* to_string(StageKind k);

// Map a daemon stage op_tag (e.g. "sdxl_denoise_base", "zimage_dit_sample") to a StageKind. The
// family prefix (sdxl_/zimage_/flux2_/sd15_) is stripped first; an unrecognised op → UNKNOWN.
StageKind stage_kind_from_op_tag(std::string_view op_tag);

// Whether the op is a sampling loop, whose steps move a job's progress bar
// within the stage (StageProgress). Other stages report steps too (training,
// caching, previews); those have no span of the bar of their own.
bool op_tag_is_sampling(std::string_view op_tag);

}  // namespace foxburrow
