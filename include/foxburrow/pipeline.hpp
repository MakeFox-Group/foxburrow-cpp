#pragma once


#include "foxburrow/residency.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/sampler_words.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/encoded_image.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <atomic>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class Weights;
class PreparedSdxlModel;
class PreparedLoraPublication;
class PreparedAnimaPublication;
struct PreparedGenerateHost;
struct PreparedAnimaText;
struct PreparedH3Inputs;
struct PreparedMossText;
struct MossFullPrecision;
class PreparedMossPublication;

// ---------- Common request/response types (family-agnostic) ----------

enum class PredictionType {
    Epsilon,        // SDXL eps (default, Xavier etc.)
    VPrediction,    // SDXL v-pred (NoobAI vpred etc.)
    // Z-Image uses flow matching; its pipeline ignores PredictionType.
};

struct LoraRequest {
    std::string name;
    float scale = 1.0f;
};

// Advisory/display signature retained for inventory and routing compatibility.
// Names and rounded scales never authorize a cached bake or shared mutation.
std::string canonical_stack_sig(const std::vector<LoraRequest>& loras);

// Identity of the actual ordered merge: full resolved tensor contents and
// exact float scale bits. Empty stack -> ""; missing masters/non-finite scales
// fail before any sharing decision or mutation.
std::string resolved_stack_sig(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack);

// Residency/cache label for a checkpoint stem + (optional) baked stack:
//   empty sig → stem                     (clean; byte-identical today)
//   else      → stem#bake=<8 hex of hash(sig)>
std::string baked_label(const std::string& stem, const std::string& sig);

// CPU-prepared inpaint pixels and immutable crop geometry for this request.
struct PreparedSdxlPrompts;
struct PreparedAnimaImage;
struct PreparedInpaint {
    bool active = false, full_res = false;
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    torch::Tensor orig_img, overlay_mask, img_proc_hwc, mask_proc, encode_image;
};

// The single canonical request struct for a Generate job. Owned by
// GenerateJob (see job.hpp). Populated by the HTTP/WS layer
// (parse_generate_query) from the wire request, then enriched in-place
// at execution time by the Dispatcher (resolved_loras, per-card
// tile/cache defaults — see Dispatcher::prepare_pipeline_for_generate).
// Every pipeline phase method consumes it by const reference.
struct GenerateParams {
    // The namespace of the client that sent it (model_registry.hpp "NAMESPACES"): its LoRAs and
    // embeddings are looked up as that client sees them. Empty: the default.
    std::string ns;
    std::string positive_prompt;
    std::string negative_prompt;

    // Checkpoint short-name. For Z-Image, this is the bundle name (the registry
    // resolves the matching DiT/VAE/text-encoder files together).
    std::string model;
    // The full-file sha256 the client chose `model` as (owner, 2026-11-24: a
    // job never runs on a model other than the one chosen). When set, a file of
    // another hash under the name is refused at the claim; empty: any.
    std::string model_sha256;

    // Optional per-request VAE override. Precedence:
    //   "" (empty)   → use [vae].<family> default from foxburrow.ini (or
    //                   embedded if no default set)
    //   "embedded"   → force the checkpoint's bundled VAE (bypass any default)
    //   "<stem>"     → bare-name lookup in [dirs].vaes / <stem>.safetensors
    // The HTTP layer rejects values containing path separators.
    std::string vae_override;

    // Per-request VAE compute dtype ("fp32"|"fp16"|"bf16"; empty = config
    // default). Folded into the prepared VAE's dtype by the dispatcher's SDXL preparation.
    std::string vae_dtype;

    // Per-request TEXT ENCODER override, as a bare FILENAME inside the family's
    // text_encoders/ directory (H3: models/minimax_h3/text_encoders/). Empty =
    // the [minimax_h3] text_encoder INI default. Lets the bot pick the encoder
    // per job -- e.g. the stock nvfp4_awq build for HIGH quality and the
    // abliterated build otherwise -- without a burrow restart. Distinct files
    // are distinct ModelSources and so distinct host masters; both stay warm in
    // the video pool. The HTTP layer rejects path separators. H3 only today.
    std::string text_encoder_override;

    // Per-request First-Block-Cache override: -1 = unset (use the family's INI
    // default), 0 = force off, 1 = force on. Lets the bot turn step-skipping
    // off for HIGH quality (where a 40-step budget should be 40 real steps)
    // while keeping it on for FAST. Wire param "fbcache" (bool). H3 today.
    int fbcache_override = -1;

    // LoRAs to apply on top of the base for this request. SDXL-only for now;
    // ignored by Z-Image. Names are resolved by the dispatcher before pipeline.
    std::vector<LoraRequest> loras;
    // Standalone textual-inversion embeddings the prompts name, by sha256
    // (lower-case), each once. The submit path fills it while swapping each
    // <emb:SHA256> tag for prompt_embedding_word (prompt_embeddings.hpp), and
    // reads their vectors into embedding_vectors, in the same order, before the
    // job is accepted (a file that changes after that cannot fail the job).
    std::vector<std::string> embeddings;
    std::shared_ptr<const std::vector<SdxlPromptEmbedding>> embedding_vectors;
    std::vector<std::pair<std::shared_ptr<const Weights>, float>> resolved_loras;
    // Internal per-attempt identity/ownership handoff; never serialized.
    std::shared_ptr<PreparedSdxlModel> prepared_sdxl;
    std::shared_ptr<const PreparedInpaint> prepared_inpaint;
    std::shared_ptr<const PreparedAnimaImage> prepared_anima_image;
    std::shared_ptr<const PreparedSdxlPrompts> prepared_prompts;
    std::shared_ptr<const PreparedGenerateHost> prepared_host;

    int width  = 1024;          // Z-Image defaults to 1024; SDXL caller still passes 768
    int height = 1024;

    // ---- Video (LTX / MiniMax-H3; ignored by every still-image family) ----
    // Each video family constrains frames and geometry to its own VAE's temporal
    // and spatial strides, and each SNAPS to the nearest legal shape rather than
    // rejecting — an off-grid request degrades instead of failing.
    int   frames   = 121;       // 121 = 5.0 s @ 24 fps
    int   fps      = 24;
    int   video_cq = 23;        // NVENC target quality, 0..51 (lower = better)
    // Flow-match sigma shift. 0 = family default. A turbo LoRA prefers a
    // different value, so this is a knob, not a constant.
    float flow_shift = 0.0f;
    // Video in one pass or two. Two: sample at half the width and height,
    // double the clean latent with the family's learned upscaler, finish at
    // full size in a few steps (minimax_h3_pipeline.hpp, ltx_pipeline.hpp).
    // 0 = the family decides by size (two above what it samples well in one),
    // 1 = one pass (a size above the family's one-pass limit is scaled down to
    // it), 2 = two passes.
    // refine_steps / refine_sigma (MiniMax-H3's second pass): 0 = [minimax_h3]'s.
    int   passes = 0;
    int   refine_steps = 0;
    float refine_sigma = 0.0f;
    int steps  = 8;             // Z-Image-Turbo default
    float cfg_scale = 3.5f;     // SDXL default; Z-Image-Turbo uses 0.0
    int64_t seed = -1;

    // ---- Variation seed (A1111 "subseed" / Forge "variation_seed") ----
    // Spherically interpolate (slerp) the initial noise between two
    // independent random samples seeded by `seed` and `subseed`. Lets the
    // caller scan a neighborhood in noise space without losing the
    // original composition. Matches forge/modules/rng.py ImageRNG behavior.
    //
    // subseed_strength = 0.0  → no blend; behave exactly like seed alone
    // subseed_strength = 1.0  → noise is entirely from subseed
    // 0.05-0.35 is the useful range for "similar but different" outputs.
    //
    // Honored on the BASE noise build for SDXL / Z-Image / Flux2, and on
    // the hires re-noise step too (same blend so the variation propagates
    // into hires).
    int64_t subseed          = -1;
    float   subseed_strength = 0.0f;

    // ---- Regional prompting (SDXL only) ----
    // Mode for ADDCOL / ADDROW / ADDBASE / ADDCOMM prompts:
    //   "attn"   — DEFAULT. One UNet pass per step; cross-attention layers
    //              run per-region attention and spatially-composite results.
    //              Fast (~same cost as a normal generate). Soft region
    //              boundaries since self-attention isn't masked.
    //   "latent" — One full UNet pass PER REGION per step (so N× the UNet
    //              cost). Per-region eps/v predictions are spatially mixed
    //              via the region masks before each sigma step. Sharp
    //              boundaries; each region's denoise is fully isolated.
    //   "off"    — Disable regional even if keywords are detected. The
    //              keywords stay in the prompt text and are CLIP-encoded
    //              verbatim (probably garbage; only useful for debugging).
    // Ignored when the prompt contains no regional keywords.
    std::string regional_mode = "attn";

    // ADDBASE blend weight. When the positive prompt contains ADDBASE,
    // the text before the keyword becomes a "base" prompt encoded
    // separately and blended into every region's denoise at this ratio.
    // Matches sd-webui-regional-prompter's `bratios` default (0.2).
    // Ignored when no ADDBASE keyword is present (no base prompt = no
    // extra UNet pass). Range [0.0, 1.0]; 0 = base contributes nothing,
    // 1 = regions contribute nothing.
    float regional_base_ratio = 0.2f;

    // ---- img2img (SDXL only, ignored by Z-Image for now) ----
    // When non-empty: switches the base pass from text-to-image to
    // image-to-image. The pipeline:
    //   1. Decodes init_image bytes → uint8 HWC
    //   2. Lanczos-resizes to (width, height) — same convention as A1111:
    //      caller sets the output dims, we fit the input to it
    //   3. VAE-encodes to latent z0
    //   4. Truncates the Karras sigma schedule by denoising_strength:
    //        start_idx = round((1 - strength) * (N - 1))
    //   5. x_init = z0 + noise * sigma_start
    //   6. Runs the standard denoise loop on the truncated schedule
    //   7. VAE-decodes (same as t2i)
    // denoising_strength = 0.0  → encode/decode roundtrip (near-identity)
    // denoising_strength = 1.0  → equivalent to t2i (full noise)
    // Typical values 0.3–0.75. Default mirrors A1111.
    EncodedImageBytes init_image;
    // LAST-frame keyframe. MiniMax-H3's fl2va accepts a first AND a last frame,
    // and they are not interchangeable: the first anchors the canvas geometry
    // (plain stretch) while the last follows it (aspect-preserving crop). Empty
    // on every other family and on first-frame-only fl2va, which is the common
    // case — the model treats a lone first frame as a complete conditioning.
    EncodedImageBytes end_image;
    // Reference pictures, in the order the prompt names them (<Picture 1>,
    // <Picture 2>, ...): of MiniMax-H3's ref2va task (at most kMaxRefImages),
    // and of a MOSS-Image request read through the edit adapter (at most
    // MossPipeline::kMaxReferences). Empty on every other family and task.
    // They are not keyframes or a source image: each keeps its own shape and
    // conditions the whole result.
    static constexpr std::size_t kMaxRefImages = 9;
    std::vector<EncodedImageBytes> ref_images;
    // MOSS-Image: the longer edge a reference picture is read at, at most
    // (`ref_max_edge`; 0 = 1024, the size the edit adapter was trained with).
    // An edit that keeps its picture's shape sends its own longer edge: the
    // model lines the result up with the reference position for position, and
    // a canvas larger than the reference comes out as the picture at the
    // reference's size inside a blank border (measured 2026-11-28).
    int ref_max_edge = 0;
    float                     denoising_strength = 0.75f;

    // ---- Inpainting (SDXL only, requires init_image too) ----
    // Forge-exact behavior. When init_mask is non-empty, the gen becomes
    // an inpaint: decode the mask (single-channel L; bytes are RGB/RGBA
    // OK too — we collapse), preprocess per Forge (binary threshold,
    // optional invert, Gaussian blur), optional full-res crop, pre-fill
    // the masked region of the source image per `inpaint_fill`, VAE
    // encode → init_latent, sample with the standard img2img path, then
    // blend in latent space: `samples = samples*nmask + init_latent*mask`
    // (mask=1 where we KEEP original, nmask=1 where we REPAINT). With
    // inpaint_full_res, paste the result back into the original image
    // at the saved crop region.
    //
    // Convention: WHITE pixels in the mask = REPAINT (matches A1111).
    //   `mask_invert=true` flips this.
    EncodedImageBytes init_mask;
    // 0=fill (multi-radius blur of surroundings into the masked area),
    // 1=original (keep image pixels as-is in the masked region),
    // 2=latent noise (set masked latent to random noise),
    // 3=latent nothing (zero out masked latent).
    int   inpaint_fill                = 0;
    // Gaussian blur radius applied to the mask (pixels). Default 10
    // matches the bot's FoxInpaint default and is gentler than Forge's
    // own default of 4. Forge applies the blur separably along X and Y.
    int   mask_blur                   = 10;
    bool  inpaint_full_res            = true;
    int   inpaint_full_res_padding    = 32;
    bool  mask_invert                 = false;

    // ---- Soft inpainting (Forge soft-inpainting extension) ----
    // When enabled, replaces the final binary latent blend with a
    // per-step soft blend driven by sigma; magnitude-preserving latent
    // interpolation prevents detail loss at partial-mask pixels.
    //
    // Math (per step):
    //   t = pow(nmask, sigma^power * scale)                          # modified mask
    //   image_interp = init_latent*(1-t) + samples*t                 # linear blend
    //   mag_init    = ||init_latent||_C ^ detail_preservation * (1-t)
    //   mag_samples = ||samples||_C    ^ detail_preservation * t
    //   desired_mag = (mag_init + mag_samples) ^ (1/detail_preservation)
    //   result = image_interp * (desired_mag / ||image_interp||_C)
    //
    // Norms are L2 over the channel dim with keepdim. Result is
    // re-injected as the next-step input. The post-sample hard blend is
    // skipped when soft_inpainting is on (per-step blend already
    // covers it). Latent nmask is kept FRACTIONAL (not rounded) when
    // soft_inpainting is on so the gradient at the edge survives.
    //
    // Defaults match Forge's `default = SoftInpaintingSettings(...)`.
    bool  soft_inpainting                   = false;
    float soft_mask_blend_power             = 1.0f;   // "schedule bias"
    float soft_mask_blend_scale             = 0.5f;   // "preservation strength"
    float soft_inpaint_detail_preservation  = 4.0f;   // "transition contrast"
    // Composite (adaptive paste-back) settings — used in pixel-space
    // paste-back. Bot only sends the three above; we fall back to Forge
    // defaults for these.
    float soft_composite_mask_influence         = 0.0f;
    float soft_composite_difference_threshold   = 0.5f;
    float soft_composite_difference_contrast    = 2.0f;

    int vae_tile_size = 0;      // 0 = no tiling (full image)
    int vae_tile_overlap = 8;
    // How many tiles to run per VAE forward. 1 = serial, >1 = batched along
    // dim 0 (one cat → one decode → split). VRAM scales linearly with this.
    int vae_tile_batch = 1;
    // Same idea but for the VAE encoder in the hires-fix pixel path. 0 = use
    // vae_tile_batch as the default; >0 overrides specifically for encode.
    int vae_enc_tile_batch = 0;
    // Tiles per net->forward() in the RealESRGAN hires-fix path. 0 = use the
    // per-card default. >0 overrides per-call.
    int upscale_tile_batch = 0;

    // ---- Hires fix (SDXL only, ignored by Z-Image for now) ----
    // Upscale factor applied to BOTH width/height for the second pass. 1.0 = off.
    float hires_upscale = 1.0f;
    // THE test of "this request has a hires pass", for every place that asks.
    bool wants_hires() const { return hires_upscale > 1.001f; }
    // The hires target size, when the client sends it (MOSS uses it over
    // width*hires_upscale, which a single float ratio cannot always land on the
    // 16-pixel grid for both sides). 0 = not sent.
    int hires_width = 0;
    int hires_height = 0;
    // Steps for the hires (second) pass. If 0, falls back to req.steps.
    int   hires_steps = 0;
    // Denoise strength for hires pass: 0.0 = no change, 1.0 = full re-noise.
    // Typical values 0.4–0.7.
    float hires_denoise = 0.5f;
    // Which upscaler to use for hires fix. Empty or "latent" → bilinear latent
    // upscale. Otherwise the stem-name of an entry in the upscalers dir
    // (e.g. "RealESRGAN_x2plus"); we VAE-decode → upscale pixels → VAE-encode
    // → noise → denoise.
    std::string hires_upscaler;

    // ---- DeepCache (SDXL only, see unet.hpp UNetCache) ----
    // interval ≤ 1 disables caching. branch_id ∈ {0, 1, 2} (1 is the
    // recommended SDXL default). hires_interval applies to the hires denoise
    // pass only; 0 = inherit `cache_interval`.
    int cache_interval       = 1;
    int cache_branch_id      = 1;
    int hires_cache_interval = 0;

    // SDXL-specific (ignored by ZImage):
    PredictionType prediction = PredictionType::Epsilon;
    int zsnr = -1;

    // Sampler and schedule, parsed once at intake (parse_generate_query; plan DESIGN 9.2 E8). None = the
    // request named none: each family runs its own default (SDXL Euler a on Karras, H3 res_multistep, ...).
    // A word naming neither enum is kept as sent in *_word (its enum none), for the families that refuse it
    // (SDXL, Anima, MOSS), their logs and the fit record; the families that run their default for it keep
    // doing so (the bot's routing relies on it: FoxQueue.Dispatch.cs). Read through request_sampler and
    // sampler_text below.
    std::optional<Sampler>        sampler;
    std::string                   sampler_word;
    std::optional<SigmaScheduler> scheduler;
    std::string                   scheduler_word;
};

// The sampler a family runs for `request` (plan DESIGN 9.2 E8): the named one, or `unnamed` when it named
// none. A word that names no sampler, or a sampler outside the family's menu (sampler_menu), is refused:
// JobFailure RequestInvalid, "invalid sampler '<word>' for <models> models". For the families that refuse
// (SDXL/SD15, Anima, MOSS).
Sampler request_sampler(const GenerateParams& request, ModelFamily family, Sampler unnamed, const char* models);
// The same rule without the throw: none where request_sampler refuses (a batch's membership tests).
std::optional<Sampler> family_sampler(const GenerateParams& request, ModelFamily family, Sampler unnamed);
// SDXL/SD15's schedule: Karras when the request named none, Normal or Karras as named; anything else is
// refused (RequestInvalid, "invalid scheduler '<word>' for SDXL models"). sdxl_scheduler_of: none instead.
SigmaScheduler sdxl_scheduler(const GenerateParams& request);
std::optional<SigmaScheduler> sdxl_scheduler_of(const GenerateParams& request);
// The words of the request's sampler and schedule for logs and records: the enum's word, the word as sent when
// it names none, or "" when the request named none.
std::string sampler_text(const GenerateParams& request);
std::string scheduler_text(const GenerateParams& request);

// The hires pass's picture size: the request's sides times hires_upscale, each rounded to the nearest
// multiple of `grid` (the family's pixel grid: SDXL 64, the UNet's three halvings of the /8 latent; Anima
// and MOSS 16). One formula for every family's decomposer, stages and planner.
std::pair<int, int> hires_ratio_size(const GenerateParams& req, int grid);
std::shared_ptr<const PreparedInpaint> prepare_sdxl_inpaint_host(const GenerateParams& req, c10::ScalarType dtype);


struct GeneratedImage {
    int width;
    int height;
    std::vector<uint8_t> rgb;
};

// §7.10.7 authoritative batch-compatibility predicate, pipeline-instance-free so
// the scheduler coalescer fuses by the SAME rules the executor enforces (every
// batch-relevant field must match; per-sample seed/prompt/cfg may differ). Only
// SDXL fuses in v1. SDXLPipeline::can_batch delegates to this.
// True when this request needs the regional or advanced-conditioning encode
// path — a regional prompt, composable ANDs, per-subprompt weights, or prompt
// scheduling on either side. The SINGLE-SHOT pipeline serves all of these with
// dedicated branches; the BATCHED executor has none of them, so this is what
// keeps such a request out of a fused pass. Both callers use this one function
// deliberately: they had already drifted once, and the single-shot path now
// cross-checks its own derivation against it.
bool generate_needs_advanced_cond(const GenerateParams& p);


// ---------- Pipeline abstract base ----------
//
// One Pipeline instance per (worker, model family). Lives for the worker's
// lifetime; binds to checkpoints lazily via set_checkpoint(). Generation
// happens on the worker's thread (synchronous; called by dispatcher).
class Pipeline {
public:
    virtual ~Pipeline() = default;

    virtual ModelFamily family() const = 0;

    // WHICH LANE OF ITS CARD this pipeline instance runs on (Lane::split_slot).
    //
    // Streamed components need a device copy PER LANE -- the streamed walk
    // (StreamedBlockSequence) re-binds block parameters in place and drives a module-member prefetcher,
    // so two lanes sharing one module corrupt each other's forward. This is how
    // that identity reaches ComponentStore::get.
    //
    // Every component request passes it, streamed or not: Model::slot_of()
    // collapses it to 0 unless the model reports streamed(), so a fully-resident
    // UNet is still shared by every lane and no call site has to decide. Getting
    // that decision wrong is precisely how a streamed family would inherit
    // shared-copy corruption by omission.
    [[nodiscard]] int  lane_slot() const noexcept { return lane_slot_; }
    void set_lane_slot(int s) noexcept { lane_slot_ = s; }

    // THE KEEP SET, PRODUCED BY THE STAGE (plan §9).
    //
    // Every family used to answer "what must survive the eviction I am about to
    // plan" from its own held tokens -- six re-inventions of one idea, which is
    // what Stage::keep_set() was specified to replace (the families'
    // ensure_vram_for_stage reservations are gone: the committed plan reserves).
    //
    // Installed here rather than threaded through ~10 pipeline signatures
    // because it is per-STAGE-INVOCATION state and a pipeline is per-LANE:
    // GpuRunner pops one stage at a time on a lane, and under parallel_stages
    // each lane owns its own pipeline object. Exactly one stage can be mid-run
    // against a given pipeline. (If that stops being true, revisit this.)
    void set_stage_keep(std::unordered_set<TenantId> keep) {
        stage_keep_ = std::move(keep);
    }
    [[nodiscard]] const std::unordered_set<TenantId>& stage_keep() const noexcept {
        return stage_keep_;
    }

    // stage_keep() UNIONED with tokens the pipeline holds directly.
    //
    // REQUIRED wherever a family registers its ledger entries under a LITERAL
    // label ("LTX-DiT", "LTX-Gemma3") or shares one master across checkpoints
    // (Anima Qwen3, VAE). Stage::keep_set() names components by
    // (family, subkind, LABEL), and the stage's label is the REQUEST model name
    // -- so for those families it matches nothing and resolves to an EMPTY set.
    //
    // An empty keep set does not fail loudly. It means the component a stage is
    // about to run is UNPINNED and can be evicted mid-forward, which surfaces as
    // rainbow/noise video output rather than an error. Pressure-dependent, so it
    // looks intermittent until the box gets busy.
    //
    // Invalid tokens are dropped: a component still loading has kInvalidToken,
    // and inserting 0 into the active set would be a silent wildcard.
    [[nodiscard]] std::unordered_set<TenantId> stage_keep_with(
        std::initializer_list<TenantId> extra) const {
        std::unordered_set<TenantId> out = stage_keep_;
        for (TenantId t : extra)
            if (t != kNoTenant) out.insert(t);
        return out;
    }

    // Bind the pipeline to a specific checkpoint. For multi-file families
    // (Z-Image) the dispatcher resolves and passes all relevant SafetensorsFile
    // handles; the pipeline picks what it needs from the bundle.
    struct Bundle {
        // A part a pipeline cannot run without. The dispatcher builds every bundle whole from the
        // registry's Ready files (resolve_bundle): there is no other file to fall back to.
        static const ModelSource& part(const ModelSource& source, const char* what) {
            if (!source) throw std::logic_error(std::string("pipeline bundle has no ") + what);
            return source;
        }
        // ZImage / Flux2: { "primary"=DiT-file, "vae"=VAE-file, "text_encoder"=TE-file }
        // SDXL          : { "sdxl_ckpt"=parsed checkpoint, "vae"=optional override file }
        // IDENTITY + HEADER, never bytes. These used to be shared_ptr<
        // SafetensorsFile>, opened for every file on every job in the
        // dispatcher; when SafetensorsFile stopped being an mmap and became a
        // full RAM read that meant ~34 GiB read per H3 submission just to
        // carry four handles around. A ModelSource is a path with a lazily
        // parsed header (no data read, no fd kept). CPU stages prepare selected
        // storage; .read() only returns that retained storage. See model_source.hpp.
        ModelSource                             primary;       // ZImage/Flux2/LTX/H3 DiT (NOT used by SDXL)
        ModelSource                             vae;           // ZImage/Flux2/LTX/H3 VAE — OR — SDXL standalone override
        ModelSource                             text_encoder;  // ZImage/Flux2/LTX/H3
        // LTX only: the 49-state text projection.
        ModelSource                             text_projection;
        // Connector payloads share the DiT header and content identity but
        // prepare only their selected tensor ranges on the CPU stage.
        ModelSource                             text_connectors;
        // MiniMax-H3 only: the audio autoencoder. Its own slot because H3 has
        // TWO autoencoders that are separately evictable components.
        ModelSource                             audio_vae;
        ModelSource                             h3_vdn_branch;
        ModelSource                             h3_vdn_adapter;
        ModelSource                             h3_adaln_curve_grid;
        std::string                             h3_auxiliary_identity;
        // MOSS-Image 8-step distilled variant only: the fp32 time MLP and
        // modulation biases that replace the base DiT's (time_embedding.safetensors).
        ModelSource                             moss_distill_time;
        std::shared_ptr<const SDXLCheckpoint>   sdxl_ckpt;     // SDXL only; const is load-bearing
        std::shared_ptr<const struct PreparedSdxlWeights> sdxl_prepared;
    };
    virtual void set_bundle(Bundle bundle) = 0;

    // Forget loaded GPU components so the next get_*() reloads pristine weights.
    // Used after LoRA-style in-place patching to ensure the next request starts
    // from a clean state.
    virtual void invalidate_loaded() = 0;


private:
    // Resolved keep tokens for the stage currently running against this
    // pipeline. Empty between stages, which is correct: nothing is mid-forward.
    std::unordered_set<TenantId> stage_keep_;
    // 0 until a Lane claims this pipeline (ensure_*_pipeline_for). 0 is also the
    // correct value for an unsplit card, so the default is never wrong.
    int lane_slot_ = 0;
};

// Source ownership belongs to an admitted stage and is released only after
// its asynchronous consumers complete; diagnostic stage records keep no pin.
struct PreparedHostStorage {
    std::shared_ptr<const PreparedAnimaImage> anima_image;
    // Metadata-only whole-source feasibility for later derived preparation.
    ModelSource::AdmissionCheck can_admit_additional;
    std::vector<std::shared_ptr<ModelBase>> owners;
    std::vector<std::shared_ptr<const void>> prepared_inputs;
    static void quarantine(std::shared_ptr<PreparedHostStorage> owner) noexcept {
        if (owner) owner->retained_after_failed_completion_.store(owner, std::memory_order_release);
    }
private:
    // Failed GPU completion cannot establish that DMA stopped reading these
    // allocations. Retain the already allocated ownership record itself.
    std::atomic<std::shared_ptr<PreparedHostStorage>> retained_after_failed_completion_;
};

// Immutable CPU preparation handed to every independently placed GPU stage.
class MossBakeSlot;
struct PreparedGenerateHost {
    ModelFamily family = ModelFamily::Unknown;
    std::string label;
    std::string request_signature;
    // canonical_stack_sig of the request's LoRAs: what the status advert names a baked
    // variant by (routing only; never an identity).
    std::string display_stack_sig;
    std::uint64_t attempt_id = 0;
    Pipeline::Bundle bundle;
    std::vector<std::pair<std::shared_ptr<const Weights>, float>> loras;
    // MOSS with a LoRA stack: the full-precision weights the stack is merged into.
    std::shared_ptr<const MossFullPrecision> moss_full_precision;
    // Diffusion text tokens are immutable CPU preparation, shared by planning
    // and execution. GPU placement never repeats BPE or prompt formatting.
    std::vector<std::int64_t> text_tokens;
    std::shared_ptr<const PreparedAnimaText> anima_text;
    std::shared_ptr<const PreparedH3Inputs> h3_inputs;
    std::shared_ptr<PreparedLoraPublication> text_lora_factors;
    std::shared_ptr<PreparedAnimaPublication> anima_dit_weights;
    // MOSS-Image: prompt tokens, the DiT and text-encoder host masters, and
    // the DiT's LoRA factors (the distillation adapter among them).
    std::shared_ptr<const PreparedMossText> moss_text;
    std::shared_ptr<PreparedMossPublication> moss_dit_weights;
    std::shared_ptr<PreparedMossPublication> moss_text_weights;
    std::shared_ptr<PreparedLoraPublication> dit_lora_factors;
    // A LoRA stack the DiT stage merges on its card (moss_pipeline.hpp).
    std::shared_ptr<MossBakeSlot> moss_bake;
};

// Forge-style auto-detection on a SDXL checkpoint state_dict.
// (SDXLMarkers + detect_sdxl_markers REMOVED — declared and defined, zero callers.)

}  // namespace foxburrow
