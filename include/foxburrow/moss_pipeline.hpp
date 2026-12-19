#pragma once

// foxburrow::MossPipeline — MOSS-Image (OpenMOSS): Qwen3.5-9B text encoder,
// the 5B single-stream DiT and the FLUX.2 autoencoder.
//
// Stages (stage_decomposers.cpp, MossStageDecomposer):
//   moss_text_encode   every distinct prompt of the request through Qwen3.5,
//                      packed into one [1, tokens, 4096] tensor
//   moss_init_latent   seeded noise (variation seeds), or the img2img / inpaint
//                      source encoded and mixed at the schedule's first sigma
//   moss_dit_sample    the sampler: the release schedule (shift 5 snapped to the
//                      training grid), or ComfyUI's sgm_uniform when the request
//                      names it (scheduler "sgm_uniform"), with CFG and the negative branch's block-22
//                      skip, any flow sampler of the menu, prompt scheduling,
//                      composable AND, LoRA, emphasis; or the 8-step data-space DMD
//                      sampler of a distilled model (no CFG)
//   moss_vae_decode    FLUX.2 decode (BN + 2x2 patch undone, tiled when planned)
//   moss_finalize      PNG
// plus the hires and enhance branches (ESRGAN or latent upscale, re-encode,
// re-noise, hires denoise) and the inpaint conditioning stage.
//
// Memory: every GPU stage's plans are an exact Meta replay of this pipeline's
// own code (component_plans), as for SDXL/Anima/H3: resident weights from the
// prepared host masters, activations, workspaces, VAE tile ladder, attention
// query tiles, LoRA factors.

#include "foxburrow/anima_image.hpp"
#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/weight_disk_cache.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/plan_template.hpp"

#include <torch/torch.h>

#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

namespace foxburrow {

struct Qwen3Tokenizer;
class Stage;
class Gpu;
class Qwen35TextEncoderImpl; struct Qwen35TextEncoder;
class MossDiTImpl;           struct MossDiT;
class Flux2VAEImpl;          struct Flux2VAE;

// ---- configuration ([dirs] moss + [moss]) -----------------------------------
struct MossSettings {
    std::filesystem::path dir;
    std::string text_encoder = "qwen3.5_9b_int8_convrot.safetensors";
    std::string vae = "flux2-vae.safetensors";
    std::string tokenizer = "tokenizer/tokenizer.json";
    // The DMD 8-step distillation: lora.safetensors (rank-128, unmerged),
    // time_embedding.safetensors (fp32 time MLP + modulation biases) and
    // dataspace.safetensors (latent mix Q, step codes), in this subdirectory.
    // Each DiT is also offered as <stem><distill_suffix> when the files exist.
    std::string distill_dir = "dmd";
    std::string distill_suffix = "8step";
    // The edit adapter: the LoRA a request's reference pictures are read
    // through (the released DiT reads none). Moss-Image-Edit's layout (chinoll):
    // MossDiTImpl::prepare_references. A file inside `dir`, or an absolute
    // path; empty: reference pictures are refused.
    std::string edit_adapter;
    // The layout the edit adapter was trained with: where its references sit
    // against the picture (MossReferenceCache::at_image_frame). "text_start":
    // Moss-Image-Edit (chinoll). "image_frame": ai-toolkit's MOSS-Image edit
    // training (e.g. MOSS-Image-Edit-HQ).
    std::string edit_layout = "text_start";
    // The release's negative-branch block skip (zero-based; empty disables).
    std::vector<int> uncond_skip_layers{22};
    // The same for a request with reference pictures (an edit): none. The skip
    // sharpens texture, which on an edit is mottle in the flat areas it keeps.
    std::vector<int> edit_uncond_skip_layers;
    // Guidance interval (NVIDIA arXiv 2404.07724): CFG only on this fraction of
    // the steps; [0, 1] = every step (the release). Off by default: MOSS was
    // released with CFG on every step and no measured interval.
    double cfg_interval_low = 0.0, cfg_interval_high = 1.0;
    // Quantized joint attention in the DiT (see MossDiTImpl::sage).
    bool sage = true;
    // First-Block-Cache step skipping ([moss] fbcache*; fbcache.hpp). Off unless
    // set, and a request's own "fbcache" wins: it changes the output.
    bool   fbcache                  = false;
    double fbcache_threshold        = 0.15;
    int    fbcache_warmup           = 4;
    int    fbcache_max_consec_skips = 2;
    int    fbcache_taylor_order     = 1;
    // [moss-full-precision]: each INT8 DiT file's full-precision source (by file
    // name), which a LoRA stack is merged into before quantising once.
    struct FullPrecision {
        std::string weights;
        std::vector<std::pair<std::string, float>> loras;
    };
    std::map<std::string, FullPrecision> full_precision;
};
void set_moss_settings(MossSettings settings);
MossSettings moss_settings();

// The weights a LoRA stack is merged into ([moss-full-precision]): the bf16 file
// an INT8 DiT was quantised from, with the LoRAs that file merged in before it
// was quantised (an 8-step file's DMD), as tools/moss_bake_lora.py merged them.
// A stack merged into the INT8 weights themselves loses most of itself: every
// INT8 weight sits exactly on its grid, and a LoRA's change to it is mostly
// under half a step, so requantising rounds it straight back (measured
// 2026-12-02 on a user's style LoRAs: 51-56% of the change kept, 80-87% error).
struct MossFullPrecision {
    ModelSource weights;                                  // its block linears ("layers.")
    std::vector<std::pair<ModelSource, float>> loras;
};
// This DiT file's full-precision source, or nullptr when the config names none.
std::shared_ptr<const MossFullPrecision> moss_full_precision_of(const std::filesystem::path& dit);
// The content of every part: what a merge from it is keyed by.
std::string moss_full_precision_identity(const MossFullPrecision& full);
// The source's files, read into host RAM by the job's host preparation.
struct MossFullPrecisionFiles {
    std::shared_ptr<const MossFullPrecision> sources;
    std::shared_ptr<SafetensorsFile> weights;
    std::vector<std::shared_ptr<SafetensorsFile>> loras;
};
// The job's full-precision source as its host preparation read it.
std::shared_ptr<const MossFullPrecisionFiles> read_moss_full_precision(const PreparedGenerateHost& prepared);
// Every file [moss-full-precision] names, resolved, each once.
std::vector<std::filesystem::path> moss_full_precision_files();
// EVERY file the [moss] settings name by path, each once: the text encoder, the VAE, the distillation's
// three, the edit adapter and the full-precision files. They are the registry's (each a root of its own
// where it lies outside the walked directories): found, hashed and kept across restarts as every file is.
std::vector<std::filesystem::path> moss_named_files();
// Throws, naming it, when [moss-full-precision] names a file that is not there (a configuration error,
// said at start). That a DiT has an entry at all is asked when a job needs it (resolve_bundle).
void check_moss_full_precision();
std::filesystem::path moss_path(const std::string& relative);
// The distilled variant's own step count (its data space has one code per step).
inline constexpr int kMossDistillSteps = 8;
// The distilled variant's base DiT stem, or empty when `name` is no distilled name.
std::string moss_distilled_base(const std::string& name);
// The three files of the run-time distillation (empty when it is not configured), and whether the
// registry holds all three ready.
std::vector<std::filesystem::path> moss_distill_files();
bool moss_distill_available();
// Whether this burrow reads MOSS reference pictures: its edit adapter is
// configured and the file is there. The adapter rides the LoRA stack of every
// request that carries references, as the distillation adapter rides a
// distilled variant's.
bool moss_edit_available();
std::filesystem::path moss_edit_adapter();
// A DiT file with a distillation baked in (tools/moss_bake_lora.py) names its
// step count in its __metadata__ (foxburrow_moss_steps); 0 for any other file.
// It then runs that many steps at CFG 1 with Euler in every pass (base,
// img2img, hires, enhance), whatever the request asks. Reads the header only.
int moss_baked_steps(const ModelSource& dit);
// What every listing and lookup offers a DiT file as (one decision for the
// inventory, the ops advertisement and find_checkpoint): its baked step count
// (0: a plain DiT), or nullopt when its header cannot be read, and then it is
// not offered at all.
std::optional<int> moss_offered_steps(const std::filesystem::path& dit);
// The names a MOSS DiT file is offered under: its own and, when its 8-step
// run-time variant is offered, that variant's; none for a file whose header
// cannot be read. One definition for the advertisement (models_available) and
// the configuration's `moss_checkpoints` group.
std::vector<std::string> moss_offered_names(const std::string& name, const std::filesystem::path& dit);
// Whether "<stem><distill_suffix>" (the run-time 8-step variant) is offered
// for this file: the distillation files are present and the file is a plain,
// readable DiT (a baked file is already distilled).
bool moss_variant_offered(const std::filesystem::path& dit);
std::shared_ptr<const Qwen3Tokenizer> moss_tokenizer();

// ---- CPU preparation ----------------------------------------------------------
struct PreparedMossPrompt {
    std::string text;
    std::vector<std::int64_t> ids;      // the templated prompt's tokens
    std::vector<float> bias;            // per token, log(emphasis); empty when none
    std::int64_t offset = 0;            // row in the packed encode
};
struct PreparedMossSchedule {
    int steps = 0;
    std::vector<std::pair<int, std::size_t>> positive, negative;   // (end step, prompt)
    // A composed prompt (a AND b): each part's own schedule, in the parts' order;
    // empty for a part that is one prompt throughout.
    std::vector<std::vector<std::pair<int, std::size_t>>> composed;
};
struct PreparedMossText {
    std::vector<PreparedMossPrompt> prompts;
    std::int64_t tokens = 0;
    std::size_t positive = 0, negative = 0;
    PreparedMossSchedule base, hires;
    bool composable = false;
    std::vector<std::pair<float, std::size_t>> composable_prompts;
    // A baked distilled DiT (moss_baked_steps): every stage runs it at these
    // steps, CFG 1 and Euler, whatever its own copy of the request says.
    int fixed_steps = 0;
};
// `distilled`: the request runs the 8-step distilled sampler (at most 8 steps).
// `fixed_steps`: the DiT file's baked step count (0: none).
std::shared_ptr<const PreparedMossText> prepare_moss_text(const GenerateParams& request,
                                                          const Qwen3Tokenizer& tokenizer, bool distilled,
                                                          int fixed_steps = 0);

// A prepared host master: the component's tensors under its module names.
class PreparedMossWeights final : public HostOnlyModel {
public:
    PreparedMossWeights(ContentKey key, Weights value)
        : HostOnlyModel(std::move(key)), weights(std::move(value)) {}
    const Weights weights;
    // A baked DiT master only: the checkpoint and the display signature of the stack
    // merged into it (canonical_stack_sig), which the status advert's warm_baked
    // names it by. Set before the master is published; empty for every other master.
    std::string baked_checkpoint, baked_lora_sig;
    std::size_t host_bytes() const noexcept override { return weights.bytes(); }
    void for_each_host_alloc(const HostAllocationVisitor& visitor) const override {
        weights.for_each_host_alloc(visitor);
    }
};
class PreparedMossPublication {
public:
    void publish(const std::shared_ptr<PreparedMossWeights>& value) { std::lock_guard lock(mu_); value_ = value; }
    std::shared_ptr<PreparedMossWeights> snapshot() const { std::lock_guard lock(mu_); return value_.lock(); }
private:
    mutable std::mutex mu_;
    std::weak_ptr<PreparedMossWeights> value_;
};
struct MossHostPlan {
    // The master the request runs (the baked one when it carries a stack) and
    // the clean DiT master it is built on.
    ContentKey key, clean_key;
    std::size_t destination_bytes = 0, peak_bytes = 0;
    // The LoRA stack merged into the DiT (moss_bakes_dit_loras): the factors the
    // merge reads, and the card working set of its largest module.
    std::optional<LoraFactorPlan> bake;
    std::size_t device_bytes = 0;
};
// Whether a request's DiT LoRAs are merged into its DiT (a baked master, one
// per stack, the size of the clean one on the card) rather than applied as
// factors at run time. Every full DiT bakes; the run-time distilled variant
// keeps its factors (its fp32 adapter delta is finer than an INT8 row holds).
bool moss_bakes_dit_loras(const PreparedGenerateHost& prepared);
MossHostPlan plan_moss_dit_weights(const PreparedGenerateHost& prepared);
// The clean DiT master.
std::shared_ptr<PreparedMossWeights> prepare_moss_dit_weights(const PreparedGenerateHost& prepared);
// A stack's baked master from the host pool, or null.
// The baked DiT masters this burrow can serve without a merge, as (checkpoint,
// display stack signature): those in host RAM and those in the disk cache. The
// status advert's warm_baked.
std::vector<std::pair<std::string, std::string>> moss_baked_variants();
// The disk cache of baked DiT masters: an instance of the shared cache of
// derived weights (weight_disk_cache.hpp), files "mossbake-<clean DiT>-dit-
// <baked key>.safetensors" in [dirs] cache holding only the merged tensors,
// enabled and capped by [caches] moss_bake_disk_cache_gib. main() sets its
// directory, configures it and drains it at shutdown.
WeightDiskCache& moss_bake_cache();
std::shared_ptr<PreparedMossWeights> find_moss_baked_dit(const PreparedGenerateHost& prepared,
                                                         const MossHostPlan& plan);
// A stack's baked master read from the disk store into the host pool (no
// merge), or null when the store has none (or held a file it had to reject).
std::shared_ptr<PreparedMossWeights> load_moss_baked_dit(const PreparedGenerateHost& prepared,
                                                         const MossHostPlan& plan);
// A stack in neither: its DiT stage merges it on its own card as it loads the
// clean DiT (the card keeps the merged DiT, keyed as the baked master, and the
// job runs on it), then pulls the merged modules back once into the host RAM
// funded here, the baked master. Set by the DiT's storage preparation.
struct MossPendingBake {
    MossHostPlan plan;
    std::shared_ptr<ModelPool::HostReservation> fund;
    // The full-precision weights the stack is merged into (read by the host preparation).
    std::shared_ptr<const MossFullPrecisionFiles> full;
};
class MossBakeSlot {
public:
    void set(std::shared_ptr<MossPendingBake> pending) { std::lock_guard lock(mu_); pending_ = std::move(pending); }
    std::shared_ptr<MossPendingBake> pending() const { std::lock_guard lock(mu_); return pending_; }
    // The merge is done: its master is held for the job's remaining stages.
    void complete(std::shared_ptr<PreparedMossWeights> baked) {
        std::lock_guard lock(mu_);
        if (pending_) clean_key_ = pending_->plan.clean_key;
        pending_.reset();
        baked_ = std::move(baked);
    }
    // The merged master of `clean`, once this job's merge is done: a stage
    // planned before it finished (on the clean master) runs this instead.
    std::shared_ptr<PreparedMossWeights> baked_for(const ContentKey& clean) const {
        std::lock_guard lock(mu_);
        return baked_ && clean_key_ == clean ? baked_ : nullptr;
    }
private:
    mutable std::mutex mu_;
    std::shared_ptr<MossPendingBake> pending_;
    std::shared_ptr<PreparedMossWeights> baked_;
    ContentKey clean_key_;
};
MossHostPlan plan_moss_text_weights(const PreparedGenerateHost& prepared);
std::shared_ptr<PreparedMossWeights> prepare_moss_text_weights(const PreparedGenerateHost& prepared,
                                                               const MossHostPlan& plan);
LoraFactorPlan plan_moss_dit_lora(const PreparedGenerateHost& prepared);
std::shared_ptr<const PreparedLoraFactors> prepare_moss_dit_lora(const PreparedGenerateHost& prepared,
                                                                 const LoraFactorPlan& plan);
// The source tensors a MOSS component reads at a dtype other than the file's.
c10::ScalarType moss_host_tensor_dtype(const PreparedGenerateHost& prepared, const ModelSource& source,
                                       const std::string& key, c10::ScalarType stored);

// The distilled sampler's data-space constants.
struct MossDistillSpace {
    torch::Tensor mix;      // [128, 128] fp32
    std::vector<double> step_codes;
};
std::shared_ptr<const MossDistillSpace> moss_distill_space();   // its file's current version

// The sizes a MOSS stage reads from its request and prepared prompt rather than from its inputs: the patched
// latent's sides (/16 pixels) of the request and of its hires target, and each prepared prompt's token count
// (PreparedMossText::prompts order; the packed text's length and every offset are their sums). The request's
// at run time (MossPipeline::request_sizes); a plan's trace hands its symbols to resource_plans (design §11).
struct MossStageSizes {
    plan::Dim latent_h, latent_w, hires_h, hires_w;
    std::vector<plan::Dim> prompt_tokens;
    // An "only masked" inpaint's box in the canvas (the prepared picture's; a plan's symbols in a trace).
    std::optional<InpaintBox> box;
    // The stage's CPU-prepared picture at its own size (an enhance source, a reference picture); 0 without one.
    plan::Dim picture_h, picture_w;
    // A denoise stage's reference latents (h, w each, in order): a plan's symbols; empty elsewhere (the DiT
    // reads them from its inputs, so only a plan's input shapes need them).
    std::vector<std::pair<plan::Dim, plan::Dim>> references;
    plan::Dim offset(std::size_t prompt) const;   // the prompt's row in the packed text (prompt_tokens.size(): its length)
};

// ---- the pipeline -------------------------------------------------------------
class MossPipeline : public Pipeline {
public:
    MossPipeline(torch::Device device, c10::ScalarType dtype);
    ~MossPipeline() override;

    ModelFamily family() const override { return ModelFamily::Moss; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;

    // The prepared masters a stage runs, snapshotted once for its key, trace, components and owners: the text
    // master (the text stage), and the DiT (a denoise stage): the prepared master, or the job's merged master
    // once its merge is done (then no factors); `merging` when this stage merges a pending bake as it loads the
    // clean master, and `identity` the card copy's key (the baked master's when merging).
    struct Masters {
        std::shared_ptr<PreparedMossWeights> text;
        std::shared_ptr<PreparedMossWeights> master;
        std::shared_ptr<const PreparedLoraFactors> factors;
        std::shared_ptr<MossPendingBake> pending;
        bool merging = false;
        ContentKey identity;
    };
    static Masters masters(const PreparedGenerateHost& prepared, const std::string& op, const GenerateParams& request);
    // One draft per alternative. `metadata`: the stage's inputs on Meta (fb::meta_input at the template's sizes,
    // or fb::meta_like); `sizes`: the trace's MossStageSizes (null: the request's own). `traced`: the plans
    // the drafts were traced into, alive until plan_stage returns (draft_of). A denoise draft's compute and
    // invocations are its replay's, and its forward count the replay's forwards: the plan's finish scales
    // them to the run (scale_denoise_plans), the reference pass (once a stage) left as it is.
    // `only`: the one tiling candidate to trace (a plan request's own: plan_candidates); null: every one, in
    // order (the size sweeps, which take the plans as they are).
    // `measured`: the weights' measurement shared by one stage's candidates (plan_measurement: made by the
    // first trace to ask, read by the others); null: this call's own.
    struct PlanMeasurement;
    static std::shared_ptr<PlanMeasurement> plan_measurement();
    static std::vector<plan::PlanDraft> resource_plans(const Stage& stage, const Gpu& card,
        const std::vector<torch::Tensor>& metadata, const MossStageSizes* sizes, const GenerateParams& request,
        int width, int height, std::deque<StageResourcePlan>& traced, const Masters* masters = nullptr,
        const TileCandidate* only = nullptr, PlanMeasurement* measured = nullptr);
    // The tiling candidates of `op`'s stage for this request (tile_candidates over its VAE's ladder; the one
    // untiled candidate for a stage that runs no VAE). A reference is encoded at its own picture's size.
    static std::vector<TileCandidate> plan_candidates(const std::string& op, const Gpu& card,
                                                      const GenerateParams& request, int width, int height);
    // A denoise plan's replay scaled to the run (resource_plans): its compute and invocations by the run's
    // forwards over the replay's (its forward_count), but their once-a-stage part (the reference pass), and the
    // run's forward count.
    static void scale_denoise_plans(std::vector<StageResourcePlan>& plans, const GenerateParams& request, bool hires);
    // A plan's components (the cached plans hold none: design §5.6, P1f): the op's text encoder, DiT (the
    // masters' identity; a streamed plan's master at its depth) and VAE, named from the job's contents.
    static std::vector<ContentKey> plan_components(const Stage& stage, const GenerateParams& request,
        const Masters& masters, const StageResourcePlan& plan);
    // The request's MossStageSizes (its prompts: the prepared host's MOSS text; none without one).
    static MossStageSizes request_sizes(const GenerateParams& req);
    // The smallest VAE tile edge a MOSS decode or encode tries (vae_tile_ladder): the FLUX.2 VAE's.
    static constexpr int min_vae_tile(bool) { return kFlux2VaeMinTile; }   // (encode and decode)

    torch::Device device() const;

    struct InpaintConditioning { torch::Tensor clean, keep; };
    struct InitLatentOutput { torch::Tensor noise; InpaintConditioning inpaint; };

    torch::Tensor stage_text_encode(const GenerateParams& req);
    InitLatentOutput stage_init_latent(const GenerateParams& req);
    // `hires_canvas`: at the hires pass's size (the inpaint-encode stage), else the base's (the init latent).
    InpaintConditioning stage_inpaint_encode(const GenerateParams& req, bool hires_canvas);
    // `references`: the request's reference pictures as latents (stage_ref_encode), in order.
    torch::Tensor stage_dit_sample(const GenerateParams& req, const torch::Tensor& text,
                                   const torch::Tensor& x_init, const InpaintConditioning& inpaint,
                                   const std::vector<torch::Tensor>& references = {});
    torch::Tensor stage_dit_sample_hires(const GenerateParams& req, const torch::Tensor& text,
                                         const torch::Tensor& x_init, const InpaintConditioning& inpaint,
                                         const std::vector<torch::Tensor>& references = {});
    // One reference picture (the stage's CPU-prepared one) as a clean latent [1, 128, h, w].
    torch::Tensor stage_ref_encode(const GenerateParams& req);
    // The most reference pictures a request carries (the edit LoRAs are trained with up to four).
    static constexpr std::size_t kMaxReferences = 4;
    // The size a reference picture of the given size is encoded at: its longer
    // edge at most `limit` (0: kReferenceEdge), each edge the nearest multiple
    // of 16 (Moss-Image-Edit's resize_image: no crop, no border, never enlarged).
    static std::pair<int, int> reference_size(int width, int height, int limit = 0);
    // The longer edge the edit adapter's references were trained at, and the
    // longest a request may ask for (GenerateParams::ref_max_edge).
    static constexpr int kReferenceEdge = 1024;
    static constexpr int kMaxReferenceEdge = 2048;
    // The operation of the stage that encodes reference `index`, and the index of such an operation (-1: not one).
    static std::string reference_op(std::size_t index);
    static int reference_index(const std::string& op);
    torch::Tensor stage_vae_decode(const GenerateParams& req, const torch::Tensor& latent);
    GeneratedImage stage_pack_image(const GenerateParams& req, const torch::Tensor& image);
    torch::Tensor stage_decode_init_pixels(const GenerateParams& req);
    torch::Tensor stage_esrgan_upscale(const GenerateParams& req, const torch::Tensor& base);
    torch::Tensor stage_hires_encode(const GenerateParams& req, const torch::Tensor& upscaled);
    torch::Tensor stage_hires_init(const GenerateParams& req, const torch::Tensor& base_latent);
    torch::Tensor stage_encode_init_only(const GenerateParams& req);

    // The hires target, /16 pixels (even /8 latent for the 2x2 patch).
    static std::pair<int, int> hires_size(const GenerateParams& req);
    // A picture side's latent extent: a sixteenth, rounded to nearest, at least 1 (every MOSS site's one rule).
    static int latent_extent(int pixels);

private:
    Qwen35TextEncoder& load_text(const PreparedGenerateHost& prepared);
    MossDiT& load_dit(const PreparedGenerateHost& prepared);
    Flux2VAE& load_vae();
    void release_text();
    void release_dit();
    void release_vae();
    torch::Tensor run_sampler(const GenerateParams& req, const torch::Tensor& text, const torch::Tensor& x_init,
                              const InpaintConditioning& inpaint, bool hires,
                              const std::vector<torch::Tensor>& references);
    torch::Tensor encode_pixels(const torch::Tensor& pixels);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The sigma schedule a MOSS denoise walks (base or hires, truncated by its
// strength), shared by the init-latent mix and the sampler.
std::vector<double> moss_schedule(const GenerateParams& req, bool hires);

}  // namespace foxburrow
