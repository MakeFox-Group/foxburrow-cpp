#include "foxburrow/plan_access.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/diffusion_text_model.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/pinned_staging.hpp"
// anima_pipeline.cpp — production pipeline for the Anima (Cosmos-Predict2-2B) family.
//
// Mirrors ZImagePipeline's stage structure, but:
//   * Per-stage resident/streamed alternatives use the shared model cache and
//     block prefetcher; the committed resource plan owns the representation.
//   * Classifier-free guidance: the text-encode stage carries BOTH pos and neg
//     conditioning (Qwen3 hidden + T5 ids) forward to dit-sample.
//
// The recipe here is byte-for-byte the one validated in test_anima.cpp against
// ComfyUI (DiT cos=1.0 every stage; qwen post-final-norm cos>0.9998).
//
// (The old TODO listing LoRA, variation-seed slerp, img2img and hires as "none
//  implemented" was stale — all four are implemented. Variation seed was the
//  last of them and went through a bare torch::randn, so subseed/subseed_strength
//  reached this family and were silently dropped; it now uses the shared
//  build_init_noise_for like SDXL, Z-Image and Flux2.)
// (The per-call CUDA generator TODO is also done: make_job_generator gives each
//  job its own generator, which is what makes concurrent lanes safe here.)

#include "foxburrow/residency.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/dtype.hpp"

#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/component_id.hpp"           // payload_hash_of / content_tag
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/component_model.hpp"       // ComponentStore / ComponentModel masters
#include "foxburrow/sdxl_components.hpp"       // pooled checkpoint host tier (baked DiT bags)
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include "foxburrow/cost_model.hpp"             // vram_coeff::kAnimaDitGateBpp
#include "foxburrow/cosmos_dit.hpp"
#include "foxburrow/anima_image.hpp"
#include "foxburrow/fp8_native.hpp"        // has_fp8_tensorcores (sm_89+ gate)
#include <cstring>
#include <limits>
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/lora.hpp"                    // bake_module_inplace (GPU-resident LoRA bake)
#include "foxburrow/noise_blend.hpp"            // make_job_generator (per-job stochastic sampler RNG)
#include "foxburrow/realesrgan.hpp"             // rrdbnet_tiled_forward (hires)
#include "foxburrow/qwen3_encoder.hpp"          // Qwen3Model + qwen_module_cache()
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/qwenimage_vae.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_manifest.hpp"
#include "foxburrow/weight_transfer.hpp"
#include "foxburrow/sampler.hpp"                // sample()/parse_sampler/sampler_supported — flow-match reuse
#include "foxburrow/stage_bus.hpp"              // stage_model_or, LoraBakeScope, ComponentLoadScope
#include "foxburrow/stage_kind.hpp"             // StageKind::LOAD_DIT / LOAD_VAE / APPLY_LORA
#include "foxburrow/t5_tokenizer.hpp"
#include "foxburrow/tokenization.hpp"            // parse_attention (A1111 emphasis) + PromptFragment
#include "foxburrow/regional.hpp"                // regional prompting (ADDCOL/ADDROW, attn mode)
#include "foxburrow/tiled_vae.hpp"               // tiled_vae_decode / tiled_vae_encode_mean (Wan/Qwen)
#include "foxburrow/vae_tile_selector.hpp"       // pick_vae_tile_encode/decode — cost-scored, driver-truth
#include "foxburrow/fbcache.hpp"                 // First-Block-Cache — per-gen DiT block-skip acceleration
#include "foxburrow/runtime_tuning.hpp"          // INI [anima] toggles (fp8, cfg-interval)
#include "foxburrow/upscaler_cache.hpp"         // global_upscaler_cache (RealESRGAN hires)

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>   // at::cuda::getDeviceProperties (fp8 per-arch key)
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <optional>
#include <random>
#include <unordered_set>
#include <vector>

namespace foxburrow {

namespace {

// Wan2.1 per-channel latent normalization (latent_formats.Wan21, scale_factor=1.0).
// The DiT works in the normalized z-space; the VAE wants the raw latent:
//   process_out (DiT -> VAE):  x_vae = z * std + mean
const std::vector<float> kLatMean = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f};
const std::vector<float> kLatStd = {
     2.8184f,  1.4541f,  2.3275f,  2.6558f,  1.2196f,  1.7708f,  2.6052f,  2.0743f,
     3.2687f,  2.1526f,  2.8652f,  1.5579f,  1.6382f,  1.1253f,  2.8251f,  1.9160f};

// Anima's default schedule: SGM-uniform on ModelSamplingDiscreteFlow(shift=3.0,
// multiplier=1.0) (flow_sgm_uniform_sigmas). multiplier=1.0 => the DiT is fed
// t == sigma directly.
std::vector<double> make_sigmas(int steps) { return flow_sgm_uniform_sigmas(steps, 3.0); }

// Regularized incomplete beta I_x(a,b) — Numerical Recipes continued fraction.
double betacf(double a, double b, double x) {
    const int MAXIT = 200; const double EPS = 3e-12, FPMIN = 1e-300;
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::abs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d; double h = d;
    for (int m = 1; m <= MAXIT; ++m) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::abs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (std::abs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::abs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (std::abs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d; const double del = d * c; h *= del;
        if (std::abs(del - 1.0) < EPS) break;
    }
    return h;
}
double reg_betainc(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
                               + a * std::log(x) + b * std::log(1.0 - x));
    return (x < (a + 1.0) / (a + b + 2.0)) ? bt * betacf(a, b, x) / a
                                           : 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}
// Inverse regularized incomplete beta (= scipy.stats.beta.ppf) via bisection.
double betaincinv(double a, double b, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (reg_betainc(a, b, mid) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}
// beta57 schedule: ComfyUI's beta_scheduler with alpha=0.5, beta=0.7 mapped onto
// the rectified-flow sigma curve. Front-loaded decay → more low-noise steps.
std::vector<double> make_beta57_sigmas(int steps) {
    std::vector<double> sig;
    sig.reserve(steps + 1);
    for (int i = 0; i < steps; ++i) {
        const double u = 1.0 - static_cast<double>(i) / steps;   // 1 - linspace(0,1,steps,endpoint=False)
        const double frac = betaincinv(0.5, 0.7, u);             // inverse beta CDF → schedule fraction
        sig.push_back(flow_time_shift(3.0, frac));                // flow sigma at that fraction
    }
    sig.push_back(0.0);
    return sig;
}

// Karras schedule (k-diffusion get_sigmas_karras, rho=7) over this model's flow
// sigma range, as ComfyUI's "karras" scheduler computes it for
// ModelSamplingDiscreteFlow(shift=3): sigma_max = 1.0 and sigma_min = the shifted
// first of its 1000 timesteps. Spends more of the steps at low noise.
std::vector<double> make_karras_sigmas(int steps) {
    const double rho = 7.0;
    const double sigma_max = 1.0;
    const double sigma_min = flow_time_shift(3.0, 1.0 / 1000.0);
    const double max_inv = std::pow(sigma_max, 1.0 / rho);
    const double min_inv = std::pow(sigma_min, 1.0 / rho);
    std::vector<double> sig;
    sig.reserve(steps + 1);
    for (int i = 0; i < steps; ++i) {
        const double ramp = steps > 1 ? static_cast<double>(i) / (steps - 1) : 0.0;
        sig.push_back(std::pow(max_inv + ramp * (min_inv - max_inv), rho));
    }
    sig.push_back(0.0);
    return sig;
}

// The rectified-flow sigma trajectory the DiT sampling walks, honoring `scheduler`
// (default, beta57 or karras) AND — for img2img/hires — truncated to start partway down the
// schedule per `strength`. Both the init-latent mix (which needs sigma_start) and the
// sampler (which walks the whole vector) call this so they agree by construction.
// `truncate=false` returns the full [steps+1] schedule; truncate keeps the low-noise
// SUFFIX: strength=1 → full schedule, strength=0.5 → start at the midpoint. Denoise
// from sigmas[start_idx] down to the trailing 0.0.
//
// FORGE t_enc math — the same expression SDXL uses for BOTH its img2img and its
// hires pass. This comment used to claim "Forge t_enc math" while the code below
// spelled `round((1-strength)*(N-1))`, which is the form Forge does NOT use and
// the one SDXL was explicitly moved off (pipeline.cpp:1936-1947, which records
// that at denoise=0.5 over 6 steps img2img ran 4 denoise steps and hires ran 3).
// Anima had inherited the wrong spelling, so the SAME user-facing denoise value
// ran one fewer step here than on SDXL, and strength=0 degenerated to a
// 1-element schedule with zero denoise steps where SDXL still runs one.
//
// NOTE: this CHANGES Anima img2img/hires output for a given denoise value — it
// now means what it means everywhere else. Visible change, not a refactor,
// exactly as the SDXL convergence was.
std::vector<double> build_anima_schedule_core(const std::string& scheduler, int steps,
                                              float strength, bool truncate) {
    std::string sched_norm;
    for (char c : scheduler)
        if (c != ' ' && c != '-' && c != '_')
            sched_norm += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    auto sig = sched_norm == "beta57" ? make_beta57_sigmas(steps)
             : sched_norm == "karras" ? make_karras_sigmas(steps)
             : make_sigmas(steps);
    if (truncate) {
        const float s = std::clamp(strength, 0.0f, 1.0f);
        const int   N = static_cast<int>(sig.size());   // steps + 1
        const int   steps_n = N - 1;
        const int   t_enc   = static_cast<int>(std::min(s, 0.999f)
                                               * static_cast<float>(steps_n));
        const int   start_idx = std::clamp(steps_n - t_enc - 1, 0, N - 1);
        sig.erase(sig.begin(), sig.begin() + start_idx);
    }
    return sig;
}

// The schedule this request asked for, or "" for Anima's default. GenerateParams
// carries SDXL's "karras" default when the request names none; only an explicit
// scheduler selects a non-default Anima schedule.
const std::string& anima_scheduler(const GenerateParams& req) {
    static const std::string kDefault;
    return req.scheduler_requested ? req.scheduler : kDefault;
}

// Base pass: truncate only for img2img (init_image present), keyed on denoising_strength.
std::vector<double> build_anima_schedule(const GenerateParams& req, int steps) {
    return build_anima_schedule_core(anima_scheduler(req), steps, req.denoising_strength,
                                     /*truncate=*/!req.init_image.empty());
}

// Hires pass: ALWAYS truncated — the hires pass is an img2img on the upscaled base
// latent — keyed on hires_denoise + hires_steps (falls back to steps, then 30).
std::vector<double> build_anima_hires_schedule(const GenerateParams& req) {
    const int steps = req.hires_steps > 0 ? req.hires_steps
                                          : (req.steps > 0 ? req.steps : 30);
    return build_anima_schedule_core(anima_scheduler(req), steps, req.hires_denoise,
                                     /*truncate=*/true);
}

// Separable Gaussian blur over H,W of a [1,1,H,W] mask (replicate-padded), for the inpaint
// mask_blur (Forge parity — feathers the mask edge). sigma is in pixels; mask_blur is the radius.
// (anima_mask_gauss_blur DELETED — it was a divergent re-paste of the SDXL feather:
// sigma = mask_blur*0.5 + radius = ceil(3*sigma) + REPLICATE padding, i.e. the PIL
// *fill* convention rather than the A1111/cv2 mask-blur one. For the default
// mask_blur=10 that feathered at sigma 5 where SDXL used 10 — a visibly weaker
// feather for the same user parameter. All call sites now use the shared
// inpaint_common::mask_feather, which takes mask_blur directly as sigma.)

// ── inpaint_full_res ("only masked") crop helpers ──────────────────────────────────────────
// Ported 1:1 from the SDXL pipeline (A1111 masking.py). PIL getbbox() + pad clamp on a [1,1,H,W]
// float mask (1=repaint); x2/y2 EXCLUSIVE; false on an all-black mask.
// (anima_crop_region removed — byte-identical to the SDXL original, now shared as
//  inpaint_common::crop_region.)
// Grow the crop box to the processing aspect ratio (masking.expand_crop_region, verbatim).
// (anima_expand_region removed — logic-identical to the SDXL original, now shared as
//  inpaint_common::expand_region.)

// CPU preparation publishes one immutable crop box with its funded pixels.
// GPU stages and their metadata replay consume the same coordinates.
// inpaint_fill=0 ("fill"): bleed the surrounding (keep) colours inward across the masked region so
// the init isn't anchored to the original masked content. Push-pull pyramid (avg-pool down until the
// hole is a single covered pixel, then blend each finer level's known pixels back up) — robust at any
// size. img [1,3,H,W] any range; mask [1,1,H,W] 1=repaint. Ported from the SDXL inpaint_masking_fill.
// (anima_masking_fill removed — identical to the SDXL original except its final clamp,
//  now shared as inpaint_common::masking_fill(..., clamp01=false): Anima images are in
//  [-1,1], so the SDXL [0,1] clamp must NOT be applied here.)

// Content-addressed, GpuLedger-registered GPU caches — the SAME tier SDXL uses
// for CLIP (ComponentModuleCache). Each anima checkpoint's DiT is unique content →
// its own entry; the Qwen3-0.6B text encoder reuses the shared qwen_module_cache()
// (a byte-identical Qwen file across models resolves to ONE refcounted GPU copy).
// Registering here is what makes anima's residency VISIBLE to the scheduler credit
// + eviction ledger (the old bare load_resident was off-ledger → the placement
// wedge). family="anima" tags every entry.
ComponentStore<AnimaDiT>& anima_dit_cache() {
    static ComponentStore<AnimaDiT> inst;
    return inst;
}
ComponentStore<QwenImageVAE>& anima_vae_cache() {
    static ComponentStore<QwenImageVAE> inst;
    return inst;
}

}  // namespace

struct AnimaPipeline::Impl {
    torch::Device        device;
    c10::ScalarType      dtype;
    Bundle               bundle;

    Qwen3Model    qwen{nullptr};  bool qwen_loaded = false;
    // How the held text encoder was built (load_qwen): streamed, and how deep.
    bool qwen_streamed = false;   int qwen_depth = 0;
    AnimaDiT      dit{nullptr};   bool dit_loaded  = false;
    QwenImageVAE  vae{nullptr};   bool vae_loaded  = false;
    // Registry tokens for the three tracked components (kInvalidToken when unloaded).
    TenantId qwen_token = kNoTenant;
    TenantId dit_token  = kNoTenant;
    TenantId vae_token  = kNoTenant;
    // GPU-SPLIT GUARD for the Qwen3 text encoder. That DeviceCopy is keyed by
    // physical cuda ordinal, not by lane — and ContentKey compares the payload
    // hash only, so every Anima checkpoint shipping the same Qwen3-0.6B file
    // resolves to ONE copy per card. The at-output TE-LoRA apply/clear below
    // mutates it in place, which under parallel_stages > 1 is a data race on the
    // module's own factor vector, not just crossed conditioning. Cached from the
    // copy at load time, exactly as SdxlComponentOwner does for SDXL's CLIPs.
    std::shared_ptr<std::shared_mutex> qwen_mu;
    // The DiT and VAE are the SAME kind of shared per-card copy as the Qwen3
    // above, and captured no mutex at all — so with parallel_stages > 1 two
    // Anima jobs denoised through one module with neither exclusion nor CUDA
    // stream ordering. That is the configuration that produced LTX's corruption
    // (see the note on the Exclusive guard in anima_denoise below); Anima only
    // escaped it because anima:2 has seen less traffic than LTX, not because it
    // is structurally safer.
    std::shared_ptr<std::shared_mutex> dit_mu;
    std::shared_ptr<std::shared_mutex> vae_mu;
    // LoRA signature of the currently-held DiT ("" = clean, no LoRA baked). load_dit
    // re-resolves from the cache when the requested stack's signature differs.
    std::string dit_lora_sig;
    // Shared host-RAM baked-checkpoint pool (SDXL's Cache<Checkpoint>); null = no host cache
    // (bake every time, legacy behaviour). Set by the dispatcher right after construction.

    // AnimaStageSizes: a plan's (resource_plans sets its trace's symbols), else the request's own. Every size
    // a stage takes from its request or prepared prompt is read through it.
    std::optional<AnimaStageSizes> plan_sizes;
    AnimaStageSizes sizes(const GenerateParams& req) const {
        return plan_sizes ? *plan_sizes : AnimaPipeline::request_sizes(req);
    }

    Impl(torch::Device d, c10::ScalarType dt) : device(d), dtype(dt) {}
};

// (packed in order: PreparedAnimaPrompt::qwen_offset, ::t5_offset)
plan::Dim AnimaStageSizes::qwen_offset(std::size_t prompt) const { return plan::prefix_sum(qwen_tokens, prompt); }
plan::Dim AnimaStageSizes::t5_offset(std::size_t prompt) const { return plan::prefix_sum(t5_tokens, prompt); }

std::pair<int, int> AnimaPipeline::latent_size(int width, int height) {
    // Cosmos DiT patchifies the latent by patch_spatial=2, so BOTH latent dims must be even (⇒ pixel dims a
    // multiple of 16, not just /8): an odd latent is snapped UP to the next even value, and the VAE then
    // decodes it to the /16 grid (stage_init_latent).
    int w = width / 8, h = height / 8;
    if (w & 1) ++w;
    if (h & 1) ++h;
    return {w, h};
}

std::pair<int, int> AnimaPipeline::hires_size(const GenerateParams& req) {
    // Even latent ⇒ pixels a multiple of 16 (patch_spatial=2).
    return hires_ratio_size(req, 16);
}


AnimaStageSizes AnimaPipeline::request_sizes(const GenerateParams& req) {
    AnimaStageSizes sizes;
    const auto [latent_w, latent_h] = latent_size(req.width, req.height);
    sizes.grid_w = latent_w / 2;
    sizes.grid_h = latent_h / 2;
    const auto [hires_w, hires_h] = hires_size(req);
    sizes.hires_grid_w = hires_w / 16;
    sizes.hires_grid_h = hires_h / 16;
    if (req.prepared_host && req.prepared_host->anima_text)
        for (const auto& prompt : req.prepared_host->anima_text->prompts) {
            sizes.qwen_tokens.emplace_back(static_cast<std::int64_t>(prompt.qwen_ids.size()));
            sizes.t5_tokens.emplace_back(static_cast<std::int64_t>(prompt.t5_ids.size()));
        }
    if (req.prepared_anima_image) {
        const auto& image = *req.prepared_anima_image;
        sizes.picture_h = image.height;
        sizes.picture_w = image.width;
        if (image.box.full_res) sizes.box = inpaint_box(image.box.x1, image.box.y1, image.box.x2, image.box.y2);
    }
    return sizes;
}

AnimaPipeline::AnimaPipeline(torch::Device device, c10::ScalarType inference_dtype)
    : impl_(std::make_unique<Impl>(device, inference_dtype)) {}

AnimaPipeline::~AnimaPipeline() = default;

torch::Device            AnimaPipeline::device()          const { return impl_->device; }
c10::ScalarType          AnimaPipeline::inference_dtype() const { return impl_->dtype; }
const Pipeline::Bundle&  AnimaPipeline::current_bundle()  const { return impl_->bundle; }

void AnimaPipeline::set_bundle(Bundle bundle) {
    // WARM FAST-PATH (mirrors ZImagePipeline::set_bundle): there is ONE Anima pipeline
    // per worker (dispatcher keeps `pipelines[family]`), so set_bundle() is called on
    // EVERY job. If the three source files are the SAME PATHS as the current bundle
    // (same model), do NOT invalidate: keep the resident DiT/Qwen/VAE warm instead of
    // cold-reloading the ~6 GB stack per generation. Only a genuine model switch
    // invalidates. (This compared shared_ptr identity of per-job SafetensorsFile
    // objects, which the dispatcher minted fresh every submission -- so `same` was
    // never true and every job cold-reloaded. ModelSource compares captured file versions.)
    const auto& cur = impl_->bundle;
    const bool same = cur.primary      == bundle.primary
                   && cur.vae          == bundle.vae
                   && cur.text_encoder == bundle.text_encoder;
    impl_->bundle = std::move(bundle);
    if (!same) invalidate_loaded();
}

void AnimaPipeline::invalidate_loaded() {
    // Drop THIS pipeline's holders + tokens. The GPU modules live in the content-
    // addressed ComponentModuleCaches (refcounted); releasing our holder just drops a
    // use_count — the registry keeps the entry resident + reusable until another model
    // needs the room, then its eviction hook reclaims it (use_count recheck).
    impl_->qwen = Qwen3Model{nullptr};   impl_->qwen_loaded = false; impl_->qwen_token = kNoTenant;
    impl_->dit  = AnimaDiT{nullptr};     impl_->dit_loaded  = false; impl_->dit_token  = kNoTenant;
    impl_->vae  = QwenImageVAE{nullptr}; impl_->vae_loaded  = false; impl_->vae_token  = kNoTenant;
    impl_->dit_lora_sig.clear();
}

// ─────────────────────────── component loaders ──────────────────────────────

Qwen3Model& AnimaPipeline::load_qwen() {
    // THE HELD ENCODER MUST BE THE ONE THIS STAGE'S PLAN IS FOR. A streamed and
    // a resident encoder are different components (diffusion_qwen3_payload),
    // and this holder outlives a stage. After a streamed text encode failed,
    // the next jobs on the card were planned resident and ran the streamed
    // encoder still held here: "callback streaming requires a committed
    // resource plan", four jobs in a row (maltose 2026-12-08 18:59). A held
    // encoder of another representation is let go and the plan's is loaded.
    const auto plan = StageResourcePlanScope::current();
    const bool streamed = plan && plan->streamed;
    const int depth = streamed ? plan->prefetch_depth : 0;
    if (impl_->qwen_loaded && plan && plan->complete
        && (impl_->qwen_streamed != streamed || impl_->qwen_depth != depth))
        unload_qwen();
    if (!impl_->qwen_loaded) {
        auto loaded = load_diffusion_qwen3(impl_->bundle.text_encoder, ModelFamily::Anima,
            impl_->device, impl_->dtype, stage_model_or("Anima-Qwen3"), lane_slot());
        impl_->qwen = loaded.model;
        impl_->qwen_token = loaded.token;
        impl_->qwen_mu = loaded.mu;
        impl_->qwen_loaded = true;
        impl_->qwen_streamed = streamed;
        impl_->qwen_depth = depth;
    }
    return impl_->qwen;
}
void AnimaPipeline::unload_qwen() {
    impl_->qwen = Qwen3Model{nullptr}; impl_->qwen_loaded = false;
    impl_->qwen_token = kNoTenant;
}
bool AnimaPipeline::qwen_loaded() const { return impl_->qwen_loaded; }

namespace {
ContentKey anima_dit_host_key(const PreparedGenerateHost& prepared, c10::ScalarType dtype) {
    const auto source = prepared.bundle.primary;
    const auto stack_signature = resolved_stack_sig(prepared.loras);
    ContentKey key{ModelRef{ModelFamily::Anima, ModelSubkind::AnimaDit, prepared.label},
        payload_hash_of(source.content_tag() + ":anima-prepared:" + std::to_string(static_cast<int>(dtype)) +
                        ":" + stack_signature)};
    return key;
}

// Checkpoint tensor name -> AnimaDiT module name, or nullopt for a tensor the
// module does not own. ComfyUI checkpoints store the DiT under
// `model.diffusion_model.`, prefix-stripped ComfyUI saves use bare module
// names, and the trainer's native export stores it under `net.`. Some files
// also serialise the RoPE embedder's constant buffers (pos_embedder.seq /
// dim_spatial_range / dim_temporal_range), which the module recomputes.
std::optional<std::string> anima_dit_module_name(const std::string& name) {
    std::string stripped;
    for (const std::string_view prefix : {"model.diffusion_model.", "net."})
        if (name.starts_with(prefix)) { stripped = name.substr(prefix.size()); break; }
    if (stripped.empty()) {
        // Bare keys: only the DiT's own roots, so a bundled text encoder or VAE
        // in some other layout can never be mistaken for DiT weights.
        for (const std::string_view root : {"blocks.", "x_embedder.", "t_embedder.", "t_embedding_norm.",
                                            "final_layer.", "llm_adapter.", "pos_embedder."})
            if (name.starts_with(root)) { stripped = name; break; }
        if (stripped.empty()) return std::nullopt;
    }
    if (stripped.starts_with("pos_embedder.")) return std::nullopt;
    return stripped;
}

// Leading decimal index of `rest` when it is followed by `separator`, with the
// number of characters it occupies.
struct LeadingIndex { int value; std::size_t digits; };
std::optional<LeadingIndex> leading_index(std::string_view rest, char separator) {
    int value = 0;
    std::size_t digits = 0;
    while (digits < rest.size() && digits < 6 && rest[digits] >= '0' && rest[digits] <= '9')
        value = value * 10 + (rest[digits++] - '0');
    if (digits == 0 || digits >= rest.size() || rest[digits] != separator) return std::nullopt;
    return LeadingIndex{value, digits};
}

// Transformer depth of an Anima DiT from its module names. The base model has
// 28 blocks; depth-expanded variants (Anima-2.9B: 40) change nothing else.
int anima_dit_block_count(const std::vector<std::string>& module_names) {
    int count = 0;
    for (const auto& name : module_names) {
        if (!name.starts_with("blocks.")) continue;
        if (const auto index = leading_index(std::string_view(name).substr(7), '.'))
            count = std::max(count, index->value + 1);
    }
    if (count == 0) throw std::runtime_error("Anima DiT has no transformer blocks");
    return count;
}

int anima_dit_block_count(const Weights& weights) {
    return anima_dit_block_count(weights.keys());
}

// Anima-2.9B grew the 28-block base to 40 by inserting a copy after every few
// blocks; the originals keep their order in the remaining slots. Positions are
// the release's expand_manifest.json (Gazingstars123/Anima-2.9B).
constexpr int kAnimaBaseBlocks = 28;
constexpr int kAnima29BBlocks = 40;
constexpr std::array<int, 12> kAnima29BInsertedPositions = {2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36};

int anima_29b_position_of_base_block(int base_index) {
    int position = 0;
    for (int seen = -1;; ++position) {
        if (std::find(kAnima29BInsertedPositions.begin(), kAnima29BInsertedPositions.end(), position) !=
            kAnima29BInsertedPositions.end())
            continue;
        if (++seen == base_index) return position;
    }
}

// A LoRA key's DiT block index, in either spelling Anima LoRAs use, split into
// the text before and after the index. llm_adapter blocks are a separate
// module and never match.
struct AnimaLoraBlockKey { int index; std::string head; std::string tail; };
std::optional<AnimaLoraBlockKey> anima_lora_block_key(const std::string& key) {
    for (const auto& [prefix, separator] : {std::pair<std::string_view, char>{"lora_unet_blocks_", '_'},
                                            std::pair<std::string_view, char>{"diffusion_model.blocks.", '.'}}) {
        if (!key.starts_with(prefix)) continue;
        const std::string_view rest = std::string_view(key).substr(prefix.size());
        const auto index = leading_index(rest, separator);
        if (!index) return std::nullopt;
        return AnimaLoraBlockKey{index->value, std::string(prefix), std::string(rest.substr(index->digits))};
    }
    return std::nullopt;
}

// A LoRA trained on the 28-block base names original block indices. Applied
// by index to a 40-block model it would land on the wrong layers, so it is
// re-addressed onto the originals' new positions. The renamed bag aliases the
// master's tensors and storage; nothing is copied. A LoRA that already reaches
// past block 27 was trained on the expanded layout and is used as-is.
std::shared_ptr<const Weights> anima_lora_for_blocks(const std::shared_ptr<const Weights>& lora, int dit_blocks) {
    if (dit_blocks != kAnima29BBlocks) return lora;
    int highest = -1;
    const auto keys = lora->keys();
    for (const auto& key : keys)
        if (const auto block = anima_lora_block_key(key)) highest = std::max(highest, block->index);
    if (highest < 0 || highest >= kAnimaBaseBlocks) return lora;
    auto remapped = std::make_shared<Weights>(lora->label() + "#anima-40", lora->prefix(), lora->dtype(),
                                              lora->home_node());
    for (const auto& key : keys) {
        std::string target = key;
        if (const auto block = anima_lora_block_key(key))
            target = block->head + std::to_string(anima_29b_position_of_base_block(block->index)) + block->tail;
        remapped->insert(std::move(target), *lora->get(key));
    }
    remapped->retain_shared_storage(*lora);
    remapped->finalize();
    spdlog::info("[anima-lora] '{}' targets the 28-block base; re-addressed onto the 40-block layout",
                 lora->label());
    return remapped;
}

std::vector<std::pair<std::shared_ptr<const Weights>, float>> anima_dit_loras(
    const PreparedGenerateHost& prepared, int dit_blocks) {
    auto loras = prepared.loras;
    for (auto& [master, scale] : loras) { (void)scale; master = anima_lora_for_blocks(master, dit_blocks); }
    return loras;
}
} // namespace

AnimaDiT make_anima_dit_shape(const PreparedGenerateHost& prepared) {
    std::vector<std::string> modules;
    for (const auto& name : prepared.bundle.primary.header().keys())
        if (const auto module_name = anima_dit_module_name(name)) modules.push_back(*module_name);
    ShapeModuleConstructionScope shape;
    AnimaDiT model(2048, anima_dit_block_count(modules));
    model->to(torch::kMeta, family_fixed_dtype(ModelFamily::Anima).value());
    return model;
}

AnimaDitHostPlan plan_anima_dit_weights(const PreparedGenerateHost& prepared, c10::ScalarType dtype) {
    AnimaDitHostPlan plan;
    plan.key = anima_dit_host_key(prepared, dtype);
    if (prepared.loras.empty()) return plan;
    const auto* file = &prepared.bundle.primary.header();
    Weights metadata(prepared.label, "", dtype, file->home_node());
    for (const auto& name : file->keys()) {
        const auto module_name = anima_dit_module_name(name);
        if (!module_name) continue;
        const auto entry = file->get(name);
        const auto stored = safetensors_dtype_to_torch(entry->dtype);
        const auto representation = c10::isFloatingType(stored) ? dtype : stored;
        metadata.insert(*module_name, torch::empty(entry->shape,
            torch::TensorOptions().device(torch::kMeta).dtype(representation)));
    }
    // CPU until Anima's DiT preparation is split around a GPU bake stage: this
    // bake runs inside the shared generic host preparation, which never holds
    // an admitted card to merge on.
    plan.bake = plan_host_bake_component(metadata, "lora_unet_",
        anima_dit_loras(prepared, anima_dit_block_count(metadata)), false, BakeBackend::Cpu);
    return plan;
}

std::shared_ptr<PreparedAnimaWeights> prepare_anima_dit_weights(
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, const AnimaDitHostPlan& plan) {
    const auto source = prepared.bundle.primary;
    const auto& key = plan.key;
    if (key != anima_dit_host_key(prepared, dtype))
        throw std::logic_error("Anima physical DiT differs from metadata preparation identity");
    auto& pool = ModelCache::system().pool_for(ModelType::of(key.ref));
    auto result = pool.get_or_prepare(key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        const auto file = source.read();
        Weights clean(prepared.label, "", dtype, file->home_node());
        clean.set_storage_allocator(file->storage_allocator());
        for (const auto& name : file->keys()) {
            const auto module_name = anima_dit_module_name(name);
            if (!module_name) continue;
            const auto stored = safetensors_dtype_to_torch(file->get(name)->dtype);
            auto value = file->materialize_ready(name, c10::isFloatingType(stored) ? dtype : stored);
            clean.retain_storage(file->storage_for(value.const_data_ptr()));
            clean.insert(*module_name, std::move(value));
        }
        const auto loras = anima_dit_loras(prepared, anima_dit_block_count(clean));
        std::vector<const void*> protected_sources;
        const auto protect = [&](const Weights& weights) {
            weights.for_each_host_alloc([&](const void* allocation, std::size_t, const void*) {
                protected_sources.push_back(allocation);
            });
        };
        protect(clean);
        for (const auto& [master, scale] : loras) { (void)scale; protect(*master); }
        preparation.protect(protected_sources);
        if (!loras.empty())
            clean = bake_loras_into_component(clean, loras, "lora_unet_", preparation, plan.bake);
        else
            // Clean preparation only aliases the protected source storage;
            // no additional tensor allocation is required for publication.
            preparation.reserve(0);
        clean.finalize();
        return std::make_shared<PreparedAnimaWeights>(key, std::move(clean));
    });
    auto typed = std::dynamic_pointer_cast<PreparedAnimaWeights>(result);
    if (!typed) throw std::logic_error("Anima prepared weight key collided with another model type");
    return typed;
}

namespace {
ComponentPayloadHash anima_dit_payload(const ComponentPayloadHash& source, bool streamed, int depth) {
    return streamed ? payload_hash_of(source.digest.hex() + ":streamed:" + std::to_string(depth)) : source;
}
}

AnimaDiT& AnimaPipeline::load_dit(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& loras,
    const std::vector<LoraRequest>& /*lora_reqs*/) {
    const auto plan = StageResourcePlanScope::current();
    const bool streamed = plan && plan->streamed;
    const int depth = streamed ? plan->prefetch_depth : 0;
    const auto signature = resolved_stack_sig(loras) +
        (streamed ? ":streamed:" + std::to_string(depth) : std::string{});
    if (impl_->dit_loaded && impl_->dit_lora_sig == signature) return impl_->dit;
    impl_->dit = AnimaDiT{nullptr};
    impl_->dit_loaded = false;
    std::shared_ptr<PreparedAnimaWeights> prepared;
    if (plan) for (const auto& owner : plan->prepared_models)
        if (auto candidate = std::dynamic_pointer_cast<PreparedAnimaWeights>(owner)) prepared = std::move(candidate);
    if (!prepared) throw std::logic_error("Anima DiT loading has no prepared weights");
    const auto payload = anima_dit_payload(prepared->key().hash, streamed, depth);
    std::size_t total_blocks = 0;
    if (streamed) {
        if (!plan->complete || depth < 1 || plan->streaming_layouts.empty())
            throw std::logic_error("Anima streamed DiT requires a complete block layout");
        total_blocks = prepared->weights.bytes_under("blocks.");
    }
    ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("Anima-DiT"));
    auto loaded = anima_dit_cache().get(payload, impl_->device, impl_->dtype, "anima_dit",
        stage_model_or("Anima-DiT"), loras.empty() ? 1.0 : 0.1, impl_->bundle.primary.path(),
        [streamed](AnimaDiT& model, torch::Device dev, c10::ScalarType dtype, const std::shared_ptr<const Weights>& weights) {
            if (!weights) throw std::logic_error("Anima DiT lost its prepared master");
            ShapeModuleConstructionScope shape;
            model = AnimaDiT(2048, anima_dit_block_count(*weights));
            if (!streamed) {
                const auto loaded = restore_module_from_host(*model, *weights, dev, dtype);
                if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
                    throw std::logic_error("Anima DiT prepared master is incomplete");
                return;
            }
            model->to(torch::kMeta, dtype);
            const auto upload = [&](const auto& named) {
                for (const auto& parameter : named) {
                    const auto* source = weights->get(parameter.key());
                    auto target = parameter.value();
                    if (!source || fb::weight_sizes(*source) != fb::weight_sizes(target) || source->scalar_type() != dtype ||
                        !fb::is_contiguous(*source) || !source->device().is_cpu())
                        throw std::logic_error("Anima streamed source differs from representation: " + parameter.key());
                    if (parameter.key().starts_with("blocks.")) continue;
                    bind_inference_tensor(target, at::empty(fb::weight_sizes(*source), source->options().device(dev)));
                    PinnedStagingRing::instance().copy_h2d(target.data_ptr(), source->const_data_ptr(),
                        fb::weight_bytes(*source), at::cuda::getCurrentCUDAStream(dev.index()).stream(), dev.index());
                }
            };
            upload(model->named_parameters());
            upload(model->named_buffers());
            model->set_streaming_source(weights, dev, dtype, fb::WeightTenantScope::current());
        }, "anima", nullptr, {}, {}, total_blocks,
        [owner = std::weak_ptr<PreparedAnimaWeights>(prepared)](torch::Device, c10::ScalarType) {
            const auto current = owner.lock();
            if (!current) throw std::logic_error("Anima prepared master expired before loading");
            return current->weights;
        }, lane_slot(), streamed);
    impl_->dit = loaded.model;
    impl_->dit_token = loaded.token;
    impl_->dit_mu = loaded.mu;
    impl_->dit_lora_sig = signature;
    impl_->dit_loaded = true;
    spdlog::info("[anima-dit-plan] job={} representation={} depth={} cuda={}",
        stage_load_job_id(), streamed ? "streamed" : "resident", depth, impl_->device.index());
    return impl_->dit;
}
void AnimaPipeline::release_qwen_handle() {
    impl_->qwen = Qwen3Model{nullptr};
    impl_->qwen_loaded = false;
}

void AnimaPipeline::release_dit_handle() {
    // Keep the shape-only module available for the completed operator trace.
    if (impl_->device.is_meta()) return;
    // Module + loaded flag only; token and lora_sig stay. Clearing the sig
    // would be harmless but pointless -- load_dit re-derives it, and keeping it
    // lets the warm-reuse check at the top of load_dit still short-circuit when
    // the same stack comes back and the module is still in the cache.
    impl_->dit = AnimaDiT{nullptr};
    impl_->dit_loaded = false;
}

void AnimaPipeline::release_vae_handle() {
    // Metadata owns the immutable stage representation. A second encode in the
    // same stage reuses the already pinned physical component in execution.
    if (impl_->device.is_meta()) return;
    impl_->vae = QwenImageVAE{nullptr};
    impl_->vae_loaded = false;
}

void AnimaPipeline::unload_dit() {
    impl_->dit = AnimaDiT{nullptr}; impl_->dit_loaded = false;
    impl_->dit_token = kNoTenant;
    impl_->dit_lora_sig.clear();
}
bool AnimaPipeline::dit_loaded() const { return impl_->dit_loaded; }

QwenImageVAE& AnimaPipeline::load_vae() {
    if (impl_->vae_loaded) return impl_->vae;
    if (!impl_->bundle.vae) throw std::logic_error("Anima has no VAE source");
    const auto source = impl_->bundle.vae;
    const auto plan = StageResourcePlanScope::current();
    const bool streamed = plan && plan->streamed;
    const auto source_payload = payload_hash_of(source.content_tag() + ":vae");
    const auto payload = streamed ? payload_hash_of(source_payload.digest.hex() + ":streamed") : source_payload;
    std::size_t total = 0;
    if (streamed) for (const auto& name : source.keys()) {
        const auto entry = source.get(name);
        if (!entry) throw std::logic_error("Anima VAE source metadata disappeared");
        std::size_t bytes = sizeof(float);
        for (const auto dim : entry->shape) bytes = checked_resource_mul(bytes, static_cast<std::size_t>(dim));
        total = checked_resource_add(total, bytes);
    }
    ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("Anima-VAE"));
    auto loaded = anima_vae_cache().get(payload, impl_->device, torch::kFloat32, "anima_vae",
        stage_model_or("Anima-VAE"), 1.0, source.path(),
        [streamed](QwenImageVAE& model, torch::Device dev, c10::ScalarType dtype, const std::shared_ptr<const Weights>& weights) {
            if (!weights) throw std::logic_error("Anima VAE has no prepared host master");
            ShapeModuleConstructionScope shape;
            model = QwenImageVAE();
            model->execution_device = dev;
            if (streamed) {
                model->to(torch::kMeta, dtype);
                for (const auto& parameter : model->named_parameters()) {
                    const auto* source = weights->get(parameter.key());
                    if (!source || fb::weight_sizes(*source) != fb::weight_sizes(parameter.value()) || source->scalar_type() != dtype)
                        throw std::logic_error("Anima VAE prepared representation differs: " + parameter.key());
                }
                model->stream_host = weights;
                model->stream_tenant = fb::WeightTenantScope::current();
            } else {
                const auto loaded = restore_module_from_host(*model, *weights, dev, dtype);
                if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
                    throw std::logic_error("Anima VAE prepared master is incomplete");
            }
        }, "anima", nullptr, {}, {}, total,
        [source](torch::Device, c10::ScalarType dtype) {
            const auto file = source.read();
            Weights prepared("Anima-VAE", "", dtype, file->home_node());
            prepared.set_storage_allocator(file->storage_allocator());
            for (const auto& name : file->keys()) {
                auto tensor = file->materialize_ready(name, dtype);
                prepared.retain_storage(file->storage_for(tensor.const_data_ptr()));
                prepared.insert(name, std::move(tensor));
            }
            return prepared;
        }, lane_slot(), streamed);
    impl_->vae = loaded.model;
    impl_->vae_token = loaded.token;
    impl_->vae_mu = loaded.mu;
    impl_->vae_loaded = true;
    return impl_->vae;
}
void AnimaPipeline::unload_vae() {
    impl_->vae = QwenImageVAE{nullptr}; impl_->vae_loaded = false;
    impl_->vae_token = kNoTenant;
}
bool AnimaPipeline::vae_loaded() const { return impl_->vae_loaded; }

// ───────────────────────────── stage methods ────────────────────────────────

PreparedAnimaPrompt prepare_anima_prompt_literal(
    const std::string& text, const Qwen3Tokenizer& qwen, const T5Tokenizer& t5) {
    constexpr std::int64_t kQwenPad = 151643;
    constexpr std::size_t kMaxTokens = 512;
    PreparedAnimaPrompt tokens;
    tokens.text = text;
    if (!text.empty()) {
        for (const auto id : qwen.encode(text)) tokens.qwen_ids.push_back(id);
        auto ids = t5.encode(text);
        if (!ids.empty() && ids.back() == t5.eos_id()) ids.pop_back();
        for (const auto id : ids) tokens.t5_ids.push_back(id);
    }
    if (tokens.qwen_ids.size() > kMaxTokens) tokens.qwen_ids.resize(kMaxTokens);
    if (tokens.t5_ids.size() > kMaxTokens - 1) tokens.t5_ids.resize(kMaxTokens - 1);
    if (tokens.qwen_ids.empty()) tokens.qwen_ids.push_back(kQwenPad);
    tokens.t5_ids.push_back(t5.eos_id());
    tokens.t5_weights.assign(tokens.t5_ids.size(), 1.0f);
    return tokens;
}

std::shared_ptr<const PreparedAnimaText> prepare_anima_text(
    const GenerateParams& req, const Qwen3Tokenizer& qwen, const T5Tokenizer& t5) {
    auto result = std::make_shared<PreparedAnimaText>();
    std::unordered_map<std::string, std::size_t> indices;
    const auto add = [&](const std::string& prompt) {
        if (const auto found = indices.find(prompt); found != indices.end()) return found->second;
        // ComfyUI AnimaTokenizer parity: both streams tokenize each weighted
        // segment on its own (so "a (fox:1.3)" is "a " then "fox", not "a fox"),
        // skip empty segments, and pad to min_length 1 — Qwen3 with its pad
        // token 151643, T5 by its trailing end token. Qwen weights are always
        // 1.0; T5 carries the emphasis weight. BREAK separates like a space.
        constexpr std::int64_t kQwenPad = 151643;
        PreparedAnimaPrompt tokens;
        tokens.text = prompt;
        for (const auto& fragment : parse_attention(prompt)) {
            if (fragment.text.empty()) continue;
            if (fragment.text == "BREAK") {
                for (const auto id : qwen.encode(" ")) tokens.qwen_ids.push_back(id);
                continue;
            }
            for (const auto id : qwen.encode(fragment.text)) tokens.qwen_ids.push_back(id);
            auto ids = t5.encode(fragment.text);
            if (!ids.empty() && ids.back() == t5.eos_id()) ids.pop_back();
            for (const auto id : ids) {
                tokens.t5_ids.push_back(id);
                tokens.t5_weights.push_back(fragment.weight);
            }
        }
        if (tokens.qwen_ids.empty()) tokens.qwen_ids.push_back(kQwenPad);
        tokens.t5_ids.push_back(t5.eos_id());
        tokens.t5_weights.push_back(1.0f);
        tokens.qwen_offset = result->qwen_tokens;
        tokens.t5_offset = result->t5_tokens;
        if (tokens.qwen_ids.size() > static_cast<std::size_t>(INT64_MAX - result->qwen_tokens) ||
            tokens.t5_ids.size() > static_cast<std::size_t>(INT64_MAX - result->t5_tokens))
            throw std::overflow_error("Anima prepared token layout overflow");
        result->qwen_tokens += static_cast<std::int64_t>(tokens.qwen_ids.size());
        result->t5_tokens += static_cast<std::int64_t>(tokens.t5_ids.size());
        const auto index = result->prompts.size();
        result->prompts.push_back(std::move(tokens));
        indices.emplace(prompt, index);
        return index;
    };
    result->positive = add(req.positive_prompt);
    result->negative = add(req.negative_prompt);
    const auto schedule = [&](int steps, PreparedAnimaSchedule& target) {
        target.steps = steps;
        const auto positive = parse_prompt_schedule(req.positive_prompt, steps);
        const auto negative = parse_prompt_schedule(req.negative_prompt, steps);
        if (positive.size() > 1 || negative.size() > 1) {
            for (const auto& entry : positive) target.positive.emplace_back(entry.end_at_step, add(entry.text));
            for (const auto& entry : negative) target.negative.emplace_back(entry.end_at_step, add(entry.text));
        }
    };
    const auto base = build_anima_schedule(req, req.steps > 0 ? req.steps : 30);
    schedule(std::max(1, static_cast<int>(base.size()) - 1), result->base);
    if (req.hires_upscale > 1.001f) {
        const auto hires = build_anima_hires_schedule(req);
        schedule(std::max(1, static_cast<int>(hires.size()) - 1), result->hires);
    }
    result->regional = detect_regional_keywords(req.positive_prompt);
    if (result->regional) {
        result->regions = parse_regional_prompt(req.positive_prompt, req.negative_prompt);
        for (const auto& region : result->regions.regions)
            result->region_prompts.push_back(add(region.prompt));
        if (!result->regions.base_prompt.empty())
            result->base_prompt = add(result->regions.base_prompt);
    } else {
        const auto subprompts = parse_composable(req.positive_prompt);
        result->composable = subprompts.size() > 1;
        if (result->composable) {
            float sum = 0;
            for (const auto& prompt : subprompts) sum += prompt.weight;
            if (sum <= 0) sum = 1;
            for (const auto& prompt : subprompts)
                result->composable_prompts.emplace_back(prompt.weight / sum, add(prompt.text));
        }
    }
    return result;
}

AnimaPipeline::TextCond AnimaPipeline::encode_text(Qwen3Model& qwen, const PreparedAnimaText& text,
    torch::Device device, c10::ScalarType dtype, const AnimaStageSizes* sizes) {
    torch::NoGradGuard ng;
    std::optional<AnimaStageSizes> own;
    if (!sizes) {
        own.emplace();
        for (const auto& prompt : text.prompts) {
            own->qwen_tokens.emplace_back(static_cast<std::int64_t>(prompt.qwen_ids.size()));
            own->t5_tokens.emplace_back(static_cast<std::int64_t>(prompt.t5_ids.size()));
        }
        sizes = &*own;
    }
    const auto prompts = text.prompts.size();
    if (sizes->qwen_tokens.size() != prompts || sizes->t5_tokens.size() != prompts)
        throw std::logic_error("Anima text sizes do not match its prompts");
    // (the packing is the prompts' lengths in order: the offsets prepare_anima_text records)
    if (own) {
        if (sizes->qwen_offset(prompts).traced_value() != text.qwen_tokens ||
            sizes->t5_offset(prompts).traced_value() != text.t5_tokens)
            throw std::logic_error("Anima prepared text totals differ from its prompts");
        for (std::size_t i = 0; i < prompts; ++i)
            if (sizes->qwen_offset(i).traced_value() != text.prompts[i].qwen_offset ||
                sizes->t5_offset(i).traced_value() != text.prompts[i].t5_offset)
                throw std::logic_error("Anima prepared text offsets are not its packing");
    }
    const auto options = torch::TensorOptions().device(device);
    TextCond c;
    c.qh = fb::empty({1, sizes->qwen_offset(prompts), 1024}, options.dtype(dtype));
    c.t5 = fb::empty({1, sizes->t5_offset(prompts)}, options.dtype(torch::kInt64));
    c.t5w = fb::empty({1, sizes->t5_offset(prompts)}, options.dtype(torch::kFloat32));
    for (std::size_t i = 0; i < prompts; ++i) {
        const auto& prompt = text.prompts[i];
        if (prompt.qwen_ids.empty())
            throw std::logic_error("Anima prompt has no Qwen3 tokens; prepare_anima_text pads to one");
        const auto host = [](const auto& values, c10::ScalarType type) {
            return torch::from_blob(const_cast<void*>(static_cast<const void*>(values.data())),
                {1, static_cast<std::int64_t>(values.size())}, torch::TensorOptions().dtype(type));
        };
        const auto& q = sizes->qwen_tokens[i];
        const auto& t = sizes->t5_tokens[i];
        const auto ids = fb::prepared_input(host(prompt.qwen_ids, torch::kInt64), device, {1, q});
        fb::narrow(c.qh, 1, sizes->qwen_offset(i), q).copy_(anima_text_hidden(qwen, ids));
        fb::narrow(c.t5, 1, sizes->t5_offset(i), t)
            .copy_(fb::prepared_input(host(prompt.t5_ids, torch::kInt64), device, {1, t}));
        fb::narrow(c.t5w, 1, sizes->t5_offset(i), t)
            .copy_(fb::prepared_input(host(prompt.t5_weights, torch::kFloat32), device, {1, t}));
    }
    return c;
}

torch::Tensor anima_text_hidden(Qwen3Model& qwen, const torch::Tensor& ids) {
    return qwen->norm->forward(qwen->encode_penultimate(ids));
}

namespace {
std::vector<LoraPreparationTarget> anima_text_lora_targets(
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, bool metadata_only) {
    if (prepared.loras.empty()) return {};
    const auto resident = metadata_only ? std::shared_ptr<SafetensorsFile>{} : prepared.bundle.text_encoder.read();
    const auto* file = metadata_only ? &prepared.bundle.text_encoder.header() : resident.get();
    std::vector<const void*> allocations;
    file->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
        allocations.push_back(identity);
    });
    std::vector<LoraPreparationTarget> targets;
    auto keys = file->keys();
    std::sort(keys.begin(), keys.end());
    for (const auto& key : keys) {
        if (!key.starts_with("model.layers.") || !key.ends_with(".weight")) continue;
        const auto entry = file->get(key);
        if (!entry || entry->shape.size() != 2) continue;
        const auto stored = safetensors_dtype_to_torch(entry->dtype);
        auto weight = metadata_only ? torch::empty(entry->shape, torch::TensorOptions().device(torch::kMeta).dtype(stored))
                                    : resident->materialize(key);
        const auto scale_key = key + "_scale";
        const auto global_key = key + "_scale_2";
        const auto scale_entry = file->get(scale_key);
        const auto global_entry = file->get(global_key);
        const bool nvfp4 = weight.scalar_type() == torch::kUInt8 && scale_entry && global_entry;
        const bool fp8 = weight.scalar_type() == torch::kFloat8_e4m3fn && scale_entry;
        if (!weight.is_floating_point() && !nvfp4)
            throw std::runtime_error("Anima text LoRA target has unsupported packed representation: " + key);
        LoraPreparationTarget target;
        target.module_name = key.substr(std::strlen("model."),
            key.size() - std::strlen("model.") - std::strlen(".weight"));
        target.kind = LoraFactorKind::Linear;
        target.shape = entry->shape;
        if (nvfp4) {
            if (target.shape[1] > std::numeric_limits<int64_t>::max() / 2)
                throw std::overflow_error("Anima packed LoRA target dimension overflow");
            target.shape[1] *= 2;
        }
        auto stem = target.module_name;
        std::replace(stem.begin(), stem.end(), '.', '_');
        target.source_stems = {"lora_te_" + stem};
        target.source_allocations = allocations;
        if (nvfp4) {
            auto scale = metadata_only ? torch::empty(scale_entry->shape, torch::TensorOptions().device(torch::kMeta)
                .dtype(safetensors_dtype_to_torch(scale_entry->dtype))) : resident->materialize(scale_key);
            const auto global = metadata_only ? torch::empty(global_entry->shape,
                torch::TensorOptions().device(torch::kMeta).dtype(torch::kFloat32))
                : resident->materialize_ready(global_key, torch::kFloat32);
            if (fb::weight_numel(global) != 1) throw std::runtime_error("Anima NVFP4 global scale is not scalar");
            const auto strength = metadata_only ? 1.0f : transfer_prepared_scalar<float>(global);
            const auto input = target.shape[1];
            target.clean_weight = [weight, scale, strength, input](torch::Device device, c10::ScalarType dt) {
                const auto packed = lora_preparation_view(weight, device, torch::kUInt8);
                const auto scales = lora_preparation_view(scale, device, scale.scalar_type());
                return dequant_nvfp4_to_bf16(packed, scales, strength, input, true).to(dt);
            };
        } else if (fp8) {
            const auto scale = metadata_only ? torch::empty(scale_entry->shape,
                torch::TensorOptions().device(torch::kMeta).dtype(torch::kFloat32))
                : resident->materialize_ready(scale_key, torch::kFloat32);
            if (fb::weight_numel(scale) != 1) throw std::runtime_error("Anima FP8 scale is not scalar");
            const auto strength = metadata_only ? 1.0f : transfer_prepared_scalar<float>(scale);
            target.clean_weight = [weight, strength](torch::Device device, c10::ScalarType dt) {
                return lora_preparation_view(weight, device, torch::kFloat32).mul_(strength).to(dt);
            };
        } else {
            weight = metadata_only ? torch::empty(entry->shape,
                torch::TensorOptions().device(torch::kMeta).dtype(dtype)) : resident->materialize_ready(key, dtype);
            target.clean_weight = [weight](torch::Device device, c10::ScalarType dt) {
                return lora_preparation_view(weight, device, dt);
            };
        }
        targets.push_back(std::move(target));
    }
    return targets;
}
} // namespace

LoraFactorPlan plan_anima_text_lora(const PreparedGenerateHost& prepared, c10::ScalarType dtype) {
    return plan_lora_factors(payload_hash_of(prepared.bundle.text_encoder.content_tag()),
        anima_text_lora_targets(prepared, dtype, true), prepared.loras, dtype,
        ModelRef{ModelFamily::Anima, ModelSubkind::Lora, prepared.label + ":text"});
}

std::shared_ptr<const PreparedLoraFactors> prepare_anima_text_lora(
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, const LoraFactorPlan& plan) {
    return prepare_lora_factors(plan, anima_text_lora_targets(prepared, dtype, false), prepared.loras);
}

AnimaPipeline::TextCond AnimaPipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    if (!req.prepared_host || !req.prepared_host->text_lora_factors)
        throw std::logic_error("Anima text execution needs prepared LoRA factors");
    const auto factors = req.prepared_host->text_lora_factors->snapshot();
    if (!factors) throw std::logic_error("Anima text factor owner expired before dispatch");
    load_qwen();
    const auto selected = StageResourcePlanScope::current();
    SharedModuleGuard qwen_access(impl_->qwen_mu, impl_->device, selected->streamed
        ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);

    if (!req.prepared_host || !req.prepared_host->anima_text)
        throw std::logic_error("Anima text execution requires prepared prompt tokens");
    auto c = encode_text(impl_->qwen, *req.prepared_host->anima_text, impl_->device, impl_->dtype);
    release_qwen_handle();
    return c;
}

AnimaPipeline::InitLatentOutput AnimaPipeline::stage_init_latent(const GenerateParams& req) {
    // Cosmos DiT patchifies the latent by patch_spatial=2, so BOTH latent dims
    // must be even (⇒ pixel dims a multiple of 16, not just /8). A /8-but-not-/16
    // request — e.g. 744px → latent 93 (odd) — would otherwise crash the patchify
    // view() with a shape mismatch (`[…,46,2,46,2]` vs input of size 17·93·93).
    // Snap each odd latent UP to the next even value; the VAE then decodes the
    // even latent to width/height rounded up to the /16 grid. Every downstream
    // stage (dit_sample, vae_decode, pack) derives its size from THIS tensor's
    // shape, so snapping here alone keeps the whole pipeline self-consistent.
    // (the snap: AnimaPipeline::latent_size; the sides as the grid's: AnimaStageSizes)
    const auto sizes = impl_->sizes(req);
    // Seed: per feedback, ONLY -1 means random; every other value is a valid seed.
    int64_t seed = req.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}());
    // Per-JOB generator — never torch::manual_seed, which mutates the process-global
    // default generator and is raced by every other GPU runner thread (concurrent
    // jobs corrupt each other's seeds). Mirrors the sampler-noise path below.
    auto gen = make_job_generator(impl_->device, static_cast<uint64_t>(seed));
    // VARIATION SEED. Through the shared helper, not a bare torch::randn:
    // parse_generate_query parses subseed/subseed_strength with NO family gate,
    // so the bot's variation re-roll reached Anima and was silently dropped —
    // the same request returned a bit-identical image. SDXL, Z-Image and Flux2
    // all route their init noise through this helper; Anima was the outlier.
    // At subseed_strength = 0 it is a single randn off `gen`, identical to what
    // was here, so a non-variation job is unchanged.
    auto noise = foxburrow::build_init_noise_for(
        gen, req.subseed, req.subseed_strength, {1, 16, sizes.grid_h * 2, sizes.grid_w * 2}, impl_->device);

    // txt2img: pure noise (the sampler scales it by sigmas[0] ≈ 1). img2img/hires: VAE-encode the
    // input image into the DiT latent space and mix it with the noise per the rectified-flow
    // (ComfyUI CONST) noise schedule — x = sigma_start*noise + (1-sigma_start)*z0 — where
    // sigma_start is the truncated-schedule start picked from denoising_strength. The sampler then
    // walks the SAME truncated schedule (build_anima_schedule) from sigma_start, so the two agree by
    // construction. This is the ONLY init difference between txt2img and img2img; every downstream
    // stage is identical, which is why the img2img base needs no new stage or DAG branch.
    if (req.init_image.empty())
        return {noise, {}};
    // (the source picture is CPU-prepared at the job's own size: it enters at the latent's sizes, checked)
    const auto Hlat = sizes.grid_h * 2, Wlat = sizes.grid_w * 2;
    InpaintConditioning inpaint_conditioning;
    if (!req.init_mask.empty())
        inpaint_conditioning = stage_inpaint_encode(req, false);

    torch::NoGradGuard ng;
    const auto Himg = Hlat * 8, Wimg = Wlat * 8;
    const auto& pixels = prepared_picture(req, "Anima");
    const bool inpaint = !req.init_mask.empty();
    auto img_pm1 = fb::prepared_input(pixels.cropped, impl_->device, {1, 3, Himg, Wimg});

    // inpaint_fill: how the MASKED region seeds regeneration. 0="fill" (bleed surrounding colours —
    // Forge default), 1="original" (keep the original content — no-op), 2/3 = latent noise / nothing.
    // Only the masked region of z0 seeds x_init's regenerated area; the keep region is preserved by
    // run_dit_sampler's per-step blend regardless of this.
    torch::Tensor fill_repaint;   // [1,1,Himg,Wimg] 1=repaint (feathered)
    if (inpaint && req.inpaint_fill != 1) {
        fill_repaint = fb::prepared_input(pixels.mask_cropped, impl_->device, {1, 1, Himg, Wimg});
        if (req.mask_blur > 0)
            fill_repaint = mask_feather(fill_repaint, static_cast<double>(req.mask_blur));
        if (req.inpaint_fill == 0)   // bleed surrounding colours into the masked region before encode
            // clamp01=false: img_pm1 is in [-1,1], so the SDXL [0,1] clamp must not apply.
            img_pm1 = masking_fill(img_pm1, fill_repaint, /*clamp01=*/false);
    }

    // 2. TILED VAE-encode → normalize to the DiT z-space (inverse of the decode's
    //    z_vae = x_final*std + mean): z0 = (encode(img) - mean) / std.
    auto z0 = inpaint_conditioning.clean.defined() && req.inpaint_fill != 0
        ? inpaint_conditioning.clean
        : encode_image_to_latent(img_pm1, "vae_encode");

    // fill 2/3: seed the masked region in the LATENT (downsample the repaint mask to the latent grid).
    if (inpaint && (req.inpaint_fill == 2 || req.inpaint_fill == 3) && fill_repaint.defined()) {
        auto latm = fb::interpolate(fill_repaint, {Hlat, Wlat}, "bicubic").clamp(0.0f, 1.0f).to(z0.dtype());
        // Latent noise from the JOB's generator, not the process-global one:
        // randn_like raced concurrent jobs and broke seed reproducibility.
        auto seed = (req.inpaint_fill == 2) ? fb::randn(fb::shape(z0), gen, z0.options())   // latent noise
                                            : torch::zeros_like(z0);                        // latent nothing
        z0 = z0 * (1.0 - latm) + seed * latm;
    }

    // 3. Mix noise + encoded latent at the truncated-schedule start sigma.
    const int steps = req.steps > 0 ? req.steps : 30;
    const double sigma_start = build_anima_schedule(req, steps).front();
    return {static_cast<float>(sigma_start) * noise
          + static_cast<float>(1.0 - sigma_start) * z0, std::move(inpaint_conditioning)};
}

AnimaPipeline::InpaintConditioning AnimaPipeline::stage_inpaint_encode(const GenerateParams& req, bool hires_canvas) {
    torch::NoGradGuard no_grad;
    if (req.init_image.empty() || req.init_mask.empty())
        throw std::logic_error("inpaint conditioning requires an image and mask");
    const auto sizes = impl_->sizes(req);
    const auto Hlat = (hires_canvas ? sizes.hires_grid_h : sizes.grid_h) * 2;
    const auto Wlat = (hires_canvas ? sizes.hires_grid_w : sizes.grid_w) * 2;
    const auto Himg = Hlat * 8, Wimg = Wlat * 8;
    InpaintConditioning result;
    const auto& pixels = prepared_picture(req, "Anima");
    auto img_pm1 = fb::prepared_input(pixels.cropped, impl_->device, {1, 3, Himg, Wimg});
    result.clean = encode_image_to_latent(img_pm1, "inpaint_vae_encode");
    auto repaint = fb::prepared_input(pixels.mask_cropped, impl_->device, {1, 1, Himg, Wimg});
    if (req.mask_blur > 0)
        repaint = mask_feather(repaint, static_cast<double>(req.mask_blur));
    auto latmask = fb::interpolate(repaint, {Hlat, Wlat}, "bicubic").clamp(0.0f, 1.0f);
    result.keep = (1.0 - latmask).to(impl_->device, result.clean.dtype()).contiguous();
    result.clean = result.clean.to(result.keep.dtype());
    spdlog::info("[anima] inpaint: mask→latent {} (mask_blur={}, soft={})",
                 fb::sizes_text(result.keep), req.mask_blur, req.soft_inpainting);
    return result;
}

torch::Tensor AnimaPipeline::stage_dit_sample(const GenerateParams& req,
                                              const TextCond& cond,
                                              const torch::Tensor& x_init, const InpaintConditioning& inpaint) {
    const int steps = req.steps > 0 ? req.steps : 30;
    // Base pass: full schedule for txt2img, denoising_strength-truncated for img2img.
    // Activation sized by the base request dims.
    auto out = run_dit_sampler(req, cond, x_init, inpaint, build_anima_schedule(req, steps));
    // Sampling is done with the DiT; let go so the card can evict it if the next
    // stage or job needs the room. hires re-acquires it as a cache hit.
    release_dit_handle();
    return out;
}

// Shared flow-match sampling core (see header). `sig` is the already-built sigma
// schedule (full for txt2img, truncated for img2img/hires); act_w/act_h size the DiT
// working-set reservation. x_init MUST already sit at the sig.front() noise level.
torch::Tensor AnimaPipeline::run_dit_sampler(const GenerateParams& req,
                                             const TextCond& cond,
                                             const torch::Tensor& x_init, const InpaintConditioning& inpaint,
                                             const std::vector<double>& sig,
                                             bool deterministic_refine) {
    torch::NoGradGuard ng;
    // LoRA is BAKED into a per-stack DiT variant (W+=Δ merged once), so the sampling forwards
    // below run at base speed — no per-step at-output fold. load_dit returns the clean DiT when
    // the stack is empty, else the cached baked variant (built + BAKE_LORA-staged on first use).
    // BY VALUE: load_dit returns a reference to impl_->dit, and this sampler
    // dereferences it for every step of the schedule. A ModuleHolder copy is one
    // atomic increment and pins the module for the whole stage.
    auto dit = load_dit(req.resolved_loras, req.loras);

    // Resident weights are immutable and shareable. Streamed copies are
    // lane-private and mutate their block bindings on each forward.
    SharedModuleGuard dit_lk(impl_->dit_mu, impl_->device,
        dit->streamed() ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    record_module_stream(*dit, impl_->device);
    // Retire stage-funded rings on every exit while the mutable module guard
    // still excludes another stage; cached models retain only their source.
    const auto stream_release = c10::make_scope_exit([&dit] { dit->streamed_blocks_.reset(); });
    if (dit->streamed()) dit->begin_stream_session();

    if (!req.prepared_host || !req.prepared_host->anima_text)
        throw std::logic_error("Anima denoise requires prepared text conditioning");
    const auto& prepared = *req.prepared_host->anima_text;
    const auto& schedule = deterministic_refine ? prepared.hires : prepared.base;
    const int nsteps = std::max(1, static_cast<int>(sig.size()) - 1);
    // (the preparation's invariants: plain exceptions, sizes as traced, no guard)
    if (schedule.steps != nsteps || fb::rank(cond.qh) != 3 ||
        fb::dim(cond.qh, 1).traced_value() != prepared.qwen_tokens || fb::rank(cond.t5) != 2 ||
        fb::dim(cond.t5, 1).traced_value() != prepared.t5_tokens
        || plan::traced_values(fb::shape(cond.t5w)) != plan::traced_values(fb::shape(cond.t5)))
        throw std::logic_error("Anima prepared text layout or schedule disagrees with execution");
    const auto sizes = impl_->sizes(req);
    struct PromptCond { torch::Tensor qh, t5, t5w; };
    const auto select = [&](std::size_t index) -> PromptCond {
        const auto& q = sizes.qwen_tokens.at(index);
        const auto& t = sizes.t5_tokens.at(index);
        return {fb::narrow(cond.qh, 1, sizes.qwen_offset(index), q),
                fb::narrow(cond.t5, 1, sizes.t5_offset(index), t),
                fb::narrow(cond.t5w, 1, sizes.t5_offset(index), t)};
    };
    std::vector<torch::Tensor> contexts(prepared.prompts.size());
    const auto context = [&](std::size_t index) -> const torch::Tensor& {
        auto& output = contexts.at(index);
        if (!output.defined()) {
            const auto prompt = select(index);
            output = dit->compute_context(prompt.qh, prompt.t5, prompt.t5w);
        }
        return output;
    };
    const bool regional = prepared.regional, composable = prepared.composable;
    const auto& pos_conds = schedule.positive;
    const auto& neg_conds = schedule.negative;

    // ── Regional prompting (ATTENTION mode): ADDCOL/ADDROW/ADDBASE/ADDCOMM ────────────
    // Encode each region's prompt and pre-run ONLY the in-DiT adapter (compute_context) →
    // a per-region cross-attn context, while Qwen is still resident (like the scheduling
    // path). The DiT trunk then runs ONCE per step; each block's cross-attn composites the
    // regions by their spatial mask (self-attn untouched). The negative stays single (not
    // regional). No ADDCOL/ADDROW keyword → not regional, hot path unchanged.
    foxburrow::RegionalAttnState rstate;
    // `regional` is computed above, with the other re-encode predicates.
    if (regional) {
        const auto& rp = prepared.regions;
        std::vector<torch::Tensor> ctxs;
        ctxs.reserve(prepared.region_prompts.size());
        for (const auto index : prepared.region_prompts) ctxs.push_back(context(index));
        rstate.region_embeds = torch::cat(ctxs, 0);                       // [N, pad_to_, cross_dim]
        // ADDBASE: a FULL-IMAGE (unmasked) base layer, blended into the mask-composited
        // regional output at base_ratio in the cross-attn — NOT prepended per-region.
        if (!rp.base_prompt.empty()) {
            rstate.base_embeds = context(*prepared.base_prompt);
            rstate.base_ratio  = rp.base_ratio > 0.0f ? rp.base_ratio : 0.2f;
        }
        // Masks at the DiT query grid (patch_spatial=2 → latent/2); mask_for_seq_len resizes
        // to the exact per-layer token count.
        // (on the latent's Dims: the masks follow a plan's size symbols; the rectangles are contents)
        rstate.region_masks = foxburrow::build_region_masks(
            rp.regions, plan::max(1, plan::floordiv(fb::dim(x_init, 2), 2)),
            plan::max(1, plan::floordiv(fb::dim(x_init, 3), 2)),
            impl_->device, rstate.region_embeds.scalar_type());
        rstate.active = false;   // toggled true ONLY for the cond forward (see denoise below)
        spdlog::info("[anima] regional attn: {} region(s){}", rp.regions.size(),
                     rp.base_prompt.empty() ? "" : " + base");
    }

    const auto& composable_pos = prepared.composable_prompts;

    // ── Pre-compute the cross-attn context per DISTINCT conditioning ─────────────────
    // AnimaDiTImpl::forward re-runs the entire 6-layer llm_adapter on every call, and the
    // sampler calls it once (twice with CFG) per step — so a 30-step guided gen rebuilt ~60
    // contexts from only a handful of distinct conditionings. The adapter output depends
    // solely on (qwen_hidden, t5_ids, t5_weights), all fixed per conditioning, so build each
    // ONCE here and hand it to forward_with_context.
    //
    // Precompute-per-conditioning, NOT a cache keyed on tensor identity: prompt-editing,
    // composable-AND and regional each legitimately vary the conditioning per step, so giving
    // every distinct conditioning its own context is correct BY CONSTRUCTION — no key that
    // could alias or miss, and nothing to invalidate. Bit-identical (pure memoisation):
    // compute_context() is the same call forward() made inline.
    //
    // Placed here: the DiT is resident (load_dit above) and the composable/prompt-edit
    // schedules are fully parsed, so every conditioning that will be used is known.
    auto ctx_pos = context(prepared.positive);
    auto ctx_neg = context(prepared.negative);
    std::vector<torch::Tensor> pos_ctx, neg_ctx, comp_ctx;
    pos_ctx.reserve(pos_conds.size());
    neg_ctx.reserve(neg_conds.size());
    comp_ctx.reserve(composable_pos.size());
    for (const auto& entry : pos_conds) pos_ctx.push_back(context(entry.second));
    for (const auto& entry : neg_conds) neg_ctx.push_back(context(entry.second));
    for (const auto& entry : composable_pos) comp_ctx.push_back(context(entry.second));
    spdlog::info("[anima] pre-computed {} cross-attn context(s) — previously rebuilt once "
                 "per DiT forward (~2 per step)",
                 2 + pos_ctx.size() + neg_ctx.size() + comp_ctx.size());

    const bool inpaint_active = !req.init_mask.empty() && !req.init_image.empty();
    auto inpaint_z0 = inpaint.clean;
    auto inpaint_keep = inpaint.keep;
    if (inpaint_active) {
        TORCH_CHECK(inpaint_z0.defined() && inpaint_keep.defined(),
                    "Anima inpaint denoise requires staged clean latent and keep mask");
        TORCH_CHECK(inpaint_z0.sizes() == x_init.sizes() &&
                    inpaint_keep.sizes() == at::IntArrayRef({x_init.size(0), 1, x_init.size(2), x_init.size(3)}) &&
                    inpaint_z0.device() == x_init.device() && inpaint_keep.device() == x_init.device(),
                    "Anima inpaint conditioning disagrees with the denoise input");
    }
    // Dedicated RNG for the per-step keep-region re-injection, kept independent of the sampler RNG so
    // it can't perturb sampler-noise reproducibility. Seed offset keeps the two streams apart.
    const int64_t inpaint_seed = (req.seed == -1 ? 0x51A7 : req.seed) ^ 0x1717;
    auto inpaint_gen = make_job_generator(impl_->device, static_cast<uint64_t>(inpaint_seed));

    // Per-stage check-and-evict: reserve the DiT-sample activation working set, keeping THIS job's
    // components (the swapped-in variant is active; the outgoing clean/variant DiT released above is
    // the natural LRU victim). Evicts only if it doesn't already fit; fails cleanly if it truly can't.
    // Held across the whole sampling loop: the DiT pin must outlive this block.
    const float cfg = req.cfg_scale;
    const bool guided = std::abs(cfg - 1.0f) > 1e-3f;

    // Sampler selection. denoised = x - sigma*v is the rectified-flow x0 estimate,
    // exactly how ComfyUI runs flow-match models, so the DETERMINISTIC k-diffusion
    // samplers (Euler / DPM++ 2M) are convention-independent and reuse the shared
    // implementations. Heun (and other 2-eval-per-step predictor-correctors) is NOT
    // offered — it breaks the per-step FBCache (see sampler_menu). Euler A needs the
    // rectified-flow ancestral noise
    // (alpha = 1 - sigma) — dispatched below. A sampler not offered for Anima is
    // rejected with a clean TERMINAL error ('invalid' → ParamInvalid, never
    // retried — so a permanent mismatch can't drive a re-queue loop).
    if (!sampler_supported(ModelFamily::Anima, req.sampler))
        throw std::runtime_error("invalid sampler '" + req.sampler + "' for Anima models");
    // er_sde is a flow-match-native SDE that isn't in the k-diffusion Sampler enum,
    // so detect it by normalized name.
    std::string samp_norm;
    for (char c : req.sampler)
        if (c != ' ' && c != '-' && c != '_')
            samp_norm += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const bool is_er_sde = (samp_norm == "ersde");
    const Sampler sampler_choice = parse_sampler(req.sampler).value_or(Sampler::Euler);

    // The trailing 0.0 is the terminal step the k-diffusion samplers expect; for a full
    // (txt2img) schedule sig[0] == flow_time_shift(3,1) == 1.0, matching the unit-scale
    // init noise; a truncated (img2img/hires) schedule starts at the mix's sigma_start.
    const std::vector<float> sigf(sig.begin(), sig.end());
    auto sigmas = torch::tensor(sigf, torch::TensorOptions()
                                          .dtype(torch::kFloat32).device(torch::kCPU));

    // Per-T5-token A1111 emphasis weights: cond.t5w_pos / cond.t5w_neg (parsed in
    // stage_text_encode). The DiT scales its post-RMSNorm cross-attn context by them,
    // per branch, so `(word:2)` doubles that word's conditioning contribution.

    // Guidance-INTERVAL CFG skip (training-free, often a small quality GAIN — NVIDIA
    // arXiv 2404.07724): CFG is harmful at high noise (schedule start) and unnecessary
    // at low noise (schedule end) — it only shapes semantics/composition in the middle.
    // So run the SECOND (uncond) forward + apply CFG ONLY on the middle fraction of the
    // STEP schedule, skipping it on the first ~15% and last ~25% of steps → deletes
    // ~40% of the uncond forwards for free. Gated on the step-INDEX fraction (NOT the
    // sigma value: the rectified-flow schedule is front-loaded, so a sigma-proportional
    // gate would mis-place the interval). ANIMA_CFG_INTERVAL=0 restores full CFG (A/B).
    const int Nsig = static_cast<int>(sig.size());
    const bool cfg_interval = foxburrow::runtime_tuning().anima.cfg_interval_enabled;  // INI [anima] cfg_interval
    constexpr double kCfgLo = 0.15, kCfgHi = 0.75;

    // First-Block-Cache: per-gen block-skip acceleration. Enabled only on the plain path —
    // composable runs N sub-forwards and regional masks the cross-attn, both of which break the
    // single-trajectory residual assumption the cache relies on. The lambda sets branch (cond/
    // uncond) + step per forward; the DiT reads the active cache via the thread-local scope below.
    foxburrow::FBCache fbc = foxburrow::make_fbcache();
    // The [anima] setting alone decides (owner, 2026-12-14: the Anima step cache is off for every
    // job on every burrow). A request's "fbcache" field does not turn it on here; H3 still reads it.
    const bool fbcache_on = foxburrow::fbcache_enabled();
    const bool use_fbcache = fbcache_on && !composable && !regional;
    fbc.active      = use_fbcache;
    fbc.total_steps = Nsig - 1;

    // Inpaint post-blend (SDXL apply_inpaint_blend parity): lock the KEEP region to the clean
    // original z0; the masked region keeps the freshly-denoised x0. Binary (Forge default) or the
    // magnitude-preserving soft blend. inpaint_keep is the KEEP mask, so repaint = 1 - keep.
    // Thin adapter over the shared inpaint_common::apply_inpaint_blend — same formula the
    // SDXL pipeline uses (this was a verbatim re-paste of it).
    auto apply_inpaint_blend = [&](const torch::Tensor& denoised, double sigma) -> torch::Tensor {
        if (!inpaint_active) return denoised;
        return foxburrow::apply_inpaint_blend(
            denoised, inpaint_z0, inpaint_keep, sigma,
            req.soft_inpainting,
            std::max(0.0, static_cast<double>(req.soft_mask_blend_power)),
            std::max(0.0, static_cast<double>(req.soft_mask_blend_scale)),
            std::max(0.01, static_cast<double>(req.soft_inpaint_detail_preservation)));
    };

    // Flow-match denoiser: DiT velocity (CFG-combined) → x0 estimate. multiplier=1.0
    // means the DiT is fed t == sigma directly.
    DenoiseFn denoise = [&](const torch::Tensor& xt, double sigma) -> torch::Tensor {
        auto s = torch::full({1}, sigma, torch::TensorOptions()
                                             .dtype(torch::kFloat32).device(impl_->device));
        // Step index (0-based) from this sigma's position in the schedule; nearest-sigma
        // so heun/dpmpp intermediate evals still bucket right. Drives BOTH the CFG interval
        // and the A1111 prompt-editing per-step segment selection.
        int idx = 0; double frac = 0.0;
        if (Nsig > 1) {
            double best = 1e300;
            for (int i = 0; i < Nsig; ++i) {
                const double d = std::abs(sig[i] - sigma);
                if (d < best) { best = d; idx = i; }
            }
            frac = static_cast<double>(idx) / static_cast<double>(Nsig - 1);
        }
        // Prompt-editing: the conditioning segment in effect at this (1-based) step —
        // A1111's rule is the FIRST entry whose end_at_step >= step. Empty schedule → the
        // single primary cond (the hot path). Covers scheduling [a:b:N] AND alternation
        // [a|b] (parse_prompt_schedule expands the latter into a per-step cycle).
        const torch::Tensor* ctxp = &ctx_pos;
        const torch::Tensor* ctxn = &ctx_neg;
        if (!pos_conds.empty()) {
            const int step1 = idx + 1;
            for (std::size_t i = 0; i < pos_conds.size(); ++i)
                if (step1 <= pos_conds[i].first) { ctxp = &pos_ctx[i]; break; }
        }
        if (!neg_conds.empty()) {
            const int step1 = idx + 1;
            for (std::size_t i = 0; i < neg_conds.size(); ++i)
                if (step1 <= neg_conds[i].first) { ctxn = &neg_ctx[i]; break; }
        }
        // Inpaint pre-blend: re-inject the noised ORIGINAL into the keep region so the DiT always sees
        // a correctly-noised original around the mask instead of a freely-drifted latent (SDXL
        // CFGDenoiser parity). RF forward at this sigma: (1-σ)·z0 + σ·noise. Non-inpaint: x_eff aliases
        // xt (ref-count only, no copy, no behaviour change).
        torch::Tensor x_eff = xt;
        if (inpaint_active) {
            auto noise  = fb::randn(fb::shape(inpaint_z0), inpaint_gen, inpaint_z0.options());
            auto noised = inpaint_z0 * (1.0 - sigma) + noise * sigma;
            x_eff = xt * (1.0 - inpaint_keep) + noised * inpaint_keep;
        }
        torch::Tensor v_c;
        if (composable) {
            // AND: a full DiT forward per subprompt, velocities blended by normalized weight.
            for (std::size_t i = 0; i < composable_pos.size(); ++i) {
                auto vi = dit->forward_with_context(x_eff, s, comp_ctx[i]);
                const float w = composable_pos[i].first;
                v_c = v_c.defined() ? v_c + w * vi : w * vi;
            }
        } else {
            if (regional) rstate.active = true;   // cond forward → per-region masked cross-attn
            fbc.branch = 0; fbc.step = idx;        // FBCache: cond trajectory
            v_c = dit->forward_with_context(x_eff, s, *ctxp);
        }
        const bool apply_cfg = guided && (!cfg_interval || (frac >= kCfgLo && frac <= kCfgHi));
        torch::Tensor v;
        if (apply_cfg) {
            if (regional) rstate.active = false;  // uncond → single-negative (non-regional) cross-attn
            fbc.branch = 1; fbc.step = idx;       // FBCache: uncond trajectory (separate cache)
            auto v_u = dit->forward_with_context(x_eff, s, *ctxn);
            v = v_u + cfg * (v_c - v_u);
        } else {
            v = v_c;
        }
        // x0 estimate from the (possibly re-injected) x_eff, then lock the keep region to z0.
        return apply_inpaint_blend(x_eff - static_cast<float>(sigma) * v, sigma);
    };

    // Per-job RNG for the ancestral/SDE samplers (deterministic ones ignore it).
    // Resolve -1 → random like stage_init_latent so a fixed seed is reproducible
    // and -1 is fresh each run.
    //
    // Seeded with seed + 1, never the init-noise seed. stage_init_latent draws the
    // starting noise from a generator on this same device seeded with `seed`;
    // reusing that seed made the first ancestral/SDE draw an exact copy of the
    // starting noise, so the "fresh" noise added coherently instead of
    // independently. Harmless on the default schedule's tiny first step, it left
    // Euler a on Karras (first step 1.0 -> 0.84) as fragmented colour patches.
    // ComfyUI decorrelates the same way: its default_noise_sampler adds 1 to the
    // seed when the sampler and the initial noise share a device.
    int64_t sampler_seed = req.seed == -1
        ? static_cast<int64_t>(std::random_device{}()) : req.seed;
    auto gen = make_job_generator(impl_->device, static_cast<uint64_t>(sampler_seed) + 1);

    // Flow-match-native samplers (their eps-convention counterparts blow up on a
    // flow-match model); the deterministic samplers reuse the shared dispatcher.
    // Regional attn active for the whole denoise: the DiT cross-attn reads this thread-local
    // each forward, and the denoise lambda toggles rstate.active per cond/uncond half.
    foxburrow::RegionalScope rscope(regional ? &rstate : nullptr);
    // FBCache active for the whole denoise on this thread (the sampler runs the denoise lambda —
    // and thus dit->forward — synchronously here). Fresh per gen, so the cache starts empty.
    foxburrow::FBCacheScope fbscope(use_fbcache ? &fbc : nullptr);
    torch::Tensor x_final;
    // Hires/enhance refinement runs deterministically (no injected SDE/ancestral noise): it adds the
    // model's high-res detail without drifting the composition and without leaving speckle to
    // accumulate on re-enhance. The base pass stays fully stochastic (er_sde is the model's pick).
    const double refine_s_noise = deterministic_refine ? 0.0 : 1.0;
    const double refine_eta     = deterministic_refine ? 0.0 : 1.0;
    spdlog::info("[anima-sample] sampler='{}' scheduler='{}' sigmas={} first={:.4f} second={:.4f}",
                 req.sampler, anima_scheduler(req), sig.size(), sig.empty() ? 0.0 : sig[0],
                 sig.size() > 1 ? sig[1] : 0.0);
    if (is_er_sde)
        // First-sigma offset = ModelSamplingDiscreteFlow(shift 3).percent_to_sigma(1e-4).
        x_final = sample_er_sde_rf(x_init, sigmas, denoise, &gen, refine_s_noise, /*max_stage=*/3,
                                   flow_time_shift(3.0, 1.0 - 1e-4));
    else if (sampler_choice == Sampler::EulerA)
        x_final = sample_euler_ancestral_rf(x_init, sigmas, denoise, &gen, refine_eta, refine_s_noise);
    else
        x_final = sample(sampler_choice, x_init, sigmas, denoise, &gen, refine_eta, refine_s_noise);
    return x_final;
}

// ─────────────────────── hires (ESRGAN pixel-upscale) pass ──────────────────
// The hires pass mirrors SDXL: RealESRGAN-upscale the base image in PIXELS (real
// detail — the bot forces RealESRGAN_x2plus and documents the latent-bicubic path
// as detail-softening), resize to the hires target, VAE-encode back to the DiT
// latent, re-noise at the hires_denoise start sigma, and denoise at hires res.
// Anima pixel tensors are uniformly [1,3,H,W] fp32 in [-1,1] (matching
// stage_vae_decode / stage_pack_image); the RRDBNet wants [0,1], converted here.
torch::Tensor AnimaPipeline::stage_esrgan_upscale(const GenerateParams& req,
                                                  const torch::Tensor& base_pm1) {
    torch::NoGradGuard ng;
    const auto dev = impl_->device;
    const auto [hr_w, hr_h] = hires_size(req);

    // [-1,1] → [0,1] for the RRDBNet.
    auto img01 = ((base_pm1.to(dev, torch::kFloat32).clamp(-1.0f, 1.0f) + 1.0f) * 0.5f).contiguous();

    const std::string up_name = (req.hires_upscaler.empty() || req.hires_upscaler == "latent")
        ? std::string("RealESRGAN_x2plus") : req.hires_upscaler;
    auto slot = global_upscaler_cache().get_slot(up_name, dev);
    auto& net = slot.net;

    auto up_res = esrgan_tiled_upscale(
        dev, (dev.is_cuda() ? &Gpus::instance().card(dev.index()) : nullptr), slot, net,
        img01, /*keep=*/{}, /*unused_budget=*/0,
        /*tile_batch=*/1, /*tile_pad=*/10, /*channels_last=*/false);
    torch::Tensor up01 = up_res.img01;

    // Resize the ESRGAN result (scale·in) to the exact hires target, then back to [-1,1].
    if (fb::dim(up01, 2) != hr_h || fb::dim(up01, 3) != hr_w) {
        up01 = fb::interpolate(up01, {hr_h, hr_w}, "bicubic").clamp(0.0f, 1.0f);
    }
    return up01.mul(2.0f).sub(1.0f);   // [1,3,hr_h,hr_w] in [-1,1]
}

// Hires encode + re-noise: VAE-encode the upscaled image (already [-1,1]) into the DiT
// z-space and mix with fresh noise at the hires_denoise start sigma — the img2img mix of
// stage_init_latent, but on a supplied hires pixel tensor. Returns x_hr_init at the hires
// latent dims for stage_dit_sample_hires.
torch::Tensor AnimaPipeline::stage_hires_encode(const GenerateParams& req,
                                                const torch::Tensor& up_pm1) {
    torch::NoGradGuard ng;
    const auto dev = impl_->device;
    auto img_pm1 = up_pm1.to(dev, torch::kFloat32).contiguous();
    auto z_hr = encode_image_to_latent(img_pm1, "hires_vae_encode");   // tiled encode + normalize

    // Re-noise at the hires-schedule start sigma. Seed distinct from the base pass so the
    // added detail isn't a correlated re-draw; -1 → random like the base init.
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    int64_t seed = req.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}());
    auto gen = make_job_generator(dev, static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL);
    auto noise = fb::randn(fb::shape(z_hr), gen, opt);

    const double sigma_start = build_anima_hires_schedule(req).front();
    return static_cast<float>(sigma_start) * noise
         + static_cast<float>(1.0 - sigma_start) * z_hr;
}

torch::Tensor AnimaPipeline::stage_dit_sample_hires(const GenerateParams& req,
                                                    const TextCond& cond,
                                                    const torch::Tensor& x_hr_init, const InpaintConditioning& inpaint) {
    auto out = run_dit_sampler(req, cond, x_hr_init, inpaint, build_anima_hires_schedule(req),
                               /*deterministic_refine=*/true);
    // Same release as the base pass. This path returns run_dit_sampler's
    // result directly, so it does NOT reach the release at the end of
    // stage_dit_sample -- a hires job would otherwise finish still holding
    // the DiT and block its eviction, which is the whole defect.
    release_dit_handle();
    return out;
}

// Enhance base pixels: decode req.init_image → [1,3,H,W] fp32 in [-1,1] at the input's
// NATIVE size (NO VAE). The supplied image IS the base — stage_esrgan_upscale scales it
// to the hires target, so there's no base sampling pass and no pre-resize here.
torch::Tensor AnimaPipeline::stage_decode_init_pixels(const GenerateParams& req) {
    torch::NoGradGuard ng;
    if (req.init_image.empty())
        throw std::runtime_error("anima enhance: no init_image");
    const auto sizes = impl_->sizes(req);   // (the source at its own size: picture_h x picture_w)
    return fb::prepared_input(prepared_picture(req, "Anima").original, impl_->device, {1, 3, sizes.picture_h, sizes.picture_w});
}

// ─────────────────────── hires (LATENT-upscale) pass ────────────────────────
// The latent alternative to the ESRGAN pass (selected when hires_upscaler is empty or
// "latent"): bilinear-upscale the base LATENT to the hires dims and re-noise it at the
// hires_denoise start sigma. Cheaper (no VAE round-trip / RRDBNet) but softer than ESRGAN
// — the bot forces RealESRGAN_x2plus, so this is the fallback. Serves both txt2img-hires
// (x_base = base dit_sample) and enhance (z0 = stage_encode_init_only).
torch::Tensor AnimaPipeline::stage_hires_init(const GenerateParams& req,
                                              const torch::Tensor& x_base) {
    torch::NoGradGuard ng;
    const auto sizes = impl_->sizes(req);
    const auto Hlat_hr = sizes.hires_grid_h * 2, Wlat_hr = sizes.hires_grid_w * 2;
    auto x_up = fb::interpolate(x_base.to(torch::kFloat32), {Hlat_hr, Wlat_hr}, "bilinear");   // [1,16,Hlat_hr,Wlat_hr]

    // Re-noise at the hires start sigma; seed distinct from the base pass so the added
    // detail isn't a correlated re-draw; -1 → random like the base init.
    int64_t seed = req.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}());
    auto gen = make_job_generator(impl_->device,
                                  static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL);
    auto noise = fb::randn({1, 16, Hlat_hr, Wlat_hr}, gen,
                           torch::TensorOptions().dtype(torch::kFloat32).device(impl_->device));

    const double sigma_start = build_anima_hires_schedule(req).front();
    return static_cast<float>(sigma_start) * noise
         + static_cast<float>(1.0 - sigma_start) * x_up;
}

// Enhance base (LATENT path): VAE-encode req.init_image → clean normalized latent (NO
// noise, NO denoise) at the base req dims. stage_hires_init then interpolates it to the
// hires dims. (The ESRGAN enhance path uses stage_decode_init_pixels + stage_esrgan_upscale.)
torch::Tensor AnimaPipeline::stage_encode_init_only(const GenerateParams& req) {
    torch::NoGradGuard ng;
    if (req.init_image.empty())
        throw std::runtime_error("anima enhance: no init_image");
    const auto sizes = impl_->sizes(req);
    auto img_pm1 = fb::prepared_input(prepared_picture(req, "Anima").original, impl_->device,
                                      {1, 3, sizes.grid_h * 16, sizes.grid_w * 16});
    return encode_image_to_latent(img_pm1, "vae_encode");   // tiled encode + normalize [1,16,Hlat,Wlat]
}

std::shared_ptr<std::shared_mutex> AnimaPipeline::dit_mutex() const { return impl_->dit_mu; }
std::shared_ptr<std::shared_mutex> AnimaPipeline::qwen_mutex() const { return impl_->qwen_mu; }

torch::Tensor AnimaPipeline::encode_latent(const torch::Tensor& img_pm1) {
    return encode_image_to_latent(img_pm1, "vae_encode");
}

torch::Tensor AnimaPipeline::encode_image_to_latent(const torch::Tensor& img_pm1,
                                                    const char* /*stage*/) {
    torch::NoGradGuard ng;
    // Report the calling stage as VAE_ENCODE for the stage log. img2img folds this encode into the
    // INIT_LATENT stage (there is no separate encode stage), so without this the encode would be
    // invisible; hires_encode / enhance_encode already map to VAE_ENCODE, so this just confirms it.
    foxburrow::set_stage_kind(foxburrow::StageKind::VAE_ENCODE);
    // Same D2 guard its sibling stage_vae_decode carries (audit B3): every
    // img2img / hires_encode / enhance_encode otherwise left the VAE
    // strong-held until the next decode.
    struct VaeHandleGuard {
        AnimaPipeline* p;
        ~VaeHandleGuard() { try { p->release_vae_handle(); } catch (...) {} }
    } _vg{this};
    auto vae = load_vae();
    SharedModuleGuard vae_lk(impl_->vae_mu, impl_->device, vae->stream_host
        ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    const auto cleanup = c10::make_scope_exit([vae]() mutable {
        if (vae->stream_host) vae->stream_session.reset();
    });
    if (vae->stream_host) vae->begin_stream_session(true, impl_->device);
    else record_module_stream(*vae, impl_->device);
    const auto selected = selected_vae_tiles();
    const int tile = selected.tile_size;
    const int enc_tile_batch = selected.tile_batch;
    auto opt  = torch::TensorOptions().dtype(torch::kFloat32).device(impl_->device);
    auto mean = torch::tensor(kLatMean, opt).reshape({1, 16, 1, 1});
    auto std  = torch::tensor(kLatStd,  opt).reshape({1, 16, 1, 1});
    auto z    = tiled_vae_encode_mean(vae, img_pm1, tile, /*overlap=*/8, enc_tile_batch);
    return (z.to(torch::kFloat32) - mean) / std;   // [1,16,Himg/8,Wimg/8]
}

torch::Tensor AnimaPipeline::stage_vae_decode(const GenerateParams& req,
                                              const torch::Tensor& x_final) {
    torch::NoGradGuard ng;
    // Same D2 shape as SDXL's HandleScope: the release at the tail was a
    // bare statement on the success path, so a throw mid-decode left this
    // manager strong-holding the VAE and its tenant declining eviction.
    // Idempotent — the tail release stays for its early-free semantics.
    struct VaeHandleGuard {
        AnimaPipeline* p;
        ~VaeHandleGuard() { try { p->release_vae_handle(); } catch (...) {} }
    } _vg{this};
    auto vae = load_vae();
    SharedModuleGuard vae_lk(impl_->vae_mu, impl_->device, vae->stream_host
        ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    const auto cleanup = c10::make_scope_exit([vae]() mutable {
        if (vae->stream_host) vae->stream_session.reset();
    });
    if (vae->stream_host) vae->begin_stream_session(false, impl_->device);
    else record_module_stream(*vae, impl_->device);
    const auto Hlat = fb::dim(x_final, 2), Wlat = fb::dim(x_final, 3);
    const auto selected = selected_vae_tiles();
    const int tile = selected.tile_size;
    const int dec_tile_batch = selected.tile_batch;
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(impl_->device);
    auto mean = torch::tensor(kLatMean, opt).reshape({1, 16, 1, 1});
    auto std  = torch::tensor(kLatStd, opt).reshape({1, 16, 1, 1});
    auto z_vae = x_final.to(torch::kFloat32) * std + mean;   // Wan21 process_out
    // Record whether this decode ACTUALLY tiled. stage.cpp states the contract
    // ("the decode reports VAE_DECODE_TILED at runtime via set_stage_kind() when
    // it actually tiled"), and SDXL and LTX honour it — Anima and Z-Image never
    // called it, so every tiled decode was logged as a plain VAE_DECODE and one
    // analytics dimension in queue_stages was silently wrong for two families.
    // A tile wider than the latent means one tile, i.e. not tiled.
    // (guards: the tile against the latent decides the tiling, as the tile list the key holds does)
    foxburrow::set_stage_kind((tile > 0 && (plan::Dim(tile) < Hlat || plan::Dim(tile) < Wlat))
                                  ? foxburrow::StageKind::VAE_DECODE_TILED
                                  : foxburrow::StageKind::VAE_DECODE);
    auto decoded = tiled_vae_decode(vae, z_vae, tile, /*overlap=*/8, dec_tile_batch);  // [1,3,H,W] ~[-1,1]

    // Inpaint "only masked" paste-back (SDXL apply_overlay parity): whole-frame inpaint already
    // composites in the latent, but full_res processed just the mask box upscaled to the canvas —
    // use the prepared crop coordinates to feather-composite into the original so the unmasked
    // region stays byte-exact original. No-op for whole-frame / non-inpaint (box.full_res == false).
    // (the original picture is CPU-prepared at the decode's size; the box is the stage sizes')
    if (inpaint_only_masked(req) && prepared_picture(req, "Anima").box.full_res) {
        const auto box = impl_->sizes(req).box;
        if (!box) throw std::logic_error("Anima inpaint paste has no box");
        const auto Himg = Hlat * 8, Wimg = Wlat * 8;
        const auto& pixels = prepared_picture(req, "Anima");
        auto orig = fb::prepared_input(pixels.original, impl_->device, {1, 3, Himg, Wimg});
        auto overlay = fb::prepared_input(pixels.mask_original, impl_->device, {1, 1, Himg, Wimg});
        if (req.mask_blur > 0) overlay = mask_feather(overlay, static_cast<double>(req.mask_blur));
        overlay = overlay.clamp(0.0f, 1.0f);
        const auto pasted = paste_inpaint_box(orig, decoded.to(torch::kFloat32), *box, -1.0, 1.0);
        decoded = blend_inpaint_overlay(orig, pasted, overlay);   // unmasked → exact original
    }
    release_vae_handle();   // decode complete — stop blocking its eviction
    return decoded;   // [1,3,H,W] ~[-1,1]
}

GeneratedImage AnimaPipeline::stage_pack_image(const GenerateParams& /*req*/,
                                               const torch::Tensor& img) {
    // .round() before the cast — to(kByte) truncates, costing a systematic
    // ~0.5/255 downward bias the SDXL paths avoid.
    auto normalized = img.clamp(-1.0, 1.0);
    normalized.add_(1.0).mul_(127.5).round_().clamp_(0.0, 255.0);
    auto t = transfer_prepared_tensor(normalized.to(torch::kByte), torch::kCPU);
    t = t.squeeze(0).permute({1, 2, 0}).contiguous();   // [H, W, 3]
    GeneratedImage out;
    const auto sizes = fb::weight_sizes(t);   // (the host picture's)
    out.height = static_cast<int>(sizes.at(0));
    out.width  = static_cast<int>(sizes.at(1));
    out.rgb.assign(t.data_ptr<uint8_t>(), t.data_ptr<uint8_t>() + fb::weight_numel(t));
    return out;
}

std::vector<plan::PlanDraft> AnimaPipeline::resource_plans(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& metadata, const AnimaStageSizes* sizes, const GenerateParams& request,
    int width, int height, std::deque<StageResourcePlan>& traced, const std::shared_ptr<PreparedAnimaWeights>& dit) {
    const auto op = stage.op_tag();
    auto components = stage_components(op, request);
    const bool denoise = components.dit;
    components.body = [&](AnimaPipeline& pipeline, torch::Tensor& output, InpaintConditioning& inpaint_output) {
        if (denoise) {
            const bool has_inpaint = !request.init_image.empty() && !request.init_mask.empty();
            if (metadata.size() != (has_inpaint ? std::size_t{6} : std::size_t{4}))
                throw std::logic_error("Anima denoise retained-input declaration is incomplete");
            InpaintConditioning inpaint;
            if (has_inpaint) inpaint = {metadata[4], metadata[5]};
            TextCond conditioning{metadata[0], metadata[1], metadata[2]};
            output = op.find("hires") != std::string::npos
                ? pipeline.stage_dit_sample_hires(request, conditioning, metadata[3], inpaint)
                : pipeline.stage_dit_sample(request, conditioning, metadata[3], inpaint);
        } else if (components.vae_decode) output = pipeline.stage_vae_decode(request, metadata.at(0));
        else if (op == "anima_hires_encode") output = pipeline.stage_hires_encode(request, metadata.at(0));
        else if (op == "anima_enhance_encode") output = pipeline.stage_encode_init_only(request);
        else if (op == "anima_init_latent") {
            auto initial = pipeline.stage_init_latent(request);
            output = std::move(initial.noise);
            inpaint_output = std::move(initial.inpaint);
        } else if (op == "anima_inpaint_encode") {
            inpaint_output = pipeline.stage_inpaint_encode(request, true);
            output = inpaint_output.clean;
        }
        else if (op == "anima_hires_latent") output = pipeline.stage_hires_init(request, metadata.at(0));
        else if (op == "anima_enhance_source") output = pipeline.stage_decode_init_pixels(request);
        else throw std::logic_error("Anima operation has no resource implementation: " + op);
    };
    if (!request.prepared_host) throw std::logic_error("Anima planning has no prepared host metadata");
    const auto& weights = request.prepared_host->anima_dit_weights;
    return component_drafts(dit ? dit : (weights ? weights->snapshot() : nullptr), card, request, width, height,
                            components, sizes, traced);
}

std::vector<StageResourcePlan> AnimaPipeline::component_plans(const Stage& stage, const Gpu& card,
    const GenerateParams& request, int width, int height, const ComponentPlanRequest& components) {
    if (!request.prepared_host) throw std::logic_error("Anima planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    const auto dit = prepared.anima_dit_weights ? prepared.anima_dit_weights->snapshot() : nullptr;
    std::deque<StageResourcePlan> traced;
    std::vector<StageResourcePlan> plans;
    for (auto& draft : component_drafts(dit, card, request, width, height, components, nullptr, traced)) {
        draft.plan.retained_components = plan_components(stage, request, components, dit, draft.plan);
        plans.push_back(std::move(draft.plan));
    }
    return plans;
}

AnimaPipeline::ComponentPlanRequest AnimaPipeline::stage_components(const std::string& op,
                                                                    const GenerateParams& request) {
    ComponentPlanRequest components;
    components.label = op;
    components.dit = op.find("dit_sample") != std::string::npos;
    components.vae_decode = op.find("vae_decode") != std::string::npos;
    components.vae_encode = op.find("encode") != std::string::npos ||
                            (op == "anima_init_latent" && !request.init_image.empty());
    return components;
}

std::vector<ContentKey> AnimaPipeline::plan_components(const Stage& stage, const GenerateParams& request,
    const ComponentPlanRequest& components, const std::shared_ptr<PreparedAnimaWeights>& dit,
    const StageResourcePlan& plan) {
    if (!request.prepared_host) throw std::logic_error("Anima planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    std::vector<ContentKey> keys;
    if (components.dit) {
        if (!dit) throw std::logic_error("Anima plan lost prepared DiT ownership");
        auto reference = stage.model_ref(); reference.subkind = ModelSubkind::AnimaDit;
        keys.push_back({reference, component_representation_hash(
            anima_dit_payload(dit->key().hash, plan.streamed, plan.prefetch_depth), family_fixed_dtype(ModelFamily::Anima).value(), "anima_dit")});
    }
    if (components.vae_decode || components.vae_encode) {
        auto reference = stage.model_ref(); reference.subkind = ModelSubkind::AnimaVae;
        const auto payload = payload_hash_of(prepared.bundle.vae.content_tag() + ":vae");
        // (a VAE-streamed plan holds its blocks: another component; a denoise plan's streaming is its DiT's)
        const bool streamed = plan.streamed && !components.dit;
        keys.push_back({reference, component_representation_hash(
            streamed ? payload_hash_of(payload.digest.hex() + ":streamed") : payload, torch::kFloat32, "anima_vae")});
    }
    return keys;
}

std::vector<plan::PlanDraft> AnimaPipeline::component_drafts(const std::shared_ptr<PreparedAnimaWeights>& dit,
    const Gpu& card,
    const GenerateParams& request, int width, int height, const ComponentPlanRequest& components,
    const AnimaStageSizes* sizes, std::deque<StageResourcePlan>& traced) {
    if (!request.prepared_host) throw std::logic_error("Anima planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    const auto compute_dtype = family_fixed_dtype(ModelFamily::Anima).value();
    const auto& op = components.label;
    const bool denoise = components.dit;
    const bool decode = components.vae_decode;
    const bool encode = components.vae_encode;
    const bool vae_needed = decode || encode;
    const auto& weights = dit;
    if (denoise && !weights) throw std::logic_error("Anima DiT planning preceded weight preparation");
    const std::vector<int> tiles = vae_needed ? vae_tile_halvings(request, width, height, min_vae_tile(encode))
                                              : std::vector<int>{0};
    const auto* dispatcher = dispatcher_for_generate();
    const int maximum_batch = vae_tile_batch_limit(request, card, encode);
    std::vector<plan::PlanDraft> alternatives;
    for (const auto tile : tiles) {
      for (int batch = tile ? maximum_batch : 1;; batch = std::max(1, batch / 2)) {
        auto& traced_plan = traced.emplace_back();
        auto* plan = &traced_plan;
        plan->representation = "anima:" + op + ":" + std::to_string(tile);
        plan->tile_width = plan->tile_height = tile;
        plan->tile_batch = batch;
        if (vae_needed) plan->forward_count = 0;
        plan->complete = true;
        std::vector<StreamingLayoutPlan> block_layouts;
        std::size_t block_storage = 0, block_upload = 0;
        std::size_t vae_maximum_block = 0, vae_branch_upload = 0;
        AnimaPipeline pipeline(torch::Device(torch::kMeta), compute_dtype);
        pipeline.set_bundle(prepared.bundle);
        pipeline.impl_->plan_sizes = sizes ? std::optional<AnimaStageSizes>(*sizes) : std::nullopt;
        {
            // The components the replay runs, shape-only, bound to Meta storage: constant work of the key's
            // layouts (paused: never the stage's trace or pool).
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            ShapeModuleConstructionScope shape;
            if (denoise) {
                pipeline.impl_->dit = AnimaDiT(2048, anima_dit_block_count(weights->weights));
                pipeline.impl_->dit->to(torch::kMeta, compute_dtype);
                pipeline.impl_->dit_loaded = true;
                pipeline.impl_->dit_lora_sig = resolved_stack_sig(request.resolved_loras);
                for (const auto& parameter : pipeline.impl_->dit->named_parameters()) {
                    const auto* source = weights->weights.get(parameter.key());
                    if (!source || fb::weight_sizes(*source) != fb::weight_sizes(parameter.value())
                        || source->scalar_type() != compute_dtype || !fb::is_contiguous(*source) || !source->device().is_cpu())
                        throw std::logic_error("Anima prepared DiT differs from module: " + parameter.key());
                    if (parameter.key().starts_with("blocks."))
                        block_upload = checked_resource_add(block_upload, fb::weight_bytes(*source));
                    plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes,
                        aligned_device_tensor_bytes(fb::weight_bytes(*source)));
                    plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, fb::weight_bytes(*source));
                }
                // restore_module_from_host materialises buffers as well as
                // parameters. The DiT's position/frequency state is an 8 MiB
                // buffer at production geometry; omitting it made a resident
                // plan exactly 8 MiB smaller than the load it authorized.
                for (const auto& buffer : pipeline.impl_->dit->named_buffers()) {
                    const auto* source = weights->weights.get(buffer.key());
                    if (!source || fb::weight_sizes(*source) != fb::weight_sizes(buffer.value())
                        || source->scalar_type() != buffer.value().scalar_type()
                        || !fb::weight_dense(*source) || !source->device().is_cpu())
                        throw std::logic_error("Anima prepared DiT buffer differs from module: " + buffer.key());
                    if (buffer.key().starts_with("blocks."))
                        block_upload = checked_resource_add(block_upload, fb::weight_bytes(*source));
                    plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes,
                        aligned_device_tensor_bytes(fb::weight_bytes(*source)));
                    plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, fb::weight_bytes(*source));
                }
                for (std::size_t index = 0; index < pipeline.impl_->dit->blocks->size(); ++index) {
                    auto& block = *pipeline.impl_->dit->blocks[index];
                    const auto layout = module_layout(block, compute_dtype);
                    block_storage = checked_resource_add(block_storage, layout.bytes);
                    if (std::none_of(block_layouts.begin(), block_layouts.end(),
                        [&](const auto& existing) { return existing.layout_hash == layout.hash; }))
                        block_layouts.push_back({"anima-block-" + std::to_string(index), layout.hash, layout.bytes});
                }
            }
            if (vae_needed) {
                pipeline.impl_->vae = QwenImageVAE();
                pipeline.impl_->vae->to(torch::kMeta, torch::kFloat32);
                pipeline.impl_->vae_loaded = true;
                for (const auto& parameter : pipeline.impl_->vae->named_parameters()) {
                    const auto source = prepared.bundle.vae.get(parameter.key());
                    if (!source || source->shape != fb::weight_sizes(parameter.value()))
                        throw std::logic_error("Anima VAE source differs from module: " + parameter.key());
                    plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes,
                        aligned_device_tensor_bytes(fb::weight_bytes(parameter.value())));
                    plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, fb::weight_bytes(parameter.value()));
                }
                for (const auto& [prefix, module] : pipeline.impl_->vae->stream_blocks(encode)) {
                    (void)prefix;
                    vae_maximum_block = std::max(vae_maximum_block, module_layout(*module, torch::kFloat32).bytes);
                    for (const auto& parameter : module->parameters())
                        vae_branch_upload = checked_resource_add(vae_branch_upload, fb::weight_bytes(parameter));
                    for (const auto& buffer : module->buffers())
                        vae_branch_upload = checked_resource_add(vae_branch_upload, fb::weight_bytes(buffer));
                }
            }
        }
        StageResourcePlanScope selection(std::make_shared<StageResourcePlan>(*plan));
        MetaOperatorPlanningScope operators(card.cuda_index(), *plan, card.total_vram_bytes());
        // Generation replays without gradients; a training step's replay
        // records them, exactly as its execution does.
        torch::AutoGradMode grad_mode(components.record_gradients);
        MetaAllocationTraceScope trace(512, true);
        torch::Tensor output;
        InpaintConditioning inpaint_output;
        components.body(pipeline, output, inpaint_output);
        // (the one output / pool / activation arithmetic; each storage once)
        auto draft = fb::draft_of(*plan);
        fb::finish_trace(draft, trace, {output, inpaint_output.clean, inpaint_output.keep});
        plan = &draft.plan;   // (from here on the draft's plan: plain fields only)
        if (denoise) {
            // (the replay walks every step: its forwards are the run's; the steps are keyed)
            plan->forward_count = pipeline.impl_->dit->metadata_forward_count;
            if (!plan->forward_count && components.requires_forward)
                throw std::logic_error("Anima metadata sampling executed no forwards");
            if (!plan->forward_count) plan->forward_count = 1;
            if (runtime_tuning().anima.fp8_enabled) plan->complete = false;
        }
        // Training stages run resident only: a streamed base cannot be
        // differentiated through, and the INI's streaming opt-in is a
        // generation policy.
        const bool force_streamed = components.resident_only ? false
            : (denoise && runtime_tuning().stream_always("anima_dit")) ||
              (vae_needed && runtime_tuning().stream_always("anima_vae"));
        if (!force_streamed) alternatives.push_back(draft);
        // Streamed alternatives only when the INI opts in (always_stream):
        // offered freely, the selector took them whenever the resident plan's
        // eviction was priced infinite by peers' pins (owner: image families
        // run resident; streaming is not a fallback). Skip only THIS
        // candidate's streamed variants: the tile/batch loop must go on.
        // b3046a1c returned here, which kept only the first (untiled) plan
        // -- a 2048 hires VAE encode then fit no 12 GB card and every large
        // Anima hires job failed on maltose (16-24 a day before 09-21, 0 after).
        if (!force_streamed) { if (batch == 1) break; continue; }
        if (vae_needed) {
            if (!plan->forward_count) throw std::logic_error("Anima VAE metadata executed no tile forwards");
            const int forced_depth = runtime_tuning().prefetch_depth_override;
            const int maximum_depth = forced_depth > 0 ? forced_depth
                : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
            const auto layout = tensor_layout({{"anima-vae-block", c10::kByte,
                {static_cast<std::int64_t>(vae_maximum_block)}}});
            for (int depth = forced_depth > 0 ? maximum_depth : 1; depth <= maximum_depth; ++depth) {
                auto streamed_draft = draft;
                auto& streamed = streamed_draft.plan;
                streamed.representation += ":vae-streamed:" + std::to_string(depth);
                streamed.streamed = true;
                streamed.prefetch_depth = depth;
                streamed.resident_weights_bytes = 0;
                streamed.initial_h2d_bytes = 0;
                streamed.h2d_bytes_per_forward = vae_branch_upload;
                streamed.streaming_layouts = {{"anima-vae-block", layout.hash, vae_maximum_block}};
                streamed.streaming_ring_bytes = checked_resource_mul(vae_maximum_block,
                    static_cast<std::size_t>(depth + 1));
                alternatives.push_back(std::move(streamed_draft));
            }
        }
        if (denoise && plan->complete) {
            const auto* dispatcher = dispatcher_for_generate();
            if (!dispatcher) throw std::logic_error("Anima streaming planning has no dispatcher");
            const int max_depth = std::min(static_cast<int>(pipeline.impl_->dit->blocks->size()),
                std::max(1, dispatcher->defaults().prefetch_depth));
            if (block_storage > plan->resident_weights_bytes || block_upload > plan->initial_h2d_bytes)
                throw std::logic_error("Anima streaming blocks exceed full representation");
            for (int depth = 1; depth <= max_depth; ++depth) {
                auto streamed_draft = draft;
                auto& streamed = streamed_draft.plan;
                streamed.representation += ":streamed:" + std::to_string(depth);
                streamed.streamed = true;
                streamed.prefetch_depth = depth;
                streamed.streaming_layouts = block_layouts;
                streamed.resident_weights_bytes -= block_storage;
                streamed.initial_h2d_bytes -= block_upload;
                // A data-dependent FBCache skip may save uploads; admission and
                // transfer pricing include every block for every actual CFG or
                // composable sampler invocation before that result is known.
                streamed.h2d_bytes_per_forward = block_upload;
                for (const auto& layout : block_layouts)
                    streamed.streaming_ring_bytes = checked_resource_add(streamed.streaming_ring_bytes,
                        checked_resource_mul(static_cast<std::size_t>(depth + 1), layout.entry_bytes));
                alternatives.push_back(std::move(streamed_draft));
            }
        }
        if (batch == 1) break;
      }
    }
    return alternatives;
}

}  // namespace foxburrow
