// anima_pipeline.cpp — production pipeline for the Anima (Cosmos-Predict2-2B) family.
//
// Mirrors ZImagePipeline's stage structure, but:
//   * RESIDENT load (no GpuLedger / BlockPrefetcher / SdxlComponentOwner) — the
//     whole stack is ~5.5 GB (DiT 3.9 + Qwen 1.1 + VAE 0.25), so all three
//     components stay resident on the pipeline's device.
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

#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/component_id.hpp"           // payload_hash_of / content_tag
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/component_model.hpp"       // ComponentStore / ComponentModel masters
#include "foxburrow/sdxl_components.hpp"       // pooled checkpoint host tier (baked DiT bags)
#include <c10/cuda/CUDAGuard.h>
#include "foxburrow/cost_model.hpp"             // vram_coeff::kAnimaDitGateBpp
#include "foxburrow/cosmos_dit.hpp"
#include "foxburrow/image_io.hpp"                // decode_image_bytes / lanczos_resize_u8 (img2img)
#include "foxburrow/fp8_native.hpp"        // has_fp8_tensorcores (sm_89+ gate)
#include "foxburrow/lora.hpp"                    // bake_module_inplace (GPU-resident LoRA bake)
#include "foxburrow/noise_blend.hpp"            // make_job_generator (per-job stochastic sampler RNG)
#include "foxburrow/realesrgan.hpp"             // rrdbnet_tiled_forward / pick_rrdbnet_tile_size (hires)
#include "foxburrow/qwen3_encoder.hpp"          // Qwen3Model + qwen_module_cache()
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/qwenimage_vae.hpp"
#include "foxburrow/safetensors.hpp"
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

double time_snr_shift(double a, double t) { return a * t / (1.0 + (a - 1.0) * t); }

// Rectified-flow SGM-uniform schedule for ModelSamplingDiscreteFlow(shift=3.0,
// multiplier=1.0): timesteps = linspace(1.0, sigma_min, steps+1)[:-1], sigmas =
// time_snr_shift(3, t) for each, then a trailing 0.0. multiplier=1.0 => the DiT
// is fed t == sigma directly.
std::vector<double> make_sigmas(int steps) {
    const double shift   = 3.0;
    const double t_start = 1.0;
    const double t_end   = time_snr_shift(shift, 0.001);
    std::vector<double> sig;
    sig.reserve(steps + 1);
    for (int i = 0; i < steps; ++i) {
        const double t = t_start + (t_end - t_start) * static_cast<double>(i) / steps;
        sig.push_back(time_snr_shift(shift, t));
    }
    sig.push_back(0.0);
    return sig;
}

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
        sig.push_back(time_snr_shift(3.0, frac));                // flow sigma at that fraction
    }
    sig.push_back(0.0);
    return sig;
}

// The rectified-flow sigma trajectory the DiT sampling walks, honoring `scheduler`
// (beta57 vs default) AND — for img2img/hires — truncated to start partway down the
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
    auto sig = (sched_norm == "beta57") ? make_beta57_sigmas(steps) : make_sigmas(steps);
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

// Base pass: truncate only for img2img (init_image present), keyed on denoising_strength.
std::vector<double> build_anima_schedule(const GenerateParams& req, int steps) {
    return build_anima_schedule_core(req.scheduler, steps, req.denoising_strength,
                                     /*truncate=*/!req.init_image.empty());
}

// Hires pass: ALWAYS truncated — the hires pass is an img2img on the upscaled base
// latent — keyed on hires_denoise + hires_steps (falls back to steps, then 30).
std::vector<double> build_anima_hires_schedule(const GenerateParams& req) {
    const int steps = req.hires_steps > 0 ? req.hires_steps
                                          : (req.steps > 0 ? req.steps : 30);
    return build_anima_schedule_core(req.scheduler, steps, req.hires_denoise,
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

// Deterministic "only masked" crop box, a PURE function of req (mask + dims + padding) so every
// stage — init_latent, dit_sample, vae_decode paste-back — recomputes the SAME box independently
// (no cross-stage threading needed, cross-GPU-safe). full_res=false ⇒ whole-frame inpaint.
struct AnimaInpaintBox { bool full_res = false; int x1 = 0, y1 = 0, x2 = 0, y2 = 0; };
static AnimaInpaintBox anima_inpaint_box(const GenerateParams& req, int procW, int procH) {
    AnimaInpaintBox b;
    // Full-res ("only masked") crop is incompatible with hires/Enhance, exactly as in
    // the SDXL twin (pipeline.cpp:1042-1048): the whole frame gets ESRGAN+hires-refined,
    // so cropping to the mask (and pasting back) would leave the rest un-enhanced and can
    // duplicate the subject when the crop overlaps it. Without this term the hires pass
    // re-derived the box at hires dims and blended a ZOOMED crop into the un-zoomed
    // full-frame ESRGAN latent, then pasted that canvas back into a plain lanczos upscale
    // — discarding the whole-frame ESRGAN work outside the box as well. Because this
    // function is the single pure source consulted by stage_init_latent, run_dit_sampler
    // and stage_vae_decode, the one term makes all three fall back to whole-frame
    // consistently. Note the HTTP layer defaults inpaint_full_res to 1, so every Anima
    // inpaint+hires request reaches here unless the caller explicitly passes 0.
    if (req.init_image.empty() || req.init_mask.empty() || !req.inpaint_full_res
        || req.hires_upscale > 1.001f) return b;
    const int W = procW, H = procH;
    auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
    // Reduce ANY multi-channel mask to luminance (channel 0). decode_image_bytes with
    // prefer_rgba=false keeps the source channel count, so an L/A grayscale+alpha PNG
    // arrives as [H,W,2] — `>= 3` left that unreduced, and the expand({...,3}) below then
    // threw on the size-2 dim (a size-2 dim cannot grow to 3). Channel 0 is luminance for
    // L=1 / LA=2 / RGB=3 / RGBA=4 alike, so `> 1` is the correct test — and it matches the
    // three sibling reductions (:274, :958, :1484).
    if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
    if (mh.size(0) != H || mh.size(1) != W)
        mh = lanczos_resize_u8(mh.expand({mh.size(0), mh.size(1), 3}).contiguous(), H, W)
                 .slice(2, 0, 1).contiguous();
    auto m = mh.to(torch::kFloat32).div_(255.0f).permute({2, 0, 1}).contiguous()
               .unsqueeze(0);   // [1,1,H,W] 1=repaint (CPU)
    if (req.mask_invert) m = (1.0 - m);
    if (req.mask_blur > 0) m = mask_feather(m, static_cast<double>(req.mask_blur));
    int x1, y1, x2, y2;
    if (!crop_region(m, req.inpaint_full_res_padding, W, H, x1, y1, x2, y2)) return b;
    expand_region(x1, y1, x2, y2, /*proc*/ W, H, /*img*/ W, H);
    if (x2 - x1 < 8 || y2 - y1 < 8) return b;   // degenerate box → fall back to whole-frame
    b.full_res = true; b.x1 = x1; b.y1 = y1; b.x2 = x2; b.y2 = y2;
    return b;
}

// Decode the inpaint mask → repaint prob [1,1,procH,procW] on `dev` (1=repaint, UNblurred), with
// mask_invert applied and cropped+upscaled to the same full_res box as the image. Shared by the
// fill (stage_init_latent) path so its mask matches run_dit_sampler's keep mask exactly.
static torch::Tensor anima_repaint_mask(const GenerateParams& req, const AnimaInpaintBox& box,
                                        int Himg, int Wimg, torch::Device dev) {
    auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
    if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
    if (mh.size(0) != Himg || mh.size(1) != Wimg) mh = lanczos_resize_u8(mh, Himg, Wimg);
    if (box.full_res)
        mh = lanczos_resize_u8(
            mh.slice(0, box.y1, box.y2).slice(1, box.x1, box.x2).contiguous(), Himg, Wimg);
    auto r = mh.to(torch::kFloat32).div_(255.0f).permute({2, 0, 1}).contiguous().unsqueeze(0).to(dev);
    if (req.mask_invert) r = (1.0 - r);
    return r;   // [1,1,Himg,Wimg] 1=repaint
}

// inpaint_fill=0 ("fill"): bleed the surrounding (keep) colours inward across the masked region so
// the init isn't anchored to the original masked content. Push-pull pyramid (avg-pool down until the
// hole is a single covered pixel, then blend each finer level's known pixels back up) — robust at any
// size. img [1,3,H,W] any range; mask [1,1,H,W] 1=repaint. Ported from the SDXL inpaint_masking_fill.
// (anima_masking_fill removed — identical to the SDXL original except its final clamp,
//  now shared as inpaint_common::masking_fill(..., clamp01=false): Anima images are in
//  [-1,1], so the SDXL [0,1] clamp must NOT be applied here.)

// Generic resident load: copy every named parameter from `file` (under `prefix`)
// into GPU storage of `dtype`; non-float tensors keep their file dtype. Buffers
// (rope tables etc. are computed, not stored) are only copied if present.
int load_resident(torch::nn::Module& m, SafetensorsFile& file,
                  const std::string& prefix, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    int n = 0, miss = 0;
    std::size_t h2d_bytes = 0;   // device bytes this walk copied up (raw copy_ bypasses the ring tally)
    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        const std::string fkey = prefix + kv.key();
        auto entry = file.get(fkey);
        if (!entry) { spdlog::warn("[anima] missing param: {}", fkey); ++miss; continue; }
        auto cpu = file.materialize(fkey);
        const auto tdt = at::isFloatingType(cpu.scalar_type()) ? dtype : cpu.scalar_type();
        std::vector<int64_t> sizes(entry->shape.begin(), entry->shape.end());
        kv.value().set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(tdt)));
        kv.value().data().copy_(cpu.to(tdt), /*non_blocking=*/true);
        h2d_bytes += static_cast<std::size_t>(kv.value().nbytes());
        ++n;
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        const std::string fkey = prefix + kv.key();
        auto entry = file.get(fkey);
        if (!entry) continue;
        kv.value().set_data(file.materialize(fkey).to(device));
        h2d_bytes += static_cast<std::size_t>(kv.value().nbytes());
    }
    // This walk copies with bare Tensor::copy_/.to(), which bypasses PinnedStagingRing::copy_h2d
    // and so the per-thread H2D tally the ring feeds. Accrue what actually moved so the enclosing
    // ComponentLoadScope's fill-end line reports this component's H2D bytes like everyone else's.
    if (device.is_cuda()) add_component_h2d_bytes(h2d_bytes);
    // A partial load IS published (flux2 / zimage do the same); an error-level
    // line names it. Turning this into a throw needs the installed checkpoints'
    // key sets verified against the module first, or one optional tensor fails
    // every Anima job on the bundle.
    if (miss) spdlog::error("[anima] {} missing params under '{}' — module published PARTIAL", miss, prefix);
    return n;
}

// (capture_anima_dit_to_host / materialize_anima_dit_from_weights DELETED.
//  They were line-for-line capture_module_to_host / restore_module_from_host in
//  weights.hpp, which the generic ComponentModel host-master path now calls --
//  so the baked-DiT host round-trip is the same code every family uses.)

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

// Per-stage check-and-evict (mirrors SDXL's ensure_vram_for_stage). Reserve `need` activation
// bytes on `dev`, evicting LRU NON-active registry entries ONLY IF it doesn't already fit — so a
// roomy card evicts nothing and stays warm, a tight card frees the exact deficit. If it still
// can't fit after evicting everything evictable, FAIL CLEANLY (throw) so the runner turns it into
// JobFailed → the bot SetErrors it — NEVER let the forward crawl the allocator to a hang. `active`
// holds THIS stage's live component tokens so they're never the eviction victim.
// Churn-avoidance headroom kept free (beyond the stage's own activation) so the
// caching allocator ALWAYS has room to cache freed blocks. Near the budget ceiling
// the allocator can't cache, so every activation alloc/free degrades to a raw
// cudaMalloc/cudaFree syscall — the forward still completes but ~100× slower (the
// job-223 "12-minute DiT_SAMPLE" that never OOM'd and never tripped the fence). We
// pass need+floor to reserve_for so eviction leaves this margin; a job-233-style
// coexisting clean DiT is the natural victim and gets reclaimed here.
constexpr std::size_t kStageChurnFloorBytes = 1024ull * 1024 * 1024;   // 1 GiB

// VAE-ENCODE OOM fix (hires_encode / init_latent / enhance). kMaxEncodeTileLatent caps the encode
// tile at 64 latent (512 px) ⇒ a single ~256 MiB peak conv activation, well under max_split_size_mb:
// 512. The encode ALWAYS tiles (never whole-frame), so the allocator never needs a ≥1.5 GiB
// CONTIGUOUS run — the fragmentation fault (inactive-split, emptyCache-frees-0) cannot occur; the
// small tile is served from the fragmented reserved-but-free pool or a small driver hole. The OOM
// was a fragmentation problem, not capacity (models are ~5 GiB on a 12 GiB card), so bounding the
// alloc — NOT evicting a model — is the fix.
constexpr int kMaxEncodeTileLatent = 64;    // 512 px tile → ~256 MiB peak

// Per-stage check-and-evict. Reserves the stage's activation working set PLUS a
// churn-avoidance floor, evicting LRU non-active entries only as far as needed to
// reach that target (never over-evicting past it). If the activation itself can't
// fit even after full eviction, throw an OOM-WORDED error: the gpu_runner's is_oom
// backstop hard-evicts everything-but-this-model and fails the stage, and the bot
// re-queues it (bounded by MaxOomRetries) so it can retry on a roomier burrow, then
// terminalizes — a clean fatal, NEVER a silent allocator thrash.
// Returns a reservation that OWNS boolean pins on `active` for the whole
// forward. Anima was the one family 1a3baf6 did not convert -- SDXL, Z-Image
// and Flux2 all got a pin window, Anima kept a void check-and-evict. `active`
// only stops the eviction planner picking a victim DURING this call; an
// off-ledger consumer (a tagger forward, a cross-GPU ESRGAN/VAE through
// reserve_aux) allocates on the device without going through admission at all,
// and could drop an Anima component mid-forward. The caller MUST hold the
// returned reservation across the stage.
// (ensure_stage_vram DELETED -- folded into the shared reserve_stage_run() in
//  gpu.cpp together with wan_ensure_stage_vram, its near-verbatim twin.)

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────

struct AnimaPipeline::Impl {
    torch::Device        device;
    c10::ScalarType      dtype;
    const Qwen3Tokenizer* qtok;
    const T5Tokenizer*    ttok;
    Bundle               bundle;

    Qwen3Model    qwen{nullptr};  bool qwen_loaded = false;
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
    std::shared_ptr<std::string>       qwen_sig;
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

    Impl(torch::Device d, c10::ScalarType dt, const Qwen3Tokenizer& q, const T5Tokenizer& t)
        : device(d), dtype(dt), qtok(&q), ttok(&t) {}

    torch::Tensor ids_to_tensor(const std::vector<int64_t>& v) const {
        return torch::tensor(v, torch::TensorOptions().dtype(torch::kInt64))
                   .reshape({1, static_cast<long>(v.size())}).to(device);
    }
};

AnimaPipeline::AnimaPipeline(torch::Device device, c10::ScalarType inference_dtype,
                             const Qwen3Tokenizer& qwen_tokenizer, const T5Tokenizer& t5_tokenizer)
    : impl_(std::make_unique<Impl>(device, inference_dtype, qwen_tokenizer, t5_tokenizer)) {}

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
    // never true and every job cold-reloaded. ModelSource compares by path.)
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

// Qwen3-0.6B geometry, in ONE place. The loader and the host-master builder must
// agree exactly -- a master restored into a differently-shaped module would fail
// at load_into with a missing/unused report rather than silently, but the two
// spellings would still be a latent drift. FULL resident load: the 0.6B encoder is
// small, so no per-layer streaming like Z-Image's 4B.
static Qwen3Model anima_qwen3_structure() {
    return Qwen3Model(/*vocab=*/151936, /*hidden=*/1024, /*num_layers=*/28,
                      /*num_heads=*/16, /*num_kv=*/8, /*head_dim=*/128,
                      /*intermediate=*/3072, /*rope_theta=*/1000000.0, /*max_pos=*/40960);
}

Qwen3Model& AnimaPipeline::load_qwen() {
    if (!impl_->qwen_loaded) {
        if (!impl_->bundle.text_encoder) throw std::runtime_error("anima: no text_encoder in bundle");
        // Content-addressed SHARED Qwen3 cache. Key on the file's content_tag — a
        // byte-identical Qwen3-0.6B resolves to ONE refcounted GPU copy. label =
        // stage_model_or(...) so the registry entry's label == the stage's
        // model_ref.label and the scheduler's resident-weight credit fires.
        const auto payload = payload_hash_of(
            content_tag(impl_->bundle.text_encoder->path()) + ":qwen");
        auto loaded = qwen_module_cache().get(
            payload, impl_->device, impl_->dtype, "qwen3",
            stage_model_or("Anima-Qwen3"), /*evict_priority=*/1.0,
            impl_->bundle.text_encoder.path(),
            [src = impl_->bundle.text_encoder](Qwen3Model& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                m = anima_qwen3_structure();
                // LOAD_TEXT_ENCODER queue_stages row: the Qwen3 disk-read + H2D (cold miss only).
                ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER, stage_model_or("Anima-Qwen3"));
                auto f = src.read();   // transient; the master is captured from the module after
                load_resident(*m, *f, "model.", dev, dt);
            },
            /*family=*/"anima",
            /*min_bytes=*/nullptr,
            // HOST MASTER. Anima's Qwen3-0.6B is a plain resident load with no
            // quantisation and no in-place mutation, and its geometry is fixed
            // constants rather than anything read from the file -- so the structure
            // can be rebuilt without the file, which is the whole precondition for
            // a master. No FinishFn: there is no per-card work to keep out of it.
            //
            // Note this store is SHARED with Z-Image (4B) and Flux2 (8B), which
            // build different geometries. That is safe because the key is the
            // file's content_tag: a different encoder is a different key and gets
            // its own master with its own builder. It would NOT be safe to key on
            // anything coarser.
            /*builder=*/[](Qwen3Model& m, torch::Device, c10::ScalarType) {
                m = anima_qwen3_structure();
            });
        impl_->qwen        = loaded.model;
        impl_->qwen_token  = loaded.token;
        impl_->qwen_mu     = loaded.mu;    // shared-copy mutation guard (GPU-split)
        impl_->qwen_sig    = loaded.sig;
        // The writer fence is recorded inside ComponentModel::materialise,
        // before the copy is published to waiters (round-6).
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        impl_->qwen_loaded = true;
    }
    return impl_->qwen;
}
void AnimaPipeline::unload_qwen() {
    impl_->qwen = Qwen3Model{nullptr}; impl_->qwen_loaded = false;
    impl_->qwen_token = kNoTenant;
}
bool AnimaPipeline::qwen_loaded() const { return impl_->qwen_loaded; }

AnimaDiT& AnimaPipeline::load_dit(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& loras,
    const std::vector<LoraRequest>& lora_reqs)
{
    if (!impl_->bundle.primary) throw std::runtime_error("anima: no primary (DiT) in bundle");

    // LoRA-stack signature — deterministic over (content, scale), so an identical stack
    // hits the SAME baked variant. "" = clean DiT.
    std::string lora_sig;
    for (const auto& [f, s] : loras)
        if (f) lora_sig += f->label() + "@" + std::to_string(s) + ";";

    // Already holding the DiT for this exact stack (warm) → reuse.
    if (impl_->dit_loaded && impl_->dit_lora_sig == lora_sig) return impl_->dit;

    // Switching variants: release our hold on the outgoing DiT so it becomes EVICTABLE (use_count→1 in
    // the cache). We do NOT drop it — the per-stage check-and-evict in stage_dit_sample reclaims it
    // ONLY IF the incoming DiT + activations don't otherwise fit, so on a roomy card (or the idle
    // sibling GPU) it stays warm for reuse. The content-addressed cache keeps each distinct stack, so
    // an iterating LoRA user's repeat hits the warm baked variant with zero reload.
    if (impl_->dit_loaded) {
        impl_->dit        = AnimaDiT{nullptr};
        impl_->dit_loaded = false;
        impl_->dit_token  = kNoTenant;
    }

    // Per-LoRA (name, on-disk bytes) for the LOAD_LORA / BAKE_LORA stage rows.
    std::vector<std::pair<std::string, std::size_t>> lora_named;
    for (std::size_t i = 0; i < loras.size(); ++i) {
        std::string nm = (i < lora_reqs.size() && !lora_reqs[i].name.empty())
                             ? lora_reqs[i].name : ("lora#" + std::to_string(i));
        const std::size_t by = loras[i].first ? loras[i].first->bytes() : 0;
        lora_named.emplace_back(std::move(nm), by);
    }

    // Baked variants get their OWN content-addressed cache entry (model DiT + lora-sig), so
    // the clean DiT and each distinct LoRA stack coexist / evict independently and a REPEAT
    // of the same stack reuses the already-baked module (no re-bake).
    const std::string tag = std::string("anima_dit")
                          + (lora_sig.empty() ? std::string() : (":lora:" + lora_sig));
    const auto payload = payload_hash_of(content_tag(impl_->bundle.primary->path()) + ":" + tag);

    // HOST MASTER (plan §2). The DiT -- clean or baked -- now keeps its post-math
    // weights in the shared [cache-N] pool through the generic ComponentModel
    // contract, so a VRAM eviction costs an H2D restore rather than a full
    // re-read (clean) or a ~30 s re-bake (baked).
    //
    // This REPLACES the bespoke AnimaCheckpoint bag that used to do the baked
    // half by hand. That bag was a second host store keyed by FILE, charged to
    // the checkpoint pool alongside the component master -- exactly the
    // "two ways to do the same thing" the rewrite exists to delete, and it
    // double-charged host RAM the moment masters started carrying real bytes.
    // capture_anima_dit_to_host / materialize_anima_dit_from_weights were
    // line-for-line the generic capture_module_to_host / restore_module_from_host,
    // so they go with it.
    //
    // The key is already bake-aware: `tag` above folds the canonical lora sig into
    // the payload BEFORE hashing, so a baked variant is its own ContentKey and its
    // master can never be restored for a clean request. That property is what
    // makes capturing a mutated module safe here -- it is load-bearing, not
    // incidental, because bake_module_inplace merges the stack into the weights.
    auto loaded = anima_dit_cache().get(
        payload, impl_->device, impl_->dtype, "anima_dit",
        stage_model_or("Anima-DiT"),
        // A bake has an unbounded keyspace (one per distinct stack), so it must
        // evict ahead of the clean bases it was derived from -- the same 0.10 the
        // plan gives sdxl-bakes. This used to come from the AnimaCheckpoint bag's
        // type priority; it moves here with the master.
        /*evict_priority=*/lora_sig.empty() ? 1.0 : 0.10,
        impl_->bundle.primary.path(),
        [src = impl_->bundle.primary, loras, lora_named](AnimaDiT& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
            m = AnimaDiT();

            {   // LOAD_DIT queue_stages row: the DiT disk-read + H2D (only on a cold cache miss).
                ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("Anima-DiT"));
                auto f = src.read();   // transient
                load_resident(*m, *f, "model.diffusion_model.", dev, dt);
            }
            if (!loras.empty()) {
                // GPU-resident bake: merge the stack W+=Δ into the freshly-loaded clean DiT on
                // THIS card (fast; prod CPUs are slow). kohya `lora_unet_blocks_N_*` keys map 1:1
                // to the Cosmos module names. LoraBakeScope emits the LOAD_LORA (delta read) +
                // BAKE_LORA (merge) queue_stages rows so the LoRA work is visible.
                LoraBakeScope bake_scope(lora_named);
                std::size_t budget = 0;
                if (Gpus::instance().card(dev.index()).has_residency()) {
                    const std::size_t kMargin = 512ull * 1024 * 1024;
                    const std::size_t avail =
                        Gpus::instance().card(dev.index()).available_bytes();
                    const std::size_t hdr = (avail > kMargin) ? (avail - kMargin) : (avail / 2);
                    budget = std::clamp<std::size_t>(hdr, 128ull * 1024 * 1024,
                                                          2048ull * 1024 * 1024);
                }
                foxburrow::bake_module_inplace(*m, "lora_unet_", loras, dev, budget);
            }
            // NOTE: fp8 promotion is deliberately NOT here -- see the FinishFn below.
        },
        /*family=*/"anima",
        /*min_bytes=*/nullptr,
        // Phase B structure. AnimaDiT's geometry is fixed (Cosmos-Predict2-2B), so
        // the shape needs no file -- which is precisely what lets the master exist.
        /*builder=*/[](AnimaDiT& m, torch::Device, c10::ScalarType) { m = AnimaDiT(); },
        // ARCH-DEPENDENT, THEREFORE PER-CARD, THEREFORE AFTER THE CAPTURE.
        //
        // quantize_fp8 rewrites the big projections in place into E4M3 + per-tensor
        // scales. A master is shared by every card and its ContentKey carries no
        // architecture, so capturing a quantised module would hand one card's fp8
        // state to a card of a different arch -- or to one with no fp8 tensor cores
        // at all. FinishFn runs after the master is taken, so the master stays the
        // portable bf16 truth and each card quantises its own copy from it.
        //
        // The INI toggle is intent, not capability: fp8 E4M3 tensor cores exist only
        // on sm_89+, so on Ampere or older this stays bf16 however the INI is set.
        // `arch` is the per-arch CALIBRATION key, not the gate.
        //
        // LoRA'd DiTs stay bf16: a baked Δ merges into the bf16 `weight`, which the
        // fp8 GEMM bypasses -- so quantising a bake would silently discard it.
        /*finish=*/[payload, baked = !loras.empty()](
            AnimaDiT& m, torch::Device dev, c10::ScalarType) {
            if (baked) return;
            if (!(foxburrow::runtime_tuning().anima.fp8_enabled
                  && foxburrow::fp8::has_fp8_tensorcores(dev))) return;
            int arch = 0;
            if (dev.is_cuda()) {
                auto p = at::cuda::getDeviceProperties(dev.index());
                arch = p->major * 10 + p->minor;
            }
            m->quantize_fp8(payload.digest.hex(), arch);
        });
    {
        // Publish under the writer guard so the load waits on in-flight readers,
        // and re-adopt the live copy's mutex — a lane holding a handle from an
        // earlier job would otherwise keep a mutex the store has replaced, and
        // two lanes locking different mutexes serialise nothing at all.
        SharedModuleGuard _pub(loaded.mu, impl_->device,
                               SharedModuleGuard::Mode::Exclusive);
        impl_->dit       = loaded.model;
        impl_->dit_token = loaded.token;
        impl_->dit_mu    = loaded.mu;
    }
    // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
    impl_->dit_lora_sig = lora_sig;
    impl_->dit_loaded   = true;
    return impl_->dit;
}
void AnimaPipeline::release_qwen_handle() {
    impl_->qwen = Qwen3Model{nullptr};
    impl_->qwen_loaded = false;
}

void AnimaPipeline::release_dit_handle() {
    // Module + loaded flag only; token and lora_sig stay. Clearing the sig
    // would be harmless but pointless -- load_dit re-derives it, and keeping it
    // lets the warm-reuse check at the top of load_dit still short-circuit when
    // the same stack comes back and the module is still in the cache.
    impl_->dit = AnimaDiT{nullptr};
    impl_->dit_loaded = false;
}

void AnimaPipeline::release_vae_handle() {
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
    if (!impl_->vae_loaded) {
        if (!impl_->bundle.vae) throw std::runtime_error("anima: no vae in bundle");
        // The Wan2.1 VAE is ALWAYS fp32 — key the cache on kFloat32 so it never
        // collides with a hypothetical bf16 entry of the same file.
        const auto payload = payload_hash_of(
            content_tag(impl_->bundle.vae->path()) + ":vae");
        auto loaded = anima_vae_cache().get(
            payload, impl_->device, torch::kFloat32, "anima_vae",
            stage_model_or("Anima-VAE"), /*evict_priority=*/1.0,
            impl_->bundle.vae.path(),
            [src = impl_->bundle.vae](QwenImageVAE& m, torch::Device dev, c10::ScalarType /*dt*/,
                                      const std::shared_ptr<const Weights>& /*host_w*/) {
                m = QwenImageVAE();
                // LOAD_VAE queue_stages row: the Qwen-Image VAE disk-read + H2D (cold miss only).
                ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("Anima-VAE"));
                auto f = src.read();   // transient
                m->load(*f, dev, torch::kFloat32);
            },
            /*family=*/"anima", /*min_bytes=*/nullptr,
            // HOST MASTER opt-in (plan §2). The VAE is the safe first conversion
            // in this family: fixed architecture, fp32, no LoRA and no
            // quantisation, so the captured master is card-independent and
            // cannot carry another request's state.
            //
            // The DiT is deliberately NOT converted yet. Its ContentKey is the
            // DiT payload WITHOUT the LoRA sig, and its LoRA branch bakes the
            // stack into the module -- so a master captured from a baked load
            // would be restored for a clean request, silently rendering with
            // someone else's LoRA. That needs the key to fold in the bake sig
            // (ContentKey::of_bake) first; see the note at load_dit.
            /*builder=*/[](QwenImageVAE& m, torch::Device, c10::ScalarType) {
                m = QwenImageVAE();
            });
        impl_->vae        = loaded.model;
        impl_->vae_token  = loaded.token;
        impl_->vae_mu     = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        impl_->vae_loaded = true;
    }
    return impl_->vae;
}
void AnimaPipeline::unload_vae() {
    impl_->vae = QwenImageVAE{nullptr}; impl_->vae_loaded = false;
    impl_->vae_token = kNoTenant;
}
bool AnimaPipeline::vae_loaded() const { return impl_->vae_loaded; }

// ───────────────────────────── stage methods ────────────────────────────────

// Encode ONE already-resolved prompt (a single schedule segment / region — NO scheduling
// or alternation left in it) → Qwen3 hidden context + T5 ids + per-T5-token A1111 weights.
// Assumes the caller has loaded + (if needed) LoRA-patched Qwen. Reused by stage_text_encode
// and run_dit_sampler's advanced-conditioning path.
AnimaPipeline::SingleCond AnimaPipeline::encode_one(const std::string& prompt) {
    torch::NoGradGuard ng;
    auto& q = load_qwen();
    // A1111 attention parse: strip the markup from BOTH encoder inputs + turn the parsed
    // per-fragment weights into a per-T5-token weight vector (see stage_text_encode notes).
    std::string clean;
    std::vector<int64_t> t5ids;
    std::vector<float>   t5wv;
    for (const auto& frag : foxburrow::parse_attention(prompt)) {
        if (frag.text == "BREAK") { clean += ' '; continue; }   // no 77-tok chunking here
        clean += frag.text;
        auto fids = impl_->ttok->encode(frag.text);             // unigram + trailing </s>
        if (!fids.empty() && fids.back() == impl_->ttok->eos_id())
            fids.pop_back();                                    // strip per-fragment EOS
        for (auto id : fids) { t5ids.push_back(id); t5wv.push_back(frag.weight); }
    }
    t5ids.push_back(impl_->ttok->eos_id());                     // single trailing </s>, weight 1.0
    t5wv.push_back(1.0f);
    SingleCond c;
    // Qwen: RAW encode of the CLEANED text (no chat template, no BOS) + final RMSNorm.
    c.qh  = q->norm->forward(q->encode_penultimate(impl_->ids_to_tensor(impl_->qtok->encode(clean))));
    c.t5  = impl_->ids_to_tensor(t5ids);
    c.t5w = torch::tensor(t5wv, torch::TensorOptions().dtype(torch::kFloat32))
                .reshape({1, static_cast<long>(t5wv.size())}).to(impl_->device);
    return c;
}

AnimaPipeline::TextCond AnimaPipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    auto& q = load_qwen();

    // ── Text-encoder LoRA (at-output) ───────────────────────────────────────────────
    // A LoRA stack may carry `lora_te_layers_N_*` factors for the Qwen3 encoder ON TOP OF
    // the `lora_unet_` DiT half (baked in stage_dit_sample). The `lora_te_` keys map 1:1
    // onto the Qwen module names (layers.N.self_attn.{q,k,v,o}_proj, layers.N.mlp.{gate,up,
    // down}_proj). The TE runs only 2 forwards/gen, so at-output is cheap and — unlike the
    // DiT — avoids a baked Qwen variant of the CONTENT-SHARED encoder: a RAII guard clears
    // the factors on every exit so the next job's Qwen is byte-identical. apply_lora with
    // prefix "lora_te_" is a no-op on a DiT-only LoRA (te_patched stays 0).
    // Holds the PIPELINE, not a raw module pointer, and re-checks liveness — the
    // same shape run_dit_sampler's guard was deliberately given, for the same
    // reason. release_qwen_handle() below nulls impl_->qwen, which makes the
    // ComponentModel DeviceCopy the sole owner, so the unload hook's use_count
    // test passes and a concurrent evictor can free the module synchronously.
    // Scope exit destroys in reverse declaration order, so `stage_hold` — whose
    // pin is the only thing protecting the encoder — dies BEFORE this guard: a
    // raw Qwen3ModelImpl* would be dereferenced in exactly that unpinned window.
    // The evictors that can be running there are named at the top of this file
    // (the pinned tagger forward, cross-GPU ESRGAN/VAE via reserve_aux).
    // GPU-SPLIT GUARD, held for the whole stage — the factors sit in the weights
    // until replaced, so releasing after the apply would let a sibling lane
    // rewrite them mid-encode. Taken UNCONDITIONALLY, including for a job with no
    // LoRAs: an empty want-sig against a copy that still carries factors is a
    // MISMATCH, so it goes exclusive and the clear below actually runs. Gating it
    // on `!resolved_loras.empty()` is what would let a clean job encode through
    // the previous job's conditioning. Same shape as SDXL's CLIP scopes.
    //
    // DECLARED BEFORE te_guard, and the order is load-bearing. Scope exit
    // destroys in REVERSE declaration order, so this arrangement gives
    // clear_loras() -> unlock. With te_guard first — as it was — the exclusive
    // lock was released BEFORE the clear ran, so on the throw path a peer lane
    // could already be forwarding the shared copy while this one stripped its
    // factors: exactly the window the scope exists to close.
    LoraScope qwen_access(impl_->qwen_mu, impl_->qwen_sig,
                          req.resolved_loras.empty() ? std::string{}
                                                     : canonical_stack_sig(req.loras));
    struct TeLoraClearGuard {
        AnimaPipeline::Impl* impl;
        ~TeLoraClearGuard() {
            if (impl && impl->qwen_loaded && impl->qwen)
                foxburrow::clear_loras(*impl->qwen);
        }
    } te_guard{ nullptr };
    if (qwen_access.needs_apply()) {
        foxburrow::clear_loras(*q);   // defensive: drop factors an aborted prior TE-LoRA job left
        // APPLY_LORA queue_stages row: the TE LoRA delta read-from-disk + at-output attach on the
        // Qwen3 encoder (a DiT-only LoRA no-ops here → a tiny row; a TE LoRA shows the real cost).
        int te_patched = 0;
        {
            ComponentLoadScope te_scope(StageKind::APPLY_LORA, stage_model_or("Anima-Qwen3"));
            // Arm the revert guard BEFORE the attach loop: if apply_lora throws partway,
            // the already-attached deltas must still be reverted, or they leak permanently
            // onto the SHARED Qwen3 module and contaminate every later job. (No-op revert
            // when nothing was patched.)
            te_guard.impl = impl_.get();
            for (const auto& [lfile, lscale] : req.resolved_loras)
                if (lfile) te_patched += foxburrow::apply_lora(*q, WeightSource(*lfile), "lora_te_", lscale);
        }
        if (te_patched > 0)
            spdlog::info("[anima] text-encoder LoRA: patched {} Qwen3 module(s) at-output", te_patched);
        qwen_access.mark_applied();
        // DISARM on success: the factors now MATCH the sig the scope just
        // recorded, so the revert guard must not strip them at scope exit —
        // doing so would leave the copy clean while the sig advertises the
        // stack, and the next request for that stack would take the SHARED path
        // and encode against clean weights. te_guard is now purely the throw
        // path, where LoraScope's destructor poisons the sig instead (it only
        // marks applied on success), forcing the next requester to re-apply.
        te_guard.impl = nullptr;
    }

    // Per-stage check-and-evict for the Qwen3 forward (sequence-bounded → modest working set).
    // Held to the end of the stage: the pins die with it, not with the block.
    TenancyPins stage_hold;
    {
        // UNION with the pipeline's own token -- Anima shares one Qwen3/VAE
        // master across checkpoints, so its ledger label is frozen at the FIRST
        // requester and keep_set() resolves EMPTY for every later one.
        const std::unordered_set<TenantId> active = stage_keep_with({impl_->qwen_token});
        // The STAGE declares what it keeps; this used to be rebuilt here from
        // impl_->*_token, one of six per-family re-inventions of one idea.
        stage_hold = reserve_stage_run(impl_->device, "anima", "text_encode", 512ull * 1024 * 1024, active, kStageChurnFloorBytes);
    }

    // Primary (fast-path) conditioning: encode the pos/neg prompts as given. encode_one
    // resolves A1111 attention weighting ((x:2)/[x]/((x))). Prompt EDITING (scheduling
    // [a:b:N] / alternation [a|b] / composable AND) and regional prompting are resolved
    // LATER, in run_dit_sampler, which re-encodes per schedule-segment / per region with
    // Qwen kept resident — the rare path. The common case rides this single pre-encoded
    // cond (Qwen then evicts), so the fast path is unchanged.
    (void)q;   // load_qwen() already warmed + LoRA-patched above; encode_one reuses it.
    TextCond c;
    auto p = encode_one(req.positive_prompt);
    auto n = encode_one(req.negative_prompt);
    c.qh_pos = p.qh;  c.t5_pos = p.t5;  c.t5w_pos = p.t5w;
    c.qh_neg = n.qh;  c.t5_neg = n.t5;  c.t5w_neg = n.t5w;
    // Encoding is done; the hidden states are in `c`, so nothing needs the text
    // encoder any more. Release the handle for the same reason as the DiT and
    // VAE: while this pipeline holds a strong member, the cache's unload hook
    // sees use_count() > 1 and DECLINES.
    //
    // This one matters most of the three. qwen_module_cache() is a SINGLE cache
    // shared by Anima, Z-Image and Flux2 (zimage_pipeline.cpp:181), so an Anima
    // pipeline sitting on its handle blocks eviction for the other two families
    // as well. Caught by a hires run that still logged a DECLINE on
    // anima:qwen3 after the DiT and VAE releases had landed.
    // REVERT THE TE-LoRA HERE, while the handle is still ours to touch, and then
    // disarm the guard — exactly as run_dit_sampler does at its own release.
    //
    // te_guard tests `impl_->qwen_loaded && impl_->qwen`, and
    // release_qwen_handle() nulls both. So on the normal path the guard's
    // destructor found the flags already false and reverted NOTHING: the
    // at-output factors stayed on the SHARED, content-addressed Qwen3 copy, and
    // the next Anima job on that card — if it carried no LoRAs, and so skipped
    // the defensive clear_loras above with it — encoded straight through the
    // previous job's conditioning. Wrong output, no error, no log line.
    //
    // (Only a stack with real `lora_te_` keys contaminates; a DiT-only stack
    // patches nothing here and leaves nothing behind.)
    //
    // NO explicit clear here any more. The copy's applied-sig now records what is
    // on it, and every requester takes a LoraScope and acts on needs_apply() —
    // including one with NO LoRAs, whose empty want-sig mismatches a dirty copy
    // and forces the clear. Stripping the factors here while leaving the sig
    // naming them is the desync that made a matching later request take the
    // SHARED path against clean weights, which is the same defect the SDXL
    // release paths were fixed for.
    release_qwen_handle();
    return c;
}

torch::Tensor AnimaPipeline::stage_init_latent(const GenerateParams& req) {
    // Cosmos DiT patchifies the latent by patch_spatial=2, so BOTH latent dims
    // must be even (⇒ pixel dims a multiple of 16, not just /8). A /8-but-not-/16
    // request — e.g. 744px → latent 93 (odd) — would otherwise crash the patchify
    // view() with a shape mismatch (`[…,46,2,46,2]` vs input of size 17·93·93).
    // Snap each odd latent UP to the next even value; the VAE then decodes the
    // even latent to width/height rounded up to the /16 grid. Every downstream
    // stage (dit_sample, vae_decode, pack) derives its size from THIS tensor's
    // shape, so snapping here alone keeps the whole pipeline self-consistent.
    int Hlat = req.height / 8, Wlat = req.width / 8;
    if (Hlat & 1) ++Hlat;
    if (Wlat & 1) ++Wlat;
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
        gen, req.subseed, req.subseed_strength, {1, 16, Hlat, Wlat}, impl_->device);

    // txt2img: pure noise (the sampler scales it by sigmas[0] ≈ 1). img2img/hires: VAE-encode the
    // input image into the DiT latent space and mix it with the noise per the rectified-flow
    // (ComfyUI CONST) noise schedule — x = sigma_start*noise + (1-sigma_start)*z0 — where
    // sigma_start is the truncated-schedule start picked from denoising_strength. The sampler then
    // walks the SAME truncated schedule (build_anima_schedule) from sigma_start, so the two agree by
    // construction. This is the ONLY init difference between txt2img and img2img; every downstream
    // stage is identical, which is why the img2img base needs no new stage or DAG branch.
    if (req.init_image.empty())
        return noise;

    torch::NoGradGuard ng;
    // 1. Decode the input bytes → drop alpha / expand gray → resize to the (snapped) pixel dims so
    //    the /8 VAE latent lands exactly on {Hlat, Wlat} → [-1,1] NCHW fp32.
    auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
    // Handles 1/2/3/4 channels. The open-coded pair this replaces covered 4 and
    // 1 but fell through on 2 (grey+alpha), leaving a 2-channel buffer for a
    // consumer that reads H*W*3 — the same heap over-read round 3 fixed on the
    // SDXL enhance path, at the sites that fix did not reach. LA PNGs reach this
    // daemon in production; this file documents the incident.
    img_hwc = foxburrow::to_rgb_hwc(img_hwc);
    const int Himg = Hlat * 8, Wimg = Wlat * 8;
    if (img_hwc.size(0) != Himg || img_hwc.size(1) != Wimg)
        img_hwc = lanczos_resize_u8(img_hwc, Himg, Wimg);
    // Inpaint "only masked" (inpaint_full_res): crop to the mask box and upscale the crop to fill the
    // canvas, so the masked region is denoised at FULL resolution. The paste-back (vae_decode)
    // recomputes the same box and composites the result into the original. No-op for whole-frame.
    const bool inpaint = !req.init_mask.empty();
    const auto box = anima_inpaint_box(req, Wimg, Himg);
    if (box.full_res)
        img_hwc = lanczos_resize_u8(
            img_hwc.slice(0, box.y1, box.y2).slice(1, box.x1, box.x2).contiguous(), Himg, Wimg);
    auto img_pm1 = img_hwc.to(torch::kFloat32).div_(255.0f).mul_(2.0f).sub_(1.0f)
                       .permute({2, 0, 1}).contiguous().unsqueeze(0).to(impl_->device);

    // inpaint_fill: how the MASKED region seeds regeneration. 0="fill" (bleed surrounding colours —
    // Forge default), 1="original" (keep the original content — no-op), 2/3 = latent noise / nothing.
    // Only the masked region of z0 seeds x_init's regenerated area; the keep region is preserved by
    // run_dit_sampler's per-step blend regardless of this.
    torch::Tensor fill_repaint;   // [1,1,Himg,Wimg] 1=repaint (feathered)
    if (inpaint && req.inpaint_fill != 1) {
        fill_repaint = anima_repaint_mask(req, box, Himg, Wimg, impl_->device);
        if (req.mask_blur > 0)
            fill_repaint = mask_feather(fill_repaint, static_cast<double>(req.mask_blur));
        if (req.inpaint_fill == 0)   // bleed surrounding colours into the masked region before encode
            // clamp01=false: img_pm1 is in [-1,1], so the SDXL [0,1] clamp must not apply.
            img_pm1 = masking_fill(img_pm1, fill_repaint, /*clamp01=*/false);
    }

    // 2. TILED VAE-encode → normalize to the DiT z-space (inverse of the decode's
    //    z_vae = x_final*std + mean): z0 = (encode(img) - mean) / std.
    auto z0 = encode_image_to_latent(img_pm1, "vae_encode");   // [1,16,Hlat,Wlat]

    // fill 2/3: seed the masked region in the LATENT (downsample the repaint mask to the latent grid).
    if (inpaint && (req.inpaint_fill == 2 || req.inpaint_fill == 3) && fill_repaint.defined()) {
        auto latm = torch::nn::functional::interpolate(fill_repaint,
                        torch::nn::functional::InterpolateFuncOptions()
                            .size(std::vector<int64_t>{Hlat, Wlat})
                            .mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f).to(z0.dtype());
        // Latent noise from the JOB's generator, not the process-global one:
        // randn_like raced concurrent jobs and broke seed reproducibility.
        auto seed = (req.inpaint_fill == 2) ? at::randn(z0.sizes(), gen, z0.options())   // latent noise
                                            : torch::zeros_like(z0);                        // latent nothing
        z0 = z0 * (1.0 - latm) + seed * latm;
    }

    // 3. Mix noise + encoded latent at the truncated-schedule start sigma.
    const int steps = req.steps > 0 ? req.steps : 30;
    const double sigma_start = build_anima_schedule(req, steps).front();
    return static_cast<float>(sigma_start) * noise
         + static_cast<float>(1.0 - sigma_start) * z0;
}

torch::Tensor AnimaPipeline::stage_dit_sample(const GenerateParams& req,
                                              const TextCond& cond,
                                              const torch::Tensor& x_init) {
    const int steps = req.steps > 0 ? req.steps : 30;
    // Base pass: full schedule for txt2img, denoising_strength-truncated for img2img.
    // Activation sized by the base request dims.
    auto out = run_dit_sampler(req, cond, x_init, build_anima_schedule(req, steps),
                               req.width, req.height);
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
                                             const torch::Tensor& x_init,
                                             const std::vector<double>& sig,
                                             int act_w, int act_h,
                                             bool deterministic_refine) {
    torch::NoGradGuard ng;
    // LoRA is BAKED into a per-stack DiT variant (W+=Δ merged once), so the sampling forwards
    // below run at base speed — no per-step at-output fold. load_dit returns the clean DiT when
    // the stack is empty, else the cached baked variant (built + BAKE_LORA-staged on first use).
    // BY VALUE: load_dit returns a reference to impl_->dit, and this sampler
    // dereferences it for every step of the schedule. A ModuleHolder copy is one
    // atomic increment and pins the module for the whole stage.
    auto dit = load_dit(req.resolved_loras, req.loras);

    // Shared: lanes denoise concurrently out of one copy. The guard is here for
    // the CUDA stream ordering against a peer's load, not for exclusion.
    SharedModuleGuard dit_lk(impl_->dit_mu, impl_->device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*dit, impl_->device);

    // ── A1111 prompt EDITING: scheduling [a:b:N] and alternation [a|b] ───────────────
    // Resolve per-step conditioning NOW, before the VRAM reserve below evicts Qwen: parse
    // the pos/neg schedules and encode each UNIQUE segment (Qwen is warm from text_encode;
    // encode_one reloads it if a sibling stage evicted it — the once-per-gen advanced path).
    // The common case (no editing markup) leaves pos_conds/neg_conds EMPTY and rides the
    // single pre-encoded `cond`, so Qwen still evicts and nothing on the hot path changes.
    // TE-LoRA parity for the RE-ENCODES below. stage_text_encode attaches the
    // `lora_te_` factors to the SHARED Qwen3 encoder under an RAII guard that clears
    // them when that stage returns — but prompt-editing segments and regional prompts
    // are re-encoded HERE, in a later stage, so they were encoded with a CLEAN encoder
    // while the primary conditioning had the LoRA. That silently mixed two different
    // text embeddings in one gen. Re-attach for the duration of these encodes and clear
    // on every exit, exactly as stage_text_encode does.
    // The guard holds the PIPELINE (not the module) and re-checks liveness at exit:
    // this scope spans the whole sampler, during which Qwen is deliberately evicted to
    // make room for the DiT. A raw module pointer captured now would dangle by then —
    // clearing through it would be a use-after-free. qwen_loaded==false simply means
    // the module is gone (and a fresh load carries no factors), so there is nothing to
    // clear. Holding a strong module ref instead would pin ~4-8 GiB resident through
    // sampling, so that is deliberately avoided.
    // Same ordering requirement as stage_text_encode: the LoraScope is declared
    // BEFORE the clear-guard so reverse-order destruction runs clear_loras()
    // while the exclusive lock is still held, then unlocks. The other way round
    // strips factors off a shared copy a peer lane may already be forwarding.
    LoraScope qwen_reencode_access;
    struct TeLoraClearGuard {
        AnimaPipeline::Impl* impl;
        ~TeLoraClearGuard() {
            if (impl && impl->qwen_loaded && impl->qwen)
                foxburrow::clear_loras(*impl->qwen);
        }
    } te_reencode_guard{ nullptr };
    // WHICH re-encode paths this job actually needs, decided BEFORE loading
    // anything. All three predicates are pure prompt parsing — no GPU, no I/O —
    // so hoisting them is free.
    //
    // The Qwen load + TE-LoRA attach below used to run for EVERY LoRA'd job,
    // ahead of the three blocks that are its only consumers. load_dit() has
    // already run by this point and can have evicted Qwen, and Anima stages are
    // mobile, so on the common path (no editing, no regional, no composable)
    // this was a genuine cold load of Qwen3 onto a card that never held it,
    // followed by a full key scan of every LoRA file — which then no-ops
    // entirely on a `lora_unet_`-only stack — and the encoder was dropped
    // unused a few hundred lines later.
    const int nsteps = std::max(1, static_cast<int>(sig.size()) - 1);
    auto pos_sched = parse_prompt_schedule(req.positive_prompt, nsteps);
    auto neg_sched = parse_prompt_schedule(req.negative_prompt, nsteps);
    const bool regional = foxburrow::detect_regional_keywords(req.positive_prompt);
    auto pos_subs = foxburrow::parse_composable(req.positive_prompt);
    const bool composable = pos_subs.size() > 1 && !regional;
    const bool needs_reencode =
        pos_sched.size() > 1 || neg_sched.size() > 1 || regional || composable;

    // (qwen_reencode_access is declared above the clear-guard — see the note
    //  there. It is only ASSIGNED when a re-encode is actually needed, because
    //  unlike text_encode this path does not run for every job; when it is
    //  skipped no mutation happens, so no guard is owed.)
    if (needs_reencode) {
        auto& q = load_qwen();
        qwen_reencode_access = LoraScope(
            impl_->qwen_mu, impl_->qwen_sig,
            req.resolved_loras.empty() ? std::string{}
                                       : canonical_stack_sig(req.loras));
        if (qwen_reencode_access.needs_apply()) {
            foxburrow::clear_loras(*q);    // drop anything an aborted prior job left
            te_reencode_guard.impl = impl_.get();   // arm BEFORE attaching (throw-safe revert)
            int te_patched = 0;
            for (const auto& [lfile, lscale] : req.resolved_loras)
                if (lfile) te_patched += foxburrow::apply_lora(*q, WeightSource(*lfile), "lora_te_", lscale);
            if (te_patched > 0)
                spdlog::info("[anima] re-encode: re-applied text-encoder LoRA to {} Qwen3 "
                             "module(s) so edited/regional segments match the primary cond",
                             te_patched);
            qwen_reencode_access.mark_applied();
            // Disarm: the factors match the recorded sig now, so the revert
            // guard must not strip them (see stage_text_encode).
            te_reencode_guard.impl = nullptr;
        }
    }

    std::vector<std::pair<int, SingleCond>> pos_conds, neg_conds;
    if (pos_sched.size() > 1 || neg_sched.size() > 1) {
        std::unordered_map<std::string, SingleCond> enc_cache;   // one encode per UNIQUE segment
        auto enc = [&](const std::string& text) -> const SingleCond& {
            auto it = enc_cache.find(text);
            if (it == enc_cache.end()) it = enc_cache.emplace(text, encode_one(text)).first;
            return it->second;
        };
        for (auto& e : pos_sched) pos_conds.push_back({e.end_at_step, enc(e.text)});
        for (auto& e : neg_sched) neg_conds.push_back({e.end_at_step, enc(e.text)});
        spdlog::info("[anima] prompt editing: {} pos + {} neg segment(s) ({} unique) over {} steps",
                     pos_conds.size(), neg_conds.size(), enc_cache.size(), nsteps);
    }

    // ── Regional prompting (ATTENTION mode): ADDCOL/ADDROW/ADDBASE/ADDCOMM ────────────
    // Encode each region's prompt and pre-run ONLY the in-DiT adapter (compute_context) →
    // a per-region cross-attn context, while Qwen is still resident (like the scheduling
    // path). The DiT trunk then runs ONCE per step; each block's cross-attn composites the
    // regions by their spatial mask (self-attn untouched). The negative stays single (not
    // regional). No ADDCOL/ADDROW keyword → not regional, hot path unchanged.
    foxburrow::RegionalAttnState rstate;
    // `regional` is computed above, with the other re-encode predicates.
    if (regional) {
        auto rp = foxburrow::parse_regional_prompt(req.positive_prompt, req.negative_prompt);
        std::vector<torch::Tensor> ctxs;
        ctxs.reserve(rp.regions.size());
        for (const auto& rg : rp.regions) {
            // Each region's OWN prompt (ADDCOMM common text is already folded into every
            // region by parse_regional_prompt — that one IS per-region).
            auto sc = encode_one(rg.prompt);
            ctxs.push_back(dit->compute_context(sc.qh, sc.t5, sc.t5w));   // [1, pad_to_, cross_dim]
        }
        rstate.region_embeds = torch::cat(ctxs, 0);                       // [N, pad_to_, cross_dim]
        // ADDBASE: a FULL-IMAGE (unmasked) base layer, blended into the mask-composited
        // regional output at base_ratio in the cross-attn — NOT prepended per-region.
        if (!rp.base_prompt.empty()) {
            auto bc = encode_one(rp.base_prompt);
            rstate.base_embeds = dit->compute_context(bc.qh, bc.t5, bc.t5w);  // [1, pad_to_, cross_dim]
            rstate.base_ratio  = rp.base_ratio > 0.0f ? rp.base_ratio : 0.2f;
        }
        // Masks at the DiT query grid (patch_spatial=2 → latent/2); mask_for_seq_len resizes
        // to the exact per-layer token count.
        const int Hlat = static_cast<int>(x_init.size(2)), Wlat = static_cast<int>(x_init.size(3));
        rstate.region_masks = foxburrow::build_region_masks(
            rp.regions, std::max(1, Hlat / 2), std::max(1, Wlat / 2),
            impl_->device, rstate.region_embeds.scalar_type());
        rstate.active = false;   // toggled true ONLY for the cond forward (see denoise below)
        spdlog::info("[anima] regional attn: {} region(s){}", rp.regions.size(),
                     rp.base_prompt.empty() ? "" : " + base");
    }

    // ── Composable diffusion (AND): "cat AND dog:1.5" ────────────────────────────────
    // Split the positive prompt on AND; each subprompt gets its OWN DiT forward and the
    // velocities are blended by their normalized weights. N× the cond forward per step —
    // the inherent opt-in cost of composable diffusion (A1111 does the same). Mutually
    // exclusive with regional (which composites spatially in the cross-attn instead).
    // Encoded up-front while Qwen is resident, like the scheduling/regional paths.
    // `pos_subs` / `composable` are computed above, with the other re-encode predicates.
    std::vector<std::pair<float, SingleCond>> composable_pos;   // {normalized weight, cond}
    if (composable) {
        float wsum = 0.0f;
        for (auto& sub : pos_subs) wsum += sub.weight;
        if (wsum <= 0.0f) wsum = 1.0f;
        for (auto& sub : pos_subs)
            composable_pos.emplace_back(sub.weight / wsum, encode_one(sub.text));
        spdlog::info("[anima] composable AND: {} subprompt(s)", composable_pos.size());
    }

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
    auto ctx_pos = dit->compute_context(cond.qh_pos, cond.t5_pos, cond.t5w_pos);
    auto ctx_neg = dit->compute_context(cond.qh_neg, cond.t5_neg, cond.t5w_neg);
    std::vector<torch::Tensor> pos_ctx, neg_ctx, comp_ctx;
    pos_ctx.reserve(pos_conds.size());
    neg_ctx.reserve(neg_conds.size());
    comp_ctx.reserve(composable_pos.size());
    for (auto& e : pos_conds)      pos_ctx.push_back(dit->compute_context(e.second.qh, e.second.t5, e.second.t5w));
    for (auto& e : neg_conds)      neg_ctx.push_back(dit->compute_context(e.second.qh, e.second.t5, e.second.t5w));
    for (auto& c : composable_pos) comp_ctx.push_back(dit->compute_context(c.second.qh, c.second.t5, c.second.t5w));
    spdlog::info("[anima] pre-computed {} cross-attn context(s) — previously rebuilt once "
                 "per DiT forward (~2 per step)",
                 2 + pos_ctx.size() + neg_ctx.size() + comp_ctx.size());

    // ── Inpaint (SDXL parity) ─────────────────────────────────────────────────────────
    // A mask turns this into a masked img2img: lock the UNMASKED region to the ORIGINAL latent and
    // regenerate ONLY the masked region. Prep here — before the DiT-activation reserve below, while
    // the VAE can still load — z0 = clean VAE-encode of the source, keep = 1 where the mask preserves.
    // Two blends per denoise step then apply it (mirrors SDXL's CFGDenoiser): see the denoise lambda.
    const bool inpaint_active = !req.init_mask.empty() && !req.init_image.empty();
    torch::Tensor inpaint_z0, inpaint_keep;   // keep [1,1,Hlat,Wlat]: 1=preserve original, 0=repaint
    if (inpaint_active) {
        const int Hlat = static_cast<int>(x_init.size(2)), Wlat = static_cast<int>(x_init.size(3));
        const int Himg = Hlat * 8, Wimg = Wlat * 8;
        // z0: same decode→resize→[-1,1]→tiled-encode→normalize as stage_init_latent (re-encoded here
        // because the CLEAN latent isn't threaded through the noised x_init — inpaint is the cold path).
        auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
        img_hwc = foxburrow::to_rgb_hwc(img_hwc);   // also covers C==2 (grey+alpha)
        if (img_hwc.size(0) != Himg || img_hwc.size(1) != Wimg)
            img_hwc = lanczos_resize_u8(img_hwc, Himg, Wimg);
        // Inpaint "only masked" (inpaint_full_res): crop the image AND mask to the SAME box, upscaled
        // to the canvas, so z0 + the keep mask match the cropped latent the sampler denoises. The
        // paste-back (stage_vae_decode) recomputes the same box and composites back. No-op whole-frame.
        const auto box = anima_inpaint_box(req, Wimg, Himg);
        if (box.full_res)
            img_hwc = lanczos_resize_u8(
                img_hwc.slice(0, box.y1, box.y2).slice(1, box.x1, box.x2).contiguous(), Himg, Wimg);
        auto img_pm1 = img_hwc.to(torch::kFloat32).div_(255.0f).mul_(2.0f).sub_(1.0f)
                           .permute({2, 0, 1}).contiguous().unsqueeze(0).to(impl_->device);
        inpaint_z0 = encode_image_to_latent(img_pm1, "inpaint_vae_encode");   // [1,16,Hlat,Wlat]
        // Mask → repaint prob (white=1=repaint) → feather-blur → bicubic to latent → keep = 1 - repaint.
        auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
        if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
        if (mh.size(0) != Himg || mh.size(1) != Wimg)
            mh = lanczos_resize_u8(mh, Himg, Wimg);
        if (box.full_res)
            mh = lanczos_resize_u8(
                mh.slice(0, box.y1, box.y2).slice(1, box.x1, box.x2).contiguous(), Himg, Wimg);
        auto repaint = mh.to(torch::kFloat32).div_(255.0f)
                         .permute({2, 0, 1}).contiguous().unsqueeze(0).to(impl_->device);  // [1,1,Himg,Wimg]
        if (req.mask_invert) repaint = (1.0 - repaint);   // consistent with box + paste-back overlay
        if (req.mask_blur > 0)
            repaint = mask_feather(repaint, static_cast<double>(req.mask_blur));
        auto latmask = torch::nn::functional::interpolate(repaint,
                           torch::nn::functional::InterpolateFuncOptions()
                               .size(std::vector<int64_t>{Hlat, Wlat})
                               .mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f);
        inpaint_keep = (1.0 - latmask).to(impl_->device, inpaint_z0.dtype()).contiguous();
        inpaint_z0   = inpaint_z0.to(inpaint_keep.dtype());
        spdlog::info("[anima] inpaint: mask→latent {}x{} (mask_blur={}, soft={})",
                     Hlat, Wlat, req.mask_blur, req.soft_inpainting);
    }
    // Dedicated RNG for the per-step keep-region re-injection, kept independent of the sampler RNG so
    // it can't perturb sampler-noise reproducibility. Seed offset keeps the two streams apart.
    const int64_t inpaint_seed = (req.seed == -1 ? 0x51A7 : req.seed) ^ 0x1717;
    auto inpaint_gen = make_job_generator(impl_->device, static_cast<uint64_t>(inpaint_seed));

    // Per-stage check-and-evict: reserve the DiT-sample activation working set, keeping THIS job's
    // components (the swapped-in variant is active; the outgoing clean/variant DiT released above is
    // the natural LRU victim). Evicts only if it doesn't already fit; fails cleanly if it truly can't.
    // Held across the whole sampling loop: the DiT pin must outlive this block.
    TenancyPins stage_hold;
    {
        // Keep ONLY the DiT (running) resident. The VAE and the Qwen MODEL are deliberately
        // LEFT OUT of the keep-set: neither is used by THIS forward — the DiT-sample consumes
        // the DiT weights + the precomputed cond tensors (cond.qh_*), while the VAE is the NEXT
        // stage's (decode) and Qwen already produced its hidden states. So the eviction ladder
        // may reclaim the VAE (~0.5 GiB) and Qwen (~1.4 GiB) IFF the activation needs the room,
        // and the decode reloads the VAE (~73ms) only when that happened. This is the fix for the
        // enhance/hires "always fails once": pinning the VAE used to put DiT (4 GiB) + a big hires
        // activation (~5 GiB) + VAE (0.5 GiB) ~300 MiB over a 12 GiB card, so the first attempt
        // OOM'd (hard_teardown "nothing to free" — the VAE was protected) and only the pipeline-
        // drop backstop + re-run recovered. Base gens still fit without evicting anything, so they
        // keep the VAE + Qwen warm; only a genuinely tight hires pays the cheap reload.
        // DROP OUR HOLDERS so the sentence above is actually TRUE. Leaving Qwen and
        // the VAE out of the keep-set is necessary but NOT sufficient: the
        // ComponentModuleCache unload hook declines while any other holder still
        // references the module (use_count > 1), and impl_->qwen / impl_->vae are
        // exactly such holders. The ladder therefore picked them as victims, freed
        // nothing, and reported the card full — observed in production as
        //   "reserve_for partial — ... actually freed 0.0 MiB ... DECLINED eviction
        //    because a live holder still references them: anima:qwen3, anima:anima_dit"
        // Dropping the holder does NOT unload anything by itself; the cache still
        // owns the module, so it stays resident and is still a cache HIT for the next
        // job. It only makes the entry genuinely reclaimable IF this stage needs the
        // room — which is precisely the behaviour the comment above describes.
        //
        // Safe here by construction: every Qwen-dependent encode (prompt scheduling,
        // alternation, composable AND, regional contexts) has already run above,
        // deliberately ordered "before the VRAM reserve below evicts Qwen", and the
        // VAE belongs to the NEXT stage.
        // Revert the TE-LoRA BEFORE dropping our handle. unload_qwen() only releases
        // THIS pipeline's reference — the module stays alive and resident in the
        // content-addressed cache — but it clears qwen_loaded, which made the RAII
        // guard below a no-op on every normal exit. The factors then leaked onto the
        // SHARED encoder and the next job without LoRAs silently encoded through them
        // (wrong conditioning, no error, until the cache entry was evicted).
        //
        // NO explicit clear now: the copy's applied-sig records what is attached,
        // and every requester takes a LoraScope and acts on needs_apply() —
        // including a no-LoRA one, whose empty want-sig mismatches a dirty copy.
        // Clearing while leaving the sig naming the stack is the desync that made
        // a later matching request take the SHARED path against clean weights.
        te_reencode_guard.impl = nullptr;   // disarm — the sig now governs
        unload_qwen();
        unload_vae();

        // UNION with the pipeline's own token -- Anima shares one Qwen3/VAE
        // master across checkpoints, so its ledger label is frozen at the FIRST
        // requester and keep_set() resolves EMPTY for every later one.
        const std::unordered_set<TenantId> active = stage_keep_with({impl_->dit_token});

        // The STAGE declares what it keeps; this used to be rebuilt here from

        // impl_->*_token, one of six per-family re-inventions of one idea.
        // (w,h) — committed by the Probe below — RATCHETS the reservation; the kAnimaDitGateBpp formula
        // is only the cold-start FLOOR for a never-seen shape (a guaranteed over-estimate: measured
        // ~264-348 B/px, seed 512). So the ledger's min-subset reserve_for evicts exactly the REAL
        // working set, self-correcting per shape instead of trusting one hardcoded number forever.
        const std::size_t act = static_cast<std::size_t>(
            vram_coeff::kAnimaDitGateBpp * static_cast<double>(act_w) * static_cast<double>(act_h));
        stage_hold = reserve_stage_run(impl_->device, "anima", "dit_sample", act, active, kStageChurnFloorBytes);
    }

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
    if (!sampler_supported("anima", req.sampler))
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
    // (txt2img) schedule sig[0] == time_snr_shift(3,1) == 1.0, matching the unit-scale
    // init noise; a truncated (img2img/hires) schedule starts at the mix's sigma_start.
    const std::vector<float> sigf(sig.begin(), sig.end());
    auto sigmas = torch::tensor(sigf, torch::TensorOptions()
                                          .dtype(torch::kFloat32).device(impl_->device));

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
    const bool use_fbcache = foxburrow::fbcache_enabled() && !composable && !regional;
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
            auto noise  = at::randn(inpaint_z0.sizes(), inpaint_gen, inpaint_z0.options());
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
    int64_t sampler_seed = req.seed == -1
        ? static_cast<int64_t>(std::random_device{}()) : req.seed;
    auto gen = make_job_generator(impl_->device, static_cast<uint64_t>(sampler_seed));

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
    if (is_er_sde)
        x_final = sample_er_sde_rf(x_init, sigmas, denoise, &gen, refine_s_noise, /*max_stage=*/3);
    else if (sampler_choice == Sampler::EulerA)
        x_final = sample_euler_ancestral_rf(x_init, sigmas, denoise, &gen, refine_eta, refine_s_noise);
    else
        x_final = sample(sampler_choice, x_init, sigmas, denoise, &gen, refine_eta, refine_s_noise);
    // If this was the first gen after fp8-enable, the sampling loop just calibrated the
    // per-layer activation scales — freeze + persist them so every later gen takes the cheap
    // static path. No-op once calibrated (or when fp8 is off).
    dit->finalize_fp8_calibration();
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
    // Hires target: even latent ⇒ pixels a multiple of 16 (patch_spatial=2).
    const int hr_w = static_cast<int>(std::lround(req.width  * req.hires_upscale / 16.0) * 16);
    const int hr_h = static_cast<int>(std::lround(req.height * req.hires_upscale / 16.0) * 16);

    // [-1,1] → [0,1] for the RRDBNet.
    auto img01 = ((base_pm1.to(dev, torch::kFloat32).clamp(-1.0f, 1.0f) + 1.0f) * 0.5f).contiguous();

    const std::string up_name = (req.hires_upscaler.empty() || req.hires_upscaler == "latent")
        ? std::string("RealESRGAN_x2plus") : req.hires_upscaler;
    auto slot = global_upscaler_cache().get_slot(up_name, dev);
    auto& net = slot.net;

    // Tile budget: what the card could give this upscale after displacing
    // everything it may, with the upscaler itself pinned so it cannot be
    // sacrificed to fund its own tiles.
    //
    // This used to compute (available + evictable) * 0.90 by summing residency
    // entries by hand and then call reserve_aux to hold that room through the
    // forward -- evict-before-size, because the tiler had to malloc against
    // space nobody could take back mid-run. max_available_bytes IS that sum,
    // computed from bytes we handed out rather than from entries that could
    // under-count, and the pin is what actually protects the upscaler.
    TenancyPins aux_resv;
    std::size_t budget = SIZE_MAX;
    if (dev.is_cuda() && Gpus::instance().card(dev.index()).has_residency()) {
        Gpu& card = Gpus::instance().card(dev.index());
        if (slot.registry_token != kNoTenant)
            aux_resv = card.pin(std::vector<TenantId>{slot.registry_token});
        const std::size_t ceiling = card.max_available_bytes();
        if (ceiling > 0)
            budget = static_cast<std::size_t>(double(ceiling) * 0.90);
    }
    // Anima keeps nothing but the upscaler (esrgan_tiled_upscale adds its token), and its
    // (avail+evictable)*0.90 budget + reserve_aux hold stay above — deliberately unlike
    // SDXL's no-evict policy. channels_last stays FALSE here, as it always was.
    auto up_res = esrgan_tiled_upscale(
        dev, (dev.is_cuda() ? &Gpus::instance().card(dev.index()) : nullptr), slot, net,
        img01, /*keep=*/{}, budget,
        /*tile_batch=*/1, /*tile_pad=*/10, /*channels_last=*/false,
        /*tile_size_override=*/0, /*self_pin=*/&aux_resv);
    torch::Tensor up01 = up_res.img01;

    // Resize the ESRGAN result (scale·in) to the exact hires target, then back to [-1,1].
    if (static_cast<int>(up01.size(2)) != hr_h || static_cast<int>(up01.size(3)) != hr_w) {
        namespace F = torch::nn::functional;
        up01 = F::interpolate(up01,
                   F::InterpolateFuncOptions()
                       .size(std::vector<int64_t>{hr_h, hr_w})
                       .mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f);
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
    auto noise = torch::randn(z_hr.sizes(), gen, opt);

    const double sigma_start = build_anima_hires_schedule(req).front();
    return static_cast<float>(sigma_start) * noise
         + static_cast<float>(1.0 - sigma_start) * z_hr;
}

torch::Tensor AnimaPipeline::stage_dit_sample_hires(const GenerateParams& req,
                                                    const TextCond& cond,
                                                    const torch::Tensor& x_hr_init) {
    // Activation sized by the hires latent dims (x_hr_init is /8 latent → *8 pixels).
    const int act_w = static_cast<int>(x_hr_init.size(3)) * 8;
    const int act_h = static_cast<int>(x_hr_init.size(2)) * 8;
    auto out = run_dit_sampler(req, cond, x_hr_init, build_anima_hires_schedule(req),
                           act_w, act_h, /*deterministic_refine=*/true);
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
    auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
    // Handles 1/2/3/4 channels. The open-coded pair this replaces covered 4 and
    // 1 but fell through on 2 (grey+alpha), leaving a 2-channel buffer for a
    // consumer that reads H*W*3 — the same heap over-read round 3 fixed on the
    // SDXL enhance path, at the sites that fix did not reach. LA PNGs reach this
    // daemon in production; this file documents the incident.
    img_hwc = foxburrow::to_rgb_hwc(img_hwc);
    return img_hwc.to(torch::kFloat32).div_(255.0f).mul_(2.0f).sub_(1.0f)
                  .permute({2, 0, 1}).contiguous().unsqueeze(0).to(impl_->device);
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
    const int hr_w = static_cast<int>(std::lround(req.width  * req.hires_upscale / 16.0) * 16);
    const int hr_h = static_cast<int>(std::lround(req.height * req.hires_upscale / 16.0) * 16);
    const int Hlat_hr = hr_h / 8, Wlat_hr = hr_w / 8;

    namespace F = torch::nn::functional;
    auto x_up = F::interpolate(
        x_base.to(torch::kFloat32),
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{Hlat_hr, Wlat_hr})
            .mode(torch::kBilinear).align_corners(false));   // [1,16,Hlat_hr,Wlat_hr]

    // Re-noise at the hires start sigma; seed distinct from the base pass so the added
    // detail isn't a correlated re-draw; -1 → random like the base init.
    int64_t seed = req.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}());
    auto gen = make_job_generator(impl_->device,
                                  static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL);
    auto noise = torch::randn({1, 16, Hlat_hr, Wlat_hr}, gen,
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
    int Hlat = req.height / 8, Wlat = req.width / 8;
    if (Hlat & 1) ++Hlat;
    if (Wlat & 1) ++Wlat;
    auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
    // Handles 1/2/3/4 channels. The open-coded pair this replaces covered 4 and
    // 1 but fell through on 2 (grey+alpha), leaving a 2-channel buffer for a
    // consumer that reads H*W*3 — the same heap over-read round 3 fixed on the
    // SDXL enhance path, at the sites that fix did not reach. LA PNGs reach this
    // daemon in production; this file documents the incident.
    img_hwc = foxburrow::to_rgb_hwc(img_hwc);
    const int Himg = Hlat * 8, Wimg = Wlat * 8;
    if (img_hwc.size(0) != Himg || img_hwc.size(1) != Wimg)
        img_hwc = lanczos_resize_u8(img_hwc, Himg, Wimg);
    auto img_pm1 = img_hwc.to(torch::kFloat32).div_(255.0f).mul_(2.0f).sub_(1.0f)
                       .permute({2, 0, 1}).contiguous().unsqueeze(0).to(impl_->device);
    return encode_image_to_latent(img_pm1, "vae_encode");   // tiled encode + normalize [1,16,Hlat,Wlat]
}

torch::Tensor AnimaPipeline::encode_image_to_latent(const torch::Tensor& img_pm1,
                                                    const char* stage) {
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
    // SHARED: the encode only reads the weights, so lanes may still run it at
    // once — the guard is here for the stream ordering against a peer's load.
    SharedModuleGuard vae_lk(impl_->vae_mu, impl_->device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, impl_->device);
    const int Himg = static_cast<int>(img_pm1.size(2));
    const int Wimg = static_cast<int>(img_pm1.size(3));
    // Smart tile selection (SDXL's cost-scored selector, now shared): pick the fastest tile that
    // fits free_vram (DRIVER truth), NEVER whole-frame, capped at kMaxEncodeTileLatent — so the
    // peak stays small and the fragmented reserved-but-free pool serves it without a big contiguous
    // alloc. Anima's DiT/Qwen are HOT (is_hot_component), so the selector never evicts them; it
    // shrinks the tile instead. The DiT stays resident for the following dit_sample.
    int tile = kMaxEncodeTileLatent, enc_tile_batch = 1;
    if (Gpu& card = Gpus::instance().card(impl_->device.index()); card.has_residency()) {
        // No pool reclaim needed before reading free space. That call existed
        // because the reserved-but-free caching pool bloated, so the poll had
        // to be preceded by handing segments back or it over-credited. The
        // arena's figure needs no such preparation to be true.
        // UNION with the pipeline's own token -- Anima shares one Qwen3/VAE
        // master across checkpoints, so its ledger label is frozen at the FIRST
        // requester and keep_set() resolves EMPTY for every later one.
        const std::unordered_set<TenantId> active_sel = stage_keep_with({impl_->vae_token});
        // The STAGE declares what it keeps; this used to be rebuilt here from
        // impl_->*_token, one of six per-family re-inventions of one idea.
        // Largest contiguous, same as the decode side -- a tile is one buffer.
        auto choice = pick_vae_tile_encode(card, card.arena_max_contiguous(), Himg, Wimg,
                                           /*requested_tile_batch=*/1, active_sel,
                                           kMaxEncodeTileLatent, /*allow_whole_frame=*/false);
        tile = choice.tile_size;
        enc_tile_batch = choice.tile_batch;
    }
    TenancyPins stage_hold;   // VAE pin must outlive this block (tiled encode below)
    {   // reserve the per-TILE encode activation + the latent blend accumulator only.
        // UNION with the pipeline's own token -- Anima shares one Qwen3/VAE
        // master across checkpoints, so its ledger label is frozen at the FIRST
        // requester and keep_set() resolves EMPTY for every later one.
        const std::unordered_set<TenantId> active = stage_keep_with({impl_->vae_token});
        // The STAGE declares what it keeps; this used to be rebuilt here from
        // impl_->*_token, one of six per-family re-inventions of one idea.
        const double full_px = static_cast<double>(Himg) * static_cast<double>(Wimg);
        const double tile_px = (tile <= 0) ? full_px
            : static_cast<double>(tile) * 8.0 * static_cast<double>(tile) * 8.0;
        stage_hold = reserve_stage_run(impl_->device, "anima", stage,
                          static_cast<std::size_t>(1024.0 * tile_px + 4.0 * full_px),
                          active, kStageChurnFloorBytes);
    }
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
    SharedModuleGuard vae_lk(impl_->vae_mu, impl_->device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, impl_->device);
    const int Hlat = static_cast<int>(x_final.size(2));
    const int Wlat = static_cast<int>(x_final.size(3));
    // Smart tile selection (shared SDXL selector): fastest tile that fits free_vram (DRIVER truth).
    // Whole-frame is allowed for decode (it's not the OOM path and is faster when it genuinely fits
    // driver-free), capped at 96 latent. Anima DiT/Qwen are HOT so the selector never evicts them —
    // it shrinks the tile under pressure. 0 ⇒ whole-frame.
    int tile = 0, dec_tile_batch = 1;
    if (Gpu& card = Gpus::instance().card(impl_->device.index()); card.has_residency()) {
        // No pool reclaim needed before reading free space. That call existed
        // because the reserved-but-free caching pool bloated, so the poll had
        // to be preceded by handing segments back or it over-credited. The
        // arena's figure needs no such preparation to be true.
        // UNION with the pipeline's own token -- Anima shares one Qwen3/VAE
        // master across checkpoints, so its ledger label is frozen at the FIRST
        // requester and keep_set() resolves EMPTY for every later one.
        const std::unordered_set<TenantId> active_sel = stage_keep_with({impl_->vae_token});
        // The STAGE declares what it keeps; this used to be rebuilt here from
        // impl_->*_token, one of six per-family re-inventions of one idea.
        // Pass Anima's OWN per-tile-pixel cost. The selector defaulted to the
        // SDXL figure (1100 B/px) while the reservation twelve lines below
        // charges 2048 for the same tile — so it sized against a budget ~1.9x
        // looser than admission would enforce and could choose a tile the
        // reservation then refused. One constant now feeds both.
        // LARGEST CONTIGUOUS, not free bytes -- a tile is ONE buffer, and free
        // bytes are a sum over a scattered free list. See the note at the SDXL
        // caller: sizing against the sum picked tiles the arena could not serve.
        auto choice = pick_vae_tile_decode(card, card.arena_max_contiguous(), Hlat * 8, Wlat * 8,
                                           /*requested_tile_batch=*/1, active_sel,
                                           /*max_tile_latent=*/96, /*allow_whole_frame=*/true,
                                           vram_coeff::kAnimaVaeDecodeTilePxBpp);
        tile = choice.tile_size;
        dec_tile_batch = choice.tile_batch;
    }
    TenancyPins stage_hold;   // VAE pin must outlive this block (tiled decode below)
    {   // Reserve the per-TILE decode activation + the full-frame fp32 blend accumulator ONLY —
        // not the whole-frame decode, so a 2048² decode admits on a card a full-frame decode wouldn't.
        // UNION with the pipeline's own token -- Anima shares one Qwen3/VAE
        // master across checkpoints, so its ledger label is frozen at the FIRST
        // requester and keep_set() resolves EMPTY for every later one.
        const std::unordered_set<TenantId> active = stage_keep_with({impl_->vae_token});
        // The STAGE declares what it keeps; this used to be rebuilt here from
        // impl_->*_token, one of six per-family re-inventions of one idea.
        const double full_px = static_cast<double>(Hlat) * 8.0 * static_cast<double>(Wlat) * 8.0;
        const double tile_px = (tile <= 0) ? full_px
            : static_cast<double>(tile) * 8.0 * static_cast<double>(tile) * 8.0;
        stage_hold = reserve_stage_run(
                          impl_->device, "anima", "vae_decode",
                          static_cast<std::size_t>(
                              vram_coeff::kAnimaVaeDecodeTilePxBpp * tile_px
                              + 16.0 * full_px),
                          active, kStageChurnFloorBytes);
    }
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
    foxburrow::set_stage_kind((tile > 0 && (tile < Hlat || tile < Wlat))
                                  ? foxburrow::StageKind::VAE_DECODE_TILED
                                  : foxburrow::StageKind::VAE_DECODE);
    auto decoded = tiled_vae_decode(vae, z_vae, tile, /*overlap=*/8, dec_tile_batch);  // [1,3,H,W] ~[-1,1]

    // Inpaint "only masked" paste-back (SDXL apply_overlay parity): whole-frame inpaint already
    // composites in the latent, but full_res processed just the mask box upscaled to the canvas —
    // uncrop the result back into the original at the box and feather-composite so the unmasked
    // region stays byte-exact original. No-op for whole-frame / non-inpaint (box.full_res == false).
    const int Himg = Hlat * 8, Wimg = Wlat * 8;
    if (auto box = anima_inpaint_box(req, Wimg, Himg); box.full_res) {
        namespace F = torch::nn::functional;
        auto dev = impl_->device;
        auto oh = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
        oh = foxburrow::to_rgb_hwc(oh);   // also covers C==2 (grey+alpha)
        if (oh.size(0) != Himg || oh.size(1) != Wimg) oh = lanczos_resize_u8(oh, Himg, Wimg);
        auto orig = oh.to(torch::kFloat32).div_(255.0f).mul_(2.0f).sub_(1.0f)
                      .permute({2, 0, 1}).contiguous().unsqueeze(0).to(dev);   // [1,3,Himg,Wimg] [-1,1]
        auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
        if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
        if (mh.size(0) != Himg || mh.size(1) != Wimg) mh = lanczos_resize_u8(mh, Himg, Wimg);
        auto overlay = mh.to(torch::kFloat32).div_(255.0f).permute({2, 0, 1}).contiguous()
                         .unsqueeze(0).to(dev);   // [1,1,Himg,Wimg] 1=repaint
        if (req.mask_invert) overlay = (1.0 - overlay);
        if (req.mask_blur > 0) overlay = mask_feather(overlay, static_cast<double>(req.mask_blur));
        overlay = overlay.clamp(0.0f, 1.0f);
        const int64_t bw = box.x2 - box.x1, bh = box.y2 - box.y1;
        auto patch = F::interpolate(decoded.to(torch::kFloat32),
                         F::InterpolateFuncOptions().size(std::vector<int64_t>{bh, bw})
                             .mode(torch::kBicubic).align_corners(false)).clamp(-1.0f, 1.0f);
        auto pasted = orig.clone();
        pasted.slice(2, box.y1, box.y2).slice(3, box.x1, box.x2).copy_(patch);
        decoded = orig * (1.0 - overlay) + pasted * overlay;   // unmasked → exact original
    }
    release_vae_handle();   // decode complete — stop blocking its eviction
    return decoded;   // [1,3,H,W] ~[-1,1]
}

GeneratedImage AnimaPipeline::stage_pack_image(const GenerateParams& /*req*/,
                                               const torch::Tensor& img) {
    // .round() before the cast — to(kByte) truncates, costing a systematic
    // ~0.5/255 downward bias the SDXL paths avoid.
    auto t = ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0.0, 255.0)
                 .to(torch::kByte).cpu();
    t = t.squeeze(0).permute({1, 2, 0}).contiguous();   // [H, W, 3]
    GeneratedImage out;
    out.height = static_cast<int>(t.size(0));
    out.width  = static_cast<int>(t.size(1));
    out.rgb.assign(t.data_ptr<uint8_t>(), t.data_ptr<uint8_t>() + t.numel());
    return out;
}

// ────────────────────────────── generate() ──────────────────────────────────

GeneratedImage AnimaPipeline::generate(const GenerateParams& req) {
    torch::NoGradGuard ng;
    auto cond    = stage_text_encode(req);
    auto x_init  = stage_init_latent(req);
    auto x_final = stage_dit_sample(req, cond, x_init);
    auto img     = stage_vae_decode(req, x_final);
    return stage_pack_image(req, img);
}

}  // namespace foxburrow
