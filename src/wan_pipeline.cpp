#include "foxburrow/wan_pipeline.hpp"

#include "foxburrow/progress.hpp"   // report_step: per-step progress + cancel poll
#include "foxburrow/noise_blend.hpp"   // build_init_noise_for (variation seed)

#include "foxburrow/component_id.hpp"            // payload_hash_of / content_tag
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/component_model.hpp"         // ComponentStore (ledger-visible loads)
#include "foxburrow/cost_model.hpp"              // vram_coeff::kWan*
#include "foxburrow/fp8_native.hpp"              // has_fp8_tensorcores (sm_89+ gate)
#include "foxburrow/image_io.hpp"                // decode_image_bytes / lanczos_resize_u8 (I2V)
#include "foxburrow/runtime_tuning.hpp"          // INI [wan] fp8 toggle
#include "foxburrow/stage_bus.hpp"               // stage_model_or / ComponentLoadScope
#include "foxburrow/stage_kind.hpp"              // StageKind::LOAD_DIT / LOAD_VAE / ...
#include "foxburrow/t5_tokenizer.hpp"
#include "foxburrow/umt5.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/vram_ledger.hpp"
#include "foxburrow/wan_vae.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_set>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Latent statistics (comfy/latent_formats.py class Wan22, scale_factor 1.0).
// Verified bit-identical to the official repo's wan/modules/vae2_2.py.
// ---------------------------------------------------------------------------

const std::vector<float>& wan22_latents_mean() {
    static const std::vector<float> m = {
        -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f,  0.0174f,  0.1838f,  0.1557f,
        -0.1382f,  0.0542f,  0.2813f,  0.0891f,  0.1570f, -0.0098f,  0.0375f, -0.1825f,
        -0.2246f, -0.1207f, -0.0698f,  0.5109f,  0.2665f, -0.2108f, -0.2158f,  0.2502f,
        -0.2055f, -0.0322f,  0.1109f,  0.1567f, -0.0729f,  0.0899f, -0.2799f, -0.1230f,
        -0.0313f, -0.1649f,  0.0117f,  0.0723f, -0.2839f, -0.2083f, -0.0520f,  0.3748f,
         0.0152f,  0.1957f,  0.1433f, -0.2944f,  0.3573f, -0.0548f, -0.1681f, -0.0667f};
    return m;
}

const std::vector<float>& wan22_latents_std() {
    static const std::vector<float> s = {
        0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
        0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
        0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
        0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
        0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
        0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f};
    return s;
}

namespace {
// [1, 48, 1, 1, 1] view of a constant vector, on the latent's device/dtype.
torch::Tensor stat_view(const std::vector<float>& v, const torch::Tensor& like) {
    auto t = torch::from_blob(const_cast<float*>(v.data()),
                              {1, static_cast<int64_t>(v.size()), 1, 1, 1},
                              torch::TensorOptions().dtype(torch::kFloat32)).clone();
    return t.to(like.device()).to(like.scalar_type());
}
}  // namespace

torch::Tensor wan_process_in(const torch::Tensor& raw) {
    return (raw - stat_view(wan22_latents_mean(), raw)) / stat_view(wan22_latents_std(), raw);
}

torch::Tensor wan_process_out(const torch::Tensor& norm) {
    return norm * stat_view(wan22_latents_std(), norm) + stat_view(wan22_latents_mean(), norm);
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

void wan_snap_geometry(int& width, int& height, int& frames) {
    const int w0 = width, h0 = height, f0 = frames;

    // VAE 16x spatial * 2x2 DiT patch = 32. This is stricter than SDXL's /8 and
    // stricter than the A14B's /16 — do not carry the SDXL habit over here.
    auto snap32 = [](int v) { return std::max(32, (v / 32) * 32); };
    width  = snap32(width);
    height = snap32(height);

    // 4x temporal compression with a causal first frame => T_latent = (F-1)/4 + 1,
    // so F must be 4n+1 or the last chunk is malformed.
    if (frames < 1) frames = 1;
    frames = ((frames - 1) / 4) * 4 + 1;

    if (w0 != width || h0 != height || f0 != frames) {
        spdlog::info("[wan] geometry snapped {}x{}x{}f -> {}x{}x{}f "
                     "(dims must be /32, frames 4n+1)",
                     w0, h0, f0, width, height, frames);
    }
}

// ---------------------------------------------------------------------------
// Sampling schedule
// ---------------------------------------------------------------------------

std::vector<double> wan_sigmas(int steps, double shift) {
    // ModelSamplingDiscreteFlow: sigma(t) = shift*t / (1 + (shift-1)*t), t in (0,1].
    // The "normal" scheduler walks timesteps linearly from 1000 down to
    // 1000*sigma_min and appends a terminal 0.
    auto snr_shift = [shift](double t) {
        return shift * t / (1.0 + (shift - 1.0) * t);
    };
    const double sigma_min = snr_shift(0.001);

    std::vector<double> sig;
    sig.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double frac = static_cast<double>(i) / static_cast<double>(steps > 1 ? steps - 1 : 1);
        const double ts   = 1.0 + (sigma_min - 1.0) * frac;   // 1.0 -> sigma_min
        sig.push_back(snr_shift(ts));
    }
    sig.push_back(0.0);
    return sig;
}

// ---------------------------------------------------------------------------
// Samplers — see wan_pipeline.hpp for why the model velocity IS the ODE
// derivative for this family.
// ---------------------------------------------------------------------------

WanSampler wan_sampler_from_name(const std::string& name) {
    if (name == "dpmpp_2m" || name == "dpm++_2m" || name == "dpmpp2m") return WanSampler::DPMpp2M;
    if (name == "res_multistep" || name == "res_2m")                   return WanSampler::ResMultistep;
    return WanSampler::Euler;
}

const char* wan_sampler_name(WanSampler s) {
    switch (s) {
        case WanSampler::DPMpp2M:      return "dpmpp_2m";
        case WanSampler::ResMultistep: return "res_multistep";
        case WanSampler::Euler:        break;
    }
    return "euler";
}

torch::Tensor WanStepper::step(const torch::Tensor& x, const torch::Tensor& v,
                               double sigma_cur, double sigma_next, int step_index) {
    // CONST parameterisation: denoised = x - v*sigma.
    auto denoised = x - v * static_cast<float>(sigma_cur);

    // First step, or landing exactly on sigma 0, degrades to Euler: a multistep
    // method has no history yet, and both references special-case the terminal
    // step the same way.
    const bool first = (step_index == 0) || !old_denoised.defined();

    torch::Tensor out;
    if (sampler == WanSampler::Euler || (first && sigma_next <= 0.0) || sigma_next <= 0.0) {
        // x + v*dsigma. Identical to k-diffusion's Euler once to_d is substituted.
        out = x + v * static_cast<float>(sigma_next - sigma_cur);
    } else if (sampler == WanSampler::DPMpp2M) {
        // comfy sample_dpmpp_2m, with t = -log(sigma), sigma_fn(t) = exp(-t).
        const double t      = -std::log(sigma_cur);
        const double t_next = -std::log(sigma_next);
        const double h      = t_next - t;
        const double sfn_t      = std::exp(-t);
        const double sfn_tnext  = std::exp(-t_next);
        const double expm1_mh   = std::expm1(-h);
        if (first) {
            out = x * static_cast<float>(sfn_tnext / sfn_t)
                - denoised * static_cast<float>(expm1_mh);
        } else {
            const double t_prev = -std::log(sigma_prev);
            const double h_last = t - t_prev;
            const double r      = h_last / h;
            auto d_star = denoised * static_cast<float>(1.0 + 1.0 / (2.0 * r))
                        - old_denoised * static_cast<float>(1.0 / (2.0 * r));
            out = x * static_cast<float>(sfn_tnext / sfn_t)
                - d_star * static_cast<float>(expm1_mh);
        }
    } else {  // ResMultistep, eta = 0 so sigma_down == sigma_next and no noise is added
        if (first) {
            out = x + v * static_cast<float>(sigma_next - sigma_cur);
        } else {
            // comfy res_multistep: exponential integrator with phi functions.
            const double t      = -std::log(sigma_cur);
            const double t_next = -std::log(sigma_next);
            const double t_prev = -std::log(sigma_prev);
            const double h      = t_next - t;
            // eta=0 => old_sigma_down == sigma_prev, so t_old == t_prev and
            // c2 collapses to (t_prev - t_prev)/h. Follow the reference shape but
            // use the previous STEP's sigma for t_old, which is what eta=0 makes it.
            // t_old is the PREVIOUS iteration's sigma_down, which at eta=0 is
            // sigmas[i] — i.e. the CURRENT sigma, not the previous one. Setting it
            // to t_prev makes c2 exactly 0, the second-order term drops out, and
            // the method silently degrades to Euler: res_multistep at 22 steps came
            // out pixel-identical to euler at 22 steps, which is what exposed it.
            const double t_old  = t;
            const double c2     = (t_prev - t_old) / h;
            const double phi1   = std::expm1(-h) / (-h);
            const double phi2   = (phi1 - 1.0) / (-h);
            double b1 = phi1, b2 = 0.0;
            if (std::isfinite(c2) && std::abs(c2) > 1e-12) {
                b1 = phi1 - phi2 / c2;
                b2 = phi2 / c2;
            }
            out = x * static_cast<float>(std::exp(-h))
                + (denoised * static_cast<float>(b1) + old_denoised * static_cast<float>(b2))
                      * static_cast<float>(h);
        }
    }

    old_denoised = denoised;
    sigma_prev   = sigma_cur;
    return out;
}

torch::Tensor wan_frame_timesteps(const torch::Tensor& frame_mask, double sigma,
                                  torch::Device dev) {
    // ComfyUI (WAN22::process_timestep) averages the denoise mask over channel and
    // both spatial axes to get one timestep PER LATENT FRAME, then repeat_e inside
    // the DiT broadcasts it back across that frame's tokens. Conditioned frames have
    // mask 0 and therefore timestep 0, which is what tells the model to leave them
    // alone. The official repo instead builds a genuinely per-TOKEN vector via a
    // strided subsample; the two agree exactly whenever the mask is uniform within a
    // frame, which it is for image conditioning.
    auto m = frame_mask.to(dev).to(torch::kFloat32);
    return (m * static_cast<float>(sigma * 1000.0)).unsqueeze(0);   // [1, T]
}

}  // namespace foxburrow

// ===========================================================================
// WanPipeline — the daemon-side stage entry points.
// ===========================================================================
//
// Every phase here is the SAME code path wan_generate.cpp runs standalone; the
// difference is that the residency discipline is no longer a hand-written
// release_to_driver() between phases but the VRAM ledger reacting to each
// stage's declared ModelRef + reservation. Nothing is duplicated: the sigma
// ladder, the per-frame timestep vector, the latent affine, the LoRA applier
// and the streaming decode are all the shared wan_* APIs.

namespace foxburrow {

namespace {

constexpr std::size_t kWanMiB = 1024ull * 1024ull;

// Content-addressed caches, one per component. Registering through these is
// what makes Wan's residency VISIBLE to the scheduler credit + eviction ledger
// — a bare load() would be off-ledger and the placement scorer would credit a
// card nothing for holding a 9.6 GiB DiT. family="wan" tags every entry.
ComponentStore<UmT5Encoder>& wan_umt5_cache() {
    static ComponentStore<UmT5Encoder> inst;
    return inst;
}
ComponentStore<WanDiT>& wan_dit_cache() {
    static ComponentStore<WanDiT> inst;
    return inst;
}
ComponentStore<WanVAE>& wan_vae_cache() {
    static ComponentStore<WanVAE> inst;
    return inst;
}

// Churn-avoidance headroom kept free beyond the stage's own working set, so the
// caching allocator always has room to cache freed blocks. Same rationale (and
// same value) as the Anima path: near the ceiling every activation alloc/free
// degrades to a raw cudaMalloc/cudaFree and the forward crawls without ever
// OOMing. Wan's activations are large and long-lived, so this matters more here
// than anywhere else in the tree.
constexpr std::size_t kWanChurnFloorBytes = 1024ull * kWanMiB;

// Per-stage check-and-evict. Reserve `need` bytes on `dev`, evicting LRU
// NON-active registry entries only as far as needed. `active` holds THIS
// stage's live component tokens so they are never the victim. If the working
// set genuinely cannot fit after full eviction, throw an OOM-WORDED error so
// the gpu_runner's is_oom backstop turns it into a clean stage failure (and a
// bounded cross-card re-queue) rather than an allocator thrash.
// Returns a reservation OWNING boolean pins on `active` for the whole stage.
// Wan, like Anima (857799c) and LTX, was never converted by 1a3baf6 -- that
// commit covered SDXL, Z-Image and Flux2 only -- so its components could be
// dropped mid-forward by an off-ledger consumer. Caller must hold it.
// (wan_ensure_stage_vram DELETED -- folded into the shared reserve_stage_run()
//  in gpu.cpp together with anima's ensure_stage_vram.)

// Release THIS pipeline's holder on the components a stage does not use, BEFORE
// that stage reserves VRAM.
//
// Why this is required and not merely an optimization: every component lives in a
// content-addressed ComponentModuleCache, and the registry's eviction hook DECLINES
// (frees nothing) while any other shared_ptr to the module survives — see
// ComponentModuleCache::get's `use_count() > 1` recheck. WanPipeline::Impl keeps a
// holder for the lifetime of the pipeline (one per GPU, reused across every job), so
// the umT5 that stage_text_encode ran was still referenced when stage_dit_sample
// asked the registry for room. The registry dutifully picked it as a STALE victim,
// the hook declined, freed==0, and the stage threw an OOM that only "fixed itself"
// when the re-queue tore the pipeline down and dropped the holder — OOM as control
// flow, exactly what must not happen.
//
// Dropping the holder does NOT free the VRAM: the cache still owns the module, so it
// stays resident, registered and reusable (a later stage's load_* is a cache HIT with
// no reload). It only makes the entry genuinely evictable, so the ladder can reclaim
// it IFF this stage actually needs the room. This is the same discipline Flux2 uses
// (stage_dit_sample → unload_qwen_inner before reserving).
void wan_release_unused(WanPipeline& p, bool keep_umt5, bool keep_dit, bool keep_vae) {
    if (!keep_umt5 && p.umt5_loaded()) p.unload_umt5();
    if (!keep_dit  && p.dit_loaded())  p.unload_dit();
    if (!keep_vae  && p.vae_loaded())  p.unload_vae();
}

// Canonical LoRA-stack signature for the DiT cache key. Wan LoRAs apply
// AT-OUTPUT and MUTATE the module (dense norm diffs are folded in place and set
// lora_dirty()), so a LoRA'd DiT must be a DISTINCT cache entry — sharing the
// clean module would leak the turbo schedule into every other job on the card.
std::string wan_lora_sig(const GenerateParams& req) {
    std::vector<std::string> parts;
    parts.reserve(req.loras.size());
    for (const auto& l : req.loras)
        parts.push_back(l.name + ":" + std::to_string(l.scale));
    std::sort(parts.begin(), parts.end());
    std::string s;
    for (const auto& p : parts) { if (!s.empty()) s += "|"; s += p; }
    return s;
}

// Load an image as [3,H,W] float in [-1,1] at the target geometry. Reuses the
// existing image_io decode + Lanczos-3 resize rather than adding a second image
// path to the tree.
torch::Tensor wan_decode_init_image(const std::vector<std::uint8_t>& bytes,
                                    int width, int height) {
    auto hwc = decode_image_bytes(bytes, /*prefer_rgba=*/false);   // [H,W,C] u8
    hwc = foxburrow::to_rgb_hwc(hwc);   // 1/2/3/4 channels -> RGB (see image_io)
    if (hwc.size(0) != height || hwc.size(1) != width)
        // (new_h, new_w) — HEIGHT FIRST. Passing (width, height) here produced a
        // transposed init image, so a 1280x704 request encoded to a latent of
        // H=80/W=44 and the sampler died with "size of tensor a (80) must match
        // tensor b (44)". Invisible in every earlier test because the init image
        // already matched the requested geometry, so this branch never ran.
        hwc = lanczos_resize_u8(hwc, height, width);
    return hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(127.5f).sub_(1.0f);
}

}  // namespace

struct WanPipeline::Impl {
    torch::Device      device;
    c10::ScalarType    dtype;
    const T5Tokenizer* tok = nullptr;
    Bundle             bundle;

    UmT5Encoder         umt5{nullptr};
    ledger::Token umt5_token = ledger::kInvalidToken;
    bool                umt5_ready = false;

    WanDiT              dit{nullptr};
    ledger::Token dit_token = ledger::kInvalidToken;
    std::string         dit_lora_sig;
    bool                dit_ready = false;
    // Wan captured no mutex for any component — the last family with none. Same
    // one-copy-per-card sharing as everyone else, so same guard.
    std::shared_ptr<std::shared_mutex> dit_mu;
    std::shared_ptr<std::shared_mutex> vae_mu;

    WanVAE              vae{nullptr};
    ledger::Token vae_token = ledger::kInvalidToken;
    bool                vae_ready = false;

    Impl(torch::Device d, c10::ScalarType dt, const T5Tokenizer& t)
        : device(d), dtype(dt), tok(&t) {}
};

WanPipeline::WanPipeline(torch::Device device, c10::ScalarType inference_dtype,
                         const T5Tokenizer& umt5_tokenizer)
    : impl_(std::make_unique<Impl>(device, inference_dtype, umt5_tokenizer)) {}

WanPipeline::~WanPipeline() = default;

torch::Device   WanPipeline::device()          const { return impl_->device; }
c10::ScalarType WanPipeline::inference_dtype() const { return impl_->dtype; }

void WanPipeline::set_bundle(Bundle bundle) {
    // A bundle swap invalidates every loaded component: the files behind them
    // changed. The modules themselves stay in their content-addressed caches,
    // so a swap back is a hit, not a reload.
    const bool same =
        impl_->bundle.primary      == bundle.primary &&
        impl_->bundle.vae          == bundle.vae &&
        impl_->bundle.text_encoder == bundle.text_encoder;
    impl_->bundle = std::move(bundle);
    if (!same) invalidate_loaded();
}

void WanPipeline::invalidate_loaded() {
    unload_umt5();
    unload_dit();
    unload_vae();
}

GeneratedImage WanPipeline::generate(const GenerateParams&) {
    // Wan's product is an MP4. There is no still-image form of it, so rather
    // than return a misleading first frame this refuses: GenerateJob::decomposes()
    // is true for ModelFamily::Wan, so the atomic path is unreachable in practice.
    throw std::runtime_error(
        "wan: video generation has no atomic Pipeline::generate form — "
        "run it through the Stage DAG (WanStageDecomposer)");
}

// ─────────────────────────────── geometry ───────────────────────────────────

WanPipeline::Geometry WanPipeline::geometry_for(const GenerateParams& req) {
    Geometry g;
    g.width  = req.width;
    g.height = req.height;
    g.frames = req.frames;
    // Snap rather than reject: /32 spatial and 4n+1 temporal are hard model
    // constraints (16× VAE × 2×2 patchify; 4× temporal VAE), and an off-grid
    // request is a caller rounding error, not a reason to fail a job.
    wan_snap_geometry(g.width, g.height, g.frames);
    g.lh = g.height / 16;
    g.lw = g.width  / 16;
    g.lt = (g.frames - 1) / 4 + 1;
    return g;
}

namespace {
// TOTAL usable VRAM on this card, not what happens to be free right now. The
// dtype choice is made once per job and the DiT is the biggest thing that will
// be resident, so sizing it against a transient free-figure would flip between
// fp16 and fp8 depending on what a neighbouring job was doing at that instant.
std::size_t wan_card_budget_bytes(torch::Device device) {
    if (!device.is_cuda()) return 0;
    const int dev = device.index() < 0 ? 0 : static_cast<int>(device.index());
    std::size_t free_b = 0, total_b = 0;
    c10::cuda::CUDAGuard guard(dev);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    // Leave the same ~6% the registry's fence keeps for driver/context overhead.
    return static_cast<std::size_t>(static_cast<double>(total_b) * 0.94);
}
}  // namespace

bool WanPipeline::fp8_enabled(const Geometry& g) const {
    // fp8 is a FITTING decision, not a performance one, and it must be made PER
    // CARD. Measured on this fleet at 1280x704x121f:
    //
    //   5080  fp16  4.6 s/step        <- fp16 is FASTER
    //   5080  fp8   6.4 s/step
    //
    // Per-tensor fp8 costs a quantize pass that only pays for itself when the
    // GEMM is the bottleneck, which it is not at these shapes. So fp8 buys
    // nothing but the ability to FIT: 9.6 GiB of fp16 weights plus a ~5.2 GiB
    // activation does not go into a 12 GiB card, and does go into a 16 GiB one.
    //
    // A single global flag therefore gets one of the two cards wrong by
    // construction. It was set fleet-wide to true, which quietly cost the 5080
    // ~40% of its sampling speed to solve a problem the 5080 does not have.
    // Decide from the card's own budget instead, and let the INI override it
    // explicitly when an operator wants to force one way or the other.
    // CAPABILITY BEATS INTENT, and it is checked BEFORE the mode switch so that
    // even an explicit `on` cannot force it. quantize_blocks_to_fp8 rewrites 300
    // block linears onto at::_scaled_mm, whose E4M3 tensor cores exist only on
    // sm_89+; on anything older that is not a slow path, it is an unsupported
    // operation. Every other family already gates this way (Anima checks
    // has_fp8_tensorcores before quantize_fp8, and says the INI toggle is intent
    // rather than capability) -- Wan was the one that decided purely on whether
    // fp16 FITS, so a pre-Ada card short on VRAM would quantize and then fail in
    // the GEMM. Returning false is the honest answer: the job then needs fp16 to
    // fit, and if it does not, admission is the right place to refuse it.
    if (!foxburrow::fp8::has_fp8_tensorcores(impl_->device)) {
        spdlog::info("[wan] {} fp8=false — no fp8 tensor cores (sm_89+ required); "
                     "fp16 weights are the only option this card can execute",
                     impl_->device.str());
        return false;
    }

    switch (foxburrow::runtime_tuning().wan.fp8_mode) {
        case foxburrow::WanFp8Mode::Off: return false;
        case foxburrow::WanFp8Mode::On:  return true;
        case foxburrow::WanFp8Mode::Auto: break;
    }

    // Auto: take fp16 iff the fp16 weights AND this job's predicted activation
    // fit in what the card can actually offer, with the same margin the
    // admission gate uses. Otherwise fall back to fp8 so the job runs at all.
    const std::size_t budget = wan_card_budget_bytes(impl_->device);
    if (budget == 0) return true;                 // unknown card: choose fitting
    const std::size_t need_fp16 =
        vram_coeff::kWanDitBytesFp16 + vram_coeff::kWanDitFixedActBytes +
        static_cast<std::size_t>(vram_coeff::kWanDitGateBpp *
                                 static_cast<double>(g.effective_pixels()));
    const bool fits = need_fp16 <= budget;
    spdlog::info("[wan] {} fp8={} (fp16 would need {:.2f} GiB, budget {:.2f} GiB)",
                 impl_->device.str(), !fits,
                 need_fp16 / 1073741824.0, budget / 1073741824.0);
    return !fits;
}

// ──────────────────────────── component loaders ─────────────────────────────

UmT5Encoder& WanPipeline::load_umt5() {
    if (!impl_->umt5_ready) {
        if (!impl_->bundle.text_encoder)
            throw std::runtime_error("wan: no text_encoder (umT5) in bundle");
        const auto payload = payload_hash_of(
            content_tag(impl_->bundle.text_encoder->path()) + ":umt5");
        auto loaded = wan_umt5_cache().get(
            payload, impl_->device, torch::kBFloat16, "wan_umt5",
            stage_model_or("Wan-umT5"), /*evict_priority=*/1.0,
            impl_->bundle.text_encoder,
            [src = impl_->bundle.text_encoder](UmT5Encoder& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                m = UmT5Encoder(UmT5Config{});
                ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER,
                                              stage_model_or("Wan-umT5"));
                // bf16, NOT fp16: the native fp8 GEMM (at::_scaled_mm) emits
                // bf16, so asking for fp16 silently drops umT5 onto the dequant
                // path — 11.2 GiB instead of 6.2, and a slower matmul, for no
                // benefit. The DiT casts the context itself, so the encoder's
                // dtype need not match the sampler's.
                m->set_host_src(host_w);   // read RAM, not the mmap
                m->load(*src, dev, dt);
            },
            /*family=*/"wan",
            /*min_bytes=*/nullptr,
            // HOST MASTER. umT5 is a plain full-resident load: default UmT5Config
            // geometry (nothing read from the file to shape it), no quantisation,
            // no in-place mutation, no streaming. So the structure rebuilds without
            // the file and the master is the post-math truth -- which matters here
            // more than most, because umT5 is ~6.2 GiB and its re-read is the
            // single largest cold cost in a Wan job.
            //
            // No FinishFn: nothing about this component is per-card. The dtype is
            // pinned to bf16 at the call above for the reason in the loader, so
            // there is no per-arch fork to keep out of the master either.
            /*builder=*/[](UmT5Encoder& m, torch::Device, c10::ScalarType) {
                m = UmT5Encoder(UmT5Config{});
            },
            /*finish=*/{}, /*stream_total_bytes=*/0,
            // HOST MASTER from the FILE. Wan does a full resident load rather
            // than block-streaming, so without this a ~6.2 GiB encoder re-reads
            // from DISK on every load -- the largest single cold cost in a Wan job.
            /*host_fn=*/[f = impl_->bundle.text_encoder](torch::Device, c10::ScalarType dt) {
                return capture_file_to_host(*f, "", "wan:umt5", dt);
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot());
        impl_->umt5       = loaded.model;
        impl_->umt5_token = loaded.token;
        impl_->umt5_ready = true;
    }
    return impl_->umt5;
}
void WanPipeline::unload_umt5() {
    impl_->umt5 = UmT5Encoder{nullptr};
    impl_->umt5_token = ledger::kInvalidToken;
    impl_->umt5_ready = false;
}
bool WanPipeline::umt5_loaded() const { return impl_->umt5_ready; }

WanDiT& WanPipeline::load_dit(const GenerateParams& req) {
    if (!impl_->bundle.primary)
        throw std::runtime_error("wan: no primary (DiT) in bundle");
    const std::string sig = wan_lora_sig(req);
    if (impl_->dit_ready && impl_->dit_lora_sig == sig) return impl_->dit;

    // Switching LoRA variants: release our hold on the OUTGOING DiT first, so the
    // incoming variant's load can evict it if the card is short. Holding it here
    // would make its eviction hook decline (use_count>1) and the loader would OOM
    // against a module nothing can reclaim. We do not force-drop it — the registry
    // keeps it resident and reusable if the room isn't needed.
    unload_dit();

    const bool fp8 = fp8_enabled(geometry_for(req));
    // fp8 forces bf16: at::_scaled_mm emits bf16, so an fp16 DiT would feed
    // bf16 GEMM outputs into fp16 residuals. fp16 is otherwise marginally
    // preferred for the non-quantized path.
    const auto dt = fp8 ? torch::kBFloat16 : torch::kFloat16;
    // The LoRA stack is part of the module's IDENTITY (apply_wan_lora folds
    // dense norm diffs in place), so it is part of the cache key.
    const auto payload = payload_hash_of(
        content_tag(impl_->bundle.primary->path()) + ":wan_dit"
        + (fp8 ? ":fp8" : ":fp16") + (sig.empty() ? "" : ("#lora:" + sig)));
    auto loras = req.resolved_loras;
    auto loaded = wan_dit_cache().get(
        payload, impl_->device, dt, "wan_dit",
        stage_model_or("Wan-DiT"),
        // A LoRA'd variant has an unbounded keyspace (one master per distinct
        // stack), so it evicts ahead of the clean base it was derived from --
        // the same 0.10 the plan gives sdxl-bakes, and now Anima's DiT.
        /*evict_priority=*/sig.empty() ? 1.0 : 0.10,
        impl_->bundle.primary,
        [src = impl_->bundle.primary, fp8, loras]
        (WanDiT& m, torch::Device dev, c10::ScalarType ldt,
         const std::shared_ptr<const Weights>& host_w) {
            m = WanDiT();
            m->set_host_src(host_w);   // read RAM, not the mmap
            {
                ComponentLoadScope load_scope(StageKind::LOAD_DIT,
                                              stage_model_or("Wan-DiT"));
                m->load(*src, dev, ldt);
            }
            // Quantize BEFORE applying the LoRA. quantize_blocks_to_fp8
            // releases the bf16 weight storage, so doing it second would
            // briefly hold both representations resident — the opposite of the
            // point. Order also keeps the rank-64 LoRA factors out of the
            // quantizer, which is correct: they are tiny and quantizing them
            // would cost accuracy for ~1 MiB.
            if (fp8) {
                m->quantize_blocks_to_fp8();
                c10::cuda::CUDAGuard g(dev);
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
            for (const auto& [file, scale] : loras) {
                ComponentLoadScope lora_scope(StageKind::APPLY_LORA,
                                              stage_model_or("Wan-DiT"));
                std::size_t lora_bytes = 0;
                apply_wan_lora(*m, *file, scale, &lora_bytes);
            }
        },
        /*family=*/"wan",
        /*min_bytes=*/nullptr,
        // HOST MASTER -- but ONLY for the non-fp8 variant, and the asymmetry is
        // forced by what quantisation does to the module, not by unfinished work.
        //
        // LinearImpl::quantize_to_fp8 writes weight_fp8 + weight_scale, which are
        // PLAIN MEMBERS rather than registered parameters or buffers, and then
        // set_data()s `weight` to an EMPTY tensor. capture_module_to_host iterates
        // named_parameters/named_buffers and skips zero-numel entries -- so
        // capturing a quantised DiT would silently produce a master holding
        // NOTHING for all 300 block linears. It would look like a successful
        // capture and charge no meaningful bytes.
        //
        // A builder cannot rebuild that shape either: the fp8 structure only
        // exists as a consequence of quantising real weights, so there is nothing
        // to restore INTO. Moving the quantise into a FinishFn does not rescue it
        // either -- it would then run after the LoRA apply, inverting the order
        // the loader documents (quantise first so the bf16 storage is released
        // before the merge, and so the rank-64 factors stay out of the quantizer).
        //
        // The fp16 variant has none of that: dense bf16/fp16 weights throughout,
        // and apply_wan_lora folds its deltas in place WITHOUT changing dtype or
        // structure, so a post-LoRA capture is exact. The key already carries both
        // `:fp8`/`:fp16` and the LoRA sig, so the two variants are distinct
        // ContentKeys and an fp16 master can never be handed to an fp8 request.
        //
        // No FinishFn is needed on the fp16 path: nothing there is per-card.
        // Wan's fp8 weights would in fact be arch-portable (a plain per-tensor
        // E4M3 quantise with no per-arch calibration, unlike Anima's), so it is
        // the STRUCTURE that blocks this, not architecture.
        /*builder=*/fp8 ? ComponentStore<WanDiT>::BuildFn{}
                        : ComponentStore<WanDiT>::BuildFn{
                              [](WanDiT& m, torch::Device, c10::ScalarType) {
                                  m = WanDiT();
                              }},
        /*finish=*/{}, /*stream_total_bytes=*/0,
        // HOST MASTER from the FILE, for BOTH the fp8 and fp16 variants.
        //
        // The loader above already calls set_host_src(host_w) -- without this it
        // was always null and the DiT kept reading from DISK, which is the gap
        // this whole change exists to close. Capturing from the FILE also works
        // for the fp8 variant, where capturing from the MODULE cannot:
        // quantize_to_fp8 empties `weight` into plain members, so a module
        // capture yields a master holding nothing. That is exactly why HostFn
        // takes the file rather than the module.
        /*host_fn=*/[f = impl_->bundle.primary](torch::Device, c10::ScalarType dt) {
            return capture_file_to_host(*f, "", "wan:dit", dt);
        },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot());
    impl_->dit          = loaded.model;
    impl_->dit_token    = loaded.token;
    impl_->dit_mu       = loaded.mu;
    publish_writer_fence(impl_->dit_mu, impl_->device);
    impl_->dit_lora_sig = sig;
    impl_->dit_ready    = true;
    return impl_->dit;
}
void WanPipeline::unload_dit() {
    impl_->dit = WanDiT{nullptr};
    impl_->dit_token = ledger::kInvalidToken;
    impl_->dit_lora_sig.clear();
    impl_->dit_ready = false;
}
bool WanPipeline::dit_loaded() const { return impl_->dit_ready; }

WanVAE& WanPipeline::load_vae() {
    if (!impl_->vae_ready) {
        if (!impl_->bundle.vae) throw std::runtime_error("wan: no vae in bundle");
        // bf16, not fp32: it keeps fp32's exponent range (which the decoder's
        // late upsample stages need) at half the activation peak — and the
        // decode peak IS the binding VRAM constraint of the whole family.
        const auto payload = payload_hash_of(
            content_tag(impl_->bundle.vae->path()) + ":wan_vae");
        auto loaded = wan_vae_cache().get(
            payload, impl_->device, torch::kBFloat16, "wan_vae",
            stage_model_or("Wan-VAE"), /*evict_priority=*/1.0,
            impl_->bundle.vae,
            [src = impl_->bundle.vae](WanVAE& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                m = WanVAE();
                ComponentLoadScope load_scope(StageKind::LOAD_VAE,
                                              stage_model_or("Wan-VAE"));
                m->load(*src, dev, dt);
            },
            /*family=*/"wan", /*min_bytes=*/nullptr,
            // Host master (plan §2). The VAE is the only Wan component that is
            // safe to capture as-is: fixed architecture, no LoRA, no
            // arch-dependent quantisation.
            //
            // The DiT is NOT converted -- its loader captures BOTH `fp8` and
            // `loras`, so a master would risk carrying one card's fp8 scales
            // AND another request's baked stack. umT5 is not either: its load
            // path takes `prefer_fp8_native && has_fp8_tensorcores(device)`, so
            // a capture would bake a per-arch decision into a shared master.
            // Both need the same treatment Anima's DiT does -- FinishFn for the
            // arch half, a bake-aware key for the LoRA half.
            /*builder=*/[](WanVAE& m, torch::Device, c10::ScalarType) {
                m = WanVAE();
            });
        impl_->vae       = loaded.model;
        impl_->vae_mu    = loaded.mu;
        publish_writer_fence(impl_->vae_mu, impl_->device);
        impl_->vae_token = loaded.token;
        impl_->vae_ready = true;
    }
    return impl_->vae;
}
void WanPipeline::unload_vae() {
    impl_->vae = WanVAE{nullptr};
    impl_->vae_token = ledger::kInvalidToken;
    impl_->vae_ready = false;
}
bool WanPipeline::vae_loaded() const { return impl_->vae_ready; }

// ─────────────────────────────── stages ─────────────────────────────────────

WanPipeline::TextCond WanPipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    c10::cuda::CUDAGuard guard(impl_->device.index());
    // Warm-run residency: the PREVIOUS job's DiT (4.9 GiB) + VAE are still held by
    // this pipeline. Release the holders so the ladder can reclaim them for the
    // 6.2 GiB umT5 if the card is short (see wan_release_unused).
    wan_release_unused(*this, /*umt5=*/true, /*dit=*/false, /*vae=*/false);
    // umT5 alone: 6.2 GiB of weights plus a small [1,512,4096] activation.
    // Sequence-bounded — there is no geometry term here at all.
    // The first reserve runs with an EMPTY active set (nothing loaded yet), so it
    // carries no pins; the second one pins umT5 and is what must outlive this
    // scope. Move-assigning over the first is therefore lossless.
    VRAMReservation stage_hold = reserve_stage_run(impl_->device, "wan", "text_encode",
                          vram_coeff::kWanUmT5Bytes + 512ull * kWanMiB,
                          stage_keep(), kWanChurnFloorBytes);
    auto& enc = load_umt5();
    // UNION with the pipeline's own token -- keep_set() alone resolves EMPTY
    // for this family (shared master, label frozen at first requester), which
    // leaves the component unpinned mid-forward. See stage_keep_with.
    const std::unordered_set<ledger::Token> active = stage_keep_with({impl_->umt5_token});
    stage_hold = reserve_stage_run(impl_->device, "wan", "text_encode", 512ull * kWanMiB, active, kWanChurnFloorBytes);

    const int64_t text_len = UmT5Config{}.text_len;
    // Wan's contract (ComfyUI wan.py): encode() already appends </s>, then pad
    // to text_len with 0 and mask the real tokens. The PADDING IS ATTENDED by
    // the DiT's cross-attention (there is no mask there), so the tail must be a
    // genuine zero context rather than the encoder's output at those positions.
    auto run = [&](const std::string& text) {
        auto ids = impl_->tok->encode(text);
        if (static_cast<int64_t>(ids.size()) > text_len)
            ids.resize(static_cast<std::size_t>(text_len));
        const int64_t n = static_cast<int64_t>(ids.size());
        auto id_t   = torch::zeros({1, text_len}, torch::kInt64);
        auto mask_t = torch::zeros({1, text_len}, torch::kInt64);
        for (int64_t i = 0; i < n; ++i) {
            id_t[0][i]   = ids[static_cast<std::size_t>(i)];
            mask_t[0][i] = 1;
        }
        auto out = enc->forward(id_t.to(impl_->device), mask_t.to(impl_->device));
        out.slice(1, n, text_len).zero_();
        return out.contiguous();
    };
    TextCond c;
    c.pos = run(req.positive_prompt);
    c.neg = run(req.negative_prompt);
    return c;
}

torch::Tensor WanPipeline::stage_image_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    c10::cuda::CUDAGuard guard(impl_->device.index());
    if (req.init_image.empty())
        throw std::logic_error("wan_image_encode: no init image (T2V DAGs must "
                               "not emit this stage)");
    const auto g = geometry_for(req);
    const std::size_t act = static_cast<std::size_t>(g.width) *
                            static_cast<std::size_t>(g.height) * 300ull;
    // Only the VAE encodes here; umT5/DiT holders must not block their eviction.
    wan_release_unused(*this, /*umt5=*/false, /*dit=*/false, /*vae=*/true);
    VRAMReservation stage_hold = reserve_stage_run(
                          impl_->device, "wan", "image_encode", vram_coeff::kWanVaeBytes + act,
                          stage_keep(), kWanChurnFloorBytes);
    auto vae = load_vae();
    SharedModuleGuard vae_lk(impl_->vae_mu, impl_->device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, impl_->device);
    // UNION with the pipeline's own token -- keep_set() alone resolves EMPTY
    // for this family (shared master, label frozen at first requester), which
    // leaves the component unpinned mid-forward. See stage_keep_with.
    const std::unordered_set<ledger::Token> active = stage_keep_with({impl_->vae_token});
    stage_hold = reserve_stage_run(impl_->device, "wan", "image_encode", act, active, kWanChurnFloorBytes);

    auto img = wan_decode_init_image(req.init_image, g.width, g.height);
    auto x = img.unsqueeze(0).unsqueeze(2)                      // [1,3,1,H,W]
                .to(impl_->device).to(torch::kBFloat16);
    // The DiT consumes the conditioning frame in ITS dtype, so cast here rather
    // than at every step of the sampler.
    const auto dit_dtype = fp8_enabled(g) ? torch::kBFloat16 : torch::kFloat16;
    return wan_process_in(vae->encode(x)).to(dit_dtype).contiguous();
}

torch::Tensor WanPipeline::stage_init_latent(const GenerateParams& req) {
    torch::NoGradGuard ng;
    c10::cuda::CUDAGuard guard(impl_->device.index());
    const auto g = geometry_for(req);
    const auto dit_dtype = fp8_enabled(g) ? torch::kBFloat16 : torch::kFloat16;
    auto opts = torch::TensorOptions().dtype(dit_dtype).device(impl_->device);
    // ONLY -1 means "pick a seed". Every other negative integer is a legitimate
    // seed the caller chose and must reproduce.
    std::uint64_t seed;
    if (req.seed == -1) {
        std::random_device rd;
        seed = (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
    } else {
        seed = static_cast<std::uint64_t>(req.seed);
    }
    // Shared helper: it seeds under gen.mutex(), which the hand-rolled version
    // here did not. Same fix as LTX.
    auto gen = foxburrow::make_job_generator(impl_->device, seed);
    // VARIATION SEED. subseed/subseed_strength are parsed with no family gate,
    // so they reach Wan regardless and a bare randn dropped them silently — a
    // variation re-roll returned a bit-identical video.
    //
    // The shared helper always draws fp32, while this latent is dit_dtype
    // (bf16 or fp16), so it is used ONLY when a variation is actually asked
    // for. An ordinary job keeps the original draw verbatim and is therefore
    // bit-identical to before — which matters because Wan needs more than
    // 12 GiB and cannot be run on this box, so a dtype change here could not be
    // verified. The blend itself is well-defined in fp32 and cast down after.
    if (req.subseed_strength > 0.0f) {
        return foxburrow::build_init_noise_for(gen, req.subseed, req.subseed_strength,
                                               {1, 48, g.lt, g.lh, g.lw}, impl_->device)
                   .to(dit_dtype);
    }
    return torch::randn({1, 48, g.lt, g.lh, g.lw}, gen, opts);
}

torch::Tensor WanPipeline::stage_dit_sample(const GenerateParams& req,
                                            const TextCond& cond,
                                            const torch::Tensor& x_init,
                                            const torch::Tensor& cond_latent) {
    torch::NoGradGuard ng;
    c10::cuda::CUDAGuard guard(impl_->device.index());
    const auto g = geometry_for(req);
    const std::size_t act =
        vram_coeff::kWanDitFixedActBytes +
        static_cast<std::size_t>(vram_coeff::kWanDitGateBpp *
                                 static_cast<double>(g.effective_pixels()));
    const std::size_t weights =
        (fp8_enabled(g) ? vram_coeff::kWanDitBytesFp8 : vram_coeff::kWanDitBytesFp16)
        + (req.resolved_loras.empty() ? 0 : vram_coeff::kWanLoraBytes);
    // Reserve for weights+activation BEFORE the load so the umT5 that ran the
    // previous stage is evicted here (they do not co-fit), then re-reserve for
    // the activation alone with the DiT pinned active so it is never the victim.
    //
    // The umT5 has already produced `cond` — its hidden states are plain tensors,
    // the encoder module itself is dead weight from here on. Drop our holder so the
    // eviction ladder can ACTUALLY reclaim its 6.4 GiB; while we held it, the
    // ComponentModuleCache unload hook declined and the reserve below freed nothing.
    // The VAE (next stage's) is likewise not used by this forward.
    // Keep the DiT holder ONLY when it is the exact module this stage will reuse; a
    // LoRA-stack change makes the outgoing DiT a different cache entry, and holding
    // it would make it decline eviction while we reserve room for its replacement.
    const bool dit_reusable =
        impl_->dit_ready && impl_->dit_lora_sig == wan_lora_sig(req);
    wan_release_unused(*this, /*umt5=*/false, /*dit=*/dit_reusable, /*vae=*/false);
    VRAMReservation stage_hold =
        reserve_stage_run(impl_->device, "wan", "dit_sample", weights + act, stage_keep(), kWanChurnFloorBytes);
    // By value so the sampler holds a strong reference for the stage; Shared so
    // lanes still denoise concurrently.
    auto dit = load_dit(req);
    SharedModuleGuard dit_lk(impl_->dit_mu, impl_->device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*dit, impl_->device);
    // UNION with the pipeline's own token -- keep_set() alone resolves EMPTY
    // for this family (shared master, label frozen at first requester), which
    // leaves the component unpinned mid-forward. See stage_keep_with.
    const std::unordered_set<ledger::Token> active = stage_keep_with({impl_->dit_token});
    stage_hold = reserve_stage_run(impl_->device, "wan", "dit_sample", act, active, kWanChurnFloorBytes);

    // THE DiT IS THE SOLE AUTHORITY ON DTYPE, and it must cast everything it is
    // handed rather than trust the producer.
    //
    // fp8 (and therefore bf16-vs-fp16) is decided PER CARD, but stages MIGRATE
    // between cards — init_latent legitimately ran on a 12 GiB card that chose
    // fp8/bf16 while this sampler runs on a 16 GiB card that chose fp16, and the
    // first GEMM died with "mat1 and mat2 must have the same dtype, but got
    // BFloat16 and Half". Any per-card dtype choice is unsound unless the
    // consumer normalises its inputs, because stage mobility is the whole point
    // of the DAG. The casts are on a ~16 MiB latent and a 4 MiB context, so this
    // is free next to the forward it feeds.
    const auto dit_dtype = fp8_enabled(g) ? torch::kBFloat16 : torch::kFloat16;
    auto latent = x_init.to(impl_->device).to(dit_dtype);
    // Per-frame denoise mask: conditioned frames are 0 (left alone), the rest 1.
    // wan_frame_timesteps turns this into the per-frame timestep vector the DiT's
    // modulation path consumes — the classic I2V failure is feeding a scalar here.
    auto frame_mask = torch::ones({g.lt}, torch::TensorOptions().dtype(torch::kFloat32));
    const bool i2v = cond_latent.defined();
    if (i2v) frame_mask[0] = 0.0f;

    const double shift = (req.flow_shift > 0.001f)
                       ? static_cast<double>(req.flow_shift) : 8.0;
    const int steps = std::max(1, req.steps);
    const auto sigmas = wan_sigmas(steps, shift);
    const bool do_cfg = req.cfg_scale > 1.0f + 1e-3f;
    auto ctx_pos = cond.pos.to(impl_->device).to(dit_dtype);
    auto ctx_neg = do_cfg ? cond.neg.to(impl_->device).to(dit_dtype) : torch::Tensor();

    // Decide batched-vs-sequential CFG ONCE per job, not per step. The batched path is
    // not bit-identical to the sequential one (cuBLAS picks different kernels at B=2),
    // so re-deciding each step from LIVE free VRAM made a job's output depend on what
    // neighbouring jobs happened to be holding at each step — the same job could switch
    // paths mid-trajectory and was not reproducible. Evaluate the headroom once, up
    // front, and keep that choice for the whole schedule.
    bool batch_cfg = false;
    if (do_cfg) {
        const std::size_t extra_once = static_cast<std::size_t>(
            vram_coeff::kWanDitGateBpp * static_cast<double>(g.effective_pixels()));
        if (Gpu& card = Gpus::instance().card(impl_->device.index()); card.has_ledger())
            batch_cfg = card.available_bytes() == SIZE_MAX
                     || card.available_bytes() > extra_once;
    }

    for (int i = 0; i < steps; ++i) {
        // Per-step progress AND the cancellation poll — see progress.cpp.
        report_step(i, steps);
        const double s_cur = sigmas[static_cast<std::size_t>(i)];
        const double s_nxt = sigmas[static_cast<std::size_t>(i) + 1];
        // Re-impose the clean conditioning frame BEFORE the model call. It is
        // noised by the euler update like everything else, so without this the
        // "conditioning" drifts away over the schedule and the first frame
        // stops matching the input image.
        if (i2v) latent.select(2, 0).copy_(cond_latent.select(2, 0));

        auto tt = wan_frame_timesteps(frame_mask, s_cur, impl_->device);

        // CFG as ONE BATCHED forward rather than two sequential ones. Guidance
        // evaluates the same latent under the positive and negative context; run
        // separately those are two B=1 forwards, and at these shapes a B=1 GEMM is
        // latency-bound, so the card waits on launches rather than arithmetic.
        // Measured at 1280x704x61f, cfg 5: 3079 -> 2402 ms/step, a 22% cut.
        //
        // Every op is batch-independent (RoPE broadcasts over B, the per-frame
        // timestep is already [B,T], attention is [B,H,L,D]), so this is the same
        // computation — but NOT bit-identical: cuBLAS selects different kernels at
        // B=2, and that last-bit difference amplifies over the trajectory. Measured
        // against the sequential path: mean |diff| 0.96/255, max 71/255. Same model,
        // same distribution, a slightly different sample.
        //
        // Costs ~1.8 GiB of activation (11.7 -> 13.5 GiB at 720p). Only taken when
        // the ledger says that headroom exists; otherwise fall back to sequential
        // rather than trade an OOM for 22%.
        torch::Tensor v;
        const bool batched = batch_cfg;   // fixed for the whole schedule (see above)
        if (do_cfg && batched) {
            auto v2 = dit->forward(torch::cat({latent, latent}, 0),
                                   torch::cat({tt, tt}, 0),
                                   torch::cat({ctx_pos, ctx_neg}, 0));
            auto v_pos = v2.narrow(0, 0, 1);
            auto v_neg = v2.narrow(0, 1, 1);
            v = v_neg + (v_pos - v_neg) * static_cast<float>(req.cfg_scale);
        } else if (do_cfg) {
            v = dit->forward(latent, tt, ctx_pos);
            auto v_neg = dit->forward(latent, tt, ctx_neg);
            v = v_neg + (v - v_neg) * static_cast<float>(req.cfg_scale);
        } else {
            v = dit->forward(latent, tt, ctx_pos);
        }
        // Flow-match Euler: the model predicts a VELOCITY, so the update is a
        // plain step along sigma — no latent rescale, no ancestral noise. dt is
        // NEGATIVE (sigma descends to 0).
        latent = latent + v.to(latent.scalar_type())
                            * static_cast<float>(s_nxt - s_cur);
    }
    if (i2v) latent.select(2, 0).copy_(cond_latent.select(2, 0).to(dit_dtype));
    // Hand the VAE a RAW latent in ITS dtype — process_out is the sampler/VAE
    // boundary, exactly where ComfyUI applies it.
    return wan_process_out(latent.to(torch::kBFloat16)).contiguous();
}

torch::Tensor WanPipeline::stage_vae_decode(const GenerateParams& req,
                                            const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    c10::cuda::CUDAGuard guard(impl_->device.index());
    const auto g = geometry_for(req);
    // The decoder's own predictor is the authority on the activation pyramid +
    // the persistent per-tile feature caches; we add the clip we accumulate.
    const std::size_t clip_bytes = static_cast<std::size_t>(g.frames)
                                 * static_cast<std::size_t>(g.height)
                                 * static_cast<std::size_t>(g.width) * 3ull;
    // Sampling is done: the latent is a plain tensor, so the DiT module (4.9 GiB) is
    // dead weight for the decode. Drop our holder so it is genuinely evictable —
    // holding it is what made this stage's first reserve free nothing and throw.
    wan_release_unused(*this, /*umt5=*/false, /*dit=*/false, /*vae=*/true);

    // Reserve against the FLOOR first — the cheapest tiling this decode could
    // possibly run at — purely to get the VAE resident. Reserving the UNTILED
    // figure here is what made a 1280x704x121f decode demand 20686 MiB and throw
    // on a card that went on to decode it in ~6 GiB, because choose_tiling() was
    // only consulted afterwards. Order matters: decide the tiling, THEN reserve
    // what that tiling actually costs.
    const std::size_t floor_act =
        WanVAEImpl::predict_decode_floor_bytes(g.lh, g.lw, g.lt, torch::kBFloat16)
        + clip_bytes;
    VRAMReservation stage_hold = reserve_stage_run(
                          impl_->device, "wan", "vae_decode", vram_coeff::kWanVaeBytes + floor_act,
                          stage_keep(), kWanChurnFloorBytes);
    auto vae = load_vae();
    SharedModuleGuard vae_lk(impl_->vae_mu, impl_->device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, impl_->device);
    // UNION with the pipeline's own token -- keep_set() alone resolves EMPTY
    // for this family (shared master, label frozen at first requester), which
    // leaves the component unpinned mid-forward. See stage_keep_with.
    const std::unordered_set<ledger::Token> active = stage_keep_with({impl_->vae_token});

    // Now pick the tiling against the VRAM that is genuinely free with the VAE
    // resident, and reserve exactly that. choose_tiling PREDICTS; it never
    // generates-and-catches an OOM.
    auto tiling = WanVAEImpl::choose_tiling(g.lh, g.lw, g.lt, impl_->device, torch::kBFloat16, clip_bytes);
    // Honour the VAE_DECODE_TILED contract stage.cpp documents. Wan tiles
    // routinely — choose_tiling only returns a positive tile_latent when the
    // decode will actually split — and every one of those was being recorded as
    // a plain VAE_DECODE, so the analytics dimension was wrong for the family
    // that uses tiling most. Same fix Anima and Z-Image got; Wan was the last.
    foxburrow::set_stage_kind(tiling.tile_latent > 0
                                  ? foxburrow::StageKind::VAE_DECODE_TILED
                                  : foxburrow::StageKind::VAE_DECODE);
    const std::size_t act = WanVAEImpl::predict_decode_bytes(
        g.lh, g.lw, g.lt, tiling.tile_latent, tiling.overlap_latent, torch::kBFloat16)
        + clip_bytes;
    stage_hold = reserve_stage_run(impl_->device, "wan", "vae_decode", act, active, kWanChurnFloorBytes);

    // Chunks are converted to uint8 NHWC and dropped immediately: the decoder's
    // bf16 [1,3,t,H,W] chunk is never retained, so the resident clip is 3 B/px
    // instead of 6 and the allocator can reuse each chunk's block for the next.
    std::vector<torch::Tensor> chunks;
    // `tiling` was decided above, BEFORE the reservation, so that what we
    // reserved and what we run are the same thing. Do not re-derive it here:
    // free VRAM has changed since, and a second call could pick a different rung
    // than the one the reservation was sized for.
    vae->decode_streaming(latent.to(impl_->device), [&](torch::Tensor px, int64_t) {
        px = px.add(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);          // [-1,1] → [0,1]
        // .round() before the integer cast: to(kUInt8) TRUNCATES, so without it
        // every channel is biased down by ~0.5/255 on average. The SDXL and
        // BiRefNet paths all round; these video/DiT paths were the outliers.
        chunks.push_back(px.squeeze(0).permute({1, 2, 3, 0})       // [t,H,W,3]
                           .mul(255.0f).round().clamp_(0, 255)
                           .to(torch::kUInt8).contiguous());
    }, tiling);
    auto clip = torch::cat(chunks, 0);
    chunks.clear();
    return clip;
}

std::vector<std::uint8_t> WanPipeline::stage_encode_video(const GenerateParams& req,
                                                          const torch::Tensor& clip) {
    c10::cuda::CUDAGuard guard(impl_->device.index());
    if (!nvenc_available())
        throw std::runtime_error("wan_encode_video: NVENC unavailable on this host");
    VideoEncodeParams vp;
    vp.height  = static_cast<int>(clip.size(1));
    vp.width   = static_cast<int>(clip.size(2));
    vp.fps_num = std::max(1, req.fps);
    vp.cq      = req.video_cq;
    // Raw frames never cross PCIe: the RGB→NV12 conversion and the encode both
    // run on the card and only the bitstream is copied host-ward.
    return encode_video_h264(clip.to(impl_->device), vp);
}

}  // namespace foxburrow
