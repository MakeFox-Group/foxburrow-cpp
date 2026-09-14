#include "foxburrow/ltx_host_weights.hpp"
#include "foxburrow/fp8_quant.hpp"
#include <climits>
#include "foxburrow/residency.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/reduction_plan.hpp"

#include "foxburrow/progress.hpp"   // report_step: per-step progress + cancel poll
#include "foxburrow/fbcache.hpp"    // First-Block-Cache (dev schedule only)
#include "foxburrow/noise_blend.hpp"   // build_init_noise_for (variation seed)

#include "foxburrow/video_encoder.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/cost_model.hpp"
#include "foxburrow/nvfp4_native.hpp"   // has_nvfp4_tensorcores — packed-vs-dequant residency
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / LoraBakeScope — per-component LOAD_* timing rows
#include "foxburrow/runtime_tuning.hpp"   // [ltx] scheduler ladder parameters
#include "foxburrow/module_load.hpp"   // stream_component -- the one fit decision

#include <unordered_set>
#include "foxburrow/component_model.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/image_ops.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>

namespace foxburrow {

int64_t ltx_latent_frames(int frames) {
    // F = 8N - 7  =>  N = (F + 7) / 8
    return std::max<int64_t>(1, (static_cast<int64_t>(frames) + 7) / 8);
}

// Video geometry follows the SOURCE IMAGE's own aspect. LTX accepts any /32
// frame size -- there is no trained-shape catalogue to snap to -- so forcing a
// picture into one of a handful of fixed shapes only ever cost us: either black
// bars, or a crop that discarded content the user framed.
//
// The one real constraint is a cap on the long edge. The per-card fit gate
// refuses a stage whose token count will not fit (704x1280 at 121 frames
// measured "needs 14417920 px, capacity 11574067"), so an uncapped native size
// bounces jobs outright.
//
// Both axes round to /32 (the VAE's spatial factor), never below 32.
void ltx_native_geometry(int& width, int& height) {
    constexpr int kMaxSide = 960;
    if (width <= 0 || height <= 0) { width = 960; height = 544; return; }

    const int w0 = width, h0 = height;
    double scale = 1.0;
    const int big = std::max(width, height);
    if (big > kMaxSide) scale = static_cast<double>(kMaxSide) / static_cast<double>(big);

    auto snap32 = [](double v) {
        return std::max(32, static_cast<int>(std::lround(v / 32.0)) * 32);
    };
    width  = snap32(width  * scale);
    height = snap32(height * scale);
    // Rounding can nudge the long edge past the cap; step it back rather than
    // hand the fit gate something it will refuse.
    while (std::max(width, height) > kMaxSide) {
        if (width >= height) width  = std::max(32, width  - 32);
        else                 height = std::max(32, height - 32);
    }

    if (w0 != width || h0 != height)
        spdlog::info("[ltx] {}x{} -> {}x{} (source aspect kept, /32, long edge <= {})",
                     w0, h0, width, height, kMaxSide);
}

void ltx_snap_geometry(int& width, int& height, int& frames) {
    ltx_native_geometry(width, height);
    const int w0 = width, h0 = height, f0 = frames;

    // /32: the TAE folds 4x by pixel-unshuffle and 8x more through three stride-2
    // stages. This is NOT the same rule as Wan's despite the same number.
    auto snap32 = [](int v) { return std::max(32, (v / 32) * 32); };
    width  = snap32(width);
    height = snap32(height);

    // Frames must land on 8N-7 — the decoder emits 8N and drops a 7-frame
    // temporal warm-up, so any other count cannot be produced exactly.
    if (frames < 1) frames = 1;
    const int64_t n = ltx_latent_frames(frames);
    frames = static_cast<int>(8 * n - 7);

    if (w0 != width || h0 != height || f0 != frames) {
        spdlog::info("[ltx] geometry snapped {}x{}x{}f -> {}x{}x{}f "
                     "(dims /32, frames 8N-7)", w0, h0, f0, width, height, frames);
    }
}

// The ladder the OFFICIAL LTX-2.3 image-to-video blueprint feeds the distilled
// model, verbatim from its ManualSigmas node. It is NOT the LTXVScheduler
// formula: it holds near 1.0 for five steps and then drops hard, where the
// formula descends smoothly. Using the formula on this checkpoint is what made
// output mushy and weakly prompt-following — the model is distilled onto THIS
// schedule and no other.
//
// (The blueprint's second, refinement pass after the spatial upscaler uses
// 0.85, 0.725, 0.4219, 0.0 — not implemented here.)
LtxAncestral ltx_ancestral_step(double sigma, double sigma_next, double eta) {
    // alpha = 1 - sigma for CONST (see the header).
    const double alpha_s = 1.0 - sigma;
    const double alpha_t = 1.0 - sigma_next;
    if (sigma_next <= 0.0 || alpha_t <= 0.0)
        return {0.0, 0.0, alpha_t, alpha_s};

    // get_ancestral_step operates in the RESCALED sigma space s/alpha.
    const double st = sigma_next / alpha_t;

    // sigma == 1 makes alpha_s zero and sf infinite. That is NOT a degenerate
    // case to skip — it is the FIRST step of every ladder (the distilled one
    // starts at exactly 1.0). In the limit sf -> inf:
    //     sigma_up = min(st, eta*st) , sigma_down = sqrt(st^2 - up^2)
    // so with eta=1 the step is x = alpha_t*denoised + sigma_next*noise, the
    // correct flow-matching re-noise. Returning up=0 here instead drops the
    // noise term entirely, leaving x un-noised while the schedule believes it
    // is at the next sigma — the model then denoises something that isn't
    // there, which reads as frame-to-frame jitter and total loss of prompt
    // adherence.
    double up = 0.0;
    if (eta > 0.0) {
        if (alpha_s <= 0.0) {
            up = std::min(st, eta * st);
        } else {
            const double sf = sigma / alpha_s;
            const double v  = (st * st) * (sf * sf - st * st) / (sf * sf);
            up = std::min(st, eta * std::sqrt(std::max(0.0, v)));
        }
    }
    const double down = std::sqrt(std::max(0.0, st * st - up * up));
    return {down * alpha_t, up, alpha_t, alpha_s};
}

const std::vector<double>& ltx_distilled_sigmas() {
    static const std::vector<double> s = {
        1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0
    };
    return s;
}

const std::vector<double>& ltx_refine_sigmas() {
    static const std::vector<double> s = {0.85, 0.7250, 0.4219, 0.0};
    return s;
}

bool ltx_scheduler_is_ltxv(const std::string& scheduler) {
    std::string s;
    s.reserve(scheduler.size());
    for (char c : scheduler) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "ltxv" || s == "ltxvscheduler" || s == "ltxv_scheduler";
}

std::vector<double> ltx_sigmas(int steps, int64_t tokens,
                               double base_shift, double max_shift,
                               bool stretch, double terminal,
                               bool manual_8step_ladder) {
    // The base distilled checkpoint is an 8-step model with a fixed, published
    // ladder; resolution-dependent shift does not apply to it. Sulphur ships a
    // workflow that instead drives the 8-step model with the LTXVScheduler
    // formula, so that path is selectable (manual_8step_ladder=false).
    if (manual_8step_ladder && steps == 8) return ltx_distilled_sigmas();

    std::vector<double> s;
    s.reserve(static_cast<std::size_t>(steps) + 1);

    // The shift interpolates between a 1024-token and a 4096-token reference and
    // EXTRAPOLATES beyond them, so a 720p clip gets a genuinely different ladder
    // from a 480p one. Reusing one for the other is a quality change.
    const double x1 = 1024.0, x2 = 4096.0;
    const double mm = (max_shift - base_shift) / (x2 - x1);
    const double b  = base_shift - mm * x1;
    double sigma_shift = static_cast<double>(tokens) * mm + b;
    if (!std::isfinite(sigma_shift)) {
        // Finite configured shifts can overflow their intermediate difference
        // or extrapolation. Preserve the normal calculation above exactly;
        // evaluate only this exceptional path in the wider host type.
        const long double slope = (static_cast<long double>(max_shift) - base_shift) / (x2 - x1);
        const long double shifted = (static_cast<long double>(tokens) - x1) * slope + base_shift;
        const long double limit = std::numeric_limits<double>::max();
        sigma_shift = static_cast<double>(std::clamp(shifted, -limit, limit));
    }
    const double es = std::exp(sigma_shift);

    for (int i = 0; i <= steps; ++i) {
        const double lin = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        // power == 1 in the reference, so the inner term is a plain (1/s - 1).
        if (lin == 0.0) { s.push_back(0.0); continue; }
        if (lin == 1.0) { s.push_back(1.0); continue; }
        const double odds = 1.0 / lin - 1.0;
        // exp(shift)/(exp(shift)+odds) is a logistic ratio. When exp
        // overflows, divide through by exp instead of forming inf/inf.
        // Retain the ordinary expression so existing ladders do not change.
        s.push_back(std::isfinite(es) ? es / (es + odds)
                                     : 1.0 / (1.0 + std::exp(-sigma_shift) * odds));
    }

    if (stretch) {
        // Rescale so the last NON-ZERO sigma lands exactly on `terminal`. Without
        // this the ladder stops short of the terminal and the final step does not
        // fully denoise.
        double last_one_minus = 0.0;
        for (double v : s) if (v != 0.0) last_one_minus = 1.0 - v;
        if (last_one_minus > 0.0) {
            const double scale = last_one_minus / (1.0 - terminal);
            for (double& v : s) if (v != 0.0) v = 1.0 - (1.0 - v) / scale;
        }
    }
    return s;
}

LtxTokens ltx_patchify(const torch::Tensor& latent) {
    TORCH_CHECK(latent.dim() == 5, "ltx_patchify expects [B,T,C,h,w]; got dim=", latent.dim());
    const int64_t B = latent.size(0), T = latent.size(1), C = latent.size(2),
                  h = latent.size(3), w = latent.size(4);

    // LTX's patch size is 1 in every axis — the 4x pixel patching already happened
    // inside the TAE — so this is a reshape, not a fold. Token order is
    // t-major, then h, then w, which is what the position grid below must match.
    auto tok = latent.permute({0, 1, 3, 4, 2}).reshape({B, T * h * w, C}).contiguous();

    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(latent.device());
    auto ti = torch::arange(T, opt).view({T, 1, 1}).expand({T, h, w}).reshape({-1});
    auto hi = torch::arange(h, opt).view({1, h, 1}).expand({T, h, w}).reshape({-1});
    auto wi = torch::arange(w, opt).view({1, 1, w}).expand({T, h, w}).reshape({-1});
    return {tok, torch::stack({ti, hi, wi}, 0)};
}

torch::Tensor ltx_unpatchify(const torch::Tensor& tokens, int64_t T, int64_t h, int64_t w) {
    TORCH_CHECK(tokens.dim() == 3, "ltx_unpatchify expects [B,L,C]");
    const int64_t B = tokens.size(0), C = tokens.size(2);
    TORCH_CHECK(tokens.size(1) == T * h * w,
                "ltx_unpatchify: token count ", tokens.size(1), " != T*h*w = ", T * h * w);
    return tokens.view({B, T, h, w, C}).permute({0, 1, 4, 2, 3}).contiguous();
}


// ===========================================================================
// LtxPipeline — the staged path
// ===========================================================================

namespace {

// eta = 0 for the STANDALONE DISTILLED checkpoint. The dev+LoRA blueprint uses
// euler_ancestral_cfg_pp at its default eta=1, but the workflow built on this
// checkpoint sets SamplerEulerAncestral [eta=0, s_noise=1] — deterministic
// Euler, no ancestral noise re-injected each step. With eta=0 the step reduces
// algebraically to x + v*(s_next - s).
// ...which is why this is a SETTING now, not a constant: the dev checkpoint's
// own workflow uses plain euler_ancestral at ComfyUI's default eta=1, and
// running it at eta=0 silently removes the ancestral noise the model expects.
// [ltx] eta; default 0.0 keeps the distilled behaviour unchanged.
inline double ltx_eta() { return runtime_tuning().ltx_eta; }

// Per-REQUEST eta: the sampler string finally means something. A non-ancestral
// request ("euler") runs deterministic (eta 0); ancestral spellings — and the
// empty/legacy default — keep the [ltx] eta, so the distilled path's behaviour
// is bit-for-bit unchanged. This exists because the dev schedule is extremely
// top-heavy (most steps make tiny sigma decrements) and ancestral noise
// re-injects nearly everything those steps remove; the HIGH-quality path
// therefore requests "euler" while distilled keeps euler_ancestral_cfg_pp.
inline double ltx_eta_for(const GenerateParams& req) {
    if (!req.sampler.empty()
        && req.sampler.find("ancestral") == std::string::npos)
        return 0.0;
    return ltx_eta();
}

// Set once from main() out of [dirs].ltx. A process-wide value rather than a
// constructor argument because pipelines are built per-GPU by the dispatcher,
// which has no reason to know about a family's file layout.
std::filesystem::path g_ltx_dir = "models/ltx23";

// The four files that make up an LTX install.
//
// Text encoder: the NVFP4 build is preferred when present. Its weights stay
// PACKED at 4 bits on a Blackwell card (8.87 GiB resident against 10.36 for the
// fp8 build), and ltx_text_encode's declaration is the single thing deciding
// whether video can share a card. The fp8 file remains a fallback for a host
// that has not been given the NVFP4 one.
constexpr const char* kGemmaFileNvfp4 = "Gemma3-12B-NVFP4-Sikaworld-HF.safetensors";
constexpr const char* kGemmaFile      = "gemma_3_12B_it_fp8_scaled.safetensors";
constexpr const char* kProjFile  = "ltx-2.3_text_projection_bf16.safetensors";
// The FULL decoder, not taeltx2_3 (that one is a preview stand-in and
// shimmers frame to frame).
constexpr const char* kTaeFile   = "LTX23_video_vae_bf16.safetensors";
// DiT: the NVFP4 sulphur build is THE production model. Prod ran
// ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled for 171 jobs between
// 21:13 and 21:56 on 2026-07-23 and has run sulphur-nvfp4 for every one of the
// 15,714 since, so the old distilled file was pointed at by kDitFile while
// serving no traffic at all. Same preference shape as the Gemma pair above: the
// NVFP4 build when present, the fp8 twin as the fallback for a host that has
// not been given it (or a card with no fp4 tensor cores).
constexpr const char* kDitFileNvfp4 = "sulphur-2-ltx-2.3-distill-nvfp4.safetensors";
constexpr const char* kDitFileFp8   = "sulphur-2-ltx-2.3-distill-fp8.safetensors";

std::string lora_key(const GenerateParams& req) {
    return resolved_stack_sig(req.resolved_loras);
}

ComponentPayloadHash ltx_text_payload(const ModelSource& gemma, const ModelSource& projection) {
    const auto plan = StageResourcePlanScope::current();
    TORCH_CHECK(plan, "LTX text representation has no selected plan");
    return payload_hash_of(gemma.content_tag() + ":" + projection.content_tag() + ":ltx_text:" +
        std::to_string(plan->linear_output_tile) + ":" + std::to_string(plan->prefetch_depth));
}

}  // namespace

// Resolved paths of the four LTX weight files. Exported (not in the anonymous
// namespace above) so the dispatcher can pull every one of them through the
// dedicated LTX cache pool, rather than each being opened per job off disk.
std::filesystem::path ltx_proj_path() { return g_ltx_dir / kProjFile; }
std::filesystem::path ltx_vae_path()  { return g_ltx_dir / kTaeFile;  }
std::filesystem::path ltx_dit_path()  {
    const auto nv = g_ltx_dir / kDitFileNvfp4;
    if (std::filesystem::exists(nv)) return nv;
    return g_ltx_dir / kDitFileFp8;
}

std::filesystem::path ltx_gemma_path() {
    const auto nv = g_ltx_dir / kGemmaFileNvfp4;
    if (std::filesystem::exists(nv)) return nv;
    return g_ltx_dir / kGemmaFile;
}

std::size_t ltx_gemma_resident_bytes(torch::Device device) {
    // Which FILE is installed decides the floor; which CARD it lands on decides
    // whether the packed form survives. Resolve both, never assume.
    const bool nvfp4_build =
        ltx_gemma_path().filename() == std::filesystem::path(kGemmaFileNvfp4);
    const bool fp4_cores = foxburrow::nvfp4::has_nvfp4_tensorcores(device);
    // This decision moves the declaration by 15 GiB, which is the difference
    // between placeable and permanently deferred. Say it out loud, once per
    // device, so a wrong answer is visible instead of inferred from a DEFER.
    {
        static std::mutex mu;
        static std::set<int> seen;
        const int idx = device.is_cuda() ? device.index() : -1;
        std::lock_guard lk(mu);
        if (seen.insert(idx).second) {
            spdlog::info("[ltx-gemma] cuda:{} nvfp4_build={} fp4_tensorcores={} -> declaring {} MiB",
                         idx, nvfp4_build, fp4_cores,
                         (!nvfp4_build ? vram_coeff::kLtxGemmaBytesFp8
                                       : fp4_cores ? vram_coeff::kLtxGemmaBytesNvfp4
                                                   : vram_coeff::kLtxGemmaBytesNvfp4OnAda)
                             / (1024 * 1024));
        }
    }
    if (!nvfp4_build) return vram_coeff::kLtxGemmaBytesFp8;
    if (fp4_cores) return vram_coeff::kLtxGemmaBytesNvfp4;
    // NVFP4 weights on a card with no fp4 tensor cores get dequantised to BF16
    // at load. Report that honestly so the stage is refused rather than OOMing
    // partway through materialising a 12B model.
    return vram_coeff::kLtxGemmaBytesNvfp4OnAda;
}

// One process-wide cache per component, so the VRAM ledger sees LTX residency
// and can evict ACROSS families. Without these the pipeline held its modules
// privately: the registry reported tracked=0 against 14.7 GiB of untracked
// memory, and admission could neither account for LTX nor free SDXL to make
// room for it.
ComponentStore<LtxTextEncoder>& ltx_text_cache() {
    static ComponentStore<LtxTextEncoder> inst; return inst;
}
// Width of the LTX audio stream: 2048, half the video dim. Used for the audio
// text head, the audio connector, and the DiT's audio modules.
constexpr int64_t kLtxAudioDim = 2048;

ComponentStore<LtxConnector>& ltx_audio_conn_cache() {
    static ComponentStore<LtxConnector> inst; return inst;
}
ComponentStore<LtxConnector>& ltx_conn_cache() {
    static ComponentStore<LtxConnector> inst; return inst;
}
ComponentStore<LtxDiT>& ltx_dit_cache() {
    static ComponentStore<LtxDiT> inst; return inst;
}
ComponentStore<LtxVideoVAE>& ltx_vae_cache() {
    static ComponentStore<LtxVideoVAE> inst; return inst;
}
std::unordered_set<TenantId> ltx_active(std::initializer_list<TenantId> ts) {
    std::unordered_set<TenantId> s;
    for (auto t : ts) if (t != kNoTenant) s.insert(t);
    return s;
}

void set_ltx_dir(const std::filesystem::path& p) { if (!p.empty()) g_ltx_dir = p; }
std::filesystem::path ltx_dir() { return g_ltx_dir; }

// [ltx] cuda_graph toggle — set once at startup from the INI (never mid-run), so
// a plain bool read lock-free is fine.
static bool g_ltx_cuda_graph = false;
void ltx_set_cuda_graph(bool on) { g_ltx_cuda_graph = on; }
bool ltx_cuda_graph_enabled() { return g_ltx_cuda_graph; }

LtxPipeline::LtxPipeline(torch::Device device, c10::ScalarType inference_dtype)
    : device_(device), dtype_(inference_dtype) {}

LtxPipeline::~LtxPipeline() = default;

void LtxPipeline::set_bundle(Bundle bundle) {
    if (bundle_.text_encoder != bundle.text_encoder ||
        bundle_.text_projection != bundle.text_projection) unload_text();
    if (bundle_.primary != bundle.primary) { unload_conn(); unload_dit(); }
    if (bundle_.vae != bundle.vae) unload_tae();
    bundle_ = std::move(bundle);
}

// Stock-only. The banded-era rationale ("still counts as device_used and will
// OOM the next component's load") no longer holds: under VMM the dropped
// module's granules are idle-reusable in the arena without a driver
// round-trip, and the per-call full sweep here was part of the fleet-wide
// sweep<->remap driver-lock thrash (2026-08-27).
void LtxPipeline::release_free_vram() {
    fb::FbCudaAllocator::instance().emptyStockCache();
}

void LtxPipeline::invalidate_loaded() {
    unload_text(); unload_conn(); unload_dit(); unload_tae();
}

// CFG is only meaningful on a checkpoint that was NOT distilled to run
// guidance-free. The distilled 1.1 checkpoint is trained at cfg 1.0, where a
// negative pass would both halve throughput and fight the distillation.
bool ltx_cfg_enabled(const GenerateParams& req) {
    return req.cfg_scale > 1.0f && !req.negative_prompt.empty();
}

// Audio branch toggle: [ltx] audio (default ON). Was an env var, which the
// startup tripwire refuses (no env-var tunables) -- so it could only prevent
// the daemon from starting, never turn the branch off.
bool ltx_audio_enabled() { return runtime_tuning().ltx_audio; }

LtxPipeline::Geometry LtxPipeline::geometry_for(const GenerateParams& req) {
    Geometry g;
    g.width = req.width; g.height = req.height; g.frames = req.frames;
    ltx_snap_geometry(g.width, g.height, g.frames);
    g.lt = ltx_latent_frames(g.frames);
    g.lh = g.height / LtxTinyAEImpl::kSpatialScale;
    g.lw = g.width  / LtxTinyAEImpl::kSpatialScale;
    g.fps = req.fps > 0 ? req.fps : 25;
    // SINGLE STAGE. Lightricks' own single-stage distilled workflow
    // (LTX-2.3_T2V_I2V_Single_Stage_Distilled_Full) generates directly at the
    // target resolution — EmptyLTXVLatentVideo 960x544x121 — with no latent
    // upsampler and no refinement pass. The two-stage upsample+refine belongs
    // to the *dev* checkpoint's blueprint, not this one.
    g.blh = g.lh;
    g.blw = g.lw;
    return g;
}

// ---- component residency -------------------------------------------------

// Guard a SHARED per-card module across a forward, on the GPU as well as the
// host. See the declaration for why the mutex alone is not enough.
//
// The event is recorded on the holder's stream at release and stored ON the
// mutex's owner side via a static map keyed by the mutex pointer: the next
// holder blocks its own stream on it before running. Keyed by the guard object
// so a module with no guard (single-lane, or a component that never got one)
// costs nothing.
//
// Now lives in shared_module_guard.hpp: every family shares one device copy per
// card, so every family needs this, not just LTX.

// TELL THE ALLOCATOR THIS STREAM IS READING THESE WEIGHTS.
//
// A shared module's tensors were allocated on whichever lane's stream first
// loaded it. When the ledger later evicts it, the caching allocator observes the
// free on the FREEING thread's stream and is free to hand that memory to a new
// allocation as soon as THAT stream is done — while another lane's forward
// kernels, enqueued earlier and still executing, are reading it.
//
// The window is real and routine: a stage ENQUEUES its work and returns, its
// pin_hold destructs at scope exit, and the GPU is still running. A peer lane's
// admission then evicts the component legitimately (nothing is pinned any more)
// and the reuse lands under the in-flight kernels. No error, no crash — the
// decode simply reads someone else's bytes. It cannot happen with one lane,
// because there is no peer to trigger the eviction inside that window.
//
// This is the same medicine LtxDiTImpl::free_block already applies to its
// block-streamed weights, for exactly the same reason; it was never applied to
// the components every lane SHARES.
// Now foxburrow::record_module_stream in shared_module_guard.hpp.

static std::string shape_str(const torch::Tensor& t) {
    std::string s = "[";
    for (int64_t i = 0; i < t.dim(); ++i)
        s += (i ? "," : "") + std::to_string(t.size(i));
    return s + "]";
}

// STAGE FINGERPRINT — the diagnostic this pipeline did not have.
//
// Every corruption hunt so far has been run off stage DURATIONS, which is
// guessing: a warm forward is legitimately fast, so "19 ms CONNECT" looks
// identical whether it reused a warm module or ran against freed storage. What
// actually distinguishes them is the VALUES, and nothing logged them.
//
// Boundary validation is one fixed-size flag; no whole-clip casts, masks or
// variable reductions may add undeclared storage to a completed stage.
void LtxPipeline::fingerprint(const char* stage, const torch::Tensor& tensor, TenantId token) const {
    if (!tensor.defined() || tensor.numel() == 0)
        throw std::runtime_error(std::string("LTX stage produced no tensor: ") + stage);
    auto flag = torch::full({1}, INT_MAX, tensor.options().dtype(torch::kInt32));
    fp8::nan_flag_first(tensor, 0, flag);
    if (flag.item<int>() != INT_MAX)
        throw std::runtime_error(std::string("LTX stage produced non-finite values: ") + stage);
    spdlog::info("[ltx-output] lane={} stage={} shape={} token={}", lane_slot(), stage, shape_str(tensor), token);
}

// SharedModuleGuard is now foxburrow::SharedModuleGuard (shared_module_guard.cpp).

LtxTextEncoder& LtxPipeline::load_text() {
    // Sources are PATHS + headers (ModelSource); nothing is opened here. The
    // cold load reads the files transiently inside the loader; every later
    // re-materialise reads the HOST MASTER and never touches the disk.
    const ModelSource gs = bundle_.text_encoder ? bundle_.text_encoder
                                                : ModelSource(ltx_gemma_path());
    const ModelSource ps = bundle_.text_projection ? bundle_.text_projection
                                                   : ModelSource(ltx_proj_path());
    const auto payload = ltx_text_payload(gs, ps);
    // Store, not handle — see load_conn().
    if (const auto warm = ltx_text_cache().resident_copy(payload, device_, dtype_, lane_slot());
        text_ && warm.valid()) {
        text_ = warm.as<LtxTextEncoder>();
        text_token_ = warm.token();
        text_mu_    = warm.mutation_mu_ptr();   // guard must track the live copy
    } else if (text_) {
        unload_text();
    }
    if (!text_) {
        auto loaded = ltx_text_cache().get(
            payload, device_, dtype_, "ltx_gemma", "LTX-Gemma3",
            /*evict_priority=*/1.0, gs.path(),
            [gs, ps](LtxTextEncoder& m, torch::Device dev, c10::ScalarType dt,
                     const std::shared_ptr<const Weights>& host_w) {
                // Cold disk read + H2D of the Gemma text encoder — its own timed
                // LOAD_TEXT_ENCODER row, named by the actual file so the queue log
                // shows which encoder (nvfp4 vs fp8) this job used.
                ComponentLoadScope _ls(StageKind::LOAD_TEXT_ENCODER,
                                       gs.path().filename().string());
                m = LtxTextEncoder();
                // MASTER FIRST. host_w is the whole Gemma file at file dtype
                // (host_fn below); load() reads through a WeightSource so it is
                // the same code either way. Only when there is no master yet --
                // the very first cold load -- is the file read, and it dies at
                // the end of this call. The 2.2 GiB projection is small enough
                // to read transiently every time.
                std::shared_ptr<SafetensorsFile> gf;
                if (!host_w) gf = gs.read();
                auto pf = ps.read();
                const WeightSource gsrc = host_w ? WeightSource(*host_w) : WeightSource(*gf);
                m->load(gsrc, WeightSource(*pf), dev, dt);
            },
            /*family=*/"ltx", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{}, /*stream_total_bytes=*/0,
            // HOST MASTER for Gemma at FILE dtype -- it is packed NVFP4 and the
            // per-arch dequant-vs-packed fork happens inside load(), so the
            // master must hold the file's own bytes and let that fork run per
            // card. Same rule as the LTX DiT. The master OWNS its bytes
            // (capture_file_to_host clones), so the file dies right here.
            /*host_fn=*/[gs](torch::Device, c10::ScalarType dt) {
                auto f = gs.read();
                Weights weights("ltx:gemma", "", dt, f->home_node());
                weights.set_storage_allocator(f->storage_allocator());
                for (const auto& key : f->keys()) {
                    auto tensor = f->materialize_ready(key, ltx_host_tensor_dtype(*f, key, dt));
                    weights.retain_storage(f->storage_for(tensor.const_data_ptr()));
                    weights.insert(key, std::move(tensor));
                }
                weights.finalize();
                return weights;
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot());
        text_ = loaded.model;
        text_mu_ = loaded.mu;   // shared-copy guard (see ltx_pipeline.hpp)
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        text_token_ = loaded.token;
    }
    return text_;
}
void LtxPipeline::unload_text() { text_token_ = kNoTenant; text_ = LtxTextEncoder{nullptr}; }
bool LtxPipeline::text_loaded() const { return static_cast<bool>(text_); }

namespace {
Weights ltx_source_master(const ModelSource& source, c10::ScalarType dtype,
                          const std::string& prefix = {}) {
    const auto file = source.read();
    Weights weights("ltx:source", "", dtype, file->home_node());
    weights.set_storage_allocator(file->storage_allocator());
    for (const auto& key : file->keys()) {
        if (!prefix.empty() && !key.starts_with(prefix)) continue;
        auto tensor = file->materialize_ready(key, ltx_host_tensor_dtype(*file, key, dtype));
        weights.retain_storage(file->storage_for(tensor.const_data_ptr()));
        weights.insert(key, std::move(tensor));
    }
    weights.finalize();
    return weights;
}
}

LtxConnector& LtxPipeline::load_conn() {
    const auto source = bundle_.text_connectors;
    TORCH_CHECK(source, "LTX connector has no prepared source");
    const auto payload = payload_hash_of(source.content_tag() + ":ltx_conn");
    const auto loaded = ltx_conn_cache().get(payload, device_, dtype_, "ltx_connector", "LTX-Connector",
        0.25, source.path(),
        [source](LtxConnector& model, torch::Device device, c10::ScalarType dtype,
                 const std::shared_ptr<const Weights>& master) {
            TORCH_CHECK(master, "LTX connector requires prepared host weights");
            ComponentLoadScope load(StageKind::LOAD_CONNECTOR, "LTX-Connector");
            model = LtxConnector(LtxDiTImpl::config_from(source.header()));
            model->load(WeightSource(*master), device, dtype);
        }, "ltx", nullptr, {}, {}, 0,
        [source](torch::Device, c10::ScalarType dtype) {
            return ltx_source_master(source, dtype, "model.diffusion_model.video_embeddings_connector.");
        }, lane_slot());
    conn_ = loaded.model; conn_mu_ = loaded.mu; conn_token_ = loaded.token;
    return conn_;
}
void LtxPipeline::unload_conn() {
    conn_token_ = kNoTenant; conn_ = LtxConnector{nullptr};
    aconn_token_ = kNoTenant; aconn_ = LtxConnector{nullptr};
}
LtxConnector& LtxPipeline::load_audio_conn() {
    const auto source = bundle_.text_connectors;
    TORCH_CHECK(source, "LTX audio connector has no prepared source");
    const auto payload = payload_hash_of(source.content_tag() + ":ltx_aconn");
    const auto loaded = ltx_audio_conn_cache().get(payload, device_, dtype_, "ltx_audio_connector", "LTX-AudioConnector",
        0.25, source.path(),
        [source](LtxConnector& model, torch::Device device, c10::ScalarType dtype,
                 const std::shared_ptr<const Weights>& master) {
            TORCH_CHECK(master, "LTX audio connector requires prepared host weights");
            ComponentLoadScope load(StageKind::LOAD_CONNECTOR, "LTX-AudioConnector");
            model = LtxConnector(LtxDiTImpl::config_from(source.header()), kLtxAudioDim, true);
            model->load(WeightSource(*master), device, dtype);
        }, "ltx", nullptr, {}, {}, 0,
        [source](torch::Device, c10::ScalarType dtype) {
            return ltx_source_master(source, dtype, "model.diffusion_model.audio_embeddings_connector.");
        }, lane_slot());
    aconn_ = loaded.model; aconn_mu_ = loaded.mu; aconn_token_ = loaded.token;
    return aconn_;
}
bool LtxPipeline::conn_loaded() const { return static_cast<bool>(conn_); }

// Resident footprint of the 48 transformer blocks at their STORED dtype
// (packed NVFP4 U8, fp8, or bf16) — what load_block allocates when not
// streaming. Summed from the file header, so it reflects the real on-card cost
// whichever quantisation the checkpoint uses.
// MEASURED resident working set for the whole LTX family, from the INSTALLED
// files' real tensor shapes — not from hand-written constants.
//
// Every vram_coeff figure for this family is a number somebody wrote down once,
// and NVFP4 is exactly the case where that fails: the packed weights are
// ~4.25 bits/param, so a constant carried over from a bf16 or fp8 build is off
// by 3-4x, and the SAME file dequantises to something completely different on a
// card with no fp4 tensor cores. kLtxDitResidentBytes in particular was 10240
// MiB because someone (me) rounded a log line up.
//
// The safetensors headers are already parsed and cached, so summing the real
// byte counts costs nothing. Measured once per (arch) and memoised — the
// installed checkpoint does not change under a running daemon, and a fresh
// install goes through inventory + restart.
//
// Returns 0 if the files are not present or not yet configured, so the caller
// can fall back rather than declaring a bogus zero-footprint family.
static std::size_t ltx_block_resident_bytes(const SafetensorsFile& f);

std::size_t ltx_measured_keep_bytes(bool fp4_cores) {
    static std::mutex mu;
    static std::map<bool, std::size_t> memo;
    {
        std::lock_guard lk(mu);
        auto it = memo.find(fp4_cores);
        if (it != memo.end()) return it->second;
    }
    std::size_t total = 0;
    try {
        // DiT: the resident set is the transformer blocks plus the head/tail.
        // Summing the WHOLE file would overstate — an NVFP4 checkpoint carries
        // more than one quantisation of some tensors and the loader picks per
        // tensor, so only the blocks are a sound measured floor. The ~2% head
        // allowance is what the registry consistently records above the block
        // total (9.8 GiB blocks -> 10011 MiB resident).
        auto df = SafetensorsFile::open_header(ltx_dit_path());
        const std::size_t blocks = ltx_block_resident_bytes(*df);
        if (blocks == 0) return 0;
        total += blocks + blocks / 50;

        // Gemma: packed NVFP4 stays packed where there are fp4 tensor cores and
        // is dequantised at load where there are not. Measure the packed file
        // and scale by the ratio the existing calibrated constants encode, so
        // the arch fork keeps its measured basis instead of being re-guessed.
        auto gf = SafetensorsFile::open_header(ltx_gemma_path());
        const std::size_t gemma_packed = gf->sum_bytes_with_prefix("");
        if (gemma_packed == 0) return 0;
        total += fp4_cores
            ? gemma_packed
            : static_cast<std::size_t>(
                  static_cast<double>(gemma_packed)
                  * (static_cast<double>(vram_coeff::kLtxGemmaBytesNvfp4OnAda)
                     / static_cast<double>(vram_coeff::kLtxGemmaBytesNvfp4)));

        // VAE: loaded wholesale, so the file total IS the resident total.
        auto tf = SafetensorsFile::open_header(ltx_vae_path());
        total += tf->sum_bytes_with_prefix("");

        // Connectors live inside the DiT file under their own prefixes and are
        // loaded wholesale. Measured the same way rather than assumed. These
        // MUST be the loader's real key prefixes (ltx_dit.cpp uses the same
        // strings) — the short forms "connector."/"audio_connector." matched
        // nothing and silently contributed 0, under-counting the family keep
        // estimate by ~3.8 GiB.
        total += df->sum_bytes_with_prefix(
                     "model.diffusion_model.video_embeddings_connector.")
               + df->sum_bytes_with_prefix(
                     "model.diffusion_model.audio_embeddings_connector.");
    } catch (const std::exception& e) {
        spdlog::warn("[ltx] measured keep-estimate unavailable ({}) — falling back "
                     "to the vram_coeff constants", e.what());
        return 0;
    }
    std::lock_guard lk(mu);
    memo[fp4_cores] = total;
    spdlog::info("[ltx] MEASURED family working set (fp4_cores={}): {:.2f} GiB "
                 "— from the installed files' real shapes, not constants",
                 fp4_cores, total / 1073741824.0);
    return total;
}

static std::size_t ltx_block_resident_bytes(const SafetensorsFile& f) {
    std::size_t total = 0;
    for (const auto& k : f.keys())
        if (k.find("transformer_blocks.") != std::string::npos)
            if (auto e = f.get(k)) total += e->bytes;
    return total;
}

// Bytes of ONE transformer block — the unit the prefetch window is counted in.
//
// Needed because a STREAMING DiT is not weightless: it holds `lookahead` blocks
// resident at a time, and that window is the whole of its block-side footprint.
// Counting distinct `transformer_blocks.<N>.` indices rather than assuming a
// count keeps this honest if the architecture changes.
static std::size_t ltx_block_unit_bytes(const SafetensorsFile& f) {
    std::set<std::string> idx;
    for (const auto& k : f.keys()) {
        const auto p = k.find("transformer_blocks.");
        if (p == std::string::npos) continue;
        const auto s = p + std::strlen("transformer_blocks.");
        const auto e = k.find('.', s);
        if (e != std::string::npos) idx.insert(k.substr(s, e - s));
    }
    if (idx.empty()) return 0;
    return ltx_block_resident_bytes(f) / idx.size();
}

LtxDiT& LtxPipeline::load_dit(const GenerateParams& req) {
    const auto plan = StageResourcePlanScope::current();
    TORCH_CHECK(plan && plan->complete, "LTX DiT requires a committed execution plan");
    const auto source = bundle_.primary;
    TORCH_CHECK(source, "LTX DiT has no prepared source");
    const auto mode = plan->streamed ? "stream:" + std::to_string(plan->prefetch_depth) : "resident";
    const auto key = lora_key(req) + ":" + mode;
    if (dit_ && key != dit_lora_key_) unload_dit();
    const auto payload = payload_hash_of(source.content_tag() + ":ltx_dit" + key);
    const auto loras = req.resolved_loras;
    const auto loaded = ltx_dit_cache().get(payload, device_, dtype_, "ltx_dit", "LTX-DiT" + key,
        1.0, source.path(),
        [source, loras, streamed = plan->streamed, depth = plan->prefetch_depth](LtxDiT& model,
            torch::Device device, c10::ScalarType dtype, const std::shared_ptr<const Weights>& master) {
            TORCH_CHECK(master, "LTX DiT requires prepared host weights");
            auto config = LtxDiTImpl::config_from(WeightSource(*master));
            config.stream_blocks = streamed;
            config.prefetch_depth = depth;
            config.stream_depth = depth;
            model = LtxDiT(config);
            model->set_stream_host(master);
            {
                ComponentLoadScope load(StageKind::LOAD_DIT, source.path().filename().string());
                model->load(WeightSource(*master), source.path(), device, dtype);
            }
            for (const auto& [weights, scale] : loras) {
                ComponentLoadScope load(StageKind::APPLY_LORA, weights->label());
                model->apply_lora(WeightSource(*weights), scale, device, dtype);
            }
            if (loras.size() > 1)
                for (const auto& module : model->modules(false))
                    if (auto* linear = dynamic_cast<nn::LinearImpl*>(module.get())) linear->compact_loras();
        }, "ltx", nullptr, {}, {},
        plan->streamed ? checked_resource_add(plan->initial_h2d_bytes, plan->h2d_bytes_per_forward) : 0,
        [source](torch::Device, c10::ScalarType dtype) { return ltx_source_master(source, dtype); }, lane_slot());
    dit_ = loaded.model; dit_token_ = loaded.token; dit_mu_ = loaded.mu; dit_lora_key_ = key;
    return dit_;
}
void LtxPipeline::unload_dit() {
    dit_token_ = kNoTenant; dit_ = LtxDiT{nullptr}; dit_lora_key_.clear();
    // Drop the guard WITH the handle. Keeping a stale mutex would mean the next
    // load_dit on a different payload locks an object this pipeline no longer holds.
    dit_mu_.reset();
}
bool LtxPipeline::dit_loaded() const { return static_cast<bool>(dit_); }

LtxVideoVAE& LtxPipeline::load_tae() {
    const ModelSource source = bundle_.vae ? bundle_.vae : ModelSource(ltx_vae_path());
    const auto payload = payload_hash_of(source.content_tag() + ":ltx_vae");
    const auto loaded = ltx_vae_cache().get(payload, device_, dtype_, "ltx_tae", "LTX-VAE", 0.5,
        source.path(),
        [](LtxVideoVAE&, torch::Device, c10::ScalarType, const std::shared_ptr<const Weights>&) {
            throw std::logic_error("LTX VAE materialization requires its prepared source master");
        }, "ltx", nullptr,
        [](LtxVideoVAE& model, torch::Device, c10::ScalarType) { model = LtxVideoVAE(); },
        {}, 0, [source](torch::Device, c10::ScalarType dtype) { return ltx_vae_host_weights(source, dtype); }, lane_slot());
    tae_ = loaded.model; tae_mu_ = loaded.mu; tae_token_ = loaded.token;
    return tae_;
}
void LtxPipeline::unload_tae() { tae_token_ = kNoTenant; tae_ = LtxVideoVAE{nullptr}; }
bool LtxPipeline::tae_loaded() const { return static_cast<bool>(tae_); }

// ---- stages --------------------------------------------------------------

torch::Tensor LtxPipeline::stage_text_encode(const GenerateParams& req,
                                            const PreparedLtxText& prepared) {
    torch::NoGradGuard no_grad;
    if (prepared.source_content != bundle_.text_encoder.content_tag() ||
        prepared.negative.has_value() != ltx_cfg_enabled(req))
        throw std::logic_error("LTX text preparation does not match this stage");
    set_stage_model(bundle_.text_encoder.path().filename().string());
    struct Release { LtxPipeline& pipeline; ~Release() { pipeline.unload_text(); } } release{*this};
    auto encoder = load_text();
    const auto pin = Gpus::instance().card(device_.index()).pin(ltx_active({text_token_}));
    const SharedModuleGuard guard(text_mu_, device_, SharedModuleGuard::Mode::Shared);
    record_module_stream(*encoder, device_);
    torch::Tensor video, audio;
    {
        auto [context, hidden] = encoder->encode(prepared.positive, device_, dtype_);
        video = std::move(context);
        audio = encoder->encode_audio(hidden, dtype_);
    }
    if (prepared.negative) {
        torch::Tensor negative_video, negative_audio;
        {
            auto [context, hidden] = encoder->encode(*prepared.negative, device_, dtype_);
            negative_video = std::move(context);
            negative_audio = encoder->encode_audio(hidden, dtype_);
        }
        const auto tokens = std::max(video.size(1), negative_video.size(1));
        const auto pad = [tokens](const torch::Tensor& tensor) {
            return tensor.size(1) == tokens ? tensor
                : torch::constant_pad_nd(tensor, {0, 0, 0, tokens - tensor.size(1)}, 0.0);
        };
        video = torch::cat({pad(video), pad(negative_video)}, 0);
        audio = torch::cat({pad(audio), pad(negative_audio)}, 0);
    }
    const auto result = torch::cat({video, audio}, 2).contiguous();
    fingerprint("text_encode/ctx", result, text_token_);
    return result;
}

torch::Tensor LtxPipeline::stage_connect(const GenerateParams&, const torch::Tensor& context) {
    torch::NoGradGuard no_grad;
    TORCH_CHECK(context.device() == device_ && context.scalar_type() == dtype_,
                "LTX connector requires its declared stage input");
    set_stage_model("LTX-Connector");
    struct Release { LtxPipeline& pipeline; ~Release() { pipeline.unload_conn(); } } release{*this};
    auto video = context.narrow(2, 0, LtxTextEncoderImpl::kContextDim).contiguous();
    auto audio = context.narrow(2, LtxTextEncoderImpl::kContextDim, kLtxAudioDim).contiguous();
    auto connector = load_conn();
    auto audio_connector = load_audio_conn();
    const auto pin = Gpus::instance().card(device_.index()).pin(ltx_active({conn_token_, aconn_token_}));
    const SharedModuleGuard video_guard(conn_mu_, device_, SharedModuleGuard::Mode::Shared);
    const SharedModuleGuard audio_guard(aconn_mu_, device_, SharedModuleGuard::Mode::Shared);
    record_module_stream(*connector, device_); record_module_stream(*audio_connector, device_);
    video = connector->forward(video);
    audio = audio_connector->forward(audio);
    const auto result = torch::cat({video, audio}, 2).contiguous();
    fingerprint("connect/ctx", result, conn_token_);
    return result;
}

// comfy.utils.common_upscale(x, width, height, "bilinear", "center").
//
// Crop first, to the TARGET aspect, then scale. The crop offsets follow the
// reference exactly (round((old - old*(new_aspect/old_aspect))/2), symmetric),
// because an off-by-one here shifts the framing of every generated clip.
torch::Tensor ltx_center_crop_resize(const torch::Tensor& src, int64_t out_h, int64_t out_w) {
    const int64_t old_h = src.size(0), old_w = src.size(1);
    const double old_aspect = static_cast<double>(old_w) / static_cast<double>(old_h);
    const double new_aspect = static_cast<double>(out_w) / static_cast<double>(out_h);

    int64_t x = 0, y = 0;
    if (old_aspect > new_aspect)
        x = std::llround((old_w - old_w * (new_aspect / old_aspect)) / 2.0);
    else if (old_aspect < new_aspect)
        y = std::llround((old_h - old_h * (old_aspect / new_aspect)) / 2.0);

    auto cropped = src.narrow(0, y, old_h - y * 2).narrow(1, x, old_w - x * 2).contiguous();
    if (cropped.size(0) == out_h && cropped.size(1) == out_w) return cropped;

    // Bilinear, matching the reference's upscale_method. Not lanczos: a sharper
    // kernel leaves ringing the model reads as detail and animates.
    auto chw = cropped.permute({2, 0, 1}).unsqueeze(0).to(torch::kFloat32);
    auto out = torch::nn::functional::interpolate(
        chw, torch::nn::functional::InterpolateFuncOptions()
                 .size(std::vector<int64_t>{out_h, out_w})
                 .mode(torch::kBilinear)
                 .align_corners(false));
    return out.squeeze(0).clamp(0, 255).round().to(torch::kUInt8)
              .permute({1, 2, 0}).contiguous();
}

torch::Tensor LtxPipeline::prepare_image(const GenerateParams& req, const Geometry& geo,
                                         c10::ScalarType dtype) {
    torch::NoGradGuard no_grad;
    if (req.init_image.empty()) throw std::logic_error("LTX image preparation has no source image");
    auto image = to_rgb_hwc(decode_image_bytes(req.init_image, false));
    image = ltx_center_crop_resize(image, geo.height, geo.width);
    if (image.size(0) != geo.blh * LtxVideoVAEImpl::kSpatialScale ||
        image.size(1) != geo.blw * LtxVideoVAEImpl::kSpatialScale)
        image = lanczos_resize_u8(image, geo.blh * LtxVideoVAEImpl::kSpatialScale,
                                 geo.blw * LtxVideoVAEImpl::kSpatialScale);
    return image.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f)
                .to(dtype).unsqueeze(0).unsqueeze(0).contiguous();
}

torch::Tensor LtxPipeline::stage_image_encode(const GenerateParams&, const Geometry& geo,
                                              const torch::Tensor& image) {
    torch::NoGradGuard no_grad;
    if (image.device() != device_ || image.scalar_type() != dtype_ ||
        image.sizes() != torch::IntArrayRef({1, 1, 3, geo.blh * 32, geo.blw * 32}))
        throw std::logic_error("LTX image encode requires its prepared stage input");
    set_stage_model(ltx_vae_path().filename().string());
    struct Release { LtxPipeline& pipeline; ~Release() { pipeline.unload_tae(); } } release{*this};
    auto vae = load_tae();
    const auto pin = Gpus::instance().card(device_.index()).pin(ltx_active({tae_token_}));
    const SharedModuleGuard guard(tae_mu_, device_, SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, device_);
    auto guide = vae->encode(image).narrow(1, 0, 1).contiguous().flatten();
    fingerprint("image_encode/guide", guide, tae_token_);
    return guide;
}

namespace {
torch::Tensor ltx_guidance_std_ratio(const torch::Tensor& conditional, const torch::Tensor& predicted) {
    const auto standard_deviation = [](const torch::Tensor& input) {
        auto dense = input.contiguous();
        const auto mean = reduce_fp32(dense, -1, Fp32Reduction::Mean);
        auto centered = dense - mean;
        centered.square_();
        return (reduce_fp32(centered, -1, Fp32Reduction::Sum) /
            static_cast<double>(std::max<std::int64_t>(1, input.numel() - 1))).sqrt();
    };
    const auto predicted_std = standard_deviation(predicted);
    const auto conditional_std = standard_deviation(conditional);
    return torch::where(predicted_std > 0.0, conditional_std / predicted_std,
                         torch::ones_like(predicted_std));
}
}

torch::Tensor LtxPipeline::sample_dit(const GenerateParams& req, const Geometry& geo,
    const torch::Tensor& ctx, const torch::Tensor& cond, LtxDiT& dit,
    torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard no_grad;
    const int64_t C = LtxVideoVAEImpl::kLatentChannels;
    const int64_t n_base = geo.lt > 0 ? geo.blh * geo.blw : 0;

    // Unpack the guide (see stage_image_encode). Half-res base only — the full-res
    // half was never applied by this sampler, so it is no longer produced.
    torch::Tensor g_base;
    if (cond.defined() && cond.numel() > 0) {
        const int64_t nb = C * n_base;
        TORCH_CHECK(cond.numel() == nb, "ltx: packed guide size mismatch");
        g_base = cond.narrow(0, 0, nb).view({1, 1, C, geo.blh, geo.blw})
                     .permute({0, 1, 3, 4, 2}).reshape({1, n_base, C}).to(torch::kFloat32);
    }

    int64_t seed = req.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}()) & 0x7fffffff;
    // The SHARED helper, as SDXL, Z-Image and Flux2 all use. LTX had hand-rolled
    // the same two lines minus the one thing that matters: make_job_generator
    // holds gen.mutex() across set_current_seed. Seeding a CUDA generator
    // unlocked races the lazy initialisation of its philox state, and with
    // parallel_stages > 1 there is a second runner thread on this device doing
    // exactly the same thing at the same time.
    auto gen = foxburrow::make_job_generator(device, static_cast<uint64_t>(seed));

    auto packed = ctx.to(device).to(dtype);
    auto c  = packed.narrow(2, 0, LtxTextEncoderImpl::kContextDim).contiguous();
    auto ac = packed.narrow(2, LtxTextEncoderImpl::kContextDim, kLtxAudioDim).contiguous();
    // Two context rows means stage_text_encode built a negative branch for us.
    const bool  do_cfg    = (c.size(0) > 1);
    const double cfg_scale = static_cast<double>(req.cfg_scale);
    torch::Tensor latent;

    // Single pass at the target resolution.
    {
        // Variation seed via the shared helper, as every other family does.
        // subseed/subseed_strength are parsed with no family gate, so they
        // reach LTX regardless and a bare randn dropped them silently. At
        // strength 0 this is the same single randn off `gen`. Only the VIDEO
        // latent is blended: the audio latents below are denoised alongside and
        // then discarded, so a variation on them would change nothing visible.
        auto x5 = foxburrow::build_init_noise_for(
            gen, req.subseed, req.subseed_strength,
            {1, geo.lt, C, geo.blh, geo.blw}, device);
        auto tok = ltx_patchify(x5.to(dtype));
        auto x = tok.tokens.to(torch::kFloat32);

        // Audio latents are denoised alongside the video and then thrown away.
        // This model is an AV transformer: every block feeds an audio-to-video
        // cross-attention residual into the video stream, and running it with a
        // dead audio input costs the video its per-frame temporal anchor —
        // which is what made subjects twitch in place instead of moving.
        auto ax = torch::randn({1, LtxAudioGeom::num_latents(geo.frames, geo.fps),
                                LtxAudioGeom::kFeatures}, gen,
                               torch::TensorOptions().device(device).dtype(torch::kFloat32));

        const double gm = 1.0 - kGuideStrength;

        const bool use_ltxv = ltx_scheduler_is_ltxv(req.scheduler);
        spdlog::info("[ltx] schedule: {} ({} steps, scheduler='{}')",
                     use_ltxv ? "ltxv-formula" : "distilled-manual",
                     req.steps, req.scheduler);
        // Ladder parameters come from [ltx] now rather than being hardcoded to
        // the distilled checkpoint's values -- the Sulphur-2 dev model wants
        // base_shift 0.8 / max_shift 2.72 / terminal 0.0 against the distill's
        // 0.95 / 2.05 / 0.1, and using one set for the other is a real quality
        // change, not a rounding difference. See config.hpp.
        const auto& lt = runtime_tuning();
        const auto sig = ltx_sigmas(req.steps, geo.base_tokens(),
                                    lt.ltx_sched_base_shift, lt.ltx_sched_max_shift,
                                    lt.ltx_sched_stretch, lt.ltx_sched_terminal,
                                    /*manual_8step_ladder=*/!use_ltxv);
        {
            std::string lad;
            for (double v : sig) {
                if (!lad.empty()) lad += ", ";
                char b[16]; std::snprintf(b, sizeof(b), "%.4f", v); lad += b;
            }
            spdlog::info("[ltx] ladder base_shift={} max_shift={} terminal={} "
                         "stretch={} -> [{}]",
                         lt.ltx_sched_base_shift, lt.ltx_sched_max_shift,
                         lt.ltx_sched_terminal, lt.ltx_sched_stretch, lad);
        }
        // First-Block-Cache — NON-DISTILLED schedule only. The distilled 8-step
        // ladder is below the warmup+final rails and every step changes a lot,
        // so a cache there is pure overhead; the dev schedule (24 steps × cfg)
        // is the regime step-skipping was built for. The DiT's joint AV forward
        // consumes this via current_fbcache(); batched CFG means one branch.
        // (named fbcache_, not fb — `fb` is the allocator namespace.)
        foxburrow::FBCache fbcache_;
        fbcache_.active           = runtime_tuning().ltx_fbcache && req.steps > 12;
        fbcache_.threshold        = static_cast<float>(runtime_tuning().ltx_fbcache_threshold);
        fbcache_.warmup_steps     = runtime_tuning().ltx_fbcache_warmup;
        fbcache_.max_consec_skips = runtime_tuning().ltx_fbcache_max_consec_skips;
        fbcache_.taylor_order     = runtime_tuning().ltx_fbcache_taylor_order;
        fbcache_.total_steps      = req.steps;
        foxburrow::FBCacheScope _fbscope(&fbcache_);

        for (int i = 0; i < req.steps; ++i) {
            // Per-step progress AND the cancellation poll (report_step does both
            // -- see progress.cpp). Without this a cancelled LTX job kept its GPU
            // lane until every step finished.
            if (!device.is_meta()) report_step(i, req.steps);
            fbcache_.step = i;
            const double s_i = sig[static_cast<std::size_t>(i)], s_n = sig[static_cast<std::size_t>(i) + 1];
            // Guide blends into the model INPUT and back onto the denoised
            // OUTPUT; the running x stays unmasked (KSamplerX0Inpaint).
            auto x_in = x;
            if (g_base.defined()) {
                x_in = x.clone();
                x_in.narrow(1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
            }
            // [ltx] audio = false runs the video-only forward, for isolating
            // whether the audio stream is what destabilises long clips.
            if (!ltx_audio_enabled()) {
                // CFG batches exactly as the AV branch does (row 0 cond, row 1
                // uncond); the unbatched form threw a shape error in cross-attention
                // on any CFG job and would have dropped guidance otherwise.
                auto xb0 = do_cfg ? torch::cat({x_in, x_in}, 0) : x_in;
                auto v0 = dit->forward(xb0.to(dtype), c, s_i, tok.pos,
                                       static_cast<double>(geo.fps),
                                       g_base.defined() ? n_base : 0,
                                       (1.0 - kGuideStrength) * s_i).to(torch::kFloat32);
                if (do_cfg) {
                    auto v_c = v0.narrow(0, 0, 1), v_u = v0.narrow(0, 1, 1);
                    auto pred0 = v_u + (v_c - v_u) * cfg_scale;
                    if (kGuideRescale != 0.0) {   // the same std-matching rescale the AV branch applies
                        const auto f0 = ltx_guidance_std_ratio(v_c, pred0);
                        pred0 = pred0 * (kGuideRescale * f0 + (1.0 - kGuideRescale));
                    }
                    v0 = pred0;
                }
                auto den0 = x_in - v0 * s_i;
                if (g_base.defined())
                    den0.narrow(1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
                if (s_n <= 0.0) { x = den0; }
                else {
                    const auto a0 = ltx_ancestral_step(s_i, s_n, ltx_eta_for(req));
                    auto d0 = (x - den0 * a0.alpha_s) / s_i;
                    x = den0 * a0.alpha_t + d0 * a0.sigma_down;
                    if (a0.sigma_up > 0.0) x = x + torch::randn_like(x, gen) * (a0.alpha_t * a0.sigma_up);
                }
                continue;
            }
            // One batched forward covering both branches when CFG is on.
            auto xb  = do_cfg ? torch::cat({x_in, x_in}, 0) : x_in;
            auto axb = do_cfg ? torch::cat({ax, ax}, 0)     : ax;
            auto r = dit->forward_av_graphed(xb.to(dtype), axb.to(dtype), c, ac, s_i, tok.pos,
                                             static_cast<double>(geo.fps),
                                             g_base.defined() ? n_base : 0,
                                             (1.0 - kGuideStrength) * s_i);
            auto v = r.first.to(torch::kFloat32);
            if (do_cfg) {
                // Row 0 conditioned, row 1 unconditioned.
                // MultiModalGuider.calculate (ltx_core/components/guiders.py):
                //   pred = cond + (cfg-1)*(cond-uncond) ... which is exactly
                //   uncond + cfg*(cond-uncond).
                auto v_c = v.narrow(0, 0, 1).to(torch::kFloat32);
                auto v_u = v.narrow(0, 1, 1).to(torch::kFloat32);
                auto pred = v_u + (v_c - v_u) * cfg_scale;
                // ...followed by the guidance RESCALE, which is not optional in
                // the reference: it pulls the guided prediction's std back toward
                // the conditioned one, blended by rescale_scale. Guidance at
                // cfg 3 without it over-contrasts and stiffens motion.
                if (kGuideRescale != 0.0) {
                    const auto f = ltx_guidance_std_ratio(v_c, pred);
                    pred = pred * (kGuideRescale * f + (1.0 - kGuideRescale));
                }
                v = pred;
            }
            {
                auto av_out = r.second.to(torch::kFloat32);
                if (do_cfg) {
                    auto a_c = av_out.narrow(0, 0, 1), a_u = av_out.narrow(0, 1, 1);
                    av_out = a_u + (a_c - a_u) * cfg_scale;
                }
                auto a_den = ax - av_out * s_i;
                if (s_n <= 0.0) ax = a_den;
                else {
                    const auto aa = ltx_ancestral_step(s_i, s_n, ltx_eta_for(req));
                    auto ad = (ax - a_den * aa.alpha_s) / s_i;
                    ax = a_den * aa.alpha_t + ad * aa.sigma_down;
                }
            }
            auto den = x_in - v * s_i;
            if (g_base.defined())
                den.narrow(1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
            if (s_n <= 0.0) { x = den; }
            else {
                const auto a = ltx_ancestral_step(s_i, s_n, ltx_eta_for(req));
                auto d = (x - den * a.alpha_s) / s_i;
                x = den * a.alpha_t + d * a.sigma_down;
                if (a.sigma_up > 0.0) x = x + torch::randn_like(x, gen) * (a.alpha_t * a.sigma_up);
            }
        }
        if (fbcache_.active)
            spdlog::info("[ltx] fbcache: skipped {}/{} steps ({}% of the stack avoided)",
                         fbcache_.skipped, req.steps,
                         req.steps > 0 ? fbcache_.skipped * 100 / req.steps : 0);
        latent = ltx_unpatchify(x.to(dtype), geo.lt, geo.blh, geo.blw);
    }

    return latent;
}

torch::Tensor LtxPipeline::stage_dit_sample(const GenerateParams& req, const Geometry& geo,
    const torch::Tensor& ctx, const torch::Tensor& cond) {
    torch::NoGradGuard no_grad;
    struct Release { LtxPipeline& pipeline; ~Release() { pipeline.unload_dit(); } } release{*this};
    auto dit = load_dit(req);
    const auto pin = Gpus::instance().card(device_.index()).pin(ltx_active({dit_token_}));
    const SharedModuleGuard guard(dit_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*dit, device_);
    auto latent = sample_dit(req, geo, ctx, cond, dit, device_, dtype_);
    fingerprint("dit_sample/latent", latent, dit_token_);
    return latent;
}

torch::Tensor LtxPipeline::stage_vae_decode(const GenerateParams&, const Geometry&, const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete || latent.device() != device_)
        throw std::logic_error("LTX decode requires its committed plan and placed latent");
    set_stage_model(ltx_vae_path().filename().string());
    struct Release { LtxPipeline& pipe; ~Release() { pipe.unload_tae(); } } release{*this};
    auto vae = load_tae();
    const auto hold = Gpus::instance().card(device_.index()).pin(ltx_active({tae_token_}));
    const SharedModuleGuard access(tae_mu_, device_, SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, device_);
    if (plan->tiled()) set_stage_kind(StageKind::VAE_DECODE_TILED);
    auto pixels = plan->tiled() ? vae->decode_tiled(latent, plan->tile_width) : vae->decode(latent);
    pixels = pixels.squeeze(0).clamp(0.0f, 1.0f).contiguous();
    fingerprint("vae_decode/pixels", pixels, tae_token_);
    return pixels;
}

std::vector<std::uint8_t> LtxPipeline::stage_encode_video(const GenerateParams& req,
                                                          const Geometry& geo,
                                                          const torch::Tensor& clip) {
    VideoEncodeParams vp;
    vp.width   = geo.width;
    vp.height  = geo.height;
    vp.fps_num = geo.fps;
    // req.video_cq, not a hardcoded 23. The HTTP layer parses and
    // range-validates this and Wan honours it, so LTX was silently discarding a
    // parameter the caller had every reason to believe applied — the same
    // shape of silent drop as Anima's variation seed.
    vp.cq      = req.video_cq;
    VideoEncoderSession enc(vp, device_.index());
    enc.submit(clip.to(device_));
    auto out = enc.finish();

    // Job's over — hand the caching allocator's freed blocks (the decode's large
    // pixel/activation buffers) back to the driver so the card doesn't ratchet
    // toward full across successive gens. WSL2 otherwise keeps that VRAM reserved
    // and, once near-full, silently spills new allocations to system RAM (sysmem
    // fallback), which pages the DiT weights over PCIe and slows the sample loop
    // gen-over-gen. Resident (tracked) models are untouched — only unused cached
    // blocks are released. Cheap next to a ~25 s video gen.
    release_free_vram();
    return out;
}

}  // namespace foxburrow
