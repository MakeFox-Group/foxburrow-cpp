#include "foxburrow/weights.hpp"
#include "foxburrow/ltx_host_weights.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/fp8_quant.hpp"
#include <climits>
#include "foxburrow/residency.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/ltx_latent_upsampler.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/reduction_plan.hpp"

#include "foxburrow/progress.hpp"   // report_step: per-step progress + cancel poll
#include "foxburrow/fbcache.hpp"    // First-Block-Cache (dev schedule only)
#include "foxburrow/noise_blend.hpp"   // build_init_noise_for (variation seed)

#include "foxburrow/video_encoder.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/nvfp4_native.hpp"   // has_nvfp4_tensorcores — packed-vs-dequant residency
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / LoraBakeScope — per-component LOAD_* timing rows
#include "foxburrow/runtime_tuning.hpp"   // [ltx] scheduler ladder parameters
#include "foxburrow/module_load.hpp"   // stream_component -- the one fit decision

#include <unordered_set>
#include "foxburrow/component_model.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/image_preparation.hpp"
#include "foxburrow/host_tensor_allocation.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/Parallel.h>
#include "foxburrow/cpu_preparation_scope.hpp"
#include "foxburrow/versioned_file_cache.hpp"
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <spdlog/spdlog.h>

#include <cstring>
#include <filesystem>
#include <fstream>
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
//
// ONE STAGE OR TWO. Up to a 960 long edge the distilled model samples the
// video directly (Lightricks' single-stage workflow). Above that, to a 1920
// long edge, it is sampled at half the width and height, its latent is doubled
// by the spatial upsampler and three more steps finish it at full size
// (Lightricks' two-stage blueprint): a quarter of the tokens for the eight
// steps that decide the motion. A request may ask for either (`passes`); a
// two-stage size is a multiple of 64 on both axes so that half of it is still
// a multiple of 32.
bool ltx_two_stage(int width, int height, int passes) {
    return passes == 2 || (passes == 0 && std::max(width, height) > kLtxOneStageSide);
}

void ltx_native_geometry(int& width, int& height, int passes) {
    const bool two_stage = ltx_two_stage(width, height, passes);
    const int kMaxSide = two_stage || passes == 1 ? kLtxMaxSide : kLtxOneStageSide;
    const int multiple = two_stage ? 64 : 32;
    if (width <= 0 || height <= 0) { width = 960; height = 544; return; }

    const int w0 = width, h0 = height;
    double scale = 1.0;
    const int big = std::max(width, height);
    if (big > kMaxSide) scale = static_cast<double>(kMaxSide) / static_cast<double>(big);

    // A size inside the cap that is not on the grid (854x480, 1280x720,
    // 1920x1080) is sampled at the next size UP that is, and the decoded frames
    // are cropped to what was asked for (Geometry::out_width / out_height). A
    // size scaled down to the cap goes to the nearest grid size.
    auto snap = [multiple, scaled = scale != 1.0](double v) {
        const double steps = v / multiple;
        return std::max(multiple, static_cast<int>(scaled ? std::lround(steps) : std::ceil(steps)) * multiple);
    };
    width  = snap(width  * scale);
    height = snap(height * scale);
    // Rounding can nudge the long edge past the cap; step it back rather than
    // hand the fit gate something it will refuse.
    while (std::max(width, height) > kMaxSide) {
        if (width >= height) width  = std::max(multiple, width  - multiple);
        else                 height = std::max(multiple, height - multiple);
    }

    if (w0 != width || h0 != height)
        spdlog::info("[ltx] {}x{} -> {}x{} (source aspect kept, /{}, long edge <= {})",
                     w0, h0, width, height, multiple, kMaxSide);
}

void ltx_snap_geometry(int& width, int& height, int& frames, int passes) {
    const int multiple = ltx_two_stage(width, height, passes) ? 64 : 32;
    ltx_native_geometry(width, height, passes);
    const int w0 = width, h0 = height, f0 = frames;

    // /32: the TAE folds 4x by pixel-unshuffle and 8x more through three stride-2
    // stages. This is NOT the same rule as Wan's despite the same number.
    auto snap32 = [multiple](int v) { return std::max(multiple, (v / multiple) * multiple); };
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
    const auto B = fb::dim(latent, 0), T = fb::dim(latent, 1), C = fb::dim(latent, 2),
               h = fb::dim(latent, 3), w = fb::dim(latent, 4);
    const auto L = T * h * w;

    // LTX's patch size is 1 in every axis — the 4x pixel patching already happened
    // inside the TAE — so this is a reshape, not a fold. Token order is
    // t-major, then h, then w, which is what the position grid below must match.
    auto tok = fb::reshape(latent.permute({0, 1, 3, 4, 2}), {B, L, C}).contiguous();

    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(latent.device());
    const auto axis = [&](const plan::Dim& n, const plan::Shape& at) {
        return fb::reshape(fb::expand(fb::view(fb::arange(n, opt), at), {T, h, w}), {L});
    };
    auto ti = axis(T, {T, 1, 1});
    auto hi = axis(h, {1, h, 1});
    auto wi = axis(w, {1, 1, w});
    return {tok, torch::stack({ti, hi, wi}, 0)};
}

torch::Tensor ltx_unpatchify(const torch::Tensor& tokens, const plan::Dim& T, const plan::Dim& h, const plan::Dim& w) {
    TORCH_CHECK(tokens.dim() == 3, "ltx_unpatchify expects [B,L,C]");
    const auto B = fb::dim(tokens, 0), C = fb::dim(tokens, 2);
    TORCH_CHECK(fb::dim(tokens, 1) == T * h * w, "ltx_unpatchify: tokens ", fb::sizes_text(tokens),
                " are not T*h*w");
    return fb::view(tokens, {B, T, h, w, C}).permute({0, 1, 4, 2, 3}).contiguous();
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
}  // namespace
double ltx_eta_for(const GenerateParams& req) {
    if (!req.sampler.empty()
        && req.sampler.find("ancestral") == std::string::npos)
        return 0.0;
    return ltx_eta();
}
namespace {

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
    const bool two_stage = ltx_two_stage(req.width, req.height, req.passes);
    ltx_snap_geometry(g.width, g.height, g.frames, req.passes);
    // The video is cropped to the requested size when that is inside the
    // sampled frame (even numbers: the encoder's rule).
    g.out_width  = req.width  >= 2 && req.width  <= g.width  ? req.width  / 2 * 2 : g.width;
    g.out_height = req.height >= 2 && req.height <= g.height ? req.height / 2 * 2 : g.height;
    g.lt = ltx_latent_frames(g.frames);
    g.lh = g.height / LtxTinyAEImpl::kSpatialScale;
    g.lw = g.width  / LtxTinyAEImpl::kSpatialScale;
    g.fps = req.fps > 0 ? req.fps : 25;
    // ONE STAGE: Lightricks' single-stage distilled workflow
    // (LTX-2.3_T2V_I2V_Single_Stage_Distilled_Full) generates directly at the
    // target resolution — EmptyLTXVLatentVideo 960x544x121 — with no latent
    // upsampler and no refinement pass. TWO: the base pass runs at half the
    // latent height and width (see ltx_two_stage).
    g.blh = two_stage ? g.lh / 2 : g.lh;
    g.blw = two_stage ? g.lw / 2 : g.lw;
    return g;
}

std::vector<double> LtxPipeline::stage_sigmas(const GenerateParams& req, const Geometry& geo, bool refining) {
    if (refining) return ltx_refine_sigmas();
    // Ladder parameters come from [ltx] now rather than being hardcoded to
    // the distilled checkpoint's values -- the Sulphur-2 dev model wants
    // base_shift 0.8 / max_shift 2.72 / terminal 0.0 against the distill's
    // 0.95 / 2.05 / 0.1, and using one set for the other is a real quality
    // change, not a rounding difference. See config.hpp.
    const auto& lt = runtime_tuning();
    return ltx_sigmas(req.steps, geo.base_tokens(), lt.ltx_sched_base_shift, lt.ltx_sched_max_shift,
                      lt.ltx_sched_stretch, lt.ltx_sched_terminal,
                      /*manual_8step_ladder=*/!ltx_scheduler_is_ltxv(req.scheduler));
}

LtxPipeline::LatentDims LtxPipeline::LatentDims::of(const Geometry& geo) {
    return {geo.lt, geo.lh, geo.lw, geo.blh, geo.blw, LtxAudioGeom::num_latents(geo.frames, geo.fps)};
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
    if (!tensor.defined() || fb::numel(tensor) == 0)
        throw std::runtime_error(std::string("LTX stage produced no tensor: ") + stage);
    auto flag = torch::full({1}, INT_MAX, tensor.options().dtype(torch::kInt32));
    fp8::nan_flag_first(tensor, 0, flag);
    if (transfer_prepared_scalar<int>(flag) != INT_MAX)
        throw std::runtime_error(std::string("LTX stage produced non-finite values: ") + stage);
    spdlog::info("[ltx-output] lane={} stage={} shape={} token={}", lane_slot(), stage, fb::sizes_text(tensor), token);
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
        [](LtxVideoVAE& model, torch::Device, c10::ScalarType) {
            ShapeModuleConstructionScope shape;
            model = LtxVideoVAE();
        },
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
    BlockPrefetcher projections(device_, dtype_);
    std::optional<LtxPromptTensors> negative;
    if (prepared.negative) negative = LtxPromptTensors::of(*prepared.negative);
    const auto result = encoder->encode_context(LtxPromptTensors::of(prepared.positive), negative ? &*negative : nullptr,
                                                device_, dtype_, &projections);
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
    // (the host picture's sizes, before any stage: plain numbers)
    const auto src_sizes = fb::weight_sizes(src);
    const int64_t old_h = src_sizes.at(0), old_w = src_sizes.at(1);
    const double old_aspect = static_cast<double>(old_w) / static_cast<double>(old_h);
    const double new_aspect = static_cast<double>(out_w) / static_cast<double>(out_h);

    int64_t x = 0, y = 0;
    if (old_aspect > new_aspect)
        x = std::llround((old_w - old_w * (new_aspect / old_aspect)) / 2.0);
    else if (old_aspect < new_aspect)
        y = std::llround((old_h - old_h * (old_aspect / new_aspect)) / 2.0);

    auto cropped = src.narrow(0, y, old_h - y * 2).narrow(1, x, old_w - x * 2).contiguous();
    if (const auto sizes = fb::weight_sizes(cropped); sizes.at(0) == out_h && sizes.at(1) == out_w) return cropped;

    // Bilinear, matching the reference's upscale_method. Not lanczos: a sharper
    // kernel leaves ringing the model reads as detail and animates.
    auto chw = cropped.permute({2, 0, 1}).unsqueeze(0).to(torch::kFloat32);
    auto out = fb::interpolate(chw, {out_h, out_w}, "bilinear");
    return out.squeeze(0).clamp(0, 255).round().to(torch::kUInt8)
              .permute({1, 2, 0}).contiguous();
}

namespace {
ContentKey ltx_image_key(const GenerateParams& req, const LtxImagePreparationPlan& plan) {
    ContentDigest digest;
    digest.field("ltx-image-prepare-v1");
    digest.field(std::string_view(reinterpret_cast<const char*>(req.init_image.data()), req.init_image.size()));
    digest.integer(plan.height); digest.integer(plan.width);
    digest.integer(plan.final_height); digest.integer(plan.final_width); digest.integer(static_cast<int>(plan.dtype));
    return {ModelRef{ModelFamily::LTX, ModelSubkind::LtxTae, "LTX prepared image"}, payload_hash_of(digest.finish())};
}
torch::Tensor ltx_prepare_pixels(torch::Tensor decoded, const LtxImagePreparationPlan& plan,
    ImagePreparationGraph& graph) {
    auto image = to_rgb_hwc(std::move(decoded));
    image = ltx_center_crop_resize(image, plan.height, plan.width);
    if (const auto sizes = fb::weight_sizes(image);   // (the host picture's)
        sizes.at(0) != plan.final_height || sizes.at(1) != plan.final_width) {
        image = graph.resize(image, plan.final_height, plan.final_width);
    }
    auto normalized = image.permute({2, 0, 1}).to(torch::kFloat32);
    // Explicit same-device scalar storage participates in both the Meta trace
    // and physical claim; a wrapped host Scalar would be invisible to Meta.
    const auto denominator = torch::full({}, 255.0f, normalized.options());
    normalized.div_(denominator);
    return normalized.to(plan.dtype).unsqueeze(0).unsqueeze(0).contiguous();
}
class LtxPreparedImageModel final : public HostOnlyModel {
public:
    LtxPreparedImageModel(ContentKey key, std::shared_ptr<const PreparedLtxImage> value)
        : HostOnlyModel(std::move(key)), image(std::move(value)) {}
    std::size_t host_bytes() const noexcept override { return image->storage->capacity(); }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const override {
        visit(image->storage.get(), image->storage->capacity(), image->storage->accounting_owner());
    }
    const std::shared_ptr<const PreparedLtxImage> image;
};
}
LtxImagePreparationPlan LtxPipeline::plan_image(const GenerateParams& req, const Geometry& geo,
                                               c10::ScalarType dtype) {
    if (fb::ExecutionScope::current()) throw std::logic_error("image planning cannot occupy a GPU lane");
    torch::NoGradGuard no_grad;
    CpuPreparationThreadScope local_tensor_work;
    if (req.init_image.empty()) throw std::logic_error("LTX image preparation has no source image");
    LtxImagePreparationPlan plan;
    plan.decode = plan_image_decode(req.init_image.data(), req.init_image.size());
    plan.height = geo.height; plan.width = geo.width;
    // The picture is prepared at the full size; a two-stage request's
    // half-size guide is made from it on the card (ltx_encode_guide).
    plan.final_height = geo.lh * LtxVideoVAEImpl::kSpatialScale;
    plan.final_width = geo.lw * LtxVideoVAEImpl::kSpatialScale;
    plan.dtype = dtype; plan.key = ltx_image_key(req, plan);
    MetaAllocationTraceScope trace(256);
    ImagePreparationGraph graph(trace);
    const auto decoded = graph.decode(req.init_image, plan.decode);
    auto output = ltx_prepare_pixels(decoded, plan, graph);
    plan.destination_bytes = HostWeightSlab::aligned_bytes(fb::weight_bytes(output));
    plan.peak_bytes = graph.peak_bytes();
    return plan;
}
std::shared_ptr<const PreparedLtxImage> LtxPipeline::prepare_image(
    const GenerateParams& req, const LtxImagePreparationPlan& plan) {
    if (fb::ExecutionScope::current()) throw std::logic_error("image preparation cannot occupy a GPU lane");
    if (ltx_image_key(req, plan) != plan.key) throw std::logic_error("LTX image changed after preparation planning");
    torch::NoGradGuard no_grad;
    // The admitted tensor allocator is local to this CPU preparation lane.
    // Keep ATen scratch allocation on that lane; independent image stages can
    // still run concurrently without changing global intra-op settings.
    CpuPreparationThreadScope local_tensor_work;
    auto& pool = ModelCache::system().pool_for(plan.key.type());
    const auto base = pool.get_or_prepare(plan.key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        // Per-allocation claims split the already admitted outer promise;
        // scratch releases return its reusable credit before the next phase.
        ModelPool::Transaction transaction(pool, plan.peak_bytes);
        preparation.reserve(0);
        const auto allocate = pool.storage_allocator(plan.key);
        HostTensorAllocationScope tensors(allocate, plan.peak_bytes);
        ImagePreparationGraph graph(allocate);
        const auto decoded = graph.decode(req.init_image, plan.decode);
        auto image = std::make_shared<PreparedLtxImage>();
        image->pixels = ltx_prepare_pixels(decoded, plan, graph);
        image->storage = host_tensor_storage(image->pixels);
        if (!image->storage || image->storage->capacity() != plan.destination_bytes)
            throw std::logic_error("LTX image output lost its funded tensor storage");
        return std::make_shared<LtxPreparedImageModel>(plan.key, std::move(image));
    });
    const auto model = std::dynamic_pointer_cast<LtxPreparedImageModel>(base);
    if (!model) throw std::logic_error("LTX image preparation key returned a different model type");
    return std::shared_ptr<const PreparedLtxImage>(model, model->image.get());
}

torch::Tensor LtxPipeline::stage_image_encode(const GenerateParams&, const Geometry& geo,
                                              const torch::Tensor& image) {
    torch::NoGradGuard no_grad;
    // (a missing preparation is the caller's, never a card fault: a plain exception, which a withdrawn job's
    // runner takes as its cancel, where a c10::Error is read as the card's. The sizes as traced: the check
    // decides nothing a plan reads, so it records no guard.)
    if (image.device() != device_ || image.scalar_type() != dtype_ ||
        plan::traced_values(fb::shape(image)) != std::vector<std::int64_t>{1, 1, 3, geo.lh * 32, geo.lw * 32})
        throw std::logic_error("LTX image encode requires its prepared stage input");
    set_stage_model(ltx_vae_path().filename().string());
    struct Release { LtxPipeline& pipeline; ~Release() { pipeline.unload_tae(); } } release{*this};
    auto vae = load_tae();
    const auto pin = Gpus::instance().card(device_.index()).pin(ltx_active({tae_token_}));
    const SharedModuleGuard guard(tae_mu_, device_, SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, device_);
    auto guide = ltx_encode_guide(*vae, image, geo.two_stage());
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
            plan::max(plan::Dim(1), fb::numel(input) - plan::Dim(1)).scalar().as_double()).sqrt();
    };
    const auto predicted_std = standard_deviation(predicted);
    const auto conditional_std = standard_deviation(conditional);
    return torch::where(predicted_std > 0.0, conditional_std / predicted_std,
                         torch::ones_like(predicted_std));
}
}

namespace {
// The video VAE's two rows of per-channel latent statistics (mean-of-means,
// std-of-means), fp32 on the host. Read straight from the file, 256 numbers:
// the denoise stage that needs them does not hold the VAE's prepared host copy
// (its own stages do), and a first two-stage job after a start found none
// ("model source reached execution before host preparation"). One read per
// file version.
struct LtxLatentStatistics { torch::Tensor mean, std; };
LtxLatentStatistics read_ltx_latent_statistics(const std::filesystem::path& path) {
    const auto header = SafetensorsFile::open_header(path);
    std::ifstream file(path, std::ios::binary);
    std::uint64_t header_bytes = 0;
    file.read(reinterpret_cast<char*>(&header_bytes), sizeof header_bytes);
    const auto row = [&](const std::string& key) {
        const auto entry = header->get(key);
        if (!entry || entry->bytes == 0)
            throw std::runtime_error("ltx: " + path.string() + " has no '" + key + "' for the two-stage path");
        const auto dtype = safetensors_dtype_to_torch(entry->dtype);
        auto raw = torch::empty({static_cast<int64_t>(entry->bytes / c10::elementSize(dtype))}, dtype);
        file.seekg(static_cast<std::streamoff>(sizeof header_bytes + header_bytes + entry->data_offset));
        file.read(static_cast<char*>(raw.data_ptr()), static_cast<std::streamsize>(entry->bytes));
        if (!file) throw std::runtime_error("ltx: short read of '" + key + "' in " + path.string());
        auto value = raw.to(torch::kFloat32);
        if (fb::weight_numel(value) != LtxVideoVAEImpl::kLatentChannels)
            throw std::runtime_error("ltx: '" + key + "' in " + path.string() + " is not one value per latent channel");
        return value;
    };
    LtxLatentStatistics statistics;
    statistics.mean = row("per_channel_statistics.mean-of-means");
    statistics.std = row("per_channel_statistics.std-of-means");
    return statistics;
}
std::pair<torch::Tensor, torch::Tensor> ltx_latent_statistics(const std::filesystem::path& path) {
    static VersionedFileCache<LtxLatentStatistics> cache;
    std::error_code error;
    const auto statistics = cache.get(path, [](const std::filesystem::path& file) {
        auto read = std::make_shared<const LtxLatentStatistics>(read_ltx_latent_statistics(file));
        const auto bytes = fb::weight_bytes(read->mean) + fb::weight_bytes(read->std);
        return VersionedFileCache<LtxLatentStatistics>::Loaded{std::move(read), bytes};
    }, &error);
    if (!statistics) throw std::runtime_error("ltx: cannot read " + path.string() + " (" + error.message() + ")");
    return {statistics->mean, statistics->std};
}
}  // namespace

LtxPipeline::Refine LtxPipeline::load_refine(const ModelSource& vae, torch::Device device,
                                             c10::ScalarType dtype) {
    Refine refine;
    refine.upsampler = LtxLatentUpsampler::load(ltx_dir() / runtime_tuning().ltx_upsampler, device, dtype);
    const auto [mean, std] = ltx_latent_statistics(vae.path());
    refine.mean = mean.to(device);
    refine.std = std.to(device);
    return refine;
}

torch::Tensor LtxPipeline::sample_dit(const GenerateParams& req, const Geometry& geo, const LatentDims& dims,
    const torch::Tensor& ctx, const torch::Tensor& cond, LtxDiT& dit,
    torch::Device device, c10::ScalarType dtype, const Refine* refine) {
    torch::NoGradGuard no_grad;
    const int64_t C = LtxVideoVAEImpl::kLatentChannels;
    using plan::Dim;
    const bool two_stage = geo.two_stage();
    if (two_stage && (!refine || !refine->upsampler))
        throw std::logic_error("ltx: a two-stage request reached the sampler without its upsampler");

    // Unpack the guide (see stage_image_encode): the base stage's, and for a
    // two-stage request the full-size one after it.
    const auto unpack_guide = [&](const Dim& offset, const Dim& h, const Dim& w) {
        const auto n = h * w;
        return fb::reshape(fb::view(fb::narrow(cond, 0, offset, n * C), {1, 1, C, h, w})
                   .permute({0, 1, 3, 4, 2}), {1, n, C}).to(torch::kFloat32);
    };
    torch::Tensor base_guide, full_guide;
    if (cond.defined() && fb::numel(cond) > 0) {
        const auto nb = dims.blh * dims.blw * C;
        const auto nf = two_stage ? dims.lh * dims.lw * C : Dim(0);
        TORCH_CHECK(fb::numel(cond) == nb + nf, "ltx: packed guide size mismatch");
        base_guide = unpack_guide(0, dims.blh, dims.blw);
        if (two_stage) full_guide = unpack_guide(nb, dims.lh, dims.lw);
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

    auto packed = transfer_prepared_tensor(ctx, device).to(dtype);
    auto c  = packed.narrow(2, 0, LtxTextEncoderImpl::kContextDim).contiguous();
    auto ac = packed.narrow(2, LtxTextEncoderImpl::kContextDim, kLtxAudioDim).contiguous();
    // Two context rows means stage_text_encode built a negative branch for us.
    const bool  do_cfg    = fb::raw_size(c, 0) > 1;   // (the context's rows: the key's)
    const double cfg_scale = static_cast<double>(req.cfg_scale);
    torch::Tensor latent, ax;

    // One stage at the target resolution, or two: the base stage at half the
    // latent height and width, then the refinement of its upsampled latent at
    // the full size (Lightricks' two-stage blueprint).
    for (int stage = 0; stage < (two_stage ? 2 : 1); ++stage) {
        const bool refining = stage == 1;
        const auto sh = refining ? dims.lh : dims.blh, sw = refining ? dims.lw : dims.blw;
        const auto n_base = geo.lt > 0 ? sh * sw : Dim(0);
        const auto& g_base = refining ? full_guide : base_guide;
        const auto audio_options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
        // Variation seed via the shared helper, as every other family does.
        // subseed/subseed_strength are parsed with no family gate, so they
        // reach LTX regardless and a bare randn dropped them silently. At
        // strength 0 this is the same single randn off `gen`. Only the VIDEO
        // latent is blended: the audio latents below are denoised alongside and
        // then discarded, so a variation on them would change nothing visible.
        auto x5 = refining
            ? fb::randn({1, dims.lt, C, sh, sw}, gen, audio_options)
            : foxburrow::build_init_noise_for(
                  gen, req.subseed, req.subseed_strength, {1, dims.lt, C, sh, sw}, device);
        auto tok = ltx_patchify(x5.to(dtype));
        auto x = tok.tokens.to(torch::kFloat32);

        const auto& lt = runtime_tuning();
        const bool use_ltxv = ltx_scheduler_is_ltxv(req.scheduler);
        // The refinement runs the blueprint's own three steps from 0.85.
        const auto sig = stage_sigmas(req, geo, refining);
        const int steps = static_cast<int>(sig.size()) - 1;

        if (refining) {
            // The base stage left a clean latent [1, T, C, h, w]. The upsampler
            // works on the VAE's own latent [1, C, T, h, w]: take the
            // per-channel statistics off, double it, put them back. Then the
            // flow model's own mix with fresh noise at the first sigma.
            const auto stat = [&](const torch::Tensor& value) { return value.view({1, C, 1, 1, 1}); };
            auto clean = latent.permute({0, 2, 1, 3, 4}).to(torch::kFloat32) * stat(refine->std) + stat(refine->mean);
            clean = refine->upsampler->forward(clean.to(dtype)).to(torch::kFloat32);
            clean = (clean - stat(refine->mean)) / stat(refine->std);
            const auto up = ltx_patchify(clean.permute({0, 2, 1, 3, 4}).contiguous().to(dtype)).tokens.to(torch::kFloat32);
            x = x * sig.front() + up * (1.0 - sig.front());
            // The sound latents are carried the same way: the base stage's,
            // with noise mixed back in.
            ax = fb::randn(fb::shape(ax), gen, audio_options) * sig.front() + ax * (1.0 - sig.front());
            spdlog::info("[ltx] second stage: latent {}x{} -> {}x{}, {} steps from sigma {}",
                         geo.blh, geo.blw, sh.scalar().as_scalar_argument(), sw.scalar().as_scalar_argument(),
                         steps, sig.front());
        } else {
            // Audio latents are denoised alongside the video and then thrown away.
            // This model is an AV transformer: every block feeds an audio-to-video
            // cross-attention residual into the video stream, and running it with a
            // dead audio input costs the video its per-frame temporal anchor —
            // which is what made subjects twitch in place instead of moving.
            ax = fb::randn({1, dims.audio, LtxAudioGeom::kFeatures}, gen, audio_options);
        }

        const double gm = 1.0 - kGuideStrength;

        spdlog::info("[ltx] schedule: {} ({} steps, scheduler='{}')",
                     refining ? "two-stage refinement" : use_ltxv ? "ltxv-formula" : "distilled-manual",
                     steps, req.scheduler);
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
        fbcache_.active           = runtime_tuning().ltx_fbcache && steps > 12;
        fbcache_.threshold        = static_cast<float>(runtime_tuning().ltx_fbcache_threshold);
        fbcache_.warmup_steps     = runtime_tuning().ltx_fbcache_warmup;
        fbcache_.max_consec_skips = runtime_tuning().ltx_fbcache_max_consec_skips;
        fbcache_.taylor_order     = runtime_tuning().ltx_fbcache_taylor_order;
        fbcache_.total_steps      = steps;
        foxburrow::FBCacheScope _fbscope(&fbcache_);

        // Progress counts both stages' steps as one run.
        const int refine_steps = two_stage ? static_cast<int>(ltx_refine_sigmas().size()) - 1 : 0;
        const int steps_before = refining ? req.steps : 0;
        const int steps_total = (refining ? req.steps : steps) + refine_steps;
        // (the step loop: a plan repeat, as sampler.cpp's "Step loops")
        fb::plan_repeat("sampler_steps", foxburrow::plan::Dim(steps), [&](std::int64_t pass) {
            const int i = static_cast<int>(pass);
            // Per-step progress AND the cancellation poll (report_step does both
            // -- see progress.cpp). Without this a cancelled LTX job kept its GPU
            // lane until every step finished.
            if (!device.is_meta()) report_step(steps_before + i, steps_total);
            fbcache_.step = i;
            const double s_i = sig[static_cast<std::size_t>(i)], s_n = sig[static_cast<std::size_t>(i) + 1];
            // Guide blends into the model INPUT and back onto the denoised
            // OUTPUT; the running x stays unmasked (KSamplerX0Inpaint).
            auto x_in = x;
            if (g_base.defined()) {
                x_in = x.clone();
                fb::narrow(x_in, 1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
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
                                       g_base.defined() ? n_base : Dim(0),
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
                    fb::narrow(den0, 1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
                if (s_n <= 0.0) { x = den0; }
                else {
                    const auto a0 = ltx_ancestral_step(s_i, s_n, ltx_eta_for(req));
                    auto d0 = (x - den0 * a0.alpha_s) / s_i;
                    x = den0 * a0.alpha_t + d0 * a0.sigma_down;
                    if (a0.sigma_up > 0.0) x = x + torch::randn_like(x, gen) * (a0.alpha_t * a0.sigma_up);
                }
                return;
            }
            // One batched forward covering both branches when CFG is on.
            auto xb  = do_cfg ? torch::cat({x_in, x_in}, 0) : x_in;
            auto axb = do_cfg ? torch::cat({ax, ax}, 0)     : ax;
            auto r = dit->forward_av_graphed(xb.to(dtype), axb.to(dtype), c, ac, s_i, tok.pos,
                                             static_cast<double>(geo.fps),
                                             g_base.defined() ? n_base : Dim(0),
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
                fb::narrow(den, 1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
            if (s_n <= 0.0) { x = den; }
            else {
                const auto a = ltx_ancestral_step(s_i, s_n, ltx_eta_for(req));
                auto d = (x - den * a.alpha_s) / s_i;
                x = den * a.alpha_t + d * a.sigma_down;
                if (a.sigma_up > 0.0) x = x + torch::randn_like(x, gen) * (a.alpha_t * a.sigma_up);
            }
        });
        if (fbcache_.active)
            spdlog::info("[ltx] fbcache: skipped {}/{} steps ({}% of the stack avoided)",
                         fbcache_.skipped, steps,
                         steps > 0 ? fbcache_.skipped * 100 / steps : 0);
        latent = ltx_unpatchify(x.to(dtype), dims.lt, sh, sw);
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
    const auto plan = StageResourcePlanScope::current();
    TORCH_CHECK(plan && !plan->retained_components.empty(), "LTX graph owner requires its weight identity");
    // (the graph alternative's plan names the captured graph's component second: ltx_resource_plan finish)
    dit->begin_graph_stage(dit.ptr(), dit_mu_, plan->retained_components.front(),
                           plan->retained_components.size() > 1 ? plan->retained_components[1] : ContentKey{},
                           device_.index());
    const auto graph_stage = c10::make_scope_exit([&dit] { dit->end_graph_stage(); });
    record_module_stream(*dit, device_);
    // The streamed blocks' session is this stage's: its rings retire on every exit while the guard still
    // excludes another stage (Anima's, MOSS's and H3's rule).
    const auto stream_release = c10::make_scope_exit([&dit] { dit->end_stream_session(); });
    if (dit->streaming()) dit->begin_stream_session();
    // A two-stage request's upsampler and latent statistics live for this
    // stage only: they are its activation, counted by its plan's trace.
    std::optional<Refine> refine;
    if (geo.two_stage())
        refine = load_refine(bundle_.vae ? bundle_.vae : ModelSource(ltx_vae_path()), device_, dtype_);
    auto latent = sample_dit(req, geo, LatentDims::of(geo), ctx, cond, dit, device_, dtype_, refine ? &*refine : nullptr);
    dit->publish_graph_residency();
    fingerprint("dit_sample/latent", latent, dit_token_);
    return latent;
}

torch::Tensor LtxPipeline::stage_vae_decode(const GenerateParams&, const Geometry& geo, const torch::Tensor& latent) {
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
    auto pixels = plan->tiled() ? vae->decode_tiled(latent, plan->tile_width, plan->tile_frames) : vae->decode(latent);
    pixels = ltx_crop_frames(pixels.squeeze(0), geo.out_height, geo.out_width).contiguous();
    fingerprint("vae_decode/pixels", pixels, tae_token_);
    return pixels;
}

std::vector<std::uint8_t> LtxPipeline::stage_encode_video(const GenerateParams& req,
                                                          const Geometry& geo,
                                                          const torch::Tensor& clip) {
    VideoEncodeParams vp;
    vp.width   = geo.out_width;
    vp.height  = geo.out_height;
    vp.fps_num = geo.fps;
    // req.video_cq, not a hardcoded 23. The HTTP layer parses and
    // range-validates this and Wan honours it, so LTX was silently discarding a
    // parameter the caller had every reason to believe applied — the same
    // shape of silent drop as Anima's variation seed.
    vp.cq      = req.video_cq;
    VideoEncoderSession enc(vp, device_.index());
    enc.submit(transfer_prepared_tensor(clip, device_));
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
