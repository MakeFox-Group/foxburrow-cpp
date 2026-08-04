#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/noise_blend.hpp"   // build_init_noise_for (variation seed)

#include "foxburrow/oom_recovery.hpp"   // is_cuda_oom (tiled-VAE shrink-on-OOM)
#include "foxburrow/video_encoder.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/cost_model.hpp"
#include "foxburrow/nvfp4_native.hpp"   // has_nvfp4_tensorcores — packed-vs-dequant residency
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / LoraBakeScope — per-component LOAD_* timing rows
#include "foxburrow/vram_ledger.hpp"

#include <unordered_set>
#include "foxburrow/component_model.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/image_ops.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <filesystem>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>

#include <algorithm>
#include <cctype>
#include <cmath>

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
    const double sigma_shift = static_cast<double>(tokens) * mm + b;
    const double es = std::exp(sigma_shift);

    for (int i = 0; i <= steps; ++i) {
        const double lin = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        // power == 1 in the reference, so the inner term is a plain (1/s - 1).
        s.push_back(lin != 0.0 ? es / (es + (1.0 / lin - 1.0)) : 0.0);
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
constexpr double kLtxEta = 0.0;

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
constexpr const char* kUpsFile   = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors";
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
    std::string k;
    for (const auto& lr : req.loras) k += "#" + lr.name + "@" + std::to_string(lr.scale);
    return k;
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
ComponentStore<LtxLatentUpsampler>& ltx_ups_cache() {
    static ComponentStore<LtxLatentUpsampler> inst; return inst;
}


// Ask the ledger to make room for `need` bytes, keeping `active` alive. This is
// what lets LTX evict OTHER families: dropping our own handle only releases a
// refcount — the component cache keeps the module resident for reuse, so the
// memory does not come back until the registry actually evicts it.
// The components a stage is ABOUT TO USE, as a hard-active set.
//
// Every ltx_ensure_vram call site passed {} — so LTX declared nothing active
// during its own stages and had no eviction protection at all. On a warm card
// that is not theoretical: dit_sample computes `cached_resident` from
// dit_loaded(), i.e. the DiT is already resident when it asks for room, and an
// empty active set let the planner pick that very DiT as the victim it was
// making room FOR.
//
// Invalid tokens are dropped rather than inserted: a component still being
// loaded has kInvalidToken, and passing 0 into the active set would be a
// meaningless entry the planner has to skip.
//
// AUDIT of every admission point in this file, so the remaining {} are not
// "fixed" later by someone assuming they are the same oversight:
//
//   dit_sample   — the one site that can run with its component already
//                  resident. It now asks the STORE for the warm copy
//                  (ltx_dit_cache().resident_copy) and passes that token.
//
//                  An earlier pass "fixed" this as ltx_active({dit_token_}) and
//                  it did nothing: the whole block is inside `if (!dit_)`, where
//                  dit_token_ is kInvalidToken by construction, so ltx_active
//                  dropped it and the set stayed empty. The same mistake made
//                  `cached_resident` — computed from dit_loaded() — always
//                  false, so the sticky-residency reserve never counted a warm
//                  DiT's ~9.2 GiB of blocks either. THE PIPELINE HANDLE IS NOT A
//                  RESIDENCY ANSWER: load_tae() unconditionally unload_dit()s
//                  while the store keeps the DeviceCopy alive, so warm-with-null-
//                  handle is the normal state on every job after the first.
//   text_encode  — WAS ABSENT FROM THIS FILE ENTIRELY, and absent from this very
//                  list, which is how it stayed missing: the enumeration read as
//                  exhaustive, so every later pass "verified" the call sites it
//                  named and never asked which stage was not named. The largest
//                  component in the pipeline loaded with no admission at all and
//                  OOMed the moment SDXL shared the card. It now reserves like
//                  dit_sample, with the same store-asked warm-token protection.
//                  A LIST OF CHECKED SITES IS NOT A LIST OF ALL SITES.
//   connect      — inside `if (!conn_)`; the connector is not loaded yet.
//   upsample     — inside `if (!ups_)`;  the upsampler is not loaded yet.
//   vae (load)   — inside `if (!tae_)`;  the VAE is not loaded yet. When the
//                  VAE IS resident this branch is skipped entirely and the
//                  decode's own evict_for below already passes {tae_token_}.
//   cold-DiT cb  — documented at the site: runs only on a COLD load, so there
//                  is no warm DiT to protect.
//
// So {} is correct at a cold-load site (nothing of ours is resident) and a bug
// at a warm one — and "am I warm" must be asked of the store, never of a local
// handle that a sibling stage is free to drop.
std::unordered_set<ledger::Token> ltx_active(std::initializer_list<ledger::Token> ts) {
    std::unordered_set<ledger::Token> s;
    for (auto t : ts) if (t != ledger::kInvalidToken) s.insert(t);
    return s;
}

void ltx_ensure_vram(torch::Device dev, std::size_t need,
                     const std::unordered_set<ledger::Token>& active,
                     const char* stage,
                     const std::unordered_set<ledger::Token>& soft_active = {}) {
    if (need == 0) return;
    Gpu& card = Gpus::instance().card(dev.index());
    if (!card.has_ledger()) return;
    // soft_active entries are evicted only as a LAST resort (phase-2), after all
    // stale entries — so a small model we'll want back next stage (the VAE)
    // survives on a roomy card yet still yields on a tight one rather than OOM.
    //
    // Evict only the SHORTFALL. reserve_for(bytes_needed) evicts bytes_needed
    // UNCONDITIONALLY — it never checks free room — so passing the full `need`
    // evicted a whole component's worth EVERY stage even with tens of GiB free,
    // thrashing the LTX pipeline (every component cold-reloaded every job:
    // ~11s/job of avoidable LOAD_* on a 32 GB card). available_bytes() is the
    // honest-floor free (credits our reusable cached pool), so if `need` already
    // fits, evict nothing; otherwise free only need−avail. (Admission already
    // passes a deficit; the family pipelines wrongly passed the full need.)
    // TIGHT-CARD EXCEPTION. Evicting only the shortfall is right on a roomy card (it
    // keeps components warm), but it wedges a card whose working set nearly fills it:
    // registry entries UNDER-count their true footprint (the LTX DiT registers ~7.0 GiB
    // for ~9.8 GiB of resident blocks), so once big components are left resident the
    // eviction planner adds up entry.bytes, concludes it cannot reach `need`, and
    // scheduler.cpp's silent "can't fit + evictable insufficient" branch DEFERS the stage
    // forever on an idle, healthy card. Physically clearing the card would free far more
    // than the ledger believes. So when this stage needs a large fraction of the budget,
    // fall back to the old behaviour and reserve the FULL need — which drops the stale
    // components and starts from a clean card. Roomy cards (need well under the budget)
    // keep the shortfall-only fast path and stay warm.
    const std::size_t avail0 = card.available_bytes();
    const std::size_t budget = card.budget_bytes();
    const bool tight = budget > 0 && need * 10 >= budget * 6;   // need >= 60% of budget
    std::size_t freed = 0;
    if (tight) {
        freed = card.evict_for(need, active, soft_active);
    } else if (need > avail0) {
        freed = card.evict_for(need - avail0, active, soft_active);
    }
    card.reclaim_pool_if_tight(need);
    const std::size_t avail = card.available_bytes();
    if (avail < need)
        throw std::runtime_error(
            std::string("CUDA out of memory: ltx ") + stage + " working set ("
            + std::to_string(need >> 20) + " MiB) does not fit on " + dev.str()
            + ": eviction freed " + std::to_string(freed >> 20)
            + " MiB, only " + std::to_string(avail >> 20) + " MiB available");
}

void set_ltx_dir(const std::filesystem::path& p) { if (!p.empty()) g_ltx_dir = p; }
std::filesystem::path ltx_dir() { return g_ltx_dir; }

// [ltx] cuda_graph toggle — set once at startup from the INI (never mid-run), so
// a plain bool read lock-free is fine.
static bool g_ltx_cuda_graph = false;
void ltx_set_cuda_graph(bool on) { g_ltx_cuda_graph = on; }
bool ltx_cuda_graph_enabled() { return g_ltx_cuda_graph; }

// Per-CARD tiling permission, resolved from [GPU-...] ltx_tiled_decode with the
// [defaults] value behind it. Set once at startup by main(), keyed by cuda index
// so the decode stage can ask without reaching into Config from the hot path.
namespace {
std::mutex& ltx_tile_mu() { static std::mutex m; return m; }
std::unordered_map<int, bool>& ltx_tile_map() {
    static std::unordered_map<int, bool> m; return m;
}
}  // namespace

void ltx_set_tiled_decode_allowed(int cuda_index, bool allowed) {
    std::lock_guard lk(ltx_tile_mu());
    ltx_tile_map()[cuda_index] = allowed;
    spdlog::info("[ltx] cuda:{} tiled VAE decode {} (ltx_tiled_decode)",
                 cuda_index, allowed ? "ALLOWED" : "DISABLED — will evict to fit");
}

bool ltx_tiled_decode_allowed(int cuda_index) {
    std::lock_guard lk(ltx_tile_mu());
    auto it = ltx_tile_map().find(cuda_index);
    // Default FALSE: prefer eviction over a softer clip. A card that genuinely
    // cannot hold an untiled decode sets ltx_tiled_decode = true.
    return it != ltx_tile_map().end() ? it->second : false;
}

LtxPipeline::LtxPipeline(torch::Device device, c10::ScalarType inference_dtype)
    : device_(device), dtype_(inference_dtype) {}

LtxPipeline::~LtxPipeline() = default;

void LtxPipeline::set_bundle(Bundle bundle) { bundle_ = std::move(bundle); }

// Hand the freed blocks back to the driver. Dropping the module holder only
// returns them to the caching allocator, which still counts as device_used and
// will still OOM the next component's load.
void LtxPipeline::release_free_vram() {
    c10::cuda::CUDAGuard g(device_.index());
    c10::cuda::CUDACachingAllocator::emptyCache();
}

void LtxPipeline::invalidate_loaded() {
    unload_text(); unload_conn(); unload_dit(); unload_tae();
}

GeneratedImage LtxPipeline::generate(const GenerateParams&) {
    // Same contract as Wan: the output is an MP4, which GeneratedImage cannot
    // express. GenerateJob::decomposes() returns true for LTX so nothing should
    // ever reach here.
    throw std::runtime_error(
        "LtxPipeline::generate: LTX is stage-decomposed; the atomic path is not valid");
}

// CFG is only meaningful on a checkpoint that was NOT distilled to run
// guidance-free. The distilled 1.1 checkpoint is trained at cfg 1.0, where a
// negative pass would both halve throughput and fight the distillation.
bool ltx_cfg_enabled(const GenerateParams& req) {
    return req.cfg_scale > 1.0f && !req.negative_prompt.empty();
}

// Audio branch toggle. Default ON.
bool ltx_audio_enabled() {
    if (const char* e = std::getenv("FOXBURROW_LTX_AUDIO"))
        return !(e[0] == '0' && e[1] == '\0');
    return true;
}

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
// One line per stage boundary with mean/std/min/max and a non-finite count.
// Corrupt output is never subtle at this level: a stage reading freed or
// reused memory produces NaN/Inf or a std orders of magnitude off, so the FIRST
// bad line names the stage that broke and everything downstream is just
// carrying it. Lane and token are included because the failures that survived
// longest were cross-lane ones.
//
// Cost is a handful of reductions on tensors the stage just produced — micro-
// seconds against multi-second stages — and it forces a sync-free .item() only
// on already-computed values.
void LtxPipeline::fingerprint(const char* stage, const torch::Tensor& t,
                              ledger::Token tok, int sharing) const {
    if (!t.defined() || t.numel() == 0) {
        spdlog::info("[ltx-fp] lane={} {}: <empty>", lane_slot(), stage);
        return;
    }
    auto f = t.detach().to(torch::kFloat32);
    const auto finite = torch::isfinite(f);
    const int64_t bad = f.numel() - finite.sum().item<int64_t>();
    // Reduce over the finite subset so one NaN cannot mask the rest.
    auto g = bad ? f.masked_select(finite) : f.reshape({-1});
    const double mean = g.numel() ? g.mean().item<double>() : 0.0;
    const double sd   = g.numel() > 1 ? g.std().item<double>() : 0.0;
    const double lo   = g.numel() ? g.min().item<double>() : 0.0;
    const double hi   = g.numel() ? g.max().item<double>() : 0.0;
    // WHOSE STORAGE IS THIS?
    //
    // Two jobs submitted with the same prompt and the same init image produce
    // byte-identical intermediates, so equal mean/std/l1 proves nothing about
    // whether they are the SAME tensor or two copies that merely agree. The data
    // pointer separates those outright: identical ptr across two lanes means one
    // buffer serving two jobs, which is a lifetime bug; distinct ptrs mean the
    // values genuinely coincide and the fault is elsewhere.
    const void* ptr = t.defined() && t.has_storage()
                    ? t.storage().data() : nullptr;

    // A SHAPE-SENSITIVE QUANTITY THAT NORMALISATION CANNOT FLATTEN.
    //
    // connect/ctx reported std=1.0000 on all 179 lines of the last run, because
    // the connector normalises its output — the fingerprint was structurally
    // incapable of detecting a corrupt context, which is precisely the tensor
    // the DiT cross-attends to. mean/std/min/max are all preserved by a
    // degenerate-but-normalised tensor; the sum of |x| weighted by position is
    // not, so two different contexts of the same shape give different l1p.
    const double l1 = g.numel() ? g.abs().sum().item<double>() : 0.0;
    spdlog::log(bad ? spdlog::level::warn : spdlog::level::info,
                "[ltx-fp] lane={} {}: shape={} mean={:.4f} std={:.4f} "
                "min={:.4f} max={:.4f} l1={:.4e} ptr={}{}{} tok={}",
                lane_slot(), stage, shape_str(t), mean, sd, lo, hi, l1, ptr,
                bad ? fmt::format(" NON-FINITE={}", bad) : std::string{},
                sharing >= 0 ? fmt::format(" sharing={}", sharing) : std::string{},
                tok);
}

// SharedModuleGuard is now foxburrow::SharedModuleGuard (shared_module_guard.cpp).

LtxTextEncoder& LtxPipeline::load_text() {
    // Cached handles: opening these per job re-read ~14 GiB from disk on
    // the critical path. The cache keeps the parsed file (and its host
    // buffer) alive across jobs, so a warm load is a header lookup.
    auto gf = bundle_.text_encoder ? bundle_.text_encoder
                                   : SafetensorsFile::open(ltx_gemma_path());
    auto pf = bundle_.text_projection ? bundle_.text_projection
                                      : SafetensorsFile::open(ltx_proj_path());
    const auto payload = payload_hash_of(content_tag(gf->path()) + ":ltx_text");
    // Store, not handle — see load_conn().
    if (const auto warm = ltx_text_cache().resident_copy(payload, device_, dtype_, lane_slot());
        text_ && warm.valid()) {
        text_token_ = warm.token();
        text_mu_    = warm.mutation_mu_ptr();   // guard must track the live copy
    } else if (text_) {
        unload_text();
    }
    if (!text_) {
        auto loaded = ltx_text_cache().get(
            payload, device_, dtype_, "ltx_gemma", "LTX-Gemma3",
            /*evict_priority=*/1.0, gf,
            [gf, pf](LtxTextEncoder& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                // Cold disk read + H2D of the Gemma text encoder — its own timed
                // LOAD_TEXT_ENCODER row, named by the actual file so the queue log
                // shows which encoder (nvfp4 vs fp8) this job used.
                ComponentLoadScope _ls(StageKind::LOAD_TEXT_ENCODER,
                                       gf->path().filename().string());
                m = LtxTextEncoder();
                m->load(*gf, *pf, dev, dt);
            },
            /*family=*/"ltx", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{}, /*stream_total_bytes=*/0,
            // HOST MASTER for Gemma at FILE dtype -- it is packed NVFP4 and the
            // per-arch dequant-vs-packed fork happens inside load(), so the
            // master must hold the file's own bytes and let that fork run per
            // card. Same rule as the LTX DiT.
            //
            // NOTE: LtxTextEncoder::load() reads it directly rather than through
            // a streaming source, so this master makes the RELOAD cheap (no disk,
            // no re-parse) even though there is no per-block fetch to redirect.
            // That is still the point: 11.6 GiB re-read from disk on every load.
            /*host_fn=*/[f = gf](torch::Device, c10::ScalarType dt) {
                return capture_file_to_host(*f, "", "ltx:gemma", dt);
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot());
        // NO HOST MASTER, and unlike the streamed families this one is not
        // structurally impossible -- it is blocked on a fork that lives in the
        // wrong place, which is worth stating precisely so it is not mistaken
        // for either.
        //
        // LtxTextEncoder::load decides NVFP4-packed vs dequantised INSIDE the
        // load, from the card: ~8.9 GiB packed on Blackwell against ~24.5 GiB
        // dequantised on Ada. That is a 2.76x difference that flips feasibility,
        // so the two are not the same bytes and a master captured on one arch is
        // wrong for the other -- and ContentKey carries no architecture.
        //
        // The fix is the same shape as Anima's DiT: split load() into an
        // arch-neutral fill and an arch-dependent FinishFn, then master the
        // neutral half. That is real work inside the LTX module, on a path this
        // box cannot run (>12 GiB) and that is user-tested only. This plan's own
        // record of the LTX active sets is what argues against doing it blind:
        // the previous "obviously right" LTX fix was inert for months because it
        // was written without a card that could execute it. Recorded, not guessed.
        text_ = loaded.model;
        text_mu_ = loaded.mu;   // shared-copy guard (see ltx_pipeline.hpp)
        publish_writer_fence(text_mu_, device_);
        text_token_ = loaded.token;
    }
    return text_;
}
void LtxPipeline::unload_text() { text_token_ = ledger::kInvalidToken; text_ = LtxTextEncoder{nullptr}; }
bool LtxPipeline::text_loaded() const { return static_cast<bool>(text_); }

LtxConnector& LtxPipeline::load_conn() {
    // Gemma (10.9 GiB) must be GONE before the connector's 1.9 lands: the two
    // together exceed a 16 GiB card. The VRAM ledger cannot do this for us —
    // these modules are held by the pipeline, not registered as tracked
    // components, so from the registry's point of view the card is full of
    // untracked memory it has no handle on (that is exactly what
    // "tracked=0 | UNTRACKED-live=14719 MiB" in the OOM diagnostic meant).
    // Releasing explicitly, in stage order, is what makes the DAG fit.
    auto df = bundle_.primary ? bundle_.primary
                              : SafetensorsFile::open(ltx_dit_path());
    const auto payload = payload_hash_of(content_tag(df->path()) + ":ltx_conn");
    // THE PIPELINE HANDLE IS NOT A RESIDENCY ANSWER.
    //
    // `if (!conn_)` trusted this lane's local holder. The STORE owns residency,
    // and it can evict this copy between jobs -- so a pipeline that loaded the
    // connector on a previous job keeps a non-null handle to a module whose
    // device storage has been freed, and load_conn() returns it without
    // reloading. The forward then runs on dead weights.
    //
    // Measured, prod job 30890266: EVICT ltx:ltx_connector and
    // ltx:ltx_audio_connector at 01:41:17.869 (making room for this very job),
    // then CONNECT at 01:41:21.057 completing in 19 ms with NO LOAD_CONNECTOR
    // row at all -- against 2451 ms and two real LOAD_CONNECTORs on the good job
    // 30890242 one minute earlier. The context it produced was garbage, the DiT
    // sampled from it, and the video came out as noise. No error, no crash.
    //
    // Ask the store. resident_copy() never materialises, so this is a lookup on
    // the warm path and a correct reload on the cold one.
    // Token refreshed from the copy, not just residency-checked — see load_tae()
    // for why a stale token makes pin_hold a no-op.
    if (const auto warm = ltx_conn_cache().resident_copy(payload, device_, dtype_, lane_slot());
        conn_ && warm.valid()) {
        conn_token_ = warm.token();
        conn_mu_    = warm.mutation_mu_ptr();   // guard must track the live copy
    } else if (conn_) {
        unload_conn();
    }
    if (!conn_) {
        unload_text();
        ltx_ensure_vram(device_, vram_coeff::kLtxConnBytes + vram_coeff::kLtxAudioConnBytes +
                            vram_coeff::kLtxTextActBytes,
                        {}, "connect");
        auto loaded = ltx_conn_cache().get(
            payload, device_, dtype_, "ltx_connector", "LTX-Connector",
            // Lowest retention of the four: 1.9 GiB that runs ONCE per job, so
            // it is the cheapest thing on the card to give up.
            /*evict_priority=*/0.25, df,
            [df](LtxConnector& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                ComponentLoadScope _ls(StageKind::LOAD_CONNECTOR, "LTX-Connector");
                m = LtxConnector(LtxDiTImpl::config_from(*df));
                m->load(*df, dev, dt);
            },
            /*family=*/"ltx", /*min_bytes=*/nullptr,
            // Host master (plan §2). The shape comes from the checkpoint, so the
            // builder captures the CONFIG BY VALUE rather than the
            // SafetensorsFile: capturing the file would pin its mmap for the
            // master's whole life, which is exactly the raw-file retention §6
            // says must stay transient. config_from reads already-parsed header
            // metadata, not tensor data, so this costs nothing.
            /*builder=*/[cfg = LtxDiTImpl::config_from(*df)](
                LtxConnector& m, torch::Device, c10::ScalarType) {
                m = LtxConnector(cfg);
            });
        conn_ = loaded.model;
        conn_mu_ = loaded.mu;   // shared-copy guard (see ltx_pipeline.hpp)
        publish_writer_fence(conn_mu_, device_);
        conn_token_ = loaded.token;
    }
    return conn_;
}
void LtxPipeline::unload_conn() {
    conn_token_ = ledger::kInvalidToken; conn_ = LtxConnector{nullptr};
    aconn_token_ = ledger::kInvalidToken; aconn_ = LtxConnector{nullptr};
}

// The audio connector is the 2048-wide twin of load_conn(). It is a quarter the
// size and runs in the same stage, so it shares the connector's retention.
LtxConnector& LtxPipeline::load_audio_conn() {
    auto df = bundle_.primary ? bundle_.primary
                              : SafetensorsFile::open(ltx_dit_path());
    const auto payload = payload_hash_of(content_tag(df->path()) + ":ltx_aconn");
    // Store, not handle — see load_conn(). This one was evicted in the same
    // sweep as the video connector on job 30890266.
    if (const auto warm = ltx_audio_conn_cache().resident_copy(payload, device_, dtype_, lane_slot());
        aconn_ && warm.valid()) {
        aconn_token_ = warm.token();
        aconn_mu_    = warm.mutation_mu_ptr();   // guard must track the live copy
    } else if (aconn_) {
        aconn_token_ = ledger::kInvalidToken;
        aconn_ = LtxConnector{nullptr};
    }
    if (!aconn_) {
        auto loaded = ltx_audio_conn_cache().get(
            payload, device_, dtype_, "ltx_audio_connector", "LTX-AudioConnector",
            /*evict_priority=*/0.25, df,
            [df](LtxConnector& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                ComponentLoadScope _ls(StageKind::LOAD_CONNECTOR, "LTX-AudioConnector");
                m = LtxConnector(LtxDiTImpl::config_from(*df), kLtxAudioDim, /*audio=*/true);
                m->load(*df, dev, dt);
            },
            /*family=*/"ltx", /*min_bytes=*/nullptr,
            // Config BY VALUE, same reasoning as the video connector above.
            /*builder=*/[cfg = LtxDiTImpl::config_from(*df)](
                LtxConnector& m, torch::Device, c10::ScalarType) {
                m = LtxConnector(cfg, kLtxAudioDim, /*audio=*/true);
            });
        aconn_ = loaded.model;
        aconn_mu_ = loaded.mu;   // shared-copy guard (see ltx_pipeline.hpp)
        publish_writer_fence(aconn_mu_, device_);
        aconn_token_ = loaded.token;
    }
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
static std::size_t ltx_block_resident_bytes(SafetensorsFile& f);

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
        auto df = SafetensorsFile::open(ltx_dit_path());
        const std::size_t blocks = ltx_block_resident_bytes(*df);
        if (blocks == 0) return 0;
        total += blocks + blocks / 50;

        // Gemma: packed NVFP4 stays packed where there are fp4 tensor cores and
        // is dequantised at load where there are not. Measure the packed file
        // and scale by the ratio the existing calibrated constants encode, so
        // the arch fork keeps its measured basis instead of being re-guessed.
        auto gf = SafetensorsFile::open(ltx_gemma_path());
        const std::size_t gemma_packed = gf->sum_bytes_with_prefix("");
        if (gemma_packed == 0) return 0;
        total += fp4_cores
            ? gemma_packed
            : static_cast<std::size_t>(
                  static_cast<double>(gemma_packed)
                  * (static_cast<double>(vram_coeff::kLtxGemmaBytesNvfp4OnAda)
                     / static_cast<double>(vram_coeff::kLtxGemmaBytesNvfp4)));

        // VAE: loaded wholesale, so the file total IS the resident total.
        auto tf = SafetensorsFile::open(ltx_vae_path());
        total += tf->sum_bytes_with_prefix("");

        // Connectors live inside the DiT file under their own prefixes and are
        // loaded wholesale. Measured the same way rather than assumed.
        total += df->sum_bytes_with_prefix("connector.")
               + df->sum_bytes_with_prefix("audio_connector.");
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

static std::size_t ltx_block_resident_bytes(SafetensorsFile& f) {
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
static std::size_t ltx_block_unit_bytes(SafetensorsFile& f) {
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
    // A LoRA'd DiT is a DIFFERENT residency identity: the deltas are attached
    // at-output on the module, so reusing a resident DiT across different LoRA
    // stacks would apply the wrong ones. Reload when the stack changes.
    const std::string key = lora_key(req);
    if (dit_ && key != dit_lora_key_) unload_dit();
    // NOTHING else may be resident when the 13.9 GiB DiT loads — including the
    // VAE, which the i2v guide encode pulls in just before this stage. Leaving
    // its 1.56 GiB behind puts the denoise at 15.45 GiB against a 15.05 GiB
    // budget and OOMs at 720p; the decode stage reloads it afterwards.
    if (!dit_) {
        unload_ups();
        // The tiny (1.4 GiB) VAE was pulled in by the i2v guide encode and the
        // decode needs it AGAIN right after sampling. Soft-keep it through the
        // DiT reserve so a roomy card (32 GB) never sheds+reloads it (~3.5 s on
        // the WSL bus), while a 16 GiB card — where the DiT + VAE don't co-fit at
        // 720p — still evicts it as a LAST resort instead of OOMing. Gemma /
        // connectors are large and unused after their stages, so they still go.
        const auto keep_vae = tae_token_;
        unload_text(); unload_conn(); unload_tae();
        auto df = bundle_.primary ? bundle_.primary
                                  : SafetensorsFile::open(ltx_dit_path());
        auto loras = req.resolved_loras;
        const auto payload = payload_hash_of(content_tag(df->path()) + ":ltx_dit" + key);

        // Activation the DiT will actually need at THIS job's geometry (tokens × ~200 KiB — the
        // same calibration as kLtxDitGateBpp / ltx_dit_activation_bytes). The resident-vs-stream
        // decision below MUST reserve THIS, not a fixed constant: a 10 s 960×960 clip is ~29k
        // tokens ≈ 5.9 GiB of activation, so loading all 48 blocks resident (~9.2 GiB) would leave
        // no room for it and OOM — the exact failure we hit. Floored at kLtxDitResidentActReserve
        // so a short/small clip keeps the original safe margin and still loads resident when it fits.
        const auto dit_geo = geometry_for(req);
        const std::size_t job_act_bytes = std::max<std::size_t>(
            static_cast<std::size_t>(dit_geo.tokens()) * 200ull * 1024ull + 64ull * 1024 * 1024,
            vram_coeff::kLtxDitResidentActReserve);

        // STICKY-RESIDENCY FIX. The resident-vs-streaming choice is made INSIDE the cache
        // loader, but the cache key is geometry-free — so a warm DiT loaded RESIDENT for a
        // small clip is a cache HIT for a much larger one, the loader never runs, and the
        // big job's activation was never reserved. The pre-reserve below used a FIXED
        // constant (kLtxDitBytes), which is exactly the blind spot: it does not scale with
        // geometry. Reserve THIS job's real need instead — the resident blocks (when the
        // cached DiT is resident, i.e. not streaming) plus this geometry's activation — so
        // a cache hit is gated on the same headroom a cold load would have demanded.
        // Ask the STORE, not this pipeline's handle. Both of the reads that used
        // to be here — dit_loaded() and dit_token_ — sit INSIDE `if (!dit_)`,
        // where dit_ is null and dit_token_ is kInvalidToken by construction. So
        // cached_resident was unconditionally false and ltx_active({dit_token_})
        // unconditionally empty: the sticky-residency reserve never accounted for
        // a warm DiT's ~9.2 GiB of resident blocks, and the "DiT is hard-active"
        // protection the comment describes did not exist.
        //
        // The warm-with-null-handle state is the NORMAL one here, not an edge
        // case: load_tae() calls unload_dit() unconditionally while the store
        // keeps the DeviceCopy resident, and set_bundle does not invalidate — so
        // every subsequent job re-enters this block with dit_ == nullptr and then
        // takes a cache hit that never re-runs the resident-vs-stream decision.
        const DeviceCopy warm_dit =
            ltx_dit_cache().resident_copy(payload, device_, dtype_, lane_slot());
        const auto warm_dit_token = warm_dit.token();
        // RE-ADOPT THE LIVE COPY'S MUTEX AND TOKEN, as text/conn/aconn/tae all
        // already do (:655, :750, :803, :1272). The DiT was the one component
        // that probed for a warm copy and then used it ONLY for the VRAM sum,
        // never refreshing dit_mu_/dit_token_ from it.
        //
        // The guard serialises lanes only if every lane locks the SAME mutex —
        // the one on the CURRENT DeviceCopy. A lane holding dit_ from an earlier
        // job keeps whatever mutex it captured then; after a re-materialise the
        // pointers differ, each lane locks its own dead mutex, and both the
        // exclusion AND the fence chain (keyed on mu.get()) silently do nothing.
        // That is the exact failure ltx_pipeline.cpp:1380 documents for the TAE.
        //
        // A stale dit_token_ is the same bug in the ledger: the pin taken before
        // sampling names a token that no longer exists, so the sampler believes
        // it is protected and is not.
        if (dit_ && warm_dit.valid()) {
            dit_token_ = warm_dit_token;
            dit_mu_    = warm_dit.mutation_mu_ptr();
        }
        const bool cached_resident =
            warm_dit.valid() && !warm_dit.as<LtxDiT>()->config().stream_blocks;
        const std::size_t dit_need =
            cached_resident ? (ltx_block_resident_bytes(*df) + job_act_bytes)
                            : std::max<std::size_t>(vram_coeff::kLtxDitBytes, job_act_bytes);
        // The warm DiT is HARD-active for this reserve. Without it the `tight`
        // branch could pick the resident DiT as its min-subset victim
        // milliseconds before the get() below would have reused it — a full
        // ~10 GiB cold reload to make room for itself.
        //
        // That set now comes from LtxDitSampleStage::keep_set() (subkind
        // LtxDit), not from a token read back off `warm_dit` here. Note the
        // history: an earlier pass wrote `ltx_active({dit_token_})` INSIDE
        // `if (!dit_)`, where dit_token_ is kInvalidToken by construction, so the
        // "fix" was inert for months. A declared keep set cannot go inert that
        // way -- it does not depend on which handle happens to be non-null at
        // this point in the function.
        // THE WARM DiT MUST BE HARD-ACTIVE HERE.
        //
        // This briefly passed stage_keep() alone. LTX registers its ledger
        // entries under LITERAL labels ("LTX-DiT<key>", "LTX-Gemma3") while the
        // stage's model_ref().label is the REQUEST model name, so keep_set()
        // matches nothing and resolves to an EMPTY set -- leaving the DiT
        // evictable during its own sampling. That does not fail loudly: the
        // sampler runs against weights that were dropped under it and the job
        // returns RAINBOW NOISE. Pressure-dependent, so it looked intermittent
        // until the box got busy (enabling SDXL alongside LTX made it constant).
        //
        // Unioned rather than reverted, so the declaration still contributes for
        // whatever it does resolve.
        ltx_ensure_vram(device_, dit_need, stage_keep_with({warm_dit_token}),
                        "dit_sample", ltx_active({keep_vae}));

        // TRUE-FOOTPRINT floor for the ledger. The automatic measures under-count this
        // component (the DiT registered ~7.0 GiB for ~9.8 GiB of resident blocks), and an
        // under-recorded entry makes the eviction planner conclude the card can never be
        // cleared -> silent permanent placement defer. The loader knows the real number,
        // so it publishes it here and the cache records max(measured, floor). Left 0 on
        // the STREAMING path, whose resident footprint really is just the head.
        // NO HOST MASTER -- the strongest case of the three LTX components, and
        // for a different reason than Gemma. This loader chooses RESIDENT vs
        // STREAMING per card from live free VRAM (see below), so the module's
        // shape is not a function of its content: the same file yields all-blocks
        // -on-card here and a streaming head there, on the same daemon, minutes
        // apart. A ContentKey cannot express that, and a master captured on one
        // path would be restored onto the other. The streaming path also keeps a
        // raw SafetensorsFile* alive for the copy's life, so there would be
        // nothing to save.
        auto resident_floor = std::make_shared<std::size_t>(0);
        auto loaded = ltx_dit_cache().get(
            payload, device_, dtype_, "ltx_dit", "LTX-DiT" + key,
            /*evict_priority=*/1.0, df,
            [df, loras, keep_vae, job_act_bytes, resident_floor](LtxDiT& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                auto cfg = LtxDiTImpl::config_from(*df);
                // Prefer RESIDENT — load all blocks on-card and skip per-step
                // streaming (and its per-block pinned-copy churn) — but ONLY
                // when the packed blocks plus a bounded SDPA activation reserve
                // measurably fit in what is free right now. text/conn/tae/ups
                // are already unloaded above, so `available` here is close to
                // the whole card. Going resident when it does not fit would
                // OOM the job, so this errs toward streaming. Packed NVFP4
                // (~9.8 GiB) clears it on a 16 GiB card; fp8 (~13 GiB) does not
                // and keeps streaming, unchanged.
                const std::size_t block_bytes = ltx_block_resident_bytes(*df);
                const std::size_t need = block_bytes + job_act_bytes;
                bool resident = false;
                if (Gpu& card = Gpus::instance().card(dev.index()); card.has_ledger()) {
                    // Actually free the space first: text/conn/tae were only
                    // refcount-dropped above and stay cache-resident until
                    // evicted, so available_bytes() must be read AFTER a
                    // reserve_for or it understates what resident could use.
                    // keep_vae is soft-held so the small VAE survives here when
                    // the card has room (evicted only as a last resort on a tight
                    // 16 GiB card). This callback only runs on a COLD DiT load,
                    // so there is no warm DiT to protect.
                    // Evict only the SHORTFALL (see ltx_ensure_vram): passing the full
                    // `need` cleared text/conn/tae every job even when the DiT fit
                    // alongside them on a 32 GB card — forcing their cold reload next
                    // job. The resident decision below is unchanged (still resident iff
                    // `need` fits); we just stop evicting components that already fit.
                    const std::size_t avail_pre = card.available_bytes();
                    if (need > avail_pre)
                        card.evict_for(need - avail_pre, {}, {keep_vae});
                    card.reclaim_pool_if_tight(need);
                    resident = card.available_bytes() >= need;
                }
                cfg.stream_blocks = !resident;
                // Publish the true resident footprint so the registry entry cannot
                // under-state it (streaming keeps 0 — its resident set is just the head).
                //
                // ASSIGNED BOTH WAYS. This was `if (resident) *resident_floor = ...`
                // with no else, and the cell is a shared_ptr that survives across
                // re-materialisations — so once a resident load had written ~9.8 GiB,
                // a later STREAMING reload (whose real resident set is ~1 GiB)
                // registered at the stale resident floor. evictable_bytes_on sums
                // Entry.bytes into the can-host feasibility view, so the card
                // advertised ~9 GiB of headroom it did not have.
                //
                // STREAMING IS NOT WEIGHTLESS. This wrote 0 for the streaming
                // case, which declared a block-streamed DiT as having no
                // block-side residency at all -- but it holds `prefetch_depth`
                // blocks resident at any moment (BlockPrefetcher's lookahead
                // window), and that window is real VRAM the eviction planner was
                // never told about. Plan §3: "bytes() means resident, everywhere",
                // and set_working_set exists precisely because "BlockPrefetcher
                // window moves bytes()".
                //
                // Under-declaring is the same class of error as the over-declaring
                // the plan calls the LTX-declares-25-GiB failure, just inverted:
                // the card advertises headroom it does not have, admits a sibling
                // that cannot fit, and the collision surfaces as an allocator OOM
                // mid-sample instead of a clean placement refusal.
                const std::size_t window_bytes =
                    static_cast<std::size_t>(std::max(1, cfg.prefetch_depth))
                    * ltx_block_unit_bytes(*df);
                *resident_floor = resident ? block_bytes : window_bytes;
                spdlog::info("[ltx-dit] {} load: blocks {:.1f} GiB "
                             "(declared resident {:.2f} GiB) + {:.1f} GiB "
                             "job act reserve vs need {:.1f} GiB",
                             resident ? "RESIDENT" : "STREAMING",
                             block_bytes / 1073741824.0,
                             *resident_floor / 1073741824.0,
                             job_act_bytes / 1073741824.0,
                             need / 1073741824.0);
                m = LtxDiT(cfg);
                {
                    // Cold DiT disk read + H2D — its own LOAD_DIT row named by the
                    // checkpoint file. For a streamed DiT this is the resident head
                    // (embeddings/projections/first block); the per-step block
                    // streaming is not a one-shot load and is not timed here.
                    ComponentLoadScope _ls(StageKind::LOAD_DIT,
                                           df->path().filename().string());
                    m->load(*df, dev, dt);
                }
                // Stream blocks from the HOST MASTER, not the mmap. Set AFTER
                // load() because load() installs stream_src_; this overrides the
                // source for every subsequent per-block fetch.
                if (host_w) m->set_stream_host(host_w);
                // One APPLY_LORA row per LoRA, named by its file, so the queue log
                // shows each LoRA that was applied and how long it took. LTX
                // applies at-output (not baked into weights), hence APPLY_LORA.
                for (const auto& [file, scale] : loras) {
                    ComponentLoadScope _ls(StageKind::APPLY_LORA,
                                           file->path().filename().string());
                    m->apply_lora(*file, scale, dev, dt);
                }
            },
            /*family=*/"ltx", resident_floor,
            // STREAM TOTAL, MEASURED FROM THE FILE. This is the one component in
            // the tree that actually block-streams (set_stream_host above, and
            // cfg.stream_blocks in the sampler) and it was declaring 0 -- so its
            // DeviceCopy came out Form::Full and total_weight_bytes() collapsed to
            // the resident working set. That is the plan's LTX-declares-25-GiB
            // failure inverted: instead of a streamed DiT claiming its full size
            // and making every card look infeasible, it claimed only its window
            // and nothing could answer "could this card hold it outright".
            //
            // Whole file (empty prefix) because this file holds only the DiT --
            // the same fact the host_fn below relies on. Measured, never guessed.
            //
            // Wan's DiT and umT5 and LTX's Gemma legitimately pass 0: all three
            // are FULL resident loads (wan_dit.hpp: "Wan does a full resident load
            // rather than block-streaming"), so for them bytes() already IS the
            // total and Form::Full is the honest answer.
            /*builder=*/{}, /*finish=*/{},
            /*stream_total_bytes=*/df->sum_bytes_with_prefix(""),
            // HOST MASTER at FILE dtype: the DiT is packed NVFP4 and load_block
            // dequants on the GPU, so the master must keep it packed. Whole file
            // (empty prefix) -- it holds only the DiT.
            /*host_fn=*/[f = df](torch::Device, c10::ScalarType dt) {
                return capture_file_to_host(*f, "", "ltx:dit", dt);
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot(),
            // NOT a private copy. Two 10 GiB DiTs do not fit beside Gemma, the
            // connectors and two jobs' activations on a 31.1 GiB card: with it
            // on, the ledger reached "resident now 20022.0 MiB", the allocator
            // OOMed, and the runner hard-tore-down and retried mid-denoise. The
            // sharing precondition is real (see model_base.hpp) but buying a
            // copy per lane is not affordable here.
            /*private_copy=*/false);
        // WAIT FOR IN-FLIGHT READERS BEFORE PUBLISHING THIS COPY.
        //
        // The guard's contract (shared_module_guard.hpp) says a writer waits on
        // every reader still in flight because it is about to overwrite or free
        // the storage they are reading. That was aspirational: the only Exclusive
        // acquirers were FORWARDS, so a load never waited for anything, and
        // publish_writer_fence only ever RECORDED an event for future acquirers.
        //
        // Scoped tightly around the handle publication, NOT around the load
        // itself: taking it before ltx_dit_cache().get() would block this lane's
        // multi-second disk read behind a peer's multi-second denoise and
        // serialise the card. Here it costs the peer nothing it was not already
        // going to pay, and makes the fence chain honest in both directions.
        {
            SharedModuleGuard _pub(loaded.mu, device_,
                                   SharedModuleGuard::Mode::Exclusive);
            dit_ = loaded.model;
            dit_token_ = loaded.token;
        }
        // Shared-copy guard for the streamed forward, exactly as Z-Image and
        // Flux2 keep. The LTX DiT is a per-CARD ComponentStore copy whose
        // forward re-seats block parameters in place, so two lanes forwarding it
        // concurrently corrupt each other's weights — this family simply never
        // captured the guard the store hands out.
        dit_mu_ = loaded.mu;
        // ~10 GiB of H2D just went onto THIS lane's stream. Leave the event a
        // peer lane's shared read has to wait for, or it samples through weights
        // that are still landing.
        publish_writer_fence(dit_mu_, device_);
        dit_lora_key_ = key;
    }
    return dit_;
}
void LtxPipeline::unload_dit() {
    dit_token_ = ledger::kInvalidToken; dit_ = LtxDiT{nullptr}; dit_lora_key_.clear();
    // Drop the guard WITH the handle. Keeping a stale mutex would mean the next
    // load_dit on a different payload locks an object this pipeline no longer holds.
    dit_mu_.reset();
}
bool LtxPipeline::dit_loaded() const { return static_cast<bool>(dit_); }

LtxLatentUpsampler& LtxPipeline::load_ups() {
    auto uf = SafetensorsFile::open(g_ltx_dir / kUpsFile);
    const auto payload = payload_hash_of(content_tag(uf->path()) + ":ltx_ups");
    // Store, not handle — see load_conn().
    if (const auto warm = ltx_ups_cache().resident_copy(payload, device_, dtype_, lane_slot());
        ups_ && warm.valid()) {
        ups_token_ = warm.token();
    } else if (ups_) {
        unload_ups();
    }
    if (!ups_) {
        unload_text(); unload_conn(); unload_dit();
        ltx_ensure_vram(device_, 1200ull * 1024 * 1024, {}, "upsample");
        auto loaded = ltx_ups_cache().get(
            payload, device_, dtype_, "ltx_ups", "LTX-Upsampler",
            /*evict_priority=*/0.3, uf,
            [uf](LtxLatentUpsampler& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                m = LtxLatentUpsampler();
                m->load(*uf, dev, dt);
            },
            /*family=*/"ltx",
            /*min_bytes=*/nullptr,
            // HOST MASTER. Fixed structure, plain full load, no quantisation and
            // no streaming -- the same shape as the LTX VAE and both connectors,
            // which already master. COMPILE-VERIFIED ONLY: LTX is user-tested
            // (video is always i2v) and is not run from here.
            /*builder=*/[](LtxLatentUpsampler& m, torch::Device, c10::ScalarType) {
                m = LtxLatentUpsampler();
            });
        ups_ = loaded.model;
        ups_token_ = loaded.token;
    }
    return ups_;
}
void LtxPipeline::unload_ups() { ups_token_ = ledger::kInvalidToken; ups_ = LtxLatentUpsampler{nullptr}; }
bool LtxPipeline::ups_loaded() const { return static_cast<bool>(ups_); }

LtxVideoVAE& LtxPipeline::load_tae(std::size_t activation_bytes) {
    // The decode needs only the latent, so the DiT goes first — otherwise the
    // clip allocation lands on a card still holding 13.9 GiB of weights. These
    // run unconditionally: when the VAE is already resident the weights are a
    // no-op, but the caller's working set still has to be made room for.
    unload_text(); unload_conn(); unload_dit(); unload_ups();

    auto tf = bundle_.vae ? bundle_.vae : SafetensorsFile::open(ltx_vae_path());
    const auto payload = payload_hash_of(content_tag(tf->path()) + ":ltx_vae");
    // Store, not handle — see load_conn(). This is the same defect that made a
    // VAE_DECODE complete in 35 ms with no reload on job 30886666.
    // ...AND REFRESH THE TOKEN FROM THAT COPY.
    //
    // Checking residency but keeping the old token was half a fix. tae_token_ is
    // what stage_image_encode / stage_vae_decode pin with
    // (pin_hold(ltx_active({tae_token_}))), and the store can evict and
    // re-materialise a copy between jobs -- the new copy carries a NEW ledger
    // token. Reusing the warm handle with the stale token pins something that no
    // longer identifies the live entry, so the pin protects nothing and the
    // eviction planner is free to take the copy mid-stage.
    //
    // Measured, job 30892616: VAE_ENCODE started 03:22:25.879 and
    // `EVICT ltx:ltx_tae 'LTX-VAE'` landed 03:22:25.913 -- 34 ms INTO its own
    // encode, which then "completed" in 142 ms against nothing (a real guide
    // encode is 5-8 s). Same shape on 30892615.
    // THE GUARD MUST BE REFRESHED WITH THE TOKEN, for the same reason.
    //
    // tae_mu_ was only assigned inside the LOAD path, so on the warm path a lane
    // kept whatever mutex it acquired the last time IT loaded the VAE. The
    // shared-copy guard only serialises lanes if every lane locks the SAME
    // mutex -- the one living on the current DeviceCopy. After a re-materialise
    // (or simply for a lane that loaded it earlier) the pointers differ, each
    // lane locks its own dead mutex, and 587bd2f's serialisation silently does
    // NOTHING. Job 30893000 decoded with a warm TAE and no LOAD_VAE row at all,
    // so it ran entirely on this path.
    if (const auto warm = ltx_vae_cache().resident_copy(payload, device_, dtype_, lane_slot());
        tae_ && warm.valid()) {
        tae_token_ = warm.token();          // authoritative, per re-materialise
        tae_mu_    = warm.mutation_mu_ptr();
    } else if (tae_) {
        tae_token_ = ledger::kInvalidToken;
        tae_ = LtxVideoVAE{nullptr};
    }
    if (!tae_) {
        ltx_ensure_vram(device_, vram_coeff::kLtxTaeBytes, {}, "vae");
        auto loaded = ltx_vae_cache().get(
            payload, device_, dtype_, "ltx_tae", "LTX-VAE",
            /*evict_priority=*/0.5, tf,
            [tf](LtxVideoVAE& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                // Cold VAE disk read + H2D — its own LOAD_VAE row named by the file.
                ComponentLoadScope _ls(StageKind::LOAD_VAE,
                                       tf->path().filename().string());
                m = LtxVideoVAE();
                m->load(*tf, dev, dt);
            },
            /*family=*/"ltx", /*min_bytes=*/nullptr,
            // Host master (plan §2): fixed architecture, no LoRA, no
            // arch-dependent quantisation. Worth the most here of anywhere --
            // this is the family whose component set is ~34 GiB on disk, so a
            // re-read is the expensive thing the master removes.
            /*builder=*/[](LtxVideoVAE& m, torch::Device, c10::ScalarType) {
                m = LtxVideoVAE();
            });
        tae_ = loaded.model;
        tae_mu_ = loaded.mu;   // shared-copy guard (see ltx_pipeline.hpp)
        publish_writer_fence(tae_mu_, device_);
        tae_token_ = loaded.token;
    }

    // Now make room for the stage's own working set, pinning the weights we just
    // loaded so they are not evicted to fund their own activation. Best-effort
    // by design: the decode path degrades to spatial tiling when the full clip
    // will not fit, so a shortfall here must not throw the way the weights do.
    if (activation_bytes) {
        if (Gpu& card = Gpus::instance().card(device_.index()); card.has_ledger()) {
            const std::size_t avail = card.available_bytes();   // evict only the shortfall
            if (activation_bytes > avail)
                card.evict_for(activation_bytes - avail, {tae_token_});
            card.reclaim_pool_if_tight(activation_bytes);
        }
    }
    return tae_;
}
void LtxPipeline::unload_tae() { tae_token_ = ledger::kInvalidToken; tae_ = LtxVideoVAE{nullptr}; }
bool LtxPipeline::tae_loaded() const { return static_cast<bool>(tae_); }

// ---- stages --------------------------------------------------------------

torch::Tensor LtxPipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    // Report the ACTUAL text encoder (the Gemma file) on this TEXT_ENCODE row, not
    // the DiT name the stage's ModelRef label carries for scheduling identity.
    set_stage_model(ltx_gemma_path().filename().string());

    // ADMISSION FOR THE TEXT ENCODER. This site was MISSING ENTIRELY -- the audit
    // block above ltx_ensure_vram enumerates dit_sample / connect / upsample / vae
    // and simply does not mention text_encode, so the single LARGEST LTX component
    // (Gemma3-12B: ~8.9 GiB packed NVFP4, ~24.5 GiB dequantised on Ada) loaded with
    // no reserve, no eviction pass, and no protection at all.
    //
    // On a card LTX owned alone that was survivable; sharing with SDXL it is not.
    // Measured on Glucose (cuda:1, 31855 MiB) at 23:54:42 -- placement put
    // ltx_text_encode on a card holding 24502 MiB of SDXL residency, the family
    // switch released the pipeline OBJECTS but left sdxl:unet (5001 MiB) and its
    // CLIPs REGISTERED and resident, and load_text() then walked straight into
    // "allocate 20 MiB, free 16 MiB" -> ALLOCATOR OOM. Only the post-mortem hard
    // teardown actually freed them (23138 MiB across 9 entries), by which point the
    // stage had already failed non-retriably ("inputs consumed") and the job died.
    // Two such failures in a 12-minute window.
    //
    // Warm handling mirrors dit_sample exactly, and for the same reason: ask the
    // STORE whether we are resident, never the pipeline handle. If Gemma is already
    // warm we must declare it HARD-ACTIVE, or the planner is free to evict the very
    // encoder it is making room for -- a ~9 GiB cold reload to satisfy itself.
    auto gf_adm = bundle_.text_encoder ? bundle_.text_encoder
                                       : SafetensorsFile::open(ltx_gemma_path());
    const DeviceCopy warm_text = ltx_text_cache().resident_copy(
        payload_hash_of(content_tag(gf_adm->path()) + ":ltx_text"), device_, dtype_,
        lane_slot());
    ltx_ensure_vram(device_,
                    warm_text.valid()
                        ? vram_coeff::kLtxTextActBytes
                        : ltx_gemma_resident_bytes(device_) + vram_coeff::kLtxTextActBytes,
                    stage_keep_with({warm_text.token()}), "text_encode");

    auto te = load_text();   // strong ref for the stage — see stage_dit_sample
    // PIN THIS STAGE'S COMPONENTS FOR THE WHOLE STAGE.
    //
    // The reserve only runs on the LOAD path (inside `if (!x_)`), so a component
    // that is already warm was pinned by NOTHING for the entire stage that uses
    // it. With SDXL sharing the card, an SDXL admission would evict a warm LTX
    // component MID-STAGE and the stage kept running against freed storage --
    // no error, just corrupt output.
    //
    // Measured on prod job 30886666: `EVICT ltx:ltx_tae 'LTX-VAE'` at 23:29:06.497,
    // then VAE_DECODE at 23:29:11.747 completing in 35 ms with NO reload (a real
    // decode of that clip took 863 ms). It "decoded" against a dropped module.
    //
    // pin_hold is refcounted and released by the destructor, so this is a scope,
    // not a leak. Invalid tokens are skipped by pin_hold itself.
    const auto _pin = Gpus::instance().card(device_.index()).pin_hold(
        ltx_active({text_token_}));

    // The hidden stack is threaded EXPLICITLY from encode() into encode_audio()
    // — it used to travel through a member on the shared per-card module, which
    // two lanes could cross. Scoped so the ~385 MiB stack dies right after the
    // audio head consumes it, exactly as the old member reset did.
    // EXCLUSIVE across the encode: Gemma is a shared per-card copy (not
    // streamed, so slot 0 for every lane) and its forward is not a pure read.
    const SharedModuleGuard _te_lk(text_mu_, device_);
    record_module_stream(*te, device_);

    torch::Tensor v, a;
    {
        auto [ctx, hidden] = te->encode(req.positive_prompt, device_, dtype_);  // [1,T,4096]
        v = std::move(ctx);
        a = te->encode_audio(hidden, dtype_);                                   // [1,T,2048]
    }

    // CFG: the negative prompt becomes a SECOND BATCH ROW rather than a second
    // pass. Both rows then ride through the connector and the DiT together, so
    // the streamed block weights are read once per step instead of twice --
    // which on this pipeline is the difference between +0% and +100% wall clock,
    // since the step is dominated by moving weights over PCIe, not by compute.
    //
    // Guidance is meaningless on the distilled checkpoint (trained guidance-free,
    // cfg 1.0), so this only engages for the dev model.
    if (ltx_cfg_enabled(req)) {
        torch::Tensor vn, an;
        {
            auto [nctx, nhidden] = te->encode(req.negative_prompt, device_, dtype_);
            vn = std::move(nctx);
            an = te->encode_audio(nhidden, dtype_);
        }
        // The two prompts tokenise to different lengths; the connector emits a
        // fixed 1024 either way, but the raw projections must be padded to a
        // common length before they can share a batch.
        const int64_t T = std::max(v.size(1), vn.size(1));
        auto pad_to = [T](torch::Tensor t) {
            if (t.size(1) >= T) return t;
            return torch::constant_pad_nd(t, {0, 0, 0, T - t.size(1)}, 0.0);
        };
        v = torch::cat({pad_to(v), pad_to(vn)}, 0);                     // [2,T,4096]
        a = torch::cat({pad_to(a), pad_to(an)}, 0);                     // [2,T,2048]
    }
    // Packed as one tensor so the stage IO contract stays a single handle:
    // [1,T,6144] = video context ++ audio context, split again in stage_connect.
    // Both heads come from the same Gemma pass, so this costs nothing extra.
    {   auto _fp = torch::cat({v, a}, 2).contiguous();
        fingerprint("text_encode/ctx", _fp, text_token_);
        return _fp;
    }
}

torch::Tensor LtxPipeline::stage_connect(const GenerateParams&, const torch::Tensor& ctx) {
    torch::NoGradGuard ng;
    // Consumption-side fingerprint — compare against text_encode/ctx. See the
    // note in stage_dit_sample: producer-side lines cannot show a tensor that
    // was altered between stages.
    fingerprint("connect/IN.text", ctx, conn_token_);
    // Name the CONNECT row after the connector, not the DiT label.
    set_stage_model("LTX-Connector");
    auto packed = ctx.to(device_);
    auto v = packed.narrow(2, 0, LtxTextEncoderImpl::kContextDim).contiguous();
    auto a = packed.narrow(2, LtxTextEncoderImpl::kContextDim, kLtxAudioDim).contiguous();
    // Resolve BOTH connectors first, then pin, then forward. The pin has to
    // cover the forwards -- taking it afterwards protects nothing, which is
    // exactly the mistake this stage already made by having no pin at all.
    auto conn  = load_conn();   // strong ref for the stage — see stage_dit_sample
    auto& aconn = load_audio_conn();
    const auto _pin = Gpus::instance().card(device_.index())
                          .pin_hold(ltx_active({conn_token_, aconn_token_}));
    // EXCLUSIVE across both connector forwards — shared per-card copies.
    // Always conn THEN aconn, on every path, so two lanes cannot deadlock by
    // taking the pair in opposite orders.
    const SharedModuleGuard _c_lk(conn_mu_,  device_);
    const SharedModuleGuard _ac_lk(aconn_mu_, device_);
    record_module_stream(*conn,  device_);
    record_module_stream(*aconn, device_);
    auto v_in = v, a_in = a;
    v = conn->forward(v);
    a = aconn->forward(a);
    // Determinism probe, same shape as dit_sample's. The connector and the VAE
    // were fingerprinted at both ends but never checked for REPRODUCIBILITY —
    // a stage can hand on a tensor that matches hop-to-hop and still have
    // computed the wrong thing under a peer lane.
    {
        auto v2 = conn->forward(v_in);
        auto a2 = aconn->forward(a_in);
        const double dv = (v - v2).abs().max().item<double>();
        const double da = (a - a2).abs().max().item<double>();
        spdlog::log((dv > 0.0 || da > 0.0) ? spdlog::level::warn : spdlog::level::info,
                    "[ltx-det] lane={} connect repeat: v={:.3e} a={:.3e} {}",
                    lane_slot(), dv, da,
                    (dv > 0.0 || da > 0.0) ? "NON-DETERMINISTIC" : "reproducible");
    }
    {   auto _fp = torch::cat({v, a}, 2).contiguous();
        fingerprint("connect/ctx", _fp, conn_token_);
        return _fp;
    }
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

torch::Tensor LtxPipeline::stage_image_encode(const GenerateParams& req, const Geometry& geo) {
    torch::NoGradGuard ng;
    // I2V guide encode runs the VAE — name this VAE_ENCODE row after the VAE file.
    set_stage_model(ltx_vae_path().filename().string());
    if (req.init_image.empty())
        throw std::logic_error("ltx_image_encode: no init image (T2V DAGs must not emit this stage)");

    auto hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);   // [H,W,C] u8
    hwc = foxburrow::to_rgb_hwc(hwc);   // 1/2/3/4 channels -> RGB (see image_io)
    // Geometry is derived FROM this image (see ltx_native_geometry), so the
    // aspect already matches and this is a plain scale. The center-crop path
    // stays for the odd case where a caller pins a size that does not match.
    if (hwc.size(0) != geo.height || hwc.size(1) != geo.width)
        hwc = ltx_center_crop_resize(hwc, geo.height, geo.width);

    // The TAE works in [0,1], NOT [-1,1] — see ltx_tae.hpp. Feeding [-1,1] here
    // does not fail, it just encodes a washed-out frame.
    auto img = hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f);      // [3,H,W]

    auto tae = load_tae();   // strong ref for the stage — see stage_dit_sample
    // PIN THE TAE FOR THIS STAGE. This is the FIFTH LTX stage and it was missed by
    // the pass that added the other four -- whose commit message asserted "every
    // LTX stage now holds a real pin_hold" and enumerated text_encode, connect,
    // dit_sample and vae_decode. This one is on the I2V path, and video is ALWAYS
    // i2v, so the stage the claim missed is the one every video job runs.
    //
    // load_tae() protects nothing here: its ltx_ensure_vram sits inside `if (!tae_)`
    // (so a warm TAE reserves nothing) and its evict_for(..., {tae_token_}) block is
    // gated on activation_bytes != 0, which this caller does not pass. The outer
    // set_stage_keep is a planner HINT, not a pin (pipeline.hpp) -- it biases victim
    // choice and holds no refcount.
    //
    // Failure mode is the silent one: an SDXL admission drops the TAE between
    // load_tae() and tae->encode(), the encode runs against freed storage, and the
    // job returns a corrupt guide latent that the sampler then propagates into every
    // frame. No error, no crash -- just noise. Wan's identically-shaped stage has
    // held this pin all along.
    const auto _pin = Gpus::instance().card(device_.index()).pin_hold(
        ltx_active({tae_token_}));

    // Only the HALF-RES guide is produced. A full-resolution encode used to be packed
    // alongside it for "the refinement pass", but nothing ever consumed it: the sampler
    // unpacked it into g_full and then only ever applied g_base. That made every i2v job
    // pay a second, full-resolution VAE encode whose output was discarded.

    auto small = hwc;
    if (small.size(0) != geo.height / 2 || small.size(1) != geo.width / 2)
        // Already letterboxed to the target aspect above, so a plain resize
        // here is a pure scale and introduces no further distortion.
        small = lanczos_resize_u8(hwc, geo.blh * LtxVideoVAEImpl::kSpatialScale,
                                       geo.blw * LtxVideoVAEImpl::kSpatialScale);
    auto simg = small.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f);
    // EXCLUSIVE across the guide encode. Job 30890519's VAE_ENCODE overlapped
    // job 30890498's VAE_DECODE by 8 seconds on this one shared TAE.
    const SharedModuleGuard _tae_lk(tae_mu_, device_);
    record_module_stream(*tae, device_);
    auto base = tae->encode(simg.unsqueeze(0).unsqueeze(0).to(device_).to(dtype_))
                    .narrow(1, 0, 1).contiguous();                   // [1,1,128,blh,blw]

    // Flattened into the single StageBus slot the sampler unpacks by element count.
    {   // i2v guide latent — the DiT samples against this; garbage here is
        // the whole clip.
        auto _fp = base.flatten();
        fingerprint("image_encode/guide", _fp, tae_token_);
        return _fp;
    }
}

torch::Tensor LtxPipeline::stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                                            const torch::Tensor& ctx,
                                            const torch::Tensor& cond) {
    torch::NoGradGuard ng;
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
    auto gen = foxburrow::make_job_generator(device_, static_cast<uint64_t>(seed));

    auto packed = ctx.to(device_).to(dtype_);
    auto c  = packed.narrow(2, 0, LtxTextEncoderImpl::kContextDim).contiguous();
    auto ac = packed.narrow(2, LtxTextEncoderImpl::kContextDim, kLtxAudioDim).contiguous();
    // Two context rows means stage_text_encode built a negative branch for us.
    const bool  do_cfg    = (c.size(0) > 1);
    const double cfg_scale = static_cast<double>(req.cfg_scale);
    torch::Tensor latent;
    int dit_sharing = -1;

    // Single pass at the target resolution.
    {
        // BY VALUE, not by reference. load_dit() returns a reference to the
        // dit_ MEMBER; binding it as `auto&` means the sampler dereferences that
        // member for every one of its 8 steps, so anything that reassigns or
        // clears dit_ re-points the object being forwarded mid-stage.
        //
        // LtxDiT is a ModuleHolder — a shared_ptr — so copying costs one atomic
        // increment and buys a strong reference for the whole stage: the module
        // cannot be swapped underneath the loop, and the store's holder count
        // stays honest for the true duration of use rather than until the next
        // unload_dit(). Same reasoning as the other three loads below.
        auto dit = load_dit(req);
        // PIN THE DiT FOR THE WHOLE SAMPLING BLOCK.
        //
        // ltx_ensure_vram returns VOID -- it influences which entry the reserve
        // picks as a victim, and then holds nothing. So even after the active
        // set was corrected, the DiT was unprotected for the entire sample once
        // the reserve returned. That is the second half of the same defect: the
        // first half was an empty active set, this half is that there was never
        // a pin window at all.
        const auto _pin = Gpus::instance().card(device_.index())
                              .pin_hold(ltx_active({dit_token_}));
        // NO LOCK ON THE ORDINARY PATH — THIS IS WHY LANES DENOISE CONCURRENTLY.
        //
        // The DiT copy is SHARED by every lane on this card, and a resident
        // forward is now a PURE FUNCTION of its arguments and the (read-only)
        // weights: frame_rate and cond_tokens used to be stashed on the module
        // (frame_rate_, blocks_[i]->cond_tokens_) and are threaded through as
        // arguments instead. Concurrent reads of the same weights are safe, so N
        // lanes can sample at once out of ONE ~10 GiB copy.
        //
        // Two paths still carry mutable module state and MUST serialise:
        //
        //   stream_blocks — load_block/free_block re-seat block parameters in
        //                   place and drive a module-member BlockPrefetcher.
        //   cuda_graph    — the capture owns g_x_/g_ctx_/g_pos_ static I/O
        //                   buffers that every replay overwrites.
        //
        // Neither is active on a card that holds the DiT resident with graphs
        // off, which is the configuration this is tuned for; when either IS
        // active the guard orders both the host enqueue and the GPU work.
        // ...but "safe to read concurrently" is NOT "safe to read unguarded".
        // Taking no guard at all also skipped the CUDA event fence, so a lane
        // could read weights another lane's restore was still copying in on a
        // different stream. The SHARED mode keeps N lanes sampling at once out
        // of one copy while still ordering every one of them behind the last
        // write to it.
        // ONE DENOISE AT A TIME PER CARD.
        //
        // Exclusive unconditionally. The DiT is a single per-card copy, so this
        // mutex is per-GPU by construction: whichever lane holds it, the other
        // waits, and the CUDA event in the guard orders their kernels too.
        //
        // This is a containment decision, not a diagnosis. Two identical
        // forwards of this module — same weights, same inputs, with the
        // activation quantiser proven bit-identical at the GEMM boundary — still
        // return different results whenever a peer lane is running, and are
        // bit-exact when one runs alone. Everything reachable from here has been
        // measured and cleared: every individual op (mm, sdpa, element-wise,
        // rms_norm, the affine modulation, attn1, attn2, v2a, the audio norm,
        // ff_in) reproduces at the real shapes; the connector and the VAE
        // reproduce under the same load; no bus tensor changes between producer
        // and consumer; no DiT load overlaps a peer's sampling window. What is
        // left sits inside _scaled_mm_v2, and this stops shipping broken video
        // while that is pursued upstream.
        //
        // The cost is real and bounded: only the denoise serialises. text_encode,
        // connect, image_encode, vae_decode and encode_video keep their own
        // guards and still overlap across lanes, so a queued job's cheap stages
        // continue to fill the other lane.
        SharedModuleGuard dit_stream_lk(dit_mu_, device_,
                                        SharedModuleGuard::Mode::Exclusive);
        dit_sharing = dit_stream_lk.concurrent();   // guard dies before the fingerprint
        // IDENTITY OF WHAT WE ARE ACTUALLY FORWARDING.
        //
        // Every cross-lane theory so far has been argued from timing, because
        // nothing recorded WHICH module object and WHICH mutex each lane held.
        // Two lanes reporting the same mod= but different mu= means the guard is
        // a no-op and they are racing; different mod= means they are on separate
        // copies and the card is carrying two DiTs. Both are one grep away now
        // instead of being unprovable from logs.
        dit_mod_id_ = static_cast<const void*>(dit.get());
        dit_mu_id_  = static_cast<const void*>(dit_mu_.get());
        record_module_stream(*dit, device_);

        // DID THE WEIGHTS MOVE UNDER US?
        //
        // Every hypothesis so far has been argued from correlation. This settles
        // the central question directly: checksum a slice of the DiT's weights
        // before and after the sampling loop. If they differ across a denoise
        // that overlapped a peer, the shared module IS being written and "pure
        // read" is false. If they are identical, the weights are innocent and the
        // corruption entered through the inputs — which the l1 fingerprints on
        // ctx/guide then localise.
        //
        // One reduction over one parameter, next to 8 full transformer steps.
        // EVERY parameter, not one.
        //
        // The previous version sampled ps[ps.size()/2] alone and reported "w"
        // unchanged, which was used to clear the weights entirely. That was a
        // one-in-hundreds sample: a write to any other tensor was invisible to
        // it. Now that mm/sdpa/ew all measure bit-exact under two lanes while
        // only the DiT diverges, the shared weights are the last thing left that
        // the DiT touches and a plain matmul does not — so they get checked
        // properly.
        //
        // Two full passes over ~10 GiB of bf16 is a few ms of bandwidth against
        // an 8-step denoise, and it names the offending tensor instead of just
        // flagging that something moved.
        auto dit_param_sums = [&]() {
            torch::NoGradGuard ng;
            std::vector<double> out;
            for (const auto& p : dit->parameters(/*recurse=*/true)) {
                out.push_back((p.defined() && p.numel() > 0)
                    ? p.detach().to(torch::kFloat32).abs().sum().item<double>()
                    : 0.0);
            }
            return out;
        };
        const auto w_sums_before = dit_param_sums();
        const double w_before =
            w_sums_before.empty() ? 0.0
                                  : w_sums_before[w_sums_before.size() / 2];

        // FINGERPRINT THE INPUTS AT CONSUMPTION, NOT AT PRODUCTION.
        //
        // Every existing fingerprint measures a tensor as its producing stage
        // emits it. Nothing has ever measured what dit_sample actually READS.
        // That gap matters here: job 30925451's guide was fingerprinted at
        // image_encode (l1=5.2612e+04) and not consumed until 13 s later, after
        // its lane sat blocked on the VRAM reserve while the peer lane's
        // evictions ran. The denoise then produced std=0.507 against 0.916 for a
        // job with a byte-identical guide, identical weights and the same shape.
        //
        // If these l1s differ from the producing stage's, the tensor was altered
        // in transit through the StageBus and the corruption is a lifetime bug,
        // not a compute bug. If they match, the inputs are clean and the fault
        // is inside the sampling loop itself.
        // `cond` is the PACKED guide exactly as image_encode emitted it, so its
        // l1 is directly comparable to that stage's own line; `ctx` likewise
        // against connect/ctx.
        if (cond.defined() && cond.numel() > 0)
            fingerprint("dit_sample/IN.guide", cond, dit_token_);
        fingerprint("dit_sample/IN.ctx", ctx, dit_token_);
        // The two SLICES the DiT actually cross-attends to. `ctx` above is the
        // packed tensor; c and ac are narrow()+contiguous() views of it, and the
        // audio half has never been measured at all despite audio being on by
        // default and the audio connector being the most-evicted component on
        // the card (818 restores in one 3-hour run).
        fingerprint("dit_sample/IN.c",  c,  dit_token_);
        fingerprint("dit_sample/IN.ac", ac, dit_token_);
        // Variation seed via the shared helper, as every other family does.
        // subseed/subseed_strength are parsed with no family gate, so they
        // reach LTX regardless and a bare randn dropped them silently. At
        // strength 0 this is the same single randn off `gen`. Only the VIDEO
        // latent is blended: the audio latents below are denoised alongside and
        // then discarded, so a variation on them would change nothing visible.
        auto x5 = foxburrow::build_init_noise_for(
            gen, req.subseed, req.subseed_strength,
            {1, geo.lt, C, geo.blh, geo.blw}, device_);
        auto tok = ltx_patchify(x5.to(dtype_));
        auto x = tok.tokens.to(torch::kFloat32);

        // Audio latents are denoised alongside the video and then thrown away.
        // This model is an AV transformer: every block feeds an audio-to-video
        // cross-attention residual into the video stream, and running it with a
        // dead audio input costs the video its per-frame temporal anchor —
        // which is what made subjects twitch in place instead of moving.
        auto ax = torch::randn({1, LtxAudioGeom::num_latents(geo.frames, geo.fps),
                                LtxAudioGeom::kFeatures}, gen,
                               torch::TensorOptions().device(device_).dtype(torch::kFloat32));

        const double gm = 1.0 - kGuideStrength;

        const bool use_ltxv = ltx_scheduler_is_ltxv(req.scheduler);
        spdlog::info("[ltx] schedule: {} ({} steps, scheduler='{}')",
                     use_ltxv ? "ltxv-formula" : "distilled-manual",
                     req.steps, req.scheduler);
        const auto sig = ltx_sigmas(req.steps, geo.base_tokens(),
                                    0.95, 2.05, true, 0.1,
                                    /*manual_8step_ladder=*/!use_ltxv);
        for (int i = 0; i < req.steps; ++i) {
            const double s_i = sig[static_cast<std::size_t>(i)], s_n = sig[static_cast<std::size_t>(i) + 1];
            // Guide blends into the model INPUT and back onto the denoised
            // OUTPUT; the running x stays unmasked (KSamplerX0Inpaint).
            auto x_in = x;
            if (g_base.defined()) {
                x_in = x.clone();
                x_in.narrow(1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
            }
            // FOXBURROW_LTX_AUDIO=0 runs the video-only forward, for isolating
            // whether the audio stream is what destabilises long clips.
            if (!ltx_audio_enabled()) {
                auto v0 = dit->forward(x_in.to(dtype_), c, s_i, tok.pos,
                                       static_cast<double>(geo.fps),
                                       g_base.defined() ? n_base : 0,
                                       (1.0 - kGuideStrength) * s_i).to(torch::kFloat32);
                auto den0 = x_in - v0 * s_i;
                if (g_base.defined())
                    den0.narrow(1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
                if (s_n <= 0.0) { x = den0; }
                else {
                    const auto a0 = ltx_ancestral_step(s_i, s_n, kLtxEta);
                    auto d0 = (x - den0 * a0.alpha_s) / s_i;
                    x = den0 * a0.alpha_t + d0 * a0.sigma_down;
                    if (a0.sigma_up > 0.0) x = x + torch::randn_like(x, gen) * (a0.alpha_t * a0.sigma_up);
                }
                continue;
            }
            // One batched forward covering both branches when CFG is on.
            auto xb  = do_cfg ? torch::cat({x_in, x_in}, 0) : x_in;
            auto axb = do_cfg ? torch::cat({ax, ax}, 0)     : ax;
            auto r = dit->forward_av_graphed(xb.to(dtype_), axb.to(dtype_), c, ac, s_i, tok.pos,
                                             static_cast<double>(geo.fps),
                                             g_base.defined() ? n_base : 0,
                                             (1.0 - kGuideStrength) * s_i);
            auto v = r.first.to(torch::kFloat32);
            // IS THE FORWARD ITSELF REPRODUCIBLE RIGHT NOW?
            //
            // This is the branch that actually runs — ltx_audio_enabled()
            // defaults TRUE, so the video-only path above is dead code on every
            // prod job, and instrumenting it (as the first attempt did) measures
            // nothing.
            //
            // Everything upstream is provably clean: inputs byte-identical with
            // distinct storage, weights bit-identical and never written, every
            // bus hop matching on l1 and ptr. Yet the latent halves in energy
            // whenever a peer runs. That leaves the compute itself. Repeat step 0
            // with the SAME inputs and the SAME weights — a deterministic forward
            // must return the same tensor. If it does not, the corruption is a
            // race inside the forward and nothing upstream matters.
            //
            // Step 0 only: one extra forward out of req.steps.
            if (i == 0) {
                // Re-run step 0 with a per-block trace on BOTH forwards so the
                // first diverging block is named. `r` above ran untraced, so
                // trace a fresh pair here rather than reusing it.
                std::vector<double> ta, tb;
                ltx_block_trace_begin(&ta);
                auto ra2 = dit->forward_av_graphed(xb.to(dtype_), axb.to(dtype_), c, ac,
                                                   s_i, tok.pos,
                                                   static_cast<double>(geo.fps),
                                                   g_base.defined() ? n_base : 0,
                                                   (1.0 - kGuideStrength) * s_i);
                ltx_block_trace_end();
                ltx_block_trace_begin(&tb);
                auto rb2 = dit->forward_av_graphed(xb.to(dtype_), axb.to(dtype_), c, ac,
                                                   s_i, tok.pos,
                                                   static_cast<double>(geo.fps),
                                                   g_base.defined() ? n_base : 0,
                                                   (1.0 - kGuideStrength) * s_i);
                ltx_block_trace_end();
                int first_bad = -1;
                for (std::size_t bi = 0; bi < std::min(ta.size(), tb.size()); ++bi) {
                    if (ta[bi] != tb[bi]) { first_bad = static_cast<int>(bi); break; }
                }
                spdlog::log(first_bad >= 0 ? spdlog::level::warn : spdlog::level::info,
                            "[ltx-trace] lane={} blocks={} first_divergent_block={} "
                            "{}", lane_slot(), ta.size(), first_bad,
                            first_bad >= 0
                                ? fmt::format("a={:.9e} b={:.9e}",
                                              ta[static_cast<std::size_t>(first_bad)],
                                              tb[static_cast<std::size_t>(first_bad)])
                                : "identical through all blocks");
                ltx_block_diag_arm();   // first block of the repeat reports [ltx-blk]
                auto rb = dit->forward_av_graphed(xb.to(dtype_), axb.to(dtype_), c, ac,
                                                  s_i, tok.pos,
                                                  static_cast<double>(geo.fps),
                                                  g_base.defined() ? n_base : 0,
                                                  (1.0 - kGuideStrength) * s_i);
                const double d = (r.first.to(torch::kFloat32)
                                  - rb.first.to(torch::kFloat32)).abs().max().item<double>();

                // WHICH LAYER OF THE STACK IS UNSAFE?
                //
                // The forward diverging tells us the compute races, not where.
                // These three probes bracket it, all on this lane's stream with
                // the peer running:
                //
                //   mm  — a plain bf16 GEMM through cuBLAS. Non-zero here means
                //         no matmul on this box is safe under two lanes and the
                //         DiT is merely the biggest victim.
                //   sdpa— scaled_dot_product_attention, the other heavy kernel
                //         family in the block, with its own workspace/backend
                //         selection.
                //   ew  — pure element-wise. Non-zero even here would mean
                //         memory itself is aliasing, not any one library.
                double d_mm = -1.0, d_sdpa = -1.0, d_ew = -1.0;
                try {
                    auto o = torch::TensorOptions().dtype(dtype_).device(device_);
                    auto A = torch::randn({1024, 1024}, o);
                    auto B2 = torch::randn({1024, 1024}, o);
                    d_mm = (A.matmul(B2) - A.matmul(B2)).abs().max().item<double>();

                    auto q = torch::randn({1, 8, 1024, 64}, o);
                    auto k = torch::randn({1, 8, 1024, 64}, o);
                    auto vv = torch::randn({1, 8, 1024, 64}, o);
                    d_sdpa = (at::scaled_dot_product_attention(q, k, vv)
                              - at::scaled_dot_product_attention(q, k, vv))
                                 .abs().max().item<double>();

                    auto E = torch::randn({4096, 1024}, o);
                    d_ew = ((E * 1.5 + 0.25).sigmoid() - (E * 1.5 + 0.25).sigmoid())
                               .abs().max().item<double>();
                } catch (const std::exception& e) {
                    spdlog::warn("[ltx-det] probe alloc failed: {}", e.what());
                }

                spdlog::log(d > 0.0 ? spdlog::level::warn : spdlog::level::info,
                            "[ltx-det] lane={} step0 forward repeat: maxabsdiff={:.6e} "
                            "sharing={} {} | mm={:.3e} sdpa={:.3e} ew={:.3e}",
                            lane_slot(), d, dit_sharing,
                            d > 0.0 ? "NON-DETERMINISTIC" : "reproducible",
                            d_mm, d_sdpa, d_ew);
            }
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
                    const double f = (pred.std().item<double>() > 0.0)
                        ? v_c.std().item<double>() / pred.std().item<double>() : 1.0;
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
                    const auto aa = ltx_ancestral_step(s_i, s_n, kLtxEta);
                    auto ad = (ax - a_den * aa.alpha_s) / s_i;
                    ax = a_den * aa.alpha_t + ad * aa.sigma_down;
                }
            }
            auto den = x_in - v * s_i;
            if (g_base.defined())
                den.narrow(1, 0, n_base).mul_(gm).add_(g_base * (1.0 - gm));
            if (s_n <= 0.0) { x = den; }
            else {
                const auto a = ltx_ancestral_step(s_i, s_n, kLtxEta);
                auto d = (x - den * a.alpha_s) / s_i;
                x = den * a.alpha_t + d * a.sigma_down;
                if (a.sigma_up > 0.0) x = x + torch::randn_like(x, gen) * (a.alpha_t * a.sigma_up);
            }
        }
        latent = ltx_unpatchify(x.to(dtype_), geo.lt, geo.blh, geo.blw);
        const auto w_sums_after = dit_param_sums();
        dit_w_before_ = w_before;
        dit_w_after_  = w_sums_after.empty()
                          ? 0.0 : w_sums_after[w_sums_after.size() / 2];
        int changed = 0, first_idx = -1;
        double first_delta = 0.0;
        if (w_sums_after.size() == w_sums_before.size()) {
            for (std::size_t i = 0; i < w_sums_after.size(); ++i) {
                if (w_sums_after[i] != w_sums_before[i]) {
                    ++changed;
                    if (first_idx < 0) {
                        first_idx = static_cast<int>(i);
                        first_delta = w_sums_after[i] - w_sums_before[i];
                    }
                }
            }
        }
        if (changed > 0) {
            // Name the tensor: parameters() and named_parameters() enumerate in
            // the same order, so the index maps straight to a key.
            std::string nm = "?";
            {
                const auto named = dit->named_parameters(/*recurse=*/true);
                if (first_idx >= 0 && first_idx < static_cast<int>(named.size()))
                    nm = named[static_cast<std::size_t>(first_idx)].key();
            }
            spdlog::warn("[ltx-id] lane={} DiT WEIGHTS CHANGED DURING SAMPLE: "
                         "{} of {} params moved; first='{}' (idx {}) delta={:.3e} "
                         "— the shared module was written while this lane forwarded it",
                         lane_slot(), changed, w_sums_after.size(), nm, first_idx,
                         first_delta);
        }
    }

    fingerprint("dit_sample/latent", latent, dit_token_, dit_sharing);
    spdlog::info("[ltx-id] lane={} dit_sample: mod={} mu={} tok={} sharing={} "
                 "w={:.6e}{}",
                 lane_slot(), dit_mod_id_, dit_mu_id_, dit_token_, dit_sharing,
                 dit_w_before_,
                 dit_w_before_ == dit_w_after_ ? "" : " WEIGHTS-CHANGED");
    return latent;
}

torch::Tensor LtxPipeline::stage_vae_decode(const GenerateParams&, const Geometry&,
                                            const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    // Name this VAE_DECODE row after the VAE file (not the DiT label).
    set_stage_model(ltx_vae_path().filename().string());
    // Consumption-side: compare against dit_sample/latent. A mismatch here means
    // the latent was altered between the denoise and the decode — the hop where
    // a lane most often sits waiting while a peer evicts, and the one nothing
    // has ever measured.
    fingerprint("vae_decode/IN.latent", latent, tae_token_);
    auto z = latent.to(device_);
    // PIN THIS STAGE'S COMPONENTS FOR THE WHOLE STAGE.
    //
    // The reserve only runs on the LOAD path (inside `if (!x_)`), so a component
    // that is already warm was pinned by NOTHING for the entire stage that uses
    // it. With SDXL sharing the card, an SDXL admission would evict a warm LTX
    // component MID-STAGE and the stage kept running against freed storage --
    // no error, just corrupt output.
    //
    // Measured on prod job 30886666: `EVICT ltx:ltx_tae 'LTX-VAE'` at 23:29:06.497,
    // then VAE_DECODE at 23:29:11.747 completing in 35 ms with NO reload (a real
    // decode of that clip took 863 ms). It "decoded" against a dropped module.
    //
    // pin_hold is refcounted and released by the destructor, so this is a scope,
    // not a leak. Invalid tokens are skipped by pin_hold itself.
    // THE PIN CANNOT BE TAKEN HERE -- it used to be, and it protected NOTHING.
    //
    // tae_token_ is only assigned by load_tae(), which this stage does not call
    // until the cost model below has sized the decode. On a COLD VAE the token
    // is still kInvalidToken at this point, ltx_active() drops invalid tokens,
    // and pin_hold() therefore received an EMPTY SET for the entire decode --
    // precisely the failure the comment above cites from job 30886666. Even on a
    // warm VAE the token could name a copy the store had since re-materialised.
    //
    // Resolve first, pin second: the pin now lives immediately after
    // load_tae(full_cost) below, where the token is authoritative. It also must
    // not be held ACROSS load_tae, whose reserve deliberately evicts the
    // finished DiT/connectors to fund an untiled decode.

    // Decode peak scales with (pixel frames x frame area) and is the largest
    // single allocation in the whole job -- 73 frames at 960x544 measured
    // 13.4 GiB, which is already most of a 16 GiB card, and it grows linearly
    // with length. Tile spatially once it stops fitting, so longer clips and
    // bigger frames degrade in speed instead of dying on an OOM.
    const int64_t lt = z.size(1), lh = z.size(3), lw = z.size(4);
    const int64_t px_frames = 8 * lt - 7;

    // One authority for the requirement, same as SDXL's decode: max(measured
    // peak for this exact shape, conservative formula seed). The formula is
    // only the floor -- the probe below ratchets it to reality after one run.
    Gpu& vcard = Gpus::instance().card(device_.index());
    auto* vreg = vcard.peaks();
    const auto cost_for = [&](int64_t h_lat, int64_t w_lat) -> std::size_t {
        const StagePeakMeter::Key k{"ltx:vae_decode",
                                    hash_shape({px_frames, h_lat, w_lat})};
        const std::size_t seed = cost_formulas::ltx_vae_decode_activation_bytes(
            static_cast<int>(px_frames), static_cast<int>(h_lat),
            static_cast<int>(w_lat), dtype_);
        if (!vreg) return seed;
        return vram_cost::resolve(*vreg, k, seed, vram_coeff::kLtxTaeBytes)
                   .transient_bytes;
    };
    const std::size_t full_cost = cost_for(lh, lw);

    // The DiT, connectors and text encoder are ALL done with this job — the
    // decode needs only the VAE. So reserve the FULL untiled decode working set
    // up front and let the ledger evict those finished models (min-subset,
    // coldest-first, keeping only tae_token_) to fund it. That hands the decode
    // the whole card, so it runs in ONE untiled pass (what ComfyUI does at this
    // resolution) instead of being throttled to tiny 8-latent tiles by weights
    // it no longer needs. The small-tile path does 10x+ the VAE forwards + blend
    // passes and is far slower than the reload it "saves" — and loads are pinned
    // + cheap now anyway. Reading available_bytes() AFTER this reserve is
    // deliberate: reading it before eviction sees a card still full of
    // about-to-be-freed weights and mis-sizes the decode to the floor tile when
    // 15+ GiB frees moments later.
    auto vae = load_tae(full_cost);

    // NOW pin, with the token load_tae() just made authoritative, and hold the
    // shared-copy guard for the whole decode (tiled or not, including the
    // OOM-retry loop below, which re-runs the forward at a smaller tile).
    const auto _pin = Gpus::instance().card(device_.index()).pin_hold(
        ltx_active({tae_token_}));
    const SharedModuleGuard _tae_lk(tae_mu_, device_);
    record_module_stream(*vae, device_);

    const std::size_t avail = vreg ? vcard.available_bytes() : 0;

    // TILING IS OPT-IN PER CARD ([GPU-...] ltx_tiled_decode, default false).
    //
    // Tiling is not free quality: the decoder's convs use padding({0,1,1}) —
    // ZERO spatial padding — so every tile computes its border against zeros
    // instead of its neighbour's content, and the damage grows as the tile
    // shrinks. Measured on one clip: a 20-latent tile looked right, a 14-latent
    // tile (same job, less free VRAM) was visibly softer.
    //
    // The decode is the LAST stage of the job — DiT, connectors and text encoder
    // are all finished — so there is 15+ GiB of dead weight on the card that can
    // simply be evicted. load_tae(full_cost) above already asked for the untiled
    // working set; when tiling is off we ask AGAIN and harder, taking anything
    // not pinned, because one reload on the NEXT job is a better trade than a
    // permanently softer clip on this one.
    // TILING IS THE FALLBACK WHEN UNTILED IS PHYSICALLY IMPOSSIBLE.
    //
    // ltx_tiled_decode=false means "prefer eviction over tiling", NOT "never
    // tile" — eviction cannot conjure memory the card does not have. Measured:
    // `untiled decode needs 49.1 GiB, 24.7 GiB free` on a 31.3 GiB card. The
    // stage dutifully evicted 24.5 GiB, still could not allocate 4.7 GiB, OOMed,
    // and — because ltx_dit_sample is retriable — requeued and did it again.
    // Four attempts at ~73 s each on job 30895624, holding the ltx:1 slot the
    // whole time so every later video (30895943) queued behind a job that could
    // never finish.
    //
    // So: honour the preference only when the decode can actually fit the
    // card's BUDGET once everything else is gone. Past that it is tile or fail,
    // and a tiled clip beats an infinite retry loop.
    const std::size_t decode_ceiling = vcard.budget_bytes();
    const bool untiled_impossible = decode_ceiling > 0 && full_cost > decode_ceiling;
    if (untiled_impossible && !ltx_tiled_decode_allowed(device_.index())) {
        spdlog::warn("[ltx] untiled decode needs {:.1f} GiB but cuda:{} tops out at "
                     "{:.1f} GiB — TILING anyway (ltx_tiled_decode=false cannot be "
                     "honoured; eviction does not create VRAM)",
                     full_cost / 1073741824.0, device_.index(),
                     decode_ceiling / 1073741824.0);
    }
    const bool may_tile = ltx_tiled_decode_allowed(device_.index()) || untiled_impossible;
    if (vreg && full_cost > avail && !may_tile) {
        const std::size_t deficit = full_cost - avail;
        spdlog::info("[ltx] untiled decode needs {:.1f} GiB, {:.1f} GiB free — "
                     "evicting {:.1f} GiB (tiling disabled for cuda:{})",
                     full_cost / 1073741824.0, avail / 1073741824.0,
                     deficit / 1073741824.0, device_.index());
        // Keep ONLY the VAE we are about to decode with; everything else on this
        // card is fair game.
        vcard.evict_for(deficit, ltx_active({tae_token_}));
        vcard.reclaim_pool_if_tight(full_cost);
    }
    const std::size_t avail_after = (vreg && !may_tile) ? vcard.available_bytes() : avail;

    torch::Tensor px;
    if (vreg && full_cost > avail_after && may_tile) {
        // Report VAE_DECODE_TILED (not VAE_DECODE) when the decode actually tiled —
        // VRAM-driven, matching how SDXL distinguishes the two in queue_stages.
        // (This comment used to name Anima as well; Anima did NOT do this until
        // it was fixed alongside Z-Image — LTX and SDXL were the only two
        // honouring the contract.)
        set_stage_kind(StageKind::VAE_DECODE_TILED);
        // We only reach here AFTER the full_cost reserve above has evicted every
        // finished model — eviction is ALWAYS preferred over tiling (a reload is far
        // cheaper than the extra VAE forwards + blends a small tile costs). Now make
        // the decode NEVER OOM: pick the largest tile whose modeled cost fits what
        // eviction left, then — if it still OOMs because the cost model under-counts
        // the tail — free the failed pass and retry at a smaller tile, all the way
        // down to a 2-latent floor (overlap 1, step 1). The per-tile working set
        // shrinks with the tile, so a small enough tile always fits.
        // Largest square tile (latent units) whose modeled cost fits what eviction left,
        // capped at the actual latent extent (no point tiling larger than the image). Step
        // DOWN by 2 rather than halving, so we use the headroom instead of dropping straight
        // to the next power of two — e.g. a card with room for a 24-latent tile (4 tiles)
        // must not be throttled to 16 (9 tiles) by a coarse halve. The OOM-retry below still
        // halves as a safe backstop if the cost model under-counts the tail.
        const int64_t max_tile = std::max<int64_t>(2, std::max(lh, lw));
        int64_t tile = std::min<int64_t>(32, max_tile);
        while (tile > 2 && cost_for(tile, tile) > avail) tile -= 2;
        if (tile < 2) tile = 2;
        while (true) {
            // Overlap tracks the tile (never >= it, or decode_tiled's guard trips):
            // a quarter keeps the feather ratio the 32 case was tuned at; the 2-latent
            // floor uses overlap 1 (step 1).
            // (Overlap left at tile/4. A wider feather was tried when the tiled
            // clip showed tile-aligned artefacts, on the theory that it was a
            // receptive-field seam — but the artefacts were SHIFTS IN THE
            // CORRUPTION per tile, not hard borders at the joins. That is what
            // ONE broken decode looks like applied N times: decode_tiled calls
            // decode() per tile, so a decode that skipped un-normalisation
            // corrupts each tile independently and the variation lands on tile
            // boundaries. Tiling was never the fault; widening the feather would
            // have cost VRAM and hidden nothing.)
            const int64_t overlap = std::max<int64_t>(1, tile / 4);
            spdlog::info("[ltx] tiled VAE decode: {} latent tile, {} overlap "
                         "(untiled needs {:.1f} GiB, {:.1f} GiB free)",
                         tile, overlap, full_cost / 1073741824.0, avail / 1073741824.0);
            try {
                StagePeakMeter::Probe probe(*vreg,
                                            StagePeakMeter::Key{"ltx:vae_decode",
                                                                hash_shape({px_frames, tile, tile})});
                px = vae->decode_tiled(z, tile, overlap);
                break;
            } catch (const std::exception& e) {
                if (tile <= 2 || !foxburrow::is_cuda_oom(e)) throw;
                // Floor at 2: an odd tile (e.g. 3) would integer-halve to 1, and
                // decode_tiled(1) trips a TORCH_CHECK on the tile lattice — masking the
                // OOM as a non-retryable error. Dropping to 2 then throwing the real OOM
                // at tile<=2 keeps it an honest, retryable OOM.
                const int64_t smaller = std::max<int64_t>(2, tile / 2);
                spdlog::warn("[ltx] tiled VAE decode OOM at {} latent tile — freeing "
                             "and retrying at {}", tile, smaller);
                release_free_vram();   // drop the failed pass's fragments before retry
                tile = smaller;
            }
        }
    } else {
        std::optional<StagePeakMeter::Probe> probe;
        if (vreg)
            probe.emplace(*vreg,
                          StagePeakMeter::Key{"ltx:vae_decode", hash_shape({px_frames, lh, lw})});
        px = vae->decode(z);                             // [1, 8T-7, 3, H, W] in [0,1]
        // Determinism probe on the stage that actually makes the pixels. If the
        // decode does not reproduce under a peer lane, the video is corrupt no
        // matter how clean the latent is — and the latent's low std would have
        // been a symptom I misread as the cause.
        {
            auto px2 = vae->decode(z);
            const double d = (px - px2).abs().max().item<double>();
            spdlog::log(d > 0.0 ? spdlog::level::warn : spdlog::level::info,
                        "[ltx-det] lane={} vae_decode repeat: maxabsdiff={:.3e} {}",
                        lane_slot(), d,
                        d > 0.0 ? "NON-DETERMINISTIC" : "reproducible");
        }
    }
    {   auto _fp = px.squeeze(0).clamp(0.0f, 1.0f).contiguous();
        fingerprint("vae_decode/pixels", _fp, tae_token_);
        return _fp;
    }
}

std::vector<std::uint8_t> LtxPipeline::stage_encode_video(const GenerateParams& req,
                                                          const Geometry& geo,
                                                          const torch::Tensor& clip) {
    // Consumption-side: compare against vae_decode/pixels. This is the LAST
    // point the frames are a tensor we can measure — anything wrong past here is
    // in the encoder, not in the pipeline.
    fingerprint("encode_video/IN.pixels", clip, tae_token_);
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
