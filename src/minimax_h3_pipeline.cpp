#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/component_model.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/cost_model.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/module_load.hpp"   // stream_component -- the one fit decision
#include "foxburrow/image_io.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/runtime_tuning.hpp"   // [defaults] always_stream (INI, never env)
#include "foxburrow/fbcache.hpp"          // First-Block-Cache step skipping
#include "foxburrow/h3_attn_profile.hpp"  // sparse-attention feasibility probe
#include "foxburrow/h3_vdn.hpp"           // VDN hybrid attention: load + per-denoise geometry
#include "foxburrow/sampler.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/video_encoder.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {

constexpr std::size_t MiB = 1024ull * 1024;

std::filesystem::path g_h3_dir = "models/minimax_h3";

// One process-wide cache per component, so the VRAM ledger sees H3 residency and
// can evict ACROSS families. Holding the modules privately on the pipeline is
// what made LTX report tracked=0 against 14.7 GiB of untracked memory.
ComponentStore<MinimaxH3TextEncoder>& h3_text_cache() {
    static ComponentStore<MinimaxH3TextEncoder> inst; return inst;
}
ComponentStore<MinimaxH3DiT>& h3_dit_cache() {
    static ComponentStore<MinimaxH3DiT> inst; return inst;
}
ComponentStore<MinimaxH3VideoVAE>& h3_vvae_cache() {
    static ComponentStore<MinimaxH3VideoVAE> inst; return inst;
}
ComponentStore<MinimaxH3AudioVAE>& h3_avae_cache() {
    static ComponentStore<MinimaxH3AudioVAE> inst; return inst;
}

// The tokenizer is a pure CPU table shared by every lane; load it once.
std::shared_ptr<const Qwen3Tokenizer> h3_tokenizer() {
    static std::mutex mutex;
    static std::filesystem::path cached_path;
    static std::optional<FileVersion> cached_version;
    static std::shared_ptr<const Qwen3Tokenizer> cached;
    const auto path = h3_tokenizer_path();
    const auto version = FileVersion::read(path);
    if (!version) throw std::runtime_error("H3 tokenizer file is unavailable: " + path.string());
    std::lock_guard lock(mutex);
    if (cached && cached_path == path && cached_version == version) return cached;
    auto tokenizer = std::make_shared<Qwen3Tokenizer>(Qwen3Tokenizer::load(path));
    if (FileVersion::read(path) != version)
        throw std::runtime_error("H3 tokenizer changed during CPU preparation");
    cached_path = path; cached_version = version; cached = std::move(tokenizer);
    return cached;
}

// budget_fraction_is_large() is deleted. It gated "is this ask a big enough
// slice of the card (>=25%) to be worth dumping the allocator's held pool
// first?" -- a question that only exists when freeing memory is expensive and
// coarse. The arena frees at the granularity of the thing being freed, so
// there is no pool to dump and no threshold at which dumping it pays.

std::unordered_set<TenantId> h3_active(std::initializer_list<TenantId> ts) {
    std::unordered_set<TenantId> s;
    for (auto t : ts) if (t != kNoTenant) s.insert(t);
    return s;
}

// The reference's ModelSamplingDiscreteFlow ladder: t descends linearly from 1
// to 0 and each sigma is that t under the video shift. sigma_0 is exactly 1 (the
// shift cancels there), which is what makes pure noise the correct initial state.
// Regularized incomplete beta I_x(a,b), via the Numerical Recipes continued
// fraction. Needed because the reference scheduler is scipy.stats.beta.ppf and
// there is no scipy here.
double h3_betacf(double a, double b, double x) {
    constexpr int kMaxIt = 200;
    constexpr double kEps = 3.0e-14, kFpMin = 1.0e-300;
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < kFpMin) d = kFpMin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= kMaxIt; ++m) {
        const double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c; if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c; if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) break;
    }
    return h;
}

double h3_betai(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
                               + a * std::log(x) + b * std::log1p(-x));
    return (x < (a + 1.0) / (a + b + 2.0)) ? bt * h3_betacf(a, b, x) / a
                                           : 1.0 - bt * h3_betacf(b, a, 1.0 - x) / b;
}

// scipy.stats.beta.ppf by bisection. I_x is monotone in x, so 80 halvings pin it
// to ~1e-24 -- far past what rint() to a 1000-entry table can resolve.
double h3_beta_ppf(double p, double a, double b) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (h3_betai(a, b, mid) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// ComfyUI's beta_scheduler, 1:1. The turbo LoRA's release notes specify
// "6-8 steps Euler + Beta"; `simple` spaces its samples uniformly in t, Beta
// concentrates them toward both ends, which is what a step-distilled model was
// trained against. At 8 steps the two ladders differ substantially in the tail
// -- simple's last step falls 0.632 -> 0 where Beta's falls 0.425 -> 0.
//
// Duplicate indices are DROPPED, exactly as the reference does, so a low step
// count can yield fewer sigmas than requested rather than repeating one.
std::vector<double> h3_sigmas_beta(int steps, double shift,
                                   double alpha = 0.6, double beta = 0.6) {
    // The reference indexes model_sampling.sigmas, a 1000-entry table of
    // time_snr_shift(shift, (i+1)/1000).
    constexpr int kTable = 1000;
    auto table = [&](int i) {
        const double t = static_cast<double>(i + 1) / kTable;
        return shift * t / (1.0 + (shift - 1.0) * t);
    };
    std::vector<double> out;
    const int total = kTable - 1;
    int last = -1;
    for (int x = 0; x < steps; ++x) {
        // 1 - linspace(0, 1, steps, endpoint=False)
        const double p = 1.0 - static_cast<double>(x) / static_cast<double>(steps);
        const int idx = static_cast<int>(std::nearbyint(h3_beta_ppf(p, alpha, beta) * total));
        if (idx == last) continue;
        last = idx;
        out.push_back(table(std::clamp(idx, 0, kTable - 1)));
    }
    out.push_back(0.0);
    return out;
}

std::vector<double> h3_sigmas(int steps, double shift) {
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        out.push_back(shift * t / (1.0 + (shift - 1.0) * t));
    }
    return out;
}

// comfy.utils.common_upscale(..., "center"): centre-CROP to the target aspect,
// then resize. Deliberately NOT a letterbox — bars are content the model has to
// reconcile against generated frames that do not have them.
torch::Tensor h3_center_crop_resize(const torch::Tensor& src_hwc,
                                    int64_t out_h, int64_t out_w) {
    const int64_t H = src_hwc.size(0), W = src_hwc.size(1);
    const double want = static_cast<double>(out_w) / static_cast<double>(out_h);
    const double have = static_cast<double>(W) / static_cast<double>(H);
    int64_t ch = H, cw = W, y = 0, x = 0;
    if (have > want) { cw = static_cast<int64_t>(std::llround(H * want)); x = (W - cw) / 2; }
    else if (have < want) { ch = static_cast<int64_t>(std::llround(W / want)); y = (H - ch) / 2; }
    auto crop = src_hwc.narrow(0, y, ch).narrow(1, x, cw).contiguous();
    return lanczos_resize_u8(crop, out_h, out_w);
}

torch::Tensor h3_randn(at::IntArrayRef shape, std::int64_t seed, torch::Device dev) {
    // CPU generator so a given seed reproduces regardless of which card runs it.
    auto gen = at::detail::createCPUGenerator(static_cast<std::uint64_t>(seed));
    auto t = torch::randn(shape, gen, torch::TensorOptions().dtype(torch::kFloat32));
    return t.to(dev);
}

}  // namespace

// ---------------------------------------------------------------------------
void set_h3_dir(const std::filesystem::path& p) { if (!p.empty()) g_h3_dir = p; }
std::filesystem::path h3_dir() { return g_h3_dir; }
std::filesystem::path h3_dit_path() {
    // [minimax_h3] dit. Was a hardcoded nvfp4 filename that prod no longer
    // selects -- and this path feeds h3_measured_keep_bytes(), so the ledger's
    // keep-reserve was sized from a file no job loads.
    return g_h3_dir / runtime_tuning().h3_dit;
}
std::filesystem::path h3_text_dir() { return g_h3_dir / "text_encoders"; }
std::filesystem::path h3_text_path() {
    // [minimax_h3] text_encoder, defaulting to the Comfy-Org build. Was hardcoded,
    // so swapping encoders meant renaming a file and losing which one was running.
    // A job may override this per request (GenerateParams::text_encoder_override,
    // resolved in the dispatcher's bundle build); this is the default only.
    return h3_text_dir() / runtime_tuning().h3_text_encoder;
}
std::filesystem::path h3_video_vae_path() {
    // Prefer the INT8+ConvRot decoder when it is present: same architecture,
    // decoder transformer linears at int8 (1.5x decode in ComfyUI's testing),
    // and ~2 GiB less resident. Boxes without the file keep fp16 -- the
    // preference is per-machine by construction.
    const auto int8 = g_h3_dir / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors";
    if (std::filesystem::exists(int8)) return int8;
    return g_h3_dir / "vae" / "minimax_h3_video_vae_fp16.safetensors";
}
std::filesystem::path h3_audio_vae_path() {
    return g_h3_dir / "vae" / "minimax_h3_audio_vae_fp32.safetensors";
}
// silu(t_emb) in the ORIGINAL 2688-dim time-embedding space, [G, 2688].
//
// It cannot be derived from the pruned checkpoint -- that is the whole point of
// the pruning: the 2688-dim time embedder is gone, replaced by an 8-dim curve.
// A LoRA's adaLN adapters still live in the original space, so this table is the
// only way to evaluate them here. Optional: absent means adaLN adapters are
// skipped (loudly), and a LoRA without them works exactly as before.
std::filesystem::path h3_adaln_curve_grid_path() {
    return g_h3_dir / "h3_silu_temb_grid.safetensors";
}
std::filesystem::path h3_tokenizer_path() {
    return g_h3_dir / "tokenizer" / "tokenizer.json";
}

// Defined below, beside the DiT's fit logic; declared here because the reserve
// calculation has to ask the same question the loader will.
bool h3_stream_text_for(const std::filesystem::path& te_path, torch::Device dev);

std::size_t h3_text_resident_bytes(torch::Device dev, const std::string& override_name) {
    // What the encoder actually occupies, which depends on how it was loaded.
    //
    // RESIDENT: the whole ~15.5 GiB file lands at once. kH3TextResidentBytes is
    // that figure, and reserving anything smaller is what previously let the
    // registry report 30.5 GiB free on a card the driver said had 226 MiB.
    //
    // STREAMED: the 50 decoder layers arrive a few at a time, so what stays is
    // the embedding table (int8 + scales), the vision tower and the prefetch
    // window. Reserving the file size in that mode would evict the DiT and VAEs
    // for space nothing ever occupies -- which is the entire point of streaming.
    // MEASURED FROM THE FILE, not from a constant sized for one checkpoint.
    //
    // kH3TextResidentBytes is 16000 MiB, written for the ~15.5 GiB nvfp4 build.
    // A bf16 Qwen3-VL-32B is ~48 GiB, so the constant under-declares by 3x --
    // and this figure is what the ledger evicts against, which is the failure
    // this file's own note describes: "the ledger believed the encoder cost a
    // quarter of what it does... the card went to ~510 MiB free with allocator
    // OOM-retries". The constants remain as the fallback for when the header
    // cannot be read.
    // THE ENCODER THIS JOB WILL ACTUALLY LOAD, not the INI default.
    //
    // This read h3_text_path() unconditionally, so a request carrying
    // text_encoder_override was costed against whatever the INI happened to
    // name. On this fleet that is the nvfp4 build at 14960 MiB while the
    // override is the full bf16 one at 49120 -- a 3.3x under-declaration on the
    // exact configuration ("use the full text encoder") the override exists to
    // express, and it is this number the ledger evicts against. Visible in the
    // log as a bf16-TE job reserving `need=14960 MiB`.
    const auto te = override_name.empty()
        ? h3_text_path()
        : h3_text_dir() / override_name;
    const bool streaming = h3_stream_text_for(te, dev);
    try {
        auto h = SafetensorsFile::open_header(te);
        const std::size_t file_b   = h->sum_bytes_with_prefix("");
        if (!streaming) return file_b;
        // Streamed: the decoder layers arrive a few at a time, so what stays is
        // everything that ISN'T a layer (embedding table, vision tower, norms)
        // plus the prefetch window. Both terms scale with the build, which is
        // exactly what the flat 4000 MiB could not do.
        const std::size_t layers_b = h->sum_bytes_with_prefix("model.layers.");
        const int depth = std::max(1, runtime_tuning().h3_text_prefetch_depth);
        // ONE LAYER'S BYTES, ASKED FOR DIRECTLY -- not layers_b / <a number I
        // typed>. The first cut divided by 64 "Qwen3-VL-32B decoder depth"; the
        // file says 50 (indices 0..49, in both the bf16 and nvfp4 builds), so
        // that guess under-sized the prefetch window by 28%. Reading layer 0's
        // span cannot be wrong about a count it never has to know.
        const std::size_t per_layer = h->sum_bytes_with_prefix("model.layers.0.");
        return (file_b > layers_b ? file_b - layers_b : 0)
             + per_layer * static_cast<std::size_t>(depth + 1);
    } catch (const std::exception& e) {
        spdlog::debug("[h3] text encoder header unreadable ({}); using constants", e.what());
    }
    if (streaming) return vram_coeff::kH3TextStreamedResidentBytes;
    return vram_coeff::kH3TextResidentBytes;
}

// STREAM THE ENCODER ONLY IF IT CANNOT SIT RESIDENT, decided the same way the
// DiT decides it.
//
// [minimax_h3] stream_text_encoder is a STATIC bool, and it was measured OFF for
// good reason: streaming a 15.5 GiB encoder moved LOAD_TEXT_ENCODER 3931 -> 513
// ms but pushed TEXT_ENCODE 639 -> 7871 ms, because at ~393 tokens a layer is a
// few ms of compute against ~70 ms of transfer and there is nothing to hide the
// copy behind. Resident is much the better trade WHEN IT FITS.
//
// It does not always fit. A bf16 Qwen3-VL-32B build is ~48 GiB against a ~29 GiB
// arena -- no eviction can make room for it, and a static `false` would send the
// loader at it anyway. So: keep resident as the default and the measured
// preference, and fall back to streaming only when the file genuinely cannot be
// seated, which is the owner's rule -- stream only if eviction cannot free
// enough to run unstreamed.
//
// can_fit().fits_ever is exactly that question: it measures against the arena
// minus POLICY pins, i.e. what the card would have with every evictable tenant
// gone. No activation term -- the encoder's forward is small (a 393-token
// sequence) and its weights are the whole story.
bool h3_stream_text_for(const std::filesystem::path& te_path, torch::Device dev) {
    if (runtime_tuning().h3_stream_text_encoder) return true;   // explicit override
    if (!dev.is_cuda()) return false;
    auto* a = fb::FbCudaAllocator::instance().arena(dev.index());
    if (a == nullptr) return false;
    std::size_t file_b = 0;
    try {
        file_b = SafetensorsFile::open_header(te_path)->sum_bytes_with_prefix("");
    } catch (const std::exception& e) {
        spdlog::warn("[h3] text encoder size unknown ({}) — assuming resident", e.what());
        return false;
    }
    const auto fit = a->can_fit(file_b);
    if (!fit.fits_ever)
        spdlog::info("[h3] text encoder '{}' is {} MiB against a {} MiB ceiling — "
                     "cannot be seated even with every evictable tenant gone, so it "
                     "STREAMS (slower per encode; the alternative is not loading)",
                     te_path.filename().string(), file_b >> 20, fit.ceiling >> 20);
    return !fit.fits_ever;
}

std::size_t h3_measured_keep_bytes(bool fp4_cores, std::size_t card_bytes) {
    // MEMOISED PER (card-class, DiT FILE), not per card-class alone.
    //
    // The memo was `static std::size_t memo[2]` keyed only on fp4_cores, so the
    // FIRST measurement taken in a process was returned forever. That was
    // harmless while one hardcoded checkpoint existed and is not now: FAST and
    // HIGH select different builds (w4a8 ~11.8 GiB against a bf16 ~37.5 GiB),
    // and whichever ran first would have set the keep-reserve for both. Costing
    // a 37.5 GiB DiT as 11.8 is the under-declaration this file warns about.
    //
    // Keyed on the INI-default DiT path (h3_dit_path()): the caller is the
    // family table, which has no request context, so per-request checkpoint
    // overrides (bundle_.primary) share this figure. Config changes get their
    // own entry; the map is tiny.
    static std::mutex m;
    static std::map<std::string, std::size_t> memo;
    const auto dit_path = h3_dit_path();
    const std::string key = (fp4_cores ? "fp4:" : "dq:") + std::to_string(card_bytes >> 20)
                          + ":" + dit_path.string();
    std::lock_guard<std::mutex> lk(m);
    if (auto it = memo.find(key); it != memo.end()) return it->second;
    std::size_t total = 0;
    try {
        // The DiT is the one component whose size depends on the card: NVFP4
        // stays packed only where there are fp4 tensor cores, and dequantising
        // fp4 makes it BIGGER, not smaller.
        auto dit = SafetensorsFile::open_header(dit_path);
        const std::size_t packed = dit->sum_bytes_with_prefix("");
        const std::size_t resident_dit = packed;   // as stored: NVFP4 without fp4 cores is refused at load, not dequantised
        // A DiT THIS CLASS OF CARD CANNOT HOLD WILL STREAM, and a streamed DiT
        // keeps the residue plus a small block window -- not the checkpoint.
        // Reserving the whole file for it is how a card that can run the work
        // ends up reserving more than it has.
        const std::size_t blocks_b  = dit->sum_bytes_with_prefix("blocks.");
        const int         n_layers  = MinimaxH3DiTImpl::config_from_file(*dit).num_layers;
        const std::size_t per_block = blocks_b / static_cast<std::size_t>(std::max(1, n_layers));
        const std::size_t streamed_dit =
            (packed > blocks_b ? packed - blocks_b : 0) + per_block * 2;
        const std::size_t dit_term =
            (card_bytes > 0 && resident_dit >= card_bytes) ? streamed_dit : resident_dit;
        // The encoder term depends on the CARD (h3_stream_text_for reads its
        // budget): size it against a card of the class being measured, not
        // cuda:0 -- the memo is per card class, and cuda:0's verdict was being
        // handed to every other card's keep-reserve.
        torch::Device te_dev(torch::kCUDA, 0);
        if (card_bytes > 0 && Gpus::initialised()) {
            auto& gpus = Gpus::instance();
            for (std::size_t c = 0; c < gpus.card_count(); ++c)
                if (gpus.card(static_cast<int>(c)).total_vram_bytes() == card_bytes) {   // gc.vram_bytes IS total_vram_bytes()
                    te_dev = torch::Device(torch::kCUDA, gpus.card(static_cast<int>(c)).cuda_index());
                    break;
                }
        }
        const std::size_t te_term   = h3_text_resident_bytes(te_dev);
        const std::size_t vvae_term =
            SafetensorsFile::open_header(h3_video_vae_path())->sum_bytes_with_prefix("");
        const std::size_t avae_term =
            SafetensorsFile::open_header(h3_audio_vae_path())->sum_bytes_with_prefix("");
        total = dit_term + te_term + vvae_term + avae_term;
        // YOU CANNOT KEEP MORE THAN THE CARD HAS.
        //
        // The sum above assumes every component is resident at once, and the
        // pipeline is explicit that they are not: load_text/dit/vae each drop
        // the previous one (unload_text, unload_dit, release_vvae). On a big
        // card the sum is a harmless over-reserve. On a small one it exceeds
        // the arena outright, and the consequence is not a tight fit but a
        // DEAD CARD: Gpu::host_pixels computes (arena - keep_reserve)/gate_bpp,
        // which saturates to ZERO pixels, and every H3 stage is then refused
        // with "capacity 0 px" no matter how small the clip. Measured on the
        // 12 GiB 5070: sum 18225 MiB against a 10496 MiB arena.
        //
        // Bounded by the largest single component, which is what the card
        // genuinely has to hold at any one instant.
        if (card_bytes > 0 && total >= card_bytes) {
            const std::size_t largest =
                std::max(std::max(dit_term, te_term), std::max(vvae_term, avae_term));
            spdlog::info("[h3] keep-reserve {} MiB exceeds this card's {} MiB — the stages "
                         "unload each other, so reserving the largest single component "
                         "({} MiB) instead", total >> 20, card_bytes >> 20, largest >> 20);
            total = largest;
        }
    } catch (const std::exception& e) {
        spdlog::debug("[h3] measured keep unavailable ({}); using constants", e.what());
        return 0;
    }
    // SAY WHAT WAS MEASURED. The number decides what the ledger evicts, and
    // "which file did it read" was previously unanswerable from the log.
    spdlog::info("[h3] measured keep-reserve {} MiB from '{}' ({} cores)",
                 total >> 20, dit_path.filename().string(),
                 fp4_cores ? "fp4" : "dequant");
    memo[key] = total;
    return total;
}

// ---------------------------------------------------------------------------
MinimaxH3Pipeline::MinimaxH3Pipeline(torch::Device device, c10::ScalarType dtype)
    : device_(device), dtype_(dtype) {}
MinimaxH3Pipeline::~MinimaxH3Pipeline() = default;

void MinimaxH3Pipeline::set_bundle(Bundle bundle) {
    if (bundle_.text_encoder != bundle.text_encoder) release_text();
    if (bundle_.primary != bundle.primary) release_dit();
    if (bundle_.vae != bundle.vae) release_vvae();
    if (bundle_.audio_vae != bundle.audio_vae) release_avae();
    bundle_ = std::move(bundle);
}

void MinimaxH3Pipeline::invalidate_loaded() {
    unload_text(); unload_dit(); unload_vvae(); unload_avae();
}

void MinimaxH3Pipeline::release_free_vram() {
    // Stock-only: under VMM the unloaded components' granules are already
    // idle-reusable in the arena; decommitting them per call was part of the
    // fleet-wide sweep<->remap driver-lock thrash (2026-08-27).
    fb::FbCudaAllocator::instance().emptyStockCache();
}

// ---- geometry -------------------------------------------------------------
void MinimaxH3Pipeline::snap_canvas(int& width, int& height) {
    constexpr int    kMul       = 32;
    constexpr double kMaxPixels = 768.0 * 1344.0;
    // HONOUR THE REQUESTED SIZE. The reference's 768-short-edge rule
    // (adapt_canvas) is for REFERENCE VIDEOS in ref2va, not for the output
    // canvas — that comes straight from the node's width/height in steps of 32.
    //
    // Forcing a 768 short edge here would silently discard the caller's size:
    // the bot caps a free user at a 512 long edge and resizes the guide image to
    // match, and this would have quietly rendered every one of those at 768 —
    // more than double the pixels it budgeted for, on a request it was told
    // would be smaller.
    if (width <= 0 || height <= 0) { width = 1344; height = 768; return; }
    double w = width, h = height;
    if (w * h > kMaxPixels) {          // area cap, preserving aspect
        const double s = std::sqrt(kMaxPixels / (w * h));
        w *= s; h *= s;
    }
    width  = std::max(kMul, static_cast<int>(std::llround(w / kMul)) * kMul);
    height = std::max(kMul, static_cast<int>(std::llround(h / kMul)) * kMul);
}

int MinimaxH3Pipeline::snap_frames(int frames) {
    int n = std::max(5, frames);
    while (n % 17 != 5) ++n;
    return n;
}

int64_t MinimaxH3Pipeline::latent_frames(int frames) {
    // NOT frames/4. The VAE is causal: the first latent frame covers one pixel
    // frame and every 17-frame block after it yields five.
    return frames <= 5 ? 2 : (static_cast<int64_t>(frames - 5) / 17) * 5 + 2;
}

MinimaxH3Pipeline::Geometry
MinimaxH3Pipeline::geometry_for(const GenerateParams& req) {
    Geometry g;
    g.width = req.width; g.height = req.height;
    snap_canvas(g.width, g.height);
    g.frames = snap_frames(req.frames);
    g.fps    = static_cast<int>(MinimaxH3Geom::kFps);
    g.lat_t  = latent_frames(g.frames);
    g.lat_h  = g.height / 16;
    g.lat_w  = g.width  / 16;
    g.audio_t = MinimaxH3Geom::audio_latents(g.frames);
    return g;
}

// ---- component loading ----------------------------------------------------
MinimaxH3TextEncoder& MinimaxH3Pipeline::load_text() {
    const ModelSource ts = bundle_.text_encoder ? bundle_.text_encoder
                                                : ModelSource(h3_text_path());
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("H3 text load requires a committed resource plan");
    const auto payload = payload_hash_of(ts.content_tag() + ":h3_text" +
        (plan->streamed ? ":stream:" + std::to_string(plan->prefetch_depth) : ":resident"));
    // THE PIPELINE HANDLE IS NOT A RESIDENCY ANSWER — ask the store, and refresh
    // the token AND the guard from the live copy. A stale token pins something
    // that no longer identifies the entry, so the pin protects nothing; a stale
    // mutex means each lane locks its own dead copy and the serialisation that
    // exists to stop cross-lane corruption silently does nothing.
    if (const auto warm = h3_text_cache().resident_copy(payload, device_, dtype_, lane_slot());
        text_ && warm.valid()) {
        text_ = warm.as<MinimaxH3TextEncoder>();
        text_token_ = warm.token();
        text_payload_ = payload;
        text_mu_    = warm.mutation_mu_ptr();
    } else if (text_) {
        unload_text();
    }
    if (!text_) {
        // Only the RESIDENT encoder needs the card cleared for it. Streamed, it
        // never holds more than the prefetch window, so evicting the DiT and
        // video VAE here would just force both to be reloaded a few seconds
        // later -- which is the ~4.7 s per job this mode exists to remove.
        const bool stream_te = plan->streamed;
        const int  te_depth  = plan->prefetch_depth;
        // A streamed DiT is a prefetch window, not 11.9 GiB, so there is nothing
        // to make room FROM -- evicting it here would only force it to be
        // re-materialised for the next stage.
        auto loaded = h3_text_cache().get(
            payload, device_, dtype_, "h3_text", "H3-Qwen3VL",
            /*evict_priority=*/0.4, ts.path(),
            [ts, stream_te, te_depth](MinimaxH3TextEncoder& m, torch::Device dev,
                                      c10::ScalarType dt,
                                      const std::shared_ptr<const Weights>& host_w) {
                ComponentLoadScope _ls(StageKind::LOAD_TEXT_ENCODER, "H3-Qwen3VL");
                // MASTER FIRST. host_w is the WHOLE file at file dtype (host_fn
                // below), so the resident embedding + vision tower AND the
                // streamed decoder layers all come from RAM on every
                // re-materialise. Only the very first cold load reads the file,
                // transiently; it dies at the end of this call.
                std::shared_ptr<SafetensorsFile> tf;
                if (!host_w) tf = ts.read();
                const WeightSource src = host_w ? WeightSource(*host_w) : WeightSource(*tf);
                { ShapeModuleConstructionScope shape; m = MinimaxH3TextEncoder(MinimaxH3TextEncoderImpl::config_from_file(src)); }
                m->load(src, ts.path(), dev, dt, stream_te, te_depth, host_w);
            },
            /*family=*/"h3", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{},
            // Only the decoder layers stream; the embedding table + vision tower
            // are resident, so the streamed total is the layers' span alone.
            /*stream_total_bytes=*/stream_te ? ts->sum_bytes_with_prefix("model.layers.") : 0,
            // HOST MASTER over the WHOLE file at FILE dtype (packed NVFP4 / int8
            // stay packed -- nvfp4_weight_only / int8_convrot install the packed
            // form). Whole file, not just the streamed span, and unconditionally:
            // the master is the ONLY thing a re-materialise may read from, in
            // either mode. It owns its bytes; the file dies right here.
            /*host_fn=*/[ts](torch::Device, c10::ScalarType dt) {
                return h3_prepared_host_weights(ts, ModelSubkind::H3Text, dt);
            });
        text_ = loaded.model;
        text_payload_ = payload;
        text_mu_ = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        text_token_ = loaded.token;
    }
    return text_;
}
void MinimaxH3Pipeline::unload_text() {
    // RELEASE IT FOR REAL, not just this pipeline's handle.
    //
    // Every other component here can afford to stay warm in the store after the
    // handle goes; the text encoder cannot. It is ~16 GiB on a 31 GiB card, so a
    // copy the store keeps "for reuse" is a copy the DiT's 11.9 GiB cannot fit
    // beside — and the ledger reports it as available because the ENTRY was
    // evicted even though the module is still alive.
    //
    // Measured: the second job on a warm card reached text_encode with the
    // registry declaring 30.5 GiB available and the driver holding 226 MiB free.
    // Eviction had dropped the entries; nothing had dropped the modules.
    //
    // Handle first, then the store — drop() rechecks the refcount under the
    // registry lock and DECLINES while any holder remains.
    // ...unless nothing is going to need that 16 GiB back, in which case the
    // hard release is pure waste and the encoder should stay warm exactly as
    // load()'s own comment intends ("the weights land once and every later job
    // reuses them"). Two ways that happens:
    //
    //   - the encoder STREAMS, so the warm copy is the embedding table and
    //     vision tower rather than the whole file; or
    //   - the DiT streams, so the 11.9 GiB this was making room for never has
    //     to land at once. Streaming the DiT is much the better trade of the
    //     two: its transfer hides behind ~32 s of denoise, while the encoder's
    //     has only ~0.6 s of encode to hide behind.
    const bool had = static_cast<bool>(text_);
    text_token_ = kNoTenant;
    text_ = MinimaxH3TextEncoder{nullptr};
    if (runtime_tuning().h3_stream_text_encoder
        || runtime_tuning().stream_always("h3_dit"))
        return;
    // DROP THE BUNDLE'S ENTRY, NOT ONLY THE LANE'S MEMORY (round-6 audit).
    // Pipelines are per LANE and the H3 DAG hops lanes: text_payload_ is set
    // only by load_text() on the lane that ran text_encode, so when
    // dit_sample lands on a sibling lane its release_for_dit_sample() found
    // an empty (or stale — the TE is a per-request override, bf16 vs
    // int8_convrot) payload and dropped nothing. The 15-26 GiB encoder then
    // sat resident through the DiT reserve: hot-vetoed (idle < 5 s), the
    // torch gate read the shortfall as unreachable, and the job bounced —
    // the 04:27:01 sequence release_for_dit_sample's header describes.
    // bundle_ is set on every stage by prepare_pipeline_for_generate with
    // the same override resolution load_text uses, so derive the payload
    // exactly as the loader does; drop() is idempotent (an absent entry is
    // a no-op) and holder-safe (declines while a lane still holds it).
    {
        const ModelSource ts = bundle_.text_encoder ? bundle_.text_encoder
                                                    : ModelSource(h3_text_path());
        const auto tag = ts.known_content_tag();
        const auto want = tag ? payload_hash_of(*tag + ":h3_text") : ComponentPayloadHash{};
        if (want.valid()) h3_text_cache().drop(want, device_, dtype_);
        if (text_payload_ != ComponentPayloadHash{} && text_payload_ != want)
            h3_text_cache().drop(text_payload_, device_, dtype_);   // stale lane memory
        text_payload_ = ComponentPayloadHash{};
    }

    // PROVE IT CAME BACK -- but ask the ARENA, not the driver.
    //
    // This used to read cudaMemGetInfo on the grounds that "the ledger's
    // available_bytes() is budget minus REGISTERED bytes, so it happily reports
    // 30 GiB free on a card the driver says has 190 MiB", which is exactly how a
    // component that is un-registered but still referenced hid. That gap was
    // real and the driver read was the right answer to it.
    //
    // Both halves are now false. There is no registration to diverge from --
    // available_bytes() counts bytes we handed out ourselves -- and the driver's
    // figure has become useless in the opposite direction: the arena holds the
    // whole card, so the driver reports the same small unclaimed remainder
    // whether the text encoder came back or not. A check that cannot fail is
    // not a check, and this one would have printed a reassuring number through
    // exactly the leak it exists to catch.
    if (had && device_.is_cuda()) {
        if (auto* card = Gpus::instance().card(device_.index()).arena();
            card != nullptr) {
            spdlog::info("[h3-text] released — arena {}", card->occupancy());
        }
    }
}

MinimaxH3DiT& MinimaxH3Pipeline::load_dit(const GenerateParams& req) {
    if (!req.prepared_host) throw std::logic_error("H3 DiT needs prepared source identity");
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("H3 DiT load requires a committed resource plan");
    const auto ds = bundle_.primary;
    const auto payload = h3_component_payload(*req.prepared_host, ModelSubkind::H3Dit,
                                               plan->streamed, plan->prefetch_depth);
    if (dit_ && dit_payload_ != payload) release_dit();
    if (!dit_) {
        const auto sources = req.prepared_host->bundle;
        const auto loras = req.prepared_host->loras;
        const bool streamed = plan->streamed;
        const int depth = plan->prefetch_depth;
        auto loaded = h3_dit_cache().get(payload, device_, dtype_, "h3_dit", "H3-DiT", 0.5,
            ds.path(), [ds, sources, loras, streamed, depth](MinimaxH3DiT& model, torch::Device device,
                c10::ScalarType dtype, const std::shared_ptr<const Weights>& host) {
                if (!host) throw std::logic_error("H3 DiT has no prepared host master");
                const WeightSource source(*host);
                auto config = MinimaxH3DiTImpl::config_from_file(source);
                config.stream_blocks = streamed; config.prefetch_depth = depth;
                { ShapeModuleConstructionScope shape; model = MinimaxH3DiT(config); }
                model->set_stream_host(host);
                model->load(source, ds.path(), device, dtype);
                if (runtime_tuning().h3_vdn)
                    load_h3_vdn(*model, sources.h3_vdn_branch,
                        sources.h3_vdn_adapter, device, dtype);
                torch::Tensor grid;
                if (!loras.empty() && sources.h3_adaln_curve_grid) {
                    const auto file = sources.h3_adaln_curve_grid.read();
                    const auto keys = file->keys();
                    if (keys.size() != 1) throw std::logic_error("H3 adaLN grid must contain one tensor");
                    grid = file->materialize_ready(keys.front(), torch::kFloat32).to(device);
                }
                for (const auto& [weights, scale] : loras)
                    model->apply_lora(WeightSource(*weights), scale, device, dtype, grid);
            }, "h3", nullptr, {}, {},
            streamed ? ds->sum_bytes_with_prefix("blocks.") : 0,
            [ds](torch::Device, c10::ScalarType dtype) {
                return h3_prepared_host_weights(ds, ModelSubkind::H3Dit, dtype);
            });
        dit_ = loaded.model; dit_payload_ = payload; dit_mu_ = loaded.mu;
        dit_sig_ = loaded.sig; dit_token_ = loaded.token;
    }
    return dit_;
}
void MinimaxH3Pipeline::unload_dit() {
    // Handle AND store entry — see unload_text(). Dropping only the handle
    // leaves the module alive in the store, which the ledger then reports as
    // evicted while the driver still holds every byte.
    dit_token_ = kNoTenant;
    dit_ = MinimaxH3DiT{nullptr};
    dit_sig_.reset();
    // Bundle-derived payload, not only this lane's memory — see unload_text.
    {
        const ModelSource ds = bundle_.primary ? bundle_.primary : ModelSource(h3_dit_path());
        const auto tag = ds.known_content_tag();
        const auto want = tag ? payload_hash_of(*tag + ":h3_dit" + bundle_.h3_auxiliary_identity) : ComponentPayloadHash{};
        if (want.valid()) h3_dit_cache().drop(want, device_, dtype_);
        if (dit_payload_ != ComponentPayloadHash{} && dit_payload_ != want)
            h3_dit_cache().drop(dit_payload_, device_, dtype_);
        dit_payload_ = ComponentPayloadHash{};
    }
}

void MinimaxH3Pipeline::release_dit() {
    // Handle+token only: the store keeps the DiT resident and warm, and the
    // applied-stack record rides the copy (applied_lora_sig), so the next
    // acquire — on ANY lane — compares against the master's truth rather
    // than a lane memory this release would have destroyed. This is what
    // makes the DiT evictable-but-warm between jobs instead of a live
    // holder the eviction market can quote but never collect.
    dit_token_ = kNoTenant;
    dit_ = MinimaxH3DiT{nullptr};
    dit_sig_.reset();
}

MinimaxH3VideoVAE& MinimaxH3Pipeline::load_vvae(std::size_t activation_bytes) {
    const ModelSource vs = bundle_.vae ? bundle_.vae : ModelSource(h3_video_vae_path());
    const auto payload = payload_hash_of(vs.content_tag() + ":h3_vvae");
    if (const auto warm = h3_vvae_cache().resident_copy(payload, device_, dtype_, lane_slot());
        vvae_ && warm.valid()) {
        vvae_ = warm.as<MinimaxH3VideoVAE>();
        vvae_token_ = warm.token();
        vvae_payload_ = payload;
        vvae_mu_    = warm.mutation_mu_ptr();
    } else if (vvae_) {
        unload_vvae();
    }
    if (!vvae_) {
        auto loaded = h3_vvae_cache().get(
            payload, device_, dtype_, "h3_video_vae", "H3-VideoVAE",
            /*evict_priority=*/0.5, vs.path(),
            [vs](MinimaxH3VideoVAE& m, torch::Device dev, c10::ScalarType,
                 const std::shared_ptr<const Weights>& host_w) {
                ComponentLoadScope _ls(StageKind::LOAD_VAE, "H3-VideoVAE");
                // MASTER FIRST; the file is read only on the first cold load.
                std::shared_ptr<SafetensorsFile> vf;
                if (!host_w) vf = vs.read();
                const WeightSource src = host_w ? WeightSource(*host_w) : WeightSource(*vf);
                { ShapeModuleConstructionScope shape; m = MinimaxH3VideoVAE(MinimaxH3VideoVAEImpl::config_from_file(src)); }
                // FP16, the file's own precision. fp32 was measured and produced a
                // BIT-IDENTICAL frame (blockiness 2.047 either way), so the extra
                // 5.2 GiB buys nothing; the official stack likewise only forces
                // fp32 for the norms, which this decoder already does.
                m->load(src, dev, torch::kFloat16);
            },
            /*family=*/"h3", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{}, /*stream_total_bytes=*/0,
            // HOST MASTER, whole file at file dtype: a VRAM eviction of the 4.9
            // GiB VAE now costs an H2D from RAM, never a disk read.
            /*host_fn=*/[vs](torch::Device, c10::ScalarType dt) {
                return h3_prepared_host_weights(vs, ModelSubkind::H3VideoVae, dt);
            });
        vvae_ = loaded.model;
        vvae_payload_ = payload;
        vvae_mu_ = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        vvae_token_ = loaded.token;
    }
    // The eager "make room for the decode's activations, keeping the VAE alive"
    // pass that used to sit here is gone, and deliberately so.
    //
    // It was best-effort by construction -- the ViT decoder chunks temporally,
    // so activation_bytes is a worst case the decode often never reaches, and a
    // shortfall was not allowed to throw. That made it a bet: evict real,
    // resident components NOW against a figure that might not be needed. Under
    // the arena it is also redundant, because a scratch allocation displaces
    // what it needs at the moment it needs it, and the VAE's own slot cannot be
    // taken to fund its activations while this handle holds it.
    (void)activation_bytes;
    return vvae_;
}
void MinimaxH3Pipeline::release_vvae() {
    // Handle only -- see the header. The store keeps the module resident and
    // warm; this merely stops US from being the live holder that makes the
    // eviction ladder decline.
    vvae_ = MinimaxH3VideoVAE{nullptr};
    vvae_token_ = kNoTenant;
}

void MinimaxH3Pipeline::release_avae() {
    avae_ = MinimaxH3AudioVAE{nullptr};
    avae_token_ = kNoTenant;
}

void MinimaxH3Pipeline::unload_vvae() {
    // Handle AND store entry — see unload_text(). Dropping only the handle
    // leaves the module alive in the store, which the ledger then reports as
    // evicted while the driver still holds every byte.
    vvae_token_ = kNoTenant;
    vvae_ = MinimaxH3VideoVAE{nullptr};
    // Bundle-derived payload, not only this lane's memory — see unload_text.
    {
        const ModelSource vs = bundle_.vae ? bundle_.vae : ModelSource(h3_video_vae_path());
        const auto tag = vs.known_content_tag();
        const auto want = tag ? payload_hash_of(*tag + ":h3_vvae") : ComponentPayloadHash{};
        if (want.valid()) h3_vvae_cache().drop(want, device_, dtype_);
        if (vvae_payload_ != ComponentPayloadHash{} && vvae_payload_ != want)
            h3_vvae_cache().drop(vvae_payload_, device_, dtype_);
        vvae_payload_ = ComponentPayloadHash{};
    }
}

MinimaxH3AudioVAE& MinimaxH3Pipeline::load_avae() {
    const ModelSource as = bundle_.audio_vae ? bundle_.audio_vae
                                             : ModelSource(h3_audio_vae_path());
    const auto payload = payload_hash_of(as.content_tag() + ":h3_avae");
    if (const auto warm = h3_avae_cache().resident_copy(payload, device_, dtype_, lane_slot());
        avae_ && warm.valid()) {
        avae_ = warm.as<MinimaxH3AudioVAE>();
        avae_token_ = warm.token();
        avae_payload_ = payload;
        avae_mu_    = warm.mutation_mu_ptr();
    } else if (avae_) {
        unload_avae();
    }
    if (!avae_) {
        auto loaded = h3_avae_cache().get(
            payload, device_, dtype_, "h3_audio_vae", "H3-AudioVAE",
            // 0.6 GiB that runs once per job — but it is also the cheapest thing
            // on the card to keep, so it sits mid-table rather than lowest.
            /*evict_priority=*/0.35, as.path(),
            // The pipeline dtype is deliberately ignored: see the fp32 note below.
            [as](MinimaxH3AudioVAE& m, torch::Device dev, c10::ScalarType,
                 const std::shared_ptr<const Weights>& host_w) {
                ComponentLoadScope _ls(StageKind::LOAD_VAE, "H3-AudioVAE");
                std::shared_ptr<SafetensorsFile> af;
                if (!host_w) af = as.read();
                const WeightSource src = host_w ? WeightSource(*host_w) : WeightSource(*af);
                { ShapeModuleConstructionScope shape; m = MinimaxH3AudioVAE(MinimaxH3AudioVAEImpl::config_from_file(src)); }
                // fp32 on disk and cheap; the vocoder's alias-free filters are
                // numerically delicate enough that bf16 is a false economy here.
                m->load(src, dev, torch::kFloat32);
            },
            /*family=*/"h3", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{}, /*stream_total_bytes=*/0,
            /*host_fn=*/[as](torch::Device, c10::ScalarType dt) {
                return h3_prepared_host_weights(as, ModelSubkind::H3AudioVae, dt);
            });
        avae_ = loaded.model;
        avae_payload_ = payload;
        avae_mu_ = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        avae_token_ = loaded.token;
    }
    return avae_;
}
void MinimaxH3Pipeline::unload_avae() {
    // Handle AND store entry — see unload_text(). Dropping only the handle
    // leaves the module alive in the store, which the ledger then reports as
    // evicted while the driver still holds every byte.
    avae_token_ = kNoTenant;
    avae_ = MinimaxH3AudioVAE{nullptr};
    // Bundle-derived payload, not only this lane's memory — see unload_text.
    {
        const ModelSource as = bundle_.audio_vae ? bundle_.audio_vae
                                                 : ModelSource(h3_audio_vae_path());
        const auto tag = as.known_content_tag();
        const auto want = tag ? payload_hash_of(*tag + ":h3_avae") : ComponentPayloadHash{};
        if (want.valid()) h3_avae_cache().drop(want, device_, dtype_);
        if (avae_payload_ != ComponentPayloadHash{} && avae_payload_ != want)
            h3_avae_cache().drop(avae_payload_, device_, dtype_);
        avae_payload_ = ComponentPayloadHash{};
    }
}

c10::ScalarType h3_prepared_tensor_dtype(std::string_view key, c10::ScalarType stored,
    ModelSubkind component, c10::ScalarType inference) {
    if (!at::isFloatingType(stored) || stored == at::kFloat8_e4m3fn ||
        stored == at::kFloat8_e5m2 || stored == at::kFloat8_e4m3fnuz || stored == at::kFloat8_e5m2fnuz)
        return stored;
    if (component == ModelSubkind::H3Dit)
        return h3_host_fp32_weight(key, stored) ? torch::kFloat32 : stored;
    if (component == ModelSubkind::H3AudioVae) return torch::kFloat32;
    if (key.find("weight_scale") != std::string_view::npos ||
        key.find("weight_s_channel") != std::string_view::npos ||
        key.find("weight_codebook") != std::string_view::npos ||
        key == "latents_mean" || key == "latents_std") return torch::kFloat32;
    return component == ModelSubkind::H3VideoVae ? torch::kFloat16 : inference;
}
Weights h3_prepared_host_weights(const ModelSource& source, ModelSubkind component,
                                c10::ScalarType inference) {
    const auto file = source.read();
    Weights weights(std::string(to_string(component)), "", inference, file->home_node());
    weights.set_storage_allocator(file->storage_allocator());
    for (const auto& key : file->keys()) {
        const auto raw = file->materialize(key);
        auto tensor = file->materialize_ready(key,
            h3_prepared_tensor_dtype(key, raw.scalar_type(), component, inference));
        weights.retain_storage(file->storage_for(tensor.const_data_ptr()));
        weights.insert(key, std::move(tensor));
    }
    weights.finalize();
    return weights;
}
ComponentPayloadHash h3_component_payload(const PreparedGenerateHost& prepared,
    ModelSubkind component, bool streamed, int depth) {
    const ModelSource* source = nullptr;
    std::string kind;
    switch (component) {
        case ModelSubkind::H3Text: source = &prepared.bundle.text_encoder; kind = ":h3_text"; break;
        case ModelSubkind::H3Dit: source = &prepared.bundle.primary; kind = ":h3_dit"; break;
        case ModelSubkind::H3VideoVae: source = &prepared.bundle.vae; kind = ":h3_vvae"; break;
        case ModelSubkind::H3AudioVae: source = &prepared.bundle.audio_vae; kind = ":h3_avae"; break;
        default: throw std::logic_error("invalid H3 component identity");
    }
    if (component == ModelSubkind::H3Text || component == ModelSubkind::H3Dit)
        kind += streamed ? ":stream:" + std::to_string(depth) : ":resident";
    if (component == ModelSubkind::H3Dit)
        kind += prepared.bundle.h3_auxiliary_identity + ":lora:" + resolved_stack_sig(prepared.loras);
    return payload_hash_of(source->content_tag() + kind);
}

std::pair<torch::Tensor, torch::Tensor> h3_integrate_latents(
    torch::Tensor x_v, torch::Tensor x_a, const std::vector<double>& sig,
    const std::string& sampler, double audio_scale, const H3VelocityFn& velocity) {
    const auto key = normalize_sampler_key(sampler);
    const bool euler = key == "euler";
    if (key == "ersde") {
        const auto vshape = x_v.sizes().vec(), ashape = x_a.sizes().vec();
        const auto vn = x_v.numel();
        auto packed = torch::cat({x_v.reshape({1, -1}), x_a.reshape({1, -1})}, 1);
        auto schedule = torch::tensor(sig, torch::TensorOptions().dtype(torch::kFloat32));
        int step = 0;
        DenoiseFn denoise = [&](const torch::Tensor& input, double sigma) {
            auto video = input.narrow(1, 0, vn).reshape(vshape);
            auto audio = input.narrow(1, vn, input.size(1) - vn).reshape(ashape);
            auto [vv, va] = velocity(video, audio, sigma, step++);
            return torch::cat({(video - vv * sigma).reshape({1, -1}),
                               (audio - va * sigma).reshape({1, -1})}, 1);
        };
        auto out = sample_er_sde_rf(packed, schedule, denoise, nullptr, 1.0, 3);
        x_v = out.narrow(1, 0, vn).reshape(vshape);
        x_a = out.narrow(1, vn, out.size(1) - vn).reshape(ashape);
    } else {
        torch::Tensor old_den_v, old_den_a;
        double old_sigma_down = 0.0;
        for (std::size_t i = 0; i + 1 < sig.size(); ++i) {
            auto [v_v, v_a] = velocity(x_v, x_a, sig[i], static_cast<int>(i));
            const double s_i = sig[i], s_dn = sig[i + 1];
            torch::Tensor den_v, den_a;
            if (!euler) { den_v = x_v - v_v * s_i; den_a = x_a - v_a * s_i; }
            if (euler || s_dn == 0.0 || !old_den_v.defined()) {
                x_v = x_v + v_v * (s_dn - s_i);
                x_a = x_a + v_a * (s_dn - s_i);
            } else {
                const double t = -std::log(s_i), t_old = -std::log(old_sigma_down);
                const double h = -std::log(s_dn) - t;
                const double c2 = (-std::log(sig[i - 1]) - t_old) / h;
                const double phi1 = std::expm1(-h) / (-h), phi2 = (phi1 - 1.0) / (-h);
                const double b1 = phi1 - phi2 / c2, b2 = phi2 / c2, eh = std::exp(-h);
                x_v = eh * x_v + h * (b1 * den_v + b2 * old_den_v);
                x_a = eh * x_a + h * (b1 * den_a + b2 * old_den_a);
            }
            old_den_v = den_v; old_den_a = den_a; old_sigma_down = s_dn;
        }
    }
    if (audio_scale != 1.0) x_a = x_a / audio_scale;
    return {x_v, x_a};
}

std::shared_ptr<const PreparedH3Inputs> prepare_h3_inputs(
    const GenerateParams& req, const Pipeline::Bundle& bundle) {
    auto result = std::make_shared<PreparedH3Inputs>();
    std::vector<torch::Tensor> images;
    const auto geo = MinimaxH3Pipeline::geometry_for(req);
    auto add_image = [&](const std::vector<std::uint8_t>& bytes, bool crop) {
        if (bytes.empty()) return;
        auto image = to_rgb_hwc(decode_image_bytes(bytes, false));
        images.push_back(image.to(torch::kFloat32).div(255.0f));
        auto sized = crop ? h3_center_crop_resize(image, geo.height, geo.width)
                          : lanczos_resize_u8(image, geo.height, geo.width);
        result->keyframes.push_back(sized.permute({2, 0, 1}).to(torch::kFloat32)
            .div_(255.0f).mul_(2.0f).sub_(1.0f).unsqueeze(0));
    };
    add_image(req.init_image, false);
    add_image(req.end_image, true);
    result->text = prepare_h3_text(req.positive_prompt, images,
        MinimaxH3TextEncoderImpl::config_from_file(bundle.text_encoder.header()), *h3_tokenizer());
    std::vector<int64_t> keyframes;
    if (!req.init_image.empty()) keyframes.push_back(0);
    if (!req.end_image.empty()) keyframes.push_back(geo.frames - 1);
    result->pack = MinimaxH3Pack::build(MinimaxH3DiTImpl::config_from_file(bundle.primary.header()),
        result->text->tags, result->text->tokens, geo.lat_t, geo.lat_h, geo.lat_w,
        geo.audio_t, keyframes, geo.frames, torch::kCPU);
    const auto config = MinimaxH3DiTImpl::config_from_file(bundle.primary.header());
    result->video_noise = h3_randn({1, config.latents_dim, geo.lat_t, geo.lat_h, geo.lat_w}, req.seed, torch::kCPU);
    result->audio_noise = h3_randn({1, config.audio_dim, MinimaxH3Geom::kAudioChannels, geo.audio_t}, req.seed + 1, torch::kCPU);
    if (!result->keyframes.empty())
        result->condition_noise = h3_randn({geo.frame_rows(), config.video_patch_dim()}, req.seed, torch::kCPU);
    auto scheduler = req.scheduler;
    std::transform(scheduler.begin(), scheduler.end(), scheduler.begin(), [](unsigned char c) { return std::tolower(c); });
    const double shift = req.flow_shift > 0 ? req.flow_shift : MinimaxH3Geom::kSigmaShiftVideo;
    result->sigmas = scheduler.rfind("beta", 0) == 0 ? h3_sigmas_beta(std::max(1, req.steps), shift)
                                                    : h3_sigmas(std::max(1, req.steps), shift);
    return result;
}

// ---- stages ---------------------------------------------------------------
MinimaxH3Pipeline::TextOut
MinimaxH3Pipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    // Name the encoder that ACTUALLY runs -- the bundle's, which may be a
    // per-request override -- so the queue_stages row says which TE this job
    // used, not the INI default.
    set_stage_model((bundle_.text_encoder ? bundle_.text_encoder.path() : h3_text_path())
                        .filename().string());

    if (!req.prepared_host || !req.prepared_host->h3_inputs || !req.prepared_host->h3_inputs->text)
        throw std::logic_error("H3 text stage requires CPU prepared input");
    auto& te = load_text();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({text_token_}));

    const SharedModuleGuard _lk(text_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*te, device_);
    auto enc = te->encode(*req.prepared_host->h3_inputs->text);

    // RELEASE THE HANDLE ON THE LANE THAT HOLDS IT. Stages hop lanes, so the
    // DiT lane's unload_text() cannot reach a handle THIS pipeline keeps —
    // measured: 14.7 GiB of Qwen3VL alive through the whole DiT sample
    // because every eviction DECLINED against this handle's refcount. The
    // module stays warm in the store; only the holdership ends with the
    // stage that used it. (The SDXL release_clip_handles lesson, applied.)
    release_text();
    return {enc.states, enc.tags};
}

torch::Tensor MinimaxH3Pipeline::stage_image_encode(const GenerateParams& req,
                                                    const Geometry&) {
    torch::NoGradGuard ng;
    set_stage_model(h3_video_vae_path().filename().string());
    if (req.init_image.empty() && req.end_image.empty()) return {};

    auto& vae = load_vvae();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({vvae_token_}));

    if (!req.prepared_host || !req.prepared_host->h3_inputs)
        throw std::logic_error("H3 image stage requires CPU prepared keyframes");
    const auto& keyframes = req.prepared_host->h3_inputs->keyframes;
    const SharedModuleGuard _lk(vvae_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*vae, device_);

    MinimaxH3Config dcfg;   // patch geometry only — no weights touched
    std::vector<torch::Tensor> rows;
    // CONDITION NOISE AUGMENTATION. Keyframe rows are blended toward noise by
    // (1 - 0.999) and pinned at t=0.999 rather than at 1.0. Pinning them exactly
    // clean gives the model no freedom to reconcile the keyframe with what it
    // generates, which reads as the subject snapping rather than moving.
    const double aug = MinimaxH3Geom::kVisualCondTimestep;
    auto blend = [&](torch::Tensor r, std::int64_t seed) {
        if (aug >= 1.0) return r;
        auto n = req.prepared_host->h3_inputs->condition_noise.to(r.device(), r.scalar_type());
        (void)seed;
        return r * aug + n * (1.0 - aug);
    };
    for (const auto& frame : keyframes) {
        auto z = vae->encode(frame.to(device_));
        rows.push_back(blend(minimax_h3_patchify_video(z.to(torch::kFloat32), dcfg), req.seed));
    }
    // Same cross-lane-handle release as text encode: the conditioning rows
    // are computed; the VAE handle must not outlive the stage on this lane.
    release_vvae();
    return rows.size() == 1 ? rows[0] : torch::cat(rows, 0);
}

MinimaxH3Pipeline::SampleOut
MinimaxH3Pipeline::stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                                    const torch::Tensor& text_states,
                                    const torch::Tensor&,
                                    const torch::Tensor& cond_rows) {
    torch::NoGradGuard ng;
    // Name the DiT this job ACTUALLY samples with: the bundle's primary is the
    // registry entry the request named (w4a8_mixed, nvfp4, ...). This used to
    // report h3_dit_path() -- the hard-coded nvfp4 default -- so every
    // queue_stages DIT_SAMPLE row said "nvfp4" while the job ran w4a8_mixed
    // (verified against the load path: load_dit reads bundle_.primary).
    set_stage_model((bundle_.primary ? bundle_.primary.path() : h3_dit_path())
                        .filename().string());
    // Pre-sample releases + settle. Normally already ran in the decomposer
    // BEFORE the stage reserve (see release_for_dit_sample's header comment
    // — running it only here handed the reserve a card still carrying the
    // job's own 25.9 GiB text encoder, hot-vetoed, and torched it); kept
    // here too, idempotently, so any future direct caller stays correct.
    auto& dit = load_dit(req);
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({dit_token_}));

    // MEASURE the real activation peak for this geometry. The probe resets the
    // allocator's peak counter now and commits the delta on scope exit, which is
    // what lets load_dit's fit test stop trusting a compiled constant. Without
    // this the meter never learns and resolve() falls back to the seed forever.
    // The peak probe is gone with the meter. Its purpose was to let load_dit's
    // fit test stop trusting a compiled constant by learning the real peak --
    // but that fit test now asks can_ever_fit, which needs no learning because
    // it reads the arena's own ceiling.

    const auto& cfg = dit->config();
    const int64_t frame_rows = geo.frame_rows();

    // Which pixel frame each keyframe anchors. Only the first and the last are
    // representable — the model's restriction, not ours.
    std::vector<int64_t> kf;
    if (!req.init_image.empty()) kf.push_back(0);
    if (!req.end_image.empty())  kf.push_back(geo.frames - 1);
    if (cond_rows.defined() && cond_rows.numel() > 0 &&
        cond_rows.size(0) != static_cast<int64_t>(kf.size()) * frame_rows) {
        throw std::runtime_error("h3_dit_sample: conditioning rows do not match the "
                                 "keyframe count implied by the request");
    }

    const int64_t text_len = text_states.size(1);
    if (!req.prepared_host || !req.prepared_host->h3_inputs)
        throw std::logic_error("H3 sampling requires CPU prepared pack");
    auto pack = req.prepared_host->h3_inputs->pack;
    if (pack.text_len != text_len) throw std::logic_error("H3 prepared text geometry changed");
    pack.mod_tag = pack.mod_tag.to(device_);
    pack.t_class = pack.t_class.to(device_);
    auto rope = minimax_h3_rope(pack.position_ids, dit->rope_inv_freq, device_, dtype_);

    // ONE DENOISE AT A TIME PER CARD. See ltx_pipeline.cpp: two lanes feeding one
    // shared module concurrently corrupted output even with bit-identical weights
    // and activations, and the guard's CUDA-event fence is what makes the lock
    // mean what it looks like it means.
    const SharedModuleGuard _lk(dit_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*dit, device_);

    // THE REGION IS CLAIMED HERE, BEFORE ANY SAMPLING-SIDE CHURN.
    //
    // It used to open further down, after refine_text and the noise draws,
    // under a comment saying it was taken "while the middle is still one run".
    // It was not: refine_text runs the token refiner, whose transients are
    // ordinary middle-band allocations, and they leave the band in pieces. On
    // the 12 GiB 5070 the middle was down to a 52 MiB largest hole with 6.5 GiB
    // free by the time the claim was attempted, so it could not be placed at
    // all -- and every subsequent big ask then failed against the same
    // scattered band, which is precisely the disease the region exists to cure.
    //
    // Opened before the first sampling allocation, the claim finds the run it
    // needs. Everything after it -- refiner churn included -- allocates from
    // the region, which recycles its holes as their stream events retire.

    auto text = dit->refine_text(text_states[0].to(dtype_));

    auto x_v = req.prepared_host->h3_inputs->video_noise.to(device_);
    auto x_a = req.prepared_host->h3_inputs->audio_noise.to(device_);
    // FIXED SHIFT, 12/3, at every step count -- with or without a LoRA.
    //
    // A previous revision scaled the shift with the step count whenever a LoRA
    // was attached (s = 4(N-1): 28 at 8 steps, 44 at 12) on the theory that the
    // turbo LoRA wanted its final 0.8 -> 0 jump preserved. Nothing else does
    // that: the LoRA author's own reference sampler builds shift_sigma(1-i/n, 12)
    // for any n, ComfyUI's model default is 12/3, and every published turbo
    // workflow (4 to 12 steps) runs a fixed shift. The rule also fired on LoRA
    // PRESENCE, so a LoRA at weight 0.1 -- effectively the base model -- ran the
    // undistilled model on a ladder with 11 of 12 sigmas above 0.8 and one giant
    // last step, which is where the "artifacts even at 0.1" came from.
    //
    // The audio shift keeps the 4:1 ratio (audio_scale = shift_v/shift_a) the
    // DiT's carried-audio variable is defined around; an explicit request
    // flow_shift moves both together, as ComfyUI's SigmaShift node does.
    const double shift_v = req.flow_shift > 0.0f
        ? static_cast<double>(req.flow_shift)
        : MinimaxH3Geom::kSigmaShiftVideo;
    const double shift_a = shift_v / 4.0;
    // SCHEDULER. `simple` (the uniform-in-t ladder) is the default and is what
    // both ComfyUI workflows select; `beta` is what the LoRA's own CivitAI notes
    // specify ("6-8 steps Euler + Beta"), and it concentrates samples toward
    // both ends of the trajectory rather than spacing them evenly. At 8 steps
    // the tails differ substantially -- simple falls 0.632 -> 0 on its last
    // step, beta 0.425 -> 0.
    const bool use_beta = [&] {
        auto s = req.scheduler;
        for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s.rfind("beta", 0) == 0;
    }();
    const auto& sig = req.prepared_host->h3_inputs->sigmas;

    // INTEGRATOR. Three are implemented: res_multistep (the default; what
    // ComfyUI's official templates and the NVFP4 release specify), euler (what
    // the turbo LoRA's author ships and validates), and er_sde. All are ONE
    // model eval per step, so the choice does not affect timing.
    //
    // Resolved HERE, before the ladder log, so the log names the integrator
    // that actually runs. Previously an unrecognised name ("euler_a", "dpm++")
    // fell through to res_multistep silently while the log echoed the request
    // string -- A/B renders labelled "euler_a" were res_multistep.
    const std::string samp_key = normalize_sampler_key(req.sampler);
    const bool use_euler  = samp_key == "euler";
    const bool use_ersde  = samp_key == "ersde";
    const bool samp_known = samp_key.empty() || use_euler || use_ersde
                         || samp_key == "resmultistep";
    if (!samp_known)
        spdlog::warn("[minimax-h3] sampler '{}' is not implemented for this family "
                     "(euler | res_multistep | er_sde) -- running res_multistep",
                     req.sampler);
    const char* samp_name = use_euler ? "euler" : use_ersde ? "er_sde" : "res_multistep";
    {
        std::string lad;
        for (double s : sig) {
            if (!lad.empty()) lad += ", ";
            char b[16]; std::snprintf(b, sizeof(b), "%.4f", s); lad += b;
        }
        // Every knob that shapes the trajectory on ONE line, so a bad clip's log
        // answers "what exactly ran" without cross-referencing: integrator (as
        // resolved), scheduler, steps, both shifts, and the LoRA stack with the
        // scale each entry was applied at.
        std::string lstack;
        for (const auto& lr : req.loras) {
            if (!lstack.empty()) lstack += ",";
            char b[32]; std::snprintf(b, sizeof(b), "@%.3f", lr.scale);
            lstack += lr.name + b;
        }
        spdlog::info("[minimax-h3] sampler={} scheduler={} steps={} shift={:.1f}/{:.2f} "
                     "loras={}[{}] ladder=[{}]",
                     samp_name, use_beta ? "beta" : "simple", req.steps, shift_v, shift_a,
                     req.loras.size(), lstack, lad);
    }

    // First-Block-Cache. Off unless [minimax_h3] fbcache is set; when on, the DiT
    // runs block 0 and decides from its residual whether to compute the other 49.
    // H3 has no CFG -- one model eval per step -- so branch stays 0 and the
    // cache's second slot is simply unused.
    //
    // Only the RESIDENT block loop honours this (see minimax_h3_dit.cpp); a
    // streamed DiT computes every block regardless, so enabling this on a job
    // that streams costs nothing and changes nothing.
    foxburrow::FBCache fb;
    // Per-request override wins over the INI default: the bot sends fbcache=off
    // for HIGH quality (a 40-step budget should be 40 real steps) and on for
    // FAST. -1 = the bot said nothing -> [minimax_h3] fbcache as before.
    fb.active           = req.fbcache_override >= 0 ? (req.fbcache_override == 1)
                                                    : runtime_tuning().h3_fbcache;
    fb.threshold        = static_cast<float>(runtime_tuning().h3_fbcache_threshold);
    fb.warmup_steps     = runtime_tuning().h3_fbcache_warmup;
    fb.max_consec_skips = runtime_tuning().h3_fbcache_max_consec_skips;
    fb.taylor_order     = runtime_tuning().h3_fbcache_taylor_order;
    fb.branch           = 0;
    fb.total_steps      = static_cast<int>(sig.size()) - 1;
    fb.reset();
    foxburrow::FBCacheScope _fbscope(&fb);

    // Sparse-attention feasibility probe. Measurement only -- it changes no
    // arithmetic, and profiles ONE block per step so the cost stays bounded.
    foxburrow::H3AttnProfileCtx apf;
    apf.active       = runtime_tuning().h3_attn_profile;
    apf.report_block = runtime_tuning().h3_attn_profile_block;
    apf.video_start  = pack.video_start;
    apf.video_rows   = pack.video_rows;
    apf.frame_rows   = geo.lat_h * geo.lat_w
                     / (cfg.patch_h * cfg.patch_w);   // tokens per frame (L)
    apf.sim_window   = runtime_tuning().h3_attn_window;
    if (apf.sim_window > 0)
        spdlog::info("[minimax-h3] SPARSE-ATTENTION SIMULATION active — window +/-{} "
                     "frames. Exact but SLOWER than dense; this measures quality, "
                     "not speed.", apf.sim_window);
    foxburrow::H3AttnProfileScope _apfscope(&apf);

    // VDN hybrid attention geometry (h3_vdn.hpp). Armed only when the INI
    // switch is on AND this DiT was equipped at load; the two disagreeing (a
    // cached module built before the switch flipped) runs dense, and says so.
    foxburrow::H3VdnCtx vdn;
    vdn.enabled          = runtime_tuning().h3_vdn && dit && dit->has_vdn()
                         && geo.lat_t >= runtime_tuning().h3_vdn_min_frames;
    vdn.text_len         = pack.text_len;
    vdn.video_start      = pack.video_start;
    vdn.num_frames       = geo.lat_t;
    vdn.tokens_per_frame = apf.frame_rows;
    vdn.grid_h           = geo.lat_h / cfg.patch_h;
    vdn.grid_w           = geo.lat_w / cfg.patch_w;
    vdn.profile          = runtime_tuning().h3_attn_profile;   // section attribution
    if (runtime_tuning().h3_vdn && !vdn.enabled)
        spdlog::warn("[minimax-h3] vdn requested but this DiT carries no branch weights — dense attention");
    if (vdn.enabled)
        spdlog::info("[minimax-h3] VDN hybrid attention ON: F={} L={} grid={}x{} window chunk={} radius={} text_rows={}",
                     vdn.num_frames, vdn.tokens_per_frame, vdn.grid_h, vdn.grid_w,
                     vdn.chunk, vdn.radius, vdn.text_len);
    foxburrow::H3VdnScope _vdnscope(&vdn);
    if (fb.active)
        spdlog::info("[minimax-h3] fbcache ON (thr={:.3f} warmup={} maxskip={} taylor={}) [{}]",
                     fb.threshold, fb.warmup_steps, fb.max_consec_skips, fb.taylor_order,
                     req.fbcache_override >= 0 ? "per-request override" : "INI default");
    else
        spdlog::info("[minimax-h3] fbcache OFF [{}] — every step computes",
                     req.fbcache_override >= 0 ? "per-request override" : "INI default");

    auto sampled = h3_integrate_latents(x_v, x_a, sig, req.sampler, shift_v / shift_a,
        [&](const torch::Tensor& video, const torch::Tensor& audio, double sigma, int step) {
            fb.step = step; apf.step = step;
            auto out = dit->forward(video, audio, cond_rows, text, pack, rope, sigma, shift_v, shift_a);
            report_step(step + 1, static_cast<int>(sig.size()) - 1);
            return out;
        });
    x_v = std::move(sampled.first); x_a = std::move(sampled.second);
    if (fb.active)
        spdlog::info("[minimax-h3] fbcache: skipped {}/{} steps ({:.0f}% of the stack avoided)",
                     fb.skipped, fb.total_steps,
                     100.0 * fb.skipped / std::max(1, fb.total_steps));
    if (vdn.enabled && vdn.profile) {
        std::string parts;
        double total = 0.0;
        for (int s = 0; s < foxburrow::H3VdnCtx::kSections; ++s) {
            if (s < foxburrow::H3VdnCtx::kWinDense) total += vdn.section_ms[s];   // sub-sections excluded
            parts += fmt::format("{}{}={:.0f}ms", s ? " " : "",
                                 foxburrow::H3VdnCtx::section_name(s), vdn.section_ms[s]);
        }
        spdlog::info("[minimax-h3] VDN profile (synchronised, all blocks x steps): total {:.0f}ms | {}",
                     total, parts);
    }
    // Sampling is the DiT's last use this job — release the handle on this
    // lane (see release_dit: the applied-LoRA record rides the copy, so
    // nothing is lost). The decode/encode tail and the whole inter-job window
    // stop holding ~12 GiB the eviction market could otherwise only quote.
    release_dit();
    return {x_v, x_a};
}

torch::Tensor MinimaxH3Pipeline::stage_vae_decode(const GenerateParams&,
                                                  const Geometry& geo,
                                                  const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    set_stage_model(h3_video_vae_path().filename().string());
    const std::size_t act = static_cast<std::size_t>(geo.width) *
                            static_cast<std::size_t>(geo.height) *
                            static_cast<std::size_t>(geo.frames) * 12ull;
    auto& vae = load_vvae(act);
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({vvae_token_}));
    const SharedModuleGuard _lk(vvae_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*vae, device_);

    auto pix = vae->decode(latent.to(device_));          // [1,3,T,H,W] in [-1,1]
    // NVENC wants [T,3,H,W] in [0,1] and takes it straight off the GPU.
    auto clip = pix.squeeze(0).permute({1, 0, 2, 3}).add_(1.0f).mul_(0.5f).clamp_(0.f, 1.f);
    if (clip.size(0) > geo.frames) clip = clip.narrow(0, 0, geo.frames);
    auto out = clip.contiguous();
    // LAST video-VAE use this job — release the handle (see release_vvae: the
    // store keeps it warm; only the live-holder decline goes away). In-flight
    // decode kernels are safe: the arena parks frees behind stream events, so
    // even an immediate eviction cannot reuse the bytes under them.
    release_vvae();
    return out;
}

torch::Tensor MinimaxH3Pipeline::stage_audio_decode(const GenerateParams&,
                                                    const Geometry&,
                                                    const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    set_stage_model(h3_audio_vae_path().filename().string());
    auto& vae = load_avae();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({avae_token_}));
    const SharedModuleGuard _lk(avae_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*vae, device_);
    auto wav = vae->decode(latent.to(device_)).squeeze(0);   // [2, L] fp32
    // Last audio-VAE use this job — same handle release as the video VAE.
    release_avae();
    return wav;
}

std::vector<std::uint8_t>
MinimaxH3Pipeline::stage_encode_video(const GenerateParams& req, const Geometry& geo,
                                      const torch::Tensor& clip,
                                      const torch::Tensor& waveform) {
    VideoEncodeParams p;
    p.width   = geo.width;
    p.height  = geo.height;
    p.fps_num = geo.fps;
    p.fps_den = 1;
    p.cq      = req.video_cq;
    // NVENC, straight off the GPU: the clip is submitted in chunks from VRAM so
    // no raw frame ever crosses PCIe. Only the compressed bitstream comes back.
    return encode_video_h264_with_audio(clip, waveform,
                                        static_cast<int>(MinimaxH3AudioVaeConfig{}.sample_rate),
                                        p);
}

}  // namespace foxburrow
