#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/component_model.hpp"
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
const Qwen3Tokenizer& h3_tokenizer() {
    static const Qwen3Tokenizer tok = Qwen3Tokenizer::load(h3_tokenizer_path());
    return tok;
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

// Ask the ledger to make room, keeping `active` alive. Same shortfall-vs-tight
// rule as LTX: evicting only the deficit keeps a roomy card warm, but a card
// whose working set nearly fills it must clear fully or the planner's
// under-counted entry sizes wedge the stage forever on an idle GPU.
// RE-SHAPE THE CARD FOR THE WORKING SET IN FRONT OF IT.
//
// The band split decides two things that pull against each other: how much
// long-lived weight can be resident, and how large a single transient the card
// can serve. H3 makes that trade different for every job. One text encoder is
// 49120 MiB on disk and another 25884; one DiT is 37.5 GiB and another 11.7;
// each streams or does not depending on what else is live. A split chosen at
// startup is a guess about a job that had not arrived.
//
// So it is chosen HERE, per stage, from the sizes of the files this stage will
// actually open -- and nothing is reserved: `want_weights` is only the boundary
// between the two bands, and either side is free for anything to allocate from
// or be evicted out of.
//
// Re-carving needs an idle arena, so this drains first and does nothing at all
// if the current layout already serves. A card whose split is already right --
// the common case once a workload settles -- pays one comparison.
void h3_retune_bands(torch::Device dev, std::size_t want_weights, const char* why) {
    // DISABLED PENDING A SAFE DRAIN. The re-carve itself is sound -- it moves
    // only the weights/middle boundary and refuses unless both bands report
    // empty -- but `empty` is the wrong question, and that is what this got
    // wrong.
    //
    // The drain below retires unpinned TENANTS, which drops the residency
    // registration and takes Band::live() to zero. It does not follow whether
    // anything still HOLDS the module: a DeviceCopy cached on another lane, a
    // shared_ptr a stage has not released. Those tensors keep pointing into the
    // span while the band says nothing lives there, so moving the boundary
    // hands their bytes to the other band's free list and the next allocation
    // writes over them.
    //
    // MEASURED, and this is exactly how it presented: an H3 dit_sample on
    // cuda:0 beside an SDXL denoise on cuda:1, then
    // `c10::AcceleratorError: CUDA error: an illegal memory access was
    // encountered` out of a stream synchronize, terminating the daemon and
    // failing 259 of 278 jobs.
    //
    // What it needs before it comes back: a drain that proves nothing REFERENCES
    // the span (holders, not tenancy), or a boundary move that only ever grows
    // the band it is taking from into virgin space.
    (void)dev; (void)want_weights; (void)why;
    return;
#if 0
    if (!dev.is_cuda() || want_weights == 0) return;
    auto* arena = fb::FbCudaAllocator::instance().arena(dev.index());
    if (arena == nullptr || !arena->carved()) return;

    const std::size_t have = arena->weights_capacity();
    // A band within a slab of what we want is close enough: re-carving costs a
    // full drain, so chasing the last few MiB would cost more than it buys.
    // The tolerance is the arena's own alignment quantum, not a tuned number.
    const std::size_t slack = std::size_t(256) << 20;
    if (have + slack >= want_weights && want_weights + slack >= have) return;

    // EVERYTHING GOES. Not a shortfall-sized eviction: re-carving moves the
    // boundary between the bands, so anything still holding an address on
    // either side of it has to be gone, not merely small enough.
    Gpu& card = Gpus::instance().card(dev.index());
    try {
        // Retire every unpinned tenant. A pinned slot refuses displacement on
        // its own, so this cannot free a component out from under a live
        // forward -- and if anything IS pinned the idle() check below declines
        // the re-carve rather than forcing it.
        for (const auto& s : card.residency_snapshot()) {
            if (s.pinned) continue;
            (void)card.unload_model(s.token);
        }
    } catch (const std::exception& e) {
        spdlog::warn("[h3] band retune drain failed ({}); keeping the current layout",
                     e.what());
        return;
    }
    if (!arena->idle()) {
        spdlog::info("[h3] band retune skipped ({}): card still holds pinned work; "
                     "the current {} MiB weights band stays", why, have >> 20);
        return;
    }
    auto req = arena->last_request();
    req.weights_band = want_weights;
    const auto rep = arena->recarve(req);
    if (rep.ok) {
        spdlog::info("[h3] band retune for {}: weights {} -> {} MiB, middle {} MiB "
                     "(sized from the files this stage opens)",
                     why, have >> 20, want_weights >> 20, rep.middle_bytes >> 20);
    } else {
        spdlog::warn("[h3] band retune for {} refused: {}", why, rep.error);
    }
#endif
}

void h3_ensure_vram(torch::Device dev, std::size_t need,
                    const std::unordered_set<TenantId>& active,
                    const char* stage,
                    const std::unordered_set<TenantId>& soft_active = {}) {
    if (need == 0) return;
    Gpu& card = Gpus::instance().card(dev.index());
    if (!card.has_residency()) return;
    (void)active; (void)soft_active;

    // This function used to be four workarounds stacked on each other, and every
    // one of them was compensating for the same thing: an allocator that could
    // not make room when a request needed it. All four are gone.
    //
    //   1. Reclaim the pool BEFORE evicting, because eviction could only free
    //      what the ledger had registered -- a dropped component whose segments
    //      the caching allocator still held was invisible to it. Measured on a
    //      768x768 job: 31,310 MiB reserved against 64 MiB live, every byte in
    //      the free pool, and a 16 GiB text-encoder load hitting four allocator
    //      OOMs because the reclaim ran after the eviction attempt instead of
    //      before it. The arena has no separate pool to be out of step with.
    //
    //   2. Clear the WHOLE card above 40% of budget rather than shaving the
    //      shortfall, because "evict only the deficit" left it fragmented enough
    //      that the next big allocation failed anyway. The arena coalesces its
    //      free blocks, so a deficit-sized eviction stays useful.
    //
    //   3. Synchronise after evicting, because freed blocks sat on the deferred
    //      list until their recorded stream events retired -- eviction would
    //      "succeed", the ledger would report ~30 GiB available, and the next
    //      allocation would fail with the driver at 190 MiB free, 21 ms later.
    //      Our free path returns a block to its band immediately.
    //
    //   4. Reclaim AGAIN afterwards, to catch what the sync released.
    //
    // What remains is a feasibility check. It cannot be answered wrongly now:
    // THE CEILING, not what is free this instant.
    //
    // available_bytes() is "free right now", and asking it here re-created the
    // conflation this design exists to remove: H3's 16,000 MiB text encoder was
    // refused on a card with a 30,208 MiB arena because LTX's components from
    // the previous job were still resident, and the message then blamed the
    // allocator for not making room -- while this check ran BEFORE the
    // allocator was ever given the chance. Nothing had asked for the bytes yet,
    // so nothing had been evicted yet.
    //
    // can_ever_fit is the honest question: could this card run the stage after
    // giving up everything no live stage has pinned. If it can, admit and let
    // the arena evict on demand; if it cannot, the throw below is a real
    // capacity statement rather than a race with the reclaim ladder.
    if (!card.can_ever_fit(need))
        // "CUDA out of memory" leads so the runner's is_oom classifier routes
        // this to reassign instead of terminalising the job — the squeeze-
        // honest ceiling makes this fire on cards a sibling can still serve.
        throw std::runtime_error(
            std::string("CUDA out of memory: h3 ") + stage + " working set ("
            + std::to_string(need >> 20) + " MiB) does not fit on " + dev.str()
            + ": ceiling is " + std::to_string(card.max_available_bytes() >> 20)
            + " MiB available. This message is an INDICTMENT of the allocator, "
              "not a resource report: the arena's entire job is to make room "
              "when a request needs it, so reaching here means it did not."
              // Pre-flight admission: no torch can shrink a working set.
              " [fb-class=byte-gate]");
}


// One-line tensor fingerprint. Enough to localise a corruption to a stage and a
// step without another round trip: rms says whether magnitudes drifted, absmax
// says whether something blew up, and non-finite catches a NaN the moment it
// appears rather than after the VAE has smeared it across every frame.
//
// ALWAYS ON. This costs four reductions on tensors the GPU has already produced
// -- immeasurable against a 50-block forward -- and the failure it exists to
// catch is silent, intermittent, and expensive to reproduce.
void h3_probe(const char* what, const torch::Tensor& t, int step = -1) {
    if (!t.defined() || t.numel() == 0) {
        spdlog::info("[h3-probe] {}{}: UNDEFINED/EMPTY", what,
                     step >= 0 ? " step " + std::to_string(step) : "");
        return;
    }
    auto f = t.detach().to(torch::kFloat32);
    const double rms  = f.pow(2).mean().item<double>();
    const double amax = f.abs().max().item<double>();
    const int64_t bad = (~torch::isfinite(f)).sum().item<int64_t>();
    std::string shape;
    for (auto d : t.sizes()) { if (!shape.empty()) shape += ","; shape += std::to_string(d); }
    spdlog::info("[h3-probe] {}{}: shape=[{}] rms={:.5f} absmax={:.4f} mean={:+.5f}{}",
                 what, step >= 0 ? " step " + std::to_string(step) : "",
                 shape, std::sqrt(rms), amax, f.mean().item<double>(),
                 bad ? ("  ** " + std::to_string(bad) + " NON-FINITE **") : std::string());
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

// ---------------------------------------------------------------------------
// Text-embedding cache. Entries live in HOST memory (a 393-token conditioning
// tensor is ~4 MiB at 5120 wide), so this never competes with the DiT for VRAM.
namespace {

struct H3TextEmb {
    std::string   key;
    torch::Tensor states;   // CPU
    torch::Tensor tags;     // CPU
};
std::mutex            g_h3_emb_mu;
std::deque<H3TextEmb> g_h3_emb;   // most-recently-used at the front

// 64-bit FNV-1a. Used only to keep image BYTES out of the key string; the
// prompt itself is compared verbatim, so a hash collision cannot swap two
// different prompts' conditioning.
std::uint64_t h3_fnv1a(const std::vector<std::uint8_t>& b) {
    std::uint64_t h = 1469598103934665603ull;
    for (const auto c : b) { h ^= c; h *= 1099511628211ull; }
    return h;
}

}  // namespace

std::string h3_text_cache_key(const GenerateParams& req, const ModelSource& source) {
    // content_tag is the cached full digest of the encoder file, so changing the
    // encoder invalidates every entry. The encoder ACTUALLY USED, override
    // included: with per-request text encoders, keying on the default would
    // hand a prompt encoded by one model to a job that asked for the other.
    std::string k = source.content_tag();
    k += '\x1f';
    k += req.positive_prompt;
    k += '\x1f';
    k += std::to_string(req.init_image.size()) + ":" + std::to_string(h3_fnv1a(req.init_image));
    k += '\x1f';
    k += std::to_string(req.end_image.size()) + ":" + std::to_string(h3_fnv1a(req.end_image));
    return k;
}

std::optional<H3TextEmb> h3_text_emb_lookup(const std::string& key) {
    if (runtime_tuning().h3_text_cache_entries <= 0) return std::nullopt;
    std::lock_guard<std::mutex> lk(g_h3_emb_mu);
    for (auto it = g_h3_emb.begin(); it != g_h3_emb.end(); ++it) {
        if (it->key != key) continue;
        H3TextEmb hit = *it;                  // copy before reordering
        g_h3_emb.erase(it);
        g_h3_emb.push_front(hit);
        return hit;
    }
    return std::nullopt;
}

void h3_text_emb_store(const std::string& key, const torch::Tensor& states,
                       const torch::Tensor& tags) {
    const int cap = runtime_tuning().h3_text_cache_entries;
    if (cap <= 0 || !states.defined()) return;
    std::lock_guard<std::mutex> lk(g_h3_emb_mu);
    for (auto it = g_h3_emb.begin(); it != g_h3_emb.end(); ++it)
        if (it->key == key) { g_h3_emb.erase(it); break; }
    // .cpu() detaches from the card, so an entry never pins VRAM or keeps a
    // dead device alive.
    g_h3_emb.push_front({key, states.detach().to(torch::kCPU),
                         tags.defined() ? tags.detach().to(torch::kCPU) : torch::Tensor{}});
    while (static_cast<int>(g_h3_emb.size()) > cap) g_h3_emb.pop_back();
}

// The peak-meter identity for the denoise lived here, keying a measurement on
// the geometry that drives the activation. Nothing measures activation peaks any
// more: the arena serves a request when it arrives instead of sizing a
// reservation from what a previous clip of the same shape happened to need.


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

GeneratedImage MinimaxH3Pipeline::generate(const GenerateParams&) {
    // Every H3 path decomposes; Job::decomposes() returns true for this family,
    // so nothing should ever reach the atomic entry point.
    throw std::runtime_error(
        "MiniMax-H3 has no atomic path — jobs run as the h3 stage DAG");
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
    const auto payload = payload_hash_of(ts.content_tag() + ":h3_text");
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
        const bool stream_te = h3_stream_text_for(ts.path(), device_);
        const int  te_depth  = runtime_tuning().h3_text_prefetch_depth;
        // A streamed DiT is a prefetch window, not 11.9 GiB, so there is nothing
        // to make room FROM -- evicting it here would only force it to be
        // re-materialised for the next stage.
        if (!stream_te && !runtime_tuning().stream_always("h3_dit")) {
            unload_dit(); unload_vvae();
        }
        // `ts` already resolves the override (see the ModelSource built above),
        // so cost the encoder this load is about to read rather than the INI's.
        const std::size_t te_need =
            h3_text_resident_bytes(device_, ts.path().filename().string());
        // Shape the card for THIS encoder before asking for the bytes. Measured
        // from its own file, so a bf16 build (49120 MiB on disk, ~5409 resident
        // while streaming) and an int8-ConvRot one (25884 -> ~4015) each get the
        // band they need and neither leaves the other's slack behind.
        h3_retune_bands(device_, te_need, "text_encode");
        h3_ensure_vram(device_, te_need, {}, "text_encode");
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
                m = MinimaxH3TextEncoder(MinimaxH3TextEncoderImpl::config_from_file(src));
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
                auto f = ts.read();
                return capture_file_to_host(*f, "", "h3:text", dt);
            });
        text_ = loaded.model;
        text_payload_ = payload;
        text_mu_ = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        text_token_ = loaded.token;
    }
    text_->set_tokenizer(std::shared_ptr<const Qwen3Tokenizer>(
        std::shared_ptr<void>{}, &h3_tokenizer()));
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
    const ModelSource ds = bundle_.primary ? bundle_.primary : ModelSource(h3_dit_path());

    // Identity of the LoRA stack this job wants, used only to decide whether the
    // loaded module's stack has to be re-applied.
    const std::string lkey = resolved_stack_sig(req.resolved_loras);

    // PAYLOAD IS THE WEIGHTS, NOT THE LORA STACK.
    //
    // Folding the stack in meant a LoRA'd job resolved to a DIFFERENT store
    // entry and so REBUILT the DiT through the BuildFn -- a path no reference
    // takes. ComfyUI patches the already-loaded model (add_object_patch /
    // bypass hooks); it never reconstructs it to attach a LoRA. Rebuilding an
    // in-place-quantised module through the store is exactly what the cache
    // warns against: its host master cannot capture the NVFP4 install, so the
    // entry is only correct on the build that made it.
    //
    // The LoRA is applied to the loaded module below instead, and cleared when
    // the stack changes -- which is what clear_loras() exists for.
    const auto payload = payload_hash_of(ds.content_tag() + ":h3_dit");

    // ACTIVATION THIS JOB WILL ACTUALLY NEED, from its own geometry. Same rule
    // and same reason as LTX's job_act_bytes (ltx_pipeline.cpp): whether the
    // weights can sit resident depends on the CLIP, not on the checkpoint, so a
    // constant cannot decide it.
    //
    // kH3DitGateBpp is bytes per gate-pixel and a gate-pixel is 1/1024 of a DiT
    // token, so tokens x bpp x 1024 is the calibrated figure -- measured at
    // 25752 tokens -> 6.8 GiB, i.e. ~276 B/gate-px, with 340 carrying ~20%
    // margin. The +64 MiB covers rope, the modulation rows and the packing
    // scratch, which do not scale with tokens.
    const auto  geo_for_fit = MinimaxH3Pipeline::geometry_for(req);
    const std::size_t act_rows =
        static_cast<std::size_t>(geo_for_fit.video_tokens())
        + static_cast<std::size_t>(geo_for_fit.audio_t) * 2ull + 2048ull;
    // COMPUTED from this checkpoint's own widths at this job's token count --
    // see MinimaxH3Config::activation_bytes. Replaces both the per-token
    // constant (a calibration taken at 25752 tokens, which under-predicted by
    // enough at 41472 to turn a ~50 s denoise into 93 s of OOM-retry grinding)
    // and the peak-meter EWMA that briefly replaced it. The meter was the wrong
    // instrument: allocated_bytes.peak counts blocks the CACHING ALLOCATOR is
    // holding, not bytes the forward needs -- reserved 12724 MiB against live
    // 6340 MiB on this very card -- so sizing from it reserves the bloat as if
    // it were data, and that is what pushed 10 s clips into streaming.
    const std::size_t elem_b = c10::elementSize(dtype_);
    const auto cfg_for_fit = MinimaxH3DiTImpl::config_from_file(ds.header());
    const std::size_t act_seed =
        cfg_for_fit.activation_bytes(static_cast<std::int64_t>(act_rows), elem_b,
                                     runtime_tuning().h3_sage,
                                     /*vdn=*/false, geo_for_fit.lat_t);
    // The VDN branch's live set is shape arithmetic with explicit frees (see
    // activation_bytes); it is NOT subject to the superlinear correction below,
    // which exists for the dense attention workspace. Scaling it too declared
    // 16832 MiB for a 15 s clip (5343 MiB of branch x 1.315) and streamed the
    // DiT, paying the branch's whole speed win back in weight traffic.
    // Charged only when the branch will actually run for THIS job (the same
    // predicate the denoise uses): the switch alone over-declared short clips
    // and streamed their DiT for a branch that never executed.
    // The denoise enables the branch when h3_vdn && the DiT has branch weights
    // && lat_t >= vdn_min_frames; the fit cannot see the loaded DiT, so the
    // branch file's presence stands in for has_vdn().
    const bool vdn_full_cover = [&] {   // the branch stays off when the window covers every frame (h3_vdn.cpp)
        const H3VdnCtx d{};
        for (const auto& [lo, hi] : h3_vdn_window_bounds(geo_for_fit.lat_t, d.radius, d.chunk))
            if (!(lo <= 0 && hi >= geo_for_fit.lat_t - 1)) return false;
        return true;
    }();
    const bool vdn_runs = runtime_tuning().h3_vdn && geo_for_fit.lat_t > 2 && !vdn_full_cover
        && geo_for_fit.lat_t >= runtime_tuning().h3_vdn_min_frames
        && std::filesystem::exists(g_h3_dir / runtime_tuning().h3_vdn_dir / "linear_branch" / "model.safetensors");
    const std::size_t act_vdn_extra = vdn_runs
        ? cfg_for_fit.activation_bytes(static_cast<std::int64_t>(act_rows), elem_b,
                                       runtime_tuning().h3_sage, /*vdn=*/true, geo_for_fit.lat_t) - act_seed
        : 0;

    // MEASURED, NOT COMPILED IN. The constant above is a per-token calibration
    // taken at 25752 tokens, and it does NOT hold as tokens grow: a 241-frame
    // 768x768 clip is 41472 tokens, where the formula predicted 14782 MiB, the
    // fit cleared 30400 MiB free by 3.7 GiB, and the real peak still overshot --
    // leaving the card at 30.8 of 32.6 GiB and every large allocation grinding
    // through the OOM-retry ladder. That job produced correct output in 93 s
    // instead of ~50 s. Attention workspace does not scale linearly in tokens,
    // so no single bytes-per-token figure can be right at every geometry.
    //
    // geometry (see the probe in stage_dit_sample), and resolve() takes the
    // worst observed peak over the seed once one exists. The seed still governs
    // the FIRST run at an unseen geometry -- unavoidable, since nothing has
    // measured it yet -- but it self-corrects from then on instead of trusting
    // a constant forever.
    // SUPERLINEAR CORRECTION beyond the calibration point. The analytic
    // formula is calibrated at 25,752 tokens and UNDERESTIMATES as tokens
    // grow -- documented at 41,472 (predicted 14.8 GiB, still overshot) and
    // measured again 2026-08-16 at 40,350: analytic 8.8 GiB against a
    // >=12.9 GiB real concurrent big-transient peak, which sized the elastic
    // region short AND let the fit choose resident -- the job then died in
    // the OOM-retry ladder at 16 attempts. Attention workspace is not linear
    // in tokens; until the per-geometry probe has measured a shape, scale the
    // seed by the token ratio past calibration. The honest larger figure is
    // what flips big geometries to the STREAMED DiT (weights band freed,
    // transients get middle + weights spill), which is the mode that fits.
    constexpr std::size_t kActCalibratedRows = 25752;
    std::size_t act_corrected = act_seed;
    if (act_rows > kActCalibratedRows)
        act_corrected = static_cast<std::size_t>(
            static_cast<double>(act_seed)
            * (static_cast<double>(act_rows)
               / static_cast<double>(kActCalibratedRows)));
    const std::size_t job_act_bytes = act_corrected + act_vdn_extra;
    job_activation_bytes_ = job_act_bytes;
    spdlog::info("[minimax-h3] DiT activation: {} MiB computed for {} tokens "
                 "(hidden {} inner {} ffn {} @ {}B, sage={})",
                 job_act_bytes >> 20, act_rows, cfg_for_fit.hidden,
                 cfg_for_fit.inner(), cfg_for_fit.ffn, elem_b,
                 runtime_tuning().h3_sage);

    if (const auto warm = h3_dit_cache().resident_copy(payload, device_, dtype_, lane_slot());
        dit_ && warm.valid()) {
        dit_ = warm.as<MinimaxH3DiT>();
        dit_token_ = warm.token();
        dit_payload_ = payload;
        dit_mu_    = warm.mutation_mu_ptr();
        dit_sig_   = warm.applied_lora_sig_ptr();
    } else if (dit_) {
        unload_dit();
    }
    if (!dit_) {
        // The text encoder must be GONE, not merely un-handled: ~16 GiB resident
        // + the DiT's 11.9 packed + the sampler's activations exceed the card.
        // Dropping the handle only releases a refcount — the ledger evicts it,
        // which is why kH3TextResidentBytes has to be honest.
        unload_text();
        // LET GO OF THE VAEs so the ladder can reclaim them IF it needs to.
        //
        // Neither is used by the denoise: the video VAE belongs to the image
        // encode that already ran and to the decode that comes after, and the
        // audio VAE is decode-only. But holding the handles makes the eviction
        // ladder DECLINE them -- observed as
        //   "reserve_for partial -- needed 15548.1 MiB, attempted 2 victim(s),
        //    actually freed 0.0 MiB ... DECLINED eviction because a live holder
        //    still references them: h3:h3_audio_vae, h3:h3_video_vae"
        // which left 5214 MiB pinned through the sample and put a 10s clip into
        // an allocator OOM-retry loop (3.76 GiB wanted, 3.63 GiB free) that
        // showed up as a generation crawling rather than failing.
        //
        // This is a RELEASE, not an unload: the store still owns both, so a job
        // with room keeps them warm and pays nothing, and only a genuinely tight
        // one pays the reload (~510 ms video, ~49 ms audio) at decode. Same
        // reasoning and same fix as AnimaPipeline's hires path.
        release_vvae();
        release_avae();
        const auto warm_tok = h3_dit_cache()
            .resident_copy(payload, device_, dtype_, lane_slot()).token();
        // RESERVE WHAT WILL ACTUALLY BE RESIDENT, not the file size.
        //
        // A streamed DiT never holds all 50 blocks: the four quantised linears
        // per block -- which are ~95% of the file -- arrive a few at a time and
        // are dropped again. Reserving the whole 21 GiB for a checkpoint that
        // will hold ~2 GiB of it makes the ledger evict everything in sight and
        // still refuse the stage, which is the OOM loop, not a protection
        // against it.
        //
        // The resident remainder is the file minus the streamed span, plus the
        // prefetch window. Estimated rather than measured because the module
        // does not exist yet; it only has to be closer than "all of it".
        // FILE bytes, no dequantisation factor: an NVFP4 checkpoint on a card
        // without fp4 tensor cores is REFUSED by the loader (minimax_h3_dit.cpp
        // put_lin/put_one), never dequantised, and bf16/fp8/w4a8 builds load as
        // stored on any card. The same rule holds in h3_measured_keep_bytes and
        // H3DitSampleStage::expected_vram_cost.
        const std::size_t file_bytes = ds->sum_bytes_with_prefix("");
        dit_weight_bytes_ = file_bytes;
        const std::size_t blocks_bytes = ds->sum_bytes_with_prefix("blocks.");
        // VDN branch weights are resident alongside the DiT whether or not the
        // blocks stream (h3_vdn_resident_bytes: sized from the files' headers).
        const std::size_t vdn_w = runtime_tuning().h3_vdn
            ? foxburrow::h3_vdn_resident_bytes(g_h3_dir / runtime_tuning().h3_vdn_dir,
                                               runtime_tuning().h3_vdn_fp8_out, dtype_, device_)
            : 0;
        std::size_t dit_need = file_bytes + vdn_w + job_act_bytes;
        // The WEIGHT-resident half of that, on its own. The band split is a
        // boundary between long-lived weights and transient space, so it wants
        // the weights alone -- handing it dit_need would size the band to hold
        // the activation too and leave the middle nothing to put it in.
        std::size_t dit_weight_resident = file_bytes + vdn_w;
        std::size_t dit_band_bytes      = file_bytes + vdn_w;
        {
            const std::size_t bud = device_.is_cuda()
                ? Gpus::instance().card(device_.index()).arena_total_vram() : 0;
            // Charge the STREAMED footprint whenever the DiT is going to stream
            // -- the same verdict the fit below reaches (would_stream_component),
            // not only when the file alone is over half the card. With the
            // resident figure a 20 s clip (activation 21057 MiB) was refused at
            // the gate as 33016 MiB against a 31314 MiB ceiling, while streamed
            // it needs ~1.7 GiB of residue plus two blocks.
            const bool will_stream = bud > 0 && blocks_bytes > 0
                && (file_bytes * 2 > bud
                    || would_stream_component(device_, file_bytes + vdn_w, job_act_bytes));
            if (will_stream) {
                const std::size_t per_block =
                    blocks_bytes / static_cast<std::size_t>(
                        std::max(1, MinimaxH3DiTImpl::config_from_file(ds.header()).num_layers));
                // THE SMALLEST WINDOW THAT CAN RUN, not a fixed 17.
                //
                // This is can_ever_fit -- "could this card run the stage at
                // all" -- so it must ask for the MINIMUM viable footprint. The
                // prefetcher already sizes its own depth to whatever headroom
                // exists (block_prefetcher.cpp: D is chosen against
                // available_bytes and can_ever_fit, floor 1), and D=1 means two
                // blocks co-resident: the one in use and the one being fetched.
                //
                // Charging 17 blocks here made the gate a statement about a
                // depth the card was never going to be asked for. On the bf16
                // HQ checkpoint that is 735 MiB x 17 = 12.5 GiB, so
                // dit_need came to 17707 MiB and every card below ~20 GiB was
                // refused outright -- for a FIVE FRAME clip -- even though the
                // same job runs in 1695 + 2x735 + activation. The per-stage
                // reserve is what protects against a genuinely too-large
                // activation; this gate only has to answer the structural
                // question, and at depth 17 it was answering a different one.
                constexpr std::size_t kMinWindowBlocks = 2;   // in-use + in-flight
                // ACTIVATION FROM THE JOB, not a constant. kH3DitActBytes is a
                // single number standing in for every geometry, and the real
                // figure spans 1765 MiB at 49 frames to 16628 at 481 on the
                // same canvas. job_act_bytes is computed for THIS request.
                dit_weight_resident = (file_bytes - blocks_bytes)  // resident remainder
                                    + per_block * kMinWindowBlocks + vdn_w;
                dit_need = dit_weight_resident + job_act_bytes;
                // THE BAND NEEDS ONE MORE BLOCK THAN THE GATE DOES.
                //
                // The gate asks "could this ever run", so two blocks -- the one
                // being sampled and the one being fetched -- is the honest
                // floor. The BAND has to hold a third for the moment in
                // between: a retiring block's span does not return until its
                // stream event does, so at the hand-over there are three.
                // Sized to exactly two, the band came back `1936/1945 MiB live`
                // and the next 55 MiB block had nowhere to land while the
                // middle was fully committed to the activation.
                // FOUR blocks, not three. Three is the steady-state census --
                // sampling, in flight, retiring -- but a block is not one
                // allocation: the loader places the weight, its scale and its
                // rotation separately, so the band sees pieces of a fourth
                // while the third is still being assembled. Sized to three, the
                // band came back full at `1943/2153 MiB live` and a 55 MiB
                // piece had nowhere to go while 6.2 GiB sat free in the region.
                dit_band_bytes = (file_bytes - blocks_bytes) + per_block * 4 + vdn_w;
            }
        }
        // Shape the card for the DiT phase, again from the file itself. The
        // encoder is gone by now (unload_text above), so the band no longer has
        // to hold it -- and if this DiT streams, the band only has to hold the
        // residue plus the block window, which hands the rest of the arena to
        // the sampling activation. That is what sets the clip length the card
        // can reach, so it is measured per job rather than fixed per card.
        h3_retune_bands(device_, dit_band_bytes, "dit_sample");
        h3_ensure_vram(device_, dit_need, h3_active({warm_tok}), "dit_sample");
        auto loaded = h3_dit_cache().get(
            payload, device_, dtype_, "h3_dit", "H3-DiT",
            // Highest retention: 11.9 GiB that runs every step of every job.
            /*evict_priority=*/0.9, ds.path(),
            [ds, job_act_bytes](MinimaxH3DiT& m, torch::Device dev, c10::ScalarType dt,
                 const std::shared_ptr<const Weights>& host_w) {
                ComponentLoadScope _ls(StageKind::LOAD_DIT, "H3-DiT");
                // MASTER FIRST -- see the LTX DiT. Only the first cold load reads
                // the file, transiently; every re-materialise is RAM->VRAM.
                std::shared_ptr<SafetensorsFile> df;
                if (!host_w) df = ds.read();
                const WeightSource src = host_w ? WeightSource(*host_w) : WeightSource(*df);
                auto dcfg = MinimaxH3DiTImpl::config_from_file(src);
                // STREAM WHEN THE CHECKPOINT WILL NOT SIT RESIDENT.
                //
                // Decided from the file's real size against this card's budget,
                // not from a name or a flag: the same code has to serve a 12.5
                // GiB NVFP4 checkpoint that fits comfortably and a 21 GiB
                // int8_convrot one that does not. Three quarters of budget is the
                // line -- past it the DiT plus its activations plus any LoRA
                // leaves too little for the packed sequence, which is exactly how
                // int8 wedged the card in an OOM retry loop.
                const std::size_t file_b = ds->sum_bytes_with_prefix("");
                const std::size_t budget = dev.is_cuda()
                    ? Gpus::instance().card(dev.index()).arena_total_vram() : 0;
                // HALF THE BUDGET, on the weights alone. The first cut used
                // three quarters and included an activation estimate, and it did
                // not fire: 21 GiB of int8 weights against a 31.8 GiB budget only
                // crosses three quarters if the activation term exceeds 2.5 GiB,
                // so streaming stayed off and the card OOM-looped exactly as
                // before.
                //
                // Weights alone against half the budget is the honest test. The
                // DiT must coexist with its own activations, the packed
                // sequence's attention workspace, and any LoRA -- if the weights
                // are already half the card, that never fits.
                //   int8  21.0 GiB of 31.8 -> streams
                //   nvfp4 12.5 GiB of 31.8 -> stays resident
                // Two independent reasons to stream, either sufficient:
                //
                //  1. IT DOES NOT FIT. The size test below.
                //  2. IT IS FASTER ANYWAY -- [defaults] always_stream = h3_dit.
                //     When a block's H2D transfer is shorter than its compute the
                //     prefetcher hides it completely, so streaming costs nothing
                //     and buys back the upfront weight load. Measured on a 5090
                //     (4 steps, 73 frames): 240 MiB/block at ~4.4 GB/s = ~55 ms
                //     against ~95 ms of compute. The resident path instead pays
                //     3793 ms of load EVERY generation, because the 15 GB text
                //     encoder and the 12 GB DiT cannot both be resident and so
                //     evict each other job after job.
                //
                //  3. IT DOES NOT FIT AT THIS JOB'S GEOMETRY -- the real test,
                //     and the one LTX already uses. `file_b * 2 > budget` is a
                //     property of the CHECKPOINT, so it answered the same way
                //     for a 3 s 512x512 clip and a 10 s 768x768 one. Those are
                //     not the same question: 12.0 GiB of weights + ~2.4 GiB of
                //     activation fits a 31.8 GiB card with room to spare, while
                //     12.0 + 11.8 leaves ~8 GiB of margin that allocator
                //     fragmentation then eats -- which is how a job that fits on
                //     paper produced four `pool reclaim (bloat)` events and a
                //     3.76 GiB OOM mid-denoise.
                //
                // So: stream only when the weights plus THIS job's activation do
                // not fit in what the card ACTUALLY HAS FREE -- read, not
                // guessed. available_bytes() is the ledger's honest figure
                // (foreign-aware, and it already subtracts any in-flight
                // reservation), and the defrag below runs first, so by the time
                // this is evaluated the free pool has been handed back to the
                // driver and the number means what it says.
                //
                // An earlier cut compared against three quarters of the budget.
                // That reserved ~8 GiB on a 32 GiB card for nothing and pushed
                // jobs into streaming that fit with room to spare -- a 10 s
                // 768x768 clip needs ~23.5 GiB of 31.8 and was streamed anyway.
                // The activation term already carries its own margin
                // (kH3DitGateBpp is 340 against ~276 measured, ~20%), so
                // discounting the budget on top double-counts it.
                // TRUST A MEASUREMENT EXACTLY; DISTRUST AN EXTRAPOLATED CONSTANT.
                //
                // Where this geometry has been run before, job_act_bytes is the
                // worst peak actually observed for it and the comparison is
                // exact -- no discount, because a measured number needs none.
                //
                // Where it has NOT, the figure is kH3DitGateBpp extrapolated from
                // a calibration taken at 25752 tokens, and that is precisely what
                // failed: at 41472 tokens it cleared 30400 MiB free by 3.7 GiB,
                // went RESIDENT, overshot anyway, and turned a ~50 s denoise into
                // 93 s of OOM-retry grinding. So an UNMEASURED geometry must also
                // clear a margin before it may claim the card.
                //
                // This is deliberately NOT the old three-quarters-of-budget rule,
                // which reserved ~8 GiB on a 32 GiB card unconditionally and
                // streamed 10 s clips that fit with room to spare. It applies
                // only on the first sight of a shape, and disappears the moment
                // that shape has been measured once.
                // RESIDENT-OR-STREAM, via the ONE shared decision (section 0.2).
                // This was the same question LTX asks, spelled differently --
                // ceiling read through a different accessor, the always_stream
                // override applied here and not there, and the two free to drift
                // apart on the next fix to either. It is one call now.
                // The VDN branch's weights live with the DiT and are weights to
                // the fit: leaving them out let a 15 s clip go RESIDENT with the
                // card full (401 s in the arena's harvest loop vs 177 s streamed).
                const std::size_t vdn_w = runtime_tuning().h3_vdn
                    ? foxburrow::h3_vdn_resident_bytes(g_h3_dir / runtime_tuning().h3_vdn_dir,
                                                       runtime_tuning().h3_vdn_fp8_out, dt, dev)
                    : 0;
                dcfg.stream_blocks =
                    stream_component(dev, file_b + vdn_w, job_act_bytes, "h3_dit");
                // The defragmentation pass that used to live here is GONE, and
                // it is worth recording what it was for so nobody reinvents it.
                //
                // Everything above is about how many bytes are needed; this was
                // about whether they could be PLACED. The H3 DAG loads and drops
                // three large, differently-shaped components per job (15 GiB text
                // encoder -> DiT -> 5 GiB VAE), and under the caching allocator
                // each release handed its blocks back to the POOL, not the
                // driver. The next component wanted different sizes, could not
                // reuse them, and the pool ended up holding 12.8 GiB against
                // 325 MiB live -- free but unplaceable -- which the allocator
                // only unwound after an allocation had already failed (the
                // reactive `pool reclaim (bloat)` storm in the log).
                //
                // The arena cannot get into that state. A component of a given
                // layout always lands in the same slot, so dropping the text
                // encoder leaves a hole shaped exactly like the next text
                // encoder, and scratch is a band that resets rather than a set
                // of blocks that must happen to match. There is no bloat to
                // reclaim, so there is nothing to time correctly.
                if (dcfg.stream_blocks) {
                    // SAY WHICH REASON FIRED. Reporting "does not fit" for a
                    // checkpoint that fits perfectly well -- because the operator
                    // asked for streaming -- is the kind of confidently wrong log
                    // line that sends someone hunting a VRAM problem that is not
                    // there.
                    const bool too_big = file_b * 2 > budget;
                    spdlog::info("[minimax-h3] streaming DiT blocks ({}): "
                                 "checkpoint {} MiB, budget {} MiB",
                                 too_big ? "checkpoint + activations do not fit"
                                         : "[defaults] always_stream = h3_dit",
                                 file_b >> 20, budget >> 20);
                }
                m = MinimaxH3DiT(dcfg);
                // Lifetime and tenant are opened by ComponentStore::materialise,
                // which wraps this callback -- see the note there. Naming them
                // here as well would work and would be the start of the next
                // divergence: the store is on both the cold and the restore
                // path, and this callback is only on one.
                // STREAM FROM THE HOST MASTER, never the file. Set BEFORE load()
                // so a resident reload's blocks come from RAM too; load() records
                // only the PATH as the fallback.
                if (host_w) m->set_stream_host(host_w);
                m->load(src, ds.path(), dev, dt);
                // VDN hybrid attention: the branch weights and the checkpoint's
                // own default LoRA are part of the MODEL this entry holds (the
                // branch was trained with the adapted projections), so unlike a
                // user stack they load here and live with the module.
                if (runtime_tuning().h3_vdn)
                    foxburrow::load_h3_vdn(*m, g_h3_dir / runtime_tuning().h3_vdn_dir, dev, dt);
                // NO USER LORA HERE, deliberately. The build must produce the
                // plain weights and nothing else, so this entry is valid for
                // every job regardless of stack; the stack is applied to the
                // loaded module by the caller.
            },
            /*family=*/"h3", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{},
            // Whole file (empty prefix): it holds only the DiT. What a FULL
            // materialisation would cost, for the resident-or-stream question.
            /*stream_total_bytes=*/ds->sum_bytes_with_prefix(""),
            // HOST MASTER at FILE dtype -- packed NVFP4 / int8 stay packed, the
            // installer dispatches on the stored dtype exactly as it does off
            // the file. This is what lets the SafetensorsFile die: the master
            // owns its bytes (capture_file_to_host clones), and load_block reads
            // it. Before this the DiT streamed straight off the file every step
            // and the store had to pin the file for the entry's whole life.
            /*host_fn=*/[ds](torch::Device, c10::ScalarType dt) {
                auto f = ds.read();
                auto w = capture_file_to_host(*f, "", "h3:dit", dt);
                // PRE-CONVERT WHAT THE LOADER WOULD UPCAST ON EVERY LOAD.
                //
                // MinimaxH3DiTImpl::load asks for the adaLN projections, the
                // adaLN time table and the RoPE frequencies at fp32 -- they are
                // stored f16, and their error is multiplicative across every
                // block of every step, so the upcast itself is correct and stays.
                // What was wrong is WHERE it happened: 102 host-side `.to()`
                // calls per materialise, measured at 638-771 ms against 159 ms
                // of transfer on the same walk. Doing it once, here, makes the
                // loader's request a no-op and keeps those tensors on the
                // direct-DMA path.
                //
                // These keys are small relative to the checkpoint -- the bulk is
                // the 200 NVFP4 layers, which are untouched -- so the doubled
                // storage is a fraction of the master.
                w.retype_if([](const std::string& k) {
                    return k.find("adaln_proj.linear.") != std::string::npos
                        || k == "adaln_t_table"
                        || k == "rope.inv_freq";
                }, torch::kFloat32);
                return w;
            });
        dit_ = loaded.model;
        dit_payload_ = payload;
        dit_mu_ = loaded.mu;
        dit_sig_ = loaded.sig;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        dit_token_ = loaded.token;
    }
    // Apply the stack to the LOADED module, the way ComfyUI patches a live
    // model. Re-applied only when the stack actually changes; clear_loras()
    // first so deltas can never accumulate across jobs on a shared module.
    // The comparison and the mutation both happen against the COPY's sig
    // under its mutation mutex (LoraScope's contract): a lane-local key
    // desynced whenever another pipeline sharing the copy changed the stack,
    // and it could not survive a handle release at all.
    {
        // SharedModuleGuard, not a raw unique_lock (F7): apply_lora/
        // clear_loras enqueue async writes on THIS stream, and a raw lock
        // releases with no fence_release — a peer lane's fence_acquire then
        // waits on a stale writer_ev and can GPU-race the in-flight deltas
        // (the nan-fp8-multilane shape). The guard records the completion
        // event on release, exactly as anima/ltx already do.
        SharedModuleGuard ex(dit_mu_, device_, SharedModuleGuard::Mode::Exclusive);
        if (!dit_sig_ || *dit_sig_ != lkey) {
            dit_->clear_loras();
            torch::Tensor curve_grid;
            if (!req.resolved_loras.empty()
                && std::filesystem::exists(h3_adaln_curve_grid_path())) {
                try {
                    auto gf = SafetensorsFile::open(h3_adaln_curve_grid_path());
                    for (const auto& k : gf->keys()) {
                        curve_grid = gf->materialize(k).to(device_).to(torch::kFloat32);
                        break;
                    }
                } catch (const std::exception& e) {
                    spdlog::warn("[minimax-h3] adaLN curve grid unreadable ({})", e.what());
                }
            }
            for (const auto& [bag, scale] : req.resolved_loras) {
                ComponentLoadScope _lr(StageKind::APPLY_LORA, bag->label());
                dit_->apply_lora(WeightSource(*bag), scale, device_, dtype_, curve_grid);
            }
            if (dit_sig_) *dit_sig_ = lkey;
        }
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
        const auto want = tag ? payload_hash_of(*tag + ":h3_dit") : ComponentPayloadHash{};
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
        unload_text(); unload_dit();
        h3_ensure_vram(device_, vs->sum_bytes_with_prefix(""), {}, "vae");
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
                m = MinimaxH3VideoVAE(MinimaxH3VideoVAEImpl::config_from_file(src));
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
                auto f = vs.read();
                return capture_file_to_host(*f, "", "h3:vvae", dt);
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
        h3_ensure_vram(device_, as->sum_bytes_with_prefix(""), {}, "audio_vae");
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
                m = MinimaxH3AudioVAE(MinimaxH3AudioVAEImpl::config_from_file(src));
                // fp32 on disk and cheap; the vocoder's alias-free filters are
                // numerically delicate enough that bf16 is a false economy here.
                m->load(src, dev, torch::kFloat32);
            },
            /*family=*/"h3", /*min_bytes=*/nullptr,
            /*builder=*/{}, /*finish=*/{}, /*stream_total_bytes=*/0,
            /*host_fn=*/[as](torch::Device, c10::ScalarType dt) {
                auto f = as.read();
                return capture_file_to_host(*f, "", "h3:avae", dt);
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

// ---- stages ---------------------------------------------------------------
MinimaxH3Pipeline::TextOut
MinimaxH3Pipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    // Name the encoder that ACTUALLY runs -- the bundle's, which may be a
    // per-request override -- so the queue_stages row says which TE this job
    // used, not the INI default.
    set_stage_model((bundle_.text_encoder ? bundle_.text_encoder.path() : h3_text_path())
                        .filename().string());

    // EXACT-MATCH EMBEDDING CACHE. Re-rolling a prompt at a new seed, or
    // comparing two sampler settings, re-encodes conditioning that cannot have
    // changed -- and for H3 that is not just the 0.64 s encode but the 3.9 s
    // load in front of it, because the 15.5 GiB encoder is hard-released after
    // every job to make room for the DiT. A hit skips both.
    //
    // EXACT match only, never semantic. Approximate/similarity caching would
    // silently hand one prompt another prompt's conditioning, which is precisely
    // the failure the probe below exists to catch: the DiT renders a clean,
    // coherent video of the wrong thing and nothing downstream notices.
    //
    // Keyed on the encoder's own content tag as well, so swapping text_encoder
    // invalidates every entry rather than serving embeddings from the old model.
    const ModelSource source = bundle_.text_encoder ? bundle_.text_encoder
                                                    : ModelSource(h3_text_path());
    if (!bundle_.text_encoder) bundle_.text_encoder = source;
    const std::string cache_key = h3_text_cache_key(req, source);
    if (const auto hit = h3_text_emb_lookup(cache_key); hit) {
        spdlog::info("[h3-text] embedding cache HIT — skipped encoder load + encode");
        return {hit->states.to(device_), hit->tags.to(device_)};
    }

    auto& te = load_text();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({text_token_}));

    // fl2va: the keyframes go THROUGH the text encoder's vision tower as well as
    // through the VAE. The two roles are different — the VAE gives the DiT a
    // latent to anchor pixels to, the vision tower gives the LLM something to
    // describe — and skipping either leaves a model that still renders a video.
    std::vector<torch::Tensor> images;
    auto add_image = [&](const std::vector<std::uint8_t>& bytes) {
        if (bytes.empty()) return;
        auto hwc = foxburrow::to_rgb_hwc(decode_image_bytes(bytes, /*prefer_rgba=*/false));
        images.push_back(hwc.to(torch::kFloat32).div(255.0f).to(device_));
    };
    add_image(req.init_image);
    add_image(req.end_image);

    const SharedModuleGuard _lk(text_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*te, device_);
    auto enc = te->encode(req.positive_prompt, images);

    // ONE LINE PER TEXT ENCODE, permanently. Conditioning failure is never
    // visible downstream — the DiT happily samples its unconditional prior from
    // garbage context and returns a clean, coherent video of the wrong thing,
    // which is indistinguishable from "the prompt was weak" unless something
    // states what the encoder actually produced.
    {
        auto f = enc.states.to(torch::kFloat32);
        const auto nonfinite = (~torch::isfinite(f)).sum().item<int64_t>();
        spdlog::info("[h3-text] {} tokens x {} dim — mean {:.4f} std {:.4f} "
                     "min {:.3f} max {:.3f} non-finite {}",
                     enc.states.size(1), enc.states.size(2),
                     f.mean().item<float>(), f.std().item<float>(),
                     f.min().item<float>(), f.max().item<float>(), nonfinite);
    }
    h3_text_emb_store(cache_key, enc.states, enc.tags);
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
                                                    const Geometry& geo) {
    torch::NoGradGuard ng;
    set_stage_model(h3_video_vae_path().filename().string());
    if (req.init_image.empty() && req.end_image.empty()) return {};

    auto& vae = load_vvae();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({vvae_token_}));

    // The FIRST frame is the geometry anchor and is plain-stretched to the
    // canvas; the LAST frame is a follower and gets an aspect-preserving
    // cover-crop. That asymmetry is the reference's, and it matters: stretching
    // the follower too would fight the first frame's framing.
    auto prep = [&](const std::vector<std::uint8_t>& bytes, bool crop) {
        auto hwc = foxburrow::to_rgb_hwc(decode_image_bytes(bytes, /*prefer_rgba=*/false));
        hwc = crop ? h3_center_crop_resize(hwc, geo.height, geo.width)
                   : lanczos_resize_u8(hwc, geo.height, geo.width);
        // The VAE works in [-1, 1].
        return hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f)
                  .mul_(2.0f).sub_(1.0f).unsqueeze(0).to(device_);
    };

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
        auto n = h3_randn(r.sizes(), seed, r.device()).to(r.dtype());
        return r * aug + n * (1.0 - aug);
    };
    if (!req.init_image.empty()) {
        auto z = vae->encode(prep(req.init_image, /*crop=*/false));
        rows.push_back(blend(minimax_h3_patchify_video(z.to(torch::kFloat32), dcfg), req.seed));
    }
    if (!req.end_image.empty()) {
        auto z = vae->encode(prep(req.end_image, /*crop=*/true));
        // Every condition intentionally restarts the SAME RNG stream.
        rows.push_back(blend(minimax_h3_patchify_video(z.to(torch::kFloat32), dcfg), req.seed));
    }
    // Same cross-lane-handle release as text encode: the conditioning rows
    // are computed; the VAE handle must not outlive the stage on this lane.
    release_vvae();
    return rows.size() == 1 ? rows[0] : torch::cat(rows, 0);
}

void MinimaxH3Pipeline::release_for_dit_sample() {
    // RELEASE THE TEXT ENCODER before the DiT lands. The conditioning tensors
    // are already in hand (they are the sample stage's inputs); the encoder
    // will not run again this job, but its handle keeps the unload hook
    // DECLINING every eviction — so gemma (~8.8 GiB) sat beside the ~13 GiB
    // DiT on a card that cannot hold both plus the forward's transients.
    // Measured: solo H3, four reserve attempts, the reserve's evictor found
    // only declining hooks, the middle band stayed 21 GiB live, and the DiT
    // forward starved at a 390 MiB to_dtype. unload_text() existed for
    // exactly this and had NO caller in the H3 flow. The next job's
    // text_encode restores from the host master — a pure H2D, exactly what
    // the masters exist for.
    //
    // ORDER MATTERS: this whole set runs from the stage decomposer BEFORE
    // reserve_stage_run, not merely before load_dit. The reserve is where
    // the torch rung lives, and a reserve taken while the job's own
    // just-used encoder is still resident reads it as a hot-vetoed
    // shortfall (glucose 04:27:01: second torch in 27 s, TORCH COOLDOWN,
    // job bounced — the release then freed the exact 25,884 MiB 5 ms
    // later and the DiT loaded fine).
    unload_text();
    // Same reasoning for the VAEs: the video VAE (~5 GiB) encoded the keyframe
    // stages ago and is not consulted again until the decode AFTER this
    // sample; the audio VAE likewise. Held here they sat unused beside the
    // ~12 GiB DiT while the forward's transient tail starved at 388 MiB with
    // the middle band 10 MiB from full. The decode restores them from the
    // host master — ~1 s of pure H2D hidden against a ~30 s sample.
    unload_vvae();
    unload_avae();
    // EVICT the OTHER video engine's warm DiT before ours loads. On a card that
    // alternates H3 and LTX, the finished job's ~10-12 GiB DiT sits warm in the
    // weights band (its own unload_dit keeps it cached), so ours cannot fit the
    // band and spills into the middle, OOMing its ~9.7 GiB activation (~50% of
    // alternating jobs, run260). The video:1 group cap means no other video job
    // is running here, so the foreign DiT is idle and its hook grants.
    if (device_.is_cuda())
        Gpus::instance().card(device_.index()).evict_foreign_video_dits("h3_dit");
    // SETTLE the releases before the reserve/load. Their frees are deferred
    // behind lane-stream events; unsettled, the DiT cannot reuse the space and
    // the card fills twice (measured: 14,988 MiB pending at this exact point).
    // The stream is quiet here — the waits are near-free.
    if (device_.is_cuda()) {
        if (auto* card = Gpus::instance().card(device_.index()).arena();
            card != nullptr) {
            // FULL drain, not one head-sync tranche: the region claim below
            // wants the bands at their cleanest, and the stream is quiet here
            // so waiting out the whole queue is near-free.
            const auto settled = card->settle_wait_all();
            spdlog::info("[h3-dit] pre-sample releases settled ({} MiB) — arena {}",
                         settled >> 20, card->occupancy());
        }
    }
}

MinimaxH3Pipeline::SampleOut
MinimaxH3Pipeline::stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                                    const torch::Tensor& text_states,
                                    const torch::Tensor& text_tags,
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
    release_for_dit_sample();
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
    // JOB-PERSISTENT SETUP GETS WEIGHTS LIFETIME. These tensors -- the pack's
    // position ids, the rope tables (~1.1 GiB at 44k tokens), the refined text
    // states, the initial latents -- live for the WHOLE sampling run. Classed
    // Transient (the stage bracket's default) they landed interleaved with
    // setup churn at scattered middle-band addresses, and once the churn freed
    // they remained as PINS: the 04:02 refusal map shows 10.3 GiB of middle
    // free shredded into <2.9 GiB runs by exactly these blocks, refusing
    // dit_sample's 4.7 GiB attention transient on a card with room. Weights
    // lifetime packs them at the band's low edge instead, so the middle's
    // centre stays one contiguous run for the per-step churn.
    //
    // WHAT THIS TAG NOW MEANS. When it was written, Lifetime was a placement
    // BIAS inside one free list. Under granule segregation it is TENANCY:
    // Weights routes to the DURABLE band, so these job-lived tensors — over a
    // gigabyte of them at 44k tokens — are allocated and freed inside the band
    // the weight carve draws from, once per job. That is not what the durable
    // band is for; a resident is something kept because re-buying it costs a
    // PCIe transfer, and none of these are.
    //
    // NOT retagged here, deliberately. The 04:02 incident above is measured and
    // the obvious retag reproduces it one band over, so this is a video-path
    // behaviour change that needs its own measurement rather than a rider on
    // the segregation work. Arena::durable_unslotted() counts these bytes per
    // device and reports them as dur_ns in [alloc-outcomes]; read that before
    // changing this scope.
    std::optional<fb::LifetimeScope> _setup_w;
    if (device_.is_cuda()) _setup_w.emplace(fb::Lifetime::Weights);
    auto pack = MinimaxH3Pack::build(cfg, text_tags, text_len, geo.lat_t, geo.lat_h,
                                     geo.lat_w, geo.audio_t, kf, geo.frames, device_);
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
    std::optional<fb::BigTransientRegion> _big_region;
    if (device_.is_cuda() && job_activation_bytes_ > 0)
        _big_region.emplace(device_.index(), job_activation_bytes_);

    auto text = dit->refine_text(text_states[0].to(dtype_));

    const std::int64_t seed = req.seed;
    auto x_v = h3_randn({1, cfg.latents_dim, geo.lat_t, geo.lat_h, geo.lat_w},
                        seed, device_);
    // The audio stream needs its OWN noise: sharing the video generator would
    // correlate the two modalities' initial states.
    auto x_a = h3_randn({1, cfg.audio_dim, MinimaxH3Geom::kAudioChannels, geo.audio_t},
                        seed + 1, device_);
    _setup_w.reset();   // sampling churn below stays Transient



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
    const int    n_steps  = std::max(1, req.steps);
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
    const auto sig = use_beta ? h3_sigmas_beta(n_steps, shift_v)
                              : h3_sigmas(n_steps, shift_v);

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

    // ER SDE, the reference workflow's choice. It is a single-tensor sampler, so
    // the pack is flattened to [video | audio] and handed over as one state --
    // which is precisely what the carried audio exists to make valid, since the
    // whole pack then lives on the video schedule.
    if (use_ersde) {
        const auto vshape = x_v.sizes().vec();
        const auto ashape = x_a.sizes().vec();
        const int64_t vn = x_v.numel();
        auto packed = torch::cat({x_v.reshape({1, -1}), x_a.reshape({1, -1})}, 1);
        auto sig_t = torch::tensor(sig, torch::TensorOptions()
                                            .dtype(torch::kFloat32).device(x_v.device()));
        int step_i = 0;
        DenoiseFn den = [&](const torch::Tensor& xin, double sigma) {
            auto v_flat = xin.narrow(1, 0, vn).reshape(vshape);
            auto a_flat = xin.narrow(1, vn, xin.size(1) - vn).reshape(ashape);
            fb.step = step_i;   // progress/cancel: sample_er_sde_rf reports per step
            auto [vv, va] = dit->forward(v_flat, a_flat, cond_rows, text, pack, rope,
                                         sigma, shift_v, shift_a);
            h3_probe("v_video", vv, step_i);
            ++step_i;
            // The sampler works in DENOISED space; for CONST flow-matching the
            // model output is the velocity, so denoised = x - v * sigma.
            auto dv = (v_flat - vv * sigma).reshape({1, -1});
            auto da = (a_flat - va * sigma).reshape({1, -1});
            return torch::cat({dv, da}, 1);
        };
        auto out = sample_er_sde_rf(packed, sig_t, den, /*generator=*/nullptr,
                                    /*s_noise=*/1.0, /*max_stage=*/3);
        x_v = out.narrow(1, 0, vn).reshape(vshape);
        x_a = out.narrow(1, vn, out.size(1) - vn).reshape(ashape);
        const double a_sc = shift_v / shift_a;
        if (a_sc != 1.0) x_a = x_a / a_sc;
        release_dit();   // as the main sampler path does: no live DiT handle past this stage
        return {x_v, x_a};
    }
    //
    // Both streams are integrated identically, on the VIDEO sigma. That is not
    // an approximation: the DiT already returns the audio velocity scaled by
    // d(sigma_a)/d(sigma_v) precisely so one integration over the video schedule
    // is correct for audio too, which is why ComfyUI can run a stock sampler
    // over the video/audio pair as a single nested tensor.
    torch::Tensor old_den_v, old_den_a;
    double old_sigma_down = 0.0;
    h3_probe("sampler.text_states", text);
    h3_probe("sampler.cond_rows", cond_rows);
    h3_probe("sampler.x_video.init", x_v);
    h3_probe("sampler.x_audio.init", x_a);
    // NOTHING HAPPENS HERE ANY MORE, AND THAT IS THE POINT.
    //
    // Two mitigations used to sit between the probes above and the loop below,
    // and both were treating the same disease. Recording them so the shape is
    // recognisable if it ever comes back:
    //
    //   * A pre-loop card wipe when weights + activation came within 90% of the
    //     card. Measured at 44330 tokens: 21636 MiB admitted on a 32607 MiB
    //     card, the caching allocator grew to `reserved 30510 / live 12173`,
    //     driver-free fell to 822 MiB, and every large allocation crawled
    //     through the OOM-retry ladder -- a ~50 s denoise took 99 s. FBCache was
    //     skipping half the stack throughout and the clock did not move, because
    //     the run was allocator-bound, not compute-bound.
    //
    //   * A per-step free-VRAM floor, which was TRIED AND REVERTED: it fired
    //     three times per step, each time handing ~16 GiB back to the driver
    //     that the next block immediately re-cudaMalloc'd. The pool rebuilt to
    //     ~30 GiB inside a single step, trading OOM-retry stalls for allocation
    //     stalls at ~99 s either way.
    //
    // Both existed because the allocator over-reserved and only gave memory back
    // after a failure, so the choice was to pay early or pay late. The arena does
    // not over-reserve: scratch is a band that resets at stage end, weights live
    // in fixed slots, and a request that needs room displaces exactly what it
    // needs when it needs it. There is no pool to dump and no fragmentation to
    // pre-empt, so the denoise starts on the step it is asked to start on.
    for (std::size_t i = 0; i + 1 < sig.size(); ++i) {
        fb.step = static_cast<int>(i);
        apf.step = static_cast<int>(i);
        auto [v_v, v_a] = dit->forward(x_v, x_a, cond_rows, text, pack, rope,
                                       sig[i], shift_v, shift_a);
        // Per step: the velocity the net returned, and the state it produced.
        // A LoRA that is mis-scaled shows here as a velocity rms that climbs
        // step over step while the base run's stays flat.
        h3_probe("v_video", v_v, static_cast<int>(i));
        h3_probe("v_audio", v_a, static_cast<int>(i));
        const double s_i  = sig[i];
        const double s_dn = sig[i + 1];          // eta = 0 => sigma_down == sigma_next
        // The sampler works in DENOISED space; for CONST flow-matching the model
        // output is the velocity, so denoised = x - v * sigma. Euler steps from
        // the velocity directly and never reads the history, so skip the two
        // full-size latent allocations it would not use.
        // ONE schedule for both streams (bdcb886): x_a is the CARRIED variable,
        // already scaled onto the video clock, and the DiT returns its derivative
        // w.r.t. sigma_v -- so every quantity the sampler forms is built on
        // sigma_v for both streams.
        torch::Tensor den_v, den_a;
        if (!use_euler) {
            den_v = x_v - v_v * s_i;
            den_a = x_a - v_a * s_i;
        }

        if (use_euler || s_dn == 0.0 || !old_den_v.defined()) {
            // First step has no history, and the final step lands exactly on the
            // denoised estimate — both are plain Euler.
            const double dt = s_dn - s_i;
            x_v = x_v + v_v * dt;
            x_a = x_a + v_a * dt;
        } else {
            // Second-order multistep, arXiv 2308.02157, in log-sigma time.
            // ONE recurrence, on the video sigma ladder, for both streams -- the
            // carried variable is what makes that correct (bdcb886).
            const double t      = -std::log(s_i);
            const double t_old  = -std::log(old_sigma_down);
            const double t_next = -std::log(s_dn);
            const double t_prev = -std::log(sig[i - 1]);
            const double h  = t_next - t;
            const double c2 = (t_prev - t_old) / h;
            const double phi1 = std::expm1(-h) / (-h);
            const double phi2 = (phi1 - 1.0) / (-h);
            const double b1 = phi1 - phi2 / c2;
            const double b2 = phi2 / c2;
            const double eh = std::exp(-h);
            x_v = eh * x_v + h * (b1 * den_v + b2 * old_den_v);
            x_a = eh * x_a + h * (b1 * den_a + b2 * old_den_a);
        }

        old_den_v = den_v;
        old_den_a = den_a;
        old_sigma_down = s_dn;
        h3_probe("x_video", x_v, static_cast<int>(i));
        h3_probe("x_audio", x_a, static_cast<int>(i));
        report_step(static_cast<int>(i) + 1, static_cast<int>(sig.size()) - 1);
    }

    // UNDO THE CARRY. x_a is the carried variable throughout; as sigma_v -> 0,
    // sigma_a/sigma_v -> shift_a/shift_v, so the carried latent is exactly
    // `a_scale` times the true one and the audio VAE must be handed X_a/a_scale.
    // Dropping this is what blew the audio out last time.
    const double a_scale = shift_v / shift_a;
    if (a_scale != 1.0) x_a = x_a / a_scale;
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
    h3_probe("vae_decode.latent_in", latent);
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
    h3_probe("audio_decode.latent_in", latent);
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
