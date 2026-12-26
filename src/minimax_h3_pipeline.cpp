#include "foxburrow/safetensors.hpp"   // master_from_file
#include "foxburrow/weights.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/model_loader.hpp"
#include "foxburrow/content_digest.hpp"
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
#include "foxburrow/h3_veda.hpp"          // Veda sparse attention: per-denoise setup
#include "foxburrow/h3_latent_upscaler.hpp"   // the two-pass path's 2x latent upscaler
#include "foxburrow/sage_attention.hpp"   // sage_fp8_supported: the sparse kernel's card requirement
#include "foxburrow/plan_access.hpp"   // plan_repeat: the step loop
#include "foxburrow/sampler.hpp"
#include "foxburrow/noise_blend.hpp"   // make_job_generator: the seeded noise between sampler steps
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/versioned_file_cache.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <optional>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ScopeExit.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {

constexpr std::size_t MiB = 1024ull * 1024;

std::filesystem::path g_h3_dir = "models/minimax_h3";

// Every component loads through the one loader (model_loader.hpp), so the VRAM ledger sees H3 residency and can
// evict ACROSS families (held privately on the pipeline, LTX once reported tracked=0 against 14.7 GiB untracked).
// A component's key folds the pipeline's dtype whatever dtype its module runs in (the VAEs: fp16 and fp32), so
// every load of one content names the one master.

struct H3TextEmbedding {
    std::string key;
    torch::Tensor states;
    torch::Tensor tags;
};

std::mutex g_h3_text_embeddings_mutex;
std::deque<H3TextEmbedding> g_h3_text_embeddings;

std::string h3_text_embedding_key(const GenerateParams& req,
                                  const ModelSource& source) {
    ContentDigest digest;
    digest.field("foxburrow-h3-text-embedding-v1");
    digest.field(source.content_tag());
    digest.field(req.positive_prompt);
    for (const auto* image : {&req.init_image, &req.end_image}) {
        digest.integer(image->size());
        digest.bytes(image->data(), image->size());
    }
    // The reference pictures are shown to the encoder at a size that follows
    // the canvas, so the canvas is part of what was encoded.
    digest.integer(req.ref_images.size());
    for (const auto& image : req.ref_images) {
        digest.integer(image.size());
        digest.bytes(image.data(), image.size());
    }
    if (!req.ref_images.empty()) {
        digest.integer(static_cast<std::uint64_t>(req.width));
        digest.integer(static_cast<std::uint64_t>(req.height));
    }
    return digest.finish();
}

std::optional<H3TextEmbedding> h3_text_embedding_lookup(const std::string& key) {
    if (runtime_tuning().h3_text_cache_entries <= 0) return std::nullopt;
    std::lock_guard lock(g_h3_text_embeddings_mutex);
    for (auto it = g_h3_text_embeddings.begin(); it != g_h3_text_embeddings.end(); ++it) {
        if (it->key != key) continue;
        auto hit = *it;
        g_h3_text_embeddings.erase(it);
        g_h3_text_embeddings.push_front(hit);
        return hit;
    }
    return std::nullopt;
}

void h3_text_embedding_store(std::string key, const torch::Tensor& states,
                             const torch::Tensor& tags) {
    const int limit = runtime_tuning().h3_text_cache_entries;
    if (limit <= 0 || !states.defined()) return;
    H3TextEmbedding entry{
        std::move(key), transfer_prepared_tensor(states, torch::kCPU),
        tags.defined() ? transfer_prepared_tensor(tags, torch::kCPU) : torch::Tensor{}};
    std::lock_guard lock(g_h3_text_embeddings_mutex);
    for (auto it = g_h3_text_embeddings.begin(); it != g_h3_text_embeddings.end(); ++it) {
        if (it->key == entry.key) {
            g_h3_text_embeddings.erase(it);
            break;
        }
    }
    g_h3_text_embeddings.push_front(std::move(entry));
    while (static_cast<int>(g_h3_text_embeddings.size()) > limit)
        g_h3_text_embeddings.pop_back();
}

// The tokenizer is a pure CPU table shared by every lane; load it once.
std::shared_ptr<const Qwen3Tokenizer> h3_tokenizer() {
    static VersionedFileCache<Qwen3Tokenizer> cache;
    const auto path = h3_tokenizer_path();
    std::error_code error;
    auto tokenizer = cache.get(path, [](const std::filesystem::path& file) {
        return VersionedFileCache<Qwen3Tokenizer>::Loaded{
            std::make_shared<const Qwen3Tokenizer>(Qwen3Tokenizer::load(file)), 0};
    }, &error);
    if (!tokenizer)
        throw std::runtime_error("H3 tokenizer file is unavailable: " + path.string() + " (" + error.message() + ")");
    return tokenizer;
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
        return flow_time_shift(shift, static_cast<double>(i + 1) / kTable);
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
        out.push_back(flow_time_shift(shift, t));
    }
    return out;
}

// comfy.utils.common_upscale(..., "center"): centre-CROP to the target aspect,
// then resize. Deliberately NOT a letterbox — bars are content the model has to
// reconcile against generated frames that do not have them.
torch::Tensor h3_center_crop_resize(const torch::Tensor& src_hwc,
                                    int64_t out_h, int64_t out_w) {
    const auto host_sizes = fb::weight_sizes(src_hwc);   // (a host picture: read plainly)
    const int64_t H = host_sizes.at(0), W = host_sizes.at(1);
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
    return transfer_prepared_tensor(t, dev);
}

}  // namespace

// ---------------------------------------------------------------------------
void set_h3_dir(const std::filesystem::path& p) { if (!p.empty()) g_h3_dir = p; }
std::filesystem::path h3_dir() { return g_h3_dir; }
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
    // (present = the registry knows the file: one answer for the choice and for its readiness)
    const auto int8 = g_h3_dir / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors";
    if (known_file(int8)) return int8;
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

// ---- geometry -------------------------------------------------------------
void MinimaxH3Pipeline::snap_canvas(int& width, int& height, bool two_pass) {
    const int    kMul       = two_pass ? 64 : 32;
    const double kMaxPixels = two_pass ? kTwoPassPixels : kSinglePassPixels;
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
        width  = std::max(kMul, static_cast<int>(std::llround(w / kMul)) * kMul);
        height = std::max(kMul, static_cast<int>(std::llround(h / kMul)) * kMul);
        return;
    }
    // A size the model cannot sample exactly (854x480, 1280x720, 1920x1080) is
    // sampled at the next size UP that it can, and the decoded frames are
    // cropped to what was asked for (Geometry::out_width / out_height).
    width  = std::max(kMul, (width  + kMul - 1) / kMul * kMul);
    height = std::max(kMul, (height + kMul - 1) / kMul * kMul);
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

bool MinimaxH3Pipeline::two_pass_for(const GenerateParams& req) {
    // By size: above [minimax_h3] two_pass_above_pixels, and always above
    // the single-pass area.
    const double above = std::min(runtime_tuning().h3_two_pass_above_pixels, kSinglePassPixels);
    return req.passes == 2 || (req.passes == 0 &&
           static_cast<double>(req.width) * static_cast<double>(req.height) > above);
}

MinimaxH3Pipeline::Geometry
MinimaxH3Pipeline::base_geometry_for(const GenerateParams& req) {
    auto g = geometry_for(req);
    if (!two_pass_for(req)) return g;
    g.width /= 2; g.height /= 2;
    g.lat_h = g.height / 16;
    g.lat_w = g.width  / 16;
    return g;
}

MinimaxH3Pipeline::Geometry
MinimaxH3Pipeline::geometry_for(const GenerateParams& req) {
    Geometry g;
    g.width = req.width; g.height = req.height;
    snap_canvas(g.width, g.height, two_pass_for(req));
    // The video is cropped to the requested size when that is inside the
    // sampled canvas (even numbers: the encoder's rule).
    g.out_width  = req.width  >= 2 && req.width  <= g.width  ? req.width  / 2 * 2 : g.width;
    g.out_height = req.height >= 2 && req.height <= g.height ? req.height / 2 * 2 : g.height;
    g.output_frames = std::max(1, req.frames);
    g.frames = snap_frames(req.frames);
    g.fps    = static_cast<int>(MinimaxH3Geom::kFps);
    g.lat_t  = latent_frames(g.frames);
    g.lat_h  = g.height / 16;
    g.lat_w  = g.width  / 16;
    g.audio_t = MinimaxH3Geom::audio_latents(g.frames);
    return g;
}

// ---- component loading ----------------------------------------------------
MinimaxH3TextEncoder& MinimaxH3Pipeline::load_text(const PreparedGenerateHost& prepared) {
    if (!prepared.h3_inputs || !prepared.h3_inputs->text)
        throw std::logic_error("H3 text load requires prepared conditioning");
    const bool include_vision = !prepared.h3_inputs->text->images.empty();
    const ModelSource ts = prepared.bundle.text_encoder;
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("H3 text load requires a committed resource plan");
    const auto payload = h3_component_payload(prepared, ModelSubkind::H3Text,
        plan->streamed, plan->prefetch_depth);
    // THE PIPELINE HANDLE IS NOT A RESIDENCY ANSWER — ask the store, and refresh
    // the token AND the guard from the live copy. A stale token pins something
    // that no longer identifies the entry, so the pin protects nothing; a stale
    // mutex means each lane locks its own dead copy and the serialisation that
    // exists to stop cross-lane corruption silently does nothing.
    if (const auto warm = resident_component(payload, device_, dtype_, ModelSubkind::H3Text, lane_slot());
        text_ && warm.valid()) {
        text_ = warm.as<MinimaxH3TextEncoder>();
        text_token_ = warm.token();
        text_payload_ = payload;
        text_mu_    = warm.mutation_mu_ptr();
    } else if (text_) {
        unload_text();
    }
    if (!text_) {
        // The committed plan retired every previous H3 DiT before admission,
        // for resident and streamed encoders alike. Cached embeddings bypass
        // this load and may retain the warm DiT for the following stage.
        const bool stream_te = plan->streamed;
        const int te_depth = plan->prefetch_depth;
        LoadRecipe<MinimaxH3TextEncoder> recipe;
        recipe.cold_load = [ts, stream_te, te_depth, include_vision](MinimaxH3TextEncoder& m, const LoadContext& ctx) {
                const auto dev = ctx.device;
                const auto dt = ctx.dtype;
                const auto& host_w = ctx.master;
                // MASTER FIRST. host_w is the WHOLE file at file dtype (host_fn
                // below), so the resident embedding + vision tower AND the
                // streamed decoder layers all come from RAM on every
                // re-materialise. Only the very first cold load reads the file,
                // transiently; it dies at the end of this call.
                std::shared_ptr<SafetensorsFile> tf;
                if (!host_w) tf = ts.read();
                const WeightSource src = host_w ? WeightSource(*host_w) : WeightSource(*tf);
                auto config = MinimaxH3TextEncoderImpl::config_from_file(src);
                config.include_vision = include_vision;
                { ShapeModuleConstructionScope shape; m = MinimaxH3TextEncoder(config); }
                m->load(src, dev, dt, stream_te, te_depth, host_w);
            };
        // HOST MASTER over the WHOLE file at FILE dtype (packed NVFP4 / int8 stay packed -- nvfp4_weight_only /
        // int8_convrot install the packed form). Whole file, not just the streamed span, and unconditionally: the
        // master is the ONLY thing a re-materialise may read from, in either mode. It owns its bytes.
        recipe.host = [ts](const LoadContext& ctx) {
                return h3_prepared_host_weights(ts, ModelSubkind::H3Text, ctx.dtype);
            };
        // (only the decoder layers stream; the embedding table and vision tower are resident, so the streamed
        // total is the layers' span alone)
        auto loaded = component_on<MinimaxH3TextEncoder>(payload, device_,
            LoadSpec{.subkind = ModelSubkind::H3Text, .label = "H3-Qwen3VL", .dtype = dtype_,
                     .load_stage = StageKind::LOAD_TEXT_ENCODER, .streamed = stream_te,
                     .stream_total_bytes = stream_te ? ts->sum_bytes_with_prefix("model.layers.") : 0},
            std::move(recipe));
        text_ = loaded.model;
        text_payload_ = payload;
        text_mu_ = loaded.mu;
        // (writer fence: recorded by the loader's materialise before the copy is published)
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
    // Both resident and streamed encoders retire here. The next DiT plan
    // independently verifies that no encoder from any lane remains resident.
    const bool had = static_cast<bool>(text_);
    text_token_ = kNoTenant;
    text_ = MinimaxH3TextEncoder{nullptr};
    // Retire the exact shape/streaming representation acquired by this lane.
    // Other lanes' phase exclusions are enforced by the shared claim planner;
    // an unsuffixed source hash cannot identify their prepared representations.
    if (text_payload_ != ComponentPayloadHash{})
        drop_component(text_payload_, device_, dtype_, ModelSubkind::H3Text);
    text_payload_ = ComponentPayloadHash{};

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
        LoadRecipe<MinimaxH3DiT> recipe;
        recipe.cold_load = [ds, sources, loras, streamed, depth](MinimaxH3DiT& model, const LoadContext& ctx) {
                const auto device = ctx.device;
                const auto dtype = ctx.dtype;
                const auto& host = ctx.master;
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
                // (the checkpoint's own curve when it carries one, else the stock model's grid file -- on the host:
                //  apply_lora uploads it only when an adaLN adapter takes it, the one case the plan holds it, E44)
                if (!loras.empty()) {
                    if (auto own = minimax_h3_curve_grid_from_dit(source); own.defined()) {
                        spdlog::info("[minimax-h3] adaLN LoRA curve rebuilt from the checkpoint's own basis");
                        grid = own;
                    } else if (sources.h3_adaln_curve_grid) {
                        const auto file = sources.h3_adaln_curve_grid.read();
                        const auto keys = file->keys();
                        if (keys.size() != 1) throw std::logic_error("H3 adaLN grid must contain one tensor");
                        grid = file->materialize_ready(keys.front(), torch::kFloat32);
                    }
                }
                for (const auto& [weights, scale] : loras)
                    model->apply_lora(WeightSource(*weights), scale, device, dtype, grid);
            };
        recipe.host = [ds](const LoadContext& ctx) {
                return h3_prepared_host_weights(ds, ModelSubkind::H3Dit, ctx.dtype);
            };
        auto loaded = component_on<MinimaxH3DiT>(payload, device_,
            LoadSpec{.subkind = ModelSubkind::H3Dit, .label = "H3-DiT", .dtype = dtype_,
                     .load_stage = StageKind::LOAD_DIT, .streamed = streamed,
                     .stream_total_bytes = streamed ? ds->sum_bytes_with_prefix("blocks.") : 0},
            std::move(recipe));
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
    // Bundle-derived payload, not only this lane's memory — see unload_text. (A release never
    // throws for a bundle without the part: then only what this lane recorded is dropped.)
    {
        const ModelSource& ds = bundle_.primary;
        const auto tag = ds ? ds.known_content_tag() : std::nullopt;
        const auto want = tag ? payload_hash_of(*tag + ":h3_dit" + bundle_.h3_auxiliary_identity) : ComponentPayloadHash{};
        if (want.valid()) drop_component(want, device_, dtype_, ModelSubkind::H3Dit);
        if (dit_payload_ != ComponentPayloadHash{} && dit_payload_ != want)
            drop_component(dit_payload_, device_, dtype_, ModelSubkind::H3Dit);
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
    const ModelSource& vs = Bundle::part(bundle_.vae, "H3 video VAE");
    const auto payload = payload_hash_of(vs.content_tag() + ":h3_vvae");
    if (const auto warm = resident_component(payload, device_, dtype_, ModelSubkind::H3VideoVae, lane_slot());
        vvae_ && warm.valid()) {
        vvae_ = warm.as<MinimaxH3VideoVAE>();
        vvae_token_ = warm.token();
        vvae_payload_ = payload;
        vvae_mu_    = warm.mutation_mu_ptr();
    } else if (vvae_) {
        unload_vvae();
    }
    if (!vvae_) {
        LoadRecipe<MinimaxH3VideoVAE> recipe;
        recipe.cold_load = [vs](MinimaxH3VideoVAE& m, const LoadContext& ctx) {
                const auto dev = ctx.device;
                const auto& host_w = ctx.master;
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
            };
        // HOST MASTER, whole file at file dtype: a VRAM eviction of the 4.9 GiB VAE costs an H2D from RAM, never a
        // disk read.
        recipe.host = [vs](const LoadContext& ctx) {
                return h3_prepared_host_weights(vs, ModelSubkind::H3VideoVae, ctx.dtype);
            };
        auto loaded = component_on<MinimaxH3VideoVAE>(payload, device_,
            LoadSpec{.subkind = ModelSubkind::H3VideoVae, .label = "H3-VideoVAE", .dtype = dtype_,
                     .load_stage = StageKind::LOAD_VAE},
            std::move(recipe));
        vvae_ = loaded.model;
        vvae_payload_ = payload;
        vvae_mu_ = loaded.mu;
        // (writer fence: recorded by the loader's materialise before the copy is published)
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
    // Bundle-derived payload, not only this lane's memory — see unload_text. (A release never
    // throws for a bundle without the part: then only what this lane recorded is dropped.)
    {
        const ModelSource& vs = bundle_.vae;
        const auto tag = vs ? vs.known_content_tag() : std::nullopt;
        const auto want = tag ? payload_hash_of(*tag + ":h3_vvae") : ComponentPayloadHash{};
        if (want.valid()) drop_component(want, device_, dtype_, ModelSubkind::H3VideoVae);
        if (vvae_payload_ != ComponentPayloadHash{} && vvae_payload_ != want)
            drop_component(vvae_payload_, device_, dtype_, ModelSubkind::H3VideoVae);
        vvae_payload_ = ComponentPayloadHash{};
    }
}

MinimaxH3AudioVAE& MinimaxH3Pipeline::load_avae() {
    const ModelSource& as = Bundle::part(bundle_.audio_vae, "H3 audio VAE");
    const auto payload = payload_hash_of(as.content_tag() + ":h3_avae");
    if (const auto warm = resident_component(payload, device_, dtype_, ModelSubkind::H3AudioVae, lane_slot());
        avae_ && warm.valid()) {
        avae_ = warm.as<MinimaxH3AudioVAE>();
        avae_token_ = warm.token();
        avae_payload_ = payload;
        avae_mu_    = warm.mutation_mu_ptr();
    } else if (avae_) {
        unload_avae();
    }
    if (!avae_) {
        // (0.6 GiB that runs once per job, and the cheapest thing on the card to keep: its kind's weight sits
        // mid-table, ModelCache::evict_priority_for. The pipeline dtype is deliberately ignored: fp32 below.)
        LoadRecipe<MinimaxH3AudioVAE> recipe;
        recipe.cold_load = [as](MinimaxH3AudioVAE& m, const LoadContext& ctx) {
                const auto dev = ctx.device;
                const auto& host_w = ctx.master;
                std::shared_ptr<SafetensorsFile> af;
                if (!host_w) af = as.read();
                const WeightSource src = host_w ? WeightSource(*host_w) : WeightSource(*af);
                { ShapeModuleConstructionScope shape; m = MinimaxH3AudioVAE(MinimaxH3AudioVAEImpl::config_from_file(src)); }
                // fp32 on disk and cheap; the vocoder's alias-free filters are
                // numerically delicate enough that bf16 is a false economy here.
                m->load(src, dev, torch::kFloat32);
            };
        recipe.host = [as](const LoadContext& ctx) {
                return h3_prepared_host_weights(as, ModelSubkind::H3AudioVae, ctx.dtype);
            };
        auto loaded = component_on<MinimaxH3AudioVAE>(payload, device_,
            LoadSpec{.subkind = ModelSubkind::H3AudioVae, .label = "H3-AudioVAE", .dtype = dtype_,
                     .load_stage = StageKind::LOAD_VAE},
            std::move(recipe));
        avae_ = loaded.model;
        avae_payload_ = payload;
        avae_mu_ = loaded.mu;
        // (writer fence: recorded by the loader's materialise before the copy is published)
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
    // Bundle-derived payload, not only this lane's memory — see unload_text. (A release never
    // throws for a bundle without the part: then only what this lane recorded is dropped.)
    {
        const ModelSource& as = bundle_.audio_vae;
        const auto tag = as ? as.known_content_tag() : std::nullopt;
        const auto want = tag ? payload_hash_of(*tag + ":h3_avae") : ComponentPayloadHash{};
        if (want.valid()) drop_component(want, device_, dtype_, ModelSubkind::H3AudioVae);
        if (avae_payload_ != ComponentPayloadHash{} && avae_payload_ != want)
            drop_component(avae_payload_, device_, dtype_, ModelSubkind::H3AudioVae);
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
    // (each tensor's prepared dtype from its key and its header dtype: no tensor is read to learn its type)
    const auto file = source.read();
    return master_from_file(*file, std::string(to_string(component)), "", inference,
        {.dtype = [component, inference](const std::string& key, c10::ScalarType stored) {
            return h3_prepared_tensor_dtype(key, stored, component, inference);
        }});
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
    if (component == ModelSubkind::H3Text) {
        if (!prepared.h3_inputs || !prepared.h3_inputs->text)
            throw std::logic_error("H3 text identity requires prepared conditioning");
        kind += prepared.h3_inputs->text->images.empty() ? ":text-only" : ":vision";
    }
    if (component == ModelSubkind::H3Text || component == ModelSubkind::H3Dit)
        kind += streamed ? ":stream:" + std::to_string(depth) : ":resident";
    if (component == ModelSubkind::H3Dit)
        kind += prepared.bundle.h3_auxiliary_identity + ":lora:" + resolved_stack_sig(prepared.loras);
    return payload_hash_of(source->content_tag() + kind);
}

Sampler h3_sampler(const GenerateParams& req) {
    if (req.sampler == Sampler::Euler || req.sampler == Sampler::ErSde || req.sampler == Sampler::Lcm)
        return *req.sampler;
    return Sampler::ResMultistep;
}

bool h3_beta_schedule(const GenerateParams& req) {
    return req.scheduler == SigmaScheduler::Beta || req.scheduler == SigmaScheduler::Beta57;
}

std::pair<torch::Tensor, torch::Tensor> h3_integrate_latents(
    torch::Tensor x_v, torch::Tensor x_a, const std::vector<double>& sig,
    Sampler sampler, double audio_scale, std::int64_t noise_seed, bool audio_kept,
    const H3VelocityFn& velocity) {
    const bool euler = sampler == Sampler::Euler;
    if (sampler == Sampler::ErSde || sampler == Sampler::Lcm) {
        // The two samplers that take a denoiser (the model's clean-sample prediction) rather than the
        // velocity: video and audio packed into one row, so one call carries both. A kept sound (the
        // second pass) is not in the row: it is handed over as it is and comes back unchanged.
        // (every size through fb::, so the split at vn stays a formula of the latents' symbols: read plainly
        //  it froze the traced job's video length into the template, and every other size refused it, E9)
        const auto vshape = fb::shape(x_v), ashape = fb::shape(x_a);
        const auto vn = fb::numel(x_v), an = fb::numel(x_a);
        auto packed = audio_kept ? fb::reshape(x_v, {1, vn})
                                 : torch::cat({fb::reshape(x_v, {1, vn}), fb::reshape(x_a, {1, an})}, 1);
        auto schedule = torch::tensor(sig, torch::TensorOptions().dtype(torch::kFloat32));
        int step = 0;
        DenoiseFn denoise = [&](const torch::Tensor& input, double sigma) {
            auto video = fb::reshape(fb::narrow(input, 1, 0, vn), vshape);
            if (audio_kept) {
                auto vv = velocity(video, x_a, sigma, step++).first;
                return fb::reshape(video - vv * sigma, {1, vn});
            }
            auto audio = fb::reshape(fb::narrow(input, 1, vn, an), ashape);
            auto [vv, va] = velocity(video, audio, sigma, step++);
            return torch::cat({fb::reshape(video - vv * sigma, {1, vn}),
                               fb::reshape(audio - va * sigma, {1, an})}, 1);
        };
        // H3 keeps its established first-sigma offset; ComfyUI would use its
        // model's percent_to_sigma(1e-4) here (the Anima path does).
        // (LCM: the sampler step-distilled H3 models are made for, e.g. 10Eros-Max's 8-step turbo)
        // (the noise between steps from the job's own generator, seeded, on the CPU like the job's other
        // noise, so a seed gives the same clip on any card: from the card's shared default generator a
        // seed did not reproduce one. Not on the planner's meta trace, which has no numbers.)
        std::optional<at::Generator> gen;
        if (!packed.is_meta()) gen = make_job_generator(torch::kCPU, static_cast<std::uint64_t>(noise_seed));
        at::Generator* g = gen ? &*gen : nullptr;
        // (the step counted is the job's, which the velocity reports: SamplerProgressQuiet)
        SamplerProgressQuiet quiet;
        auto out = sampler == Sampler::Lcm ? sample_lcm_rf(packed, schedule, denoise, g)
                                : sample_er_sde_rf(packed, schedule, denoise, g, 1.0, 3, 1.0 - 1e-4);
        x_v = fb::reshape(fb::narrow(out, 1, 0, vn), vshape);
        if (!audio_kept) x_a = fb::reshape(fb::narrow(out, 1, vn, an), ashape);
    } else {
        torch::Tensor old_den_v, old_den_a;
        double old_sigma_down = 0.0;
        // (the step loop: a plan repeat, as sampler.cpp's "Step loops")
        const auto passes = std::max<std::int64_t>(0, static_cast<std::int64_t>(sig.size()) - 1);
        fb::plan_repeat("sampler_steps", foxburrow::plan::Dim(passes), [&](std::int64_t pass) {
            const auto i = static_cast<std::size_t>(pass);
            auto [v_v, v_a] = velocity(x_v, x_a, sig[i], static_cast<int>(i));
            const double s_i = sig[i], s_dn = sig[i + 1];
            torch::Tensor den_v, den_a;
            // (a kept sound is handed over as it is and returned unchanged, as on the denoiser path)
            if (!euler) { den_v = x_v - v_v * s_i; if (!audio_kept) den_a = x_a - v_a * s_i; }
            if (euler || s_dn == 0.0 || !old_den_v.defined()) {
                x_v = x_v + v_v * (s_dn - s_i);
                if (!audio_kept) x_a = x_a + v_a * (s_dn - s_i);
            } else {
                const double t = -std::log(s_i), t_old = -std::log(old_sigma_down);
                const double h = -std::log(s_dn) - t;
                const double c2 = (-std::log(sig[i - 1]) - t_old) / h;
                const double phi1 = std::expm1(-h) / (-h), phi2 = (phi1 - 1.0) / (-h);
                const double b1 = phi1 - phi2 / c2, b2 = phi2 / c2, eh = std::exp(-h);
                x_v = eh * x_v + h * (b1 * den_v + b2 * old_den_v);
                if (!audio_kept) x_a = eh * x_a + h * (b1 * den_a + b2 * old_den_a);
            }
            old_den_v = den_v; old_den_a = den_a; old_sigma_down = s_dn;
        });
    }
    if (audio_scale != 1.0) x_a = x_a / audio_scale;
    return {x_v, x_a};
}

std::vector<double> h3_refine_sigmas(int steps, double start, double shift) {
    // sigma = shift*t / (1 + (shift-1)*t); t0 is the time whose sigma is `start`.
    const double t0 = start / (shift - (shift - 1.0) * start);
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) {
        const double t = t0 * (1.0 - static_cast<double>(i) / static_cast<double>(steps));
        out.push_back(flow_time_shift(shift, t));
    }
    return out;
}

std::vector<int64_t> h3_keyframe_frames(const GenerateParams& req, int64_t frames) {
    std::vector<int64_t> keyframes;
    if (!req.init_image.empty()) keyframes.push_back(0);
    if (!req.end_image.empty()) keyframes.push_back(frames - 1);
    return keyframes;
}

MinimaxH3Pack h3_build_pack(const MinimaxH3Config& config, const GenerateParams& req,
    const MinimaxH3Pipeline::Geometry& geo, const torch::Tensor& text_tags, int64_t text_len,
    const std::vector<torch::Tensor>& references) {
    const auto keyframes = h3_keyframe_frames(req, geo.frames);
    // (each reference's grid from the sized picture itself, [1, 3, h, w])
    std::vector<std::array<plan::Dim, 2>> ref_grids;
    for (const auto& reference : references) {
        if (fb::rank(reference) != 4) throw std::logic_error("minimax-h3: a reference picture is not [1, 3, h, w]");
        ref_grids.push_back({plan::floordiv(fb::dim(reference, 2), 16), plan::floordiv(fb::dim(reference, 3), 16)});
    }
    return MinimaxH3Pack::build(config, text_tags, text_len, geo.lat_t, geo.lat_h, geo.lat_w,
                                geo.audio_t, keyframes, geo.frames, torch::kCPU, ref_grids);
}

std::shared_ptr<const PreparedH3Inputs> prepare_h3_inputs(
    const GenerateParams& req, const Pipeline::Bundle& bundle) {
    auto result = std::make_shared<PreparedH3Inputs>();
    const auto& source = Pipeline::Bundle::part(bundle.text_encoder, "H3 text encoder");
    if (const auto hit = h3_text_embedding_lookup(h3_text_embedding_key(req, source)))
        result->cached_text = H3TextEmbeddingSnapshot{hit->states, hit->tags};
    const auto config = MinimaxH3DiTImpl::config_from_source(bundle.primary);
    // The pictures of the request, decoded once. A two-pass request sizes them
    // twice, once per pass.
    std::vector<torch::Tensor> key_images, ref_images;
    if (!req.init_image.empty()) key_images.push_back(to_rgb_hwc(decode_image_bytes(req.init_image, false)));
    if (!req.end_image.empty()) key_images.push_back(to_rgb_hwc(decode_image_bytes(req.end_image, false)));
    for (const auto& bytes : req.ref_images)
        if (!bytes.empty()) ref_images.push_back(to_rgb_hwc(decode_image_bytes(bytes, false)));
    // What one pass takes from them at its geometry: the keyframes and
    // references at that size, their condition noise, and the pack's layout.
    // `shown`, when given, collects the pictures the text encoder is shown.
    const auto size_pictures = [&](PreparedH3Inputs& out, const MinimaxH3Pipeline::Geometry& geo,
                                   std::vector<torch::Tensor>* shown) {
        // (CHW-contiguous on the host: a permuted view's strides survive the upload, and the VAE's first reflect pad
        //  then copies it contiguous on the card -- a run-only allocation of the picture's size no plan holds, its
        //  Meta kernel making none (E49(b): 1.7 MiB at 704x416, the served h3_image_encode overdrafts))
        const auto normalised = [](const torch::Tensor& hwc) {
            // (.contiguous(): a no-op after the uint8 -> float copy, which already lays it out so; whatever dtype the
            //  picture arrives in, never a permuted view)
            return hwc.permute({2, 0, 1})
                .to(torch::kFloat32, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Contiguous)
                .contiguous()
                .div_(255.0f).mul_(2.0f).sub_(1.0f).unsqueeze(0);
        };
        for (std::size_t i = 0; i < key_images.size(); ++i) {
            const auto& image = key_images[i];
            // The first frame is resized whole; the last is centre-cropped to
            // the canvas (it follows the first only when both are given).
            const bool crop = i == 1 || req.init_image.empty();
            if (shown) shown->push_back(image.to(torch::kFloat32).div(255.0f));
            out.keyframes.push_back(normalised(crop ? h3_center_crop_resize(image, geo.height, geo.width)
                                                    : lanczos_resize_u8(image, geo.height, geo.width)));
        }
        // ref2va reference pictures (ComfyUI MiniMaxH3ReferenceToVideo, sizing
        // "match"): each keeps its aspect and is scaled DOWN, never up, to the
        // canvas's pixel area, then each side goes to a multiple of 32. The text
        // encoder is shown that same picture.
        for (const auto& image : ref_images) {
            const auto image_sizes = fb::weight_sizes(image);   // (a host picture: read plainly)
            const double h = static_cast<double>(image_sizes.at(0)), w = static_cast<double>(image_sizes.at(1));
            const double scale = std::min(1.0, std::sqrt(static_cast<double>(geo.width) * geo.height / (w * h)));
            const auto side = [&](double value) {
                return std::max<int64_t>(32, std::llround(value * scale / 32.0) * 32);
            };
            const int64_t th = side(h), tw = side(w);
            auto sized = lanczos_resize_u8(image, static_cast<int>(th), static_cast<int>(tw));
            if (shown) shown->push_back(sized.to(torch::kFloat32).div(255.0f));
            out.references.push_back(normalised(sized));
            // Every condition restarts the same random stream (ComfyUI
            // _cond_video_rows), so each reference draws from the request seed.
            const int64_t rows = (th / 16 / config.patch_h) * (tw / 16 / config.patch_w);
            out.reference_noise.push_back(h3_randn({rows, config.video_patch_dim()}, req.seed, torch::kCPU));
        }
        if (!out.keyframes.empty())
            out.condition_noise = h3_randn({geo.frame_rows(), config.video_patch_dim()}, req.seed, torch::kCPU);
    };
    const auto build_pack = [&](PreparedH3Inputs& out, const MinimaxH3Pipeline::Geometry& geo) {
        out.pack = h3_build_pack(config, req, geo, result->text->tags, result->text->tokens, out.references);
    };
    const bool two_pass = MinimaxH3Pipeline::two_pass_for(req);
    const auto full = MinimaxH3Pipeline::geometry_for(req);
    const auto geo = MinimaxH3Pipeline::base_geometry_for(req);
    // The text encoder is shown the pictures as the FULL canvas sizes them,
    // one pass or two: both passes then read the same text.
    std::vector<torch::Tensor> images;
    std::shared_ptr<PreparedH3Inputs> refine;
    if (two_pass) {
        refine = std::make_shared<PreparedH3Inputs>();
        size_pictures(*refine, full, &images);
        size_pictures(*result, geo, nullptr);
    } else {
        size_pictures(*result, geo, &images);
    }
    result->text = prepare_h3_text(req.positive_prompt, images,
        MinimaxH3TextEncoderImpl::config_from_file(bundle.text_encoder.header()), *h3_tokenizer());
    build_pack(*result, geo);
    result->video_noise = h3_randn({1, config.latents_dim, geo.lat_t, geo.lat_h, geo.lat_w}, req.seed, torch::kCPU);
    result->audio_noise = h3_randn({1, config.audio_dim, MinimaxH3Geom::kAudioChannels, geo.audio_t}, h3_seed_plus(req.seed, 1), torch::kCPU);
    const double shift = req.flow_shift > 0 ? req.flow_shift : MinimaxH3Geom::kSigmaShiftVideo;
    result->sigmas = h3_beta_schedule(req) ? h3_sigmas_beta(std::max(1, req.steps), shift)
                                           : h3_sigmas(std::max(1, req.steps), shift);
    if (refine) {
        build_pack(*refine, full);
        // Fresh noise on the full grid (the upscaler's notes: copying the
        // first pass's noise up is out of distribution for this model).
        refine->video_noise = h3_randn({1, config.latents_dim, full.lat_t, full.lat_h, full.lat_w}, h3_seed_plus(req.seed, 2), torch::kCPU);
        refine->sigmas = h3_refine_sigmas(
            req.refine_steps > 0 ? req.refine_steps : runtime_tuning().h3_refine_steps,
            req.refine_sigma > 0.0f ? static_cast<double>(req.refine_sigma) : runtime_tuning().h3_refine_sigma, shift);
        result->refine = std::move(refine);
    }
    return result;
}

// ---- stages ---------------------------------------------------------------
MinimaxH3Pipeline::TextOut
MinimaxH3Pipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    // Name the encoder that ACTUALLY runs -- the bundle's, which may be a
    // per-request override -- so the queue_stages row says which TE this job
    // used, not the INI default.
    set_stage_model(Bundle::part(bundle_.text_encoder, "H3 text encoder").path().filename().string());

    if (!req.prepared_host || !req.prepared_host->h3_inputs || !req.prepared_host->h3_inputs->text)
        throw std::logic_error("H3 text stage requires CPU prepared input");

    const ModelSource& source = bundle_.text_encoder;
    const auto cache_key = h3_text_embedding_key(req, source);
    if (const auto& hit = req.prepared_host->h3_inputs->cached_text) {
        spdlog::info("[h3-text] embedding cache HIT — skipped encoder load + encode");
        return {transfer_prepared_tensor(hit->states, device_),
                transfer_prepared_tensor(hit->tags, device_)};
    }

    // A cache hit never acquires the encoder. On a miss this scope preserves the
    // mandatory phase boundary: all text work and the host cache copy complete,
    // then the encoder is released before the DiT can load.
    const auto release = c10::make_scope_exit([this] { unload_text(); });
    auto& te = load_text(*req.prepared_host);
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({text_token_}));

    const SharedModuleGuard _lk(text_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*te, device_);
    auto enc = te->encode(*req.prepared_host->h3_inputs->text);

    h3_text_embedding_store(cache_key, enc.states, enc.tags);

    // The scope releases this lane's handle after its guards, including when
    // encoding throws. Cached storage remains available for subsequent jobs.
    return {enc.states, enc.tags};
}

torch::Tensor MinimaxH3Pipeline::stage_image_encode(const GenerateParams& req,
                                                    const Geometry&) {
    torch::NoGradGuard ng;
    const auto release = c10::make_scope_exit([this] { release_vvae(); });
    set_stage_model(Bundle::part(bundle_.vae, "H3 video VAE").path().filename().string());
    if (req.init_image.empty() && req.end_image.empty() && req.ref_images.empty()) return {};

    auto& vae = load_vvae();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({vvae_token_}));

    if (!req.prepared_host || !req.prepared_host->h3_inputs)
        throw std::logic_error("H3 image stage requires CPU prepared keyframes");
    const SharedModuleGuard _lk(vvae_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*vae, device_);

    MinimaxH3Config dcfg;   // patch geometry only — no weights touched
    std::vector<torch::Tensor> rows;
    // CONDITION NOISE AUGMENTATION. Keyframe rows are blended toward noise by
    // (1 - 0.999) and pinned at t=0.999 rather than at 1.0. Pinning them exactly
    // clean gives the model no freedom to reconcile the keyframe with what it
    // generates, which reads as the subject snapping rather than moving.
    const double aug = MinimaxH3Geom::kVisualCondTimestep;
    // One pass's rows: its keyframes, then its ref2va references in the
    // pack's order, each one latent frame at its own size blended toward its
    // own noise the same way. A two-pass request's second pass follows the
    // first; the sampler splits them by each pack's row count.
    const auto encode_pass = [&](const PreparedH3Inputs& pass) {
        for (const auto& frame : pass.keyframes) {
            // (each input arrives as the plan's plan_input makes it; the casts are the card's, as traced)
            auto z = vae->encode(fb::arriving_input(frame, device_));
            auto r = minimax_h3_patchify_video(z.to(torch::kFloat32), dcfg);
            if (aug < 1.0) {
                auto n = fb::arriving_input(pass.condition_noise, r.device()).to(r.scalar_type());
                r = r * aug + n * (1.0 - aug);
            }
            rows.push_back(r);
        }
        for (std::size_t i = 0; i < pass.references.size(); ++i) {
            auto z = vae->encode(fb::arriving_input(pass.references[i], device_));
            auto r = minimax_h3_patchify_video(z.to(torch::kFloat32), dcfg);
            if (aug < 1.0) {
                auto n = fb::arriving_input(pass.reference_noise.at(i), r.device()).to(r.scalar_type());
                r = r * aug + n * (1.0 - aug);
            }
            rows.push_back(r);
        }
    };
    encode_pass(*req.prepared_host->h3_inputs);
    if (req.prepared_host->h3_inputs->refine) encode_pass(*req.prepared_host->h3_inputs->refine);
    return rows.size() == 1 ? rows[0] : torch::cat(rows, 0);
}

void MinimaxH3Pipeline::release_for_dit_sample() {
    unload_text();
    // Video/audio VAE copies are small beside the 5090 budget and are needed
    // immediately after sampling. Keep them evictable and warm. The committed
    // stage plan and arena may reclaim them if this exact job needs their bytes;
    // destroying them unconditionally made every warm five-second job pay the
    // same H2D again and defeated residency without helping the mandatory
    // text-encoder-before-DiT transition.
    release_vvae();
    release_avae();
    if (device_.is_cuda())
        Gpus::instance().card(device_.index()).evict_foreign_video_dits(ModelSubkind::H3Dit);
    if (device_.is_cuda()) {
        if (auto* card = Gpus::instance().card(device_.index()).arena(); card != nullptr) {
            const auto settled = card->settle_wait_all();
            spdlog::info("[h3-dit] pre-sample releases settled ({} MiB) — arena {}",
                         settled >> 20, card->occupancy());
        }
    }
}

MinimaxH3Pipeline::SampleOut
MinimaxH3Pipeline::stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                                    const torch::Tensor& text_states,
                                    const torch::Tensor&,
                                    const torch::Tensor& cond_rows) {
    return sample_pass(req, geo, text_states, cond_rows, /*refining=*/false, {}, {});
}

MinimaxH3Pipeline::SampleOut
MinimaxH3Pipeline::stage_dit_refine(const GenerateParams& req, const Geometry& geo,
                                    const torch::Tensor& text_states,
                                    const torch::Tensor& cond_rows,
                                    const torch::Tensor& base_video,
                                    const torch::Tensor& base_audio) {
    return sample_pass(req, geo, text_states, cond_rows, /*refining=*/true, base_video, base_audio);
}

// One pass of the sampler. `refining` false: the request's steps from noise,
// at the base geometry (the whole of a one-pass request). True: the second
// pass of a two-pass request, from the first pass's clean latent and sound.
// They are two STAGES, not one: a stage's workspace pool keeps every block it
// grows until the stage ends, so run as one stage the first pass's blocks sat
// unused under the second's and 1920x1088 planned 25 GiB for a forward that
// peaks at 16.
MinimaxH3Pipeline::SampleOut
MinimaxH3Pipeline::sample_pass(const GenerateParams& req, const Geometry& geo,
                               const torch::Tensor& text_states,
                               const torch::Tensor& cond_rows, bool refining,
                               const torch::Tensor& base_video,
                               const torch::Tensor& base_audio) {
    torch::NoGradGuard ng;
    const auto release = c10::make_scope_exit([this] { release_dit(); });
    // Name the DiT this job ACTUALLY samples with: the bundle's primary is the
    // registry entry the request named (w4a8_mixed, nvfp4, ...), which is what
    // load_dit reads.
    set_stage_model(Bundle::part(bundle_.primary, "H3 DiT").path().filename().string());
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

    // Which pixel frame each keyframe anchors. Only the first and the last are
    // representable — the model's restriction, not ours.
    std::vector<int64_t> kf;
    if (!req.init_image.empty()) kf.push_back(0);
    if (!req.end_image.empty())  kf.push_back(geo.frames - 1);
    const int64_t text_len = fb::raw_size(text_states, 1);
    if (!req.prepared_host || !req.prepared_host->h3_inputs)
        throw std::logic_error("H3 sampling requires CPU prepared pack");
    // ONE PASS OR TWO. `geo` is the video the request gets. A two-pass request
    // samples all of its steps at half that width and height, then its second
    // pass (the h3_dit_refine stage) finishes the upscaled latent at `geo`;
    // the image stage's rows hold the first pass's conditioning, then the
    // second's.
    const auto& first_inputs = *req.prepared_host->h3_inputs;
    const auto refine_inputs = first_inputs.refine;
    if (refining && (!refine_inputs || !base_video.defined() || !base_audio.defined()))
        throw std::logic_error("H3 second pass has no prepared inputs or no first-pass latent");
    const auto base_geo = base_geometry_for(req);
    const int64_t all_cond_rows = cond_rows.defined() ? fb::raw_size(cond_rows, 0) : 0;
    if (all_cond_rows != (first_inputs.pack.cond_rows + (refine_inputs ? refine_inputs->pack.cond_rows : plan::Dim(0))).value())
        throw std::runtime_error("h3_dit_sample: conditioning rows do not match the "
                                 "keyframes and reference pictures of the request");
    // The pass now sampling: its geometry, pack, conditioning rows and sigmas.
    Geometry cur = base_geo;
    MinimaxH3Pack pack;
    torch::Tensor cond;
    const auto enter_pass = [&](const PreparedH3Inputs& inputs, const Geometry& pass_geo, int64_t first_row) {
        cur = pass_geo;
        pack = inputs.pack;
        if ((pack.cond_rows - pack.ref_rows).value() != static_cast<int64_t>(kf.size()) * cur.frame_rows())
            throw std::runtime_error("h3_dit_sample: conditioning rows do not match the "
                                     "keyframes and reference pictures of the request");
        if (pack.text_len.value() != text_len) throw std::logic_error("H3 prepared text geometry changed");
        cond = pack.cond_rows.value() > 0 ? cond_rows.narrow(0, first_row, pack.cond_rows.value()) : torch::Tensor{};
        // (the pack's maps: CPU-prepared inputs arriving first, as the plan's trace makes them (fb::meta_input in
        //  h3_resource_plan); the noise, the rope and the text follow below, in the plan's order: E54)
        pack.mod_tag = fb::arriving_input(pack.mod_tag, device_);
        pack.t_class = fb::arriving_input(pack.t_class, device_);
    };
    if (refining) enter_pass(*refine_inputs, geo, first_inputs.pack.cond_rows.value());
    else enter_pass(first_inputs, base_geo, 0);

    // ONE DENOISE AT A TIME PER CARD. See ltx_pipeline.cpp: two lanes feeding one
    // shared module concurrently corrupted output even with bit-identical weights
    // and activations, and the guard's CUDA-event fence is what makes the lock
    // mean what it looks like it means.
    const SharedModuleGuard _lk(dit_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*dit, device_);
    // The streamed blocks' session is this stage's: its rings retire on every exit while the guard still
    // excludes another stage (Anima's and MOSS's rule).
    const auto stream_release = c10::make_scope_exit([&dit] { dit->end_stream_session(); });
    if (dit->streaming()) dit->begin_stream_session();

    // THE REGION IS CLAIMED BEFORE ANY SAMPLING-SIDE CHURN -- now by the stage itself, before this body runs (the
    // runner's ExecutionScope and the stage's committed plan, gpu_runner.cpp), not here; the history below is why.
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

    // From noise, or (the second pass) from the first pass's clean latents; then the pass's rope and the text --
    // in the plan's order (h3_resource_plan: the noise inputs, the rope, refine_text), so the run walks its program
    // site by site (E54: uploaded after the text, the noise and the rope's tables were the pool's every run).
    auto x_v = refining ? base_video : fb::arriving_input(first_inputs.video_noise, device_);
    auto x_a = refining ? base_audio : fb::arriving_input(first_inputs.audio_noise, device_);
    const auto rope = minimax_h3_rope(pack.position_ids, dit->rope_inv_freq, device_, dtype_);
    auto text = dit->refine_text(text_states[0].to(dtype_));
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
    const bool use_beta = h3_beta_schedule(req);
    const auto& sig = refining ? refine_inputs->sigmas : first_inputs.sigmas;

    // INTEGRATOR. Four are implemented: res_multistep (the default; what
    // ComfyUI's official templates and the NVFP4 release specify), euler (what
    // the turbo LoRA's author ships and validates), er_sde, and lcm (what the
    // step-distilled merges such as 10Eros-Max recommend). All are ONE model eval
    // per step, so the choice does not affect timing.
    //
    // Resolved HERE, before the ladder log, so the log names the integrator
    // that actually runs. Previously an unrecognised name ("euler_a", "dpm++")
    // fell through to res_multistep silently while the log echoed the request
    // string -- A/B renders labelled "euler_a" were res_multistep.
    const auto integrator = h3_sampler(req);
    if ((req.sampler || !req.sampler_word.empty()) && integrator != req.sampler)
        spdlog::warn("[minimax-h3] sampler '{}' is not implemented for this family "
                     "(euler | res_multistep | er_sde | lcm) -- running res_multistep",
                     sampler_text(req));
    const char* samp_name = to_string(integrator);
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
    torch::Tensor kept_audio;   // the first pass's finished sound, during the second
    if (refining) {
        // THE SECOND PASS. The first left a clean latent at half size: double
        // it with the learned upscaler, mix the second pass's noise in at its
        // first sigma (x = sigma*noise + (1-sigma)*x0, the flow model's own
        // mix), and sample the few steps that are left at the full size. The
        // sound is finished: its rows are read clean and are not sampled.
        const auto upscaler = H3LatentUpscaler::load(h3_dir() / runtime_tuning().h3_upscaler, device_);
        const auto upscaled = upscaler->forward(x_v.to(torch::kFloat32)).to(x_v.scalar_type());
        kept_audio = x_a;
        // (an input arriving, as the first pass's noise does and as the plan's meta_input declares it: E65)
        const auto noise = fb::arriving_input(refine_inputs->video_noise, device_).to(upscaled.scalar_type());
        x_v = noise * sig.front() + upscaled * (1.0 - sig.front());
        spdlog::info("[minimax-h3] second pass: {}x{} -> {}x{} with {}, {} steps from sigma {:.4f}",
                     base_geo.width, base_geo.height, geo.width, geo.height,
                     std::filesystem::path(runtime_tuning().h3_upscaler).filename().string(),
                     sig.size() - 1, sig.front());
    }
    {
    foxburrow::FBCache fb;
    // Per-request override wins over the INI default: the bot sends fbcache=off
    // for HIGH quality (a 40-step budget should be 40 real steps) and on for
    // FAST. -1 = the bot said nothing -> [minimax_h3] fbcache as before.
    // The second pass's few steps all compute.
    fb.active           = refining ? false
                        : req.fbcache_override >= 0 ? (req.fbcache_override == 1)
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
    apf.video_start  = pack.video_start.value();
    apf.video_rows   = pack.video_rows.value();
    apf.frame_rows   = cur.lat_h * cur.lat_w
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
    const bool vdn_equipped = dit && dit->has_vdn();
    if (runtime_tuning().h3_vdn)
        vdn = foxburrow::h3_vdn_context(pack, cfg, vdn_equipped, runtime_tuning().h3_vdn_min_frames);
    vdn.profile          = runtime_tuning().h3_attn_profile;   // section attribution
    if (runtime_tuning().h3_vdn && !vdn_equipped)
        spdlog::warn("[minimax-h3] vdn requested but this DiT carries no branch weights — dense attention");
    else if (runtime_tuning().h3_vdn && !vdn.enabled)
        spdlog::info("[minimax-h3] vdn: {} latent frames, under h3_vdn_min_frames={} — dense attention",
                     pack.lat_t.value(), runtime_tuning().h3_vdn_min_frames);
    if (vdn.enabled)
        spdlog::info("[minimax-h3] VDN hybrid attention ON: F={} L={} grid={}x{} window chunk={} radius={} text_rows={}",
                     vdn.num_frames, vdn.tokens_per_frame.value(), vdn.grid_h.value(), vdn.grid_w.value(),
                     vdn.chunk, vdn.radius, vdn.text_len.value());
    foxburrow::H3VdnScope _vdnscope(&vdn);

    // Veda sparse attention (h3_veda.hpp). Armed for this denoise when the
    // request's MODEL is one of [minimax_h3] veda_models; the model decides and
    // nothing else does (no size rule). Every other model takes the dense path
    // untouched. The predictor's device copy lives for this denoise: it is
    // activation, counted by the stage plan's trace like any other tensor.
    foxburrow::H3VedaCtx veda;
    if (runtime_tuning().h3_veda_for(req.model)) {
        // A card without the sparse kernel cannot serve a Veda model at all:
        // running it dense would be a different model under the same name.
        if (!foxburrow::sage_fp8_supported(device_))
            throw std::runtime_error("h3: model '" + req.model + "' runs Veda sparse attention, which this card cannot (no fp8 tensor cores)");
        const auto line = foxburrow::h3_veda_prepare(veda, foxburrow::h3_dir() / runtime_tuning().h3_veda_predictor,
            foxburrow::h3_veda_geometry(pack, cfg), cfg.num_heads, cfg.head_dim, cfg.num_layers, device_);
        veda.profile = runtime_tuning().h3_attn_profile;
        spdlog::info("[minimax-h3] Veda sparse attention ON for model '{}': {} video tokens, {}",
                     req.model, pack.video_rows.value(), line);
    }
    foxburrow::H3VedaScope _vedascope(&veda);
    if (fb.active)
        spdlog::info("[minimax-h3] fbcache ON (thr={:.3f} warmup={} maxskip={} taylor={}) [{}]",
                     fb.threshold, fb.warmup_steps, fb.max_consec_skips, fb.taylor_order,
                     req.fbcache_override >= 0 ? "per-request override" : "INI default");
    else
        spdlog::info("[minimax-h3] fbcache OFF [{}] — every step computes",
                     req.fbcache_override >= 0 ? "per-request override" : "INI default");

    // Progress counts the steps of both passes as one run.
    const int steps_before = refining ? static_cast<int>(first_inputs.sigmas.size()) - 1 : 0;
    const int steps_total = static_cast<int>(first_inputs.sigmas.size()) - 1
                          + (refine_inputs ? static_cast<int>(refine_inputs->sigmas.size()) - 1 : 0);
    // (seed + 3 and + 4: the job's other noise is seed, + 1 and + 2, h3_prepare_inputs)
    auto sampled = h3_integrate_latents(x_v, refining ? kept_audio : x_a, sig, integrator,
        refining ? 1.0 : shift_v / shift_a, h3_seed_plus(req.seed, refining ? 4 : 3), refining,
        [&](const torch::Tensor& video, const torch::Tensor& audio, double sigma, int step) {
            fb.step = step; apf.step = step;
            auto out = dit->forward(video, refining ? kept_audio : audio, cond, text, pack, rope,
                                    sigma, shift_v, shift_a, refining);
            report_step(steps_before + step + 1, steps_total);
            return out;
        });
    x_v = std::move(sampled.first);
    x_a = refining ? kept_audio : std::move(sampled.second);
    if (fb.active)
        spdlog::info("[minimax-h3] fbcache: skipped {}/{} steps ({:.0f}% of the stack avoided)",
                     fb.skipped, fb.total_steps,
                     100.0 * fb.skipped / std::max(1, fb.total_steps));
    if (veda.enabled) {
        spdlog::info("[minimax-h3] Veda: {} sparse attention calls, {:.1f}% of full attention computed",
                     veda.calls, 100.0 * veda.compute_fraction());
        if (veda.profile) {
            std::string parts;
            for (int s = 0; s < foxburrow::H3VedaCtx::kSections; ++s)
                parts += fmt::format("{}{}={:.0f}ms", s ? " " : "",
                                     foxburrow::H3VedaCtx::section_name(s), veda.section_ms[s]);
            spdlog::info("[minimax-h3] Veda profile (synchronised, all blocks x steps): {}", parts);
        }
    }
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
    }
    return {x_v, x_a};
}

torch::Tensor MinimaxH3Pipeline::stage_vae_decode(const GenerateParams&,
                                                  const Geometry& geo,
                                                  const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete)
        throw std::logic_error("H3 video decode requires its committed resource plan");
    if (plan->tile_width != plan->tile_height || plan->tile_width < 0)
        throw std::logic_error("H3 video decode received an invalid spatial tile plan");
    const auto release = c10::make_scope_exit([this] { release_vvae(); });
    set_stage_model(Bundle::part(bundle_.vae, "H3 video VAE").path().filename().string());
    const std::size_t act = static_cast<std::size_t>(geo.width) *
                            static_cast<std::size_t>(geo.height) *
                            static_cast<std::size_t>(geo.frames) * 12ull;
    auto& vae = load_vvae(act);
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({vvae_token_}));
    const SharedModuleGuard _lk(vvae_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*vae, device_);

    if (plan->tiled()) set_stage_kind(StageKind::VAE_DECODE_TILED);
    auto pix = vae->decode(transfer_prepared_tensor(latent, device_),
                           plan->tile_width);          // [1,3,T,H,W] in [-1,1]
    // NVENC wants [T,3,H,W] in [0,1] and takes it straight off the GPU.
    auto clip = pix.squeeze(0).permute({1, 0, 2, 3}).add_(1.0f).mul_(0.5f).clamp_(0.f, 1.f);
    if (fb::raw_size(clip, 0) > geo.output_frames)
        clip = clip.narrow(0, 0, geo.output_frames);
    if (geo.out_height != geo.height || geo.out_width != geo.width)
        clip = clip.narrow(2, (geo.height - geo.out_height) / 2, geo.out_height)
                   .narrow(3, (geo.width - geo.out_width) / 2, geo.out_width);
    auto out = clip.contiguous();
    return out;
}

torch::Tensor MinimaxH3Pipeline::stage_audio_decode(const GenerateParams&,
                                                    const Geometry&,
                                                    const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    const auto release = c10::make_scope_exit([this] { release_avae(); });
    set_stage_model(Bundle::part(bundle_.audio_vae, "H3 audio VAE").path().filename().string());
    auto& vae = load_avae();
    const auto _pin = Gpus::instance().card(device_.index()).pin(
        h3_active({avae_token_}));
    const SharedModuleGuard _lk(avae_mu_, device_, SharedModuleGuard::Mode::Exclusive);
    record_module_stream(*vae, device_);
    auto wav = vae->decode(transfer_prepared_tensor(latent, device_)).squeeze(0);   // [2, L] fp32
    return wav;
}

std::vector<std::uint8_t>
MinimaxH3Pipeline::stage_encode_video(const GenerateParams& req, const Geometry& geo,
                                      const torch::Tensor& clip,
                                      const torch::Tensor& waveform) {
    VideoEncodeParams p;
    p.width   = geo.out_width;
    p.height  = geo.out_height;
    p.fps_num = geo.fps;
    p.fps_den = 1;
    p.cq      = req.video_cq;
    // NVENC, straight off the GPU: the clip is submitted in chunks from VRAM so
    // no raw frame ever crosses PCIe. Only the compressed bitstream comes back.
    auto audio = waveform;
    const auto samples = (static_cast<std::int64_t>(geo.output_frames) *
        MinimaxH3AudioVaeConfig{}.sample_rate + geo.fps - 1) / geo.fps;
    if (fb::raw_size(audio, -1) > samples) audio = audio.narrow(-1, 0, samples);
    return encode_video_h264_with_audio(clip, audio,
                                        static_cast<int>(MinimaxH3AudioVaeConfig{}.sample_rate),
                                        p);
}

}  // namespace foxburrow
