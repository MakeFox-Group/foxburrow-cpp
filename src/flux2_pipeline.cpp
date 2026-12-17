#include "foxburrow/diffusion_text_model.hpp"
// Flux2Pipeline — production wrapper for FLUX.2-klein text-to-image.
//
// Mirrors ZImagePipeline's shape: a bundle of 3 SafetensorsFile shared_ptrs
// (DiT + VAE + text encoder), lazy per-component load with GpuLedger
// residency, and a generate() that runs the same DAG-ready stages used
// from flux2_stages.cpp.

#include "foxburrow/residency.hpp"
#include "foxburrow/flux2_pipeline.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/flux2_dit.hpp"
#include "foxburrow/progress.hpp"               // report_step: progress + cancel poll
#include "foxburrow/component_id.hpp"            // content_tag / payload_hash_of
#include "foxburrow/component_model.hpp"         // content-addressed shared component masters
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (load timing)
#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/model.hpp"                  // family_compute_dtype
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_resource_plan.hpp"    // StageResourcePlanScope: the committed plan
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/vae_tile_selector.hpp"      // selected_vae_tiles: the plan's tiles

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <random>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

namespace foxburrow {

namespace {

constexpr int kMaxLength      = kFlux2TextTokens;
constexpr int kVaeStride      = 16;   // 8× conv downsample × 2 patch shuffle
constexpr int kInChannels     = 128;  // DiT in_channels = 32 × 2×2

// FINDING D: width/height MUST be a multiple of kVaeStride (16). Every spatial
// derivation below is `req.height / kVaeStride` — integer truncation that
// silently floors a non-/16 request (e.g. 1020 -> 1008px) with no signal.
// Validate explicitly so an invalid size is a loud error instead of a quiet
// pixel drop. For already-/16 inputs (1024, 1536, ...) this is a pure no-op,
// so output stays byte-identical for every valid size.
inline void check_stride_aligned(int width, int height) {
    TORCH_CHECK(width  > 0 && width  % kVaeStride == 0,
        "Flux2: width must be a positive multiple of ", kVaeStride,
        " (got ", width, ")");
    TORCH_CHECK(height > 0 && height % kVaeStride == 0,
        "Flux2: height must be a positive multiple of ", kVaeStride,
        " (got ", height, ")");
}
constexpr std::int64_t kPadId = 151643;

torch::Tensor make_img_ids(int B, int H, int W, torch::Device device) {
    auto h_axis = torch::arange(H, torch::TensorOptions().dtype(torch::kInt64));
    auto w_axis = torch::arange(W, torch::TensorOptions().dtype(torch::kInt64));
    auto grid = torch::meshgrid({h_axis, w_axis}, "ij");
    auto hh = grid[0].flatten();
    auto ww = grid[1].flatten();
    auto zero = torch::zeros({hh.size(0)}, hh.options());
    auto ids = torch::stack({zero, hh, ww, zero}, /*dim=*/-1);
    return ids.unsqueeze(0).expand({B, -1, -1}).contiguous().to(device);
}
torch::Tensor make_txt_ids(int B, int L, torch::Device device) {
    auto l_axis = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64));
    auto zero = torch::zeros({L}, l_axis.options());
    auto ids = torch::stack({zero, zero, zero, l_axis}, /*dim=*/-1);
    return ids.unsqueeze(0).expand({B, -1, -1}).contiguous().to(device);
}
double generalized_time_snr_shift(double t, double mu, double sigma) {
    return std::exp(mu) / (std::exp(mu) + std::pow(1.0 / t - 1.0, sigma));
}
double compute_empirical_mu(int image_seq_len, int num_steps) {
    constexpr double a1 = 8.73809524e-05, b1 = 1.89833333;
    constexpr double a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300) return a2 * image_seq_len + b2;
    const double m_200 = a2 * image_seq_len + b2;
    const double m_10  = a1 * image_seq_len + b1;
    const double a = (m_200 - m_10) / 190.0;
    const double b = m_200 - 200.0 * a;
    return a * num_steps + b;
}
std::vector<double> get_schedule(int num_steps, int image_seq_len) {
    const double mu = compute_empirical_mu(image_seq_len, num_steps);
    std::vector<double> ts(num_steps + 1);
    for (int i = 0; i <= num_steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / num_steps;
        ts[i] = generalized_time_snr_shift(t, mu, 1.0);
    }
    return ts;
}

// §7.6.2 process-wide content-addressed Flux2 VAE cache, mirroring the SDXL
// CLIP-L/CLIP-G caches and zimage_vae_cache(). The Flux2VAE is stateless across
// forwards (read-only weights), so a byte-identical VAE across checkpoints resolves
// to ONE refcounted GPU copy keyed by content payload. (global_vae_cache() is NOT
// reusable: it hard-codes the AutoencoderKL holder and keys on a source pointer.)
ComponentStore<Flux2VAE>& flux2_vae_cache() {
    static ComponentStore<Flux2VAE> inst;
    return inst;
}

// §7.6.2 process-wide content-addressed Flux2 DiT cache (mirrors zimage_dit_cache()).
// A streamed DiT's walk re-binds its blocks in place during forward(), so sharing
// is safe ONLY because stage_dit_sample holds the copy's mutation guard
// exclusively. (This used to claim one-task-per-GPU made it race-free; that gate
// is per LANE while the copy is per CARD.)
// A byte-identical Flux2 DiT resolves to ONE refcounted GPU copy keyed by
// content payload, keeping the scheduler residency credit ("flux2_dit" subkind,
// "flux2" family) sound. (Flux2 has NO LoRA path, so there is no streamer-LoRA
// leak to guard against, unlike the S3-DiT.)
ComponentStore<Flux2DiT>& flux2_dit_cache() {
    static ComponentStore<Flux2DiT> inst;
    return inst;
}

// The DiT's and the VAE's cache identities: their files' content and, for the DiT, its representation: a
// resident module (depth 0) and a streamed one at each prefetch depth are different components (a streamed
// module's session holds its rings at its depth). One answer for the loaders and plan_components.
ComponentPayloadHash flux2_dit_payload(const std::string& content_tag, int depth) {
    return payload_hash_of(content_tag + ":dit" + (depth ? ":streamed:" + std::to_string(depth) : std::string{}));
}
ComponentPayloadHash flux2_vae_payload(const std::string& content_tag) {
    return payload_hash_of(content_tag + ":vae");
}
// A DiT parameter the streamed walk owns (its double and single blocks): a streamed load leaves these to it.
bool flux2_dit_block_param(const std::string& key) {
    return key.rfind("double_blocks.", 0) == 0 || key.rfind("single_blocks.", 0) == 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// Flux2Pipeline::Impl — owns components + tokens.
// ---------------------------------------------------------------------------
struct Flux2Pipeline::Impl {
    torch::Device device;
    c10::ScalarType inference_dtype;
    const Qwen3Tokenizer& tokenizer;
    Bundle bundle;
    // Lane identity, mirrored from the owning Pipeline so the component loads
    // below can key their device copy per lane. Streamed components need one
    // copy per lane (the streamed walk re-binds parameters in place); fully
    // resident ones collapse to slot 0 in Model::slot_of and stay shared.
    int lane_slot = 0;

    Qwen3Model       qwen{nullptr};
    bool             qwen_loaded = false;
    TenantId tok_qwen = kNoTenant;
    Flux2DiT         dit{nullptr};
    bool             dit_loaded = false;
    TenantId tok_dit = kNoTenant;
    // STREAMED-FORWARD GUARD — identical reasoning to Z-Image's. The Flux2 DiT
    // block-streams in place on a copy keyed by physical cuda ordinal, so two
    // lanes of one card share the module and its single BlockPrefetcher. The
    // "one-task-per-GPU" justification above the cache is enforced per LANE,
    // not per card.
    std::shared_ptr<std::shared_mutex> dit_mu;
    // The Qwen3-8B encoder needs the same guard as the DiT: shared per-card
    // copy, in-place block streaming, module-resident RoPE cache. Missed when
    // the DiT got its lock.
    std::shared_ptr<std::shared_mutex> qwen_mu;
    // Same gap Z-Image had: the VAE is a shared per-card copy whose mutex was
    // never captured, so decode ran with no ordering against a peer lane's
    // load. Decode is a pure read, so the guard is taken SHARED.
    std::shared_ptr<std::shared_mutex> vae_mu;
    Flux2VAE         vae{nullptr};
    bool             vae_loaded = false;
    TenantId tok_vae = kNoTenant;

    // (dit_file removed in 3c: the DiT's block-streaming source now lives ON the
    // Flux2DiT module — its raw SafetensorsFile* is kept alive by the cache's
    // src_pin, not a pipeline member.)

    // The representation load_dit last loaded: the committed plan's prefetch depth, 0 when resident (load_dit
    // lets a held DiT of another representation go).
    int dit_depth = 0;

    // (The `Life` liveness guard is DELETED, same as Z-Image's. It documented
    // hooks that capture a shared_ptr<Life> and check `alive` before touching
    // this Impl — nothing captured it and nothing read it, so ~Impl was flipping
    // a flag with no reader. The hazard it named is genuinely covered: every
    // component registers through a content-addressed cache whose hook captures
    // weak_ptr<HolderT> + ComponentModel*, never this Impl.)

    Impl(torch::Device d, c10::ScalarType dt, const Qwen3Tokenizer& tok)
        : device(d), inference_dtype(dt), tokenizer(tok) {}

    ~Impl() {
        // No liveness flag to flip: no eviction hook points at this Impl at all.
        // No registry tokens are forgotten here: the Qwen3 / Flux2 DiT / VAE registry
        // entries now ALL belong to the content-addressed caches (qwen_module_cache(),
        // flux2_dit_cache(), flux2_vae_cache()), not this pipeline (3c). Dropping the
        // holder members below releases our use_count refs; each cache's own eviction
        // hook reclaims the GPU copy once the last holder releases. Calling reg->forget
        // here would yank a cache's entry out from under it.
        qwen = Qwen3Model(nullptr);
        dit  = Flux2DiT(nullptr);
        vae  = Flux2VAE(nullptr);
    }

    void empty_cache() {
        // Stock-only — same class as the other pipelines' release paths
        // (sweep<->remap driver-lock thrash, 2026-08-27).
        if (device.is_cuda()) {
            fb::FbCudaAllocator::instance().emptyStockCache();
        }
    }

    // (sum_file_bytes_with_prefix / streaming_footprint removed in 3c: the
    // per-instance streaming-peak file-byte math is dead — the content-addressed
    // caches measure the real resident footprint (allocated_bytes delta floored
    // by resident_module_bytes) and own the registry entry + unload hook. Stage
    // in stage_dit_sample / stage_vae_decode.)

    void unload_qwen_inner() {
        if (qwen_loaded) {
            spdlog::info("[{}] unloading Flux2 Qwen3-8B", device.str());
            // Qwen3-8B is now content-shared in qwen_module_cache(): the registry
            // token + entry belong to the CACHE, not this pipeline (3c). Drop our
            // holder ref only (clear our token reference WITHOUT touching the
            // registry); the cache's eviction hook reclaims the GPU copy once the
            // last holder (use_count) releases. reg->forget here would yank the
            // cache's entry.
            tok_qwen = kNoTenant;
            qwen = Qwen3Model(nullptr); qwen_loaded = false; empty_cache();
        }
    }
    void unload_dit_inner() {
        if (dit_loaded) {
            spdlog::info("[{}] unloading Flux2 DiT", device.str());
            // Flux2 DiT is now content-shared in flux2_dit_cache(): the registry token
            // + entry belong to the CACHE, not this pipeline (3c). Drop our holder ref
            // only; the cache's eviction hook reclaims the GPU copy once use_count falls.
            tok_dit = kNoTenant;
            dit = Flux2DiT(nullptr); dit_loaded = false; empty_cache();
        }
    }
    void unload_vae_inner() {
        if (vae_loaded) {
            spdlog::info("[{}] unloading Flux2 VAE", device.str());
            // The VAE is now content-shared in flux2_vae_cache(): the registry token
            // + entry belong to the CACHE, not this pipeline. Just drop our holder ref
            // (and forget our token reference WITHOUT touching the registry) — the
            // cache's eviction hook reclaims the GPU copy once the last holder
            // (use_count) releases. reg->forget here would yank the cache's entry.
            tok_vae = kNoTenant;
            vae = Flux2VAE(nullptr); vae_loaded = false; empty_cache();
        }
    }

    // (register_flux2_bytes removed in 3c: Qwen3-8B / Flux2 DiT now register
    // through their content-addressed ComponentModuleCache, which measures the
    // real resident footprint and owns the registry entry + unload hook. The VAE
    // already routed through flux2_vae_cache().)

    // ---- Qwen3-8B (streamed) ----
    // Routed through the SHARED qwen_module_cache(); GPU storage is allocated
    // ONLY for non-`layers.*` params (embed_tokens + final norm) inside the
    // loader closure. Layers are CPU-empty until the streaming forward copies
    // them in. Same pattern z-image uses for Qwen3-4B.
    Qwen3Model& load_qwen() {
        if (!qwen_loaded) {
            auto loaded = load_diffusion_qwen3(bundle.text_encoder, ModelFamily::Flux2,
                device, inference_dtype, stage_model_or("Flux2-Qwen3"), lane_slot);
            qwen = loaded.model;
            tok_qwen = loaded.token;
            qwen_mu = loaded.mu;
            qwen_loaded = true;
        }
        return qwen;
    }

    // ---- Flux2 DiT (head/tail resident, blocks streamed per-forward) ----
    // Same trick as Qwen3: allocate GPU storage only for non-block params
    // (img_in, txt_in, time_in, modulations, final_layer). Blocks stay
    // CPU-empty; the sample() forward streams each block in/out.
    Flux2DiT& load_dit() {
        // THE HELD DiT MUST BE THE REPRESENTATION THIS STAGE'S PLAN IS FOR (Z-Image's load_dit).
        const auto plan = StageResourcePlanScope::current();
        if (!plan || !plan->complete) throw std::logic_error("Flux2 DiT load has no committed resource plan");
        const bool streamed = plan->streamed;
        const int depth = streamed ? plan->prefetch_depth : 0;
        if (dit_loaded && dit_depth != depth) unload_dit_inner();
        if (dit_loaded) return dit;
        if (!bundle.primary) throw std::runtime_error("Flux2: no DiT");
        spdlog::info("[{}] loading Flux2 DiT ({})", device.str(), streamed ? "streaming blocks" : "resident");
        ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("Flux2 DiT"));

        // §7.6.2 content-addressed SHARED Flux2 DiT cache (flux2_dit_cache()). Key on
        // the DiT file's content_tag — a byte-identical DiT resolves to ONE refcounted
        // GPU copy, keeping the scheduler residency credit ("flux2_dit" subkind,
        // "flux2" family) sound. src_pin = the bundle's DiT SafetensorsFile shared_ptr:
        // the Flux2DiTStreamingSource installed below holds a RAW SafetensorsFile* into
        // it, so the pin MUST be that shared_ptr or the streaming source dangles.
        const auto payload = flux2_dit_payload(bundle.primary->content_tag(), depth);
        auto loaded = flux2_dit_cache().get(
            payload, device, inference_dtype, "flux2_dit",
            stage_model_or("Flux2 DiT"), /*evict_priority=*/1.0,
            bundle.primary.path(),
            [src = bundle.primary, streamed](Flux2DiT& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                auto f = src.read();   // transient
                Klein9BParams params;   // klein-9b-kv has identical arch to klein-9b
                m = Flux2DiT(params);
                // (a RESIDENT plan loads every parameter here; a streamed one the head and tail only)
                auto is_block = [streamed](const std::string& k) { return streamed && flux2_dit_block_param(k); };
                // A streamed load is PARTIAL: GPU-resident head/tail (img_in, txt_in, time_in,
                // modulations, final_layer); the double/single blocks stay CPU-empty
                // and the walk streams them per block during forward().
                const auto t0 = std::chrono::steady_clock::now();
                {
                    torch::NoGradGuard ng;
                    for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                        auto& t = kv.value();
                        if (!t.defined() || t.numel() == 0) continue;
                        if (is_block(kv.key())) continue;
                        const auto tdt = at::isFloatingType(t.scalar_type())
                            ? dt : t.scalar_type();
                        t.set_data(at::empty(t.sizes(),
                            at::TensorOptions().device(dev).dtype(tdt)));
                    }
                    std::size_t resident_count = 0;
                    for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                        auto& dst = kv.value();
                        if (!dst.defined() || dst.numel() == 0) continue;
                        if (is_block(kv.key())) continue;
                        auto entry = f->get(kv.key());
                        if (!entry) throw std::runtime_error("Flux2 DiT file has no tensor for " + kv.key());
                        auto cpu = f->materialize(kv.key());
                        if (cpu.scalar_type() != dst.scalar_type()) cpu = cpu.to(dst.scalar_type());
                        dst.data().copy_(cpu, /*non_blocking=*/true);
                        ++resident_count;
                    }
                    if (dev.is_cuda()) {
                        c10::cuda::CUDAGuard g(dev);
                        at::cuda::getCurrentCUDAStream(dev.index()).synchronize();
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    spdlog::info("  [Flux2 DiT] resident-load {}ms (params={}){}",
                                 std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                                 resident_count, streamed ? "; blocks streamed on demand" : "");
                }
                if (!streamed) return;

                // Install the block-streaming source ONTO the module. Blocks
                // stream from the host master; the path is only the fallback.
                Flux2DiTStreamingSource ssrc;
                ssrc.host = host_w;      // stream from RAM
                ssrc.device = dev;
                ssrc.dtype = dt;
                m->set_streaming_source(std::move(ssrc));
            },
            /*family=*/"flux2",
            /*min_bytes=*/nullptr, /*builder=*/{}, /*finish=*/{},
            /*stream_total_bytes=*/0,
            // Whole file (empty prefix): this file holds only the DiT, and its
            // streamed keys are block-prefixed rather than sharing one prefix.
            // (a streamed plan's only: a resident DiT loads from the file and never reads a master)
            /*host_fn=*/streamed ? ComponentStore<Flux2DiT>::HostFn(
                [src = bundle.primary](torch::Device, c10::ScalarType dt) {
                    auto f = src.read();
                    return capture_file_to_host(*f, "", "flux2:dit", dt, /*ready=*/true);
                }) : ComponentStore<Flux2DiT>::HostFn{},
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot);
        dit        = loaded.model;
        tok_dit    = loaded.token;
        dit_mu     = loaded.mu;   // shared-copy guard for the streamed forward
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        dit_loaded = true;
        dit_depth = depth;
        return dit;
    }

    // ---- Flux2 VAE (fully resident, ~336 MB at fp32) ----
    Flux2VAE& load_vae() {
        if (vae_loaded) return vae;
        if (!bundle.vae) throw std::runtime_error("Flux2: no VAE");
        spdlog::info("[{}] loading Flux2 VAE", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("Flux2 VAE"));

        // §7.6.2 content-addressed shared VAE. Key on the source file's size/mtime
        // fingerprint (content_tag) — a byte-identical VAE across checkpoints resolves
        // to ONE refcounted GPU copy. src_pin = the bundle's VAE SafetensorsFile so the
        // raw source can't dangle while the module is cached. The Flux2 VAE loads fp32.
        const auto payload = flux2_vae_payload(bundle.vae->content_tag());
        auto loaded = flux2_vae_cache().get(
            payload, device, torch::kFloat32, "vae",
            stage_model_or("Flux2 VAE"), /*evict_priority=*/1.0,
            bundle.vae.path(),
            [src = bundle.vae](Flux2VAE& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                m = Flux2VAE();
                m->to(dev);
                auto f = src.read();   // transient
                auto stats = load_state_dict_with_prefix(
                    *m, *f, /*prefix=*/"", dev, dt);
                // (never a silently uninitialised parameter)
                if (!stats.missing.empty())
                    throw std::runtime_error("Flux2 VAE file has no tensor for " + stats.missing.front());
            },
            /*family=*/"flux2", /*min_bytes=*/nullptr,
            // Host master (plan §2): fixed architecture, fp32, no LoRA, no
            // arch-dependent quantisation -- card-independent by construction.
            /*builder=*/[](Flux2VAE& m, torch::Device dev, c10::ScalarType) {
                m = Flux2VAE();
                m->to(dev);
            });
        vae        = loaded.model;
        tok_vae    = loaded.token;
        vae_mu     = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        vae_loaded = true;
        return vae;
    }

    // ---- End-to-end generate ----

};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
Flux2Pipeline::Flux2Pipeline(torch::Device device,
                             c10::ScalarType inference_dtype,
                             const Qwen3Tokenizer& tokenizer)
    : impl_(std::make_unique<Impl>(device, inference_dtype, tokenizer)) {}

void Flux2Pipeline::set_lane_slot(int s) noexcept {
    Pipeline::set_lane_slot(s);
    if (impl_) impl_->lane_slot = s;
}

Flux2Pipeline::~Flux2Pipeline() = default;

void Flux2Pipeline::set_bundle(Bundle bundle) {
    // Identity short-circuit (same trick z-image uses): if all three
    // shared_ptrs are identical to the current bundle, the components
    // are still valid — no need to evict.
    const bool same = impl_->bundle.primary      == bundle.primary
                   && impl_->bundle.vae          == bundle.vae
                   && impl_->bundle.text_encoder == bundle.text_encoder;
    // audit: key the short-circuit on bundle IDENTITY (like Z-Image), not on all-three-loaded. The
    // stage path deliberately drops Qwen3 mid-gen (stage_dit_sample → unload_qwen_inner), so requiring
    // qwen_loaded fell through on every consecutive same-checkpoint gen and unconditionally evicted the
    // still-resident 9B DiT + VAE → a full klein-9b cold reload (~9.9s/16.5s) each time. The lazy
    // loaders re-load Qwen3 on demand, so a stage that dropped it won't cascade-evict the valid DiT/VAE.
    if (same && impl_->bundle.primary) {
        return;
    }
    impl_->unload_qwen_inner();
    impl_->unload_dit_inner();
    impl_->unload_vae_inner();
    impl_->bundle = std::move(bundle);
}

void Flux2Pipeline::invalidate_loaded() {
    impl_->unload_qwen_inner();
    impl_->unload_dit_inner();
    impl_->unload_vae_inner();
}

// ---- Stage entry points (mirror Z-Image's stage_* layout) ----
//
// Each Stage subclass in src/stage_decomposers.cpp dispatches into exactly
// one of these. Calling them in sequence on the same GPU reproduces
// what impl_->generate() does — byte-identical output is the contract.

torch::Tensor Flux2Pipeline::stage_text_encode(const GenerateParams& req)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    TORCH_CHECK(req.prepared_host && req.prepared_host->text_tokens.size() == kMaxLength,
                "Flux2 text execution requires prepared tokens");
    const auto& ids = req.prepared_host->text_tokens;
    auto input_ids = torch::from_blob(const_cast<std::int64_t*>(ids.data()),
        {1, kMaxLength}, torch::TensorOptions().dtype(torch::kInt64)).to(device);
    impl_->load_qwen();
    SharedModuleGuard qwen_lk(impl_->qwen_mu, device,
        StageResourcePlanScope::current()->streamed
            ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    auto out = impl_->qwen->encode_concat_layers(input_ids, kFlux2TextLayers);
    // Release the shared Qwen3 handle. The hidden states are already computed,
    // so nothing needs the encoder again this job.
    //
    // This one is cross-family: qwen_module_cache() is a SINGLE
    // ComponentModuleCache shared by Z-Image, Flux2 AND Anima
    // (zimage_pipeline.cpp:181). A pipeline sitting on its handle makes the
    // cache's unload hook decline on use_count() > 1 for the OTHER families
    // too, not just its own. Anima proved it: a hires run logged
    // "DECLINED ... anima:qwen3" after its DiT and VAE releases had landed.
    impl_->qwen = Qwen3Model(nullptr); impl_->qwen_loaded = false;
    return out;
}

torch::Tensor Flux2Pipeline::stage_init_latent(const GenerateParams& req)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    check_stride_aligned(req.width, req.height);   // FINDING D
    int64_t effective_seed = req.seed;
    if (effective_seed == -1) {
        std::random_device rd;
        effective_seed = (static_cast<int64_t>(rd()) << 32) | rd();
        if (effective_seed < 0) effective_seed = -effective_seed;
    }
    // audit (FINDING A): do NOT seed the process-global torch RNG here. The
    // init noise below is drawn from the per-call `gen` (make_job_generator →
    // torch::randn(shape, gen, opts)); the global generator is never read on
    // this path. The manual_seed/cuda::manual_seed that used to live here only
    // mutated process-global RNG state, so two concurrent Flux2 jobs raced on
    // it. Removing it is byte-identical for any single job (nothing consumed
    // that state) and eliminates the cross-job race. Mirrors the monolithic
    // generate() path, which already dropped the global seeding.
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    const int L_img = Hlat * Wlat;
    auto gen = foxburrow::make_job_generator(device,
        static_cast<uint64_t>(effective_seed));
    return foxburrow::build_init_noise_for(gen,
        req.subseed, req.subseed_strength,
        {1, L_img, kInChannels}, device).to(impl_->inference_dtype);
}

torch::Tensor Flux2Pipeline::stage_dit_sample(const GenerateParams& req,
                                              const torch::Tensor& text_ctx,
                                              const torch::Tensor& init_noise)
{
    // (a Meta resource replay runs this body for its work and shapes: no card, no progress)
    c10::cuda::OptionalCUDAGuard g;
    if (impl_->device.is_cuda()) g.set_device(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    const bool replay = device.is_meta();
    // Qwen3 weights are large and are finished with by now, so drop them before
    // the DiT loads. (This used to credit the monolithic Impl::generate() with
    // doing the same — it does not: generate() calls load_qwen/load_dit/load_vae
    // with no unload and no ledger reservation anywhere between them. It is also
    // unreachable, since Flux2 decomposes and generate_direct only runs for
    // families that do not.)
    impl_->unload_qwen_inner();
    // The committed plan is the reservation (its weights, ring and work, traced from this body): the DiT is
    // loaded as the plan's representation.
    impl_->load_dit();
    // EXCLUSIVE for the whole sampling loop — see the Z-Image equivalent. The
    // streamed forward MUTATES this shared per-card copy (blocks are re-seated
    // onto CPU tensors mid-forward) and drives one member BlockPrefetcher from
    // the forwarding thread, so two lanes on a card must serialise rather than
    // merely be ordered. Uncontended at parallel_stages = 1.
    SharedModuleGuard dit_stream_lk(impl_->dit_mu, device,
                                    SharedModuleGuard::Mode::Exclusive);
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    const int L_img = Hlat * Wlat;
    auto img_ids = make_img_ids(/*B=*/1, Hlat, Wlat, device);
    auto txt_ids = make_txt_ids(/*B=*/1, kMaxLength, device);
    const int steps = std::max(1, req.steps > 0 ? req.steps : 4);
    auto schedule = get_schedule(steps, L_img);
    auto img_lat = init_noise;
    auto guidance = torch::Tensor{};
    // FINDING E: hoist the step-invariant txt projection + RoPE embeds out of
    // the denoise loop (byte-identical to the inline per-step computation).
    auto pre = impl_->dit->precompute(img_ids, text_ctx, txt_ids);
    for (int step = 0; step < steps; ++step) {
        // Per-step progress AND the cancellation poll — see progress.cpp.
        if (!replay) report_step(step, steps);
        const double t_curr = schedule[step];
        const double t_prev = schedule[step + 1];
        // Build the timestep in fp32 (see stage note above): the ×1000 FLUX
        // sinusoidal embedding must run at full precision, so the timestep must
        // not be pre-quantized to bf16 here.
        auto t_vec = torch::full({1}, t_curr,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto pred = impl_->dit->forward(img_lat, t_vec, guidance, pre);
        img_lat = img_lat + (t_prev - t_curr) * pred;
    }
    // Let go of this pipeline's handle so the component becomes EVICTABLE
    // (use_count -> 1 in the content-addressed cache). Same fix as
    // SdxlComponentOwner::release_clip_handles (c91222d) and Anima (ab63bf3),
    // both measured: while a pipeline holds a strong member, the cache's
    // unload hook declines every eviction and the deficit turns into a
    // placement DEFER instead. The module stays resident, so the next use is
    // a cache hit; what changes is that the card can reclaim it when it
    // genuinely needs to. Handle + loaded flag only -- the token stays, since
    // that is how a pinned component remains visible for the rest of the
    // stage (ed09d21).
    // The last block's forward may still be enqueued: order the copy's
    // release behind this stream before the handle (and evictability) drops.
    if (!replay) record_module_stream(*impl_->dit, device);
    impl_->dit = Flux2DiT(nullptr); impl_->dit_loaded = false;
    return img_lat;
}

torch::Tensor Flux2Pipeline::stage_vae_decode(const GenerateParams& req,
                                              const torch::Tensor& img_lat)
{
    // (a Meta resource replay has no card to select)
    c10::cuda::OptionalCUDAGuard g;
    if (impl_->device.is_cuda()) g.set_device(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    impl_->load_vae();
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    auto z = img_lat.transpose(1, 2).contiguous()
             .reshape({1, kInChannels, Hlat, Wlat})
             .to(torch::kFloat32);
    // Tiled as the committed plan chose (its edge on the decoder's own latent, latent units, and batch): the
    // batch norm and the 2x2 patch undone once, the decoder tiled (MOSS's decode).
    SharedModuleGuard vae_lk(impl_->vae_mu, device, SharedModuleGuard::Mode::Shared);
    record_module_stream(*impl_->vae, device);
    const auto tiles = selected_vae_tiles();
    auto z32 = impl_->vae->decoder_latent(z);
    if (!device.is_meta())
        set_stage_kind(tiles.tile_size > 0 && (plan::Dim(tiles.tile_size) < fb::dim(z32, 2)
                                               || plan::Dim(tiles.tile_size) < fb::dim(z32, 3))
            ? StageKind::VAE_DECODE_TILED : StageKind::VAE_DECODE);
    auto img = tiled_vae_decode(impl_->vae, z32, tiles.tile_size, flux2_vae_tile_overlap(tiles.tile_size),
                                tiles.tile_batch);
    if (device.is_meta()) {   // (a resource replay: its work is traced, nothing to wait for)
        impl_->vae = Flux2VAE(nullptr); impl_->vae_loaded = false;
        return img;
    }
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard sg(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }

    // Let go of this pipeline's handle so the component becomes EVICTABLE
    // (use_count -> 1 in the content-addressed cache). Same fix as
    // SdxlComponentOwner::release_clip_handles (c91222d) and Anima (ab63bf3),
    // both measured: while a pipeline holds a strong member, the cache's
    // unload hook declines every eviction and the deficit turns into a
    // placement DEFER instead. The module stays resident, so the next use is
    // a cache hit; what changes is that the card can reclaim it when it
    // genuinely needs to. Handle + loaded flag only -- the token stays, since
    // that is how a pinned component remains visible for the rest of the
    // stage (ed09d21).
    impl_->vae = Flux2VAE(nullptr); impl_->vae_loaded = false;
    return img;
}

GeneratedImage Flux2Pipeline::stage_pack_image(const GenerateParams& /*req*/,
                                               const torch::Tensor& img_out_in)
{
    auto img_out = (img_out_in.clamp(-1.0, 1.0) + 1.0) * 127.5;
    // .round() before the cast — to(kByte) truncates (~0.5/255 downward bias).
    img_out = img_out.round().clamp(0.0, 255.0).to(torch::kByte).cpu();
    img_out = img_out.squeeze(0).permute({1, 2, 0}).contiguous();
    const int H = img_out.size(0);
    const int W = img_out.size(1);
    GeneratedImage out;
    out.width  = W;
    out.height = H;
    const size_t nbytes = static_cast<size_t>(H) * W * 3;
    out.rgb.resize(nbytes);
    std::memcpy(out.rgb.data(), img_out.data_ptr<uint8_t>(), nbytes);
    return out;
}


torch::Device Flux2Pipeline::device() const { return impl_->device; }
c10::ScalarType Flux2Pipeline::inference_dtype() const { return impl_->inference_dtype; }
const Qwen3Tokenizer& Flux2Pipeline::tokenizer() const { return impl_->tokenizer; }
const Pipeline::Bundle& Flux2Pipeline::current_bundle() const { return impl_->bundle; }

Qwen3Model& Flux2Pipeline::load_qwen() { return impl_->load_qwen(); }
void Flux2Pipeline::unload_qwen()      { impl_->unload_qwen_inner(); }
bool Flux2Pipeline::qwen_loaded() const { return impl_->qwen_loaded; }
TenantId Flux2Pipeline::qwen_token() const { return impl_->tok_qwen; }

Flux2DiT& Flux2Pipeline::load_dit() { return impl_->load_dit(); }
void Flux2Pipeline::unload_dit()    { impl_->unload_dit_inner(); }
bool Flux2Pipeline::dit_loaded() const { return impl_->dit_loaded; }
TenantId Flux2Pipeline::dit_token() const { return impl_->tok_dit; }

Flux2VAE& Flux2Pipeline::load_vae() { return impl_->load_vae(); }
void Flux2Pipeline::unload_vae()    { impl_->unload_vae_inner(); }
bool Flux2Pipeline::vae_loaded() const { return impl_->vae_loaded; }
TenantId Flux2Pipeline::vae_token() const { return impl_->tok_vae; }

std::vector<ContentKey> Flux2Pipeline::plan_components(const Stage& stage, const GenerateParams& request,
                                                       const StageResourcePlan& plan) {
    if (!request.prepared_host) throw std::logic_error("Flux2 planning has no prepared host metadata");
    const auto& bundle = request.prepared_host->bundle;
    const auto& op = stage.op_tag();
    std::vector<ContentKey> keys;
    if (op == "flux2_dit_sample") {
        auto reference = stage.model_ref(); reference.subkind = ModelSubkind::Flux2Dit;
        keys.push_back({reference, component_representation_hash(
            flux2_dit_payload(bundle.primary.content_tag(), plan.streamed ? plan.prefetch_depth : 0),
            family_fixed_dtype(ModelFamily::Flux2).value(), "flux2_dit")});
    } else if (op == "flux2_vae_decode") {
        auto reference = stage.model_ref(); reference.subkind = ModelSubkind::Flux2Vae;
        keys.push_back({reference, component_representation_hash(flux2_vae_payload(bundle.vae.content_tag()),
                                                                 c10::kFloat, "vae")});
    }
    return keys;
}

std::vector<plan::PlanDraft> Flux2Pipeline::resource_plans(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& metadata, const GenerateParams& request, const Qwen3Tokenizer& tokenizer,
    int width, int height, std::deque<StageResourcePlan>& traced) {
    if (!request.prepared_host) throw std::logic_error("Flux2 planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    const auto& op = stage.op_tag();
    const bool denoise = op == "flux2_dit_sample";
    const bool decode = op == "flux2_vae_decode";
    if (!denoise && !decode) throw std::logic_error("Flux2 operation has no resource implementation: " + op);
    if (metadata.size() != (denoise ? std::size_t{2} : std::size_t{1}))
        throw std::logic_error("Flux2 " + op + " retained-input declaration is incomplete");
    const auto dtype = family_fixed_dtype(ModelFamily::Flux2).value();
    const std::vector<int> tiles = decode ? vae_tile_halvings(request, width, height, kFlux2VaeMinTile)
                                          : std::vector<int>{0};
    const int maximum_batch = decode ? vae_tile_batch_limit(request, card, false) : 1;
    // always_stream = flux2_dit forces the streamed residencies, as zimage_dit's and anima_dit's labels do.
    const bool resident_offered = denoise && !runtime_tuning().stream_always("flux2_dit");
    std::vector<plan::PlanDraft> alternatives;
    for (const auto tile : tiles) {
      for (int batch = tile ? maximum_batch : 1;; batch = std::max(1, batch / 2)) {
        auto& traced_plan = traced.emplace_back();
        auto* plan = &traced_plan;
        plan->representation = "flux2:" + op + ":" + std::to_string(tile);
        plan->tile_width = plan->tile_height = tile;
        plan->tile_batch = batch;
        if (decode) plan->forward_count = 0;
        plan->complete = true;
        std::vector<StreamingLayoutPlan> block_layouts;
        std::size_t block_storage = 0, block_upload = 0, block_count = 0;
        Flux2DiT replay_dit{nullptr};   // (held here: the stage body lets go of the pipeline's)
        Flux2Pipeline pipeline(torch::Device(torch::kMeta), dtype, tokenizer);
        pipeline.set_bundle(prepared.bundle);
        {
            // The modules the replay runs, shape-only, bound to Meta storage: constant work of the key's layouts
            // (paused: never the stage's trace or pool).
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            ShapeModuleConstructionScope shape;
            if (denoise) {
                auto dit = Flux2DiT(Klein9BParams{});
                dit->to(torch::kMeta, dtype);
                // Every parameter is the file's (by its own name, of its shape), held at the compute dtype.
                for (const auto& parameter : dit->named_parameters()) {
                    const auto source = prepared.bundle.primary.get(parameter.key());
                    if (!source || source->shape != fb::weight_sizes(parameter.value()))
                        throw std::logic_error("Flux2 DiT source differs from module: " + parameter.key());
                    const auto bytes = fb::weight_bytes(parameter.value());
                    if (flux2_dit_block_param(parameter.key())) block_upload = checked_resource_add(block_upload, bytes);
                    plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes,
                        aligned_device_tensor_bytes(bytes));
                    plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, bytes);
                }
                // (the streamed walk's blocks, each group's: their layouts are the rings')
                const auto add_block = [&](torch::nn::Module& block) {
                    const auto layout = module_layout(block, dtype);
                    ++block_count;
                    block_storage = checked_resource_add(block_storage, layout.bytes);
                    if (std::none_of(block_layouts.begin(), block_layouts.end(),
                                     [&](const auto& existing) { return existing.layout_hash == layout.hash; }))
                        block_layouts.push_back({"flux2-block-" + std::to_string(block_layouts.size()),
                                                 layout.hash, layout.bytes});
                };
                for (std::size_t index = 0; index < dit->double_blocks->size(); ++index)
                    add_block(*dit->double_blocks[index]);
                for (std::size_t index = 0; index < dit->single_blocks->size(); ++index)
                    add_block(*dit->single_blocks[index]);
                replay_dit = dit;
                pipeline.impl_->dit = dit;
                pipeline.impl_->dit_loaded = true;
                pipeline.impl_->dit_depth = 0;
            } else {
                auto vae = Flux2VAE();
                vae->to(torch::kMeta, torch::kFloat32);
                for (const auto& parameter : vae->named_parameters()) {
                    const auto source = prepared.bundle.vae.get(parameter.key());
                    if (!source || source->shape != fb::weight_sizes(parameter.value()))
                        throw std::logic_error("Flux2 VAE source differs from module: " + parameter.key());
                    plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes,
                        aligned_device_tensor_bytes(fb::weight_bytes(parameter.value())));
                    plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes,
                                                                   fb::weight_bytes(parameter.value()));
                }
                pipeline.impl_->vae = vae;
                pipeline.impl_->vae_loaded = true;
            }
        }
        StageResourcePlanScope selection(std::make_shared<StageResourcePlan>(*plan));
        MetaOperatorPlanningScope operators(card.cuda_index(), *plan, card.total_vram_bytes());
        torch::NoGradGuard no_grad;
        MetaAllocationTraceScope trace(512, true);
        auto output = denoise ? pipeline.stage_dit_sample(request, metadata[0], metadata[1])
                              : pipeline.stage_vae_decode(request, metadata[0]);
        auto draft = fb::draft_of(*plan);
        fb::finish_trace(draft, trace, {output});
        plan = &draft.plan;   // (from here on the draft's plan: plain fields only)
        if (denoise) {
            // (the replay walks every step: its forwards are the run's, which streamed uploads scale by)
            plan->forward_count = replay_dit->metadata_forward_count;
            if (!plan->forward_count) throw std::logic_error("Flux2 metadata sampling executed no forwards");
            if (resident_offered) alternatives.push_back(draft);
            const auto depths = card_streaming_depths(card);
            const int max_depth = std::min(static_cast<int>(block_count), depths.maximum);
            for (int depth = std::min(depths.first(), max_depth); depth <= max_depth; ++depth) {
                auto streamed_draft = draft;
                auto& streamed = streamed_draft.plan;
                streamed.representation += ":streamed:" + std::to_string(depth);
                stream_blocks(streamed, depth, block_layouts, block_storage, block_upload);
                alternatives.push_back(std::move(streamed_draft));
            }
        } else {
            if (!plan->forward_count) throw std::logic_error("Flux2 VAE metadata executed no tile forwards");
            alternatives.push_back(draft);
        }
        if (batch == 1) break;
      }
    }
    return alternatives;
}

}  // namespace foxburrow
