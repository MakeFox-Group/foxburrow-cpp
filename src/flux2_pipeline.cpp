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
#include "foxburrow/cost_model.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <random>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

namespace foxburrow {

namespace {

constexpr int kMaxLength      = 512;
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
constexpr int kQwenLayer1     = 8;    // HF hidden_states[9]  (0-idx)
constexpr int kQwenLayer2     = 17;
constexpr int kQwenLayer3     = 26;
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
// The DiT mutates its per-block streaming window in place during
// forward_streamed(), so sharing is safe ONLY because stage_dit_sample holds the
// copy's mutation guard exclusively. (This used to claim one-task-per-GPU made it
// race-free; that gate is per LANE while the copy is per CARD.)
// A byte-identical Flux2 DiT resolves to ONE refcounted GPU copy keyed by
// content payload, keeping the scheduler residency credit ("flux2_dit" subkind,
// "flux2" family) sound. (Flux2 has NO LoRA path, so there is no streamer-LoRA
// leak to guard against, unlike the S3-DiT.)
ComponentStore<Flux2DiT>& flux2_dit_cache() {
    static ComponentStore<Flux2DiT> inst;
    return inst;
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
    // copy per lane (stream_unload_block re-seats parameters in place); fully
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

    int dit_prefetch_depth = 0;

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
        if (qwen_loaded) return qwen;
        if (!bundle.text_encoder) throw std::runtime_error("Flux2: no text encoder");
        spdlog::info("[{}] loading Flux2 Qwen3-8B (streaming layers)", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER, stage_model_or("Qwen3-8B"));

        // §7.6.2 content-addressed SHARED Qwen3 cache (qwen_module_cache(), defined in
        // zimage_pipeline.cpp). Z-Image's 4B and Flux2's 8B are DIFFERENT files →
        // DIFFERENT content_tag → DISTINCT cache entries; no aliasing. src_pin = the
        // bundle's text_encoder SafetensorsFile shared_ptr: the Qwen3StreamingSource
        // below holds a RAW SafetensorsFile* into it, so the pin MUST be that
        // shared_ptr or the streaming source dangles. subkind "qwen3" matches the
        // Z-Image entry (the DiT residency credit reads a *dit subkind, not this).
        //
        // NO HOST MASTER, and this is structural rather than unfinished work.
        // A BLOCK-STREAMED component cannot have one, for two independent reasons:
        //
        //   1. The module never holds all its weights at once. `layers.*` are
        //      CPU-empty here and are copied in per-forward, so capture_module_to_host
        //      would snapshot whichever block happened to be seated -- capturing a
        //      mutated module, the exact hazard FinishFn exists to avoid.
        //   2. The master is supposed to REPLACE the file, but a streaming source
        //      holds a raw SafetensorsFile* for the life of the device copy. The
        //      mmap has to stay open regardless, so a master would buy nothing and
        //      would additionally charge the resident half's bytes twice.
        //
        // The streamed families therefore keep the LoadFn-every-time path on
        // purpose. Do not add a builder here expecting a win.
        const int prefetch_depth = dit_prefetch_depth;
        const auto payload = payload_hash_of(
            content_tag(bundle.text_encoder->path()) + ":qwen");
        auto loaded = qwen_module_cache().get(
            payload, device, inference_dtype, "qwen3",
            stage_model_or("Qwen3-8B"), /*evict_priority=*/1.0,
            bundle.text_encoder.path(),
            [src = bundle.text_encoder, prefetch_depth](Qwen3Model& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                auto f = src.read();   // transient: resident params copied out below, then freed
                m = Qwen3Model(
                    /*vocab=*/151936, /*hidden=*/4096, /*num_layers=*/36,
                    /*num_heads=*/32, /*num_kv=*/8, /*head_dim=*/128,
                    /*intermediate=*/12288, /*rope_theta=*/1000000.0, /*max_pos=*/40960);
                const auto t0 = std::chrono::steady_clock::now();
                torch::NoGradGuard ng;
                for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                    auto& t = kv.value();
                    if (!t.defined() || t.numel() == 0) continue;
                    if (kv.key().rfind("layers.", 0) == 0) continue;
                    const auto tdt = at::isFloatingType(t.scalar_type())
                        ? dt : t.scalar_type();
                    t.set_data(at::empty(t.sizes(),
                        at::TensorOptions().device(dev).dtype(tdt)));
                }
                // Load embed + norm.
                std::size_t resident_bytes = 0, resident_count = 0;
                for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                    auto& dst = kv.value();
                    if (!dst.defined() || dst.numel() == 0) continue;
                    if (kv.key().rfind("layers.", 0) == 0) continue;
                    const std::string file_key = "model." + kv.key();
                    auto entry = f->get(file_key);
                    if (!entry) { spdlog::warn("Qwen3-8B missing: {}", file_key); continue; }
                    auto cpu = f->materialize(file_key);
                    if (cpu.scalar_type() != dst.scalar_type()) cpu = cpu.to(dst.scalar_type());
                    dst.data().copy_(cpu, /*non_blocking=*/true);
                    resident_bytes += entry->bytes;
                    ++resident_count;
                }
                if (dev.is_cuda()) {
                    c10::cuda::CUDAGuard g(dev);
                    at::cuda::getCurrentCUDAStream(dev.index()).synchronize();
                }
                auto t1 = std::chrono::steady_clock::now();
                spdlog::info("  [Qwen3-8B] resident-load {}ms (params={}, MB={:.1f}); layers streamed on demand",
                             std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                             resident_count, resident_bytes / (1024.0 * 1024.0));

                // Streaming source — layers load per-forward through BlockPrefetcher.
                Qwen3StreamingSource ssrc;
                ssrc.host = host_w;      // stream from RAM
                ssrc.file = src.path();  // fallback path only; the master (host) is the source
                ssrc.is_fp8_mixed = f->get(
                    "model.layers.0.mlp.gate_proj.weight_scale").has_value();
                ssrc.device = dev;
                ssrc.dtype = dt;
                ssrc.prefetch_depth = prefetch_depth;
                m->set_streaming_source(std::move(ssrc));
            },
            /*family=*/"flux2",
            /*min_bytes=*/nullptr, /*builder=*/{}, /*finish=*/{},
            // BLOCK-STREAMED: mark the copy Form::Streamed and declare what a FULL
            // materialisation would cost, so bytes() stays the honest resident
            // working set (embeddings + final norm + prefetch window) while
            // total_weight_bytes() can answer "could this card hold it outright".
            // Measured from the file header -- no tensor data is read.
            //
            // The DiT beside this one streams too, but its streamed keys go
            // through a `mapper` rather than a fixed prefix, so it has no
            // one-string answer and is deliberately left Form::Full rather than
            // given a guessed total.
            /*stream_total_bytes=*/bundle.text_encoder->sum_bytes_with_prefix("model.layers."),
            /*host_fn=*/[src = bundle.text_encoder](torch::Device, c10::ScalarType dt) {
                auto f = src.read();
                return capture_file_to_host(*f, "model.layers.", "flux2:qwen3", dt);
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot);
        qwen        = loaded.model;
        tok_qwen    = loaded.token;
        qwen_mu     = loaded.mu;   // shared-copy guard for the streamed encode
        if (loaded.fresh) publish_writer_fence(qwen_mu, device);   // fence only a real load
        qwen_loaded = true;
        return qwen;
    }

    // ---- Flux2 DiT (head/tail resident, blocks streamed per-forward) ----
    // Same trick as Qwen3: allocate GPU storage only for non-block params
    // (img_in, txt_in, time_in, modulations, final_layer). Blocks stay
    // CPU-empty; the sample() forward streams each block in/out.
    Flux2DiT& load_dit() {
        if (dit_loaded) return dit;
        if (!bundle.primary) throw std::runtime_error("Flux2: no DiT");
        spdlog::info("[{}] loading Flux2 DiT (streaming blocks)", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("Flux2 DiT"));

        // §7.6.2 content-addressed SHARED Flux2 DiT cache (flux2_dit_cache()). Key on
        // the DiT file's content_tag — a byte-identical DiT resolves to ONE refcounted
        // GPU copy, keeping the scheduler residency credit ("flux2_dit" subkind,
        // "flux2" family) sound. src_pin = the bundle's DiT SafetensorsFile shared_ptr:
        // the Flux2DiTStreamingSource installed below holds a RAW SafetensorsFile* into
        // it, so the pin MUST be that shared_ptr or the streaming source dangles.
        const auto payload = payload_hash_of(
            content_tag(bundle.primary->path()) + ":dit");
        auto loaded = flux2_dit_cache().get(
            payload, device, inference_dtype, "flux2_dit",
            stage_model_or("Flux2 DiT"), /*evict_priority=*/1.0,
            bundle.primary.path(),
            [src = bundle.primary](Flux2DiT& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                auto f = src.read();   // transient
                Klein9BParams params;   // klein-9b-kv has identical arch to klein-9b
                m = Flux2DiT(params);
                auto is_block = [](const std::string& k) {
                    return k.rfind("double_blocks.", 0) == 0
                        || k.rfind("single_blocks.", 0) == 0;
                };
                // PARTIAL load: GPU-resident head/tail (img_in, txt_in, time_in,
                // modulations, final_layer); the double/single blocks stay CPU-empty
                // and stream in/out per block during forward_streamed().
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
                        if (!entry) { spdlog::warn("Flux2 DiT missing resident: {}", kv.key()); continue; }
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
                    spdlog::info("  [Flux2 DiT] resident-load {}ms (params={}); blocks streamed on demand",
                                 std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                                 resident_count);
                }

                // Install the block-streaming source ONTO the module. Blocks
                // stream from the host master; the path is only the fallback.
                Flux2DiTStreamingSource ssrc;
                ssrc.host = host_w;      // stream from RAM
                ssrc.file = src.path();  // fallback path only; the master (host) is the source
                ssrc.device = dev;
                ssrc.dtype = dt;
                m->set_streaming_source(std::move(ssrc));
            },
            /*family=*/"flux2",
            /*min_bytes=*/nullptr, /*builder=*/{}, /*finish=*/{},
            /*stream_total_bytes=*/0,
            // Whole file (empty prefix): this file holds only the DiT, and its
            // streamed keys are block-prefixed rather than sharing one prefix.
            /*host_fn=*/[src = bundle.primary](torch::Device, c10::ScalarType dt) {
                auto f = src.read();
                return capture_file_to_host(*f, "", "flux2:dit", dt, /*ready=*/true);
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot);
        dit        = loaded.model;
        tok_dit    = loaded.token;
        dit_mu     = loaded.mu;   // shared-copy guard for the streamed forward
        if (loaded.fresh) publish_writer_fence(dit_mu, device);   // fence only a real load
        dit_loaded = true;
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
        const auto payload = payload_hash_of(
            content_tag(bundle.vae->path()) + ":vae");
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
                for (const auto& miss : stats.missing)
                    spdlog::warn("Flux2 VAE missing: {}", miss);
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
        if (loaded.fresh) publish_writer_fence(vae_mu, device);   // fence only a real load
        vae_loaded = true;
        return vae;
    }

    // ---- Full streamed DiT forward ----
    // The block-streaming state now lives ON the Flux2DiT module (3c): the
    // cached, content-shared DiT streams its OWN double/single blocks during
    // forward_streamed() off its installed Flux2DiTStreamingSource. A CACHED
    // module cannot depend on a specific pipeline Impl for its blocks, so the
    // old Impl-driven stream_load_block / stream_unload_block / dit_forward_
    // streamed loop moved verbatim onto the module (see flux2_dit.cpp). This
    // thin wrapper preserves the existing call sites (generate / stage_dit_
    // sample); `params` is unused now (the module reads its own params_, which
    // is constructed from the identical Klein9BParams at load).
    torch::Tensor dit_forward_streamed(const torch::Tensor& x,
                                       const torch::Tensor& x_ids,
                                       const torch::Tensor& t_in,
                                       const torch::Tensor& ctx_in,
                                       const torch::Tensor& ctx_ids,
                                       const torch::Tensor& guidance,
                                       const Klein9BParams& /*params*/)
    {
        return dit->forward_streamed(x, x_ids, t_in, ctx_in, ctx_ids, guidance);
    }

    // FINDING E: precompute the step-invariant DiT inputs (txt projection +
    // RoPE embeds) ONCE before the denoise loop. Identical math to the inline
    // path; only hoisted out of the per-step loop.
    Flux2DiTImpl::StreamedPrecompute dit_precompute_streamed(
        const torch::Tensor& x_ids, const torch::Tensor& ctx_in,
        const torch::Tensor& ctx_ids)
    {
        return dit->precompute_streamed(x_ids, ctx_in, ctx_ids);
    }
    torch::Tensor dit_forward_streamed_step(
        const torch::Tensor& x, const torch::Tensor& t_in,
        const torch::Tensor& guidance,
        const Flux2DiTImpl::StreamedPrecompute& pre)
    {
        return dit->forward_streamed(x, t_in, guidance, pre);
    }

    // ---- End-to-end generate ----
    GeneratedImage generate(const GenerateParams& req) {
        c10::cuda::CUDAGuard g(device);
        torch::NoGradGuard ng;
        check_stride_aligned(req.width, req.height);   // FINDING D
        // Resolve the seed once. -1 means "pick a random seed" (A1111
        // convention). Any other value — including negative ints from the
        // bot's signed-int32 GetRandomInt32 — is a valid seed and must
        // pass through unchanged.
        int64_t effective_seed = req.seed;
        if (effective_seed == -1) {
            std::random_device rd;
            effective_seed = (static_cast<int64_t>(rd()) << 32) | rd();
            if (effective_seed < 0) effective_seed = -effective_seed;
        }
        // audit: do NOT seed the process-global torch RNG — noise is drawn from the per-device
        // make_job_generator(effective_seed) below; the global manual_seed/cuda::manual_seed was a
        // cross-job data race (two concurrent generates clobbering shared state) and nothing reads it.

        // ---- Tokenize + Qwen3-8B encode ----
        auto chat = tokenizer.apply_chat_template(req.positive_prompt,
                                                  /*enable_thinking=*/false);
        auto ids = tokenizer.encode(chat);
        if (static_cast<int>(ids.size()) > kMaxLength) ids.resize(kMaxLength);
        while (static_cast<int>(ids.size()) < kMaxLength) ids.push_back(kPadId);
        auto input_ids = torch::tensor(ids,
            torch::TensorOptions().dtype(torch::kInt64))
            .reshape({1, kMaxLength}).to(device);

        load_qwen();
        // Exclusive for the streamed encode — this is the MONOLITHIC generate()
        // path, which is just as exposed as the stage path below it and is easy
        // to miss because the two encode the same thing in different places.
        // Guard, not bare mutex: the mutex orders the host enqueue only, and
        // lanes run on distinct CUDA streams (see shared_module_guard.hpp).
        SharedModuleGuard qwen_lk(qwen_mu, device,
                                  SharedModuleGuard::Mode::Exclusive);
        auto ctx = qwen->encode_concat_layers(input_ids,
            {kQwenLayer1, kQwenLayer2, kQwenLayer3});

        // Build sampling inputs. Variation-seed-aware noise — A1111
        // subseed semantics carry over even though Flux2 is rectified-flow
        // (not diffusion). The slerp interpolates between two random
        // initial-noise tensors as for SDXL/Z-Image.
        const int Hlat = req.height / kVaeStride;
        const int Wlat = req.width  / kVaeStride;
        const int L_img = Hlat * Wlat;
        auto gen = foxburrow::make_job_generator(device, static_cast<uint64_t>(effective_seed));
        auto noise = foxburrow::build_init_noise_for(gen,
            req.subseed, req.subseed_strength,
            {1, L_img, kInChannels}, device).to(inference_dtype);
        auto img_ids = make_img_ids(/*B=*/1, Hlat, Wlat, device);
        auto txt_ids = make_txt_ids(/*B=*/1, kMaxLength, device);

        // Use req.steps if set, else 4 (klein is step-distilled).
        const int steps = std::max(1, req.steps > 0 ? req.steps : 4);
        auto schedule = get_schedule(steps, L_img);

        // ---- DiT sample ----
        load_dit();
        // EXCLUSIVE for the whole sampling loop, as stage_dit_sample() takes it:
        // the streamed forward mutates the shared per-card copy and drives the
        // member BlockPrefetcher, so two lanes on a card must serialise here too.
        SharedModuleGuard dit_stream_lk(dit_mu, device, SharedModuleGuard::Mode::Exclusive);
        auto img_lat = noise;
        auto guidance = torch::Tensor{};   // klein 9b: use_guidance_embed=false
        // FINDING E: txt projection + RoPE embeds depend only on ctx/img_ids/
        // txt_ids — constant across the loop. Hoist them out (byte-identical).
        auto pre = dit_precompute_streamed(img_ids, ctx, txt_ids);
        for (int step = 0; step < steps; ++step) {
            const double t_curr = schedule[step];
            const double t_prev = schedule[step + 1];
            // Build the timestep in fp32: it feeds the sinusoidal timestep
            // embedding (×1000 FLUX scale), which must run at full precision.
            // Materializing it in bf16 here would pre-quantize the schedule
            // value before the embedding ever sees it.
            auto t_vec = torch::full({1}, t_curr,
                torch::TensorOptions().dtype(torch::kFloat32).device(device));
            auto pred = dit_forward_streamed_step(img_lat, t_vec, guidance, pre);
            img_lat = img_lat + (t_prev - t_curr) * pred;
        }

        // ---- VAE decode ----
        load_vae();
        auto z = img_lat.transpose(1, 2).contiguous()
                 .reshape({1, kInChannels, Hlat, Wlat})
                 .to(torch::kFloat32);
        SharedModuleGuard vae_lk(vae_mu, device, SharedModuleGuard::Mode::Shared);
        record_module_stream(*vae, device);
        auto img_out = vae->decode(z);

        // ---- Convert to GeneratedImage ----
        img_out = (img_out.clamp(-1.0, 1.0) + 1.0) * 127.5;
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

GeneratedImage Flux2Pipeline::generate(const GenerateParams& req) {
    return impl_->generate(req);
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
    auto chat = impl_->tokenizer.apply_chat_template(req.positive_prompt,
                                                     /*enable_thinking=*/false);
    auto ids = impl_->tokenizer.encode(chat);
    if (static_cast<int>(ids.size()) > kMaxLength) ids.resize(kMaxLength);
    while (static_cast<int>(ids.size()) < kMaxLength) ids.push_back(kPadId);
    auto input_ids = torch::tensor(ids,
        torch::TensorOptions().dtype(torch::kInt64))
        .reshape({1, kMaxLength}).to(device);
    impl_->load_qwen();
    SharedModuleGuard qwen_lk(impl_->qwen_mu, device,
                              SharedModuleGuard::Mode::Exclusive);
    auto out = impl_->qwen->encode_concat_layers(input_ids,
        {kQwenLayer1, kQwenLayer2, kQwenLayer3});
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
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    // Qwen3 weights are large and are finished with by now, so drop them before
    // the DiT loads. (This used to credit the monolithic Impl::generate() with
    // doing the same — it does not: generate() calls load_qwen/load_dit/load_vae
    // with no unload and no ledger reservation anywhere between them. It is also
    // unreachable, since Flux2 decomposes and generate_direct only runs for
    // families that do not.)
    impl_->unload_qwen_inner();
    // Reserve transient DiT activation against the ledger (one authority).
    // Held across the sampling loop (function scope). No probe — DiT peak is
    // mid-loop and freed by return, so the pessimistic seed is the authority.
    const std::size_t f2_dit_seed = static_cast<std::size_t>(
        vram_coeff::kFlux2DitSeedBpp * double(req.width) * double(req.height));
    // LOAD FIRST: the pin set is built from the DiT's token, which does not
    // exist until load_dit() publishes it -- reserving first pinned kNoTenant.
    impl_->load_dit();
    TenancyPins dit_hold = ensure_vram_for_stage(f2_dit_seed, {Component::DiT});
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
    auto pre = impl_->dit_precompute_streamed(img_ids, text_ctx, txt_ids);
    for (int step = 0; step < steps; ++step) {
        // Per-step progress AND the cancellation poll — see progress.cpp.
        report_step(step, steps);
        const double t_curr = schedule[step];
        const double t_prev = schedule[step + 1];
        // Build the timestep in fp32 (see stage note above): the ×1000 FLUX
        // sinusoidal embedding must run at full precision, so the timestep must
        // not be pre-quantized to bf16 here.
        auto t_vec = torch::full({1}, t_curr,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto pred = impl_->dit_forward_streamed_step(
            img_lat, t_vec, guidance, pre);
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
    record_module_stream(*impl_->dit, device);
    impl_->dit = Flux2DiT(nullptr); impl_->dit_loaded = false;
    return img_lat;
}

torch::Tensor Flux2Pipeline::stage_vae_decode(const GenerateParams& req,
                                              const torch::Tensor& img_lat)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    impl_->load_vae();
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    auto z = img_lat.transpose(1, 2).contiguous()
             .reshape({1, kInChannels, Hlat, Wlat})
             .to(torch::kFloat32);

    // Reserve the transient VAE decode peak against the ledger + probe it
    // (the accumulator is held to end-of-decode, so the probe captures the
    // real peak and ratchets future reservations). One authority.
    const std::size_t f2_vae_seed = static_cast<std::size_t>(
        vram_coeff::kFlux2VaeDecodeSeedBpp * double(req.width) * double(req.height));
    TenancyPins vae_hold = ensure_vram_for_stage(f2_vae_seed, {Component::VAE});
    SharedModuleGuard vae_lk(impl_->vae_mu, device, SharedModuleGuard::Mode::Shared);
    record_module_stream(*impl_->vae, device);
    auto img = impl_->vae->decode(z);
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

void Flux2Pipeline::set_dit_prefetch_depth(int n) {
    impl_->dit_prefetch_depth = n;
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

TenancyPins Flux2Pipeline::ensure_vram_for_stage(std::size_t activation_bytes,
                                          const std::set<Component>& keep)
{
    // Reserve the transient activation peak against the deterministic ledger
    // (same machinery as SDXL/Z-Image). hard_active = the keep set's loaded
    // tokens so they're never evicted mid-stage. Returns an RAII reservation
    // the caller must hold across the forward.
    Gpu& card = Gpus::instance().card(impl_->device.index());
    if (!card.has_residency()) return {};
    // Sort EVERY component: keep-set members are hard-active (never a victim
    // mid-stage), the rest are soft-active. Flux2 previously built only the
    // hard set and left its other components fully evictable, unlike Z-Image
    // and SDXL.
    // Only the component list is per-family; the arithmetic, hard/soft sort and
    // pin window are shared with Z-Image in reserve_for_stage().
    //
    // The DiT's expected bytes matter: stage_dit_sample reserves and only THEN
    // calls load_dit(), so admission has to cover the streamed-resident DiT peak
    // too -- without it the stage was admitted on activation bytes alone and
    // then loaded 3.4 GiB the ledger never reserved, which is how a card passes
    // admission and OOMs on the load right after. The VAE and Qwen3 paths
    // reserve while already resident, so their zero is correct TODAY; if that
    // ordering ever changes they need measured constants rather than a silent 0.
    const std::vector<StageComponent> comps{
        {impl_->tok_qwen, impl_->qwen_loaded, 0,                                keep.count(Component::Qwen3) > 0},
        {impl_->tok_dit,  impl_->dit_loaded,  vram_coeff::kFlux2DitReserveBytes, keep.count(Component::DiT)   > 0},
        {impl_->tok_vae,  impl_->vae_loaded,  0,                                keep.count(Component::VAE)   > 0},
    };

    auto keep_summary = [&]{
        std::string s;
        auto add = [&](const char* n, bool y){ if (y) { if (!s.empty()) s += ","; s += n; } };
        add("Qwen3", keep.count(Component::Qwen3));
        add("DiT",   keep.count(Component::DiT));
        add("VAE",   keep.count(Component::VAE));
        return s.empty() ? std::string("<none>") : s;
    }();

    return reserve_for_stage(card, "flux2", keep_summary, activation_bytes, comps);
}

}  // namespace foxburrow
