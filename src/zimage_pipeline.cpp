#include "foxburrow/diffusion_text_model.hpp"
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/zimage_pipeline.hpp"

#include <memory>
#include <mutex>

#include "foxburrow/component_id.hpp"          // content_tag / payload_hash_of
#include "foxburrow/cuda_allocator.hpp"        // emptyStockCache — stock-only flushes
#include "foxburrow/component_model.hpp"         // content-addressed shared component masters
#include "foxburrow/plan_access.hpp"
#include "foxburrow/stage_resource_plan.hpp"   // StageResourcePlanScope: the committed plan
#include "foxburrow/vae_tile_selector.hpp"     // selected_vae_tiles: the plan's tiles
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/job.hpp"                   // dispatcher_for_generate
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (load timing)
#include "foxburrow/flow_match_sampler.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/module_load.hpp"   // THE allocate_storage_on — see the note below
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/flux_vae.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/s3_dit.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/tiled_vae.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace foxburrow {

namespace {

// Z-Image's private copy of allocate_storage_on is DELETED. It used
// foxburrow::allocate_storage_on from module_load.hpp instead, and the
// difference was not stylistic.
//
// The copy walked the module and called at::empty exactly like the original --
// and opened neither of the two scopes the original exists to open. Without
// LifetimeScope(Weights) every Z-Image parameter inherited the enclosing
// stage's lifetime, which is Transient, so its weights were served from the
// lane's transient band and RESET WHOLESALE at the next stage boundary while
// the module was still pointing at them. Without WeightTenantScope they claimed
// no slot and could not be named, pinned, or refilled.
//
// The result was a fully black Z-Image render that came back HTTP 200. The
// same family renders correctly with fb_allocator=off, which is what makes this
// the arena's problem to fix rather than the model's.

// Build a mapper for the S3-DiT comfy format → our module naming.
std::function<std::optional<std::string>(const std::string&)> make_dit_key_mapper() {
    return [](const std::string& name) -> std::optional<std::string> {
        // Module-relative name → safetensors key.
        // Most names are 1:1; only a handful need remapping.
        // Note: we receive `name` as our module's name; we return the file key.

        // adaLN_modulation.0.* (in main layers / noise_refiner / context_refiner)
        //   our name: layers.X.adaln.weight  -> file: layers.X.adaLN_modulation.0.weight
        //   our name: layers.X.adaln.bias    -> file: layers.X.adaLN_modulation.0.bias
        // final_layer.adaln.* -> final_layer.adaLN_modulation.1.*
        auto replace_one = [](const std::string& s, const std::string& from, const std::string& to) {
            auto pos = s.find(from);
            if (pos == std::string::npos) return std::string{};
            return s.substr(0, pos) + to + s.substr(pos + from.size());
        };

        // final_layer.adaln.* → final_layer.adaLN_modulation.1.*  (note .1)
        if (name.rfind("final_layer.adaln.", 0) == 0) {
            auto r = replace_one(name, "final_layer.adaln.", "final_layer.adaLN_modulation.1.");
            if (!r.empty()) return r;
        }
        // any other .adaln.* → .adaLN_modulation.0.*
        if (name.find(".adaln.") != std::string::npos) {
            auto r = replace_one(name, ".adaln.", ".adaLN_modulation.0.");
            if (!r.empty()) return r;
        }
        // t_embedder.mlp0/mlp2 → t_embedder.mlp.0 / t_embedder.mlp.2
        if (name.rfind("t_embedder.mlp0.", 0) == 0) {
            auto r = replace_one(name, "t_embedder.mlp0.", "t_embedder.mlp.0.");
            if (!r.empty()) return r;
        }
        if (name.rfind("t_embedder.mlp2.", 0) == 0) {
            auto r = replace_one(name, "t_embedder.mlp2.", "t_embedder.mlp.2.");
            if (!r.empty()) return r;
        }
        // cap_embedder.norm.* → cap_embedder.0.*
        if (name.rfind("cap_embedder.norm.", 0) == 0) {
            auto r = replace_one(name, "cap_embedder.norm.", "cap_embedder.0.");
            if (!r.empty()) return r;
        }
        // cap_embedder.proj.* → cap_embedder.1.*
        if (name.rfind("cap_embedder.proj.", 0) == 0) {
            auto r = replace_one(name, "cap_embedder.proj.", "cap_embedder.1.");
            if (!r.empty()) return r;
        }
        return name;
    };
}

template <typename ModuleT>
void load_with_mapper(ModuleT& m, SafetensorsFile& w,
                      const std::function<std::optional<std::string>(const std::string&)>& mapper,
                      torch::Device device, c10::ScalarType dtype,
                      const char* who)
{
    // Device-specific syncs so the timer reflects work on the right
    // GPU. Bare cudaDeviceSynchronize() targets the calling thread's
    // current device which is not guaranteed to match `device` in a
    // multi-GPU process — that bug was reading "kernel launch returned"
    // instead of "kernel finished" in the SDXL VAE timer.
    auto sync_device = [&]{
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            at::cuda::getCurrentCUDAStream(device.index()).synchronize();
        }
    };
    auto t0 = std::chrono::steady_clock::now();
    // The ComponentStore supplies the exact contents and copy-slot tenant.
    allocate_storage_on(*m, device, dtype);
    sync_device();
    auto t1 = std::chrono::steady_clock::now();
    auto stats = load_state_dict(*m, w, mapper, device, dtype);
    sync_device();
    auto t2 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    spdlog::info("  [{}] alloc={}ms, load={}ms (params={} MB={:.1f} missing={} mismatched={})",
                 who, ms(t0, t1), ms(t1, t2),
                 stats.params_loaded,
                 stats.bytes_copied / (1024.0 * 1024.0),
                 stats.missing.size(), stats.shape_mismatches.size());
    if (!stats.shape_mismatches.empty()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(5, stats.shape_mismatches.size()); ++i) {
            spdlog::warn("    MISMATCH: {}", stats.shape_mismatches[i]);
        }
    }
    if (stats.missing.size() > 50) {
        spdlog::warn("  [{}] {} MISSING (sample): {}", who, stats.missing.size(),
                     stats.missing[0]);
    }
}

// §7.6.2 process-wide content-addressed Z-Image VAE cache, mirroring the SDXL
// CLIP-L/CLIP-G caches in component_manager.cpp. The Flux AutoencoderKL VAE is
// stateless across forwards (read-only weights), so a byte-identical VAE shared by
// two Z-Image checkpoints resolves to ONE refcounted GPU copy keyed by content
// payload — re-loading per pipeline is avoided and the scheduler's residency credit
// reflects a real reuse. (global_vae_cache() is NOT reusable here: it hard-codes the
// AutoencoderKL holder and keys on a source pointer, not content.)
ComponentStore<FluxAutoencoderKL>& zimage_vae_cache() {
    static ComponentStore<FluxAutoencoderKL> inst;
    return inst;
}

// §7.6.2 process-wide content-addressed Z-Image S3-DiT cache. A byte-identical DiT
// across pipeline instances resolves to ONE refcounted GPU copy keyed by content
// payload, so the scheduler's residency credit reflects a genuine reuse.
//
// SHARING IS SAFE ONLY BECAUSE THE STREAMED FORWARD TAKES THE COPY'S MUTATION
// GUARD EXCLUSIVELY (see stage_dit_sample). This comment used to argue that
// "one-task-per-GPU means each per-device cached module is touched by exactly one
// forward at a time" — that is FALSE: one-task-per-GPU is enforced per LANE
// (Lane::busy_, per-lane active_job_) while this copy is keyed by physical cuda
// ordinal, so with parallel_stages > 1 both lanes of a card get the SAME module.
// A streamed forward does not merely read it: the streamed walk re-binds block
// parameters mid-forward and one member session is driven from the forwarding
// thread.
ComponentStore<S3DiT>& zimage_dit_cache() {
    static ComponentStore<S3DiT> inst;
    return inst;
}

// The S3-DiT's and the VAE's cache identities: their files' content and, for the DiT, its representation: a
// resident module (depth 0) and a streamed one at each prefetch depth are different components (a streamed
// module's session holds its rings at its depth, as Anima's). One answer for the loaders and plan_components.
ComponentPayloadHash zimage_dit_payload(const std::string& content_tag, int depth) {
    return payload_hash_of(content_tag + ":dit" + (depth ? ":streamed:" + std::to_string(depth) : std::string{}));
}
ComponentPayloadHash zimage_vae_payload(const std::string& content_tag) {
    return payload_hash_of(content_tag + ":vae");
}
// The file's key prefix for the DiT: a full ComfyUI checkpoint's, or none (the Comfy-Org split file).
std::string zimage_dit_file_prefix(const ModelSource& primary) {
    return primary.get("model.diffusion_model.x_embedder.weight") ? "model.diffusion_model." : "";
}
// The smallest VAE tile edge a Z-Image decode tries, latent units: tiled_vae's decode floor (64 px).
constexpr int kZImageMinVaeTile = 8;

}  // namespace

// §7.6.2 Shared Qwen3 text-encoder cache — DEFINED here (3b), reused by Flux2 (3c).
// Z-Image's 4B and Flux2's 8B are distinct files → distinct content keys → distinct
// entries in this one cache. Like the DiT, the per-device copy is shared across
// LANES, so any in-place mutation of it must hold the copy's mutation guard — the
// old "same one-task-per-GPU argument" rested on the same false premise (that gate
// is per lane, the copy is per card). Anima takes that guard for its at-output
// TE-LoRA; Z-Image and Flux2 do not mutate this encoder.
ComponentStore<Qwen3Model>& qwen_module_cache() {
    static ComponentStore<Qwen3Model> inst;
    return inst;
}

struct ZImagePipeline::Impl {
    torch::Device device;
    c10::ScalarType inference_dtype;
    const Qwen3Tokenizer& tokenizer;
    Bundle bundle;

    // Components live as long as they're loaded; null when evicted.
    Qwen3Model       qwen{nullptr};
    bool             qwen_loaded = false;
    TenantId tok_qwen = kNoTenant;
    S3DiT            dit{nullptr};
    bool             dit_loaded = false;
    TenantId tok_dit = kNoTenant;
    // STREAMED-FORWARD GUARD for the shared DiT copy.
    //
    // A streamed forward does not merely read these weights — the streamed walk
    // re-binds every parameter of a block (to its ring entry, then back to Meta)
    // while the next block prefetches, and it drives ONE S3DiTImpl-member
    // session from whatever thread is forwarding. The copy is keyed by
    // physical cuda ordinal, so under parallel_stages > 1 both lanes of a card
    // get the SAME module: lane B would turn block i's weights into CPU tensors
    // while lane A is inside block_forward_fn on them, with two threads mutating
    // one prefetcher deque.
    //
    // The comment above zimage_dit_cache() justified sharing with
    // "one-task-per-GPU means exactly one forward at a time". That is enforced
    // per LANE (Lane::busy_, per-lane active_job_) while the copy is per CARD, so
    // the premise is false — as this file already knows: the RoPE table cache was
    // fixed for exactly this configuration.
    // Lane identity, mirrored from the owning Pipeline so the component
    // loads below can key their device copy per lane. Streamed components
    // need one copy per lane; resident ones collapse to slot 0.
    int lane_slot = 0;
    std::shared_ptr<std::shared_mutex> dit_mu;
    // The Qwen3 text encoder needs the SAME guard and for the same reasons: it
    // is a shared per-card copy, it streams its blocks in place, and its RoPE
    // cos/sin cache is written on the module during forward. It was overlooked
    // when the DiT got its lock because the DiT is the obvious streamer.
    std::shared_ptr<std::shared_mutex> qwen_mu;
    // The VAE is shared per card exactly like the other two, and was the one
    // component that never captured its mutex at all — so its decode ran with
    // neither exclusion nor stream ordering against a peer lane's load.
    // FluxAutoencoderKL carries no per-forward member state, so decode is a
    // pure read and takes the guard SHARED: two lanes may decode at once, but
    // both are fenced behind whichever lane last restored the weights.
    std::shared_ptr<std::shared_mutex> vae_mu;
    FluxAutoencoderKL vae{nullptr};
    bool             vae_loaded = false;
    TenantId tok_vae = kNoTenant;

    // (The `Life` liveness guard that used to sit here is DELETED. It described
    // hooks that capture a shared_ptr<Life> by value and check `alive` before
    // touching this Impl — but no lambda ever captured it and nothing ever read
    // `alive`, so ~Impl's "block any in-flight eviction hook" was flipping a flag
    // with no reader. The protection it claimed to provide is real and is
    // provided elsewhere: every component now registers through a
    // content-addressed cache whose hook captures weak_ptr<HolderT> +
    // ComponentModel*, neither of which points at this Impl. See the note in
    // ~Impl.)

    // The representation load_dit last loaded: the committed plan's prefetch depth, 0 when resident (load_dit
    // lets a held DiT of another representation go).
    int dit_depth = 0;

    Impl(torch::Device d, c10::ScalarType dt, const Qwen3Tokenizer& tok)
        : device(d), inference_dtype(dt), tokenizer(tok) {}

    ~Impl() {
        // No liveness flag to flip: no eviction hook points at this Impl at all.
        // No registry tokens are forgotten here: the Qwen3 / S3-DiT / VAE registry
        // entries now ALL belong to the content-addressed caches (qwen_module_cache(),
        // zimage_dit_cache(), zimage_vae_cache()), not this pipeline. Dropping the
        // holder members below releases our use_count refs; each cache's own eviction
        // hook reclaims the GPU copy once the last holder releases. Calling
        // reg->forget here would yank a cache's entry out from under it (the prior VAE
        // bug, now extended to Qwen3 + S3-DiT).
        qwen = Qwen3Model(nullptr);
        dit  = S3DiT(nullptr);
        vae  = FluxAutoencoderKL(nullptr);
    }

    void empty_cache() {
        if (device.is_cuda()) {
            // STOCK only — the full sweep is the 51648e9 regression class: on a
            // carved device cca::emptyCache routes through the installed
            // allocator and decommits every idle arena granule, which on
            // maltose made each shed cost the card its warm set (denoise
            // regression). zimage is served by NO burrow today, so this was
            // dormant — the conversion is done now so enabling the family
            // somewhere does not re-run that incident.
            fb::FbCudaAllocator::instance().emptyStockCache();
        }
    }
    void unload_qwen() {
        if (qwen_loaded) {
            spdlog::info("[{}] unloading Qwen3", device.str());
            // Qwen3 is now content-shared in qwen_module_cache(): the registry token +
            // entry belong to the CACHE, not this pipeline. Just drop our holder ref
            // (clear our token reference WITHOUT touching the registry) — the cache's
            // own eviction hook reclaims the GPU copy once the last holder (use_count)
            // releases. Calling reg->forget here would yank the cache's entry.
            tok_qwen = kNoTenant;
            qwen = Qwen3Model(nullptr); qwen_loaded = false; empty_cache();
        }
    }
    void unload_dit() {
        if (dit_loaded) {
            spdlog::info("[{}] unloading S3-DiT", device.str());
            // S3-DiT is now content-shared in zimage_dit_cache(): the registry token +
            // entry belong to the CACHE, not this pipeline. Drop our holder ref only;
            // the cache's eviction hook reclaims the GPU copy once use_count falls.
            tok_dit = kNoTenant;
            dit = S3DiT(nullptr); dit_loaded = false; empty_cache();
        }
    }
    void unload_vae() {
        if (vae_loaded) {
            spdlog::info("[{}] unloading VAE", device.str());
            // The VAE is now content-shared in zimage_vae_cache(): the registry
            // token + entry belong to the CACHE, not this pipeline. Just drop our
            // holder ref (and forget our token reference WITHOUT touching the
            // registry) — the cache's own eviction hook reclaims the GPU copy once
            // the last holder (use_count) releases. Calling reg->forget here would
            // yank the cache's entry out from under it.
            tok_vae = kNoTenant;
            vae = FluxAutoencoderKL(nullptr); vae_loaded = false; empty_cache();
        }
    }

    void unload_all() {
        unload_qwen();
        unload_dit();
        unload_vae();
    }

    Qwen3Model& load_qwen() {
        if (!qwen_loaded) {
            auto loaded = load_diffusion_qwen3(bundle.text_encoder, ModelFamily::ZImage,
                device, inference_dtype, stage_model_or("ZImage-Qwen3"), lane_slot);
            qwen = loaded.model;
            tok_qwen = loaded.token;
            qwen_mu = loaded.mu;
            qwen_loaded = true;
        }
        return qwen;
    }

    S3DiT& load_dit() {
        // THE HELD DiT MUST BE THE REPRESENTATION THIS STAGE'S PLAN IS FOR (as Anima's load_qwen): a resident and a
        // streamed S3-DiT are different components (zimage_dit_payload); one of the other kind is let go.
        const auto plan = StageResourcePlanScope::current();
        if (!plan || !plan->complete) throw std::logic_error("Z-Image DiT load has no committed resource plan");
        const bool streamed = plan->streamed;
        const int depth = streamed ? plan->prefetch_depth : 0;
        if (dit_loaded && dit_depth != depth) unload_dit();
        if (dit_loaded) return dit;
        if (!bundle.primary) throw std::runtime_error("Z-Image: no DiT bundle");

        // Detect key prefix variant: Comfy-Org split (bare keys) vs full
        // ComfyUI checkpoint (model.diffusion_model.* prefix).
        const std::string file_prefix = zimage_dit_file_prefix(bundle.primary);

        // Sample first param to learn the file's dtype (bf16 vs fp8).
        auto sample_entry = bundle.primary->get(file_prefix + "x_embedder.weight");
        const std::string file_dtype = sample_entry ? sample_entry->dtype : "BF16";
        // Refuse MXFP8 files — support removed 2026-05-22. Detected by
        // the U8 [N, K/32] weight_scale entry on a streamed layer; the
        // generic dequant path can't apply per-block E8M0 scales, so
        // loading would silently produce noise / black images.
        if (auto se = bundle.primary->get(file_prefix + "layers.0.attention.qkv.weight_scale");
            se && se->dtype == "U8" && se->shape.size() == 2)
        {
            throw std::runtime_error(
                "Z-Image MXFP8 checkpoint is no longer supported; use the "
                "bf16 or per-tensor fp8 variant instead");
        }
        spdlog::info("[{}] loading S3-DiT (file={} prefix='{}', {})",
                     device.str(), file_dtype, file_prefix, streamed ? "streaming blocks" : "resident");
        ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("S3-DiT"));

        // §7.6.2 content-addressed SHARED S3-DiT cache (zimage_dit_cache()). Key on the
        // DiT file's content_tag — a byte-identical DiT resolves to ONE refcounted GPU
        // copy, keeping the scheduler residency credit ("s3_dit" subkind, "zimage"
        // family) sound. bf16 vs per-tensor-fp8 are different FILES → different keys.
        // src_pin = the bundle's DiT SafetensorsFile shared_ptr: the DiTStreamingSource
        // below holds a RAW SafetensorsFile* into it, so the pin MUST be that shared_ptr
        // or the streaming source dangles.
        const auto payload = zimage_dit_payload(bundle.primary->content_tag(), depth);
        auto loaded = zimage_dit_cache().get(
            payload, device, inference_dtype, "s3_dit",
            stage_model_or("S3-DiT"), /*evict_priority=*/1.0,
            bundle.primary.path(),
            [src = bundle.primary, file_prefix, streamed](S3DiT& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                m = S3DiT();
                auto f = src.read();   // transient: resident params copied out below, then freed
                auto base_mapper = make_dit_key_mapper();
                auto mapper = [file_prefix, base_mapper](const std::string& name)
                    -> std::optional<std::string> {
                    auto k = base_mapper(name);
                    if (!k) return std::nullopt;
                    return file_prefix + *k;
                };
                // A RESIDENT plan: every parameter on the card, nothing streamed (the plan funds the whole module).
                if (!streamed) {
                    load_with_mapper(m, *f, mapper, dev, dt, "S3-DiT");
                    return;
                }

                // PARTIAL load: GPU-resident params are everything EXCEPT the 30 main
                // layers + 2 noise_refiner + 2 context_refiner blocks. Those are
                // streamed in/out per block during forward (see DiTStreamingSource).
                // This drops the GPU footprint from 11.5 GiB to ~50 MiB.
                auto t0 = std::chrono::steady_clock::now();
                {
                    torch::NoGradGuard ng;
                    for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                        auto& t = kv.value();
                        if (!t.defined() || t.numel() == 0) continue;
                        if (zdit_is_streamable_param(kv.key())) continue;  // leave on CPU
                        auto tdt = at::isFloatingType(t.scalar_type()) ? dt : t.scalar_type();
                        t.set_data(at::empty(t.sizes(),
                                             at::TensorOptions().device(dev).dtype(tdt)));
                    }
                }
                // Mapper that skips streamable params entirely.
                auto filtered = [mapper](const std::string& name)
                    -> std::optional<std::string> {
                    if (zdit_is_streamable_param(name)) return std::nullopt;
                    return mapper(name);
                };
                auto stats = load_state_dict(*m, *f, filtered, dev, dt);
                if (dev.is_cuda()) {
                    c10::cuda::CUDAGuard g(dev);
                    at::cuda::getCurrentCUDAStream(dev.index()).synchronize();
                }
                auto t1 = std::chrono::steady_clock::now();
                spdlog::info("  [S3-DiT] resident-load {} ms (params={}, MB={:.1f}); blocks streamed on demand",
                             std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                             stats.params_loaded,
                             stats.bytes_copied / (1024.0 * 1024.0));

                DiTStreamingSource ssrc;
                ssrc.host = host_w;      // stream from RAM
                ssrc.file = src.path();  // fallback path only; the master (host) is the source
                ssrc.mapper = mapper;    // shares the same prefix-aware mapper
                ssrc.device = dev;
                ssrc.dtype = dt;
                m->set_streaming_source(std::move(ssrc));
            },
            /*family=*/"zimage",
            /*min_bytes=*/nullptr, /*builder=*/{}, /*finish=*/{},
            /*stream_total_bytes=*/0,
            // HOST MASTER at the READY dtype -- what BlockPrefetcher asks the
            // file for. Whole file (empty prefix): the DiT's streamed keys go
            // through a `mapper`, not a fixed prefix, and this file holds only
            // the DiT.
            // (a streamed plan's only: a resident DiT loads from the file and never reads a master)
            /*host_fn=*/streamed ? ComponentStore<S3DiT>::HostFn(
                [src = bundle.primary](torch::Device, c10::ScalarType dt) {
                    auto f = src.read();
                    return capture_file_to_host(*f, "", "zimage:s3_dit", dt, /*ready=*/true);
                }) : ComponentStore<S3DiT>::HostFn{},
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

    FluxAutoencoderKL& load_vae() {
        if (vae_loaded) return vae;
        if (!bundle.vae) throw std::runtime_error("Z-Image: no VAE bundle");
        spdlog::info("[{}] loading Flux VAE (fp32)", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("Z-Image VAE"));

        // §7.6.2 content-addressed shared VAE. Key on the source file's size/mtime
        // fingerprint (content_tag) — a byte-identical VAE across checkpoints resolves
        // to ONE refcounted GPU copy. src_pin = the bundle's VAE SafetensorsFile so the
        // raw source can't dangle while the module is cached. The Flux VAE loads fp32.
        const auto payload = zimage_vae_payload(bundle.vae->content_tag());
        auto loaded = zimage_vae_cache().get(
            payload, device, c10::kFloat, "vae",
            stage_model_or("Z-Image VAE"), /*evict_priority=*/1.0,
            bundle.vae.path(),
            [src = bundle.vae](FluxAutoencoderKL& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& /*host_w*/) {
                m = FluxAutoencoderKL();
                auto f = src.read();   // transient; the master is captured from the module after
                // No prefix — Flux VAE keys are bare `decoder.*` etc.
                auto mapper = [](const std::string& name)
                    -> std::optional<std::string> { return name; };
                load_with_mapper(m, *f, mapper, dev, dt, "Flux-VAE");
            },
            /*family=*/"zimage", /*min_bytes=*/nullptr,
            // Host master (plan §2): fixed architecture, no LoRA, no
            // arch-dependent quantisation, so the captured master is
            // card-independent. A VRAM eviction now costs an H2D from RAM
            // instead of a disk read plus a re-parse plus a re-convert.
            /*builder=*/[](FluxAutoencoderKL& m, torch::Device, c10::ScalarType) {
                m = FluxAutoencoderKL();
            });
        vae        = loaded.model;
        tok_vae    = loaded.token;
        vae_mu     = loaded.mu;
        // (writer fence: recorded at the tail of ComponentModel::materialise — round-6)
        vae_loaded = true;
        return vae;
    }
};

ZImagePipeline::ZImagePipeline(torch::Device device,
                               c10::ScalarType inference_dtype,
                               const Qwen3Tokenizer& tokenizer)
    : impl_(std::make_unique<Impl>(device, inference_dtype, tokenizer)) {}

void ZImagePipeline::set_lane_slot(int s) noexcept {
    Pipeline::set_lane_slot(s);
    if (impl_) impl_->lane_slot = s;
}

ZImagePipeline::~ZImagePipeline() = default;

void ZImagePipeline::set_bundle(Bundle bundle) {
    // Fast path: identical files (PATH identity) → bundle unchanged, keep
    // loaded components warm. The dispatcher's worker_loop calls set_bundle
    // on EVERY job submission, even back-to-back gens against the same
    // checkpoint; without this check every gen wipes Qwen3 / DiT / VAE via
    // unload_all() and pays a ~6 s cold-reload tax.
    //
    // This used to compare shared_ptr identity of per-job SafetensorsFile
    // objects, and the dispatcher minted fresh ones every submission -- so
    // the fast path could never fire and every job paid the tax it describes.
    // ModelSource compares captured file versions, so replacements invalidate too.
    const bool same =
        bundle.primary      == impl_->bundle.primary &&
        bundle.vae          == impl_->bundle.vae &&
        bundle.text_encoder == impl_->bundle.text_encoder;
    if (same && impl_->bundle.primary) {
        return;
    }
    impl_->unload_all();
    impl_->bundle = std::move(bundle);
    if (impl_->device.is_meta()) return;   // (a resource replay's pipeline)
    spdlog::info("[{}] Z-Image bundle set (dit={}, vae={}, te={})", impl_->device.str(),
                 impl_->bundle.primary ? "ok" : "missing", impl_->bundle.vae ? "ok" : "missing",
                 impl_->bundle.text_encoder ? "ok" : "missing");
}

void ZImagePipeline::invalidate_loaded() {
    impl_->unload_all();
}

// ──────────────────────────────────────────────────────────────────────────
// Stage-DAG accessors — used by zimage_stages.cpp. These all delegate to
// the existing Impl so the monolithic generate() above keeps working with
// the same backing state.
// ──────────────────────────────────────────────────────────────────────────

torch::Device       ZImagePipeline::device()           const { return impl_->device; }
c10::ScalarType     ZImagePipeline::inference_dtype()  const { return impl_->inference_dtype; }
const Qwen3Tokenizer& ZImagePipeline::tokenizer()      const { return impl_->tokenizer; }
const ZImagePipeline::Bundle& ZImagePipeline::current_bundle() const {
    return impl_->bundle;
}

Qwen3Model& ZImagePipeline::load_qwen()        { return impl_->load_qwen(); }
void        ZImagePipeline::unload_qwen()      { impl_->unload_qwen(); }
bool        ZImagePipeline::qwen_loaded() const { return impl_->qwen_loaded; }
TenantId ZImagePipeline::qwen_token() const { return impl_->tok_qwen; }

S3DiT&      ZImagePipeline::load_dit()         { return impl_->load_dit(); }
void        ZImagePipeline::unload_dit()       { impl_->unload_dit(); }
bool        ZImagePipeline::dit_loaded()  const { return impl_->dit_loaded; }
TenantId ZImagePipeline::dit_token()  const { return impl_->tok_dit; }

FluxAutoencoderKL& ZImagePipeline::load_vae()  { return impl_->load_vae(); }
void               ZImagePipeline::unload_vae(){ impl_->unload_vae(); }
bool               ZImagePipeline::vae_loaded() const { return impl_->vae_loaded; }
TenantId ZImagePipeline::vae_token() const { return impl_->tok_vae; }

torch::Tensor ZImagePipeline::stage_text_encode(const GenerateParams& req) {
    c10::cuda::CUDAGuard guard(impl_->device);
    torch::NoGradGuard no_grad;

    if (req.width % 16 != 0 || req.height % 16 != 0) {
        throw std::invalid_argument("Z-Image: width/height must be multiples of 16");
    }

    const auto device = impl_->device;

    TORCH_CHECK(req.prepared_host && !req.prepared_host->text_tokens.empty(),
                "Z-Image text execution requires prepared tokens");
    const auto& ids = req.prepared_host->text_tokens;
    auto input_ids = torch::from_blob(const_cast<std::int64_t*>(ids.data()),
        {1, static_cast<std::int64_t>(ids.size())},
        torch::TensorOptions().dtype(torch::kLong)).to(device);

    auto& qwen = impl_->load_qwen();
    // EXCLUSIVE across the whole encode — never shared. The streamed forward
    // writes the module (block re-seating, RoPE cos/sin cache), so unlike the
    // LoRA case there is no read-only path to share. Taken AFTER load_qwen() so
    // the admission/eviction work inside it is not done under the lock.
    // Via SharedModuleGuard rather than a bare unique_lock: the mutex orders the
    // HOST enqueue only, and lanes run on distinct CUDA streams, so releasing it
    // hands the next lane a module whose kernels are still in flight.
    SharedModuleGuard qwen_lk(impl_->qwen_mu, device,
        StageResourcePlanScope::current()->streamed
            ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    auto text_hidden = qwen->encode_penultimate(input_ids);  // [1, T, 2560]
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
    return text_hidden;
}

torch::Tensor ZImagePipeline::stage_init_latent(const GenerateParams& req) {
    c10::cuda::CUDAGuard guard(impl_->device);
    torch::NoGradGuard no_grad;

    if (req.width % 16 != 0 || req.height % 16 != 0) {
        throw std::invalid_argument("Z-Image: width/height must be multiples of 16");
    }

    const auto device = impl_->device;

    // ---- 2) Build initial latent noise ----
    const int64_t H_lat = req.height / 8;
    const int64_t W_lat = req.width  / 8;

    // -1 means "pick a random seed". Any other negative is a valid
    // signed seed (bot's GetRandomInt32 returns signed int32).
    int64_t seed = req.seed;
    if (seed == -1) {
        std::random_device rd;
        seed = (static_cast<int64_t>(rd()) << 32) | rd();
        if (seed < 0) seed = -seed;
    }
    // Initial noise — variation-seed-aware. Build a per-device generator
    // (concurrency-safe; the old torch::manual_seed was global and racy).
    // Z-Image's sampler is deterministic flow-match so it doesn't reuse
    // this gen for ancestral noise, but we still pass it in so the same
    // helper covers both diffusion and flow-match families uniformly.
    // Latents stay in fp32 throughout sampling per the Tongyi-MAI reference;
    // only cast to bf16 for the model input.
    auto gen = make_job_generator(device, static_cast<uint64_t>(seed));
    auto x = build_init_noise_for(gen,
        req.subseed, req.subseed_strength,
        {1, 16, H_lat, W_lat}, device);
    spdlog::info("[{}] init latent: [1,16,{},{}] fp32 seed={}{}",
                 device.str(), H_lat, W_lat, seed,
                 (req.subseed >= 0 && req.subseed_strength > 0.0f)
                     ? std::string(" subseed=") + std::to_string(req.subseed)
                       + " strength=" + std::to_string(req.subseed_strength)
                     : "");
    return x;
}

torch::Tensor ZImagePipeline::stage_dit_sample(const GenerateParams& req,
                                               const torch::Tensor& text_hidden,
                                               const torch::Tensor& x_init)
{
    // (a Meta resource replay has no card to select)
    c10::cuda::OptionalCUDAGuard guard;
    if (impl_->device.is_cuda()) guard.set_device(impl_->device);
    torch::NoGradGuard no_grad;

    const auto device = impl_->device;
    const auto dtype  = impl_->inference_dtype;
    // (a Meta resource replay runs this body for its work and shapes: no values to read, no time to bill)
    const bool replay = device.is_meta();
    // Where does the NaN enter? An all-NaN latent says the sampler is bad; it
    // does not say whether the conditioning that fed it already was. Probing
    // the INPUTS here is what separates "text encode produced garbage" from
    // "the DiT destroyed good conditioning".
    if (!replay) {
        auto t = text_hidden.flatten().to(torch::kFloat32);
        auto x = x_init.flatten().to(torch::kFloat32);
        spdlog::info("zimage in.text_hidden: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     t.mean().item<double>(), t.std().item<double>(),
                     t.min().item<double>(), t.max().item<double>());
        spdlog::info("zimage in.x_init: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     x.mean().item<double>(), x.std().item<double>(),
                     x.min().item<double>(), x.max().item<double>());
    }
    const int64_t H_lat = req.height / 8;
    const int64_t W_lat = req.width  / 8;

    auto x = x_init;

    // The committed plan is the reservation (its weights, ring and work, traced from this body): the DiT is
    // loaded as the plan's representation.
    auto& dit = impl_->load_dit();
    // A resident DiT is one shared module: a LoRA merged into it would compound every step and reach every job
    // on the card, so a plan with LoRAs is streamed (merged into each freshly loaded block); never otherwise.
    if (!replay && impl_->dit_depth == 0 && !req.resolved_loras.empty())
        throw std::logic_error("a resident Z-Image DiT plan was committed for a job with LoRAs");

    // ---- 3) Flow-match Euler sampling ----
    // EXCLUSIVE for the whole sampling loop. The streamed forward MUTATES this
    // shared per-card copy — the streamed walk re-binds block parameters
    // mid-forward, set_streamer_loras writes the module's own LoRA
    // vector, and one member BlockPrefetcher is driven from the forwarding
    // thread. Two lanes on one card hold the SAME module, so this must be
    // serialised rather than merely ordered.
    //
    // A shared_lock would be wrong here: this is not the LoRA case where an
    // identical stack lets two readers proceed. Every streamed forward writes.
    // Uncontended at parallel_stages = 1, which is every card in prod today.
    SharedModuleGuard dit_stream_lk(impl_->dit_mu, device,
                                    SharedModuleGuard::Mode::Exclusive);
    // SHARED-DiT LoRA leak guard: the DiT is now content-shared in zimage_dit_cache()
    // across pipeline instances on this device, and set_streamer_loras mutates the
    // shared module's streamer_.loras in place. Explicitly clear any LoRA set left by a
    // prior job on THIS device BEFORE installing this job's (usually-empty) set, so job
    // A's LoRA can never leak into job B on a reused DiT. (One-task-per-GPU serializes
    // forwards, so this clear-then-apply is race-free.)
    dit->set_streamer_loras({});
    // Install Z-Image LoRAs (if any) onto the streamer. Names come from req.loras
    // (LoraRequest) so they get logged sensibly. The dispatcher already filtered
    // resolved_loras down to zimage-arch entries.
    std::string lora_label;   // joined active LoRA names → APPLY_LORA timing row model field
    // Each installed LoRA's "could not be applied" slot (ZImageLora::failure):
    // read after every forward, where a failure fails the job.
    std::vector<std::shared_ptr<ZImageLoraFailure>> lora_failures;
    {
        std::vector<ZImageLora> dit_loras;
        dit_loras.reserve(req.resolved_loras.size());
        for (std::size_t i = 0; i < req.resolved_loras.size(); ++i) {
            ZImageLora L;
            L.bag   = req.resolved_loras[i].first;
            L.scale = req.resolved_loras[i].second;
            L.name  = (i < req.loras.size()) ? req.loras[i].name : ("lora#" + std::to_string(i));
            // Exactly what was asked for, or an error: a LoRA none of whose
            // tensors the applier can take would give a picture without it.
            // (What the file has for each block is found here, once.)
            const auto resolved = zimage_resolve_lora(L);
            if (resolved.bound == 0)
                throw std::runtime_error("lora '" + L.name + "' has no tensor the Z-Image model takes "
                                         "(none of its keys names a main block's projection in a spelling that is read)");
            if (resolved.unread > 0 && !replay)   // (once per run, not per plan trace)
                spdlog::warn("[{}] Z-Image LoRA '{}': {} of its modules are of nothing a LoRA is applied to here "
                             "(e.g. '{}') and are left out; {} are applied",
                             device.str(), L.name, resolved.unread, resolved.unread_example, resolved.bound);
            lora_failures.push_back(L.failure);
            dit_loras.emplace_back(std::move(L));
        }
        if (!dit_loras.empty() && !replay) {
            spdlog::info("[{}] Z-Image LoRAs: {} active", device.str(), dit_loras.size());
            for (const auto& l : dit_loras) {
                spdlog::info("  - {} (scale={:.3f})", l.name, l.scale);
                if (!lora_label.empty()) lora_label += ", ";
                lora_label += l.name;
            }
        }
        dit->set_streamer_loras(std::move(dit_loras));
    }
    const int N_img_tokens = static_cast<int>((H_lat * W_lat) / 4);  // patch_size 2 → /4
    // Z-Image-Turbo's scheduler_config.json sets
    //   use_dynamic_shifting=false, shift=3.0
    // so the noise schedule is INDEPENDENT of resolution. Our previous
    // dynamic-shifting path (mu = lerp(base_shift, max_shift, image_seq_len))
    // happened to land near log(3)=1.099 at 1024² by coincidence, but
    // diverged at higher resolutions — mu=1.54 at 1280², mu=3.23 at
    // 2048² — and the model produced structured-noise outputs at those
    // sizes. With the static-shift formula
    //   sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    // and our time_shift(mu, t) = exp(mu) / (exp(mu) + (1/t - 1)),
    // setting mu = log(shift) makes them identical. Force constant mu
    // = log(3) by passing equal base/max shift values; image_seq_len
    // is then ignored.
    const double kStaticMu = std::log(3.0);
    auto schedule = make_flow_match_schedule(
        req.steps, N_img_tokens,
        /*base_shift=*/kStaticMu,
        /*max_shift =*/kStaticMu,
        /*base_seq_len=*/256, /*max_seq_len=*/4096);
    spdlog::info("[{}] flow-match schedule: {} steps, sigma_first={:.4f}, sigma_last={:.4f}",
                 device.str(), req.steps, schedule.sigmas.front(), schedule.sigmas.back());

    int step_counter = 0;
    const int progress_total = static_cast<int>(schedule.sigmas.size()) - 1;

    // NON-PERTURBING NaN TRACKING.
    //
    // Every readback is a sync, and this fault disappears under syncs -- the
    // frame is correct with per-step probes on and NaN with them off. So the
    // check has to stay ON DEVICE: OR a flag per input per step into a small
    // tensor and read it ONCE, after sampling, when a sync is happening anyway.
    // That answers "which tensor went bad first" without changing the timing
    // that produces the fault.
    auto nan_flags = torch::zeros({3}, torch::TensorOptions()
                                          .dtype(torch::kFloat32).device(device));
    auto denoise = [&](const torch::Tensor& xt_f32, float t_val, double sigma) {
        if (!replay) report_step(step_counter, progress_total);
        auto t_b = torch::tensor({t_val},
                                 torch::TensorOptions().dtype(torch::kFloat32).device(device));
        // Cast input to bf16 for the model, then cast output back to fp32
        // for the Euler step. Latents themselves stay in fp32 throughout.
        auto xt_bf16 = xt_f32.to(dtype);
        // Device-side only: no .item(), no sync, no effect on what follows.
        nan_flags[0] += torch::isnan(xt_f32).any().to(torch::kFloat32);
        nan_flags[1] += torch::isnan(text_hidden).any().to(torch::kFloat32);
        auto raw = dit->forward(xt_bf16, t_b, text_hidden);
        // A LoRA the applier could not apply to some block (it must not throw
        // inside the streamed forward): the job asked for it and does not get a
        // picture without it.
        for (const auto& failure : lora_failures)
            if (failure && failure->failed())
                throw std::runtime_error("a Z-Image LoRA could not be applied: " + failure->text());
        nan_flags[2] += torch::isnan(raw).any().to(torch::kFloat32);
        // Tongyi-MAI pipeline NEGATES the model output before the Euler step
        // (`noise_pred = -noise_pred`). The DiT is trained to predict the
        // opposite direction; without this flip the schedule moves AWAY from
        // clean and v_std grows step-over-step instead of converging.
        auto v = (-raw).to(torch::kFloat32);
        if (!replay && (step_counter < 2 || step_counter == 7)
            && spdlog::should_log(spdlog::level::info)) {
            // Gate the per-step .item() D2H syncs behind the log level: this is
            // a pure diagnostic, so when info logging is off it must not stall
            // the denoise hot path on a host readback. Byte-identical: only a
            // logging-side read, no effect on v or the Euler step.
            auto v32 = v.to(torch::kFloat32);
            spdlog::info("  step={} sigma={:.4f} t={:.1f}  v mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                         step_counter, sigma, t_val,
                         v32.mean().item<float>(), v32.std().item<float>(),
                         v32.min().item<float>(), v32.max().item<float>());
        }
        ++step_counter;
        return v;
    };

    auto t_dn0 = std::chrono::steady_clock::now();
    auto x_final = sample_flow_match_euler(x, schedule, denoise);
    if (replay) {
        impl_->dit = S3DiT(nullptr); impl_->dit_loaded = false;
        return x_final;
    }
    {
        // One readback, after the loop, where a sync happens regardless.
        auto f = nan_flags.to(torch::kCPU);
        spdlog::info("[{}] nan-first: xt={} text_hidden={} dit_out={} (steps with NaN)",
                     device.str(), f[0].item<float>(), f[1].item<float>(),
                     f[2].item<float>());
    }
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    auto t_dn1 = std::chrono::steady_clock::now();
    // Flush the at-output LoRA apply time accrued across the forward (interleaved per-block per-step) as
    // one APPLY_LORA row, billed out of this stage's pure DiT compute. No-op when no LoRAs were active.
    foxburrow::emit_lora_apply_timing(lora_label);
    {
        auto xf = x_final.to(torch::kFloat32);
        spdlog::info("[{}] DiT sampling: {}ms  x_final mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     device.str(),
                     std::chrono::duration_cast<std::chrono::milliseconds>(t_dn1 - t_dn0).count(),
                     xf.mean().item<float>(), xf.std().item<float>(),
                     xf.min().item<float>(), xf.max().item<float>());
    }

    // Don't unconditionally unload the DiT here. EXPECTATIONS §5(2):
    // "Maximise model residency". The VAE decode's committed plan
    // evicts the DiT lazily if its reservation actually requires it. Keeping the DiT resident lets the
    // scheduler's residency_bonus co-locate subsequent same-checkpoint
    // requests on this GPU.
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
    impl_->dit = S3DiT(nullptr); impl_->dit_loaded = false;
    return x_final;
}

torch::Tensor ZImagePipeline::stage_vae_decode(const GenerateParams& req,
                                               const torch::Tensor& x_final)
{
    // (a Meta resource replay has no card to select)
    c10::cuda::OptionalCUDAGuard guard;
    if (impl_->device.is_cuda()) guard.set_device(impl_->device);
    torch::NoGradGuard no_grad;

    const auto device = impl_->device;

    // ---- 4) VAE decode, tiled as the committed plan chose (its tile edge, latent units, and batch) ----
    auto& vae = impl_->load_vae();
    auto z_for_vae = x_final.to(torch::kFloat32);
    const auto Hl = fb::dim(z_for_vae, 2), Wl = fb::dim(z_for_vae, 3);
    const auto selected = selected_vae_tiles();
    const int tile_lat = selected.tile_size;
    // (the tile against the latent decides the tiling, as the tile list the key holds does)
    const bool will_tile = tile_lat > 0 && (plan::Dim(tile_lat) < Hl || plan::Dim(tile_lat) < Wl);
    // Honour the VAE_DECODE_TILED contract stage.cpp documents.
    if (!device.is_meta())
        foxburrow::set_stage_kind(will_tile ? foxburrow::StageKind::VAE_DECODE_TILED
                                            : foxburrow::StageKind::VAE_DECODE);
    // SHARED: the decode only reads the weights, so peer lanes may decode
    // concurrently — but both are ordered behind the last lane to load them.
    SharedModuleGuard vae_lk(impl_->vae_mu, device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, device);
    // (tiled_vae_decode decodes whole-frame when the tile covers the latent)
    // (the request's overlap, else an eighth of the tile, at least 8: the decode's rule before the plan system)
    const int overlap = req.vae_tile_overlap > 0 ? req.vae_tile_overlap : std::max(8, tile_lat / 8);
    torch::Tensor img = tiled_vae_decode(vae, z_for_vae, tile_lat, overlap, selected.tile_batch);
    if (device.is_meta()) {
        impl_->vae = FluxAutoencoderKL(nullptr); impl_->vae_loaded = false;
        return img;
    }
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    // The same two probes SDXL logs around its decode, and for the same reason:
    // a black frame is either a dead latent or a dead decoder, and without
    // numbers on both sides of this call there is no way to tell which.
    {
        auto zs = z_for_vae.flatten().to(torch::kFloat32);
        auto is = img.flatten().to(torch::kFloat32);
        spdlog::info("zimage latent: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     zs.mean().item<double>(), zs.std().item<double>(),
                     zs.min().item<double>(), zs.max().item<double>());
        spdlog::info("zimage img: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     is.mean().item<double>(), is.std().item<double>(),
                     is.min().item<double>(), is.max().item<double>());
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
    impl_->vae = FluxAutoencoderKL(nullptr); impl_->vae_loaded = false;
    return img;
}

GeneratedImage ZImagePipeline::stage_pack_image(const GenerateParams& req,
                                                const torch::Tensor& img)
{
    // ---- 5) Pack to uint8 RGB ----
    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    auto img_u8 = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();
    auto img_chw = img_u8.squeeze(0).contiguous();
    auto img_hwc = img_chw.permute({1, 2, 0}).contiguous();

    GeneratedImage out;
    out.width  = req.width;
    out.height = req.height;
    out.rgb.assign(img_hwc.data_ptr<uint8_t>(),
                   img_hwc.data_ptr<uint8_t>() + (req.width * req.height * 3));
    return out;
}

std::vector<ContentKey> ZImagePipeline::plan_components(const Stage& stage, const GenerateParams& request,
                                                        const StageResourcePlan& plan) {
    if (!request.prepared_host) throw std::logic_error("Z-Image planning has no prepared host metadata");
    const auto& bundle = request.prepared_host->bundle;
    const auto& op = stage.op_tag();
    std::vector<ContentKey> keys;
    if (op == "zimage_dit_sample") {
        auto reference = stage.model_ref(); reference.subkind = ModelSubkind::ZImageS3Dit;
        keys.push_back({reference, component_representation_hash(
            zimage_dit_payload(bundle.primary.content_tag(), plan.streamed ? plan.prefetch_depth : 0),
            family_fixed_dtype(ModelFamily::ZImage).value(), "s3_dit")});
    } else if (op == "zimage_vae_decode") {
        auto reference = stage.model_ref(); reference.subkind = ModelSubkind::ZImageVae;
        keys.push_back({reference, component_representation_hash(zimage_vae_payload(bundle.vae.content_tag()),
                                                                 c10::kFloat, "vae")});
    }
    return keys;
}

std::vector<plan::PlanDraft> ZImagePipeline::resource_plans(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& metadata, const GenerateParams& request, const Qwen3Tokenizer& tokenizer,
    int width, int height, std::deque<StageResourcePlan>& traced) {
    if (!request.prepared_host) throw std::logic_error("Z-Image planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    const auto& op = stage.op_tag();
    const bool denoise = op == "zimage_dit_sample";
    const bool decode = op == "zimage_vae_decode";
    if (!denoise && !decode) throw std::logic_error("Z-Image operation has no resource implementation: " + op);
    if (metadata.size() != (denoise ? std::size_t{2} : std::size_t{1}))
        throw std::logic_error("Z-Image " + op + " retained-input declaration is incomplete");
    const auto dtype = family_fixed_dtype(ModelFamily::ZImage).value();
    const std::vector<int> tiles = decode ? vae_tile_halvings(request, width, height, kZImageMinVaeTile)
                                          : std::vector<int>{0};
    const int maximum_batch = decode ? vae_tile_batch_limit(request, card, false) : 1;
    // A resident DiT takes no LoRA (load_dit's rule: one shared module); always_stream = zimage_dit forces the
    // streamed residencies, as h3_dit's and anima_dit's labels do.
    const bool resident_offered = denoise && request.resolved_loras.empty()
        && !runtime_tuning().stream_always("zimage_dit");
    std::vector<plan::PlanDraft> alternatives;
    for (const auto tile : tiles) {
      for (int batch = tile ? maximum_batch : 1;; batch = std::max(1, batch / 2)) {
        auto& traced_plan = traced.emplace_back();
        auto* plan = &traced_plan;
        plan->representation = "zimage:" + op + ":" + std::to_string(tile);
        plan->tile_width = plan->tile_height = tile;
        plan->tile_batch = batch;
        if (decode) plan->forward_count = 0;
        plan->complete = true;
        std::vector<StreamingLayoutPlan> block_layouts;
        std::size_t block_storage = 0, block_upload = 0, block_count = 0;
        S3DiT replay_dit{nullptr};   // (held here: the stage body lets go of the pipeline's)
        ZImagePipeline pipeline(torch::Device(torch::kMeta), dtype, tokenizer);
        pipeline.set_bundle(prepared.bundle);
        {
            // The modules the replay runs, shape-only, bound to Meta storage: constant work of the key's layouts
            // (paused: never the stage's trace or pool).
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            ShapeModuleConstructionScope shape;
            if (denoise) {
                auto dit = S3DiT();
                dit->to(torch::kMeta, dtype);
                const auto file_prefix = zimage_dit_file_prefix(prepared.bundle.primary);
                const auto mapper = make_dit_key_mapper();
                // Every parameter is the file's (by the loader's names, of its shape), held at the compute dtype.
                for (const auto& parameter : dit->named_parameters()) {
                    const auto name = mapper(parameter.key());
                    const auto source = name ? prepared.bundle.primary.get(file_prefix + *name) : std::nullopt;
                    if (!source || source->shape != fb::weight_sizes(parameter.value()))
                        throw std::logic_error("Z-Image DiT source differs from module: " + parameter.key());
                    const auto bytes = fb::weight_bytes(parameter.value());
                    if (zdit_is_streamable_param(parameter.key())) block_upload = checked_resource_add(block_upload, bytes);
                    plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes,
                        aligned_device_tensor_bytes(bytes));
                    plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, bytes);
                }
                // (the streamed walk's blocks, each group's: their layouts are the rings')
                for (auto* group : {&dit->context_refiner, &dit->noise_refiner, &dit->layers})
                    for (std::size_t index = 0; index < (*group)->size(); ++index) {
                        const auto layout = module_layout(*(**group)[index], dtype);
                        ++block_count;
                        block_storage = checked_resource_add(block_storage, layout.bytes);
                        if (std::none_of(block_layouts.begin(), block_layouts.end(),
                                         [&](const auto& existing) { return existing.layout_hash == layout.hash; }))
                            block_layouts.push_back({"zimage-block-" + std::to_string(block_layouts.size()),
                                                     layout.hash, layout.bytes});
                    }
                // The LoRA work runs as the streamed walk's (S3DiTImpl::forward, on Meta): on the card's device.
                DiTStreamingSource replay_source;
                replay_source.device = torch::Device(torch::kMeta);
                replay_source.dtype = dtype;
                dit->set_streaming_source(std::move(replay_source));
                replay_dit = dit;
                pipeline.impl_->dit = dit;
                pipeline.impl_->dit_loaded = true;
                pipeline.impl_->dit_depth = 0;
            } else {
                auto vae = FluxAutoencoderKL();
                vae->to(torch::kMeta, torch::kFloat32);
                for (const auto& parameter : vae->named_parameters()) {
                    const auto source = prepared.bundle.vae.get(parameter.key());
                    if (!source || source->shape != fb::weight_sizes(parameter.value()))
                        throw std::logic_error("Z-Image VAE source differs from module: " + parameter.key());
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
            if (!plan->forward_count) throw std::logic_error("Z-Image metadata sampling executed no forwards");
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
            if (!plan->forward_count) throw std::logic_error("Z-Image VAE metadata executed no tile forwards");
            alternatives.push_back(draft);
        }
        if (batch == 1) break;
      }
    }
    return alternatives;
}

}  // namespace foxburrow
