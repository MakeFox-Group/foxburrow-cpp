#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/zimage_pipeline.hpp"

#include <memory>
#include <mutex>

#include "foxburrow/component_id.hpp"          // content_tag / payload_hash_of
#include "foxburrow/cuda_allocator.hpp"        // emptyStockCache — stock-only flushes
#include "foxburrow/component_model.hpp"         // content-addressed shared component masters
#include "foxburrow/cost_model.hpp"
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
    // NAME the occupant, exactly as load_module_from_weights does: the tenant is
    // the identity a slot's occupancy is about, and an unnamed fill is refused a
    // slot outright. `who` is the component label ("S3-DiT", "Qwen3", "VAE"),
    // and the file's stem is the model, so this composes the same
    // "<model>.<component>" the residency row carries.
    fb::WeightTenantScope _fb_tenant(
        component_tenant(w.path().stem().string(), who != nullptr ? who : ""));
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
// The forward does not merely read it: stream_unload_block re-seats block
// parameters onto CPU tensors mid-forward and one member BlockPrefetcher is
// driven from the forwarding thread.
ComponentStore<S3DiT>& zimage_dit_cache() {
    static ComponentStore<S3DiT> inst;
    return inst;
}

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
    // forward_streamed does not merely read these weights — stream_unload_block
    // re-seats every parameter of a block onto a CPU tensor via set_data() while
    // the next block prefetches, and it drives ONE S3DiTImpl-member
    // BlockPrefetcher from whatever thread is forwarding. The copy is keyed by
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

    // Set by the dispatcher from the per-GPU INI value before load_dit()
    // runs. 0 = auto-tune. See ZImagePipeline::set_dit_prefetch_depth.
    int dit_prefetch_depth = 0;

    // Cached "expected footprint" bytes for each component — what the
    // component would occupy on the GPU when loaded, accounting for the
    // streaming windows. Populated by recompute_expected_bytes() on
    // bundle change; consumed by ensure_vram_for_stage when a component
    // is in `keep` but currently unloaded (so we can predict its load
    // cost). Using these instead of the safetensors file_size() — which
    // is the on-disk byte count, NOT the GPU footprint — is the
    // difference between "next stage needs 8 GiB" (file_size of fp8 DiT
    // file) and "next stage needs 1 GiB" (real streaming peak). The
    // former drove the 4070S into an eviction loop on every gen.
    std::size_t expected_qwen_bytes = 0;
    std::size_t expected_dit_bytes  = 0;
    std::size_t expected_vae_bytes  = 0;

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

    // (register_zimage / register_zimage_bytes removed: ALL three Z-Image components
    // — Qwen3, S3-DiT, VAE — now register through their content-addressed
    // ComponentModuleCache, which measures the real resident footprint (allocated_bytes
    // delta floored by resident_module_bytes) and owns the registry entry + unload hook.
    // The old per-instance file-byte streaming-peak math is dead.)

    // Sum the file-entry bytes for every key that starts with `prefix`.
    // Used to compute the actual streaming-layer footprint of Qwen3 /
    // S3-DiT components from the on-disk safetensors representation —
    // works for fp8, bf16, or any mixed-quant file because we read the
    // ACTUAL serialized bytes per tensor, not the declared module shape.
    static std::size_t sum_file_bytes_with_prefix(
        const SafetensorsFile& f, const std::string& prefix)
    {
        std::size_t total = 0;
        for (const auto& k : f.keys()) {
            if (k.compare(0, prefix.size(), prefix) == 0) {
                if (auto e = f.get(k)) total += e->bytes;
            }
        }
        return total;
    }

    // Same as sum_file_bytes_with_prefix but for every key NOT matching
    // any of the given streaming prefixes — used to estimate the
    // resident portion of a streaming model (everything that ISN'T a
    // streamed layer/block). bf16-inflate the result if the file is
    // fp8 since the resident parts get loaded at inference dtype.
    static std::size_t sum_file_bytes_excluding_prefixes(
        const SafetensorsFile& f,
        const std::vector<std::string>& streaming_prefixes,
        double inflate)
    {
        std::size_t total = 0;
        for (const auto& k : f.keys()) {
            bool streamed = false;
            for (const auto& p : streaming_prefixes) {
                if (k.compare(0, p.size(), p) == 0) { streamed = true; break; }
            }
            if (streamed) continue;
            if (auto e = f.get(k)) total += e->bytes;
        }
        return static_cast<std::size_t>(total * inflate);
    }

    // Compute and cache `expected_*_bytes` for all three components.
    // Called by set_bundle once per bundle change; the values then drive
    // ensure_vram_for_stage's "what would this load cost?" pre-check.
    //
    // Per-component formula (matches register_zimage_bytes at load time):
    //   resident_bytes + (prefetch_depth + 1) × largest_layer_bytes
    void recompute_expected_bytes() {
        const int conc = (dit_prefetch_depth > 0 ? dit_prefetch_depth : 2) + 1;

        // ---- Qwen3 ----
        if (bundle.text_encoder) {
            // fp8 storage gets inflated to bf16 on the GPU for resident
            // params (embeddings stay at their declared dtype, so this
            // overestimates a bit — but on the safe side for a budget).
            const bool fp8_mixed = bundle.text_encoder->get(
                "model.layers.0.mlp.gate_proj.weight_scale").has_value();
            const double resident_inflate = fp8_mixed ? 2.0 : 1.0;
            std::size_t resident = sum_file_bytes_excluding_prefixes(
                bundle.text_encoder.header(), {"model.layers."}, resident_inflate);
            std::size_t layer = sum_file_bytes_with_prefix(
                bundle.text_encoder.header(), "model.layers.0.");
            // fp8 layers are bf16 once on GPU (we GPU-dequant); double them.
            if (fp8_mixed) layer *= 2;
            expected_qwen_bytes = resident + conc * layer;
        }

        // ---- S3-DiT ----
        if (bundle.primary) {
            // Detect prefix variant (ComfyUI checkpoint vs bare-key file).
            const std::string file_prefix =
                bundle.primary->get("model.diffusion_model.x_embedder.weight").has_value()
                ? "model.diffusion_model." : "";
            // fp8 inflate logic: file_dtype was BF16/F8_E4M3 in the entry.
            // Check a sample entry.
            const bool fp8 = [&] {
                if (auto e = bundle.primary->get(file_prefix + "layers.0.adaln.weight"))
                    return e->dtype == "F8_E4M3";
                return false;
            }();
            const double resident_inflate = fp8 ? 2.0 : 1.0;
            std::size_t resident = sum_file_bytes_excluding_prefixes(
                bundle.primary.header(),
                { file_prefix + "layers.",
                  file_prefix + "context_refiner.",
                  file_prefix + "noise_refiner." },
                resident_inflate);
            std::size_t block = std::max({
                sum_file_bytes_with_prefix(bundle.primary.header(),
                                           file_prefix + "layers.0."),
                sum_file_bytes_with_prefix(bundle.primary.header(),
                                           file_prefix + "context_refiner.0."),
                sum_file_bytes_with_prefix(bundle.primary.header(),
                                           file_prefix + "noise_refiner.0."),
            });
            if (fp8) block *= 2;
            expected_dit_bytes = resident + conc * block;
        }

        // ---- Flux VAE ----
        // VAE isn't streamed; its full file IS the GPU footprint at fp32.
        // The on-disk dtype determines inflate factor.
        if (bundle.vae) {
            // Sample first entry to see the dtype.
            std::size_t total_bytes = 0;
            std::string sample_dtype;
            for (const auto& k : bundle.vae->keys()) {
                if (auto e = bundle.vae->get(k)) {
                    total_bytes += e->bytes;
                    if (sample_dtype.empty()) sample_dtype = e->dtype;
                }
            }
            double inflate = 1.0;
            if (sample_dtype == "BF16" || sample_dtype == "F16") inflate = 2.0;
            else if (sample_dtype == "F8_E4M3") inflate = 4.0;
            expected_vae_bytes = static_cast<std::size_t>(total_bytes * inflate);
        }
    }
    void unload_all() {
        unload_qwen();
        unload_dit();
        unload_vae();
    }

    Qwen3Model& load_qwen() {
        if (qwen_loaded) return qwen;
        if (!bundle.text_encoder) throw std::runtime_error("Z-Image: no text encoder bundle");

        // Auto-detect fp8_mixed vs bf16.
        const bool is_fp8_mixed =
            bundle.text_encoder->get("model.layers.0.mlp.gate_proj.weight_scale").has_value();
        spdlog::info("[{}] loading Qwen3-4B text encoder ({}, streaming layers)",
                     device.str(), is_fp8_mixed ? "fp8_mixed" : "bf16");
        ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER, stage_model_or("Qwen3-4B"));

        // §7.6.2 content-addressed SHARED Qwen3 cache (qwen_module_cache(), reused by
        // Flux2 in 3c). Key on the source file's content_tag — a byte-identical Qwen3
        // resolves to ONE refcounted GPU copy; the fp8-mixed vs bf16 split is already a
        // different FILE → different content_tag → different key, so we only ever stamp
        // ONE entry per real file. src_pin = the bundle's text_encoder SafetensorsFile
        // shared_ptr: the Qwen3StreamingSource below holds a RAW SafetensorsFile* into
        // it, so the pin MUST be that shared_ptr or the streaming source dangles.
        //
        // NO HOST MASTER -- structural, not unfinished. A block-streamed component
        // cannot have one: `layers.*` are CPU-empty here and copied in per-forward,
        // so a capture would snapshot whichever block was seated; and the streaming
        // source keeps a raw SafetensorsFile* alive for the life of the device copy,
        // so the mmap the master is meant to replace has to stay open anyway. See
        // the fuller note at the Flux2 sibling.
        const int prefetch_depth = dit_prefetch_depth;
        const auto payload = payload_hash_of(
            content_tag(bundle.text_encoder->path()) + ":qwen");
        auto loaded = qwen_module_cache().get(
            payload, device, inference_dtype, "qwen3",
            stage_model_or("Qwen3-4B"), /*evict_priority=*/1.0,
            bundle.text_encoder.path(),
            [src = bundle.text_encoder, is_fp8_mixed, prefetch_depth](Qwen3Model& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                m = Qwen3Model();
                // TRANSIENT READ. `src` is a path; the bytes live in `f` for
                // exactly this call. The resident params are copied to the GPU
                // below and the streamed layers come from host_w -- so when
                // this returns nothing references the file and it is freed.
                auto f = src.read();

                // Resident-load embeddings + final norm only. The 36 decoder layers
                // (~200 MiB each at bf16) are streamed per-forward, keeping peak GPU
                // usage at ~1 GiB instead of 7.3 GiB — lets the 8 GB card fit.
                auto t0 = std::chrono::steady_clock::now();
                torch::NoGradGuard ng;
                for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                    auto& t = kv.value();
                    if (!t.defined() || t.numel() == 0) continue;
                    if (kv.key().rfind("layers.", 0) == 0) continue;  // streamed
                    auto tdt = at::isFloatingType(t.scalar_type()) ? dt : t.scalar_type();
                    t.set_data(at::empty(t.sizes(),
                                         at::TensorOptions().device(dev).dtype(tdt)));
                }

                // Load the non-streamed params (embed_tokens.weight, norm.weight).
                std::size_t resident_bytes = 0, resident_count = 0;
                for (auto& kv : m->named_parameters(/*recurse=*/true)) {
                    auto& dst = kv.value();
                    if (!dst.defined() || dst.numel() == 0) continue;
                    if (kv.key().rfind("layers.", 0) == 0) continue;  // streamed later

                    const std::string file_key = "model." + kv.key();
                    auto entry = f->get(file_key);
                    if (!entry) {
                        spdlog::warn("Qwen3: missing eager param {}", file_key);
                        continue;
                    }

                    auto cpu = f->materialize(file_key);
                    if (cpu.scalar_type() != dst.scalar_type()) {
                        cpu = cpu.to(dst.scalar_type());
                    }
                    dst.data().copy_(cpu, /*non_blocking=*/true);
                    resident_bytes += entry->bytes;
                    ++resident_count;
                }
                if (dev.is_cuda()) {
                    c10::cuda::CUDAGuard g(dev);
                    at::cuda::getCurrentCUDAStream(dev.index()).synchronize();
                }
                auto t1 = std::chrono::steady_clock::now();
                spdlog::info("  [Qwen3] resident-load {}ms (params={}, MB={:.1f}); layers streamed on demand",
                             std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                             resident_count,
                             resident_bytes / (1024.0 * 1024.0));

                Qwen3StreamingSource ssrc;
                // STREAM FROM THE HOST MASTER when we have one. host_w is built
                // once by the HostFn below and lives in the [cache-N] pool, so a
                // re-materialise after eviction is a RAM->VRAM copy instead of a
                // fresh disk read of a multi-GiB encoder. The file pointer stays
                // as the fallback for the pre-master path.
                ssrc.host = host_w;
                ssrc.file = src.path();   // fallback path only; the master (host) is the source
                ssrc.prefetch_depth = prefetch_depth;
                ssrc.is_fp8_mixed = is_fp8_mixed;
                ssrc.device = dev;
                ssrc.dtype = dt;
                m->set_streaming_source(std::move(ssrc));
            },
            /*family=*/"zimage",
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
            // HOST MASTER for a STREAMED component -- built from the FILE, not by
            // capturing the module (which never holds all its blocks at once).
            // Every `model.layers.*` tensor at file dtype, so packed NVFP4/fp8
            // stay packed and the GPU-side dequant is untouched.
            /*host_fn=*/[src = bundle.text_encoder](torch::Device, c10::ScalarType dt) {
                auto f = src.read();   // transient: the master clones, the file dies here
                return capture_file_to_host(*f, "model.layers.", "zimage:qwen3", dt);
            },
            // Lane identity for the device-copy slot. Streamed components get
            // one copy PER LANE; resident ones collapse to slot 0 (slot_of).
            /*lane_slot=*/lane_slot);
        qwen        = loaded.model;
        tok_qwen    = loaded.token;
        // Same reason the DiT keeps its guard: this Qwen3 copy is shared per
        // CARD and STREAMS its blocks, re-seating parameters onto CPU tensors
        // mid-forward, and build_freqs_ writes cached_cos_/cached_sin_ on the
        // module itself. Two lanes forwarding it concurrently is the same race.
        qwen_mu     = loaded.mu;
        if (loaded.fresh) publish_writer_fence(qwen_mu, device);   // fence only a real load
        qwen_loaded = true;
        return qwen;
    }

    S3DiT& load_dit() {
        if (dit_loaded) return dit;
        if (!bundle.primary) throw std::runtime_error("Z-Image: no DiT bundle");

        // Detect key prefix variant: Comfy-Org split (bare keys) vs full
        // ComfyUI checkpoint (model.diffusion_model.* prefix).
        std::string file_prefix;
        if (bundle.primary->get("model.diffusion_model.x_embedder.weight").has_value()) {
            file_prefix = "model.diffusion_model.";
        }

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
        spdlog::info("[{}] loading S3-DiT (file={} prefix='{}', streaming layers)",
                     device.str(), file_dtype, file_prefix);
        ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("S3-DiT"));

        // §7.6.2 content-addressed SHARED S3-DiT cache (zimage_dit_cache()). Key on the
        // DiT file's content_tag — a byte-identical DiT resolves to ONE refcounted GPU
        // copy, keeping the scheduler residency credit ("s3_dit" subkind, "zimage"
        // family) sound. bf16 vs per-tensor-fp8 are different FILES → different keys.
        // src_pin = the bundle's DiT SafetensorsFile shared_ptr: the DiTStreamingSource
        // below holds a RAW SafetensorsFile* into it, so the pin MUST be that shared_ptr
        // or the streaming source dangles.
        const int prefetch_depth = dit_prefetch_depth;
        const auto payload = payload_hash_of(
            content_tag(bundle.primary->path()) + ":dit");
        auto loaded = zimage_dit_cache().get(
            payload, device, inference_dtype, "s3_dit",
            stage_model_or("S3-DiT"), /*evict_priority=*/1.0,
            bundle.primary.path(),
            [src = bundle.primary, file_prefix, prefetch_depth](S3DiT& m, torch::Device dev, c10::ScalarType dt, const std::shared_ptr<const Weights>& host_w) {
                m = S3DiT();
                auto f = src.read();   // transient: resident params copied out below, then freed
                auto base_mapper = make_dit_key_mapper();
                auto mapper = [file_prefix, base_mapper](const std::string& name)
                    -> std::optional<std::string> {
                    auto k = base_mapper(name);
                    if (!k) return std::nullopt;
                    return file_prefix + *k;
                };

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
                ssrc.prefetch_depth = prefetch_depth;  // 0 = auto
                m->set_streaming_source(std::move(ssrc));
            },
            /*family=*/"zimage",
            /*min_bytes=*/nullptr, /*builder=*/{}, /*finish=*/{},
            /*stream_total_bytes=*/0,
            // HOST MASTER at the READY dtype -- what BlockPrefetcher asks the
            // file for. Whole file (empty prefix): the DiT's streamed keys go
            // through a `mapper`, not a fixed prefix, and this file holds only
            // the DiT.
            /*host_fn=*/[src = bundle.primary](torch::Device, c10::ScalarType dt) {
                auto f = src.read();
                return capture_file_to_host(*f, "", "zimage:s3_dit", dt, /*ready=*/true);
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

    FluxAutoencoderKL& load_vae() {
        if (vae_loaded) return vae;
        if (!bundle.vae) throw std::runtime_error("Z-Image: no VAE bundle");
        spdlog::info("[{}] loading Flux VAE (fp32)", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("Z-Image VAE"));

        // §7.6.2 content-addressed shared VAE. Key on the source file's size/mtime
        // fingerprint (content_tag) — a byte-identical VAE across checkpoints resolves
        // to ONE refcounted GPU copy. src_pin = the bundle's VAE SafetensorsFile so the
        // raw source can't dangle while the module is cached. The Flux VAE loads fp32.
        const auto payload = payload_hash_of(
            content_tag(bundle.vae->path()) + ":vae");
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
        if (loaded.fresh) publish_writer_fence(vae_mu, device);   // fence only a real load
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
    // ModelSource compares by path, so it fires when it should.
    const bool same =
        bundle.primary      == impl_->bundle.primary &&
        bundle.vae          == impl_->bundle.vae &&
        bundle.text_encoder == impl_->bundle.text_encoder;
    if (same && impl_->bundle.primary) {
        return;
    }
    impl_->unload_all();
    impl_->bundle = std::move(bundle);
    // Pre-compute per-component expected GPU footprint so
    // ensure_vram_for_stage's deficit math uses real numbers instead
    // of the on-disk file size (which can be 5–10× higher for
    // streaming components and triggers spurious eviction loops).
    impl_->recompute_expected_bytes();
    spdlog::info("[{}] Z-Image bundle set (dit={}, vae={}, te={}); expected bytes qwen={:.0f} MiB dit={:.0f} MiB vae={:.0f} MiB",
                 impl_->device.str(),
                 impl_->bundle.primary ? "ok" : "missing",
                 impl_->bundle.vae ? "ok" : "missing",
                 impl_->bundle.text_encoder ? "ok" : "missing",
                 impl_->expected_qwen_bytes / (1024.0 * 1024.0),
                 impl_->expected_dit_bytes  / (1024.0 * 1024.0),
                 impl_->expected_vae_bytes  / (1024.0 * 1024.0));
}

void ZImagePipeline::set_dit_prefetch_depth(int n) {
    impl_->dit_prefetch_depth = std::max(0, n);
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

// Two-tier eviction front-end for Z-Image. Mirrors
// SdxlComponentOwner::ensure_vram_for_stage — hard_active is the set of
// loaded components in `keep` (must NOT be evicted to run this stage);
// soft_active is the set of OTHER loaded Z-Image components (preferred-
// keep — the next stage probably needs them, but evictable as fallback
// once stale-tier entries can't satisfy the deficit).
TenancyPins ZImagePipeline::ensure_vram_for_stage(std::size_t activation_bytes,
                                           const std::set<Component>& keep)
{
    auto* d = impl_.get();
    if (!d->device.is_cuda()) return {};
    Gpu& card = Gpus::instance().card(d->device.index());
    if (!card.has_residency()) return {};

    // For each Z-Image component in `keep` that's NOT currently loaded,
    // account for its bytes too — we'll need that headroom for the load
    // that's about to happen. Use the cached `expected_*_bytes` (resident
    // + streaming-peak), NOT the raw safetensors file_size: a fp8 DiT
    // file is ~6 GiB on disk but its real GPU footprint at inference is
    // ~1 GiB. Using file_size made ensure_vram think every cold load
    // would need 6+ GiB free → spurious evictions on every gen → next
    // gen had to cold-reload from scratch → infinite churn.
    // The arithmetic, the hard/soft sort and the pin window all live in
    // reserve_for_stage() now -- it was written out identically here and in
    // Flux2, down to the cuDNN constant. What is genuinely per-family is only
    // the component list below.
    const std::vector<StageComponent> comps{
        {d->tok_qwen, d->qwen_loaded, d->expected_qwen_bytes, keep.count(Component::Qwen3) > 0},
        {d->tok_dit,  d->dit_loaded,  d->expected_dit_bytes,  keep.count(Component::DiT)   > 0},
        {d->tok_vae,  d->vae_loaded,  d->expected_vae_bytes,  keep.count(Component::VAE)   > 0},
    };

    auto keep_summary = [&]{
        std::string s;
        auto add = [&](const char* n, bool y){ if (y) { if (!s.empty()) s += ","; s += n; } };
        add("Qwen3", keep.count(Component::Qwen3));
        add("DiT",   keep.count(Component::DiT));
        add("VAE",   keep.count(Component::VAE));
        return s.empty() ? std::string("<none>") : s;
    }();

    return reserve_for_stage(card, "zimage", keep_summary, activation_bytes, comps);
}

GeneratedImage ZImagePipeline::generate(const GenerateParams& req) {
    // The monolithic path: run every stage on this pipeline's GPU,
    // in sequence. The Stage scheduler can call the per-phase
    // slices below to spread the same work across multiple GPUs.
    auto text_hidden = stage_text_encode(req);
    // Where does the NaN enter? Probing between the stages rather than only at
    // the decode: an all-NaN latent says the sampler is bad, it does not say
    // whether the conditioning that fed it already was.
    {
        auto t = text_hidden.flatten().to(torch::kFloat32);
        spdlog::info("zimage text_hidden: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     t.mean().item<double>(), t.std().item<double>(),
                     t.min().item<double>(), t.max().item<double>());
    }
    auto x_init      = stage_init_latent(req);
    auto x_final     = stage_dit_sample(req, text_hidden, x_init);
    auto img         = stage_vae_decode(req, x_final);
    return stage_pack_image(req, img);
}

torch::Tensor ZImagePipeline::stage_text_encode(const GenerateParams& req) {
    c10::cuda::CUDAGuard guard(impl_->device);
    torch::NoGradGuard no_grad;

    if (req.width % 16 != 0 || req.height % 16 != 0) {
        throw std::invalid_argument("Z-Image: width/height must be multiples of 16");
    }

    const auto device = impl_->device;

    // ---- 1) Tokenize + encode text ----
    spdlog::info("[{}] Z-Image: tokenizing prompt ({} chars)",
                 device.str(), req.positive_prompt.size());
    // Z-Image's diffusers pipeline applies Qwen3's chat template (no system
    // message, with `enable_thinking=True`). The model was trained on the
    // hidden state immediately after the post-`<think>\n` token — feeding raw
    // text instead just gives garbage embeddings.
    auto wrapped = impl_->tokenizer.apply_chat_template(req.positive_prompt, /*enable_thinking=*/true);
    auto ids = impl_->tokenizer.encode(wrapped);
    if (ids.empty()) ids.push_back(impl_->tokenizer.bos_id);
    spdlog::info("[{}] Z-Image: chat-templated to {} tokens", device.str(), ids.size());
    auto input_ids = torch::from_blob(
        ids.data(),
        {1, static_cast<int64_t>(ids.size())},
        torch::TensorOptions().dtype(torch::kLong))
        .clone()
        .to(device);

    auto& qwen = impl_->load_qwen();
    auto t_enc0 = std::chrono::steady_clock::now();
    // EXCLUSIVE across the whole encode — never shared. The streamed forward
    // writes the module (block re-seating, RoPE cos/sin cache), so unlike the
    // LoRA case there is no read-only path to share. Taken AFTER load_qwen() so
    // the admission/eviction work inside it is not done under the lock.
    // Via SharedModuleGuard rather than a bare unique_lock: the mutex orders the
    // HOST enqueue only, and lanes run on distinct CUDA streams, so releasing it
    // hands the next lane a module whose kernels are still in flight.
    SharedModuleGuard qwen_lk(impl_->qwen_mu, device,
                              SharedModuleGuard::Mode::Exclusive);
    auto text_hidden = qwen->encode_penultimate(input_ids);  // [1, T, 2560]
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    auto t_enc1 = std::chrono::steady_clock::now();
    {
        auto h32 = text_hidden.to(torch::kFloat32);
        spdlog::info("[{}] Qwen3 encode: T={} hidden=[1,{},{}] in {}ms  mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     device.str(), ids.size(), text_hidden.size(1), text_hidden.size(2),
                     std::chrono::duration_cast<std::chrono::milliseconds>(t_enc1 - t_enc0).count(),
                     h32.mean().item<float>(), h32.std().item<float>(),
                     h32.min().item<float>(), h32.max().item<float>());
    }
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
    c10::cuda::CUDAGuard guard(impl_->device);
    torch::NoGradGuard no_grad;

    const auto device = impl_->device;
    const auto dtype  = impl_->inference_dtype;
    // Where does the NaN enter? An all-NaN latent says the sampler is bad; it
    // does not say whether the conditioning that fed it already was. Probing
    // the INPUTS here is what separates "text encode produced garbage" from
    // "the DiT destroyed good conditioning".
    {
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

    // The encoded prompt is tiny ([1,T,2560] bf16, ~70 KiB) — keep it on
    // the GPU. EXPECTATIONS §5(2) says "Maximise model residency"; the
    // unconditional unload_qwen() that used to live here predated the
    // lazy ensure_vram_for_stage path and was defeating the scheduler's
    // residency_bonus. The DiT load below will lazily evict Qwen3 only
    // if the card actually runs out of headroom (the registry-tracked
    // peak footprint of Qwen3 ~7.6 GiB is well within the 5080's 16 GiB
    // and tight but workable on the 4070S's 12 GiB).

    auto x = x_init;

    // Reserve the transient DiT activation against the ledger BEFORE loading
    // the DiT (one authority: max(measured_max, seed); weight/streaming-window
    // bytes handled by ensure_vram_for_stage via expected_dit_bytes). Held
    // across the whole sampling loop. No probe: like the SDXL UNet, the DiT
    // activation peak is mid-loop and freed by the time the call returns, so
    // an end probe can't capture it — the pessimistic seed is the authority.
    const std::size_t dit_seed = static_cast<std::size_t>(
        vram_coeff::kZImageDitSeedBpp * double(req.width) * double(req.height));
    // LOAD FIRST so the reservation pins the live token (see Flux2).
    auto& dit = impl_->load_dit();
    TenancyPins dit_hold = ensure_vram_for_stage(dit_seed, {Component::DiT});

    // ---- 3) Flow-match Euler sampling ----
    // EXCLUSIVE for the whole sampling loop. The streamed forward MUTATES this
    // shared per-card copy — stream_unload_block re-seats block parameters onto
    // CPU tensors mid-forward, set_streamer_loras writes the module's own LoRA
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
    {
        std::vector<ZImageLora> dit_loras;
        dit_loras.reserve(req.resolved_loras.size());
        for (std::size_t i = 0; i < req.resolved_loras.size(); ++i) {
            ZImageLora L;
            L.bag   = req.resolved_loras[i].first;
            L.scale = req.resolved_loras[i].second;
            L.name  = (i < req.loras.size()) ? req.loras[i].name : ("lora#" + std::to_string(i));
            dit_loras.emplace_back(std::move(L));
        }
        if (!dit_loras.empty()) {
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
        report_step(step_counter, progress_total);
        auto t_b = torch::tensor({t_val},
                                 torch::TensorOptions().dtype(torch::kFloat32).device(device));
        // Cast input to bf16 for the model, then cast output back to fp32
        // for the Euler step. Latents themselves stay in fp32 throughout.
        auto xt_bf16 = xt_f32.to(dtype);
        // Device-side only: no .item(), no sync, no effect on what follows.
        nan_flags[0] += torch::isnan(xt_f32).any().to(torch::kFloat32);
        nan_flags[1] += torch::isnan(text_hidden).any().to(torch::kFloat32);
        auto raw = dit->forward(xt_bf16, t_b, text_hidden);
        nan_flags[2] += torch::isnan(raw).any().to(torch::kFloat32);
        // Tongyi-MAI pipeline NEGATES the model output before the Euler step
        // (`noise_pred = -noise_pred`). The DiT is trained to predict the
        // opposite direction; without this flip the schedule moves AWAY from
        // clean and v_std grows step-over-step instead of converging.
        auto v = (-raw).to(torch::kFloat32);
        if ((step_counter < 2 || step_counter == 7)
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
    // "Maximise model residency". The VAE decode's own
    // ensure_vram_for_stage will evict the DiT lazily if the decode
    // budget actually requires it. Keeping the DiT resident lets the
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
    c10::cuda::CUDAGuard guard(impl_->device);
    torch::NoGradGuard no_grad;

    const auto device = impl_->device;

    // ---- 4) VAE decode (auto-tile based on available VRAM) ----
    auto& vae = impl_->load_vae();
    auto z_for_vae = x_final.to(torch::kFloat32);
    const auto Hl = static_cast<int>(z_for_vae.size(2));
    const auto Wl = static_cast<int>(z_for_vae.size(3));

    // Pick a tile size. Caller can pin via req.vae_tile_size > 0; otherwise
    // we query free VRAM and pick the largest square tile that fits the Flux
    // VAE fp32 decode budget.
    //
    // Empirical model for Flux VAE peak activation memory (fp32 decode):
    //   peak ≈ kFluxVAEBytesPerImagePixel * image_h * image_w
    // Tuned so 1024×1024 (~4.5 GiB) fits on an 8 GB card after DiT/Qwen3 are
    // unloaded — we saw 1024×1024 succeed on a 4060 Ti with ~7.8 GiB free.
    // Add a 10% safety margin so we don't OOM on first try.
    constexpr double kFluxVAEBytesPerImagePixel = vram_coeff::kFluxVaeDecodeSeedBpp;
    constexpr double kVAEDecodeSafetyMargin    = 0.90;  // allocator-slack cushion on the tile-fit budget

    int tile_lat       = req.vae_tile_size;
    int tile_overlap   = req.vae_tile_overlap;
    bool auto_picked   = false;
    if (tile_lat <= 0 && device.is_cuda()) {
        // Drain the STOCK caching pool before measuring free — and only stock.
        // The original problem was the stock pool's multi-GiB activation blocks
        // polluting cudaMemGetInfo (free showed ~1 GiB on the 5080 against an
        // 8+ GiB budget, forcing tiled decode, and the FLUX-VAE tiled path
        // produces structured noise). The comment BELOW this block already
        // records that the arena replaced that pool and the measurement now
        // comes from the arena's own figure — so the FULL sweep here was
        // working around a problem that no longer exists, while carrying the
        // 51648e9 regression class (it decommits every idle arena granule on a
        // carved device). Stock-only keeps the one part that still helps on an
        // uncarved card and costs nothing on a carved one.
        fb::FbCudaAllocator::instance().emptyStockCache();
        // The arena's own free figure, not a cudaMemGetInfo poll. The poll was
        // polluted by the caching pool -- which is what the emptyCache above was
        // working around -- and there is no such pool now. Fall back to a live
        // read only on a card we are not the allocator for.
        std::size_t free_b = 0;
        if (Gpu& card = Gpus::instance().card(device.index());
            card.has_residency() && card.available_bytes() != SIZE_MAX) {
            free_b = card.available_bytes();
        } else {
            std::size_t total_b = 0;
            c10::cuda::CUDAGuard g(device);
            cudaMemGetInfo(&free_b, &total_b);
        }
        const double budget_b = static_cast<double>(free_b) * kVAEDecodeSafetyMargin;
        const double full_need = kFluxVAEBytesPerImagePixel * (8.0 * Hl) * (8.0 * Wl);
        if (full_need <= budget_b) {
            tile_lat = 0;  // full-frame fits
        } else {
            // Largest square image tile that fits the budget (in image pixels).
            const double max_pixels_per_tile = budget_b / kFluxVAEBytesPerImagePixel;
            int max_tile_img = static_cast<int>(std::floor(std::sqrt(max_pixels_per_tile)));
            // Round down to a multiple of 64 image-pixels (= 8 latent units).
            max_tile_img = (max_tile_img / 64) * 64;
            if (max_tile_img < 256) max_tile_img = 256;  // minimum sensible tile
            tile_lat = max_tile_img / 8;
            // If the picked tile covers the smaller dim, no tiling.
            const int min_lat = std::min(Hl, Wl);
            if (tile_lat >= min_lat) tile_lat = 0;
            else {
                if (tile_overlap <= 0) tile_overlap = std::max(8, tile_lat / 8);
                auto_picked = true;
            }
        }
        spdlog::info("[{}] Flux VAE: free={:.2f} GiB; full-decode need~{:.2f} GiB → {}",
                     device.str(),
                     free_b / (1024.0 * 1024.0 * 1024.0),
                     full_need / (1024.0 * 1024.0 * 1024.0),
                     tile_lat > 0
                         ? "TILED (tile_lat=" + std::to_string(tile_lat) +
                           ", overlap=" + std::to_string(tile_overlap) +
                           (auto_picked ? ", auto)" : ", user)")
                         : std::string("FULL-FRAME"));
    }

    // Reserve the transient decode peak against the ledger (one authority:
    // max(measured_max, seed)). Held across the decode; weight bytes handled
    // by ensure_vram_for_stage (VAE in keep). The Flux VAE accumulator is held
    // to end-of-decode so the probe captures the real peak (unlike DiT).
    const bool will_tile = (tile_lat > 0 && (tile_lat < Hl || tile_lat < Wl));
    const std::size_t dec_px = will_tile
        ? static_cast<std::size_t>(tile_lat * 8) * static_cast<std::size_t>(tile_lat * 8)
        : static_cast<std::size_t>(8 * Hl) * static_cast<std::size_t>(8 * Wl);
    const std::size_t vae_seed =
        static_cast<std::size_t>(kFluxVAEBytesPerImagePixel * static_cast<double>(dec_px));
    TenancyPins vae_hold = ensure_vram_for_stage(vae_seed, {Component::VAE});

    torch::Tensor img;
    // Honour the VAE_DECODE_TILED contract stage.cpp documents. `will_tile` is
    // already computed here, so this family only ever needed the one call — it
    // was simply never made, and every tiled Z-Image/Flux2 decode was recorded
    // as a plain VAE_DECODE.
    foxburrow::set_stage_kind(will_tile ? foxburrow::StageKind::VAE_DECODE_TILED
                                        : foxburrow::StageKind::VAE_DECODE);
    // SHARED: the decode only reads the weights, so peer lanes may decode
    // concurrently — but both are ordered behind the last lane to load them.
    SharedModuleGuard vae_lk(impl_->vae_mu, device,
                             SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, device);
    if (will_tile) {
        spdlog::info("[{}] Flux VAE: tiled decode tile={} (overlap={}) latent={}x{}",
                     device.str(), tile_lat, tile_overlap, Hl, Wl);
        img = tiled_vae_decode(vae, z_for_vae, tile_lat, tile_overlap);
    } else {
        spdlog::info("[{}] Flux VAE: full-frame decode latent={}x{}",
                     device.str(), Hl, Wl);
        img = vae->decode(z_for_vae);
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

}  // namespace foxburrow
