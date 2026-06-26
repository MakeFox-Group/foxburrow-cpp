#include "foxburrow/zimage_pipeline.hpp"

#include <memory>
#include <mutex>

#include "foxburrow/component_id.hpp"          // content_tag / payload_hash_of
#include "foxburrow/component_module_cache.hpp"  // content-addressed shared VAE cache
#include "foxburrow/cost_model.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (load timing)
#include "foxburrow/flow_match_sampler.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/flux_vae.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/vram_registry.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/s3_dit.hpp"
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

// Swap each param/buffer of a module to a freshly-allocated GPU tensor.
// Same pattern as ComponentManager::allocate_storage_on — see component_manager.cpp.
void allocate_storage_on(torch::nn::Module& m, torch::Device dev,
                         c10::ScalarType float_dtype)
{
    torch::NoGradGuard no_grad;
    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto tdt = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(tdt)));
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto tdt = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(tdt)));
    }
}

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
            torch::cuda::synchronize(device.index());
        }
    };
    auto t0 = std::chrono::steady_clock::now();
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

// ComfyUI's `fp8_mixed` Qwen3 stores each Linear weight as fp8_e4m3fn plus a
// matching `_scale` (f32 scalar) per-tensor scale, while leaving norms,
// embeddings, and some attention projections in bf16. To use the file we
// need to dequantize at load time: `bf16 = fp8.to(bf16) * scale`.
//
// Returns the load stats so the caller can log.
[[maybe_unused]] static LoadStats load_qwen_with_fp8_dequant(
    torch::nn::Module& module,
    SafetensorsFile& w,
    torch::Device device,
    c10::ScalarType inference_dtype)
{
    torch::NoGradGuard ng;
    LoadStats stats;

    // Allocate GPU storage for every param.
    for (auto& kv : module.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto tdt = at::isFloatingType(t.scalar_type()) ? inference_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(device).dtype(tdt)));
    }

    // Per-param load.
    for (auto& kv : module.named_parameters(/*recurse=*/true)) {
        const std::string& name = kv.key();
        auto& dst = kv.value();
        const std::string file_key = "model." + name;   // Qwen3 prefix

        auto entry = w.get(file_key);
        if (!entry) {
            stats.missing.push_back(file_key);
            continue;
        }

        if (entry->dtype == "F8_E4M3") {
            const std::string scale_key = file_key + "_scale";
            auto scale_entry = w.get(scale_key);
            if (scale_entry) {
                // Dequantize on CPU then a single H2D copy into the pre-
                // allocated GPU dst. Going through `.to(device)` would
                // allocate a GPU temp of the same size, peaking memory at 2x.
                auto fp8_cpu   = w.materialize(file_key);
                auto scale_cpu = w.materialize(scale_key);
                const float scale = scale_cpu.item<float>();
                auto bf16_cpu = fp8_cpu.to(torch::kFloat32).mul_(scale).to(torch::kBFloat16);
                dst.data().copy_(bf16_cpu, /*non_blocking=*/true);
                stats.bytes_copied += entry->bytes;
            } else {
                spdlog::warn("Qwen3 fp8: missing scale for {}", file_key);
                stats.missing.push_back(scale_key);
            }
        } else {
            // BF16 / F32 / etc — convert on CPU first, then a single H2D copy
            // into dst (avoid the GPU temp from .to(device)).
            auto src = w.materialize(file_key);
            if (src.scalar_type() != dst.scalar_type()) {
                src = src.to(dst.scalar_type());
            }
            dst.data().copy_(src, /*non_blocking=*/true);
            stats.bytes_copied += entry->bytes;
        }
        ++stats.params_loaded;
    }

    if (device.is_cuda()) {
        auto stream = at::cuda::getCurrentCUDAStream(device.index());
        cudaStreamSynchronize(stream.stream());
    }
    return stats;
}

// §7.6.2 process-wide content-addressed Z-Image VAE cache, mirroring the SDXL
// CLIP-L/CLIP-G caches in component_manager.cpp. The Flux AutoencoderKL VAE is
// stateless across forwards (read-only weights), so a byte-identical VAE shared by
// two Z-Image checkpoints resolves to ONE refcounted GPU copy keyed by content
// payload — re-loading per pipeline is avoided and the scheduler's residency credit
// reflects a real reuse. (global_vae_cache() is NOT reusable here: it hard-codes the
// AutoencoderKL holder and keys on a source pointer, not content.)
ComponentModuleCache<FluxAutoencoderKL>& zimage_vae_cache() {
    static ComponentModuleCache<FluxAutoencoderKL> inst;
    return inst;
}

}  // namespace

struct ZImagePipeline::Impl {
    torch::Device device;
    c10::ScalarType inference_dtype;
    const Qwen3Tokenizer& tokenizer;
    Bundle bundle;

    // Components live as long as they're loaded; null when evicted.
    Qwen3Model       qwen{nullptr};
    bool             qwen_loaded = false;
    VRAMRegistry::Token tok_qwen = VRAMRegistry::kInvalidToken;
    S3DiT            dit{nullptr};
    bool             dit_loaded = false;
    VRAMRegistry::Token tok_dit = VRAMRegistry::kInvalidToken;
    FluxAutoencoderKL vae{nullptr};
    bool             vae_loaded = false;
    VRAMRegistry::Token tok_vae = VRAMRegistry::kInvalidToken;

    // Liveness guard for registry eviction hooks. The per-device
    // VRAMRegistry stores our unload lambdas as std::function and invokes
    // them OUTSIDE its lock (the hook re-takes that lock via forget()). A
    // cross-thread evictor (the pinned tagger on this device) can extract
    // a hook, release the registry lock, and call it AFTER this Impl was
    // destroyed on a family switch — reading a freed `device`, which
    // surfaced as "[lazy:-96]" / "Unknown device: -24" (a corrupted
    // torch::Device) and a UAF SIGSEGV. Each hook captures this shared_ptr
    // BY VALUE and checks alive under the mutex before touching `this`, so
    // a dead Impl is a clean no-op. ~Impl flips alive=false under the same
    // mutex before members destruct. The Life object outlives the Impl
    // because the lambda holds its own shared_ptr copy.
    struct Life { std::mutex m; bool alive = true; };
    std::shared_ptr<Life> life_ = std::make_shared<Life>();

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
        // Block any in-flight eviction hook + make future ones no-op, then
        // drop our registry entries so no dangling hooks point at freed us.
        { std::lock_guard<std::mutex> lk(life_->m); life_->alive = false; }
        if (auto* reg = vram_registry_for(device)) {
            if (tok_qwen != VRAMRegistry::kInvalidToken) reg->forget(tok_qwen);
            if (tok_dit  != VRAMRegistry::kInvalidToken) reg->forget(tok_dit);
            // tok_vae is NOT forgotten: the VAE's registry entry belongs to the
            // content-addressed zimage_vae_cache(), not this pipeline. Dropping the
            // `vae` holder member below releases our use_count ref; the cache's
            // eviction hook reclaims the entry once the last holder releases.
        }
        // Release our shared VAE ref so the cache use_count can fall to 1.
        vae = FluxAutoencoderKL(nullptr);
    }

    void empty_cache() {
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
    }
    void unload_qwen() {
        if (qwen_loaded) {
            spdlog::info("[{}] unloading Qwen3", device.str());
            if (tok_qwen != VRAMRegistry::kInvalidToken) {
                if (auto* reg = vram_registry_for(device)) reg->forget(tok_qwen);
                tok_qwen = VRAMRegistry::kInvalidToken;
            }
            qwen = Qwen3Model(nullptr); qwen_loaded = false; empty_cache();
        }
    }
    void unload_dit() {
        if (dit_loaded) {
            spdlog::info("[{}] unloading S3-DiT", device.str());
            if (tok_dit != VRAMRegistry::kInvalidToken) {
                if (auto* reg = vram_registry_for(device)) reg->forget(tok_dit);
                tok_dit = VRAMRegistry::kInvalidToken;
            }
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
            tok_vae = VRAMRegistry::kInvalidToken;
            vae = FluxAutoencoderKL(nullptr); vae_loaded = false; empty_cache();
        }
    }

    // Register a freshly-loaded Z-Image component with the per-device
    // VRAMRegistry so it shows up in /vram and participates in LRU.
    template <typename Module>
    VRAMRegistry::Token register_zimage(const char* subkind,
                                        const std::string& label,
                                        const Module& m,
                                        std::function<void()> unload_hook)
    {
        // Fully-resident components (flux VAE) only. Streaming components
        // (Qwen3, S3-DiT) use register_zimage_bytes with file-byte math —
        // resident_module_bytes would over-count their declared-but-streamed
        // params. Exact storage footprint, deduped, on this device.
        const std::size_t bytes = m ? resident_module_bytes(*m, device) : 0;
        return register_zimage_bytes(subkind, label, bytes,
                                     std::move(unload_hook));
    }

    // Explicit-bytes variant — used by Qwen3 and S3-DiT which stream their
    // bulk parameters per-layer / per-block. For those components,
    // `module_bytes(m)` reports the FULL bf16 footprint of every declared
    // param (since the empty layer params have a defined shape) — which
    // over-counts the actual GPU residency by ~10× and triggers spurious
    // evictions even on cards where the component clearly fits.
    // Callers compute resident_part_bytes + a streaming-peak budget
    // (≈ (prefetch_depth + 1) × max_layer_bytes) and pass that here.
    VRAMRegistry::Token register_zimage_bytes(const char* subkind,
                                              const std::string& label,
                                              std::size_t bytes,
                                              std::function<void()> unload_hook)
    {
        auto* reg = vram_registry_for(device);
        if (!reg) return VRAMRegistry::kInvalidToken;
        VRAMRegistry::Entry e;
        e.family  = "zimage";
        e.subkind = subkind;
        e.label   = label;
        e.bytes   = bytes;
        // Z-Image components are single-owner — wrap the void hook to always report freed.
        e.unload  = [h = std::move(unload_hook)]() -> bool { if (h) h(); return true; };
        return reg->register_entry(std::move(e));
    }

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
                *bundle.text_encoder, {"model.layers."}, resident_inflate);
            std::size_t layer = sum_file_bytes_with_prefix(
                *bundle.text_encoder, "model.layers.0.");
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
                *bundle.primary,
                { file_prefix + "layers.",
                  file_prefix + "context_refiner.",
                  file_prefix + "noise_refiner." },
                resident_inflate);
            std::size_t block = std::max({
                sum_file_bytes_with_prefix(*bundle.primary,
                                           file_prefix + "layers.0."),
                sum_file_bytes_with_prefix(*bundle.primary,
                                           file_prefix + "context_refiner.0."),
                sum_file_bytes_with_prefix(*bundle.primary,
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
        qwen = Qwen3Model();

        // Resident-load embeddings + final norm only. The 36 decoder layers
        // (~200 MiB each at bf16) are streamed per-forward, keeping peak GPU
        // usage at ~1 GiB instead of 7.3 GiB — lets the 8 GB card fit.
        auto t0 = std::chrono::steady_clock::now();
        torch::NoGradGuard ng;
        for (auto& kv : qwen->named_parameters(/*recurse=*/true)) {
            auto& t = kv.value();
            if (!t.defined() || t.numel() == 0) continue;
            if (kv.key().rfind("layers.", 0) == 0) continue;  // streamed
            auto tdt = at::isFloatingType(t.scalar_type()) ? inference_dtype : t.scalar_type();
            t.set_data(at::empty(t.sizes(),
                                 at::TensorOptions().device(device).dtype(tdt)));
        }

        // Load the non-streamed params (embed_tokens.weight, norm.weight).
        std::size_t resident_bytes = 0, resident_count = 0;
        for (auto& kv : qwen->named_parameters(/*recurse=*/true)) {
            auto& dst = kv.value();
            if (!dst.defined() || dst.numel() == 0) continue;
            if (kv.key().rfind("layers.", 0) == 0) continue;  // streamed later

            const std::string file_key = "model." + kv.key();
            auto entry = bundle.text_encoder->get(file_key);
            if (!entry) {
                spdlog::warn("Qwen3: missing eager param {}", file_key);
                continue;
            }

            auto cpu = bundle.text_encoder->materialize(file_key);
            if (cpu.scalar_type() != dst.scalar_type()) {
                cpu = cpu.to(dst.scalar_type());
            }
            dst.data().copy_(cpu, /*non_blocking=*/true);
            resident_bytes += entry->bytes;
            ++resident_count;
        }
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            torch::cuda::synchronize(device.index());
        }
        auto t1 = std::chrono::steady_clock::now();
        spdlog::info("  [Qwen3] resident-load {}ms (params={}, MB={:.1f}); layers streamed on demand",
                     std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                     resident_count,
                     resident_bytes / (1024.0 * 1024.0));

        Qwen3StreamingSource src;
        src.file = bundle.text_encoder.get();
        src.prefetch_depth = dit_prefetch_depth;
        src.is_fp8_mixed = is_fp8_mixed;
        src.device = device;
        src.dtype = inference_dtype;
        qwen->set_streaming_source(std::move(src));

        qwen_loaded = true;
        // VRAMRegistry footprint = ACTUAL resident bytes + a streaming-peak
        // budget for the layers in flight. Without this the registry sees
        // Qwen3 as its full 14 GiB declared-bf16 footprint and evicts it
        // after every text_encode — forcing a ~6 s cold reload on every
        // gen even on a 16 GiB card with plenty of room. With the real
        // footprint (~1 GiB on fp8, ~1.4 GiB on bf16), Qwen3 stays
        // resident across gens and warm encodes drop back to ~0.5 s.
        std::size_t layer0_bytes = sum_file_bytes_with_prefix(
            *bundle.text_encoder, "model.layers.0.");
        // (prefetch_depth + 1) layers concurrent under the worst pipelining;
        // dit_prefetch_depth==0 means "auto, ≤ 6". Be defensive and assume 3.
        int conc = (dit_prefetch_depth > 0 ? dit_prefetch_depth : 2) + 1;
        std::size_t stream_peak = static_cast<std::size_t>(conc) * layer0_bytes;
        std::size_t total_bytes = resident_bytes + stream_peak;
        spdlog::info("  [Qwen3] registry footprint: resident={:.1f} MiB + stream_peak={:.1f} MiB ({} layers @ {:.1f} MiB) = {:.1f} MiB",
                     resident_bytes / (1024.0 * 1024.0),
                     stream_peak / (1024.0 * 1024.0),
                     conc,
                     layer0_bytes / (1024.0 * 1024.0),
                     total_bytes / (1024.0 * 1024.0));
        tok_qwen = register_zimage_bytes("qwen3", "zimage", total_bytes,
            [this, life = life_]{ std::lock_guard<std::mutex> lk(life->m); if (!life->alive) return; unload_qwen(); });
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
        dit = S3DiT();
        auto base_mapper = make_dit_key_mapper();
        auto mapper = [file_prefix, base_mapper](const std::string& name) -> std::optional<std::string> {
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
            for (auto& kv : dit->named_parameters(/*recurse=*/true)) {
                auto& t = kv.value();
                if (!t.defined() || t.numel() == 0) continue;
                if (zdit_is_streamable_param(kv.key())) continue;  // leave on CPU
                auto tdt = at::isFloatingType(t.scalar_type()) ? inference_dtype : t.scalar_type();
                t.set_data(at::empty(t.sizes(),
                                     at::TensorOptions().device(device).dtype(tdt)));
            }
        }
        // Mapper that skips streamable params entirely.
        auto filtered = [mapper](const std::string& name) -> std::optional<std::string> {
            if (zdit_is_streamable_param(name)) return std::nullopt;
            return mapper(name);
        };
        auto stats = load_state_dict(*dit, *bundle.primary, filtered, device, inference_dtype);
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            torch::cuda::synchronize(device.index());
        }
        auto t1 = std::chrono::steady_clock::now();
        spdlog::info("  [S3-DiT] resident-load {} ms (params={}, MB={:.1f}); blocks streamed on demand",
                     std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                     stats.params_loaded,
                     stats.bytes_copied / (1024.0 * 1024.0));

        DiTStreamingSource src;
        src.file = bundle.primary.get();
        src.mapper = mapper;   // shares the same prefix-aware mapper
        src.device = device;
        src.dtype = inference_dtype;
        src.prefetch_depth = dit_prefetch_depth;  // 0 = auto
        dit->set_streaming_source(std::move(src));

        dit_loaded = true;
        // Same problem as Qwen3 (see load_qwen): module_bytes(dit) reports
        // the full ~11.5 GiB bf16 footprint even though only the resident
        // part (~50 MiB) plus a couple streamed blocks live on the GPU at
        // any moment. Use the file's actual per-block bytes. The DiT has
        // three block groups (layers / context_refiner / noise_refiner);
        // pick the LARGEST per-block group so we never under-budget.
        const std::string dit_layer_key = file_prefix + "layers.0.";
        const std::string dit_ctx_key   = file_prefix + "context_refiner.0.";
        const std::string dit_noise_key = file_prefix + "noise_refiner.0.";
        std::size_t block_bytes = std::max({
            sum_file_bytes_with_prefix(*bundle.primary, dit_layer_key),
            sum_file_bytes_with_prefix(*bundle.primary, dit_ctx_key),
            sum_file_bytes_with_prefix(*bundle.primary, dit_noise_key),
        });
        int dit_conc = (dit_prefetch_depth > 0 ? dit_prefetch_depth : 2) + 1;
        std::size_t dit_stream_peak = static_cast<std::size_t>(dit_conc) * block_bytes;
        std::size_t dit_total_bytes =
            static_cast<std::size_t>(stats.bytes_copied) + dit_stream_peak;
        spdlog::info("  [S3-DiT] registry footprint: resident={:.1f} MiB + stream_peak={:.1f} MiB ({} blocks @ {:.1f} MiB max) = {:.1f} MiB",
                     stats.bytes_copied / (1024.0 * 1024.0),
                     dit_stream_peak / (1024.0 * 1024.0),
                     dit_conc,
                     block_bytes / (1024.0 * 1024.0),
                     dit_total_bytes / (1024.0 * 1024.0));
        tok_dit = register_zimage_bytes("s3_dit", "zimage", dit_total_bytes,
            [this, life = life_]{ std::lock_guard<std::mutex> lk(life->m); if (!life->alive) return; unload_dit(); });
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
            bundle.vae,   // src_pin (type-erased; lifetime only)
            [src = bundle.vae](FluxAutoencoderKL& m, torch::Device dev,
                               c10::ScalarType dt) {
                m = FluxAutoencoderKL();
                // No prefix — Flux VAE keys are bare `decoder.*` etc.
                auto mapper = [](const std::string& name)
                    -> std::optional<std::string> { return name; };
                load_with_mapper(m, *src, mapper, dev, dt, "Flux-VAE");
            },
            /*family=*/"zimage");
        vae        = loaded.model;
        tok_vae    = loaded.token;
        vae_loaded = true;
        return vae;
    }
};

ZImagePipeline::ZImagePipeline(torch::Device device,
                               c10::ScalarType inference_dtype,
                               const Qwen3Tokenizer& tokenizer)
    : impl_(std::make_unique<Impl>(device, inference_dtype, tokenizer)) {}

ZImagePipeline::~ZImagePipeline() = default;

void ZImagePipeline::set_bundle(Bundle bundle) {
    // Fast path: identical files (shared_ptr identity) → bundle unchanged,
    // keep loaded components warm. The dispatcher's worker_loop calls
    // set_bundle on EVERY job submission, even back-to-back gens against
    // the same checkpoint; without this check, every gen wipes Qwen3 /
    // DiT / VAE via unload_all() and pays a ~6 s cold-reload tax.
    // Stage-DAG workflows re-submit each stage as a fresh worker_loop
    // job, so the check fires once per stage too.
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
VRAMRegistry::Token ZImagePipeline::qwen_token() const { return impl_->tok_qwen; }

S3DiT&      ZImagePipeline::load_dit()         { return impl_->load_dit(); }
void        ZImagePipeline::unload_dit()       { impl_->unload_dit(); }
bool        ZImagePipeline::dit_loaded()  const { return impl_->dit_loaded; }
VRAMRegistry::Token ZImagePipeline::dit_token()  const { return impl_->tok_dit; }

FluxAutoencoderKL& ZImagePipeline::load_vae()  { return impl_->load_vae(); }
void               ZImagePipeline::unload_vae(){ impl_->unload_vae(); }
bool               ZImagePipeline::vae_loaded() const { return impl_->vae_loaded; }
VRAMRegistry::Token ZImagePipeline::vae_token() const { return impl_->tok_vae; }

// Two-tier eviction front-end for Z-Image. Mirrors
// ComponentManager::ensure_vram_for_stage — hard_active is the set of
// loaded components in `keep` (must NOT be evicted to run this stage);
// soft_active is the set of OTHER loaded Z-Image components (preferred-
// keep — the next stage probably needs them, but evictable as fallback
// once stale-tier entries can't satisfy the deficit).
VRAMReservation ZImagePipeline::ensure_vram_for_stage(std::size_t activation_bytes,
                                           const std::set<Component>& keep)
{
    auto* d = impl_.get();
    if (!d->device.is_cuda()) return {};
    auto* reg = vram_registry_for(d->device);
    if (!reg) return {};

    // For each Z-Image component in `keep` that's NOT currently loaded,
    // account for its bytes too — we'll need that headroom for the load
    // that's about to happen. Use the cached `expected_*_bytes` (resident
    // + streaming-peak), NOT the raw safetensors file_size: a fp8 DiT
    // file is ~6 GiB on disk but its real GPU footprint at inference is
    // ~1 GiB. Using file_size made ensure_vram think every cold load
    // would need 6+ GiB free → spurious evictions on every gen → next
    // gen had to cold-reload from scratch → infinite churn.
    std::size_t unloaded_keep_bytes = 0;
    auto bytes_if_unloaded = [&](Component c, bool is_loaded, std::size_t expected_bytes) {
        if (!keep.count(c)) return;
        if (is_loaded) return;
        unloaded_keep_bytes += expected_bytes;
    };
    bytes_if_unloaded(Component::Qwen3, d->qwen_loaded, d->expected_qwen_bytes);
    bytes_if_unloaded(Component::DiT,   d->dit_loaded,  d->expected_dit_bytes);
    bytes_if_unloaded(Component::VAE,   d->vae_loaded,  d->expected_vae_bytes);

    // Build hard/soft active sets from the live tokens.
    std::unordered_set<VRAMRegistry::Token> hard_active;
    std::unordered_set<VRAMRegistry::Token> soft_active;
    auto sort_into = [&](Component c, VRAMRegistry::Token t) {
        if (t == VRAMRegistry::kInvalidToken) return;
        if (keep.count(c)) hard_active.insert(t);
        else               soft_active.insert(t);
    };
    sort_into(Component::Qwen3, d->tok_qwen);
    sort_into(Component::DiT,   d->tok_dit);
    sort_into(Component::VAE,   d->tok_vae);

    auto keep_summary = [&]{
        std::string s;
        auto add = [&](const char* n, bool y){ if (y) { if (!s.empty()) s += ","; s += n; } };
        add("Qwen3", keep.count(Component::Qwen3));
        add("DiT",   keep.count(Component::DiT));
        add("VAE",   keep.count(Component::VAE));
        return s.empty() ? std::string("<none>") : s;
    }();

    // 256 MiB cuDNN workspace allowance — matches the SDXL path's constant.
    constexpr std::size_t kCudnnWs = 256ULL * 1024 * 1024;
    const std::size_t hold = activation_bytes + kCudnnWs;
    const std::size_t room = hold + unloaded_keep_bytes;
    spdlog::info("[{}] ensure_vram (zimage, ledger): keep={{{}}} hold={:.0f} MiB "
                 "[act={:.0f}+cudnn=256] room={:.0f} MiB [+unloaded-keep={:.0f}] "
                 "available={:.0f} MiB",
                 d->device.str(), keep_summary,
                 hold / (1024.0 * 1024.0),
                 activation_bytes / (1024.0 * 1024.0),
                 room / (1024.0 * 1024.0),
                 unloaded_keep_bytes / (1024.0 * 1024.0),
                 reg->available_bytes() / (1024.0 * 1024.0));

    return reg->reserve_activation(room, hold, hard_active, soft_active);
}

GeneratedImage ZImagePipeline::generate(const GenerateParams& req) {
    // The monolithic path: run every stage on this pipeline's GPU,
    // in sequence. The Stage scheduler can call the per-phase
    // slices below to spread the same work across multiple GPUs.
    auto text_hidden = stage_text_encode(req);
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
    auto text_hidden = qwen->encode_penultimate(input_ids);  // [1, T, 2560]
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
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
    const StagePeakMeter::Key dit_key{
        "zimage:dit_denoise", hash_shape({req.height, req.width})};
    VRAMReservation dit_hold;
    if (auto* reg = vram_registry_for(device)) {
        const std::size_t dit_act =
            vram_cost::resolve(reg->peaks(), dit_key, dit_seed, 0).transient_bytes;
        dit_hold = ensure_vram_for_stage(dit_act, {Component::DiT});
    }

    // ---- 3) Flow-match Euler sampling ----
    auto& dit = impl_->load_dit();
    // Install Z-Image LoRAs (if any) onto the streamer. Names come from req.loras
    // (LoraRequest) so they get logged sensibly. The dispatcher already filtered
    // resolved_loras down to zimage-arch entries.
    std::string lora_label;   // joined active LoRA names → APPLY_LORA timing row model field
    {
        std::vector<ZImageLora> dit_loras;
        dit_loras.reserve(req.resolved_loras.size());
        for (std::size_t i = 0; i < req.resolved_loras.size(); ++i) {
            ZImageLora L;
            L.file  = req.resolved_loras[i].first;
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
    auto denoise = [&](const torch::Tensor& xt_f32, float t_val, double sigma) {
        report_step(step_counter, progress_total);
        auto t_b = torch::tensor({t_val},
                                 torch::TensorOptions().dtype(torch::kFloat32).device(device));
        // Cast input to bf16 for the model, then cast output back to fp32
        // for the Euler step. Latents themselves stay in fp32 throughout.
        auto xt_bf16 = xt_f32.to(dtype);
        auto raw = dit->forward(xt_bf16, t_b, text_hidden);
        // Tongyi-MAI pipeline NEGATES the model output before the Euler step
        // (`noise_pred = -noise_pred`). The DiT is trained to predict the
        // opposite direction; without this flip the schedule moves AWAY from
        // clean and v_std grows step-over-step instead of converging.
        auto v = (-raw).to(torch::kFloat32);
        if (step_counter < 2 || step_counter == 7) {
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
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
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
        // Drain PyTorch's caching allocator BEFORE measuring free.
        // The DiT sample stage leaves multi-GiB activation blocks in
        // the caching pool that cudaMemGetInfo counts as "used" but
        // the next allocation would reuse them. Without the drain,
        // free shows ~1 GiB on the 5080 even though the actual
        // budget is 8+ GiB — that forced tiled VAE decode at every
        // resolution above 1152², and the FLUX-VAE tiled path
        // produces structured-noise output at those scales.
        {
            c10::cuda::CUDAGuard g(device);
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
        // Deterministic ledger free (budget − resident − reserved), NOT a
        // cudaMemGetInfo poll. The ledger never counts the caching pool as
        // used, so it reports the true ~8 GiB logical free directly — the
        // exact pollution the emptyCache above was working around for the old
        // poll. Fall back to a live read only if the ledger is unconfigured.
        std::size_t free_b = 0;
        if (auto* reg = vram_registry_for(device); reg && reg->available_bytes() != SIZE_MAX) {
            free_b = reg->available_bytes();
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
    const StagePeakMeter::Key vae_key{
        "zimage:vae_decode", hash_shape({tile_lat, Hl, Wl})};
    auto* reg = vram_registry_for(device);
    VRAMReservation vae_hold;
    if (reg) {
        const std::size_t vae_act = vram_cost::resolve(
            reg->peaks(), vae_key, vae_seed, impl_->expected_vae_bytes).transient_bytes;
        vae_hold = ensure_vram_for_stage(vae_act, {Component::VAE});
    }

    // Probe the decode peak (optional — only when a registry exists). The Flux
    // VAE accumulator is held to end-of-decode so the probe captures the peak.
    std::optional<StagePeakMeter::Probe> probe;
    if (reg) probe.emplace(reg->peaks(), vae_key);

    torch::Tensor img;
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
        torch::cuda::synchronize(device.index());
    }
    if (probe) probe->sample();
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
