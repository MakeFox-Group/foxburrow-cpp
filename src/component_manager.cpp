#include "foxburrow/component_manager.hpp"
#include "foxburrow/component_module_cache.hpp"   // §7.6.2 content-addressed CLIP reuse
#include "foxburrow/stage_bus.hpp"                // notify_component_load (loading <component> events)

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/pcie_topology.hpp"   // switch_of(gpu) for the ledger key
#include <mutex>

#include "foxburrow/dtype.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/oom_recovery.hpp"
#include "foxburrow/pipeline.hpp"   // baked_label
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/weights.hpp"

#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_set>

namespace foxburrow {

namespace {

void allocate_storage_on(torch::nn::Module& m,
                         torch::Device dev,
                         c10::ScalarType float_dtype)
{
    torch::NoGradGuard no_grad;
    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target_dtype = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target_dtype)));
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target_dtype = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target_dtype)));
    }
}

template <typename Module>
void load_module_from_weights(Module& m,
                              const Weights& weights,
                              torch::Device device,
                              c10::ScalarType dtype,
                              const char* name)
{
    auto t0 = std::chrono::steady_clock::now();
    allocate_storage_on(*m, device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    auto t1 = std::chrono::steady_clock::now();
    auto stats = weights.load_into(*m, device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    auto t2 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    spdlog::info("  [{}] alloc={}ms, load={}ms (params={} buffers={} MB={:.1f} missing={} mismatched={})",
                 name, ms(t0, t1), ms(t1, t2),
                 stats.params_loaded, stats.buffers_loaded,
                 stats.bytes_copied / (1024.0 * 1024.0),
                 stats.missing.size(), stats.shape_mismatches.size());
    if (!stats.missing.empty()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(5, stats.missing.size()); ++i) {
            spdlog::warn("    MISSING: {}", stats.missing[i]);
        }
        if (stats.missing.size() > 5) {
            spdlog::warn("    ... and {} more", stats.missing.size() - 5);
        }
    }
    if (!stats.shape_mismatches.empty()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(5, stats.shape_mismatches.size()); ++i) {
            spdlog::warn("    MISMATCH: {}", stats.shape_mismatches[i]);
        }
    }
}

constexpr ComponentKind kAllComponents[] = {
    ComponentKind::CLIP_L, ComponentKind::CLIP_G,
    ComponentKind::UNet,   ComponentKind::VAE,
};

const char* prefix_for(ComponentKind k) {
    switch (k) {
        case ComponentKind::CLIP_L: return "conditioner.embedders.0.transformer.text_model.";
        case ComponentKind::CLIP_G: return "conditioner.embedders.1.model.";
        case ComponentKind::UNet:   return "model.diffusion_model.";
        case ComponentKind::VAE:    return "first_stage_model.";
    }
    return "";
}

c10::ScalarType target_dtype_for(ComponentKind k, c10::ScalarType inference_dtype) {
    return (k == ComponentKind::VAE) ? c10::kFloat : inference_dtype;
}

std::size_t fallback_size(ComponentKind k) {
    switch (k) {
        case ComponentKind::CLIP_L: return ComponentSizes::clip_l_bytes;
        case ComponentKind::CLIP_G: return ComponentSizes::clip_g_bytes;
        case ComponentKind::UNet:   return ComponentSizes::unet_bytes;
        case ComponentKind::VAE:    return ComponentSizes::vae_bytes_fp32;
    }
    return 0;
}

[[maybe_unused]] const char* kind_subkind(ComponentKind k) {
    switch (k) {
        case ComponentKind::CLIP_L: return "clip_l";
        case ComponentKind::CLIP_G: return "clip_g";
        case ComponentKind::UNet:   return "unet";
        case ComponentKind::VAE:    return "vae";
    }
    return "?";
}

bool starts_with(const std::string& s, const char* prefix) {
    const auto n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

// Measure free VRAM on `device` (with guard so cross-thread callers land
// on the right card). Returns 0 if not CUDA or call failed.
std::size_t free_vram_on(torch::Device device) {
    if (!device.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

}  // namespace

ComponentManager::ComponentManager(torch::Device device,
                                   c10::ScalarType inference_dtype,
                                   VRAMRegistry* registry)
    : device_(device), inference_dtype_(inference_dtype), registry_(registry)
{
    // No-op: nothing loads until first get_*().
}

ComponentManager::~ComponentManager() {
    // Close the cross-thread eviction-hook use-after-free: flip alive=false
    // under the guard FIRST (this also blocks until any hook already running
    // on another thread finishes, since the hook holds life_->m for its whole
    // body). Released immediately so the no-op hooks invalidate_loaded()
    // triggers below can take the mutex without deadlock.
    { std::lock_guard<std::mutex> lk(life_->m); life_->alive = false; }
    // Best-effort: drop everything still resident so the registry doesn't
    // hold dangling unload-hooks pointing at us. registry_->unload() erases
    // each entry under the registry lock regardless of the (now no-op) hook;
    // the GPU modules are freed by member destruction.
    // NEVER let this throw. A destructor is implicitly noexcept, so an escaping
    // exception is std::terminate — and with NO active exception, which is the
    // case the terminate handler reports as "a throw out of a destructor". Worse,
    // if this dtor runs during unwinding of another error, the terminate replaces
    // that error's report with nothing. invalidate_loaded() calls registry
    // unloads and emptyCache, both of which throw on a sticky device.
    try {
        invalidate_loaded();
    } catch (const std::exception& e) {
        spdlog::error("~ComponentManager: invalidate_loaded threw (suppressed — a "
                      "destructor must not terminate the process): {}", e.what());
    } catch (...) {
        spdlog::error("~ComponentManager: invalidate_loaded threw a non-std exception "
                      "(suppressed)");
    }
}

void ComponentManager::set_sdxl_checkpoint(std::shared_ptr<const SDXLCheckpoint> ckpt) {
    if (sdxl_ckpt_ == ckpt) return;
    invalidate_loaded();
    sdxl_ckpt_ = std::move(ckpt);
    real_sizes_.fill(0);
    // Markers come straight off the typed checkpoint (the loader probed the
    // safetensors top-level keys once at construction; no file IO here).
    v_pred_detected_ = sdxl_ckpt_ && sdxl_ckpt_->v_pred;
    ztsnr_detected_  = sdxl_ckpt_ && sdxl_ckpt_->ztsnr;
    if (sdxl_ckpt_ && (v_pred_detected_ || ztsnr_detected_)) {
        spdlog::info("[{}] checkpoint markers ({}): v_pred={} ztsnr={}",
                     device_.str(), label_, v_pred_detected_, ztsnr_detected_);
    }
}

void ComponentManager::set_vae_override(std::shared_ptr<SafetensorsFile> vae) {
    if (vae_override_ == vae) return;
    // VAE residency is the VAECache's concern; we just record which file
    // should be served next time get_vae() is called. If a previous load
    // through this CM is still in the cache, it stays loaded — another CM
    // may still want it (multiple SDXL checkpoints can share an override
    // VAE file). The cache's LRU evictor handles cleanup.
    vae_override_ = std::move(vae);
    tok_vae_ = VRAMRegistry::kInvalidToken;
    real_sizes_[static_cast<std::size_t>(ComponentKind::VAE)] = 0;
}

void ComponentManager::set_label(std::string label) {
    label_ = std::move(label);
}

bool ComponentManager::any_component_pinned() {
    auto p = [this](VRAMRegistry::Token t) {
        return t != VRAMRegistry::kInvalidToken && registry_->is_pinned(t);
    };
    return p(tok_clip_l_) || p(tok_clip_g_) || p(tok_unet_)
        || p(tok_vae_)    || p(tok_lora_);
}

void ComponentManager::invalidate_loaded() {
    clear_loras_all();
    if (clip_l_loaded_) unload_clip_l();
    if (clip_g_loaded_) unload_clip_g();
    if (unet_loaded_)   unload_unet();
    if (tok_vae_ != VRAMRegistry::kInvalidToken) unload_vae();
    if (device_.is_cuda()) {
        c10::cuda::CUDAGuard guard(device_);
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
}

// Eviction-priority for the LoRA residency entry. Well below 1 so a LoRA
// always loses the keep-score tie to the checkpoint/UNet it decorates and
// is evicted first under pressure (EXPECTATIONS §3: LoRAs have a SHORTER
// effective lifetime because their per-byte reuse probability is low).
static constexpr double kLoraEvictPriority = 0.10;

void ComponentManager::clear_loras_all() {
    if (clip_l_loaded_) foxburrow::clear_loras(*clip_l_);
    if (clip_g_loaded_) foxburrow::clear_loras(*clip_g_);
    if (unet_loaded_)   foxburrow::clear_loras(*unet_);
    if (tok_lora_ != VRAMRegistry::kInvalidToken) {
        registry_->forget(tok_lora_);
        tok_lora_ = VRAMRegistry::kInvalidToken;
    }
    lora_slot_bytes_[0] = lora_slot_bytes_[1] = 0;
}

void ComponentManager::register_lora_residency(LoraSlot slot, std::size_t bytes) {
    lora_slot_bytes_[static_cast<int>(slot)] = bytes;   // REPLACE this slot
    const std::size_t total = lora_slot_bytes_[0] + lora_slot_bytes_[1];

    if (tok_lora_ != VRAMRegistry::kInvalidToken) {
        if (total == 0) {                    // nothing attached anywhere
            registry_->forget(tok_lora_);
            tok_lora_ = VRAMRegistry::kInvalidToken;
            return;
        }
        // RESIZE IN PLACE — never forget+re-register a live entry here.
        // ensure_vram_for_stage_adm pins the tok_lora_ it observes at
        // admission and transfers that exact token to the stage's
        // VRAMReservation, which unpins precisely that token on release.
        // Swapping in a fresh (unpinned) token afterwards would leave the
        // LoRA factors evictable for the whole denoise: an OOM inside the
        // forward runs recover_one_oom, which skips only pinned+active
        // entries, and this entry's evict_priority of 0.10 makes it the
        // lowest-scored thing on the card. Its unload hook calls
        // clear_loras() on the live modules, so the retry and every
        // remaining sampler step would silently run on a CLEAN UNet and the
        // job would report success with the LoRA missing from the output.
        if (registry_->set_bytes(tok_lora_, total)) return;
        tok_lora_ = VRAMRegistry::kInvalidToken;   // evicted under us → re-register
    }
    if (total == 0) return;   // nothing attached anywhere → no entry
    VRAMRegistry::Entry e;
    e.family         = "lora";
    e.subkind        = "at_output";
    e.label          = label_;     // the checkpoint these LoRAs decorate
    e.bytes          = total;
    e.loaded_at      = std::chrono::steady_clock::now();
    e.last_used      = e.loaded_at;
    e.access_count   = 1;          // non-zero so the score reflects evict_priority
    e.pinned         = false;
    e.evict_priority = kLoraEvictPriority;
    // On eviction the registry calls this; drop the at-output factors so the
    // decorated components revert to clean base (no reload — the weights were
    // never mutated). Clears the token so a later clear_loras_all is a no-op.
    e.unload = [this, life = life_]() -> bool {
        std::lock_guard<std::mutex> lk(life->m);
        if (!life->alive) return true;   // ComponentManager destroyed — no-op, not UAF
        if (clip_l_loaded_) foxburrow::clear_loras(*clip_l_);
        if (clip_g_loaded_) foxburrow::clear_loras(*clip_g_);
        if (unet_loaded_)   foxburrow::clear_loras(*unet_);
        tok_lora_ = VRAMRegistry::kInvalidToken;
        // Factors are gone from every component; a later apply starts fresh.
        lora_slot_bytes_[0] = lora_slot_bytes_[1] = 0;
        return true;
    };
    tok_lora_ = registry_->register_entry(std::move(e));
}

template <typename LoadFn, typename UnloadFn, typename ModuleSizeFn>
VRAMRegistry::Token ComponentManager::register_load(const char* subkind,
                                                    LoadFn&& load_fn,
                                                    UnloadFn&& unload_fn,
                                                    ModuleSizeFn&& module_size_fn)
{
    const auto before = allocated_bytes_on(device_);
    std::unordered_set<VRAMRegistry::Token> active;
    auto add = [&](VRAMRegistry::Token t) {
        if (t != VRAMRegistry::kInvalidToken) active.insert(t);
    };
    add(tok_clip_l_); add(tok_clip_g_); add(tok_unet_); add(tok_vae_);
    // tok_lora_ too: evicting the at-output factors while loading a sibling
    // component does not fail loudly — it strips the LoRA from modules the
    // caller still intends to run, yielding a successful job with the LoRA
    // silently missing. A tighter load budget is the better trade.
    add(tok_lora_);

    const auto t0_load = std::chrono::steady_clock::now();
    with_oom_recovery(device_, *registry_, active, [&]{
        load_fn();
        return 0;
    });
    if (device_.is_cuda()) {
        c10::cuda::CUDAGuard g(device_);
        torch::cuda::synchronize(device_.index());
    }

    const auto after = allocated_bytes_on(device_);
    // Two independent measurements:
    //   delta_bytes  — change in the caching allocator's per-process
    //                  allocated_bytes. EXACT for our process (no system-wide
    //                  cudaMemGetInfo race), and rises by exactly the tensor
    //                  footprint the load handed the module. Can under-report
    //                  only if the loader freed scratch back into the pool
    //                  before we read (caught by the floor below).
    //   module_bytes — distinct storage bytes of every param + buffer on this
    //                  device (resident_module_bytes). Exact weight floor.
    // Take the MAX so the entry's `bytes` is never below either.
    const std::size_t delta_bytes =
        (after > before) ? (after - before) : 0;
    const std::size_t module_bytes = module_size_fn();
    const std::size_t measured = std::max(delta_bytes, module_bytes);

    // §7.6.4 BANDWIDTH LEDGER FEED — the realized H2D load throughput is a real,
    // conservative sample of this GPU's upstream PCIe link (the load time folds in
    // disk/convert, so bytes/ms UNDER-states pure transfer → safe for the
    // worst-case lease_high quantile). Calibrate the per-switch ledger the broker's
    // reservation math reads from (replaces the seed once enough samples land).
    if (device_.is_cuda() && measured > 0) {
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0_load).count();
        if (load_ms > 0.5) {   // ignore sub-ms loads (timer noise dominates)
            const double bpms = static_cast<double>(measured) / load_ms;
            const int sw = PcieTopology::instance().switch_of(device_.index());
            broker_instance().add_switch_sample(sw, bpms, /*dirty=*/false);
        }
    }

    VRAMRegistry::Entry e;
    e.family  = "sdxl";
    e.subkind = subkind;
    e.label   = label_;
    e.bytes   = measured;
    // register_load now serves only the single-owner UNet — wrap the void unload_fn
    // to always report freed (Entry::unload returns bool since #1/#2).
    e.unload  = [h = std::move(unload_fn)]() -> bool { h(); return true; };
    // §7.6.2 stamp the UNet's content payload (computed once at checkpoint load,
    // stored on the cache-resident SDXLCheckpoint) so the scheduler's switch_cost can
    // detect it resident-by-content. A COPY — never re-hashed. register_load now serves
    // ONLY the UNet — CLIP-L/CLIP-G route through the content-addressed
    // ComponentModuleCache and the VAE through the VAECache, which stamp their own
    // payloads; so only the "unet" case is live here.
    if (sdxl_ckpt_ && std::string(subkind) == "unet")
        e.payload = sdxl_ckpt_->unet_payload;
    // BAKED variant: tag the residency with the stack-encoded label (so the
    // scheduler's residency bonus only rewards same-stack jobs) and a lower
    // evict priority (evicted before clean checkpoints — low reuse value).
    // Two sources: a host-bag baked SDXLCheckpoint (baked_lora_sig set, cpu path)
    // OR a GPU-RESIDENT in-place bake merged straight into unet_ (pending_bake_sig_,
    // gpu path — the CM binds the CLEAN checkpoint so baked_lora_sig is empty).
    if (std::string(subkind) == "unet" && !pending_bake_sig_.empty()) {
        e.label          = baked_label(label_, pending_bake_sig_);
        e.evict_priority = baked_evict_priority_;
    } else if (sdxl_ckpt_ && !sdxl_ckpt_->baked_lora_sig.empty()) {
        e.label          = baked_label(label_, sdxl_ckpt_->baked_lora_sig);
        e.evict_priority = baked_evict_priority_;
    }
    return registry_->register_entry(std::move(e));
}

namespace {
// §7.6.2 process-wide content-addressed CLIP caches: a byte-identical CLIP-L/CLIP-G
// across checkpoints resolves to ONE refcounted GPU copy (keyed by content payload),
// so a checkpoint switch reuses the stock encoders instead of re-loading them and
// the scheduler's cross-checkpoint residency credit reflects a real reuse. The UNet
// stays per-pipeline (its payload is unique — never shares). NOTE deviation from
// register_load: no with_oom_recovery wrapper here (mirrors VAECache — the placement
// reservation covers the load; a true OOM propagates to the caller's recovery).
ComponentModuleCache<CLIPLEncoder>& clip_l_cache() {
    static ComponentModuleCache<CLIPLEncoder> inst;
    return inst;
}
ComponentModuleCache<CLIPGEncoder>& clip_g_cache() {
    static ComponentModuleCache<CLIPGEncoder> inst;
    return inst;
}
}  // namespace

CLIPLEncoder& ComponentManager::get_clip_l() {
    if (!clip_l_loaded_) {
        if (!sdxl_ckpt_)
            throw std::runtime_error("ComponentManager::get_clip_l: no SDXLCheckpoint bound");
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading CLIP-L ({})", device_.str(), label_);
        ComponentLoadScope load_scope(StageKind::LOAD_CLIP_L, label_);
        std::string lbl = label_;
        double evp = 1.0;
        if (!sdxl_ckpt_->baked_lora_sig.empty()) {
            lbl = baked_label(label_, sdxl_ckpt_->baked_lora_sig);
            evp = baked_evict_priority_;
        }
        auto loaded = clip_l_cache().get(
            sdxl_ckpt_->clip_l_payload, device_, inference_dtype_, "clip_l",
            std::move(lbl), evp, sdxl_ckpt_,
            [this](CLIPLEncoder& m, torch::Device dev, c10::ScalarType dt) {
                load_module_from_weights(m, sdxl_ckpt_->clip_l, dev, dt, "CLIP-L");
            });
        clip_l_        = loaded.model;
        tok_clip_l_    = loaded.token;
        clip_l_loaded_ = true;
        if (spdlog::should_log(spdlog::level::info)) {
            // resident_module_bytes walks every parameter; it's needed here
            // ONLY for this log line, so skip the walk when info is off.
            // Byte-identical: pure logging-side read, no state touched.
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            spdlog::info("[{}] CLIP-L ({}) ready in {} ms ({:.1f} MiB, shared)",
                         device_.str(), label_, ms,
                         resident_module_bytes(*clip_l_, device_) / (1024.0 * 1024.0));
        }
    }
    if (tok_clip_l_) registry_->touch(tok_clip_l_);
    return clip_l_;
}

CLIPGEncoder& ComponentManager::get_clip_g() {
    if (!clip_g_loaded_) {
        if (!sdxl_ckpt_)
            throw std::runtime_error("ComponentManager::get_clip_g: no SDXLCheckpoint bound");
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading CLIP-G ({})", device_.str(), label_);
        ComponentLoadScope load_scope(StageKind::LOAD_CLIP_G, label_);
        std::string lbl = label_;
        double evp = 1.0;
        if (!sdxl_ckpt_->baked_lora_sig.empty()) {
            lbl = baked_label(label_, sdxl_ckpt_->baked_lora_sig);
            evp = baked_evict_priority_;
        }
        auto loaded = clip_g_cache().get(
            sdxl_ckpt_->clip_g_payload, device_, inference_dtype_, "clip_g",
            std::move(lbl), evp, sdxl_ckpt_,
            [this](CLIPGEncoder& m, torch::Device dev, c10::ScalarType dt) {
                load_module_from_weights(m, sdxl_ckpt_->clip_g, dev, dt, "CLIP-G");
            });
        clip_g_        = loaded.model;
        tok_clip_g_    = loaded.token;
        clip_g_loaded_ = true;
        if (spdlog::should_log(spdlog::level::info)) {
            // Skip the param walk unless info logging is on (see CLIP-L note).
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            spdlog::info("[{}] CLIP-G ({}) ready in {} ms ({:.1f} MiB, shared)",
                         device_.str(), label_, ms,
                         resident_module_bytes(*clip_g_, device_) / (1024.0 * 1024.0));
        }
    }
    if (tok_clip_g_) registry_->touch(tok_clip_g_);
    return clip_g_;
}

SDXLUNet& ComponentManager::get_unet() {
    // GPU-RESIDENT bake: if the stack pending for this request differs from what is currently merged into
    // the resident unet_ (a different LoRA set, or clean vs baked), the resident weights are dirty for this
    // job — drop them so the block below reloads the CLEAN UNet and re-bakes. A matching sig reuses the
    // resident baked UNet with NO reload and NO re-bake (the whole point of keeping it resident + tracked).
    if (unet_loaded_ && pending_bake_sig_ != unet_baked_sig_) {
        spdlog::info("[{}] UNet bake sig changed ('{}' -> '{}') — reloading clean + rebaking",
                     device_.str(), unet_baked_sig_, pending_bake_sig_);
        unload_unet();
    }
    if (!unet_loaded_) {
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading UNet ({})", device_.str(), label_);
        ComponentLoadScope load_scope(StageKind::LOAD_UNET, label_);
        unet_ = SDXLUNet();
        tok_unet_ = register_load("unet",
            [&]{
                if (!sdxl_ckpt_) {
                    throw std::runtime_error(
                        "ComponentManager::get_unet: no SDXLCheckpoint bound");
                }
                load_module_from_weights(unet_, sdxl_ckpt_->unet,
                                         device_, inference_dtype_, "UNet");
                // GPU-RESIDENT LoRA bake: merge the pending stack W+=Δ straight into the freshly-loaded
                // CLEAN UNet, on THIS card. No host Weights bag, no D2H/H2D round-trip — the baked UNet IS
                // the resident denoise module. register_load (this same frame) tags the entry with
                // baked_label(sig) + baked_evict_priority_ via pending_bake_sig_ (shorter lifespan).
                if (!pending_bake_stack_.empty()) {
                    // Ledger-honest, adaptive f32 staging budget: derive the bake's cache-flush threshold
                    // from the registry's HONEST available headroom (respecting bytes concurrent stages have
                    // reserved — never a raw cudaMemGetInfo poll that could race them), minus a safety
                    // margin, and cap it so the transient peak stays modest on big cards. It scales DOWN
                    // automatically on tight/shared cards (more frequent flushes — cheap) so the bake can't
                    // OOM regardless of card size or LoRA count (the per-module walk already keeps the stack
                    // itself off-VRAM). 0 → bake_module_inplace self-derives from cudaMemGetInfo.
                    const std::size_t kMargin = 512ull * 1024 * 1024;
                    const std::size_t kCap    = 2048ull * 1024 * 1024;
                    const std::size_t kFloor  = 128ull * 1024 * 1024;
                    // budget==0 is bake_module_inplace's "no ledger" sentinel (it self-derives a LARGE
                    // cudaMemGetInfo free/2). Reserve 0 STRICTLY for registry_ == nullptr — do NOT let a
                    // small honest availability collapse to it, or the TIGHTEST cards would get the LARGEST
                    // (≥1 GiB) staging (the inversion). With a ledger, always pass the honest headroom
                    // clamped to [kFloor, kCap], so tight cards flush more often with a small transient.
                    std::size_t budget = 0;
                    if (registry_) {
                        const std::size_t avail = registry_->available_bytes();
                        const std::size_t hdr = (avail > kMargin) ? (avail - kMargin) : (avail / 2);
                        budget = std::clamp<std::size_t>(hdr, kFloor, kCap);
                    }
                    const auto b0 = std::chrono::steady_clock::now();
                    const int n = foxburrow::bake_module_inplace(
                        *unet_, "lora_unet_", pending_bake_stack_, device_, budget);
                    const auto bms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - b0).count();
                    spdlog::info("[{}] resident-baked {} UNet module(s) from {} LoRA(s) in {} ms "
                                 "(staging budget {:.0f} MiB, sig={})",
                                 device_.str(), n, pending_bake_stack_.size(), bms,
                                 budget / (1024.0 * 1024.0), pending_bake_sig_);
                }
            },
            [this, life = life_]{
                std::lock_guard<std::mutex> lk(life->m);
                if (!life->alive) return;   // destroyed — no-op, not UAF
                if (unet_loaded_) {
                    spdlog::info("[{}] unloading UNet ({})", device_.str(), label_);
                    unet_ = SDXLUNet(nullptr);
                    unet_loaded_ = false;
                    unet_baked_sig_.clear();   // resident bake is gone with the module
                    tok_unet_ = VRAMRegistry::kInvalidToken;
                }
            },
            [this]{ return resident_module_bytes(*unet_, device_); });
        unet_baked_sig_ = pending_bake_sig_;   // record what is now merged into the resident unet_
        unet_loaded_ = true;
        if (spdlog::should_log(spdlog::level::info)) {
            // Skip the param walk unless info logging is on (see CLIP-L note).
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            spdlog::info("[{}] loaded UNet ({}) in {} ms ({:.1f} MiB)",
                         device_.str(), label_, ms,
                         resident_module_bytes(*unet_, device_) / (1024.0 * 1024.0));
        }
    }
    if (tok_unet_) registry_->touch(tok_unet_);
    return unet_;
}

AutoencoderKL ComponentManager::get_vae() {
    // Delegated to the global VAECache. Two flavors share the same cache:
    //   override → keyed by SafetensorsFile*, qualifier=""
    //   embedded → keyed by &SDXLCheckpoint::vae (Weights*), qualifier="embedded"
    // The cache handles VRAMRegistry registration + measurement; pinning
    // the source (SafetensorsFile or SDXLCheckpoint shared_ptr) is held in
    // the entry so the VAE stays valid even if the upstream cache evicts
    // the checkpoint while this VAE is still resident.
    LoadedVAE handle;
    if (vae_override_) {
        // Name the VAE timing rows by the forced VAE itself (not the checkpoint) — the gpu_runner
        // reads this via stage_model_or() for the VAE_DECODE/ENCODE compute rows.
        set_stage_model(vae_override_->path().stem().string());
        handle = global_vae_cache().get(
            vae_override_, "", device_, label_, vae_dtype_override_);
    } else if (sdxl_ckpt_ && sdxl_ckpt_->vae.has_value()) {
        handle = global_vae_cache().get_embedded(
            sdxl_ckpt_, device_, label_, vae_dtype_override_);
    } else {
        throw std::runtime_error(
            "ComponentManager::get_vae: no override VAE and no embedded VAE "
            "on the bound SDXLCheckpoint (checkpoint cached with "
            "want_embedded_vae=false; ad-hoc embedded reload NYI)");
    }
    tok_vae_ = handle.token;   // remember for ensure_vram_for_stage / OOM active
    return handle.model;
}

void ComponentManager::release_clip_handles() {
    // Handles only -- no cache drop. See the header for why.
    //
    // The MODULE reference is what has to go: it is the use_count() > 1 the
    // cache's unload hook trips on. Clearing the loaded flags forces the next
    // get_clip_*() to re-acquire (a cache hit while still resident).
    //
    // The TOKENS are deliberately kept. any_component_pinned() reads them to
    // decide whether the dispatcher may shed this pipeline, and a live stage's
    // reservation pins by token -- so zeroing them here would make a pipeline
    // with pinned components look unpinned for the rest of the stage. A stale
    // token is harmless: is_pinned() looks the entry up and returns false once
    // it is gone. The next load overwrites them.
    // Drop the at-output LoRA factors FIRST, while the modules are still
    // reachable. They were applied for the encode that just finished and are
    // not wanted again -- the next encode calls clear_loras and re-applies its
    // own set regardless, so this costs nothing.
    //
    // Doing it here is what keeps the two ledgers honest. The LoRA entry's
    // unload hook is guarded by clip_l_loaded_/clip_g_loaded_, which this
    // function clears; so once the handles are gone the hook can no longer
    // reach the factors (correctly -- the holders are null and calling through
    // them would crash), and it would zero lora_slot_bytes_ while ~125 MiB of
    // factors were still physically resident on the cached module. Admission
    // would not be fooled, since it reads physical truth rather than the
    // registry sum, but eviction targeting would be.
    if (clip_l_loaded_ && clip_l_) foxburrow::clear_loras(*clip_l_);
    if (clip_g_loaded_ && clip_g_) foxburrow::clear_loras(*clip_g_);
    // Zero the CLIP slot only. The UNet slot may still carry factors for a
    // denoise that has not run yet, and register_lora_residency forgets the
    // shared entry only when BOTH slots are empty.
    register_lora_residency(LoraSlot::Clip, 0);

    clip_l_        = CLIPLEncoder(nullptr);
    clip_g_        = CLIPGEncoder(nullptr);
    clip_l_loaded_ = false;
    clip_g_loaded_ = false;
}

void ComponentManager::unload_clip_l() {
    if (!clip_l_loaded_) return;
    // CLIP is content-shared (ComponentModuleCache). Release THIS pipeline's handle,
    // then ask the cache to drop the payload-keyed entry — its unload hook rechecks
    // use_count, so a copy another pipeline still holds stays resident; otherwise the
    // shared module frees. Do NOT registry_->unload the token directly (that would
    // evict the single entry other pipelines share).
    const ComponentPayloadHash p =
        sdxl_ckpt_ ? sdxl_ckpt_->clip_l_payload : ComponentPayloadHash{};
    clip_l_        = CLIPLEncoder(nullptr);
    clip_l_loaded_ = false;
    tok_clip_l_    = VRAMRegistry::kInvalidToken;
    if (p.valid()) clip_l_cache().drop(p, device_, inference_dtype_);
}
void ComponentManager::unload_clip_g() {
    if (!clip_g_loaded_) return;
    const ComponentPayloadHash p =
        sdxl_ckpt_ ? sdxl_ckpt_->clip_g_payload : ComponentPayloadHash{};
    clip_g_        = CLIPGEncoder(nullptr);
    clip_g_loaded_ = false;
    tok_clip_g_    = VRAMRegistry::kInvalidToken;
    if (p.valid()) clip_g_cache().drop(p, device_, inference_dtype_);
}
void ComponentManager::unload_unet() {
    if (unet_loaded_ && tok_unet_) {
        registry_->unload(tok_unet_);
    }
}
void ComponentManager::unload_vae() {
    // The CM's VAE is owned by the global VAECache. Ask it to drop the
    // entry — that releases the cache's ref so the module destructs,
    // freeing GPU memory. Identity matches the get/get_embedded keying:
    //   override → SafetensorsFile* + qualifier=""
    //   embedded → &SDXLCheckpoint::vae (Weights*) + qualifier="embedded"
    if (vae_override_) {
        global_vae_cache().drop(vae_override_.get(), "", device_);
    } else if (sdxl_ckpt_ && sdxl_ckpt_->vae.has_value()) {
        global_vae_cache().drop(&sdxl_ckpt_->vae.value(), "embedded", device_);
    }
    tok_vae_ = VRAMRegistry::kInvalidToken;
}

std::size_t ComponentManager::free_vram() const {
    return free_vram_on(device_);
}

// Free-function: walk a SafetensorsFile and sum tensor bytes for the
// component, applying target-dtype conversion. Shared by
// ComponentManager::real_size_for and stage-builder predictions.
std::size_t sdxl_component_bytes_on_device(
    const SafetensorsFile& file,
    ComponentKind kind,
    c10::ScalarType inference_dtype,
    bool vae_from_override)
{
    const char* prefix = vae_from_override ? "" : prefix_for(kind);
    const c10::ScalarType tgt = target_dtype_for(kind, inference_dtype);
    const std::size_t tgt_size = c10::elementSize(tgt);
    std::size_t total = 0;
    for (const auto& key : file.keys()) {
        if (*prefix && !starts_with(key, prefix)) continue;
        auto entry = file.get(key);
        if (!entry) continue;
        const bool is_fp = (entry->dtype == "F16" || entry->dtype == "F32" ||
                            entry->dtype == "BF16" || entry->dtype == "F64");
        const std::size_t elem = is_fp ? tgt_size : safetensors_dtype_size(entry->dtype);
        std::size_t numel = 1;
        for (int64_t d : entry->shape) numel *= static_cast<std::size_t>(d);
        total += numel * elem;
    }
    return total;
}

std::size_t ComponentManager::real_size_for(ComponentKind k) {
    auto& cached = real_sizes_[static_cast<int>(k)];
    if (cached > 0) return cached;

    // VAE override path keeps the safetensors-based estimator — a
    // standalone .safetensors file is still the source.
    if (k == ComponentKind::VAE && vae_override_) {
        const std::size_t total = sdxl_component_bytes_on_device(
            *vae_override_, k, inference_dtype_, /*vae_from_override=*/true);
        if (total == 0) return fallback_size(k);
        cached = total;
        return cached;
    }

    if (!sdxl_ckpt_) return fallback_size(k);

    std::size_t total = 0;
    switch (k) {
        case ComponentKind::CLIP_L: total = sdxl_ckpt_->clip_l.bytes(); break;
        case ComponentKind::CLIP_G: total = sdxl_ckpt_->clip_g.bytes(); break;
        case ComponentKind::UNet:   total = sdxl_ckpt_->unet.bytes();   break;
        case ComponentKind::VAE:
            total = sdxl_ckpt_->vae ? sdxl_ckpt_->vae->bytes() : 0;
            break;
    }
    if (total == 0) return fallback_size(k);
    cached = total;
    return cached;
}

AdmissionResult ComponentManager::ensure_vram_for_stage_adm(
    std::size_t activation_bytes, const std::set<ComponentKind>& keep,
    bool last_resort, unsigned defer_count)
{
    if (!device_.is_cuda()) return {AdmissionStatus::Admitted, {}, 0};

    // Re-sync a STALE tok_vae_ before anything below reads it. Unlike CLIP/UNet, this
    // ComponentManager holds NO strong ref to its VAE — get_vae() returns by value and the
    // global VAECache owns the module, shared N:1 across managers. So the cache's LRU can
    // evict this CM's VAE between stages while tok_vae_ still names the erased entry. Every
    // consumer below then reads that ghost as "resident": bytes_if_unloaded adds 0 reload
    // bytes, so the next decode/encode reserves NO room for the reload that get_vae() is
    // about to perform, and the ledger admits against space that isn't there — precisely the
    // OOM the deterministic ledger exists to prevent, left to the reactive backstop to catch.
    // (CLIP/UNet are immune: strong members keep use_count>1, and UNet additionally self-nulls
    // via its eviction hook.) Tokens are monotonic and never recycled, so a missing entry means
    // definitively gone. One re-sync here heals every downstream consumer consistently, and
    // mirrors the lazy validation bytes_of() already does against its snapshot.
    if (tok_vae_ != VRAMRegistry::kInvalidToken && registry_
        && !registry_->is_resident(tok_vae_)) {
        tok_vae_ = VRAMRegistry::kInvalidToken;
    }

    // Components in `keep` that are NOT YET LOADED need cleared room NOW —
    // they'll register as resident immediately after this returns. Already-
    // loaded keep components are tracked by the registry (resident_bytes_), so
    // the ledger's available_bytes() already accounts for them; don't add them.
    std::size_t unloaded_keep_bytes = 0;
    auto bytes_if_unloaded = [&](ComponentKind k, VRAMRegistry::Token t) {
        if (keep.count(k) == 0) return;
        if (t != VRAMRegistry::kInvalidToken) return;   // already resident
        unloaded_keep_bytes += real_size_for(k);
    };
    bytes_if_unloaded(ComponentKind::CLIP_L, tok_clip_l_);
    bytes_if_unloaded(ComponentKind::CLIP_G, tok_clip_g_);
    bytes_if_unloaded(ComponentKind::UNet,   tok_unet_);
    bytes_if_unloaded(ComponentKind::VAE,    tok_vae_);

    // Two-tier active sets for the registry's eviction:
    //   hard_active = LOADED keep components — never evict.
    //   soft_active = OTHER LOADED same-model components — evict only after
    //                 all stale (other-model) entries are exhausted.
    // Other models' components are neither set → evicted first.
    std::unordered_set<VRAMRegistry::Token> hard_active;
    std::unordered_set<VRAMRegistry::Token> soft_active;
    auto add_hard = [&](ComponentKind k, VRAMRegistry::Token t) {
        if (keep.count(k) && t != VRAMRegistry::kInvalidToken) hard_active.insert(t);
    };
    auto add_soft = [&](ComponentKind k, VRAMRegistry::Token t) {
        if (!keep.count(k) && t != VRAMRegistry::kInvalidToken) soft_active.insert(t);
    };
    add_hard(ComponentKind::CLIP_L, tok_clip_l_);
    add_hard(ComponentKind::CLIP_G, tok_clip_g_);
    add_hard(ComponentKind::UNet,   tok_unet_);
    add_hard(ComponentKind::VAE,    tok_vae_);
    add_soft(ComponentKind::CLIP_L, tok_clip_l_);
    add_soft(ComponentKind::CLIP_G, tok_clip_g_);
    add_soft(ComponentKind::UNet,   tok_unet_);
    add_soft(ComponentKind::VAE,    tok_vae_);

    std::string keep_summary;
    auto kn = [&](ComponentKind k, const char* name) {
        if (keep.count(k)) {
            if (!keep_summary.empty()) keep_summary += ",";
            keep_summary += name;
        }
    };
    kn(ComponentKind::CLIP_L, "CLIP_L");
    kn(ComponentKind::CLIP_G, "CLIP_G");
    kn(ComponentKind::UNet,   "UNet");
    kn(ComponentKind::VAE,    "VAE");
    if (keep_summary.empty()) keep_summary = "<none>";

    // hold = transient peak kept reserved for the stage (activations + cuDNN
    //        workspace). room = hold + components about to load.
    const std::size_t hold = activation_bytes + cudnn_workspace_bytes_;
    const std::size_t room = hold + unloaded_keep_bytes;

    spdlog::info("[{}] ensure_vram (ledger): model='{}' keep={{{}}} hold={:.0f} MiB "
                 "[act={:.0f}+cudnn={:.0f}] room={:.0f} MiB [+unloaded-keep={:.0f}] "
                 "available={:.0f} MiB",
                 device_.str(), label_, keep_summary,
                 hold / (1024.0 * 1024.0),
                 activation_bytes / (1024.0 * 1024.0),
                 cudnn_workspace_bytes_ / (1024.0 * 1024.0),
                 room / (1024.0 * 1024.0),
                 unloaded_keep_bytes / (1024.0 * 1024.0),
                 registry_->available_bytes() / (1024.0 * 1024.0));

    // audit HIGH #2: pin the in-use components (the keep set + the at-output LoRA)
    // BEFORE admission so a concurrent stage / OOM-recovery cannot evict them — and
    // fire the unload hook's clear_loras(*unet_) — while this stage is mid-forward.
    // The pins are released by the returned reservation's RAII (VRAMReservation::
    // release -> pin(false)) when the stage finishes; on a non-admit, immediately.
    // (UNet/LoRA tokens start unpinned + one task per GPU, so the boolean pin is balanced.)
    std::vector<VRAMRegistry::Token> stage_pins;
    for (auto t : hard_active) stage_pins.push_back(t);
    if (tok_lora_ != VRAMRegistry::kInvalidToken) stage_pins.push_back(tok_lora_);

    // Exception-safe pin window. admit_activation() runs a wide CUDA path (reserve_for → per-victim
    // unload hooks → CUDACachingAllocator::emptyCache / cudaMemGetInfo) that can raise a NON-OOM
    // c10::Error. If it throws, the boolean pins MUST be released — otherwise they leak FOREVER:
    // any_component_pinned() sticks true → the dispatcher's pipeline-shedding loop skips this
    // pipeline → its components stay use_count>1 → the module cache declines eviction → the card is
    // wedged holding an un-droppable stale model. Fleet-wide that idles GPUs (they sit at 0% util with
    // the wrong model resident) and only a daemon restart clears it — the "runs fine for a while, then
    // degrades" starvation. Boolean pins are idempotent, so releasing here can never double-release a
    // pin the reservation later owns on the (throw-free) Admitted path.
    //
    // The ACQUIRE loop is the first statement INSIDE the try, not above it: pin() constructs a
    // unique_lock<shared_mutex> whose lock() can itself throw std::system_error, and a throw
    // partway through the loop would otherwise strand every pin already set — leaking straight
    // into the same wedge this block exists to prevent. Idempotency makes the catch's blanket
    // release over all stage_pins correct even for the not-yet-pinned tail.
    // The pin window itself now lives in VRAMRegistry::admit_activation_pinned,
    // so all three families share one implementation of it. Z-Image and Flux2
    // previously had none at all.
    return registry_->admit_activation_pinned(room, hold, hard_active, soft_active,
                                              stage_pins, unloaded_keep_bytes,
                                              last_resort, defer_count);
}

VRAMReservation ComponentManager::ensure_vram_for_stage(
    std::size_t activation_bytes, const std::set<ComponentKind>& keep)
{
    // Legacy best-effort wrapper (last_resort=true ⇒ never Rejected/Deferred ⇒
    // byte-identical). The SDXL base/hires path uses this; Z-Image/Flux2 use the
    // _adm overload to act on reject/defer.
    return ensure_vram_for_stage_adm(activation_bytes, keep, /*last_resort=*/true,
                                     /*defer_count=*/0).reservation;
}

std::size_t ComponentManager::available_for_activations(
    const std::set<ComponentKind>& keep)
{
    if (!device_.is_cuda()) return SIZE_MAX;

    // Largest activation budget achievable if we evicted everything NOT in
    // `keep`. Deterministic from the ledger budget (= total − CUDA ctx −
    // safety margin), no cudaMemGetInfo poll: budget − cuDNN workspace −
    // bytes_of(keep). bytes_of(keep) is the registry-measured size if loaded,
    // else the header-derived real_size_for.
    const std::size_t budget = registry_->budget_bytes();
    if (budget == 0) return SIZE_MAX;   // ledger unconfigured → treat as unlimited

    std::size_t keep_bytes = 0;
    // Snapshot the registry ONCE: bytes_of is invoked up to 4× below and each
    // snapshot() takes a lock and deep-copies + scores every entry. We only read
    // `bytes` (constant across these calls within one ensure), so a single
    // snapshot is byte-identical to four.
    const auto reg_snap = registry_->snapshot();
    auto bytes_of = [&](ComponentKind k, VRAMRegistry::Token t) -> std::size_t {
        if (t != VRAMRegistry::kInvalidToken) {
            // Loaded — its measured bytes are in the registry entry.
            for (const auto& e : reg_snap) {
                if (e.token == t) return e.bytes;
            }
        }
        return real_size_for(k);
    };
    if (keep.count(ComponentKind::CLIP_L)) keep_bytes += bytes_of(ComponentKind::CLIP_L, tok_clip_l_);
    if (keep.count(ComponentKind::CLIP_G)) keep_bytes += bytes_of(ComponentKind::CLIP_G, tok_clip_g_);
    if (keep.count(ComponentKind::UNet))   keep_bytes += bytes_of(ComponentKind::UNet,   tok_unet_);
    if (keep.count(ComponentKind::VAE))    keep_bytes += bytes_of(ComponentKind::VAE,    tok_vae_);

    const std::size_t reserved = cudnn_workspace_bytes_ + keep_bytes;
    if (budget <= reserved) return 0;
    return budget - reserved;
}

}  // namespace foxburrow
