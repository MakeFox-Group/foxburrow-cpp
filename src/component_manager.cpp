#include "foxburrow/component_manager.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/oom_recovery.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/vae_cache.hpp"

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
void load_into(Module& m,
               SafetensorsFile& weights,
               const std::string& prefix,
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
    auto stats = load_state_dict_with_prefix(*m, weights, prefix, device, dtype);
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

// Sum the byte footprint of every defined parameter + buffer in `m`. Used
// as a measurement floor for register_load — exact for weights, doesn't
// count workspace.
template <typename ModuleHolder>
std::size_t module_total_bytes(const ModuleHolder& m) {
    if (!m) return 0;
    std::size_t total = 0;
    for (const auto& kv : m->named_parameters(/*recurse=*/true)) {
        if (kv.value().defined()) total += kv.value().nbytes();
    }
    for (const auto& kv : m->named_buffers(/*recurse=*/true)) {
        if (kv.value().defined()) total += kv.value().nbytes();
    }
    return total;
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
    // Best-effort: drop everything still resident so the registry doesn't
    // hold dangling unload-hooks pointing at us.
    invalidate_loaded();
}

void ComponentManager::set_checkpoint(std::shared_ptr<SafetensorsFile> ckpt) {
    if (weights_ == ckpt) return;
    invalidate_loaded();
    weights_ = std::move(ckpt);
    real_sizes_.fill(0);
    v_pred_detected_ = weights_ && weights_->get("v_pred").has_value();
    ztsnr_detected_  = weights_ && weights_->get("ztsnr").has_value();
    if (weights_ && (v_pred_detected_ || ztsnr_detected_)) {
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
}

void ComponentManager::register_lora_residency(std::size_t bytes) {
    // Replace any prior entry (a stale set was just cleared by the caller).
    if (tok_lora_ != VRAMRegistry::kInvalidToken) {
        registry_->forget(tok_lora_);
        tok_lora_ = VRAMRegistry::kInvalidToken;
    }
    if (bytes == 0) return;
    VRAMRegistry::Entry e;
    e.family         = "lora";
    e.subkind        = "at_output";
    e.label          = label_;     // the checkpoint these LoRAs decorate
    e.bytes          = bytes;
    e.loaded_at      = std::chrono::steady_clock::now();
    e.last_used      = e.loaded_at;
    e.access_count   = 1;          // non-zero so the score reflects evict_priority
    e.pinned         = false;
    e.evict_priority = kLoraEvictPriority;
    // On eviction the registry calls this; drop the at-output factors so the
    // decorated components revert to clean base (no reload — the weights were
    // never mutated). Clears the token so a later clear_loras_all is a no-op.
    e.unload = [this]{
        if (clip_l_loaded_) foxburrow::clear_loras(*clip_l_);
        if (clip_g_loaded_) foxburrow::clear_loras(*clip_g_);
        if (unet_loaded_)   foxburrow::clear_loras(*unet_);
        tok_lora_ = VRAMRegistry::kInvalidToken;
    };
    tok_lora_ = registry_->register_entry(std::move(e));
}

template <typename LoadFn, typename UnloadFn, typename ModuleSizeFn>
VRAMRegistry::Token ComponentManager::register_load(const char* subkind,
                                                    LoadFn&& load_fn,
                                                    UnloadFn&& unload_fn,
                                                    ModuleSizeFn&& module_size_fn)
{
    const auto before = free_vram_on(device_);
    std::unordered_set<VRAMRegistry::Token> active;
    auto add = [&](VRAMRegistry::Token t) {
        if (t != VRAMRegistry::kInvalidToken) active.insert(t);
    };
    add(tok_clip_l_); add(tok_clip_g_); add(tok_unet_); add(tok_vae_);

    with_oom_recovery(device_, *registry_, active, [&]{
        load_fn();
        return 0;
    });

    const auto after = free_vram_on(device_);
    // Two independent measurements:
    //   delta_bytes  — change in cudaMemGetInfo's free count. Captures the
    //                  full footprint INCLUDING any cuDNN workspace the
    //                  loader baked in. Can UNDER-report when concurrent
    //                  allocs from other threads happened during the load.
    //   module_bytes — sum of all parameter + buffer tensor sizes. Exact
    //                  measurement of the weights resident — but doesn't
    //                  count workspace or extra cuDNN scratch.
    // We take the MAX so the entry's `bytes` is never below either floor.
    const std::size_t delta_bytes =
        (before > after) ? (before - after) : 0;
    const std::size_t module_bytes = module_size_fn();
    const std::size_t measured = std::max(delta_bytes, module_bytes);

    VRAMRegistry::Entry e;
    e.family  = "sdxl";
    e.subkind = subkind;
    e.label   = label_;
    e.bytes   = measured;
    e.unload  = std::move(unload_fn);
    return registry_->register_entry(std::move(e));
}

CLIPLEncoder& ComponentManager::get_clip_l() {
    if (!clip_l_loaded_) {
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading CLIP-L ({})", device_.str(), label_);
        clip_l_ = CLIPLEncoder();
        tok_clip_l_ = register_load("clip_l",
            [&]{
                load_into(clip_l_, *weights_,
                          "conditioner.embedders.0.transformer.text_model.",
                          device_, inference_dtype_, "CLIP-L");
            },
            [this]{
                if (clip_l_loaded_) {
                    spdlog::info("[{}] unloading CLIP-L ({})", device_.str(), label_);
                    clip_l_ = CLIPLEncoder(nullptr);
                    clip_l_loaded_ = false;
                    tok_clip_l_ = VRAMRegistry::kInvalidToken;
                }
            },
            [this]{ return module_total_bytes(clip_l_); });
        clip_l_loaded_ = true;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[{}] loaded CLIP-L ({}) in {} ms ({:.1f} MiB)",
                     device_.str(), label_, ms,
                     module_total_bytes(clip_l_) / (1024.0 * 1024.0));
    }
    if (tok_clip_l_) registry_->touch(tok_clip_l_);
    return clip_l_;
}

CLIPGEncoder& ComponentManager::get_clip_g() {
    if (!clip_g_loaded_) {
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading CLIP-G ({})", device_.str(), label_);
        clip_g_ = CLIPGEncoder();
        tok_clip_g_ = register_load("clip_g",
            [&]{
                load_into(clip_g_, *weights_,
                          "conditioner.embedders.1.model.",
                          device_, inference_dtype_, "CLIP-G");
            },
            [this]{
                if (clip_g_loaded_) {
                    spdlog::info("[{}] unloading CLIP-G ({})", device_.str(), label_);
                    clip_g_ = CLIPGEncoder(nullptr);
                    clip_g_loaded_ = false;
                    tok_clip_g_ = VRAMRegistry::kInvalidToken;
                }
            },
            [this]{ return module_total_bytes(clip_g_); });
        clip_g_loaded_ = true;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[{}] loaded CLIP-G ({}) in {} ms ({:.1f} MiB)",
                     device_.str(), label_, ms,
                     module_total_bytes(clip_g_) / (1024.0 * 1024.0));
    }
    if (tok_clip_g_) registry_->touch(tok_clip_g_);
    return clip_g_;
}

SDXLUNet& ComponentManager::get_unet() {
    if (!unet_loaded_) {
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading UNet ({})", device_.str(), label_);
        unet_ = SDXLUNet();
        tok_unet_ = register_load("unet",
            [&]{
                load_into(unet_, *weights_,
                          "model.diffusion_model.",
                          device_, inference_dtype_, "UNet");
            },
            [this]{
                if (unet_loaded_) {
                    spdlog::info("[{}] unloading UNet ({})", device_.str(), label_);
                    unet_ = SDXLUNet(nullptr);
                    unet_loaded_ = false;
                    tok_unet_ = VRAMRegistry::kInvalidToken;
                }
            },
            [this]{ return module_total_bytes(unet_); });
        unet_loaded_ = true;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[{}] loaded UNet ({}) in {} ms ({:.1f} MiB)",
                     device_.str(), label_, ms,
                     module_total_bytes(unet_) / (1024.0 * 1024.0));
    }
    if (tok_unet_) registry_->touch(tok_unet_);
    return unet_;
}

AutoencoderKL ComponentManager::get_vae() {
    // Delegated to the global VAECache. The cache is keyed by
    // (file, prefix, device) so multiple checkpoints sharing the same
    // override VAE only load it once per device. The cache also handles
    // VRAMRegistry registration + measurement.
    const bool from_override = static_cast<bool>(vae_override_);
    auto handle = global_vae_cache().get(
        from_override ? vae_override_ : weights_,
        from_override ? "" : "first_stage_model.",
        device_,
        /*label=*/ label_,
        vae_dtype_override_);
    tok_vae_ = handle.token;   // remember for ensure_vram_for_stage / OOM active
    return handle.model;
}

void ComponentManager::unload_clip_l() {
    if (clip_l_loaded_ && tok_clip_l_) {
        // Registry unload calls our hook which clears clip_l_loaded_ + token.
        registry_->unload(tok_clip_l_);
    }
}
void ComponentManager::unload_clip_g() {
    if (clip_g_loaded_ && tok_clip_g_) {
        registry_->unload(tok_clip_g_);
    }
}
void ComponentManager::unload_unet() {
    if (unet_loaded_ && tok_unet_) {
        registry_->unload(tok_unet_);
    }
}
void ComponentManager::unload_vae() {
    // The CM's VAE is owned by the global VAECache. Ask it to drop the
    // (file, prefix, device) entry — that releases the cache's ref so the
    // module destructs, freeing GPU memory.
    auto file = vae_override_ ? vae_override_ : weights_;
    const std::string prefix = vae_override_ ? "" : "first_stage_model.";
    if (file) global_vae_cache().drop(file.get(), prefix, device_);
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
    if (!weights_) return fallback_size(k);

    const bool vae_from_override = (k == ComponentKind::VAE) && vae_override_;
    const SafetensorsFile& source = vae_from_override ? *vae_override_ : *weights_;
    const std::size_t total = sdxl_component_bytes_on_device(
        source, k, inference_dtype_, vae_from_override);
    if (total == 0) return fallback_size(k);
    cached = total;
    return cached;
}

VRAMReservation ComponentManager::ensure_vram_for_stage(
    std::size_t activation_bytes, const std::set<ComponentKind>& keep)
{
    if (!device_.is_cuda()) return {};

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

    return registry_->reserve_activation(room, hold, hard_active, soft_active);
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
    auto bytes_of = [&](ComponentKind k, VRAMRegistry::Token t) -> std::size_t {
        if (t != VRAMRegistry::kInvalidToken) {
            // Loaded — its measured bytes are in the registry entry.
            for (const auto& e : registry_->snapshot()) {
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
