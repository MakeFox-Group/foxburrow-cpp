#pragma once

#include <memory>
#include <mutex>

#include "foxburrow/model_base.hpp"   // LoraScope — shared-copy access guard
#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vram_ledger.hpp"   // VRAMReservation / AdmissionResult / Token

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>

namespace foxburrow {

class Gpu;

enum class ComponentKind { CLIP_L, CLIP_G, UNet, VAE };

inline constexpr int kComponentCount = 4;

// Fallback param-byte estimates used by the predictor when the safetensors
// index hasn't been scanned yet (or for tests). The PRIMARY source of truth
// is SdxlComponentOwner::real_size_for(), which sums the actual safetensors
// entries under each component's prefix scaled by the GPU-side dtype.
struct ComponentSizes {
    static constexpr std::size_t clip_l_bytes    = 250ULL * 1024 * 1024;
    static constexpr std::size_t clip_g_bytes    = 1400ULL * 1024 * 1024;
    static constexpr std::size_t unet_bytes      = 5100ULL * 1024 * 1024;
    static constexpr std::size_t vae_bytes_fp32  = 340ULL * 1024 * 1024;
};

class SafetensorsFile;

// Walk a SafetensorsFile and sum bytes of every tensor whose key
// matches the prefix corresponding to `kind`, with target-dtype
// conversion applied (floats convert to inference_dtype; the VAE
// is always fp32). Returns 0 if nothing matches. Mirrors the logic
// inside SdxlComponentOwner::real_size_for but as a free function so
// stage builders can predict per-component VRAM at graph-build
// time without instantiating a SdxlComponentOwner.
//
// `vae_from_override`: when querying the VAE component, set true to
// indicate the file is a standalone VAE override (no prefix) rather
// than an embedded VAE inside a full SDXL checkpoint
// (`first_stage_model.` prefix).
std::size_t sdxl_component_bytes_on_device(
    const SafetensorsFile& file,
    ComponentKind kind,
    c10::ScalarType inference_dtype,
    bool vae_from_override = false);

// Per-GPU manager of one SDXL checkpoint's four components (CLIP-L, CLIP-G,
// UNet, VAE). Multiple ComponentManagers can co-exist on the same device —
// the Worker holds a map keyed by checkpoint name so different checkpoints'
// components can co-reside in VRAM when memory allows. All eviction is
// delegated to the per-device GpuLedger.
//
// Threading: one SdxlComponentOwner is touched only by its owning worker
// thread for the lifecycle methods (set_checkpoint, get_*, unload_*). The
// GpuLedger coordinates cross-checkpoint and cross-cache eviction; its
// unload hooks may invoke unload_* on this manager from the registry's
// thread of choice. Those hooks acquire no locks of their own — they
// simply drop the torch::nn module to release VRAM.
class SdxlComponentOwner {
public:
    // No ledger argument: the card owns residency and card() resolves it.
    SdxlComponentOwner(torch::Device device,
                     c10::ScalarType inference_dtype);

    SdxlComponentOwner(const SdxlComponentOwner&) = delete;
    SdxlComponentOwner& operator=(const SdxlComponentOwner&) = delete;

    ~SdxlComponentOwner();

    // Bind to a (different) checkpoint. Loaded components for the previous
    // checkpoint are unloaded — they belonged to that file and would be
    // semantically wrong to keep with new weights. (Multi-checkpoint co-
    // residence is achieved by the Worker holding MULTIPLE SdxlComponentOwner
    // instances, one per checkpoint; not by one CM holding multiple.)
    //
    // SDXLCheckpoint is the typed, post-load, file-detached form: the four
    // component Weights bags (UNet, CLIP-L, CLIP-G, optional embedded VAE)
    // are already materialised in pageable host RAM at the target dtype.
    // The original .safetensors file is closed before the cache publishes
    // the object, so binding incurs no disk IO. const enforces
    // write-once-read-many semantics — multiple GPU worker threads load
    // into different devices in parallel with zero lock contention.
    void set_sdxl_checkpoint(std::shared_ptr<const SDXLCheckpoint> ckpt);
    std::shared_ptr<const SDXLCheckpoint> current_sdxl_checkpoint() const { return sdxl_ckpt_; }

    // Bind an override VAE file. When non-null, get_vae() loads weights from
    // this file with empty prefix instead of the checkpoint's
    // `first_stage_model.*` keys. Setting to nullptr reverts to embedded.
    void set_vae_override(std::shared_ptr<SafetensorsFile> vae);
    std::shared_ptr<SafetensorsFile> current_vae_override() const { return vae_override_; }

    // Per-request VAE compute-dtype override. nullopt → use the
    // VAECache's configured default (fp16 standalone / bf16 embedded).
    // Set by the SDXL pipeline from the request's `vae_dtype` API param.
    void set_vae_dtype_override(std::optional<c10::ScalarType> dt) { vae_dtype_override_ = dt; }
    std::optional<c10::ScalarType> vae_dtype_override() const { return vae_dtype_override_; }

    // Force-destroy all loaded components (used on shutdown).
    void invalidate_loaded();

    // Construct + load on first call; return the live module on subsequent
    // calls. Bumps the registry's last-used timestamp on every call.
    // CLIP/UNet are owned per-checkpoint by this CM. VAE goes through the
    // global VAECache (one (file, prefix, device) entry shared across
    // checkpoints), so get_vae() returns a value-typed handle — its
    // underlying impl is reference-counted internally.
    CLIPLEncoder&  get_clip_l();
    CLIPGEncoder&  get_clip_g();
    SDXLUNet&      get_unet();

    // The UNet SLOT, without loading anything. The holder is null until a
    // get_unet() fills it, and get_unet() fills it IN PLACE — which is what lets
    // a caller bind `auto& unet = mgr.unet_slot();` once and have every later
    // (re)load be visible through that same reference.
    //
    // For callers that must bind the reference before knowing whether they will
    // need the weights. The hires VAE-encode-only phase is the case: it runs in
    // resume mode, never enters the base sampler, and never dereferences the
    // UNet — but it used to call get_unet() anyway, loading ~5 GiB it did not use
    // and then holding a handle that made every later eviction on that card
    // DECLINE, on a stage the scheduler had placed as a ~0.5 GiB VAE job.
    SDXLUNet&      unet_slot() noexcept { return unet_; }

    // ── GPU-split safety for at-output LoRA ──────────────────────────────
    //
    // The resident UNet is a SHARED content-keyed master: every lane on this
    // card gets the same module. apply_lora() writes factors INTO it, so with
    // parallel_stages > 1 two lanes running different stacks would overwrite
    // each other -- silently, producing an image rendered with the wrong LoRA.
    //
    // A mutating caller holds the exclusive guard across the ENTIRE
    // apply -> forward -> clear window (not just the apply, or the other lane
    // reads half-applied weights mid-forward). A caller with no factors takes
    // the shared guard, so the common no-LoRA path still runs lanes in
    // parallel; LoRA is the rare case.
    //
    // Both modes are uncontended at parallel_stages = 1, so this costs nothing
    // on the configuration prod actually runs today.
    //
    // Held for the WHOLE denoise, not just the apply: the factors stay in the
    // weights until clear_loras, so a lock released after apply() would let the
    // other lane read mutated weights mid-forward.
    // Scoped access to the shared UNet copy for a request wanting `want_sig`
    // (canonical_stack_sig of its at-output stack; "" = clean). Identical
    // stacks share and run in PARALLEL; only a stack change serialises.
    //
    // `apply_fn` is called under the exclusive lock when the copy carries a
    // different stack: it must clear and re-apply, exactly as the inline code
    // did. Passing an empty want_sig with a no-op apply_fn is the clean case.
    [[nodiscard]] LoraScope access_unet(const std::string& want_sig);

    // Same for the text encoders. These matter MORE than the UNet, not less:
    // CLIP LoRA is always at-output (there is no CLIP equivalent of the UNet's
    // GPU-resident bake keyed master), so it mutates a shared copy on the
    // GPU-bake path AND the pure at-output path -- i.e. on most LoRA jobs.
    // The CPU-bake path clears resolved_loras, so it mutates nothing and needs
    // no exclusion at all.
    [[nodiscard]] LoraScope access_clip_l(const std::string& want_sig);
    [[nodiscard]] LoraScope access_clip_g(const std::string& want_sig);
    AutoencoderKL  get_vae();

    // Destroy the module (releases VRAM). Idempotent. Unregisters from the
    // GpuLedger. Also called by the registry's eviction hook.
    // Drop THIS manager's handles on the text encoders WITHOUT asking the cache
    // to drop the modules. The distinction is the whole fix.
    //
    // encode_prompts_only() deliberately does not unload CLIP after encoding --
    // "models stay loaded until something else needs the space", and the next
    // stage's ensure_vram_for_stage is supposed to evict them lazily if and only
    // if there is a deficit. That policy is right and it never worked: this
    // manager kept a strong member, so ComponentModuleCache's unload hook saw
    // use_count() > 1 and DECLINED every time. Measured in production: 113
    // declines, 100 % the clip_l+clip_g pair, each producing a placement DEFER
    // whose deficit was ~exactly the 1567 MiB it had just been refused.
    //
    // Releasing the handle leaves the module resident (the cache still holds it,
    // so the next encode is a hit) but makes it genuinely EVICTABLE, which is
    // what the lazy-eviction policy assumed all along. In-flight safety is
    // unaffected: hold_pin on the live VRAMReservation is what protects a
    // component during a forward, and that is the correct guard.
    void release_clip_handles();

    // Drop THIS manager's strong handle on the UNet without asking the store to
    // drop the module: it stays resident (next use is a hit) but becomes
    // genuinely evictable. Mandatory now that the UNet is a content-addressed
    // master -- its unload hook DECLINES while any holder remains, so a handle
    // kept between stages is the un-evictable-CLIP bug again at 5 GiB. The
    // in-forward guard is hold_pin on the live reservation, which is the correct
    // one; an idle strong member is a pure false positive.
    void release_unet_handle();

    void unload_clip_l();
    void unload_clip_g();
    void unload_unet();
    void unload_vae();

    // ---- At-output LoRA residency (EXPECTATIONS §3) -----------------------
    // LoRAs are applied at-output (foxburrow::apply_lora pushes low-rank
    // factors onto each LinearImpl) so the base weights stay pristine. The
    // factors are tracked as ONE separate GpuLedger entry (family="lora")
    // with a shorter-TTL evict_priority, so under pressure they are evicted
    // before the checkpoint/UNet they decorate, and switching LoRA sets needs
    // no checkpoint reload.

    // Drop all at-output LoRA factors from the loaded components and release
    // the LoRA residency entry. Call before applying a new (or empty) set.
    void clear_loras_all();

    // Which group of components a batch of at-output factors was applied to.
    // The pipeline always clears and re-applies a whole group at once (both
    // CLIP encoders together; the UNet on its own), so a group is the unit
    // that can be independently replaced.
    enum class LoraSlot { Clip = 0, Unet = 1 };

    // Record that `bytes` of at-output factors are now attached to `slot`,
    // REPLACING whatever that slot held before, and re-register the LoRA
    // residency entry at the new total across slots.
    //
    // Per-slot replacement (not a running sum) is what makes this correct:
    // callers drop the old factors with foxburrow::clear_loras() on the
    // modules directly, which cannot reset any counter held here, so summing
    // would re-add the same stack on every job — measured growing 55 -> 110 ->
    // 165 -> 220 MiB across four identical jobs. Slots are still needed
    // because CLIP and UNet are applied at different points in a job, so one
    // must not clobber the other. Pass bytes==0 to empty a slot; when every
    // slot is empty the entry is released. Slots also reset in
    // clear_loras_all() and when the registry evicts the entry.
    // Record what this slot's at-output factors cost on-device, and keep the
    // ledger entry sized at the sum across slots.
    //
    // `hold` is the CALLER'S LIVE STAGE RESERVATION, and passing it is what makes
    // a first-time registration safe: admission pins the tok_lora_ it can see,
    // but on a stage's first apply the token does not exist yet, so the entry was
    // minted unpinned and — at evict_priority 0.10, the lowest score on the card
    // — was the first thing evicted, mid-forward, silently stripping the factors.
    // With a reservation the entry is born pinned and that pin is released with
    // the reservation. Pass nullptr only where no stage reservation is in scope.
    void register_lora_residency(LoraSlot slot, std::size_t bytes,
                                 VRAMReservation* hold = nullptr);

    // Return free VRAM in bytes (or SIZE_MAX for CPU).
    std::size_t free_vram() const;

    // Pre-stage hook: reserve room for this stage's transient peak against the
    // registry's DETERMINISTIC ledger (budget − resident − reserved), evicting
    // the lowest-scored non-active non-pinned entries as needed. KEEPS the
    // components in `keep` resident plus any already-loaded component active in
    // another stage. No cudaMemGetInfo poll — the math is exact and race-free.
    //
    // Returns an RAII VRAMReservation that holds the transient activation +
    // cuDNN-workspace bytes in the ledger for the stage's duration. The CALLER
    // MUST keep it alive across the forward (e.g. `auto resv = ...;`) so a
    // concurrent stage on this device sees the in-flight peak. Discarding it
    // immediately reopens the over-subscription race this design closes.
    [[nodiscard]] VRAMReservation ensure_vram_for_stage(
        std::size_t activation_bytes, const std::set<ComponentKind>& keep);

    // Reject/defer-aware admission (Honest-Floor). Returns AdmissionResult:
    // Rejected (structural — won't fit even idle; caller throws AdmissionRejected
    // to reroute the job), Deferred (transient — caller falls back to best-effort
    // since a mid-run stage can't re-queue), or Admitted. own_weights is derived
    // from the unloaded keep components. ensure_vram_for_stage above is the
    // last_resort=true wrapper of this.
    [[nodiscard]] AdmissionResult ensure_vram_for_stage_adm(
        std::size_t activation_bytes, const std::set<ComponentKind>& keep,
        bool last_resort = false, unsigned defer_count = 0);

    // Bytes available for activations IF only the components in `keep` were
    // resident on this device. Used by the pipeline to decide whether a
    // "keep UNet through VAE" strategy is feasible.
    std::size_t available_for_activations(const std::set<ComponentKind>& keep);

    // Real bytes a component would occupy on this GPU under the bound
    // checkpoint. Cached per checkpoint; uses safetensors index.
    std::size_t real_size_for(ComponentKind k);

    torch::Device device() const { return device_; }
    c10::ScalarType inference_dtype() const { return inference_dtype_; }
    // The physical card this manager runs on. There is no registry() accessor:
    // admission, eviction, the OOM ladder and the peak meter all live on Gpu,
    // so nothing outside needs the ledger object. (Gpu is fwd-declared --
    // including gpu.hpp here would cycle back through vram_registry.hpp.)
    Gpu& card() const;

    bool has_clip_l() const { return clip_l_loaded_; }
    bool has_clip_g() const { return clip_g_loaded_; }
    bool has_unet()   const { return unet_loaded_; }
    // VAE residency is tracked by the global VAECache + GpuLedger, not
    // by this CM. has_vae() reflects whether we've SEEN a load through
    // this CM (i.e. tok_vae_ was last assigned to a still-valid token).
    bool has_vae()    const { return tok_vae_ != ledger::kInvalidToken; }

    bool detected_v_prediction() const { return v_pred_detected_; }
    bool detected_ztsnr() const { return ztsnr_detected_; }

    void set_cudnn_workspace_bytes(std::size_t bytes) { cudnn_workspace_bytes_ = bytes; }
    std::size_t cudnn_workspace_bytes() const { return cudnn_workspace_bytes_; }

    // Per-component GpuLedger tokens — exposed so callers can build the
    // "active" set for OOM-recovery / ensure_vram_for_stage. 0 means
    // "component not loaded / not registered".
    ledger::Token token_clip_l() const { return tok_clip_l_; }
    ledger::Token token_clip_g() const { return tok_clip_g_; }
    ledger::Token token_unet()   const { return tok_unet_; }
    ledger::Token token_vae()    const { return tok_vae_; }
    // The at-output LoRA factor entry. Include this in the `active` set of any
    // with_oom_recovery around a forward that depends on the factors: OOM
    // recovery skips only pinned+active entries, and this entry's low
    // evict_priority (0.10) makes it the first victim otherwise. Evicting it
    // strips the factors from the live modules, so the retry would complete
    // successfully with the LoRA silently absent from the output.
    ledger::Token token_lora()   const { return tok_lora_; }

    // True if any of this manager's loaded components is currently pinned (an
    // in-flight stage holds it). Lets the dispatcher decide whether an idle
    // pipeline can be shed — dropping it releases the component strong-refs so
    // they fall to use_count==1 (warm in the content caches, but now evictable).
    bool any_component_pinned();

    // Set the human-readable label registered alongside each component (the
    // checkpoint short-name, e.g. "xavier_v10"). Used by /vram + /gpus.
    void set_label(std::string label);
    const std::string& label() const { return label_; }

    // Evict priority applied to this CM's resident components when the bound
    // checkpoint is a BAKED LoRA variant (lower = evicted first; clean = 1.0).
    // Single-user/single-prompt baked variants are low reuse value. Set from
    // caches.sdxl_baked_evict_priority by the dispatcher.
    void set_baked_evict_priority(double p) { baked_evict_priority_ = p; }

    // GPU-RESIDENT bake: stage the LoRA `stack` (+ its canonical `sig`) to be merged W+=Δ into the
    // resident device UNet the next time get_unet (re)loads it — so the bake happens on the denoise card
    // with no host round-trip. Empty stack/sig = clean UNet (no bake). If the new sig differs from what is
    // currently merged into the resident unet_, get_unet reloads the clean UNet and re-bakes.
    void set_pending_bake(
        std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>> stack,
        std::string sig) {
        pending_bake_stack_ = std::move(stack);
        pending_bake_sig_   = std::move(sig);
    }

    // True when a GPU-resident UNet bake is in effect for this request (the LoRA stack is merged W+=Δ into
    // the resident unet_ by get_unet). The pipeline uses this to SKIP the at-output UNet LoRA apply — the
    // deltas are already in the weights, so applying them again at-output would double them.
    bool has_pending_bake() const { return !pending_bake_sig_.empty(); }

private:
    // register_load is DELETED — see the note in component_manager.cpp. It was
    // the UNet's single-owner registration path, orphaned when the UNet became
    // a Model<Module> master, and as an uninstantiated template its body had
    // silently stopped compiling.

    torch::Device device_;
    c10::ScalarType inference_dtype_;
    // registry_ is GONE. The card IS the residency surface — every call that
    // used it now goes through the card() accessor above, which resolves
    // through Gpus (the owner). One fewer pointer to keep in step with the
    // ledger's lifetime.
    // Liveness guard for registry eviction hooks (same fix as
    // ZImagePipeline::Impl). The per-device GpuLedger stores our unload
    // hooks as std::function and invokes them OUTSIDE its lock; a
    // cross-thread evictor (the pinned tagger on this device) can extract a
    // hook, release the lock, then call it AFTER this SdxlComponentOwner is
    // destroyed on a family switch -> use-after-free reading a freed `this`
    // (the [lazy:-96] / Unknown-device class of crash). Each hook captures
    // this shared_ptr BY VALUE and checks alive under the mutex before
    // touching this; ~SdxlComponentOwner flips alive=false under the same
    // mutex BEFORE teardown, so an in-flight hook completes on a live object
    // (dtor blocks on the mutex) and any later hook is a clean no-op.
    struct Life { std::mutex m; bool alive = true; };
    std::shared_ptr<Life> life_ = std::make_shared<Life>();
    std::shared_ptr<const SDXLCheckpoint> sdxl_ckpt_;
    std::shared_ptr<SafetensorsFile> vae_override_;
    std::optional<c10::ScalarType>   vae_dtype_override_;
    std::string label_;   // e.g. checkpoint short-name
    double baked_evict_priority_ = 1.0;   // <1.0 → baked variants evict first

    // GPU-RESIDENT LoRA bake state (bake_backend=gpu). Instead of baking into a host Weights bag and
    // re-H2D'ing it (the round-trip), the LoRA stack is merged W+=Δ straight into the resident device UNet
    // in get_unet, on the denoise card. The CM binds the CLEAN checkpoint and records here what stack is
    // pending (to bake on the next unet load) and what is currently merged into the resident unet_, so a
    // repeat same-stack request REUSES the resident baked UNet and a different stack reloads clean + rebakes.
    std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>> pending_bake_stack_;
    std::string pending_bake_sig_;   // sig to bake into unet_ on next (re)load ("" = clean, no bake)
    std::string unet_baked_sig_;     // sig currently merged into the resident unet_ ("" = clean)

    // Module holders. Null when unloaded; populated by get_*(). VAE no
    // longer lives here — it's served by the global VAECache (whether
    // SafetensorsFile override-backed or SDXLCheckpoint embedded-backed).
    CLIPLEncoder  clip_l_{nullptr};
    CLIPGEncoder  clip_g_{nullptr};
    SDXLUNet      unet_{nullptr};

    // Mutation guards for the SHARED device copies these handles point into.
    // Cached alongside the handle at resolve time (see get_unet / get_clip_*)
    // so the LoRA window can lock without re-resolving through the store.
    // Null until the component is loaded.
    std::shared_ptr<std::shared_mutex> unet_mu_;
    std::shared_ptr<std::string>       unet_sig_;
    std::shared_ptr<std::shared_mutex> clip_l_mu_;
    std::shared_ptr<std::string>       clip_l_sig_;
    std::shared_ptr<std::shared_mutex> clip_g_mu_;
    std::shared_ptr<std::string>       clip_g_sig_;

    bool clip_l_loaded_ = false;
    bool clip_g_loaded_ = false;
    bool unet_loaded_   = false;

    ledger::Token tok_clip_l_ = ledger::kInvalidToken;
    ledger::Token tok_clip_g_ = ledger::kInvalidToken;
    ledger::Token tok_unet_   = ledger::kInvalidToken;
    ledger::Token tok_vae_    = ledger::kInvalidToken;
    ledger::Token tok_lora_   = ledger::kInvalidToken;
    // At-output LoRA factor bytes currently attached, per LoraSlot. The
    // registry entry is sized at the sum (see register_lora_residency).
    std::size_t         lora_slot_bytes_[2] = {0, 0};

    bool v_pred_detected_ = false;
    bool ztsnr_detected_  = false;

    std::array<std::size_t, kComponentCount> real_sizes_{};

    std::size_t cudnn_workspace_bytes_ = 256ULL * 1024 * 1024;
};

}  // namespace foxburrow
