#pragma once

#include "foxburrow/model_source.hpp"
#include "foxburrow/sdxl_component_owner.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/tokenization.hpp"

#include <torch/torch.h>
#include <spdlog/spdlog.h>   // HandleScope's per-release failure reporting

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

namespace foxburrow {

class Weights;

// Callback the pipeline uses to find an aux GPU where a given model is
// pinned/warm — typically supplied by the Dispatcher so the SDXL hires-fix
// path can hand ESRGAN off to a card that's not busy with UNet.
// Returns std::nullopt when no aux is available; pipeline then runs locally.
using AuxDeviceFinder =
    std::function<std::optional<torch::Device>(const std::string& model_name)>;

// Callback the pipeline uses BEFORE VAE decode to decide whether to run
// locally or hand the latent off to a sibling card. The finder considers:
//   - whether a sibling already has the requested VAE file resident
//     (saves the 320 MiB VAE reload over PCIe — biggest single win)
//   - whether local has the room without evicting (cheapest of all)
//   - free VRAM on other siblings (fallback)
// `vae_identity` + `vae_qualifier` identify the desired VAE in the global
// VAECache. The finder uses these only as an opaque cache key. Both flavours
// spell identity as a string (VAECache::identity_of):
//   override:  identity = the VAE file's path , qualifier = ""
//   embedded:  identity = "embedded@<bag address>" , qualifier = "embedded"
// Returns std::nullopt for "stay local"; otherwise the target device.
using VAEAuxFinder = std::function<std::optional<torch::Device>(
    std::size_t predicted_bytes,
    const std::string& vae_identity,
    const std::string& vae_qualifier)>;

// Callback the hires-fix path uses BEFORE running ESRGAN. Same unified
// placement contract as the VAE finder: prefer cards where the upscaler
// is already resident, then cards with enough free VRAM, then cards that
// can make room via minimum eviction. Returns std::nullopt to stay on
// the current device (no handoff).
using UpscalerAuxFinder = std::function<std::optional<torch::Device>(
    const std::string& model_name,
    std::size_t predicted_bytes)>;

// Thrown by SDXLPipeline::encode_prompts_only when its OWN output is
// non-finite. A DISTINCT type, not a bare runtime_error, so the text-encode
// stage can force a cold reacquire of the encoders and rethrow without also
// catching OOM (which has its own retry/evict semantics).
struct NonFiniteConditioning : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// SDXL family pipeline. Owns its SdxlComponentOwner (CLIP-L, CLIP-G, UNet, VAE).
// Bundles for SDXL are just `{ primary: <checkpoint> }`.
class SDXLPipeline : public Pipeline {
public:
    ~SDXLPipeline() override;

public:

public:
    // No ledger argument: the card owns residency and card() resolves it.
    void destroy_components();

    // Bind to a (different) checkpoint. Loaded components for the previous
    // checkpoint are unloaded — they belonged to that file and would be
    // semantically wrong to keep with new weights. (Multi-checkpoint co-
    // residence is achieved by the Worker holding MULTIPLE SDXLPipeline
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
    void set_vae_override(ModelSource vae);
    const ModelSource& current_vae_override() const { return vae_override_; }

    // Per-request VAE compute-dtype override. nullopt → use the
    // VAECache's configured default (fp16 standalone / bf16 embedded).
    // Set by the SDXL pipeline from the request's `vae_dtype` API param.
    void set_vae_dtype_override(std::optional<c10::ScalarType> dt) { vae_dtype_override_ = dt; }
    std::optional<c10::ScalarType> vae_dtype_override() const { return vae_dtype_override_; }

    // Force-destroy all loaded components (used on shutdown).
    void invalidate_components();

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
    // unaffected: hold_pin on the live TenancyPins is what protects a
    // component during a forward, and that is the correct guard.
    void release_clip_handles();

    // ONE encoder's handle, for the pin-miss retry paths ONLY. get_clip_g's
    // miss path used to call release_clip_handles(), which nulls BOTH
    // holders — so a caller that had already bound `auto& clip_l =
    // get_clip_l()` (encode_prompts_only, the batch path) came back from a
    // successful CLIP-G retry holding a reference to an EMPTIED clip_l_
    // that nothing re-fetched: the 3x-ever "Accessing empty ModuleHolder"
    // crash right after "CLIP-G load pin did NOT land". The retry only
    // needs the MISSING encoder's module reference dropped (its row must
    // retire; the sibling's row is a different tenant), so it releases
    // exactly that one. release_clip_handles() stays the both-encoder
    // release for scope teardown, where no caller holds a reference.
    void release_clip_l_handle();
    void release_clip_g_handle();

    // STAGE-LIFETIME HANDLE SCOPE (root-cause D2). The releases below are
    // correct and stay where they are: releasing CLIP before the denoise
    // reservation and the UNet before the decode reservation is what makes
    // those bytes evictable at the moment the deficit exists. What was
    // missing is that they were BARE STATEMENTS on success paths only, so
    // any unwind out of the stage (CancelledSignal from a torch's peer-kill,
    // c10::OutOfMemoryError, the empty-ModuleHolder throw) left this manager
    // strong-holding the module. holders_on() then read > 0, the tenancy's
    // unload hook DECLINED — and a decline is authoritative — so the
    // eviction market, make_room, the OOM hard-evict, and torch itself all
    // freed 0 MiB on that tenant until the next SUCCESSFUL generate through
    // this cached pipeline (observed wedges of 11-72s; one tenant declined
    // 18x across 13 incoming loads; 20 GiB unevictable at the canary
    // terminal). Both releases are idempotent; this only guarantees they
    // run on every exit.
    struct HandleScope {
        SDXLPipeline* p;
        explicit HandleScope(SDXLPipeline* pp) noexcept : p(pp) {}
        HandleScope(const HandleScope&) = delete;
        HandleScope& operator=(const HandleScope&) = delete;
        ~HandleScope() noexcept {
            if (p == nullptr) return;
            // Three independent blocks (audit M1): one throw must not
            // silently skip the other two releases. The report calls are
            // themselves guarded (r2 G2) — spdlog can throw, and this
            // destructor is noexcept.
            try { p->release_unet_handle(); } catch (const std::exception& e) {
                try { spdlog::error("[handle-scope] release_unet_handle "
                                    "threw: {}", e.what()); } catch (...) {}
            } catch (...) {}
            try { p->release_clip_handles(); } catch (const std::exception& e) {
                try { spdlog::error("[handle-scope] release_clip_handles "
                                    "threw: {}", e.what()); } catch (...) {}
            } catch (...) {}
            try { p->release_load_pins(); } catch (const std::exception& e) {
                try { spdlog::error("[handle-scope] release_load_pins "
                                    "threw: {}", e.what()); } catch (...) {}
            } catch (...) {}
        }
    };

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

    // Release this manager's at-output LoRA residency row and zero its slot
    // accounting. Deliberately does NOT touch the factors on the shared
    // component copies (see the definition: the sig is the source of truth
    // and every apply site acts on needs_apply()). Call before applying a
    // new (or empty) set, and from destroy.
    void clear_loras_all();

    // Which group of components a batch of at-output factors was applied to.
    // The pipeline always clears and re-applies a whole group at once (both
    // CLIP encoders together; the UNet on its own), so a group is the unit
    // that can be independently replaced.
    enum class LoraSlot { Clip = 0, Unet = 1 };
    // Zero one at-output LoRA slot under life_->m when its handle is
    // released; returns the tenant the caller must hand to
    // forget_lora_victim_ OUTSIDE the lock (kNoTenant if the other slot
    // still carries factors, or no row). See the definition for why the row
    // must follow the handle. Not noexcept: card() can throw.
    TenantId drop_lora_slot_locked_(LoraSlot slot);
    // The deferred forget; restores tok_lora_ when the row declined (pinned
    // by a running stage) so the next release retries. Call with NO locks.
    void forget_lora_victim_(TenantId victim);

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
                                 TenancyPins* hold = nullptr);

    // free_vram() is GONE: no callers, and it polled the driver, which after the
    // carve describes the slice we did NOT take rather than this card's
    // occupancy. Gpu::available_bytes() is the figure anything here wants.

    // Pre-stage hook: reserve room for this stage's transient peak against the
    // registry's DETERMINISTIC ledger (budget − resident − reserved), evicting
    // the lowest-scored non-active non-pinned entries as needed. KEEPS the
    // components in `keep` resident plus any already-loaded component active in
    // another stage. No cudaMemGetInfo poll — the math is exact and race-free.
    //
    // Returns an RAII TenancyPins that holds the transient activation +
    // cuDNN-workspace bytes in the ledger for the stage's duration. The CALLER
    // MUST keep it alive across the forward (e.g. `auto resv = ...;`) so a
    // concurrent stage on this device sees the in-flight peak. Discarding it
    // immediately reopens the over-subscription race this design closes.
    // out_pixels = the stage's output resolution (width*height); it lets the
    // P2 shadow pick the geometry-specific profile bucket instead of the worst
    // one. 0 = unknown (falls back). Optional so non-geometric callers are
    // unchanged.
    [[nodiscard]] TenancyPins ensure_vram_for_stage(
        std::size_t activation_bytes, const std::set<ComponentKind>& keep,
        std::size_t out_pixels = 0);

    // ensure_vram_for_stage_adm is GONE. It was the tri-state form -- Rejected
    // (structural, caller reroutes), Deferred (transient, caller falls back to
    // best-effort), Admitted -- and the whole distinction belonged to a ladder
    // that no longer runs.
    //
    // Where the tri-state genuinely mattered was placement, and it is answered
    // there now and only there: Gpu::can_ever_fit rejects a card that could
    // never run the job, so the reroute happens BEFORE the job is accepted
    // rather than partway through a stage. A mid-run stage never needed to
    // decide this; it needed the scheduler to have decided it already.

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
    bool has_vae()    const { return tok_vae_ != kNoTenant; }

    bool detected_v_prediction() const { return v_pred_detected_; }
    bool detected_ztsnr() const { return ztsnr_detected_; }

    void set_cudnn_workspace_bytes(std::size_t bytes) { cudnn_workspace_bytes_ = bytes; }
    std::size_t cudnn_workspace_bytes() const { return cudnn_workspace_bytes_; }

    // Per-component GpuLedger tokens — exposed so callers can build the
    // "active" set for OOM-recovery / ensure_vram_for_stage. 0 means
    // "component not loaded / not registered".
    TenantId token_clip_l() const { return tok_clip_l_; }
    TenantId token_clip_g() const { return tok_clip_g_; }
    TenantId token_unet()   const { return tok_unet_; }
    TenantId token_vae()    const { return tok_vae_; }
    // The at-output LoRA factor entry. Include this in the `active` set of any
    // with_oom_recovery around a forward that depends on the factors: OOM
    // recovery skips only pinned+active entries, and this entry's low
    // evict_priority (0.10) makes it the first victim otherwise. Evicting it
    // strips the factors from the live modules, so the retry would complete
    // successfully with the LoRA silently absent from the output.
    TenantId token_lora()   const { return tok_lora_; }

    // True if any of this manager's loaded components is currently pinned (an
    // in-flight stage holds it). Lets the dispatcher decide whether an idle
    // pipeline can be shed — dropping it releases the component strong-refs so
    // they fall to use_count==1 (warm in the content caches, but now evictable).
    bool any_component_pinned();

    // Release this manager's own LOAD-TIME pin holds (the get_unet/get_clip/
    // get_vae handoff pins). The shed loop calls this BEFORE the
    // any_component_pinned() test: a dormant manager's leftover load pin
    // otherwise reports the pipeline pinned, the shed skips it, and the pin
    // that only the shed would have released lives forever — measured on
    // maltose 2026-08-16 as a 21-deep pin stack on the shared standalone VAE
    // and as warm components no eviction could ever take. Any pin still
    // standing afterwards belongs to a genuine concurrent holder.
    void release_load_pins();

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
        std::vector<std::pair<std::shared_ptr<const Weights>, float>> stack,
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
    // hook, release the lock, then call it AFTER this SDXLPipeline is
    // destroyed on a family switch -> use-after-free reading a freed `this`
    // (the [lazy:-96] / Unknown-device class of crash). Each hook captures
    // this shared_ptr BY VALUE and checks alive under the mutex before
    // touching this; ~SDXLPipeline flips alive=false under the same
    // mutex BEFORE teardown, so an in-flight hook completes on a live object
    // (dtor blocks on the mutex) and any later hook is a clean no-op.
    struct Life { std::mutex m; bool alive = true; };
    std::shared_ptr<Life> life_ = std::make_shared<Life>();
    std::shared_ptr<const SDXLCheckpoint> sdxl_ckpt_;
    ModelSource vae_override_;
    std::optional<c10::ScalarType>   vae_dtype_override_;
    std::string label_;   // e.g. checkpoint short-name
    double baked_evict_priority_ = 1.0;   // <1.0 → baked variants evict first

    // GPU-RESIDENT LoRA bake state (bake_backend=gpu). Instead of baking into a host Weights bag and
    // re-H2D'ing it (the round-trip), the LoRA stack is merged W+=Δ straight into the resident device UNet
    // in get_unet, on the denoise card. The CM binds the CLEAN checkpoint and records here what stack is
    // pending (to bake on the next unet load) and what is currently merged into the resident unet_, so a
    // repeat same-stack request REUSES the resident baked UNet and a different stack reloads clean + rebakes.
    std::vector<std::pair<std::shared_ptr<const Weights>, float>> pending_bake_stack_;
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

    TenantId tok_clip_l_ = kNoTenant;
    TenantId tok_clip_g_ = kNoTenant;
    TenantId tok_unet_   = kNoTenant;
    // PIN HANDOFF (the run121 incident's preventive half): taken at UNet
    // load-complete, released when a stage's own pin lands in
    // ensure_vram_for_stage — closing the 22 ms window where a freshly
    // loaded UNet was unpinned prey for a concurrent same-layout refill.
    // RAII move-assign bounds every leak: a failed job leaves the pin only
    // until this lane's next load or ensure replaces it (mild retention,
    // never the wedge class — nothing here survives the manager). PER
    // COMPONENT, because release is per-kind: the text encode's stage pin
    // covers only the CLIPs, and dropping the UNet's load pin there would
    // reopen the exact window this closes until the denoise.
    TenancyPins load_pin_unet_;
    TenancyPins load_pin_clip_l_;
    TenancyPins load_pin_clip_g_;
    TenancyPins load_pin_vae_;
    TenantId tok_vae_    = kNoTenant;
    TenantId tok_lora_   = kNoTenant;
    // Bumped under life_->m on every fresh at-output registration and
    // captured by that row's unload hook; a hook whose captured generation
    // no longer matches is for a stale row and grants without clearing.
    std::uint64_t lora_reg_gen_ = 0;
    // Process-monotonic id, keys this pipeline's at-output residency row so
    // two pipelines for one checkpoint on one card never share a row, and a
    // new pipeline can never adopt a dead one's orphan by name. A counter,
    // not the object address: addresses recur.
    static inline std::atomic<std::uint64_t> next_instance_id_{1};
    const std::uint64_t instance_id_ = next_instance_id_.fetch_add(1);
    // At-output LoRA factor bytes currently attached, per LoraSlot. The
    // registry entry is sized at the sum (see register_lora_residency).
    std::size_t         lora_slot_bytes_[2] = {0, 0};

    bool v_pred_detected_ = false;
    bool ztsnr_detected_  = false;

    std::array<std::size_t, kComponentCount> real_sizes_{};

    std::size_t cudnn_workspace_bytes_ = 256ULL * 1024 * 1024;

public:
    // The trailing `GpuLedger* registry` is GONE. It had been accepted and
    // ignored since the card took ownership of residency, kept "only until the
    // call sites drop it in the same sweep that deletes GpuLedger". This is
    // that sweep: there was one call site and it passed nullptr.
    SDXLPipeline(torch::Device device, c10::ScalarType inference_dtype,
                 const ClipBPE& bpe);

    ModelFamily family() const override { return ModelFamily::SDXL; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override { invalidate_components(); }
    GeneratedImage generate(const GenerateParams& req) override;

    bool can_batch(const GenerateParams& a, const GenerateParams& b) const override;
    std::vector<GeneratedImage>
    generate_batch(const std::vector<GenerateParams>& reqs) override;

    // Stage-DAG entry points. For hires jobs, the stage scheduler splits the
    // pipeline into two stages so that the aux-heavy middle (ESRGAN+VAE encode
    // on the sibling GPU) can run in parallel with the NEXT job's base sample
    // on the originating GPU. The two methods compose to a byte-identical
    // result vs. generate() for the same request, the only difference being
    // that the intermediate image crosses the StageBus between calls.
    //
    // Stage 1 — base phase. Runs text-encode + base UNet sample + base VAE
    // decode. For non-hires requests, returns the final-resolution image
    // directly (equivalent to generate(req)). For hires requests, returns the
    // base-resolution image (the input to ESRGAN). The dispatcher's
    // on_stage_job_done detects which case occurred from the request itself.
    GeneratedImage generate_base_only(const GenerateParams& req);

    // ---- Phase-split base path (EXPECTATIONS §1.3 + §5(4) "VAE card") ----
    //
    // generate_base_no_decode runs prompt-encode + init-latent + denoise
    // and returns the post-denoise x_final latent in CPU memory plus
    // output dimensions. The VAE decode is skipped.
    //
    // vae_decode_x_final picks up where generate_base_no_decode left off:
    // takes the CPU-side latent + dims, runs the tiled VAE decode on
    // THIS pipeline's GPU. Together they replace generate_base_only
    // when the stage-DAG wants the VAE decode on a different card from
    // the UNet (the "VAE card" optimization).
    struct PreDecodeResult {
        torch::Tensor x_final;     // CPU, shape [1, 4, H/8, W/8]
        int width  = 0;
        int height = 0;
    };

    // Encoded-prompt handoff for cross-GPU TextEncode → DenoiseBase.
    // CPU tensors so the consumer can `.to(device, dtype)` onto its
    // own card. Empty .pos_sequence means "fall back to in-stage
    // encoding" — set by encode_prompts_only when regional prompts
    // are detected (regional needs per-region encodes the fast path
    // doesn't carry).
    struct EncodedPrompts {
        torch::Tensor pos_sequence;   // CPU
        torch::Tensor pos_pooled;
        int           pos_chunks = 0;
        torch::Tensor neg_sequence;
        torch::Tensor neg_pooled;
        int           neg_chunks = 0;
    };

    PreDecodeResult generate_base_no_decode(const GenerateParams& req,
                                            const EncodedPrompts* pre = nullptr);
    GeneratedImage  vae_decode_x_final(const torch::Tensor& x_final_cpu,
                                       int width, int height,
                                       const GenerateParams& req);

    // Run JUST CLIP-L/CLIP-G encoding on THIS pipeline's GPU and
    // return CPU-side tensors. After encoding, drops the CLIPs and
    // calls emptyCache so a DenoiseBase stage landing on the same
    // GPU isn't blocked from getting UNet headroom by lingering
    // CLIP residency (the b0155cd bug). CLIPs reload from the
    // pinned safetensors on the next encode — a few hundred ms but
    // worth it for the cross-GPU steering benefit on tight cards.
    EncodedPrompts encode_prompts_only(const GenerateParams& req);

    // Stage 2 — hires-fix tail. Takes the base-resolution image from stage 1
    // and runs ESRGAN upscale + VAE encode + hires UNet sample + final VAE
    // decode. Only invoked for hires requests (hires_upscale > 1.001). The
    // text-encode work is redone here (it's ~100 ms and lets the stage be
    // routed to any sdxl_hires-capable worker, not necessarily the one that
    // ran stage 1).
    GeneratedImage generate_hires_from_image(const GeneratedImage& base,
                                             const GenerateParams& req);

    // Stage 2a — pre-hires (split version). ESRGAN upscale + bicubic resize
    // to the hires target. Returns the upscaled RGB image at
    // (hr_height × hr_width). Pure pixel-space work — required capability
    // is `upscale`, NOT `sdxl_hires`, so this stage can run on cards that
    // decline hires (e.g. an 8 GB 4060 Ti) as long as the upscaler model is
    // available there. By splitting it out we let the stage scheduler route
    // the upscale-pinned card and only move to the sdxl_hires card for the
    // actual UNet pass. Effective predicted bytes: ~1.5 GiB (RRDBNet + scratch).
    GeneratedImage generate_hires_pre(const GeneratedImage& base,
                                      const GenerateParams& req);

    // ---- Hires phase-split methods (EXPECTATIONS §1.3 hires chain) ----
    //
    // hires_vae_encode_only + hires_denoise_only + vae_decode_x_final
    // carve the post-ESRGAN compute into three GPU-routable phases.
    // Each runs JUST its phase on the scheduled GPU. The final VAE
    // decode reuses vae_decode_x_final (same method the non-hires
    // path uses; only latent shape differs).
    struct HiresEncodeResult {
        torch::Tensor x_hr_pre_noise;   // CPU, [1, 4, hr_h/8, hr_w/8]
        int hr_width  = 0;
        int hr_height = 0;
    };

    // Run JUST the hires VAE encode on the upscaled image. Returns
    // x_hr on CPU so SdxlDenoiseStage on a different GPU can
    // `.to(device)`. `upscaled` must already be at hires resolution
    // (run generate_hires_pre first).
    //
    // `pre`: the base TextEncode stage's EncodedPrompts, same contract as
    // hires_denoise_only. This phase bails at the phase-split exit BEFORE
    // anything reads the conditioning, yet sdxl_generate_impl still has to
    // build pos/neg on the way in — and without `pre` that is a full local
    // CLIP encode (CLIP load + at-output LoRA apply + every chunk through
    // both encoders) whose output is thrown away. Prod maltose job 31971583:
    // a 123-chunk prompt billed 32 s of that dead encode as VAE_ENCODE
    // compute. With `pre` the fast path hydrates from CPU tensors instead.
    // Regional / advanced-cond prompts ignore it exactly as the denoise
    // phase does.
    HiresEncodeResult hires_vae_encode_only(const GeneratedImage& upscaled,
                                            const GenerateParams& req,
                                            const EncodedPrompts* pre = nullptr);

    // Run JUST the hires noise-add + UNet denoise. Returns x_final on
    // CPU so SdxlVaeDecodeFinalHiresStage on a different GPU can
    // call vae_decode_x_final to produce the image.
    //
    // `pre` is the same EncodedPrompts the base TextEncode stage
    // produced. When non-null AND non-regional AND no CLIP-LoRAs,
    // hires_denoise_only skips its own local CLIP encode and uses
    // the precomputed prompts — saves ~200-500 ms of redundant
    // CLIP work per hires request. Pass nullptr to force local
    // encoding (fallback path).
    PreDecodeResult hires_denoise_only(const torch::Tensor& x_hr_cpu,
                                       int hr_width, int hr_height,
                                       const GenerateParams& req,
                                       const EncodedPrompts* pre = nullptr);

    // Direct accessor for the SdxlComponentOwner (used by dispatcher status).
    // BPE tokenizer used for all text-encode work — exposed so the
    // operator-level stages (op_clip_l_encode / op_clip_g_encode) can
    // tokenize without going through the per-pipeline encode_prompt
    // wrapper.
    const ClipBPE& bpe() const { return bpe_; }

    // Optional: set a callback the hires-fix path can use to discover an
    // aux device for ESRGAN. Defaults to no-aux (local run).
    void set_aux_finder(AuxDeviceFinder f) { aux_finder_ = std::move(f); }
    const AuxDeviceFinder& aux_finder() const { return aux_finder_; }

    // Optional: set a callback for cross-GPU VAE handoff. When the local
    // card lacks headroom, the pipeline transfers the latent to the
    // returned device and decodes there via the global VAECache.
    void set_vae_aux_finder(VAEAuxFinder f) { vae_aux_finder_ = std::move(f); }
    const VAEAuxFinder& vae_aux_finder() const { return vae_aux_finder_; }

    // Optional: smart upscaler placement finder for the hires-fix path —
    // supersedes the legacy aux_finder_ (which was pinned-only). Uses the
    // unified placement algorithm to consider cache residency, free VRAM,
    // and minimum-eviction cost together.
    void set_upscaler_aux_finder(UpscalerAuxFinder f) { upscaler_aux_finder_ = std::move(f); }
    const UpscalerAuxFinder& upscaler_aux_finder() const { return upscaler_aux_finder_; }

private:
    // Apply req.vae_dtype to the SdxlComponentOwner (empty → config default).
    void apply_vae_dtype(const GenerateParams& req);

    const ClipBPE& bpe_;
    AuxDeviceFinder    aux_finder_;
    VAEAuxFinder       vae_aux_finder_;
    UpscalerAuxFinder  upscaler_aux_finder_;
};

}  // namespace foxburrow
