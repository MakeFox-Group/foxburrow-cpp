#include "foxburrow/residency.hpp"
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache in invalidate_components
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/stage_bus.hpp"                // notify_component_load (loading <component> events)

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/pcie_topology.hpp"   // switch_of(gpu) for the ledger key
#include "foxburrow/planner_shadow.hpp"
#include "foxburrow/shared_module_guard.hpp"      // publish_writer_fence — the fp8 multilane NaN
#include <mutex>

#include "foxburrow/dtype.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/module_bytes.hpp"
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
#include <thread>   // await_retire polls out an in-flight retirement
#include <unordered_set>

#include "foxburrow/module_load.hpp"
#include "foxburrow/sdxl_components.hpp"

namespace foxburrow {

namespace {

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

// free_vram_on() is GONE with SDXLPipeline::free_vram(), its only caller, which
// had no callers of its own. It polled the driver, which after the carve reports
// the unclaimed remainder rather than anything about this card's occupancy --
// so the one thing left to do with it was mislead somebody.

}  // namespace


Gpu& SDXLPipeline::card() const {
    return Gpus::instance().card(device_.index());
}

void SDXLPipeline::destroy_components() {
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
        spdlog::error("~SDXLPipeline: invalidate_loaded threw (suppressed — a "
                      "destructor must not terminate the process): {}", e.what());
    } catch (...) {
        spdlog::error("~SDXLPipeline: invalidate_loaded threw a non-std exception "
                      "(suppressed)");
    }
}

void SDXLPipeline::set_sdxl_checkpoint(std::shared_ptr<const SDXLCheckpoint> ckpt) {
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

void SDXLPipeline::set_vae_override(ModelSource vae) {
    if (vae_override_ == vae) return;
    // VAE residency is the VAECache's concern; we just record which file
    // should be served next time get_vae() is called. If a previous load
    // through this CM is still in the cache, it stays loaded — another CM
    // may still want it (multiple SDXL checkpoints can share an override
    // VAE file). The cache's LRU evictor handles cleanup.
    vae_override_ = std::move(vae);
    tok_vae_ = kNoTenant;
    real_sizes_[static_cast<std::size_t>(ComponentKind::VAE)] = 0;
}

void SDXLPipeline::set_label(std::string label) {
    label_ = std::move(label);
}

bool SDXLPipeline::any_component_pinned() {
    auto p = [this](TenantId t) {
        return t != kNoTenant && card().model_pinned(t);
    };
    // tok_lora_ is written under life_->m (the hook, forget_lora_victim_'s
    // restore); read it under the same lock, and OUTSIDE any residency lock
    // (p() takes s.mu), so the order life_->m -> s.mu is preserved.
    TenantId lora;
    { std::lock_guard<std::mutex> lk(life_->m); lora = tok_lora_; }
    return p(tok_clip_l_) || p(tok_clip_g_) || p(tok_unet_)
        || p(tok_vae_)    || p(lora);
}

void SDXLPipeline::invalidate_components() {
    clear_loras_all();
    if (clip_l_loaded_) unload_clip_l();
    if (clip_g_loaded_) unload_clip_g();
    if (unet_loaded_)   unload_unet();
    if (tok_vae_ != kNoTenant) unload_vae();
    if (device_.is_cuda()) {
        c10::cuda::CUDAGuard guard(device_);
        // STOCK only — this runs on EVERY pipeline shed (~9/min fleet-wide
        // on maltose); the full sweep decommitted every card's idle per
        // shed (see lora.cpp bake flush).
        fb::FbCudaAllocator::instance().emptyStockCache();
    }
}

// Eviction-priority for the LoRA residency entry. Well below 1 so a LoRA
// always loses the keep-score tie to the checkpoint/UNet it decorates and
// is evicted first under pressure (EXPECTATIONS §3: LoRAs have a SHORTER
// effective lifetime because their per-byte reuse probability is low).
static constexpr double kLoraEvictPriority = 0.10;

void SDXLPipeline::clear_loras_all() {
    // Guarded by life_->m, the SAME mutex the at-output LoRA unload hook takes.
    // That hook runs from a FOREIGN evictor (a cross-GPU reserve_aux, a peer
    // lane's hard_teardown) and reads these exact fields — the holders, their
    // loaded flags, tok_lora_ and the slot bytes. The mutex used to guard only
    // destruction, so the hook could read clip_l_loaded_ as true and then
    // dereference *clip_l_ while this thread nulled it.
    TenantId victim = kNoTenant;
    {
        std::lock_guard<std::mutex> _life_lk(life_->m);
        // Deliberately does NOT clear_loras() the modules any more.
        //
        // clip_l_/clip_g_/unet_ are SHARED content-keyed device copies. Stripping
        // their factors from here mutated weights other lanes on this card are using,
        // with no exclusive guard held, and — like the release paths — left each
        // copy's applied_lora_sig claiming a stack that was no longer there, so the
        // next request with that stack took the SHARED path and ran against clean
        // weights.
        //
        // What this function legitimately owns is THIS manager's LoRA accounting, so
        // that is all it touches. The factors themselves belong to the copy and are
        // governed by its sig: the next requester's LoraScope clears and re-applies
        // under an exclusive guard whenever the stack differs.
        // ZERO THE ROW'S BYTES FIRST — the same rule as drop_lora_slot_locked_,
        // applied at the hand-over site this path uses. A row handed over
        // with stale bytes and then pinned-declined (terminal-OOM unwind,
        // shed) is quoted by the lister at those bytes, grants on the next
        // shortfall having nothing to clear, and credits the ladder with
        // memory it did not free (round-6 audit, HIGH).
        // Guarded on a live token: the no-LoRA path through here (every
        // shed, ~9/min fleet-wide) must not take the residency lock or reach
        // Gpus::card() — which throws on a bad ordinal — for nothing.
        if (tok_lora_ != kNoTenant) (void)card().set_model_bytes(tok_lora_, 0);
        std::swap(victim, tok_lora_);
        lora_slot_bytes_[0] = lora_slot_bytes_[1] = 0;
    }
    // OUTSIDE life_->m: forget_model runs the entry's unload hook SYNCHRONOUSLY,
    // and that hook takes life_->m — calling it under the guard above deadlocked
    // the thread against itself and wedged the lane (glucose 2026-08-26 02:24).
    // The token and bytes are already cleared, so the hook sees no factors of
    // ours and retires the row without touching the modules.
    forget_lora_victim_(victim);   // restores the token on a pinned decline
}

void SDXLPipeline::register_lora_residency(LoraSlot slot, std::size_t bytes,
                                               TenancyPins* hold) {
    // Guarded by life_->m like the other mutators — it writes lora_slot_bytes_
    // and tok_lora_, the SAME fields the at-output unload hook writes under that
    // mutex. set_model_bytes and register_model never invoke this manager's
    // hook, so they are safe under the guard — but forget_model DOES run the
    // hook synchronously, and the hook takes life_->m, so the forget is
    // deferred to AFTER the guard drops (same-thread deadlock otherwise —
    // glucose 2026-08-26 02:24 wedged a lane exactly here via the
    // clear_loras_all twin of this call).
    TenantId victim = kNoTenant;
    {
        std::lock_guard<std::mutex> _life_lk(life_->m);
        lora_slot_bytes_[static_cast<int>(slot)] = bytes;   // REPLACE this slot
        const std::size_t total = lora_slot_bytes_[0] + lora_slot_bytes_[1];

        if (tok_lora_ != kNoTenant) {
            if (total == 0) {                // nothing attached anywhere
                (void)card().set_model_bytes(tok_lora_, 0);   // no stale credit
                std::swap(victim, tok_lora_);
            } else {
                // RESIZE IN PLACE — never forget+re-register a live entry here.
                // ensure_vram_for_stage pins the tok_lora_ it observes at
                // admission and transfers that exact token to the stage's
                // TenancyPins, which unpins precisely that token on release.
                // Swapping in a fresh (unpinned) token afterwards would leave the
                // LoRA factors evictable for the whole denoise: an OOM inside the
                // forward runs recover_one_oom, which skips only pinned+active
                // entries, and this entry's evict_priority of 0.10 makes it the
                // lowest-scored thing on the card. Its unload hook calls
                // clear_loras() on the live modules, so the retry and every
                // remaining sampler step would silently run on a CLEAN UNet and the
                // job would report success with the LoRA missing from the output.
                if (card().set_model_bytes(tok_lora_, total)) return;
                // Refused: the row is retiring (a forget is in flight) or
                // gone. ZERO ITS BYTES before dropping the token — the
                // in-flight forget's hook grants without clearing (stale
                // generation) and retire_row_and_vacate_ would credit the
                // ladder with the row's old bytes, which the successor row
                // re-bills (round-7 audit, HIGH). set_bytes lands a zero on
                // a retiring row even though it returns false.
                (void)card().set_model_bytes(tok_lora_, 0);
                tok_lora_ = kNoTenant;   // evicted under us → re-register
            }
        }
        if (total > 0) {
            // A new registration: bump the generation the hook captures, so
            // any hook still in flight for a previous row of this manager
            // grants without touching the factors this one describes.
            ++lora_reg_gen_;
            ComponentTenancy e;
            e.family         = "lora";
            // ONE ROW PER PIPELINE OBJECT, not per checkpoint label. The
            // tenant name is label + "." + subkind, and with parallel_stages
            // > 1 several lanes share one cuda ordinal, so two pipelines for
            // the same checkpoint on one card addressed ONE row: B's adopt()
            // took A's token and replaced A's unload hook with B's, and A's
            // deferred forget then ran B's hook and stripped B's live
            // factors mid-stage (round-4 audit). The instance id makes
            // the row this manager's alone; it also makes adopt() unable to
            // hand a new pipeline a dead pipeline's orphan — because the id
            // is a process-monotonic counter, never an address: a 24-bit
            // address slice collided mod 16 MiB and, worse, RECURRED, since
            // make_unique on the same size class routinely returns the block
            // the previous pipeline just freed (round-5 audit).
            e.subkind        = "at_output#" + std::to_string(instance_id_);
            e.label          = label_;     // the checkpoint these LoRAs decorate
            e.bytes          = total;
            // loaded_at / last_used / access_count / pinned are no longer declared by
            // the caller. They are the residency's own bookkeeping, stamped when it
            // adopts the tenancy and updated on touch() and pin() -- a caller that set
            // them was asserting facts about a record it did not own, and could get
            // them wrong without anything noticing.
            e.evict_priority = kLoraEvictPriority;
            // On eviction the registry calls this; drop the at-output factors so the
            // decorated components revert to clean base (no reload — the weights were
            // never mutated). Clears the token so a later clear_loras_all is a no-op.
            e.unload = [this, life = life_, gen = lora_reg_gen_]() -> bool {
                std::lock_guard<std::mutex> lk(life->m);
                if (!life->alive) return true;   // SDXLPipeline destroyed — no-op, not UAF
                // REGISTRATION IDENTITY. This hook can run for an OLD row after
                // a NEWER registration on the same manager: forget() sets
                // retiring, drops its lock, and blocks on life->m while our
                // register (set_bytes refused the retiring row) mints a fresh
                // row. Without this check the old row's hook read the NEW
                // slot bytes and holders and could strip the factors just
                // applied (the only thing preventing it was the caller's
                // LoraScope, an invariant documented nowhere). A stale row
                // describes nothing this manager tracks: grant, clear nothing.
                if (gen != lora_reg_gen_) return true;
                // Clear a component's factors and its applied-sig TOGETHER, or neither.
                //
                // Two things have to hold for a clear to be legitimate here:
                //
                //  (1) WE MUST STILL HOLD THE HANDLE. The clears used to be gated on the
                //      loaded flags while the sig resets were unconditional — so in the
                //      normal between-stages state (handles released, flags false) this
                //      hook cleared NO factors and reset EVERY sig, leaving a dirty copy
                //      advertising "clean". The next request with no LoRA then matched the
                //      emptied sig, took LoraScope's SHARED path, skipped the clear, and
                //      encoded through the previous request's factors. That is the exact
                //      inverse of the lie the release paths were fixed for.
                //
                //  (2) WE MUST OWN THE COPY EXCLUSIVELY. These are SHARED content-keyed
                //      device copies; under parallel_stages > 1 a sibling lane can be
                //      mid-forward on the very factors we are about to strip. try_lock,
                //      not lock: eviction is reachable from inside a stage that already
                //      holds this same guard through its own LoraScope, so blocking here
                //      would self-deadlock. Failing to acquire means someone is using it,
                //      which is itself the answer.
                //
                // Anything we cannot clear is still physically resident, so its bytes are
                // still real and the honest answer is to DECLINE rather than let the
                // ledger debit memory that was never freed. The next stage re-acquires the
                // handles, so a later attempt succeeds.
                // PER SLOT, not per component. A slot carrying ZERO bytes has no factors
                // of ours attached, so there is nothing to clear and it must not block
                // the unload — requiring CLIP-L, CLIP-G and UNet to be simultaneously
                // loaded made this hook unable to EVER return true, because no SDXL path
                // produces that state: the CLIPs are released before get_unet() runs, on
                // both the single and batch paths, and encode_prompts_only is CLIP-only.
                //
                // A slot that carries bytes but whose handle is gone still declines
                // here — but that state is no longer reachable between stages:
                // release_*_handle zero the slot when they drop the handle (see
                // drop_lora_slot_locked_), precisely because a row that can only
                // decline is a permanent phantom. The decline survives for the
                // one window that remains legitimate: a handle held by a running
                // stage whose copy guard is busy (the try_to_lock arm below).
                const bool clip_has_factors = lora_slot_bytes_[static_cast<int>(LoraSlot::Clip)] > 0;
                const bool unet_has_factors = lora_slot_bytes_[static_cast<int>(LoraSlot::Unet)] > 0;
                bool all_cleared = true;
                auto clear_one = [&](auto& holder, bool loaded, bool has_factors,
                                     const std::shared_ptr<std::shared_mutex>& mu,
                                     const std::shared_ptr<std::string>& sig) {
                    if (!has_factors) return;                    // nothing of ours here
                    if (!loaded || !holder) { all_cleared = false; return; }
                    if (mu) {
                        std::unique_lock<std::shared_mutex> ex(*mu, std::try_to_lock);
                        if (!ex.owns_lock()) { all_cleared = false; return; }
                        foxburrow::clear_loras(*holder);
                        if (sig) sig->clear();
                        return;
                    }
                    foxburrow::clear_loras(*holder);
                    if (sig) sig->clear();
                };
                clear_one(clip_l_, clip_l_loaded_, clip_has_factors, clip_l_mu_, clip_l_sig_);
                clear_one(clip_g_, clip_g_loaded_, clip_has_factors, clip_g_mu_, clip_g_sig_);
                clear_one(unet_,   unet_loaded_,   unet_has_factors, unet_mu_,   unet_sig_);
                if (!all_cleared) return false;   // bytes still resident — do not lie
                tok_lora_ = kNoTenant;
                // Factors are gone from every component; a later apply starts fresh.
                lora_slot_bytes_[0] = lora_slot_bytes_[1] = 0;
                return true;
            };
            // PIN AT CREATE when the caller has a live stage guard.
            //
            // ensure_vram_for_stage builds its pin set from the tok_lora_ it can SEE at
            // that moment, and on a stage's first at-output apply that token does not
            // exist yet — the factors are applied, and only then does this function mint
            // the entry. Registering it unpinned left it evictable for the whole
            // encode/denoise it decorates, and with evict_priority 0.10 it is the
            // lowest-scored thing on the card, i.e. the first victim. Its unload hook
            // strips the factors from the live modules, so the rest of the sampler would
            // run on a CLEAN UNet and the job would report success with the LoRA missing.
            //
            // adopt() is what keeps it balanced: the guard takes the pin and drops it on
            // release, so there is exactly one owner of this pin rather than a flag on
            // the tenancy that someone else has to remember to clear.
            tok_lora_ = card().register_model(std::move(e));
            if (hold) hold->adopt(card().cuda_index(), tok_lora_);
        }   // total > 0
    }   // life_->m scope
    // OUTSIDE life_->m — see the header comment: forget_model runs the unload
    // hook synchronously and the hook takes life_->m.
    forget_lora_victim_(victim);   // restores the token on a pinned decline
}

// SDXLPipeline::register_load is DELETED — it was dead, and it did not
// compile.
//
// It was the UNet's single-owner registration path. The UNet moved to a
// Model<Module> master (sdxl_components.cpp registers subkind="unet" now), and
// this was left behind with ZERO call sites. Because it is a template member,
// its body was never instantiated and therefore never type-checked — which hid
// the fact that its `(...)()` call passes a
// GpuLedger& to a parameter that became `Gpu&` during the ledger funnel. Any
// future edit that called it would have hit a confusing type error in code it
// did not write.
//
// That is exactly the "no dead function a future edit might extend" case, with
// the added twist that an uninstantiated template can rot silently. Worth
// remembering: a green build does NOT prove an unused template still compiles.

namespace {
// §7.6.2 process-wide content-addressed CLIP caches: a byte-identical CLIP-L/CLIP-G
// across checkpoints resolves to ONE refcounted GPU copy (keyed by content payload),
// so a checkpoint switch reuses the stock encoders instead of re-loading them and
// the scheduler's cross-checkpoint residency credit reflects a real reuse. The UNet
// stays per-pipeline (its payload is unique — never shares). NOTE deviation from
// register_load: no with_oom_recovery wrapper here (mirrors VAECache — the placement
// reservation covers the load; a true OOM propagates to the caller's recovery).

// WAIT OUT AN IN-FLIGHT RETIREMENT before retrying a missed load pin.
//
// The bug this fixes (prod 2026-08-16: maltose 8,124 misses, every one of them
// bouncing a job back to the bot as retryable). CardResidency::forget() sets
// retiring=true, drops the row lock, runs the owner's unload hook, and only
// THEN erases the row. pin() refuses a retiring row, and copy_on() keeps
// handing back that same row for as long as it exists — so the retry loop
// re-acquired the identical doomed token and burned all three attempts inside
// a single millisecond (the logs show three (N of 3) lines sharing one
// timestamp to the ms), then threw. The retry was structurally incapable of
// succeeding: nothing it did could change the answer in the time it allowed.
//
// Waiting makes the retry mean something, and BOTH ways the hook can end are
// good outcomes for us:
//   released  -> the row is erased, copy_on materialises a fresh copy, and the
//                new row's pin lands.
//   declined  -> the owner still holds the module, retiring goes back to false,
//                and the SAME token becomes pinnable again.
// Absent (already erased) returns immediately — that is the stale-token case,
// which wants a reload, not a wait.
//
// Bounded because an unload hook is not required to be prompt and a wedged one
// must not wedge a stage. On expiry we retry anyway: the caller still has its
// attempt budget, and a genuinely stuck row will exhaust it and fail retriable,
// which is the honest answer.
void await_retire(int dev, TenantId t) {
    using namespace std::chrono;
    constexpr auto kBudget = milliseconds(2000);
    constexpr auto kPoll   = milliseconds(2);
    const auto deadline = steady_clock::now() + kBudget;
    CardResidency& r = residency_of(dev);
    if (!r.is_retiring(t)) return;
    while (steady_clock::now() < deadline) {
        std::this_thread::sleep_for(kPoll);
        if (!r.is_retiring(t)) return;
    }
    spdlog::warn("[residency] dev={} token={} still retiring after {} ms — "
                 "retrying anyway", dev, static_cast<unsigned long long>(t),
                 kBudget.count());
}

// ---- WEIGHT-TEAR CHECKSUM (job 31823940) --------------------------------
// A strided bit-pattern sample of the resident device weights. Bit-pattern,
// not value: the tear class delivers foreign bytes that often decode as
// perfectly finite floats, and NaN payloads must compare unequal to
// themselves' float form. One host sync per call (the final item()), a few
// ms on the UNet — paid once per manager-cold acquire, which is the exact
// window the 31823940 tear survived twice.
std::uint64_t sample_hash_of(const torch::nn::Module& m, torch::Device dev) {
    torch::NoGradGuard ng;
    c10::cuda::CUDAGuard g(dev);
    std::vector<torch::Tensor> sums;
    sums.reserve(512);
    std::int64_t i = 0;
    for (const auto& p : m.parameters(/*recurse=*/true)) {
        if (!p.defined() || !p.is_cuda()) continue;
        const std::int64_t n = p.numel();
        if (n == 0) continue;
        auto sample = p.detach().reshape({-1})
                       .index({torch::indexing::Slice(0, n, 64)});
        torch::Tensor bits;
        switch (sample.element_size()) {
            case 1: bits = sample.view(torch::kInt8);  break;
            case 2: bits = sample.view(torch::kInt16); break;
            case 4: bits = sample.view(torch::kInt32); break;
            case 8: bits = sample.view(torch::kInt64); break;
            default: continue;
        }
        // Position-weighted so two tensors exchanging bytes cannot cancel.
        sums.push_back(bits.sum() * (2 * i + 1));
        ++i;
    }
    if (sums.empty()) return 0x9e3779b97f4a7c15ull;
    const auto total = torch::stack(sums).sum().item<std::int64_t>();
    return 0x9e3779b97f4a7c15ull ^ static_cast<std::uint64_t>(total);
}

// On a confirmed tear the caller drops the WHOLE card slot (drop_from), not
// one lane's handle — deliberate: the copy is shared, so torn bytes are torn
// for every lane, and letting peers keep reading them is strictly worse than
// the cold-reload storm the drop costs. False positives are bounded by the
// writer-epoch gate. Audit M-5 disposed.
//
// Verify-or-stamp for one shared component copy. Returns false ONLY on a
// CONFIRMED tear: the resident bytes changed while writer_epoch — bumped by
// every exclusive fence_acquire, i.e. every legitimate mutation intent
// (LoRA apply/clear, bake, restore) — did not. A changed epoch or a fresh
// materialisation re-stamps instead of verifying, so legitimate writes can
// never read as tears. The shared lock held across the hash keeps a writer
// from starting mid-sample; the read fence orders the sample after a peer
// lane's still-in-flight load writes.
bool verify_or_stamp_weights(const char* what, torch::Device dev,
                             const torch::nn::Module& m,
                             const DeviceCopy& copy,
                             const std::shared_ptr<std::shared_mutex>& mu,
                             bool fresh) {
    const auto& st = copy.weight_stamp();
    if (!st) return true;
    std::shared_lock<std::shared_mutex> lk;
    if (mu) lk = std::shared_lock<std::shared_mutex>(*mu);
    fence_acquire(mu, dev, /*exclusive=*/false);
    const std::uint64_t ep = writer_epoch(mu);
    std::uint64_t h = 0;
    try {
        h = sample_hash_of(m, dev);
    } catch (const std::exception& e) {
        // A dying context must degrade to "unverified", never to a spurious
        // tear or a thrown getter.
        spdlog::warn("[{}] weight-stamp hash failed on {} — skipping: {}",
                     dev.str(), what, e.what());
        return true;
    }
    if (!fresh && st->stamped.load(std::memory_order_acquire) &&
        st->epoch.load(std::memory_order_acquire) == ep) {
        const std::uint64_t want = st->hash.load(std::memory_order_acquire);
        if (want != h) {
            spdlog::error("[{}] WEIGHT TEAR CONFIRMED on {}: resident bytes "
                          "changed with no writer (stamp {:016x} != now "
                          "{:016x}, epoch {}) — dropping copy for cold "
                          "re-materialise",
                          dev.str(), what, want, h, ep);
            return false;
        }
        return true;
    }
    st->hash.store(h, std::memory_order_release);
    st->epoch.store(ep, std::memory_order_release);
    st->stamped.store(true, std::memory_order_release);
    return true;
}
}  // namespace

CLIPLEncoder& SDXLPipeline::get_clip_l() {
  // PIN-OR-RETRY (prod 2026-08-16 NaN storm). This pin used to be taken
  // blind: when the row retired between copy_on and here, the encoder ran
  // UNPINNED, a concurrent same-layout load could refill its slot mid-encode,
  // and the context came out NaN/garbage — feeding the denoise a NaN latent
  // (the run226 class) or silently wrong conditioning. ensure_vram's
  // displaced-guard cannot catch this: it runs BEFORE the stage's cold loads.
  // A missed pin here re-acquires a FRESH copy (the master re-materialises
  // once the raced eviction completes, and the new row's pin lands); after 3
  // misses fail honestly-retriable, same as the displaced-guard's fatal path.
  // A confirmed weight TEAR drops the copy (drop_from) but that alone leaves
  // the residency row live and billed at full size (round-6 audit): the
  // tenancy hook cannot be run while our local `copy` still shares the
  // module's control block (holders_on > 0 -> decline). Stash the token and
  // retire it at the top of the NEXT pass, once copies_ is erased and the
  // local copy destroyed — weak.lock() then fails and the hook grants.
  TenantId torn_tok = kNoTenant;
  for (int attempt = 0; ; ++attempt) {
    if (torn_tok != kNoTenant) {
        (void)card().unload_model(torn_tok);   // row of the torn copy dropped last pass
        torn_tok = kNoTenant;
    }
    // See get_unet: the fence must fire only on a real WRITE. Gating on
    // clip_l_loaded_ was the fence-clobber bug: release_clip_handles resets
    // that flag every job while the shared copy stays warm, so every job
    // start republished a fence on its own idle stream over a peer lane's
    // live one. copy_on's fresh bit is the truth.
    bool clip_l_fresh = false;
    if (!clip_l_loaded_) {
        if (!sdxl_ckpt_)
            throw std::runtime_error("SDXLPipeline::get_clip_l: no SDXLCheckpoint bound");
        std::string lbl = label_;
        double evp = 1.0;
        if (!sdxl_ckpt_->resolved_lora_sig.empty()) {
            lbl = baked_label(label_, sdxl_ckpt_->resolved_lora_sig);
            evp = baked_evict_priority_;
        }
        // Identity is the checkpoint's CLIP-L payload, so two merges that ship
        // the same text encoder share one master and one residency entry.
        const ContentKey key{ModelRef{ModelFamily::SDXL, ModelSubkind::SdxlClipL, lbl},
                             sdxl_ckpt_->clip_l_payload};
        auto model = clip_l_store().get_or_produce(key, lbl, inference_dtype_, evp,
                                                   sdxl_ckpt_, "clip_l");
        Gpu& card      = Gpus::instance().card(device_.index());
        // ONE owning snapshot — see get_unet for why four separate lookups was a
        // race rather than four reads of the same thing.
        const DeviceCopy copy = model->copy_on(card);
        clip_l_fresh   = copy.freshly_materialised();
        // PIN BEFORE VERIFY/PUBLISH — the UNet's load-handoff fix (get_unet's
        // 'PIN BEFORE PUBLISH' block), applied to the encoder it was still
        // missing from. The pin used to land only at the tail of this
        // function, AFTER the checksum walk and the life_->m publish, so a
        // freshly-registered CLIP-L sat pins=0 for that whole span — and
        // Episode 5 measured a backstop eviction taking one 20 ms after a
        // peer lane loaded it, encode kernels already enqueued. Pinning off
        // the copy's own token here shrinks the unpinned gap to the copy_on
        // return itself; the miss path is the same pin-or-retry ladder as
        // everywhere else in this file.
        load_pin_clip_l_ = Gpus::instance().card(device_.index()).pin(
            std::vector<TenantId>{copy.token()});
        if (copy.token() && load_pin_clip_l_.count() == 0) {
            spdlog::warn("[{}] CLIP-L load pin did NOT land on token {} — the "
                         "row was already retiring at copy_on return ({} of 3)",
                         device_.str(), copy.token(), attempt + 1);
            if (attempt >= 2)
                throw std::runtime_error(
                    "CLIP_L weights displaced during load (slot refilled by a "
                    "concurrent load) — retriable, reload on retry");
            await_retire(device_.index(), copy.token());
            continue;
        }
        // WEIGHT-TEAR CHECKSUM: stamp a fresh materialisation, verify a warm
        // reattach. The 31823940 tear survived two warm encodes because
        // nothing compared the resident bytes against anything; this does,
        // and converts the next incident from failed jobs into one cold
        // reload. See verify_or_stamp_weights. Runs with the load pin
        // already held, so the bytes cannot be refilled mid-sample.
        if (!verify_or_stamp_weights("CLIP-L", device_,
                                     *copy.as<CLIPLEncoder>(), copy,
                                     copy.mutation_mu_ptr(), clip_l_fresh)) {
            load_pin_clip_l_ = TenancyPins{};   // release before the drop
            if (attempt >= 2)
                throw std::runtime_error(
                    "CLIP_L resident weights torn (checksum mismatch with no "
                    "writer) — retriable, cold reload on retry");
            torn_tok = copy.token();   // retired at the top of the next pass (round-6)
            model->drop_from(card);
            continue;
        }
        // Publish under life_->m — the LoRA unload hook reads these exact
        // fields from a foreign evictor thread. Scoped to the ASSIGNMENTS, never
        // across the load above, so an evictor is not blocked for seconds.
        std::lock_guard<std::mutex> _life_lk(life_->m);
        clip_l_        = copy.as<CLIPLEncoder>();
        tok_clip_l_    = copy.token();
        // CLIP LoRA is ALWAYS at-output — there is no CLIP equivalent of the
        // UNet's per-stack baked master — so this shared copy is mutated on
        // every at-output and GPU-bake job. See access_clip_l.
        clip_l_mu_     = copy.mutation_mu_ptr();
        clip_l_sig_    = copy.applied_lora_sig_ptr();
        clip_l_loaded_ = true;
    }
    // PUBLISH THE WRITER FENCE — see the block comment over the UNet's,
    // including why this is conditional on an actual materialisation.
    // (Writer fence: recorded at the tail of ClipModel::materialise, where the
    // write happens — round-6. clip_l_fresh still gates the checksum stamp.)
    if (!tok_clip_l_) return clip_l_;
    card().touch_model(tok_clip_l_);
    // Pin handoff (see load_pin_unet_): outside life_->m, released when
    // a stage pin covering CLIP_L lands. On the fresh path the copy_on-time
    // pin above already holds this exact token — re-pinning would be a
    // refcount no-op that COSTS a stream synchronize (TenancyPins move-assign
    // releases the old guard, and release() syncs when non-empty), so skip
    // it. The warm path (loaded flag set at entry, no copy-time pin) still
    // takes the guard here against the inter-job gap.
    if (load_pin_clip_l_.holds(tok_clip_l_)) return clip_l_;
    load_pin_clip_l_ = Gpus::instance().card(device_.index()).pin(
        std::vector<TenantId>{tok_clip_l_});
    if (load_pin_clip_l_.count() > 0) return clip_l_;
    spdlog::warn("[{}] CLIP-L load pin did NOT land on token {} — row retired "
                 "at load ({} of 3)", device_.str(), tok_clip_l_, attempt + 1);
    if (attempt >= 2)
        throw std::runtime_error(
            "CLIP_L weights displaced during load (slot refilled by a "
            "concurrent load) — retriable, reload on retry");
    await_retire(device_.index(), tok_clip_l_);
    // ONLY this encoder's handle. release_clip_handles() here nulled the
    // SIBLING holder too, invalidating a clip_g reference a caller may
    // already hold — see release_clip_l_handle's header note.
    release_clip_l_handle();
  }
}

CLIPGEncoder& SDXLPipeline::get_clip_g() {
  // PIN-OR-RETRY — see get_clip_l. A displaced CLIP-G is the WORST of the
  // four: wrong conditioning at a valid-looking output, no tripwire.
  // A confirmed weight TEAR drops the copy (drop_from) but that alone leaves
  // the residency row live and billed at full size (round-6 audit): the
  // tenancy hook cannot be run while our local `copy` still shares the
  // module's control block (holders_on > 0 -> decline). Stash the token and
  // retire it at the top of the NEXT pass, once copies_ is erased and the
  // local copy destroyed — weak.lock() then fails and the hook grants.
  TenantId torn_tok = kNoTenant;
  for (int attempt = 0; ; ++attempt) {
    if (torn_tok != kNoTenant) {
        (void)card().unload_model(torn_tok);   // row of the torn copy dropped last pass
        torn_tok = kNoTenant;
    }
    // See get_clip_l: the fence gates on copy_on's fresh bit, never on the
    // per-pipeline loaded flag that resets every job.
    bool clip_g_fresh = false;
    if (!clip_g_loaded_) {
        if (!sdxl_ckpt_)
            throw std::runtime_error("SDXLPipeline::get_clip_g: no SDXLCheckpoint bound");
        std::string lbl = label_;
        double evp = 1.0;
        if (!sdxl_ckpt_->resolved_lora_sig.empty()) {
            lbl = baked_label(label_, sdxl_ckpt_->resolved_lora_sig);
            evp = baked_evict_priority_;
        }
        const ContentKey key{ModelRef{ModelFamily::SDXL, ModelSubkind::SdxlClipG, lbl},
                             sdxl_ckpt_->clip_g_payload};
        auto model = clip_g_store().get_or_produce(key, lbl, inference_dtype_, evp,
                                                   sdxl_ckpt_, "clip_g");
        Gpu& card      = Gpus::instance().card(device_.index());
        // ONE owning snapshot — see get_unet.
        const DeviceCopy copy = model->copy_on(card);
        clip_g_fresh   = copy.freshly_materialised();
        // PIN BEFORE VERIFY/PUBLISH — see get_clip_l: the load pin lands at
        // the copy_on return, not after the checksum + publish, closing the
        // pins=0 span the backstop's hot-eviction incident rode.
        load_pin_clip_g_ = Gpus::instance().card(device_.index()).pin(
            std::vector<TenantId>{copy.token()});
        if (copy.token() && load_pin_clip_g_.count() == 0) {
            spdlog::warn("[{}] CLIP-G load pin did NOT land on token {} — the "
                         "row was already retiring at copy_on return ({} of 3)",
                         device_.str(), copy.token(), attempt + 1);
            if (attempt >= 2)
                throw std::runtime_error(
                    "CLIP_G weights displaced during load (slot refilled by a "
                    "concurrent load) — retriable, reload on retry");
            await_retire(device_.index(), copy.token());
            continue;
        }
        // WEIGHT-TEAR CHECKSUM — see get_clip_l. Runs with the load pin held.
        if (!verify_or_stamp_weights("CLIP-G", device_,
                                     *copy.as<CLIPGEncoder>(), copy,
                                     copy.mutation_mu_ptr(), clip_g_fresh)) {
            load_pin_clip_g_ = TenancyPins{};   // release before the drop
            if (attempt >= 2)
                throw std::runtime_error(
                    "CLIP_G resident weights torn (checksum mismatch with no "
                    "writer) — retriable, cold reload on retry");
            torn_tok = copy.token();   // retired at the top of the next pass (round-6)
            model->drop_from(card);
            continue;
        }
        // Publish under life_->m — the LoRA unload hook reads these exact
        // fields from a foreign evictor thread. Scoped to the ASSIGNMENTS, never
        // across the load above, so an evictor is not blocked for seconds.
        std::lock_guard<std::mutex> _life_lk(life_->m);
        clip_g_        = copy.as<CLIPGEncoder>();
        tok_clip_g_    = copy.token();
        clip_g_mu_     = copy.mutation_mu_ptr();
        clip_g_sig_    = copy.applied_lora_sig_ptr();
        clip_g_loaded_ = true;
    }
    // PUBLISH THE WRITER FENCE — see the block comment over the UNet's,
    // including why this is conditional on an actual materialisation.
    // (Writer fence: recorded at the tail of ClipModel::materialise — round-6.)
    if (!tok_clip_g_) return clip_g_;
    card().touch_model(tok_clip_g_);
    // Fresh path already holds the copy_on-time pin — see get_clip_l's tail.
    if (load_pin_clip_g_.holds(tok_clip_g_)) return clip_g_;
    load_pin_clip_g_ = Gpus::instance().card(device_.index()).pin(
        std::vector<TenantId>{tok_clip_g_});
    if (load_pin_clip_g_.count() > 0) return clip_g_;
    spdlog::warn("[{}] CLIP-G load pin did NOT land on token {} — row retired "
                 "at load ({} of 3)", device_.str(), tok_clip_g_, attempt + 1);
    if (attempt >= 2)
        throw std::runtime_error(
            "CLIP_G weights displaced during load (slot refilled by a "
            "concurrent load) — retriable, reload on retry");
    await_retire(device_.index(), tok_clip_g_);
    // ONLY this encoder's handle. The old release_clip_handles() nulled
    // clip_l_ too, and encode_prompts_only had already bound `auto& clip_l
    // = get_clip_l()` — a successful CLIP-G retry then returned into an
    // encode against an EMPTY clip_l holder: the 3x-ever "Accessing empty
    // ModuleHolder" crash right after this very warn line. The batch path
    // (generate_batch) holds the same reference shape.
    release_clip_g_handle();
  }
}

SDXLUNet& SDXLPipeline::get_unet() {
  // PIN-OR-RETRY (prod 2026-08-16 NaN storm, maltose: 4,508 missed pins /
  // 3,047 NaN decode failures in one day). The miss path here used to WARN
  // AND PROCEED: the retiring copy was published, the denoise ran on an
  // unpinned slot, and the next same-layout cold load REFILLED it mid-forward
  // — x_final NaN, the exact run121 mechanism, at storm scale because the
  // displacement churn keeps every card evicting. The displaced-guard in
  // ensure_vram_for_stage cannot catch this case: it runs BEFORE the stage's
  // cold load. A missed pin now re-acquires a fresh copy — after the raced
  // eviction completes, the master re-materialises and the new row's pin
  // lands — and after 3 misses fails honestly-retriable instead of ever
  // sampling foreign bytes.
  // A confirmed weight TEAR drops the copy (drop_from) but that alone leaves
  // the residency row live and billed at full size (round-6 audit): the
  // tenancy hook cannot be run while our local `copy` still shares the
  // module's control block (holders_on > 0 -> decline). Stash the token and
  // retire it at the top of the NEXT pass, once copies_ is erased and the
  // local copy destroyed — weak.lock() then fails and the hook grants.
  TenantId torn_tok = kNoTenant;
  for (int attempt = 0; ; ++attempt) {
    if (torn_tok != kNoTenant) {
        (void)card().unload_model(torn_tok);   // row of the torn copy dropped last pass
        torn_tok = kNoTenant;
    }
    // GPU-RESIDENT bake: if the stack pending for this request differs from what is currently merged into
    // the resident unet_ (a different LoRA set, or clean vs baked), the resident weights are dirty for this
    // job — drop them so the block below reloads the CLEAN UNet and re-bakes. A matching sig reuses the
    // resident baked UNet with NO reload and NO re-bake (the whole point of keeping it resident + tracked).
    // A stack change no longer means "reload clean + rebake". Each whole stack is
    // its own keyed master, so switching back to a stack that is still resident is
    // a hit: no ~5 GiB H2D, no ~2.1 s bake. Just drop THIS manager's handle so the
    // lookup below resolves the variant the request actually wants.
    if (unet_loaded_ && pending_bake_sig_ != unet_baked_sig_) {
        spdlog::info("[{}] UNet stack changed ('{}' -> '{}') — switching variant",
                     device_.str(), unet_baked_sig_, pending_bake_sig_);
        release_unet_handle();
    }
    // Did THIS call actually WRITE? The old test — the per-pipeline
    // unet_loaded_ flag — answered a different question: "was THIS MANAGER's
    // handle cold", which release_unet_handle makes true every variant switch
    // and release_clip_handles' siblings make true every job, while the
    // SHARED copy stays warm. A manager-cold/copy-warm reacquire then
    // published a fence for writes that never happened. copy_on's fresh bit
    // is the truth; see the writer-fence block comment below.
    bool unet_fresh = false;
    if (!unet_loaded_) {
        std::string lbl = label_;
        double evp = 1.0;
        if (!pending_bake_sig_.empty()) {
            lbl = baked_label(label_, pending_bake_sig_);
            evp = baked_evict_priority_;   // <1.0 → baked variants evict first
        }
        if (!sdxl_ckpt_)
            throw std::runtime_error("SDXLPipeline::get_unet: no SDXLCheckpoint bound");
        if (pending_bake_sig_.empty() && !sdxl_ckpt_->resolved_lora_sig.empty()) {
            lbl = baked_label(label_, sdxl_ckpt_->resolved_lora_sig);
            evp = baked_evict_priority_;
        }
        // One master per (base weights, WHOLE stack). The clean UNet and every
        // distinct stack coexist and evict independently, so returning to a stack
        // that is still resident costs nothing.
        const ContentKey key = unet_content_key(sdxl_ckpt_->unet_payload,
                                                pending_bake_sig_, inference_dtype_, lbl);
        auto model = unet_store().get_or_produce(key, lbl, inference_dtype_, evp,
                                                 sdxl_ckpt_, pending_bake_stack_,
                                                 pending_bake_sig_);
        Gpu& card       = Gpus::instance().card(device_.index());
        // ONE owning snapshot, then read all four fields out of it. This used to
        // be four separate lookups (module_on / device_token_on / mutation_mu_on /
        // applied_lora_sig_on), each retaking the master's lock, so an eviction
        // landing between them could leave the manager holding a module from one
        // copy and a token or guard from another -- or from none. copy_on() takes
        // the handle once, under that lock, and keeps the weights alive.
        const DeviceCopy copy = model->copy_on(card);
        unet_fresh = copy.freshly_materialised();
        // PIN BEFORE PUBLISH (the handoff's real window, measured): the tail
        // pin sat after this life_->m scope, and that lock can stall tens of
        // ms behind a foreign evictor's hook — long enough for a concurrent
        // same-layout plan_fill to see pins=0 and take the slot (2 UNet
        // displacements in 14 jobs on the flipped soak, WITH the tail pin).
        // Pinning off the copy's token right here shrinks the unpinned gap
        // to the copy_on return itself.
        load_pin_unet_ = Gpus::instance().card(device_.index()).pin(
            std::vector<TenantId>{copy.token()});
        // copy.token() guard, same as the encoders': a tokenless copy (no
        // residency on this card) has nothing to pin, and reading its empty
        // guard as a displacement would drive a healthy load into the retry
        // ladder for a row that never existed.
        if (copy.token() && load_pin_unet_.count() == 0) {
            spdlog::warn("[{}] UNet load pin did NOT land on token {} — the "
                         "row was already retiring at copy_on return "
                         "({} of 3)",
                         device_.str(), copy.token(), attempt + 1);
            if (attempt >= 2)
                throw std::runtime_error(
                    "UNet weights displaced during load (slot refilled by a "
                    "concurrent load) — retriable, reload on retry");
            // NOT published: `copy` destructs here, the master re-materialises
            // on the next pass, and the fresh row's pin can land -- but only
            // AFTER the retirement we just lost to has actually finished.
            // Without the wait, copy_on() hands back this very row again and
            // the loop spins out its whole budget inside one millisecond.
            await_retire(device_.index(), copy.token());
            continue;
        }
        // WEIGHT-TEAR CHECKSUM — see get_clip_l. Runs with the load pin
        // already held, so the bytes cannot be refilled mid-sample.
        if (!verify_or_stamp_weights("UNet", device_,
                                     *copy.as<SDXLUNet>(), copy,
                                     copy.mutation_mu_ptr(), unet_fresh)) {
            load_pin_unet_ = TenancyPins{};   // release before the drop
            if (attempt >= 2)
                throw std::runtime_error(
                    "UNet resident weights torn (checksum mismatch with no "
                    "writer) — retriable, cold reload on retry");
            torn_tok = copy.token();   // retired at the top of the next pass (round-6)
            model->drop_from(card);
            continue;
        }
        // Publish under life_->m — the LoRA unload hook reads these exact
        // fields from a foreign evictor thread. Scoped to the ASSIGNMENTS, never
        // across the load above, so an evictor is not blocked for seconds.
        std::lock_guard<std::mutex> _life_lk(life_->m);
        unet_           = copy.as<SDXLUNet>();
        tok_unet_       = copy.token();
        // Cache the SHARED copy's mutation guard: with parallel_stages > 1 both
        // lanes on this card hold this same UNet, and at-output LoRA writes into
        // it. See SDXLPipeline::lock_unet_for_lora.
        unet_mu_        = copy.mutation_mu_ptr();
        unet_sig_       = copy.applied_lora_sig_ptr();
        unet_baked_sig_ = pending_bake_sig_;
        unet_loaded_    = true;
    }
    // THE WRITER FENCE — THE fp8 MULTILANE NaN — IS NOW RECORDED AT THE TAIL
    // OF UnetModel::materialise, NOT HERE (round-6 audit).
    //
    // History: SDXL built the READER half of the cross-lane protocol and never
    // the writer half. LoraScope's fence_acquire waits on slot.writer_ev, which
    // is set ONLY by publish_writer_fence — and no SDXL path called it, so the
    // reader fence found an empty slot and "walked straight into a live copy"
    // (shared_module_guard.hpp). Lane A returned while its H2D restore and fp8
    // quantise kernels were still in flight on A's stream; lane B's first
    // forward read weights still being written: fp8 AND multilane, always
    // step 0, recovers on retry, whole rows NaN and never inf (e4m3 has no
    // infinity encoding).
    //
    // The first fix recorded the fence HERE, gated on copy_on's fresh bit. That
    // was too late: Model::ensure_locked_ publishes the copy and wakes waiters
    // BEFORE copy_on returns, and verify_or_stamp_weights above host-syncs, so
    // the event recorded here was already complete and peers had already
    // passed fence_acquire — safety rested on every load path happening to
    // host-sync. materialise() records it where the write is, on the loading
    // stream, before anyone can be handed the copy.
    if (tok_unet_) {
        card().touch_model(tok_unet_);
        // Fresh path already holds the copy_on-time pin on this exact token —
        // re-pinning is a refcount no-op that costs a stream synchronize in
        // the move-assign's release (see get_clip_l's tail).
        if (load_pin_unet_.holds(tok_unet_)) return unet_;
        // Pin handoff: hold the freshly-loaded UNet until a stage's own pin
        // lands (released in ensure_vram_for_stage). Taken OUTSIDE life_->m —
        // pinning takes the residency lock, and an evictor holding it may be
        // about to take life_->m in the unload hook. Move-assign releases any
        // prior load pin on this lane.
        load_pin_unet_ = Gpus::instance().card(device_.index()).pin(
            std::vector<TenantId>{tok_unet_});
        if (load_pin_unet_.count() == 0) {
            // WARM-handle twin of the miss above: the copy this manager cached
            // retired between jobs (inter-job gap — nothing holds a pin then).
            // Proceeding would run the denoise on an unpinned, refillable slot.
            spdlog::warn("[{}] warm UNet re-pin did NOT land on token {} — "
                         "copy retired between jobs ({} of 3)",
                         device_.str(), tok_unet_, attempt + 1);
            if (attempt >= 2)
                throw std::runtime_error(
                    "UNet weights displaced during load (slot refilled by a "
                    "concurrent load) — retriable, reload on retry");
            await_retire(device_.index(), tok_unet_);
            release_unet_handle();
            continue;
        }
    }
    return unet_;
  }
}

// A guard over a component that is not loaded has nothing to protect, but must
// still be a VALID lock object -- returning a disengaged unique_lock would make
// every caller write `if (lk)`. Fall back to a per-manager mutex instead: it is
// uncontended (one CM per lane) and keeps the call sites unconditional.
// Null handles (component not loaded) yield a scope that locks nothing: there
// is no shared copy to protect yet, and the load itself is already single-
// flighted by Model::on()'s per-card latch.
LoraScope SDXLPipeline::access_unet(const std::string& want_sig) {
    // CALIBRATION EXCLUSIVITY (nan-fp8-multilane B2). While any promoted fp8
    // layer is still calibrating, EVERY forward mutates shared module state
    // (per-lane running activation max, freeze counters, the frozen scale
    // itself), so the sig-match "read-only" shared path is a lie for this
    // window: two lanes calibrating one shared copy are concurrent writers.
    // Hold Exclusive until every layer froze; after that (one calib
    // generation, or a cache hit restoring frozen scales at load) the walk
    // finds nothing and full sharing resumes.
    //
    // The unlocked walk is sound against calibration ONSET: calibrating flips
    // false->true only inside install_fp8_calibration / quantize promotion,
    // which run inside materialise() — before any lane's copy_on returns a
    // handle to walk. The only transition a concurrent forward can cause is
    // calibrating->frozen, and reading the stale `true` merely takes
    // Exclusive once more than needed (safe direction). Audit M-3 disposed:
    // no lock needed here.
    bool calibrating = false;
    if (unet_loaded_ && !unet_.is_empty()) {
        for (const auto& m : unet_->modules(/*include_self=*/false)) {
            const auto* lin = dynamic_cast<const foxburrow::nn::LinearImpl*>(m.get());
            if (lin && lin->fp8_ready() && lin->fp8_calibrating()) {
                calibrating = true;
                break;
            }
        }
    }
    return LoraScope(unet_mu_, unet_sig_, want_sig, calibrating);
}

LoraScope SDXLPipeline::access_clip_l(const std::string& want_sig) {
    return LoraScope(clip_l_mu_, clip_l_sig_, want_sig);
}

LoraScope SDXLPipeline::access_clip_g(const std::string& want_sig) {
    return LoraScope(clip_g_mu_, clip_g_sig_, want_sig);
}

AutoencoderKL SDXLPipeline::get_vae() {
    // Delegated to the global VAECache. Two flavors share the same cache:
    //   override → keyed by SafetensorsFile*, qualifier=""
    //   embedded → keyed by &SDXLCheckpoint::vae (Weights*), qualifier="embedded"
    // The cache handles GpuLedger registration + measurement; pinning
    // the source (SafetensorsFile or SDXLCheckpoint shared_ptr) is held in
    // the entry so the VAE stays valid even if the upstream cache evicts
    // the checkpoint while this VAE is still resident.
  // PIN-OR-RETRY — see get_clip_l. A displaced VAE decodes a wrong-but-
  // plausible image the tripwire cannot see; the retry re-fetches from the
  // cache (fresh copy once the raced eviction completes).
  for (int attempt = 0; ; ++attempt) {
    LoadedVAE handle;
    if (vae_override_) {
        // Name the VAE timing rows by the forced VAE itself (not the checkpoint) — the gpu_runner
        // reads this via stage_compute_model_or() for VAE-kind compute rows ONLY. This used to be
        // the GENERAL set_stage_model override, and get_vae also runs inside non-VAE stages
        // (img2img init encode during a denoise), which relabeled every later row of that stage —
        // job 31956731 (lactose) logged LOAD_UNET and DENOISE_BASE rows as "sdxl-vae-fp16-fix".
        set_stage_vae_model(vae_override_->path().stem().string());
        handle = global_vae_cache().get(
            vae_override_, "", device_, label_, vae_dtype_override_);
    } else if (sdxl_ckpt_ && sdxl_ckpt_->vae) {
        handle = global_vae_cache().get_embedded(
            sdxl_ckpt_, device_, label_, vae_dtype_override_);
    } else {
        throw std::runtime_error(
            "SDXLPipeline::get_vae: no override VAE and no embedded VAE "
            "on the bound SDXLCheckpoint (checkpoint cached with "
            "want_embedded_vae=false; ad-hoc embedded reload NYI)");
    }
    tok_vae_ = handle.token;   // remember for ensure_vram_for_stage / OOM active
    if (!tok_vae_) return handle.model;
    load_pin_vae_ = Gpus::instance().card(device_.index()).pin(
        std::vector<TenantId>{tok_vae_});
    if (load_pin_vae_.count() > 0) return handle.model;
    spdlog::warn("[{}] VAE load pin did NOT land on token {} — row retired "
                 "at load ({} of 3)", device_.str(), tok_vae_, attempt + 1);
    if (attempt >= 2)
        throw std::runtime_error(
            "VAE weights displaced during load (slot refilled by a "
            "concurrent load) — retriable, reload on retry");
    await_retire(device_.index(), tok_vae_);
    tok_vae_ = kNoTenant;   // stale token names nothing we own
  }
}

// LOCKING CONTRACT (rewritten, audit L3 — the old text was stale three
// ways): the release_* family no longer mutates the shared device copy
// (release_unet_handle explicitly does NOT clear_loras any more — see its
// own comment), so none of them require the UNet guard. That is
// load-bearing: SDXLPipeline::HandleScope calls all three during unwind
// with no guard held, and the call-site census is "every scoped exit
// path", not the two sites the old comment enumerated.
//
// Residual, stated rather than papered over: a request with NO at-output LoRAs
// holds the guard in SHARED mode, and the terminal-OOM path can reach
// invalidate_loaded() -> clear_loras_all() from there, writing under a shared
// lock. It writes only the "no factors" state, and OOM recovery is already a
// stop-the-world event on that card, but it is a real gap if GPU-split is
// enabled. Closing it needs the OOM path to escalate the guard, which cannot be
// done while the impl holds it.
void SDXLPipeline::release_load_pins() {
    // Load-time holds only — the module handles, tokens and loaded flags all
    // stay. No life_->m needed: TenancyPins release takes the residency lock
    // only, same as the first line of release_unet_handle below.
    load_pin_unet_   = TenancyPins{};
    load_pin_clip_l_ = TenancyPins{};
    load_pin_clip_g_ = TenancyPins{};
    load_pin_vae_    = TenancyPins{};
}

// THE AT-OUTPUT ROW FOLLOWS THE HANDLE. Called under life_->m by every
// release_*_handle; returns the tenant the CALLER must forget OUTSIDE the
// lock (forget_model runs the unload hook synchronously and the hook takes
// life_->m — the same deferral register_lora_residency documents).
//
// Why the row must go when the handle goes, against the argument the
// release functions used to make ("the factors really are resident on the
// shared copy, so reporting them freed under-counts the card"):
//
//   The unload hook (register_lora_residency's `clear_one`) can only clear
//   the factors through the handle. Once the handle is released it declines
//   — and it is PINNED for exactly the window in which the handle is held.
//   So the row is never simultaneously unpinned and clearable: it declines
//   on every eviction attempt for the rest of the pipeline's life. That is
//   not a theory. maltose dev=8, 2026-09-04: 17 pipelines, 17 "*.at_output"
//   rows, 3481 MiB claimed, every one DECLINED on every sweep for up to 12
//   hours, 646,828 decline lines in three days on that card alone — while
//   the arena reported 34 MiB live. The bytes were long gone (the shared
//   copies had been evicted, and their factors with them); the rows were
//   phantoms, quoted FIRST by the eviction market because a small single
//   cover is the cheapest quote, declining every time, and making every
//   reclaim on the card read "0 MiB freed".
//
//   The under-count the old argument feared is real but bounded and
//   self-correcting: while the shared copy stays resident its factors are
//   unbilled (tens to a few hundred MiB per model), and the moment the copy
//   is evicted — which its own row permits, normally — the factors go with
//   it. A permanent phantom row is neither bounded nor self-correcting.
//
// A forget that fails because a stage's TenancyPins still holds the token
// (release_clip_handles runs mid-stage, before get_unet) leaves tok_lora_
// set, so the next release retries; the last release of a stage runs after
// its pins drop (HandleScope is declared before the pins), and
// destroy_components covers a pipeline that never releases again.
// THE DEFERRED FORGET, WITH THE TOKEN RESTORED ON A DECLINE. The first form
// swapped tok_lora_ out BEFORE the forget outcome was known; on the pinned
// decline — the NORMAL case, because release_clip_handles runs mid-stage
// while the stage's TenancyPins still holds the row — the manager lost its
// only reference and the row survived as an orphan: no later release could
// retry (both slots 0, tok_lora_ == kNoTenant), and the next apply
// re-adopted the orphan by NAME while a concurrent forget could strip the
// freshly applied factors (round-4 audit, HIGH). Now a declined forget hands
// the token back, so the next release retries; the last release of a stage
// runs after its pins drop, and destroy_components covers a pipeline that
// never releases again. Called OUTSIDE life_->m (the hook takes it).
void SDXLPipeline::forget_lora_victim_(TenantId victim) {
    if (victim == kNoTenant) return;
    // PINNED = EXPECTED, NOT A WEDGE. release_clip_handles runs mid-stage
    // while the stage's TenancyPins still holds the row, so the forget
    // would decline every time and gpu.cpp would print "DECLINED
    // retirement" — the very line that exists to make real wedges visible —
    // once or twice per LoRA job. Check first and restore quietly; the pin
    // is advisory (it can drop right after), and a lost race only costs the
    // same warn we would have printed anyway.
    bool forgot = false;
    const bool pinned = card().model_pinned(victim);
    if (!pinned) (void)card().unload_model(victim, &forgot);
    // A PIN AT DESTROY IS A LEAK, and the quiet pre-check must not hide the
    // one signal a leaked at-output pin has left (the 646,828-line class
    // this file's notes cite). No stage can legitimately hold the row once
    // the pipeline is being destroyed, so say so. Fires once per release
    // path that finds the pin still held (a few lines per destroy, since
    // each restore hands the token to the next release) — count leaks by
    // tenant, not by line.
    bool alive_now = true;
    { std::lock_guard<std::mutex> lk(life_->m); alive_now = life_->alive; }
    if (pinned && !alive_now)
        spdlog::warn("[cuda:{}] at-output row {} still PINNED at destroy — "
                     "leaked pin, row will not retire until the holder drops",
                     device_.index(), victim);
    if (forgot) return;                       // granted, or already gone
    std::lock_guard<std::mutex> _life_lk(life_->m);
    // Still ours. Restore only if a register did not land in the gap.
    if (tok_lora_ == kNoTenant) tok_lora_ = victim;
}

TenantId SDXLPipeline::drop_lora_slot_locked_(LoraSlot slot) {
    lora_slot_bytes_[static_cast<int>(slot)] = 0;
    const std::size_t total = lora_slot_bytes_[0] + lora_slot_bytes_[1];
    if (tok_lora_ == kNoTenant) return kNoTenant;
    if (total == 0) {
        // ZERO THE ROW'S BYTES BEFORE HANDING IT OVER. The hook grants
        // without clearing anything (both slots zero), and the retire then
        // returned the row's STALE bytes as "freed" into every reclaim
        // ladder's tally — the "0 MiB freed" pathology inverted: a market
        // that believed it had freed 125 MiB it had not, and passed over a
        // genuinely evictable component (round-5 audit). Result ignored:
        // a false here means the row is gone or retiring, and the forget
        // below reports that itself.
        (void)card().set_model_bytes(tok_lora_, 0);
        TenantId victim = kNoTenant;
        std::swap(victim, tok_lora_);
        return victim;
    }
    // The other slot still carries factors behind a held handle: resize in
    // place, never forget+re-register (the pin-transfer argument at
    // register_lora_residency).
    // A REFUSED resize (the row is retiring — the write of `total` still
    // landed — or already gone) KEEPS the token: dropping it here orphaned a
    // live, current-gen row billed at `total` that the next eviction pass
    // credited without clearing (round-9 audit). With the token kept, the
    // next total==0 release hands it over through forget_lora_victim_, and a
    // dead row's later unload_model reports "already gone" (granted, 0).
    (void)card().set_model_bytes(tok_lora_, total);
    return kNoTenant;
}

void SDXLPipeline::release_unet_handle() {
    // Pin handoff: the handle is going away, so the load-time hold goes
    // first — released BEFORE life_->m for the same lock-order reason it
    // was taken outside it (unpin takes the residency lock an evictor may
    // hold while waiting on life_->m).
    load_pin_unet_ = TenancyPins{};
    TenantId lora_victim = kNoTenant;
    {
    // Guarded by life_->m, the SAME mutex the at-output LoRA unload hook takes.
    // That hook runs from a FOREIGN evictor (a cross-GPU reserve_aux, a peer
    // lane's hard_teardown) and reads these exact fields — the holders, their
    // loaded flags, tok_lora_ and the slot bytes. The mutex used to guard only
    // destruction, so the hook could read clip_l_loaded_ as true and then
    // dereference *clip_l_ while this thread nulled it.
    std::lock_guard<std::mutex> _life_lk(life_->m);
    // No early return on !unet_loaded_: the slot drop below must run even
    // when the handle is already gone, or a path that cleared the loaded
    // flag without the slot would leave the row declining forever again
    // (round-4 audit). The holder work is guarded instead.
    const bool had_unet = unet_loaded_;
    // The at-output factors are deliberately LEFT ON THE COPY.
    //
    // This used to clear_loras() here, reasoning that leaving them on a SHARED
    // master would hand the next requester someone else's conditioning. The
    // clear itself was the bug: it stripped the factors without resetting the
    // copy's applied_lora_sig, so the copy then advertised a stack it no longer
    // carried. The next request wanting that same stack matched the sig, took
    // LoraScope's SHARED path, skipped the re-apply as redundant, and denoised
    // against CLEAN weights — a LoRA silently doing nothing, with no error and
    // no log line.
    //
    // It also could not be fixed by clearing the sig here: release runs inside
    // the caller's own LoraScope, which may hold the guard SHARED, and writing
    // the sig under a shared_lock is the very race this guard exists to stop.
    //
    // Leaving them is correct because the sig is the source of truth. Every
    // at-output site now takes a scope and acts on needs_apply(), including
    // requests with NO LoRA (empty want-sig vs a dirty copy is a mismatch, so it
    // goes exclusive and clears). A requester wanting this exact stack reuses the
    // factors — which is the parallelism the shared path was built for.
    // (Baked LoRAs were never touched here: they are part of the variant's identity.)
    if (had_unet) {
        unet_        = SDXLUNet(nullptr);
        unet_loaded_ = false;
    }
    // The at-output row's UNet slot goes with the handle — see
    // drop_lora_slot_locked_. The factors themselves stay on the shared copy
    // (the sig argument above is unchanged); only this manager's CLAIM on
    // them ends, because it can no longer clear or verify them.
    lora_victim = drop_lora_slot_locked_(LoraSlot::Unet);
    // tok_unet_ and unet_baked_sig_ are deliberately KEPT, exactly as the CLIP
    // release keeps its tokens: any_component_pinned() reads the token, and the
    // sig records which variant this manager last resolved.
    }   // life_->m
    // OUTSIDE life_->m — forget_model runs the unload hook, which takes it.
    forget_lora_victim_(lora_victim);
}

void SDXLPipeline::release_clip_handles() {
    // Pin handoff holds go first, BEFORE life_->m (lock order — see
    // release_unet_handle).
    load_pin_clip_l_ = TenancyPins{};
    load_pin_clip_g_ = TenancyPins{};
    TenantId lora_victim = kNoTenant;
    {
    // Guarded by life_->m, the SAME mutex the at-output LoRA unload hook takes.
    // That hook runs from a FOREIGN evictor (a cross-GPU reserve_aux, a peer
    // lane's hard_teardown) and reads these exact fields — the holders, their
    // loaded flags, tok_lora_ and the slot bytes. The mutex used to guard only
    // destruction, so the hook could read clip_l_loaded_ as true and then
    // dereference *clip_l_ while this thread nulled it.
    std::lock_guard<std::mutex> _life_lk(life_->m);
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
    // The at-output FACTORS are deliberately LEFT ON THE COPIES; the CLIP
    // slot ACCOUNTING is dropped with the handles (below).
    //
    // This used to clear_loras() both encoders. The clear stripped the
    // factors without resetting each copy's applied_lora_sig, so the copies
    // advertised a stack they no longer carried; the next request with that
    // same stack matched the sig, took LoraScope's SHARED path, skipped the
    // re-apply, and encoded against CLEAN weights. Clearing the sig here is
    // not available either: release runs inside the caller's own LoraScope,
    // which may hold the guard SHARED. So the factors stay, and every
    // at-output site takes a scope and acts on needs_apply().
    //
    // The slot accounting used to stay too, on the argument that zeroing it
    // "reported ~125 MiB of factors gone while still resident, mis-aiming
    // eviction". That argument lost to the measurement: a row this manager
    // cannot clear (no handle) and cannot retire (the hook declines without
    // the handle) is a permanent phantom, quoted first by the eviction
    // market and declining every time — see drop_lora_slot_locked_. The
    // bounded under-count it feared is accepted; the row goes with the
    // handles.
    clip_l_        = CLIPLEncoder(nullptr);
    clip_g_        = CLIPGEncoder(nullptr);
    clip_l_loaded_ = false;
    clip_g_loaded_ = false;
    // Both encoder handles are gone, so this manager's claim on the CLIP
    // at-output slot ends with them — see drop_lora_slot_locked_. The old
    // reasoning ("zeroing the slot reported ~125 MiB gone while still
    // resident") traded a bounded, self-correcting under-count for a row
    // that could never retire again; the measurement chose.
    lora_victim = drop_lora_slot_locked_(LoraSlot::Clip);
    }   // life_->m
    forget_lora_victim_(lora_victim);
}

// Single-encoder variants for the pin-miss retry paths — see the header:
// nulling the SIBLING holder there invalidated references the caller had
// already taken from an earlier get_clip_*() (the "Accessing empty
// ModuleHolder" crash after "CLIP-G load pin did NOT land"). Same handle
// discipline as release_clip_handles: pin first (lock order), then holder +
// flag together under life_->m; tokens kept; factors left on the copy; the
// shared CLIP slot is dropped only when the LAST encoder handle goes.
void SDXLPipeline::release_clip_l_handle() {
    load_pin_clip_l_ = TenancyPins{};
    TenantId lora_victim = kNoTenant;
    {
        std::lock_guard<std::mutex> _life_lk(life_->m);
        clip_l_        = CLIPLEncoder(nullptr);
        clip_l_loaded_ = false;
        // CLIP-L and CLIP-G share ONE at-output slot; the claim ends only
        // when the LAST encoder handle goes (see drop_lora_slot_locked_).
        if (!clip_g_loaded_) lora_victim = drop_lora_slot_locked_(LoraSlot::Clip);
    }
    forget_lora_victim_(lora_victim);
}

void SDXLPipeline::release_clip_g_handle() {
    load_pin_clip_g_ = TenancyPins{};
    TenantId lora_victim = kNoTenant;
    {
        std::lock_guard<std::mutex> _life_lk(life_->m);
        clip_g_        = CLIPGEncoder(nullptr);
        clip_g_loaded_ = false;
        if (!clip_l_loaded_) lora_victim = drop_lora_slot_locked_(LoraSlot::Clip);
    }
    forget_lora_victim_(lora_victim);
}

void SDXLPipeline::unload_clip_l() {
    load_pin_clip_l_ = TenancyPins{};   // a held load pin would make unload_model DECLINE
    if (!clip_l_loaded_) return;
    // CLIP is content-shared (ComponentModuleCache). Release THIS pipeline's handle,
    // then ask the cache to drop the payload-keyed entry — its unload hook rechecks
    // use_count, so a copy another pipeline still holds stays resident; otherwise the
    // shared module frees. Do NOT registry_->unload the token directly (that would
    // evict the single entry other pipelines share).
    const auto tok = tok_clip_l_;
    clip_l_        = CLIPLEncoder(nullptr);
    clip_l_loaded_ = false;
    tok_clip_l_    = kNoTenant;
    if (tok) card().unload_model(tok);
}
void SDXLPipeline::unload_clip_g() {
    load_pin_clip_g_ = TenancyPins{};   // a held load pin would make unload_model DECLINE
    if (!clip_g_loaded_) return;
    const auto tok = tok_clip_g_;
    clip_g_        = CLIPGEncoder(nullptr);
    clip_g_loaded_ = false;
    tok_clip_g_    = kNoTenant;
    if (tok) card().unload_model(tok);
}
void SDXLPipeline::unload_unet() {
    load_pin_unet_ = TenancyPins{};   // a held load pin would make unload_model DECLINE
    if (!unet_loaded_ && !tok_unet_) return;
    // RELEASE THIS MANAGER'S HANDLE FIRST, exactly as unload_clip_l does.
    //
    // The UNet is a content-shared master, and its unload hook declines while the
    // inner module's use_count() exceeds the copy's own reference. Asking the
    // ledger to unload while unet_ still held a strong handle therefore ALWAYS
    // declined, and the function then returned without clearing unet_,
    // unet_loaded_ or tok_unet_ — so it could never free the UNet under any
    // circumstances, and left the manager believing it was still loaded.
    //
    // release_unet_handle() deliberately LEAVES any at-output factors on the
    // copy — the copy's applied_lora_sig is what records them, and the next
    // requester's LoraScope clears and re-applies whenever the stack differs.
    // (This comment used to claim the opposite; the same commit that added it
    // rewrote release_unet_handle to stop stripping them, because stripping
    // without resetting the sig is what made a copy advertise a stack it no
    // longer carried.)
    release_unet_handle();
    const auto tok = tok_unet_;
    tok_unet_       = kNoTenant;
    unet_baked_sig_.clear();
    if (tok) card().unload_model(tok);
}
void SDXLPipeline::unload_vae() {
    load_pin_vae_ = TenancyPins{};   // pin handoff hold retires with the entry
    // The CM's VAE is owned by the global VAECache. Ask it to drop the
    // entry — that releases the cache's ref so the module destructs,
    // freeing GPU memory. Identity matches the get/get_embedded keying:
    //   override → SafetensorsFile* + qualifier=""
    //   embedded → &SDXLCheckpoint::vae (Weights*) + qualifier="embedded"
    if (vae_override_) {
        global_vae_cache().drop(vae_override_, "", device_);
    } else if (sdxl_ckpt_ && sdxl_ckpt_->vae) {
        global_vae_cache().drop(VAECache::identity_of(sdxl_ckpt_->vae.get()), "embedded", device_);
    }
    tok_vae_ = kNoTenant;
}

// Free-function: walk a SafetensorsFile and sum tensor bytes for the
// component, applying target-dtype conversion. Shared by
// SDXLPipeline::real_size_for and stage-builder predictions.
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

std::size_t SDXLPipeline::real_size_for(ComponentKind k) {
    auto& cached = real_sizes_[static_cast<int>(k)];

    // THE UNet IS ASKED EVERY TIME, AND IS NOT SERVED FROM `cached`.
    //
    // The clean checkpoint bag is bf16 and stays bf16 forever; the bag that
    // actually transfers, once this checkpoint has been promoted for this
    // card, is the pooled fp8 master. Memoising the first answer pinned the
    // reservation at the bf16 figure for the life of the pipeline — measured
    // on the glucose 5070 as `keep={UNet} ... [+unloaded-keep=4897]` for a
    // UNet that is 3204.9 MiB, so every load reserved 1693 MiB it did not
    // need and evicted the VAE and both CLIPs to find it. Those evictions are
    // why they reloaded.
    //
    // The lookup is a pool hash lookup, not a file read, and it must stay
    // per-call: the fp8 master does not exist until the first promotion, so
    // an answer cached before that point is the wrong one for every job after.
    if (k == ComponentKind::UNet && sdxl_ckpt_ && device_.is_cuda()) {
        const ContentKey clean = unet_content_key(
            sdxl_ckpt_->unet_payload, /*bake_sig=*/std::string(),
            inference_dtype_, label_);
        if (const std::size_t fp8 = unet_fp8_master_bytes(clean, device_);
            fp8 > 0) {
            return fp8;
        }
    }

    if (cached > 0) return cached;

    // VAE override path keeps the safetensors-based estimator — a
    // standalone .safetensors file is still the source.
    if (k == ComponentKind::VAE && vae_override_) {
        const std::size_t total = sdxl_component_bytes_on_device(
            vae_override_.header(), k, inference_dtype_, /*vae_from_override=*/true);
        if (total == 0) return fallback_size(k);
        cached = total;
        return cached;
    }

    if (!sdxl_ckpt_) return fallback_size(k);

    std::size_t total = 0;
    switch (k) {
        case ComponentKind::CLIP_L: total = sdxl_ckpt_->clip_l->bytes(); break;
        case ComponentKind::CLIP_G: total = sdxl_ckpt_->clip_g->bytes(); break;
        case ComponentKind::UNet:   total = sdxl_ckpt_->unet->bytes();   break;
        case ComponentKind::VAE:
            total = sdxl_ckpt_->vae ? sdxl_ckpt_->vae->bytes() : 0;
            break;
    }
    if (total == 0) return fallback_size(k);
    cached = total;
    return cached;
}

TenancyPins SDXLPipeline::ensure_vram_for_stage(
    std::size_t activation_bytes, const std::set<ComponentKind>& keep,
    std::size_t out_pixels)
{
    if (!device_.is_cuda()) return {};

    // Re-sync a STALE tok_vae_ before anything below reads it. Unlike CLIP/UNet, this
    // SDXLPipeline holds NO strong ref to its VAE — get_vae() returns by value and the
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
    if (tok_vae_ != kNoTenant && !card().model_resident(tok_vae_)) {
        tok_vae_ = kNoTenant;
    }

    // Components in `keep` that are NOT YET LOADED need cleared room NOW —
    // they'll register as resident immediately after this returns. Already-
    // loaded keep components are tracked by the registry (resident_bytes_), so
    // the ledger's available_bytes() already accounts for them; don't add them.
    std::size_t unloaded_keep_bytes = 0;
    auto bytes_if_unloaded = [&](ComponentKind k, TenantId t) {
        if (keep.count(k) == 0) return;
        // A NON-NULL TOKEN IS NOT PROOF OF RESIDENCY.
        //
        // release_unet_handle() and the CLIP releases deliberately KEEP their
        // tokens after dropping the module handle (any_component_pinned reads
        // them, and unet_baked_sig_ records which variant was last resolved),
        // and the entry may have been evicted since. Treating the token as
        // "resident" charged 0 for a component that then loaded ~5 GiB.
        if (t != kNoTenant && card().model_resident(t)) return;
        unloaded_keep_bytes += real_size_for(k);
    };
    bytes_if_unloaded(ComponentKind::CLIP_L, tok_clip_l_);
    bytes_if_unloaded(ComponentKind::CLIP_G, tok_clip_g_);
    bytes_if_unloaded(ComponentKind::VAE,    tok_vae_);
    // UNet, with the extra case that broke this: a PENDING STACK CHANGE means
    // the resident variant is not the one this stage will run. get_unet() drops
    // it and resolves a DIFFERENT keyed master (clean and each baked stack are
    // separate masters), so a full ~5 GiB load lands immediately after this
    // reservation returns. Charging 0 because "a UNet is resident" reserved the
    // activation only -- measured as `keep={UNet} hold=1536 MiB room=1536 MiB`
    // followed by "loading UNet (...#bake=...)" and an OOM at 19 MiB free.
    //
    // Same shape as the Flux2 under-reservation the plan documents: reserve,
    // then load on the next line, having charged nothing for the load.
    const bool unet_variant_changing = (pending_bake_sig_ != unet_baked_sig_);
    if (keep.count(ComponentKind::UNet) != 0 &&
        (unet_variant_changing ||
         tok_unet_ == kNoTenant ||
         !card().model_resident(tok_unet_))) {
        unloaded_keep_bytes += real_size_for(ComponentKind::UNet);
    }

    // Two-tier active sets for the registry's eviction:
    //   hard_active = LOADED keep components — never evict.
    //   soft_active = OTHER LOADED same-model components — evict only after
    //                 all stale (other-model) entries are exhausted.
    // Other models' components are neither set → evicted first.
    std::unordered_set<TenantId> hard_active;
    std::unordered_set<TenantId> soft_active;
    auto add_hard = [&](ComponentKind k, TenantId t) {
        if (keep.count(k) && t != kNoTenant) hard_active.insert(t);
    };
    auto add_soft = [&](ComponentKind k, TenantId t) {
        if (!keep.count(k) && t != kNoTenant) soft_active.insert(t);
    };
    add_hard(ComponentKind::CLIP_L, tok_clip_l_);
    add_hard(ComponentKind::CLIP_G, tok_clip_g_);
    add_hard(ComponentKind::UNet,   tok_unet_);
    add_hard(ComponentKind::VAE,    tok_vae_);

    // PIN BY NAME when the token is blind OR STALE. A freshly created pipeline
    // has tok_unet_ == kNoTenant even when THIS checkpoint's UNet is already
    // resident from an earlier job — and an unpinned resident UNet is legal
    // prey for a concurrent same-layout load. Measured on the first dense
    // prod-mix soak: novaFurry's denoise placed at .094, its resident UNet
    // REFILLED with bananaSplitz's at .132, output a uniform black 1536x2048
    // at HTTP 200 — the museum's black-render class, and the refill detector
    // was rightly silent because no pin ever landed. Resolve the row by the
    // tenant name this stage will actually reuse and pin THAT.
    //
    // STALE is the common warm case, and it used to be excluded. The handle is
    // dropped after every denoise (release_unet_handle keeps only the token),
    // so on the next job tok_unet_ names last job's row. If that row was
    // evicted in the gap and the same variant re-materialised under a NEW token
    // (a sibling lane loading the same checkpoint), the by-name row is exactly
    // the copy get_unet() is about to hand back -- and it sat unpinned between
    // this call and that acquisition. Pinning it here is what the stage pin is
    // for; the displaced guard below then sees holds(by_name) and stays quiet.
    // Fleet-measured before this: every "DISPLACED between load and pin" line
    // (1,700+/day on sucrose) carried `load_pin held 0` -- i.e. the handle was
    // already released and the "displacement" was this stale-token case.
    //
    // THE VARIANT'S OWN NAME. A baked UNet registers under
    // baked_label(label_, sig), not label_ (see get_unet / UnetModel::
    // alloc_owner_name), so resolving with the bare label found the CLEAN row
    // for a LoRA job -- a row this stage was never going to use -- and the
    // guard's verdict then depended on whether that unrelated copy happened to
    // be resident. Resolve with the label the stage will actually run under.
    // A variant change is no longer a reason to skip: with the right label the
    // by-name row IS the target variant, and pinning it cannot block the swap
    // (each stack is its own master; nothing is refilled in place).
    const std::string host_bake_sig = sdxl_ckpt_ ? sdxl_ckpt_->resolved_lora_sig : std::string{};
    const std::string unet_stage_label = baked_label(label_,
        pending_bake_sig_.empty() ? host_bake_sig : pending_bake_sig_);
    TenantId unet_by_name = kNoTenant;
    if (keep.count(ComponentKind::UNet) != 0) {
        auto& res = residency_of(device_.index());
        unet_by_name = res.token_for_tenant(component_tenant(unet_stage_label, "unet"));
        // A CLEAN fp8 UNet's row carries the fp8 master's label, not the
        // bare component name (round-6 audit — see unet_fp8_tenant): without
        // this second lookup the by-name pin was inert for every clean fp8
        // UNet on the fleet, the warm copy went through make_room unpinned
        // and displaced() logged a false DISPLACED every time.
        if (unet_by_name == kNoTenant && pending_bake_sig_.empty())
            unet_by_name = res.token_for_tenant(unet_fp8_tenant(unet_stage_label));
        if (unet_by_name != kNoTenant && unet_by_name != tok_unet_)
            hard_active.insert(unet_by_name);
    }
    // Same for the encoders and the VAE. Their handles are released the same
    // way (release_clip_handles keeps tokens; the VAE re-fetches every call),
    // their by-name row is the copy the getter will return, and their guard
    // branch below is non-fatal -- so this only turns a logged re-acquire into
    // a silent hit. Resolved by the same tenant naming each getter registers.
    // Host-baked encoders use the exact stack label. VAE bytes are unchanged
    // by the bake and retain their own cache identity and bare display label.
    const std::string comp_label = baked_label(label_, host_bake_sig);
    // The VAE is NOT baked: get_vae() registers it under the bare label_.
    auto pin_by_name = [&](ComponentKind k, TenantId tok, const char* subkind) -> TenantId {
        if (keep.count(k) == 0) return kNoTenant;
        const std::string& lbl = (k == ComponentKind::VAE) ? label_ : comp_label;
        const TenantId by_name = residency_of(device_.index())
            .token_for_tenant(component_tenant(lbl, subkind));
        if (by_name != kNoTenant && by_name != tok) hard_active.insert(by_name);
        return by_name;
    };
    const TenantId clip_l_by_name = pin_by_name(ComponentKind::CLIP_L, tok_clip_l_, "clip_l");
    const TenantId clip_g_by_name = pin_by_name(ComponentKind::CLIP_G, tok_clip_g_, "clip_g");
    const TenantId vae_by_name    = pin_by_name(ComponentKind::VAE,    tok_vae_,    "vae");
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
                 card().available_bytes() / (1024.0 * 1024.0));

    // P2 shadow admission for the SDXL path — the other reserve entry point
    // (reserve_stage_run) covers Anima/LTX/H3; without this, half the traffic
    // never exercises the book. Same contract: verdicts logged, nothing gated.
    //
    // Name the REPRESENTATIVE stage this reservation protects so the shadow
    // looks up that stage's own measured peak, not the family's worst. A
    // reservation that keeps the UNet is a denoise reservation (the family's
    // peak working set); one that keeps only CLIP/VAE is a light encode/decode
    // reservation and must not be charged the denoise peak, or the book
    // over-refuses legitimate light stages once it holds authority.
    ShadowVerdict shadow_verdict{};
    if (device_.is_cuda()) {
        // The representative stage the reservation protects, by keep set:
        // UNet -> denoise (the family peak), VAE -> decode, otherwise a
        // CLIP/text-encode reservation (small, geometry-independent). Naming
        // it precisely is what lets the shadow charge each the RIGHT measured
        // peak rather than the family worst.
        const char* rep_stage =
            keep.count(ComponentKind::UNet) ? "sdxl_denoise_base"
          : keep.count(ComponentKind::VAE)  ? "sdxl_vae_decode_final"
                                            : "sdxl_text_encode";
        // allow_wait=false: this is the stage's SECOND observe (its
        // reserve_stage_run grant is already held). Gating it queued the
        // stage behind a book its own first grant helped fill — the run210
        // prod lockup. Shadow arithmetic still sees the ask; it just never
        // blocks here.
        shadow_verdict = planner_shadow_observe(device_.index(), "sdxl",
                                                rep_stage, room, card(),
                                                out_pixels,
                                                /*allow_wait=*/false);
    }
    // GRANT-SAFE SPAN, armed HERE -- the grant exists from this point, and the
    // make_room below can throw. Constructed later (after make_room) it did
    // not cover the exact throw its own comment said it closed.
    struct GrantUnwind {
        int device;
        std::uint64_t id;
        bool armed = true;
        ~GrantUnwind() {
            if (armed && id != 0) planner_shadow_release(device, id);
        }
    } grant_unwind{device_.index(), shadow_verdict.id};

    // audit HIGH #2: pin the in-use components (the keep set + the at-output LoRA)
    // BEFORE admission so a concurrent stage / OOM-recovery cannot evict them — and
    // fire the unload hook's clear_loras(*unet_) — while this stage is mid-forward.
    // The pins are released by the returned reservation's RAII (TenancyPins::
    // release -> pin(false)) when the stage finishes; on a non-admit, immediately.
    // (UNet/LoRA tokens start unpinned + one task per GPU, so the boolean pin is balanced.)
    std::vector<TenantId> stage_pins;
    for (auto t : hard_active) stage_pins.push_back(t);
    {
        // Snapshot under life_->m: forget_lora_victim_'s restore writes it
        // there, and an unlocked read could see the pre-restore kNoTenant
        // and leave the at-output row unpinned for the whole stage.
        std::lock_guard<std::mutex> lk(life_->m);
        if (tok_lora_ != kNoTenant) stage_pins.push_back(tok_lora_);
    }

    // Exception-safe pin window. Admission runs a wide CUDA path (reserve_for →
    // per-victim unload hooks → CUDACachingAllocator::emptyCache /
    // cudaMemGetInfo) that can raise a NON-OOM c10::Error. If it throws, the pins
    // MUST be released — otherwise they leak FOREVER: any_component_pinned()
    // sticks true → the dispatcher's pipeline-shedding loop skips this pipeline →
    // its components stay use_count>1 → the module cache declines eviction → the
    // card is wedged holding an un-droppable stale model. Fleet-wide that idles
    // GPUs (0% util with the wrong model resident) and only a restart clears it —
    // the "runs fine for a while, then degrades" starvation.
    //
    // Release is COUNTED, over exactly the tokens this call pinned. The old
    // wording here justified a blanket release with "boolean pins are
    // idempotent"; that was true of the original boolean flag and became WRONG
    // when pinning became a refcount — a blanket release would decrement tokens
    // never pinned here and double-decrement ones the unwinding reservation is
    // about to release, dropping a pin another holder still owns.
    // Admission goes through Gpu::try_reserve -- the card, not the ledger object.
    // PIN what the stage needs; the arena finds the room when it is asked for.
    //
    // The byte arithmetic above (room, hold, unloaded_keep_bytes) computed how
    // much to reserve AHEAD of the forward. Nothing reserves ahead now, so it
    // survives only as the log line that says what the stage expects -- useful
    // for reading a trace, load-bearing for nothing.
    //
    // ONLY hard_active IS PINNED. soft_active is not, and collapsing the two was
    // a real regression rather than a simplification.
    //
    // soft_active is BY CONSTRUCTION the components NOT in this stage's keep set
    // (see add_soft above). Under the ledger it expressed an eviction ORDER --
    // "take other models' components first, these second" -- which is a
    // preference. A pin is not a preference; it is an absolute refusal, and
    // handing one to every component the stage explicitly said it does not need
    // makes the stage's own declaration meaningless.
    //
    // Measured on a 1792x1792 SDXL job: at the VAE decode, keep={VAE}, and the
    // UNet plus both CLIP encoders -- 6,460 MiB the stage had just finished with
    // -- were pinned anyway. Reclaim correctly refuses pinned slots, so it found
    // nothing to take, and the decode's 1,153 MiB tile activation fell through
    // to stock on a card with gigabytes of evictable weights sitting on it. That
    // was every one of the 33 allocator OOM throws in a stress run.
    //
    // Unpinned does not mean discarded: a soft component is still resident, and
    // it is only displaced if something actually needs its slot. That is exactly
    // the ordering soft_active was invented to express, and the arena expresses
    // it structurally -- a refill displaces its own slot's occupant and nothing
    // else -- so the set has no work left to do here.
    (void)soft_active;

    // MAKE ROOM FIRST, THEN PIN -- see reserve_for_stage in gpu.cpp for why the
    // miss path alone is too late. `room` is exactly the figure this function
    // has always computed (the stage's transient hold plus the keep-set
    // components not resident yet); it stopped being load-bearing when
    // reservations died, and this is the one honest use left for it.
    if (device_.is_cuda() && room > 0)
        (void)fb::FbCudaAllocator::make_room(device_.index(), room);

    (void)hold; (void)unloaded_keep_bytes; (void)activation_bytes;
    // (grant_unwind, armed above right after the grant, covers everything from
    // the shadow verdict to the adoption below: the book used to fill with
    // leaked grants -- 28,437 MiB granted against a 30,208 MiB card -- when a
    // throw landed between the two.)
    auto stage_guard = Gpus::instance().card(device_.index()).pin(stage_pins);
    // THE COLD-LOAD TWIN of the pin-by-name fix (run121 black render,
    // 2026-08-10 14:49:47): a freshly-loaded UNet's slot was REFILLED by a
    // concurrent same-layout load 22 ms after this job's placement — in the
    // window between load-complete and THIS pin. The retired token's pin
    // does not land, no snapshot exists (the documented hole), and the
    // sample ran against another model's mid-overwrite bytes: x_final NaN,
    // black 2048² at HTTP 200. If this stage declared UNet, BELIEVED it was
    // loaded (a remembered token), and neither that token's pin nor the
    // by-name row's landed, the weights are gone — fail honestly and let the
    // retry reload. Cold loads (no remembered token, nothing by name) pass
    // through untouched: the stage loads as always.
    // The same run121 incident refilled the CLIP_G slot too: a displaced
    // text encoder samples WRONG CONDITIONING and ships a valid-looking
    // wrong image — no NaN, no tripwire, pure silent substitution. Same
    // guard, same rule, all keep-declared components with remembered
    // tokens: believed-loaded + pin didn't land + by-name row unpinnable
    // ⇒ the weights are someone else's now ⇒ fail honestly, reload on
    // retry. (VAE deliberately included: a displaced VAE decodes to a
    // wrong-but-plausible image the tripwire cannot see either.)
    const auto displaced = [&](ComponentKind k, TenantId& tok,
                               TenantId by_name, const char* kname,
                               bool fatal) {
        if (keep.count(k) == 0 || tok == kNoTenant) return;
        if (k == ComponentKind::UNet && unet_variant_changing) return;
        if (stage_guard.holds(tok)) return;
        // `by_name` was resolved and PINNED above (hard_active) under the name
        // this stage will actually run -- so a landed pin here means the live
        // row is ours for the stage and the getter will hand back that copy.
        if (by_name != kNoTenant && stage_guard.holds(by_name)) return;
        // CAN ANYTHING ALIAS? Only a HELD module handle can sample stale
        // bytes. The UNet handle is dropped after every denoise
        // (release_unet_handle: unet_ nulled, unet_loaded_ false, token
        // kept as a hint), so at the next job's ensure there is no module,
        // no load pin, and get_unet() is about to take its pinned cold path
        // (copy_on -> pin-or-retry) regardless of what we decide here. In
        // that state a "displacement" is a stale hint, nothing more.
        const bool handle_held = (k == ComponentKind::UNet) ? unet_loaded_ : false;
        const bool will_throw  = fatal && by_name != kNoTenant && handle_held;
        spdlog::log(will_throw ? spdlog::level::err : spdlog::level::warn,
                    "[{}] ensure_vram: {} '{}' DISPLACED between load and "
                    "pin (token {} retired, by-name row {}, load_pin held "
                    "{}, handle {}) — {}",
                    device_.str(), kname, label_, tok,
                    by_name == kNoTenant ? "gone" : "unpinnable",
                    k == ComponentKind::UNet ? load_pin_unet_.count()
                                             : std::size_t{0},
                    handle_held ? "held" : "released",
                    will_throw
                        ? "failing the stage honestly instead of running "
                          "on foreign bytes"
                        : "clearing the stale handle so the stage reloads "
                          "cold instead of aliasing");
        tok = kNoTenant;   // the token names nothing we own any more
        if (fatal) {
            if (!will_throw) {
                // Row GONE, or row live but NO HANDLE HELD. Either way there
                // is nothing that could alias the slot: drop whatever handle
                // state remains (a no-op when already released) so get_unet()
                // re-acquires -- a cache hit while the master is resident, a
                // cold load otherwise -- under its own landed pin. This is
                // the same recovery the "gone" branch has always taken; the
                // "unpinnable" split used to throw here, and every such throw
                // measured in production carried `load_pin held 0`, i.e. this
                // exact released-handle state -- a re-queue that bought no
                // safety.
                release_unet_handle();
                return;
            }
            // Row EXISTS under the name, would not pin, AND this pipeline
            // still holds a module handle from a load in this job -- the
            // run121 shape, where the held module aliases a slot another load
            // just refilled. Failing honestly stays the only safe answer.
            throw std::runtime_error(
                std::string(kname) +
                " weights displaced during admission (slot refilled by a "
                "concurrent load) — retriable, reload on retry");
        }
        // NON-FATAL (CLIP/VAE): clearing the token above is NOT enough. The
        // module HANDLE (clip_l_/clip_g_) and its clip_*_loaded_ flag survive,
        // so the next get_clip_*() sees loaded==true, SKIPS the reload this
        // warning promises, and returns the stale module still pointing at the
        // refilled slot — the encoder then emits a NaN context that flows to
        // the denoise as a NaN latent (run226, 2026-08-11). Drop the handle so
        // the reacquire is real: a cache hit while the shared master is still
        // resident, a cold load otherwise. (VAE re-fetches from its cache every
        // call, so token-clear alone suffices there.)
        if (k == ComponentKind::CLIP_L || k == ComponentKind::CLIP_G)
            release_clip_handles();
    };
    // UNet: throw — the denoise holds a module handle aliasing the refilled
    // slot and would sample foreign bytes (run121, validated fix). CLIP/VAE:
    // clear-and-warn — a remembered token that pinned nothing may also be a
    // LEGITIMATE eviction (VAE dropped between denoise and decode is normal),
    // where the stage's own reload path is the correct continuation; clearing
    // the stale token forces that path instead of a false-positive failure.
    displaced(ComponentKind::UNet,   tok_unet_,   unet_by_name,   "UNet",   true);
    displaced(ComponentKind::CLIP_L, tok_clip_l_, clip_l_by_name, "CLIP_L", false);
    displaced(ComponentKind::CLIP_G, tok_clip_g_, clip_g_by_name, "CLIP_G", false);
    displaced(ComponentKind::VAE,    tok_vae_,    vae_by_name,    "VAE",    false);
    // Pin handoff complete PER KIND: a stage's pin covers only its keep set,
    // so only the load holds whose component this stage declared retire here
    // — dropping the UNet's hold at the text encode would reopen the exact
    // window the handoff closes, until the denoise. Releasing while the
    // stage guard holds the same token is a refcount decrement, not an unpin.
    if (keep.count(ComponentKind::UNet))   load_pin_unet_   = TenancyPins{};
    if (keep.count(ComponentKind::CLIP_L)) load_pin_clip_l_ = TenancyPins{};
    if (keep.count(ComponentKind::CLIP_G)) load_pin_clip_g_ = TenancyPins{};
    if (keep.count(ComponentKind::VAE))    load_pin_vae_    = TenancyPins{};
    if (shadow_verdict.id != 0)
        stage_guard.adopt_shadow_reservation(device_.index(), shadow_verdict.id);
    grant_unwind.armed = false;   // adopted — the pins' RAII owns it now
    return stage_guard;
}

std::size_t SDXLPipeline::available_for_activations(
    const std::set<ComponentKind>& keep)
{
    if (!device_.is_cuda()) return SIZE_MAX;

    // Largest activation budget achievable if we evicted everything NOT in
    // `keep`. Deterministic from the ledger budget (= total − CUDA ctx −
    // safety margin), no cudaMemGetInfo poll: budget − cuDNN workspace −
    // bytes_of(keep). bytes_of(keep) is the registry-measured size if loaded,
    // else the header-derived real_size_for.
    const std::size_t budget = card().arena_total_vram();
    if (budget == 0) return SIZE_MAX;   // ledger unconfigured → treat as unlimited

    std::size_t keep_bytes = 0;
    // Snapshot the registry ONCE: bytes_of is invoked up to 4× below and each
    // snapshot() takes a lock and deep-copies + scores every entry. We only read
    // `bytes` (constant across these calls within one ensure), so a single
    // snapshot is byte-identical to four.
    const auto reg_snap = card().residency_snapshot();
    auto bytes_of = [&](ComponentKind k, TenantId t) -> std::size_t {
        if (t != kNoTenant) {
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


// SDXLPipeline's destructor. The dissolved class's ~SdxlComponentOwner did real
// work -- it closes the cross-thread eviction-hook use-after-free -- so the
// merge is only correct if that body still runs on teardown. It is now
// destroy_components(), invoked here.
SDXLPipeline::~SDXLPipeline() { destroy_components(); }

}  // namespace foxburrow
