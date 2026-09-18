#include "foxburrow/residency.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache in invalidate_components
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/stage_bus.hpp"                // notify_component_load (loading <component> events)
#include "foxburrow/stage_resource_plan.hpp"

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/pcie_topology.hpp"   // switch_of(gpu) for the ledger key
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
#include "foxburrow/prepared_sdxl_model.hpp"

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
    release_clip_handles();
    release_unet_handle();
    release_load_pins();
    release_host_sources();
    sdxl_ckpt_ = std::move(ckpt);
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
}

void SDXLPipeline::set_label(std::string label) {
    label_ = std::move(label);
}

bool SDXLPipeline::any_component_pinned() {
    for (const auto token : {tok_clip_l_, tok_clip_g_, tok_unet_, tok_vae_})
        if (token && card().model_pinned(token)) return true;
    return false;
}

void SDXLPipeline::invalidate_components() {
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

}  // namespace

CLIPLEncoder& SDXLPipeline::get_clip_l() {
  const auto plan = StageResourcePlanScope::current();
  const bool streamed = plan && plan->streamed;
  if (clip_l_loaded_ && static_cast<bool>(clip_l_->stream_host) != streamed)
      release_clip_l_handle();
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
  for (int attempt = 0; ; ++attempt) {
    // See get_unet: the fence must fire only on a real WRITE. Gating on
    // clip_l_loaded_ was the fence-clobber bug: release_clip_handles resets
    // that flag every job while the shared copy stays warm, so every job
    // start republished a fence on its own idle stream over a peer lane's
    // live one. copy_on's fresh bit is the truth.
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
                             component_representation_hash(sdxl_ckpt_->clip_l_payload, inference_dtype_, "clip_l")};
        auto model = clip_l_store().get_or_produce(streamed ? sdxl_clip_streamed_key(key) : key,
            lbl, inference_dtype_, evp, sdxl_ckpt_, "clip_l", streamed);
        Gpu& card      = Gpus::instance().card(device_.index());
        // ONE owning snapshot — see get_unet for why four separate lookups was a
        // race rather than four reads of the same thing.
        const DeviceCopy copy = model->copy_on(card);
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
  const auto plan = StageResourcePlanScope::current();
  const bool streamed = plan && plan->streamed;
  if (clip_g_loaded_ && static_cast<bool>(clip_g_->stream_host) != streamed)
      release_clip_g_handle();
  // PIN-OR-RETRY — see get_clip_l. A displaced CLIP-G is the WORST of the
  // four: wrong conditioning at a valid-looking output, no tripwire.
  // A confirmed weight TEAR drops the copy (drop_from) but that alone leaves
  // the residency row live and billed at full size (round-6 audit): the
  // tenancy hook cannot be run while our local `copy` still shares the
  // module's control block (holders_on > 0 -> decline). Stash the token and
  // retire it at the top of the NEXT pass, once copies_ is erased and the
  // local copy destroyed — weak.lock() then fails and the hook grants.
  for (int attempt = 0; ; ++attempt) {
    // See get_clip_l: the fence gates on copy_on's fresh bit, never on the
    // per-pipeline loaded flag that resets every job.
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
                             component_representation_hash(sdxl_ckpt_->clip_g_payload, inference_dtype_, "clip_g")};
        auto model = clip_g_store().get_or_produce(streamed ? sdxl_clip_streamed_key(key) : key,
            lbl, inference_dtype_, evp, sdxl_ckpt_, "clip_g", streamed);
        Gpu& card      = Gpus::instance().card(device_.index());
        // ONE owning snapshot — see get_unet.
        const DeviceCopy copy = model->copy_on(card);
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
  const auto plan = StageResourcePlanScope::current();
  const bool streamed = plan && plan->streamed;
  if (unet_loaded_ && static_cast<bool>(unet_->stream_host) != streamed)
      release_unet_handle();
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
  for (int attempt = 0; ; ++attempt) {
    if (!unet_loaded_) {
        if (!prepared_unet_ || !prepared_unet_->unet_representation)
            throw std::logic_error("UNet load preceded CPU representation preparation");
        const std::string lbl = prepared_unet_->baked
            ? baked_label(label_, prepared_unet_->stack_sig) : label_;
        const double evp = prepared_unet_->baked ? baked_evict_priority_ : 1.0;
        auto model = unet_store().get_or_produce(
            streamed ? sdxl_unet_streamed_key(prepared_unet_->unet_key) : prepared_unet_->unet_key, lbl,
            inference_dtype_, evp, prepared_unet_->unet_representation, prepared_unet_->unet_tuning, streamed);
        Gpu& card       = Gpus::instance().card(device_.index());
        // ONE owning snapshot, then read all four fields out of it. This used to
        // be four separate lookups (module_on / device_token_on / mutation_mu_on /
        // applied_lora_sig_on), each retaking the master's lock, so an eviction
        // landing between them could leave the manager holding a module from one
        // copy and a token or guard from another -- or from none. copy_on() takes
        // the handle once, under that lock, and keeps the weights alive.
        const DeviceCopy copy = model->copy_on(card);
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
    bool calibrating = unet_loaded_ && static_cast<bool>(unet_->stream_host);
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
    return LoraScope(clip_l_mu_, clip_l_sig_, want_sig,
        clip_l_loaded_ && static_cast<bool>(clip_l_->stream_host));
}

LoraScope SDXLPipeline::access_clip_g(const std::string& want_sig) {
    return LoraScope(clip_g_mu_, clip_g_sig_, want_sig,
        clip_g_loaded_ && static_cast<bool>(clip_g_->stream_host));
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
  if (!prepared_unet_ || !prepared_unet_->vae_representation)
      throw std::logic_error("VAE execution preceded committed CPU preparation");
  const auto* plan = StageResourcePlanScope::current();
  const bool streamed = plan && plan->streamed;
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
            vae_override_, "", device_, label_, vae_dtype_override_,
            prepared_unet_->vae_representation, streamed);
    } else if (sdxl_ckpt_ && sdxl_ckpt_->vae) {
        handle = global_vae_cache().get_embedded(
            sdxl_ckpt_, device_, label_, vae_dtype_override_,
            prepared_unet_->vae_representation, streamed);
    } else {
        throw std::runtime_error(
            "SDXLPipeline::get_vae: no override VAE and no embedded VAE "
            "on the prepared SDXLCheckpoint");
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

void SDXLPipeline::release_unet_handle() {
    load_pin_unet_ = TenancyPins{};
    std::lock_guard lock(life_->m);
    unet_ = SDXLUNet(nullptr);
    unet_loaded_ = false;
}
void SDXLPipeline::release_clip_handles() {
    load_pin_clip_l_ = TenancyPins{};
    load_pin_clip_g_ = TenancyPins{};
    std::lock_guard lock(life_->m);
    clip_l_ = CLIPLEncoder(nullptr);
    clip_g_ = CLIPGEncoder(nullptr);
    clip_l_loaded_ = clip_g_loaded_ = false;
}
void SDXLPipeline::release_clip_l_handle() {
    load_pin_clip_l_ = TenancyPins{};
    std::lock_guard lock(life_->m);
    clip_l_ = CLIPLEncoder(nullptr);
    clip_l_loaded_ = false;
}
void SDXLPipeline::release_clip_g_handle() {
    load_pin_clip_g_ = TenancyPins{};
    std::lock_guard lock(life_->m);
    clip_g_ = CLIPGEncoder(nullptr);
    clip_g_loaded_ = false;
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
    const std::size_t tgt_size = c10::elementSize(inference_dtype);
    std::size_t total = 0;
    for (const auto& key : file.keys()) {
        if (*prefix && !starts_with(key, prefix)) continue;
        auto entry = file.get(key);
        if (!entry) continue;
        const bool is_fp = (entry->dtype == "F16" || entry->dtype == "F32" ||
                            entry->dtype == "BF16" || entry->dtype == "F64");
        const std::size_t elem = is_fp ? tgt_size : safetensors_dtype_size(entry->dtype);
        std::size_t numel = 1;
        for (int64_t d : entry->shape) {
            if (d < 0 || (d && numel > SIZE_MAX / static_cast<std::size_t>(d)))
                throw std::overflow_error("SDXL tensor shape overflow");
            numel *= static_cast<std::size_t>(d);
        }
        if (!elem || numel > (SIZE_MAX - total) / elem)
            throw std::overflow_error("SDXL tensor storage overflow");
        total += numel * elem;
    }
    return total;
}

TenancyPins SDXLPipeline::ensure_vram_for_stage(
    std::size_t, const std::set<ComponentKind>& keep, std::size_t) {
    if (!device_.is_cuda()) return {};
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete)
        throw std::logic_error("SDXL execution has no committed resource plan");
    std::vector<TenantId> tokens;
    if (keep.count(ComponentKind::UNet) && tok_unet_) tokens.push_back(tok_unet_);
    if (keep.count(ComponentKind::CLIP_L) && tok_clip_l_) tokens.push_back(tok_clip_l_);
    if (keep.count(ComponentKind::CLIP_G) && tok_clip_g_) tokens.push_back(tok_clip_g_);
    if (keep.count(ComponentKind::VAE) && tok_vae_) tokens.push_back(tok_vae_);
    return card().pin(tokens);
}

// SDXLPipeline's destructor. The dissolved class's ~SdxlComponentOwner did real
// work -- it closes the cross-thread eviction-hook use-after-free -- so the
// merge is only correct if that body still runs on teardown. It is now
// destroy_components(), invoked here.
SDXLPipeline::~SDXLPipeline() { destroy_components(); }

}  // namespace foxburrow
