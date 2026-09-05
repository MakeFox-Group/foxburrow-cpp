#pragma once

// Shared module materialisation helpers.
//
// These were duplicated verbatim in component_manager.cpp and vae_cache.cpp;
// every Model<Module>::materialise() needs the same two steps, so they live in
// one place now. Behaviour is unchanged from either copy.

#include <algorithm>
#include <chrono>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — per-lane sync
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/stage_bus.hpp"        // add_stage_alloc_ms — alloc-bracket overlay
#include "foxburrow/gpus.hpp"             // note_video_streamed — the dwell needs the stream decision
#include "foxburrow/pcie_topology.hpp"    // leaf_achievable_bpms — the link rate to judge against
#include "foxburrow/residency.hpp"        // residency_of — evict for real before commit_fill
#include "foxburrow/runtime_tuning.hpp"   // stream_always, the debugging override
#include "foxburrow/size_class.hpp"
#include "foxburrow/weights.hpp"

namespace foxburrow {

// Point every parameter/buffer at freshly-allocated device storage of the
// target dtype. Integral tensors keep their own dtype -- only floating-point
// storage is converted.
// THE loading path. Every engine, every component, resident or streamed.
//
// `convert_buffers` is the one honest difference between callers, and it is a
// parameter rather than a second function because that is exactly how the
// duplicates started. The block-streaming path leaves buffers at their own
// dtype (a RoPE cache built in fp32 stays fp32); the resident path converts
// floating buffers to the model dtype. Unifying those silently would change
// streamed numerics, so it is named and passed instead.

// fp8 IS a floating type to ATen, and that is a trap here.
//
// allocate_storage_on casts every floating tensor to the inference dtype. For a
// quantised weight that is silently destructive: an E4M3 weight restored from a host
// master would come back as fp16, the fp8 GEMM would read a tensor of the wrong dtype,
// and the failure would surface as garbage rather than as a type error. Integer tensors
// were already excluded for the same class of reason (BiRefNet's index buffers); fp8 is
// the first FLOATING dtype that must also keep its own.
inline bool fb_keeps_own_dtype(c10::ScalarType s) {
    return !at::isFloatingType(s)
        || s == at::kFloat8_e4m3fn || s == at::kFloat8_e5m2
        || s == at::kFloat8_e4m3fnuz || s == at::kFloat8_e5m2fnuz;
}

inline void allocate_storage_on(torch::nn::Module& m,
                                torch::Device dev,
                                c10::ScalarType float_dtype,
                                bool convert_buffers = true)
{
    torch::NoGradGuard no_grad;

    // THE weight-allocation site. Components load lazily, inside whatever stage
    // first needs them, so without this every model's weights inherit the
    // stage's Transient lifetime and would be reset out from under it at the
    // next stage boundary. Lifetime is a property of the ALLOCATION, not of the
    // scope that happens to enclose it -- this is that rule's first and largest
    // instance, and the shadow trace showed it immediately: 6.4 GiB of SDXL
    // weights reported as `transient` residual at the stage boundary.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);

    // Claim this module's SLOT before allocating anything into it.
    //
    // The layout hash is computed from the very module we are about to fill, so
    // two checkpoints of the same component hash identically and land in the
    // same slot. Committing the fill resets that slot's cursor, so the walk
    // below hands every tensor back the address it had last time: a swap becomes
    // a memcpy over live bytes with no cudaMalloc, no cudaFree, and no second
    // copy resident while the first is still referenced.
    //
    // PLAN, EVICT, THEN COMMIT -- and that order is the whole correctness
    // argument. Committing first overwrites bytes while the displaced tenant's
    // module is still alive and its tensors still point into them. The result
    // is a fully black render, and because it is deterministic it hashes
    // identically on every run, so an md5 comparison passes it.
    struct FillScope {
        fb::Arena* a = nullptr;
        ~FillScope() { if (a != nullptr) a->end_fill(); }
    } _fb_fill;

    // A STREAMED BLOCK NEVER CLAIMS A SLOT. Not when the ring bracket is open,
    // and -- this is the part that was wrong -- not when it FAILED to open
    // either.
    //
    // A slot is keyed by LAYOUT, and every block of a given shape hashes to the
    // same layout. So a per-block slot claim gives block 0, block 1 and block 2
    // the SAME slot: each refill overwrites the previous block's bytes while the
    // module's tensors still point into them. Deterministic corruption, which is
    // why it survives an md5 check.
    //
    // MEASURED: Z-Image bf16, 1024x1024. `step=0 v mean=0.0888 std=1.4250` --
    // healthy. `step=1 v mean=nan std=nan`, and every step after it. The decode
    // then returned a FULLY BLACK image at HTTP 200.
    //
    // This path used to be protected by ACCIDENT: the block loaders opened no
    // WeightTenantScope, plan_fill refuses an unnamed tenant, and the refusal
    // dropped the block into ordinary band allocations, which is correct
    // behaviour arrived at for the wrong reason. Naming those allocations --
    // which is right, and which section 0.1 requires -- removed the accident and
    // exposed the real defect underneath.
    //
    // The condition is the LIFETIME, not the bracket. Lifetime::Ring is set by
    // the streaming loader around the whole block walk and is true whether or
    // not the ring lookup succeeded, so it states the invariant the ring bracket
    // was only standing in for: these bytes are a rotating window, and a fixed
    // per-layout home is exactly what they must not have.
    const bool streaming_block =
        fb::LifetimeScope::current() == fb::Lifetime::Ring
        || (dev.is_cuda()
            && fb::FbCudaAllocator::instance().arena(dev.index()) != nullptr
            && fb::FbCudaAllocator::instance().arena(dev.index())->ring_filling());

    if (dev.is_cuda() && !streaming_block && fb::FbCudaAllocator::use_slots()) {
        if (auto* arena = fb::FbCudaAllocator::instance().arena(dev.index())) {
            const auto lay = module_layout(m, float_dtype);
            const auto& tenant = fb::WeightTenantScope::current();
            if (auto plan = arena->plan_fill(lay.hash, lay.bytes, tenant)) {
                // (The shadow-ledger pin cross-check that sat here is deleted
                // with the shadow; plan_fill's own pin authority is the slot
                // table, fed by the same residency propagation.)
                // 1. EVICT FOR REAL. forget_label runs the displaced tenancy's
                //    unload hook, which drops the owner's module and releases
                //    the tensors referencing this slot. Only after that is the
                //    memory genuinely ours to overwrite.
                bool may_fill = true;
                bool refill_pending = false;
                std::uint64_t refill_gen_before = 0;
                if (!plan->must_evict.empty()) {
                    // The hook DECLINES when someone is still forwarding through
                    // the displaced module. Honour it: committing anyway resets
                    // the cursor and the walk below writes this checkpoint's
                    // weights over tensors the other one is still reading.
                    auto& res = residency_of(dev.index());
                    // No row at all means nobody claims these bytes -- an
                    // occupant whose owner never registered a tenancy. That is
                    // safe to overwrite; a DECLINE is not, and conflating the
                    // two would either corrupt or wedge the slot forever.
                    may_fill = !res.has_tenancy(plan->must_evict)
                            || res.forget_label(plan->must_evict);
                    if (may_fill) {
                        // The REFILL line moves BELOW the commit (r5
                        // P3-REFILL-LOG-PLUS-ONE): generations are globally
                        // monotonic now, so "gen+1" was a fabricated
                        // prediction. Capture the before value here; the
                        // line prints the REAL after value post-commit.
                        refill_pending = true;
                        refill_gen_before =
                            arena->tenant_generation(plan->must_evict);
                    } else {
                        // Fall back to a normal band allocation for this load.
                        // Slower and it costs real memory, but it is memory
                        // nobody else is using -- which is the whole difference.
                        spdlog::warn("[fb-slot] dev={} key=0x{:x} {} DECLINED "
                                     "eviction (still in use) -- {} loads outside "
                                     "the slot",
                                     dev.index(), plan->key, plan->must_evict, tenant);
                    }
                }
                // 2. COMMIT. Resets the cursor so the walk reproduces the layout.
                // A refused commit (peer lane mid-fill, or the base vanished)
                // means this walk takes the band path: no end_fill guard, and
                // the log must not claim the slot (r4 F3-CALLER-BLIND).
                if (may_fill && arena->commit_fill(*plan, tenant)) {
                    _fb_fill.a = arena;
                    // SAY WHO WAS DISPLACED, FROM WHERE, AND AT WHAT
                    // GENERATION. A refill is the moment a slot's bytes stop
                    // meaning what they meant, so this line is the one that
                    // has to be correlatable against a forward that came out
                    // nan. Lane and generation are what make that possible:
                    // "REFILL X -> Y" alone cannot tell you whether anything
                    // was mid-read, and correlating bare timestamps against
                    // stage windows is what failed to settle it tonight.
                    // Both figures are REAL (r6 ARF-3/ARF-4): before is
                    // captured after forget_label granted but before the
                    // commit (no unload hook touches the slot table, so the
                    // gen cannot move in between); after is read by SPAN
                    // BASE off the very slot the commit stamped — a name
                    // scan could answer for a same-named sibling.
                    if (refill_pending)
                        spdlog::info("[fb-slot] dev={} lane={} key=0x{:x} REFILL "
                                     "{} -> {} ({} MiB, no allocation, gen {} -> {})",
                                     dev.index(), fb::current_lane(), plan->key,
                                     plan->must_evict, tenant,
                                     plan->slot_bytes >> 20,
                                     refill_gen_before,
                                     arena->generation_at(plan->base));
                    spdlog::debug("[fb-slot] dev={} key=0x{:x} base=+0x{:x} cap={}MiB "
                                  "n={} tenant={}{}",
                                  dev.index(), plan->key, plan->base,
                                  plan->slot_bytes >> 20, lay.tensor_count, tenant,
                                  plan->resident ? " (already resident)" : "");
                } else if (may_fill) {
                    // NAME THE DISPLACED TENANT (r6 ARF-1): forget_label
                    // already GRANTED above — its row is gone and its slot
                    // orphaned until the absent-row reclaim finds it. This
                    // line is the only place in the process that can say so.
                    spdlog::info("[fb-slot] dev={} key=0x{:x} '{}' commit "
                                 "refused — loading via the band path"
                                 " (displaced '{}' already forgotten)",
                                 dev.index(), plan->key, tenant,
                                 plan->must_evict.empty() ? "-"
                                                          : plan->must_evict);
                }
            }
        }
    }

    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target_dtype = fb_keeps_own_dtype(t.scalar_type()) ? t.scalar_type() : float_dtype;
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target_dtype)));
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target_dtype = (convert_buffers && !fb_keeps_own_dtype(t.scalar_type()))
                                ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target_dtype)));
    }
}

// ── Contiguous-slot fill for a HAND-LOADED, mixed-precision model ────────────
//
// The H3/LTX DiTs cannot use the uniform allocate_storage_on walk above — their
// checkpoints are mixed precision with NVFP4-packed triples, so they load
// per-tensor with their own loops. Without a slot, each per-tensor .to(device)
// is an independent Band::alloc that reuses+splits freed blocks, scattering
// ~12 GiB of DiT weights as 900+ pinned chunks that checkerboard the middle
// band — no contiguous run survives for the ~1.2 GiB dit_sample activation, and
// it OOMs on the DiT's OWN card (fragmentation, not capacity: run233). Reserving
// ONE slot for the whole model up front makes every per-tensor allocation bump
// within that span (t_filling_key), so the weights are contiguous and the free
// remainder is a single run the activation fits in.
//
// `total_bytes` is the model's device footprint — SafetensorsFile::
// sum_bytes_with_prefix("") is a close, safe estimate: the NVFP4-packed weights
// dominate and don't expand. Under-sizing is SAFE — WeightSlot::bump returns
// nullopt when the slot fills, so a small fp32-head overflow falls to the band
// (a minor tail, not the whole model). The returned guard ends the fill on scope
// exit; the loader's per-tensor allocations MUST run while it is alive. On a
// streamed DiT (blocks are a rotating ring, no fixed home) pass total_bytes=0 to
// skip it — the guard is inert.
struct WeightFillGuard {
    fb::Arena* a = nullptr;
    WeightFillGuard() = default;
    WeightFillGuard(WeightFillGuard&& o) noexcept : a(o.a) { o.a = nullptr; }
    WeightFillGuard& operator=(WeightFillGuard&& o) noexcept {
        if (this != &o) { if (a) a->end_fill(); a = o.a; o.a = nullptr; }
        return *this;
    }
    WeightFillGuard(const WeightFillGuard&)            = delete;
    WeightFillGuard& operator=(const WeightFillGuard&) = delete;
    ~WeightFillGuard() { if (a != nullptr) a->end_fill(); }
};

// A stable per-model slot key from the tenant label (deterministic FNV-1a),
// salted to stay clear of module_layout's shape-hash space so a DiT slot never
// aliases a UNet/VAE slot. Same tenant → same key → a reload REFILLS the slot.
inline fb::LayoutKey weight_fill_key(const std::string& tenant) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : tenant) { h ^= c; h *= 1099511628211ULL; }
    return static_cast<fb::LayoutKey>(h ^ 0xD17D17D17D17D17DULL);
}

inline WeightFillGuard begin_weight_fill(torch::Device dev, fb::LayoutKey key,
                                         std::size_t total_bytes) {
    WeightFillGuard g;
    if (!dev.is_cuda() || total_bytes == 0 || !fb::FbCudaAllocator::use_slots())
        return g;
    auto* arena = fb::FbCudaAllocator::instance().arena(dev.index());
    if (arena == nullptr) return g;
    const std::string& tenant = fb::WeightTenantScope::current();
    if (tenant.empty()) {
        spdlog::warn("[weight-fill] dev={} SKIP: no tenant scope (bytes={} MiB)",
                     dev.index(), total_bytes >> 20);
        return g;
    }
    auto plan = arena->plan_fill(key, total_bytes, tenant);
    if (!plan) {
        // REPAIR: no contiguous span for the big DiT slot — the card is
        // fragmented by now-IDLE tenants (image models the drain left behind,
        // or a prior video DiT). The video job was admitted for this footprint,
        // so the bytes exist; they just aren't coalesced. make_room evicts the
        // unpinned occupants and reaps their slots, coalescing a contiguous
        // region, then plan_fill can carve the slot. (Pinned/active tenants are
        // protected, so a genuinely co-resident running job is never displaced —
        // in that case we fall back to per-tensor, same as before.)
        fb::FbCudaAllocator::make_room(dev.index(), total_bytes);
        plan = arena->plan_fill(key, total_bytes, tenant);
        if (!plan) {
            spdlog::debug("[weight-fill] dev={} '{}' no contiguous {} MiB span even "
                          "after make_room (co-resident pinned work) — per-tensor "
                          "fallback", dev.index(), tenant, total_bytes >> 20);
            return g;
        }
        spdlog::info("[weight-fill] dev={} '{}' reserved {} MiB after defrag",
                     dev.index(), tenant, total_bytes >> 20);
    }
    bool may_fill = true;
    if (!plan->must_evict.empty()) {
        auto& res = residency_of(dev.index());
        // Evict the displaced tenant FOR REAL before committing (same discipline
        // as allocate_storage_on): a commit over a still-referenced module resets
        // the cursor under its live tensors.
        may_fill = !res.has_tenancy(plan->must_evict)
                || res.forget_label(plan->must_evict);
    }
    if (may_fill) {
        if (arena->commit_fill(*plan, tenant)) {
            g.a = arena;
            spdlog::info("[weight-fill] dev={} '{}' contiguous slot {} MiB "
                         "(evicted '{}')", dev.index(), tenant, total_bytes >> 20,
                         plan->must_evict.empty() ? "-" : plan->must_evict);
        } else {
            // Truthful on refusal (r4 F3-CALLER-BLIND, r6 ARF-1): no guard,
            // no slot claim — the load proceeds per-tensor in the band, and
            // the tenant this plan already displaced is named.
            spdlog::info("[weight-fill] dev={} '{}' commit refused — "
                         "per-tensor band fallback (displaced '{}')",
                         dev.index(), tenant,
                         plan->must_evict.empty() ? "-" : plan->must_evict);
        }
    }
    return g;
}

template <typename Module>
void load_module_from_weights(Module& m,
                              const Weights& weights,
                              torch::Device device,
                              c10::ScalarType dtype,
                              const char* name,
                              const std::string& tenant_override = std::string{})
{
    auto t0 = std::chrono::steady_clock::now();
    // The tenant must identify the CHECKPOINT, not the component. `name` is the
    // component label ("UNet"), so every SDXL checkpoint would look like the
    // same tenant and a swap would be reported as already-resident.
    // Weights::label() is "<checkpoint>.<component>", which is exactly the
    // identity a slot's occupancy is about.
    //
    // tenant_override: a VARIANT of these weights that will be mutated in place
    // after the fill (a GPU-resident LoRA bake) must occupy the slot under its
    // OWN name from the first byte, never the clean checkpoint's. Filling under
    // the clean name and renaming afterwards left a window in which the slot
    // read "clean, unpinned" while its bytes were being rewritten -- and a
    // concurrent clean load matched it by name and re-walked the same bytes
    // (the sucrose 2026-08-17 12:59 torn-UNet NaN). Under its own name the
    // clean occupant is DISPLACED through the ordinary refill path (evict for
    // real, then fill), and a concurrent clean load sees a different tenant.
    fb::WeightTenantScope _fb_tenant(
        !tenant_override.empty() ? tenant_override
        : !weights.label().empty() ? weights.label()
                                   : std::string(name != nullptr ? name : ""));
    // CURRENT STREAM, NOT THE DEVICE -- on both of these.
    //
    // These two brackets exist to make the alloc/load timings below mean
    // something and to guarantee this load's copies have landed before the
    // caller touches the module. Both are properties of THIS thread's stream.
    //
    // torch::cuda::synchronize(index) waits for every stream on the card, so on
    // a multi-lane device every component load blocked on every other lane's
    // in-flight work -- and this is THE loading path, so that was every load of
    // every engine. It also poisoned the numbers it was placed here to collect:
    // a load reported the tail of somebody else's denoise as its own H2D time.
    // (component_model.hpp measured that directly: 0.32 GiB/s against
    // 4.98 GiB/s for identical work, the 15x being peer waiting.)
    allocate_storage_on(*m, device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    auto t1 = std::chrono::steady_clock::now();
    auto stats = weights.load_into(*m, device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    auto t2 = std::chrono::steady_clock::now();
    // SUB-MILLISECOND, because integer ms is not fine enough to judge a small
    // component. The SDXL VAE moves 159.6 MiB, which at this link is 12.06 ms;
    // truncated to 12 or rounded up to 13 that is a 4-8% error, and it read as
    // "92.8% of link" -- a shortfall that existed only in the timer.
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    // Bill the allocator bracket to the stage as its own OVERLAY: a fill whose
    // alloc went 10 ms -> 100,866 ms while its PCIe copy stayed ~450 ms was
    // invisible in the stage bill (folded into "load"). Overlay only — this
    // time is already inside t_load_total_ms via ComponentLoadScope; a second
    // subtraction would corrupt pure-compute.
    foxburrow::add_stage_alloc_ms(static_cast<std::int64_t>(ms(t0, t1)));
    // RATE AND TRANSFER SHAPE, not just a duration. This is the load path for
    // every non-streaming component, and "load=392ms" alone cannot say whether
    // that is the link's fault. `packed` is the tell: a page-locked master
    // sends every tensor direct, so a non-zero packed count means the source
    // was PAGEABLE and the bytes took the slow route (master -> slab -> ring
    // -> GPU) regardless of how big the transfer was.
    const double mib_  = stats.bytes_copied / (1024.0 * 1024.0);
    const double ld_ms = ms(t1, t2);
    const double gbps_ = ld_ms > 0.0 ? (mib_ * 1048576.0 / 1e9) / (ld_ms / 1000.0) : 0.0;
    const double ceil_ = device.is_cuda()
        ? PcieTopology::instance().leaf_achievable_bpms(device.index()) * 1000.0 / 1e9
        : 0.0;
    spdlog::info("  [{}] alloc={:.1f}ms, load={:.1f}ms = {:.2f} GB/s{} "
                 "(params={} buffers={} MB={:.1f} | {} direct + {} packed in {} slab(s){} "
                 "missing={} mismatched={})",
                 name, ms(t0, t1), ms(t1, t2), gbps_,
                 ceil_ > 0.0 ? fmt::format(" [{:.0f}% of {:.2f} link]",
                                           100.0 * gbps_ / ceil_, ceil_)
                             : std::string{},
                 stats.params_loaded, stats.buffers_loaded, mib_,
                 stats.direct_tensors, stats.packed_tensors, stats.slabs_flushed,
                 stats.converted ? fmt::format("; {} CONVERTED -> {:.0f} MiB ",
                                               stats.converted,
                                               stats.converted_bytes / (1024.0 * 1024.0))
                                 : std::string{" "},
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

// ---- resident-or-streamed: ONE decision, for every component ---------------
//
// Section 0.2: streaming is a property of the ALLOCATOR, not of an engine. Any
// component of any engine can be streamed -- a DiT, a text encoder, a VAE, an
// SDXL UNet on a small enough card -- and nothing about that is a feature of
// the engine. It is the allocator answering "this does not fit resident".
//
// So the question is asked in ONE place, of the arena, with one set of rules:
//
//   * against the CEILING, not free-right-now. "Can this be resident?" is about
//     what the card can give up, and a component this job is about to drop
//     anyway must not push the DiT onto the slow path. Both engines learned
//     this separately and one of them learned it the hard way: the earlier code
//     evicted first and then measured, so the measurement destroyed components
//     the DiT would have fit alongside and the answer was read off a card the
//     question itself had emptied.
//   * weights AND the job's activation, together. Weights that fit with no room
//     left to compute are not resident, they are stuck.
//   * `always_stream` is a DEBUGGING override and the only hardcoded input. It
//     forces the slow path; there is deliberately no force-resident twin, since
//     that one can only turn a slow job into a failed one.
//
// A card with no arena answers RESIDENT: unknown must not read as "too small",
// or an un-instrumented card silently runs everything on the streaming path.
[[nodiscard]] inline bool stream_component(torch::Device dev,
                                           std::size_t weight_bytes,
                                           std::size_t activation_bytes,
                                           const char* tune_label)
{
    if (!dev.is_cuda()) return false;
    if (tune_label != nullptr && runtime_tuning().stream_always(tune_label)) {
        spdlog::info("[stream] {} forced to STREAM by always_stream", tune_label);
        // The card must still learn the decision: this early return skipped
        // note_video_streamed, so a forced-stream DiT left the dwell believing
        // the previous (possibly resident) verdict.
        if (Gpus::initialised())
            Gpus::instance().card(dev.index()).note_video_streamed(true);
        return true;
    }
    auto* a = fb::FbCudaAllocator::instance().arena(dev.index());
    if (a == nullptr) return false;

    const std::size_t need = weight_bytes + activation_bytes;
    const auto fit = a->can_fit(need);
    // TWO tests, both required for RESIDENT. The ceiling test above was the
    // whole story under the stock caching allocator (one pool, any free byte
    // usable for anything). Under the arena it is not: the weights sit in the
    // weights band, and the activation must be PLACED in the middle band, so
    // "weights + activation fit the card" can be true while the activation
    // does not fit the band that has to hold it. That is exactly how a 10 s
    // 768x768 H3 clip -- 12 GiB DiT + ~10 GiB activation, 21.6 of a 30 GiB
    // card -- went RESIDENT and then OOM-looped for four days: its activation
    // needed ~11-12 GiB of a 12.2 GiB middle (~90% occupancy), where no
    // placement policy can guarantee the 2.4 GiB contiguous intermediate.
    //
    // So the activation must also fit the middle WITH HEADROOM. Live
    // intermediates cannot move, so the free space fragments as the forward
    // runs; kResidentActivationShare is how much of the middle the ESTIMATED
    // activation may claim and still leave room for that. 70%: measured on the
    // 5090, the same clip failed every attempt at 79% (12.2 GiB middle) and at
    // 69% (14.0 GiB middle) completed 5 of 6 first tries, the sixth fragmenting
    // once and completing on the bounded retry -- the estimate itself runs low
    // (fp32 q/k/v + rope copies are not in it). The owner's call: resident is
    // the fast path and a rare retry is acceptable, so the line sits just above
    // the largest clip that runs resident today. Above the line the DiT streams
    // instead: its blocks come through a small ring, the weights band empties,
    // and the activation has the middle plus that band to spread over. Slower
    // per block, but it FINISHES -- "allow streaming for the larger gens".
    constexpr std::size_t kResidentActivationShareNum = 7, kResidentActivationShareDen = 10;
    // Re-based (WORKING_PLAN section 4): scratch_capacity() is the whole
    // budget B under the unified space — there is no separate middle — so
    // the resident test charges the component's OWN weights against it
    // first. The 70% share is kept until the soak re-measures it; the
    // note_video_streamed side effect is deterministic again (B is a boot
    // constant, not a re-carve-dependent split).
    const std::size_t budget  = a->scratch_capacity();
    const std::size_t scratch = budget > weight_bytes ? budget - weight_bytes : 0;
    const bool act_fits_scratch =
        budget == 0 || activation_bytes <= scratch * kResidentActivationShareNum / kResidentActivationShareDen;
    const bool resident = fit.fits_ever && act_fits_scratch;
    // Print the THRESHOLD the activation is compared against, not the scratch
    // it is a share of: "activation 15151 vs 70% of scratch 19354" read as a
    // pass when the test (15151 <= 13548) had failed.
    spdlog::info("[stream] {} fit: weights {} MiB + activation {} MiB = {} MiB "
                 "vs ceiling {} MiB; activation {} MiB vs resident limit {} MiB "
                 "({}% of {} MiB scratch) -> {}{}",
                 tune_label != nullptr ? tune_label : "component",
                 weight_bytes >> 20, activation_bytes >> 20, need >> 20,
                 fit.ceiling >> 20, activation_bytes >> 20,
                 (scratch * kResidentActivationShareNum / kResidentActivationShareDen) >> 20,
                 kResidentActivationShareNum * 100 / kResidentActivationShareDen, scratch >> 20,
                 resident ? "RESIDENT" : "STREAM",
                 (!resident && fit.fits_ever) ? " (activation would crowd the scratch band)" : "");
    // TELL THE CARD, so the video-mode dwell knows whether it is protecting
    // anything. This is the one place the answer is known, and every video
    // family routes its DiT through here.
    if (dev.is_cuda() && Gpus::initialised())
        Gpus::instance().card(dev.index()).note_video_streamed(!resident);
    return !resident;
}

// The SAME verdict as stream_component, with no logging and no side effect on
// the card: for admission gates that must charge the streamed footprint when
// the component is going to stream. Kept next to it so the two tests cannot
// drift apart. (always_stream is not consulted: the gate wants the structural
// answer, and a forced stream only ever makes the footprint smaller.)
[[nodiscard]] inline bool would_stream_component(torch::Device dev,
                                                 std::size_t weight_bytes,
                                                 std::size_t activation_bytes)
{
    if (!dev.is_cuda()) return false;
    auto* a = fb::FbCudaAllocator::instance().arena(dev.index());
    if (a == nullptr) return false;
    const auto fit = a->can_fit(weight_bytes + activation_bytes);
    constexpr std::size_t kNum = 7, kDen = 10;   // == kResidentActivationShare above
    const std::size_t budget  = a->scratch_capacity();
    const std::size_t scratch = budget > weight_bytes ? budget - weight_bytes : 0;
    const bool act_fits_scratch = budget == 0 || activation_bytes <= scratch * kNum / kDen;
    return !(fit.fits_ever && act_fits_scratch);
}

}  // namespace foxburrow
