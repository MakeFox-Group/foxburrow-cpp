// cuda_allocator.cpp — the libtorch binding. Policy lives in cuda_arena.cpp.

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/band_hint.hpp"

#include "foxburrow/lane_heap.hpp"   // P6 §5.5 shadow replay
#include "foxburrow/ledger.hpp"   // P1 shadow: every arena mint/free mirrored

#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream / getDefaultCUDAStream
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include <c10/util/Backtrace.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>

namespace fb {

namespace {

AllocatorMode g_mode = AllocatorMode::Off;
bool          g_serve_weights = false;
bool          g_use_slots     = false;

int current_device() noexcept {
    c10::DeviceIndex d = 0;
    if (c10::cuda::GetDevice(&d) != cudaSuccess) return 0;
    return static_cast<int>(d);
}

// Shadow-mode interposition. Stock allocated the memory and owns the real
// deleter; we wrap so a free is visible to the tracer WITHOUT changing who
// actually frees or when. One heap node per allocation -- host-side only, and
// only while shadow mode is on.
struct Wrap {
    void*             ptr          = nullptr;
    void*             orig_ctx     = nullptr;
    c10::DeleterFnPtr orig_deleter = nullptr;
    int               device       = 0;
};

// ---------------------------------------------------------------------------
// P1 SHADOW LEDGER. Every arena-served mint and free is double-entered into a
// per-device ledger::Ledger that mirrors the arena's PLACEMENTS (claim at the
// arena's chosen offset, never its own choice). The arena keeps serving; the
// shadow only checks. Two divergences are structural and alarm immediately:
//
//   - a mint whose range overlaps what the shadow believes is live: the arena
//     double-served, which is the black-PNG / NaN-latent class in the making;
//   - a free of an address the shadow has no record of: accounting split.
//
// Timing semantics differ ON PURPOSE: the arena defers frees behind stream
// events; the shadow frees at deallocate() time. So the shadow's free_total
// is an upper bound on the arena's usable bytes and totals are NOT compared —
// only the structural invariants above are. Event-mirrored parking arrives
// with the reaper work (P4).
// ---------------------------------------------------------------------------
struct ShadowLive {
    foxburrow::ledger::Extent   ext;
    std::int16_t                lane = -1;
    foxburrow::ledger::Lifetime lt   = foxburrow::ledger::Lifetime::Transient;
    // The arena has RETURNED the span this extent sits in (slot reap, ring
    // release -- see shadow_settle_span) and the extent's DataPtr has not
    // died yet. Not freed here, on purpose: the placer must keep steering
    // hints away from bytes a straggling reader may still hold (run195).
    // But when the ARENA's own placement lands a block on it, that is the
    // slot design working as documented -- the displaced module's frees
    // arrive after the space is reused -- and the mint mirrors it instead
    // of calling it a double-serve.
    bool                        returned = false;
};

struct ShadowDomain {
    std::mutex mu;
    std::unique_ptr<foxburrow::ledger::Ledger> led;
    std::uintptr_t base = 0;
    std::unordered_map<std::uintptr_t, ShadowLive> live;
    // Tracer→Ledger step b (data side): the shadow's tenants, keyed by the
    // resolved owner name, so its extents are NAMED and carry the owner
    // object — what the map walk needs to render from the Ledger instead of
    // the Tracer. Created on first sight; an owner-less mint stays kNoTenant.
    std::unordered_map<std::string, foxburrow::ledger::TenantId> tenants_by_name;
    // Tracer→Ledger step c: per-lane live/peak watermarks, maintained at
    // mint/free, peak reset at stage boundaries by the runner's bracket —
    // the shadow-side twin of the Tracer's live_peak, A/B-logged there.
    static constexpr std::size_t kWmLanes = 16;
    std::uint64_t lane_live[kWmLanes]{};
    std::uint64_t lane_peak[kWmLanes]{};
    // P6 step a placement-parity counters (see shadow_mint).
    std::uint64_t place_agree = 0, place_diverge = 0;
    // P6 §5.5 LaneHeap SHADOW: one heap per lane, sized from the arena's
    // own lane band, replaying every transient mint/free and reset at the
    // lane drain — scoring the heap's fit-rate against real traffic BEFORE
    // any binding exists. served/escalated are the numbers the binding's
    // go/no-go reads (escalated = would have needed a Ledger re-grant).
    foxburrow::LaneHeap heap[kWmLanes];
    bool heap_sized[kWmLanes]{};
    std::uint64_t heap_served = 0, heap_escalated = 0;
    // Region-sizing measurement (the 44-50% serve rate's follow-through):
    // at every escalation, the live+request sum is the region size that
    // WOULD have served it. The running max per lane is what the binding
    // sizes regions from — measured want, not band inheritance.
    std::uint64_t heap_want_peak[kWmLanes]{};
    // Arena address → (lane, heap offset) for served replays, so real frees
    // and lane drains reach the right shadow heap entry.
    std::unordered_map<std::uintptr_t, std::pair<std::uint32_t, std::uint64_t>>
        heap_by_addr;
    // Addresses whose extents the shadow force-released to mirror an in-place
    // slot refill (see shadow_mint). The superseded module's DataPtr frees
    // arrive AFTER the refill by design; a tombstoned free is expected and
    // consumed silently. A tombstone that is never consumed is a leak signal,
    // reported in the heartbeat.
    std::unordered_map<std::uintptr_t, std::size_t> tombstones;
    // Settle-time frees (MUST item 1): extents whose DataPtr died but whose
    // bytes the arena still holds parked behind stream events. The Ledger
    // frees them only when the arena's settle-notify announces the bytes are
    // genuinely back in service, so led->free_contiguous() is SERVABLE truth
    // — the gigabytes-optimistic divergence the saturation taxonomy measured
    // cannot recur by construction.
    std::unordered_map<std::uintptr_t, foxburrow::ledger::Extent> settle_wait;
    std::uint64_t mints = 0, frees = 0, overlap_div = 0, unknown_free = 0,
                  refills = 0, superseded = 0;
    // Stale extents freed because the arena served over them inside a span
    // it had already announced returned. A running total, in the heartbeat:
    // this is the count that used to be a divergence storm.
    std::uint64_t reused_returned = 0;
    // Ghost extents freed because the arena served over them OUTSIDE any
    // returned span (the loud path), plus ghosts swept at a clean lane
    // reset. Non-zero means the shadow lost track of a free somewhere and
    // was re-synced; the divergence lines say where.
    std::uint64_t healed = 0;
};

ShadowDomain& shadow_of(int device) {
    static ShadowDomain doms[16];
    if (device < 0 || device >= 16) device = 0;
    return doms[device];
}

const char* led_lifetime_name(foxburrow::ledger::Lifetime lt) {
    using L = foxburrow::ledger::Lifetime;
    switch (lt) {
        case L::Transient: return "transient";
        case L::Stage:     return "stage";
        case L::Weights:   return "weights";
        case L::Workspace: return "workspace";
        case L::Foreign:   return "foreign";
    }
    return "?";
}

foxburrow::ledger::Lifetime shadow_lifetime(Lifetime lt) {
    using L = foxburrow::ledger::Lifetime;
    switch (lt) {
        case Lifetime::Weights:   return L::Weights;
        case Lifetime::Workspace: return L::Workspace;
        case Lifetime::Transient: return L::Transient;
        default:                  return L::Stage;   // Ring/Pool/Job/Bootstrap
    }
}

void shadow_mint(Arena* a, std::uintptr_t addr, std::size_t bytes,
                 Lifetime lt, std::uint32_t lane) {
    ShadowDomain& s = shadow_of(a->device());
    // LOCK ORDER: arena -> shadow, NEVER the reverse. The place-hint and
    // settle-notify hooks run UNDER the arena lock and take s.mu, so any
    // arena call made while holding s.mu is a deadly embrace — run180
    // wedged exactly there (shadow_mint holding s.mu in
    // preferred_band_span vs shadow_place_hint holding arena.mu wanting
    // s.mu). Every arena read this function needs is hoisted here, before
    // the shadow lock.
    const Span pre_span      = a->span();
    const Span pre_band_span = a->preferred_band_span(lt, lane);
    // HOISTED ABOVE lk(s.mu) DELIBERATELY, exactly like pre_band_span.
    //
    // Both of these take the ARENA's mutex. Taking it while already holding the
    // shadow's s.mu inverts the lock order against release_immediate_locked_,
    // which runs UNDER the arena lock and calls g_settle_notify into shadow
    // code that wants s.mu. Doing it the other way round deadlocked the daemon
    // within minutes: one thread in allocate -> drain_pending_locked_ ->
    // release_immediate_locked_ holding the arena lock and waiting on s.mu,
    // another in shadow_mint holding s.mu and waiting on the arena lock.
    // `addr` is a parameter, so there is no reason to compute this late.
    const Span served_band_span = a->owning_band_span(addr);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) {
        const auto span = pre_span;
        s.base = span.base;
        // Alignment 1: the arena's arithmetic is the ground truth being
        // mirrored, byte for byte.
        s.led  = std::make_unique<foxburrow::ledger::Ledger>(span.bytes, 1);
    }
    ++s.mints;
    foxburrow::ledger::Tag tag;
    tag.lane     = static_cast<std::int16_t>(lane);
    tag.lifetime = shadow_lifetime(lt);
    // Name the extent's tenant from the calling thread's alloc owner — the
    // same resolution the Tracer records — so the shadow's occupancy() can
    // serve the approved map (step b). Owner-less mints stay anonymous.
    //
    // INSIDE A WEIGHT FILL, THE SLOT'S NAME WINS.
    //
    // These two namings disagreed, and the ledger IS the occupancy authority:
    // set_slot_occupancy_authority answers plan_fill by calling
    // shadow_tenant_bytes(dev, <ARENA slot tenant>). The arena names a slot
    // from WeightTenantScope — the weights bag label — while this mint named
    // the same bytes from the model's alloc owner, which is "<label>.<subkind>".
    //
    // For a bf16 UNet both are "novaFurryXL_V160.unet" and it worked by
    // coincidence. For the fp8 form the bag is "unet-fp8:novaFurryXL_V160"
    // while the alloc owner is still "novaFurryXL_V160.unet", so every
    // occupancy query about an fp8 slot looked up a key the ledger had never
    // created and answered ZERO — which plan_fill logs as
    //
    //   [derive-ab] OCCUPANCY DISAGREEMENT on 'unet-fp8:X': ledger=false slot=true
    //
    // and then BELIEVES (`occupied = led_occ`), so a live fp8 tenant reads as
    // an empty slot. Every fp8 slot on the fleet was in that state; the
    // warning fired only on unet-fp8: tenants for exactly this reason.
    //
    // The fill's bytes ARE the slot's, so the slot's name is the correct one.
    // Outside a fill WeightTenantScope is empty and the alloc owner still
    // answers, unchanged.
    std::string tenant_name = fb::WeightTenantScope::current();
    auto own = fb::current_alloc_owner();
    if (tenant_name.empty()) tenant_name = own.name;
    if (!tenant_name.empty()) {
        auto [it, fresh] = s.tenants_by_name.try_emplace(tenant_name, 0);
        if (fresh) it->second = s.led->create_tenant(tenant_name);
        tag.tenant = it->second;
        if (!own.obj.expired())
            s.led->set_tenant_owner(it->second, std::move(own.obj));
    }
    if (lane < ShadowDomain::kWmLanes) {
        s.lane_live[lane] += bytes;
        s.lane_peak[lane] = std::max(s.lane_peak[lane], s.lane_live[lane]);
        // LaneHeap shadow: replay every transient through the heap that
        // would own it under §5.5, sized from the arena's own lane band.
        if (lt == Lifetime::Transient) {
            if (!s.heap_sized[lane]) {
                const Span band = pre_band_span;
                if (band.bytes > 0) {
                    s.heap[lane].reset_region(band.bytes);
                    s.heap_sized[lane] = true;
                }
            }
            if (s.heap_sized[lane]) {
                if (const auto ho = s.heap[lane].alloc(bytes)) {
                    ++s.heap_served;
                    s.heap_by_addr[addr] = {lane, *ho};
                } else {
                    ++s.heap_escalated;
                    s.heap_want_peak[lane] = std::max(
                        s.heap_want_peak[lane],
                        s.heap[lane].live() + bytes);
                }
            }
        }
    }
    // P6 step a — placement parity probe: where would the Ledger's OWN
    // best-fit have put this, versus where the arena actually did? Counted,
    // not judged: offsets legitimately differ while the arena's band policy
    // exists; the ratio and its trend are what step a's gate reads before
    // any placement authority moves. Reported every 64k mints.
    // Sampled (1 in 16): the directional probe walks free extents, and the
    // probe is diagnostics, not the allocator. Direction mirrors the arena's
    // is_weighty rule: Weights/Ring grow low, everything else grows high.
    if ((s.mints & 0xFull) == 0) {
        const bool low = (lt == Lifetime::Weights || lt == Lifetime::Ring);
        // Band-bounded (P6 §5.2 slice 2): probe inside the arena's OWN
        // first-choice band for this (lifetime, lane), not the whole carve —
        // the whole-carve directional form measured 1% agreement because
        // transients land in per-lane bands, not at the carve's high edge.
        // The band that SERVED this allocation, not the one we hoped for. The
        // preferred-band form compared spilled blocks against a window they
        // were never in, so `agree` stopped moving the moment traffic started
        // spilling and the ratio decayed toward zero — 0.2% on dev 1 here. That
        // is a property of the probe, not of the Ledger's placement.
        const Span band = served_band_span.bytes != 0 ? served_band_span
                                                      : pre_band_span;
        const auto want = band.bytes == 0
            ? s.led->peek_alloc_directional(bytes, low)
            : s.led->peek_alloc_window(bytes, band.base - s.base,
                                       band.base - s.base + band.bytes, low);
        if (want) {
            if (*want == addr - s.base) ++s.place_agree;
            else                        ++s.place_diverge;
            if (((s.place_agree + s.place_diverge) & 0xFFFull) == 0)
                spdlog::info("[place-ab] dev={} ledger-vs-arena placement: "
                             "agree={} diverge={} ({:.1f}%)",
                             a->device(), s.place_agree, s.place_diverge,
                             100.0 * s.place_agree /
                                 double(s.place_agree + s.place_diverge));
        }
    }
    auto e = s.led->claim(addr - s.base, bytes, tag);
    if (!e && lt == Lifetime::Weights) {
        // THE IN-PLACE SLOT REFILL, mirrored. The arena's swap is plan →
        // evict → commit → overwrite: the displaced module's DataPtr frees
        // arrive AFTER the new fill mints into the same addresses (they may
        // be parked behind stream events on top). The arena has proven the
        // overwrite safe; the shadow's job is to mirror it, not to fight it.
        // A weights-over-WEIGHTS collision therefore force-releases the
        // superseded extents and tombstones their addresses so the late
        // frees are consumed silently. Anything NON-weights in the way is a
        // genuine double-serve and stays a loud divergence.
        const auto in_way = s.led->live_in(addr - s.base, bytes);
        bool all_weights = !in_way.empty();
        for (const auto& row : in_way) {
            if (row.tag.lifetime != foxburrow::ledger::Lifetime::Weights) {
                all_weights = false;
                break;
            }
        }
        if (all_weights) {
            ++s.refills;
            // SLOT ABSORPTION GATE ([slot-ab], the P6 step-c probe): every
            // refill is the slot machinery's defining op, and the shadow
            // re-derives it here from pure Ledger arithmetic (in-way weights
            // extents freed, new tenant claimed). If the shadow's view of
            // the DISPLACED tenant's total bytes matches what the refill is
            // taking over, the Ledger can own slots — same measure-first
            // pattern as place-ab/peak-ab. Displaced name from the victim
            // rows' tenants; sampled per refill (refills are rare).
            std::uint64_t pre_bytes = 0;
            foxburrow::ledger::TenantId vt = 0;
            if (!in_way.empty() && in_way[0].tag.tenant != 0) {
                vt        = in_way[0].tag.tenant;
                pre_bytes = s.led->tenant_bytes(vt);
            }
            for (const auto& row : in_way) {
                const std::uintptr_t victim = s.base + row.off;
                s.led->free({row.off, row.len});
                if (auto lv = s.live.find(victim); lv != s.live.end()) {
                    const auto ln =
                        static_cast<std::size_t>(lv->second.lane);
                    if (ln < ShadowDomain::kWmLanes)
                        s.lane_live[ln] -=
                            std::min<std::uint64_t>(s.lane_live[ln],
                                                    lv->second.ext.len);
                    s.live.erase(lv);
                }
                ++s.tombstones[victim];   // COUNT, not exist: same address dies once per refill
                ++s.superseded;
            }
            // THE ABSORPTION RESHAPE (P6 step c): the slot renames WHOLESALE,
            // so the Ledger must too — retire every distinct displaced tenant
            // in full, not just the extents this claim collided with. The
            // probe measured the gap (in_way fragments of 0-120 MiB against
            // 1324 MiB tenants); retire_tenant is the wholesale primitive,
            // host-tested since P1. Remnant extents' late DataPtr frees hit
            // s.live and double-free harmlessly (Ledger::free of a Free
            // extent answers false, ignored by design).
            {
                std::set<foxburrow::ledger::TenantId> victims;
                for (const auto& row : in_way)
                    if (row.tag.tenant != 0) victims.insert(row.tag.tenant);
                // TOMBSTONE EVERY EXTENT of every victim BEFORE the retire —
                // not just the colliding rows. A remnant's late DataPtr free
                // otherwise lands after the space is re-claimed and frees
                // the NEW occupant (measured: 20 divergences on the first
                // wholesale soak). occupancy() names them all.
                for (const auto& r : s.led->occupancy()) {
                    using St = foxburrow::ledger::OccRow::State;
                    if (r.state != St::Live ||
                        victims.count(r.tag.tenant) == 0)
                        continue;
                    const std::uintptr_t va = s.base + r.off;
                    if (auto lv = s.live.find(va); lv != s.live.end()) {
                        const auto ln =
                            static_cast<std::size_t>(lv->second.lane);
                        if (ln < ShadowDomain::kWmLanes)
                            s.lane_live[ln] -= std::min<std::uint64_t>(
                                s.lane_live[ln], lv->second.ext.len);
                        s.live.erase(lv);
                    }
                    ++s.tombstones[va];
                }
                for (const auto t : victims) {
                    (void)s.led->retire_tenant(t);
                    // Generation continuity for the third read transfer:
                    // the refill is exactly what mark_refilled records, and
                    // the tenant row survives retire (bytes zero, id kept),
                    // so ledger generations track refills like slot gens.
                    s.led->mark_refilled(t);
                }
                if (vt != 0) {
                    const auto post = s.led->tenant_bytes(vt);
                    spdlog::info("[slot-ab] dev={} refill: tenant {} "
                                 "pre={}MiB post={}MiB ({})",
                                 a->device(), vt, pre_bytes >> 20,
                                 post >> 20,
                                 post == 0 ? "WHOLESALE-EXACT"
                                           : "REMNANT-BUG");
                }
            }
            e = s.led->claim(addr - s.base, bytes, tag);
        }
    }
    if (!e) {
        // THE RETURNED-SPAN REUSE, mirrored — for ANY lifetime. The arena
        // hands a reaped slot's span back to its band (step 3 of the ladder)
        // and the next ask that fits lands in it, transient or otherwise;
        // the evicted module's DataPtr frees are still on their way. The
        // shadow was told about the return (shadow_settle_span marked every
        // live extent under it) but until now only a WEIGHTS mint could
        // mirror the overwrite; anything else in the way was called a
        // double-serve. Same treatment as the slot refill above: free the
        // stale extents, tombstone them so their late frees are consumed
        // silently, and claim.
        //
        // EVERY in-way extent must carry the mark. One that does not is a
        // block the arena never announced as returned, and serving over it
        // is exactly the double-serve this tripwire exists to catch.
        const auto in_way = s.led->live_in(addr - s.base, bytes);
        bool all_returned = !in_way.empty();
        for (const auto& row : in_way) {
            const auto lv = s.live.find(s.base + row.off);
            if (lv == s.live.end() || !lv->second.returned) {
                all_returned = false;
                break;
            }
        }
        if (all_returned) {
            for (const auto& row : in_way) {
                const std::uintptr_t victim = s.base + row.off;
                s.led->free({row.off, row.len});
                if (auto lv = s.live.find(victim); lv != s.live.end()) {
                    if (const auto ln = static_cast<std::size_t>(lv->second.lane);
                        ln < ShadowDomain::kWmLanes)
                        s.lane_live[ln] -= std::min<std::uint64_t>(
                            s.lane_live[ln], lv->second.ext.len);
                    s.live.erase(lv);
                }
                if (auto hb = s.heap_by_addr.find(victim); hb != s.heap_by_addr.end()) {
                    (void)s.heap[hb->second.first].free(hb->second.second);
                    s.heap_by_addr.erase(hb);
                }
                ++s.tombstones[victim];   // COUNT: the late free consumes one
                ++s.reused_returned;
            }
            e = s.led->claim(addr - s.base, bytes, tag);
        }
    }
    if (e) {
        s.live[addr] = ShadowLive{*e, tag.lane, tag.lifetime};
        return;
    }
    // LOUD, THEN HEAL. The line below is the tripwire and it stays: it is
    // how a nan render gets traced to the bytes another block was reading.
    // But the shadow used to stay wrong after firing it -- the ghost extents
    // it collided with were left in the Ledger, the served block was never
    // recorded (so its free arrived "never minted"), and lane_live kept the
    // mint without ever getting the free. One ghost under a lane's bump
    // region therefore turned every later mint in that region into a
    // divergence: maltose dev=5 logged 45,000 in twenty seconds with the
    // shadow's lane_live reading 1.09 TB on a 12 GB card, and its free
    // view -- which admission consults -- was fiction. The arena is the
    // authority; after saying so, the shadow takes its word: free what is
    // in the way, tombstone it so any late free is consumed, claim.
    ++s.overlap_div;
    const auto in_way = s.led->live_in(addr - s.base, bytes);
    if (s.overlap_div <= 20 || (s.overlap_div & 0xFFFu) == 0) {
        std::string what;
        for (std::size_t i = 0; i < in_way.size() && i < 4; ++i) {
            const auto& row = in_way[i];
            const auto lv = s.live.find(s.base + row.off);
            what += spdlog::fmt_lib::format("{}[+0x{:x} {}MiB {}{}]", i ? " " : "", row.off,
                                            row.len >> 20, led_lifetime_name(row.tag.lifetime),
                                            lv == s.live.end() ? " orphan" : "");
        }
        spdlog::error("[fb-shadow] dev={} DIVERGENCE #{}: arena served {} bytes "
                      "at +0x{:x} but the shadow holds that range non-free — "
                      "double-serve or missed free (lane={} lifetime={}); in the "
                      "way: {}{}. Re-synced to the arena.",
                      a->device(), s.overlap_div, bytes, addr - s.base, lane,
                      lifetime_name(lt), what.empty() ? "nothing (out of domain?)" : what,
                      in_way.size() > 4 ? spdlog::fmt_lib::format(" +{} more", in_way.size() - 4) : "");
    }
    for (const auto& row : in_way) {
        const std::uintptr_t victim = s.base + row.off;
        s.led->free({row.off, row.len});
        if (auto lv = s.live.find(victim); lv != s.live.end()) {
            if (const auto ln = static_cast<std::size_t>(lv->second.lane);
                ln < ShadowDomain::kWmLanes)
                s.lane_live[ln] -= std::min<std::uint64_t>(
                    s.lane_live[ln], lv->second.ext.len);
            s.live.erase(lv);
        }
        if (auto hb = s.heap_by_addr.find(victim); hb != s.heap_by_addr.end()) {
            (void)s.heap[hb->second.first].free(hb->second.second);
            s.heap_by_addr.erase(hb);
        }
        ++s.tombstones[victim];
        ++s.healed;
    }
    if (auto e2 = s.led->claim(addr - s.base, bytes, tag)) {
        s.live[addr] = ShadowLive{*e2, tag.lane, tag.lifetime};
        return;
    }
    // Still refused with nothing in the way: the address is outside the
    // Ledger's domain, or the claim failed for a reason the free map does
    // not show. Undo this mint's per-lane accounting so it does not leak
    // the way every un-recorded mint used to.
    if (lane < ShadowDomain::kWmLanes) {
        s.lane_live[lane] -= std::min<std::uint64_t>(s.lane_live[lane], bytes);
        if (auto hb = s.heap_by_addr.find(addr); hb != s.heap_by_addr.end()) {
            (void)s.heap[hb->second.first].free(hb->second.second);
            s.heap_by_addr.erase(hb);
        }
    }
}

// drain_lane recycles a lane's transient blocks WHOLESALE — the band cursor
// pulls back with no per-block deallocate, so without this the shadow keeps
// those extents live and the next stage's bump-allocations read as
// double-serves (measured: 20 paired overlap+unknown-free divergences per
// storm, all lifetime=transient, at consecutive bump addresses). Mirror the
// drain: force-free every live shadow extent tagged {this lane, Transient} and
// tombstone the addresses — a straggler DataPtr from the drained stage may
// still release later and must be consumed silently.
void shadow_lane_drain(int device, std::uint32_t lane, bool heap_reset,
                       std::uintptr_t span_base, std::size_t span_bytes) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return;
    // MIRROR THE DECISION, NOT THE INTENT. The arena resets a lane's heap
    // only when nothing in it is live; with residual readers it keeps the
    // heap and carries on. This used to force-free every (lane, Transient)
    // extent regardless -- so on a skipped reset the shadow declared blocks
    // dead that the arena, and their DataPtrs, still held. On a skipped
    // reset there is nothing to mirror: the frees arrive by DataPtr death
    // like any other, and the Ledger already tracks those.
    if (!heap_reset) return;

    // THE SPAN IS EMPTY -- the arena just said so. Anything the shadow still
    // holds inside it is a ghost, whatever tag it wears: an extent whose free
    // it missed, or a mint it filed under another lane. Freeing only the
    // (lane, Transient) extents left every other ghost in place, and one
    // ghost under the bump region turns the next stage's every mint into a
    // divergence. Sweep the span; say what was swept, so a recurring source
    // shows up by tag in the log rather than as a storm.
    const std::uintptr_t span_end = span_base + span_bytes;
    std::size_t ghosts = 0, ghost_bytes = 0;
    std::string ghost_tags;
    for (const auto& row : s.led->live_in(span_base - s.base, span_bytes)) {
        const std::uintptr_t va = s.base + row.off;
        s.led->free({row.off, row.len});
        ++s.tombstones[va];
        auto lv = s.live.find(va);
        const bool expected =
            lv != s.live.end() &&
            lv->second.lane == static_cast<std::int16_t>(lane) &&
            lv->second.lt   == foxburrow::ledger::Lifetime::Transient;
        if (lv != s.live.end()) {
            if (const auto ln = static_cast<std::size_t>(lv->second.lane);
                ln < ShadowDomain::kWmLanes)
                s.lane_live[ln] -= std::min<std::uint64_t>(
                    s.lane_live[ln], lv->second.ext.len);
            s.live.erase(lv);
        }
        if (!expected) {
            ++ghosts; ghost_bytes += row.len; ++s.healed;
            if (ghosts <= 4)
                ghost_tags += spdlog::fmt_lib::format(
                    "{}[+0x{:x} {}MiB {} lane={}{}]", ghosts > 1 ? " " : "",
                    row.off, row.len >> 20, led_lifetime_name(row.tag.lifetime),
                    row.tag.lane, lv == s.live.end() ? " orphan" : "");
        }
    }
    if (ghosts > 0) {
        static std::atomic<std::uint64_t> reports{0};
        const auto n = ++reports;
        if (n <= 20 || (n & 0xFFu) == 0)
            spdlog::warn("[fb-shadow] dev={} lane={} boundary reset swept {} ghost "
                         "extent(s), {} MiB, the shadow still held in a span the "
                         "arena declared empty: {}{}",
                         device, lane, ghosts, ghost_bytes >> 20, ghost_tags,
                         ghosts > 4 ? " ..." : "");
    }
    // Parked frees inside the span are settled by the reset too.
    for (auto it = s.settle_wait.begin(); it != s.settle_wait.end();) {
        const auto va = s.base + it->second.off;
        it = (va >= span_base && va < span_end) ? s.settle_wait.erase(it) : std::next(it);
    }
    // LaneHeap shadow: the drain IS the stage-boundary reset — O(1) forget,
    // plus purging this lane's replay mappings.
    if (lane < ShadowDomain::kWmLanes && s.heap_sized[lane]) {
        s.heap[lane].reset();
        for (auto hb = s.heap_by_addr.begin(); hb != s.heap_by_addr.end();)
            hb = (hb->second.first == lane) ? s.heap_by_addr.erase(hb)
                                            : std::next(hb);
    }
}

}  // namespace

void FbCudaAllocator::shadow_note_lane_drain(int device, std::uint32_t lane,
                                             bool heap_reset,
                                             std::uintptr_t span_base,
                                             std::size_t span_bytes) {
    shadow_lane_drain(device, lane, heap_reset, span_base, span_bytes);
}

void FbCudaAllocator::shadow_rename_tenant(int device, const std::string& from,
                                           const std::string& to) {
    if (from.empty() || to.empty() || from == to) return;
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return;
    auto it = s.tenants_by_name.find(from);
    if (it == s.tenants_by_name.end()) return;   // never minted under that name: nothing to move
    const auto id = it->second;
    s.tenants_by_name.erase(it);
    // THE BYTES KEEP THEIR TENANT. If the target name is already taken (the
    // same bake signature seen before), the name now answers for the tenant
    // that actually holds the slot; the previous holder of the name keeps
    // its id and history but is no longer reachable by name -- which is
    // what happened to it in the arena too, where a slot has one occupant.
    // The refill generation follows the bytes, so pin and release, taken
    // either side of the rename, read one counter.
    (void)s.led->rename_tenant(id, to);
    s.tenants_by_name[to] = id;
}

namespace {

void shadow_release(Arena* a, std::uintptr_t addr) {
    ShadowDomain& s = shadow_of(a->device());
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return;
    ++s.frees;
    auto it = s.live.find(addr);
    if (it == s.live.end()) {
        // The expected late free of a superseded (refilled-over) block.
        // Tombstones COUNT (root-caused live: one slot refilled 3× seeds 3
        // victims' worth of parked late frees at the SAME addresses; the old
        // emplace-once seeded only the first, and the rest surfaced as
        // unknown-free divergences 14 minutes later when a 106 s denoise's
        // boundary finally settled them). Consume one per free.
        if (auto ts = s.tombstones.find(addr); ts != s.tombstones.end()) {
            if (--ts->second == 0) s.tombstones.erase(ts);
            return;
        }
        ++s.unknown_free;
        if (s.unknown_free <= 20 || (s.unknown_free & 0xFFFu) == 0) {
            spdlog::error("[fb-shadow] dev={} DIVERGENCE #{}: free of +0x{:x} "
                          "which the shadow never saw minted",
                          a->device(), s.unknown_free, addr - s.base);
        }
        return;
    }
    // DEATH-TIME led frees — final, by measurement three times over:
    // strict settle (run176), park/settle (run192), park with span
    // coverage (run195: corruption — 4 NaN + tripwire). The led's placer
    // view over-promises only inside the settle window; claims refuse
    // there and the ladder serves. That trade is the measured optimum.
    s.led->free(it->second.ext);
    s.settle_wait[addr] = it->second.ext;
    if (const auto ln = static_cast<std::size_t>(it->second.lane);
        ln < ShadowDomain::kWmLanes)
        s.lane_live[ln] -= std::min<std::uint64_t>(s.lane_live[ln],
                                                   it->second.ext.len);
    if (auto hb = s.heap_by_addr.find(addr); hb != s.heap_by_addr.end()) {
        (void)s.heap[hb->second.first].free(hb->second.second);
        s.heap_by_addr.erase(hb);
    }
    s.live.erase(it);
    // Heartbeat: enough to prove the shadow is alive and reconciling, rare
    // enough to be free.
    if ((s.frees & 0xFFFFFu) == 0) {
        spdlog::info("[fb-shadow] dev={} mints={} frees={} live={} "
                     "refills={} superseded={} reused_returned={} "
                     "tombstones_out={} "
                     "divergences={{overlap={}, unknown_free={}}}",
                     a->device(), s.mints, s.frees, s.live.size(),
                     s.refills, s.superseded, s.reused_returned,
                     s.tombstones.size(), s.overlap_div, s.unknown_free);
    }
}

// The arena's settle-notify target (called with the arena lock held; takes
// only the shadow lock — lock order arena→shadow everywhere, never reversed).
// A base with no waiting extent is any non-DataPtr free (slot reap, ring
// release, eviction) — not ours to count.
// MUST 2b: the placer answer. Window-restricted, high-direction (transients
// descend), on the SERVABLE view (peek is over the led's free map, which is
// death-time-freed; the scalar discount guards admission, not position).
std::uintptr_t shadow_place_hint(int device, std::size_t bytes, Span window,
                                 bool low) {
    ShadowDomain& s = shadow_of(device);
    // Called under the arena lock — the arena is necessarily carved, so the
    // led can eager-init here from the window's own geometry. Without this
    // the first hints of a boot answered 0 against gigabytes of virgin
    // space (the led was lazily minted on first SERVE, which — with the
    // searches deleted — could never happen; run186's OOM cascade).
    Arena* a = FbCudaAllocator::instance().arena(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led && a != nullptr && a->carved()) {
        const Span span = window;   // the arena passed its own band span;
        (void)span;                 // init from the CARVE span accessor:
        // NOTE: a->span() is a plain member read of an already-carved arena
        // (no arena lock taken) — safe under the documented arena→shadow
        // order because the CALLER holds the arena lock.
        s.base = a->span().base;
        s.led  = std::make_unique<foxburrow::ledger::Ledger>(a->span().bytes, 1);
    }
    if (!s.led || s.base == 0 || window.base < s.base) return 0;
    const std::uint64_t need = (bytes + 511) & ~std::size_t(511);
    const std::uint64_t lo   = window.base - s.base;
    const std::uint64_t hi   = lo + window.bytes;
    // Parked bytes are invisible to the led's free rows (park_free), so a
    // plain window peek answers claimable bytes only.
    const auto off = s.led->peek_alloc_window(
        (bytes + 511) & ~std::size_t(511), window.base - s.base,
        window.base + window.bytes - s.base, low);
    return off ? s.base + *off : 0;
}

// Span return: settle every parked extent and force-free every live one
// inside [base, base+len) — the span is back in the arena's service, so
// anything the shadow still holds there is a stale claim whose DataPtr
// death (if any is still coming) must consume a tombstone, not diverge.
void shadow_settle_span(int device, std::uintptr_t base, std::size_t len) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return;
    const std::uintptr_t end = base + len;
    for (auto it = s.settle_wait.begin(); it != s.settle_wait.end();) {
        const auto a = s.base + it->second.off;
        if (a >= base && a < end) {
            it = s.settle_wait.erase(it);
        } else ++it;
    }
    // LIVE extents in a returned span are NOT force-freed: run195 measured
    // the consequence as corruption (4 NaN + a tripwire in 10 jobs — hints
    // re-served bytes residual readers still held). They are MARKED instead.
    // The arena reusing a returned span is the slot design as documented
    // (the displaced module's DataPtr frees arrive after), and without the
    // mark the shadow read every such reuse by a non-weights block as a
    // double-serve: sucrose logged 20 paired overlap/unknown-free
    // divergences per storm, all of them VAE tiles landing in the reaped
    // slots of the tenants evicted for the DiT eleven seconds earlier. The
    // mint consults the mark; a hit is mirrored, a miss stays loud.
    for (auto& [addr, lv] : s.live) {
        if (addr >= base && addr < end) lv.returned = true;
    }
}

void shadow_settle(int device, std::uintptr_t base) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return;
    if (auto it = s.settle_wait.find(base); it != s.settle_wait.end())
        s.settle_wait.erase(it);
}

}  // namespace

std::array<std::atomic<int>, kMaxDevices> g_pool_window{};

FbCudaAllocator& FbCudaAllocator::instance() {
    // Deliberately leaked. torch freezes raw_deleter() into every DataPtr as a
    // bare function pointer that is never re-resolved, and DataPtrs are
    // destroyed from static destructors after main() returns. A destroyed
    // allocator would make those frees run against a dead `this`.
    static FbCudaAllocator* p = new FbCudaAllocator();
    return *p;
}

std::uint64_t FbCudaAllocator::shadow_unsettled_bytes(int device) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    std::uint64_t b = 0;
    for (const auto& kv : s.settle_wait) b += kv.second.len;
    return b;
}

AllocatorMode FbCudaAllocator::mode() noexcept { return g_mode; }
void FbCudaAllocator::set_serve_weights(bool on) noexcept { g_serve_weights = on; }
void FbCudaAllocator::set_use_slots(bool on) noexcept { g_use_slots = on; }
bool FbCudaAllocator::use_slots() noexcept { return g_use_slots; }

void FbCudaAllocator::install(AllocatorMode mode) {
    if (mode == AllocatorMode::Off) {
        spdlog::info("[fb-alloc] disabled ([defaults] fb_allocator = off)");
        return;
    }
    FbCudaAllocator& self = instance();
    if (self.fallback_ != nullptr) return;   // idempotent

    self.fallback_ = tc::allocator.load(std::memory_order_acquire);
    if (self.fallback_ == nullptr) {
        spdlog::error("[fb-alloc] no stock allocator to forward to; NOT installing");
        return;
    }
    for (int d = 0; d < kMaxDevices; ++d) self.arenas_[d].bind_device(d);
    // Settle-time shadow frees: the arena announces the instant bytes return
    // to service; the shadow Ledger frees its extent exactly then.
    set_settle_notify(&shadow_settle);
    set_settle_span(&shadow_settle_span);
    // MUST 2b: the Ledger chooses middle placements; the band executes.
    set_place_hint(&shadow_place_hint);

    // The two-store swap. c10::cuda::CUDACachingAllocator::allocator is a
    // public std::atomic<CUDAAllocator*> reloaded at ~1170 inline call sites and
    // cached nowhere, so a single release store is sufficient and is picked up
    // by every subsequent call.
    tc::allocator.store(&self, std::memory_order_release);
    c10::SetAllocator(c10::DeviceType::CUDA, &self);

    g_mode = mode;
    Tracer::instance().set_enabled(true);
    spdlog::info("[fb-alloc] installed in {} mode, forwarding to '{}'",
                 mode == AllocatorMode::Shadow ? "shadow" : "own",
                 self.fallback_->name());
}

Arena* FbCudaAllocator::arena(int device) noexcept {
    if (device < 0 || device >= kMaxDevices) return nullptr;
    Arena& a = arenas_[device];
    return a.carved() ? &a : nullptr;
}

std::pair<std::uint64_t, std::uint64_t>
FbCudaAllocator::shadow_heap_score(int device) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    return {s.heap_served, s.heap_escalated};
}

std::uint64_t FbCudaAllocator::shadow_heap_want_peak(int device) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    std::uint64_t m = 0;
    for (const auto w : s.heap_want_peak) m = std::max(m, w);
    return m;
}

void FbCudaAllocator::shadow_pin_tenant(int device, const std::string& tenant,
                                        bool pin) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return;
    auto it = s.tenants_by_name.find(tenant);
    if (it == s.tenants_by_name.end()) return;   // never minted under a scope
    if (pin) (void)s.led->pin(it->second, "residency");
    else     (void)s.led->unpin(it->second, "residency");
}

std::uint64_t FbCudaAllocator::shadow_tenant_bytes(int device,
                                                   const std::string& tenant) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return 0;
    auto it = s.tenants_by_name.find(tenant);
    return it != s.tenants_by_name.end() ? s.led->tenant_bytes(it->second) : 0;
}

std::uint64_t
FbCudaAllocator::shadow_tenant_generation(int device,
                                          const std::string& tenant) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return 0;
    auto it = s.tenants_by_name.find(tenant);
    return it != s.tenants_by_name.end() ? s.led->generation(it->second) : 0;
}

bool FbCudaAllocator::shadow_tenant_pinned(int device,
                                           const std::string& tenant) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return false;
    auto it = s.tenants_by_name.find(tenant);
    return it != s.tenants_by_name.end() && s.led->pinned(it->second);
}

std::uint64_t FbCudaAllocator::shadow_free_contiguous(int device) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    return s.led ? s.led->free_contiguous() : 0;
}

std::pair<std::uint64_t, std::uint64_t>
FbCudaAllocator::shadow_lane_watermark(int device, std::uint32_t lane,
                                       bool reset_peak) {
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (lane >= ShadowDomain::kWmLanes) return {0, 0};
    const auto out = std::make_pair(s.lane_live[lane], s.lane_peak[lane]);
    if (reset_peak) s.lane_peak[lane] = s.lane_live[lane];
    return out;
}

std::vector<std::string> FbCudaAllocator::shadow_map_lines(int device) {
    std::vector<std::string> out;
    ShadowDomain& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.led) return out;
    const auto fmt = [](std::uint64_t b) -> std::string {
        char buf[32];
        if (b >= (1ull << 30))
            std::snprintf(buf, sizeof buf, "%.1fgb", b / double(1ull << 30));
        else if (b >= (1ull << 20))
            std::snprintf(buf, sizeof buf, "%zumb", std::size_t(b >> 20));
        else
            std::snprintf(buf, sizeof buf, "%zukb", std::size_t(b >> 10));
        return buf;
    };
    const char* lt_name[] = {"transient", "stage", "weights", "workspace",
                             "foreign"};
    // SAME-LABEL RUN COALESCING, like the Tracer map: a streamed module mints
    // thousands of per-tensor extents; the map reader wants one line per
    // occupant with a chunk count. Runs are keyed on (name, lifetime-suffix).
    std::string   run_name, run_suffix;
    std::uint64_t run_bytes  = 0;
    std::size_t   run_chunks = 0;
    const auto flush = [&] {
        if (run_chunks == 0) return;
        std::string line = "  " + run_name + "=" + fmt(run_bytes);
        if (run_chunks > 1)
            line += " (" + std::to_string(run_chunks) + " chunks)";
        line += run_suffix;
        out.push_back(std::move(line));
        run_chunks = 0;
        run_bytes  = 0;
    };
    for (const auto& r : s.led->occupancy()) {
        using St = foxburrow::ledger::OccRow::State;
        std::string name, suffix;
        if (r.state == St::Free)        name = "free_space_hole";
        else if (r.state == St::Parked) name = "pending_free";
        else {
            // Live object first (the owner directive), then the tenant's
            // registered name, then an anonymous lane tag.
            if (auto o = s.led->tenant_owner(r.tag.tenant).lock())
                name = o->alloc_owner_name();
            else if (auto n = s.led->tenant_name(r.tag.tenant))
                name = *n;
            else
                name = "lane" + std::to_string(r.tag.lane) + "_anon";
            const auto li = static_cast<std::size_t>(r.tag.lifetime);
            suffix = std::string(" [") +
                     (li < 5 ? lt_name[li] : "unknown") + "]";
        }
        if (run_chunks > 0 && (name != run_name || suffix != run_suffix))
            flush();
        run_name   = std::move(name);
        run_suffix = std::move(suffix);
        run_bytes += r.len;
        ++run_chunks;
    }
    flush();
    return out;
}

bool FbCudaAllocator::abandon_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevices) return false;
    const Span s = arenas_[device].abandon();
    if (s.bytes == 0) return false;   // never carved, or already abandoned
    // Best-effort only: on a genuinely dead context this errors and the
    // context teardown reclaims the memory; on a merely-poisoned one it may
    // succeed and hand the VRAM back to the driver now.
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(device));
    const cudaError_t err = cudaFree(reinterpret_cast<void*>(s.base));
    if (err != cudaSuccess) cudaGetLastError();
    spdlog::error("[fb-alloc] dev={} abandoned carve span {} MiB: cudaFree {}",
                  device, s.bytes >> 20,
                  err == cudaSuccess ? "returned it to the driver"
                                     : cudaGetErrorName(err));
    return true;
}

void FbCudaAllocator::set_workspace_grant(int device, std::size_t bytes) noexcept {
    if (device >= 0 && device < kMaxDevices) workspace_grant_[device] = bytes;
}
std::size_t FbCudaAllocator::workspace_grant(int device) const noexcept {
    return (device >= 0 && device < kMaxDevices) ? workspace_grant_[device] : 0;
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------

// EVICTION ORDER FOR A DEFICIT (shared by both reclaim sites). Every evicted
// byte is a byte re-bought over PCIe on that tenant's next use, so the victim
// set is the one that covers the deficit with the LEAST re-buy:
//   (a) if any single unpinned tenant covers it, the SMALLEST such tenant
//       first (one displacement; if its owner declines, the next smallest);
//   (b) only if nothing single covers, largest-first until covered.
// Over EVERY evictable tenant, slot- or band-backed, from list_evictable --
// not the slot-only plan_reclaim view. Measured 2026-08-15 on the 5090: an
// 864 MiB SDXL VAE ask evicted the warm 11.9 GiB H3 DiT (the only unpinned
// SLOT that covered it; the SDXL components were pinned) and then, credited
// zero bytes, a 1.3 GiB CLIP as well -- 13.3 GiB re-bought for 864 MiB, and
// the next H3 job reloaded the DiT. Under this order the CLIP alone goes.
static std::vector<std::pair<std::string, std::size_t>>
reclaim_order(std::vector<std::pair<std::string, std::size_t>> all, std::size_t need) {
    std::vector<std::pair<std::string, std::size_t>> singles, rest;
    for (auto& t : all) (t.second >= need ? singles : rest).push_back(std::move(t));
    std::sort(singles.begin(), singles.end(),
              [](const auto& x, const auto& y) { return x.second < y.second; });
    std::sort(rest.begin(), rest.end(),
              [](const auto& x, const auto& y) { return x.second > y.second; });
    singles.insert(singles.end(), rest.begin(), rest.end());
    return singles;
}

std::size_t FbCudaAllocator::make_room(int dev, std::size_t bytes) {
    // EVICT AT JOB START, not at the allocation that misses.
    //
    // Reclaim used to run only from the miss path, and under load that is too
    // late by construction: by the time a stage's allocation fails, every other
    // in-flight stage has pinned what it needs, so plan_reclaim correctly finds
    // nothing and concedes. Measured with 22 concurrent mixed jobs on two cards
    // -- every job succeeded, but 58 allocator OOM throws and 116 stock OOMs
    // were absorbed by the retry paths. Nothing reached the user; the allocator
    // still failed 58 times.
    //
    // A stage knows its working set BEFORE it pins anything. Running the ladder
    // then is the difference between "make room while the card is still
    // negotiable" and "ask for room once everyone has dug in".
    Arena* a = instance().arena(dev);
    if (a == nullptr || bytes == 0) return 0;
    if (a->admissible_bytes() >= bytes) return 0;   // already fits

    static thread_local bool in_reclaim = false;
    if (in_reclaim) return 0;
    in_reclaim = true;
    struct Guard { bool& f; ~Guard() { f = false; } } _g{in_reclaim};

    std::size_t retired = 0;
    auto take = [&](const std::string& v) {
        if (!notify_slot_evicted(dev, v)) return;
        (void)a->evict_tenant(v);
        ++retired;
        // REAP AFTER EVERY EVICTION, or the loop below cannot see its own work.
        //
        // evict_tenant releases the slot's TENANT; the slot keeps its SPAN until
        // it is reaped. admissible_bytes() counts free band bytes only, so
        // without this it does not move when a tenant is evicted -- the
        // `admissible >= bytes` break can never fire and the ladder evicts every
        // victim it can find, one at a time, for a request that the first one or
        // two would have satisfied.
        //
        // Measured on the 5090: a single arriving model needing ~4.7 GiB wiped a
        // card holding 25851 MiB across 9 models down to 4924 MiB across 2 --
        // eight evicted at once. The miss-path reclaim already reaps after its
        // loop, which is why that path evicted 1 tenant where this one evicted 8.
        (void)a->reap_free_slots();
    };
    // Cheapest cover over EVERY evictable tenant (see reclaim_order); the
    // slot-only plan_reclaim is the fallback for a slot no residency row names.
    {
        std::vector<std::pair<std::string, std::size_t>> all;
        list_evictable(dev, all);
        for (const auto& [name, sz] : reclaim_order(std::move(all), bytes)) {
            (void)sz;
            if (a->admissible_bytes() >= bytes) break;
            take(name);
        }
    }
    for (const auto& v : a->plan_reclaim(bytes)) {
        if (a->admissible_bytes() >= bytes) break;
        take(v);
    }
    // RINGS ARE NOT RECLAIMED HERE. See the note below -- this is a correctness
    // hold, not a tuning choice.
    //
    // release_unused_rings() frees any ring no thread is currently FILLING, on
    // the plan's stated reasoning that "releasing costs a re-carve rather than
    // correctness, because ensure_ring is idempotent and the loader re-claims on
    // the next block". That reasoning is wrong, and the failure it produces is a
    // silent one.
    //
    // A ring's entries hold the live weights of a module that stays CACHED
    // between jobs. "Nobody is filling it" is not "nobody is using it": the
    // S3-DiT sits in the component store with its block tensors pointing into
    // ring memory. Reclaim hands those bytes to another family, that family
    // writes over them, and the next Z-Image job samples through blocks that
    // alias somebody else's weights.
    //
    // MEASURED: Z-Image bf16 1024x1024 ALONE, twice in a row -- passes, no nan.
    // The same job interleaved with SDXL 1536 and Anima -- fails 3 of 4, nan
    // partway down the step ladder, and a 3,129-byte fully black PNG at HTTP
    // 200. The trigger is another family loading in between, which is exactly
    // what makes reclaim run.
    //
    // Holding the rings costs the standing reservation the plan wanted back
    // (depth x entry, ~1-2 GiB for Z-Image's two shapes). That is a real cost
    // and it is the right one to pay until the reclaim path can prove the
    // module is not referencing the span -- which needs the ring to know its
    // TENANT, the way slots do, so residency can be asked whether anyone still
    // holds it. Section 0.3 still applies; the ring just is not evictable
    // without that back-reference.
    std::size_t reaped = a->reap_free_slots();
    // AND WAIT FOR WHAT THE EVICTION ACTUALLY FREED.
    //
    // Dropping a module frees its tensors, but a free another stream may still
    // be reading is stream-ordered: it parks behind a CUDA event rather than
    // returning to its band. So reclaim regularly evicts the right tenant and
    // finds nothing available -- "1 tenant(s) evicted, 0 MiB of slot span
    // returned" followed immediately by an OOM, and the same job succeeding on
    // retry once the events retired by themselves.
    //
    // Only when the eviction did not already produce enough: settling costs a
    // cudaEventSynchronize, which is exactly what must never appear on the hot
    // allocation path -- and this is not that path. It is the step before
    // failing a user's job.
    if (retired > 0 && a->admissible_bytes() < bytes)
        reaped += a->settle_pending();
    if (retired > 0 || reaped > 0) {
        spdlog::debug("[fb-alloc] dev={} make_room({} MiB): {} tenant(s) evicted, "
                      "{} MiB of slot/ring span returned; admissible now {} MiB",
                      dev, bytes >> 20, retired, reaped >> 20,
                      a->admissible_bytes() >> 20);
    }
    return retired;
}

c10::DataPtr FbCudaAllocator::allocate(size_t n) {
    TORCH_CHECK(fallback_ != nullptr, "fb: allocate() with no fallback allocator");

    // Serve from the arena when we own this lifetime on this device. Weights
    // and Ring still fall through to stock in this step; the arena covers
    // Transient / Job / Workspace / Pool.
    if (g_mode == AllocatorMode::Own && n > 0) {
        const int dev = current_device();
        if (Arena* a = arena(dev)) {
            // Which lifetimes we serve. Scratch always; weights only when
            // fb_arena_weights is on, because until the arena is also the
            // residency authority (steps 6-7) GpuLedger evicts using stock's
            // accounting and goes blind the moment weights stop coming from
            // stock. See config.hpp for the measurements.
            Lifetime lt = LifetimeScope::current();
            // D37: inside a graph-capture pool window, a would-be transient
            // is graph-private. Pool never resets at stage boundaries.
            if (lt == Lifetime::Transient &&
                g_pool_window[dev].load(std::memory_order_acquire) > 0)
                lt = Lifetime::Pool;
            const bool ours =
                (lt == Lifetime::Transient || lt == Lifetime::Job ||
                 lt == Lifetime::Workspace || lt == Lifetime::Pool) ||
                (g_serve_weights && (lt == Lifetime::Weights ||
                                     lt == Lifetime::Ring ||
                                     lt == Lifetime::Bootstrap));
            if (ours) {
                if (auto sp = a->allocate(n, lt, current_lane())) {
                    Tracer::instance().on_alloc(dev, current_lane(), lt,
                                                sp->base, n);
                    shadow_mint(a, sp->base, sp->bytes, lt, current_lane());
                    // THE ALLOCATING STREAM MATTERS, not just later uses.
                    //
                    // Stock's allocator records which stream a block was
                    // allocated on and will not hand it to a different stream
                    // without synchronising. We had no such notion: any free
                    // block went to any stream, so a block allocated on a copy
                    // stream, freed, and immediately reused by the compute
                    // stream could be written over while the copy was still in
                    // flight.
                    //
                    // BlockPrefetcher does exactly that -- it allocates each
                    // block's weights under a CUDAStreamGuard on a pool stream,
                    // copies on that stream, and lets compute wait on an event.
                    // Z-Image's DiT sampled an all-NaN latent and rendered
                    // black, at HTTP 200, because of it.
                    //
                    // Recorded whenever the current stream is not the device
                    // default. Note what that actually covers: stages run under
                    // CUDAStreamGuard(lane.stream()), so a lane stream is NOT
                    // the default and essentially every allocation inside a
                    // stage is tracked -- this is not the narrow "only the
                    // prefetcher pays" filter it might read as.
                    //
                    // That is deliberate and measured. Deferring a same-stream
                    // free behind an event on that stream is redundant but
                    // nearly free: the event has no work ahead of it and retires
                    // on the first query. The stress suite is unchanged with it
                    // on (sustained churn 3,221 -> 2,932 ms, 0 OOM throws), and
                    // the alternative -- tracking each block's allocating stream
                    // and refusing cross-stream reuse -- is the thing that has
                    // to be right rather than fast.
                    // EVERY allocation, not just the non-default ones.
                    //
                    // The previous filter (record only when the current stream
                    // is not the device default) was a cost optimisation that
                    // quietly removed the guarantee. A block whose allocating
                    // stream is never recorded is freed straight back to its
                    // band and handed to the next requester on ANY stream, with
                    // nothing waiting on the work that was still running against
                    // it. That is the invariant stock's allocator enforces by
                    // giving every block stream affinity, and the one this arena
                    // did not have.
                    //
                    // Z-Image and Flux2 are precisely the families that allocate
                    // on a SECOND stream -- BlockPrefetcher's copy stream --
                    // while SDXL and Anima use one stream throughout. That is
                    // the whole of the correlation between "streams blocks" and
                    // "renders black".
                    a->record_use(sp->base,
                                  at::cuda::getCurrentCUDAStream(
                                      static_cast<c10::DeviceIndex>(dev)).stream());
                    return c10::DataPtr(sp->ptr(), sp->ptr(),
                                        &FbCudaAllocator::release_arena,
                                        c10::Device(c10::DeviceType::CUDA,
                                                    static_cast<c10::DeviceIndex>(dev)));
                }
                // Nothing free anywhere in the arena. MAKE room rather than
                // hand the request to stock.
                //
                // Falling through to stock reads like a safety net and is the
                // opposite: the arena holds ~85% of the card, so what stock has
                // left is the 15% we did not take. Measured before this existed:
                // a 1,154 MiB VAE tile activation missed the arena and then
                // failed in stock against 1,093 MiB free, 34 OOM throws in one
                // 8 ms burst -- while 2.5 GiB sat free INSIDE the arena in bands
                // this request could not reach.
                //
                // So: name the unpinned slot tenants whose eviction covers the
                // ask, retire them (which runs their unload hooks and releases
                // the tensors), reap the now-empty slots back into their bands,
                // and try again.
                //
                // NOT under the arena lock, and NOT re-entrant. A hook drops
                // modules, which frees tensors, which re-enters this allocator's
                // free path -- and the caches those hooks touch take their own
                // mutexes, so a reclaim triggered from inside a reclaim is a
                // plausible deadlock rather than a theoretical one.
                // SETTLE BEFORE EVICTING. Measured on the deployed hole plan
                // (maltose dev=8, 2026-08-24): a VAE-decode transient lands
                // right after its own denoise finishes, the denoise's freed
                // activations are still parked behind stream events, allocate
                // misses, and the plan evicts a 4,898 MiB UNet for an 864 MiB
                // ask — nine times in 21 minutes, each a ~450 ms reload the
                // very next job pays, when the parked frees would have served
                // the ask after one bounded head-sync. The settle rescues
                // below only ran AFTER the eviction ladder, so they never got
                // the chance. Gated like the death-door settle: big asks
                // only (the historical serialization disaster came from
                // blocking every alloc), and only when the parked bytes
                // could cover the ask.
                //
                // The gate is a HEURISTIC, not a guarantee: pending_free_
                // bytes() is arena-wide while allocate() is band/lane-scoped,
                // so parked bytes in another lane's heap can pass the gate
                // for an ask they cannot serve. A false fire costs one
                // bounded head-sync and then falls to the ladder — the
                // [settle-first MISS] line below is the measurement that
                // decides whether per-band pending accounting is worth the
                // surgery.
                //
                // Deliberately NOT behind in_reclaim: settle_wait's drain
                // (drain_pending_locked_ -> release_immediate_locked_ ->
                // g_settle_notify -> shadow_settle) touches only the shadow
                // ledger and never runs an unload hook, so it cannot re-enter
                // this allocator. Anyone adding a hook-like callback to that
                // chain must re-check this call site.
                // MEASURE THE GATE ITSELF. lactose reports pending_free
                // spiking to 9756 MiB in the once-a-minute alloc-outcomes line
                // while a 3253 MiB ask is refused by carve AND stock — and yet
                // settle-first has fired ZERO times, on a build that logs all
                // three of its outcomes. Either pending really is below the ask
                // at the instant of the allocate (it reads 0 in 59 of 67
                // samples, so it does drain fast) or this gate is not on that
                // allocation's path at all, and a sample taken six seconds
                // away cannot tell those apart. Record what the gate ACTUALLY
                // saw, bounded, so the two numbers finally come from the same
                // instant.
                const std::size_t gate_pending = a->pending_free_bytes();
                if (n >= (std::size_t(256) << 20)) {
                    static std::atomic<std::uint32_t> gate_seen{0};
                    if (gate_seen.fetch_add(1, std::memory_order_relaxed) < 200)
                        spdlog::info("[settle-gate] dev={} ask={} MiB "
                                     "pending_at_gate={} MiB -> {}",
                                     dev, n >> 20, gate_pending >> 20,
                                     gate_pending >= n ? "DRAIN" : "skipped");
                }
                if (n >= (std::size_t(256) << 20) && gate_pending >= n) {
                    // EXHAUSTIVE, not one tranche. settle_wait syncs only the
                    // FRONT event of each stream queue; when a stage parks
                    // dozens of small blocks on one stream — Gemma3 streamed
                    // through BlockPrefetcher's copy stream parks 57 blocks
                    // totalling 383 MiB, reproducibly, on every LTX text
                    // encode — one tranche recovers a head or two and the ask
                    // still cannot be served, while those blocks sit scattered
                    // through the middle splitting the run it needs.
                    // settle_wait_all iterates to exhaustion behind its own
                    // 64-pass backstop and stops the moment a pass recovers
                    // nothing, so the cost is bounded and only paid on the
                    // path that is otherwise about to bounce the job.
                    const std::size_t parked = a->pending_free_bytes();
                    if (const std::size_t waited = a->settle_wait_all();
                        waited > 0) {
                        if (auto sp = a->allocate(n, lt, current_lane())) {
                            spdlog::info(
                                "[settle-first] dev={} lane={} {} MiB served "
                                "after WAITING out {} MiB of parked frees — "
                                "no eviction",
                                dev, current_lane(), n >> 20, waited >> 20);
                            Tracer::instance().on_alloc(dev, current_lane(),
                                                        lt, sp->base, n);
                            shadow_mint(a, sp->base, sp->bytes, lt,
                                        current_lane());
                            // Stream affinity on EVERY serve path — see the
                            // reclaim-retry note.
                            a->record_use(
                                sp->base,
                                at::cuda::getCurrentCUDAStream(
                                    static_cast<c10::DeviceIndex>(dev))
                                    .stream());
                            return c10::DataPtr(
                                sp->ptr(), sp->ptr(),
                                &FbCudaAllocator::release_arena,
                                c10::Device(c10::DeviceType::CUDA,
                                            static_cast<c10::DeviceIndex>(dev)));
                        }
                        // The false-fire measurement: the gate passed and the
                        // wait retired real bytes, but they were not in this
                        // ask's band. Counted so the arena-wide-vs-band-scoped
                        // gate question is decided by data, not argument.
                        spdlog::info(
                            "[settle-first MISS] dev={} lane={} {} MiB still "
                            "unserved after waiting out {} MiB — parked bytes "
                            "were not reachable by this ask; falling to the "
                            "eviction ladder",
                            dev, current_lane(), n >> 20, waited >> 20);
                    } else {
                        // THE SILENT CASE, made audible. Both branches above
                        // log; a drain that recovers nothing logged nothing at
                        // all, so the gate firing and achieving zero was
                        // invisible — which is how lactose bounced every LTX
                        // job for hours with 383 MiB parked in 57 blocks and
                        // no line in the log naming them. A drain that
                        // recovers nothing while the queue holds more than the
                        // ask means blocks whose events never retire, and that
                        // is a bug in whoever recorded them, not a quiet
                        // condition to pass over.
                        spdlog::warn(
                            "[settle-first STUCK] dev={} lane={} {} MiB ask: "
                            "{} MiB parked in the deferred-free queue but an "
                            "exhaustive drain recovered NOTHING — those blocks "
                            "have no retiring event; falling to the eviction "
                            "ladder",
                            dev, current_lane(), n >> 20, parked >> 20);
                    }
                }

                static thread_local bool in_reclaim = false;
                if (!in_reclaim) {
                    in_reclaim = true;
                    struct Guard { bool& f; ~Guard() { f = false; } } _g{in_reclaim};

                    // EVICT UNTIL IT FITS, and do not care what the bytes are.
                    //
                    // This used to name SLOT occupants only, which quietly meant
                    // "SDXL only": a slot is what a component gets when it loads
                    // through allocate_storage_on, and the families that stream
                    // their blocks or load through load_into are band-backed. So
                    // reclaim could not see Z-Image, Anima or Flux2 at all, never
                    // evicted them, and they accumulated until a job that needed
                    // room OOMed with gigabytes of idle models resident.
                    //
                    // The type of the object was never the question. We own the
                    // whole VRAM space; a model no live stage has pinned is
                    // evictable, whatever loaded it and whichever engine it
                    // belongs to. Slots first only because a slot eviction is
                    // cheaper to undo (a refill costs no allocation), then every
                    // other resident tenant, largest first, until the ask is
                    // covered.
                    std::size_t retired = 0, freed_est = 0;
                    auto take = [&](const std::string& v, std::size_t bytes) {
                        if (!notify_slot_evicted(dev, v)) return;   // owner declined
                        (void)a->evict_tenant(v);                   // no-op if band-backed
                        ++retired;
                        freed_est += bytes;
                    };
                    // CONTIGUITY FIRST: ask the arena WHERE the hole should be
                    // before asking anyone how many bytes to free. The
                    // size-ordered cover below frees the cheapest BYTES, and
                    // under fragmentation those bytes land as scraps that never
                    // coalesce -- measured 2026-08-23: ask=2305 MiB refused at
                    // largest_free=2292 (13 MiB short), ask=481 at 472 (9
                    // short), each ending in a stock OOM with idle tenants
                    // sitting directly beside the hole. plan_hole_evictions
                    // names the neighbours whose eviction merges an existing
                    // run into one fitting hole, at minimal evicted bytes; it
                    // returns empty when the miss is not a contiguity miss,
                    // and the ladder below proceeds unchanged.
                    bool hole_fired = false;
                    if (const auto hole = a->plan_hole_evictions(n);
                        !hole.empty()) {
                        const std::size_t before_retired = retired;
                        const std::size_t before_freed   = freed_est;
                        for (const auto& v : hole)
                            take(v, a->slot_bytes_for_tenant(v));
                        // Fired only if EVERY named victim was accepted. The
                        // plan is a set whose COMBINED eviction merges one
                        // hole; with any victim declined the wall it was
                        // bridging still stands, the hole never forms, and
                        // skipping the ladder below on the strength of the
                        // accepted remainder would leave this miss with only
                        // the settle backstop -- strictly weaker than the
                        // pre-hole-plan behaviour. Partial acceptance falls
                        // through: the accepted victims are already credited
                        // in freed_est, and the generic cover proceeds from
                        // there exactly as it always did.
                        hole_fired =
                            retired - before_retired == hole.size();
                        if (hole_fired)
                            spdlog::info("[fb-alloc] dev={} hole-evict: {} "
                                         "neighbour(s) ({} MiB) evicted to "
                                         "open a contiguous run for a {} MiB "
                                         "ask",
                                         dev, hole.size(),
                                         (freed_est - before_freed) >> 20,
                                         n >> 20);
                    }
                    // Cheapest cover over EVERY evictable tenant (see
                    // reclaim_order), each victim CREDITED at its real size --
                    // the slot-only first pass used to be credited zero, so it
                    // always fell through and evicted more. plan_reclaim stays
                    // as the fallback for a slot no residency row names.
                    //
                    // SKIPPED when the hole plan fired: the hole's victims can
                    // sum to far less than the ask (13 MiB of neighbour for a
                    // 2305 MiB hole), so the freed_est test below would judge
                    // the reclaim short and mass-evict by size -- the exact
                    // fragmentation-blind behaviour the hole plan exists to
                    // replace. The retry after reap decides; if the hole
                    // somehow still misses, the settle ladder and the runner
                    // backstop remain behind it, same as before this pass
                    // existed.
                    if (!hole_fired) {
                        std::vector<std::pair<std::string, std::size_t>> all;
                        list_evictable(dev, all);
                        for (const auto& [name, bytes] : reclaim_order(std::move(all), n)) {
                            if (freed_est >= n) break;
                            take(name, bytes);
                        }
                    }
                    if (!hole_fired && freed_est < n)
                        for (const auto& v : a->plan_reclaim(n)) {
                            if (freed_est >= n) break;
                            take(v, a->slot_bytes_for_tenant(v));
                        }
                    std::size_t reaped = a->reap_free_slots();
                    // Settle the deferred frees the eviction just produced. See
                    // make_room: an evicted module's tensors park behind a CUDA
                    // event instead of returning to their band, so without this
                    // the retry below fails against memory that is already free
                    // in every sense except "the event has retired". This is the
                    // last chance before the allocation throws.
                    std::size_t settled = 0;
                    if (retired > 0 && a->admissible_bytes() < n)
                        settled = a->settle_pending();
                    reaped += settled;
                    if (retired > 0 || reaped > 0) {
                        spdlog::info("[fb-alloc] dev={} reclaimed for {} MiB: "
                                     "{} tenant(s) evicted, {} MiB of slot span "
                                     "returned to the bands ({} MiB settled from "
                                     "deferred frees)",
                                     dev, n >> 20, retired, reaped >> 20,
                                     settled >> 20);
                        if (auto sp = a->allocate(n, lt, current_lane())) {
                            Tracer::instance().on_alloc(dev, current_lane(), lt,
                                                        sp->base, n);
                            shadow_mint(a, sp->base, sp->bytes, lt, current_lane());
                            // Stream affinity on EVERY serve path. The three
                            // rescue returns lacked this record while the
                            // primary serve had it — so exactly the blocks
                            // minted under load-pressure instants freed
                            // IMMEDIATE and re-served cross-stream unordered.
                            // Three NaN renders (runs 204-206) rode that gap;
                            // arena_verify stayed silent because no block was
                            // ever double-LIVE — the write landed after the
                            // free, on the next tenant's bytes.
                            a->record_use(
                                sp->base,
                                at::cuda::getCurrentCUDAStream(
                                    static_cast<c10::DeviceIndex>(dev))
                                    .stream());
                            return c10::DataPtr(
                                sp->ptr(), sp->ptr(), &FbCudaAllocator::release_arena,
                                c10::Device(c10::DeviceType::CUDA,
                                            static_cast<c10::DeviceIndex>(dev)));
                        }
                    }
                }

                // Last resort before stock: one free non-blocking sweep of
                // parked frees, then one more ask. The reclaim branch above
                // settles only when it evicted something, so the fully-pinned
                // saturation case (everything protected by a live stage)
                // throws without ever QUERYING the parked frees. History says
                // reclaim-time settles recovered nothing (see settle_pending's
                // refuted-hypothesis note); the [stock-oom] events say
                // servable bytes appeared within 20 ms of a refusal. This is
                // the measurement that decides who is right at THIS call
                // site: [settle-rescue] logs every recovery, and zero
                // recoveries across clean windows deletes the block.
                // DEATH-DOOR BLOCKING SETTLE for large asks. The
                // non-blocking sweep below only queries retired events; the
                // burst class measured on runs 201-203 is a decode tile
                // ~10 MiB short of the largest run while GIGABYTES sit
                // parked behind kernels that are still running (5440 MiB
                // ledger vs 1134 servable). settle_pending's refuted
                // hypothesis was about blocking at RECLAIM time — on every
                // reclaim, holding the arena lock. This is the last
                // instruction before an OOM throw, it is bounded (one
                // sync per stream front, lock released across the wait),
                // and the alternative is a stage failure.
                if (n >= (std::size_t(256) << 20)) {
                    if (const std::size_t waited = a->settle_wait();
                        waited > 0) {
                        if (auto sp = a->allocate(n, lt, current_lane())) {
                            spdlog::info(
                                "[settle-rescue] dev={} lane={} {} MiB served "
                                "after BLOCKING settle of {} MiB (the throw "
                                "was one kernel away)",
                                dev, current_lane(), n >> 20, waited >> 20);
                            Tracer::instance().on_alloc(dev, current_lane(),
                                                        lt, sp->base, n);
                            shadow_mint(a, sp->base, sp->bytes, lt,
                                        current_lane());
                            // Stream affinity — same guarantee as the
                            // primary serve; see the reclaim-retry note.
                            a->record_use(
                                sp->base,
                                at::cuda::getCurrentCUDAStream(
                                    static_cast<c10::DeviceIndex>(dev))
                                    .stream());
                            return c10::DataPtr(
                                sp->ptr(), sp->ptr(),
                                &FbCudaAllocator::release_arena,
                                c10::Device(c10::DeviceType::CUDA,
                                            static_cast<c10::DeviceIndex>(dev)));
                        }
                    }
                }
                if (const std::size_t rescued = a->settle_pending();
                    rescued > 0) {
                    if (auto sp = a->allocate(n, lt, current_lane())) {
                        spdlog::info(
                            "[settle-rescue] dev={} lane={} {} MiB served "
                            "after settling {} MiB of parked frees (ask was "
                            "headed to stock)",
                            dev, current_lane(), n >> 20, rescued >> 20);
                        Tracer::instance().on_alloc(dev, current_lane(), lt,
                                                    sp->base, n);
                        shadow_mint(a, sp->base, sp->bytes, lt,
                                    current_lane());
                        // Stream affinity — same guarantee as the primary
                        // serve; see the reclaim-retry note.
                        a->record_use(
                            sp->base,
                            at::cuda::getCurrentCUDAStream(
                                static_cast<c10::DeviceIndex>(dev))
                                .stream());
                        return c10::DataPtr(
                            sp->ptr(), sp->ptr(),
                            &FbCudaAllocator::release_arena,
                            c10::Device(c10::DeviceType::CUDA,
                                        static_cast<c10::DeviceIndex>(dev)));
                    }
                }

                // LAST-CHANCE for a BIG ask: the non-blocking settle above is
                // free but toothless when the parked frees' events simply have
                // not retired yet -- 990004277 died with 2954 MiB parked in 41
                // blocks while dit_sample's 4.7 GiB transient fell to stock and
                // OOM'd on the arena's 1 GiB remainder. settle_wait() is the
                // bounded blocking drain built for exactly this boundary (head
                // events only, off the arena lock). Gated to >=256 MiB asks so
                // the hot path never blocks -- the historical serialization
                // disaster this file documents came from blocking EVERY alloc.
                if (n >= (std::size_t(256) << 20)) {
                    const auto rescue =
                        [&](std::size_t waited,
                            const char* how) -> std::optional<c10::DataPtr> {
                        if (waited == 0) return std::nullopt;
                        auto sp = a->allocate(n, lt, current_lane());
                        if (!sp) return std::nullopt;
                        spdlog::info(
                            "[settle-wait-rescue] dev={} lane={} {} MiB "
                            "served after {} {} MiB of parked "
                            "frees (ask was headed to stock OOM)",
                            dev, current_lane(), n >> 20, how, waited >> 20);
                        Tracer::instance().on_alloc(dev, current_lane(), lt,
                                                    sp->base, n);
                        shadow_mint(a, sp->base, sp->bytes, lt,
                                    current_lane());
                        a->record_use(
                            sp->base,
                            at::cuda::getCurrentCUDAStream(
                                static_cast<c10::DeviceIndex>(dev))
                                .stream());
                        return c10::DataPtr(
                            sp->ptr(), sp->ptr(),
                            &FbCudaAllocator::release_arena,
                            c10::Device(c10::DeviceType::CUDA,
                                        static_cast<c10::DeviceIndex>(dev)));
                    };
                    if (auto dp = rescue(a->settle_wait(), "WAITING out"))
                        return std::move(*dp);
                    // One head-sync tranche is routinely not enough for the
                    // 44330-token big asks: run269 refused 3123 MiB with
                    // 8286 MiB parked in 28 blocks — the single pass above
                    // left the largest hole 300 MiB short. Waiting out the
                    // WHOLE pending queue stalls this thread until the GPU
                    // retires the work guarding those frees; the moment the
                    // alternative is a stock OOM, that stall is the cheap
                    // side of the trade.
                    if (auto dp = rescue(a->settle_wait_all(), "FULLY draining"))
                        return std::move(*dp);
                }

                // Still nothing. Fall through to stock.
                //
                // This remains the designed net for loaders that do not route
                // through allocate_storage_on (H3 and LTX build their device
                // tensors in put_lin / load_block instead) and so have their
                // weights tagged Transient by the stage bracket. A 15 GiB text
                // encoder asking a 499 MiB lane band is expected to miss.
                //
                // Rate-limited because it is per-allocation: unthrottled it
                // emitted 261,928 lines in one H3 job and buried everything
                // else. Step 5 gives those loaders a Weights lifetime, at which
                // point a miss here becomes genuinely interesting again.
                // TEMPORARY DIAGNOSTIC (2026-08-16): name the owners of the
                // >=2 GiB transient class -- the concurrent-bigs peak at 41k
                // tokens is what must shrink for the 768x768x10s requirement.
                static std::atomic<int> big_bt{0};
                if (lt == fb::Lifetime::Transient
                    && n >= (std::size_t(512) << 20)
                    && big_bt.fetch_add(1) < 8) {
                    spdlog::warn("[big-alloc-bt] dev={} {} MiB:\n{}",
                                 dev, n >> 20, c10::get_backtrace(0, 48, true));
                }
                static std::atomic<std::uint64_t> misses{0};
                const auto k = misses.fetch_add(1, std::memory_order_relaxed);
                // A LARGE miss is reported at warn, because on a card where the
                // arena holds most of the VRAM it is the direct cause of a stock
                // OOM -- and the only question worth answering is where the
                // arena's memory actually was. Small misses stay at debug: they
                // are the expected case for loaders that never claimed a
                // lifetime, and unthrottled they emitted 261,928 lines in one
                // H3 job.
                if (n >= (std::size_t(64) << 20) && (k < 32 || (k & 0x3FFu) == 0)) {
                    spdlog::warn("[fb-alloc] dev={} lane={} lifetime={} {} MiB did NOT "
                                 "fit the arena (miss #{}) -- falling through to stock. {}",
                                 dev, current_lane(), lifetime_name(lt), n >> 20,
                                 k + 1, a->occupancy());
                } else if (k < 8 || (k & 0xFFFFu) == 0) {
                    spdlog::debug("[fb-alloc] dev={} lane={} lifetime={} {} MiB did not "
                                  "fit the arena (middle {} MiB free, miss #{}) -- stock",
                                  dev, current_lane(), lifetime_name(lt), n >> 20,
                                  a->free_middle() >> 20, k + 1);
                }
            }
        }
    }

    c10::DataPtr d;
    try {
        d = fallback_->allocate(n);
    } catch (...) {
        // The success counters below never see a THROWING stock allocation,
        // yet that is the alloc event the flip gate most needs: the carve
        // refused, stock had nothing left, and a stage is about to fail.
        // Record both contiguity views and the driver's own free figure at
        // the instant of death, then let the OOM propagate unchanged.
        const int dev = current_device();
        if (dev >= 0 && dev < kMaxDevices) {
            stock_oom_[dev].fetch_add(1, std::memory_order_relaxed);
            std::size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
                fr = 0;
                cudaGetLastError();
            }
            Arena* a = arena(dev);
            // A REFUSED ASK IS RESERVE INFORMATION, and the only kind that
            // reaches us for work the card cannot currently run. The reserve is
            // otherwise learned from stages that SUCCEED, which never includes
            // the hires decode or the video activation that needed the room --
            // a bootstrap the card cannot escape on its own, because the job
            // that would teach it is the job being refused. Feeding the failure
            // closes that loop: the next carve leaves the space this ask wanted.
            foxburrow::activation_reserve_note(foxburrow::cuda_uuid_string(dev), n);
            spdlog::warn("[stock-oom] dev={} lane={} lifetime={} ask={} MiB "
                         "refused by carve AND stock — arena_largest_free={} "
                         "MiB ledger_free_contig={} MiB driver_free={} MiB",
                         dev, current_lane(),
                         lifetime_name(LifetimeScope::current()), n >> 20,
                         a ? (a->max_contiguous_bytes() >> 20) : 0,
                         shadow_free_contiguous(dev) >> 20, fr >> 20);
        }
        throw;
    }

    if (!Tracer::instance().enabled() || d.get() == nullptr) return d;

    const int dev = current_device();
    // P6 outcome metric: every byte that lands in stock is a byte the carve
    // failed to serve (D15's residue). The reaper's [alloc-outcomes] line
    // reads these; the authority flip's gate is that the Ledger side does
    // not regress them.
    if (dev >= 0 && dev < kMaxDevices) {
        stock_falls_[dev].fetch_add(1, std::memory_order_relaxed);
        stock_bytes_[dev].fetch_add(n, std::memory_order_relaxed);
        // The flip's decisive question, asked at the moment of failure:
        // would the Ledger-as-placer have served this from the carve the
        // arena just refused? (Contiguous-run test — the same question
        // admission asks.) Rare path (~tens/min), so the shadow lock is
        // cheap here.
        // MUST item 2 admission rule: the placer's would-fit is the
        // SERVABLE figure — contiguity minus freed-but-unsettled bytes —
        // never the optimistic one (runs 168-170's divergence class).
        if (shadow_free_contiguous(dev) >=
            n + shadow_unsettled_bytes(dev))
            stock_ledger_would_fit_[dev].fetch_add(
                1, std::memory_order_relaxed);
    }
    void* p       = d.get();
    const c10::Device device = d.device();

    auto* w          = new Wrap();
    w->ptr           = p;
    w->device        = dev;
    w->orig_deleter  = d.get_deleter();
    w->orig_ctx      = d.release_context();

    Tracer::instance().on_alloc(dev, current_lane(), LifetimeScope::current(),
                                reinterpret_cast<std::uintptr_t>(p), n);
    return c10::DataPtr(p, w, &FbCudaAllocator::release, device);
}

// Free path for pointers WE minted. Resolves by ADDRESS through the frozen
// table -- never by current device, because a DataPtr minted on device 1 is
// routinely freed while device 0 is current.
void FbCudaAllocator::release_arena(void* p) {
    if (p == nullptr) return;
    FbCudaAllocator& self = instance();
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    if (Arena* a = self.table_.owner(addr)) {
        Tracer::instance().on_free(a->device(), addr);
        shadow_release(a, addr);
        a->deallocate(addr);
        return;
    }
    spdlog::error("[fb-alloc] arena free of {} but no arena owns it -- LEAKED", p);
}

void FbCudaAllocator::release(void* ctx) {
    if (ctx == nullptr) return;
    auto* w = static_cast<Wrap*>(ctx);
    Tracer::instance().on_free(w->device, reinterpret_cast<std::uintptr_t>(w->ptr));
    if (w->orig_deleter != nullptr) w->orig_deleter(w->orig_ctx);
    delete w;
}

c10::DeleterFnPtr FbCudaAllocator::raw_deleter() const {
    // In shadow mode the DataPtrs we mint carry &release with a Wrap ctx. A
    // caller that asks for the raw deleter and applies it to a raw pointer,
    // however, is talking about stock's allocation, so hand back stock's.
    return fallback_ != nullptr ? fallback_->raw_deleter() : nullptr;
}

void* FbCudaAllocator::raw_alloc(size_t nbytes) {
    TORCH_CHECK(fallback_ != nullptr, "fb: raw_alloc with no fallback");
    void* p = fallback_->raw_alloc(nbytes);
    Tracer::instance().on_alloc(current_device(), current_lane(),
                                LifetimeScope::current(),
                                reinterpret_cast<std::uintptr_t>(p), nbytes);
    return p;
}

void* FbCudaAllocator::raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) {
    TORCH_CHECK(fallback_ != nullptr, "fb: raw_alloc_with_stream with no fallback");
    void* p = fallback_->raw_alloc_with_stream(nbytes, stream);
    Tracer::instance().on_alloc(current_device(), current_lane(),
                                LifetimeScope::current(),
                                reinterpret_cast<std::uintptr_t>(p), nbytes);
    return p;
}

void FbCudaAllocator::raw_delete(void* ptr) {
    Tracer::instance().on_free(current_device(),
                               reinterpret_cast<std::uintptr_t>(ptr));
    if (fallback_ != nullptr) fallback_->raw_delete(ptr);
}

void FbCudaAllocator::copy_data(void* dest, const void* src, std::size_t count) const {
    if (fallback_ != nullptr) { fallback_->copy_data(dest, src, count); return; }
    C10_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyDeviceToDevice));
}

// ---------------------------------------------------------------------------
// Capacity
// ---------------------------------------------------------------------------

void FbCudaAllocator::cacheInfo(c10::DeviceIndex device, size_t* largestBlock) {
    const int dev = static_cast<int>(device);
    if (workspace_grant_[dev] != 0) {
        if (largestBlock != nullptr) *largestBlock = workspace_grant_[dev];
        Tracer::instance().note_workspace(dev, workspace_grant_[dev]);
        return;
    }
    if (fallback_ != nullptr) {
        fallback_->cacheInfo(device, largestBlock);
        if (largestBlock != nullptr) Tracer::instance().note_workspace(dev, *largestBlock);
        return;
    }
    if (largestBlock != nullptr) *largestBlock = 0;
}

std::pair<size_t, size_t> FbCudaAllocator::getMemoryInfo(c10::DeviceIndex device) {
    return tc::CUDAAllocator::getMemoryInfo(device);
}

double FbCudaAllocator::getMemoryFraction(c10::DeviceIndex device) {
    return fallback_ != nullptr ? fallback_->getMemoryFraction(device) : 1.0;
}
void FbCudaAllocator::setMemoryFraction(double fraction, c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->setMemoryFraction(fraction, device);
}
std::vector<tc::StreamSegmentSize>
FbCudaAllocator::getExpandableSegmentSizes(c10::DeviceIndex device) {
    return fallback_ != nullptr ? fallback_->getExpandableSegmentSizes(device)
                                : std::vector<tc::StreamSegmentSize>{};
}
void FbCudaAllocator::enable(bool value) {
    enabled_ = value;
    if (fallback_ != nullptr) fallback_->enable(value);
}
bool FbCudaAllocator::isEnabled() const {
    return fallback_ != nullptr ? fallback_->isEnabled() : enabled_;
}
void* FbCudaAllocator::getBaseAllocation(void* ptr, size_t* size) {
    return fallback_ != nullptr ? fallback_->getBaseAllocation(ptr, size) : ptr;
}
bool FbCudaAllocator::initialized() {
    return fallback_ != nullptr ? fallback_->initialized() : false;
}
void FbCudaAllocator::init(int device_count) {
    if (fallback_ != nullptr) fallback_->init(device_count);
}
void FbCudaAllocator::emptyCache(c10::MempoolId_t mempool_id) {
    if (fallback_ != nullptr) fallback_->emptyCache(mempool_id);
}
void FbCudaAllocator::recordStream(const c10::DataPtr& ptr, c10::Stream stream) {
    recordStream(ptr, c10::cuda::CUDAStream(stream));
}
void FbCudaAllocator::recordStream(const c10::DataPtr& ptr, c10::cuda::CUDAStream stream) {
    // ROUTE BY ADDRESS, exactly like the free path, and for the same reason:
    // this pointer may be ours or stock's, and stock cannot answer for a block
    // it never allocated.
    //
    // Forwarding everything to stock was the bug. torch calls recordStream to
    // say "another stream is using these bytes, do not reuse them until it is
    // done" -- and for an arena pointer stock had nothing to record it against,
    // so the instruction was dropped on the floor. Our free path then returned
    // the block to its band immediately and the next allocation landed on top of
    // an in-flight async H2D. Z-Image streams its DiT blocks that way and
    // sampled an all-NaN latent; the render was black and the HTTP status 200.
    if (ptr.get() != nullptr) {
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr.get());
        if (Arena* a = instance().table_.owner(addr)) {
            a->record_use(addr, stream.stream());
            return;
        }
    }
    if (fallback_ != nullptr) fallback_->recordStream(ptr, stream);
}
c10::CachingDeviceAllocator::DeviceStats
FbCudaAllocator::getDeviceStats(c10::DeviceIndex device) {
    return fallback_ != nullptr ? fallback_->getDeviceStats(device)
                                : c10::CachingDeviceAllocator::DeviceStats{};
}
void FbCudaAllocator::resetAccumulatedStats(c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->resetAccumulatedStats(device);
}
void FbCudaAllocator::resetPeakStats(c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->resetPeakStats(device);
}
tc::SnapshotInfo FbCudaAllocator::snapshot(c10::MempoolId_t mempool_id,
                                           bool include_traces) {
    return fallback_ != nullptr ? fallback_->snapshot(mempool_id, include_traces)
                                : tc::SnapshotInfo{};
}

// ---------------------------------------------------------------------------
// Graph-capture pools
// ---------------------------------------------------------------------------

void FbCudaAllocator::beginAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t id,
                                          std::function<bool(cudaStream_t)> filter) {
    // D37: a capture-to-pool window is open on this device. Allocations made
    // inside it are graph-private — they must NOT be served as stage-boundary
    // -resettable transients (the graph replays against those addresses long
    // after the stage that captured them ended). allocate() promotes
    // Transient→Pool while the counter is nonzero.
    if (device >= 0 && device < kMaxDevices) {
        if (g_pool_window[device].fetch_add(1, std::memory_order_acq_rel) == 0)
            spdlog::info("[fb-alloc] dev={} graph-capture pool window OPEN — "
                         "transients promoted to Pool lifetime (D37)",
                         static_cast<int>(device));
    }
    if (fallback_ != nullptr) fallback_->beginAllocateToPool(device, id, std::move(filter));
}
void FbCudaAllocator::endAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t id) {
    if (device >= 0 && device < kMaxDevices)
        g_pool_window[device].fetch_sub(1, std::memory_order_acq_rel);
    if (fallback_ != nullptr) fallback_->endAllocateToPool(device, id);
}
void FbCudaAllocator::markCaptureBegin(c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->markCaptureBegin(device);
}
void FbCudaAllocator::markCaptureEnd(c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->markCaptureEnd(device);
}
void FbCudaAllocator::releasePool(c10::DeviceIndex device, c10::MempoolId_t id) {
    if (fallback_ != nullptr) fallback_->releasePool(device, id);
}
int FbCudaAllocator::getPoolUseCount(c10::DeviceIndex device, c10::MempoolId_t id) {
    return fallback_ != nullptr ? fallback_->getPoolUseCount(device, id) : 0;
}
void FbCudaAllocator::createOrIncrefPool(c10::DeviceIndex device, c10::MempoolId_t id,
                                         std::shared_ptr<tc::CUDAAllocator> allocator) {
    if (fallback_ != nullptr) fallback_->createOrIncrefPool(device, id, std::move(allocator));
}
void FbCudaAllocator::setUseOnOOM(c10::DeviceIndex device, c10::MempoolId_t id,
                                  bool use_on_oom) {
    if (fallback_ != nullptr) fallback_->setUseOnOOM(device, id, use_on_oom);
}
void FbCudaAllocator::setNoSplit(c10::DeviceIndex device, c10::MempoolId_t id) {
    if (fallback_ != nullptr) fallback_->setNoSplit(device, id);
}
bool FbCudaAllocator::checkPoolLiveAllocations(
    c10::DeviceIndex device, c10::MempoolId_t id,
    const std::unordered_set<void*>& expected) {
    return fallback_ != nullptr
             ? fallback_->checkPoolLiveAllocations(device, id, expected)
             : true;
}

// ---------------------------------------------------------------------------
// IPC — the only slots that legitimately refuse. A burrow owns its cards
// outright and never shares VRAM across processes.
// ---------------------------------------------------------------------------

tc::ShareableHandle FbCudaAllocator::shareIpcHandle(void* ptr) {
    if (fallback_ != nullptr) return fallback_->shareIpcHandle(ptr);
    TORCH_CHECK(false, "fb: VRAM is not shared across processes");
}
std::shared_ptr<void> FbCudaAllocator::getIpcDevPtr(std::string handle) {
    if (fallback_ != nullptr) return fallback_->getIpcDevPtr(std::move(handle));
    TORCH_CHECK(false, "fb: VRAM is not shared across processes");
}

// ---------------------------------------------------------------------------
// History / observers
// ---------------------------------------------------------------------------

bool FbCudaAllocator::isHistoryEnabled() {
    return fallback_ != nullptr ? fallback_->isHistoryEnabled() : false;
}
std::shared_ptr<c10::GatheredContext>
FbCudaAllocator::getContextForPointer(const void* ptr) {
    return fallback_ != nullptr ? fallback_->getContextForPointer(ptr) : nullptr;
}
void FbCudaAllocator::recordHistory(bool enabled, tc::CreateContextFn recorder,
                                    size_t max_entries, tc::RecordContext when,
                                    bool clearHistory,
                                    const std::vector<std::string>& skip_actions) {
    if (fallback_ != nullptr)
        fallback_->recordHistory(enabled, recorder, max_entries, when, clearHistory,
                                 skip_actions);
}
void FbCudaAllocator::recordAnnotation(
    const std::vector<std::pair<std::string, std::string>>& md) {
    if (fallback_ != nullptr) fallback_->recordAnnotation(md);
}
void FbCudaAllocator::pushCompileContext(std::string& md) {
    if (fallback_ != nullptr) fallback_->pushCompileContext(md);
}
void FbCudaAllocator::popCompileContext() {
    if (fallback_ != nullptr) fallback_->popCompileContext();
}
void FbCudaAllocator::setUserMetadata(const std::string& metadata) {
    if (fallback_ != nullptr) fallback_->setUserMetadata(metadata);
}
std::string FbCudaAllocator::getUserMetadata() {
    return fallback_ != nullptr ? fallback_->getUserMetadata() : std::string{};
}
void FbCudaAllocator::attachOutOfMemoryObserver(tc::OutOfMemoryObserver observer) {
    if (fallback_ != nullptr) fallback_->attachOutOfMemoryObserver(std::move(observer));
}
void FbCudaAllocator::attachOomRejectionObserver(tc::OomRejectionObserver observer) {
    if (fallback_ != nullptr) fallback_->attachOomRejectionObserver(std::move(observer));
}
void FbCudaAllocator::attachAllocatorTraceTracker(tc::AllocatorTraceTracker tracker) {
    if (fallback_ != nullptr) fallback_->attachAllocatorTraceTracker(std::move(tracker));
}

// ---------------------------------------------------------------------------
// Copies / peer / checkpoint
// ---------------------------------------------------------------------------

void FbCudaAllocator::enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex to) {
    if (fallback_ != nullptr) fallback_->enablePeerAccess(dev, to);
}
cudaError_t FbCudaAllocator::memcpyAsync(void* dst, int dstDevice, const void* src,
                                         int srcDevice, size_t count, cudaStream_t stream,
                                         bool p2p_enabled) {
    if (fallback_ != nullptr)
        return fallback_->memcpyAsync(dst, dstDevice, src, srcDevice, count, stream,
                                      p2p_enabled);
    return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}
std::shared_ptr<tc::AllocatorState>
FbCudaAllocator::getCheckpointState(c10::DeviceIndex device, c10::MempoolId_t id) {
    return fallback_ != nullptr ? fallback_->getCheckpointState(device, id) : nullptr;
}
tc::CheckpointDelta
FbCudaAllocator::setCheckpointPoolState(c10::DeviceIndex device,
                                        std::shared_ptr<tc::AllocatorState> pps) {
    return fallback_ != nullptr ? fallback_->setCheckpointPoolState(device, std::move(pps))
                                : tc::CheckpointDelta{};
}

c10::DataPtr FbCudaAllocator::allocateWithAddress(size_t size, void* addr) {
    if (fallback_ != nullptr) return fallback_->allocateWithAddress(size, addr);
    TORCH_CHECK(false, "fb: allocateWithAddress with no fallback");
}

std::vector<CarveOutcome> FbCudaAllocator::carve_all(
    const Arena::CarveRequest& per_device, const std::vector<int>& devices)
{
    std::vector<CarveOutcome> out;
    FbCudaAllocator& self = instance();

    for (const int dev : devices) {
        CarveOutcome oc;
        oc.device = dev;
        if (dev < 0 || dev >= kMaxDevices) {
            oc.detail = "device index out of range";
            out.push_back(oc);
            continue;
        }

        // PER-CARD SIZING. capacity == 0 means "as much of THIS card as the
        // reserve allows", and the reserve travels in pool_reserve.
        //
        // The caller used to compute one figure from the SMALLEST free across
        // the fleet and hand it to every device, which is only correct on a
        // uniform box. On this one -- a 12 GiB 4070S beside a 32 GiB 5090 --
        // it gave the 5090 a 10,496 MiB arena and stranded 21 GiB, and LTX was
        // rejected cold_infeasible on a card that can hold it several times
        // over. A fleet minimum is a property of the fleet; an arena is a
        // property of a card.
        Arena::CarveRequest req = per_device;
        if (req.capacity == 0) {
            std::size_t fr = 0, tot = 0;
            {
                c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { fr = 0; cudaGetLastError(); }
            }
            // THE RESERVE SCALES WITH THE CARD, like the arena above it.
            //
            // A flat constant is wrong here for the same reason a fleet-minimum
            // arena was: what lives OUTSIDE the arena is a property of the card
            // and of what it runs. cuBLAS and cuDNN workspaces, and above all
            // NVENC -- which allocates its encode surfaces outside the torch
            // allocator entirely -- all come out of this remainder, and a video
            // card needs far more of it than an image-only one.
            //
            // MEASURED on Glucose with a flat 256 MiB, cuda:1 (32 GiB, runs LTX
            // and H3): arena 30976 MiB of a 32111 MiB card leaves 1135 MiB
            // outside it, of which the CUDA context alone is 715 -- so ~420 MiB
            // for every non-arena consumer on the card that does video encode.
            // The result was 1058 ALLOCATOR OOMs and 18 failed user jobs in
            // twenty minutes, with device_free pinned at a constant 42 MiB while
            // the ARENA still held ~9 GiB free and had declined 3 requests all
            // night. The arena was never the problem; its remainder was.
            //
            // A fraction plus the configured floor. 3% is small enough that the
            // 11.6 GiB card moves by ~90 MiB -- it keeps its 2048x2048, which a
            // flat raise to 1024 MiB would have cost it -- and large enough that
            // the 32 GiB card gets ~960 MiB instead of 256.
            const std::size_t floor_reserve = per_device.auto_reserve;
            const std::size_t scaled = tot / 32;                 // ~3% of the card
            // §5.1.3 MEASURED bootstrap reserve: (tot − fr) at carve IS this
            // card's materialized context+overhead — a measurement, not a
            // class guess. Post-carve foreign growth observed on the video
            // card class (context 260→715 MiB across a mixed session, NVENC
            // sessions ≤ 32 MiB measured, driver pools) is covered by a
            // flat 512 MiB on top of it. Runs 168-170 measured driver-free
            // pinned at 3-9 MiB under video with the formula reserve alone —
            // the max() of all three is what keeps the fence honest.
            const std::size_t measured_ctx = (tot > fr) ? (tot - fr) : 0;
            // THE RESERVE COVERS FUTURE GROWTH ONLY. `fr` already excludes
            // the context materialized by carve time, so a reserve of
            // "measured_ctx + cushion" DOUBLE-COUNTED the context: it was
            // subtracted once by the driver (out of fr) and again by us
            // (out of the carve). Measured on lactose's 16 GiB 5080
            // (owner-spotted, 2026-08-25): 431 MiB double-count + a 512 MiB
            // guess cushion against 138 MiB of real post-carve growth
            // stranded ~800 MiB — the exact margin by which the w4a8 H3 DiT
            // missed residency and paid 40 re-streams of 12 GB per clip.
            const std::size_t measured_reserve = std::size_t(512) << 20;
            // THE PREVIOUS RUN'S HIGH WATER, when one exists. The 512 MiB
            // cushion above is a class guess for post-carve growth, and the
            // 2026-08-24 maltose run outgrew it: mixed anima+sdxl traffic
            // materialised kernels/plans for hours until driver-free pinned
            // at ~100 MiB and cuBLAS' internal allocations began failing
            // (INTERNAL_ERROR bursts). The drift watchdog measures exactly
            // that growth (stock's cache subtracted) and persists it per
            // card; folding it back here plus the fence floor turns the
            // cushion from a guess into last run's measurement. First boot
            // has no file, gets 0, and the guess still applies — the fleet
            // self-corrects one restart later.
            // CLAMPED to a quarter of the card. The hint is a high-water file
            // with no decay: one poisoned write (a stats race, a bug in the
            // writer) would otherwise shrink this card's arena toward the
            // 512 MiB floor on every boot until someone hand-deletes
            // ctxoverhead-<uuid>.txt. Real context overhead measured across
            // the fleet is 260-800 MiB; a "measurement" above tot/4 is a bug
            // report, not a reserve, so say so and take the cap instead.
            std::size_t persisted_ctx =
                foxburrow::ctx_overhead_get(foxburrow::cuda_uuid_string(dev));
            if (persisted_ctx > tot / 4) {
                spdlog::warn("[fb-carve] dev={} persisted ctx-overhead hint "
                             "{} MiB exceeds a quarter of the card ({} MiB) — "
                             "clamping; the hint file is suspect",
                             dev, persisted_ctx >> 20, tot >> 22);
                persisted_ctx = tot / 4;
            }
            // Same double-count rule as measured_reserve: the hint is the
            // TOTAL off-carve high-water, which includes the context already
            // materialized at boot (excluded from fr by the driver). Only
            // the growth BEYOND boot needs reserving, plus the fence floor.
            const std::size_t persisted_growth =
                persisted_ctx > measured_ctx ? persisted_ctx - measured_ctx : 0;
            const std::size_t persisted_reserve =
                persisted_ctx > 0
                    ? persisted_growth + foxburrow::kDriverFenceFloor
                    : 0;
            const std::size_t reserve = std::max(
                {floor_reserve, scaled, measured_reserve, persisted_reserve});
            req.capacity = (fr > reserve) ? (fr - reserve) : 0;
            req.capacity &= ~((std::size_t(256) << 20) - 1);
            if (req.capacity < (std::size_t(512) << 20)) req.capacity = std::size_t(512) << 20;
            spdlog::info("[fb-carve] dev={} auto-size: free {} MiB - {} MiB reserve "
                         "(floor {} MiB, 3% {} MiB, boot ctx {} MiB excluded by fr, "
                         "growth cushion 512, persisted growth {} MiB) => {} MiB",
                         dev, fr >> 20, reserve >> 20, floor_reserve >> 20,
                         scaled >> 20, measured_ctx >> 20,
                         persisted_growth >> 20, req.capacity >> 20);

            // BANDS SCALE WITH THIS CARD, like the capacity above them. The
            // caller sized the bands from the fleet-minimum arena (the request
            // is shared), which re-created per-band exactly the disease this
            // per-card block exists to cure: the 5090's four lane bands came
            // out 469 MiB — sized by the 4070 beside it — and a 300–1200 MiB
            // video decode tile could never land in one, falling through to
            // the stock remainder and OOMing against a carve that had room.
            // Same divisors as the caller, re-derived from THIS card's arena.
            // THIS card's lane count, not the fleet max: a 1-lane image card
            // gets one lane band, and the other three's worth goes to its
            // middle where the SDXL set actually lives.
            if (auto it = req.lanes_by_device.find(dev); it != req.lanes_by_device.end())
                req.lanes = std::max<std::uint32_t>(1, it->second);
            req.lane_band    = std::min<std::size_t>(req.capacity / 24, 1536ull << 20);
            req.job_band     = std::min<std::size_t>(req.capacity / 48,  192ull << 20);
            req.pool_reserve = std::min<std::size_t>(req.capacity / 96,  128ull << 20);
            req.workspace    = std::min<std::size_t>(req.capacity / 96,  128ull << 20);

            // VIDEO-CLASS card: only a large card can host an H3/LTX DiT
            // (~12-15 GiB, loaded per-tensor). Give it a weights band big
            // enough to hold the whole DiT contiguously, so the text encoder's
            // load/evict churn in the middle can't fragment away the run the
            // DiT's slot needs (run240: video starved, DiT scattered to 928
            // chunks, dit_sample OOM'd every time). Half the card fits the
            // largest DiT with margin; the DiT's own activation + a resident
            // image UNet still fit the middle, so image is not starved. Small
            // cards (which can't run video) keep the auto between/8 share.
            if (req.capacity >= (std::size_t(24) << 30)) {
                // Size the weights band to hold the largest RESIDENT video DiT
                // contiguously ALONGSIDE the persistent encoders that also live
                // [weights]-lifetime -- but no larger, because the middle must
                // still hold the DiT's activation.
                //
                // run258 exposed the real budget: the band is not just the DiT.
                // H3 keeps ~2.1 GiB of resident encoders (VAE/text) in the
                // weights band AND its 11.95 GiB DiT wants it too -- together
                // ~14.1 GiB. A 12 GiB band held the encoders (2.1) and left only
                // ~10.1 GiB free, LESS than the 11.95 GiB DiT, so the DiT
                // overflowed into the middle (dump: middle[11959/15168 live]),
                // crowding out its own 9.7 GiB activation and OOMing ~50% of
                // attempts (109 done / 108 bounced, steady across the run). The
                // ~50% that succeeded were the races where the DiT happened to
                // win the band first.
                //
                // 14.25 GiB holds encoders(2.1) + DiT(11.95) = 14.1 with margin,
                // and leaves ~12.6 GiB middle -- still > the 9.7 GiB activation.
                // 12(weights)+9.7(activation) is the "~22 GiB fits flawlessly"
                // budget; it only fits when the DiT actually lands in its band.
                // A 16 GiB band starved the middle to ~10 GiB and H3's activation
                // OOM'd every time (run243), so do not exceed what encoders+DiT
                // need. The DiT size is fixed by the model, not the card, so this
                // is a constant, not a fraction of capacity.
                // 12.5 GiB, DOWN from 14.25: the pre-sample eviction now clears the
                // encoders before the DiT loads (measured weights[12031/14592] at
                // every dit_sample start), so 2.5 GiB of the band sat idle beside a
                // middle at 90% occupancy. The DiT slot (11948) + its extras (81)
                // fit with ~770 MiB spare; the difference goes to the activation.
                req.weights_band = std::size_t(12800) << 20;
                // The video middle tuning (big/medium soft regions) rides its
                // own flag now, not weights_band != 0 — a tagger card also
                // pins its weights band and must not inherit this layout.
                req.middle_class_regions = true;

                // ...and shrink the lane bands. Four 1.25 GiB lane bands (5 GiB)
                // sit BETWEEN the middle and the far-right reserve, splitting
                // the free run into a ~10 GiB + ~5 GiB pair -- neither big
                // enough for H3's activation, even though their sum is. A video
                // card runs ONE video job at a time (the group cap) and H3's
                // transients overflow any lane heap into the middle anyway, so
                // on this card the lane bands are dead weight FOR VIDEO -- but
                // not for the SDXL that shares the card. 512 MiB is the floor:
                // at 128 MiB nearly every SDXL transient overflowed into the
                // event-gated middle and each miss blocked in the deferred-free
                // wait (4-lane 5090 measured at 25% util, 12 s denoises); at
                // 512 the lane heap recycles them same-stream with no event.
                req.lane_band = std::size_t(512) << 20;

                // THE WORKSPACE BAND MUST HOLD THE WORKSPACES. main.cpp pins
                // cuBLAS AND cuBLASLt to a workspace_grant-sized workspace each
                // (kBlasWorkspaceBytes, a constant, for bit-reproducible
                // renders), and every lane thread warms both on its stream at
                // start-up: two per lane. When they were 256 MiB each and the ws
                // band 128 MiB, ALL of it fell through into the middle -- a
                // persistent 2 GiB block at the top of the activation space.
                // Size the band for every lane's pair (plus a little for the
                // default-stream warm) so they land here instead.
                req.workspace = std::size_t(req.lanes) * 2 * kBlasWorkspaceBytes + (256ull << 20);
            }
            // A SMALLER CARD GETS NO FIXED VIDEO LAYOUT HERE, deliberately.
            //
            // Whatever number this branch chose would be a guess about a job
            // that has not arrived: H3 alone presents two DiT builds and two
            // text encoders whose resident footprints differ by 3x, in any
            // combination, and the right split for one is the wrong split for
            // the next. The startup share stays the generic fraction above, and
            // the layout is re-cut per stage from the sizes of the files that
            // stage actually opens -- see h3_retune_bands / Arena::recarve.
        }

        // PINNED-TAGGER CARD: its retained MemPool must land in the pool band
        // — Pool deliberately never spills to the middle (an unbounded-
        // lifetime block parked mid-arena wedges the frontiers apart), so an
        // undersized band silently sends the pool through the STOCK fallback
        // and the tagger is right back outside the arena, which is the
        // run302 state this exists to end (956 MiB of weights + 454 MiB of
        // pool stock-resident on the 5070). JTP-3 measures 454 MiB retained
        // + capture headroom → 640 MiB floor. Weights: 956 MiB of model +
        // load staging → 1536 MiB explicit band where the auto between/8
        // share (~1.1 GiB here) would leave no margin. max() keeps a video
        // card's 12.8 GiB band when a card is both.
        if (per_device.tagger_devices.count(dev)) {
            req.pool_reserve = std::max<std::size_t>(req.pool_reserve, 640ull << 20);
            req.weights_band = std::max<std::size_t>(req.weights_band, 1536ull << 20);
            spdlog::info("[fb-carve] dev={} pinned-tagger floors: pool {} MiB, "
                         "weights band {} MiB",
                         dev, req.pool_reserve >> 20, req.weights_band >> 20);
        }

        // MEASURED WEIGHTS BAND. Everything above pins the band for a card
        // whose ROLE implies a known resident set (video's DiT, the tagger's
        // JTP-3). Every other card fell through to Arena::carve's `between / 8`
        // -- a fraction of CAPACITY, sizing a quantity the MODEL decides. On
        // the glucose 5070 that gave weights=1206 MiB against a CLIP-G of 1325,
        // so no component could sit in the band at all: they spilled into the
        // middle as slots, fragmented the space activations allocate from, and
        // a 577 MiB VAE-decode allocation then had to evict a whole 1326 MiB
        // CLIP-G to find a run -- five times in ninety seconds, once taking a
        // 4898 MiB UNet instead. The band was never too small to HOLD the
        // models, only too small to keep them out of the activation space.
        //
        // band_hint carries the previous run's MEASURED resident weight set for
        // this exact card (the planner's `live` p95 — 4797 MiB on that 5070).
        // A floor, never a cap: max() keeps a video or tagger card's larger
        // role-based band, and 0 (first boot on new hardware, or no [dirs]
        // cache) falls through to the old behaviour untouched.
        const std::string dev_uuid = foxburrow::cuda_uuid_string(dev);
        // ONLY WHERE NOTHING WAS SET. A role-based band (video's 12.8 GiB, the
        // tagger's 1.5) was tuned against that role's DiT *and its activation
        // budget*; the hint knows only what the card HELD and grows without
        // bound as multi-slot lets it accumulate. Letting it override produced
        // weights=20736/middle=6912 on the 5090 -- and H3 needs ~9.7 GiB of
        // activation, so every anima and h3 job came back cold_infeasible while
        // the card sat full of SDXL. The hint exists to replace `between / 8`,
        // which is a guess; it has no business overruling a measured role.
        const bool role_set = req.weights_band != 0;
        if (const std::size_t hint = foxburrow::band_hint_get(dev_uuid);
            !role_set && hint > req.weights_band) {
            spdlog::info("[fb-carve] dev={} weights band from MEASURED working "
                         "set: {} MiB (was {} MiB)",
                         dev, hint >> 20, req.weights_band >> 20);
            req.weights_band = hint;
        }
        // ...BUT LEAVE THE ACTIVATIONS THEIR ROOM.
        //
        // The weights hint says what the card HELD; it says nothing about what
        // the card must still be able to allocate. Sizing on it alone starved
        // the middle: the glucose 5070 went from weights=1206/middle=8441 to
        // weights=6804/middle=2843, and a mixed soak with the 2048x2048 hires
        // tail then failed 24 of 30 jobs --
        //
        //   [stock-oom] dev=0 ask=864 MiB refused by carve AND stock,
        //               arena_largest_free=746 MiB
        //
        // -- transients refused on a card with bytes to spare, because the only
        // band they can grow into had been given away. The reserve is the MAX
        // workspace this card has been seen to need, measured per stage and
        // persisted; the band yields to it rather than the other way round.
        if (const std::size_t reserve = foxburrow::activation_reserve_get(dev_uuid);
            reserve > 0 && req.weights_band > 0) {
            std::size_t cap_bytes = req.capacity;
            if (cap_bytes == 0) {
                std::size_t fr = 0, tot = 0;
                if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) cap_bytes = fr;
            }
            // Doubled: the reserve is one stage's peak and a lane may be joined
            // by a peer mid-flight. Still measured, still this card's own.
            const std::size_t want_free = reserve * 2;
            if (cap_bytes > want_free && req.weights_band > cap_bytes - want_free) {
                const std::size_t capped = cap_bytes - want_free;
                spdlog::info("[fb-carve] dev={} weights band capped {} -> {} MiB "
                             "to leave {} MiB for activations (measured peak {} MiB)",
                             dev, req.weights_band >> 20, capped >> 20,
                             want_free >> 20, reserve >> 20);
                req.weights_band = capped;
            }
        }

        void* base = nullptr;
        cudaError_t err = cudaSuccess;
        // Bounded retry. A carve that fails because a previous process still
        // holds the card is the difference between a routine restart and a
        // manual recovery, so the failure NAMES what is resident rather than
        // surfacing a bare "cudaMalloc: out of memory".
        for (int attempt = 0; attempt < 3; ++attempt) {
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
            err = cudaMalloc(&base, req.capacity);
            if (err == cudaSuccess) break;
            cudaGetLastError();
            if (attempt < 2) std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        if (err != cudaSuccess) {
            std::size_t fr = 0, tot = 0;
            { c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
              cudaMemGetInfo(&fr, &tot); cudaGetLastError(); }
            oc.detail = "cudaMalloc(" + std::to_string(req.capacity >> 20) +
                        " MiB) failed: " + cudaGetErrorString(err) +
                        "; driver free " + std::to_string(fr >> 20) + " of " +
                        std::to_string(tot >> 20) + " MiB";
            spdlog::error("[fb-carve] dev={} {}", dev, oc.detail);
            out.push_back(oc);
            continue;
        }

        // `req`, NOT `per_device`: the per-card block above rescaled the bands
        // to this card's arena, and handing the layout the shared request threw
        // that work away — capacity alone survived, because it rides the Span.
        auto rep = self.arenas_[dev].carve(
            req, Span{reinterpret_cast<std::uintptr_t>(base),
                      req.capacity});
        if (!rep.ok) {
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
            cudaFree(base);
            oc.detail = rep.error;
            spdlog::error("[fb-carve] dev={} layout failed: {}", dev, rep.error);
            out.push_back(oc);
            continue;
        }
        oc.ok     = true;
        oc.detail = self.arenas_[dev].describe();
        spdlog::info("[fb-carve] {}", oc.detail);
        out.push_back(oc);
    }

    // Freeze the address table once, after every carve, so the free path is a
    // lock-free binary search from here on.
    Arena* ptrs[kMaxDevices];
    for (int i = 0; i < kMaxDevices; ++i) ptrs[i] = &self.arenas_[i];
    self.table_.freeze(ptrs, kMaxDevices);
    return out;
}

std::string FbCudaAllocator::name() { return "foxburrow"; }

}  // namespace fb
