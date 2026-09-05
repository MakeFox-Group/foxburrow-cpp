// residency.cpp — residency answered from the arena's slot table.

#include "foxburrow/residency.hpp"

#include <ATen/cuda/CUDAContext.h>

#include <c10/cuda/CUDAGuard.h>

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/planner_shadow.hpp"   // shadow reservation release

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <mutex>
#include <unordered_map>

namespace foxburrow {
namespace {

using Clock = std::chrono::steady_clock;

struct Record {
    ComponentTenancy e;
    Clock::time_point born  = Clock::now();
    Clock::time_point used  = Clock::now();
    std::uint32_t     pins  = 0;
    bool              live  = true;
    // A retirement is in flight: the hook has been handed out and is running
    // outside the lock. Without this two threads racing to evict the same
    // tenancy both run the unload hook, and the second runs it against a module
    // the first has already dropped.
    bool              retiring = false;
    // Unpins whose ROW pin has already dropped but whose ARENA pin is still
    // being released (unpin runs the arena call outside s.mu). forget()
    // declines while pins + unpinning > 0, so the row keeps vetoing the
    // eviction across that window WITHOUT splitting the pin accounting into
    // two lock acquisitions (re-audit of round-6: the two-acquisition form
    // let a racing over-unpin reach the arena twice).
    std::uint32_t     unpinning = 0;
};

struct DeviceState {
    mutable std::mutex                    mu;
    std::unordered_map<TenantId, Record>  rows;
    // Monotonic and never recycled. Reusing an id would let a stale pin from a
    // finished stage unpin a live one.
    TenantId                              next = 1;   // 0 is kNoTenant
};

DeviceState& state(int device) {
    static std::mutex mu;
    static std::unordered_map<int, std::unique_ptr<DeviceState>> map;
    std::lock_guard<std::mutex> lk(mu);
    auto& p = map[device];
    if (!p) p = std::make_unique<DeviceState>();
    return *p;
}

double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

}  // namespace

namespace {
std::atomic<EventBus*> g_bus{nullptr};
}  // namespace

void      set_residency_event_bus(EventBus* bus) { g_bus.store(bus, std::memory_order_release); }
EventBus* residency_event_bus() { return g_bus.load(std::memory_order_acquire); }

CardResidency& residency_of(int device) {
    static std::mutex mu;
    static std::unordered_map<int, std::unique_ptr<CardResidency>> map;
    std::lock_guard<std::mutex> lk(mu);
    auto& p = map[device];
    if (!p) p = std::make_unique<CardResidency>(device);
    return *p;
}

TenantId CardResidency::adopt(ComponentTenancy e) {
    if (e.label.empty()) return kNoTenant;
    // Derive the matching key once, here, so no caller can compose it
    // differently from the loader that named the slot.
    if (e.tenant.empty()) e.tenant = component_tenant(e.label, e.subkind);
    const std::string tenant = e.tenant;
    const bool policy_pin = e.pinned_by_policy;
    bool fresh = false;
    TenantId out = kNoTenant;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);

        // Re-registering the same TENANT replaces the row rather than adding a
        // second one: two rows for one set of bytes is exactly the duplicate
        // bookkeeping this file exists to remove. Keyed on tenant, not label --
        // an SDXL checkpoint has three components sharing one label, and
        // matching on the label collapsed them into a single row.
        //
        // A RETIRING row is NOT reusable, same as pin() refuses it. forget()
        // has already captured its unload closure and will erase the row when
        // the hook returns true -- adopting it here handed the caller a token
        // about to be erased, with the caller's pin refused (pin() declines
        // retiring rows and TenancyPins::adopt records nothing on refusal), so
        // the caller's freshly applied factors ran the whole stage unpinned
        // and untracked. Mint a fresh row instead; the retiring one keeps its
        // own token and forget() erases only that. If the hook DECLINES, the
        // old row comes back live beside the new one -- transient duplicate
        // accounting, warned about in forget(), resolved by the next eviction
        // pass -- which is the conservative direction: the card looks fuller
        // than it is, never emptier.
        for (auto& [t, r] : s.rows) {
            if (r.live && !r.retiring && r.e.tenant == e.tenant) {
                r.e    = std::move(e);
                r.used = Clock::now();
                return t;   // already counted; re-pinning here would leak a pin
            }
        }
        out   = s.next++;
        fresh = true;
        const std::uint32_t pins0 = policy_pin ? 1u : 0u;
        s.rows.emplace(out, Record{std::move(e), Clock::now(), Clock::now(), pins0, true});
    }
    // The policy pin has to reach the slot as well, or a config-pinned tagger is
    // protected from forget() and evictable by reclaim in the same breath.
    // Outside the row lock, for the ordering reason above pin().
    if (fresh && policy_pin) {
        if (auto* a = fb::FbCudaAllocator::instance().arena(device_))
            a->pin_tenant(tenant, /*policy=*/true);
    }
    return out;
}

std::size_t CardResidency::abandon_all() {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t dropped = 0;
    for (auto& [t, row] : s.rows) {
        if (!row.live) continue;
        // NO unload hook — it would enqueue onto a dead context. The module
        // handles the hook would have dropped are released by their owners'
        // own teardown; the bytes are gone with the carve either way.
        row.live = false;
        row.e.unload = nullptr;
        // A hook-less dead row's pins can never be honoured or released by
        // anyone; leaving them made is_pinned() answer true forever. This
        // makes a later unpin() short-circuit BEFORE its arena unpin. That is
        // correct only because main.cpp calls abandon_device immediately
        // before abandon_all and an abandoned arena is NEVER re-carved in
        // process (carve() refuses "arena already carved"): Arena::pin_tenant
        // and unpin_* still mutate the dead slot table (they gate on
        // carved(), not abandoned_), so a stranded slot pin is harmless only
        // by the arena's death. That ordering is a dependency of this line;
        // keep it.
        row.pins = 0;
        row.unpinning = 0;
        ++dropped;
    }
    if (dropped > 0)
        spdlog::error("[residency] dev={} ABANDONED {} row(s) hook-less — "
                      "their storage died with the context", device_, dropped);
    return dropped;
}

bool CardResidency::forget(TenantId t, std::size_t* freed_bytes) {
    if (freed_bytes) *freed_bytes = 0;   // every decline reports 0 freed
    std::function<bool()> unload;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.rows.find(t);
        if (it == s.rows.end() || !it->second.live) return false;
        if (it->second.pins > 0) return false;      // in use by a live stage
        if (it->second.unpinning > 0) return false; // arena pin still being released
        if (it->second.retiring) return false;      // another thread is on it
        unload = it->second.e.unload;
        // Claim it, do NOT erase it. Erasing first and asking afterwards was the
        // bug: it reported the bytes gone before the owner had agreed to let
        // them go, so a declining hook still lost its row.
        it->second.retiring = true;
    }

    // OUTSIDE the lock, and BEFORE the bytes can be reused: the hook drops the
    // owner's module, which is what actually releases the tensors pointing into
    // the slot. Running it after a refill would be a use-after-free.
    bool released = true;
    if (unload) {
        try { released = unload(); }
        catch (const std::exception& ex) {
            released = false;
            spdlog::error("[residency] dev={} unload hook threw: {}", device_, ex.what());
        } catch (...) {
            released = false;
            spdlog::error("[residency] dev={} unload hook threw (unknown)", device_);
        }
    }

    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    if (it == s.rows.end()) return released;
    it->second.retiring = false;
    // A DECLINE IS AUTHORITATIVE. The owner is saying someone is still
    // forwarding through this module, so its tensors still point into these
    // bytes. Retiring the row anyway hands the slot back to its band and lets
    // scratch land on top of a live UNet.
    if (!released) {
        // adopt() skips retiring rows and mints fresh ones, so a decline can
        // leave TWO live rows naming one tenant until the next eviction pass
        // retires this one. Say so -- a silent duplicate reads as double the
        // bytes with no explanation.
        for (const auto& [t2, r2] : s.rows)
            if (t2 != t && r2.live && r2.e.tenant == it->second.e.tenant) {
                spdlog::warn("[residency] dev={} '{}' declined retirement but "
                             "was superseded mid-hook; tokens {} and {} both "
                             "live until the old one is re-evicted",
                             device_, it->second.e.tenant,
                             static_cast<unsigned long long>(t),
                             static_cast<unsigned long long>(t2));
                break;
            }
        return false;
    }
    // RE-CHECK PINS before erasing. pin() now refuses retiring rows, so no pin
    // can land during the hook window and this should never fire -- but erasing
    // a pinned row is the exact failure that stranded a slot's pin count
    // forever (the pinner's unpin found no row and never reached the arena),
    // so the erase stays guarded rather than hopeful.
    if (it->second.pins > 0) {
        spdlog::warn("[residency] dev={} forget: token={} grew {} pin(s) during "
                     "the unload hook window; declining the erase",
                     device_, static_cast<unsigned long long>(t), it->second.pins);
        return false;
    }
    // Credited AT ERASE TIME: a successor registration may have zeroed this
    // row while the hook ran (set_bytes on a retiring row), and a snapshot
    // taken before forget() credited bytes that were re-billed elsewhere.
    if (freed_bytes) *freed_bytes = it->second.e.bytes;
    s.rows.erase(it);
    return true;
}

bool CardResidency::forget_label(const std::string& label) {
    TenantId t = kNoTenant;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        // EXACT match on the tenant, and nothing else.
        //
        // This used to accept a prefix relationship in either direction so that
        // a caller naming the bare checkpoint could reach a component row. That
        // made it ambiguous exactly where it had to be precise: three SDXL
        // components share one label, so forgetting "<ckpt>.unet" matched
        // whichever of the three the hash table happened to yield first, ran
        // that component's unload hook, and left the UNet's row standing.
        for (const auto& [tok, r] : s.rows) {
            if (!r.live) continue;
            if (r.e.tenant == label) { t = tok; break; }
        }
    }
    return t != kNoTenant && forget(t);
}

bool CardResidency::rename_tenant(const std::string& from, const std::string& to) {
    if (from.empty() || to.empty() || from == to) return false;
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    Record* hit = nullptr;
    for (auto& [t, r] : s.rows) {
        (void)t;
        if (!r.live) continue;
        if (r.e.tenant == to) {
            // A live row already answers to the target name. Renaming ours on
            // top would leave two rows for one set of bytes and adopt() picking
            // whichever the hash table yields first -- say so, loudly, because
            // it means a stale row survived a refill it should not have.
            spdlog::warn("[residency] dev={} rename '{}' -> '{}' collides with a "
                         "live row already named '{}'", device_, from, to, to);
        }
        if (r.e.tenant == from && hit == nullptr) hit = &r;
    }
    if (hit == nullptr) return false;
    hit->e.tenant = to;
    hit->used     = Clock::now();
    return true;
}

TenantId CardResidency::token_for_tenant(const std::string& tenant) const {
    if (tenant.empty()) return kNoTenant;
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    for (const auto& [t, r] : s.rows) {
        if (r.live && !r.retiring && r.e.tenant == tenant) return t;
    }
    return kNoTenant;
}

bool CardResidency::has_tenancy(const std::string& tenant) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (r.live && r.e.tenant == tenant) return true;
    }
    return false;
}

void CardResidency::touch(TenantId t) {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    if (it != s.rows.end()) it->second.used = Clock::now();
}

bool CardResidency::set_bytes(TenantId t, std::size_t bytes) {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    if (it == s.rows.end() || !it->second.live) return false;
    // A RETIRING row is about to be erased: forget() set the flag, dropped
    // this lock, and is running the unload hook. Resizing it "succeeds" and
    // lets the caller keep a token whose row vanishes moments later — the
    // freshly applied LoRA factors would then run the stage with no row and
    // no pin. Callers treat false as "this token is dead": the register
    // resize branch re-registers, the slot-drop branch drops the token, and
    // the zero-bytes-before-forget call ignores it because the forget that
    // follows reports the same fact.
    // A ZEROING resize LANDS even on a retiring row (the return stays false:
    // "this token is dead"). The retiring row's forget is about to run its
    // hook, which grants without clearing (stale generation, or slots
    // already zeroed), and retire_row_and_vacate_ then reports the row's
    // e.bytes as FREED to the reclaim ladder — bytes that are still on the
    // shared copy and re-billed by the successor row. Refusing the zero here
    // left that phantom credit open through the one door the retiring
    // refusal itself creates (round-7 audit, HIGH).
    // On a retiring row the WRITE LANDS and the return is still false ("this
    // token is dead"). forget() credits e.bytes at erase time, so the honest
    // figure for what this manager still bills must be on the row when the
    // in-flight forget erases it — zero from a hand-over, or the remaining
    // slot's bytes from a resize whose token the caller is about to drop.
    // Refusing the write left the pre-refusal figure to be credited as
    // freed (round-7/8 audits).
    if (it->second.retiring) {
        it->second.e.bytes = bytes;
        return false;
    }
    it->second.e.bytes = bytes;
    return true;
}

bool CardResidency::is_resident(TenantId t) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    if (it == s.rows.end() || !it->second.live) return false;

    // The row IS the evidence, and it is authoritative because it is retired at
    // the instant the bytes are taken: a refill calls forget_label BEFORE it
    // overwrites, which erases this row and runs its unload hook.
    //
    // This used to cross-check the arena's slot table, on the theory that a row
    // could outlive its bytes. It could -- but only because forget_label matched
    // by prefix and retired the wrong component's row. With the match exact
    // there is no such window, and the cross-check is worse than redundant: it
    // answers for SLOT-backed tenants only, so every band-backed component (the
    // VAE among them, which loads through load_into and never claims a slot)
    // reported evicted on every query and reloaded on every single job.
    return true;
}

bool CardResidency::is_resident_label(const std::string& tenant) const {
    // Takes a TENANT, which is what the arena's slot table is keyed by. Passing
    // a bare model name here answers false for every multi-component family:
    // no slot is ever occupied by "3wolfmondai", only by "3wolfmondai.unet".
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_)) {
        if (fb::FbCudaAllocator::use_slots()) return a->is_resident(tenant);
    }
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (r.live && r.e.tenant == tenant) return true;
    }
    return false;
}

bool CardResidency::has_live_row(const std::string& tenant) const {
    // ROWS ONLY, deliberately — no arena short-circuit. The slot-pin audit
    // asks this about a slot's own tenant name, and an arena-backed answer
    // is a tautology there (the slot IS occupied under that name; that is
    // how it became a candidate). Only the row table can say whether any
    // unpin path can still reach the slot.
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (r.live && r.e.tenant == tenant) return true;
    }
    return false;
}

std::size_t CardResidency::bytes_resident() const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t n = 0;
    for (const auto& [t, r] : s.rows) { (void)t; if (r.live) n += r.e.bytes; }
    return n;
}

std::size_t CardResidency::warm_model_bytes(const std::string& family,
                                            const std::string& label) const {
    // Bytes THIS job would actually pin, matched by the ONE label the
    // loaders mint for its whole stack (r-pw audit B2): a clean job's
    // components all register under the bare checkpoint label; a baked
    // job's UNet AND clips AND VAE all register under
    // baked_label(stem, sig) — the FNV hex spelling. There is no mixed
    // case: exact-match on the caller's resolved label is the whole rule,
    // and a caller that cannot resolve the label (bake stack unknown) must
    // credit nothing rather than guess.
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t n = 0;
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (!r.live) continue;
        if (r.e.family != family) continue;
        if (r.e.label != label) continue;
        n += r.e.bytes;
    }
    return n;
}

std::size_t CardResidency::policy_pinned_bytes(const std::string& family) const {
    // Weights held by CONFIGURATION (policy pins — the owner-ordered video
    // set, pinned taggers), not by any job's stage. They are immovable to
    // admission: room the ceiling must not promise. family empty = all.
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t n = 0;
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (!r.live || !r.e.pinned_by_policy) continue;
        if (!family.empty() && r.e.family != family) continue;
        n += r.e.bytes;
    }
    return n;
}

std::size_t CardResidency::resident_bytes_for(const std::string& family,
                                          const std::string& subkind) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t n = 0;
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (!r.live) continue;
        if (!family.empty()  && r.e.family  != family)  continue;
        if (!subkind.empty() && r.e.subkind != subkind) continue;
        n += r.e.bytes;
    }
    return n;
}

std::vector<ResidentComponent> CardResidency::snapshot() const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    const auto now = Clock::now();
    std::vector<ResidentComponent> out;
    out.reserve(s.rows.size());
    for (const auto& [t, r] : s.rows) {
        if (!r.live) continue;
        out.push_back(ResidentComponent{t, r.e.family, r.e.subkind, r.e.label,
                                        r.e.payload, r.e.tenant, r.e.bytes,
                                        secs(r.born, now), secs(r.used, now),
                                        r.pins > 0, r.e.pinned_by_policy});
    }
    std::sort(out.begin(), out.end(),
              [](const ResidentComponent& a, const ResidentComponent& b) {
                  return a.token < b.token;
              });
    return out;
}

std::vector<TenantId> CardResidency::tokens_for(const std::vector<std::string>& labels) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::vector<TenantId> out;
    for (const auto& want : labels) {
        for (const auto& [t, r] : s.rows) {
            if (r.live && r.e.label == want) { out.push_back(t); break; }
        }
    }
    return out;
}

// A pin has to reach the ARENA, not just this row. The row's count is what
// stops forget() retiring a tenancy mid-stage; the SLOT's count is what stops a
// refill or a reclaim overwriting the bytes underneath a running forward. Only
// arming the first left the second permanently at zero, so the guards in
// plan_fill and plan_reclaim read correctly and could never fire -- and the
// first caller to ask the arena for room mid-stage took the UNet out from under
// a live denoise. It rendered black.
//
// The arena call is made OUTSIDE the row lock. It takes the arena mutex, which
// the free path also takes; holding two locks in one order here and the reverse
// order there is how this deadlocks.
bool CardResidency::pin(TenantId t, std::uintptr_t* slot_base, bool policy) {
    std::string tenant;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.rows.find(t);
        if (it == s.rows.end()) return false;
        // A dead (abandoned) row protects nothing and is_pinned()/forget()
        // already treat it as gone; landing a pin here made pins>0 disagree
        // with every other view of the row (round-9 audit). The caller sees
        // "no pin landed", exactly as for an absent row.
        if (!it->second.live) return false;
        // A RETIRING row cannot be pinned. Its unload hook is already running
        // outside this lock, so a pin taken now protects nothing -- the module
        // is being dropped regardless -- and the pin itself is what got stuck:
        // forget() erased the row after the hook, the unpin found no row and
        // returned before reaching the arena, and the SLOT's count stayed up
        // forever. The caller sees the component non-resident on next use and
        // reloads, which is the honest outcome.
        if (it->second.retiring) {
            spdlog::debug("[residency] dev={} pin refused: token={} is retiring",
                          device_, static_cast<unsigned long long>(t));
            return false;
        }
        ++it->second.pins;
        it->second.used = Clock::now();
        tenant = it->second.e.tenant;
    }
    std::uintptr_t base = 0;
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_))
        base = a->pin_tenant(tenant, policy);
    if (slot_base) *slot_base = base;
    return true;
}

// Retirement is a THREE-STATE answer and callers need all three: absent (the
// row is gone -- reload), retiring (the hook is running -- wait, the answer is
// about to change), live (pinnable). Collapsing the last two into pin()'s
// single false is what made the pin-or-retry loop useless: it re-asked the same
// question three times inside one millisecond, before the hook it was racing
// could possibly have finished.
bool residency_row_alive(int device, std::uint64_t token) {
    if (device < 0 || token == 0) return false;
    return residency_of(device).is_resident(static_cast<TenantId>(token));
}

bool CardResidency::is_retiring(TenantId t) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    return it != s.rows.end() && it->second.retiring;
}

void CardResidency::unpin(TenantId t, std::uintptr_t slot_base, bool policy) {
    std::string tenant;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.rows.find(t);
        if (it == s.rows.end()) {
            // Should be unreachable now: forget() declines pinned rows and
            // pin() refuses retiring ones, so a pinner's row cannot vanish
            // under it. If this fires, an arena-side pin has just been
            // orphaned -- the slot underneath will refuse eviction forever.
            spdlog::warn("[residency] dev={} unpin: token={} has NO ROW; an "
                         "arena pin may be stranded",
                         device_, static_cast<unsigned long long>(t));
            return;
        }
        // pins==0 with a live row is the balanced remainder of a pin that
        // pin() refused (retiring at the time): the arena was never pinned, so
        // it must not be unpinned either.
        if (it->second.pins == 0) return;
        // The row pin drops HERE, exactly once per matched unpin (a racing
        // over-unpin sees 0 and returns before touching the arena), and
        // `unpinning` keeps forget() declining until the arena pin below is
        // released too. Without that veto (round-6 audit) a peer's reclaim
        // could name this tenant in the window, forget() granted, the unload
        // hook dropped the module, and WeightSlot::release() refused on the
        // arena pin we had not yet dropped — an occupied, row-less,
        // module-less slot that plan_fill refuses to reuse for the same
        // tenant (double footprint on reload) and is_resident calls warm.
        tenant = it->second.e.tenant;   // the one allocation, BEFORE the counters move
        --it->second.pins;
        ++it->second.unpinning;
    }
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_)) {
        // SLOT IDENTITY, captured when the pin landed. The row's name at
        // release time is NOT the name the pin resolved: the bake renames it
        // mid-stage, and on a card holding a stale same-layout copy the two
        // names address different slots. base == 0 means no slot answered at
        // pin time (band pin), which is name-keyed and correctly so.
        if (slot_base != 0) a->unpin_slot_at(slot_base, policy);
        else                a->unpin_tenant(tenant, policy);
    }
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.rows.find(t);
        // The row cannot have retired meanwhile (`unpinning` vetoed it), but
        // abandon_all zeroes the counter, so the decrement stays guarded.
        if (it != s.rows.end() && it->second.unpinning > 0) --it->second.unpinning;
    }
}

std::string CardResidency::tenant_name(TenantId t) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    if (it == s.rows.end()) return std::string();
    return it->second.e.tenant;
}

std::size_t CardResidency::tenant_bytes(TenantId t) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    if (it == s.rows.end()) return 0;
    return it->second.e.bytes;
}

std::uint64_t CardResidency::tenant_generation(TenantId t) const {
    std::string tenant;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.rows.find(t);
        if (it == s.rows.end()) return 0;
        tenant = it->second.e.tenant;
    }
    // The generation is the ARENA's own counter now: the shadow ledger (and
    // its lossy mirror, whose led==0/led==1 special cases this block used to
    // document at length) is deleted with the VMM re-base. WeightSlot's gen
    // bumps on every begin_fill and rename, which is exactly what the
    // replaced-weights guard needs.
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_))
        return a->tenant_generation(tenant);
    return 0;
}

bool CardResidency::is_pinned(TenantId t) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.rows.find(t);
    // A dead (abandoned) row can never be honoured: reporting its stale pins
    // as live made forget_lora_victim_'s pre-check restore a token onto a
    // row that will never be reachable, and any_component_pinned() stick
    // true so the shed loop skipped the pipeline.
    return it != s.rows.end() && it->second.live && it->second.pins > 0;
}

std::vector<TenantId> CardResidency::pinned_tokens() const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::vector<TenantId> out;
    for (const auto& [t, r] : s.rows) if (r.live && r.pins > 0) out.push_back(t);
    return out;
}

// estimate_eviction is GONE. Its last caller (BlockPrefetcher's depth chooser)
// now asks the arena directly -- can_ever_fit for the structural half,
// would_need for the byte cost -- and by the end this function had decayed to
// `available_bytes() >= want` with reload_bytes never set at all, so the one
// field the caller multiplied into its cost model was always zero.

std::size_t CardResidency::available_bytes() const {
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_))
        return a->admissible_bytes();
    return 0;
}

std::size_t CardResidency::max_available_bytes() const {
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_))
        return a->max_admissible_bytes();
    return 0;
}

bool CardResidency::can_ever_fit(std::size_t bytes) const {
    auto* a = fb::FbCudaAllocator::instance().arena(device_);
    // No arena means we are not the allocator on this card and cannot make the
    // promise either way. Answering "yes" would let a job onto a card nothing
    // is managing; answering "no" would strand cards during migration. Report
    // feasible and let the allocation path fail honestly if it must.
    if (a == nullptr) return true;
    return a->can_fit(bytes).fits_ever;
}

namespace {
// Deduplicated by token: a stage may pin the same tenant through more than one
// guard (ensure_vram_for_stage, then a component owner deeper in), and counting
// it twice would inflate the very number this exists to make honest. Linear
// scan because the set is a handful of entries -- an SDXL denoise pins one.
struct StageAttrib {
    std::vector<TenantId>  toks;
    std::vector<std::size_t> bytes;
};
thread_local StageAttrib t_attrib;
}  // namespace

void stage_attrib_reset() noexcept {
    t_attrib.toks.clear();
    t_attrib.bytes.clear();
}

void stage_attrib_note(TenantId t, std::size_t bytes) noexcept {
    if (t == kNoTenant || bytes == 0) return;
    for (std::size_t i = 0; i < t_attrib.toks.size(); ++i)
        if (t_attrib.toks[i] == t) { t_attrib.bytes[i] = std::max(t_attrib.bytes[i], bytes); return; }
    t_attrib.toks.push_back(t);
    t_attrib.bytes.push_back(bytes);
}

std::size_t stage_attrib_bytes() noexcept {
    std::size_t n = 0;
    for (const std::size_t b : t_attrib.bytes) n += b;
    return n;
}

TenancyPins::TenancyPins(int device, const std::vector<TenantId>& tenants)
    : device_(device) {
    auto& r = residency_of(device);
    held_.reserve(tenants.size());
    for (const TenantId t : tenants) {
        if (t == kNoTenant) continue;
        // Record ONLY a pin that LANDED. Recording first and pinning after is
        // how the old version came to release pins it never took when a throw
        // unwound it partway through the set -- and recording a pin that
        // no-opped (stale token whose row was already evicted, a normal thing
        // for ensure_vram_for_stage to hand in) made release() "unpin" a pin
        // that was never taken.
        std::uintptr_t base = 0;
        if (!r.pin(t, &base)) continue;
        held_.push_back(t);
        // SNAPSHOT THE OCCUPANCY GENERATION. Compared at release; a change
        // proves the slot's bytes were replaced while this guard held a pin on
        // them, which is the failure that reads as healthy inputs and a nan
        // output. See the check in release().
        gens_.push_back(r.tenant_generation(t));
        names_.push_back(r.tenant_name(t));
        bases_.push_back(base);
        // Read the size HERE, under the pin that just landed. At stage end the
        // pin is gone and the row may name a different model.
        stage_attrib_note(t, r.tenant_bytes(t));
    }
}

void TenancyPins::adopt(int device, TenantId t) {
    if (t == kNoTenant || device < 0) return;
    if (device_ >= 0 && device_ != device) {
        throw std::logic_error(
            "TenancyPins::adopt: tenant on device " + std::to_string(device) +
            " handed to a guard holding device " + std::to_string(device_));
    }
    auto& r = residency_of(device);
    std::uintptr_t base = 0;
    if (!r.pin(t, &base)) return;  // stale or retiring: no pin landed, record nothing
    device_ = device;
    held_.push_back(t);
    // Keep gens_ index-aligned with held_, exactly as the constructor does.
    // Skipping it here left every adopted tenant outside the refill check --
    // and the LoRA case this method exists for is precisely the tenant whose
    // bytes get rewritten mid-stage.
    gens_.push_back(r.tenant_generation(t));
    names_.push_back(r.tenant_name(t));
    bases_.push_back(base);
    stage_attrib_note(t, r.tenant_bytes(t));
}

TenancyPins::~TenancyPins() { release(); }

void TenancyPins::release() noexcept {
    // A PIN MUST OUTLIVE THE GPU WORK THAT USED THE PINNED BYTES.
    //
    // It did not, and that is the NaN. Slot bytes carry NO stream tracking at
    // all — Arena::record_use deliberately skips slot interiors because "the
    // slot's whole span is reclaimed at once, under a pin that already forbids
    // doing so mid-use". So slot safety rests entirely on this pin. But the
    // pin is CPU-scoped: TenancyPins lives inside Stage::run, while the lane's
    // stream is only drained afterwards, in the runner's TraceBracket
    // destructor. Between those two points the slot is unpinned and this lane's
    // kernels are still reading the weights.
    //
    // A peer lane evicting in that window reuses the span, and the next stage's
    // first allocations land on memory still in flight. That is why every
    // observed failure is step 0 — the first forward after the UNet handle is
    // acquired — in both the base and hires passes, why it recovers on an
    // immediate retry, and why it happens with the fp8 layers fully frozen on
    // sane scales as readily as while they calibrate.
    //
    // THIS LANE'S STREAM ONLY. Not the device, not a lock, not a barrier: other
    // lanes own other streams and are none of our business, exactly as the
    // runner's own boundary sync argues. Lanes stay fully parallel and no
    // weights are duplicated. The cost is near zero because the runner performs
    // this very sync moments later at the stage boundary; this just puts it on
    // the correct side of the unpin.
    if (device_ >= 0 && !held_.empty()) {
        try {
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(device_));
            at::cuda::getCurrentCUDAStream(device_).synchronize();
        } catch (...) {
            // A failed sync must not leak the pins; fall through and unpin.
        }
    }
    // The shadow reservation releases even when no pins were held — a stage
    // can legitimately reserve room while pinning nothing yet resident.
    if (shadow_res_ != 0) {
        planner_shadow_release(shadow_res_dev_, shadow_res_);
        shadow_res_     = 0;
        shadow_res_dev_ = -1;
    }
    if (device_ < 0 || held_.empty()) {
        held_.clear(); gens_.clear(); names_.clear(); bases_.clear();
        return;
    }
    auto& r = residency_of(device_);
    for (std::size_t i = 0; i < held_.size(); ++i) {
        const TenantId t = held_[i];
        // THE CHECK. A pin is supposed to make refill impossible, so a
        // generation that moved while we held one is not a performance note --
        // it is proof that a live stage read bytes belonging to something else,
        // and it is the difference between "the output was nan" and knowing WHY.
        //
        // Reported per tenant, with both generations, so the refill line that
        // did it can be found: [fb-slot] logs lane, key and gen on every refill.
        if (i < gens_.size()) {
            const std::uint64_t before = gens_[i];
            const std::uint64_t now    = r.tenant_generation(t);
            // The token is stable under a pin -- tokens are never reused and
            // forget() refuses a pinned row -- but its NAME is not: the in-place
            // LoRA bake renames the slot and row mid-stage. Generation resolves
            // by name, and until the shadow Ledger followed that rename the two
            // reads here hit two different tenants' counters and this line
            // reported "1806 -> 1" refills that never happened (a real refill
            // only ever bumps UP). The name is carried so a report names the
            // model, and says so when the rename happened under the pin.
            const std::string& was = i < names_.size() ? names_[i] : std::string();
            const std::string is_now = r.tenant_name(t);
            const bool renamed = !was.empty() && !is_now.empty() && was != is_now;
            // A RENAME IS NOT A REFILL, and separating them is what keeps this
            // guard worth reading.
            //
            // WeightSlot::rename() stamps a fresh generation (outside a
            // fill/release, a rename is the ONLY thing that moves it),
            // while the Ledger deliberately keeps the generation across a
            // rename because the BYTES kept their tenant. Now that the read
            // takes the higher of the two, the in-place LoRA bake — which
            // renames the slot mid-stage by design — would raise `now` and trip
            // this line every time. That is exactly the false positive the
            // "1806 -> 1" note above records someone else chasing.
            //
            // So a moved generation ACCOMPANIED BY a name change is the known
            // benign path and is reported as the label change it is; a moved
            // generation under an UNCHANGED name is the real thing.
            if (before != 0 && now != 0 && before != now && renamed) {
                spdlog::info("[fb-slot] dev={} tenant '{}' was renamed to '{}' "
                             "under a live pin (generation {} -> {}) — the "
                             "in-place bake path, not a refill.",
                             device_, was, is_now, before, now);
            } else if (before != 0 && now != 0 && before != now) {
                const std::string is = is_now;
                spdlog::error("[fb-slot] dev={} PINNED TENANT WAS REFILLED UNDER A "
                              "LIVE STAGE — token={} tenant='{}'{} generation {} -> {}. "
                              "The stage that held this pin read another model's "
                              "weights; its output is not trustworthy.",
                              device_, static_cast<unsigned long long>(t),
                              was.empty() ? is : was,
                              (!was.empty() && !is.empty() && was != is)
                                  ? " (renamed to '" + is + "' under the pin)" : "",
                              before, now);
            }
            // AND THE CASE THE CONDITION ABOVE THROWS AWAY.
            //
            // `now == 0` does not mean "nothing happened" -- it means the
            // tenant resolves to NO SLOT AT ALL, i.e. it was evicted outright
            // while this guard held a pin on it. That is strictly worse than a
            // refill (the bytes are not another model's, they are gone), and
            // requiring now != 0 above excluded it from the only detector that
            // watches for it. forget() is documented to refuse a pinned row, so
            // this is unreachable by design: if it ever prints, the design is
            // wrong somewhere, and that is exactly what makes it worth printing.
            if (before != 0 && now == 0) {
                spdlog::error("[fb-slot] dev={} PINNED TENANT VANISHED UNDER A "
                              "LIVE STAGE — token={} tenant='{}' had generation "
                              "{} and now resolves to no slot. A pinned row was "
                              "evicted; any stage holding it read freed bytes.",
                              device_, static_cast<unsigned long long>(t),
                              was.empty() ? r.tenant_name(t) : was, before);
            }
        }
        // Release BY SLOT BASE — the identity captured when the pin landed.
        // The rename this very function just classified as benign is exactly
        // what makes the name unreliable here.
        r.unpin(t, i < bases_.size() ? bases_[i] : 0);
    }
    held_.clear();
    gens_.clear();
    names_.clear();
    bases_.clear();
}

}  // namespace foxburrow
