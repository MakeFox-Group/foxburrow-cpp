// residency.cpp — residency answered from the arena's slot table.

#include "foxburrow/residency.hpp"

#include <ATen/cuda/CUDAContext.h>

#include <c10/cuda/CUDAGuard.h>

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/shared_module_guard.hpp"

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
    std::vector<fb::VmmSpace::SharedAllocation> allocations{};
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
    // Snapshot the actual live allocation IDs before the residency lock. Old
    // pending frees lost sharing eligibility when their final tensor died.
    auto* arena = fb::FbCudaAllocator::instance().arena(device_);
    auto allocations = arena ? arena->resource_allocations(tenant)
                             : std::vector<fb::VmmSpace::SharedAllocation>{};
    // ONE COPY. A tenant can own two live copies at once -- its slot and a
    // band-path load from a refused slot commit, the older still held by a
    // lane's module. Every span carries the tenant name, so the snapshot
    // held both, and a stage retaining this component was credited it twice:
    // glucose 2026-09-23 02:43-02:56, shared=469 MiB for a 235 MiB CLIP-L,
    // the CLIP-G load then overran the plan and every waiIllustrious text
    // encode on cuda:0 failed. Keep the newest spans (ids are monotonic, a
    // copy is minted during its own load) up to this component's bytes.
    if (e.bytes && allocations.size() > 1) {
        std::sort(allocations.begin(), allocations.end(),
                  [](const auto& a, const auto& b) { return a.id > b.id; });
        std::size_t kept = 0, covered = 0;
        while (kept < allocations.size() && covered < e.bytes)
            covered += allocations[kept++].bytes;
        allocations.resize(kept);
    }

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
                // The row's pins are already counted, its policy pin with them: the flag stays the row's (the
                // new registration's value would claim a pin the row does not hold, or drop one it does).
                // A policy pin still owed is landed by the loader's re-check (pin_policy_once).
                const bool policy_held = r.e.pinned_by_policy;
                r.e    = std::move(e);
                r.e.pinned_by_policy = policy_held;
                r.allocations = std::move(allocations);
                r.used = Clock::now();
                return t;   // already counted; re-pinning here would leak a pin
            }
        }
        out   = s.next++;
        fresh = true;
        const std::uint32_t pins0 = policy_pin ? 1u : 0u;
        s.rows.emplace(out, Record{std::move(e), std::move(allocations), Clock::now(), Clock::now(), pins0, true});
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

std::vector<fb::VmmSpace::SharedAllocation> CardResidency::allocation_refs(TenantId token, const ComponentPayloadHash& payload) const {
    DeviceState& s = state(device_);
    std::lock_guard lock(s.mu);
    const auto found = s.rows.find(token);
    if (found == s.rows.end() || !found->second.live || found->second.retiring ||
        found->second.e.payload != payload) return {};
    return found->second.allocations;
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

std::size_t CardResidency::resident_bytes_for(ModelSubkind kind, const std::string& label) const {
    DeviceState& s = state(device_);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t n = 0;
    for (const auto& [t, r] : s.rows) {
        (void)t;
        if (!r.live || r.e.kind != kind) continue;
        if (!label.empty() && r.e.label != label) continue;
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
                                        r.pins > 0, r.e.pinned_by_policy, r.e.copy_lane, r.e.kind});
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
        tenant = it->second.e.tenant;
        ++it->second.pins;
        it->second.used = Clock::now();
    }
    std::uintptr_t base = 0;
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_))
        base = a->pin_tenant(tenant, policy);
    if (slot_base) *slot_base = base;
    return true;
}

bool CardResidency::pin_policy_once(TenantId t) {
    std::string tenant;
    {
        DeviceState& s = state(device_);
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.rows.find(t);
        if (it == s.rows.end() || !it->second.live || it->second.retiring) return false;
        // ONE POLICY PIN PER ROW: configuration pins a (kind, label) from two places (the card's pin_policy over
        // the rows already registered, the loader's re-check after registering one), and a second count would
        // outlive the one unpin that releases it.
        if (it->second.e.pinned_by_policy) return true;
        it->second.e.pinned_by_policy = true;
        tenant = it->second.e.tenant;
        ++it->second.pins;
        it->second.used = Clock::now();
    }
    if (auto* a = fb::FbCudaAllocator::instance().arena(device_)) (void)a->pin_tenant(tenant, /*policy=*/true);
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
        if (policy) {
            // (the policy pin is one per row: pin_policy_once)
            if (!it->second.e.pinned_by_policy) return;
            it->second.e.pinned_by_policy = false;
        }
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
    held_.reserve(tenants.size());
    try {
        for (const auto t : tenants) adopt(device, t);
    } catch (...) {
        release();
        throw;
    }
}

void TenancyPins::adopt(int device, TenantId t) {
    if (t == kNoTenant || device < 0) return;
    if (device_ >= 0 && device_ != device)
        throw std::logic_error("TenancyPins cannot hold tenants from different devices");
    const auto stream = c10::cuda::getCurrentCUDAStream(device);
    if (std::find(streams_.begin(), streams_.end(), stream) == streams_.end())
        streams_.push_back(stream);
    auto& r = residency_of(device);
    // Allocate bookkeeping before taking the pin; publishing a Held record
    // after pinning is a nonthrowing move into already reserved storage.
    held_.reserve(held_.size() + 1);
    Held held{t, 0, 0, r.tenant_name(t)};
    if (!r.pin(t, &held.base)) return;
    device_ = device;
    held_.push_back(std::move(held));
    held_.back().generation = r.tenant_generation(t);
    stage_attrib_note(t, r.tenant_bytes(t));
}

TenancyPins::~TenancyPins() { release(); }

void TenancyPins::release() noexcept {
    if (device_ >= 0 && !held_.empty()) {
        try {
            for (const auto& stream : streams_) stream.synchronize();
        } catch (...) {
            // Completion is unknown. The residency and arena pins remain
            // owned by the failed device until hook-free abandonment. Neither
            // a destructor nor a failed synchronization permits their reuse.
            poison_device(device_);
            if (auto* arena = fb::FbCudaAllocator::instance().arena(device_))
                arena->mark_completion_failed();
            try {
                spdlog::error("[residency] dev={} stream completion failed; retaining {} pins and stage reservation until device abandonment",
                              device_, held_.size());
                if (Gpus::initialised())
                    Gpus::instance().card(device_).go_offline(
                        "pinned model stream completion failed", false, false);
            } catch (...) {}
            held_.clear();
            streams_.clear();
            device_ = -1;
            return;
        }
    }
    // A bookkeeping failure must also keep the remaining pins owned. Report
    // it instead of terminating while unwinding another stage failure.
    try {
        for (const auto& held : held_) {
            auto& r = residency_of(device_);
            const auto now = r.tenant_generation(held.token);
            const auto name = r.tenant_name(held.token);
            const bool renamed = !held.name.empty() && !name.empty() && name != held.name;
            if (held.generation != 0 && now != held.generation && !renamed)
                spdlog::error("[fb-slot] dev={} pinned tenant '{}' changed or vanished: token={} generation {} -> {}",
                              device_, held.name, held.token, held.generation, now);
            r.unpin(held.token, held.base);
        }
    } catch (...) {
        try { spdlog::error("[residency] dev={} pin release bookkeeping failed", device_); }
        catch (...) {}
    }
    held_.clear();
    streams_.clear();
    device_ = -1;
}

}  // namespace foxburrow
