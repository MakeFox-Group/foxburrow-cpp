// ledger.hpp — the Ledger core: one accounting brain per memory domain.
//
// This is the policy half of the allocator redesign (docs/redesign/
// BURROW_ENGINE_PLAN.md §5.1). It is deliberately CUDA-free: the domain is an
// abstract [0, capacity) byte range, events are opaque tokens resolved by the
// binding layer, and nothing in here touches a driver. That is what makes the
// core unit-testable on the host (tools/ledger_check.cpp) and reusable across
// domains — a card's VRAM carve, host anonymous RAM, host-pinned pages — which
// all share the same disease and get the same cure.
//
// What the core guarantees, and the current arena could not:
//
//   - TOTAL KNOWLEDGE. Every byte of the domain is in exactly one extent, and
//     every extent carries its tag {tenant, lane, stream, lifetime}. audit()
//     proves the partition invariant on demand.
//   - CONTIGUITY IS FIRST-CLASS. free_total() and free_contiguous() are
//     different questions with different answers. Every admission decision the
//     Planner makes uses the contiguous form; the sum-vs-contiguous confusion
//     (1,400 MiB "free" refusing a 1,153 MiB tile, D3) cannot be re-created
//     against this interface.
//   - PENDING FREES ARE VISIBLE STATE. A free parked behind a stream event is
//     not gone and not free — it is claimable_after(event), queryable, and the
//     caller may price a bounded wait against an eviction. settle_pending()'s
//     structural zero (D5) has nothing to attach to here.
//   - EVICTION RETURNS PROOF. retire_tenant() reports exactly how many bytes
//     became free NOW and how many are parked behind which events. Reclaim
//     arithmetic is over proofs, not estimates; the dead-progress-guard class
//     (D1) has no estimate to rot.
//   - PINS HAVE ONE AUTHORITY AND AN AUDIT TRAIL. Pins key on TenantId — an
//     identity that renames cannot invalidate (the D62 class dies by
//     construction) — and every pin records its owner, so a leaked pin names
//     its leaker.
//
// Locking: the core is externally synchronized. The binding layer holds one
// mutex per domain in shadow mode; the per-lane transient heaps that make the
// hot path lock-free are §5.5 policy layered on top, not core concern.

#pragma once

#include "foxburrow/alloc_owner.hpp"   // dependency-free, like this header

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow::ledger {

using Offset     = std::uint64_t;   // byte offset into the domain
using Bytes      = std::uint64_t;
using TenantId   = std::uint32_t;   // 0 = no tenant
using EventToken = std::uint64_t;   // opaque, minted by the binding; 0 = none
using Generation = std::uint64_t;

inline constexpr TenantId kNoTenant = 0;

// Lifetime class of an allocation. Policy (placement preferences, boundary
// behaviour) keys off this later; the core only records it.
enum class Lifetime : std::uint8_t {
    Transient,   // dies within a stage
    Stage,       // dies at stage boundary
    Weights,     // lives until evicted
    Workspace,   // library workspace grants (cuBLAS/cuDNN), owner-pinned
    Foreign,     // the fenced reserve: context, NVENC — never allocatable
};

struct Tag {
    TenantId      tenant   = kNoTenant;
    std::int16_t  lane     = -1;
    std::uint64_t stream   = 0;
    Lifetime      lifetime = Lifetime::Transient;
};

struct Extent {
    Offset off = 0;
    Bytes  len = 0;
};

// The eviction/claim proof. `now` is immediately free; each entry of `after`
// is bytes that become free once its event resolves. Proofs compose: the
// caller sums what it is willing to wait for.
struct Proof {
    Bytes                                        now = 0;
    std::vector<std::pair<EventToken, Bytes>>    after;
    [[nodiscard]] Bytes total() const noexcept {
        Bytes t = now;
        for (const auto& [e, b] : after) t += b;
        return t;
    }
};

// One row of occupancy() — the full tagged map that replaces slot_report /
// fb-trace spelunking.
struct OccRow {
    Offset  off;
    Bytes   len;
    enum class State : std::uint8_t { Free, Live, Parked } state;
    Tag     tag;          // valid when state != Free
    EventToken event;     // valid when state == Parked
};

class Ledger {
public:
    // A domain is [0, capacity). Alignment is the allocation granularity;
    // every returned extent offset is a multiple of it.
    explicit Ledger(Bytes capacity, Bytes alignment = 512);

    Ledger(const Ledger&)            = delete;
    Ledger& operator=(const Ledger&) = delete;

    // ---- tenants ---------------------------------------------------------
    [[nodiscard]] TenantId create_tenant(std::string name);
    // Renaming is a LABEL change only. Pins, extents and generation key on the
    // id and do not move — this is the property the old arena lacked (D62).
    bool rename_tenant(TenantId t, std::string name);
    [[nodiscard]] std::optional<std::string> tenant_name(TenantId t) const;
    [[nodiscard]] Bytes tenant_bytes(TenantId t) const;

    // Owner OBJECT pointer (Tracer→Ledger step a; the owner directive's
    // "point at the REAL THING"). The name string above is the fallback;
    // diagnostics that can lock this read the live object instead. Weak on
    // purpose: an expired owner with live extents is itself a leak finding
    // (the map prints it as such), never a dangling dereference.
    void set_tenant_owner(TenantId t, std::weak_ptr<const fb::AllocOwner> o);
    [[nodiscard]] std::weak_ptr<const fb::AllocOwner> tenant_owner(TenantId t) const;

    // The occupancy generation: bumped by mark_refilled(), compared by stage
    // guards to prove the bytes they pinned were not replaced under them.
    [[nodiscard]] Generation generation(TenantId t) const;
    void mark_refilled(TenantId t);

    // ---- pins (single authority, owner-audited) --------------------------
    // A pinned tenant refuses retire. Owners are audited: unpin by an owner
    // that holds no pin is refused and reported, so a leak names its leaker.
    bool pin(TenantId t, const std::string& owner);
    bool unpin(TenantId t, const std::string& owner);
    [[nodiscard]] bool pinned(TenantId t) const;
    // {owner, count} rows for diagnostics; empty when unpinned.
    [[nodiscard]] std::vector<std::pair<std::string, std::uint32_t>>
    pin_owners(TenantId t) const;

    // ---- allocation ------------------------------------------------------
    // Best-fit over free extents. nullopt = no contiguous run fits, which the
    // caller distinguishes from over-capacity via free_total()/claimable().
    [[nodiscard]] std::optional<Extent> alloc(Bytes bytes, const Tag& tag);

    // P6 step a: WHERE alloc() would place `bytes` right now, without
    // mutating anything — the placement-parity probe the shadow uses to
    // measure where the Ledger's own choice agrees with the arena's before
    // any authority moves. Same best-fit arithmetic as alloc by definition.
    [[nodiscard]] std::optional<Offset> peek_alloc(Bytes bytes) const;

    // Direction-aware form (P6 §5.2 placement, first slice): the arena's
    // core policy is weights ascend from the low edge, transients descend
    // from the high edge — contiguity survives in the untouched middle.
    // low=true answers the lowest-offset free run that fits; low=false the
    // highest placement inside the highest free run. O(free extents) — a
    // sampled probe, not a hot-path allocator (that lands with authority).
    [[nodiscard]] std::optional<Offset>
    peek_alloc_directional(Bytes bytes, bool low) const;

    // Window-restricted form: placement confined to [lo, hi) — the caller's
    // band model. Free extents straddling the window edge contribute only
    // their overlap. Same directional rule inside the window.
    [[nodiscard]] std::optional<Offset>
    peek_alloc_window(Bytes bytes, Offset lo, Offset hi, bool low) const;

    // Claim a SPECIFIC range. This is the shadow/adoption primitive: when the
    // Ledger mirrors an allocator that chose the placement (P1 shadow mode),
    // or adopts a pre-existing layout, the position is a fact to record, not
    // a choice to make. Fails if any part of [off, off+len) is not Free —
    // which in shadow mode is precisely the double-serve divergence worth an
    // alarm. Offsets/lengths are taken as-is (no alignment rounding): the
    // mirrored allocator's arithmetic is the ground truth being checked.
    [[nodiscard]] std::optional<Extent> claim(Offset off, Bytes len, const Tag& tag);

    // Immediate free: the bytes are reusable now (same-stream discipline is
    // the binding's business). Coalesces with free neighbours.
    bool free(const Extent& e);

    // Cross-stream free: parked behind `ev` until settle(ev). Parked bytes
    // are neither free nor live — they are claimable_after.
    bool park_free(const Extent& e, EventToken ev);

    // The binding calls this when an event resolves; every extent parked on
    // it becomes free (and coalesces). Returns bytes released.
    Bytes settle(EventToken ev);

    // ---- eviction --------------------------------------------------------
    // Retire a tenant: all its live extents are freed (ev == 0) or parked on
    // `ev`. Refused (nullopt) while pinned — the caller sees WHO holds it via
    // pin_owners(). Unload hooks live in the binding layer, which runs them
    // BEFORE calling this; the core only moves bytes and bumps state.
    std::optional<Proof> retire_tenant(TenantId t, EventToken ev = 0);

    // ---- queries (no driver calls, O(log n) or a bounded walk) -----------
    [[nodiscard]] Bytes capacity() const noexcept { return capacity_; }
    [[nodiscard]] Bytes free_total() const noexcept { return free_total_; }
    [[nodiscard]] Bytes free_contiguous() const;           // largest free run
    [[nodiscard]] bool  can_fit(Bytes bytes) const;        // contiguous form
    // What could serve `bytes`: free now, plus parked extents in event order.
    // Does NOT consider eviction — that is the market's job (§5.3, P3).
    [[nodiscard]] Proof claimable(Bytes bytes) const;
    [[nodiscard]] std::vector<OccRow> occupancy() const;
    // Non-free extents overlapping [off, off+len). The shadow uses this to
    // resolve a claim collision: who exactly is in the way, and with what tag.
    [[nodiscard]] std::vector<OccRow> live_in(Offset off, Bytes len) const;

    // ---- the market (P3 §5.3) --------------------------------------------
    // Price a reclaim: the cheapest tenant set whose LIVE bytes cover
    // `bytes`. Price = Σ(tenant bytes × heat) — bytes are the reload cost
    // proxy (every evicted byte is re-bought over the link) and `heat` is
    // the caller-supplied demand weight per tenant (measured request rate /
    // recency; 1.0 when unknown). Pinned tenants are never candidates.
    // Returns the chosen set with its total price and coverage; empty set =
    // structurally impossible (candidates cannot cover the ask).
    struct EvictionQuote {
        std::vector<TenantId> tenants;
        double                price = 0.0;   // Σ bytes×heat of the set
        Bytes                 covers = 0;    // live bytes the set releases
    };
    [[nodiscard]] EvictionQuote price_eviction(
        Bytes bytes,
        const std::unordered_map<TenantId, double>& heat = {}) const;

    // ---- self-check ------------------------------------------------------
    // Verifies the partition invariant (extents tile [0, capacity) exactly),
    // the free index, free_total_, per-tenant byte sums, and full coalescing
    // (no two adjacent Free extents). Returns problems; empty = healthy.
    [[nodiscard]] std::vector<std::string> audit() const;

private:
    enum class State : std::uint8_t { Free, Live, Parked };

    struct Record {
        Bytes      len   = 0;
        State      state = State::Free;
        Tag        tag{};
        EventToken event = 0;
    };

    struct TenantRow {
        std::string                                   name;
        std::weak_ptr<const fb::AllocOwner>           owner;
        Bytes                                         bytes = 0;
        Generation                                    gen   = 1;
        std::unordered_map<std::string, std::uint32_t> pins;
        std::uint32_t                                 pin_total = 0;
        std::set<Offset>                              extents;   // live only
    };

    void index_free(Offset off, Bytes len);
    void unindex_free(Offset off, Bytes len);
    // Mark [off] free and merge with free neighbours. Record must exist.
    void release_and_coalesce(Offset off);
    void detach_from_tenant(Offset off, const Record& r);

    Bytes capacity_;
    Bytes align_;
    Bytes free_total_ = 0;

    std::map<Offset, Record>                       extents_;
    // Free extents by (len, off) for best-fit.
    std::set<std::pair<Bytes, Offset>>             free_by_size_;
    std::unordered_map<EventToken, std::set<Offset>> parked_;
    std::unordered_map<TenantId, TenantRow>        tenants_;
    TenantId                                       next_tenant_ = 1;
};

}  // namespace foxburrow::ledger
