#pragma once
// component_registry.hpp — design [switch-cost-residency] §7.1.2 / §7.8.1.
//
// The content-hash-keyed component residency index that sits ALONGSIDE the per-device VRAMRegistry
// (NOT replacing it — VRAMRegistry stays the honest-floor byte ledger). Maps:
//   payload_hash -> resident copies across devices   ("is this exact component resident anywhere")
//   logical_id   -> set of payload_hashes            (affinity / warmth set, §3822 logical != residency)
// and owns the refcount + tier + residency_epoch per component. The reuse-CAS-at-bind lives here.
//
// SCOPE vs the full design: this is the residency-index CORE built on the EXISTING component_id types
// (ComponentPayloadHash + string LogicalId + EvictTier). The design's MaterializationF-based in-place
// reuse basis, a component_id-supplied ResidentRef, the two-phase shadow->fence publish, and binding to
// the live VRAMRegistry::Token (here an opaque uint64) require extending component_id.hpp + coupling to
// VRAMRegistry — that is the wiring step, deferred. The reuse-CAS here keys on reuse_epoch, not F.

#include "foxburrow/component_id.hpp"
#include "foxburrow/eviction_tier.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// Credit-grant / affinity hint: which burrow + device + residency generation a copy is at (§7.3.1).
struct ResidentRef {
    std::uint64_t burrow_id = 0;
    int           device = -1;
    std::uint64_t residency_epoch = 0;
};

struct ResidentComponent {
    ComponentPayloadHash payload;
    LogicalId            lid;
    int                  device = -1;
    std::size_t          bytes = 0;
    std::uint64_t        vram_token = 0;        // opaque handle into VRAMRegistry (bound at wiring)
    std::uint32_t        refcount = 0;          // registry is the SOLE writer (§7.1.14), mutex-guarded
    EvictTier            tier = EvictTier::SpecResident;
    std::uint64_t        residency_epoch = 0;   // bumped on every load OR evict (§7.3.1)
    std::uint64_t        reuse_epoch = 0;       // bumped per in-place reuse-CAS bind
    bool                 confirmed = false;     // fenced (§7.1.13)
};

// The existing component_id ships no std::hash<LogicalId>; hash on its string value.
struct LogicalIdHash {
    std::size_t operator()(const LogicalId& l) const noexcept { return std::hash<std::string>{}(l.value); }
};

class ComponentRegistry {
public:
    explicit ComponentRegistry(std::uint64_t burrow_id = 0) : burrow_id_(burrow_id) {}

    // ---- residency-identity queries (content-hash; caller-bot computes no hash, §7.1.2) ----
    [[nodiscard]] std::vector<ResidentRef> resident_anywhere(const ComponentPayloadHash& p) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<ResidentRef> out;
        auto it = by_payload_.find(p);
        if (it != by_payload_.end())
            for (const auto& dev_rc : it->second)
                out.push_back(ResidentRef{burrow_id_, dev_rc.first, dev_rc.second.residency_epoch});
        return out;
    }
    [[nodiscard]] bool resident_on(const ComponentPayloadHash& p, int device) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_payload_.find(p);
        return it != by_payload_.end() && it->second.count(device) > 0;
    }
    [[nodiscard]] std::vector<ComponentPayloadHash> by_logical(const LogicalId& lid) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<ComponentPayloadHash> out;
        auto it = by_logical_.find(lid);
        if (it != by_logical_.end()) out.assign(it->second.begin(), it->second.end());
        return out;   // logical-equal is NOT residency-equal (§3822): may return several payloads
    }

    // ---- mutations (SOLE writer of tier + refcount, §7.1.14) ----
    // Register a freshly-loaded resident copy (load path); bumps residency_epoch. Returns the new epoch.
    std::uint64_t admit(ResidentComponent rc) {
        std::lock_guard<std::mutex> lk(mu_);
        rc.residency_epoch = ++epoch_seq_;
        auto& slot = by_payload_[rc.payload][rc.device];   // default-constructed (refcount 0) if absent
        // audit: re-admitting an already-bound copy must NOT clobber its live refcount or reset
        // reuse_epoch (incoming rc defaults them to 0) — preserve them; refresh bytes/tier/lid/epoch.
        rc.refcount    = slot.refcount;
        rc.reuse_epoch = slot.reuse_epoch;
        slot = rc;
        by_logical_[rc.lid].insert(rc.payload);
        return rc.residency_epoch;
    }
    // §7.2.2 reuse-CAS-at-bind: bind iff the resident copy's reuse_epoch matches expected (no racing
    // re-materialization). refcount++ on success; false ⇒ degrade-to-load (§7.2.3).
    bool reuse_cas_bind(const ComponentPayloadHash& p, int device, std::uint64_t expect_reuse_epoch) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* rc = find_locked(p, device);
        if (!rc || rc->reuse_epoch != expect_reuse_epoch) return false;
        ++rc->refcount;
        return true;
    }
    void release_bind(const ComponentPayloadHash& p, int device) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto* rc = find_locked(p, device); rc && rc->refcount > 0) --rc->refcount;
    }
    void set_tier(const ComponentPayloadHash& p, int device, EvictTier tier) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto* rc = find_locked(p, device)) rc->tier = tier;
    }
    std::uint64_t bump_residency_epoch(const ComponentPayloadHash& p, int device) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* rc = find_locked(p, device);
        return rc ? (rc->residency_epoch = ++epoch_seq_) : 0;
    }
    std::uint64_t bump_reuse_epoch(const ComponentPayloadHash& p, int device) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* rc = find_locked(p, device);
        return rc ? (rc->reuse_epoch = ++epoch_seq_) : 0;
    }
    [[nodiscard]] std::optional<ResidentRef> ref_for(const ComponentPayloadHash& p, int device) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_payload_.find(p);
        if (it == by_payload_.end()) return std::nullopt;
        auto dit = it->second.find(device);
        if (dit == it->second.end()) return std::nullopt;
        return ResidentRef{burrow_id_, device, dit->second.residency_epoch};
    }
    [[nodiscard]] std::uint32_t refcount(const ComponentPayloadHash& p, int device) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_payload_.find(p);
        if (it == by_payload_.end()) return 0;
        auto dit = it->second.find(device);
        return dit != it->second.end() ? dit->second.refcount : 0;
    }
    // Drop a resident copy + prune the affinity set when its last payload leaves.
    void evict(const ComponentPayloadHash& p, int device) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_payload_.find(p);
        if (it == by_payload_.end()) return;
        LogicalId lid;
        if (auto dit = it->second.find(device); dit != it->second.end()) lid = dit->second.lid;
        it->second.erase(device);
        if (it->second.empty()) {
            by_payload_.erase(it);
            if (auto lit = by_logical_.find(lid); lit != by_logical_.end()) {
                lit->second.erase(p);
                if (lit->second.empty()) by_logical_.erase(lit);
            }
        }
    }

private:
    ResidentComponent* find_locked(const ComponentPayloadHash& p, int device) {
        auto it = by_payload_.find(p);
        if (it == by_payload_.end()) return nullptr;
        auto dit = it->second.find(device);
        return dit != it->second.end() ? &dit->second : nullptr;
    }

    mutable std::mutex mu_;
    std::unordered_map<ComponentPayloadHash, std::unordered_map<int, ResidentComponent>> by_payload_;
    std::unordered_map<LogicalId, std::unordered_set<ComponentPayloadHash>, LogicalIdHash> by_logical_;
    std::uint64_t burrow_id_ = 0;
    std::uint64_t epoch_seq_ = 0;
};

}  // namespace foxburrow
