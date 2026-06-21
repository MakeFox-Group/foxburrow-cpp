#pragma once
// bandwidth_broker.hpp — design [speculation] the per-switch RAII bandwidth authority.
//
// Front-ends the SwitchBandwidthLedger(s) with a move-only RAII BwLease that auto-releases the
// consumer footprint on scope exit (so an aborted/dropped speculative load can never leak a
// reservation), maps GPUs -> PCIe switches (topology), and carries the consumer TIER
// {Speculative, AbortReserve, Real, Sliver}. Pre-debits use the conservative quantile via the
// ledger's bw_share_wc. ADVISORY + dormant until the speculation engine wiring consumes it.

#include "foxburrow/bandwidth_ledger.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace foxburrow {

using SwitchId = int;

class BandwidthBroker;

// RAII bandwidth reservation: holds a consumer footprint on ONE switch's ledger; releases on dtor.
class BwLease {
public:
    enum class Tier : std::uint8_t { Speculative, AbortReserve, Real, Sliver };

    BwLease() = default;
    BwLease(BandwidthBroker* b, SwitchId sw, std::uint64_t id, Tier tier)
        : broker_(b), sw_(sw), id_(id), tier_(tier), active_(true) {}
    BwLease(BwLease&& o) noexcept { move_from(o); }
    BwLease& operator=(BwLease&& o) noexcept { if (this != &o) { release(); move_from(o); } return *this; }
    BwLease(const BwLease&) = delete;
    BwLease& operator=(const BwLease&) = delete;
    ~BwLease() { release(); }

    [[nodiscard]] bool          valid()     const noexcept { return active_; }
    [[nodiscard]] SwitchId      switch_id() const noexcept { return sw_; }
    [[nodiscard]] std::uint64_t id()        const noexcept { return id_; }
    [[nodiscard]] Tier          tier()      const noexcept { return tier_; }
    void set_tier(Tier t) noexcept { tier_ = t; }

private:
    friend class BandwidthBroker;
    void release();                                   // defined after BandwidthBroker
    void move_from(BwLease& o) noexcept {
        broker_ = o.broker_; sw_ = o.sw_; id_ = o.id_; tier_ = o.tier_; active_ = o.active_;
        o.active_ = false; o.broker_ = nullptr;
    }
    BandwidthBroker* broker_ = nullptr;
    SwitchId         sw_     = -1;
    std::uint64_t    id_     = 0;
    Tier             tier_   = Tier::Real;
    bool             active_ = false;
};

class BandwidthBroker {
public:
    static BandwidthBroker& instance() { static BandwidthBroker b; return b; }

    // gpu -> switch leaves behind each PCIe switch.
    void install_topology(const std::unordered_map<int, SwitchId>& gpu_to_switch) {
        std::lock_guard<std::mutex> lk(mu_);
        gpu_switch_ = gpu_to_switch;
        for (const auto& kv : gpu_to_switch) ledgers_.try_emplace(kv.second);
    }
    [[nodiscard]] SwitchId switch_of(int gpu) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = gpu_switch_.find(gpu);
        return it != gpu_switch_.end() ? it->second : -1;
    }

    // ---- calibration passthrough ---------------------------------------
    void add_sample(SwitchId sw, double bytes_per_ms, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        ledgers_[sw].add_sample(bytes_per_ms, dirty);
    }
    [[nodiscard]] ThroughputQuantiles quantiles(SwitchId sw) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        return it != ledgers_.end() ? it->second.quantiles() : ThroughputQuantiles{};
    }

    // Conservative worst-case transfer time (ms) for a hypothetical k bytes (no admit).
    [[nodiscard]] double transfer_ms_wc(SwitchId sw, std::uint64_t bytes, double seed_bpms) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        if (it == ledgers_.end()) return 0.0;
        BwConsumer probe; probe.id = 0; probe.kind = BwKind::AocLoad; probe.weight = 1.0; probe.bytes = bytes;
        return it->second.transfer_ms_wc(probe, seed_bpms);
    }

    // Conservative lease-high share for a k-way division (the optimistic-arrival pre-debit bound).
    [[nodiscard]] double lease_high_share_bpms(SwitchId sw, int k, double seed_bpms) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        const double raw = it != ledgers_.end() ? it->second.raw_low(seed_bpms) : seed_bpms;
        return raw / static_cast<double>(k < 1 ? 1 : k);
    }

    // ---- reservations (RAII) -------------------------------------------
    // Pre-debit a SPECULATIVE sliver (weight ε): a lease iff the switch is known.
    [[nodiscard]] std::optional<BwLease> try_predebit_speculative(SwitchId sw, std::uint64_t bytes,
                                                                  std::uint64_t id,
                                                                  double spec_weight = 1e-3) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        if (it == ledgers_.end()) return std::nullopt;
        BwConsumer c; c.id = id; c.kind = BwKind::Spec; c.weight = spec_weight; c.bytes = bytes;
        it->second.admit(c);
        return BwLease(this, sw, id, BwLease::Tier::Speculative);
    }

    // Reserve REAL (aoc_load, weight 1) bandwidth for a confirmed transfer.
    [[nodiscard]] BwLease reserve_real(SwitchId sw, std::uint64_t bytes, std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        if (it == ledgers_.end()) return BwLease();          // audit: unknown switch — no orphan ledger
        if (it->second.has_consumer(id)) return BwLease();   // audit: a footprint for this id already exists
                                                             // (e.g. a spec pre-debit) — the caller must
                                                             // touch_rekind/upgrade it, not double-admit
                                                             // (two consumers sharing an id alias on release)
        BwConsumer c; c.id = id; c.kind = BwKind::AocLoad; c.weight = 1.0; c.bytes = bytes;
        it->second.admit(c);
        return BwLease(this, sw, id, BwLease::Tier::Real);
    }

    // Touch re-kind a speculative footprint -> aoc_load on real claim; returns the byte refund (§7.6.5).
    std::uint64_t touch_rekind(SwitchId sw, std::uint64_t id, std::uint64_t remaining_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        return it != ledgers_.end() ? it->second.touch_rekind(id, remaining_bytes) : 0;
    }

    // An aborting speculative load retains a reduced reservation at AbortReserve tier (the bookkeeping
    // signal for the eviction ladder); the ε weight stays until the lease is dropped.
    void reclassify_abort(BwLease& lease) { lease.set_tier(BwLease::Tier::AbortReserve); }

    [[nodiscard]] std::size_t consumer_count(SwitchId sw) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        return it != ledgers_.end() ? it->second.consumer_count() : 0;
    }

private:
    friend class BwLease;
    void release(SwitchId sw, std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ledgers_.find(sw);
        if (it != ledgers_.end()) it->second.release(id);
    }

    mutable std::mutex                                  mu_;
    std::unordered_map<int, SwitchId>                   gpu_switch_;
    std::unordered_map<SwitchId, SwitchBandwidthLedger> ledgers_;
};

inline void BwLease::release() {
    if (active_ && broker_) broker_->release(sw_, id_);
    active_ = false;
    broker_ = nullptr;
}

}  // namespace foxburrow
