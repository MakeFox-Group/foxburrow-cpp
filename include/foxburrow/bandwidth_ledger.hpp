#pragma once

// bandwidth_ledger.hpp — the per-SWITCH PCIe upstream sub-ledger (spec §7.6).
// The fleet's bandwidth is the shared upstream link under each PCIe switch; this
// ledger calibrates that link from MEASURED throughput (three quantiles, dirty
// samples discarded — §7.6.4), tracks the active demand on it as a sum of
// per-consumer KIND-WEIGHTS (§7.1.2: aoc_load=1, keeper=1, spec=ε), and exposes
// the demand-weighted envelope divisor (§7.6.3) + the worst-case per-consumer
// share used for pre-debits/reservations.
//
// Throughput is carried in BYTES PER MILLISECOND so a transfer's time is just
// bytes / share_bpms. All pre-debits use the CONSERVATIVE quantile (lease_high);
// the speculative optimistic sizing uses spec_low; the live argmax uses median.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace foxburrow {

// Consumer kinds on ledger (i) and their demand kind-weights (§7.1.2a / §7.10.8).
enum class BwKind : std::uint8_t { AocLoad, Keeper, Spec };

// Three calibrated quantiles of upstream throughput (bytes/ms). Named by USE,
// not by numeric quantile: lease_high is the CONSERVATIVE (low-throughput) end
// used for every reservation; spec_low is the OPTIMISTIC (high-throughput) end.
struct ThroughputQuantiles {
    double lease_high = 0.0;     // conservative / worst-case throughput (slow link)
    double argmax_median = 0.0;  // live median
    double spec_low = 0.0;       // optimistic / best-case throughput (fast link)
    [[nodiscard]] bool calibrated() const noexcept { return lease_high > 0.0; }
};

// One active consumer's footprint on the switch's ledger (i).
struct BwConsumer {
    std::uint64_t id = 0;        // stable consumer id (job/keeper/spec slot)
    BwKind kind = BwKind::AocLoad;
    double weight = 1.0;         // kind-weight: 1 for aoc_load/keeper, ε for spec
    std::uint64_t bytes = 0;     // remaining bytes to move
};

class SwitchBandwidthLedger {
public:
    explicit SwitchBandwidthLedger(std::size_t sample_window = 64)
        : window_(sample_window) {}

    // ---- calibration (§7.6.4) -------------------------------------------
    // A DIRTY sample (compute-overlapped, sub-threshold size, evict-storm) is
    // discarded before it can pollute the quantiles.
    void add_sample(double bytes_per_ms, bool dirty) {
        if (dirty || !(bytes_per_ms > 0.0)) return;
        if (samples_.size() >= window_) samples_.erase(samples_.begin());
        samples_.push_back(bytes_per_ms);
    }

    [[nodiscard]] ThroughputQuantiles quantiles() const {
        ThroughputQuantiles q;
        if (samples_.empty()) return q;
        std::vector<double> s = samples_;
        std::sort(s.begin(), s.end());
        auto pick = [&](double p) {
            const double idx = p * static_cast<double>(s.size() - 1);
            const auto i = static_cast<std::size_t>(idx);
            return s[std::min(i, s.size() - 1)];
        };
        q.lease_high = pick(0.10);     // conservative end of the throughput dist
        q.argmax_median = pick(0.50);
        q.spec_low = pick(0.90);       // optimistic end
        return q;
    }

    // The conservative throughput used for ALL reservations (§7.6.3 raw_low =
    // lease-high, §7.10.6). Falls back to a seed until calibrated.
    [[nodiscard]] double raw_low(double seed_bpms) const {
        const auto q = quantiles();
        return q.calibrated() ? q.lease_high : seed_bpms;
    }

    // ---- demand tracking ------------------------------------------------
    void admit(const BwConsumer& c) { consumers_.push_back(c); }
    void release(std::uint64_t id) {
        consumers_.erase(std::remove_if(consumers_.begin(), consumers_.end(),
                             [&](const BwConsumer& c) { return c.id == id; }),
                         consumers_.end());
    }

    // Touch re-kinding (§7.6.5): a spec resident claimed by real work becomes
    // aoc_load (weight ε→1), its bytes re-based to the REMAINING bytes. Returns
    // the refund (orig_spec_bytes − remaining) for the caller to credit back.
    std::uint64_t touch_rekind(std::uint64_t id, std::uint64_t remaining_bytes) {
        for (auto& c : consumers_) {
            if (c.id == id && c.kind == BwKind::Spec) {
                const std::uint64_t refund =
                    c.bytes > remaining_bytes ? c.bytes - remaining_bytes : 0;
                c.kind = BwKind::AocLoad;
                c.weight = 1.0;
                c.bytes = remaining_bytes;
                return refund;
            }
        }
        return 0;
    }

    // Σ of kind-weights of all active ledger-(i) consumers (§7.6.3).
    [[nodiscard]] double active_demand_weight() const {
        double sum = 0.0;
        for (const auto& c : consumers_) sum += c.weight;
        return sum;
    }

    // The demand-weighted envelope (§7.6.3): each unit-weight consumer's share of
    // the conservative throughput. envelope_low := raw_low / Σ(active weights).
    [[nodiscard]] double envelope_low_bpms(double seed_bpms) const {
        const double w = active_demand_weight();
        return w > 0.0 ? raw_low(seed_bpms) / w : raw_low(seed_bpms);
    }

    // Worst-case bandwidth share for consumer k, counting k EXACTLY ONCE even if
    // a stale duplicate of its id lingers (bw_share_wc(k), code-design). This is
    // what a pre-debit reserves: k competes against the OTHER active weight plus
    // its own single weight.
    [[nodiscard]] double bw_share_wc_bpms(const BwConsumer& k, double seed_bpms) const {
        double others = 0.0;
        for (const auto& c : consumers_)
            if (c.id != k.id) others += c.weight;     // k counted once, below
        const double denom = others + k.weight;
        return denom > 0.0 ? raw_low(seed_bpms) / denom : raw_low(seed_bpms);
    }

    // Worst-case transfer time (ms) for k's bytes at its worst-case share.
    [[nodiscard]] double transfer_ms_wc(const BwConsumer& k, double seed_bpms) const {
        const double share = bw_share_wc_bpms(k, seed_bpms);
        return share > 0.0 ? static_cast<double>(k.bytes) / share : 0.0;
    }

    [[nodiscard]] std::size_t consumer_count() const noexcept { return consumers_.size(); }

    // True if any active consumer carries this id (a real reservation must not double-admit
    // a footprint that already exists as a spec pre-debit — both share id and would alias-free).
    [[nodiscard]] bool has_consumer(std::uint64_t id) const {
        for (const auto& c : consumers_) if (c.id == id) return true;
        return false;
    }

private:
    std::size_t window_;
    std::vector<double> samples_;
    std::vector<BwConsumer> consumers_;
};

}  // namespace foxburrow
