#pragma once

// switch_cost.hpp — the CONTENT-HASH component-delta model-switch cost (§7.6.2):
//   setup_ms = max(transfer_ms, evict_ms) + post_copy_compute_ms
// `logical_id` is the affinity key; `payload_hash` is the residency identity. A
// required component is only TRANSFERRED if no resident component shares its
// payload_hash — so a byte-identical reload is free, and an fp8-vs-bf16 variant of
// the same logical_id IS a switch (different payload). transfer/evict overlap, so
// the cost is their MAX, not their sum.

#include "foxburrow/bandwidth_ledger.hpp"
#include "foxburrow/component_id.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace foxburrow {

struct Component {
    LogicalId logical;
    ComponentPayloadHash payload;
    std::uint64_t bytes = 0;
};

// The component-delta: total bytes of REQUIRED components whose payload_hash is
// not already resident (residency keyed on payload_hash, §7.6.2).
inline std::uint64_t switch_delta_bytes(const std::vector<Component>& resident,
                                        const std::vector<Component>& required) {
    std::unordered_set<Digest128> resident_payloads;
    resident_payloads.reserve(resident.size());
    for (const auto& c : resident) resident_payloads.insert(c.payload.digest);
    std::uint64_t delta = 0;
    for (const auto& r : required)
        if (!resident_payloads.count(r.payload.digest)) delta += r.bytes;
    return delta;
}

// True if M's expensive component is already resident by payload_hash (drives the
// value() "switch_cost==0" resident bonus + the AOC "already_resident" flag).
inline bool component_resident(const std::vector<Component>& resident,
                               const ComponentPayloadHash& payload) {
    for (const auto& c : resident)
        if (c.payload == payload) return true;
    return false;
}

// §7.6.2 setup cost. transfer and evict OVERLAP (eviction frees VRAM while the new
// bytes stream in), so the dominant of the two plus the post-copy compute.
inline double setup_ms(double transfer_ms, double evict_ms, double post_copy_compute_ms) {
    return std::max(transfer_ms, evict_ms) + post_copy_compute_ms;
}

// Convenience: compute the worst-case switch cost for a job, given the resident
// set, required set, the switch's bandwidth ledger, and the eviction/compute
// estimates. Uses the conservative (lease_high) share for the transfer.
inline double switch_cost_ms(const std::vector<Component>& resident,
                             const std::vector<Component>& required,
                             SwitchBandwidthLedger& ledger,
                             double seed_bpms,
                             double evict_ms,
                             double post_copy_compute_ms,
                             std::uint64_t consumer_id) {
    const std::uint64_t delta = switch_delta_bytes(resident, required);
    if (delta == 0) return 0.0;                  // byte-identical / already resident
    BwConsumer k{consumer_id, BwKind::AocLoad, 1.0, delta};
    const double transfer_ms = ledger.transfer_ms_wc(k, seed_bpms);
    return setup_ms(transfer_ms, evict_ms, post_copy_compute_ms);
}

}  // namespace foxburrow
