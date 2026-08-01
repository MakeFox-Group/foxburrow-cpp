// Gpus — ordered container of every CUDA device on this host.
//
// Singleton, initialised once at startup via Gpus::init(bus). After init
// the container is immutable in size (the GPU set doesn't change at
// runtime); per-Gpu state IS mutable and visible via the Gpu object.
//
// Step 0 scope: enumeration via CUDA APIs, identity/state surface from
// Gpu (see gpu.hpp). Runtime gating (allow_ops/deny_ops, allow_models)
// lands in Step 1 with the config integration.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/lane.hpp"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class EventBus;

class Gpus {
public:
    // Initialise the singleton. Enumerates CUDA devices, builds a Gpu for
    // each, resolves UUID + NUMA. Throws on second init or if no CUDA
    // runtime is available.
    //
    // GPU-split: `split_by_uuid` maps a physical device's UUID to its
    // parallel_stages count. A device listed with N>1 is expanded into N
    // logical Gpu siblings (distinct logical index, shared cuda_index) so the
    // scheduler drives it as N independent lanes on one physical card. Absent
    // or 1 → one logical Gpu per physical device (pre-split behaviour).
    static void init(EventBus& bus,
                     const std::unordered_map<std::string, int>& split_by_uuid = {});

    // Reset the singleton — TEST ONLY. Releases the Gpu vector so a
    // subsequent init() can re-enumerate.
    static void reset_for_tests();

    // Singleton accessors. instance() throws if init() hasn't been called.
    static Gpus& instance();
    static bool  initialised();

    // NOTE there is deliberately no operator[]. It took "an index" and every
    // caller had to know, unwritten, whether that meant a scheduler slot or a
    // CUDA ordinal -- which is exactly how vram_registry.cpp came to subscript
    // the logical-lane vector with a physical ordinal, and how 3c2c103's whole
    // list of lane-vs-ordinal defects got written. Say which one you mean.

    std::size_t lane_count() const { return lanes_.size(); }
    std::size_t card_count() const { return cards_.size(); }

    // By SCHEDULER SLOT. Runners, active_job_ and the lane-keyed events use this.
    Lane&       lane(int logical_index);
    const Lane& lane(int logical_index) const;

    // By PHYSICAL CUDA ORDINAL. All CUDA calls, VRAM, thermals, residency.
    Gpu&        card(int cuda_index);
    const Gpu&  card(int cuda_index) const;

    // Find by canonical CUDA UUID (e.g. "GPU-521d36e6-..."). Returns the CARD,
    // so a split device resolves to the device rather than to its first lane.
    Gpu*       by_uuid(std::string_view uuid);

    // Subset of CARDS matching a predicate. Pointers, no ownership.
    std::vector<Gpu*> filter(std::function<bool(const Gpu&)> pred);

    // Every card / every lane. Pointers, no ownership.
    std::vector<Gpu*>  all();
    std::vector<Lane*> all_lanes();

    // Startup invariant: every lane sharing a cuda_index must observe the SAME
    // Gpu object. The rule previously lived only in a comment, and a comment is
    // how it got violated. Throws naming the offending lanes.
    void assert_lane_card_consistency() const;

    // Stop + join every card's background probes and detach them from the event
    // bus. Call before main's EventBus goes out of scope — this collection is a
    // function-local static and outlives it otherwise. Idempotent.
    void stop_probes();

private:
    Gpus() = default;
    static std::unique_ptr<Gpus>& instance_holder();

    // Cards are keyed by cuda_index; lanes by scheduler slot. Both are dense
    // and immutable in size after init.
    std::vector<std::unique_ptr<Gpu>>  cards_;
    std::vector<std::unique_ptr<Lane>> lanes_;
};

class GpusError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace foxburrow
