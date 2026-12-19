// Gpus — ordered container of every CUDA device on this host.
//
// Native device ordinals remain stable. INI-enabled UUIDs receive execution
// lanes; other device identities remain available without execution resources.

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
    // Only UUIDs present in split_by_uuid receive lanes. Values are positive
    // parallel_stages counts; each lane shares its physical card's ledger.
    static void init(EventBus& bus,
                     const std::unordered_map<std::string, int>& split_by_uuid);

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

    // Teardown, while CUDA lives: every card's tagger seat record released (Gpu::release_tagger_record).
    void release_tagger_records() noexcept;

    // Find by canonical CUDA UUID (e.g. "GPU-521d36e6-..."). Returns the CARD,
    // so a split device resolves to the device rather than to its first lane.
    Gpu*       by_uuid(std::string_view uuid);

    // Subset of CARDS matching a predicate. Pointers, no ownership.
    std::vector<Gpu*> filter(std::function<bool(const Gpu&)> pred);

    // Every card / every lane. Pointers, no ownership.
    std::vector<Gpu*>  all();
    std::vector<Lane*> all_lanes();

    // THE TAGGER LANES. A card marked for tagging has one lane that is not a
    // scheduler slot: it is not counted by lane_count(), not reachable through
    // lane(), not listed by all_lanes() or by its card's lane_indices(), and
    // so no placement, capacity count or status row of ordinary work ever sees
    // it. It runs tag jobs and nothing else (SchedulerDriver's tagger
    // runners). Created once at startup, before the runners; the card must
    // have at least one scheduler slot.
    Lane&              add_tagger_lane(int cuda_index);
    Lane*              tagger_lane(int cuda_index);
    std::vector<Lane*> tagger_lanes();

    // Startup invariant: every lane sharing a cuda_index must observe the SAME
    // Gpu object. The rule previously lived only in a comment, and a comment is
    // how it got violated. Throws naming the offending lanes.
    void assert_lane_card_consistency() const;

    // Stop + join every card's background probes and detach them from the event
    // bus. Call before main's EventBus goes out of scope — this collection is a
    // function-local static and outlives it otherwise. Idempotent.
    void stop_probes();

    // Terminal and migrated reservations remain on each old card until that
    // card's final asynchronous stage claim has retired. The destination may
    // hold its reservation concurrently during the handoff.
    void mark_job_reservations_terminal(const std::string& job, std::uint64_t attempt);
    // (Job::weights_done: the job's reservations stop holding lanes and slots)
    void mark_job_reservations_weights_done(const std::string& job, std::uint64_t attempt);
    void move_job_reservation(const std::string& job, std::uint64_t attempt, int cuda_index);
    // The first card that holds a row for the job's attempt, or null.
    [[nodiscard]] Gpu* card_holding_job(const std::string& job, std::uint64_t attempt);

private:
    Gpus() = default;
    static std::unique_ptr<Gpus>& instance_holder();

    // Cards are keyed by cuda_index; lanes by scheduler slot. Both are dense
    // and immutable in size after init.
    std::vector<std::unique_ptr<Gpu>>  cards_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    // By cuda_index; null for a card with no tagger lane.
    std::vector<std::unique_ptr<Lane>> tagger_lanes_;
};

class GpusError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace foxburrow
