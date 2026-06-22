#pragma once

// Per-Job tensor bus used by the foxburrow stage scheduler.
//
// Stages publish outputs at (stage_id, slot); downstream stages take
// them, possibly migrating across CUDA devices. Refcount-based: the
// declared `consumer_count` from `declare()` is decremented per take()
// and the underlying tensor is dropped when the count hits zero, so a
// big intermediate (e.g. a hires latent) doesn't pin VRAM after its
// last consumer finishes.

#include <torch/torch.h>

#include <condition_variable>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class EventBus;

// Wire StageBus to the global EventBus so cross-GPU handoffs publish
// TransferDone (events.hpp). nullptr = events dropped silently
// (default); main.cpp calls this once with the bus pointer.
void set_stage_bus_event_bus(EventBus* bus);

// ── Stage-load context (for "loading <component>" job_events) ────────────────
// GpuRunner::loop sets the active job_id/stage_id/gpu_index around stage.run(); nested loaders call
// notify_component_load("checkpoint"/"UNet"/...) which publishes a ComponentLoadStarted tagged with
// that job (the component/cache layer is itself job-agnostic). All three are no-ops when no context
// is set (non-CUDA / unit-test builds, or loads outside a stage run).
void set_stage_load_context(const std::string& job_id, const std::string& stage_id, int gpu_index);
void clear_stage_load_context();
void notify_component_load(const std::string& label);

class StageBus {
public:
    StageBus() = default;

    // Producer side: declare a slot before consumers go looking. The
    // declared refcount is the number of downstream stages that will
    // read this slot. Once each consumer takes it, the bus drops it.
    void declare(const std::string& stage_id, int slot, int consumer_count);

    // Producer side: publish the actual tensor for a previously-declared
    // slot. Wakes any consumers waiting via take().
    void publish(const std::string& stage_id, int slot,
                 torch::Tensor tensor, torch::Device device);

    // Consumer side: take (and decrement refcount) the tensor for a
    // slot. If the tensor isn't on `want_device`, it's transferred
    // (cross-GPU copy). Blocks until the producer publishes.
    torch::Tensor take(const std::string& stage_id, int slot,
                       torch::Device want_device);

    // Producer-side observation: did we already publish this slot?
    bool published(const std::string& stage_id, int slot) const;

    // Releases all storage. Called when a Job completes so partial
    // intermediates don't leak.
    void clear();

    // Releases every slot whose producer stage id is in `stage_ids`
    // (i.e. all slots belonging to one Job's stages). Called by the
    // WorkQueue reaper when a terminal job is reclaimed so published-
    // but-untaken intermediates — including live CUDA tensors left by a
    // failed/cancelled job — are freed rather than pinned for process life.
    void clear_stages(const std::vector<std::string>& stage_ids);

private:
    struct Slot {
        torch::Tensor tensor;
        torch::Device device = torch::Device(torch::kCPU);
        int           refcount = 0;
        bool          published = false;
    };
    using Key = std::pair<std::string, int>;
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::string>{}(k.first)
                 ^ (std::hash<int>{}(k.second) << 1);
        }
    };

    mutable std::shared_mutex mu_;
    std::condition_variable_any cv_;
    std::unordered_map<Key, Slot, KeyHash> slots_;
};

}  // namespace foxburrow
