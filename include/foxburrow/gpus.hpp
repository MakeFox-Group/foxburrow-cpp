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

    std::size_t count() const { return gpus_.size(); }

    Gpu&       operator[](int index);
    const Gpu& operator[](int index) const;

    // Find by canonical CUDA UUID (e.g. "GPU-521d36e6-...").
    Gpu*       by_uuid(std::string_view uuid);

    // Subset of GPUs matching a predicate. Pointers, no ownership.
    std::vector<Gpu*> filter(std::function<bool(const Gpu&)> pred);

    // For tests / status endpoints. Pointers, no ownership.
    std::vector<Gpu*> all();

private:
    Gpus() = default;
    static std::unique_ptr<Gpus>& instance_holder();

    std::vector<std::unique_ptr<Gpu>> gpus_;
};

class GpusError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace foxburrow
