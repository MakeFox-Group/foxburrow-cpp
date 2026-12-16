#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace at { class Tensor; }

namespace foxburrow {
struct MetaAllocationTraceState;

// THE STRUCTURE OF A PLAN'S TRACES (owner, 2026-12-16: measure how many code
// paths each op's plan takes across job shapes). One record per trace made
// while a PlanStructureScope is open on the thread:
//   sequence     -- the order of every operator, allocation and free (which
//                   allocation each free releases), with no sizes in it: two
//                   shapes that run the same code in the same order share it;
//   operator_set -- the set of operator triples (three in a row) the trace
//                   ran, in no order and counted once: two shapes that differ
//                   only in how many times a loop went round share it.
struct PlanStructureRecord {
    std::size_t allocations = 0, frees = 0, operators = 0;
    std::uint64_t sequence = 0, operator_set = 0;
};
class PlanStructureScope {
public:
    PlanStructureScope();
    ~PlanStructureScope();
    PlanStructureScope(const PlanStructureScope&) = delete;
    PlanStructureScope& operator=(const PlanStructureScope&) = delete;
    bool empty() const noexcept { return records_.empty(); }
    // [plan-structure]: one line for a build that traced anything (a plan
    // served from a cache traces nothing, and logs nothing): the job, the
    // inputs' shapes, and every trace's structure.
    void log(const std::string& stage, const std::string& op, int cuda, const std::string& job, bool ahead,
             double elapsed_ms, const std::vector<at::Tensor>& inputs) const;
    // (a trace not made on the Meta allocator: ResourceLiveness)
    static void record(const PlanStructureRecord& record);
private:
    friend class MetaAllocationTraceScope;
    PlanStructureScope* previous_;
    std::vector<PlanStructureRecord> records_;
    std::uint64_t observer_ = 0;
    bool observing_ = false;
};
std::uint64_t plan_structure_mix(std::uint64_t state, std::uint64_t value) noexcept;

// Traces storage ownership while executing the real tensor expressions on Meta.
// Alignment describes the target allocator's physical size classes; host traces
// use one byte, CUDA traces use the managed device tensor alignment.
class MetaAllocationTraceScope {
public:
    explicit MetaAllocationTraceScope(std::size_t alignment = 1, bool graph_pool = false);
    ~MetaAllocationTraceScope();
    MetaAllocationTraceScope(const MetaAllocationTraceScope&) = delete;
    MetaAllocationTraceScope& operator=(const MetaAllocationTraceScope&) = delete;
    std::size_t live_bytes() const noexcept;
    std::size_t peak_bytes() const noexcept;
    std::size_t allocation_count() const noexcept;
    std::size_t allocated_bytes() const noexcept;
    std::size_t graph_pool_bytes() const noexcept;
private:
    std::shared_ptr<MetaAllocationTraceState> previous_, state_;
};
// Descriptor-only library queries allocate Meta descriptors, not GPU storage.
class MetaAllocationTracePause {
public:
    MetaAllocationTracePause();
    ~MetaAllocationTracePause();
    MetaAllocationTracePause(const MetaAllocationTracePause&) = delete;
    MetaAllocationTracePause& operator=(const MetaAllocationTracePause&) = delete;
private:
    std::shared_ptr<MetaAllocationTraceState> previous_;
};
}
