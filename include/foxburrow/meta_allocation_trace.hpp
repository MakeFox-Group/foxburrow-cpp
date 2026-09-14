#pragma once

#include <cstddef>
#include <memory>

namespace foxburrow {
struct MetaAllocationTraceState;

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
