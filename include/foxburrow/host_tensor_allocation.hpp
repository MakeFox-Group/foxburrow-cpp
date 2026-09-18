#pragma once
#include "foxburrow/image_io.hpp"
#include "foxburrow/weights.hpp"
#include <memory>
namespace foxburrow {
// Install once before starting workers. Ordinary allocations retain the stock
// allocator path; prepared tensor expressions opt into already-funded storage.
void install_host_tensor_allocator();
// Meta expressions can also create real CPU scalar wrappers. Include those
// allocations when declaring fixed expression scratch; Meta tracing alone
// observes only the Meta tensor storage.
class HostTensorAllocationTraceScope {
public:
    HostTensorAllocationTraceScope();
    ~HostTensorAllocationTraceScope();
    HostTensorAllocationTraceScope(const HostTensorAllocationTraceScope&) = delete;
    HostTensorAllocationTraceScope& operator=(const HostTensorAllocationTraceScope&) = delete;
    std::size_t allocated_bytes() const noexcept { return bytes_; }
private:
    std::size_t bytes_ = 0;
    std::size_t* previous_ = nullptr;
};
struct HostTensorAllocationState;
// Reusable, already-funded expression storage. Each scope bumps through the
// slab; reuse is refused while a previous expression still owns any tensors.
class HostTensorScratch {
public:
    explicit HostTensorScratch(std::shared_ptr<HostWeightSlab> backing);
private:
    friend class HostTensorAllocationScope;
    std::shared_ptr<HostTensorAllocationState> state_;
};
class HostTensorAllocationScope {
public:
    HostTensorAllocationScope(ImageStorageAllocator allocate, std::size_t peak_bytes);
    explicit HostTensorAllocationScope(HostTensorScratch& scratch);
    ~HostTensorAllocationScope();
    HostTensorAllocationScope(const HostTensorAllocationScope&) = delete;
    HostTensorAllocationScope& operator=(const HostTensorAllocationScope&) = delete;
private:
    std::shared_ptr<HostTensorAllocationState> previous_, state_;
};
std::shared_ptr<HostWeightSlab> host_tensor_storage(const torch::Tensor& tensor);
}
