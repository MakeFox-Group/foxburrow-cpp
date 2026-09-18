#pragma once
#include "foxburrow/image_io.hpp"
#include "foxburrow/weights.hpp"
#include <memory>
namespace foxburrow {
// Install once before starting workers. Ordinary allocations retain the stock
// allocator path; prepared tensor expressions opt into already-funded storage.
void install_host_tensor_allocator();
struct HostTensorAllocationState;
class HostTensorAllocationScope {
public:
    HostTensorAllocationScope(ImageStorageAllocator allocate, std::size_t peak_bytes);
    ~HostTensorAllocationScope();
    HostTensorAllocationScope(const HostTensorAllocationScope&) = delete;
    HostTensorAllocationScope& operator=(const HostTensorAllocationScope&) = delete;
private:
    std::shared_ptr<HostTensorAllocationState> previous_, state_;
};
std::shared_ptr<HostWeightSlab> host_tensor_storage(const torch::Tensor& tensor);
}
