#include "foxburrow/host_tensor_allocation.hpp"
#include <c10/core/CPUAllocator.h>
#include <atomic>
#include <cstring>
#include <stdexcept>
namespace foxburrow {
struct HostTensorAllocationState {
    ImageStorageAllocator allocate;
    std::size_t limit;
    std::atomic<std::size_t> live{0};
};
namespace {
thread_local std::shared_ptr<HostTensorAllocationState> active_host_tensor_scope;
bool installed = false;
struct HostTensorAllocation {
    std::shared_ptr<HostTensorAllocationState> state;
    std::shared_ptr<HostWeightSlab> storage;
    ~HostTensorAllocation() {
        const auto bytes = storage->capacity();
        storage.reset();
        state->live.fetch_sub(bytes, std::memory_order_relaxed);
    }
};
void free_host_tensor(void* pointer) { delete static_cast<HostTensorAllocation*>(pointer); }
class FundedCpuAllocator final : public c10::Allocator {
public:
    c10::Allocator* fallback = nullptr;
    c10::DataPtr allocate(std::size_t bytes) override {
        if (!active_host_tensor_scope || !bytes) return fallback->allocate(bytes);
        auto state = active_host_tensor_scope;
        bytes = HostWeightSlab::aligned_bytes(bytes);
        const auto old = state->live.fetch_add(bytes, std::memory_order_relaxed);
        try {
            if (old > state->limit || bytes > state->limit - old)
                throw std::logic_error("CPU preprocessing exceeded its tensor allocation plan");
            auto claim = state->allocate(bytes);
            if (!claim) throw std::logic_error("CPU preprocessing received an unfunded allocation claim");
            auto storage = HostWeightSlab::make(bytes, std::move(claim));
            if (!storage) throw std::bad_alloc();
            auto owner = std::make_unique<HostTensorAllocation>();
            owner->state = state; owner->storage = std::move(storage);
            void* pointer = owner->storage->data();
            return {pointer, owner.release(), free_host_tensor, c10::Device(c10::DeviceType::CPU)};
        } catch (...) { state->live.fetch_sub(bytes, std::memory_order_relaxed); throw; }
    }
    c10::DeleterFnPtr raw_deleter() const override {
        // Stock raw allocations outside a funded scope keep their original
        // address/deleter contract. Scoped storage has a non-simple context;
        // raw_allocate's own check rejects that unsupported use before release.
        return fallback->raw_deleter();
    }
    bool is_simple_data_ptr(const c10::DataPtr& pointer) const override {
        return pointer.get_deleter() != free_host_tensor && fallback->is_simple_data_ptr(pointer);
    }
    void copy_data(void* destination, const void* source, std::size_t bytes) const override {
        fallback->copy_data(destination, source, bytes);
    }
};
FundedCpuAllocator funded_cpu_allocator;
}
void install_host_tensor_allocator() {
    if (installed) return;
    funded_cpu_allocator.fallback = c10::GetCPUAllocator();
    c10::SetCPUAllocator(&funded_cpu_allocator, 255);
    installed = true;
}
HostTensorAllocationScope::HostTensorAllocationScope(ImageStorageAllocator allocate, std::size_t peak_bytes)
    : previous_(active_host_tensor_scope), state_(std::make_shared<HostTensorAllocationState>()) {
    if (!installed || !allocate) throw std::logic_error("funded CPU tensor allocator was not initialized");
    state_->allocate = std::move(allocate); state_->limit = peak_bytes;
    active_host_tensor_scope = state_;
}
HostTensorAllocationScope::~HostTensorAllocationScope() { active_host_tensor_scope = previous_; }
std::shared_ptr<HostWeightSlab> host_tensor_storage(const torch::Tensor& tensor) {
    if (!tensor.defined() || !tensor.device().is_cpu()) return {};
    const auto& pointer = tensor.storage().data_ptr();
    if (pointer.get_deleter() != free_host_tensor) return {};
    return static_cast<HostTensorAllocation*>(pointer.get_context())->storage;
}
}
