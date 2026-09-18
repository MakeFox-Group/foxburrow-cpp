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
    std::shared_ptr<HostWeightSlab> backing;
    std::atomic<std::size_t> cursor{0};
    std::atomic<bool> active{false};
};
namespace {
thread_local std::shared_ptr<HostTensorAllocationState> active_host_tensor_scope;
thread_local std::size_t* active_host_tensor_trace = nullptr;
bool installed = false;
struct HostTensorAllocation {
    std::shared_ptr<HostTensorAllocationState> state;
    std::shared_ptr<HostWeightSlab> storage;
    std::size_t bytes = 0;
    ~HostTensorAllocation() {
        storage.reset();
        state->live.fetch_sub(bytes, std::memory_order_release);
    }
};
void free_host_tensor(void* pointer) { delete static_cast<HostTensorAllocation*>(pointer); }
class FundedCpuAllocator final : public c10::Allocator {
public:
    c10::Allocator* fallback = nullptr;
    c10::DataPtr allocate(std::size_t bytes) override {
        if (active_host_tensor_trace) {
            const auto aligned = HostWeightSlab::aligned_bytes(bytes);
            if (aligned > SIZE_MAX - *active_host_tensor_trace)
                throw std::overflow_error("CPU expression allocation trace overflow");
            *active_host_tensor_trace += aligned;
        }
        if (!active_host_tensor_scope || !bytes) return fallback->allocate(bytes);
        auto state = active_host_tensor_scope;
        bytes = HostWeightSlab::aligned_bytes(bytes);
        const auto old = state->live.fetch_add(bytes, std::memory_order_relaxed);
        try {
            if (old > state->limit || bytes > state->limit - old)
                throw std::logic_error("CPU preprocessing exceeded its tensor allocation plan");
            std::shared_ptr<HostWeightSlab> storage;
            void* pointer = nullptr;
            if (state->backing) {
                const auto offset = state->cursor.fetch_add(bytes, std::memory_order_relaxed);
                if (offset > state->limit || bytes > state->limit - offset)
                    throw std::logic_error("CPU expression exceeded its funded scratch layout");
                storage = state->backing;
                pointer = storage->data() + offset;
            } else {
                auto claim = state->allocate(bytes);
                if (!claim) throw std::logic_error("CPU preprocessing received an unfunded allocation claim");
                storage = HostWeightSlab::make(bytes, std::move(claim));
                if (storage) pointer = storage->data();
            }
            if (!storage) throw std::bad_alloc();
            auto owner = std::make_unique<HostTensorAllocation>();
            owner->state = state; owner->storage = std::move(storage); owner->bytes = bytes;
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
HostTensorAllocationTraceScope::HostTensorAllocationTraceScope()
    : previous_(active_host_tensor_trace) {
    if (!installed) throw std::logic_error("funded CPU tensor allocator was not initialized");
    active_host_tensor_trace = &bytes_;
}
HostTensorAllocationTraceScope::~HostTensorAllocationTraceScope() {
    active_host_tensor_trace = previous_;
}
HostTensorAllocationScope::HostTensorAllocationScope(ImageStorageAllocator allocate, std::size_t peak_bytes)
    : previous_(active_host_tensor_scope), state_(std::make_shared<HostTensorAllocationState>()) {
    if (!installed || !allocate) throw std::logic_error("funded CPU tensor allocator was not initialized");
    state_->allocate = std::move(allocate); state_->limit = peak_bytes;
    active_host_tensor_scope = state_;
}
HostTensorScratch::HostTensorScratch(std::shared_ptr<HostWeightSlab> backing)
    : state_(std::make_shared<HostTensorAllocationState>()) {
    if (!backing || !backing->accounting_owner())
        throw std::logic_error("CPU expression scratch requires funded backing storage");
    state_->limit = backing->capacity();
    state_->backing = std::move(backing);
}
HostTensorAllocationScope::HostTensorAllocationScope(HostTensorScratch& scratch)
    : previous_(active_host_tensor_scope), state_(scratch.state_) {
    if (!installed) throw std::logic_error("funded CPU tensor allocator was not initialized");
    bool expected = false;
    if (!state_->active.compare_exchange_strong(expected, true))
        throw std::logic_error("CPU expression scratch is already in use");
    if (state_->live.load(std::memory_order_acquire)) {
        state_->active.store(false, std::memory_order_release);
        throw std::logic_error("CPU expression scratch still has live tensor owners");
    }
    state_->cursor.store(0, std::memory_order_relaxed);
    active_host_tensor_scope = state_;
}
HostTensorAllocationScope::~HostTensorAllocationScope() {
    active_host_tensor_scope = previous_;
    if (state_->backing) state_->active.store(false, std::memory_order_release);
}
std::shared_ptr<HostWeightSlab> host_tensor_storage(const torch::Tensor& tensor) {
    if (!tensor.defined() || !tensor.device().is_cpu()) return {};
    const auto& pointer = tensor.storage().data_ptr();
    if (pointer.get_deleter() != free_host_tensor) return {};
    return static_cast<HostTensorAllocation*>(pointer.get_context())->storage;
}
}
