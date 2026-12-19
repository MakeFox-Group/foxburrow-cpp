#include "foxburrow/host_block_source.hpp"
#include "foxburrow/failure.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/host_tensor_allocation.hpp"
#include "foxburrow/cpu_preparation_scope.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>
#include <deque>
#include <condition_variable>

namespace foxburrow {

struct HostBlockExecutor::State {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::function<void()>> pending;
    std::vector<std::thread> workers;
    std::size_t limit = 0;
    bool stopping = false;
};
HostBlockExecutor::HostBlockExecutor(std::size_t workers) : state_(std::make_unique<State>()) {
    if (!workers) throw std::invalid_argument("host block executor needs CPU workers");
    state_->limit = workers;
    try {
        for (std::size_t i = 0; i < workers; ++i) state_->workers.emplace_back([state = state_.get()] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock lock(state->mutex);
                    state->changed.wait(lock, [&] { return state->stopping || !state->pending.empty(); });
                    if (state->pending.empty()) return;
                    task = std::move(state->pending.front());
                    state->pending.pop_front();
                    state->changed.notify_all();
                }
                // Submitted provider closures own their promise and translate
                // every preparation exception into that promise's failure.
                try { task(); } catch (...) {}
            }
        });
    } catch (...) { stop(); throw; }
}
HostBlockExecutor::~HostBlockExecutor() { stop(); }
void HostBlockExecutor::submit(std::function<void()> task) {
    if (!task) throw std::invalid_argument("empty host block task");
    std::unique_lock lock(state_->mutex);
    state_->changed.wait(lock, [&] { return state_->stopping || state_->pending.size() < state_->limit; });
    if (state_->stopping) throw std::runtime_error("host block executor is stopping");
    state_->pending.push_back(std::move(task));
    state_->changed.notify_all();
}
void HostBlockExecutor::stop() {
    {
        std::lock_guard lock(state_->mutex);
        state_->stopping = true;
        state_->changed.notify_all();
    }
    for (auto& worker : state_->workers) if (worker.joinable()) worker.join();
}

HostBlockManifest::HostBlockManifest(std::string identity, std::filesystem::path source,
    std::shared_ptr<const SafetensorsFile> header,
    const std::vector<HostBlockDescriptor>& blocks)
    : identity_(std::move(identity)), source_(std::move(source)), header_(std::move(header)) {
    if (identity_.empty() || !header_ || blocks.empty())
        throw std::invalid_argument("host block manifest requires immutable source metadata");
    if (header_->host_bytes())
        throw std::invalid_argument("host block manifest must not retain source payload storage");
    std::map<std::string, std::pair<std::string, c10::ScalarType>> representation;
    std::map<std::string, std::vector<std::int64_t>> represented_shapes;
    for (const auto& descriptor : blocks) {
        Block block;
        block.name = descriptor.name;
        std::set<std::string> names;
        if (block.name.empty()) throw std::invalid_argument("unnamed host block");
        for (const auto& tensor : descriptor.tensors) {
            if (tensor.weight_key.empty() || !names.insert(tensor.weight_key).second)
                throw std::invalid_argument("host block has duplicate or empty weight key");
            const auto entry = header_->get(tensor.source_key);
            if (!entry) throw std::invalid_argument("host block source tensor missing: " + tensor.source_key);
            const auto stored = safetensors_dtype_to_torch(entry->dtype);
            const auto source_element = static_cast<std::size_t>(c10::elementSize(stored));
            if (!source_element || entry->bytes % source_element)
                throw std::invalid_argument("invalid host block source tensor extent");
            const auto bytes = checked_resource_mul(entry->bytes / source_element,
                static_cast<std::size_t>(c10::elementSize(tensor.dtype)));
            const auto [found, inserted] = representation.emplace(tensor.weight_key,
                std::pair{tensor.source_key, tensor.dtype});
            if (!inserted && found->second != std::pair{tensor.source_key, tensor.dtype})
                throw std::invalid_argument("host block weight identity changes between blocks");
            if (!inserted && represented_shapes.at(tensor.weight_key) != entry->shape)
                throw std::invalid_argument("host block weight shape changes between blocks");
            if (inserted) represented_shapes.emplace(tensor.weight_key, entry->shape);
            if (inserted) represented_bytes_ = checked_resource_add(represented_bytes_,
                HostWeightSlab::aligned_bytes(bytes));
            const auto offset = HostWeightSlab::aligned_bytes(block.bytes);
            block.tensors.push_back({tensor, entry->shape, offset, bytes});
            block.bytes = checked_resource_add(offset, bytes);
            if (tensor.dtype != stored) {
                needs_conversion_ = true;
                minimum_window_bytes_ = std::max(minimum_window_bytes_, source_element);
            }
        }
        for (const auto& operation : descriptor.transforms) {
            if (!operation || operation->identity.empty() || !operation->apply || operation->outputs.empty()
                || !operation->scratch_bytes)
                throw std::invalid_argument("host block transform has no exact execution declaration");
            const auto entry = header_->get(operation->source_key);
            if (!entry) throw std::invalid_argument("host transform source missing: " + operation->source_key);
            const auto stored = safetensors_dtype_to_torch(entry->dtype);
            const auto width = static_cast<std::size_t>(c10::elementSize(stored));
            if (!width || entry->bytes % width) throw std::invalid_argument("invalid host transform input extent");
            input_bytes_ = std::max(input_bytes_, HostWeightSlab::aligned_bytes(checked_resource_mul(
                entry->bytes / width, c10::elementSize(operation->input_dtype))));
            scratch_bytes_ = std::max(scratch_bytes_, HostWeightSlab::aligned_bytes(operation->scratch_bytes));
            if (stored != operation->input_dtype) {
                needs_conversion_ = true;
                minimum_window_bytes_ = std::max(minimum_window_bytes_, width);
            }
            Transform transform{operation, entry->shape, {}};
            for (const auto& output : operation->outputs) {
                if (output.weight_key.empty() || !names.insert(output.weight_key).second)
                    throw std::invalid_argument("duplicate host transform output");
                std::size_t elements = 1;
                for (const auto size : output.shape) {
                    if (size < 0) throw std::invalid_argument("negative host transform output extent");
                    elements = checked_resource_mul(elements, static_cast<std::size_t>(size));
                }
                const auto bytes = checked_resource_mul(elements, c10::elementSize(output.dtype));
                const auto identity = operation->source_key + ":transform=" + operation->identity;
                const auto [found, inserted] = representation.emplace(output.weight_key, std::pair{identity, output.dtype});
                if (!inserted && found->second != std::pair{identity, output.dtype})
                    throw std::invalid_argument("host transformed representation changes between blocks");
                if (!inserted && represented_shapes.at(output.weight_key) != output.shape)
                    throw std::invalid_argument("host transformed shape changes between blocks");
                if (inserted) represented_shapes.emplace(output.weight_key, output.shape);
                if (inserted) represented_bytes_ = checked_resource_add(represented_bytes_, HostWeightSlab::aligned_bytes(bytes));
                const auto offset = HostWeightSlab::aligned_bytes(block.bytes);
                transform.output_indices.push_back(block.tensors.size());
                block.tensors.push_back({{operation->source_key, output.weight_key, output.dtype},
                    output.shape, offset, bytes, true});
                block.bytes = checked_resource_add(offset, bytes);
            }
            block.transforms.push_back(std::move(transform));
        }
        block.bytes = HostWeightSlab::aligned_bytes(block.bytes);
        slot_bytes_ = std::max(slot_bytes_, block.bytes);
        blocks_.push_back(std::move(block));
    }
    if (!slot_bytes_) throw std::invalid_argument("host block manifest has no weight storage");
}

HostBlockManifest::HostBlockManifest(std::string identity, const Weights& weights,
    const std::vector<HostBlockDescriptor>& blocks) : identity_(std::move(identity)) {
    if (identity_.empty() || blocks.empty())
        throw std::invalid_argument("resident host block manifest is empty");
    std::set<std::string> represented;
    for (const auto& descriptor : blocks) {
        if (!descriptor.transforms.empty())
            throw std::invalid_argument("resident host manifest requires already transformed tensor descriptors");
        Block block;
        block.name = descriptor.name;
        std::set<std::string> names;
        for (const auto& tensor : descriptor.tensors) {
            const auto* value = weights.get(tensor.weight_key);
            if (!value || !value->device().is_cpu() || value->scalar_type() != tensor.dtype
                || !names.insert(tensor.weight_key).second)
                throw std::invalid_argument("resident host block metadata mismatch: " + tensor.weight_key);
            const auto offset = HostWeightSlab::aligned_bytes(block.bytes);
            const auto bytes = static_cast<std::size_t>(value->nbytes());
            block.tensors.push_back({tensor, value->sizes().vec(), offset, bytes});
            block.bytes = checked_resource_add(offset, bytes);
            if (represented.insert(tensor.weight_key).second)
                represented_bytes_ = checked_resource_add(represented_bytes_, HostWeightSlab::aligned_bytes(bytes));
        }
        block.bytes = HostWeightSlab::aligned_bytes(block.bytes);
        slot_bytes_ = std::max(slot_bytes_, block.bytes);
        blocks_.push_back(std::move(block));
    }
}

std::size_t HostBlockManifest::funded_bytes(std::size_t slots, std::size_t window_bytes) const {
    if (!slots || (needs_conversion_ && window_bytes < minimum_window_bytes_))
        throw std::invalid_argument("host block window cannot execute its declared conversion");
    return checked_resource_mul(slots, checked_resource_add(checked_resource_add(slot_bytes_,
        needs_conversion_ ? HostWeightSlab::aligned_bytes(window_bytes) : 0),
        checked_resource_add(input_bytes_, scratch_bytes_)));
}

namespace {
std::future<HostBlockLease> failed(std::exception_ptr error) {
    std::promise<HostBlockLease> promise;
    promise.set_exception(std::move(error));
    return promise.get_future();
}
class ResidentSource final : public HostBlockSource {
public:
    ResidentSource(std::shared_ptr<const HostBlockManifest> manifest,
                   std::shared_ptr<const Weights> weights)
        : manifest_(std::move(manifest)), weights_(std::move(weights)) {
        if (!manifest_ || !weights_) throw std::invalid_argument("resident host blocks require owned weights");
        for (const auto& block : manifest_->blocks()) for (const auto& tensor : block.tensors) {
            const auto* value = weights_->get(tensor.identity.weight_key);
            if (!value || value->sizes().vec() != tensor.shape ||
                value->scalar_type() != tensor.identity.dtype || !value->device().is_cpu())
                throw std::logic_error("resident host block differs from immutable manifest");
        }
    }
    const HostBlockManifest& manifest() const noexcept override { return *manifest_; }
    bool paged() const noexcept override { return false; }
    std::shared_ptr<const Weights> resident_weights() const noexcept override { return weights_; }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const override {
        weights_->for_each_host_alloc(visit);
    }
    std::size_t capacity() const noexcept override { return manifest_->blocks().size(); }
    void retain_after_failed_copy() noexcept override {}
    std::future<HostBlockLease> request(std::size_t block) override {
        try {
            (void)manifest_->blocks().at(block);
            std::promise<HostBlockLease> promise;
            promise.set_value({block, weights_});
            return promise.get_future();
        } catch (...) { return failed(std::current_exception()); }
    }
private:
    std::shared_ptr<const HostBlockManifest> manifest_;
    std::shared_ptr<const Weights> weights_;
};

struct PagedState {
    struct Slot {
        std::shared_ptr<HostWeightSlab> weights, window, input, scratch_backing;
        std::unique_ptr<HostTensorScratch> scratch;
        bool busy = false;
    };
    std::shared_ptr<const HostBlockManifest> manifest;
    std::vector<Slot> slots;
    HostBlockSource::AttemptAlive alive;
    std::mutex mutex;
    std::atomic<bool> cancelled{false};
    std::atomic<std::shared_ptr<PagedState>> retained_after_failed_copy;
    bool current() const { return !cancelled.load() && alive(); }
};
struct SlotHold {
    std::shared_ptr<PagedState> state;
    std::size_t index;
    ~SlotHold() {
        if (!state) return;
        std::lock_guard lock(state->mutex);
        state->slots[index].busy = false;
    }
};
class PagedSource final : public HostBlockSource {
public:
    PagedSource(std::shared_ptr<const HostBlockManifest> manifest, std::size_t slots,
        std::size_t window_bytes, const Allocate& allocate, Submit submit, AttemptAlive alive)
        : state_(std::make_shared<PagedState>()), submit_(std::move(submit)) {
        if (!manifest || !manifest->header() || manifest->source().empty() || !allocate || !submit_ || !alive)
            throw std::invalid_argument("bounded host source requires funding and CPU executor");
        (void)manifest->funded_bytes(slots, window_bytes);
        state_->manifest = std::move(manifest);
        state_->alive = std::move(alive);
        state_->slots.reserve(slots);
        const auto storage = [&](std::size_t bytes) {
            auto claim = allocate(HostWeightSlab::aligned_bytes(bytes));
            if (!claim) throw std::logic_error("host block allocation has no funding claim");
            auto slab = HostWeightSlab::make(bytes, std::move(claim));
            if (!slab) throw std::bad_alloc();
            return slab;
        };
        for (std::size_t i = 0; i < slots; ++i) {
            auto weights = storage(state_->manifest->slot_bytes());
            auto window = state_->manifest->needs_conversion() ? storage(window_bytes) : nullptr;
            auto input = state_->manifest->input_bytes() ? storage(state_->manifest->input_bytes()) : nullptr;
            auto scratch_backing = state_->manifest->scratch_bytes() ? storage(state_->manifest->scratch_bytes()) : nullptr;
            auto scratch = scratch_backing ? std::make_unique<HostTensorScratch>(scratch_backing) : nullptr;
            state_->slots.push_back({std::move(weights), std::move(window), std::move(input),
                std::move(scratch_backing), std::move(scratch), false});
        }
    }
    // (its owner tore it down: a read still in flight publishes nothing)
    ~PagedSource() override {
        std::lock_guard lock(state_->mutex);
        state_->cancelled.store(true);
    }
    const HostBlockManifest& manifest() const noexcept override { return *state_->manifest; }
    bool paged() const noexcept override { return true; }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const override {
        // Slot storage is immutable after construction. Do not hold the slot
        // mutex while calling a ledger visitor with its own lock ordering.
        for (const auto& slot : state_->slots) {
            visit(slot.weights.get(), slot.weights->capacity(), slot.weights->accounting_owner());
            if (slot.window)
                visit(slot.window.get(), slot.window->capacity(), slot.window->accounting_owner());
            for (const auto& backing : {slot.input, slot.scratch_backing})
                if (backing) visit(backing.get(), backing->capacity(), backing->accounting_owner());
        }
    }
    std::size_t capacity() const noexcept override { return state_->slots.size(); }
    void retain_after_failed_copy() noexcept override {
        state_->cancelled.store(true);
        state_->retained_after_failed_copy.store(state_);
    }
    std::future<HostBlockLease> request(std::size_t block) override {
        try {
            (void)state_->manifest->blocks().at(block);
            auto hold = std::make_shared<SlotHold>();
            // Do not arm the return token until a slot has actually been taken.
            std::size_t index = state_->slots.size();
            if (!state_->current()) throw JobFailure(ErrorReason::Displaced, "host block attempt retired");
            {
                std::lock_guard lock(state_->mutex);
                if (state_->cancelled.load()) throw JobFailure(ErrorReason::Displaced, "host block source cancelled");
                for (std::size_t i = 0; i < state_->slots.size(); ++i)
                    if (!state_->slots[i].busy) { index = i; break; }
                if (index == state_->slots.size())
                    throw std::runtime_error("host block lookahead exceeded its funded slots");
                state_->slots[index].busy = true;
                hold->state = state_; hold->index = index;
            }
            auto promise = std::make_shared<std::promise<HostBlockLease>>();
            auto future = promise->get_future();
            const auto requesting_thread = std::this_thread::get_id();
            submit_([hold = std::move(hold), promise, block, requesting_thread]() mutable {
                try {
                    if (std::this_thread::get_id() == requesting_thread)
                        throw std::logic_error("host block preparation cannot execute inline on the requesting lane");
                    torch::NoGradGuard no_grad;
                    CpuPreparationThreadScope local_tensor_work;
                    const auto state_owner = hold->state;
                    auto& state = *state_owner;
                    if (!state.current()) throw JobFailure(ErrorReason::Displaced, "host block attempt retired");
                    const auto& descriptor = state.manifest->blocks()[block];
                    const auto& slot = state.slots[hold->index];
                    const auto disk_permit = model_loader_gate().acquire();
                    if (!state.current())
                        throw JobFailure(ErrorReason::Displaced,
                                         "host block attempt retired while waiting for source admission");
                    SafetensorsReadSession reader(state.manifest->source(), state.manifest->header());
                    auto weights = std::make_shared<Weights>(state.manifest->identity(), "",
                        descriptor.tensors.empty() ? c10::kHalf : descriptor.tensors.front().identity.dtype,
                        state.manifest->header()->home_node());
                    weights->retain_storage(slot.weights);
                    for (const auto& tensor : descriptor.tensors) {
                        if (tensor.derived) continue;
                        if (!state.current()) throw JobFailure(ErrorReason::Displaced, "host block attempt retired");
                        auto value = torch::from_blob(slot.weights->data() + tensor.offset, tensor.shape,
                            [hold](void*) {}, torch::TensorOptions().device(torch::kCPU).dtype(tensor.identity.dtype));
                        reader.read_into(tensor.identity.source_key, value, slot.window);
                        weights->insert(tensor.identity.weight_key, std::move(value));
                    }
                    for (const auto& transform : descriptor.transforms) {
                        if (!state.current())
                            throw JobFailure(ErrorReason::Displaced, "host transform attempt retired");
                        if (!slot.input || !slot.scratch)
                            throw std::logic_error("host transform has no funded input/scratch backing");
                        const auto& operation = *transform.operation;
                        auto input = torch::from_blob(slot.input->data(), transform.input_shape,
                            [hold](void*) {}, torch::TensorOptions().device(torch::kCPU).dtype(operation.input_dtype));
                        reader.read_into(operation.source_key, input, slot.window);
                        std::vector<torch::Tensor> outputs;
                        outputs.reserve(transform.output_indices.size());
                        for (const auto index : transform.output_indices) {
                            const auto& tensor = descriptor.tensors.at(index);
                            auto output = torch::from_blob(slot.weights->data() + tensor.offset, tensor.shape,
                                [hold](void*) {}, torch::TensorOptions().device(torch::kCPU).dtype(tensor.identity.dtype));
                            weights->insert(tensor.identity.weight_key, output);
                            outputs.push_back(std::move(output));
                        }
                        HostTensorAllocationScope expression(*slot.scratch);
                        operation.apply(input, outputs);
                    }
                    reader.verify_complete();
                    weights->finalize();
                    // Only result tensor aliases own the slot when readiness
                    // becomes visible. A fast consumer may recycle it before
                    // this producer closure has returned.
                    hold.reset();
                    if (!state.current())
                        throw JobFailure(ErrorReason::Displaced, "host block attempt retired before publication");
                    {
                        std::lock_guard lock(state.mutex);
                        if (state.cancelled.load())
                            throw JobFailure(ErrorReason::Displaced, "host block source cancelled before publication");
                        promise->set_value({block, std::move(weights)});
                    }
                } catch (...) { promise->set_exception(std::current_exception()); }
            });
            return future;
        } catch (...) { return failed(std::current_exception()); }
    }
private:
    std::shared_ptr<PagedState> state_;
    Submit submit_;
};
} // namespace

std::shared_ptr<HostBlockSource> HostBlockSource::resident(
    std::shared_ptr<const HostBlockManifest> manifest, std::shared_ptr<const Weights> weights) {
    return std::make_shared<ResidentSource>(std::move(manifest), std::move(weights));
}
std::shared_ptr<HostBlockSource> HostBlockSource::bounded(
    std::shared_ptr<const HostBlockManifest> manifest, std::size_t slots,
    std::size_t window_bytes, const Allocate& allocate, Submit submit, AttemptAlive alive) {
    return std::make_shared<PagedSource>(std::move(manifest), slots, window_bytes,
        allocate, std::move(submit), std::move(alive));
}
} // namespace foxburrow
