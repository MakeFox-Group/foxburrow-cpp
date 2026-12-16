#include "foxburrow/size_class.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/convolution_layout.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/kernel_tuning.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/train_autograd.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cudnn/Handle.h>
#include <ATen/native/ConvUtils.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cudnn.h>
#include <cublas_api.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <optional>
#include <set>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sstream>
#include <thread>
#include <utility>

namespace foxburrow {
namespace {
void checked(cudnnStatus_t status, const char* operation) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string("managed convolution ") + operation + ": " +
                                 cudnnGetErrorString(status));
}

// Own the descriptor before creating a native resource. A failed destroy keeps
// its preallocated node reachable without allocating on an error path.
class Descriptor {
    struct Node { cudnnBackendDescriptor_t raw = nullptr; Node* next = nullptr; };
    struct Delete {
        void operator()(Node* node) const noexcept {
            if (!node) return;
            if (!node->raw || cudnnBackendDestroyDescriptor(node->raw) == CUDNN_STATUS_SUCCESS) {
                delete node;
                return;
            }
            static std::atomic<Node*> retained{nullptr};
            auto* head = retained.load(std::memory_order_relaxed);
            do { node->next = head; }
            while (!retained.compare_exchange_weak(head, node,
                std::memory_order_release, std::memory_order_relaxed));
        }
    };
    std::unique_ptr<Node, Delete> node_;
public:
    explicit Descriptor(cudnnBackendDescriptorType_t type) : node_(new Node) {
        checked(cudnnBackendCreateDescriptor(type, &node_->raw), "descriptor creation");
    }
    Descriptor(Descriptor&&) noexcept = default;
    Descriptor& operator=(Descriptor&&) noexcept = default;
    cudnnBackendDescriptor_t get() const noexcept { return node_->raw; }
    void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
             std::int64_t count, const void* values) const {
        checked(cudnnBackendSetAttribute(get(), name, type, count, values), "descriptor attribute");
    }
    void finalize() const { checked(cudnnBackendFinalize(get()), "descriptor finalization"); }
    void descriptor(cudnnBackendAttributeName_t name, const Descriptor& value) const {
        const auto raw = value.get();
        set(name, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &raw);
    }
};

std::vector<std::int64_t> packed_strides(const std::vector<std::int64_t>& shape) {
    std::vector<std::int64_t> result(shape.size(), 1);
    std::size_t product = 1;
    for (std::size_t index = shape.size(); index-- > 0;) {
        if (shape[index] <= 0) throw std::invalid_argument("convolution dimensions must be positive");
        if (product > static_cast<std::size_t>(INT64_MAX))
            throw std::overflow_error("convolution stride overflow");
        result[index] = static_cast<std::int64_t>(product);
        product = checked_resource_mul(product, static_cast<std::size_t>(shape[index]));
    }
    return result;
}

ConvolutionGeometry canonical(ConvolutionGeometry geometry) {
    const auto rank = geometry.input_shape.size();
    const auto item = static_cast<std::int64_t>(c10::elementSize(geometry.dtype));
    for (auto* alignment : {&geometry.input_alignment, &geometry.weight_alignment}) {
        if (*alignment == 0) *alignment = item;
        if (*alignment < item || *alignment > 32 || (*alignment & (*alignment - 1)))
            throw std::invalid_argument("invalid convolution tensor alignment");
    }
    if (rank < 3 || rank > 5 || geometry.weight_shape.size() != rank || geometry.groups <= 0)
        throw std::invalid_argument("unsupported convolution rank or group count");
    (void)packed_strides(geometry.input_shape);
    (void)packed_strides(geometry.weight_shape);
    auto expand = [rank](std::vector<std::int64_t>& values) {
        if (values.size() == 1) values.resize(rank - 2, values.front());
        if (values.size() != rank - 2) throw std::invalid_argument("invalid convolution spatial parameters");
    };
    expand(geometry.stride); expand(geometry.padding); expand(geometry.dilation);
    expand(geometry.output_padding);
    if (geometry.input_strides.empty()) geometry.input_strides = packed_strides(geometry.input_shape);
    if (geometry.weight_strides.empty()) geometry.weight_strides = packed_strides(geometry.weight_shape);
    if (geometry.input_strides.size() != rank || geometry.weight_strides.size() != rank)
        throw std::invalid_argument("invalid convolution tensor strides");
    for (std::size_t axis = 0; axis < rank; ++axis) {
        if (geometry.input_shape[axis] != 1 && geometry.input_strides[axis] <= 0)
            throw std::invalid_argument("convolution requires positive input strides");
        if (geometry.weight_shape[axis] != 1 && geometry.weight_strides[axis] <= 0)
            throw std::invalid_argument("convolution requires positive filter strides");
    }
    for (std::size_t axis = 0; axis + 2 < rank; ++axis) {
        if (geometry.stride[axis] <= 0 || geometry.dilation[axis] <= 0 ||
            geometry.padding[axis] < 0 || geometry.output_padding[axis] < 0)
            throw std::invalid_argument("invalid convolution spatial parameter value");
        if (geometry.transposed && geometry.output_padding[axis] >= geometry.stride[axis] &&
            geometry.output_padding[axis] >= geometry.dilation[axis])
            throw std::invalid_argument("invalid transposed convolution output padding");
    }
    const auto input_channels = geometry.input_shape[1];
    const auto grouped_channels = checked_resource_mul(
        static_cast<std::size_t>(geometry.weight_shape[1]), static_cast<std::size_t>(geometry.groups));
    if ((!geometry.transposed && static_cast<std::size_t>(input_channels) != grouped_channels) ||
        (geometry.transposed && input_channels != geometry.weight_shape[0]) ||
        input_channels % geometry.groups || geometry.weight_shape[0] % geometry.groups)
        throw std::invalid_argument("convolution channel/group mismatch");
    return geometry;
}

std::vector<std::int64_t> output_dimensions(const ConvolutionGeometry& geometry) {
    auto output = geometry.input_shape;
    output[1] = geometry.transposed
        ? static_cast<std::int64_t>(checked_resource_mul(
            static_cast<std::size_t>(geometry.weight_shape[1]), static_cast<std::size_t>(geometry.groups)))
        : geometry.weight_shape[0];
    for (std::size_t axis = 0; axis + 2 < output.size(); ++axis) {
        const auto receptive = checked_resource_add(1, checked_resource_mul(
            static_cast<std::size_t>(geometry.dilation[axis]),
            static_cast<std::size_t>(geometry.weight_shape[axis + 2] - 1)));
        const auto pad = checked_resource_mul(2, static_cast<std::size_t>(geometry.padding[axis]));
        std::size_t extent;
        if (geometry.transposed) {
            extent = checked_resource_add(checked_resource_add(checked_resource_mul(
                static_cast<std::size_t>(geometry.input_shape[axis + 2] - 1),
                static_cast<std::size_t>(geometry.stride[axis])), receptive),
                static_cast<std::size_t>(geometry.output_padding[axis]));
            if (extent <= pad) throw std::invalid_argument("empty transposed convolution output");
            extent -= pad;
        } else {
            extent = checked_resource_add(static_cast<std::size_t>(geometry.input_shape[axis + 2]), pad);
            if (extent < receptive) throw std::invalid_argument("empty convolution output");
            extent = (extent - receptive) / static_cast<std::size_t>(geometry.stride[axis]) + 1;
        }
        if (extent > static_cast<std::size_t>(INT64_MAX)) throw std::overflow_error("convolution output overflow");
        output[axis + 2] = static_cast<std::int64_t>(extent);
    }
    return output;
}

std::string geometry_key(int device, const ConvolutionGeometry& geometry) {
    std::string key;
    auto add = [&key](std::int64_t value) {
        key.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    add(device); add(static_cast<std::int64_t>(geometry.dtype)); add(geometry.groups);
    add(geometry.transposed); add(geometry.deterministic); add(geometry.allow_tf32);
    add(geometry.input_alignment); add(geometry.weight_alignment);
    for (const auto* values : {&geometry.input_shape, &geometry.weight_shape,
         &geometry.input_strides, &geometry.weight_strides, &geometry.stride,
         &geometry.padding, &geometry.dilation, &geometry.output_padding}) {
        add(static_cast<std::int64_t>(values->size()));
        for (std::size_t axis = 0; axis < values->size(); ++axis) {
            const bool unused_input = values == &geometry.input_strides && geometry.input_shape[axis] == 1;
            const bool unused_weight = values == &geometry.weight_strides && geometry.weight_shape[axis] == 1;
            add(unused_input || unused_weight ? 0 : values->at(axis));
        }
    }
    // Input singleton strides must not merge plans with different physical
    // output layouts (for example a transposed convolution expands that axis).
    const auto output = output_dimensions(geometry);
    const auto strides = convolution_output_strides(geometry.input_strides, output);
    for (std::size_t axis = 0; axis < output.size(); ++axis)
        add(output[axis] == 1 ? 0 : strides[axis]);
    return key;
}

cudnnDataType_t cudnn_type(c10::ScalarType dtype) {
    switch (dtype) {
        case c10::ScalarType::Half: return CUDNN_DATA_HALF;
        case c10::ScalarType::BFloat16: return CUDNN_DATA_BFLOAT16;
        case c10::ScalarType::Float: return CUDNN_DATA_FLOAT;
        case c10::ScalarType::Double: return CUDNN_DATA_DOUBLE;
        default: throw std::invalid_argument("unsupported convolution dtype");
    }
}

Descriptor tensor_descriptor(std::vector<std::int64_t> shape,
    std::vector<std::int64_t> strides, c10::ScalarType dtype, std::int64_t id,
    std::int64_t alignment) {
    if (shape.size() == 3) { shape.push_back(1); strides.push_back(1); }
    Descriptor descriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    const auto type = cudnn_type(dtype);
    descriptor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &type);
    descriptor.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, static_cast<std::int64_t>(shape.size()), shape.data());
    descriptor.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, static_cast<std::int64_t>(strides.size()), strides.data());
    descriptor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &id);
    descriptor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
    descriptor.finalize();
    return descriptor;
}

// ONE per device, for the life of the process. Finalizing a DEVICEPROP
// descriptor makes cuDNN load a CUDA module (cuModuleLoadData from
// DeviceProperty::finalize_internal) that is never unloaded. Built per plan
// preparation and per (plan, thread) deserialization, that was ~10,000 new
// modules an hour on glucose's video cards: 101,127 modules on cuda:0 after
// 3.5 h, then cuModuleGetFunction OUT_OF_MEMORY, cuBLAS launches refused
// (54 KiB dynamic smem), CUBLAS_STATUS_INTERNAL_ERROR on every job and a
// restart-required exit (2026-09-22 18:46 and 2026-09-23 01:33). A finalized
// descriptor is immutable; it is only read as an attribute.
const Descriptor& device_properties(int device) {
    static std::mutex mutex;
    static std::map<int, std::unique_ptr<Descriptor>> cache;
    std::lock_guard lock(mutex);
    auto& slot = cache[device];
    if (!slot) {
        auto descriptor = std::make_unique<Descriptor>(CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR);
        const auto index = static_cast<std::int32_t>(device);
        descriptor->set(CUDNN_ATTR_DEVICEPROP_DEVICE_ID, CUDNN_TYPE_INT32, 1, &index);
        descriptor->finalize();
        slot = std::move(descriptor);
    }
    return *slot;
}

bool sm120_convolution_errata(int device) {
    // Match the sm_120 engine 58/63 exclusion in ATen/native/cudnn/Conv_v8.cpp.
    // Those tactics can issue illegal accesses with cuBLAS before 13.6.1.
    // Query loaded libraries: headers alone cannot establish runtime safety.
    static const bool affected_libraries = [] {
        if (cudnnGetVersion() < 92300) return false;
        int major = 0, minor = 0, patch = 0;
        if (cublasGetProperty(MAJOR_VERSION, &major) != CUBLAS_STATUS_SUCCESS ||
            cublasGetProperty(MINOR_VERSION, &minor) != CUBLAS_STATUS_SUCCESS ||
            cublasGetProperty(PATCH_LEVEL, &patch) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cannot query cuBLAS convolution errata version");
        return major < 13 || (major == 13 && (minor < 6 || (minor == 6 && patch < 1)));
    }();
    if (!affected_libraries) return false;
    const auto* properties = at::cuda::getDeviceProperties(device);
    return properties->major == 12 && properties->minor == 0;
}

bool allowed_engine(const Descriptor& config, const ConvolutionGeometry& geometry,
                    bool exclude_sm120_engines) {
    Descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    auto engine_raw = engine.get();
    std::int64_t count = 0;
    checked(cudnnBackendGetAttribute(config.get(), CUDNN_ATTR_ENGINECFG_ENGINE,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &count, &engine_raw), "engine query");
    if (exclude_sm120_engines) {
        std::int64_t index = -1;
        checked(cudnnBackendGetAttribute(engine.get(), CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
            CUDNN_TYPE_INT64, 1, &count, &index), "engine index");
        if (count != 1) throw std::runtime_error("invalid cuDNN engine index");
        if (index == (geometry.transposed ? 63 : 58)) return false;
    }
    std::array<cudnnBackendNumericalNote_t, CUDNN_NUMERICAL_NOTE_TYPE_COUNT> notes{};
    checked(cudnnBackendGetAttribute(engine.get(), CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
        CUDNN_TYPE_NUMERICAL_NOTE, static_cast<std::int64_t>(notes.size()), &count, notes.data()), "numerical notes");
    for (std::int64_t index = 0; index < count; ++index) {
        const auto note = notes.at(static_cast<std::size_t>(index));
        if (note == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS ||
            (geometry.deterministic && note == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC) ||
            (!geometry.allow_tf32 && geometry.dtype == c10::ScalarType::Float &&
             note == CUDNN_NUMERICAL_NOTE_TENSOR_CORE)) return false;
    }
    return true;
}

// The engine's numerical notes as a bit set (bit = cudnnBackendNumericalNote_t).
std::uint64_t numerical_notes(const Descriptor& config) {
    Descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    auto engine_raw = engine.get();
    std::int64_t count = 0;
    checked(cudnnBackendGetAttribute(config.get(), CUDNN_ATTR_ENGINECFG_ENGINE,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &count, &engine_raw), "engine query");
    std::array<cudnnBackendNumericalNote_t, CUDNN_NUMERICAL_NOTE_TYPE_COUNT> notes{};
    checked(cudnnBackendGetAttribute(engine.get(), CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
        CUDNN_TYPE_NUMERICAL_NOTE, static_cast<std::int64_t>(notes.size()), &count, notes.data()), "numerical notes");
    std::uint64_t mask = 0;
    for (std::int64_t index = 0; index < count; ++index)
        mask |= std::uint64_t{1} << static_cast<unsigned>(notes.at(static_cast<std::size_t>(index)));
    return mask;
}

std::string hex(const std::string& bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string text;
    text.reserve(bytes.size() * 2);
    for (const unsigned char byte : bytes) {
        text.push_back(digits[byte >> 4]);
        text.push_back(digits[byte & 15]);
    }
    return text;
}

std::size_t workspace_size(const Descriptor& plan) {
    std::int64_t bytes = 0, count = 0;
    checked(cudnnBackendGetAttribute(plan.get(), CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
        CUDNN_TYPE_INT64, 1, &count, &bytes), "workspace query");
    if (count != 1 || bytes < 0) throw std::runtime_error("invalid cuDNN plan workspace size");
    return static_cast<std::size_t>(bytes);
}

std::string serialize(const Descriptor& plan) {
    std::int64_t count = 0;
    checked(cudnnBackendGetAttribute(plan.get(), CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION,
        CUDNN_TYPE_CHAR, 0, &count, nullptr), "serialized plan size");
    if (count <= 0) throw std::runtime_error("empty cuDNN serialized plan");
    std::string json(static_cast<std::size_t>(count), '\0');
    checked(cudnnBackendGetAttribute(plan.get(), CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION,
        CUDNN_TYPE_CHAR, count, &count, json.data()), "plan serialization");
    return json;
}

Descriptor deserialize(int device, const std::string& json) {
    const auto& properties = device_properties(device);
    Descriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    plan.descriptor(CUDNN_ATTR_EXECUTION_PLAN_DEVICEPROP, properties);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, CUDNN_TYPE_CHAR,
             static_cast<std::int64_t>(json.size()), json.data());
    plan.finalize();
    return plan;
}

struct CacheEntry {
    std::weak_ptr<const ConvolutionPlan> plan;
    std::shared_future<std::shared_ptr<const ConvolutionPlan>> preparing;
};
std::mutex cache_mutex;
std::map<std::string, CacheEntry> plan_cache;

// ANOTHER THREAD'S CAPTURE IS NOT THIS CONVOLUTION'S FAILURE. No driver call
// is legal on any thread while a CUDA graph is being captured anywhere in the
// process, so the driver claim below is refused for that fraction of a second,
// on every card. Refused, it used to throw, and the stage that happened to
// need a new convolution at that moment failed with its job: a generation on
// one card, because a training job on another was capturing its step
// (glucose 2026-10-08 15:05, jobs 33134064 and 33134065; training captures a
// graph for every bucket shape of every segment). It waits for the capture to
// end instead (VmmSpace::await_foreign_capture, two seconds a capture; a few
// of them, since a training segment captures one graph after another). The
// capturing thread itself does not wait: what it executes had to be prepared
// before its capture began, and that error stays.
void wait_out_foreign_capture() {
    for (int round = 0; round < 4 && fb::VmmSpace::capture_gate_up(); ++round)
        if (!fb::VmmSpace::await_foreign_capture()) return;
}
}

// Executable candidates, in order: [0] is cuDNN's instant-heuristic pick (the
// only one outside a kernel_tuning::Scope); the rest need no more workspace and
// carry no numerical note [0] lacks (kernel_tuning.hpp). `workspace` is [0]'s,
// the declared bound for every candidate.
static std::vector<std::size_t> workspaces_of(const std::vector<Descriptor>& selected) {
    std::vector<std::size_t> sizes;
    for (const auto& plan : selected) sizes.push_back(workspace_size(plan));
    return sizes;
}
static std::vector<std::string> serialize_all(const std::vector<Descriptor>& selected) {
    std::vector<std::string> plans;
    for (const auto& plan : selected) plans.push_back(serialize(plan));
    return plans;
}

struct ConvolutionPlan::Impl : fb::VmmSpace::DeferredRelease {
    fb::Arena& arena;
    const int device;
    const ConvolutionGeometry geometry;
    const std::vector<std::int64_t> output;
    const std::vector<std::size_t> workspaces;
    const std::size_t workspace;
    const std::vector<std::string> serialized;
    // Device-independent geometry + limit, the key a measured choice persists under.
    const std::string tuning_key;
    const std::size_t limit;   // the workspace limit it was prepared under
    const bool tuned;          // prepared inside a measuring kernel_tuning::Scope
    // Index of the candidate executions use; -1 until measured (they use [0] meanwhile).
    mutable std::atomic<int> chosen;
    mutable std::atomic<bool> measuring{false};
    mutable std::mutex executions_mutex;
    // Per thread, one lazily deserialized executable per candidate.
    mutable std::map<std::thread::id, std::vector<std::shared_ptr<Descriptor>>> executions;
    Impl(fb::Arena& physical, int index, ConvolutionGeometry shape,
         std::vector<std::int64_t> result, const std::vector<Descriptor>& selected, std::string key, int choice,
         std::size_t workspace_limit, bool measured)
        : arena(physical), device(index), geometry(std::move(shape)),
          output(std::move(result)), workspaces(workspaces_of(selected)),
          workspace(workspaces.at(0)), serialized(serialize_all(selected)),
          tuning_key(std::move(key)), limit(workspace_limit), tuned(measured), chosen(choice) {
        dispose = [](fb::VmmSpace::DeferredRelease* node) noexcept {
            auto* state = static_cast<Impl*>(node);
            try {
                c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(state->device));
                delete state;
            } catch (...) {
                poison_device(state->device);
                state->arena.mark_completion_failed();
                // The node still owns all native descriptors and remains held.
                static std::atomic<Impl*> retained{nullptr};
                auto* head = retained.load(std::memory_order_relaxed);
                do { state->next = head; }
                while (!retained.compare_exchange_weak(head, state,
                    std::memory_order_release, std::memory_order_relaxed));
            }
        };
    }
};

ConvolutionPlan::ConvolutionPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ConvolutionPlan::~ConvolutionPlan() { if (auto* state = impl_.release()) state->arena.defer_release(state); }
std::size_t ConvolutionPlan::workspace_bytes() const noexcept { return aligned_device_tensor_bytes(impl_->workspace); }
const std::vector<std::int64_t>& ConvolutionPlan::output_shape() const noexcept { return impl_->output; }
const ConvolutionGeometry& ConvolutionPlan::geometry() const noexcept { return impl_->geometry; }
std::size_t ConvolutionPlan::workspace_limit() const noexcept { return impl_->limit; }
bool ConvolutionPlan::tuned() const noexcept { return impl_->tuned; }
bool ConvolutionPlan::matches(int device, const ConvolutionGeometry& geometry) const {
    const auto& state = *impl_;
    const auto& expected = state.geometry;
    if (device != state.device || geometry.dtype != expected.dtype ||
        geometry.groups != expected.groups || geometry.transposed != expected.transposed ||
        geometry.deterministic != expected.deterministic || geometry.allow_tf32 != expected.allow_tf32 ||
        geometry.input_shape != expected.input_shape || geometry.weight_shape != expected.weight_shape)
        return false;
    const auto item = static_cast<std::int64_t>(c10::elementSize(geometry.dtype));
    if ((geometry.input_alignment ? geometry.input_alignment : item) < expected.input_alignment ||
        (geometry.weight_alignment ? geometry.weight_alignment : item) < expected.weight_alignment) return false;
    // This is an execution hot path: comparing every declared plan must not
    // rebuild validated geometry, output dimensions and an allocated cache key.
    const auto spatial_equal = [](const auto& incoming, const auto& declared) {
        if (incoming.size() != 1 && incoming.size() != declared.size()) return false;
        for (std::size_t axis = 0; axis < declared.size(); ++axis)
            if (incoming[incoming.size() == 1 ? 0 : axis] != declared[axis]) return false;
        return true;
    };
    if (!spatial_equal(geometry.stride, expected.stride) ||
        !spatial_equal(geometry.padding, expected.padding) ||
        !spatial_equal(geometry.dilation, expected.dilation) ||
        !spatial_equal(geometry.output_padding, expected.output_padding)) return false;
    const auto strides_equal = [](const auto& shape, const auto& incoming, const auto& declared) {
        if (!incoming.empty() && incoming.size() != shape.size()) return false;
        std::int64_t packed = 1;
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            const auto stride = incoming.empty() ? packed : incoming[axis];
            if (shape[axis] != 1 && stride != declared[axis]) return false;
            // The declared shape has already passed checked planning.
            if (incoming.empty() && axis) packed *= shape[axis];
        }
        return true;
    };
    if (!strides_equal(expected.input_shape, geometry.input_strides, expected.input_strides) ||
        !strides_equal(expected.weight_shape, geometry.weight_strides, expected.weight_strides)) return false;
    // A singleton channel axis can expand in a transposed convolution. Its
    // otherwise irrelevant stride still selects the physical output layout.
    if (state.output.size() >= 4 && state.output[1] != 1 &&
        std::any_of(state.output.begin() + 2, state.output.end(), [](auto extent) { return extent != 1; })) {
        const bool incoming_channels_last = geometry.input_strides.empty()
            ? std::all_of(expected.input_shape.begin() + 2, expected.input_shape.end(),
                          [](auto extent) { return extent == 1; })
            : geometry.input_strides[1] == 1;
        if (incoming_channels_last != (expected.input_strides[1] == 1)) return false;
    }
    return true;
}

std::shared_ptr<const ConvolutionPlan> prepare_convolution(
    int device, const ConvolutionGeometry& requested, std::size_t limit) {
    auto geometry = canonical(requested);
    auto key = geometry_key(device, geometry);
    key.append(reinterpret_cast<const char*>(&limit), sizeof(limit));
    // (A plan built with measured engine choices -- inside the SDXL UNet's kernel_tuning
    // scope, measuring on -- is keyed apart: another caller of the same geometry outside
    // that scope gets the plain plan it always had, never the measured engine.)
    key.push_back(kernel_tuning::measuring() && kernel_tuning::active() ? 'm' : '-');
    std::shared_future<std::shared_ptr<const ConvolutionPlan>> waiting;
    std::shared_ptr<std::promise<std::shared_ptr<const ConvolutionPlan>>> producer;
    // A capture on another thread is waited out BEFORE this thread becomes
    // the key's producer: a producer asleep for the capture would hold up
    // everyone waiting on its future, the capturing thread among them.
    bool waited = false;
    for (;;) {
        {
            std::lock_guard lock(cache_mutex);
            auto& entry = plan_cache[key];
            if (auto ready = entry.plan.lock()) return ready;
            if (entry.preparing.valid()) {
                // The capturing thread never waits for a plan: the producer
                // cannot finish before the capture ends.
                if (fb::VmmSpace::capture_gate_owned())
                    throw std::runtime_error("convolution planning device is unavailable or capturing");
                waiting = entry.preparing;
            } else if (waited || !fb::VmmSpace::capture_gate_up() || fb::VmmSpace::capture_gate_owned()) {
                producer = std::make_shared<std::promise<std::shared_ptr<const ConvolutionPlan>>>();
                entry.preparing = producer->get_future().share();
            }
        }
        if (waiting.valid() || producer) break;
        wait_out_foreign_capture();
        waited = true;
    }
    if (waiting.valid()) return waiting.get();
    try {
        auto* arena = fb::FbCudaAllocator::instance().arena(device);
        if (!arena) throw std::logic_error("convolution plan requires a managed physical arena");
        auto driver = arena->driver_claim();
        if (!driver) throw std::runtime_error("convolution planning device is unavailable or capturing");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        C10_CUDA_CHECK(cudaSetDevice(device));
        const auto output = output_dimensions(geometry);
        auto input = tensor_descriptor(geometry.input_shape, geometry.input_strides, geometry.dtype, 1, geometry.input_alignment);
        auto weight = tensor_descriptor(geometry.weight_shape, geometry.weight_strides, geometry.dtype, 2, geometry.weight_alignment);
        auto result = tensor_descriptor(output, convolution_output_strides(geometry.input_strides, output), geometry.dtype, 3, 32);
        Descriptor convolution(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
        const auto compute = geometry.dtype == c10::ScalarType::Double ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT;
        const auto mode = CUDNN_CROSS_CORRELATION;
        auto stride = geometry.stride, padding = geometry.padding, dilation = geometry.dilation;
        if (stride.size() == 1) { stride.push_back(1); padding.push_back(0); dilation.push_back(1); }
        const auto dimensions = static_cast<std::int64_t>(stride.size());
        convolution.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &compute);
        convolution.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode);
        convolution.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &dimensions);
        convolution.set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, dimensions, stride.data());
        convolution.set(CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, dimensions, dilation.data());
        convolution.set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, dimensions, padding.data());
        convolution.set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, dimensions, padding.data());
        convolution.finalize();
        Descriptor operation(geometry.transposed ? CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR
                                                : CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
        const auto alpha_attribute = geometry.transposed ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA
                                                        : CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA;
        const auto beta_attribute = geometry.transposed ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA
                                                       : CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA;
        if (compute == CUDNN_DATA_DOUBLE) {
            const double alpha = 1.0, beta = 0.0;
            operation.set(alpha_attribute, CUDNN_TYPE_DOUBLE, 1, &alpha);
            operation.set(beta_attribute, CUDNN_TYPE_DOUBLE, 1, &beta);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            operation.set(alpha_attribute, CUDNN_TYPE_FLOAT, 1, &alpha);
            operation.set(beta_attribute, CUDNN_TYPE_FLOAT, 1, &beta);
        }
        operation.descriptor(geometry.transposed ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC
                                                : CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, convolution);
        operation.descriptor(geometry.transposed ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY
                                                : CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, input);
        operation.descriptor(geometry.transposed ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W
                                                : CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, weight);
        operation.descriptor(geometry.transposed ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX
                                                : CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, result);
        operation.finalize();
        Descriptor graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.descriptor(CUDNN_ATTR_OPERATIONGRAPH_OPS, operation);
        graph.finalize();
        const auto& properties = device_properties(device);
        const bool exclude_sm120_engines = sm120_convolution_errata(device);
        const auto heuristic_configs = [&](cudnnBackendHeurMode_t heuristic_mode) {
            std::vector<Descriptor> configs;
            Descriptor heuristic(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
            heuristic.descriptor(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
            heuristic.descriptor(CUDNN_ATTR_ENGINEHEUR_DEVICEPROP, properties);
            heuristic.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &heuristic_mode);
            if (cudnnBackendFinalize(heuristic.get()) != CUDNN_STATUS_SUCCESS) return configs;
            std::int64_t count = 0;
            checked(cudnnBackendGetAttribute(heuristic.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr), "heuristic count");
            if (count <= 0) return configs;
            std::vector<cudnnBackendDescriptor_t> handles;
            configs.reserve(static_cast<std::size_t>(count)); handles.reserve(static_cast<std::size_t>(count));
            for (std::int64_t index = 0; index < count; ++index) {
                configs.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
                handles.push_back(configs.back().get());
            }
            checked(cudnnBackendGetAttribute(heuristic.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, handles.data()), "heuristic plans");
            if (count < static_cast<std::int64_t>(configs.size()))
                configs.erase(configs.begin() + std::max<std::int64_t>(count, 0), configs.end());
            return configs;
        };
        const auto executable = [&](const Descriptor& config, std::size_t bound) -> std::optional<Descriptor> {
            if (!allowed_engine(config, geometry, exclude_sm120_engines)) return std::nullopt;
            Descriptor selected(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            selected.descriptor(CUDNN_ATTR_EXECUTION_PLAN_DEVICEPROP, properties);
            selected.descriptor(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, config);
            if (cudnnBackendFinalize(selected.get()) != CUDNN_STATUS_SUCCESS) return std::nullopt;
            if (workspace_size(selected) > bound) return std::nullopt;
            return selected;
        };
        // Candidate [0] preserves ordinary non-benchmark ATen convolution
        // selection: instant heuristics, then fallback, with the same numerical
        // eligibility.
        // (its numerical notes only where they bound the measured candidates: the
        // ordinary path makes no query it never made before)
        const bool measuring = kernel_tuning::measuring() && kernel_tuning::active();
        std::vector<Descriptor> selected;
        std::uint64_t first_notes = 0;
        for (const auto heuristic_mode : {CUDNN_HEUR_MODE_INSTANT, CUDNN_HEUR_MODE_FALLBACK}) {
            for (const auto& config : heuristic_configs(heuristic_mode))
                if (auto plan = executable(config, limit)) {
                    if (measuring) first_notes = numerical_notes(config);
                    selected.push_back(std::move(*plan));
                    break;
                }
            if (!selected.empty()) break;
        }
        if (selected.empty()) throw std::runtime_error("no convolution algorithm satisfies the declared workspace and precision");
        // Inside a kernel_tuning::Scope: every other configuration cuDNN offers
        // (its heuristic lists and its whole engine list) that fits [0]'s
        // workspace and adds no numerical note beyond [0]'s and tensor cores.
        std::string tuning_key;
        int choice = 0;
        if (measuring) {
            constexpr std::size_t kMaxCandidates = 64;
            const auto bound = workspace_size(selected.front());
            const auto permitted = first_notes | (std::uint64_t{1} << CUDNN_NUMERICAL_NOTE_TENSOR_CORE);
            std::set<std::string> seen{serialize(selected.front())};
            const auto consider = [&](const Descriptor& config) {
                if (selected.size() >= kMaxCandidates || (numerical_notes(config) & ~permitted)) return;
                auto plan = executable(config, bound);
                if (plan && seen.insert(serialize(*plan)).second) selected.push_back(std::move(*plan));
            };
            for (const auto heuristic_mode : {CUDNN_HEUR_MODE_INSTANT, CUDNN_HEUR_MODE_B, CUDNN_HEUR_MODE_FALLBACK})
                for (const auto& config : heuristic_configs(heuristic_mode)) consider(config);
            std::int64_t engines = 0, count = 0;
            if (cudnnBackendGetAttribute(graph.get(), CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT,
                    CUDNN_TYPE_INT64, 1, &count, &engines) != CUDNN_STATUS_SUCCESS) engines = 0;
            for (std::int64_t index = 0; index < engines; ++index) {
                Descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
                engine.descriptor(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, graph);
                engine.descriptor(CUDNN_ATTR_ENGINE_DEVICEPROP, properties);
                engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &index);
                if (cudnnBackendFinalize(engine.get()) != CUDNN_STATUS_SUCCESS) continue;
                Descriptor config(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
                config.descriptor(CUDNN_ATTR_ENGINECFG_ENGINE, engine);
                if (cudnnBackendFinalize(config.get()) != CUDNN_STATUS_SUCCESS) continue;
                consider(config);
            }
            if (selected.size() > 1) {
                std::string identity = geometry_key(0, geometry);
                identity.append(reinterpret_cast<const char*>(&limit), sizeof(limit));
                tuning_key = hex(identity);
                const auto known = kernel_tuning::convolution_choice(device, tuning_key, selected.size());
                choice = known ? static_cast<int>(*known) : -1;
            }
        }
        auto state = std::make_unique<ConvolutionPlan::Impl>(*arena, device, geometry, output, selected,
                                                             std::move(tuning_key), choice, limit,
                                                             key.back() == 'm');
        const std::shared_ptr<const ConvolutionPlan> answer(new ConvolutionPlan(std::move(state)));
        {
            std::lock_guard lock(cache_mutex);
            auto& entry = plan_cache.at(key);
            entry.plan = answer;
            producer->set_value(answer);
            entry.preparing = {};
            for (auto it = plan_cache.begin(); it != plan_cache.end();) {
                if (it->second.plan.expired() && !it->second.preparing.valid()) it = plan_cache.erase(it);
                else ++it;
            }
        }
        return answer;
    } catch (...) {
        const auto error = std::current_exception();
        {
            std::lock_guard lock(cache_mutex);
            producer->set_exception(error);
            plan_cache.erase(key);
        }
        std::rethrow_exception(error);
    }
}

at::Tensor ConvolutionPlan::execute(const at::Tensor& input, const at::Tensor& weight) const {
    auto& state = *impl_;
    const auto same_storage_layout = [](const at::Tensor& tensor,
        const std::vector<std::int64_t>& shape, const std::vector<std::int64_t>& strides) {
        if (tensor.sizes() != at::IntArrayRef(shape)) return false;
        for (std::size_t axis = 0; axis < shape.size(); ++axis)
            if (shape[axis] != 1 && tensor.stride(axis) != strides[axis]) return false;
        return true;
    };
    if (!input.is_cuda() || input.device().index() != state.device || input.device() != weight.device() ||
        input.scalar_type() != state.geometry.dtype || weight.scalar_type() != state.geometry.dtype ||
        !same_storage_layout(input, state.geometry.input_shape, state.geometry.input_strides) ||
        !same_storage_layout(weight, state.geometry.weight_shape, state.geometry.weight_strides))
        throw std::logic_error("convolution execution differs from its selected geometry");
    if (reinterpret_cast<std::uintptr_t>(input.const_data_ptr()) % state.geometry.input_alignment ||
        reinterpret_cast<std::uintptr_t>(weight.const_data_ptr()) % state.geometry.weight_alignment)
        throw std::logic_error("convolution tensor pointer violates its planned alignment");
    auto claim = state.arena.device_claim();
    if (!claim) throw std::runtime_error("convolution execution device is unavailable");
    c10::cuda::CUDAGuard guard(input.device());
    const auto candidates = state.serialized.size();
    const auto stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(state.device)).stream();
    // The measured candidate, else [0]. The first execution inside a
    // kernel_tuning::Scope, on a stream that is not capturing while no other
    // thread captures, measures every candidate (one thread per plan at a time).
    int choice = state.chosen.load(std::memory_order_acquire);
    bool measure = false;
    if (choice < 0) {
        choice = 0;
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        measure = kernel_tuning::measuring() && kernel_tuning::active() &&
                  cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
                  capture == cudaStreamCaptureStatusNone && !fb::VmmSpace::capture_gate_up() &&
                  !state.measuring.exchange(true, std::memory_order_acq_rel);
    }
    struct MeasuringRelease {
        std::atomic<bool>* flag;
        ~MeasuringRelease() { if (flag) flag->store(false, std::memory_order_release); }
    } measuring_release{measure ? &state.measuring : nullptr};
    const auto thread = std::this_thread::get_id();
    const auto execution_for = [&](std::size_t index) {
        {
            std::lock_guard lock(state.executions_mutex);
            auto& slots = state.executions[thread];
            if (slots.size() < candidates) slots.resize(candidates);
            if (slots[index]) return slots[index];
        }
        wait_out_foreign_capture();
        auto driver = state.arena.driver_claim();
        if (!driver) throw std::runtime_error("convolution executable was not prepared before capture");
        auto execution = std::make_shared<Descriptor>(deserialize(state.device, state.serialized.at(index)));
        if (workspace_size(*execution) != state.workspaces.at(index))
            throw std::logic_error("convolution deserialization changed its workspace declaration");
        std::lock_guard lock(state.executions_mutex);
        state.executions[thread][index] = execution;
        return execution;
    };
    std::vector<std::shared_ptr<Descriptor>> executables;
    if (measure)
        for (std::size_t index = 0; index < candidates; ++index) executables.push_back(execution_for(index));
    else
        executables.push_back(execution_for(static_cast<std::size_t>(choice)));
    fb::LifetimeScope lifetime(fb::Lifetime::Transient);
    auto output = at::empty_strided(state.output, convolution_output_strides(state.geometry.input_strides, state.output), input.options());
    auto& allocator = fb::FbCudaAllocator::instance();
    // Captured kernels and ordinary asynchronous launches retain the selected
    // native executable through the allocator's actual completion fence.
    allocator.retain_allocation_resource(output.storage().mutable_data_ptr(),
        std::const_pointer_cast<ConvolutionPlan>(shared_from_this()));
    auto workspace = allocator.allocate(state.workspace);
    Descriptor pack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    std::array<std::int64_t, 3> ids{1, 2, 3};
    std::array<void*, 3> pointers{const_cast<void*>(input.const_data_ptr()),
        const_cast<void*>(weight.const_data_ptr()), output.mutable_data_ptr()};
    auto* scratch = workspace.get();
    pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, ids.data());
    pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, pointers.data());
    pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &scratch);
    pack.finalize();
    const auto handle = at::native::getCudnnHandle();
    if (!measure) {
        checked(cudnnBackendExecute(handle, executables.front()->get(), pack.get()), "execution");
        return output;
    }
    // Every candidate writes the same convolution into `output`; the winner runs
    // last. A candidate far slower than [0] on its first timed run is dropped
    // without further runs.
    const auto began = std::chrono::steady_clock::now();
    const auto run = [&](std::size_t index) {
        return cudnnBackendExecute(handle, executables.at(index)->get(), pack.get()) == CUDNN_STATUS_SUCCESS;
    };
    const double first_ms = kernel_tuning::time_on_stream(stream, 3, [&] { return run(0); });
    std::vector<std::pair<double, std::size_t>> screened;
    for (std::size_t index = 1; index < candidates; ++index) {
        const double once = kernel_tuning::time_on_stream(stream, 1, [&] { return run(index); });
        if (!std::isfinite(once) || (std::isfinite(first_ms) && once > 4 * first_ms)) continue;
        const double ms = kernel_tuning::time_on_stream(stream, 2, [&] { return run(index); });
        if (std::isfinite(ms)) screened.emplace_back(ms, index);
    }
    std::sort(screened.begin(), screened.end());
    double best_ms = kernel_tuning::time_on_stream(stream, 5, [&] { return run(0); });
    const double baseline_ms = best_ms;
    std::size_t best = 0;
    for (std::size_t j = 0; j < std::min<std::size_t>(3, screened.size()); ++j) {
        const auto index = screened[j].second;
        const double ms = kernel_tuning::time_on_stream(stream, 5, [&] { return run(index); });
        if (ms < best_ms) {
            best_ms = ms;
            best = index;
        }
    }
    checked(cudnnBackendExecute(handle, executables.at(best)->get(), pack.get()), "execution");
    state.chosen.store(static_cast<int>(best), std::memory_order_release);
    kernel_tuning::record_convolution_choice(state.device, state.tuning_key, candidates, best);
    const auto dims = [](const std::vector<std::int64_t>& values) {
        std::string text;
        for (const auto value : values) text += (text.empty() ? "" : "x") + std::to_string(value);
        return text;
    };
    spdlog::info("[kernel-tuning] cuda:{} conv in={} w={} stride={}: first {:.4f} ms, chosen #{} {:.4f} ms "
                 "({:+.0f}%), {} of {} candidates ran, measured in {:.0f} ms",
                 state.device, dims(state.geometry.input_shape), dims(state.geometry.weight_shape),
                 dims(state.geometry.stride), baseline_ms, best, best_ms,
                 std::isfinite(baseline_ms) ? (baseline_ms / best_ms - 1) * 100 : 0.0, screened.size() + 1,
                 candidates,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
    return output;
}

namespace {
at::Tensor convolution(const at::Tensor& input, const at::Tensor& weight,
    at::IntArrayRef padding, at::IntArrayRef stride, at::IntArrayRef dilation,
    std::int64_t groups, bool deterministic, bool allow_tf32,
    bool transposed, at::IntArrayRef output_padding) {
    const auto memory_format = at::native::cudnn_conv_suggest_memory_format(input, weight);
    const auto normalized_weight = weight.contiguous(memory_format);
    ConvolutionGeometry geometry;
    geometry.input_shape = input.sizes().vec(); geometry.weight_shape = weight.sizes().vec();
    geometry.input_strides = input.strides().vec();
    geometry.weight_strides = normalized_weight.strides().vec();
    geometry.input_alignment = convolution_tensor_alignment(input);
    geometry.weight_alignment = convolution_tensor_alignment(normalized_weight);
    geometry.padding = padding.vec(); geometry.stride = stride.vec(); geometry.dilation = dilation.vec();
    geometry.groups = groups; geometry.dtype = input.scalar_type();
    geometry.deterministic = deterministic || train::DeterministicScope::enabled();
    geometry.allow_tf32 = allow_tf32; geometry.transposed = transposed;
    geometry.output_padding = output_padding.empty() ? std::vector<std::int64_t>{0} : output_padding.vec();
    const auto device = input.device().index();
    const auto resources = StageResourcePlanScope::current();
    if (resources) {
        for (const auto& plan : resources->convolution_plans)
            if (plan->matches(device, geometry)) return plan->execute(input, normalized_weight);
        std::ostringstream message;
        message << "convolution geometry omitted from stage plan '" << resources->representation
                << "' tile=" << resources->tile_width << " batch=" << resources->tile_batch
                << " device=" << static_cast<int>(device) << " dtype=" << geometry.dtype;
        const auto append = [&](const char* name, const auto& values) {
            message << ' ' << name << "=[";
            for (std::size_t index = 0; index < values.size(); ++index) {
                if (index) message << ',';
                message << values[index];
            }
            message << ']';
        };
        append("input", geometry.input_shape); append("input_strides", geometry.input_strides);
        append("weight", geometry.weight_shape); append("weight_strides", geometry.weight_strides);
        append("padding", geometry.padding); append("stride", geometry.stride);
        append("dilation", geometry.dilation); append("output_padding", geometry.output_padding);
        message << " groups=" << groups << " transposed=" << transposed
                << " deterministic=" << deterministic << " tf32=" << allow_tf32
                << " declared=" << resources->convolution_plans.size();
        for (std::size_t index = 0; index < resources->convolution_plans.size(); ++index) {
            const auto& declared = resources->convolution_plans[index]->geometry();
            message << " plan" << index << '{';
            append("input", declared.input_shape);
            append("input_strides", declared.input_strides);
            append("weight", declared.weight_shape);
            append("weight_strides", declared.weight_strides);
            append("padding", declared.padding); append("stride", declared.stride);
            append("dilation", declared.dilation);
            message << " groups=" << declared.groups << " transposed=" << declared.transposed
                    << " dtype=" << declared.dtype << '}';
        }
        throw std::logic_error(message.str());
    }
    if (fb::ExecutionScope::current())
        throw std::logic_error("GPU stage convolution has no committed resource plan");
    const auto limit = resources ? resources->library_workspace_bytes
        : fb::FbCudaAllocator::instance().workspace_grant(device);
    return prepare_convolution(device, geometry, limit)->execute(input, normalized_weight);
}
at::Tensor convolution_forward(const at::Tensor& input, const at::Tensor& weight,
    at::IntArrayRef padding, at::IntArrayRef stride, at::IntArrayRef dilation,
    std::int64_t groups, bool, bool deterministic, bool allow_tf32) {
    return convolution(input, weight, padding, stride, dilation, groups, deterministic,
                       allow_tf32, false, {});
}
at::Tensor convolution_transpose(const at::Tensor& input, const at::Tensor& weight,
    at::IntArrayRef padding, at::IntArrayRef output_padding, at::IntArrayRef stride,
    at::IntArrayRef dilation, std::int64_t groups, bool, bool deterministic, bool allow_tf32) {
    return convolution(input, weight, padding, stride, dilation, groups, deterministic,
                       allow_tf32, true, output_padding);
}
}

void install_managed_convolutions() {
    static auto implementation = std::make_unique<torch::Library>(torch::Library::IMPL,
        "aten", c10::DispatchKey::CUDA, __FILE__, __LINE__);
    static std::once_flag installed;
    std::call_once(installed, [] {
        implementation->impl("cudnn_convolution", TORCH_FN(convolution_forward));
        implementation->impl("cudnn_convolution_transpose", TORCH_FN(convolution_transpose));
    });
}

} // namespace foxburrow
