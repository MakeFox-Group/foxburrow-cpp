#include "foxburrow/cudnn_attention_plan.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/size_class.hpp"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cudnn/Handle.h>
#include <c10/cuda/CUDAGuard.h>
#include <cudnn.h>
#include <array>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <spdlog/spdlog.h>

namespace foxburrow {
namespace {
void checked(cudnnStatus_t status, const char* operation) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string("managed attention ") + operation + ": " +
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

Descriptor device_properties(int device) {
    Descriptor descriptor(CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR);
    const auto index = static_cast<std::int32_t>(device);
    descriptor.set(CUDNN_ATTR_DEVICEPROP_DEVICE_ID, CUDNN_TYPE_INT32, 1, &index);
    descriptor.finalize();
    return descriptor;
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
    auto properties = device_properties(device);
    Descriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    plan.descriptor(CUDNN_ATTR_EXECUTION_PLAN_DEVICEPROP, properties);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, CUDNN_TYPE_CHAR,
             static_cast<std::int64_t>(json.size()), json.data());
    plan.finalize();
    return plan;
}


Descriptor tensor(const std::array<std::int64_t, 4>& shape,
                  const std::array<std::int64_t, 4>& strides,
                  cudnnDataType_t dtype, std::int64_t id, bool scalar = false) {
    Descriptor result(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    const std::int64_t alignment = scalar ? 4 : 16;
    result.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dtype);
    result.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, shape.data());
    result.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides.data());
    result.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &id);
    result.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
    if (scalar) result.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, &scalar);
    result.finalize();
    return result;
}

std::array<std::int64_t, 4> strides(const AttentionGeometry& g, std::int64_t tokens) {
    const auto row = checked_resource_mul(g.heads, g.query_width);
    const auto batch = checked_resource_mul(row, tokens);
    if (batch > INT64_MAX) throw std::overflow_error("attention stride overflow");
    return {static_cast<std::int64_t>(batch), g.query_width,
            static_cast<std::int64_t>(row), 1};
}
}

struct CudnnAttentionPlan::Impl : fb::VmmSpace::DeferredRelease {
    fb::Arena& arena;
    const int device;
    const AttentionGeometry geometry;
    const std::size_t workspace;
    const std::string serialized;
    mutable std::mutex executions_mutex;
    mutable std::map<std::thread::id, std::shared_ptr<Descriptor>> executions;
    Impl(fb::Arena& physical, int index, const AttentionGeometry& shape,
         const Descriptor& selected)
        : arena(physical), device(index), geometry(shape),
          workspace(workspace_size(selected)), serialized(serialize(selected)) {
        dispose = [](fb::VmmSpace::DeferredRelease* node) noexcept {
            auto* state = static_cast<Impl*>(node);
            try {
                c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(state->device));
                delete state;
            } catch (...) {
                poison_device(state->device);
                state->arena.mark_completion_failed();
                static std::atomic<Impl*> retained{nullptr};
                auto* head = retained.load(std::memory_order_relaxed);
                do { state->next = head; }
                while (!retained.compare_exchange_weak(head, state,
                    std::memory_order_release, std::memory_order_relaxed));
            }
        };
    }
};

CudnnAttentionPlan::CudnnAttentionPlan(std::unique_ptr<Impl> state) : impl_(std::move(state)) {}
CudnnAttentionPlan::~CudnnAttentionPlan() {
    if (auto* state = impl_.release()) state->arena.defer_release(state);
}
std::size_t CudnnAttentionPlan::workspace_bytes() const noexcept {
    return aligned_device_tensor_bytes(impl_->workspace);
}

std::shared_ptr<const CudnnAttentionPlan> prepare_cudnn_attention(
    int device, const AttentionGeometry& g) {
    // Initial native contract covers the SDXL head width; other head widths,
    // masks and grouped attention retain their own predeclared native plans.
    if (g.requires_lse || !g.normalize_inputs || g.has_mask || g.causal || g.gqa || g.heads != g.kv_heads ||
        g.query_width != 64 || g.value_width != 64 ||
        (g.dtype != at::kHalf && g.dtype != at::kBFloat16) ||
        at::cuda::getDeviceProperties(device)->major != 12 || cudnnGetVersion() < 91300)
        return {};
    auto* arena = fb::FbCudaAllocator::instance().arena(device);
    if (!arena) throw std::logic_error("native attention preparation requires an arena");
    auto driver = arena->driver_claim();
    if (!driver) throw std::runtime_error("native attention planning device is unavailable");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto dtype = g.dtype == at::kHalf ? CUDNN_DATA_HALF : CUDNN_DATA_BFLOAT16;
    auto q = tensor({g.batch,g.heads,g.query_tokens,g.query_width}, strides(g,g.query_tokens), dtype, 1);
    auto k = tensor({g.batch,g.heads,g.key_tokens,g.query_width}, strides(g,g.key_tokens), dtype, 2);
    auto v = tensor({g.batch,g.heads,g.key_tokens,g.value_width}, strides(g,g.key_tokens), dtype, 3);
    auto o = tensor({g.batch,g.heads,g.query_tokens,g.value_width}, strides(g,g.query_tokens), dtype, 4);
    auto scale = tensor({1,1,1,1}, {1,1,1,1}, CUDNN_DATA_FLOAT, 5, true);
    Descriptor operation(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
    operation.descriptor(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, q);
    operation.descriptor(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, k);
    operation.descriptor(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, v);
    operation.descriptor(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, o);
    operation.descriptor(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, scale);
    if (cudnnBackendFinalize(operation.get()) != CUDNN_STATUS_SUCCESS) return {};
    auto properties = device_properties(device);
    Descriptor graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    graph.descriptor(CUDNN_ATTR_OPERATIONGRAPH_DEVICEPROP, properties);
    const auto raw = operation.get();
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &raw);
    if (cudnnBackendFinalize(graph.get()) != CUDNN_STATUS_SUCCESS) return {};
    for (const auto mode : {CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_FALLBACK}) {
        Descriptor heuristic(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        heuristic.descriptor(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
        heuristic.descriptor(CUDNN_ATTR_ENGINEHEUR_DEVICEPROP, properties);
        heuristic.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &mode);
        if (cudnnBackendFinalize(heuristic.get()) != CUDNN_STATUS_SUCCESS) continue;
        std::int64_t count = 0;
        checked(cudnnBackendGetAttribute(heuristic.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr), "engine count");
        std::vector<Descriptor> configs;
        std::vector<cudnnBackendDescriptor_t> handles;
        for (std::int64_t i = 0; i < count; ++i) {
            configs.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
            handles.push_back(configs.back().get());
        }
        if (!count) continue;
        checked(cudnnBackendGetAttribute(heuristic.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, handles.data()), "engines");
        for (std::int64_t i = 0; i < count; ++i) {
            Descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
            auto handle = engine.get();
            std::int64_t actual = 0;
            checked(cudnnBackendGetAttribute(configs[i].get(), CUDNN_ATTR_ENGINECFG_ENGINE,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &actual, &handle), "engine");
            std::array<cudnnBackendNumericalNote_t, CUDNN_NUMERICAL_NOTE_TYPE_COUNT> notes{};
            checked(cudnnBackendGetAttribute(engine.get(), CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                CUDNN_TYPE_NUMERICAL_NOTE, notes.size(), &actual, notes.data()), "numerical notes");
            bool downconvert = false;
            for (std::int64_t n = 0; n < actual; ++n)
                downconvert |= notes[n] == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS;
            if (downconvert) continue;
            Descriptor selected(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            selected.descriptor(CUDNN_ATTR_EXECUTION_PLAN_DEVICEPROP, properties);
            selected.descriptor(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, configs[i]);
            if (cudnnBackendFinalize(selected.get()) != CUDNN_STATUS_SUCCESS) continue;
            if (workspace_size(selected) > fb::FbCudaAllocator::instance().workspace_grant(device)) continue;
            spdlog::info("[attention-plan] cuda={} backend=cudnn batch={} heads={} q={} k={} d={} workspace_bytes={}",
                device, g.batch, g.heads, g.query_tokens, g.key_tokens, g.query_width, workspace_size(selected));
            return std::shared_ptr<const CudnnAttentionPlan>(new CudnnAttentionPlan(
                std::make_unique<Impl>(*arena, device, g, selected)));
        }
    }
    return {};
}

at::Tensor CudnnAttentionPlan::execute(const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, std::optional<double> requested_scale) const {
    const auto& state = *impl_;
    // Fixed B,T,H,D physical storage. These are no-ops for ordinary UNet
    // projections; other layouts copy through the same traced tensor operations.
    const auto normalize = [](const at::Tensor& input) {
        auto dense = input.transpose(1,2).contiguous();
        // Managed allocations are aligned; a sliced tensor can have an
        // unaligned offset. Metadata sees that same offset and clone lifetime.
        if ((dense.storage_offset() * dense.element_size()) % 16 != 0)
            dense = dense.clone();
        return dense;
    };
    auto q = normalize(query);
    auto k = normalize(key);
    auto v = normalize(value);
    auto output = at::empty({state.geometry.batch, state.geometry.query_tokens,
        state.geometry.heads, state.geometry.value_width}, query.options());
    if (query.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        if (!scope) throw std::logic_error("native attention metadata requires planning scope");
        auto scratch = scope->workspaces({workspace_bytes()});
        return output.transpose(1,2);
    }
    auto claim = state.arena.device_claim();
    if (!claim) throw std::runtime_error("native attention execution device is unavailable");
    c10::cuda::CUDAGuard guard(query.device());
    std::shared_ptr<Descriptor> execution;
    const auto thread = std::this_thread::get_id();
    {
        std::lock_guard lock(state.executions_mutex);
        const auto found = state.executions.find(thread);
        if (found != state.executions.end()) execution = found->second;
    }
    if (!execution) {
        auto driver = state.arena.driver_claim();
        if (!driver) throw std::runtime_error("native attention executable unavailable during capture");
        execution = std::make_shared<Descriptor>(deserialize(state.device, state.serialized));
        if (workspace_size(*execution) != state.workspace)
            throw std::logic_error("native attention deserialization changed workspace");
        std::lock_guard lock(state.executions_mutex);
        state.executions.emplace(thread, execution);
    }
    auto& allocator = fb::FbCudaAllocator::instance();
    allocator.retain_allocation_resource(output.storage().mutable_data_ptr(),
        std::const_pointer_cast<CudnnAttentionPlan>(shared_from_this()));
    fb::LifetimeScope lifetime(fb::Lifetime::Transient);
    auto workspace = allocator.allocate(state.workspace);
    float scale = static_cast<float>(requested_scale.value_or(1.0 / std::sqrt(state.geometry.query_width)));
    std::array<std::int64_t,5> ids{1,2,3,4,5};
    std::array<void*,5> pointers{q.mutable_data_ptr(), k.mutable_data_ptr(), v.mutable_data_ptr(),
                               output.mutable_data_ptr(), &scale};
    Descriptor pack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    auto* scratch = workspace.get();
    pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids.size(), ids.data());
    pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, pointers.size(), pointers.data());
    pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &scratch);
    pack.finalize();
    checked(cudnnBackendExecute(at::native::getCudnnHandle(), execution->get(), pack.get()), "execution");
    return output.transpose(1,2);
}
}
