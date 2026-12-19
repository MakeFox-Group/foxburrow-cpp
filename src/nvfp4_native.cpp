#include "foxburrow/failure_throw.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/native_kernel_residency.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <mutex>
#include <map>
#include <span>
#include <tuple>
#include <unordered_map>

namespace foxburrow {
namespace {
std::mutex planning_blaslt_mutex;
std::array<cublasLtHandle_t, 64> planning_blaslt_handles{};

cublasLtHandle_t planning_blaslt(int device) {
    std::lock_guard lock(planning_blaslt_mutex);
    TORCH_CHECK(device >= 0 && static_cast<std::size_t>(device) < planning_blaslt_handles.size(),
                "invalid BLASLt planning device");
    const auto handle = planning_blaslt_handles.at(static_cast<std::size_t>(device));
    TORCH_CHECK(handle, "BLASLt planning handle was not initialized before boot budget seal");
    return handle;
}
}

void initialize_planning_blaslt(int device) {
    std::lock_guard lock(planning_blaslt_mutex);
    TORCH_CHECK(device >= 0 && static_cast<std::size_t>(device) < planning_blaslt_handles.size(),
                "invalid BLASLt planning device");
    auto& handle = planning_blaslt_handles.at(static_cast<std::size_t>(device));
    if (handle) return;
    C10_CUDA_CHECK(cudaSetDevice(device));
    const auto status = cublasLtCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw ::foxburrow::LibraryFailure(::foxburrow::Library::Cublas, status,
            c10::str("BLASLt planning handle initialization failed: ",
                     at::cuda::blas::_cublasGetErrorEnum(status)));
    // Device abandonment is final until process exit. Keeping this immutable
    // query handle alive preserves the native storage measured at boot.
}
}

namespace foxburrow::nvfp4 {
namespace {
std::mutex caps_mutex;
std::unordered_map<int, bool> caps;

void checked(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw LibraryFailure(Library::Cublas, status,
                             c10::str("nvfp4: ", operation, " failed: ", at::cuda::blas::_cublasGetErrorEnum(status)));
}
struct Matmul {
    cublasLtMatmulDesc_t value = nullptr;
    Matmul() { checked(cublasLtMatmulDescCreate(&value, CUBLAS_COMPUTE_32F, CUDA_R_32F), "descriptor creation"); }
    ~Matmul() { if (value) cublasLtMatmulDescDestroy(value); }
    Matmul(const Matmul&) = delete;
    template<class T> void set(cublasLtMatmulDescAttributes_t attribute, T value_to_set) {
        checked(cublasLtMatmulDescSetAttribute(value, attribute, &value_to_set, sizeof(T)), "descriptor attribute");
    }
};
struct Layout {
    cublasLtMatrixLayout_t value = nullptr;
    Layout(cudaDataType_t type, int64_t rows, int64_t columns, int64_t leading) {
        checked(cublasLtMatrixLayoutCreate(&value, type, rows, columns, leading), "matrix layout");
    }
    ~Layout() { if (value) cublasLtMatrixLayoutDestroy(value); }
    Layout(const Layout&) = delete;
};
struct Preference {
    cublasLtMatmulPreference_t value = nullptr;
    Preference() { checked(cublasLtMatmulPreferenceCreate(&value), "preference creation"); }
    ~Preference() { if (value) cublasLtMatmulPreferenceDestroy(value); }
    Preference(const Preference&) = delete;
};

void configure_operation(Matmul& operation, bool with_bias) {
    operation.set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    operation.set(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
    operation.set(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE);
    operation.set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    operation.set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    operation.set(CUBLASLT_MATMUL_DESC_FAST_ACCUM, std::int8_t{0});
    if (with_bias) {
        operation.set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, CUDA_R_16BF);
        operation.set(CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_EPILOGUE_BIAS);
    }
}

// Hardware block scales are arranged in 128-row by 4-column tiles. `scale` is the activation's, made at
// whole tiles by its quantiser (quant_activation_cuda with `tiles`): nothing is padded here, so nothing
// here depends on whether the rows were a multiple of 128.
at::Tensor to_blocked(const at::Tensor& scale, const ScaleTiles& tiles) {
    const auto& row_blocks = tiles.row_tiles;
    const auto& col_blocks = tiles.column_tiles;
    const auto blocked = fb::reshape(fb::view(scale, {row_blocks, 128, col_blocks, 4}).permute({0, 2, 1, 3}),
                                     {row_blocks * col_blocks, 4, 32, 4});
    return fb::reshape(blocked.transpose(1, 2), {row_blocks * 128, col_blocks * 4}).contiguous();
}
}

std::shared_ptr<const LinearPlan> prepare_linear(int device, std::int64_t m,
    std::int64_t n, std::int64_t k, bool with_bias, std::size_t limit) {
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && k % 16 == 0, "nvfp4: invalid planned GEMM geometry");
    using Key = std::tuple<int, std::int64_t, std::int64_t, std::int64_t, bool, std::size_t>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<const LinearPlan>> cache;
    const Key key{device, m, n, k, with_bias, limit};
    {
        std::lock_guard lock(mutex);
        if (const auto found = cache.find(key); found != cache.end())
            if (auto ready = found->second.lock()) return ready;
    }
    auto* arena = fb::FbCudaAllocator::instance().arena(device);
    TORCH_CHECK(arena, "nvfp4: planning requires a managed physical arena");
    auto claim = arena->driver_claim();
    FB_CHECK_REASON(claim, ErrorReason::CardUnavailable,
                    "nvfp4: algorithm planning device is unavailable or capturing");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    C10_CUDA_CHECK(cudaSetDevice(device));
    Matmul operation;
    configure_operation(operation, with_bias);
    // The heuristic inspects pointer presence and alignment, without reading
    // their contents. Vector block scaling rejects null scale pointers even
    // during this descriptor-only query. Match the arena's 512-byte alignment;
    // execution builds another descriptor with its actual device addresses.
    alignas(512) static const std::uint8_t pointer_metadata[512]{};
    const void* const aligned_pointer = pointer_metadata;
    operation.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, aligned_pointer);
    operation.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, aligned_pointer);
    if (with_bias) operation.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, aligned_pointer);
    Layout a(CUDA_R_4F_E2M1, k, n, k), b(CUDA_R_4F_E2M1, k, m, k);
    Layout c(CUDA_R_16BF, n, m, n), d(CUDA_R_16BF, n, m, n);
    Preference preference;
    checked(cublasLtMatmulPreferenceSetAttribute(preference.value,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)), "workspace limit");
    cublasLtMatmulHeuristicResult_t selected{};
    int count = 0;
    const auto selection = cublasLtMatmulAlgoGetHeuristic(planning_blaslt(device), operation.value,
        a.value, b.value, c.value, d.value, preference.value, 1, &selected, &count);
    if (selection != CUBLAS_STATUS_SUCCESS)
        throw LibraryFailure(Library::Cublas, selection, c10::str(
            "nvfp4: algorithm selection failed for cuda:", device, " ", m, "x", n, "x", k, " bias=", with_bias,
            " workspace_limit=", limit, ": ", at::cuda::blas::_cublasGetErrorEnum(selection)));
    // (no algorithm for this shape on this card: cuBLASLt declined it, and another card's may not)
    FB_CHECK_REASON(count > 0 && selected.state == CUBLAS_STATUS_SUCCESS && selected.workspaceSize <= limit,
        ErrorReason::LibraryRefused, "nvfp4: no supported planned GEMM algorithm for ", m, "x", n, "x", k);
    auto plan = std::make_shared<LinearPlan>();
    plan->cuda_index = device; plan->m = m; plan->n = n; plan->k = k;
    plan->with_bias = with_bias; plan->workspace_bytes = aligned_device_tensor_bytes(selected.workspaceSize);
    plan->algorithm = std::make_shared<cublasLtMatmulAlgo_t>(selected.algo);
    {
        std::lock_guard lock(mutex);
        auto& slot = cache[key];
        if (auto peer = slot.lock()) return peer;
        slot = plan;
        for (auto it = cache.begin(); it != cache.end();)
            if (it->second.expired()) it = cache.erase(it); else ++it;
    }
    return plan;
}

// The "nvfp4_linear" operator use: geometry [m, n, k]; flags [bias, workspace limit]. Planned on Meta it adds
// no invocations or compute (as before the operator cache).
void register_nvfp4_use() {
    plan::register_operator_kind("nvfp4_linear", [](int cuda_index, std::span<const std::int64_t> g,
                                                    std::span<const std::int64_t> f) {
        if (g.size() != 3 || f.size() != 2) throw std::invalid_argument("nvfp4_linear use: malformed geometry");
        const auto selected = prepare_linear(cuda_index, g[0], g[1], g[2], f[0] != 0, static_cast<std::size_t>(f[1]));
        plan::PreparedUse use;
        use.workspaces = {selected->workspace_bytes};
        use.invocations = 0;
        use.attach = [selected](StageResourcePlan& plan) {
            auto& declarations = plan.nvfp4_plans;
            if (std::find(declarations.begin(), declarations.end(), selected) == declarations.end())
                declarations.push_back(selected);
        };
        use.handle = selected;
        return use;
    });
}

bool has_nvfp4_tensorcores(torch::Device device) {
    if (device.is_meta()) {
        const auto* scope = MetaOperatorPlanningScope::current();
        TORCH_CHECK(scope, "NVFP4 metadata hardware query requires a native planning scope");
        device = torch::Device(torch::kCUDA, scope->cuda_index());
    }
    if (!device.is_cuda()) return false;
    std::lock_guard lock(caps_mutex);
    const int index = device.index();
    if (const auto it = caps.find(index); it != caps.end()) return it->second;
    cudaDeviceProp properties{};
    const bool supported = cudaGetDeviceProperties(&properties, index) == cudaSuccess && properties.major >= 10;
    caps.emplace(index, supported);
    return supported;
}

at::Tensor nvfp4_linear(const at::Tensor& input, const at::Tensor& weight,
                       const at::Tensor& weight_blocks, const at::Tensor& weight_global,
                       const at::Tensor& bias) {
    if (input.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        TORCH_CHECK(scope, "NVFP4 metadata execution requires a native planning scope");
        const auto k = fb::dim(input, -1);
        const auto n = plan::Dim(weight.size(0));
        const auto m = fb::leading_rows(input);
        plan::OperatorUseScope use("nvfp4_linear", {m, n, k},
            {bias.defined() && bias.numel() ? 1 : 0, static_cast<std::int64_t>(scope->workspace_limit())});
        const auto selected = std::static_pointer_cast<const LinearPlan>(use.prepared().handle);
        ScaleTiles tiles;
        auto [packed, scales, global] = quant_activation_cuda(input, &tiles);
        const auto blocked = to_blocked(scales, tiles);
        const auto alpha = (global * weight_global.to(torch::kFloat32)).contiguous();
        const auto beta = torch::zeros({1}, alpha.options());
        auto result = fb::empty({m, n}, input.options());
        const auto bias_value = bias.defined() ? bias.to(torch::kBFloat16).contiguous() : at::Tensor();
        const auto workspace = scope->workspace(selected->workspace_bytes);
        auto shape = fb::shape(input); shape.back() = n;
        return fb::reshape(result, shape);
    }
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kBFloat16 && input.dim() >= 2,
                "nvfp4: input must be a CUDA bf16 tensor of rank >= 2");
    const auto device = input.device();
    c10::cuda::CUDAGuard guard(device);
    TORCH_CHECK(weight.device() == device && weight.dim() == 2 && weight.is_contiguous() &&
                (weight.scalar_type() == torch::kUInt8 || weight.scalar_type() == c10::kFloat4_e2m1fn_x2),
                "nvfp4: packed weights must be contiguous and on the input device");
    TORCH_CHECK(weight_blocks.device() == device && weight_blocks.is_contiguous() &&
                weight_blocks.scalar_type() == c10::kFloat8_e4m3fn,
                "nvfp4: blocked scales must be contiguous e4m3 on the input device");
    TORCH_CHECK(weight_global.device() == device && weight_global.numel() == 1,
                "nvfp4: global scale must be a scalar on the input device");
    const int64_t k = input.size(-1), n = weight.size(0);
    TORCH_CHECK(k > 0 && k % 16 == 0 && weight.size(1) * 2 == k, "nvfp4: inconsistent packed dimensions");
    const int64_t m = input.numel() / k;
    TORCH_CHECK(n > 0 && m > 0, "nvfp4: empty matrix");
    TORCH_CHECK(weight_blocks.numel() >= ((n + 127) / 128 * 128) * ((k / 16 + 3) / 4 * 4),
                "nvfp4: weight scale storage is smaller than the padded block layout");
    const bool with_bias = bias.defined() && bias.numel();
    const auto resources = StageResourcePlanScope::current();
    std::shared_ptr<const LinearPlan> plan;
    if (resources) {
        for (const auto& candidate : resources->nvfp4_plans) {
            if (candidate->cuda_index == device.index() && candidate->m == m &&
                candidate->n == n && candidate->k == k && candidate->with_bias == with_bias) {
                plan = candidate;
                break;
            }
        }
        TORCH_CHECK(plan,
            "nvfp4: GEMM geometry was omitted from the committed stage plan");
    }
    TORCH_CHECK(resources || !fb::ExecutionScope::current(),
        "nvfp4: GPU stage has no committed resource plan");
    if (!plan) plan = prepare_linear(device.index(), m, n, k, with_bias,
        resources ? resources->library_workspace_bytes : at::cuda::getCUDABlasLtWorkspaceSize());
    auto* arena = fb::FbCudaAllocator::instance().arena(device.index());
    TORCH_CHECK(arena, "nvfp4: execution requires a managed physical arena");
    auto device_claim = arena->device_claim();
    FB_CHECK_REASON(device_claim, ErrorReason::CardUnavailable, "nvfp4: execution device is unavailable");
    fb::LifetimeScope transient(fb::Lifetime::Transient);
    ScaleTiles tiles;
    auto [packed, block_scale, global_scale] = quant_activation_cuda(input, &tiles);
    auto activation_blocks = to_blocked(block_scale, tiles);
    // Every invocation owns its alpha and beta on this device and stream. The
    // tensor allocator retains their storage until the queued GEMM finishes.
    // No process-global device address or mutable cross-stream scalar is used.
    auto alpha = (global_scale * weight_global.to(torch::kFloat32)).contiguous();
    auto beta = torch::zeros({1}, alpha.options());
    auto output = torch::empty({m, n}, input.options());
    auto bias_value = bias;
    if (bias.defined() && bias.numel()) {
        TORCH_CHECK(bias.device() == device && bias.numel() == n, "nvfp4: inconsistent bias");
        bias_value = bias.to(torch::kBFloat16).contiguous();
    }

    // Row-major output [m,n] is column-major [n,m]. Transpose the packed
    // weight operand [k,n], then multiply by packed activations [k,m].
    Matmul operation;
    configure_operation(operation, with_bias);
    operation.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, weight_blocks.const_data_ptr());
    operation.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, activation_blocks.const_data_ptr());
    if (bias_value.defined() && bias_value.numel()) {
        operation.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias_value.const_data_ptr());
    }
    Layout a(CUDA_R_4F_E2M1, k, n, k), b(CUDA_R_4F_E2M1, k, m, k);
    Layout c(CUDA_R_16BF, n, m, n), d(CUDA_R_16BF, n, m, n);
    auto workspace = fb::FbCudaAllocator::instance().allocate(plan->workspace_bytes);
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    const auto* algorithm = static_cast<const cublasLtMatmulAlgo_t*>(plan->algorithm.get());
    // beta is zero. cuBLAS requires a distinct non-null C address but does not
    // read C; the weight buffer remains owned through completion as well.
    checked(cublasLtMatmul(handle, operation.value, alpha.const_data_ptr(), weight.const_data_ptr(), a.value,
                          packed.const_data_ptr(), b.value, beta.const_data_ptr(), weight.const_data_ptr(), c.value,
                          output.mutable_data_ptr(), d.value, algorithm, workspace.get(), plan->workspace_bytes,
                          c10::cuda::getCurrentCUDAStream(device.index()).stream()), "matrix multiply");
    auto sizes = input.sizes().vec();
    sizes.back() = n;
    return output.reshape(sizes);
}
}
