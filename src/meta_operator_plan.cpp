#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/size_class.hpp"
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/native/ConvUtils.h>
#include <torch/library.h>
#include <algorithm>
#include <mutex>

namespace foxburrow {
namespace {
thread_local MetaOperatorPlanningScope* active = nullptr;
}
MetaOperatorPlanningScope::MetaOperatorPlanningScope(int device, StageResourcePlan& plan,
    std::size_t workspace_limit)
    : cuda_index_(device), plan_(plan), workspace_limit_(workspace_limit), previous_(active) {
    if (device < 0) throw std::invalid_argument("metadata operator plan requires a CUDA device");
    active = this;
}
MetaOperatorPlanningScope::~MetaOperatorPlanningScope() { active = previous_; }
MetaOperatorPlanningScope* MetaOperatorPlanningScope::current() noexcept { return active; }
at::Tensor MetaOperatorPlanningScope::workspace(std::size_t bytes) {
    bytes = aligned_device_tensor_bytes(bytes);
    if (bytes > static_cast<std::size_t>(INT64_MAX)) throw std::overflow_error("metadata workspace overflow");
    plan_.library_workspace_bytes = std::max(plan_.library_workspace_bytes, bytes);
    return at::empty({static_cast<std::int64_t>(bytes)}, at::TensorOptions().device(at::kMeta).dtype(at::kByte));
}
std::vector<at::Tensor> MetaOperatorPlanningScope::workspaces(const std::vector<std::size_t>& bytes) {
    std::size_t total = 0;
    std::vector<at::Tensor> result;
    result.reserve(bytes.size());
    for (const auto count : bytes) {
        total = checked_resource_add(total, aligned_device_tensor_bytes(count));
        result.push_back(workspace(count));
    }
    plan_.library_workspace_bytes = std::max(plan_.library_workspace_bytes, total);
    return result;
}

namespace {
at::Tensor reflection_pad2d_meta(const at::Tensor& input, c10::SymIntArrayRef padding) {
    TORCH_CHECK((input.dim() == 3 || input.dim() == 4) && padding.size() == 4,
                "reflection_pad2d requires rank three or four and four padding values");
    const auto left = padding[0].expect_int(), right = padding[1].expect_int();
    const auto top = padding[2].expect_int(), bottom = padding[3].expect_int();
    const auto height = input.size(-2), width = input.size(-1);
    TORCH_CHECK(height > 0 && width > 0 && input.size(-3) > 0,
                "reflection_pad2d requires nonempty channel and spatial dimensions");
    TORCH_CHECK(left < width && right < width && top < height && bottom < height,
                "reflection_pad2d padding must be smaller than its input dimension");
    auto shape = input.sizes().vec();
    shape[shape.size() - 2] += top + bottom;
    shape[shape.size() - 1] += left + right;
    TORCH_CHECK(shape[shape.size() - 2] >= 0 && shape.back() >= 0 &&
                (shape[shape.size() - 2] > 0 || shape.back() > 0),
                "reflection_pad2d output dimensions are invalid");
    // Installed CUDA creates the contiguous output before normalizing input.
    auto output = at::empty(shape, input.options(), at::MemoryFormat::Contiguous);
    if (output.numel()) { auto contiguous = input.contiguous(); }
    return output;
}
at::Tensor index_select_meta(const at::Tensor& input, std::int64_t dim,
                             const at::Tensor& index) {
    TORCH_CHECK(index.dim() <= 1, "index_select: index must be a vector or scalar");
    TORCH_CHECK(index.scalar_type() == at::kInt || index.scalar_type() == at::kLong,
                "index_select: index must have int32 or int64 dtype");
    const auto rank = std::max<std::int64_t>(1, input.dim());
    TORCH_CHECK(dim >= -rank && dim < rank, "index_select: dimension out of range");
    if (dim < 0) dim += rank;
    auto shape = input.sizes().vec();
    if (input.dim() == 0) {
        TORCH_CHECK(index.numel() == 1, "index_select: scalar input requires one index");
    } else {
        shape[static_cast<std::size_t>(dim)] = index.numel();
    }
    return at::empty(shape, input.options(), at::MemoryFormat::Contiguous);
}
at::Tensor convolution_meta_impl(const at::Tensor& input, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias, at::IntArrayRef stride, at::IntArrayRef padding,
    at::IntArrayRef dilation, bool transposed, at::IntArrayRef output_padding, std::int64_t groups) {
    const auto dims = input.dim() - 2;
    if (dims < 1 || dims > 3 || weight.dim() != input.dim() || groups <= 0)
        throw std::invalid_argument("invalid metadata convolution geometry");
    const auto extent = [](at::IntArrayRef values, std::int64_t index) {
        return values.size() == 1 ? values[0] : values.at(index);
    };
    auto shape = input.sizes().vec();
    shape[1] = transposed ? weight.size(1) * groups : weight.size(0);
    for (std::int64_t dim = 0; dim < dims; ++dim) {
        const auto step = extent(stride, dim), pad = extent(padding, dim);
        const auto spacing = extent(dilation, dim), kernel = weight.size(dim + 2);
        shape[dim + 2] = transposed
            ? (input.size(dim + 2) - 1) * step - 2 * pad + spacing * (kernel - 1) + extent(output_padding, dim) + 1
            : (input.size(dim + 2) + 2 * pad - spacing * (kernel - 1) - 1) / step + 1;
        if (shape[dim + 2] <= 0) throw std::invalid_argument("empty metadata convolution output");
    }
    (void)bias;
    const auto memory_format = at::native::cudnn_conv_suggest_memory_format(input, weight);
    // The installed _convolution normalizes its input before entering the
    // managed cudnn_convolution boundary; the original filter is passed through.
    const auto normalized = input.contiguous(memory_format);
    auto options = input.options();
    auto output = at::empty(shape, options, memory_format);
    if (auto* scope = MetaOperatorPlanningScope::current()) {
        ConvolutionGeometry geometry;
        geometry.input_shape = input.sizes().vec();
        geometry.weight_shape = weight.sizes().vec();
        geometry.input_strides = normalized.strides().vec();
        geometry.weight_strides = weight.strides().vec();
        geometry.stride = stride.vec(); geometry.padding = padding.vec();
        geometry.dilation = dilation.vec(); geometry.output_padding = output_padding.vec();
        geometry.transposed = transposed; geometry.groups = groups;
        geometry.dtype = input.scalar_type();
        geometry.deterministic = at::globalContext().deterministicCuDNN();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        std::shared_ptr<const ConvolutionPlan> native;
        { MetaAllocationTracePause pause; native = prepare_convolution(scope->cuda_index(), geometry, scope->workspace_limit()); }
        auto& plan = scope->plan();
        if (std::find(plan.convolution_plans.begin(), plan.convolution_plans.end(), native) == plan.convolution_plans.end())
            plan.convolution_plans.push_back(native);
        auto workspace = scope->workspace(native->workspace_bytes());
        ++plan.operator_invocations;
        double kernel_elements = 1;
        for (std::int64_t dim = 2; dim < weight.dim(); ++dim) kernel_elements *= weight.size(dim);
        plan.compute_operations += 2.0 * output.numel() * (input.size(1) / groups) * kernel_elements;
    }
    return output;
}
at::Tensor convolution_meta(const at::Tensor& input, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias, c10::SymIntArrayRef stride, c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation, bool transposed, c10::SymIntArrayRef output_padding, c10::SymInt groups) {
    const auto concrete = [](c10::SymIntArrayRef values) {
        std::vector<std::int64_t> result;
        result.reserve(values.size());
        for (const auto& value : values) result.push_back(value.expect_int());
        return result;
    };
    return convolution_meta_impl(input, weight, bias, concrete(stride), concrete(padding),
        concrete(dilation), transposed, concrete(output_padding), groups.expect_int());
}
}

void install_meta_operator_planning() {
    static auto implementation = std::make_unique<torch::Library>(torch::Library::IMPL,
        "aten", c10::DispatchKey::Meta, __FILE__, __LINE__);
    static std::once_flag installed;
    std::call_once(installed, [] {
        implementation->impl("convolution", TORCH_FN(convolution_meta));
        implementation->impl("index_select", TORCH_FN(index_select_meta));
        implementation->impl("reflection_pad2d", TORCH_FN(reflection_pad2d_meta));
    });
}
}  // namespace foxburrow
