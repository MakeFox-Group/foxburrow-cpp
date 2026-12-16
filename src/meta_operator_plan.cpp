#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/convolution_layout.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/train_autograd.hpp"
#include <ATen/ATen.h>
#include <ATen/ScalarOps.h>
#include <ATen/ops/resize_native.h>
#include <ATen/AccumulateType.h>
#include <ATen/Context.h>
#include <ATen/TensorIterator.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/native/ConvUtils.h>
#include <ATen/native/layer_norm.h>
#include <ATen/native/Resize.h>
#include <torch/library.h>
#include <algorithm>
#include <mutex>

namespace foxburrow {
namespace {
const at::Tensor& resize_meta(const at::Tensor& input, c10::SymIntArrayRef shape,
                             std::optional<at::MemoryFormat> memory_format) {
    auto storage = input.storage();
    const auto previous_bytes = storage.nbytes();
    at::native::resize__symint(input, shape, memory_format);
    const auto required_bytes = storage.nbytes();
    if (required_bytes > previous_bytes) {
        // Native Meta resize changes only nbytes. CUDA resize obtains a new
        // allocation while the old storage remains alive, then replaces it.
        // Preserve that sequence so arange and growing out tensors contribute
        // their real allocations and cached-slot lifetimes to the stage plan.
        auto* allocator = storage.allocator();
        TORCH_CHECK(allocator, "metadata storage growth has no allocator");
        auto replacement = allocator->allocate(required_bytes);
        storage.set_data_ptr(std::move(replacement));
    }
    return input;
}
at::Tensor pow_scalar_meta(const at::Scalar& base, const at::Tensor& exponent) {
    auto output = at::empty(exponent.sizes(),
        exponent.options().dtype(at::result_type(base, exponent)));
    if (!base.equal(1.0)) {
        // Native pow.Scalar allocates its output, then a device scalar and
        // redispatches to Tensor_Tensor. The stock Meta kernel stops after
        // the output; even that missing scalar changes later best-fit reuse.
        const auto scalar = at::native::wrapped_scalar_tensor(base, exponent.device());
        at::pow_out(output, scalar, exponent);
    }
    return output;
}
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
    auto tensor = at::empty({static_cast<std::int64_t>(bytes)}, at::TensorOptions().device(at::kMeta).dtype(at::kByte));
    if (auto* trace = plan::PlanTrace::active()) trace->note_workspace(tensor);   // a Workspace atom (§5.3)
    return tensor;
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
at::Tensor& nan_to_num_out_meta(const at::Tensor& input,
    std::optional<double> nan, std::optional<double> positive_infinity,
    std::optional<double> negative_infinity, at::Tensor& output) {
    TORCH_CHECK(input.scalar_type() == output.scalar_type(),
                "nan_to_num requires matching input and output dtypes");
    (void)nan; (void)positive_infinity; (void)negative_infinity;
    if (c10::isIntegralType(input.scalar_type(), true)) {
        at::native::resize_output(output, input.sizes());
        output.copy_(input);
    } else {
        auto iterator = at::TensorIterator::unary_op(output, input);
    }
    return output;
}
at::Tensor& abs_out_meta(const at::Tensor& input, at::Tensor& output) {
    // The installed unary implementation uses TensorIterator to resize the
    // caller's output and preserve its layout. Complex-to-real abs first
    // materializes a complex temporary, then copies its real view.
    if (input.is_complex() && !output.is_complex()) {
        const auto real_type = c10::toRealValueType(input.scalar_type());
        TORCH_CHECK(c10::canCast(real_type, output.scalar_type()),
                    "absolute value cannot cast its result to the output dtype");
        auto intermediate = at::empty({0}, input.options());
        auto iterator = at::TensorIterator::unary_op(intermediate, input);
        at::native::resize_output(output, intermediate.sizes());
        output.copy_(at::real(intermediate));
    } else {
        auto iterator = at::TensorIterator::unary_op(output, input);
    }
    return output;
}
at::Tensor relu_meta(const at::Tensor& input) {
    TORCH_CHECK(input.scalar_type() != at::kBool, "Boolean inputs not supported for relu");
    return at::clamp_min(input, 0);
}
at::Tensor& relu_inplace_meta(at::Tensor& input) {
    TORCH_CHECK(input.scalar_type() != at::kBool, "Boolean inputs not supported for relu");
    return at::clamp_min_(input, 0);
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_group_norm_meta(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, c10::SymInt batch,
    c10::SymInt channels, c10::SymInt spatial_size, std::int64_t groups, double eps) {
    const auto n = batch.expect_int(), c = channels.expect_int(), spatial = spatial_size.expect_int();
    const auto gamma = weight.value_or(at::Tensor()), beta = bias.value_or(at::Tensor());
    TORCH_CHECK(groups > 0 && c % groups == 0, "group norm channels must be divisible by groups");
    TORCH_CHECK(!gamma.defined() || (gamma.dim() == 1 && gamma.numel() == c),
                "group norm weight must have one value per channel");
    TORCH_CHECK(!beta.defined() || (beta.dim() == 1 && beta.numel() == c),
                "group norm bias must have one value per channel");
    TORCH_CHECK(input.is_contiguous(), "native CUDA group norm requires contiguous input");
    TORCH_CHECK(input.numel() == n * c * spatial, "group norm input geometry is inconsistent");
    TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kDouble ||
                input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16,
                "native CUDA group norm requires floating-point input");
    TORCH_CHECK((!gamma.defined() || gamma.scalar_type() == input.scalar_type()) &&
                (!beta.defined() || beta.scalar_type() == input.scalar_type()),
                "native CUDA group norm requires affine tensors matching its input dtype");
    (void)eps;
    // The native CUDA boundary receives already contiguous input, creates the
    // three returned tensors, then holds accumulation and affine scratch through
    // its kernels. Trace those exact independent allocations and aliases.
    auto output = at::empty_like(input, {}, at::MemoryFormat::Contiguous);
    auto mean = at::empty({n, groups}, input.options());
    auto rstd = at::empty({n, groups}, input.options());
    if (n != 0) {
        const bool low_precision = input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16;
        const auto accumulation = input.options().dtype(low_precision ? at::kFloat : input.scalar_type());
        auto mean_acc = low_precision ? at::empty(mean.sizes(), accumulation) : mean;
        auto rstd_acc = low_precision ? at::empty(rstd.sizes(), accumulation) : rstd;
        if (spatial != 1 && (gamma.defined() || beta.defined())) {
            auto a = at::empty({n, c}, accumulation);
            auto b = at::empty({n, c}, accumulation);
        }
    }
    if (auto* scope = MetaOperatorPlanningScope::current()) ++scope->plan().operator_invocations;
    return {std::move(output), std::move(mean), std::move(rstd)};
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_meta(
    const at::Tensor& input, c10::SymIntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    double eps) {
    std::vector<std::int64_t> shape;
    shape.reserve(normalized_shape.size());
    for (const auto& value : normalized_shape) shape.push_back(value.expect_int());
    const auto affine_weight = weight.value_or(at::Tensor());
    const auto affine_bias = bias.value_or(at::Tensor());
    const auto [rows, columns] = at::native::_check_layer_norm_inputs(input, shape,
        affine_weight, affine_bias);
    (void)columns; (void)eps;
    // Match native CUDA's allocation order and aliasing. The generic composite
    // implementation uses batch norm and has different temporary storage.
    const auto contiguous = input.contiguous();
    const auto gamma = affine_weight.defined() ? affine_weight.contiguous() : at::Tensor();
    const auto beta = affine_bias.defined() ? affine_bias.contiguous() : at::Tensor();
    auto output = at::empty_like(contiguous, {}, at::MemoryFormat::Contiguous);
    const auto options = input.options().dtype(at::toAccumulateType(input.scalar_type(), true));
    auto mean = at::empty({rows}, options);
    auto rstd = at::empty({rows}, options);
    auto statistics_shape = input.sizes().vec();
    for (std::size_t axis = statistics_shape.size() - shape.size(); axis < statistics_shape.size(); ++axis)
        statistics_shape[axis] = 1;
    if (auto* scope = MetaOperatorPlanningScope::current()) ++scope->plan().operator_invocations;
    return {std::move(output), mean.view(statistics_shape), rstd.view(statistics_shape)};
}
at::Tensor flip_meta(const at::Tensor& input, at::IntArrayRef dimensions) {
    TORCH_CHECK(input.scalar_type() != at::kQUInt4x2 && input.scalar_type() != at::kQUInt2x4,
                "flip does not support packed quantized input");
    (void)at::dim_list_to_bitset(dimensions, input.dim());
    // Installed TensorTransformations.cpp allocates one preserve-format output.
    // Its TensorIterator reverses strides without allocating input scratch.
    return at::empty_like(input, at::MemoryFormat::Preserve);
}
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
    // managed cudnn_convolution boundary. Expanded filters must also become
    // dense: cuDNN filter descriptors cannot represent overlapping strides.
    const auto normalized = input.contiguous(memory_format);
    const auto normalized_weight = weight.contiguous(memory_format);
    auto options = input.options();
    auto output = at::empty_strided(shape,
        convolution_output_strides(normalized.strides().vec(), shape), options);
    if (auto* scope = MetaOperatorPlanningScope::current()) {
        ConvolutionGeometry geometry;
        geometry.input_shape = input.sizes().vec();
        geometry.weight_shape = normalized_weight.sizes().vec();
        geometry.input_strides = normalized.strides().vec();
        geometry.weight_strides = normalized_weight.strides().vec();
        geometry.input_alignment = convolution_tensor_alignment(normalized);
        geometry.weight_alignment = convolution_tensor_alignment(normalized_weight);
        geometry.stride = stride.vec(); geometry.padding = padding.vec();
        geometry.dilation = dilation.vec(); geometry.output_padding = output_padding.vec();
        geometry.transposed = transposed; geometry.groups = groups;
        geometry.dtype = input.scalar_type();
        geometry.deterministic = at::globalContext().deterministicCuDNN()
            || train::DeterministicScope::enabled();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        // PyTorch presents Conv1d to cuDNN as a 2-D convolution with a
        // singleton leading spatial axis.  The metadata boundary runs before
        // that adapter, so mirror it here or the prepared rank-3 geometry can
        // never match the rank-4 tensors at the managed cuDNN boundary.
        if (dims == 1) {
            geometry.input_shape.insert(geometry.input_shape.begin() + 2, 1);
            geometry.input_strides.insert(geometry.input_strides.begin() + 2,
                geometry.input_strides.back() * geometry.input_shape.back());
            geometry.weight_shape.insert(geometry.weight_shape.begin() + 2, 1);
            geometry.weight_strides.insert(geometry.weight_strides.begin() + 2,
                geometry.weight_strides.back() * geometry.weight_shape.back());
            geometry.stride.insert(geometry.stride.begin(), 1);
            geometry.padding.insert(geometry.padding.begin(), 0);
            geometry.dilation.insert(geometry.dilation.begin(), 1);
            geometry.output_padding.insert(geometry.output_padding.begin(), 0);
        }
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
        implementation->impl("resize_", TORCH_FN(resize_meta));
        implementation->impl("convolution", TORCH_FN(convolution_meta));
        implementation->impl("index_select", TORCH_FN(index_select_meta));
        implementation->impl("reflection_pad2d", TORCH_FN(reflection_pad2d_meta));
        implementation->impl("flip", TORCH_FN(flip_meta));
        implementation->impl("native_layer_norm", TORCH_FN(native_layer_norm_meta));
        implementation->impl("native_group_norm", TORCH_FN(native_group_norm_meta));
        implementation->impl("relu", TORCH_FN(relu_meta));
        implementation->impl("relu_", TORCH_FN(relu_inplace_meta));
        implementation->impl("abs.out", TORCH_FN(abs_out_meta));
        implementation->impl("pow.Scalar", TORCH_FN(pow_scalar_meta));
        implementation->impl("nan_to_num.out", TORCH_FN(nan_to_num_out_meta));
    });
}
}  // namespace foxburrow
