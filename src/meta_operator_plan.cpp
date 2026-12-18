#include "foxburrow/plan_access.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/kernel_tuning.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/convolution_layout.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/resource_liveness.hpp"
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
#include <array>
#include <mutex>
#include <numeric>
#include <span>

namespace foxburrow {
namespace {
// A temporary an operator makes inside itself, contiguous at `sizes` (no output: R2 explains it by its layout,
// as convolution's normalising copies are).
void explain_scratch(const at::Tensor& tensor, const plan::Shape& sizes) {
    if (auto* trace = plan::PlanTrace::active())
        trace->explain_internal(tensor, plan::Layout{sizes, plan::contiguous_strides(sizes), plan::Dim(0)});
}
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
        if (previous_bytes == 0) plan::detail::on_meta_storage_replaced(input);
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
        explain_scratch(scalar, {});   // (one element whatever the job)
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
    const PlanStructureScope::Workspace record(bytes);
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
        explain_scratch(intermediate, fb::shape(input));
        at::native::resize_output(output, intermediate.sizes());
        output.copy_(at::real(intermediate));
    } else {
        auto iterator = at::TensorIterator::unary_op(output, input);
    }
    return output;
}
// Stock LibTorch's Meta forms of these operators leave the out argument at its empty starting shape and hand a
// RecordFunction observer no outputs (plan_rules_check --operators, 2026-12-17): a plan trace through one could
// not be ruled. They are computed here as their CPU kernels are, through TensorIterator (which resizes `out`
// to the broadcast shape in the inputs' memory format), so the trace sees a real output.
at::TensorIterator meta_iterator(at::Tensor& out, std::initializer_list<const at::Tensor*> inputs) {
    at::TensorIteratorConfig config;
    // (a Python scalar arrives as a CPU 0-dim wrapped number beside Meta tensors, as in LibTorch's binary ops)
    config.check_all_same_dtype(false).allow_cpu_scalars(true).add_output(out);
    for (const auto* input : inputs) config.add_const_input(*input);
    return config.build();
}
// The output's options: the first operand that is not a CPU 0-dim scalar (LibTorch's out_device), at `dtype`.
at::TensorOptions output_options(std::initializer_list<const at::Tensor*> operands, c10::ScalarType dtype) {
    for (const auto* t : operands)
        if (!(t->dim() == 0 && t->device().is_cpu())) return t->options().dtype(dtype);
    return (*operands.begin())->options().dtype(dtype);
}
at::Tensor& logical_not_out_meta(const at::Tensor& self, at::Tensor& out) {
    (void)meta_iterator(out, {&self});
    return out;
}
at::Tensor& logical_and_out_meta(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    (void)meta_iterator(out, {&self, &other});
    return out;
}
at::Tensor& logical_or_out_meta(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    (void)meta_iterator(out, {&self, &other});
    return out;
}
at::Tensor where_self_meta(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other) {
    auto out = at::empty({0}, output_options({&condition, &self, &other}, at::result_type(self, other)));
    (void)meta_iterator(out, {&condition, &self, &other});
    return out;
}
at::Tensor shift_tensor_meta(const at::Tensor& self, const at::Tensor& other) {
    auto out = at::empty({0}, output_options({&self, &other}, at::result_type(self, other)));
    (void)meta_iterator(out, {&self, &other});
    return out;
}
at::Tensor shift_scalar_meta(const at::Tensor& self, const at::Scalar& other) {
    auto out = at::empty({0}, self.options().dtype(at::result_type(self, other)));
    (void)meta_iterator(out, {&self});
    return out;
}
// isnan has no Meta kernel in LibTorch 2.13; its definition is self != self (ATen TensorCompare.cpp), which
// the Meta key then runs as the ruled ne (isnan stays a transparent composite).
at::Tensor isnan_meta(const at::Tensor& self) { return at::ne(self, self); }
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
        const auto in = fb::shape(input);   // ([N, C, ...]: the batch and channels as the trace has them)
        auto mean_acc = low_precision ? at::empty(mean.sizes(), accumulation) : mean;
        auto rstd_acc = low_precision ? at::empty(rstd.sizes(), accumulation) : rstd;
        if (low_precision) {
            explain_scratch(mean_acc, {in[0], plan::Dim(groups)});
            explain_scratch(rstd_acc, {in[0], plan::Dim(groups)});
        }
        if (spatial != 1 && (gamma.defined() || beta.defined())) {
            auto a = at::empty({n, c}, accumulation);
            auto b = at::empty({n, c}, accumulation);
            explain_scratch(a, {in[0], in[1]});
            explain_scratch(b, {in[0], in[1]});
        }
    }
    fb::count_work(fb::Dim(0), 1);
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
    if (!contiguous.is_same(input)) explain_scratch(contiguous, fb::shape(input));
    if (gamma.defined() && !gamma.is_same(affine_weight)) explain_scratch(gamma, plan::constant_shape(gamma.sizes().vec()));
    if (beta.defined() && !beta.is_same(affine_bias)) explain_scratch(beta, plan::constant_shape(beta.sizes().vec()));
    auto output = at::empty_like(contiguous, {}, at::MemoryFormat::Contiguous);
    const auto options = input.options().dtype(at::toAccumulateType(input.scalar_type(), true));
    auto mean = at::empty({rows}, options);
    auto rstd = at::empty({rows}, options);
    auto statistics_shape = input.sizes().vec();
    for (std::size_t axis = statistics_shape.size() - shape.size(); axis < statistics_shape.size(); ++axis)
        statistics_shape[axis] = 1;
    fb::count_work(fb::Dim(0), 1);
    return {std::move(output), mean.view(statistics_shape), rstd.view(statistics_shape)};
}
at::Tensor dot_meta(const at::Tensor& self, const at::Tensor& other) {
    // CUDA's dot (native/cuda/Blas.cpp dot_cuda): the checks of dot_check, then one 0-D output of self's options
    // (the cuBLAS call writes it; no scratch). Stock LibTorch registers no Meta kernel for dot.
    TORCH_CHECK(self.dim() == 1 && other.dim() == 1, "1D tensors expected, but got ", self.dim(), "D and ",
                other.dim(), "D tensors");
    TORCH_CHECK(self.scalar_type() == other.scalar_type(), "dot : expected both vectors to have same dtype, but found ",
                self.scalar_type(), " and ", other.scalar_type());
    TORCH_CHECK(self.numel() == other.numel(), "inconsistent tensor size, expected tensor [", self.numel(),
                "] and src [", other.numel(), "] to have the same number of elements, but got ", self.numel(), " and ",
                other.numel(), " elements respectively");
    return at::empty({}, self.options());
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
    if (output.numel()) {
        auto contiguous = input.contiguous();
        if (!contiguous.is_same(input)) explain_scratch(contiguous, fb::shape(input));
    }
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
// The "convolution" use, the one layout: geometry [rank, input sizes, strides, offset, weight sizes, strides,
// offset]; flags [transposed, groups, dtype, deterministic, tf32, workspace limit, stride, padding, dilation,
// output padding (one per spatial axis each)]. Under a MetaOperatorPlanningScope (its workspace limit).
struct ConvolutionUse { plan::Shape geometry; std::vector<std::int64_t> flags; };
ConvolutionUse convolution_use_of(const plan::Layout& input, const at::Tensor& weight, bool transposed,
                                  std::int64_t groups, c10::ScalarType dtype,
                                  const std::array<std::vector<std::int64_t>, 4>& lists) {
    ConvolutionUse use;
    use.geometry.push_back(plan::Dim(static_cast<std::int64_t>(input.sizes.size())));
    use.geometry.insert(use.geometry.end(), input.sizes.begin(), input.sizes.end());
    use.geometry.insert(use.geometry.end(), input.strides.begin(), input.strides.end());
    use.geometry.push_back(input.offset);
    for (const auto v : weight.sizes()) use.geometry.push_back(plan::Dim(v));
    for (const auto v : weight.strides()) use.geometry.push_back(plan::Dim(v));
    use.geometry.push_back(plan::Dim(weight.storage_offset()));
    use.flags = {transposed ? 1 : 0, groups, static_cast<std::int64_t>(dtype),
                 (at::globalContext().deterministicCuDNN() || train::DeterministicScope::enabled()) ? 1 : 0,
                 at::globalContext().allowTF32CuDNN() ? 1 : 0,
                 static_cast<std::int64_t>(MetaOperatorPlanningScope::current()->workspace_limit())};
    for (const auto& list : lists) use.flags.insert(use.flags.end(), list.begin(), list.end());
    return use;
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
    if (MetaOperatorPlanningScope::current()) {
        // One library operator use (§5.3): the input's sizes, strides and offset as Dims (the normalised
        // input is the input itself when already in the suggested format, else dense in that format), the
        // weight's as constants, the arguments as flags. The preparer builds the cuDNN geometry from them.
        auto* trace = plan::PlanTrace::active();
        plan::Shape in_sizes, in_strides;
        plan::Dim in_offset(0);
        if (trace) {
            const auto layout = trace->layout_of(input);
            in_sizes = layout.sizes;
            if (normalized.unsafeGetTensorImpl() == input.unsafeGetTensorImpl()) {
                in_strides = layout.strides;
                in_offset = layout.offset;
            } else if (memory_format == at::MemoryFormat::Contiguous) {
                in_strides = plan::contiguous_strides(in_sizes);
            } else {
                std::vector<std::size_t> order{1};   // channels innermost, then the spatial axes, then batch
                for (auto d = static_cast<std::size_t>(input.dim()) - 1; d >= 2; --d) order.push_back(d);
                order.push_back(0);
                in_strides = plan::dense_strides_in_order(in_sizes, order);
            }
            // (the copies are this operator's temporaries: explained by their layouts, the weight's constant)
            if (normalized.unsafeGetTensorImpl() != input.unsafeGetTensorImpl())
                trace->explain_internal(normalized, plan::Layout{in_sizes, in_strides, plan::Dim(0)});
            if (normalized_weight.unsafeGetTensorImpl() != weight.unsafeGetTensorImpl())
                trace->explain_internal(normalized_weight, plan::Layout{plan::constant_shape(normalized_weight.sizes().vec()),
                                                                        plan::constant_shape(normalized_weight.strides().vec()),
                                                                        plan::Dim(0)});
        } else {
            in_sizes = plan::constant_shape(input.sizes().vec());
            in_strides = plan::constant_shape(normalized.strides().vec());
            in_offset = plan::Dim(normalized.storage_offset());
        }
        std::array<std::vector<std::int64_t>, 4> lists;
        std::size_t which = 0;
        for (const auto* list : {&stride, &padding, &dilation, &output_padding}) {
            for (std::int64_t dim = 0; dim < dims; ++dim) lists[which].push_back(extent(*list, dim));
            ++which;
        }
        auto use = convolution_use_of(plan::Layout{in_sizes, in_strides, in_offset}, normalized_weight, transposed,
                                      groups, input.scalar_type(), lists);
        (void)plan::trace_use("convolution", use.geometry, std::move(use.flags));
    }
    return output;
}

// The convolution preparer: geometry [rank, input sizes, input strides, input offset, weight sizes, weight
// strides, weight offset]; flags [transposed, groups, dtype, deterministic, tf32, workspace limit, stride,
// padding, dilation, output padding (one per spatial axis each)].
plan::PreparedUse prepare_convolution_use(int cuda_index, std::span<const std::int64_t> g,
                                          std::span<const std::int64_t> f) {
    if (g.empty()) throw std::invalid_argument("convolution use: empty geometry");
    const auto rank = static_cast<std::size_t>(g[0]);
    const auto dims = rank - 2;
    if (rank < 3 || rank > 5 || g.size() != 1 + 4 * rank + 2 || f.size() != 6 + 4 * dims)
        throw std::invalid_argument("convolution use: malformed geometry");
    const auto take = [&](std::size_t at, std::size_t n) { return std::vector<std::int64_t>(g.begin() + at, g.begin() + at + n); };
    const auto alignment = [](std::int64_t offset, c10::ScalarType dtype) {
        return std::gcd(std::int64_t{32}, (offset % 32) * static_cast<std::int64_t>(c10::elementSize(dtype)));
    };
    ConvolutionGeometry geometry;
    geometry.dtype = static_cast<c10::ScalarType>(f[2]);
    geometry.input_shape = take(1, rank);
    geometry.input_strides = take(1 + rank, rank);
    geometry.input_alignment = alignment(g[1 + 2 * rank], geometry.dtype);
    geometry.weight_shape = take(2 + 2 * rank, rank);
    geometry.weight_strides = take(2 + 3 * rank, rank);
    geometry.weight_alignment = alignment(g[2 + 4 * rank], geometry.dtype);
    geometry.transposed = f[0] != 0;
    geometry.groups = f[1];
    geometry.deterministic = f[3] != 0;
    geometry.allow_tf32 = f[4] != 0;
    const auto workspace_limit = static_cast<std::size_t>(f[5]);
    const auto list = [&](std::size_t k) { return std::vector<std::int64_t>(f.begin() + 6 + k * dims, f.begin() + 6 + (k + 1) * dims); };
    geometry.stride = list(0); geometry.padding = list(1); geometry.dilation = list(2); geometry.output_padding = list(3);
    const auto input_channels = geometry.input_shape[1];
    double kernel_elements = 1;
    for (std::size_t d = 2; d < rank; ++d) kernel_elements *= static_cast<double>(geometry.weight_shape[d]);
    // PyTorch presents Conv1d to cuDNN as a 2-D convolution with a singleton leading spatial axis; the
    // metadata boundary runs before that adapter, so mirror it or the prepared rank-3 geometry can never
    // match the rank-4 tensors at the managed cuDNN boundary.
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
    const auto native = prepare_convolution(cuda_index, geometry, workspace_limit);
    double output_elements = 1;
    for (const auto v : native->output_shape()) output_elements *= static_cast<double>(v);
    plan::PreparedUse use;
    use.workspaces = {native->workspace_bytes()};
    use.invocations = 1;
    use.compute_operations = 2.0 * output_elements * static_cast<double>(input_channels / geometry.groups) * kernel_elements;
    use.attach = [native](StageResourcePlan& plan) {
        if (std::find(plan.convolution_plans.begin(), plan.convolution_plans.end(), native) == plan.convolution_plans.end())
            plan.convolution_plans.push_back(native);
    };
    use.handle = native;
    return use;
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
        // (prepare_convolution keys its own cache on the measuring scope; so does the operator cache)
        plan::register_operator_kind("convolution", prepare_convolution_use,
                                     [] { return std::int64_t{kernel_tuning::measuring() && kernel_tuning::active()}; });
        register_attention_use();
        nvfp4::register_nvfp4_use();
        register_sage_use();
        fb::register_work_use();
        fb::register_topk_use();
        implementation->impl("resize_", TORCH_FN(resize_meta));
        implementation->impl("convolution", TORCH_FN(convolution_meta));
        implementation->impl("index_select", TORCH_FN(index_select_meta));
        implementation->impl("reflection_pad2d", TORCH_FN(reflection_pad2d_meta));
        implementation->impl("flip", TORCH_FN(flip_meta));
        implementation->impl("dot", TORCH_FN(dot_meta));
        implementation->impl("native_layer_norm", TORCH_FN(native_layer_norm_meta));
        implementation->impl("native_group_norm", TORCH_FN(native_group_norm_meta));
        implementation->impl("relu", TORCH_FN(relu_meta));
        implementation->impl("relu_", TORCH_FN(relu_inplace_meta));
        implementation->impl("abs.out", TORCH_FN(abs_out_meta));
        implementation->impl("pow.Scalar", TORCH_FN(pow_scalar_meta));
        implementation->impl("nan_to_num.out", TORCH_FN(nan_to_num_out_meta));
        implementation->impl("logical_not.out", TORCH_FN(logical_not_out_meta));
        implementation->impl("logical_and.out", TORCH_FN(logical_and_out_meta));
        implementation->impl("logical_or.out", TORCH_FN(logical_or_out_meta));
        implementation->impl("where.self", TORCH_FN(where_self_meta));
        implementation->impl("__lshift__.Tensor", TORCH_FN(shift_tensor_meta));
        implementation->impl("__lshift__.Scalar", TORCH_FN(shift_scalar_meta));
        implementation->impl("__rshift__.Tensor", TORCH_FN(shift_tensor_meta));
        implementation->impl("__rshift__.Scalar", TORCH_FN(shift_scalar_meta));
        implementation->impl("isnan", TORCH_FN(isnan_meta));
    });
}
ResourceLiveness::Value simulated_convolution(ResourceLiveness& live, const plan::Shape& input, c10::ScalarType dtype,
                                              const at::Tensor& weight, const std::vector<std::int64_t>& stride,
                                              const std::vector<std::int64_t>& padding,
                                              const std::vector<std::int64_t>& dilation, std::int64_t groups) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("a simulated convolution outside MetaOperatorPlanningScope");
    const auto rank = input.size();
    if (rank < 3 || rank > 5 || static_cast<std::size_t>(weight.dim()) != rank || groups <= 0 ||
        stride.size() != rank - 2 || padding.size() != rank - 2 || dilation.size() != rank - 2)
        throw std::invalid_argument("invalid simulated convolution geometry");
    if (!weight.is_contiguous()) throw std::invalid_argument("a simulated convolution's weight must be dense");
    if (weight.size(1) * groups != input[1].traced_value())
        throw std::invalid_argument("simulated convolution channels disagree with the weight and groups");
    auto conv = convolution_use_of(plan::Layout{input, plan::contiguous_strides(input), plan::Dim(0)}, weight, false,
                                   groups, dtype, {stride, padding, dilation, std::vector<std::int64_t>(rank - 2, 0)});
    plan::OperatorUseScope use("convolution", conv.geometry, std::move(conv.flags));
    plan::Shape output = input;
    output[1] = plan::Dim(weight.size(0));
    for (std::size_t d = 0; d + 2 < rank; ++d)
        output[d + 2] = plan::conv_output_side(input[d + 2], plan::Dim(weight.size(static_cast<std::int64_t>(d) + 2)),
                                               stride[d], padding[d], dilation[d]);
    for (std::size_t d = 2; d < rank; ++d)
        if (output[d].traced_value() <= 0) throw std::invalid_argument("empty simulated convolution output");
    auto result = live.tensor(std::move(output), dtype);
    const auto workspace = live.workspaces(use.prepared().workspaces);
    return result;
}

}  // namespace foxburrow
