#include "foxburrow/attention_plan.hpp"

#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>

#include <algorithm>
#include <type_traits>

namespace foxburrow {
namespace {
template<class Scalar>
EfficientAttentionStorage select_storage(const cudaDeviceProp& props,
    std::int64_t query_width, std::int64_t value_width,
    std::int64_t query_tokens, std::int64_t key_tokens, bool has_mask) {
    EfficientAttentionStorage result;
    const auto consider = [&](auto tag) {
        using Kernel = decltype(tag);
        if (result.supported || (has_mask && !Kernel::kSupportsBias) ||
            query_width > Kernel::kMaxK || value_width > Kernel::kMaxK ||
            (query_tokens * query_width) % Kernel::kAlignmentQ ||
            (key_tokens * query_width) % Kernel::kAlignmentK ||
            (key_tokens * value_width) % Kernel::kAlignmentV ||
            sizeof(typename Kernel::SharedStorage) > props.sharedMemPerBlockOptin) return;
        result.supported = true;
        result.accumulator = Kernel::kNeedsOutputAccumulatorBuffer;
    };
    // The installed cutlassF dispatcher visits these exact candidates for
    // SM80 through SM121. Allocation bases and normalized rows are aligned.
    using namespace PyTorchMemEffAttention;
    consider(AttentionKernel<Scalar, cutlass::arch::Sm80, true, 64, 64, 64, true, true>{});
    consider(AttentionKernel<Scalar, cutlass::arch::Sm80, true, 64, 128, 128, true, true>{});
    consider(AttentionKernel<Scalar, cutlass::arch::Sm80, true, 32, 128, 65536, true, true>{});
    return result;
}
}

EfficientAttentionStorage efficient_attention_storage(int cuda_index,
    c10::ScalarType dtype, std::int64_t query_width, std::int64_t value_width,
    std::int64_t query_tokens, std::int64_t key_tokens, bool has_mask) {
    const auto& props = *at::cuda::getDeviceProperties(cuda_index);
    const auto capability = props.major * 10 + props.minor;
    if (capability < 80 || capability > 121) return {};
    switch (dtype) {
    case c10::ScalarType::Half:
        return select_storage<cutlass::half_t>(props, query_width, value_width,
            query_tokens, key_tokens, has_mask);
    case c10::ScalarType::BFloat16:
        return select_storage<cutlass::bfloat16_t>(props, query_width, value_width,
            query_tokens, key_tokens, has_mask);
    case c10::ScalarType::Float:
        return select_storage<float>(props, query_width, value_width,
            query_tokens, key_tokens, has_mask);
    default: return {};
    }
}

namespace {
template<class Scalar>
EfficientAttentionBackwardStorage select_backward(const cudaDeviceProp& props, int capability,
    std::int64_t batch, std::int64_t heads, std::int64_t query_tokens, std::int64_t key_tokens,
    std::int64_t query_width, std::int64_t value_width) {
    EfficientAttentionBackwardStorage result;
    const auto widest = std::max(query_width, value_width);
    // _efficient_attention_backward's launchKernel, without the launch: the
    // first candidate that passes its tests is the one it runs.
    const auto consider = [&](auto tag) {
        using Kernel = decltype(tag);
        if (result.supported || Kernel::kMaxK < widest ||
            (Kernel::kKeysQueriesAlignedToBlockSize &&
             (query_tokens % Kernel::kBlockSizeI || key_tokens % Kernel::kBlockSizeJ)) ||
            // (The operator reads these as the strides of its [batch, tokens,
            // heads, width] views of dense [batch, heads, tokens, width] tensors.)
            (query_tokens * query_width) % Kernel::kMinimumAlignment ||
            (key_tokens * query_width) % Kernel::kMinimumAlignment ||
            (key_tokens * value_width) % Kernel::kMinimumAlignment ||
            sizeof(typename Kernel::SharedStorage) > props.sharedMemPerBlockOptin) return;
        typename Kernel::Params p;
        p.head_dim = static_cast<std::int32_t>(query_width);
        p.head_dim_value = static_cast<std::int32_t>(value_width);
        p.num_queries = static_cast<std::int32_t>(query_tokens);
        p.num_keys = static_cast<std::int32_t>(key_tokens);
        p.num_batches = static_cast<std::int32_t>(batch);
        p.num_heads = static_cast<std::int32_t>(heads);
        // Its heuristic for the number of key splits.
        const auto grid = p.getBlocksGrid();
        const auto parallelism_without_split_key = grid.x * grid.y * grid.z;
        p.num_splits_key = cutlass::ceil_div(p.num_keys, Kernel::kBlockSizeJ);
        if (parallelism_without_split_key >= 256 && p.num_keys <= 2 * Kernel::kBlockSizeJ)
            p.num_splits_key = 1;
        if (Kernel::kNeedsAccumGradK || Kernel::kNeedsAccumGradV)
            p.num_splits_key = std::min(static_cast<std::int32_t>(p.num_splits_key),
                200 / static_cast<std::int32_t>(p.num_batches * p.num_heads));
        if (!Kernel::kEnableSplitKeys || p.num_splits_key < 1) p.num_splits_key = 1;
        result.supported = true;
        result.kernel_computes_delta = Kernel::kKernelComputesDelta;
        result.workspace_bytes = p.workspace_size();
    };
    // The installed cutlassB dispatcher's candidates for SM80 through SM121,
    // in its order, without the dropout kernels (they follow the last of
    // these, which takes any width).
    using namespace PyTorchMemEffAttention;
    using Sm80 = cutlass::arch::Sm80;
    if constexpr (std::is_same_v<Scalar, float>) {
        consider(AttentionBackwardKernel<Sm80, float, true, false, false, 64, 64, 32>{});
        consider(AttentionBackwardKernel<Sm80, float, true, false, false, 64, 64, 64>{});
        consider(AttentionBackwardKernel<Sm80, float, true, false, false, 128, 64, 128>{});
        consider(AttentionBackwardKernel<Sm80, float, true, false, false, 64, 64, 128>{});
        consider(AttentionBackwardKernel<Sm80, float, true, false, false, 128, 64, 65536>{});
        consider(AttentionBackwardKernel<Sm80, float, true, false, false, 64, 64, 65536>{});
    } else {
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 64, 64, 32, true>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 64, 64, 32>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 64, 64, 64, true>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 64, 64, 64>{});
        if (capability == 86 || capability == 89)
            consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 128, 64, 96>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 128, 128, 128, true>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, true, 128, 128, 128>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, false, 64, 64, 128, true>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, false, 64, 64, 128>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, false, 128, 64, 65536>{});
        consider(AttentionBackwardKernel<Sm80, Scalar, true, false, false, 64, 64, 65536>{});
    }
    return result;
}
}

EfficientAttentionBackwardStorage efficient_attention_backward_storage(int cuda_index,
    c10::ScalarType dtype, std::int64_t batch, std::int64_t heads, std::int64_t query_tokens,
    std::int64_t key_tokens, std::int64_t query_width, std::int64_t value_width) {
    const auto& props = *at::cuda::getDeviceProperties(cuda_index);
    auto capability = props.major * 10 + props.minor;
    if (capability == 121) capability = 120;     // as the operator does
    if (capability < 80 || capability > 121) return {};
    switch (dtype) {
    case c10::ScalarType::Half:
        return select_backward<cutlass::half_t>(props, capability, batch, heads, query_tokens,
            key_tokens, query_width, value_width);
    case c10::ScalarType::BFloat16:
        return select_backward<cutlass::bfloat16_t>(props, capability, batch, heads, query_tokens,
            key_tokens, query_width, value_width);
    case c10::ScalarType::Float:
        return select_backward<float>(props, capability, batch, heads, query_tokens,
            key_tokens, query_width, value_width);
    default: return {};
    }
}
}  // namespace foxburrow
