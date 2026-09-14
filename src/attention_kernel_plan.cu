#include "foxburrow/attention_plan.hpp"

#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>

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
}  // namespace foxburrow
