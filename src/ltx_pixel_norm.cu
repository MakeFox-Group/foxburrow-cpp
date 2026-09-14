#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>

namespace foxburrow {
namespace {
template<class T>
__global__ void pixel_norm_silu_kernel(const T* input, T* output,
    std::int64_t channels, std::int64_t pixels, std::int64_t batches) {
    for (std::int64_t position = blockIdx.x * blockDim.x + threadIdx.x;
         position < batches * pixels; position += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const auto batch = position / pixels, pixel = position % pixels;
        const auto base = batch * channels * pixels + pixel;
        float square_sum = 0.0f;
        for (std::int64_t channel = 0; channel < channels; ++channel) {
            const float value = static_cast<float>(input[base + channel * pixels]);
            square_sum = __fadd_rn(square_sum, __fmul_rn(value, value));
        }
        const float denominator = __fsqrt_rn(__fadd_rn(__fdiv_rn(square_sum, static_cast<float>(channels)), 1.0e-8f));
        for (std::int64_t channel = 0; channel < channels; ++channel) {
            const auto index = base + channel * pixels;
            // PixelNorm's result is rounded to inference dtype before SiLU,
            // matching the two public operators' intermediate representation.
            const T normalized = static_cast<T>(__fdiv_rn(static_cast<float>(input[index]), denominator));
            const float value = static_cast<float>(normalized);
            output[index] = static_cast<T>(value / (1.0f + expf(-value)));
        }
    }
}
}

at::Tensor ltx_pixel_norm_silu(const at::Tensor& input) {
    if (input.is_meta()) {
        TORCH_CHECK(input.dim() == 5 && input.is_contiguous() && input.size(1) > 0,
                    "LTX PixelNorm metadata requires contiguous NCDHW input");
        if (auto* scope = MetaOperatorPlanningScope::current()) {
            ++scope->plan().operator_invocations;
            scope->plan().compute_operations += 8.0 * input.numel();
        }
        return at::empty_like(input);
    }
    TORCH_CHECK(input.is_cuda() && input.dim() == 5 && input.is_contiguous() && input.size(1) > 0,
                "LTX PixelNorm requires contiguous CUDA NCDHW input");
    const c10::cuda::CUDAGuard device(input.device());
    auto* arena = fb::FbCudaAllocator::instance().arena(input.get_device());
    TORCH_CHECK(arena, "LTX PixelNorm has no physical device arena");
    auto claim = arena->device_claim();
    TORCH_CHECK(claim, "LTX PixelNorm device is unavailable");
    auto output = at::empty_like(input);
    const auto pixels = input.size(2) * input.size(3) * input.size(4);
    if (pixels == 0 || input.size(0) == 0) return output;
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>(65535, (pixels * input.size(0) + 255) / 256));
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    if (input.scalar_type() == at::kHalf) {
        pixel_norm_silu_kernel<<<blocks, 256, 0, stream.stream()>>>(input.data_ptr<at::Half>(), output.data_ptr<at::Half>(), input.size(1), pixels, input.size(0));
    } else if (input.scalar_type() == at::kBFloat16) {
        pixel_norm_silu_kernel<<<blocks, 256, 0, stream.stream()>>>(input.data_ptr<at::BFloat16>(), output.data_ptr<at::BFloat16>(), input.size(1), pixels, input.size(0));
    } else if (input.scalar_type() == at::kFloat) {
        pixel_norm_silu_kernel<<<blocks, 256, 0, stream.stream()>>>(input.data_ptr<float>(), output.data_ptr<float>(), input.size(1), pixels, input.size(0));
    } else TORCH_CHECK(false, "unsupported LTX PixelNorm dtype");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
}
