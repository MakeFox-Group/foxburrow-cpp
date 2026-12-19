#include "foxburrow/failure_throw.hpp"
#include "foxburrow/plan_access.hpp"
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
    std::int64_t channels, std::int64_t pixels, std::int64_t batches,
    std::int64_t frame_pixels, int front, int back) {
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
            const T activated = static_cast<T>(value / (1.0f + expf(-value)));
            const auto output_pixels = pixels + (front + back) * frame_pixels;
            const auto output_base = (batch * channels + channel) * output_pixels;
            output[output_base + front * frame_pixels + pixel] = activated;
            // Each edge pixel owns its replicas; no cross-thread dependency.
            if (pixel < frame_pixels)
                for (int edge = 0; edge < front; ++edge)
                    output[output_base + edge * frame_pixels + pixel] = activated;
            if (pixel >= pixels - frame_pixels)
                for (int edge = 0; edge < back; ++edge)
                    output[output_base + (front + edge) * frame_pixels + pixel + frame_pixels] = activated;
        }
    }
}
}

at::Tensor ltx_pixel_norm_silu(const at::Tensor& input, int front, int back) {
    TORCH_CHECK(input.dim() == 5 && front >= 0 && back >= 0, "invalid LTX normalization padding");
    if (input.is_meta()) {
        TORCH_CHECK(input.dim() == 5 && input.is_contiguous() && input.size(1) > 0,
                    "LTX PixelNorm metadata requires contiguous NCDHW input");
        fb::count_work(fb::numel(input) * 8, 1);
        // (the output's sizes as formulas: a plan's trace sees the time axis grow by the padding)
        auto shape = fb::shape(input);
        shape[2] = shape[2] + foxburrow::plan::Dim(front + back);
        return fb::empty(shape, input.options());
    }
    TORCH_CHECK(input.is_cuda() && input.dim() == 5 && input.is_contiguous() && input.size(1) > 0,
                "LTX PixelNorm requires contiguous CUDA NCDHW input");
    auto output_shape = fb::launch_sizes(input).vec();
    output_shape[2] += front + back;
    const c10::cuda::CUDAGuard device(input.device());
    auto* arena = fb::FbCudaAllocator::instance().arena(input.get_device());
    TORCH_CHECK(arena, "LTX PixelNorm has no physical device arena");
    auto claim = arena->device_claim();
    FB_CHECK_REASON(claim, ::foxburrow::ErrorReason::CardUnavailable, "LTX PixelNorm device is unavailable");
    auto output = at::empty(output_shape, input.options());
    const auto sizes = fb::launch_sizes(input);
    const auto pixels = sizes[2] * sizes[3] * sizes[4];
    if (pixels == 0 || sizes[0] == 0) return output;
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>(65535, (pixels * sizes[0] + 255) / 256));
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    if (input.scalar_type() == at::kHalf) {
        pixel_norm_silu_kernel<<<blocks, 256, 0, stream.stream()>>>(input.data_ptr<at::Half>(), output.data_ptr<at::Half>(), sizes[1], pixels, sizes[0], sizes[3] * sizes[4], front, back);
    } else if (input.scalar_type() == at::kBFloat16) {
        pixel_norm_silu_kernel<<<blocks, 256, 0, stream.stream()>>>(input.data_ptr<at::BFloat16>(), output.data_ptr<at::BFloat16>(), sizes[1], pixels, sizes[0], sizes[3] * sizes[4], front, back);
    } else if (input.scalar_type() == at::kFloat) {
        pixel_norm_silu_kernel<<<blocks, 256, 0, stream.stream()>>>(input.data_ptr<float>(), output.data_ptr<float>(), sizes[1], pixels, sizes[0], sizes[3] * sizes[4], front, back);
    } else TORCH_CHECK(false, "unsupported LTX PixelNorm dtype");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
}
