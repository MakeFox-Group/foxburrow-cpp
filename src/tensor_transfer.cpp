#include "foxburrow/tensor_transfer.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace foxburrow {
torch::Tensor copy_stage_tensor(const torch::Tensor& input, torch::Device destination) {
    if (!input.defined() || input.device() == destination) return input;
    // A contiguous same-dtype transfer uses the allocator's explicit peer-copy
    // primitive. It cannot select a strided peer-reading kernel against VMM
    // mappings that only grant kernel access to their owning card.
    const auto source_device = input.device();
    auto source = input.contiguous();
    auto result = source.to(destination, /*non_blocking=*/source.is_cuda() && destination.is_cuda());
    if (destination.is_cuda()) {
        c10::cuda::CUDAGuard guard(destination);
        c10::cuda::getCurrentCUDAStream(destination.index()).synchronize();
    }
    if (source_device.is_cuda()) {
        c10::cuda::CUDAGuard guard(source_device);
        c10::cuda::getCurrentCUDAStream(source_device.index()).synchronize();
    }
    return result;
}
}
