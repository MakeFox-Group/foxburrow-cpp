#include "foxburrow/weights.hpp"
#include "foxburrow/tensor_transfer.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace foxburrow {
namespace {
void complete_transfer_stream(torch::Device device) {
    if (!device.is_cuda()) return;
    try {
        c10::cuda::CUDAGuard guard(device);
        c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
    } catch (...) {
        // A source-side failure belongs to that source, even though a runner
        // on another GPU initiated the transfer. Quarantine before locals unwind.
        poison_device(device.index());
        if (auto* arena = fb::FbCudaAllocator::instance().arena(device.index()))
            arena->mark_completion_failed();
        throw;
    }
}
}
torch::Tensor copy_stage_tensor(const torch::Tensor& input, torch::Device destination) {
    if (!input.defined()) return input;
    if (input.device() == destination) {
        if (input.is_cuda()) {
            c10::cuda::CUDAGuard guard(destination);
            input.record_stream(c10::cuda::getCurrentCUDAStream(destination.index()));
        }
        return input;
    }
    // A contiguous same-dtype transfer uses the allocator's explicit peer-copy
    // primitive. It cannot select a strided peer-reading kernel against VMM
    // mappings that only grant kernel access to their owning card.
    const auto source_device = input.device();
    torch::Tensor source, result;
    try {
        source = input.contiguous();
        result = source.device().is_cpu() && destination.is_cuda()
            ? transfer_prepared_tensor(source, destination)
            : source.to(destination, /*non_blocking=*/source.is_cuda() && destination.is_cuda());
        complete_transfer_stream(destination);
        complete_transfer_stream(source_device);
        return result;
    } catch (...) {
        // A failed enqueue may still have submitted part of a copy. Retain the
        // original, contiguous scratch and destination until both streams have
        // either completed or been marked unsafe for any storage reuse.
        try { complete_transfer_stream(destination); } catch (...) {}
        try { complete_transfer_stream(source_device); } catch (...) {}
        throw;
    }
}
}
