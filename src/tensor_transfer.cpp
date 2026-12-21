#include "foxburrow/failure_throw.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/tensor_transfer.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/size_class.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <atomic>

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
    // (a stage input arriving: its copy is no allocation of the stage's program, plan_offsets.hpp)
    const plan::StageAllocationScope arriving(plan::StageAllocation::Input);
    // A contiguous same-dtype transfer uses the allocator's explicit peer-copy
    // primitive. It cannot select a strided peer-reading kernel against VMM
    // mappings that only grant kernel access to their owning card.
    const auto source_device = input.device();
    torch::Tensor source, result;
    fb::Arena* source_arena = nullptr;
    std::shared_ptr<const std::string> normalization_owner;
    struct ReleaseNormalization {
        fb::Arena*& arena;
        std::shared_ptr<const std::string>& owner;
        ~ReleaseNormalization() {
            if (arena && owner) arena->release_execution(*owner);
        }
    } release_normalization{source_arena, normalization_owner};
    try {
        if (input.is_cuda() && !input.is_contiguous()) {
            // Normalising a strided publication allocates on its source card,
            // while the consuming stage's ordinary execution claim belongs to
            // the destination. Fund that source scratch explicitly under its
            // own short execution identity; otherwise the VMM correctly rejects
            // a destination owner attempting to spend source-card capacity.
            source_arena = fb::FbCudaAllocator::instance().arena(source_device.index());
            TORCH_CHECK(source_arena, "cross-card tensor normalization requires a managed source arena");
            static std::atomic<std::uint64_t> sequence{0};
            normalization_owner = std::make_shared<const std::string>(
                "transfer-normalize:" + std::to_string(source_device.index()) + ":" +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
            const auto bytes = aligned_device_tensor_bytes(input.nbytes());
            fb::VmmSpace::ExecutionBudget budget{{0, bytes, 0}};
            FB_CHECK_REASON(source_arena->claim_execution_settled(normalization_owner, budget, {}),
                            ::foxburrow::ErrorReason::CardFull,
                            "source card cannot fund strided cross-card transfer normalization");
            fb::ExecutionScope execution(normalization_owner);
            fb::LifetimeScope lifetime(fb::Lifetime::Workspace);
            source = input.contiguous();
        } else {
            source = input;
        }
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
