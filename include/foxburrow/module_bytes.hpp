#pragma once

// resident_module_bytes — the STATIC WEIGHT FLOOR for a loaded nn::Module.
//
// Sum of the DISTINCT storage allocations backing a module's parameters and
// buffers that physically live on `device`. This replaces the six divergent
// per-cache "module_total_bytes" copies (vae_cache, upscaler_cache,
// component_manager, tagger/bgremover caches, zimage/flux2 pipelines), each of
// which summed tensor.nbytes() with subtly different recurse/defined handling.
//
// Why storage, deduped, device-guarded:
//   • storage().nbytes(), NOT tensor.nbytes(): a view's nbytes() is the view's
//     extent; the underlying storage is what actually occupies VRAM. Summing
//     view extents under- or over-counts whenever a view ≠ its storage.
//   • deduped by storage pointer: tied weights (Qwen3 ties embed_tokens with
//     lm_head) and fused params share ONE allocation. Counting each view would
//     double-charge the ledger for bytes that exist once.
//   • data_ptr().get() as the dedup key, NEVER storage().data() — the latter
//     asserts/throws on tensors created immutable.
//   • device-guarded: a half-migrated module reports only the bytes actually
//     resident on the target card.
//
// This is a FLOOR, not the exact resident footprint: the caching allocator
// rounds storage up to its block size and may hold pool segments beyond the
// live tensors. Callers take max(resident_module_bytes, allocator-stats delta)
// so the registry never under-counts what a load really cost.

#include <torch/torch.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstddef>
#include <unordered_set>

namespace foxburrow {

// Framework-tracked bytes the caching allocator currently has handed to live
// tensors on `device`. This is the per-PROCESS, exact-for-our-process number —
// unlike cudaMemGetInfo (system-wide on Linux, races with other processes and
// our own concurrent stages). Bracketing a load with two reads gives the
// load's exact tensor footprint, with no contamination from pool-segment
// growth (that's reserved_bytes, not allocated_bytes). Returns 0 for non-CUDA.
inline std::size_t allocated_bytes_on(torch::Device device) {
    if (!device.is_cuda()) return 0;
    c10::cuda::CUDAGuard guard(device);
    auto s = c10::cuda::CUDACachingAllocator::getDeviceStats(device.index());
    return static_cast<std::size_t>(s.allocated_bytes[0].current);
}

inline std::size_t resident_module_bytes(const torch::nn::Module& m,
                                         torch::Device device) {
    std::unordered_set<const void*> seen;
    std::size_t total = 0;

    auto add = [&](const at::Tensor& t) {
        if (!t.defined() || t.numel() == 0) return;
        // Only count tensors actually resident on the target device.
        if (device.is_cuda()) {
            if (!t.device().is_cuda() || t.device().index() != device.index())
                return;
        } else if (t.device().type() != device.type()) {
            return;
        }
        const c10::Storage& storage = t.storage();
        if (!storage) return;
        const void* key = storage.data_ptr().get();
        // Dedup shared/tied storage; count each distinct allocation once.
        if (key && !seen.insert(key).second) return;
        total += static_cast<std::size_t>(storage.nbytes());
    };

    for (const auto& kv : m.named_parameters(/*recurse=*/true)) add(kv.value());
    for (const auto& kv : m.named_buffers(/*recurse=*/true))    add(kv.value());
    return total;
}

}  // namespace foxburrow
