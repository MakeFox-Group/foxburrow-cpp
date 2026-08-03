#pragma once

// CROSS-LANE ACCESS TO A SHARED COMPONENT COPY.
//
// ComponentStore hands every lane of a card the SAME device copy of a
// fully-resident component (component_model.hpp: Model::slot_of() collapses the
// slot to 0 unless the model reports streamed()). Only streamed components get
// a copy per lane. So with parallel_stages>1 two lanes routinely forward
// through one module object.
//
// That needs TWO separate things, and conflating them is what broke LTX:
//
//   MUTUAL EXCLUSION -- required only when a forward MUTATES the module
//       (block streaming re-seats parameters in place, CUDA-graph capture owns
//       static I/O buffers, a LoRA bake rewrites weights). A pure-read forward
//       does not need it, and taking it anyway serialises lanes for nothing.
//
//   STREAM ORDERING -- required ALWAYS. Lanes draw distinct CUDA streams
//       (lane.cpp: getStreamFromPool) and every stage runs under
//       CUDAStreamGuard(lane_.stream()) (gpu_runner.cpp). A std::mutex orders
//       the HOST enqueue and nothing else: lane 1 can take the lock and launch
//       reads while lane 0's H2D restore is still in flight on another stream.
//       recordStream does not close this either -- it stops the allocator
//       REUSING freed storage early, it does not make one stream wait for
//       another.
//
// The failure mode is a torn read of partially-copied weights: finite, roughly
// the right magnitude, completely wrong. Measured on LTX with two videos in
// parallel, the degraded-denoise rate was 47% shared vs 14% solo (Mann-Whitney
// p<0.00001); with this guard it is 23% vs 25% (p=0.15).
//
// Usage: hold one across the forward, Shared when the forward only reads.
// Call publish_writer_fence() after any load/restore so readers have an event
// to block on -- without it a Shared acquire finds an empty slot and walks
// straight into a live copy.

#include <memory>
#include <shared_mutex>

#include <torch/torch.h>

namespace foxburrow {

class SharedModuleGuard {
public:
    enum class Mode { Exclusive, Shared };

    SharedModuleGuard() = default;
    // `mu` is the mutation mutex ComponentStore returns with the copy
    // (DeviceCopy::mutation_mu_ptr / the `mu` field). Null = unguarded
    // component, the guard becomes a no-op.
    SharedModuleGuard(const std::shared_ptr<std::shared_mutex>& mu,
                      torch::Device dev, Mode mode = Mode::Exclusive);
    ~SharedModuleGuard();
    SharedModuleGuard(SharedModuleGuard&&) = delete;
    SharedModuleGuard& operator=(SharedModuleGuard&&) = delete;

    // How many holders this module had when WE acquired it, ourselves
    // included. 1 means we had it to ourselves; >1 means genuine sharing.
    //
    // Worth carrying because reconstructing it after the fact is the expensive
    // part of every cross-lane investigation: it otherwise means pairing each
    // stage fingerprint with its "done in Nms" line, subtracting to recover a
    // start time, and sweeping for overlapping windows. Log it and that is a
    // grep.
    [[nodiscard]] int concurrent() const noexcept { return observed_; }

private:
    std::unique_lock<std::shared_mutex> wlk_;
    std::shared_lock<std::shared_mutex> rlk_;
    torch::Device dev_{torch::kCPU};
    void* key_      = nullptr;   // the guarded mutex, identifying the module
    bool  armed_    = false;
    Mode  mode_     = Mode::Exclusive;
    int   observed_ = 0;
};

// Record, on the CURRENT stream, the event that later readers of this module
// must wait for. Call immediately after a ComponentStore::get() that may have
// loaded or restored, i.e. at every site that adopts a `mu`.
void publish_writer_fence(const std::shared_ptr<std::shared_mutex>& mu,
                          torch::Device dev);

// Tell the caching allocator that THIS stream is reading these weights, so a
// free on another lane's stream cannot hand the storage out from under it.
// Complements the guard -- it covers lifetime, the guard covers ordering.
void record_module_stream(const torch::nn::Module& m, torch::Device dev);

}  // namespace foxburrow
