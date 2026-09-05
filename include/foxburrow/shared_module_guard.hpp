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

#include <cstdint>
#include <memory>
#include <shared_mutex>

#include <torch/torch.h>
#include <c10/cuda/CUDAEvent.h>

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
    // mu_ FIRST, so it is destroyed LAST: members die in reverse order, and
    // with the locks declared before it the strong reference was released
    // before ~shared_lock called unlock_shared() — unlock on freed memory if
    // this guard was the last owner. The slot's `owner` is deliberately a
    // weak_ptr, so this member is the only thing keeping the key alive.
    std::shared_ptr<std::shared_mutex> mu_;   // keeps the key alive while held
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

// THE FENCE, WITHOUT THE LOCK.
//
// For code that already does its own shared/exclusive locking and only needs
// the CUDA ordering bolted on -- LoraScope is the case: it correctly takes a
// shared_lock when the LoRA stack already matches and an exclusive one when it
// must re-apply, but a std::shared_mutex orders the host and nothing else.
//
// Call fence_acquire() after taking the lock and fence_release() before
// dropping it, with the same `exclusive` flag both times. Keyed on the same
// mutex pointer as SharedModuleGuard, so the two interoperate: a guard and a
// LoraScope on one module order against each other correctly.
//
// `dev` may be CPU, in which case both are no-ops.
void fence_acquire(const std::shared_ptr<std::shared_mutex>& mu,
                   torch::Device dev, bool exclusive);
void fence_release(const std::shared_ptr<std::shared_mutex>& mu,
                   torch::Device dev, bool exclusive);

// Monotonic count of EXCLUSIVE acquisitions of this module's guard — i.e. of
// mutation intents (LoRA apply/clear, bake, restore). The weight-tear
// checksum (sdxl_component_owner) stamps a sample hash of the resident bytes
// together with this epoch: a later verify runs only when the epoch is
// unchanged, so a legitimate mutation invalidates the stamp instead of
// reading as a tear. Keyed on the same mutex pointer as the fences.
[[nodiscard]] std::uint64_t writer_epoch(
    const std::shared_ptr<std::shared_mutex>& mu);

// A card whose context was seen dying has its CUDA events QUARANTINED (parked,
// never destroyed) from that moment: ~CUDAEvent opens a CUDAGuard on the dead
// context and a throw there is std::terminate. The flag is per device and is
// latched by the fences themselves; it is cleared ONLY here, by the card's
// recovery path once its probe passed and it is going back Online — without
// that, a recovered card leaked one event per module release for the process
// life. Events already parked stay parked: their handles belong to the
// destroyed context.
void unpoison_device(int dev) noexcept;

// The mirror of unpoison_device, for the detectors that see a death BEFORE
// any fence does: the arena's deferred-free reaper (D52), the runner's
// sticky/hardware offline gate and the pinned-staging H2D error path. The
// events at risk are slots whose mutex expired BEFORE the death (shed or
// evicted components, kept while the map is small) and are destroyed by
// slot_for's ABA branch or its sweep from ANY thread, with no CUDA call in
// front to latch the flag. Latching here makes every later park on this
// device deterministic. Idempotent; never clears.
void poison_device(int dev) noexcept;

// The park, exported (round-6 audit) for the OTHER owner of created CUDA
// events on a possibly-dying device: StageBus's ready_event fences. Same
// contract as this file's internal parker — a healthy event is left INTACT
// in the caller's handle (ordinary destruction follows), a poisoned one is
// moved into the quarantine and never destroyed. Probes with query() first
// so a stale poison flag cannot let ~CUDAEvent run on a sticky context.
// Takes shared_ev_mu() itself; noexcept; safe to call under StageBus::mu_
// (nothing in this file re-enters the bus).
void park_cuda_event(std::shared_ptr<c10::cuda::CUDAEvent>&& e) noexcept;

// The device the calling stage is running on, or CPU when there is no CUDA
// context. Stages run under CUDAStreamGuard(lane.stream()), which also sets the
// current device, so this is the lane's device without threading it through.
torch::Device current_stage_device();

}  // namespace foxburrow
