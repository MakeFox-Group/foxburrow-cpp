#include <spdlog/spdlog.h>
#include "foxburrow/shared_module_guard.hpp"

#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// Two kinds of completion are tracked per module, because readers and writers
// do not need to order against the same thing:
//
//   writer_ev  -- the last EXCLUSIVE holder (a load/restore, or a mutating
//                 forward). EVERY subsequent holder, reader or writer, must
//                 block on it: that is the fence.
//   reader_evs -- every SHARED holder still potentially in flight. Only the
//                 next writer waits on these, so concurrent readers never
//                 serialise against each other. Drained once consumed.
namespace {
std::mutex& shared_ev_mu() { static std::mutex m; return m; }
struct SharedModuleEvents {
    // Identity of the mutex this slot serves (D56): the map key is a raw
    // address, and addresses get reused. Expired/different owner = dead
    // tenant's slot; its events must never be inherited.
    std::weak_ptr<std::shared_mutex> owner;
    std::shared_ptr<c10::cuda::CUDAEvent> writer_ev;
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> reader_evs;
    int active = 0;   // holders right now — reported via concurrent()
};
std::unordered_map<void*, SharedModuleEvents>& shared_ev_map() {
    static std::unordered_map<void*, SharedModuleEvents> m;
    return m;
}

// The ONE way into the map (D56). The raw-pointer key alone had two
// diseases: entries were never erased (one leaked CUDA event per evicted
// component, unbounded growth), and a freed mutex's address could be
// re-allocated to a NEW component, which then inherited the dead tenant's
// writer fence and active count (the ABA). The weak owner is the identity
// check — expired-or-different means the slot's events belong to storage
// that no longer exists, so they are dropped, never inherited. The sweep
// keeps the map proportional to LIVE components; active>0 slots are never
// swept (a guard holds its mutex alive, so a live guard's owner cannot be
// expired — the test is belt and braces). Caller holds shared_ev_mu().
SharedModuleEvents& slot_for(const std::shared_ptr<std::shared_mutex>& mu) {
    auto& m = shared_ev_map();
    if (m.size() > 64) {
        for (auto it = m.begin(); it != m.end(); ) {
            if (it->second.owner.expired() && it->second.active == 0)
                it = m.erase(it);
            else
                ++it;
        }
    }
    auto& slot = m[mu.get()];
    if (slot.owner.lock() != mu) {
        slot = SharedModuleEvents{};
        slot.owner = mu;
    }
    return slot;
}
}  // namespace

void fence_acquire(const std::shared_ptr<std::shared_mutex>& mu,
                   torch::Device dev, bool exclusive) {
    if (!mu || !dev.is_cuda()) return;
    // Collect what WE have to wait for. A reader waits for the last writer only
    // — two readers cannot corrupt each other. A writer additionally waits for
    // every reader still in flight, since it is about to overwrite or free the
    // storage they are reading.
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> wait_on;
    {
        std::lock_guard lk(shared_ev_mu());
        auto& slot = slot_for(mu);
        if (slot.writer_ev) wait_on.push_back(slot.writer_ev);
        if (exclusive) {
            for (auto& e : slot.reader_evs) wait_on.push_back(e);
            slot.reader_evs.clear();   // consumed by this fence
        }
    }
    if (wait_on.empty()) return;
    c10::cuda::CUDAGuard g(dev);
    auto s = c10::cuda::getCurrentCUDAStream(dev.index());
    for (auto& e : wait_on) e->block(s);
}

void fence_release(const std::shared_ptr<std::shared_mutex>& mu,
                   torch::Device dev, bool exclusive) {
    if (!mu || !dev.is_cuda()) return;
    // Publish OUR completion so the next holder can order against it. Recording
    // an event is an async enqueue — no host stall.
    //
    // MUST NOT THROW: this runs from ~SharedModuleGuard, and on a poisoned
    // context (device-side assert upstream) event creation throws
    // c10::AcceleratorError — which from a destructor is std::terminate,
    // turning one dying card into a dead daemon (measured: the v2 crash).
    // The abandon path owns poisoned-context recovery; here we skip the
    // fence and say so.
    std::shared_ptr<c10::cuda::CUDAEvent> ev;
    try {
        ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
        c10::cuda::CUDAGuard g(dev);
        ev->record(c10::cuda::getCurrentCUDAStream(dev.index()));
    } catch (const std::exception& e) {
        spdlog::error("[guard] fence_release skipped on {} (context dying?): {}",
                      dev.str(), e.what());
        return;
    }
    std::lock_guard lk(shared_ev_mu());
    auto& slot = slot_for(mu);
    if (exclusive) {
        // A completed write supersedes every reader that preceded it: they were
        // already waited on when the fence was acquired.
        slot.writer_ev = std::move(ev);
        slot.reader_evs.clear();
        return;
    }
    // Readers are only ever drained by an exclusive acquire. A component that
    // stays warm and is never re-loaded would therefore accumulate one event per
    // decode forever — an unbounded leak, and a writer that eventually does come
    // along would block on thousands of them. Drop the ones the GPU has already
    // finished; query() does not synchronise.
    auto& evs = slot.reader_evs;
    evs.erase(std::remove_if(evs.begin(), evs.end(),
                             [](const std::shared_ptr<c10::cuda::CUDAEvent>& e) {
                                 return !e || e->query();
                             }),
              evs.end());
    evs.push_back(std::move(ev));
}

torch::Device current_stage_device() {
    if (!torch::cuda::is_available()) return torch::Device(torch::kCPU);
    return torch::Device(torch::kCUDA, c10::cuda::current_device());
}

SharedModuleGuard::SharedModuleGuard(const std::shared_ptr<std::shared_mutex>& mu,
                                     torch::Device dev, Mode mode)
    : dev_(dev), mode_(mode)
{
    if (!mu) return;                       // no guard for this component
    if (mode_ == Mode::Exclusive) wlk_ = std::unique_lock<std::shared_mutex>(*mu);
    else                          rlk_ = std::shared_lock<std::shared_mutex>(*mu);
    armed_ = true;
    mu_    = mu;
    key_   = mu.get();
    {
        std::lock_guard lk(shared_ev_mu());
        observed_ = ++slot_for(mu).active;
    }
    fence_acquire(mu_, dev_, mode_ == Mode::Exclusive);
}

SharedModuleGuard::~SharedModuleGuard() {
    if (!armed_) return;
    fence_release(mu_, dev_, mode_ == Mode::Exclusive);
    std::lock_guard lk(shared_ev_mu());
    --slot_for(mu_).active;
}

void publish_writer_fence(const std::shared_ptr<std::shared_mutex>& mu,
                          torch::Device dev) {
    if (!mu || !dev.is_cuda()) return;
    auto ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
    {
        c10::cuda::CUDAGuard g(dev);
        ev->record(c10::cuda::getCurrentCUDAStream(dev.index()));
    }
    std::lock_guard lk(shared_ev_mu());
    // Only the writer event is replaced. Reader events are deliberately LEFT
    // alone: get() also returns warm, where nothing was copied and a reader may
    // still be in flight, and this cannot tell the two apart. Keeping a stale
    // reader event costs a future writer one block() on an already-complete
    // event; dropping a live one costs correctness.
    slot_for(mu).writer_ev = std::move(ev);
}

void record_module_stream(const torch::nn::Module& m, torch::Device dev) {
    if (!dev.is_cuda()) return;
    c10::cuda::CUDAGuard g(dev);
    auto s = c10::cuda::getCurrentCUDAStream(dev.index());
    auto rec = [&](const torch::Tensor& t) {
        if (t.defined() && t.is_cuda())
            c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), s);
    };
    for (const auto& p : m.parameters(/*recurse=*/true)) rec(p);
    for (const auto& b : m.buffers(/*recurse=*/true))    rec(b);
}

}  // namespace foxburrow
