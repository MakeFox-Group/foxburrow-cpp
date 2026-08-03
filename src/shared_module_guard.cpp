#include "foxburrow/shared_module_guard.hpp"

#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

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
    std::shared_ptr<c10::cuda::CUDAEvent> writer_ev;
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> reader_evs;
    int active = 0;   // holders right now — reported via concurrent()
};
std::unordered_map<void*, SharedModuleEvents>& shared_ev_map() {
    static std::unordered_map<void*, SharedModuleEvents> m;
    return m;
}
}  // namespace

SharedModuleGuard::SharedModuleGuard(const std::shared_ptr<std::shared_mutex>& mu,
                                     torch::Device dev, Mode mode)
    : dev_(dev), mode_(mode)
{
    if (!mu) return;                       // no guard for this component
    if (mode_ == Mode::Exclusive) wlk_ = std::unique_lock<std::shared_mutex>(*mu);
    else                          rlk_ = std::shared_lock<std::shared_mutex>(*mu);
    armed_ = true;
    key_ = mu.get();
    {
        std::lock_guard lk(shared_ev_mu());
        observed_ = ++shared_ev_map()[key_].active;
    }
    if (!dev_.is_cuda()) return;
    // Collect what WE have to wait for. A reader waits for the last writer only
    // — two readers cannot corrupt each other. A writer additionally waits for
    // every reader still in flight, since it is about to overwrite or free the
    // storage they are reading.
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> wait_on;
    {
        std::lock_guard lk(shared_ev_mu());
        auto it = shared_ev_map().find(key_);
        if (it != shared_ev_map().end()) {
            if (it->second.writer_ev) wait_on.push_back(it->second.writer_ev);
            if (mode_ == Mode::Exclusive) {
                for (auto& e : it->second.reader_evs) wait_on.push_back(e);
                it->second.reader_evs.clear();   // consumed by this fence
            }
        }
    }
    if (wait_on.empty()) return;
    c10::cuda::CUDAGuard g(dev_);
    auto s = c10::cuda::getCurrentCUDAStream(dev_.index());
    for (auto& e : wait_on) e->block(s);
}

SharedModuleGuard::~SharedModuleGuard() {
    if (!armed_) return;
    if (dev_.is_cuda()) {
        // Publish OUR completion so the next holder can order against it. Recording
        // an event is an async enqueue — no host stall.
        auto ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
        {
            c10::cuda::CUDAGuard g(dev_);
            ev->record(c10::cuda::getCurrentCUDAStream(dev_.index()));
        }
        std::lock_guard lk(shared_ev_mu());
        auto& slot = shared_ev_map()[key_];
        --slot.active;
        if (mode_ == Mode::Exclusive) {
            // A completed write supersedes every reader that preceded it: they
            // were already waited on when this guard was acquired.
            slot.writer_ev = std::move(ev);
            slot.reader_evs.clear();
        } else {
            slot.reader_evs.push_back(std::move(ev));
        }
        return;
    }
    std::lock_guard lk(shared_ev_mu());
    --shared_ev_map()[key_].active;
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
    shared_ev_map()[mu.get()].writer_ev = std::move(ev);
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
