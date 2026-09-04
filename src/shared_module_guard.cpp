#include <spdlog/spdlog.h>
#include "foxburrow/shared_module_guard.hpp"

#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <atomic>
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
    std::uint64_t write_epoch = 0;   // exclusive acquires — see writer_epoch()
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
// ONCE A CONTEXT HAS BEEN SEEN DYING, EVENTS ARE QUARANTINED, NOT DESTROYED.
// ~c10::cuda::CUDAEvent is noexcept and opens a CUDAGuard (exchangeDevice →
// C10_CUDA_CHECK) before cudaEventDestroy; on a poisoned context that guard
// can throw, and a throw inside a noexcept destructor is std::terminate no
// matter what try/catch surrounds the caller. Every event-destroying site in
// this file (the sweep, the ABA reset, writer_ev replacement, reader_evs
// clear, the prune) therefore parks its events here instead once
// g_ctx_poisoned is set, and they leak with the context by contract — the
// abandon path owns what happens next. Guarded by shared_ev_mu().
std::atomic<bool> g_ctx_poisoned{false};
std::vector<std::shared_ptr<c10::cuda::CUDAEvent>>& quarantined_events() {
    static auto* q = new std::vector<std::shared_ptr<c10::cuda::CUDAEvent>>();
    return *q;
}
void park_event(std::shared_ptr<c10::cuda::CUDAEvent>&& e) {
    if (!e) return;
    if (g_ctx_poisoned.load(std::memory_order_acquire))
        quarantined_events().push_back(std::move(e));
    // else: ordinary destruction on a healthy context
}
void park_events(std::vector<std::shared_ptr<c10::cuda::CUDAEvent>>& evs) {
    if (g_ctx_poisoned.load(std::memory_order_acquire))
        for (auto& e : evs) if (e) quarantined_events().push_back(std::move(e));
    evs.clear();
}

SharedModuleEvents& slot_for(const std::shared_ptr<std::shared_mutex>& mu) {
    auto& m = shared_ev_map();
    // No sweep once poisoned: the erase destroys events (see park_event).
    if (m.size() > 64 && !g_ctx_poisoned.load(std::memory_order_acquire)) {
        for (auto it = m.begin(); it != m.end(); ) {
            if (it->second.owner.expired() && it->second.active == 0)
                it = m.erase(it);
            else
                ++it;
        }
    }
    auto& slot = m[mu.get()];
    if (slot.owner.lock() != mu) {
        // ABA reset destroys the old slot's events; park them first.
        park_event(std::move(slot.writer_ev));
        park_events(slot.reader_evs);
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
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> readers;
    {
        std::lock_guard lk(shared_ev_mu());
        auto& slot = slot_for(mu);
        if (slot.writer_ev) wait_on.push_back(slot.writer_ev);
        if (exclusive) {
            // COPIED, NOT CONSUMED, until every block() has succeeded. The
            // old form cleared reader_evs here and waited afterwards; a
            // block() that threw on reader 2 of 5 left readers 3-5 erased
            // and never waited on, so the retried writer fenced against
            // nothing and overwrote weights a decode was still reading
            // (round-6 audit). write_epoch is likewise bumped only once the
            // fence is actually held.
            readers = slot.reader_evs;
            for (auto& e : readers) wait_on.push_back(e);
        }
    }
    if (!wait_on.empty()) {
        c10::cuda::CUDAGuard g(dev);
        auto s = c10::cuda::getCurrentCUDAStream(dev.index());
        for (auto& e : wait_on) e->block(s);
    }
    if (exclusive) {
        std::lock_guard lk(shared_ev_mu());
        auto& slot = slot_for(mu);
        // Drop exactly the readers we waited on; any that arrived meanwhile
        // are a peer's problem under the lock the caller now holds exclusively
        // (none can — the caller holds the shared_mutex exclusively).
        auto& evs = slot.reader_evs;
        evs.erase(std::remove_if(evs.begin(), evs.end(),
                      [&](const std::shared_ptr<c10::cuda::CUDAEvent>& e) {
                          for (const auto& r : readers) if (r == e) return true;
                          return false;
                      }),
                  evs.end());
        // Mutation intent: invalidate any weight-hash stamp taken before
        // this writer's changes. Bumped once the fence is HELD so an aborted
        // acquire cannot invalidate a stamp for a write that never happened.
        ++slot.write_epoch;
    }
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
    } catch (...) {
        // catch(...), not std::exception: this is the contract's last line
        // of defence and nothing may pass it. The context is now presumed
        // poisoned: from here every event-destroying site parks instead
        // (see park_event). The log is itself a throw site (fmt, sinks),
        // so it sits behind its own guard and is rate-limited — one dying
        // card produced one line per guard release, hundreds in a second.
        g_ctx_poisoned.store(true, std::memory_order_release);
        park_event(std::move(ev));   // half-constructed: park, never destroy
        static std::atomic<std::uint64_t> n{0};
        const auto k = n.fetch_add(1, std::memory_order_relaxed);
        if (k < 8 || (k & 0xFFu) == 0) {
            try {
                spdlog::error("[guard] fence_release skipped on {} (context "
                              "dying) — events quarantined from here "
                              "(occurrence {})", dev.str(), k + 1);
            } catch (...) {}
        }
        return;
    }
    // THE TAIL IS GUARDED TOO. The round-6 audit of the first fix showed the
    // per-call try around query() was the wrong layer: slot_for's map can
    // throw bad_alloc, push_back can, and every event destruction below is a
    // CUDAGuard on a possibly-dead context. One catch(...) over the whole
    // tail is what actually enforces MUST NOT THROW for the three noexcept
    // callers (~SharedModuleGuard, ~LoraScope, LoraScope::operator=).
    try {
    std::lock_guard lk(shared_ev_mu());
    auto& slot = slot_for(mu);
    if (exclusive) {
        // A completed write supersedes every reader that preceded it: they were
        // already waited on when the fence was acquired.
        park_event(std::move(slot.writer_ev));
        slot.writer_ev = std::move(ev);
        park_events(slot.reader_evs);
        return;
    }
    // Readers are only ever drained by an exclusive acquire. A component that
    // stays warm and is never re-loaded would therefore accumulate one event per
    // decode forever — an unbounded leak, and a writer that eventually does come
    // along would block on thousands of them. Drop the ones the GPU has already
    // finished; query() does not synchronise.
    //
    // query() CAN THROW, and it is outside the try above. On a poisoned context
    // the record above may still succeed while cudaEventQuery on an OLDER
    // reader event raises c10::AcceleratorError — from ~SharedModuleGuard that
    // is std::terminate, and it was: glucose 2026-09-03 00:34:03, "active
    // exception type: c10::AcceleratorError", frame #3 fence_release, one
    // dying card turned into a dead daemon 63 ms after the illegal address —
    // the exact outcome the MUST-NOT-THROW note above was written to prevent,
    // reached through the one call it did not guard. A throwing event is
    // treated as finished (dropped): the context is dying, nothing will ever
    // wait on it, and the abandon path owns what happens next.
    auto& evs = slot.reader_evs;
    // Finished (or unqueryable — a dying context) events leave the list;
    // on a poisoned context they are PARKED rather than destroyed, because
    // ~CUDAEvent's own CUDAGuard is the one throw no catch here can reach.
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> keep;
    keep.reserve(evs.size() + 1);
    for (auto& e : evs) {
        bool done = true;
        if (e) { try { done = e->query(); } catch (...) { done = true; } }
        if (done) park_event(std::move(e));
        else      keep.push_back(std::move(e));
    }
    evs.swap(keep);
    evs.push_back(std::move(ev));
    } catch (...) {
        // Nothing may escape a noexcept caller. The fence for this release
        // is lost, which on a healthy context costs a future writer one
        // missed wait (bounded by the stream ordering the caller already
        // has) and on a dying context costs nothing.
        g_ctx_poisoned.store(true, std::memory_order_release);
    }
}

std::uint64_t writer_epoch(const std::shared_ptr<std::shared_mutex>& mu) {
    if (!mu) return 0;
    std::lock_guard lk(shared_ev_mu());
    return slot_for(mu).write_epoch;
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
    // A throw here (CUDAGuard / cudaStreamWaitEvent on a sick card) leaves
    // the constructor, so the destructor never runs — and `active` stayed
    // incremented for the process life: the slot was never swept (one leaked
    // event per throw) and concurrent() lied on every later investigation of
    // exactly that card. Undo the count, then rethrow.
    try {
        fence_acquire(mu_, dev_, mode_ == Mode::Exclusive);
    } catch (...) {
        { std::lock_guard lk(shared_ev_mu()); --slot_for(mu_).active; }
        armed_ = false;
        throw;
    }
}

SharedModuleGuard::~SharedModuleGuard() {
    if (!armed_) return;
    // The WHOLE body is guarded: fence_release enforces its own contract,
    // but slot_for below can throw (map growth) and its sweep destroys
    // events. A destructor is noexcept; nothing may leave it.
    try {
        fence_release(mu_, dev_, mode_ == Mode::Exclusive);
        std::lock_guard lk(shared_ev_mu());
        --slot_for(mu_).active;
    } catch (...) {}
}

void publish_writer_fence(const std::shared_ptr<std::shared_mutex>& mu,
                          torch::Device dev) {
    if (!mu || !dev.is_cuda()) return;
    // CHAIN, never clobber. Callers here did NOT pass through fence_acquire,
    // so an existing writer event may cover a PEER lane's writes still in
    // flight (bake/quantise on its stream). Replacing it with an event
    // recorded on this lane's idle stream completes immediately and unfences
    // those writes — the step-0 whole-row-NaN class (nan-fp8-multilane).
    // Blocking our recording stream on the old event first makes the new
    // event's completion imply the old one's.
    //
    // shared_ev_mu is NEVER held across the CUDA calls (it is the process-
    // global bookkeeping mutex; fence_release records outside it for the
    // same reason — audit MH-1). Instead: snapshot the current writer,
    // chain+record unlocked, then install only if the slot still holds the
    // snapshot; if a concurrent publisher won, chain again on ITS event and
    // re-record. Each retry strictly extends the chain, so no live fence is
    // ever dropped; convergence is immediate in practice (two publishers on
    // one module is already rare).
    c10::cuda::CUDAGuard g(dev);
    auto s = c10::cuda::getCurrentCUDAStream(dev.index());
    std::shared_ptr<c10::cuda::CUDAEvent> prev;
    {
        std::lock_guard lk(shared_ev_mu());
        prev = slot_for(mu).writer_ev;
    }
    auto ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
    for (;;) {
        if (prev && !prev->query()) prev->block(s);
        ev->record(s);   // re-record after each extra chain is legal and cheap
        std::lock_guard lk(shared_ev_mu());
        auto& slot = slot_for(mu);
        if (slot.writer_ev == prev) {
            // Reader events are deliberately LEFT alone: get() also returns
            // warm, where nothing was copied and a reader may still be in
            // flight, and this cannot tell the two apart. Keeping a stale
            // reader event costs a future writer one block() on an already-
            // complete event; dropping a live one costs correctness.
            slot.writer_ev = std::move(ev);
            return;
        }
        prev = slot.writer_ev;   // lost the race: chain on the winner too
    }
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
