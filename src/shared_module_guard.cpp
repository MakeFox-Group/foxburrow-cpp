#include <spdlog/spdlog.h>
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/events.hpp"

#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <new>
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
    // LEAKED ON PURPOSE, like the quarantine below: a function-local static
    // is destroyed at exit, and destroying a dead device's CUDAEvent there
    // (CUDAGuard on a poisoned context) turns a clean shutdown into a
    // terminate + core on every restart of a host that saw a card die.
    static auto* m = new std::unordered_map<void*, SharedModuleEvents>();
    return *m;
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
// ONCE A DEVICE'S CONTEXT HAS BEEN SEEN DYING, ITS EVENTS ARE QUARANTINED,
// NOT DESTROYED. ~c10::cuda::CUDAEvent is noexcept and opens a CUDAGuard
// (exchangeDevice → C10_CUDA_CHECK) before cudaEventDestroy; on a poisoned
// context that guard can throw, and a throw inside a noexcept destructor is
// std::terminate no matter what try/catch surrounds the caller. Every
// event-destroying site in this file therefore parks an event whose device
// is poisoned instead of destroying it, and parked events leak with the
// context by contract — the abandon path owns what happens next.
//
// PER DEVICE, NOT PROCESS-WIDE (round-7 audit): a single global flag made
// every HEALTHY card leak one event per module release for the rest of the
// process once any card died, and a plain bad_alloc latched it with no CUDA
// fault at all. The poison is keyed by the event's own device_index(), so a
// dead card 1 changes nothing for card 0. LATCHED AT EVERY DETECTION SITE:
// fence_release's record and prune, fence_acquire's guard/block, publish_
// writer_fence, the parker's own query() probe (park_event), AND the three
// detectors outside this file that see a death before any fence does —
// main.cpp's D52 reaper, the runner's sticky offline gate and the pinned
// staging ring's H2D error path — via poison_device(). The first form set it
// in fence_release only, and a context that died at acquire had its events
// destroyed by the very next sweep.
//
// All quarantine access is under shared_ev_mu() — including the
// record-failure path, which the first form ran unlocked.
constexpr int kGuardMaxDevices = 64;
std::array<std::atomic<bool>, kGuardMaxDevices> g_dev_poisoned{};
bool dev_poisoned(int dev) noexcept {
    return dev >= 0 && dev < kGuardMaxDevices &&
           g_dev_poisoned[static_cast<std::size_t>(dev)].load(std::memory_order_acquire);
}
void poison_dev(int dev) noexcept {
    if (dev >= 0 && dev < kGuardMaxDevices)
        g_dev_poisoned[static_cast<std::size_t>(dev)].store(true, std::memory_order_release);
}
// POISON ONLY ON THE STICKY CLASSES THE REPO ALREADY CODIFIES. Called from
// inside a catch handler. "Anything but bad_alloc" was the wrong test
// (round-8 audit): `CUDA error: unknown error` is documented in events.hpp
// as transient driver starvation the card serves right through, and a
// cudaEventCreate OOM is a c10::Error, not a bad_alloc — either latched a
// healthy card into leaking one event per module release for the process
// life. This is the same whitelist the runner's offline gate uses, so the
// two decisions cannot disagree about which card is dead.
void poison_if_sticky(int dev) noexcept {
    try { throw; }
    catch (const std::exception& e) {
        const char* w = e.what();
        if (w && (foxburrow::is_sticky_gpu_fault(w) ||
                  foxburrow::classify_error(w) == foxburrow::ErrorClass::GpuFault))
            poison_dev(dev);
    }
    catch (...) {}
}
// Was the exception a host allocation failure? Used only to word the
// operator line honestly.
bool current_exception_is_bad_alloc() noexcept {
    try { throw; }
    catch (const std::bad_alloc&) { return true; }
    catch (...) { return false; }
}
std::vector<std::shared_ptr<c10::cuda::CUDAEvent>>& quarantined_events() {
    // Reserved at first use: the one operation that saves a poisoned event
    // is itself an allocation, and a bad_alloc there destroys the event it
    // was parking. 4096 entries is hours of releases on a dead card.
    static auto* q = [] {
        auto* v = new std::vector<std::shared_ptr<c10::cuda::CUDAEvent>>();
        v->reserve(4096);
        return v;
    }();
    return *q;
}
// A card that passed its recovery probe and went back Online must stop
// quarantining: the flag never cleared, so a recovered card leaked one
// event per module release for the rest of the process. The events already
// parked stay parked — their handles belong to the destroyed context.
void unpoison_device_impl(int dev) noexcept {
    if (dev >= 0 && dev < kGuardMaxDevices)
        g_dev_poisoned[static_cast<std::size_t>(dev)].store(false, std::memory_order_release);
}
// Caller holds shared_ev_mu(). A non-poisoned event is left INTACT in the
// caller's handle (no move happens), so the caller's ordinary destruction
// runs exactly as before; a poisoned one is moved into the quarantine.
void park_event(std::shared_ptr<c10::cuda::CUDAEvent>&& e) {
    if (!e) return;
    const int d = static_cast<int>(e->device_index());
    // THE PARKER IS THE LAST GATE BEFORE ~CUDAEvent, AND THE FLAG CAN BE
    // STALE (round-9 audit): the callers that reach here from slot_for's
    // sweep/ABA reset, the guard's active-count bookkeeping and
    // writer_epoch have made NO CUDA call on this device since the flag
    // was last latched — a context that died in between was destroyed
    // unparked, and ~CUDAEvent's CUDAGuard (ExchangeDevice's checked
    // cudaSetDevice) is the one throw no catch here can reach. query() is
    // C10_CUDA_CHECKed and non-blocking (already run under this lock by
    // fence_release's prune): a sticky context throws HERE, inside a
    // catch, and latches the poison before the destructor can run. The
    // fleet's own measurement says this matters: the arena's reaper saw
    // the glucose 09-03 death 49 ms before the first guard site did.
    if (!dev_poisoned(d) && e->isCreated()) {
        try { (void)e->query(); }
        catch (...) { poison_if_sticky(d); }
    }
    if (dev_poisoned(d))
        quarantined_events().push_back(std::move(e));
}
void park_events(std::vector<std::shared_ptr<c10::cuda::CUDAEvent>>& evs) {
    for (auto& e : evs) park_event(std::move(e));
    evs.clear();
}

SharedModuleEvents& slot_for(const std::shared_ptr<std::shared_mutex>& mu) {
    auto& m = shared_ev_map();
    // The sweep PARKS before it erases, so it keeps running after a card
    // dies (the first form disabled it, and the map grew without bound).
    if (m.size() > 64) {
        for (auto it = m.begin(); it != m.end(); ) {
            if (it->second.owner.expired() && it->second.active == 0) {
                park_event(std::move(it->second.writer_ev));
                park_events(it->second.reader_evs);
                it = m.erase(it);
            } else {
                ++it;
            }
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
        // A DETECTION SITE. A context that dies here (the guard or a wait
        // throws) must latch the poison before anything unwinds, or the
        // next sweep destroys this device's events and terminates. The
        // locals holding copies are parked under the lock before rethrow so
        // no last reference dies on the way out.
        try {
            c10::cuda::CUDAGuard g(dev);
            auto s = c10::cuda::getCurrentCUDAStream(dev.index());
            for (auto& e : wait_on) if (e) e->block(s);
        } catch (...) {
            poison_if_sticky(dev.index());
            { std::lock_guard lk(shared_ev_mu());
              park_events(wait_on); park_events(readers); }
            throw;
        }
    }
    if (exclusive) {
        // The tail is guarded as a unit (round-8 audit, G7): slot_for's map
        // growth and the partition vectors can throw bad_alloc, and every
        // local here may hold the last reference to an event on a context
        // that died between block() and now. The partition vectors are
        // RESERVED before anything is moved out of the slot, so the loop
        // itself cannot throw and the slot is never left half-emptied.
        std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> matched, rest;
        try {
            std::lock_guard lk(shared_ev_mu());
            auto& slot = slot_for(mu);
            // Drop exactly the readers we waited on (none can arrive
            // meanwhile: the caller holds the shared_mutex exclusively).
            // MOVED OUT and parked, never erased in place: the slot's
            // reference is dropped here, and the locals held the last one —
            // on a device that died between block() and here, their
            // destruction was the unguardable ~CUDAEvent (round-7 audit).
            auto& evs = slot.reader_evs;
            matched.reserve(evs.size());
            rest.reserve(evs.size());
            for (auto& e : evs) {
                bool hit = false;
                for (const auto& r : readers) if (r == e) { hit = true; break; }
                (hit ? matched : rest).push_back(std::move(e));
            }
            evs.swap(rest);
            park_events(matched);
            // Mutation intent: invalidate any weight-hash stamp taken before
            // this writer's changes. Bumped once the fence is HELD so an
            // aborted acquire cannot invalidate a stamp for a write that
            // never happened.
            ++slot.write_epoch;
            park_events(readers);
            park_events(wait_on);
            // `rest` now holds the slot's OLD storage: moved-from nulls, plus
            // nothing else. Cleared here so nothing survives to scope exit.
            rest.clear();
        } catch (...) {
            // Whatever the locals still own is parked on the way out; a
            // healthy device's events are simply destroyed by the parker.
            try {
                std::lock_guard lk(shared_ev_mu());
                park_events(matched); park_events(rest);
                park_events(readers); park_events(wait_on);
            } catch (...) {}
            throw;
        }
    } else {
        try {
            std::lock_guard lk(shared_ev_mu());
            park_events(wait_on);
        } catch (...) {
            try { std::lock_guard lk(shared_ev_mu()); park_events(wait_on); }
            catch (...) {}
            throw;
        }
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
        // Poison THIS device only, and only for a CUDA fault — a bad_alloc
        // here is a host problem. The park is under the lock the
        // quarantine is documented as guarded by (the first form ran it
        // unlocked beside a locked parker on another lane: two push_backs
        // on one vector).
        poison_if_sticky(dev.index());
        const bool poisoned  = dev_poisoned(dev.index());
        const bool host_oom  = current_exception_is_bad_alloc();
        { std::lock_guard lk(shared_ev_mu());
          park_event(std::move(ev)); }   // half-constructed: park if poisoned
        static std::atomic<std::uint64_t> n{0};
        const auto k = n.fetch_add(1, std::memory_order_relaxed);
        if (k < 8 || (k & 0xFFu) == 0) {
            // The line says what actually happened (round-8 audit, G8): a
            // sticky fault quarantines this device's events from here; a
            // host bad_alloc or a transient CUDA error costs exactly one
            // missed fence and quarantines nothing.
            try {
                if (poisoned)
                    spdlog::error("[guard] fence_release skipped on {} (context "
                                  "dying) — events quarantined from here "
                                  "(occurrence {})", dev.str(), k + 1);
                else
                    spdlog::warn("[guard] fence_release skipped on {} ({}) — one "
                                 "missed fence, device NOT quarantined "
                                 "(occurrence {})", dev.str(),
                                 host_oom ? "host bad_alloc"
                                          : "transient, non-sticky error",
                                 k + 1);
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
    // `keep` lives OUTSIDE the try so the catch can park what it holds: a
    // push_back that threw mid-prune left the not-done events it already
    // owned to die at scope exit, on a context the catch had just declared
    // poisoned (round-7 audit).
    std::vector<std::shared_ptr<c10::cuda::CUDAEvent>> keep;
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
    keep.clear();
    keep.reserve(evs.size() + 1);
    for (auto& e : evs) {
        bool done = true;
        // THE DETECTION SITE THAT PRODUCED THE MEASURED CRASH (glucose
        // 2026-09-03 00:34:03, frame #3 fence_release). query() swallows
        // NotReady and C10_CUDA_CHECKs everything else, so a throw here is
        // a sticky context error by construction — and the first three
        // forms of this fix caught it and latched NOTHING, leaving every
        // later site to destroy this device's events unparked (round-8
        // audit, CRITICAL). Latch before deciding what to do with `e`.
        if (e) {
            try { done = e->query(); }
            catch (...) {
                done = true;
                poison_if_sticky(dev.index());
                poison_if_sticky(static_cast<int>(e->device_index()));
            }
        }
        if (done) park_event(std::move(e));
        else      keep.push_back(std::move(e));
    }
    evs.swap(keep);
    // `keep` now holds the OLD list: every "done" event whose device was
    // NOT poisoned when it was judged is still intact there (park_event
    // leaves a healthy event in place). The poison may have latched on a
    // LATER event in this same loop — re-park under the same lock so an
    // event judged before the latch is not destroyed at scope exit on the
    // context that just died (round-8 audit, G4).
    park_events(keep);
    evs.push_back(std::move(ev));   // cannot throw: reserved above
    } catch (...) {
        // Nothing may escape a noexcept caller. The fence for this release
        // is lost, which on a healthy context costs a future writer one
        // missed wait (bounded by the stream ordering the caller already
        // has) and on a dying context costs nothing. Only a CUDA fault
        // poisons; a bad_alloc is a host problem. `ev` and `keep` may still
        // own created events — parked under the lock, never destroyed here.
        poison_if_sticky(dev.index());
        try {
            std::lock_guard lk(shared_ev_mu());
            park_event(std::move(ev));
            park_events(keep);
        } catch (...) {}
    }
}

void unpoison_device(int dev) noexcept { unpoison_device_impl(dev); }
void poison_device(int dev) noexcept { poison_dev(dev); }
void park_cuda_event(std::shared_ptr<c10::cuda::CUDAEvent>&& e) noexcept {
    if (!e) return;
    try {
        std::lock_guard<std::mutex> lk(shared_ev_mu());
        park_event(std::move(e));
    } catch (...) {
        // Quarantine push_back can bad_alloc; the event is then still in
        // `e` and dies with the caller's handle — the best available.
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
    // The count FIRST, in its own guard: a bad_alloc from slot_for's map
    // growth after fence_release would otherwise skip the decrement and pin
    // the slot against the sweep forever — the leak the constructor's
    // catch was added to close, in the other direction.
    try {
        std::lock_guard lk(shared_ev_mu());
        --slot_for(mu_).active;
    } catch (...) {}
    try {
        fence_release(mu_, dev_, mode_ == Mode::Exclusive);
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
    // shared_ev_mu is not held across the calls that can STALL on the GPU
    // (block/record — it is the process-global bookkeeping mutex, and
    // fence_release records outside it for the same reason — audit MH-1);
    // the non-blocking query() and event destruction do run under it, in
    // every fence. Instead: snapshot the current writer,
    // chain+record unlocked, then install only if the slot still holds the
    // snapshot; if a concurrent publisher won, chain again on ITS event and
    // re-record. Each retry strictly extends the chain, so no live fence is
    // ever dropped; convergence is immediate in practice (two publishers on
    // one module is already rare).
    // A DETECTION SITE (round-7 audit): a context that dies inside the
    // query/record/block below must latch its device's poison BEFORE the
    // unwinding destroys `ev` (created, so ~CUDAEvent would open a
    // CUDAGuard on the dead context and terminate). The locals are parked
    // under the lock, then the throw propagates as the job failure it is.
    std::shared_ptr<c10::cuda::CUDAEvent> prev;
    std::shared_ptr<c10::cuda::CUDAEvent> ev;
    try {
        c10::cuda::CUDAGuard g(dev);
        auto s = c10::cuda::getCurrentCUDAStream(dev.index());
        {
            std::lock_guard lk(shared_ev_mu());
            prev = slot_for(mu).writer_ev;
        }
        ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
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
                park_event(std::move(slot.writer_ev));   // displaced: park if poisoned
                slot.writer_ev = std::move(ev);
                park_event(std::move(prev));             // our copy of the old one
                return;
            }
            // Lost the race: chain on the winner too. Our copy of the old
            // writer may be its LAST reference (the winner already released
            // the slot's), so it is parked, not silently overwritten — the
            // overwrite was a ~CUDAEvent on a possibly-dead context (G5).
            park_event(std::move(prev));
            prev = slot.writer_ev;
        }
    } catch (...) {
        poison_if_sticky(dev.index());
        try {
            std::lock_guard lk(shared_ev_mu());
            park_event(std::move(ev));
            park_event(std::move(prev));
        } catch (...) {}
        throw;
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
