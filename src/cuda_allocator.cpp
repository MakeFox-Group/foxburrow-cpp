// cuda_allocator.cpp — the libtorch binding. Policy lives in cuda_arena.cpp.

#include "foxburrow/arena_oom.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/card_lock.hpp"

#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream / getDefaultCUDAStream
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include <c10/util/Backtrace.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

namespace fb {

namespace {

AllocatorMode g_mode = AllocatorMode::Off;
bool          g_serve_weights = false;
bool          g_use_slots     = false;

int current_device() noexcept {
    c10::DeviceIndex d = 0;
    if (c10::cuda::GetDevice(&d) != cudaSuccess) return 0;
    return static_cast<int>(d);
}

// Keep foreign ownership out of DataPtr's context: c10::Allocator's inherited
// raw_allocate requires context == data, and raw_deleter must be constant.
struct StockAllocation {
    StockAllocation() = default;
    StockAllocation(c10::DataPtr data, int dev, bool trace)
        : allocation(std::move(data)), device(dev), traced(trace) {}
    StockAllocation(StockAllocation&&) noexcept = default;
    StockAllocation& operator=(StockAllocation&&) noexcept = default;
    StockAllocation(const StockAllocation&) = delete;
    StockAllocation& operator=(const StockAllocation&) = delete;
    ~StockAllocation() { allocation.clear(); }
    c10::DataPtr allocation;
    int device = 0;
    bool traced = false;
    std::vector<std::shared_ptr<void>> resources;
    bool pending_release = false;
};
struct StockAllocations {
    std::mutex mu;
    std::unordered_map<void*, StockAllocation> live;
};
StockAllocations& stock_allocations() {
    static auto* ledger = new StockAllocations();
    return *ledger;
}

}  // namespace

namespace {
struct PoolWindow {
    c10::MempoolId_t id{};
    std::thread::id owner;
    std::recursive_mutex invocation_mu;
    std::function<bool(cudaStream_t)> filter;
    bool open = true;
};
struct PoolRoutingState {
    std::mutex mu;
    std::array<std::atomic<int>, kMaxDevices> counts{};
    std::vector<std::shared_ptr<PoolWindow>> windows[kMaxDevices];
};
auto* const routing_state = new PoolRoutingState();
auto& g_pool_filter_mu = routing_state->mu;
auto& g_pool_window = routing_state->counts;
auto& g_pool_filters = routing_state->windows;

struct StockPoolResources {
    struct Fence {
        cudaStream_t stream = nullptr;
        cudaEvent_t event = nullptr;
    };
    struct Pool {
        std::vector<std::shared_ptr<void>> resources;
        std::vector<Fence> fences;
        bool guarded = false;
        bool poisoned = false;
    };
    std::mutex mu;
    std::map<std::pair<c10::DeviceIndex, c10::MempoolId_t>,
             Pool> owners;
};
StockPoolResources& stock_pool_resources() {
    static auto* state = new StockPoolResources();
    return *state;
}
struct StockCacheRequests {
    std::mutex mu;
    std::set<c10::MempoolId_t> pending;
};
StockCacheRequests& stock_cache_requests() {
    static auto* state = new StockCacheRequests();
    return *state;
}

c10::MempoolId_t pool_for_stream(int dev, cudaStream_t stream) {
    if (g_pool_window[dev].load(std::memory_order_acquire) == 0) return {};
    std::vector<std::shared_ptr<PoolWindow>> windows;
    {
        std::lock_guard<std::mutex> lk(g_pool_filter_mu);
        windows = g_pool_filters[dev];
    }
    // Evaluate on the allocating thread, newest accepting filter first.
    // Closing a window waits for any invocation before destroying its
    // callable: graph filters may contain a pointer to the graph object.
    for (auto it = windows.rbegin(); it != windows.rend(); ++it) {
        auto& window = **it;
        std::lock_guard<std::recursive_mutex> lk(window.invocation_mu);
        if (window.open && (!window.filter || window.filter(stream)))
            return window.id;
    }
    return {};
}

bool close_pool_window(int dev, c10::MempoolId_t id) {
    std::shared_ptr<PoolWindow> closing;
    {
        std::lock_guard<std::mutex> lk(g_pool_filter_mu);
        auto& windows = g_pool_filters[dev];
        for (auto it = windows.rbegin(); it != windows.rend(); ++it) {
            if ((*it)->id != id || (*it)->owner != std::this_thread::get_id()) continue;
            closing = *it;
            windows.erase(std::next(it).base());
            g_pool_window[dev].fetch_sub(1, std::memory_order_release);
            break;
        }
    }
    if (!closing) return false;
    std::lock_guard<std::recursive_mutex> lk(closing->invocation_mu);
    closing->open = false;
    closing->filter = {};
    return true;
}

struct CaptureRecord {
    c10::DeviceIndex device;
    c10::MempoolId_t pool;
    bool gate = false;
    bool stock = false;
};
thread_local std::vector<CaptureRecord> capture_records;

c10::MempoolId_t current_thread_pool(int dev) {
    std::lock_guard<std::mutex> lk(g_pool_filter_mu);
    const auto& windows = g_pool_filters[dev];
    for (auto it = windows.rbegin(); it != windows.rend(); ++it)
        if ((*it)->owner == std::this_thread::get_id()) return (*it)->id;
    return {};
}
}  // namespace

FbCudaAllocator& FbCudaAllocator::instance() {
    // Deliberately leaked. torch freezes raw_deleter() into every DataPtr as a
    // bare function pointer that is never re-resolved, and DataPtrs are
    // destroyed from static destructors after main() returns. A destroyed
    // allocator would make those frees run against a dead `this`.
    static FbCudaAllocator* p = new FbCudaAllocator();
    return *p;
}

AllocatorMode FbCudaAllocator::mode() noexcept { return g_mode; }
void FbCudaAllocator::set_serve_weights(bool on) noexcept { g_serve_weights = on; }
void FbCudaAllocator::set_use_slots(bool on) noexcept { g_use_slots = on; }
bool FbCudaAllocator::use_slots() noexcept { return g_use_slots; }

void FbCudaAllocator::install(AllocatorMode mode) {
    FbCudaAllocator& self = instance();
    if (tc::allocator.load(std::memory_order_acquire) == &self) return;
    self.fallback_ = tc::allocator.load(std::memory_order_acquire);
    if (mode == AllocatorMode::Off) {
        spdlog::info("[fb-alloc] disabled ([defaults] fb_allocator = off)");
        return;
    }
    if (self.fallback_ == nullptr) {
        spdlog::error("[fb-alloc] no stock allocator to forward to; NOT installing");
        return;
    }
    for (int d = 0; d < kMaxDevices; ++d) self.arenas_[d].bind_device(d);

    // The two-store swap. c10::cuda::CUDACachingAllocator::allocator is a
    // public std::atomic<CUDAAllocator*> reloaded at ~1170 inline call sites and
    // cached nowhere, so a single release store is sufficient and is picked up
    // by every subsequent call.
    tc::allocator.store(&self, std::memory_order_release);
    c10::SetAllocator(c10::DeviceType::CUDA, &self);

    g_mode = mode;
    Tracer::instance().set_enabled(true);
    spdlog::info("[fb-alloc] installed in {} mode, forwarding to '{}'",
                 mode == AllocatorMode::Shadow ? "shadow" : "own",
                 self.fallback_->name());
}

Arena* FbCudaAllocator::arena(int device) noexcept {
    if (device < 0 || device >= kMaxDevices) return nullptr;
    Arena& a = arenas_[device];
    return a.carved() ? &a : nullptr;
}

bool FbCudaAllocator::abandon_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevices) return false;
    const Span s = arenas_[device].abandon();
    if (s.bytes == 0) return false;   // never carved, or already abandoned
    // State-only under VMM (WORKING_PLAN 2.4.e): cuMemCreate handles are
    // device-scoped and the context is dying, so ZERO cuMem calls are issued
    // here — the physical leak persists to process exit, accepted, the
    // device is offline anyway.
    spdlog::error("[fb-alloc] dev={} abandoned VMM arena: budget {} MiB "
                  "written off until process exit (device offline)",
                  device, s.bytes >> 20);
    return true;
}

void FbCudaAllocator::set_workspace_grant(int device, std::size_t bytes) noexcept {
    if (device >= 0 && device < kMaxDevices) workspace_grant_[device] = bytes;
}
std::size_t FbCudaAllocator::workspace_grant(int device) const noexcept {
    return (device >= 0 && device < kMaxDevices) ? workspace_grant_[device] : 0;
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------

// EVICTION ORDER FOR A DEFICIT (shared by both reclaim sites). Every evicted
// byte is a byte re-bought over PCIe on that tenant's next use, so the victim
// set is the one that covers the deficit with the LEAST re-buy:
//   (a) if any single unpinned tenant covers it, the SMALLEST such tenant
//       first (one displacement; if its owner declines, the next smallest);
//   (b) only if nothing single covers, largest-first until covered.
// Over EVERY evictable tenant, slot- or band-backed, from list_evictable --
// not the slot-only plan_reclaim view. Measured 2026-08-15 on the 5090: an
// 864 MiB SDXL VAE ask evicted the warm 11.9 GiB H3 DiT (the only unpinned
// SLOT that covered it; the SDXL components were pinned) and then, credited
// zero bytes, a 1.3 GiB CLIP as well -- 13.3 GiB re-bought for 864 MiB, and
// the next H3 job reloaded the DiT. Under this order the CLIP alone goes.
//
// HEAT-BLIND BY DESIGN, for the triage record (audit r5 F3): the hot
// (idle<5s) VETO lives in evict_unpinned_for only — 3518707's "the ONE
// reclaim path that could still displace a hot tenant" overclaimed. The
// list_evictable lister skips idle<5s rows, but make_room's plan_reclaim
// FALLBACK names slot tenants with no heat test (deliberate: residency's
// lock orders before the arena's on the pin path, so plan_reclaim cannot
// consult idle times under mu_ — see its header); it excludes only
// pinned/mid-fill/fresh slots, and the evict hook declines only rows a
// live module still holds. Heat is tested nowhere on that path, so a hot
// unpinned tenant the lister skipped can still be displaced through the
// fallback: fenced, a reload cost at worst, never a context death.
// Pricing heat here is the Ledger's P3 scorer, an owner call — do not
// bolt it onto this order.
static std::vector<std::pair<std::string, std::size_t>>
reclaim_order(std::vector<std::pair<std::string, std::size_t>> all, std::size_t need) {
    std::vector<std::pair<std::string, std::size_t>> singles, rest;
    for (auto& t : all) (t.second >= need ? singles : rest).push_back(std::move(t));
    std::sort(singles.begin(), singles.end(),
              [](const auto& x, const auto& y) { return x.second < y.second; });
    std::sort(rest.begin(), rest.end(),
              [](const auto& x, const auto& y) { return x.second > y.second; });
    singles.insert(singles.end(), rest.begin(), rest.end());
    return singles;
}

std::size_t FbCudaAllocator::make_room(int dev, std::size_t bytes) {
    // EVICT AT JOB START, not at the allocation that misses.
    //
    // Reclaim used to run only from the miss path, and under load that is too
    // late by construction: by the time a stage's allocation fails, every other
    // in-flight stage has pinned what it needs, so plan_reclaim correctly finds
    // nothing and concedes. Measured with 22 concurrent mixed jobs on two cards
    // -- every job succeeded, but 58 allocator OOM throws and 116 stock OOMs
    // were absorbed by the retry paths. Nothing reached the user; the allocator
    // still failed 58 times.
    //
    // A stage knows its working set BEFORE it pins anything. Running the ladder
    // then is the difference between "make room while the card is still
    // negotiable" and "ask for room once everyone has dug in".
    Arena* a = instance().arena(dev);
    if (a == nullptr || bytes == 0) return 0;
    if (a->admissible_bytes() >= bytes) return 0;   // already fits

    static thread_local bool in_reclaim = false;
    if (in_reclaim) return 0;
    in_reclaim = true;
    struct Guard { bool& f; ~Guard() { f = false; } } _g{in_reclaim};

    std::size_t retired = 0;
    auto take = [&](const std::string& v) {
        if (!notify_slot_evicted(dev, v)) return;
        // Respect the refusal (audit r2 B1-4): the hook has already retired
        // the row, so a vetoed evict here leaves a row-less occupied slot —
        // crediting it as retired both miscounted and hid the orphan. A
        // band-backed tenant (no slot at all) still counts: the row
        // retirement freed its bytes; is_resident distinguishes the two.
        if (!a->evict_tenant(v) && a->is_resident(v)) {
            spdlog::warn("[fb-slot] dev={} evict_tenant('{}') REFUSED "
                         "post-row-retire (mid-fill or fresh) — slot left "
                         "for the owner path", dev, v);
            return;
        }
        ++retired;
        // REAP AFTER EVERY EVICTION, or the loop below cannot see its own work.
        //
        // evict_tenant releases the slot's TENANT; the slot keeps its SPAN until
        // it is reaped. admissible_bytes() counts free band bytes only, so
        // without this it does not move when a tenant is evicted -- the
        // `admissible >= bytes` break can never fire and the ladder evicts every
        // victim it can find, one at a time, for a request that the first one or
        // two would have satisfied.
        //
        // Measured on the 5090: a single arriving model needing ~4.7 GiB wiped a
        // card holding 25851 MiB across 9 models down to 4924 MiB across 2 --
        // eight evicted at once. The miss-path reclaim already reaps after its
        // loop, which is why that path evicted 1 tenant where this one evicted 8.
        (void)a->reap_free_slots();
    };
    // Cheapest cover over EVERY evictable tenant (see reclaim_order); the
    // slot-only plan_reclaim is the fallback for a slot no residency row names.
    {
        std::vector<std::pair<std::string, std::size_t>> all;
        list_evictable(dev, all);
        for (const auto& [name, sz] : reclaim_order(std::move(all), bytes - std::min(bytes, a->admissible_after_fences()))) {
            (void)sz;
            if (a->admissible_after_fences() >= bytes) break;
            take(name);
        }
    }
    for (const auto& v : a->plan_reclaim(bytes - std::min(bytes, a->admissible_after_fences()))) {
        if (a->admissible_after_fences() >= bytes) break;
        take(v);
    }
    // RINGS ARE NOT RECLAIMED HERE. See the note below -- this is a correctness
    // hold, not a tuning choice.
    //
    // release_unused_rings() — DELETED (r4 vacate-fence audit; the body is in
    // git history) — freed any ring no thread was currently FILLING, on the
    // stated reasoning that "releasing costs a re-carve rather than
    // correctness, because ensure_ring is idempotent and the loader re-claims
    // on the next block". That reasoning is wrong, and the failure it produces
    // is a silent one.
    //
    // A ring's entries hold the live weights of a module that stays CACHED
    // between jobs. "Nobody is filling it" is not "nobody is using it": the
    // S3-DiT sits in the component store with its block tensors pointing into
    // ring memory. Reclaim hands those bytes to another family, that family
    // writes over them, and the next Z-Image job samples through blocks that
    // alias somebody else's weights.
    //
    // MEASURED: Z-Image bf16 1024x1024 ALONE, twice in a row -- passes, no nan.
    // The same job interleaved with SDXL 1536 and Anima -- fails 3 of 4, nan
    // partway down the step ladder, and a 3,129-byte fully black PNG at HTTP
    // 200. The trigger is another family loading in between, which is exactly
    // what makes reclaim run.
    //
    // Holding the rings costs the standing reservation the plan wanted back
    // (depth x entry, ~1-2 GiB for Z-Image's two shapes). That is a real cost
    // and it is the right one to pay until the reclaim path can prove the
    // module is not referencing the span -- which needs the ring to know its
    // TENANT, the way slots do, so residency can be asked whether anyone still
    // holds it. Section 0.3 still applies; the ring just is not evictable
    // without that back-reference.
    //
    // NOR does the slot-reap vacate fence close this for a ring whose owner is
    // alive (r4 audit, recorded when the dead function was deleted): (1) queued
    // H2D fills run on the owner prefetcher's PRIVATE copy stream, which the
    // lane-stream fence never covers -- only ~BlockPrefetcher's own drain does,
    // and it has not run while the owner lives; (2) the owner's next
    // wait_for_next/forward enqueues reads AFTER the fence events are recorded,
    // so they land past the lift. Owner-gone proof plus a copy-stream drain IS
    // the ~BlockPrefetcher -> release_ring path, which exists.
    std::size_t reaped = a->reap_free_slots();
    // AND WAIT FOR WHAT THE EVICTION ACTUALLY FREED.
    //
    // Dropping a module frees its tensors, but a free another stream may still
    // be reading is stream-ordered: it parks behind a CUDA event rather than
    // returning to its band. So reclaim regularly evicts the right tenant and
    // finds nothing available -- "1 tenant(s) evicted, 0 MiB of slot span
    // returned" followed immediately by an OOM, and the same job succeeding on
    // retry once the events retired by themselves.
    //
    // Only when the eviction did not already produce enough. NOTE, corrected
    // 2026-08-31: this comment used to claim settling "costs a
    // cudaEventSynchronize". FALSE — Arena::settle_pending is
    // drain_pending_locked_(block=false), a cudaEventQuery SWEEP that collects
    // only frees whose events have already retired and never blocks (see its
    // definition in cuda_arena.cpp). Three call sites had started re-deriving
    // whether make_room "waits" from this line; it does not, which is also why
    // the LTX decode's pre-tile make_room satisfies the no-waiting rule.
    if (retired > 0 && a->admissible_bytes() < bytes)
        reaped += a->settle_pending();
    if (retired > 0 || reaped > 0) {
        spdlog::debug("[fb-alloc] dev={} make_room({} MiB): {} tenant(s) evicted, "
                      "{} MiB of slot/ring span returned; admissible now {} MiB",
                      dev, bytes >> 20, retired, reaped >> 20,
                      a->admissible_bytes() >> 20);
    }
    return retired;
}

namespace {
// Local observer list (2.5.e): attachOutOfMemoryObserver forwards to stock
// AND keeps a copy here, so arena-thrown OOMs fire them too.
std::mutex g_oom_ob_mu;
std::vector<tc::OutOfMemoryObserver>& oom_observers_mut() {
    static std::vector<tc::OutOfMemoryObserver> v;
    return v;
}
std::vector<tc::OutOfMemoryObserver> oom_observers() {
    std::lock_guard<std::mutex> lk(g_oom_ob_mu);
    return oom_observers_mut();
}
}  // namespace
void fb_note_oom_observer(tc::OutOfMemoryObserver ob) {
    std::lock_guard<std::mutex> lk(g_oom_ob_mu);
    oom_observers_mut().push_back(std::move(ob));
}
namespace {
// Whether `refused` was refused only because another thread's graph capture
// holds the process-wide gate, and that capture has now ended: waits for it,
// for at most two seconds. False for any other refusal, for a capture this
// thread is making itself (nothing to wait for), and when the gate is still
// up at the deadline.
bool wait_out_capture(const Arena::AllocOut& refused) {
    if (refused.fail == VmmSpace::Fail::ok || refused.reason != VmmSpace::Reason::capture_gated) return false;
    return VmmSpace::await_foreign_capture();
}

// One serve: tracer + stream affinity + DataPtr. Every successful return
// from allocate() funnels through here so no path can lose the record_use
// call again (the runs-204-206 NaN class rode exactly that gap).
c10::DataPtr wrap_serve(Arena* a, int dev, Lifetime lt, Span sp, size_t n) {
    Tracer::instance().on_alloc(dev, current_lane(), lt, sp.base, n);
    a->record_use(sp.base,
                  at::cuda::getCurrentCUDAStream(
                      static_cast<c10::DeviceIndex>(dev)).stream());
    return c10::DataPtr(sp.ptr(), sp.ptr(), &FbCudaAllocator::release,
                        c10::Device(c10::DeviceType::CUDA,
                                    static_cast<c10::DeviceIndex>(dev)));
}

// The OOM contract (WORKING_PLAN 2.5.e). After the ladder, a commit_oom
// becomes a GENUINE c10::OutOfMemoryError (an ArenaOutOfMemory, whose type
// classify_failure reads; the by-type catches in sdxl_helpers/image_ops catch
// it as the OutOfMemoryError it is) — and any
// attached OutOfMemoryObserver fires first (the reactive OOM strategy
// depends on that). The loud stock-oom-style inventory line survives here.
[[noreturn]] void throw_oom(Arena* a, int dev, Lifetime lt, size_t n,
                            tc::CUDAAllocator* fb_alloc,
                            VmmSpace::Reason reason,
                            std::atomic<std::uint64_t>& oom_counter) {
    // A DEAD CARD IS NOT AN OOM. The abandon path can flip the arena while
    // the ladder is running; the two re-checks after the ladder's own
    // re-allocates catch most of it, but a ladder that ends in throw_oom
    // after the flip would still wear "CUDA out of memory" — an OOM retry on
    // a card that is going offline (round-8 audit, R-3). Same text as the
    // entry guard, so the runner's dead-card class matches in one place.
    if (a->abandoned())
        FB_CHECK_REASON(false, ::foxburrow::ErrorReason::CardContextDead,
                        "fb: device ", dev, " memory is poisoned (dying "
                        "context) — job must reroute, device is going offline");
    // ONE sample governs both the text above and the census count: the
    // callers used to increment before calling, so a dead-card refusal
    // ticked arena_oom ("any nonzero is a bug report") for a card that was
    // never short of memory (round-9 audit).
    if (reason == VmmSpace::Reason::execution_plan) {
        // (the attempts before were quiet: this is the refusal that stands)
        // (the cause names which test refused: the stage past its plan, or the card's commitment past its budget
        // with the stage inside its plan, E29; the job's error carries it too)
        const auto st = a->space_stats();
        const auto cause = VmmSpace::last_refusal_cause();
        spdlog::error("[execution-plan] dev={} lane={} lifetime={} ask={} MiB REFUSED after reclaim ({}): "
                      "budget={} MiB committed={} MiB (idle {} MiB) external={} MiB", dev, current_lane(),
                      lifetime_name(lt), n >> 20, cause,
                      st.budget >> 20, st.committed >> 20, st.committed_idle >> 20, st.external >> 20);
        FB_CHECK_REASON(false, ::foxburrow::ErrorReason::PlanOverdraft,
                        "stage allocation refused by the execution plan on device ", dev, " (requested ", n,
                        " bytes) after reclaim: ", cause, "; execution must be replanned");
    }
    oom_counter.fetch_add(1, std::memory_order_relaxed);
    std::size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { fr = 0; cudaGetLastError(); }
    const auto st = a->space_stats();
    // ONE admissible sample for the log line, the exception text and the
    // class tag — sampled twice with mu_ released between, the line's
    // admissible= and the tag's basis could disagree (round-4 audit).
    const std::size_t admissible_now = a->admissible_from(st);
    // admissible/vacant_backed named on every refusal (fix 8a): four of the
    // six gate terms were invisible during the canary storm, and the phantom
    // credit could not be seen from any single line. idle=0 with
    // admissible>0 on the same line is the D1 signature — it must never
    // appear again, and if it does this line proves it in one grep.
    spdlog::warn("[fb-oom] dev={} lane={} lifetime={} ask={} MiB REFUSED — "
                 "budget={} MiB live={} MiB committed={} MiB (idle {} MiB, "
                 "fenced {} MiB) "
                 "pool={} MiB pending={} MiB servable_now={} MiB "
                 "admissible={} MiB vacant_backed={} MiB "
                 "external={} MiB driver_free={} MiB "
                 // THE THREE GATE TERMS THIS LINE NEVER PRINTED, plus the
                 // two states that explain a refusal with room. in_flight /
                 // harvest_inflight / quarantined are terms of the very sum
                 // alloc() refuses on and were invisible here; draining is
                 // the one granule state no census counted (a granule stuck
                 // draining is unreachable by every rung and by every idle
                 // figure); drv_fail names the last Phase-B driver call that
                 // failed on this device and its rc, which nothing recorded
                 // before — a cuMemMap failing with 16 GiB free wore the same
                 // "CUDA out of memory" as a real shortfall.
                 "in_flight={} MiB harvest_inflight={} MiB quarantined={} MiB "
                 "draining={} MiB va_leaked={} MiB reason={} "
                 "drv_fail={}:{} age={}ms. {}",
                 dev, current_lane(), lifetime_name(lt), n >> 20,
                 st.budget >> 20, st.va_live >> 20, st.committed >> 20,
                 st.committed_idle >> 20,
                 // THE HARVEST-BLOCKED SUBSET. "idle N MiB" with a refusal on
                 // the same line was ambiguous between two very different
                 // faults: phantom credit for backing a harvester already took
                 // (D1), and idle that is real but fence-blocked. This term
                 // separates them in one grep.
                 st.idle_fenced >> 20,
                 st.pool_held >> 20,
                 a->pending_free_bytes() >> 20,
                 // THE REFUSED LIFETIME'S OWN BAND. The no-arg form answers for
                 // workspace (its tile-sizer callers), so a refused Weights
                 // allocation used to be explained with the other band's
                 // contiguity, on the one line anybody greps after an OOM.
                 a->max_contiguous_bytes(lt) >> 20,
                 // ONE snapshot for idle + admissible (audit 8-1): the
                 // D1-signature grep is only sound when both terms are
                 // sampled together.
                 admissible_now >> 20, st.vacant_backed >> 20,
                 st.external >> 20,
                 fr >> 20,
                 st.in_flight >> 20, st.harvest_inflight >> 20,
                 st.quarantined >> 20, st.draining >> 20,
                 st.va_leaked >> 20, VmmSpace::reason_name(reason),
                 // Named, with its age: a Phase-B failure recorded hours ago
                 // must not read as this refusal's cause.
                 st.last_drv_fail_call == 1 ? "cuMemCreate"
                 : st.last_drv_fail_call == 2 ? "cuMemMap"
                 : st.last_drv_fail_call == 3 ? "cuMemSetAccess"
                 : st.last_drv_fail_call == 4 ? "cuMemRelease"
                 : st.last_drv_fail_call <  0 ? "unknown"   // torn read (storm)
                 : "none",
                 st.last_drv_fail_rc, st.last_drv_fail_age_ms,
                 a->occupancy());
    (void)fb_alloc;
    // Fire every attached observer BEFORE the throw (2.5.e): the reactive
    // OOM strategy hangs off this callback. attachOutOfMemoryObserver keeps
    // a local copy of each observer precisely so an ARENA oom fires them —
    // the forwarded copy only covers stock-thrown ooms.
    for (const auto& ob : oom_observers()) {
        try {
            ob(dev, static_cast<int64_t>(n),
               static_cast<int64_t>(st.va_live),
               static_cast<int64_t>(st.committed));
        } catch (...) { /* an observer must never mask the OOM */ }
    }
    // The message prints admissible_now — squeeze-adjusted via
    // admissible_from, the same sample the [fb-oom] line and the class tag
    // use. An earlier form printed a raw-budget figure here ("1187 MiB
    // admissible" beside "driver free 215 MiB" on a card squeezed by 1183
    // MiB, honest figure 5 MiB) and a later one printed a va_live-derived
    // figure that disagreed with the tag's basis on the same line. One
    // number, one sample.
    c10::reportOutOfMemoryToProfiler(
        static_cast<int64_t>(n), st.va_live, st.committed,
        c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(dev)));
    // REFUSAL CLASS, MACHINE-READABLE, ON THE EXCEPTION. The runner's torch
    // terminal once decided on a substring test of this very text, and
    // this function mints "CUDA out of memory" for EVERY refusal class —
    // budget, driver shortfall, a cuMemMap that failed with the bytes in
    // hand, a peer-busy wait. So a refusal carrying driver_free=16 GiB and
    // admissible=13 GiB was fully eligible to torch the card (maltose dev=8,
    // 4 peer jobs destroyed, 0 MiB recovered, the retry failed on 5 MiB).
    // The owner rule from the torch-cascade canary — byte-gate refusals must
    // NEVER torch — had no implementation on that path. This is it: a
    // refusal is CAPACITY only if the card demonstrably lacked the bytes —
    // admissible below the ask, or the driver within a rescue quantum of
    // empty. Anything else is a BYTE-GATE refusal: the bytes exist and the
    // ladder could not reach them, which no torch can fix. The runner reads
    // the reason (ArenaRefusalByteGate) and routes those to requeue instead.
    //
    // CLASSIFIED FROM THE TERMINAL THAT REFUSED, NOT RE-MEASURED. The first
    // form of this class was `admissible < n || driver_free < n + rescue`, and
    // the second term re-armed the torch on every committed card: driver-
    // free is small BY DESIGN once the arena owns the card (the budget is
    // most of it), so `fr < n + 512 MiB` was true for essentially every ask
    // and the byte-gate class was unreachable exactly where torches happen.
    // It would have torched the maltose case recorded in gpu.cpp (576 MiB
    // ask, 8064 MiB idle, driver_free 47). The space now says WHICH rung
    // refused, and that is the whole answer:
    //   capacity  — the budget was short, the driver refused a cuMemCreate
    //               (genuine or foreign pressure: stripping residency returns
    //               bytes to the driver, so a torch CAN help), or the band's
    //               VA is gone.
    //   byte-gate — a cuMemMap/SetAccess failed with the bytes in hand, a
    //               peer held the span, a capture window or the driver-claim
    //               cap refused, or the terminal is unknown. No torch can
    //               reach any of those.
    // Unknown (Reason::none) is byte-gate: the destructive default was the
    // old bug; the non-destructive default costs one requeue.
    // The arena's refusal as its own type (ArenaOutOfMemory::capacity() holds
    // that split, and classify_failure reads it): still a c10::OutOfMemoryError,
    // and the rung that refused rides with it. The text names the rung for the
    // logs; nothing reads it.
    throw ::foxburrow::ArenaOutOfMemory(reason, {__func__, __FILE__, static_cast<std::uint32_t>(__LINE__)}, c10::str(
        "CUDA out of memory. Tried to allocate ", n >> 20,
        " MiB on device ", dev, " (fb arena: budget ", st.budget >> 20,
        " MiB, live ", st.va_live >> 20, " MiB, ", admissible_now >> 20,
        " MiB admissible, driver free ", fr >> 20, " MiB, reason ",
        VmmSpace::reason_name(reason), ")"));
}
}  // namespace

c10::DataPtr FbCudaAllocator::allocate(size_t n) {
    TORCH_CHECK(fallback_ != nullptr, "fb: allocate() with no fallback allocator");
    // (a plan made ahead of its inputs takes no device memory: PlanAheadScope)
    if (n > 0 && foxburrow::PlanAheadScope::active()) throw foxburrow::AheadAllocationRefused();

    if (g_mode == AllocatorMode::Own && n > 0) {
        const int dev = current_device();
        if (Arena* a = arena(dev)) {
            Lifetime lt = LifetimeScope::current();
            const auto stream = at::cuda::getCurrentCUDAStream(
                static_cast<c10::DeviceIndex>(dev)).stream();
            const auto pool = pool_for_stream(dev, stream);
            if (pool != c10::MempoolId_t{}) lt = Lifetime::Pool;

            // THE ARENA SERVES EVERY LIFETIME ON A CARVED DEVICE. The stock
            // fall-through is DELETED (WORKING_PLAN 2.11.a): on a card whose
            // budget covers ~everything, stock's remainder is a cliff, not a
            // net, and every historical stock-OOM storm walked off it.
            auto out = a->allocate(n, lt, current_lane(), pool, stream);
            if (out.error) std::rethrow_exception(out.error);
            if (out.fail == VmmSpace::Fail::ok)
                return wrap_serve(a, dev, lt, *out.span, n);

            // ANOTHER THREAD'S GRAPH CAPTURE IS NOT A SHORTAGE. While a
            // capture is in progress no memory is mapped, on any card, so an
            // allocation that needs new granules is refused capture_gated.
            // It then walked the ladder below: evicted tenants for bytes the
            // card already had, failed, and the runner retried it at once
            // into the same gate (glucose 2026-10-07 10:55:22: a training
            // step being captured on cuda:1, a tag stage on a just-started
            // cuda:0 refused six times in 10 ms with 29 GiB free, and the job
            // reassigned). A capture is a fraction of a second: wait for the
            // gate, bounded, and ask again.
            for (int round = 0; round < 4 && wait_out_capture(out); ++round) {
                out = a->allocate(n, lt, current_lane(), pool, stream);
                if (out.error) std::rethrow_exception(out.error);
                if (out.fail == VmmSpace::Fail::ok)
                    return wrap_serve(a, dev, lt, *out.span, n);
            }

            if (out.fail == VmmSpace::Fail::poisoned) {
                // Non-OOM device failure: drives the offline/abandon path,
                // never the retry ladder (2.5.e).
                FB_CHECK_REASON(false, ::foxburrow::ErrorReason::CardContextDead, "fb: device ", dev,
                            " memory is poisoned (dying context) — job must "
                            "reroute, device is going offline");
            }
            if (out.fail == VmmSpace::Fail::map_failed) {
                // A cuMemMap/SetAccess that failed with the bytes in hand,
                // already retried once on fresh VA inside the space. The
                // eviction ladder below frees bytes the card already has —
                // the same wrong medicine one layer up, at the price of cold
                // reloads of warm residents. Straight to the throw; the
                // reason classifies it byte-gate, so the runner re-queues
                // instead of torching. Counted like every other refusal, or
                // the per-minute census reads oom=0 on a card failing every
                // allocation (counted inside throw_oom, after its dead-card
                // check).
                throw_oom(a, dev, lt, n, fallback_, out.reason, stock_oom_[dev]);
            }
            if (out.fail == VmmSpace::Fail::va_exhausted) {
                // LOUD, THEN INTO THE LADDER — no longer terminal here.
                //
                // This branch was written when va_exhausted meant "the whole
                // 4x reservation is consumed", which no ladder rung can
                // undo, so bailing out before eviction was correct and the
                // "restart required" wording was true. The band split changed
                // what the code returns without changing this: a band can
                // exhaust its OWN territory — its free list fragmented, the
                // unassigned gap drained, the peer's frontier tail not free to
                // surrender — while the card is most of the way empty.
                //
                // In that shape the ladder below is exactly the right answer.
                // Evicting a tenant releases its span, which returns VA to the
                // band's free list; Arena::allocate now escalates to the HARD
                // reap on this code for the same reason. Short-circuiting past
                // both meant a transient or a cuDNN workspace that hit it
                // killed the job with ZERO reclamation attempted — and because
                // "VA reservation exhausted (restart required)" matched none of
                // gpu_runner's old OOM text keys, the runner did not retry it either.
                // Two independent recovery mechanisms, both skipped, for a
                // condition that is now routine rather than terminal.
                static std::atomic<std::uint64_t> nva{0};
                const auto kva = nva.fetch_add(1, std::memory_order_relaxed);
                if (kva < 16 || (kva & 0x3Fu) == 0)
                    spdlog::error("[fb-alloc] dev={} VA EXHAUSTED serving {} "
                                  "MiB ({} band) — the band's own territory has "
                                  "no fitting run and the gap could not cover "
                                  "it. Entering the eviction ladder; a released "
                                  "span is the only thing that returns VA. {} "
                                  "(occurrence {})",
                                  dev, n >> 20,
                                  Arena::band_for(lt) == VmmSpace::Band::durable
                                      ? "durable" : "workspace",
                                  a->occupancy(), kva + 1);
                // falls through
            }

            // commit_oom (and va_exhausted): the budget or the band's VA is
            // genuinely short. Refusal ladder
            // (2.5.d): the space already tried pooled handles and fresh
            // commits; what remains is EVICTION — make_room's shape, kept.
            static thread_local bool in_reclaim = false;
            if (!in_reclaim) {
                in_reclaim = true;
                struct Guard { bool& f; ~Guard() { f = false; } } _g{in_reclaim};

                std::size_t retired = 0, freed_est = 0;
                auto take = [&](const std::string& v, std::size_t bytes) {
                    if (!notify_slot_evicted(dev, v)) return;   // owner declined
                    // Respect the refusal (audit r2 B1-4): crediting a
                    // vetoed evict into freed_est could stop this ladder
                    // early while the card still had evictable tenants —
                    // the refusal-as-progress lie. Band-backed tenants
                    // (no slot) still count: evict_tenant finds no slot
                    // and returns false, but the ROW retirement above
                    // already freed their bytes — distinguish via
                    // is_resident.
                    if (!a->evict_tenant(v) && a->is_resident(v)) {
                        spdlog::warn("[fb-slot] dev={} evict_tenant('{}') "
                                     "REFUSED post-row-retire (mid-fill or "
                                     "fresh) — not credited", dev, v);
                        return;
                    }
                    ++retired;
                    freed_est += bytes;
                };
                // Cheapest cover over EVERY evictable tenant (reclaim_order),
                // each victim credited at its real size; plan_reclaim stays
                // as the fallback for a slot no residency row names.
                {
                    std::vector<std::pair<std::string, std::size_t>> all;
                    list_evictable(dev, all);
                    for (const auto& [name, bytes] : reclaim_order(std::move(all), n)) {
                        if (freed_est >= n) break;
                        take(name, bytes);
                    }
                }
                if (freed_est < n)
                    for (const auto& v : a->plan_reclaim(n)) {
                        if (freed_est >= n) break;
                        take(v, a->slot_bytes_for_tenant(v));
                    }
                std::size_t reaped = a->reap_free_slots();
                // Settle the deferred frees the eviction just produced —
                // the pre-fail rung, non-blocking (2.7.c), kept because an
                // evicted module's tensors park behind events and the retry
                // otherwise fails against memory already free in intent.
                std::size_t settled = 0;
                if (retired > 0) settled = a->settle_pending();
                if (retired > 0 || reaped > 0 || settled > 0) {
                    spdlog::info("[fb-alloc] dev={} reclaimed for {} MiB: {} "
                                 "tenant(s) evicted, {} MiB reaped, {} MiB "
                                 "settled",
                                 dev, n >> 20, retired, reaped >> 20,
                                 settled >> 20);
                    out = a->allocate(n, lt, current_lane(), pool, stream);
                    if (out.error) std::rethrow_exception(out.error);
                    if (out.fail == VmmSpace::Fail::ok)
                        return wrap_serve(a, dev, lt, *out.span, n);
                    // A card that died BETWEEN the first ask and this retry
                    // returns poisoned here, and the single check above the
                    // ladder never saw it: it was minted as "CUDA out of
                    // memory" (byte-gate), the runner ran the whole recovery
                    // block against a dead context, and cls_dead could not
                    // match it (round-7 audit).
                    if (out.fail == VmmSpace::Fail::poisoned)
                        FB_CHECK_REASON(false, ::foxburrow::ErrorReason::CardContextDead, "fb: device ", dev,
                                    " memory is poisoned (dying context) — job "
                                    "must reroute, device is going offline");
                }
                // Deadline-bounded blocking settle for big asks: the last
                // rung before failing a user's job. Arena::settle_wait/
                // settle_wait_all are event-QUERY bounded now — a dead
                // event costs 2 s, never a wedged lane thread.
                //
                // And for an ask of ANY size that a tenant was just evicted
                // for. The evicted module's blocks park behind stream events
                // (the non-blocking settle above then reports 0 MiB), so the
                // retry was refused against memory that would be free within
                // milliseconds, and with no rung left a 3 MiB weight failed
                // the job: "stage allocation exceeds its committed resource
                // plan ... cannot fund the overdraft after reclaim" on a cold
                // VAE or UNet load (glucose 2026-10-07 09:19:26, 09:40:20,
                // 09:40:21: each one "1 tenant(s) evicted, 0 MiB settled"
                // and an ask of 3-4 MiB; the same signature on H3 loads
                // earlier). The eviction is already paid for; wait it out.
                if (n >= (std::size_t(256) << 20) || retired > 0) {
                    const auto retry = [&] {
                        out = a->allocate(n, lt, current_lane(), pool, stream);
                        if (out.error) std::rethrow_exception(out.error);
                        if (out.fail == VmmSpace::Fail::poisoned)   // same as above
                            FB_CHECK_REASON(false, ::foxburrow::ErrorReason::CardContextDead, "fb: device ", dev,
                                        " memory is poisoned (dying context) — job "
                                        "must reroute, device is going offline");
                        return out.fail == VmmSpace::Fail::ok;
                    };
                    if (const std::size_t waited = a->settle_wait_all();
                        waited > 0 && retry()) {
                        spdlog::info("[settle-rescue] dev={} lane={} {} "
                                     "MiB served after waiting out {} MiB "
                                     "of parked frees",
                                     dev, current_lane(), n >> 20,
                                     waited >> 20);
                        return wrap_serve(a, dev, lt, *out.span, n);
                    }
                    // An evicted slot's storage waits behind its vacate
                    // fence, which no settle blocks on (every allocate
                    // sweeps the fences whose events have fired). Poll for
                    // it, bounded like a dead event is: 2 s.
                    if (retired > 0) {
                        const auto begun = std::chrono::steady_clock::now();
                        while (std::chrono::steady_clock::now() - begun < std::chrono::seconds(2)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            if (!retry()) continue;
                            spdlog::info("[evict-rescue] dev={} lane={} {} MiB served {:.1f} ms after the "
                                         "eviction made for it", dev, current_lane(), n >> 20,
                                         std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - begun).count());
                            return wrap_serve(a, dev, lt, *out.span, n);
                        }
                    }
                }
            }

            // Out of ladder. A genuine OOM, thrown as one (2.5.e) — never
            // a silent stock fall-through on a carved device.
            throw_oom(a, dev, lt, n, fallback_, out.reason, stock_oom_[dev]);
        }
    }

    // Uncarved device (carve failed at boot, or Shadow/Off semantics):
    // stock serves, with the tracer wrap so the maps stay honest.
    c10::DataPtr d = fallback_->allocate(n);
    const int dev = current_device();
    const bool traced = Tracer::instance().enabled() && d.get() != nullptr;
    if (traced && dev >= 0 && dev < kMaxDevices) {
        stock_falls_[dev].fetch_add(1, std::memory_order_relaxed);
        stock_bytes_[dev].fetch_add(n, std::memory_order_relaxed);
    }
    void* p       = d.get();
    const c10::Device device = d.device();

    if (p != nullptr) {
        auto& ledger = stock_allocations();
        std::lock_guard<std::mutex> lk(ledger.mu);
        TORCH_CHECK(ledger.live.find(p) == ledger.live.end(),
                    "fb: stock allocator returned an already-live address");
        ledger.live.emplace(p, StockAllocation{std::move(d), dev, traced});
    }
    if (traced)
        Tracer::instance().on_alloc(dev, current_lane(), LifetimeScope::current(),
                                    reinterpret_cast<std::uintptr_t>(p), n);
    return c10::DataPtr(p, p, &FbCudaAllocator::release, device);
}

// Free path for pointers WE minted. Resolves by ADDRESS through the frozen
// table -- never by current device, because a DataPtr minted on device 1 is
// routinely freed while device 0 is current.
void FbCudaAllocator::release_arena(void* p) {
    if (p == nullptr) return;
    FbCudaAllocator& self = instance();
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    if (Arena* a = self.table_.owner(addr)) {
        Tracer::instance().on_free(a->device(), addr);
        a->deallocate(addr);
        return;
    }
    spdlog::error("[fb-alloc] arena free of {} but no arena owns it -- LEAKED", p);
}

void FbCudaAllocator::release(void* ctx) {
    instance().raw_delete(ctx);
}

c10::DeleterFnPtr FbCudaAllocator::raw_deleter() const {
    return &FbCudaAllocator::release;
}

// Arena-served on carved devices (section 4), size resolved by address on
// the delete side. cuDNN/cuBLAS benchmarking paths come through here.
void* FbCudaAllocator::raw_alloc(size_t nbytes) {
    return raw_alloc_with_stream(
        nbytes, at::cuda::getCurrentCUDAStream(
                    static_cast<c10::DeviceIndex>(current_device())).stream());
}

void* FbCudaAllocator::raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) {
    TORCH_CHECK(fallback_ != nullptr, "fb: raw_alloc_with_stream with no fallback");
    const int dev = current_device();
    if (g_mode == AllocatorMode::Own && nbytes > 0) {
        if (Arena* a = arena(dev)) {
            // Workspace outside a private pool, regardless of ambient scope.
            // Active pool ownership takes precedence for graph retention.
            // This entry point is the cuDNN/cuBLAS/cuBLASLt door: everything that arrives here is
            // library scratch, disposable by definition, and it is requested
            // from inside whatever LifetimeScope the calling code left on the
            // stack. A cuDNN benchmark workspace asked for during a weight
            // load therefore inherited Lifetime::Weights and was committed
            // beside — under band segregation, INSIDE — the durable weight
            // slots, where nothing ever resets it.
            //
            // "Lifetime is a property of the ALLOCATION, never inherited from
            // the enclosing scope" (cuda_arena.hpp). This is the last NON-TORCH
            // door still inheriting it — FbCudaAllocator::allocate(), the main
            // torch door and the overwhelming majority of traffic, reads
            // LifetimeScope::current() at :417 BY DESIGN, which is why
            // band_for() classifies on a tag any scope can set. Saying "the
            // last one in the tree" was wrong in a load-bearing way: it is the
            // sentence a future reader would cite when deleting LifetimeScope
            // handling outright.
            //
            // A SIDE EFFECT WORTH KNOWING ABOUT: Arena::allocate feeds the
            // per-lane watermark that becomes the planner's workspace admission
            // profile, and it used to populate that only for Transient. Moving
            // this door off the ambient tag would have moved library scratch
            // out of the measurement — silently, in the under-measure
            // direction. The counter now takes Workspace as well; see the note
            // at that site.
            const auto pool = pool_for_stream(dev, stream);
            const Lifetime lt = pool == c10::MempoolId_t{}
                ? Lifetime::Workspace : Lifetime::Pool;
            auto out = a->allocate(nbytes, lt, current_lane(), pool, stream);
            if (out.error) std::rethrow_exception(out.error);
            // (Another thread's capture: wait for it, as allocate() does.)
            for (int round = 0; round < 4 && out.fail != VmmSpace::Fail::ok && wait_out_capture(out); ++round) {
                out = a->allocate(nbytes, lt, current_lane(), pool, stream);
                if (out.error) std::rethrow_exception(out.error);
            }
            if (out.fail == VmmSpace::Fail::ok) {
                Tracer::instance().on_alloc(dev, current_lane(), lt,
                                            out.span->base, nbytes);
                a->record_use(out.span->base, stream);
                return out.span->ptr();
            }
            // Same contract as allocate(): no stock fall-through on a carved
            // device. raw_alloc callers handle a null return (cuDNN treats
            // it as plan-too-big), so refuse with nullptr rather than throw.
            if (out.reason == VmmSpace::Reason::execution_plan) {
                // (the arena's attempts were quiet: this refusal stands, and
                // says why. A warning, as before: a library asking through
                // this door -- cuDNN sizing a workspace -- takes "no" for an
                // answer and tries a smaller plan.)
                const auto st = a->space_stats();
                spdlog::warn("[execution-plan] dev={} raw_alloc {} MiB refused after reclaim ({}): budget={} MiB "
                             "committed={} MiB (idle {} MiB) external={} MiB", dev, nbytes >> 20,
                             VmmSpace::last_refusal_cause(), st.budget >> 20, st.committed >> 20,
                             st.committed_idle >> 20, st.external >> 20);
            } else {
                spdlog::warn("[fb-alloc] dev={} raw_alloc {} MiB refused ({})",
                             dev, nbytes >> 20, static_cast<int>(out.fail));
            }
            return nullptr;
        }
    }
    void* p = fallback_->raw_alloc_with_stream(nbytes, stream);
    Tracer::instance().on_alloc(dev, current_lane(), LifetimeScope::current(),
                                reinterpret_cast<std::uintptr_t>(p), nbytes);
    return p;
}

void FbCudaAllocator::raw_delete(void* ptr) {
    if (ptr == nullptr) return;
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    // Route by ADDRESS, like every free: current_device is routinely wrong
    // on the free path.
    if (Arena* a = instance().table_.owner(addr)) {
        Tracer::instance().on_free(a->device(), addr);
        a->deallocate(addr);
        return;
    }
    StockAllocation original;
    VmmSpace::CaptureSensitiveClaim resource_claim;
    {
        auto& ledger = stock_allocations();
        std::lock_guard<std::mutex> lk(ledger.mu);
        const auto it = ledger.live.find(ptr);
        if (it != ledger.live.end()) {
            if (!it->second.resources.empty() && !resource_claim) {
                it->second.pending_release = true;
                return;
            }
            original = std::move(it->second);
            ledger.live.erase(it);
        }
    }
    if (original.allocation.get() != nullptr) {
        if (original.traced) Tracer::instance().on_free(original.device, addr);
        original.allocation.clear(); // Outside the ledger lock, before stream ownership drops.
        original.resources.clear();
        settle_stock_pool_resources_();
        return;
    }
    Tracer::instance().on_free(current_device(), addr);
    if (fallback_ != nullptr) fallback_->raw_delete(ptr);
}

void FbCudaAllocator::copy_data(void* dest, const void* src, std::size_t count) const {
    if (fallback_ != nullptr) { fallback_->copy_data(dest, src, count); return; }
    C10_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyDeviceToDevice));
}

// ---------------------------------------------------------------------------
// Capacity
// ---------------------------------------------------------------------------

void FbCudaAllocator::cacheInfo(c10::DeviceIndex device, size_t* largestBlock) {
    // DELIBERATELY STATIC, and not band-scoped like max_contiguous_bytes().
    // cuDNN and cuBLAS use largestBlock to pick a PLAN, and plans are cached
    // keyed on the workspace size they were chosen for — feeding a live,
    // fluctuating figure here would thrash that cache and re-benchmark
    // algorithms as the card breathes, which is a step-time regression dressed
    // as honesty. The configured grant is a CEILING on what they will ask for,
    // and the honest answer to "can the band actually serve it" is delivered
    // where it belongs: raw_alloc_with_stream returns nullptr on refusal and
    // cuDNN reads that as plan-too-big, which is its documented contract.
    const int dev = static_cast<int>(device);
    if (dev < 0 || dev >= kMaxDevices) { if (largestBlock != nullptr) *largestBlock = 0; return; }   // its two siblings guard; this one indexed unchecked
    if (workspace_grant_[dev] != 0) {
        if (largestBlock != nullptr) *largestBlock = workspace_grant_[dev];
        Tracer::instance().note_workspace(dev, workspace_grant_[dev]);
        return;
    }
    if (fallback_ != nullptr) {
        fallback_->cacheInfo(device, largestBlock);
        if (largestBlock != nullptr) Tracer::instance().note_workspace(dev, *largestBlock);
        return;
    }
    if (largestBlock != nullptr) *largestBlock = 0;
}

std::pair<size_t, size_t> FbCudaAllocator::getMemoryInfo(c10::DeviceIndex device) {
    return tc::CUDAAllocator::getMemoryInfo(device);
}

double FbCudaAllocator::getMemoryFraction(c10::DeviceIndex device) {
    return fallback_ != nullptr ? fallback_->getMemoryFraction(device) : 1.0;
}
void FbCudaAllocator::setMemoryFraction(double fraction, c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->setMemoryFraction(fraction, device);
}
std::vector<tc::StreamSegmentSize>
FbCudaAllocator::getExpandableSegmentSizes(c10::DeviceIndex device) {
    return fallback_ != nullptr ? fallback_->getExpandableSegmentSizes(device)
                                : std::vector<tc::StreamSegmentSize>{};
}
void FbCudaAllocator::enable(bool value) {
    enabled_ = value;
    if (fallback_ != nullptr) fallback_->enable(value);
}
bool FbCudaAllocator::isEnabled() const {
    return fallback_ != nullptr ? fallback_->isEnabled() : enabled_;
}
void* FbCudaAllocator::getBaseAllocation(void* ptr, size_t* size) {
    if (Arena* a = table_.owner(reinterpret_cast<std::uintptr_t>(ptr))) {
        const auto span = a->allocation_span(reinterpret_cast<std::uintptr_t>(ptr));
        TORCH_CHECK(span.has_value(), "fb: no live arena allocation contains ", ptr);
        if (size != nullptr) *size = span->bytes;
        return span->ptr();
    }
    return fallback_ != nullptr ? fallback_->getBaseAllocation(ptr, size) : ptr;
}
bool FbCudaAllocator::initialized() {
    return fallback_ != nullptr ? fallback_->initialized() : false;
}
void FbCudaAllocator::init(int device_count) {
    if (fallback_ != nullptr) fallback_->init(device_count);
}
// emptyCache contract (2.9.f): on every carved arena, settle what events
// allow, reap tenantless slot spans, release pooled handles, decommit
// ref==0 unpinned granules. Quarantine and pins are honoured inside the
// space. The MemPool-id form releases that pool's tag first so its spans
// become trimmable, then sweeps.
void FbCudaAllocator::emptyCache(c10::MempoolId_t mempool_id) {
    settle_stock_allocations_();
    if (g_mode == AllocatorMode::Own) {
        for (int d = 0; d < kMaxDevices; ++d) {
            if (Arena* a = arena(d)) {
                a->empty_pool_cache(mempool_id);
                const auto tr = a->empty_cache();
                if (tr.pooled_released + tr.bytes_unmapped > 0)
                    spdlog::info("[fb-alloc] dev={} emptyCache: {} MiB of "
                                 "pooled handles released, {} granules "
                                 "({} MiB) decommitted",
                                 d, tr.pooled_released >> 20,
                                 tr.granules_unmapped, tr.bytes_unmapped >> 20);
            }
        }
    }
    request_stock_empty_(mempool_id);
    settle_stock_pool_resources_();
}

void FbCudaAllocator::emptyStockCache() {
    settle_stock_allocations_();
    request_stock_empty_({0, 0});
    settle_stock_pool_resources_();
}

void FbCudaAllocator::request_stock_empty_(c10::MempoolId_t id) {
    if (fallback_ == nullptr) return;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) {
        auto& requests = stock_cache_requests();
        std::lock_guard<std::mutex> lk(requests.mu);
        requests.pending.insert(id);
        return;
    }
    fallback_->emptyCache(id);
    settle_stock_empty_();
}

void FbCudaAllocator::settle_stock_empty_() noexcept {
    if (fallback_ == nullptr) return;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return;
    try {
        auto& requests = stock_cache_requests();
        for (;;) {
            decltype(requests.pending)::node_type request;
            {
                std::lock_guard<std::mutex> lk(requests.mu);
                if (requests.pending.empty()) break;
                request = requests.pending.extract(requests.pending.begin());
            }
            try { fallback_->emptyCache(request.value()); }
            catch (...) {
                std::lock_guard<std::mutex> lk(requests.mu);
                requests.pending.insert(std::move(request));
                return;
            }
        }
    } catch (...) {
        // Outstanding request nodes remain owned for a later admitted sweep.
    }
}

void FbCudaAllocator::recordStream(const c10::DataPtr& ptr, c10::Stream stream) {
    recordStream(ptr, c10::cuda::CUDAStream(stream));
}
void FbCudaAllocator::recordStream(const c10::DataPtr& ptr, c10::cuda::CUDAStream stream) {
    // ROUTE BY ADDRESS, exactly like the free path, and for the same reason:
    // this pointer may be ours or stock's, and stock cannot answer for a block
    // it never allocated.
    //
    // Forwarding everything to stock was the bug. torch calls recordStream to
    // say "another stream is using these bytes, do not reuse them until it is
    // done" -- and for an arena pointer stock had nothing to record it against,
    // so the instruction was dropped on the floor. Our free path then returned
    // the block to its band immediately and the next allocation landed on top of
    // an in-flight async H2D. Z-Image streams its DiT blocks that way and
    // sampled an all-NaN latent; the render was black and the HTTP status 200.
    if (ptr.get() != nullptr) {
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr.get());
        if (Arena* a = instance().table_.owner(addr)) {
            a->record_use(addr, stream.stream());
            return;
        }
    }
    if (fallback_ != nullptr) {
        auto& ledger = stock_allocations();
        std::lock_guard<std::mutex> lk(ledger.mu);
        const auto it = ledger.live.find(ptr.get());
        fallback_->recordStream(it == ledger.live.end() ? ptr : it->second.allocation,
                                stream);
    }
}
// getDeviceStats from the VMM ledger (section 4). The gpu.cpp watchdog
// arithmetic is rewritten against these same terms in the same commit:
// allocated = handed-out spans; reserved = committed + pool-held physical.
c10::CachingDeviceAllocator::DeviceStats
FbCudaAllocator::getDeviceStats(c10::DeviceIndex device) {
    const int dev = static_cast<int>(device);
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = instance().arena(dev)) {
            const auto st = a->space_stats();
            c10::CachingDeviceAllocator::DeviceStats ds{};
            using Sz = c10::CachingDeviceAllocator::StatType;
            const auto agg = static_cast<std::size_t>(Sz::AGGREGATE);
            ds.allocated_bytes[agg].current =
                static_cast<int64_t>(st.va_live);
            ds.allocated_bytes[agg].peak =
                static_cast<int64_t>(st.va_live_peak);
            ds.reserved_bytes[agg].current =
                static_cast<int64_t>(st.committed + st.pool_held);
            // reserved_peak, NOT committed_peak: `current` two lines up is
            // committed + pool_held, and committed_peak_ is the high-water of
            // committed ALONE, so this printed peak < current whenever the pool
            // was stocked — the steady state under the budget rung's 256 MiB
            // margin. A DeviceStats whose peak is below its own current is a
            // broken invariant for anything reading torch's stats.
            ds.reserved_bytes[agg].peak =
                static_cast<int64_t>(st.reserved_peak);
            ds.active_bytes[agg].current = static_cast<int64_t>(st.va_live);
            ds.active_bytes[agg].peak    = static_cast<int64_t>(st.va_live_peak);
            return ds;
        }
    }
    return fallback_ != nullptr ? fallback_->getDeviceStats(device)
                                : c10::CachingDeviceAllocator::DeviceStats{};
}
void FbCudaAllocator::resetAccumulatedStats(c10::DeviceIndex device) {
    if (fallback_ != nullptr) fallback_->resetAccumulatedStats(device);
}
void FbCudaAllocator::resetPeakStats(c10::DeviceIndex device) {
    if (Arena* a = instance().arena(static_cast<int>(device)))
        a->reset_space_peaks();
    if (fallback_ != nullptr) fallback_->resetPeakStats(device);
}

tc::SnapshotInfo FbCudaAllocator::snapshot(c10::MempoolId_t mempool_id,
                                           bool include_traces) {
    return fallback_ != nullptr ? fallback_->snapshot(mempool_id, include_traces)
                                : tc::SnapshotInfo{};
}

// ---------------------------------------------------------------------------
// Graph-capture pools
// ---------------------------------------------------------------------------

void FbCudaAllocator::beginAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t id,
                                          std::function<bool(cudaStream_t)> filter) {
    TORCH_CHECK(device >= 0 && device < kMaxDevices && id != c10::MempoolId_t{},
                "fb: invalid private pool routing scope");
    auto window = std::make_shared<PoolWindow>();
    window->id = id;
    window->owner = std::this_thread::get_id();
    window->filter = std::move(filter);
    Arena* a = g_mode == AllocatorMode::Own ? arena(device) : nullptr;
    if (a != nullptr) {
        TORCH_CHECK(a->create_pool(id), "fb: cannot acquire private pool reference");
    } else {
        TORCH_CHECK(fallback_ != nullptr, "fb: no allocator for private pool");
        fallback_->beginAllocateToPool(device, id, window->filter);
    }
    try {
        std::lock_guard<std::mutex> lk(g_pool_filter_mu);
        g_pool_filters[device].push_back(std::move(window));
        g_pool_window[device].fetch_add(1, std::memory_order_release);
    } catch (...) {
        if (a != nullptr) {
            (void)a->release_pool(id);
            a->empty_pool_cache(id);
        } else {
            fallback_->endAllocateToPool(device, id);
            fallback_->releasePool(device, id);
        }
        throw;
    }
}

void FbCudaAllocator::endAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t id) {
    TORCH_CHECK(device >= 0 && device < kMaxDevices, "fb: invalid pool device");
    TORCH_CHECK(close_pool_window(device, id), "fb: unmatched private pool routing end");
    if (!(g_mode == AllocatorMode::Own && arena(device) != nullptr) && fallback_ != nullptr)
        fallback_->endAllocateToPool(device, id);
    // Routing ends here. Its reference belongs to the graph/caller until
    // releasePool, and cached VAs remain owned by the private pool.
}

void FbCudaAllocator::markCaptureBegin(c10::DeviceIndex device) {
    TORCH_CHECK(device >= 0 && device < kMaxDevices, "fb: invalid capture device");
    // The session owns admission before LibTorch enters CUDA capture. This
    // callback only balances its nested allocator mark; it cannot wait or
    // independently start capture after native CUDA work has already begun.
    TORCH_CHECK(VmmSpace::capture_gate_owned(), "fb: capture requires session admission");
    capture_records.push_back(CaptureRecord{device, current_thread_pool(device), false, false});
    auto& record = capture_records.back();
    TORCH_CHECK(VmmSpace::try_capture_gate_enter(), "fb: lost owned capture admission");
    record.gate = true;
    if (fallback_ != nullptr) {
        fallback_->markCaptureBegin(device);
        record.stock = true;
    }
}

void FbCudaAllocator::markCaptureEnd(c10::DeviceIndex device) {
    auto it = std::find_if(capture_records.rbegin(), capture_records.rend(),
                          [device](const CaptureRecord& record) { return record.device == device; });
    TORCH_CHECK(it != capture_records.rend(), "fb: capture counter underflow");
    if (it->stock && fallback_ != nullptr) {
        fallback_->markCaptureEnd(device);
        it->stock = false;
    }
    if (it->gate) {
        VmmSpace::capture_gate_exit();
        it->gate = false;
    }
    capture_records.erase(std::next(it).base());
}

void FbCudaAllocator::releasePool(c10::DeviceIndex device, c10::MempoolId_t id) {
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = arena(device)) {
            TORCH_CHECK(a->release_pool(id), "fb: private pool reference underflow");
            return;
        }
    }
    if (fallback_ != nullptr) fallback_->releasePool(device, id);
}

int FbCudaAllocator::getPoolUseCount(c10::DeviceIndex device, c10::MempoolId_t id) {
    if (g_mode == AllocatorMode::Own)
        if (Arena* a = arena(device)) return a->pool_use_count(id);
    if (fallback_ == nullptr) return 0;
    auto& resources = stock_pool_resources();
    std::lock_guard<std::mutex> lk(resources.mu);
    const auto it = resources.owners.find({device, id});
    const int guard = it != resources.owners.end() && it->second.guarded ? 1 : 0;
    return std::max(0, fallback_->getPoolUseCount(device, id) - guard);
}

void FbCudaAllocator::createOrIncrefPool(c10::DeviceIndex device, c10::MempoolId_t id,
                                         std::shared_ptr<tc::CUDAAllocator> allocator) {
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = arena(device)) {
            TORCH_CHECK(!allocator, "fb: a private external allocator cannot own carved arena VA");
            TORCH_CHECK(a->create_pool(id), "fb: cannot acquire private pool reference");
            return;
        }
    }
    if (fallback_ != nullptr) fallback_->createOrIncrefPool(device, id, std::move(allocator));
}

void FbCudaAllocator::setUseOnOOM(c10::DeviceIndex device, c10::MempoolId_t id,
                                  bool use_on_oom) {
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = arena(device)) {
            TORCH_CHECK(a->configure_pool(id, use_on_oom), "fb: unknown private pool");
            return;
        }
    }
    if (fallback_ != nullptr) fallback_->setUseOnOOM(device, id, use_on_oom);
}

void FbCudaAllocator::setNoSplit(c10::DeviceIndex device, c10::MempoolId_t id) {
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = arena(device)) {
            TORCH_CHECK(a->configure_pool(id, std::nullopt, true), "fb: unknown private pool");
            return;
        }
    }
    if (fallback_ != nullptr) fallback_->setNoSplit(device, id);
}

bool FbCudaAllocator::checkPoolLiveAllocations(
    c10::DeviceIndex device, c10::MempoolId_t id,
    const std::unordered_set<void*>& expected) {
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = arena(device)) {
            std::set<std::uintptr_t> addresses;
            for (void* p : expected) addresses.insert(reinterpret_cast<std::uintptr_t>(p));
            return a->check_pool_live(id, addresses);
        }
    }
    return fallback_ != nullptr
        ? fallback_->checkPoolLiveAllocations(device, id, expected) : expected.empty();
}

void FbCudaAllocator::record_pool_use(c10::DeviceIndex device, c10::MempoolId_t id,
                                      cudaStream_t stream) {
    if (g_mode == AllocatorMode::Own)
        if (Arena* a = arena(device)) { a->record_pool_use(id, stream); return; }
    auto& resources = stock_pool_resources();
    std::lock_guard<std::mutex> lk(resources.mu);
    auto& pool = resources.owners.at({device, id});
    for (const auto& fence : pool.fences) if (fence.stream == stream) return;
    pool.fences.push_back(StockPoolResources::Fence{stream, nullptr});
}

void FbCudaAllocator::retain_pool_resource(c10::DeviceIndex device, c10::MempoolId_t id,
                                           std::shared_ptr<void> resource) {
    if (g_mode == AllocatorMode::Own) {
        if (Arena* a = arena(device)) {
            a->retain_pool_resource(id, std::move(resource));
            return;
        }
    }
    auto& state = stock_pool_resources();
    std::lock_guard<std::mutex> lk(state.mu);
    auto& pool = state.owners[{device, id}];
    pool.resources.push_back(std::move(resource));
    if (!pool.guarded) {
        TORCH_CHECK(fallback_ != nullptr, "fb: missing native allocator for pool resource");
        try {
            fallback_->createOrIncrefPool(device, id, nullptr);
            pool.guarded = true;
        } catch (...) {
            pool.resources.pop_back();
            if (pool.resources.empty()) state.owners.erase({device, id});
            throw;
        }
    }
}

void FbCudaAllocator::retain_allocation_resource(void* ptr, std::shared_ptr<void> resource) {
    if (ptr == nullptr) return;
    if (Arena* a = table_.owner(reinterpret_cast<std::uintptr_t>(ptr))) {
        a->retain_allocation_resource(reinterpret_cast<std::uintptr_t>(ptr), std::move(resource));
        return;
    }
    TORCH_CHECK(false, "fb: native allocation resource ownership requires its DataPtr");
}

void FbCudaAllocator::retain_allocation_resource(c10::DataPtr& ptr,
                                                std::shared_ptr<void> resource) {
    if (ptr.get() == nullptr) return;
    if (table_.owner(reinterpret_cast<std::uintptr_t>(ptr.get())) != nullptr) {
        retain_allocation_resource(ptr.get(), std::move(resource));
        return;
    }
    const auto device = ptr.device();
    void* const base = ptr.get();
    auto& ledger = stock_allocations();
    std::lock_guard<std::mutex> lk(ledger.mu);
    auto [it, inserted] = ledger.live.try_emplace(base);
    auto& allocation = it->second;
    try {
        if (std::find(allocation.resources.begin(), allocation.resources.end(), resource) ==
            allocation.resources.end()) allocation.resources.push_back(std::move(resource));
    } catch (...) {
        if (inserted) ledger.live.erase(it);
        throw;
    }
    if (inserted) {
        allocation.device = device.index();
        allocation.allocation = std::move(ptr);
        ptr = c10::DataPtr(base, base, &FbCudaAllocator::release, device);
    }
}

void FbCudaAllocator::settle_stock_allocations_() noexcept {
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return;
    try {
        auto& ledger = stock_allocations();
        for (;;) {
            decltype(ledger.live)::node_type retiring;
            {
                std::lock_guard<std::mutex> lk(ledger.mu);
                auto it = std::find_if(ledger.live.begin(), ledger.live.end(),
                    [](const auto& entry) { return entry.second.pending_release; });
                if (it == ledger.live.end()) break;
                retiring = ledger.live.extract(it);
            }
            auto& allocation = retiring.mapped();
            if (allocation.traced)
                Tracer::instance().on_free(allocation.device,
                    reinterpret_cast<std::uintptr_t>(allocation.allocation.get()));
            // The node and its stream resources die only after the original
            // native free has been admitted and can insert completion events.
            allocation.allocation.clear();
        }
    } catch (...) {
        // Leave unprocessed ownership records for the next non-capture settle.
    }
}

void FbCudaAllocator::settle_stock_pool_resources_() noexcept {
    if (fallback_ == nullptr) return;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return;
    try {
        auto& state = stock_pool_resources();
        std::lock_guard<std::mutex> lk(state.mu);
        const std::unordered_set<void*> empty;
        for (auto it = state.owners.begin(); it != state.owners.end();) {
            const auto& [device, id] = it->first;
            auto& pool = it->second;
            if (pool.poisoned ||
                fallback_->getPoolUseCount(device, id) != (pool.guarded ? 1 : 0) ||
                !fallback_->checkPoolLiveAllocations(device, id, empty)) {
                ++it;
                continue;
            }
            c10::cuda::CUDAGuard device_guard(device);
            bool ready = true;
            for (auto& fence : pool.fences) {
                if (fence.event == nullptr) {
                    if (cudaEventCreateWithFlags(&fence.event, cudaEventDisableTiming) != cudaSuccess ||
                        cudaEventRecord(fence.event, fence.stream) != cudaSuccess) {
                        (void)cudaGetLastError();
                        pool.poisoned = true;
                        ready = false;
                        break;
                    }
                }
                const auto status = cudaEventQuery(fence.event);
                if (status == cudaErrorNotReady) ready = false;
                else if (status != cudaSuccess) {
                    (void)cudaGetLastError();
                    pool.poisoned = true;
                    ready = false;
                    break;
                }
            }
            if (!ready) { ++it; continue; }
            // Only this guard prevents native OOM/cache sweeps from freeing
            // the pool while replay work on another stream is still queued.
            if (pool.guarded) {
                fallback_->releasePool(device, id);
                pool.guarded = false;
            }
            fallback_->emptyCache(id);
            for (const auto& fence : pool.fences)
                if (fence.event != nullptr) (void)cudaEventDestroy(fence.event);
            it = state.owners.erase(it);
        }
    } catch (...) {
        // Retain ownership until a later settle can prove native pool cleanup.
    }
}

void FbCudaAllocator::settle_after_capture() noexcept {
    if (VmmSpace::capture_gate_up()) return;
    settle_stock_allocations_();
    settle_stock_empty_();
    for (int device = 0; device < kMaxDevices; ++device)
        if (Arena* a = arena(device)) (void)a->settle_pending();
    settle_stock_pool_resources_();
}

bool FbCudaAllocator::close_capture_routing(c10::DeviceIndex device,
                                            c10::MempoolId_t id,
                                            bool native_scope_may_be_open) noexcept {
    if (device < 0 || device >= kMaxDevices) return false;
    try {
        const bool owns = g_mode == AllocatorMode::Own && arena(device) != nullptr;
        while (close_pool_window(device, id))
            if (!owns && fallback_ != nullptr) fallback_->endAllocateToPool(device, id);
        if (native_scope_may_be_open && g_mode == AllocatorMode::Off && fallback_ != nullptr) {
            try { fallback_->endAllocateToPool(device, id); }
            catch (const c10::Error& error) {
                if (std::string(error.what()).find("not currently recording to mempool_id") == std::string::npos)
                    return false;
            }
        }
        return true;
    } catch (...) { return false; }
}

bool FbCudaAllocator::close_capture_marks(c10::DeviceIndex device, c10::MempoolId_t id,
                                          bool native_capture_marked) noexcept {
    bool success = true;
    for (auto it = capture_records.begin(); it != capture_records.end();) {
        if (it->device != device || it->pool != id) { ++it; continue; }
        if (it->stock && fallback_ != nullptr) {
            try { fallback_->markCaptureEnd(device); }
            catch (...) { success = false; }
        }
        if (it->gate) VmmSpace::capture_gate_exit();
        it = capture_records.erase(it);
    }
    if (native_capture_marked && g_mode == AllocatorMode::Off && fallback_ != nullptr) {
        try { fallback_->markCaptureEnd(device); }
        catch (...) { success = false; }
    }
    return success;
}

bool FbCudaAllocator::abort_capture(c10::DeviceIndex device, c10::MempoolId_t id,
                                    int retained_references,
                                    bool native_capture_marked) noexcept {
    if (device < 0 || device >= kMaxDevices || id == c10::MempoolId_t{}) return false;
    const bool routing_closed = close_capture_routing(device, id);
    const bool marks_closed = close_capture_marks(device, id, native_capture_marked);
    if (!routing_closed || !marks_closed) return false;
    try {
        const bool owns = g_mode == AllocatorMode::Own && arena(device) != nullptr;
        const int keep = std::max(retained_references, 0);
        auto count = getPoolUseCount(device, id);
        while (count > keep) {
            releasePool(device, id);
            const auto next = getPoolUseCount(device, id);
            if (next >= count) return false;
            count = next;
        }
        if (owns) arena(device)->empty_pool_cache(id);
        else request_stock_empty_(id);
        return true;
    } catch (...) { return false; }
}

// ---------------------------------------------------------------------------
// IPC — the only slots that legitimately refuse. A burrow owns its cards
// outright and never shares VRAM across processes.
// ---------------------------------------------------------------------------

tc::ShareableHandle FbCudaAllocator::shareIpcHandle(void* ptr) {
    if (fallback_ != nullptr) return fallback_->shareIpcHandle(ptr);
    TORCH_CHECK(false, "fb: VRAM is not shared across processes");
}
std::shared_ptr<void> FbCudaAllocator::getIpcDevPtr(std::string handle) {
    if (fallback_ != nullptr) return fallback_->getIpcDevPtr(std::move(handle));
    TORCH_CHECK(false, "fb: VRAM is not shared across processes");
}

// ---------------------------------------------------------------------------
// History / observers
// ---------------------------------------------------------------------------

bool FbCudaAllocator::isHistoryEnabled() {
    return fallback_ != nullptr ? fallback_->isHistoryEnabled() : false;
}
std::shared_ptr<c10::GatheredContext>
FbCudaAllocator::getContextForPointer(const void* ptr) {
    return fallback_ != nullptr ? fallback_->getContextForPointer(ptr) : nullptr;
}
void FbCudaAllocator::recordHistory(bool enabled, tc::CreateContextFn recorder,
                                    size_t max_entries, tc::RecordContext when,
                                    bool clearHistory,
                                    const std::vector<std::string>& skip_actions) {
    if (fallback_ != nullptr)
        fallback_->recordHistory(enabled, recorder, max_entries, when, clearHistory,
                                 skip_actions);
}
void FbCudaAllocator::recordAnnotation(
    const std::vector<std::pair<std::string, std::string>>& md) {
    if (fallback_ != nullptr) fallback_->recordAnnotation(md);
}
void FbCudaAllocator::pushCompileContext(std::string& md) {
    if (fallback_ != nullptr) fallback_->pushCompileContext(md);
}
void FbCudaAllocator::popCompileContext() {
    if (fallback_ != nullptr) fallback_->popCompileContext();
}
void FbCudaAllocator::setUserMetadata(const std::string& metadata) {
    if (fallback_ != nullptr) fallback_->setUserMetadata(metadata);
}
std::string FbCudaAllocator::getUserMetadata() {
    return fallback_ != nullptr ? fallback_->getUserMetadata() : std::string{};
}
void FbCudaAllocator::attachOutOfMemoryObserver(tc::OutOfMemoryObserver observer) {
    // Kept locally so ARENA-thrown OOMs fire it (2.5.e), and forwarded so
    // stock-thrown OOMs on uncarved devices do too.
    fb_note_oom_observer(observer);
    if (fallback_ != nullptr) fallback_->attachOutOfMemoryObserver(std::move(observer));
}
void FbCudaAllocator::attachOomRejectionObserver(tc::OomRejectionObserver observer) {
    if (fallback_ != nullptr) fallback_->attachOomRejectionObserver(std::move(observer));
}
void FbCudaAllocator::attachAllocatorTraceTracker(tc::AllocatorTraceTracker tracker) {
    if (fallback_ != nullptr) fallback_->attachAllocatorTraceTracker(std::move(tracker));
}

// ---------------------------------------------------------------------------
// Copies / peer / checkpoint
// ---------------------------------------------------------------------------

void FbCudaAllocator::enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex to) {
    if (fallback_ != nullptr) fallback_->enablePeerAccess(dev, to);
}
cudaError_t FbCudaAllocator::memcpyAsync(void* dst, int dstDevice, const void* src,
                                         int srcDevice, size_t count, cudaStream_t stream,
                                         bool /*p2p_enabled*/) {
    // The stock allocator cannot identify our VMM allocations. Without peer
    // access it assumes cudaMalloc backing and chooses an invalid cross-device
    // primitive. The explicit peer copy supports both kinds of allocation.
    if (srcDevice != dstDevice)
        return cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream);
    return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}

std::shared_ptr<tc::AllocatorState>
FbCudaAllocator::getCheckpointState(c10::DeviceIndex device, c10::MempoolId_t id) {
    return fallback_ != nullptr ? fallback_->getCheckpointState(device, id) : nullptr;
}
tc::CheckpointDelta
FbCudaAllocator::setCheckpointPoolState(c10::DeviceIndex device,
                                        std::shared_ptr<tc::AllocatorState> pps) {
    return fallback_ != nullptr ? fallback_->setCheckpointPoolState(device, std::move(pps))
                                : tc::CheckpointDelta{};
}

c10::DataPtr FbCudaAllocator::allocateWithAddress(size_t size, void* addr) {
    // No caller in this stack reaches here today (acceptance case 4 carries
    // a reachability probe under the tagger workload to keep that claim
    // honest). Refusing loudly beats shipping an untested native-VMM claim
    // path; if the probe ever fires, implement the exact-VA claim then.
    if (g_mode == AllocatorMode::Own && arena(current_device()) != nullptr) {
        spdlog::error("[fb-alloc] allocateWithAddress({} MiB @ {}) reached a "
                      "carved device — unimplemented under VMM, see case 4",
                      size >> 20, addr);
        TORCH_CHECK(false, "fb: allocateWithAddress is not supported on a "
                           "VMM-carved device");
    }
    if (fallback_ != nullptr) return fallback_->allocateWithAddress(size, addr);
    TORCH_CHECK(false, "fb: allocateWithAddress with no fallback");
}

// carve_all under the budget model (WORKING_PLAN 2.2). Per card:
//   B = device_total - boot_measured_context - fence_floor
// with boot_measured_context = (total - free) at this instant, re-measured
// fresh every start after torch/context warmup — NEVER persisted, nothing
// ratchets. The band arithmetic, the four persisted hint kinds, the 3%/512
// cushions and the cudaMalloc retry are all deleted with the carve they
// sized. auto_reserve carries the INI fence floor (main.cpp fills it;
// kDriverFenceFloor is the compiled default).
std::vector<CarveOutcome> FbCudaAllocator::carve_all(
    const Arena::CarveRequest& per_device, const std::vector<int>& devices)
{
    std::vector<CarveOutcome> out;
    FbCudaAllocator& self = instance();

    // Hires-floor verdict, collected per card and judged once at the end (the
    // check itself is at the carve below).
    struct HiresShort {
        int         dev;
        std::size_t total;
        std::size_t budget;
        std::size_t ctx;
        std::size_t fence;
    };
    std::vector<HiresShort> hires_short;
    bool hires_ok = false;

    for (const int dev : devices) {
        CarveOutcome oc;
        oc.device = dev;
        if (dev < 0 || dev >= kMaxDevices) {
            oc.detail = "device index out of range";
            out.push_back(oc);
            continue;
        }
        // One process per card (hold_card): a tool that carves takes the card here, before its first context
        // on it; the daemon took it at startup.
        try {
            foxburrow::hold_card(dev);
        } catch (const std::exception& e) {
            oc.detail = e.what();
            spdlog::error("[fb-carve] dev={} {}", dev, oc.detail);
            out.push_back(oc);
            continue;
        }

        std::size_t fr = 0, tot = 0;
        {
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
                fr = 0; cudaGetLastError();
            }
        }
        if (tot == 0) {
            oc.detail = "cudaMemGetInfo failed";
            spdlog::error("[fb-carve] dev={} {}", dev, oc.detail);
            out.push_back(oc);
            continue;
        }

        const std::size_t measured_ctx = tot - fr;   // boot context, measured
        const std::size_t fence_floor =
            std::max<std::size_t>(per_device.auto_reserve, kDriverFenceFloor);
        // THE RESERVE IS AGAINST THE WHOLE CARD, not against what happens to be free
        // (owner ruling 2026-09-03). What must stay outside the arena is the boot context,
        // stock, NVENC — and ANY OTHER PROCESS sharing this GPU. Measured against `fr` the
        // reserve floated with whoever booted first: on carbohydrate, where Plex and ardensrv
        // hold ~3.6 GiB, asking to leave 7424 MiB free left the arena 802 MiB instead of the
        // intended 4.4 GiB, and the tagger could not load its own 48 MiB. Against `tot` an
        // operator can say "leave 6 GiB of this card alone" and have it mean that, whatever
        // else is resident. Still capped by `fr`: we cannot carve bytes someone else holds.
        std::size_t budget = tot > fence_floor ? tot - fence_floor : 0;
        if (budget > fr) budget = fr;
        // An explicit capacity is an OPERATOR CEILING, not a target: the
        // scratch-only mode (fb_arena_weights=off) must leave stock most of
        // the card, and an explicit fb_arena_mib keeps meaning what it says.
        if (per_device.capacity > 0 && per_device.capacity < budget)
            budget = per_device.capacity;
        budget &= ~((std::size_t(2) << 20) - 1);   // granule-round down

        Arena::CarveRequest req = per_device;
        if (auto it = req.lanes_by_device.find(dev); it != req.lanes_by_device.end())
            req.lanes = std::max<std::uint32_t>(1, it->second);
        req.capacity = budget;

        spdlog::info("[fb-carve] dev={} budget: total {} MiB - reserve {} MiB "
                     "=> B = {} MiB (free {} MiB, of which {} MiB is already held by the "
                     "boot context and any other process on this GPU)",
                     dev, tot >> 20, fence_floor >> 20, budget >> 20,
                     fr >> 20, measured_ctx >> 20);

        // Boot check (2.2.d): a 12 GB card MUST clear the max-dims hires
        // single-stage cost with margin, or it refuses structurally and
        // VISIBLY here rather than as a 41-minute queue later.
        // kHiresFloor now lives in cuda_arena.hpp so the runtime check in the
        // watchdog uses the same number as this boot check.
        // WHETHER THIS IS A FAULT DEPENDS ON THE OTHER CARDS, so the verdict
        // is deferred to after the loop. Per-card it said "this card will
        // refuse hires jobs AT ADMISSION" at ERROR, every boot, forever --
        // true of the card and misleading about the burrow, which routes
        // hires to whichever card can take it. On lactose that is an 8 GiB
        // 4060 Ti sitting beside a 5080 with 15,402 MiB: hires has always run
        // on the 5080, nothing was ever wrong, and the line inflated the error
        // count on every audit of the host. A small card next to a large one
        // is an ordinary mixed burrow, not a misconfiguration.
        if (per_device.hires_devices && !per_device.hires_devices->count(dev)) {
            // Policy forbids hires on this card; its size is not a verdict.
        } else if (budget < kHiresFloor) {
            hires_short.push_back({dev, tot, budget, measured_ctx, fence_floor});
        } else {
            hires_ok = true;
        }

        auto rep = self.arenas_[dev].carve(req, Span{0, budget});
        if (!rep.ok) {
            oc.detail = rep.error;
            spdlog::error("[fb-carve] dev={} failed: {}", dev, rep.error);
            out.push_back(oc);
            continue;
        }

        // Tagger pool-span pre-commit (Phase 3 list): commit the pool's
        // bytes NOW and release them — lazy decommit leaves the granules
        // MAPPED, so the capture-window allocations that must not trigger
        // cuMem calls are served from already-mapped space.
        if (per_device.tagger_devices.count(dev)) {
            const std::size_t pool_need =
                std::max<std::size_t>(req.pool_reserve, 640ull << 20);
            auto& a = self.arenas_[dev];
            auto warm = a.allocate(pool_need, Lifetime::Pool, 0);
            if (warm.fail == VmmSpace::Fail::ok) {
                (void)a.deallocate(warm.span->base);
                spdlog::info("[fb-carve] dev={} tagger pool pre-commit: {} "
                             "MiB mapped ahead of graph capture",
                             dev, pool_need >> 20);
            } else {
                spdlog::warn("[fb-carve] dev={} tagger pool pre-commit "
                             "FAILED ({} MiB) — first capture may refuse",
                             dev, pool_need >> 20);
            }
        }

        oc.ok     = true;
        oc.detail = self.arenas_[dev].describe();
        spdlog::info("[fb-carve] {}", oc.detail);
        out.push_back(oc);
    }

    // THE HIRES VERDICT, now that every card's budget is known.
    //
    // The owner's rule is that a 12 GB card must clear max-dims hires, and it
    // still fails loudly here when it does not. What changed is the scope: a
    // shortfall matters when the BURROW cannot serve hires at all. If any card
    // cleared the floor, hires routes there and a smaller sibling falling
    // short is normal — said once, at info, instead of an error per boot.
    if (!hires_short.empty()) {
        for (const auto& h : hires_short) {
            const bool fatal = !hires_ok;
            // A card too small to EVER hold the floor is a hardware fact, not
            // a carve that came out wrong: an 8 GiB card cannot reach 10.3
            // GiB however the reserve is set, so naming the arithmetic would
            // invite tuning that cannot help.
            const bool impossible = h.total < kHiresFloor;
            if (fatal) {
                spdlog::error("[fb-carve] dev={} BUDGET UNDER THE HIRES FLOOR: "
                              "B={} MiB < {} MiB needed for max-dims hires, and "
                              "NO card on this burrow clears it — hires jobs will "
                              "be refused AT ADMISSION. Arithmetic: total {} - "
                              "ctx {} - fence {}.",
                              h.dev, h.budget >> 20, kHiresFloor >> 20,
                              h.total >> 20, h.ctx >> 20, h.fence >> 20);
            } else if (impossible) {
                spdlog::info("[fb-carve] dev={} is too small for max-dims hires "
                             "({} MiB total, floor {} MiB) — expected on a mixed "
                             "burrow; hires runs on the cards that clear it.",
                             h.dev, h.total >> 20, kHiresFloor >> 20);
            } else {
                // Big enough in principle but carved short: worth a warning,
                // because here the reserve or a co-tenant process IS the
                // reason and an operator can act on it.
                spdlog::warn("[fb-carve] dev={} carved under the hires floor: "
                             "B={} MiB < {} MiB, though the card has {} MiB. "
                             "Arithmetic: total {} - ctx {} - fence {}. Other "
                             "cards clear the floor, so hires still runs here.",
                             h.dev, h.budget >> 20, kHiresFloor >> 20,
                             h.total >> 20, h.total >> 20, h.ctx >> 20,
                             h.fence >> 20);
            }
        }
    }

    // Freeze the address table once, after every carve, so the free path is
    // a lock-free binary search from here on.
    Arena* ptrs[kMaxDevices];
    for (int i = 0; i < kMaxDevices; ++i) ptrs[i] = &self.arenas_[i];
    self.table_.freeze(ptrs, kMaxDevices);
    return out;
}

std::string FbCudaAllocator::name() { return "foxburrow"; }

}  // namespace fb
