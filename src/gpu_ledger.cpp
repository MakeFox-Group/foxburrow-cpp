#include "foxburrow/eviction_planner.hpp"
#include "foxburrow/gpu_ledger.hpp"

#include "foxburrow/honest_floor.hpp"   // §R-AG poll-generation settle-window

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/stage_bus.hpp"     // ComponentLoadScope — times + charges out EVICT
#include "foxburrow/stage_kind.hpp"    // StageKind::EVICT

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>
#include <unistd.h>        // getpid — "is this allocation ours?"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace foxburrow {

namespace {

// Eviction scoring. The score answers "how valuable is it that this entry
// STAYS resident?" — eviction takes the LOWEST score first.
//
//   score = recency_factor × frequency_factor × reload_cost_factor
//
// All three factors are positive contributions to "keep me":
//
//   recency_factor   = exp(-idle_seconds / kRecencyHalfLifeSec)
//                      → fresh entries score high; idle entries decay.
//   frequency_factor = log1p(decayed_access_count)
//                      → diminishing-returns "popular" lift.
//   reload_cost_factor = max(1, bytes / kReloadCostNorm)
//                      → bigger entries are more expensive to reload, so
//                        score higher (we'd rather evict something cheap).
//
// Multiplicative composition makes a 5 GiB UNet that was used 10 s ago
// strictly more valuable than a 256 MiB CLIP-L that was used a minute ago
// — the eviction picks the small, idle CLIP-L first. The earlier
// divisive formula had this inverted.
constexpr double kRecencyHalfLifeSec = 60.0;
constexpr double kReloadCostNorm     = 64.0 * 1024 * 1024;

double recency_factor(std::chrono::steady_clock::time_point last_used,
                      std::chrono::steady_clock::time_point now)
{
    const auto idle = std::chrono::duration<double>(now - last_used).count();
    if (idle <= 0.0) return 1.0;
    return std::exp(-idle / kRecencyHalfLifeSec);
}

double frequency_factor(std::uint64_t access_count) {
    return std::log1p(static_cast<double>(access_count));
}

double reload_cost_factor(std::size_t bytes) {
    const double ratio = static_cast<double>(bytes) / kReloadCostNorm;
    return std::max(1.0, ratio);
}

double score_entry(const GpuLedger::Entry& e,
                   std::uint64_t access_count,
                   std::chrono::steady_clock::time_point now)
{
    // evict_priority (≤1) shortens the effective lifetime: it scales the
    // whole keep-score down so a low-priority entry (LoRA) loses to a
    // normal entry of equal recency/frequency/bytes and is evicted first
    // (EXPECTATIONS §3). Default 1.0 leaves all existing entries unchanged.
    return e.evict_priority
         * recency_factor(e.last_used, now)
         * frequency_factor(access_count)
         * reload_cost_factor(e.bytes);
}

// Live bytes (allocated_bytes) the caching allocator has handed to tensors on
// this device. Unlike pool (reserved_bytes), this drops IMMEDIATELY when a
// tensor's last reference is released — no emptyCache required. The
// verified-freed eviction loop uses the `live` delta to credit a victim's
// ACTUAL logical release: a stale-holder unload that frees nothing shows a
// zero delta and the loop moves on, so eviction self-heals reference leaks
// instead of trusting declared Entry.bytes.
std::size_t device_live_bytes(torch::Device dev) {
    if (!dev.is_cuda()) return 0;
    try {
        auto s = c10::cuda::CUDACachingAllocator::getDeviceStats(dev.index());
        return static_cast<std::size_t>(s.allocated_bytes[0].current);
    } catch (...) { return 0; }
}

// Combined pool+live read from ONE getDeviceStats call.
//   pool = reserved_bytes: the physical pool footprint the caching allocator
//          currently holds from the driver — the REAL bytes any new allocation
//          must coexist with (the Honest-Ledger admission denominator; includes
//          registered components, cuBLAS/cuDNN workspace, cross-stage
//          intermediates, even a leaked module's storage).
//   live = allocated_bytes: bytes handed to live tensors; drops IMMEDIATELY on a
//          tensor's last-ref release (no emptyCache required).
// These two are almost always needed together (available_bytes,
// cached_available_bytes, the admission/aux reclaim steps), and getDeviceStats is
// a non-trivial per-process aggregate walk — calling it twice for the same struct
// is pure waste. Byte-identical to two separate calls (same struct, two fields),
// only cheaper and atomic (both fields come from one snapshot, so a concurrent
// alloc can't slip between the pool and live reads). getDeviceStats is per-process
// exact and index-parameterised (no current-device requirement).
struct PoolLive { std::size_t pool = 0; std::size_t live = 0; };
PoolLive device_pool_live_bytes(torch::Device dev) {
    PoolLive pl;
    if (!dev.is_cuda()) return pl;
    try {
        auto s = c10::cuda::CUDACachingAllocator::getDeviceStats(dev.index());
        pl.pool = static_cast<std::size_t>(s.reserved_bytes[0].current);
        pl.live = static_cast<std::size_t>(s.allocated_bytes[0].current);
    } catch (...) { /* leave zero — callers fall back to the pool view */ }
    return pl;
}

// Driver-visible FREE bytes on this device via cudaMemGetInfo — the ONLY view
// that also sees the CUDA context, cuBLAS/cuDNN handle scratch, and foreign
// processes (all of which bypass the caching allocator and are invisible to
// getDeviceStats). Per-device under CUDAGuard; ~10-30 µs. Returns 0 on failure,
// which callers treat as "no physical info" and fall back to the pool view.
std::size_t device_free_phys(torch::Device dev) {
    if (!dev.is_cuda()) return 0;
    try {
        c10::cuda::CUDAGuard guard(dev);
        std::size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0;
        return f;
    } catch (...) { return 0; }
}

// device_foreign_bytes() DELETED along with the re-anchor path that was its only
// caller. It attributed VRAM per-process via NVML, which does not exist on
// Windows and is unreliable generally, and nothing needs the attribution any
// more: available_bytes() charges ALL off-pool bytes without caring whose they
// are, which is both simpler and correct for the case that actually mattered
// (a co-tenant arriving or departing).

}  // namespace

// ---------------------------------------------------------------------------
// GpuLedger
// ---------------------------------------------------------------------------

GpuLedger::GpuLedger(torch::Device device)
    : device_(device), peaks_(device) {}

namespace {
EventBus*  g_vram_event_bus = nullptr;
std::mutex g_vram_event_bus_mu;

// Proactive-defrag knob. When the caching allocator's inactive-split ratio at a
// job boundary reaches this, return the fragmented cache to the driver so the
// NEXT job starts unfragmented. 0 disables. See set_defrag_fragmentation_threshold.
std::atomic<double> g_defrag_frag_threshold{0.6};

// Fragmentation teardown-escalation knobs (sample_fragmentation / the GpuRunner
// defrag controller). Master enable; the absolute "worthwhile inactive" floor
// (C2, promoted from a hard-coded 512<<20); and the per-card anti-thrash minimum
// interval between full teardowns. All runtime-settable (INI + /admin/reload_config).
std::atomic<bool>        g_frag_enabled{true};
std::atomic<std::size_t> g_frag_min_inactive{std::size_t{512} << 20};
std::atomic<double>      g_frag_min_teardown_interval_s{90.0};
// C3: escalate when trapped free reaches this FRACTION OF THE CARD, regardless
// of the inactive/reserved ratio. See sample_fragmentation for why the ratio
// alone let a 14 GiB trap sit under the gate at 0.57. 0 disables C3.
std::atomic<double>      g_frag_card_fraction{0.30};

// STEP-1 self-reclaim gate (admission ladder). Skip emptyCache when reclaimable
// cached-free is below this. Default 64 MiB; overridden from [defaults]
// vram_emptycache_min_reclaim_mib. See set_vram_emptycache_min_reclaim.
std::atomic<std::size_t> g_emptycache_min_reclaim{std::size_t{64} << 20};

// Z-Image DiT block-prefetcher headroom (block_prefetcher.cpp, a separate TU,
// reads this via the vram_prefetch_reserve_bytes() getter — the anon-ns atom is
// not visible cross-TU). Default 512 MiB; from [defaults] vram_prefetch_reserve_mib.
std::atomic<std::size_t> g_prefetch_reserve_bytes{std::size_t{512} << 20};

// Admission policy (set once at startup from [defaults]; see set_vram_admission_flags).
std::atomic<bool>     g_admission_reject{true};
std::atomic<bool>     g_admission_defer{true};
std::atomic<unsigned> g_max_defers{3u};
std::atomic<bool>     g_admission_physical{true};   // false = legacy reuse rollback
}  // namespace

void set_vram_event_bus(EventBus* bus) {
    std::lock_guard lk(g_vram_event_bus_mu);
    g_vram_event_bus = bus;
}

void set_defrag_fragmentation_threshold(double t) {
    g_defrag_frag_threshold.store(t, std::memory_order_relaxed);
}

void set_frag_enabled(bool on) {
    g_frag_enabled.store(on, std::memory_order_relaxed);
}

void set_frag_min_inactive_bytes(std::size_t bytes) {
    g_frag_min_inactive.store(bytes, std::memory_order_relaxed);
}

void set_frag_min_teardown_interval_s(double seconds) {
    g_frag_min_teardown_interval_s.store(seconds, std::memory_order_relaxed);
}

// (frag_ratio_threshold REMOVED — declared and defined, zero call sites.)

void set_vram_emptycache_min_reclaim(std::size_t bytes) {
    g_emptycache_min_reclaim.store(bytes, std::memory_order_relaxed);
}

void set_vram_prefetch_reserve_bytes(std::size_t bytes) {
    g_prefetch_reserve_bytes.store(bytes, std::memory_order_relaxed);
}

std::size_t vram_prefetch_reserve_bytes() {
    return g_prefetch_reserve_bytes.load(std::memory_order_relaxed);
}

void set_vram_admission_flags(bool reject, bool defer, unsigned max_defers, bool physical) {
    g_admission_reject.store(reject, std::memory_order_relaxed);
    g_admission_defer.store(defer, std::memory_order_relaxed);
    g_max_defers.store(max_defers, std::memory_order_relaxed);
    g_admission_physical.store(physical, std::memory_order_relaxed);
}

void apply_residency_policy(const ResidencyPolicy& p, bool runtime_safe_only) {
    // Runtime-safe group: the fragmentation teardown-escalation knobs. These
    // are read per job boundary, so changing them under load is well-defined.
    set_defrag_fragmentation_threshold(p.defrag_fragmentation_threshold);
    set_frag_enabled(p.frag_enabled);
    set_frag_min_inactive_bytes(p.frag_min_inactive_bytes);
    set_frag_min_teardown_interval_s(p.frag_min_teardown_interval_s);
    if (runtime_safe_only) return;

    // Startup-only group. The admission mode in particular decides whether the
    // Honest-Floor gate is armed at all; flipping it mid-flight would leave
    // in-flight reservations accounted under one policy and released under
    // another.
    set_vram_emptycache_min_reclaim(p.emptycache_min_reclaim_bytes);
    set_vram_prefetch_reserve_bytes(p.prefetch_reserve_bytes);
    set_vram_admission_flags(p.admission_reject, p.admission_defer,
                             p.admission_max_defers, p.admission_physical);
}

GpuLedger::Token GpuLedger::register_entry(Entry e) {
    const auto now = std::chrono::steady_clock::now();
    if (e.loaded_at.time_since_epoch().count() == 0) e.loaded_at = now;
    if (e.last_used.time_since_epoch().count() == 0) e.last_used = now;
    // The act of loading IS the first access — without this seed, brand-new
    // entries have access_count=0 → frequency_factor = log1p(0) = 0 → score
    // collapses to 0, making them immediately top-of-evict-list.
    if (e.access_count == 0) e.access_count = 1;

    Token tok = next_token_.fetch_add(1, std::memory_order_relaxed);
    e.token = tok;

    // Everything the log line and the event need, copied out so both can run
    // with mu_ RELEASED. The lock used to be function-scoped, so the spdlog
    // write, the g_vram_event_bus_mu acquisition and the publish — which runs
    // arbitrary subscriber callbacks — all executed while holding the registry's
    // exclusive lock, exactly what the comment below says it avoids. Every
    // available_bytes()/snapshot() reader blocked behind a subscriber, and any
    // subscriber that reached back into this ledger would self-deadlock.
    std::string fam, sub, lab;
    std::size_t bytes = 0, resident_now = 0;
    bool pinned = false;
    {
        std::unique_lock lk(mu_);
        InternalEntry ie;
        ie.e = std::move(e);
        // Seed the refcount from the caller's initial pinned flag so a pre-pinned
        // entry needs exactly one matching unpin, not zero.
        ie.pin_count = ie.e.pinned ? 1 : 0;
        resident_bytes_ += ie.e.bytes;
        fam = ie.e.family; sub = ie.e.subkind; lab = ie.e.label;
        bytes = ie.e.bytes; pinned = ie.e.pinned;
        entries_.emplace(tok, std::move(ie));
        resident_now = resident_bytes_;
    }
    spdlog::info("[{}] vram-registry: + {}:{} '{}' ({:.1f} MiB) — resident now {:.1f} MiB",
                 device_.str(), fam, sub, lab,
                 bytes / (1024.0 * 1024.0),
                 resident_now / (1024.0 * 1024.0));
    // ARCHITECTURE.md §1.9: ModelLoaded → scheduler residency bonus +
    // bot's models_available view. Snapshot the bus pointer under its
    // mu and publish OUTSIDE the registry's lock to avoid subscriber
    // call-backs while we still hold mu_.
    EventBus* bus = nullptr;
    {
        std::lock_guard lk2(g_vram_event_bus_mu);
        bus = g_vram_event_bus;
    }
    if (bus) {
        bus->publish(ModelLoaded{
            device_.is_cuda() ? device_.index() : -1,
            fam, sub, lab, bytes, pinned});
    }
    return tok;
}

bool GpuLedger::set_bytes(Token t, std::size_t bytes) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return false;
    const std::size_t old = it->second.e.bytes;
    if (old == bytes) return true;
    // resident_bytes_ is unsigned; adjust by the signed delta in two steps.
    if (bytes > old) resident_bytes_ += (bytes - old);
    else             resident_bytes_ -= (old - bytes);
    it->second.e.bytes = bytes;
    spdlog::info("[{}] vram-registry: ~ {}:{} '{}' ({:.1f} -> {:.1f} MiB) — "
                 "resident now {:.1f} MiB",
                 device_.str(), it->second.e.family, it->second.e.subkind,
                 it->second.e.label, old / (1024.0 * 1024.0),
                 bytes / (1024.0 * 1024.0),
                 resident_bytes_ / (1024.0 * 1024.0));
    return true;
}

void GpuLedger::touch(Token t) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return;
    it->second.e.last_used = std::chrono::steady_clock::now();
    ++it->second.e.access_count;
}

void GpuLedger::pin(Token t, bool pinned) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return;
    if (pinned) {
        ++it->second.pin_count;
    } else if (it->second.pin_count > 0) {
        --it->second.pin_count;
    }
    // Derived view — every existing reader of e.pinned keeps working.
    it->second.e.pinned = (it->second.pin_count > 0);
}

bool GpuLedger::is_pinned(Token t) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    return it != entries_.end() && it->second.e.pinned;
}

bool GpuLedger::is_resident(Token t) const {
    if (t == kInvalidToken) return false;
    std::shared_lock lk(mu_);
    return entries_.find(t) != entries_.end();
}

std::unordered_set<GpuLedger::Token> GpuLedger::pinned_tokens() const {
    std::unordered_set<Token> out;
    std::shared_lock lk(mu_);
    for (const auto& [tok, ie] : entries_)
        if (ie.e.pinned) out.insert(tok);
    return out;
}

void GpuLedger::forget(Token t) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return;
    resident_bytes_ -= std::min(resident_bytes_, it->second.e.bytes);
    entries_.erase(it);
}

std::size_t GpuLedger::unload(Token t, UnloadOutcome* outcome, bool respect_pins) {
    auto note = [&](UnloadOutcome o) { if (outcome) *outcome = o; };
    note(UnloadOutcome::Gone);
    std::function<bool()> hook;
    std::size_t freed = 0;
    std::string fam, sub, lab;
    {
        std::unique_lock lk(mu_);
        auto it = entries_.find(t);
        if (it == entries_.end()) return 0;
        // Single-shot guard: if another thread already claimed this entry for
        // unload and is running its hook outside the lock, do NOT invoke the
        // hook again (double-free of a single-owner module) or re-debit. Bail.
        if (it->second.unloading) { note(UnloadOutcome::InFlight); return 0; }
        // PIN RE-CHECK, under the lock, immediately before claiming.
        //
        // Every eviction path snapshots candidates (including their pinned flag)
        // under a SHARED lock and then unloads outside it — reserve_for,
        // recover_one_oom and hard_teardown all have that shape, and NONE of
        // them is safe on its own. reserve_aux takes admission_mu_ before its
        // reserve_for, but Gpu::evict_for is a public UNLOCKED wrapper that
        // reaches reserve_for straight from runner-thread stage code in the LTX,
        // Wan and Anima pipelines and the dispatcher; recover_one_oom and
        // hard_teardown likewise run from a peer lane with no admission lock. So
        // lane A can scan (seeing lane B's tokens unpinned), lane B can then
        // pass admission, pin, and start its forward, and A's unload loop
        // evicts B's now-pinned entry mid-forward — for the at-output LoRA
        // token that means its hook strips factors out from under a running
        // denoise. Checking here protects all three shapes by construction; they
        // all already tolerate a victim that frees nothing. Do NOT "optimise" by
        // caching the candidate scan across the unload loop — this re-check is
        // the only thing standing between that scan and a mid-forward eviction.
        //
        // Only for those callers. An OWNER releasing its own component passes
        // respect_pins=false: the terminal-OOM teardown runs while the failing
        // stage's own reservation still pins the UNet it is trying to free, so
        // an unconditional check made drop_all_pipelines a no-op in exactly the
        // situation it exists for.
        if (respect_pins && it->second.e.pinned) { note(UnloadOutcome::Pinned); return 0; }
        it->second.unloading = true;   // claim — released on decline, erased on free
        freed = it->second.e.bytes;
        hook  = it->second.e.unload;   // COPY — if the hook DECLINES (a still-shared
                                       // content-addressed module) we must leave the
                                       // entry + its hook intact and tracked.
        fam   = it->second.e.family;
        sub   = it->second.e.subkind;
        lab   = it->second.e.label;
        // Do NOT erase or debit yet — run the hook first to learn whether it actually
        // released the storage (#1/#2: erasing before the hook left a still-shared
        // module immortal + off-ledger).
    }
    // Hook runs OUTSIDE the lock so it can do heavy work (CUDA frees, empty_cache) +
    // take the owning cache's mutex without lock-order inversion against get()/register.
    // Returns true iff it physically freed; false iff a shared module declined.
    bool released;
    try {
        released = hook ? hook() : true;
    } catch (...) {
        // Hook threw — clear the single-shot claim so the entry stays EVICTABLE (a
        // later unload can retry and debit its bytes) instead of stranding
        // unloading=true forever, which made the entry permanently unevictable and
        // its bytes never debited (a slow VRAM leak that wedges admission). Rethrow.
        std::unique_lock lk(mu_);
        auto it = entries_.find(t);
        if (it != entries_.end()) it->second.unloading = false;
        throw;
    }
    if (!released) {
        // Shared module kept by another holder — entry stays tracked. Clear the
        // single-shot claim so a LATER unload (once the other holder releases)
        // can retry. Guarded re-lookup: the entry may have raced away.
        std::unique_lock lk(mu_);
        auto it = entries_.find(t);
        if (it != entries_.end()) it->second.unloading = false;
        note(UnloadOutcome::Declined);
        return 0;
    }

    // Freed: now debit resident_bytes_, log, erase the entry, and publish ModelEvicted.
    {
        std::unique_lock lk(mu_);
        auto it = entries_.find(t);
        if (it == entries_.end()) return 0;   // raced — already gone (outcome stays Gone)
        resident_bytes_ -= std::min(resident_bytes_, freed);
        spdlog::info("[{}] vram-registry: - {}:{} '{}' ({:.1f} MiB) — resident now {:.1f} MiB",
                     device_.str(), it->second.e.family, it->second.e.subkind,
                     it->second.e.label, freed / (1024.0 * 1024.0),
                     resident_bytes_ / (1024.0 * 1024.0));
        entries_.erase(it);
    }
    // ARCHITECTURE.md §1.9: ModelEvicted → scheduler reload-cost bookkeeping +
    // bot's residency view.
    EventBus* bus = nullptr;
    {
        std::lock_guard lk2(g_vram_event_bus_mu);
        bus = g_vram_event_bus;
    }
    if (bus) {
        bus->publish(ModelEvicted{
            device_.is_cuda() ? device_.index() : -1,
            std::move(fam), std::move(sub), std::move(lab), freed});
    }
    note(UnloadOutcome::Freed);
    return freed;
}

namespace {

// Per-entry view used by reserve_for + estimate_eviction. Carries the
// data needed for subset-sum selection + verbose logging.
// (EvictCand DELETED — it was eviction::Candidate with `token` spelled instead
//  of `id` and three fields missing. The plan says in terms: "A pure planner
//  already exists — eviction_planner.hpp. Do not build a second one." This file
//  had one anyway, and the twins were being kept in sync BY HAND: the surviving
//  copy's own comment reads "exactly as GpuLedger::pick_min_subset (the same
//  algorithm) has done since the 'freed 0.0 MiB' fix". A comment asserting
//  parity with another copy is the divergent-twin smell this rewrite deletes
//  everywhere else — ComponentModuleCache/DeviceModuleCache were the same shape.)
using EvictCand = eviction::Candidate;

// Reload-cost estimator (bytes -> ms). PCIe Gen3 ceiling + cached I/O
// (The local reload_cost_ms + its kReloadGbps/kReloadFixedMs constants and the
//  whole pick_min_subset subset-sum solver are DELETED. Both were byte-for-byte
//  re-implementations of eviction::estimate_reload_ms and
//  eviction::pick_min_byte_subset, down to the same 10 GB/s and 25 ms numbers
//  and the same "no subset reaches need -> return everything" best-effort branch
//  that the "freed 0.0 MiB while a STALE entry sat right there" fix added to
//  BOTH copies. Two constants that must agree, maintained in two files, is how
//  a fleet ends up pricing eviction differently depending on which caller asked.)

}  // anonymous namespace

GpuLedger::EvictionEstimate GpuLedger::estimate_eviction(
    std::size_t bytes_needed,
    const std::unordered_set<Token>& hard_active,
    const std::unordered_set<Token>& soft_active) const
{
    EvictionEstimate est;
    if (bytes_needed == 0) { est.sufficient = true; return est; }

    const auto now = std::chrono::steady_clock::now();
    std::vector<EvictCand> all;
    {
        std::shared_lock lk(mu_);
        all.reserve(entries_.size());
        for (const auto& [tok, ie] : entries_) {
            EvictCand c;
            c.id             = tok;
            c.score          = score_entry(ie.e, ie.e.access_count, now);
            c.bytes          = ie.e.bytes;
            c.reload_cost_ms = eviction::estimate_reload_ms(ie.e.bytes);
            c.label          = ie.e.family + ":" + ie.e.subkind + " '" + ie.e.label + "'";
            c.pinned         = ie.e.pinned;
            c.hard_active    = (hard_active.count(tok) > 0);
            c.soft_active    = (soft_active.count(tok) > 0) && !c.hard_active;
            // Shared-payload identity: entries backed by one payload free nothing
            // until the LAST of them goes. 0 = payload not computed, which the
            // planner treats as unique -- an unknown payload must never be
            // ASSUMED shared with anything.
            c.group_id       = ie.e.payload.valid()
                             ? (ie.e.payload.digest.hi ^ ie.e.payload.digest.lo) : 0;
            all.push_back(std::move(c));
        }
    }
    {   // holders per group, so the planner can order last-holder-last
        std::unordered_map<std::uint64_t, int> n;
        for (const auto& c : all) if (c.group_id) ++n[c.group_id];
        for (auto& c : all) if (c.group_id) c.holders = n[c.group_id];
    }
    // THE SHARED PLANNER. eviction::plan() does exactly what the two open-coded
    // phases here did -- phase 1 stale-only, phase 2 dipping into soft-active for
    // the residual -- including skipping pinned/hard_active and the best-effort
    // "nothing reaches need, so report everything" branch.
    const auto plan = eviction::plan(bytes_needed, all);
    est.bytes_freeable  = plan.total_freeable_bytes();
    est.reload_cost_ms  = plan.total_reload_ms();
    est.entries_evicted = static_cast<int>(plan.total_entries());
    est.sufficient      = plan.sufficient(bytes_needed);
    return est;
}

std::size_t GpuLedger::reserve_for(std::size_t bytes_needed,
                                      const std::unordered_set<Token>& hard_active,
                                      const std::unordered_set<Token>& soft_active,
                                      bool allow_soft)
{
    if (bytes_needed == 0) return 0;
    const auto now = std::chrono::steady_clock::now();

    std::vector<EvictCand> all;
    {
        std::shared_lock lk(mu_);
        all.reserve(entries_.size());
        for (const auto& [tok, ie] : entries_) {
            EvictCand c;
            c.id             = tok;
            c.score          = score_entry(ie.e, ie.e.access_count, now);
            c.bytes          = ie.e.bytes;
            c.reload_cost_ms = eviction::estimate_reload_ms(ie.e.bytes);
            c.label          = ie.e.family + ":" + ie.e.subkind + " '" + ie.e.label + "'";
            c.pinned         = ie.e.pinned;
            c.hard_active    = (hard_active.count(tok) > 0);
            c.soft_active    = (soft_active.count(tok) > 0) && !c.hard_active;
            // Shared-payload identity: entries backed by one payload free nothing
            // until the LAST of them goes. 0 = payload not computed, which the
            // planner treats as unique -- an unknown payload must never be
            // ASSUMED shared with anything.
            c.group_id       = ie.e.payload.valid()
                             ? (ie.e.payload.digest.hi ^ ie.e.payload.digest.lo) : 0;
            all.push_back(std::move(c));
        }
    }
    {   // holders per group, so the planner can order last-holder-last
        std::unordered_map<std::uint64_t, int> n;
        for (const auto& c : all) if (c.group_id) ++n[c.group_id];
        for (auto& c : all) if (c.group_id) c.holders = n[c.group_id];
    }

    // Verbose residency log: shows EVERY entry with its tier tag so the
    // operator can see exactly why each picked / wasn't picked.
    std::sort(all.begin(), all.end(),
              [](const EvictCand& a, const EvictCand& b) { return a.score < b.score; });
    if (!all.empty()) {
        spdlog::info("[{}] vram-registry: reserve_for need={:.1f} MiB; "
                     "residency ({} entries, score asc, [tag] = eviction tier):",
                     device_.str(),
                     bytes_needed / (1024.0 * 1024.0),
                     all.size());
        for (const auto& c : all) {
            const char* tag =
                c.pinned      ? "PIN " :          // never evict
                c.hard_active ? "HARD" :          // never evict (this step)
                c.soft_active ? "SOFT" :          // phase-2 only
                                "STALE";          // phase-1
            spdlog::info("[{}] vram-registry:   [{}] score={:8.3f} bytes={:7.1f} MiB  "
                         "(reload≈{:.0f}ms)  {}",
                         device_.str(), tag, c.score,
                         c.bytes / (1024.0 * 1024.0),
                         c.reload_cost_ms,
                         c.label);
        }
    }

    // VERIFIED-FREED eviction (Honest Ledger §3, Invariant B). Evict victims
    // lowest-keep-score first, crediting each by the allocator's ACTUAL `live`
    // (allocated_bytes) drop — never the declared Entry.bytes. `live` falls the
    // instant a tensor's last reference releases (no emptyCache needed), so a
    // stale-holder eviction that frees nothing contributes 0 and the loop moves
    // to the next victim: eviction self-heals reference leaks. Stale (phase-1)
    // victims go before soft-active (phase-2, same-model components) so we only
    // pay the same-model reload penalty when stale is exhausted.
    //
    // Stop the moment the allocator confirms `bytes_needed` of logical release;
    // never over-evict, never bail with a shortfall. (admit's defer/bounded-wait
    // — step 7 — is the eventual never-OOM closure when even full eviction can't
    // fit; for now the gpu_runner hard-evict+retry backstop catches that tail.)
    std::vector<const EvictCand*> ordered;   // stale first, then soft; score asc within
    for (const auto& c : all)
        if (!c.pinned && !c.hard_active && !c.soft_active) ordered.push_back(&c);
    // Pull shared-payload groups together, LAST HOLDER LAST, without disturbing
    // the score ordering between groups (a group takes the position of its
    // first member). Releasing a non-last holder frees nothing, so a group split
    // across the list makes the loop do real work for zero bytes and then
    // possibly widen to soft-active it did not need.
    //
    // This is a WORK saving, not a correctness fix: the loop below credits each
    // victim by the allocator's ACTUAL live drop, so a release that frees
    // nothing already contributes 0 and moves on. Correctness comes from
    // measuring, exactly as the plan requires; grouping just stops it measuring
    // the same zero several times.
    auto regroup = [](std::vector<const EvictCand*>& v) {
        std::vector<std::uint64_t> seq;
        std::unordered_map<std::uint64_t, std::vector<const EvictCand*>> members;
        std::vector<const EvictCand*> out;
        out.reserve(v.size());
        for (const auto* c : v) {
            if (!c->group_id || c->holders <= 1) { out.push_back(c); continue; }
            if (!members.count(c->group_id)) seq.push_back(c->group_id);
            members[c->group_id].push_back(c);
        }
        for (std::uint64_t g : seq)
            for (const auto* c : members[g]) out.push_back(c);
        v.swap(out);
    };
    regroup(ordered);

    bool widened = false;
    auto widen_to_soft = [&, regroup]() {
        if (widened) return;
        widened = true;
        for (const auto& c : all)
            if (!c.pinned && !c.hard_active && c.soft_active) ordered.push_back(&c);
        regroup(ordered);
    };

    std::size_t freed = 0;       // allocator-confirmed logical release (live delta)
    std::vector<std::string> evicted_stale, evicted_soft;
    // Victims we ATTEMPTED but that refused to free — the cache's unload hook
    // declined because a live holder (a pipeline's shared_ptr to the module)
    // still references it. These are the entries the residency log tags STALE
    // (the registry believes them evictable) yet which survive "full eviction".
    // Without this accounting the caller's "does not fit even after full
    // eviction" message is a lie: nothing was freed and the reason is a
    // reference-lifetime bug in the family pipeline, not a capacity wall.
    std::vector<std::string> declined;
    std::size_t declined_bytes = 0;
    // Victims that freed nothing for a reason that is NOT a live holder: the
    // entry was already claimed by a concurrent evictor, or already erased. Kept
    // separate so the DECLINED diagnostic keeps meaning exactly one thing.
    std::vector<std::string> raced;
    std::size_t raced_bytes = 0;
    // Victims skipped because a live stage reservation pinned them BETWEEN the
    // candidate scan (which filters pinned entries) and the unload. A distinct
    // condition from both of the above: nothing is leaked and nothing raced with
    // another evictor — the entry is simply in use right now and will be free
    // when that stage finishes.
    std::vector<std::string> pinned_skip;
    std::size_t pinned_skip_bytes = 0;
    int attempted = 0;
    bool soft_warned = false;

    for (std::size_t idx = 0; ; ++idx) {
        if (freed >= bytes_needed) break;
        if (idx >= ordered.size()) {
            if (!allow_soft) {
                // STALE-ONLY caller: stop at the tier boundary. The shortfall
                // is reported by the caller's own post-eviction re-poll.
                if (freed < bytes_needed)
                    spdlog::info("[{}] vram-registry: stale-only reserve stopped at "
                                 "tier boundary — freed {:.1f} of {:.1f} MiB "
                                 "(soft entries left intact by request)",
                                 device_.str(), freed/(1024.0*1024.0),
                                 bytes_needed/(1024.0*1024.0));
                break;
            }
            if (!widened) { widen_to_soft(); }
            if (idx >= ordered.size()) break;   // everything evictable is gone
        }
        const EvictCand* c = ordered[idx];
        if (c->soft_active && !soft_warned) {
            soft_warned = true;
            spdlog::warn("[{}] vram-registry: stale entries exhausted (freed {:.1f} "
                         "of {:.1f} MiB) — now evicting same-model components "
                         "(next-job reload penalty incoming)",
                         device_.str(), freed / (1024.0 * 1024.0),
                         bytes_needed / (1024.0 * 1024.0));
        }
        // Credit by the MEASURED per-victim live delta, not declared bytes —
        // but bound that delta to THIS victim's own window AND clamp it to
        // [0, declared bytes]. `allocated_bytes` is a process-global per-device
        // counter; the cross-GPU VAE/upscaler aux handoff and the scheduler's
        // placement reserve_for both alloc/free on this device WITHOUT holding
        // admission_mu_, so a single global before/after snapshot would be
        // polluted by sibling activity: a concurrent free inflates the delta
        // (loop stops early → under-eviction → later OOM), a concurrent alloc
        // sinks it negative-clamped (loop over-evicts the whole card). Measuring
        // around each unload and clamping to the victim's own declared bytes
        // bounds both: a foreign free can't credit more than this victim owned
        // (clamp high), a foreign alloc can't drive the credit below zero (clamp
        // low), and the self-heal still works — a stale-holder unload that frees
        // nothing shows a ~0 delta and the loop moves to the next victim.
        const std::size_t live_before = device_live_bytes(device_);
        ++attempted;
        // Timed + named as its own EVICT stage row, and — like ComponentLoadScope
        // does for loads — CHARGED OUT of the stage that triggered it. Without
        // this the unload was billed to whatever stage happened to need room,
        // which is what made TEXT_ENCODE read 3176 ms for ~30 ms of encoding.
        std::size_t hook_freed = 0;
        UnloadOutcome outcome = UnloadOutcome::Gone;
        {
            ComponentLoadScope evict_scope(StageKind::EVICT, c->label);
            hook_freed = unload(c->id, &outcome, /*respect_pins=*/true);   // drops the holder → live falls
        }
        // Only TALLY this victim as evicted if the unload hook actually released
        // the storage. A still-shared content-addressed module DECLINES (hook
        // returns false → unload returns 0): it stays resident, so reporting it
        // as 'evicted' (and logging it in the evicted list) is a lie (audit LOW).
        // The live-delta credit below already self-heals a 0-free unload.
        //
        // Bucket by OUTCOME, not by "freed == 0". Only Declined means "a live
        // holder still references it", which is what the diagnostic below claims;
        // InFlight means a concurrent evictor already claimed the entry (dormant
        // at parallel_stages=1, reachable under GPU-split) and Gone means it was
        // already erased. Reporting either as a decline sends an operator hunting
        // for a leaked handle that does not exist.
        //
        // Pinned gets its OWN bucket. The candidate scan above filters !c.pinned,
        // so a Pinned outcome here can ONLY be the scan-then-pin race the
        // respect_pins check was added for — precisely the case an operator most
        // needs named correctly, and it was landing in `raced` and being reported
        // as "already claimed by a concurrent evictor or already gone".
        if (hook_freed > 0) {
            (c->soft_active ? evicted_soft : evicted_stale).push_back(c->label);
        } else if (outcome == UnloadOutcome::Declined) {
            declined.push_back(c->label);
            declined_bytes += c->bytes;
        } else if (outcome == UnloadOutcome::Pinned) {
            pinned_skip.push_back(c->label);
            pinned_skip_bytes += c->bytes;
        } else {
            raced.push_back(c->label);
            raced_bytes += c->bytes;
        }
        const std::size_t live_after = device_live_bytes(device_);
        const std::size_t delta = (live_before > live_after)
                                      ? (live_before - live_after) : 0;
        freed += std::min(delta, c->bytes);     // bounded, monotonic accumulate
    }

    // Return the freed blocks to the driver whenever we actually evicted something.
    // available_bytes() already credits the freed `live` drop, so admission SEES the
    // room without this — but the STAGE's real allocations still need it CONTIGUOUS,
    // and an evicted model's segment left trapped in the pool can be the wrong shape,
    // so the alloc faults against a "full" driver (the untracked-VRAM/fragmentation
    // OOM that the reactive backstop resolves after the fact). We evicted BECAUSE the
    // card is short, so hand the segments back even under inflight: emptyCache returns
    // ONLY fully-free segments (a co-located sibling's live tensors are untouched), and
    // realizing the room we just freed outweighs a sibling's cheap driver re-alloc on
    // the tight homogeneous fleet — the old `inflight==0` skip is what left evicted
    // room pool-trapped and invisible to the physical allocator mid-contention.
    if (!evicted_stale.empty() || !evicted_soft.empty()) {
        // Returning segments to the driver is a real, often DOMINANT part of the
        // eviction cost (cudaFree serialises against the device), so it gets its
        // own timed row rather than hiding inside the caller's stage.
        ComponentLoadScope empty_scope(StageKind::EVICT, "<emptyCache>");
        c10::cuda::CUDAGuard g(device_);
        c10::cuda::CUDACachingAllocator::emptyCache();
        // Segments just went back to the driver, so the trapped figure this
        // reclaim was measured against is stale-high. Re-measure before anyone
        // reads available_bytes() again — the whole point of the emptyCache is
        // to make that number bigger.
        refresh_trapped_bytes();
    }

    auto join = [](const std::vector<std::string>& v) {
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) { if (i) s += ", "; s += v[i]; }
        return s;
    };
    if (!evicted_stale.empty())
        spdlog::info("[{}] vram-registry: evicted {} stale entr{} ({})",
                     device_.str(), evicted_stale.size(),
                     evicted_stale.size() == 1 ? "y" : "ies", join(evicted_stale));
    if (!evicted_soft.empty())
        spdlog::info("[{}] vram-registry: evicted {} same-model entr{} ({})",
                     device_.str(), evicted_soft.size(),
                     evicted_soft.size() == 1 ? "y" : "ies", join(evicted_soft));

    // HONEST SHORTFALL DIAGNOSTIC. "Full eviction" is only true if every victim we
    // touched actually released. A DECLINED unload means the entry is still owned by
    // a live holder (family pipeline still holding its shared_ptr to the module) —
    // that is a lifetime bug in the caller, not a capacity wall, and it must be
    // reported as such instead of being silently folded into "the card is full".
    // `freed < bytes_needed` alone is NOT a shortfall: the common case is a card that
    // already had the room, so the ladder correctly evicted nothing. Only report when
    // the target is genuinely unreachable — i.e. the card is STILL short after the
    // ladder ran.
    if (freed < bytes_needed) {
        const std::size_t avail = available_bytes();
        const bool still_short = avail < bytes_needed;
        if (!declined.empty()) {
            // A decline that does NOT bite (the card had the room anyway) is worth
            // an info line — it is the early warning that a family pipeline is
            // holding a component past its stage. A decline that DOES bite is the
            // bug this diagnostic exists for: the caller is about to report "does
            // not fit even after full eviction" while an evictable-looking entry
            // is still standing, and now it is on the record WHY.
            spdlog::log(still_short ? spdlog::level::warn : spdlog::level::info,
                        "[{}] vram-registry: reserve_for {} — needed {:.1f} MiB, "
                        "attempted {} victim(s), actually freed {:.1f} MiB, "
                        "{:.1f} MiB available; {} entr{} ({:.1f} MiB) DECLINED "
                        "eviction because a live holder still references them: {}",
                        device_.str(), still_short ? "SHORT" : "partial",
                        bytes_needed / (1024.0 * 1024.0), attempted,
                        freed / (1024.0 * 1024.0), avail / (1024.0 * 1024.0),
                        declined.size(), declined.size() == 1 ? "y" : "ies",
                        declined_bytes / (1024.0 * 1024.0), join(declined));
        }
        if (!raced.empty()) {
            // Not a decline: a concurrent evictor on another lane had already
            // claimed these, or they were gone. Expected under GPU-split; worth
            // a line so it is never mistaken for a held-handle bug.
            spdlog::info("[{}] vram-registry: reserve_for — {} entr{} ({:.1f} MiB) "
                         "skipped, already claimed by a concurrent evictor or "
                         "already gone: {}",
                         device_.str(), raced.size(), raced.size() == 1 ? "y" : "ies",
                         raced_bytes / (1024.0 * 1024.0), join(raced));
        }
        if (!pinned_skip.empty()) {
            spdlog::info("[{}] vram-registry: reserve_for — {} entr{} ({:.1f} MiB) "
                         "skipped, pinned by a live stage reservation between the "
                         "candidate scan and the unload: {}",
                         device_.str(), pinned_skip.size(),
                         pinned_skip.size() == 1 ? "y" : "ies",
                         pinned_skip_bytes / (1024.0 * 1024.0), join(pinned_skip));
        }
        if (declined.empty() && still_short) {
            spdlog::info("[{}] vram-registry: reserve_for short — needed {:.1f} MiB, "
                         "attempted {} victim(s), freed {:.1f} MiB, {:.1f} MiB "
                         "available; nothing evictable remains (the deficit is "
                         "genuinely live working set)",
                         device_.str(), bytes_needed / (1024.0 * 1024.0), attempted,
                         freed / (1024.0 * 1024.0), avail / (1024.0 * 1024.0));
        }
    }

    // No shortfall bail. If we couldn't free enough, everything evictable is
    // gone and the deficit is genuinely the card's live working set; admission
    // proceeds and the downstream backstop (and, post-step-7, admit's defer)
    // handles it. We just report the allocator-confirmed freed amount.
    return freed;
}

std::size_t GpuLedger::recover_one_oom(const std::unordered_set<Token>& active) {
    const auto now = std::chrono::steady_clock::now();
    Token victim = kInvalidToken;
    double victim_score = std::numeric_limits<double>::infinity();
    {
        std::shared_lock lk(mu_);
        for (const auto& [tok, ie] : entries_) {
            if (ie.e.pinned) continue;
            if (active.count(tok)) continue;
            const double s = score_entry(ie.e, ie.e.access_count, now);
            if (s < victim_score) {
                victim_score = s;
                victim = tok;
            }
        }
    }
    if (victim == kInvalidToken) return 0;
    const auto freed = unload(victim, nullptr, /*respect_pins=*/true);
    c10::cuda::CUDAGuard g(device_);
    c10::cuda::CUDACachingAllocator::emptyCache();
    spdlog::warn("[{}] vram-registry: OOM recovery freed {:.1f} MiB",
                 device_.str(), freed / (1024.0 * 1024.0));
    return freed;
}

// Walk the DEFAULT pool ({0,0}) ONLY. The per-device aggregate getDeviceStats
// folds in private pools (the retained tagger MemPool), whose inactive-split
// emptyCache({0,0}) cannot release — counting it would trip a phantom
// teardown that frees nothing. snapshot() + an explicit owner_private_pool_id
// filter is the only pool-correct read (no per-pool getDeviceStats exists).
// include_traces=false skips the heavy per-block stack-trace serialization.
void GpuLedger::walk_default_pool(std::size_t& reserved, std::size_t& inactive,
                                  std::size_t& largest_free) const {
    namespace cca = c10::cuda::CUDACachingAllocator;
    const c10::DeviceIndex didx = static_cast<c10::DeviceIndex>(device_.index());
    reserved = inactive = largest_free = 0;
    if (!device_.is_cuda()) return;
    cca::SnapshotInfo snap;
    try {
        snap = cca::snapshot(/*mempool_id=*/{0, 0}, /*include_traces=*/false);
    } catch (const std::exception& e) {
        spdlog::debug("[{}] vram-registry: frag snapshot skipped — {}",
                      device_.str(), e.what());
        return;
    }
    for (const auto& seg : snap.segments) {
        if (seg.device != didx) continue;
        if (seg.owner_private_pool_id.first != 0 ||
            seg.owner_private_pool_id.second != 0) continue;  // default pool only
        if (seg.is_expandable) continue;
        reserved += seg.total_size;
        // A partially-allocated segment cannot be returned to the driver; its
        // free remainder is trapped inactive-split. A fully-free segment is
        // returnable (emptyCache reclaims it) and is NOT counted here.
        if (seg.allocated_size > 0 && seg.allocated_size < seg.total_size)
            inactive += (seg.total_size - seg.allocated_size);
        // Largest contiguous run of free blocks within this segment.
        if (seg.blocks.empty()) {
            if (seg.allocated_size == 0 && seg.total_size > largest_free)
                largest_free = seg.total_size;
        } else {
            std::size_t run = 0;
            for (const auto& b : seg.blocks) {
                if (b.allocated) { run = 0; continue; }
                run += b.size;
                if (run > largest_free) largest_free = run;
            }
        }
    }
}

// Re-measure the trapped figure after an emptyCache that could have handed
// whole segments back to the driver.
//
// available_bytes() subtracts trapped_bytes_ ADDITIVELY, and the only writers
// used to be sample_fragmentation (a per-work-item job boundary) and
// hard_teardown. Every emptyCache in reserve_for and the admission ladder left
// the figure stale-HIGH: once a formerly-partial segment goes back to the
// driver, `pool` and `phys_used` drop together so off_ledger is unchanged, and
// the cached trapped term becomes pure phantom. The card then stays
// under-promised for the rest of the admission — capacity_if_idle does NOT
// subtract trapped, so the inflated deficit drives STEP 3 into repeated
// Deferred, then soft eviction of the very components the stage is about to
// use, and can Reject on a shortfall that does not exist.
//
// Re-measured rather than zeroed: emptyCache returns only FULLY-free segments,
// so the remainder trapped inside segments that still hold live blocks is
// genuinely still trapped. Zeroing would over-credit by exactly that much.
// A snapshot walk is far cheaper than the emptyCache that precedes it.
void GpuLedger::refresh_trapped_bytes() {
    if (!device_.is_cuda()) return;
    std::size_t reserved = 0, inactive = 0, largest = 0;
    walk_default_pool(reserved, inactive, largest);
    trapped_bytes_.store(reserved == 0 ? 0 : inactive, std::memory_order_relaxed);
}

GpuLedger::FragSample GpuLedger::sample_fragmentation() {
    FragSample fs;
    if (!device_.is_cuda()) return fs;
    namespace cca = c10::cuda::CUDACachingAllocator;
    const c10::DeviceIndex didx = static_cast<c10::DeviceIndex>(device_.index());

    walk_default_pool(fs.reserved_default, fs.inactive_default, fs.largest_free_default);
    if (fs.reserved_default == 0) {
        trapped_bytes_.store(0, std::memory_order_relaxed);
        return fs;
    }
    fs.ratio_default = static_cast<double>(fs.inactive_default)
                     / static_cast<double>(fs.reserved_default);
    // Feed admission. `inactive_default` counts ONLY the free remainder of segments
    // that still hold live blocks — fully-free segments are excluded above because
    // emptyCache CAN return those. So this is exactly the free-but-unusable figure
    // available_bytes() must stop crediting as headroom. Published on every path
    // (including the early returns below) so the number never goes stale while a
    // card is fragmented but under the escalation thresholds.
    trapped_bytes_.store(fs.inactive_default, std::memory_order_relaxed);

    const double thr = g_defrag_frag_threshold.load(std::memory_order_relaxed);

    // Telemetry: publish on a high ratio so the /vram health line / operators see
    // the pressure even when it does not escalate to a teardown.
    if (thr > 0.0 && fs.ratio_default >= thr) {
        EventBus* bus = nullptr;
        { std::lock_guard lk2(g_vram_event_bus_mu); bus = g_vram_event_bus; }
        if (bus) {
            bus->publish(AllocatorFragmented{
                static_cast<int>(didx), fs.ratio_default,
                fs.inactive_default, fs.largest_free_default});
        }
    }

    // C1 (ratio) ∧ C2 (absolute inactive floor) ∧ master-enable — escalation candidate.
    //
    // ...OR C3: the trapped free is a large fraction of the CARD, whatever
    // fraction of `reserved` it happens to be.
    //
    // Ratio alone is the wrong sole predicate. Measured during a 47.5 s
    // DENOISE_BASE (job 30895713) on a 31.3 GiB card:
    //
    //     reserved 24644  live 10510  ->  inactive 14134  ->  ratio 0.57
    //
    // 14 GiB trapped, the allocator failing 595 MiB and 1.1 GiB requests over
    // and over — and defrag declined to escalate because 0.57 missed the 0.60
    // threshold. The ratio says "how much of what we reserved is idle"; what
    // actually hurts is "how much of the CARD is unusable", and at 45% of the
    // card that is pathological no matter what the denominator is.
    //
    // Scaled to card size rather than a constant so it means the same thing on
    // a 16 GiB card as on a 32 GiB one.
    const bool enabled = g_frag_enabled.load(std::memory_order_relaxed);
    const std::size_t min_inactive = g_frag_min_inactive.load(std::memory_order_relaxed);
    const double card_frac = g_frag_card_fraction.load(std::memory_order_relaxed);
    const std::size_t card_floor =
        card_frac > 0.0 && fs.reserved_default > 0
            ? static_cast<std::size_t>(static_cast<double>(card_total_bytes()) * card_frac)
            : std::numeric_limits<std::size_t>::max();
    const bool by_ratio = thr > 0.0 && fs.ratio_default >= thr
                          && fs.inactive_default >= min_inactive;
    const bool by_card  = fs.inactive_default >= card_floor;
    if (!(enabled && (by_ratio || by_card))) return fs;
    if (by_card && !by_ratio) {
        spdlog::info("[{}] fragmentation: {:.0f} MiB trapped = {:.0f}% of the card "
                     "(ratio {:.2f} under the {:.2f} gate) — escalating anyway",
                     device_.str(), fs.inactive_default / (1024.0 * 1024.0),
                     100.0 * static_cast<double>(fs.inactive_default)
                           / static_cast<double>(std::max<std::size_t>(1, card_total_bytes())),
                     fs.ratio_default, thr);
    }

    // Contiguity wall — the REAL OOM predicate is "largest contiguous free run <
    // the next big contiguous demand". Proxy that demand with the largest single
    // resident weight (UNet/DiT dominates). cacheInfo() is the purpose-built
    // largest-block query but is pool-aggregated (upper bound), so min() it with
    // the exact default-pool run — the result is never fooled high by the tagger
    // pool's free blocks.
    {
        std::shared_lock lk(mu_);
        for (const auto& [tok, ie] : entries_)
            fs.expected_next_large = std::max(fs.expected_next_large, ie.e.bytes);
    }
    auto wall = [&](std::size_t run) -> std::size_t {
        std::size_t cinfo = 0;
        try { c10::cuda::CUDAGuard g(device_); cca::cacheInfo(didx, &cinfo); }
        catch (...) { cinfo = 0; }
        return cinfo > 0 ? std::min(run, cinfo) : run;
    };
    if (wall(fs.largest_free_default) >= fs.expected_next_large)
        return fs;   // a big-enough hole still exists — no real wall

    // The cheap fix FIRST: return the default pool's fully-free segments to the
    // driver, then RE-SAMPLE. Only escalate to a full teardown if the wall
    // SURVIVES — i.e. the trapped free is pinned behind LIVE resident weights,
    // which only an evict-all can release. We reach here ONLY past a real wall
    // (largest free run < largest resident weight), so defrag even under inflight:
    // emptyCache returns only fully-free segments (a sibling's live tensors are
    // untouched), and resolving a genuine contiguity wall outweighs a sibling's
    // cheap driver re-alloc — the old inflight==0 skip let a real wall persist and
    // OOM the very next big allocation mid-contention.
    {
        // GUARDED. Both CUDAGuard's ctor (C10_CUDA_CHECK(cudaSetDevice)) and
        // emptyCache (ending in cudaFree) THROW c10::Error once the device
        // context is in a sticky error state — an async Xid/ECC/IMA from an
        // earlier kernel surfaces at the next checked call, which is often this
        // one. sample_fragmentation is called from GpuRunner::loop at a point
        // OUTSIDE that loop's try/catch, so the throw escaped the runner's thread
        // entry and hit std::terminate with nothing logged: the stage had already
        // finished and crash::clear() had already emptied the in-flight black box.
        // Fragmentation sampling is advisory — failing to sample must never be
        // fatal.
        try {
            c10::cuda::CUDAGuard g(device_);
            cca::emptyCache();
        } catch (const std::exception& e) {
            spdlog::error("[{}] fragmentation emptyCache failed (device may be in a "
                          "sticky error state): {}", device_.str(), e.what());
        }
    }
    walk_default_pool(fs.reserved_default, fs.inactive_default, fs.largest_free_default);
    if (fs.reserved_default > 0)
        fs.ratio_default = static_cast<double>(fs.inactive_default)
                         / static_cast<double>(fs.reserved_default);
    // Re-publish post-emptyCache: this is the figure that actually survived the cheap
    // reclaim, so it is what admission should be held to.
    trapped_bytes_.store(fs.inactive_default, std::memory_order_relaxed);
    fs.defrag_recommended = wall(fs.largest_free_default) < fs.expected_next_large;
    if (fs.defrag_recommended) {
        spdlog::warn("[{}] vram-registry: fragmentation wall survives emptyCache — "
                     "largest free {:.0f} MiB < next weight {:.0f} MiB (inactive "
                     "{:.0f} MiB, ratio {:.2f}); recommending full teardown",
                     device_.str(),
                     fs.largest_free_default / (1024.0 * 1024.0),
                     fs.expected_next_large / (1024.0 * 1024.0),
                     fs.inactive_default / (1024.0 * 1024.0), fs.ratio_default);
    }
    return fs;
}

void GpuLedger::record_nuke() {
    last_nuke_ns_.store(
        std::chrono::steady_clock::now().time_since_epoch().count(),
        std::memory_order_relaxed);
}

bool GpuLedger::teardown_interval_elapsed() const {
    const std::int64_t last = last_nuke_ns_.load(std::memory_order_relaxed);
    if (last == 0) return true;   // never torn down by the defrag controller
    const double min_s =
        g_frag_min_teardown_interval_s.load(std::memory_order_relaxed);
    const std::int64_t now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    return (now - last) >= static_cast<std::int64_t>(min_s * 1e9);
}

std::size_t GpuLedger::hard_teardown(const std::unordered_set<Token>& active) {
    // Collect all evictable tokens first; unload outside the shared_lock so
    // the per-token unload hook (which may take the registry write lock
    // during forget) doesn't deadlock.
    std::vector<Token> victims;
    {
        std::shared_lock lk(mu_);
        victims.reserve(entries_.size());
        for (const auto& [tok, ie] : entries_) {
            if (ie.e.pinned) continue;
            if (active.count(tok)) continue;
            victims.push_back(tok);
        }
    }
    if (victims.empty()) {
        spdlog::warn("[{}] vram-registry: hard_teardown — nothing to free",
                     device_.str());
        return 0;
    }
    std::size_t freed = 0;
    spdlog::warn("[{}] vram-registry: HARD TEARDOWN — unloading {} entries "
                 "(everything non-pinned not currently active)",
                 device_.str(), victims.size());
    // Count OUTCOMES, not attempts. The byte total below was always honest
    // (unload returns 0 for Declined/Pinned/InFlight/Gone), but pairing it with
    // victims.size() reported the attempt count as the number of entries freed —
    // so a teardown that freed nothing still read "across N entries". reserve_for
    // already threads &outcome and separates the causes; this did not.
    std::size_t n_freed = 0, n_declined = 0, n_pinned = 0, n_other = 0;
    for (auto tok : victims) {
        UnloadOutcome outcome = UnloadOutcome::Gone;
        const std::size_t got = unload(tok, &outcome, /*respect_pins=*/true);
        freed += got;
        if (got > 0)                                     ++n_freed;
        else if (outcome == UnloadOutcome::Declined)     ++n_declined;
        else if (outcome == UnloadOutcome::Pinned)       ++n_pinned;
        else                                             ++n_other;
    }
    // Drain PyTorch's caching allocator AFTER all unloads so freed blocks
    // collapse back to the driver in one shot. This is also where any
    // fragmentation that accumulated in the caching pool (e.g. from a
    // prior /upscale's intermediates) actually releases.
    {
        c10::cuda::CUDAGuard g(device_);
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    // The evict-all + emptyCache above is precisely what releases segments that were
    // stranded by a live block, so the trapped figure is stale the instant we get
    // here. Zero it rather than let a pre-teardown value keep suppressing admission
    // until the next sample_fragmentation — that would leave the card artificially
    // small for exactly as long as it is actually empty.
    trapped_bytes_.store(0, std::memory_order_relaxed);
    spdlog::warn("[{}] vram-registry: hard_teardown freed {:.1f} MiB across "
                 "{}/{} entries (declined {}, pinned {}, raced/gone {}); "
                 "caching allocator emptied",
                 device_.str(), freed / (1024.0 * 1024.0), n_freed,
                 victims.size(), n_declined, n_pinned, n_other);

    // Quarantine learning (EXPECTATIONS implicit §17): mark the GPU so
    // the scheduler's teardown_penalty deprioritises this card briefly
    // on the next placement decision. Best-effort — if Gpus isn't
    // initialised (e.g. unit-test path), skip the bookkeeping silently.
    if (device_.is_cuda() && Gpus::initialised()) {
        try {
            // card(), not a lane subscript. device_.index() is the PHYSICAL
            // cuda ordinal; this used to index the logical-lane vector with it,
            // so on any split fleet the teardown was recorded against the wrong
            // card (or threw). A teardown is a property of the silicon.
            Gpus::instance().card(device_.index()).record_teardown();
        } catch (...) {
            // Index might be out of bounds in a torn-down test fixture;
            // the bookkeeping is advisory, not load-bearing.
        }
    }
    return freed;
}

bool GpuLedger::has_evictable(const std::unordered_set<Token>& active) const {
    std::shared_lock lk(mu_);
    for (const auto& [tok, ie] : entries_) {
        if (ie.e.pinned) continue;
        if (active.count(tok)) continue;
        return true;
    }
    return false;
}

std::size_t GpuLedger::bytes_resident() const {
    std::shared_lock lk(mu_);
    return resident_bytes_;
}

std::size_t GpuLedger::resident_bytes_for(
    const std::string& family, const std::string& label) const
{
    std::shared_lock lk(mu_);
    for (const auto& [tok, ie] : entries_) {
        if (ie.e.family == family && ie.e.label == label) return ie.e.bytes;
    }
    return 0;
}

std::size_t GpuLedger::free_vram() const {
    if (!device_.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device_);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

std::size_t GpuLedger::total_vram() const {
    if (!device_.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device_);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b;
}

// ---- Deterministic VRAM ledger --------------------------------------------

void GpuLedger::set_ceiling(std::size_t offpool_bytes,
                               std::size_t safety_bytes) {
    if (!device_.is_cuda()) return;
    const std::size_t total = total_vram();
    const std::size_t drv_free_now = device_free_phys(device_);
    {
        std::unique_lock lk(mu_);
        card_total_          = total;
        offpool0_            = offpool_bytes;    // diagnostic only, see the header
        safety_margin_bytes_ = safety_bytes;

        if (total == 0) {
            // cudaMemGetInfo unavailable (observed on WSL2). Not "unlimited" by
            // accident of a zero sentinel -- say so, and say which.
            budget_bytes_ = 0;
            budget_state_ = BudgetState::Unlimited;
            spdlog::warn("[{}] vram-registry: card total unreadable — budget UNLIMITED "
                         "(admission falls back to the OOM ladder)", device_.str());
        } else {
            // budget = card_total - safety. The off-pool constant is NOT
            // subtracted: available_bytes() already folds the LIVE off-pool
            // reading, so subtracting the startup measurement here as well was a
            // double-count that only cancelled while the reading stayed above its
            // startup value.
            budget_bytes_ = (total > safety_bytes) ? (total - safety_bytes) : 0;
            budget_state_ = BudgetState::Value;
        }
    }
    // Seed the telemetry cache so the scheduler's first-pass ranking has a value
    // before the first admission refreshes it. The gate always re-reads fresh.
    drv_free_cached_bytes_.store(drv_free_now, std::memory_order_relaxed);
    drv_free_stamp_ns_.store(
        std::chrono::steady_clock::now().time_since_epoch().count(),
        std::memory_order_relaxed);

    spdlog::info("[{}] vram-registry: ceiling set — card_total={:.0f} MiB "
                 "− safety={:.0f} MiB = {:.0f} MiB budget "
                 "(measured off-pool {:.0f} MiB, reported not subtracted)",
                 device_.str(),
                 total / (1024.0 * 1024.0),
                 safety_bytes / (1024.0 * 1024.0),
                 budget_bytes_ / (1024.0 * 1024.0),
                 offpool_bytes / (1024.0 * 1024.0));

    // Physical backstop: cap the caching allocator's pool so an over-budget
    // allocation throws a catchable c10::OutOfMemoryError instead of the driver
    // hard-OOMing (which can corrupt the context).
    //
    // ARMED EXACTLY ONCE. setMemoryFraction is a HARD, STICKY cap, and re-arming
    // it was the single largest source of spurious OOMs in production: the old
    // reanchor path pushed a new fraction 90 times a minute, so a transient dip
    // in driver-free left the process capped at that instant's trough. 1,639
    // allocator OOMs in 110 minutes, 50 of 50 sampled thrown with >=2 GiB
    // physically free. A static ceiling is what makes a static fence possible.
    std::size_t fence_budget = 0;
    {
        std::unique_lock lk(mu_);
        if (fence_armed_ || total == 0 || budget_bytes_ == 0) return;
        fence_armed_ = true;
        fence_budget = budget_bytes_;
    }
    const double fraction =
        std::min(1.0, static_cast<double>(fence_budget) / static_cast<double>(total));
    try {
        c10::cuda::CUDAGuard guard(device_);
        c10::cuda::CUDACachingAllocator::setMemoryFraction(
            fraction, static_cast<c10::DeviceIndex>(device_.index()));
        fence_fraction_.store(fraction, std::memory_order_relaxed);
        fence_set_unix_s_.store(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count(),
            std::memory_order_relaxed);
        spdlog::info("[{}] vram-registry: allocator memory fence armed at {:.3f} "
                     "({:.0f} MiB) — set once, never re-armed",
                     device_.str(), fraction, fence_budget / (1024.0 * 1024.0));
    } catch (const std::exception& e) {
        spdlog::warn("[{}] vram-registry: could not arm allocator memory fence "
                     "({}); ledger admission still enforces the {:.0f} MiB budget",
                     device_.str(), e.what(), fence_budget / (1024.0 * 1024.0));
    }
}

GpuLedger::BudgetState GpuLedger::budget_state() const {
    std::shared_lock lk(mu_);
    return budget_state_;
}

AdmissionResult GpuLedger::admit_activation_pinned(
    std::size_t room_needed, std::size_t hold_bytes,
    const std::unordered_set<Token>& hard_active,
    const std::unordered_set<Token>& soft_active,
    const std::vector<Token>& stage_pins,
    std::size_t own_weights_bytes, bool last_resort, unsigned defer_count)
{
    // The ACQUIRE loop is the first statement INSIDE the try, not above it:
    // pin() constructs a unique_lock<shared_mutex> whose lock() can itself
    // throw, and a throw partway through would strand every pin already set.
    //
    // `pinned_ok` counts how many pins THIS function currently owns, so the
    // catch releases exactly those. It used to blanket-release all of
    // `stage_pins` on the stated grounds of idempotency — but pin() keeps a
    // pin_count (e.pinned is a derived view), so that both decremented the
    // never-pinned tail and, when the throw came from hold_pin's push_back,
    // decremented a second time behind the unwinding reservation that had
    // already recorded some of the same tokens. Each spurious decrement can
    // drop a pin another holder still owns, exposing a component to eviction
    // mid-forward — the exact UAF hold_pin exists to prevent.
    std::size_t pinned_ok = 0;
    try {
        for (auto t : stage_pins) { pin(t, true); ++pinned_ok; }
        auto result = admit_activation(room_needed, hold_bytes, hard_active,
                                       soft_active, own_weights_bytes,
                                       last_resort, defer_count);
        if (result.status == AdmissionStatus::Admitted) {
            // Reserve first: after this, hold_pin cannot allocate and so cannot
            // throw, which is what makes the transfer of ownership below atomic
            // from this function's point of view.
            result.reservation.reserve_pins(stage_pins.size());
            for (auto t : stage_pins) result.reservation.hold_pin(t);
        } else {
            for (auto t : stage_pins) pin(t, false);
        }
        pinned_ok = 0;   // released, or ownership handed to the reservation
        return result;
    } catch (...) {
        for (std::size_t i = 0; i < pinned_ok; ++i) pin(stage_pins[i], false);
        throw;
    }
}

std::size_t GpuLedger::budget_bytes() const {
    std::shared_lock lk(mu_);
    return budget_bytes_;
}

std::size_t GpuLedger::reserved_bytes() const {
    std::shared_lock lk(mu_);
    return reserved_bytes_;
}

std::uint64_t GpuLedger::next_store_id_() noexcept {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

std::size_t GpuLedger::offpool_bytes() const {
    std::shared_lock lk(mu_);
    return offpool0_;
}

std::size_t GpuLedger::card_total_bytes() const {
    std::shared_lock lk(mu_);
    return card_total_;
}

double GpuLedger::fence_fraction() const {
    return fence_fraction_.load(std::memory_order_relaxed);
}

std::int64_t GpuLedger::fence_set_unix_s() const {
    return fence_set_unix_s_.load(std::memory_order_relaxed);
}

std::size_t GpuLedger::refresh_drv_free_() const {
    // Fresh driver-visible free; also refreshes the telemetry cache. Takes NO
    // registry lock (CUDAGuard only) — the deadlock-safety cornerstone.
    const std::size_t f = device_free_phys(device_);
    if (f == 0) {
        // device_free_phys returns 0 when cudaMemGetInfo FAILS — observed on
        // WSL2 once the card is near-full, where the driver query itself starts
        // erroring. Caching that 0 poisons the Honest-Floor math: off_ledger
        // inflates to the whole card, available_bytes() collapses to 0, and the
        // fit gate then defers EVERY stage forever — a 300 s stall out of one
        // flaky syscall. Keep the last good value instead: a slightly stale free
        // degrades gracefully (an over-admit merely trips the over-budget fence
        // and retries) where a hard 0 wedges the daemon. Never taken on a healthy
        // driver, where cudaMemGetInfo succeeds and reports > 0 free.
        return drv_free_cached_bytes_.load(std::memory_order_relaxed);
    }
    drv_free_cached_bytes_.store(f, std::memory_order_relaxed);
    drv_free_stamp_ns_.store(
        std::chrono::steady_clock::now().time_since_epoch().count(),
        std::memory_order_relaxed);
    return f;
}

std::size_t GpuLedger::available_bytes() const {
    // PHYSICAL FLOOR (Honest-Floor ledger) — THE admission denominator and the
    // scheduler placement number. A FRESH cudaMemGetInfo.free folds the
    // off-ledger gap (CUDA context + cuBLAS/cuDNN handle scratch + foreign
    // processes — none of which the caching allocator can see) into committed,
    // while our OWN reusable cached-free pool stays credited, so a weight is
    // never evicted for an activation the pool could already serve:
    //
    //   off_ledger    = max(0, (card_total − drv_free) − pool)
    //   phys_resident = live + off_ledger      // ≡ physical_truth − our cached_free
    //   promised      = reserved + pinned_ws + offpool0   // hold not yet materialized
    //   committed     = max(phys_resident, promised)       // counts a hold EXACTLY once
    //   available     = budget − committed
    //
    // The max() form is the concurrency fix: while a sibling stage's hold is
    // unmaterialized `promised` dominates (room is blocked); once it allocates,
    // `phys_resident` dominates (and `holds` would double-count under a sum).
    //
    // Lock-free reads FIRST (CUDAGuard-only / lock-free allocator stats), THEN a
    // brief shared_lock for the members — preserves admission_mu_ → mu_ order and
    // never holds mu_ across a CUDA call.
    //
    // audit (accepted-by-design race): this physical snapshot is read lock-free BEFORE
    // admission_mu_, and off-ledger allocators (aux VAE/ESRGAN, placement reserve_for) mutate the
    // same process-global allocator state without admission_mu_ — so two concurrent off-ledger
    // consumers can momentarily over-commit. Admission is therefore ADVISORY/BEST-EFFORT by design;
    // with_oom_recovery (drain→evict→teardown) is the actual physical fence. Routing every off-ledger
    // allocator through admission_mu_ would make the ledger truly atomic at a serialization cost.
    const std::size_t drv_free = refresh_drv_free_();
    // §R-AG: each fresh honest-floor poll advances the settle generation so a
    // prefetch landing event recorded against an OLDER generation stays held until
    // a poll has actually re-observed its landed bytes (closes the D1 OOM window).
    honest_floor::poll_generation().bump();
    const PoolLive pl          = device_pool_live_bytes(device_);
    const std::size_t pool     = pl.pool;
    const std::size_t live     = pl.live;
    const int inflight = inflight_.load(std::memory_order_relaxed);

    std::shared_lock lk(mu_);
    if (budget_state_ != BudgetState::Value) return SIZE_MAX;   // Unset / Unlimited

    std::size_t phys_resident;
    // Free-but-unusable bytes stranded in partially-allocated segments. Counted only
    // on the physical path: the `pool` fallback below already includes them (pool =
    // reserved, which spans allocated + trapped), so adding them there would
    // double-subtract and under-promise the card.
    std::size_t trapped = 0;
    if (drv_free > 0 && card_total_ > 0) {
        trapped = trapped_bytes_.load(std::memory_order_relaxed);
        const std::size_t phys_used = (card_total_ > drv_free)
                                    ? (card_total_ - drv_free) : 0;
        // ALL off-pool bytes count, with no startup offset. budget is now
        // card_total − safety, so the context is not excluded twice and there is
        // nothing to offset against. The previous form subtracted the STARTUP
        // off-pool measurement here and clamped the result at zero -- which made
        // the arithmetic asymmetric: a co-tenant ARRIVING after startup pushed
        // off_pool_now up and was charged correctly, but one PRESENT at startup
        // and later DEPARTING pushed it below offpool0_, hit the clamp, and its
        // bytes were never credited back. The budget under-promised by that
        // tenant's footprint for the life of the process.
        //
        // Expanded, this is now pure physical truth:
        //   available = drv_free + our reusable pool − safety − ...
        const std::size_t off_ledger = (phys_used > pool) ? (phys_used - pool) : 0;
        phys_resident = live + off_ledger;
    } else {
        // cudaMemGetInfo unavailable → safe fallback to the pool view: pool ≥ live
        // and counts cached-free, so we never over-promise on a bad read.
        phys_resident = pool;
    }
    // pinned_workspace_bytes_ is headroom for an OFF-LEDGER consumer (the tagger
    // forward) that is NOT in phys_resident or reserved_bytes_ until it is actively
    // running, so it must be reserved ADDITIVELY (on top), NOT folded into the max.
    // The old `max(phys_resident, reserved_bytes_ + pinned_ws)` made pinned_ws
    // contribute ZERO the instant any model weight was resident (phys_resident
    // dominates) — silently disabling the entire tagger reservation and letting
    // generation admission re-lend the tagger's bytes (the live tagger OOM).
    // reserved_bytes_ stays INSIDE the max: it materializes into live/phys_resident,
    // so max() correctly dedupes it. (available_reuse/capacity_if_idle/reclaimable
    // already compute pinned_ws additively — this aligns available_bytes with them.)
    // `trapped` is additive for the same reason: it is neither allocated (live) nor
    // off-pool, so nothing else in this sum accounts for it.
    const std::size_t committed =
        std::max(phys_resident, reserved_bytes_) + pinned_workspace_bytes_ + trapped;
    // INTENTIONAL physical cushion (replaces the accidental double-counted-context
    // cushion removed above): off-pool growth in the admission→alloc window
    // (cuBLAS/cuDNN workspace) + contiguity headroom for a fragmented pool, scaled
    // by concurrent admitters.
    const std::size_t cushion =
        fence_floor_bytes_ * static_cast<std::size_t>(inflight > 0 ? inflight : 1);
    const std::size_t total = committed + cushion;
    return (budget_bytes_ > total) ? (budget_bytes_ - total) : 0;
}

std::size_t GpuLedger::available_reuse() const {
    // OPTIMISTIC LIVE value — byte-identical to the LEGACY available_bytes()
    // (budget − live − reserved − pinned_ws). FOREIGN-BLIND (no off_ledger), so
    // forbidden as an admission/placement gate; retained only for OOM-backstopped
    // sizing sites that want the anti-churn optimistic number.
    const std::size_t live = device_live_bytes(device_);
    std::shared_lock lk(mu_);
    if (budget_state_ != BudgetState::Value) return SIZE_MAX;
    const std::size_t committed =
        live + reserved_bytes_ + pinned_workspace_bytes_;
    return (budget_bytes_ > committed) ? (budget_bytes_ - committed) : 0;
}

std::size_t GpuLedger::cached_available_bytes() const {
    // Mirror of available_bytes() but reads the CACHED drv_free (no cudaMemGetInfo
    // syscall).
    //
    // The ONLY consumer today is /vram, which reports it beside available_bytes so
    // an operator can see how far the cached driver read has drifted. The comment
    // here used to name "the scheduler's per-candidate first-pass ranking + the
    // placement-time DEFER pre-check"; neither calls it (grep: gpu.cpp forwarder
    // and http_server.cpp only). Being a mirror is therefore the whole contract —
    // any term available_bytes() applies and this does not shows up as an
    // unexplained gap between two numbers printed side by side.
    const std::size_t drv_free = drv_free_cached_bytes_.load(std::memory_order_relaxed);
    const PoolLive pl = device_pool_live_bytes(device_);
    const std::size_t pool = pl.pool;
    const std::size_t live = pl.live;
    std::shared_lock lk(mu_);
    if (budget_state_ != BudgetState::Value) return SIZE_MAX;
    const int inflight = inflight_.load(std::memory_order_relaxed);
    std::size_t phys_resident;
    // Free-but-unusable bytes stranded in partially-allocated segments. Counted on
    // the physical branch ONLY, exactly as available_bytes() does — the `pool`
    // fallback already spans allocated + trapped, so adding it there would
    // double-subtract. This term was missing entirely, so the "mirror" reported
    // MORE headroom than the fresh call on any fragmented card.
    std::size_t trapped = 0;
    if (drv_free > 0 && card_total_ > 0) {
        trapped = trapped_bytes_.load(std::memory_order_relaxed);
        const std::size_t phys_used = (card_total_ > drv_free) ? (card_total_ - drv_free) : 0;
        // Mirror of available_bytes(): no startup offset, no clamp.
        const std::size_t off_ledger = (phys_used > pool) ? (phys_used - pool) : 0;
        phys_resident = live + off_ledger;
    } else {
        phys_resident = pool;
    }
    // Additive pinned_ws and trapped — see available_bytes() above (mirror).
    const std::size_t committed =
        std::max(phys_resident, reserved_bytes_) + pinned_workspace_bytes_ + trapped;
    const std::size_t cushion =
        fence_floor_bytes_ * static_cast<std::size_t>(inflight > 0 ? inflight : 1);
    const std::size_t total = committed + cushion;
    return (budget_bytes_ > total) ? (budget_bytes_ - total) : 0;
}

std::size_t GpuLedger::capacity_if_idle(
    std::size_t own_weights_bytes,
    const std::unordered_set<Token>& hard_active) const {
    // What a stage could get if this card were IDLE except for its own keep set:
    // budget − pinned_ws − own_weights(not-yet-resident) − Σ(hard resident). NOT
    // minus offpool0 — budget (free_post) already excludes the context. No
    // eviction; drives the STRUCTURAL-reject vs TRANSIENT-defer split.
    std::shared_lock lk(mu_);
    if (budget_state_ != BudgetState::Value) return SIZE_MAX;
    std::size_t hard = 0;
    for (const auto& [tok, ie] : entries_)
        if (hard_active.count(tok)) hard += ie.e.bytes;
    const std::size_t floor =
        pinned_workspace_bytes_ + own_weights_bytes + hard;
    return (budget_bytes_ > floor) ? (budget_bytes_ - floor) : 0;
}

void GpuLedger::set_fence_floor(std::size_t bytes) {
    std::unique_lock lk(mu_);
    fence_floor_bytes_ = bytes;
}

std::size_t GpuLedger::reclaimable_bytes() const {
    // §B1: the stage-pool ACCEPT gate admits on this number, so it MUST start from the same HONEST
    // physical floor as the run-time gate — available_bytes() (a FRESH cudaMemGetInfo that folds
    // off_ledger = foreign/context-grown memory the allocator can't see, plus the inflight cushion) —
    // and NOT the foreign-blind budget−pool view. The old budget−pool−reserved−pinned_ws free-now
    // re-opened the exact OOM-flood vector the Honest-Floor redesign closed (it never reads the driver
    // free), and contradicted this method's own contract ("available_bytes() + non-pinned resident").
    // = honest available + everything evictable (non-pinned registered components). available_bytes()
    // takes its OWN lock first, so call it BEFORE acquiring ours — no double-lock, no lock-order break.
    const std::size_t honest_free = available_bytes();
    if (honest_free == SIZE_MAX) return SIZE_MAX;   // budget unset / non-CUDA → unlimited
    std::shared_lock lk(mu_);
    std::size_t evictable_resident = 0;
    for (const auto& [_, ie] : entries_) {
        if (!ie.e.pinned) evictable_resident += ie.e.bytes;
    }
    return honest_free + evictable_resident;
}

void GpuLedger::log_vram_breakdown(const std::string& label) const {
    if (!device_.is_cuda()) return;
    const PoolLive    pl        = device_pool_live_bytes(device_);        // pool=reserved, live=allocated
    const std::size_t tracked   = bytes_resident();
    const std::size_t drv_free  = device_free_phys(device_);
    const std::size_t phys_used = (card_total_ > drv_free) ? (card_total_ - drv_free) : 0;
    constexpr double  M         = 1024.0 * 1024.0;
    const long untracked_live = static_cast<long>(pl.live) - static_cast<long>(tracked);
    const long off_pool       = static_cast<long>(phys_used) - static_cast<long>(pl.pool);
    spdlog::warn("[{}] VRAM-DIAG [{}]: phys_used={:.0f} reserved={:.0f} live={:.0f} tracked={:.0f}"
                 " | UNTRACKED-live={:.0f} off-pool={:.0f} MiB",
                 device_.str(), label, phys_used / M, pl.pool / M, pl.live / M, tracked / M,
                 untracked_live / M, off_pool / M);
    // Largest ALLOCATED segments (default pool) — a big untracked segment ≈ a leaked model.
    namespace cca = c10::cuda::CUDACachingAllocator;
    try {
        auto snap = cca::snapshot(/*mempool_id=*/{0, 0}, /*include_traces=*/false);
        std::vector<std::size_t> alloc_segs;
        for (const auto& s : snap.segments) {
            if (s.device != static_cast<c10::DeviceIndex>(device_.index())) continue;
            if (s.allocated_size > 0) alloc_segs.push_back(s.allocated_size);
        }
        std::sort(alloc_segs.rbegin(), alloc_segs.rend());
        std::string top;
        for (std::size_t i = 0; i < alloc_segs.size() && i < 12; ++i)
            top += " " + std::to_string(static_cast<long>(alloc_segs[i] / M));
        spdlog::warn("[{}] VRAM-DIAG [{}]: {} allocated segments; top MiB:{}",
                     device_.str(), label, alloc_segs.size(), top);
    } catch (const std::exception& e) {
        spdlog::warn("[{}] VRAM-DIAG [{}]: snapshot failed: {}", device_.str(), label, e.what());
    }
}

void GpuLedger::reclaim_pool_if_tight(std::size_t need) {
    if (!device_.is_cuda()) return;
    const std::size_t drv_free = refresh_drv_free_();          // DRIVER physical free (fresh)
    const PoolLive    pl        = device_pool_live_bytes(device_);
    const std::size_t reclaimable = (pl.pool > pl.live) ? (pl.pool - pl.live) : 0;
    constexpr double  M = 1024.0 * 1024.0;
    // Fire on EITHER: the driver can't supply the alloc (tight), OR the reserved-but-free
    // pool has bloated past a floor (bloat). The bloat gate is the important one — `need`
    // is a reserve ESTIMATE that under-shoots the real peak tile/activation alloc, so a
    // `drv_free < need` gate misses the very case that OOMs. emptyCache returns only
    // fully-free segments, so this never touches live tensors.
    const bool tight   = (need > 0 && drv_free < need);
    const bool bloated = reclaimable >= (std::size_t{1536} << 20);   // >1.5 GiB free-in-pool
    // DRIVER-PRESSURE gate — the decisive one for VAE tile/whole-frame allocs. `need` is a
    // reserve estimate that badly under-shoots the real ~1.5–3 GiB VAE activation, and the
    // pool can re-bloat AFTER a prior stage's reclaim (or a concurrent stage on the same card),
    // so neither `tight` nor `bloated` may hold at the instant a big alloc is about to run. If
    // the driver's physical free has dropped below a big-alloc safety margin AND the pool still
    // holds returnable cache, hand it back NOW — the caching allocator won't return it on its
    // own until the alloc has already faulted (its inline retry can't cross into other segments'
    // trapped free). emptyCache returns only fully-free segments, so this never evicts live work.
    const bool low_driver = drv_free < (std::size_t{2560} << 20)
                            && reclaimable >= (std::size_t{256} << 20);
    if (!tight && !bloated && !low_driver) return;
    {
        c10::cuda::CUDAGuard g(device_);
        c10::cuda::CUDACachingAllocator::emptyCache();     // fully-free segments → back to driver
    }
    const std::size_t after = refresh_drv_free_();
    refresh_trapped_bytes();   // segments returned → the cached trapped figure is stale-high
    const char* why = tight ? "tight" : (bloated ? "bloat" : "low-driver");
    spdlog::info("[{}] pool reclaim ({}): driver-free {:.0f}->{:.0f} MiB; returned ~{:.0f} MiB "
                 "(reserved {:.0f} / live {:.0f}); need {:.0f}",
                 device_.str(), why, drv_free / M, after / M,
                 reclaimable / M, pl.pool / M, pl.live / M, need / M);
}

void GpuLedger::reserve_pinned_workspace(std::size_t bytes) {
    std::unique_lock lk(mu_);
    if (bytes <= pinned_workspace_bytes_) return;   // keep the max
    pinned_workspace_bytes_ = bytes;
    spdlog::info("[{}] vram-registry: pinned workspace headroom set to {:.0f} MiB "
                 "(carved out of the {:.0f} MiB budget for the off-ledger tagger "
                 "forward so generation leaves room — tag jobs never OOM)",
                 device_.str(),
                 pinned_workspace_bytes_ / (1024.0 * 1024.0),
                 budget_bytes_ / (1024.0 * 1024.0));
}

std::size_t GpuLedger::pinned_workspace_bytes() const {
    std::shared_lock lk(mu_);
    return pinned_workspace_bytes_;
}

AdmissionResult GpuLedger::admit_activation(
    std::size_t room_needed, std::size_t hold_bytes,
    const std::unordered_set<Token>& hard_active,
    const std::unordered_set<Token>& soft_active,
    std::size_t own_weights_bytes, bool last_resort, unsigned defer_count)
{
    // No budget configured (non-CUDA / unconfigured) → no admission control;
    // just hand back a no-op reservation so callers stay uniform.
    if (!device_.is_cuda() || budget_bytes() == 0) {
        return {AdmissionStatus::Admitted, VRAMReservation(this, 0), 0};
    }

    // Serialize admission: the available-check, eviction, and reservation
    // commit must be one atomic step, or two concurrent stages on this device
    // both read the same headroom and double-commit the card.
    std::lock_guard<std::mutex> admit(admission_mu_);

    // reuse rollback (vram_admission_mode=reuse) → best-effort, no reject/defer.
    const bool physical = g_admission_physical.load(std::memory_order_relaxed);

    // Cold-seed sanity clamp. A cold-start activation seed (used before
    // StagePeakMeter has a measured peak) can be wildly pessimistic — a
    // mis-tuned Flux2 VAE full-frame seed once asked for ~18 GiB on a 15.5 GiB
    // card. A request larger than the ENTIRE budget can never be satisfied no
    // matter how hard we evict, so honoring it pointlessly evicts the whole card
    // then OOMs (caught only by the runner backstop). Clamp to the budget: the
    // stage's REAL footprint is what actually allocates (the seed is only a
    // reservation hint), and the allocator fence + backstop still guard the true
    // allocation. Belt-and-suspenders to right-sized seeds — no single stage can
    // demand the impossible, for any family.
    if (room_needed > budget_bytes()) {
        spdlog::warn("[{}] vram-registry: clamping over-budget reservation "
                     "{:.0f} MiB → budget {:.0f} MiB (cold seed too pessimistic; "
                     "real footprint is what allocates)",
                     device_.str(), room_needed / (1024.0 * 1024.0),
                     budget_bytes() / (1024.0 * 1024.0));
        room_needed = budget_bytes();
        if (hold_bytes > budget_bytes()) hold_bytes = budget_bytes();
    }

    // ---- Honest-Floor admission ladder ------------------------------------
    // STEP 0: the physical-floor available_bytes() already credits our reusable
    // cached-free pool, so a same-model gen with cached-free in the pool commits
    // with NO eviction. On a deficit we (STEP 1) reclaim our OWN cached-free
    // first — but ONLY when single-occupant, so a co-located sibling's
    // about-to-be-reused pool is never stolen out from under it — then (STEP 2)
    // evict stale→soft for whatever genuine deficit remains.
    const std::size_t kEmptyCacheMinReclaim =
        g_emptycache_min_reclaim.load(std::memory_order_relaxed);

    // Before trusting available_bytes() (which CREDITS the reserved-but-free pool and so
    // hides a bloated/fragmented pool), hand that pool back if the driver's physical free
    // can't actually supply this alloc — otherwise admission over-admits and the real
    // contiguous allocation faults against a "full" driver (the enhance/hires roomy-card OOM).
    reclaim_pool_if_tight(hold_bytes);

    std::size_t avail = available_bytes();

    if (!physical) {
        // Legacy reuse rollback: best-effort evict + commit (no reject/defer).
        if (room_needed > avail)
            reserve_for(room_needed - avail, hard_active, soft_active);
    } else if (room_needed > avail) {
        // STEP 1 — reclaim our OWN reserved-but-free pool as physical room. We are
        // already in deficit, so that cached-free MUST be handed back to the driver or
        // the stage's allocations fault against a fragmented pool while cudaMemGetInfo
        // reports the card "full" — the untracked-VRAM OOM (the reactive backstop
        // reclaims exactly this pool AFTER the fault, "freed N MiB dropped all
        // pipelines"). emptyCache returns ONLY fully-free segments: a co-located
        // sibling's LIVE tensors are never touched, and a sibling's cached-free that
        // gets returned is simply re-obtained from the driver — a cheap round-trip that,
        // on the tight homogeneous fleet, is strictly better than hoarding it into an
        // OOM. So we reclaim even under inflight; the old `inflight==0` gate is precisely
        // what let the pool hoard mid-contention. Bounded by kEmptyCacheMinReclaim so a
        // trivial cached-free never triggers a pointless driver round-trip.
        {
            const PoolLive pl = device_pool_live_bytes(device_);
            const std::size_t cached_free = (pl.pool > pl.live) ? (pl.pool - pl.live) : 0;
            if (cached_free >= kEmptyCacheMinReclaim) {
                c10::cuda::CUDAGuard g(device_);
                c10::cuda::CUDACachingAllocator::emptyCache();
                // No explicit refresh_drv_free_() here: available_bytes() re-polls the
                // driver itself as its first action, so a second cudaMemGetInfo is pure
                // redundancy (the later poll wins regardless). trapped_bytes_ is NOT
                // re-polled by available_bytes() though, and the emptyCache just
                // invalidated it — without this the re-read below still subtracts the
                // pre-reclaim trapped figure and the STEP-1 reclaim under-reports its
                // own gain.
                refresh_trapped_bytes();
                avail = available_bytes();
            }
        }

        if (room_needed > avail) {
            const std::size_t deficit = room_needed - avail;
            // EV = STALE tier only (non-pinned, not active for this stage).
            std::size_t EV = 0;
            {
                std::shared_lock lk(mu_);
                for (const auto& [tok, ie] : entries_)
                    if (!ie.e.pinned && !hard_active.count(tok) && !soft_active.count(tok))
                        EV += ie.e.bytes;
            }
            spdlog::info("[{}] vram-registry: admission needs {:.1f} MiB, physical floor "
                         "{:.1f} MiB (resident {:.1f}, reserved {:.1f}, inflight {}); "
                         "deficit {:.1f} MiB, stale-evictable {:.1f} MiB",
                         device_.str(), room_needed/(1024.0*1024.0), avail/(1024.0*1024.0),
                         bytes_resident()/(1024.0*1024.0), reserved_bytes()/(1024.0*1024.0),
                         inflight_.load(std::memory_order_relaxed),
                         deficit/(1024.0*1024.0), EV/(1024.0*1024.0));

            // STEP 2 — STALE-ONLY eviction when stale alone covers the deficit
            // (never widen to soft before the structural-reject decision).
            if (EV >= deficit) {
                reserve_for(deficit, hard_active, soft_active, /*allow_soft=*/false);
                avail = available_bytes();   // re-polls the driver itself
            }

            // STEP 3 — capacity_if_idle BEFORE any soft eviction.
            if (room_needed > avail) {
                const std::size_t cap = capacity_if_idle(own_weights_bytes, hard_active);
                // capacity_if_idle already reserves own_weights, so compare the
                // ACTIVATION hold against it — comparing room_needed (=hold+own)
                // would double-count own_weights and wrongly reject fitting stages.
                if (hold_bytes > cap) {
                    // STRUCTURAL: won't fit even on a fully idle card → REJECT
                    // (reroute the job). Never evict soft for a doomed stage.
                    if (g_admission_reject.load(std::memory_order_relaxed) && !last_resort) {
                        spdlog::warn("[{}] vram-registry: REJECT — activation {:.1f} MiB > "
                                     "capacity_if_idle {:.1f} MiB (structural)",
                                     device_.str(), hold_bytes/(1024.0*1024.0),
                                     cap/(1024.0*1024.0));
                        return {AdmissionStatus::Rejected, VRAMReservation(),
                                hold_bytes - cap};
                    }
                    // else best-effort (sole-eligible card / reject disabled).
                } else {
                    // TRANSIENT contention: it WOULD fit idle. DEFER (re-queued,
                    // inputs untouched) until VRAM frees, bounded by max_defers.
                    if (g_admission_defer.load(std::memory_order_relaxed)
                        && defer_count < g_max_defers.load(std::memory_order_relaxed)
                        && !last_resort) {
                        return {AdmissionStatus::Deferred, VRAMReservation(), 0};
                    }
                    // Defer exhausted/disabled/last_resort → widen to soft.
                    reserve_for(room_needed - avail, hard_active, soft_active);
                    avail = available_bytes();   // re-polls the driver itself
                    if (room_needed > avail
                        && g_admission_reject.load(std::memory_order_relaxed) && !last_resort) {
                        return {AdmissionStatus::Rejected, VRAMReservation(),
                                room_needed - avail};
                    }
                }
            }
        }

        // STEP 3.5 — PHYSICAL defrag guard. Eviction frees `live`, but under
        // inflight>0 the freed segments stay POOLED (the trailing emptyCache is
        // skipped to protect a co-located sibling), so a CONTIGUOUS allocation can
        // still fail even though `avail` (which credits cached-free) looks fine —
        // this was the VAE-decode-under-churn throw class. If driver-visible free
        // is short of the room, return the pool to the driver now. It steals a
        // sibling's about-to-be-reused cached-free (it re-mallocs, ~ms), far
        // cheaper than the contiguous OOM + the backstop hard-teardown it prevents.
        {
            const std::size_t drv = refresh_drv_free_();
            std::size_t held;
            { std::shared_lock lk(mu_); held = reserved_bytes_ + pinned_workspace_bytes_; }
            const std::size_t phys_room = (drv > held) ? (drv - held) : 0;
            if (room_needed > phys_room) {
                const PoolLive pl = device_pool_live_bytes(device_);
                const std::size_t pool = pl.pool;
                const std::size_t live = pl.live;
                if (pool > live && (pool - live) >= kEmptyCacheMinReclaim) {
                    spdlog::info("[{}] vram-registry: defrag — physical {:.1f} MiB < "
                                 "needed {:.1f} MiB; returning {:.1f} MiB cached-free "
                                 "to the driver", device_.str(),
                                 phys_room / (1024.0 * 1024.0),
                                 room_needed / (1024.0 * 1024.0),
                                 (pool - live) / (1024.0 * 1024.0));
                    c10::cuda::CUDAGuard g(device_);
                    c10::cuda::CUDACachingAllocator::emptyCache();
                    refresh_drv_free_();
                    refresh_trapped_bytes();
                }
            }
        }
    }

    // Commit the transient reservation regardless of whether eviction fully
    // satisfied the deficit — an over-subscribed card still runs the stage
    // under with_oom_recovery, and the reservation keeps the NEXT admission
    // honest about what this stage is holding. inflight_ bumps so concurrent
    // siblings count this stage as occupancy (gating their emptyCache) and the
    // release path can decrement it.
    {
        std::unique_lock lk(mu_);
        reserved_bytes_ += hold_bytes;
    }
    if (hold_bytes > 0) {
        bump_inflight(+1);
    }
    return {AdmissionStatus::Admitted, VRAMReservation(this, hold_bytes), 0};
}

VRAMReservation GpuLedger::reserve_activation(
    std::size_t room_needed, std::size_t hold_bytes,
    const std::unordered_set<Token>& hard_active,
    const std::unordered_set<Token>& soft_active)
{
    // LEGACY wrapper — last_resort=true ⇒ admit_activation never returns
    // Deferred/Rejected ⇒ byte-identical best-effort behavior for existing
    // callers (the SDXL base/hires path). New callers use admit_activation.
    auto r = admit_activation(room_needed, hold_bytes, hard_active, soft_active,
                              /*own_weights_bytes=*/0, /*last_resort=*/true,
                              /*defer_count=*/0);
    return std::move(r.reservation);
}

VRAMReservation GpuLedger::reserve_aux(
    std::size_t bytes, const std::unordered_set<Token>& keep)
{
    // Admission for aux ops that bypass admit_activation (cross-GPU ESRGAN/VAE
    // decode, upscaler tiles). EVICTS-before-alloc so the op's FIRST malloc fits
    // (the OOM observer fires pre-throw, so reactive recovery alone can't keep
    // the "zero ALLOCATOR OOM throw" guarantee). reserve_for is pinned-safe — it
    // never evicts the JTP-3 tagger or any pinned entry; `keep` protects the aux
    // op's OWN resident weights.
    if (!device_.is_cuda() || budget_bytes() == 0 || bytes == 0) {
        return VRAMReservation(this, 0);
    }
    std::lock_guard<std::mutex> admit(admission_mu_);
    if (bytes > budget_bytes()) bytes = budget_bytes();   // can't hold more than the card

    std::size_t avail = available_bytes();   // re-polls the driver itself
    if (bytes > avail) {
        // Reclaim our own cached-free first (single-occupant), then evict.
        if (inflight_.load(std::memory_order_relaxed) == 0) {
            const PoolLive pl = device_pool_live_bytes(device_);
            const std::size_t cached_free = (pl.pool > pl.live) ? (pl.pool - pl.live) : 0;
            if (cached_free >= g_emptycache_min_reclaim.load(std::memory_order_relaxed)) {
                c10::cuda::CUDAGuard g(device_);
                c10::cuda::CUDACachingAllocator::emptyCache();
                // No explicit refresh_drv_free_() here: available_bytes() re-polls the
                // driver itself as its first action, so a second cudaMemGetInfo is pure
                // redundancy (the later poll wins regardless).
                avail = available_bytes();
            }
        }
        if (bytes > avail) {
            spdlog::info("[{}] vram-registry: reserve_aux needs {:.1f} MiB, physical "
                         "floor {:.1f} MiB; evicting {:.1f} MiB (pinned-safe)",
                         device_.str(), bytes / (1024.0 * 1024.0),
                         avail / (1024.0 * 1024.0), (bytes - avail) / (1024.0 * 1024.0));
            reserve_for(bytes - avail, keep, {});
        }
    }
    {
        std::unique_lock lk(mu_);
        reserved_bytes_ += bytes;
    }
    {
        bump_inflight(+1);
    }
    return VRAMReservation(this, bytes);
}

void GpuLedger::bump_inflight(int delta) {
    if (delta == 0) return;
    // The counter mutation and the clock update happen TOGETHER under
    // contend_mu_. They used to be separate — fetch_add outside the lock, then
    // note_inflight_delta(prev, prev+1) taking it — so two concurrent
    // transitions could apply their (prev -> now) pairs in the wrong order and
    // leave contend_level_ permanently disagreeing with inflight_, or stamp
    // contend_stamp_ backwards. This header already commits to the invariant
    // that "a metric that races is worse than useless"; it is what the billing
    // subtracts, and the boundary is crossed only a handful of times per stage
    // so the lock costs nothing.
    std::lock_guard lk(contend_mu_);
    const auto t = std::chrono::steady_clock::now();
    accrue_contention_locked(t, contend_level_);   // close the interval at the OLD level
    const int now = inflight_.fetch_add(delta, std::memory_order_relaxed) + delta;
    contend_level_ = now;
}

// FAIR-SHARE attribution, not a boolean "was anything else running".
//
// While N reservations are live on one card their kernels interleave on the
// hardware, so each stage gets roughly 1/N of the throughput: (N-1)/N of the
// elapsed time is the share lost to the others, and 1/N is genuinely this
// stage's own work. Accruing dt*(N-1)/N per interval is what makes a fully
// overlapped stage bill HALF its wall time as contention rather than all of it.
//
// A plain contended/not-contended clock is not enough. Two denoises that
// overlap for their entire 5.8 s would each bill 5.8 s of contention, clamp
// comp_ms to 0 and emit a zero-duration queue_stages row — the same useless
// telemetry as the wall-span bug, reached by a different route. Both stages
// plainly did work; each did about half of it per unit time.
void GpuLedger::accrue_contention_locked(
    std::chrono::steady_clock::time_point t, int level)
{
    if (contend_stamp_.time_since_epoch().count() != 0 && level >= 2) {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            t - contend_stamp_).count();
        if (dt > 0)
            contended_ns_ += static_cast<std::int64_t>(
                static_cast<double>(dt) * (level - 1) / level);
    }
    contend_stamp_ = t;
}

std::int64_t GpuLedger::contended_ms() const {
    std::lock_guard lk(contend_mu_);
    // Fold in the interval still OPEN at the current level, so sampling
    // mid-contention is honest. Without this a stage contended for its whole
    // life would see a zero delta and bill the contention as its own compute.
    const_cast<GpuLedger*>(this)->accrue_contention_locked(
        std::chrono::steady_clock::now(), contend_level_);
    return contended_ns_ / 1000000;
}

void GpuLedger::release_reservation(std::size_t bytes) {
    if (bytes == 0) return;   // no-op reservations never bumped inflight_
    {
        bump_inflight(-1);
    }   // pairs the hold_bytes>0 bump
    {
        std::unique_lock lk(mu_);
        reserved_bytes_ = (reserved_bytes_ > bytes) ? (reserved_bytes_ - bytes) : 0;
    }
    // Publish OUTSIDE mu_ (the subscriber re-runs placement — must not hold the
    // registry lock). EventBus is async (enqueue-and-return), so publishing from
    // ~VRAMReservation on the runner thread is race-free. Wakes any DEFERred stage.
    EventBus* bus = nullptr;
    {
        std::lock_guard lk2(g_vram_event_bus_mu);
        bus = g_vram_event_bus;
    }
    if (bus) bus->publish(ReservationReleased{
        device_.is_cuda() ? device_.index() : -1, bytes});
}

void VRAMReservation::release() {
    // Called from ~VRAMReservation, which is implicitly noexcept — so nothing here
    // may throw. pin() and release_reservation() both take registry locks, and
    // release_reservation publishes ReservationReleased on the EventBus, which runs
    // arbitrary subscriber code (JSON + WS serialization). Any of that can throw
    // under memory pressure, and a throw out of this destructor aborts the whole
    // daemon with no exception message — the "terminate called recursively" crash.
    //
    // Take ownership of the state and CLEAR IT FIRST, so that even if the calls
    // below fail we can't leave a half-released reservation that a later release()
    // would double-count (the reservation is move-only, but the dtor also runs
    // after a move-assignment released it).
    GpuLedger* reg = reg_;
    auto pins = std::move(pins_);
    const std::size_t bytes = bytes_;
    pins_.clear();
    reg_ = nullptr;
    bytes_ = 0;

    try {
        if (reg) {
            // audit HIGH #2: release the running stage's in-use pins so the components
            // (UNet + at-output LoRA) become evictable again now the forward is done.
            for (auto t : pins) reg->pin(static_cast<GpuLedger::Token>(t), false);
            if (bytes > 0) reg->release_reservation(bytes);
        }
    } catch (...) {
        // Deliberately silent — logging can allocate and throw too. Leaking the
        // ledger accounting for one stage is recoverable (the honest floor re-reads
        // physical free every admission); aborting the daemon is not.
    }
}

std::vector<GpuLedger::EntrySnapshot> GpuLedger::snapshot() const {
    const auto now = std::chrono::steady_clock::now();
    std::vector<EntrySnapshot> out;
    {
        std::shared_lock lk(mu_);
        out.reserve(entries_.size());
        for (const auto& [tok, ie] : entries_) {
            EntrySnapshot s;
            s.token        = tok;
            s.family       = ie.e.family;
            s.subkind      = ie.e.subkind;
            s.label        = ie.e.label;
            s.payload      = ie.e.payload;
            s.bytes        = ie.e.bytes;
            s.age_s        = std::chrono::duration<double>(now - ie.e.loaded_at).count();
            s.idle_s       = std::chrono::duration<double>(now - ie.e.last_used).count();
            s.access_count = ie.e.access_count;
            s.score        = score_entry(ie.e, ie.e.access_count, now);
            s.pinned       = ie.e.pinned;
            out.push_back(std::move(s));
        }
    }
    std::sort(out.begin(), out.end(),
              [](const EntrySnapshot& a, const EntrySnapshot& b){
                  return a.idle_s < b.idle_s;  // most recently used first
              });
    return out;
}

// ---------------------------------------------------------------------------
// Global per-device registry table — caches look up via this.
// ---------------------------------------------------------------------------

}  // namespace foxburrow
