#include "foxburrow/residency.hpp"
#include "foxburrow/cuda_allocator.hpp"   // the arena IS residency now
#include "foxburrow/gpu.hpp"
#include "foxburrow/torch.hpp"
#include "foxburrow/torch_ledger.hpp"
#include "foxburrow/video_preemption.hpp"
#include "foxburrow/video_encoder.hpp"   // nvenc_sessions_in_use (ctx ratchet quiescence)

#include "foxburrow/content_key.hpp"   // complete ContentKey for tokens_for/warm_bytes
#include "foxburrow/model.hpp"          // to_string(ModelSubkind) for key_matches_entry
#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpus.hpp"      // Gpus::instance() for reserve_stage_run
#include "foxburrow/planner_shadow.hpp"
#include "foxburrow/stage.hpp"     // dyncast in the vram map (stage progress)
#include "foxburrow/demand_tracker.hpp"   // heat for the eviction market
#include "foxburrow/eviction_market.hpp"
#include "foxburrow/shared_module_guard.hpp"   // unpoison_device on recovery

#include <cuda_runtime.h>
#include <nvml.h>
#include "foxburrow/runtime_tuning.hpp"
#include <filesystem>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <thread>   // bounded fence-settle sleep on the torch rung
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>   // ::getpid() for the NVML self-usage lookup

namespace foxburrow {

std::string_view to_string(GpuArch a) {
    switch (a) {
        case GpuArch::Pascal:    return "Pascal";
        case GpuArch::Volta:     return "Volta";
        case GpuArch::Turing:    return "Turing";
        case GpuArch::Ampere:    return "Ampere";
        case GpuArch::Ada:       return "Ada";
        case GpuArch::Hopper:    return "Hopper";
        case GpuArch::Blackwell: return "Blackwell";
        default:                 return "Unknown";
    }
}

GpuArch Gpu::arch_from_cc(int major, int minor) {
    int cc = major * 10 + minor;
    if (cc >= 120) return GpuArch::Blackwell;
    if (cc >= 90)  return GpuArch::Hopper;
    if (cc == 89)  return GpuArch::Ada;
    if (cc >= 80)  return GpuArch::Ampere;
    if (cc == 75)  return GpuArch::Turing;
    if (cc >= 70)  return GpuArch::Volta;
    if (cc >= 60)  return GpuArch::Pascal;
    return GpuArch::Unknown;
}

int Gpu::read_numa_node(int cuda_index) {
    // /sys/bus/pci/devices/<bus_id>/numa_node
    // bus_id from cudaDeviceGetPCIBusId is "0000:65:00.0"
    char busid[32]{};
    if (cudaDeviceGetPCIBusId(busid, sizeof(busid), cuda_index)
        != cudaSuccess) {
        return -1;
    }

    // Lowercase the bus id (sysfs paths use lowercase).
    for (auto* p = busid; *p; ++p) {
        if (*p >= 'A' && *p <= 'Z') *p = static_cast<char>(*p - 'A' + 'a');
    }

    std::string path = "/sys/bus/pci/devices/" + std::string(busid) + "/numa_node";
    std::ifstream f(path);
    if (!f) return -1;
    int node = -1;
    f >> node;
    // Linux returns -1 for devices on single-node systems. Map to 0 so
    // the scheduler treats it as "the only node" rather than "unknown".
    return node < 0 ? 0 : node;
}

Gpu::Gpu(int cuda_index, std::string uuid, std::string name,
         cudaDeviceProp props, EventBus* bus)
    : cuda_index_(cuda_index),
      uuid_(std::move(uuid)),
      name_(std::move(name)),
      props_(props),
      arch_(arch_from_cc(props.major, props.minor)),
      cc_(props.major * 10 + props.minor),
      numa_node_(read_numa_node(cuda_index)),   // NUMA is a PHYSICAL-device property
      bus_(bus) {}

// audit: move ctor/assignment DELETED (gpu.hpp) — they abandoned the running probe threads
// (UAF on the moved-from `this`) and mutated fields under a live thread. Gpu is pinned once
// probes start (stored as unique_ptr<Gpu>), so the definitions are removed.

void Gpu::stop_probes() {
    // Stop and JOIN both background probes, then drop the event-bus pointer.
    //
    // bus_ is a non-owning pointer to an EventBus that lives as an automatic in
    // main(), while the Gpus collection is a function-local static — so the
    // collection, and these threads with it, outlive the bus and are only torn
    // down during static destruction. Every function-local static created after
    // Gpus (the ModelCache pools, the asio pools, the model caches) is destroyed
    // FIRST, which can be seconds of cudaFree and thread joins, all of it with
    // the probes still ticking every 5 s against a dead bus. EventBus::publish is
    // unsafe even with no subscribers: it locks subs_mu_ before it can observe
    // that the list is empty.
    //
    // Order matters: flags, then JOIN, then null the pointer — so no thread can
    // still be inside publish() when bus_ changes. Idempotent, so ~Gpu can call
    // it unconditionally.
    nvml_stop_.store(true, std::memory_order_release);
    if (nvml_probe_thread_.joinable()) nvml_probe_thread_.join();
    recovery_probe_stop_.store(true, std::memory_order_release);
    if (recovery_probe_thread_.joinable()) recovery_probe_thread_.join();
    bus_ = nullptr;
}

Gpu::~Gpu() { stop_probes(); }

std::string Gpu::offline_reason() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return offline_reason_;
}

std::chrono::steady_clock::time_point Gpu::last_error_at() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return last_error_at_;
}

std::chrono::steady_clock::time_point Gpu::last_teardown_at() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return last_teardown_at_;
}

void Gpu::record_teardown() {
    std::lock_guard<std::mutex> lk(state_mu_);
    last_teardown_at_ = std::chrono::steady_clock::now();
}

std::size_t Gpu::total_vram_bytes() const {
    return static_cast<std::size_t>(props_.totalGlobalMem);
}

std::size_t Gpu::free_vram_bytes() const {
    c10::cuda::CUDAGuard guard(static_cast<int8_t>(cuda_index_));   // PHYSICAL device
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

std::size_t Gpu::reserved_vram_bytes() const {
    // Sum of cuDNN workspace budget + measured CUDA context overhead.
    // Both populated by Dispatcher::start once it has the per-card
    // INI knobs and an empty cudaMemGetInfo baseline.
    return cudnn_ws_bytes_.load(std::memory_order_acquire)
         + cuda_ctx_bytes_.load(std::memory_order_acquire);
}

void Gpu::set_reserved_overhead(std::size_t cudnn_ws_bytes,
                                std::size_t cuda_ctx_bytes) {
    cudnn_ws_bytes_.store(cudnn_ws_bytes, std::memory_order_release);
    cuda_ctx_bytes_.store(cuda_ctx_bytes, std::memory_order_release);
}

void Gpu::set_max_output_edge(int px) {
    max_output_edge_.store(px > 0 ? px : 0, std::memory_order_release);
}

int Gpu::max_output_edge() const noexcept {
    return max_output_edge_.load(std::memory_order_acquire);
}

// Residency is the arena's slot table. There is no separate record to consult,
// and no "has_ledger" question to ask: a card either has a carved arena or it
// does not, and that is the same fact.
bool Gpu::has_residency() const {
    return fb::FbCudaAllocator::instance().arena(device().index()) != nullptr;
}

// EXACT, not sampled. Every byte this counts is one we handed out ourselves, so
// there is no driver query to reconcile against and no off-ledger gap to fold
// in -- the two terms the old physical-floor math existed to correct for.
std::size_t Gpu::available_bytes() const {
    auto* a = fb::FbCudaAllocator::instance().arena(device().index());
    return a != nullptr ? a->admissible_bytes() : SIZE_MAX;
}

// The carved size of this card's arena. Was budget_bytes(), a name from when a
// "budget" was a cap the ledger set and then policed; it is now simply how big
// the arena is, which is why the accessor that survives is the one that says so.
std::size_t Gpu::arena_total_vram() const {
    auto* a = fb::FbCudaAllocator::instance().arena(device().index());
    return a != nullptr ? a->span().bytes : 0;
}

fb::Arena* Gpu::arena() noexcept {
    return fb::FbCudaAllocator::instance().arena(device().index());
}

const fb::Arena* Gpu::arena() const noexcept {
    return fb::FbCudaAllocator::instance().arena(device().index());
}

// No arena means no instrumentation, and "unknown" must not read as "needs
// eviction" -- a card that answered a large deficit here would be scored as the
// worst candidate on the burrow for the sole reason that we cannot see it.
std::size_t Gpu::would_need(std::size_t bytes) const {
    const auto* a = arena();
    return a != nullptr ? a->would_need(bytes) : 0;
}

bool Gpu::all_pinned() const {
    const auto* a = arena();
    return a != nullptr && a->all_pinned();
}

std::vector<ResidentComponent> Gpu::residency_snapshot() const {
    return residency_of(device().index()).snapshot();
}

// evict_for / recover_one_oom / has_evictable / hard_teardown are GONE, not
// ported. Each answered "what can I throw away to make this fit", which only
// needed asking because the allocator could not make room itself. It can now:
// a request that does not fit its band takes from the middle, and a weight slot
// displaces exactly its own occupant -- there is no subset to search for and no
// cascade to escalate through.

std::size_t Gpu::retire_tenant(const std::string& tenant) {
    return release_tenant_row(tenant) == RowRelease::gone ? 1 : 0;
}

Gpu::RowRelease Gpu::release_tenant_row(const std::string& tenant) {
    auto& r = residency_of(device().index());
    TenantId t = kNoTenant;
    for (const auto& e : r.snapshot()) {
        // Exact tenant match, forget_label's rule. No empty-tenant fallback:
        // adopt() populates e.tenant before storing and refuses empty labels
        // (audit A7 — the fallback branch was unreachable).
        if (e.tenant == tenant) { t = e.token; break; }
    }
    if (t == kNoTenant) return RowRelease::absent;
    bool forgot = false;
    (void)retire_row_and_vacate_(t, &forgot);
    return forgot ? RowRelease::gone : RowRelease::declined;
}

std::size_t Gpu::evict_foreign_video_dits(const std::string& keep_subkind) {
    // The video DiT subkinds. A new video engine adds its subkind here the day
    // it lands -- the same "bound by property, not by a list someone remembers"
    // rule the scheduler's kVideoFamilies group cap follows.
    static constexpr std::array<std::string_view, 2> kVideoDitSubkinds{
        "h3_dit", "ltx_dit"};
    std::size_t freed = 0;
    // Snapshot first: unload_model() mutates the residency, so iterate a copy.
    for (const auto& e : residency_snapshot()) {
        bool is_video_dit = false;
        for (const auto sk : kVideoDitSubkinds)
            if (e.subkind == sk) { is_video_dit = true; break; }
        if (!is_video_dit || e.subkind == keep_subkind) continue;
        // Token, not label: forget() runs the unload hook, which drops the
        // owner's module and frees the bytes -- and DECLINES (returns 0) if a
        // lane still forwards through it, so this can never free live memory.
        bool fg = false;
        const std::size_t got = unload_model(e.token, &fg);
        freed += got;
        if (got > 0)
            spdlog::info("[video-evict] dev={} retired foreign video DiT "
                         "'{}.{}' ({} MiB) so '{}' lands in the weights band",
                         device().index(), e.label, e.subkind, got >> 20,
                         keep_subkind);
        else if (fg)
            // A zero-byte GRANT is not a decline (r4 BLOCK-3, applied here
            // r5 ID-8): the row went, there was just nothing left to free.
            spdlog::info("[video-evict] dev={} foreign video DiT '{}.{}' "
                         "retired with 0 bytes to free", device().index(),
                         e.label, e.subkind);
        else
            spdlog::info("[video-evict] dev={} foreign video DiT '{}.{}' still "
                         "held — declined; '{}' may spill to the middle",
                         device().index(), e.label, e.subkind, keep_subkind);
    }
    return freed;
}

TenancyPins Gpu::pin(const std::vector<TenantId>& tenants) {
    return TenancyPins(device().index(), tenants);
}

TenancyPins Gpu::pin(const std::unordered_set<TenantId>& tenants) {
    return TenancyPins(device().index(),
                       std::vector<TenantId>(tenants.begin(), tenants.end()));
}

void Gpu::log_breakdown(std::string_view label) {
    auto* a = fb::FbCudaAllocator::instance().arena(device().index());
    if (a == nullptr) return;
    spdlog::info("[vram] {} — {}", label, a->describe());
    // ARENA-TRUTH map: the space's granule/VA layout plus the per-lane live
    // transients. The shadow-ledger rendering is deleted with the shadow.
    for (const auto& l : a->transient_map_lines())
        spdlog::info("[vram-tr]{}", l);
}

int Gpu::inflight_stages() const {
    return inflight_stages_.load(std::memory_order_relaxed);
}

std::int64_t Gpu::contended_ms() const {
    // Banked spans plus the OPEN one: a stage sampling this while the card is
    // still contended must see the time already elapsed, or a stage that was
    // contended for its whole life would read a delta of 0.
    // Both parts read under occ_mu_ (round-6): note_run_end banks the open
    // span into contended_ms_ and clears contended_open_ under this lock, so
    // a load taken before the lock could miss a span banked in between.
    std::lock_guard<std::mutex> lk(occ_mu_);
    std::int64_t ms = contended_ms_.load(std::memory_order_relaxed);
    if (contended_open_)
        ms += std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - contended_since_).count();
    return ms;
}

// The card is CONTENDED while two or more runs are live. Open the clock on
// the way past 2, bank the span and close it on the way back below 2.
void Gpu::note_run_begin() {
    std::lock_guard<std::mutex> lk(occ_mu_);
    const int prev = inflight_stages_.fetch_add(1, std::memory_order_relaxed);
    if (prev + 1 >= 2 && !contended_open_) {
        contended_since_ = std::chrono::steady_clock::now();
        contended_open_  = true;
    }
}

void Gpu::note_run_end() {
    std::lock_guard<std::mutex> lk(occ_mu_);
    const int prev = inflight_stages_.fetch_sub(1, std::memory_order_relaxed);
    if (prev - 1 < 2 && contended_open_) {
        contended_ms_.fetch_add(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - contended_since_).count(),
            std::memory_order_relaxed);
        contended_open_ = false;
    }
}

// ---------------------------------------------------------------------------
// Energy meter
// ---------------------------------------------------------------------------

void Gpu::energy_reset() {
    std::lock_guard<std::mutex> lk(energy_mu_);
    energy_ring_.assign(kEnergyRing, EnergySample{});
    energy_head_  = 0;
    energy_count_ = 0;
}

void Gpu::energy_sample(std::int64_t wall_ms, std::uint64_t uj) {
    std::lock_guard<std::mutex> lk(energy_mu_);
    energy_ring_[energy_head_] = EnergySample{
        wall_ms, uj, inflight_stages_.load(std::memory_order_relaxed)};
    energy_head_ = (energy_head_ + 1) % kEnergyRing;
    if (energy_count_ < kEnergyRing) ++energy_count_;
}

std::optional<std::int64_t> Gpu::energy_uj_between(std::int64_t start_ms,
                                                    std::int64_t end_ms) const {
    if (end_ms <= start_ms) return std::nullopt;
    std::lock_guard<std::mutex> lk(energy_mu_);
    if (energy_count_ < 2) return std::nullopt;
    // Oldest sample first. The ring is written head-forward, so the oldest
    // live entry sits at head when full, at 0 otherwise.
    const std::size_t oldest =
        energy_count_ == kEnergyRing ? energy_head_ : 0;
    auto at = [&](std::size_t i) -> const EnergySample& {
        return energy_ring_[(oldest + i) % kEnergyRing];
    };
    // A window that begins before the sampler's memory cannot be metered
    // honestly -- refuse rather than under-report.
    if (start_ms < at(0).wall_ms) return std::nullopt;

    // INTEGER ARITHMETIC, deliberately. Over each pair of consecutive
    // samples: the microjoules that pair spans, times the milliseconds of
    // the pair's interval that fall inside the window, over the interval's
    // milliseconds, over the runs live at the start of the interval. Equal
    // split among concurrent runs: the meter cannot see which kernel drew
    // what, and equal shares are the one attribution whose per-row sum
    // equals the card's real draw. uJ x ms fits comfortably in 64 bits (a
    // 600 W card over a 100 ms sample draws 6e7 uJ; times that interval is
    // 6e9, and the sample cadence bounds both factors).
    std::uint64_t uj = 0;
    std::uint64_t covered_ms = 0;               // window-ms some sample interval spanned
    std::uint64_t last_duj = 0, last_dt = 0;   // newest real interval, for the tail (dt 0 = none)
    for (std::size_t i = 0; i + 1 < energy_count_; ++i) {
        const EnergySample& a = at(i);
        const EnergySample& b = at(i + 1);
        if (b.wall_ms <= a.wall_ms) continue;
        const std::uint64_t duj = b.uj >= a.uj ? b.uj - a.uj : 0;
        const std::uint64_t dt  = static_cast<std::uint64_t>(b.wall_ms - a.wall_ms);
        last_duj = duj; last_dt = dt;
        const std::int64_t lo = std::max(start_ms, a.wall_ms);
        const std::int64_t hi = std::min(end_ms,   b.wall_ms);
        if (hi <= lo) continue;
        const std::uint64_t inside = static_cast<std::uint64_t>(hi - lo);
        const std::uint64_t runs   = static_cast<std::uint64_t>(std::max(1, a.runs));
        uj += duj * inside / dt / runs;
        covered_ms += inside;
    }
    // The row is published at stage end, up to one sample period after the
    // newest sample: cover that sliver at the newest interval's rate rather
    // than drop it. Anything longer than a couple of periods means the
    // sampler is not keeping up, and that tail is left unmetered.
    // No real interval was ever traversed (every sample shares one wall
    // ms): there is no rate to extrapolate at, and counting the tail as
    // covered would answer 0 uJ for a window nothing measured.
    const EnergySample& newest = at(energy_count_ - 1);
    if (last_dt > 0 && end_ms > newest.wall_ms) {
        const std::int64_t tail_end = std::min(end_ms, newest.wall_ms + 250);
        const std::int64_t lo       = std::max(start_ms, newest.wall_ms);
        if (tail_end > lo) {
            const std::uint64_t inside = static_cast<std::uint64_t>(tail_end - lo);
            const std::uint64_t runs   = static_cast<std::uint64_t>(std::max(1, newest.runs));
            uj += last_duj * inside / last_dt / runs;
            covered_ms += inside;
        }
    }
    // NOTHING COVERED IS "NOT MEASURED", NOT ZERO. A window that begins
    // after the newest sample plus the tail allowance -- the sampler
    // stalled, or fell behind -- has no data behind it, and returning 0
    // would file the row as "drew nothing". The contract at the call site
    // is that an unmetered row is NULL.
    if (covered_ms == 0) return std::nullopt;
    return static_cast<std::int64_t>(uj);   // the counter's own unit; nothing rounded
}

int Gpu::foreign_aux_inflight() const {
    return foreign_aux_.load(std::memory_order_relaxed);
}

// A foreign forward is one that runs on this card without going through a
// stage — the tagger on the asio pool, an http_server thread. It still has to
// be counted, because a slot refill must not land while one is mid-flight.
Gpu::ForeignScope::ForeignScope(Gpu& g) : card_(&g) {
    g.foreign_aux_.fetch_add(1, std::memory_order_relaxed);
}

Gpu::ForeignScope::~ForeignScope() {
    if (card_ != nullptr) card_->foreign_aux_.fetch_sub(1, std::memory_order_relaxed);
}

std::shared_mutex& Gpu::quiesce_mu() { return quiesce_mu_; }

// register_model / forget_model speak to the arena's slot table, which IS
// residency. reserve_pinned_workspace and pinned_workspace_bytes are gone: the
// workspace is a band the arena carves, not bytes a caller sets aside, and
// cacheInfo grants it a constant. estimate_eviction is gone too -- see
// residency.hpp; can_ever_fit and would_need answer both halves of it.
TenantId Gpu::register_model(ComponentTenancy e) {
    return residency_of(device().index()).adopt(std::move(e));
}

void Gpu::forget_model(TenantId t) {
    // Retirement invariant (D3): row retirement implies span vacation.
    (void)retire_row_and_vacate_(t);
}

// Both stage-entry helpers used to do the same three things: compute a byte
// target, evict down to it, and pin the keep set. Only the third survives.
//
// The first two were an eviction ladder run from OUTSIDE the allocator, which
// is the arrangement this whole rewrite removes. They also could not be right:
// evict_for(n) freed n unconditionally with no free-room check, so passing the
// full target cleared resident weights on every stage even when the card was
// roomy -- and reclaim_pool_if_tight existed to undo the fragmentation that
// churn caused. The arena makes room when a request needs it and coalesces its
// own free blocks, so both the ladder and its cleanup are gone.
//
// What is left is pinning, which was always the part that mattered: a pinned
// slot refuses refill, so a component cannot be swapped out from under a stage
// that is still reading it.

void log_vram_inventory(int device, const char* why) {
    // Rate limit: an OOM storm should print the picture once, not 260 times.
    static std::mutex mu;
    static std::chrono::steady_clock::time_point last[16];
    {
        std::lock_guard<std::mutex> lk(mu);
        const auto now = std::chrono::steady_clock::now();
        const int d = (device >= 0 && device < 16) ? device : 0;
        if (now - last[d] < std::chrono::seconds(2)) return;
        last[d] = now;
    }

    Gpu& card = Gpus::instance().card(device);
    auto snap  = card.residency_snapshot();
    std::sort(snap.begin(), snap.end(),
              [](const ResidentComponent& a, const ResidentComponent& b) {
                  return a.bytes > b.bytes;
              });

    std::size_t named = 0;
    // Diagnostic first (r-pc audit): the measured policy-pinned total, so
    // any future admission term that wants to subtract "pinned weights" is
    // sized from a number the log has already shown to be what it is —
    // only the tagger/upscaler/bgremover caches can mint the flag today.
    spdlog::warn("[vram-inventory] dev={} ({}) — {} named resident "
                 "component(s), policy-pinned total {} MiB:",
                 device, why, snap.size(),
                 card.policy_pinned_bytes(std::string{}) >> 20);
    for (const auto& s : snap) {
        named += s.bytes;
        spdlog::warn("[vram-inventory]   {:>8.0f} MiB  {}{}{} idle={:.0f}s",
                     s.bytes / (1024.0 * 1024.0), s.tenant,
                     s.pinned ? "  [PINNED]" : "",
                     s.policy_pinned ? " [policy]" : "", s.idle_s);
    }

    // (The per-lifetime unnamed rollup this printed is superseded by the map
    // below, which names every extent off its live owner object.)
    std::size_t unnamed = 0;
    for (const auto& r : fb::Tracer::instance().live_breakdown(device))
        unnamed += r.bytes;

    std::size_t stock_alloc = 0, stock_resv = 0;
    if (auto* fa = fb::FbCudaAllocator::instance().stock()) {
        const auto st = fa->getDeviceStats(static_cast<c10::DeviceIndex>(device));
        stock_alloc = static_cast<std::size_t>(st.allocated_bytes[0].current);
        stock_resv  = static_cast<std::size_t>(st.reserved_bytes[0].current);
    }
    std::size_t free_b = 0, total_b = 0;
    {
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(device));
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            free_b = total_b = 0;
            cudaGetLastError();
        }
    }
    const char* occ = "";
    std::string occ_s;
    if (auto* a = card.arena()) { occ_s = a->occupancy(); occ = occ_s.c_str(); }
    spdlog::warn("[vram-inventory]   totals: named={} MiB, unnamed-live={} MiB, "
                 "stock alloc={}/resv={} MiB, driver free={}/{} MiB",
                 named >> 20, unnamed >> 20, stock_alloc >> 20,
                 stock_resv >> 20, free_b >> 20, total_b >> 20);
    spdlog::warn("[vram-inventory]   arena: {}", occ);

    // EVERY SLOT, EVERY TIME (owner requirement 2026-09-01): the summary
    // "slots=N (X MiB)" is useless in a postmortem — the canary cascade
    // needed to know WHOSE 13 slots held 47 GiB and whether their residency
    // rows were alive, and the log could not say. ORPHAN? marks an occupied
    // slot whose tenant has no row in the residency snapshot: such a slot is
    // invisible to every evictor and is the prime unevictable-bytes suspect.
    if (auto* ar = card.arena()) {
        std::set<std::string> row_names;
        for (const auto& s : snap) row_names.insert(s.tenant);
        const auto slots = ar->slot_inventory();
        spdlog::warn("[vram-slots] dev={} — {} slot(s):", device, slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& sl = slots[i];
            spdlog::warn("[vram-slots]   #{:<2} base={:#x} cap={:>6.0f} MiB "
                         "used={:>6.0f} MiB pins={} gen={} band={} {}{}",
                         i, sl.base,
                         sl.capacity / (1024.0 * 1024.0),
                         sl.used / (1024.0 * 1024.0),
                         sl.pins, sl.generation,
                         sl.middle_band ? "middle" : "weights",
                         sl.tenant.empty() ? std::string("<VACANT>")
                                           : sl.tenant,
                         (!sl.tenant.empty() && !row_names.count(sl.tenant))
                             ? "  ** ORPHAN? (no residency row) **"
                             : "");
        }
    }

    // THE MAP — VRAM left to right, every extent NAMED. Owners are the real
    // objects (model.name read live; a Stage prints its progress), free holes
    // and event-parked frees are labeled as themselves, and "unknown" is an
    // attribution BUG to fix, not an acceptable answer.
    for (const auto& line : vram_map_lines(device))
        spdlog::warn("[vram-map] {}", line);
}

// Step d map-source switch ([defaults] fb_map_source): default false =
// Tracer renders the authoritative map; true = the shadow Ledger does.
// Flipped only by config, only after the map-ab gate's window is clean.

std::vector<std::string> vram_map_lines(int device) {
    std::vector<std::string> out;
    Gpu& card = Gpus::instance().card(device);
    auto* arena = card.arena();
    // The map serves from the ARENA itself now (the shadow Ledger rendering
    // is deleted with the shadow): the space's granule/VA layout, the slot
    // table, and the per-lane live transients.
    const std::size_t budget_mb =
        (arena != nullptr && arena->carved()) ? arena->span().bytes >> 20
                                              : 0;
    out.push_back("VRAM dev=" + std::to_string(device) +
                  " (budget " + std::to_string(budget_mb) +
                  " MiB, VMM source) is holding:");
    if (arena != nullptr && arena->carved()) {
        auto lines = arena->transient_map_lines();
        out.insert(out.end(), std::make_move_iterator(lines.begin()),
                   std::make_move_iterator(lines.end()));
    }
    return out;
}

// Evict unpinned BAND-BACKED tenants until the card can serve `need`.
//
// make_room's reclaim ladder walks the arena's SLOT table only, and the
// families that hand-place their tensors (H3, LTX — mixed-dtype checkpoints
// no uniform walk can lay out) have no slots at all: measured on a solo H3,
// `stage reserve need=15865 MiB` against `slots=0` freed nothing, the middle
// band stayed 21 GiB live with the PREVIOUS stages' encoders, and the DiT's
// own forward transients starved. This is the admitted-stage half of the
// D67 fix: the reserve path can now displace anything residency holds
// unpinned — market-priced order (bytes × heat, see below) — while the keep
// set (about to be pinned, not yet) is never named a victim.
// `hot_spared_bytes`, when non-null, receives the Σ bytes of unpinned
// residents the HOT VETO (idle < 5 s) kept off every eviction path here —
// bytes that are structurally present but reachable only via the torch
// (whose stream drain is the one sequencing that makes displacing a hot
// tenant safe). The reserve path subtracts them when deciding whether the
// torch rung must fire (audit r4 MEDIUM: counting them as obtainable made
// the terminal rung unreachable exactly when the veto was what starved the
// ask, and the stage proceeded hopefully into a mid-forward OOM bounce).
static std::size_t evict_unpinned_for(Gpu& card, std::size_t need,
                                      const std::unordered_set<TenantId>& keep,
                                      std::size_t* hot_spared_bytes = nullptr) {
    std::size_t freed = 0;
    if (hot_spared_bytes != nullptr) *hot_spared_bytes = 0;
    if (card.available_bytes() >= need) return freed;

    const auto covered = [&] {
        const auto* arena = card.arena();
        return arena ? arena->admissible_after_fences() : card.available_bytes();
    };
    auto snap = card.residency_snapshot();
    // THE MARKET (P3 §5.3, wired): price = bytes × heat, selection by
    // market::price_cover — the same brain Ledger::price_eviction uses, so
    // the daemon and the Ledger can never disagree about whom to displace.
    //
    // Heat is the measured demand signal, not a comment's guess:
    //   demand  — DemandTracker's decay-weighted request rate for the
    //             tenant's LABEL (local submits + bot-side hints; the demand
    //             key and ResidentComponent::label are both the model stem).
    //   recency — exp2(-idle_s / 60): a tenant touched seconds ago is a
    //             guaranteed re-buy over the link (half-life 60 s), one idle
    //             for five minutes is a probable-never reload (~3%). This
    //             generalises the old cold-before-hot cliff: 31 s idle and
    //             300 s idle used to price identically; now they don't.
    // The 0.1 base keeps zero-demand tenants ordered by size×recency rather
    // than collapsing to free; the 1e-3 floor keeps prices comparable.
    auto& dt = DemandTracker::instance();
    std::vector<const ResidentComponent*> elig;
    std::vector<market::Cand>             cands;
    std::vector<market::Cand>             quote_cands;   // r5 B2: hot = bytes 0
    for (const auto& s : snap) {
        if (s.pinned || keep.count(s.token) != 0) continue;
        const double demand  = s.label.empty() ? 0.0 : dt.demand(s.label);
        const double recency = std::exp2(-s.idle_s / 60.0);
        double heat = std::max(1e-3, (0.1 + demand) * recency);
        // VIDEO-state card: every non-video generate tenant is FREE to evict
        // (owner: do not spend effort saving SDXL on a video card). Reuses
        // the market's existing 1e-3 floor — no new constant.
        if (card.video_state() == Gpu::CardVideoState::Video) {
            const auto tf = family_from_string(s.family);
            if (tf != ModelFamily::Unknown && !family_is_video(tf)) heat = 1e-3;
        }
        // Idle floor as VETO (supersedes r5 B2's price-only reading). A
        // tenant touched within the last beat is in — or seconds past — its
        // load->pin window: kernels against its weights are enqueued or
        // about to be, and its pin has not landed yet. r5 B2 let the
        // BACKSTOP still reach it ("last rung before a torch"), and that
        // rung is exactly what evicted a CLIP-L 20 ms after a peer lane
        // loaded it, with encode kernels queued — the vacate went
        // host-immediate and the eventual cuMemUnmap under the in-flight
        // read killed the CUDA context (one of the five prod context
        // deaths). So hot tenants are hidden from the market (bytes=0 twin,
        // which both price_cover branches skip) AND skipped by the backstop
        // walk below. When only hot tenants remain, this path fails short
        // and the caller's ladder escalates to the torch — which kills the
        // jobs those kernels belong to and drains their lane streams
        // (torch_card) before residency is reclaimed, the one sequencing
        // that makes displacing a hot tenant safe. heat=1e9 survives as the
        // marker the skip keys on (and keeps Σ bytes×heat finite).
        //
        // CONSIDERED AND REJECTED: exempting the requesting job's OWN
        // just-used components from this veto (the h3 incident's shape — its
        // 25.9 GiB text encoder, idle 0.3 s, hot-vetoed against its own
        // dit_sample). The safety argument would need "no other lane can be
        // in this tenant's load->pin window", and nothing here can prove
        // that: the snapshot's idle_s is LABEL-level, not lane-level, this
        // function does not know which lane last touched the tenant, and
        // co-residency caps (video:1) are config, not structure — a config
        // edit would silently turn the exemption unsound into exactly the
        // context-death class the veto exists for. The real fix lives where
        // the knowledge lives: the pipeline releases its own finished
        // components BEFORE the stage reserve (MinimaxH3Pipeline::
        // release_for_dit_sample, called from the decomposer), so its own
        // tenants are gone rather than exempted.
        //
        // The families that DELIBERATELY keep those components store-warm
        // (LTX: tae reused at decode, gemma by the next job — a release
        // hoist would destroy wanted warmth) are handled ELSEWHERE, and
        // still not by weakening this veto: reserve_stage_run's
        // SELF-SACRIFICE rung lets the stage name its own warm tenants
        // sacrificial, and converts them only when the alternative is the
        // torch — after a torch-identical lane-stream drain, through the
        // same decline-honouring unload. The veto here stays absolute.
        const bool hot = s.idle_s < 5.0;
        if (hot) heat = 1e9;
        if (hot && hot_spared_bytes != nullptr) *hot_spared_bytes += s.bytes;
        elig.push_back(&s);
        cands.push_back({s.bytes, heat});
        quote_cands.push_back({hot ? std::uint64_t{0} : s.bytes, heat});
    }
    const std::size_t deficit =
        need - std::min(need, covered());
    const market::Quote quote = market::price_cover(deficit, quote_cands);
    if (!quote.picks.empty()) {
        spdlog::info("[{}] eviction market: ask={:.0f} MiB quoted {} tenant(s) "
                     "covers={:.0f} MiB price={:.1f}",
                     card.device().str(), deficit / (1024.0 * 1024.0),
                     quote.picks.size(), quote.covers / (1024.0 * 1024.0),
                     quote.price / (1024.0 * 1024.0));
    }
    auto try_unload = [&](const ResidentComponent& s, double heat) {
        bool fg = false;
        const std::size_t got = card.unload_model(s.token, &fg);
        freed += got;
        // A GRANTED unload (even a zero-byte row) empties a weight slot whose
        // granules only become reusable once the slot VACATES; without this
        // soft reap the early-exit test `available_bytes() >= need` never
        // sees the bytes and the loop keeps evicting past what it needed.
        if (fg)
            if (auto* a = card.arena()) (void)a->reap_free_slots();
        if (got > 0) {
            spdlog::info("[{}] reserve evict: dropped {} ({:.0f} MiB, "
                         "heat={:.3f}) for the stage's working set",
                         card.device().str(), s.tenant,
                         got / (1024.0 * 1024.0), heat);
        }
    };
    std::vector<char> quoted(cands.size(), 0);
    for (const std::size_t i : quote.picks) {
        if (covered() >= need) break;
        quoted[i] = 1;
        try_unload(*elig[i], cands[i].heat);
    }
    // Backstop beyond the quote: a quoted victim may DECLINE (holders_on — a
    // live forward still reads it) and an unload's measured frees can
    // undershoot the snapshot's bytes. Walk the remaining pool cheapest-heat
    // first until the need is met; an empty quote (structural) lands here too
    // and evicts best-effort.
    //
    // HOT IS A VETO HERE TOO (the heat=1e9 class, idle < 5 s): see the veto
    // comment at the heat computation above. Displacing a tenant whose
    // kernels are enqueued is only safe on the torch path, where the streams
    // are drained first; this path never does that, so it spares them and
    // lets the caller escalate.
    std::vector<std::size_t> rest;
    for (std::size_t i = 0; i < cands.size(); ++i)
        if (quoted[i] == 0) rest.push_back(i);
    std::sort(rest.begin(), rest.end(), [&](std::size_t a, std::size_t b) {
        return cands[a].heat < cands[b].heat;
    });
    for (const std::size_t i : rest) {
        if (covered() >= need) break;
        if (cands[i].heat >= 1e9) {
            spdlog::info("[{}] reserve evict (BACKSTOP, hot): sparing {} "
                         "({:.0f} MiB, idle {:.1f}s < 5s — load->pin window); "
                         "shortfall escalates instead of evicting it",
                         card.device().str(), elig[i]->tenant,
                         elig[i]->bytes / (1024.0 * 1024.0), elig[i]->idle_s);
            continue;
        }
        try_unload(*elig[i], cands[i].heat);
    }
    // hot_spared only means anything when this pass ENDED SHORT — if the
    // cold evictions met the need, the veto starved nothing, and reporting
    // the (untouched) hot bytes would fire the caller's torch rung against
    // a card that has the room.
    if (hot_spared_bytes != nullptr && covered() >= need)
        *hot_spared_bytes = 0;
    return freed;
}

namespace {
thread_local const StageCtx* t_stage_ctx = nullptr;
}
const StageCtx* current_stage_ctx() noexcept { return t_stage_ctx; }
void set_current_stage_ctx(const StageCtx* c) noexcept { t_stage_ctx = c; }

// R1: the vmm ladder's immediate-reclamation hook. Runs on the allocating
// lane thread with no vmm/arena lock held (VmmSpace contract). Reuses the
// reserve path's market-priced eviction — daemon and hook cannot disagree
// about whom to displace. Never sleeps, never polls the driver.
void vmm_fence_sweep(int cuda_dev) noexcept {
    try {
        if (auto* ar = fb::FbCudaAllocator::instance().arena(cuda_dev))
            ar->sweep_slot_fences();
    } catch (...) {}
}

std::size_t vmm_immediate_reclaim(int cuda_dev, std::size_t need) {
    if (!Gpus::initialised()) return 0;
    Gpu& card = Gpus::instance().card(cuda_dev);
    if (!card.has_residency()) return 0;
    // Target = current free + the ask: evict_unpinned_for early-exits on
    // available_bytes() >= need, so the ask is expressed beyond what is
    // already free. Empty keep set: accepted work outranks every warm
    // tenant (owner ruling R3); pins still refuse on their own.
    // Honor the executing stage's about-to-pin keep set (audit C10): the
    // reserve path publishes it for exactly its make_room window, closing
    // the load->pin gap where an empty-keep reclaim could evict the very
    // components the stage is about to pin (self-eviction = pointless
    // reload). Outside that window the set is null and R3 applies in full.
    const StageCtx* sc = current_stage_ctx();
    const std::unordered_set<TenantId> empty_keep;
    const auto& keep = (sc && sc->keep) ? *sc->keep : empty_keep;
    const std::size_t freed =
        evict_unpinned_for(card, card.available_bytes() + need, keep);
    // SOFT-REAP the slots the eviction just emptied (audit follow-up): an
    // evicted weight slot's granules only become harvest fodder once the
    // slot VACATES — without this the freed bytes sat occupied-by-nothing
    // until some later refusal reaped them, and the very retry this hook
    // exists to fund could still miss.
    if (freed > 0) {
        try {
            if (auto* ar = fb::FbCudaAllocator::instance().arena(cuda_dev)) {
                (void)ar->reap_free_slots();   // soft: vacate, keep VA
                // (The fence sweep is NOT here. reap_free_slots sweeps before
                // it reaps; the only sweep this hook adds is on the freed==0
                // branch below, and the argument for it lives there.)
                // ---- HISTORICAL NOTE — DO NOT ACT ON IT. It argues for a
                // post-reap sweep here; that sweep was tried and removed. A
                // fence's readiness set is one event per LIVE LANE STREAM
                // (record_vacate_events_locked_), so a sweep microseconds
                // after the reap sees NotReady on any busy peer stream and
                // lifts nothing. The refusal shape it cites (idle=8064 MiB
                // beside a 576 MiB ask) is now answered where it belongs:
                // the budget rung classifies it Reason::fence_blocked and the
                // runner re-queues instead of torching. Kept for the incident
                // record only. ----
                // SWEEP AFTER THE REAP, NOT ONLY BEFORE IT. reap_free_slots
                // lifts what EARLIER vacates already allow and then arms a
                // FRESH fence over the slot it just vacated — the very
                // granules this reclaim exists to hand the caller. Without a
                // second sweep those granules are fence-blocked for the whole
                // retry: harvest_idle_locked_ skips them, the rung finds "no
                // idle granule to self-trim", and the ask is refused while the
                // census reports gigabytes idle (maltose 2026-09-04, refusals
                // carrying idle=8064 MiB / vacant_backed=4898 MiB beside a
                // 576 MiB ask and driver_free=47 MiB). The half-fix is what
                // the comment above meant by "could still miss".
                //
                // NOT A WAIT (owner ruling R1, no waiting after acceptance):
                // sweep_slot_fences is a cudaEventQuery per parked event, so
                // there is no GPU wait. It does re-take the arena mu_, so it
                // can block on a peer's alloc under contention — one more
                // acquisition on a hook that has already taken that lock once
                // per eviction candidate above (evict_unpinned_for re-reads
                // available_bytes() -> admissible_bytes() on every pick, and
                // each unload's retire_row_and_vacate_ takes it twice more,
                // via tenant_slot_identity and evict_tenant_exact) plus once
                // in reap_free_slots. This is the cheapest of them. "Nothing
                // blocks" would be too strong; nothing sleeps and nothing
                // waits on the device.
                //
                // AND IT OFTEN LIFTS NOTHING. Read this before believing the
                // sweep is what recovers the bytes. A fence's readiness set is
                // NOT the evicted tenant's own kernels — record_vacate_events_
                // locked_ records one event per DISTINCT LIVE LANE STREAM on
                // the device, so the fence lifts only when every lane has
                // drained past the vacate. Called microseconds after the reap,
                // from an allocating lane thread while peer lanes are mid-
                // forward, most queries return cudaErrorNotReady and the fence
                // stands. The first draft of this comment claimed the opposite
                // and was wrong.
                //
                // It is kept because it is nearly free and monotone on every
                // branch but one: it lifts or leaves a fence, never arms one.
                // The exception is sweep_slot_fences_locked_'s errored branch
                // — an event query returning anything other than success or
                // not-ready — which QUARANTINES the span's idle granules and
                // THEN lifts the now-redundant fence, so the bytes leave the
                // idle census instead of returning to it. That branch means a
                // dying context, and this site is
                // capture-gated via reclaim_now, so it is no more reachable
                // here than at the sweep's other callers. When the peers HAVE
                // drained (a stage boundary, an idle
                // neighbour, a single-lane card) it lifts the fence in the
                // same call and the retry this hook exists to fund gets its
                // own product instead of refusing beside it. It is an
                // opportunistic recovery, not the cure. The cure is narrowing
                // the readiness set to streams that could actually have read
                // the span, which is a correctness-critical change to the
                // context-death class and does not belong in this fix.
                //
                // (end historical note — see its header for why the sweep
                // it argues for is not here and where that shape is answered.)
            }
        } catch (...) {}
    }
    // THE POST-REAP FENCE SWEEP, and when it runs. A fence's readiness set
    // is one event per distinct live lane stream (record_vacate_events_
    // locked_), so a sweep microseconds after the reap that armed it lifts
    // nothing in the common case — the first draft of this comment claimed
    // the opposite and was wrong. Its value is on the freed == 0 branch:
    // with every resident pinned or hot-vetoed, evict_unpinned_for returned
    // nothing, NO reap ran, and so NO sweep ran either — a fence an EARLIER
    // vacate armed may then be the only thing between this ask and
    // gigabytes of idle, and this is the only call that lifts it. On the
    // freed > 0 branch reap_free_slots already swept (before reaping), so a
    // second sweep would be one more mu_ acquisition and a cudaEventQuery
    // per parked event under it, on every reclaim round, for the lift the
    // pre-reap sweep just made. Not a wait: no GPU sync, no sleep; it does
    // take the arena mu_ once.
    if (freed == 0) {
        try {
            if (auto* ar = fb::FbCudaAllocator::instance().arena(cuda_dev))
                ar->sweep_slot_fences();
        } catch (...) {}
    }
    // Stock flush ONLY when eviction produced nothing (audit C10): torch's
    // stock emptyCache is process-wide across all cards, and calling it per
    // starved rung on a nine-card host is the 2c78656 stall shape. On a
    // carved device the stock is near-empty by design (any stock_falls
    // delta is a bug report), so this is a last-resort scrape, not a rung.
    if (freed == 0) {
        try { fb::FbCudaAllocator::instance().emptyStockCache(); } catch (...) {}
    }
    return freed;
}

TenancyPins reserve_stage_run(torch::Device dev, const char* family,
                              const char* stage, std::size_t need,
                              const std::unordered_set<TenantId>& keep,
                              std::size_t /*churn_floor*/,
                              const std::unordered_set<TenantId>& sacrificial)
{
    if (need == 0) return {};
    Gpu& card = Gpus::instance().card(dev.index());
    if (!card.has_residency()) return {};

    // MAKE ROOM FIRST, THEN PIN.
    //
    // `need` arrived here from the very beginning and was READ ONLY to test it
    // against zero. Every caller computed its working set, passed it in, and the
    // function pinned the keep set and returned -- so the three families that
    // use this entry point (Anima, LTX, H3) never asked the card for room at
    // all. The sibling reserve_for_stage has always done it, and says why: a
    // stage knows its working set before it pins anything, and that is the only
    // moment the card is still negotiable. Once every concurrent stage has
    // pinned what it needs, a later reclaim finds nothing and the allocation
    // falls through to stock.
    //
    // MEASURED on Glucose. ltx_dit_sample declares keep={LtxDit} and needs
    // ~17.7 GiB of live activations (live_peak=17713MiB). Meanwhile ltx_gemma
    // (8,845 MiB), ltx_connector (3,076 MiB) and ltx_tae (1,385 MiB) sat
    // resident from earlier stages -- unpinned, evictable, and never asked to
    // leave, because nothing on this path ever called make_room. The sample
    // then OOM'd on a card carrying ~13 GiB of components it was not using, and
    // LTX ran at a ZERO percent completion rate: 40 stages, 12 failed jobs, and
    // exactly one [rtt] completion line in six minutes, that one being SDXL.
    //
    // Order is the correctness argument, not a preference. Reclaim must run
    // while this stage's own keep set is still UNPINNED-and-resident? No -- the
    // opposite: make_room runs BEFORE card.pin so the eviction planner is free
    // to displace the PREVIOUS stage's leftovers, and the pin that follows then
    // protects only what this stage declared. Pinning first would make our own
    // keep set immovable (correct) AND leave the leftovers pinned by nobody yet
    // un-reclaimed (the bug), because the allocation that triggers reclaim
    // happens later, inside the forward, when it is already too late to fail
    // gracefully.
    // P2: the book's verdict FIRST, because it also answers what to make room
    // for. The declared `need` is a static under-estimate for exactly the
    // families that OOM (D55 — video costs modeled post-tiling); the profiler
    // has measured the real peak. Evicting for max(declared, measured) is
    // what turns "reserve, then starve mid-forward" into "reserve, and the
    // room is actually there" — observed on H3: make_room(declared) left
    // 20 GiB of prior tenants resident and the DiT's own transients fell
    // through to a stock that had nothing.
    ShadowVerdict verdict{};
    if (dev.is_cuda())
        verdict = planner_shadow_observe(dev.index(), family, stage, need, card);
    const std::size_t room_ask = std::max(need, verdict.working_set);

    // GRANT-SAFE SPAN (the ensure_vram_for_stage twin, same measured leak):
    // the book granted at observe; a throw before adoption — make_room's
    // CUDA path, an eviction hook — leaked it, and the video families'
    // ~22 GB grants exhaust the book fastest (measured: an ltx/encode_video
    // 120 s timeout with the pool re-ratcheted to 28 GB on the build that
    // fixed only the SDXL span). Release-on-unwind, disarm at adoption.
    struct GrantUnwind {
        int device;
        std::uint64_t id;
        bool armed = true;
        ~GrantUnwind() {
            if (armed && id != 0) planner_shadow_release(device, id);
        }
    } grant_unwind{dev.index(), verdict.id};

    if (dev.is_cuda()) {
        // Publish the keep set for the R1 reclaim hook's benefit across this
        // window (audit C10) — restored on every exit below.
        struct KeepScope {
            ~KeepScope() { if (sc) const_cast<StageCtx*>(sc)->keep = nullptr; }
            const StageCtx* sc;
        } keep_scope{current_stage_ctx()};
        if (keep_scope.sc)
            const_cast<StageCtx*>(keep_scope.sc)->keep = &keep;
        (void)fb::FbCudaAllocator::make_room(dev.index(), room_ask);
        // Slots reaped; now the band-backed remainder (H3/LTX have no slots
        // at all — make_room alone frees nothing on their cards).
        std::size_t hot_spared = 0;
        (void)evict_unpinned_for(card, room_ask, keep, &hot_spared);

        // REFUSE, DO NOT PROCEED HOPEFULLY. `need` used to be read only to
        // test against zero. Measured glucose 2026-08-31: 154 h3/text_encode
        // reserves proceeded on need=25884 against a card structurally
        // 428 MiB short (a leaked 4898 MiB slot pin), each spending 25.6 s
        // building a 25884 MiB page-locked host master before dying on its
        // last 40 MiB ask — a livelock, since h3 had nowhere else to go.
        //
        // The test is the STRUCTURAL one — ceiling minus pinned slot bytes —
        // NOT admissible_bytes(): that subtracts va_live, which a concurrent
        // lane's in-flight activations contaminate (bytes neither make_room
        // nor evict_unpinned_for can reclaim, but which drain on their own
        // in seconds — refusing on them would bounce jobs a two-lane card
        // seats routinely; lactose's 5080 runs LTX+SDXL in parallel by
        // policy). Pinned slots are the thing reclaim provably cannot touch,
        // and they are exactly what starved the incident. Nothing here
        // waits: make_room's settle is the non-blocking cudaEventQuery sweep.
        if (const auto* ar = card.arena()) {
            const auto fit = ar->can_fit(room_ask);
            // ceiling already subtracts POLICY pins; subtracting immovable
            // (stage + policy) here counted policy pins twice (audit C6).
            std::size_t structural =
                fit.ceiling > fit.stage_pinned_bytes
                    ? fit.ceiling - fit.stage_pinned_bytes : 0;
            // TORCH-RUNG REACHABILITY (audit r4 MEDIUM): bytes the hot veto
            // spared are structurally present but unreachable by every
            // non-torch path — the veto's own comment promises "this path
            // fails short and the caller's ladder escalates to the torch",
            // and a gate that counts hot bytes as obtainable breaks exactly
            // that promise: the stage proceeds hopefully, the R1 hook vetoes
            // the same tenants mid-forward, and the job bounces for as long
            // as the touch cadence stays under 5 s. Subtract them HERE ONLY.
            // The REFUSAL below stays on the plain structural test: hot is a
            // <=5 s transient, and refusing on transients bounces jobs — the
            // same doctrine that keeps va_live contamination out of it.
            std::size_t torch_reachable =
                structural > hot_spared ? structural - hot_spared : 0;
            bool torched = false;
            // FENCE-SETTLE BEFORE THE TORCH RUNG (glucose 04:27:01, 0f0d005).
            // Since 892754e, slot vacates and ring releases gate their
            // granules behind lane-stream events, so bytes a release just
            // freed are HARVEST-INVISIBLE for the events' lifetime —
            // typically milliseconds. This gate read that transient
            // shortfall as permanent and went terminal: the h3 incident's
            // second torch fired (into TORCH COOLDOWN, job bounced) while
            // the 25,884 MiB the ask needed was already released and merely
            // fenced — it settled 5 ms after the decision. So: when the
            // fenced-but-unfired bytes could cover the shortfall, sweep the
            // fences (arena slot fences lift the space-side vacate guards)
            // and the pending frees in a bounded event-query loop and
            // re-measure before deciding to torch. Bounded at 500 ms total;
            // NO lock is held across any wait (the arena/space methods take
            // and drop their own mu_ internally); a settle that times out
            // proceeds to the torch exactly as before. A ~half-second
            // bounded settle on the last rung before torching a card is the
            // cheap side of that trade: the torch itself kills peers and
            // re-buys their residency over PCIe.
            if (torch_reachable < room_ask) {
                if (fb::Arena* arw = card.arena(); arw != nullptr) {
                    const std::size_t fenced0 =
                        arw->fenced_slot_bytes() + arw->pending_free_bytes();
                    if (fenced0 > 0 && torch_reachable + fenced0 >= room_ask) {
                        using clock = std::chrono::steady_clock;
                        const auto t0 = clock::now();
                        constexpr auto kSettleBudget =
                            std::chrono::milliseconds(500);
                        for (;;) {
                            arw->sweep_slot_fences();
                            (void)arw->settle_pending();
                            const auto fits = ar->can_fit(room_ask);
                            structural =
                                fits.ceiling > fits.stage_pinned_bytes
                                    ? fits.ceiling - fits.stage_pinned_bytes
                                    : 0;
                            torch_reachable = structural > hot_spared
                                                  ? structural - hot_spared
                                                  : 0;
                            if (torch_reachable >= room_ask) {
                                spdlog::info(
                                    "[{}] stage reserve ({}/{}) fence-settle "
                                    "covered the shortfall in {} ms "
                                    "(need={} MiB, torch-reachable now {} "
                                    "MiB) — torch averted",
                                    dev.str(), family ? family : "?",
                                    stage ? stage : "?",
                                    std::chrono::duration_cast<
                                        std::chrono::milliseconds>(
                                        clock::now() - t0).count(),
                                    room_ask >> 20, torch_reachable >> 20);
                                break;
                            }
                            if (clock::now() - t0 >= kSettleBudget) {
                                spdlog::warn(
                                    "[{}] stage reserve ({}/{}) fence-settle "
                                    "timed out after {} ms ({} MiB still "
                                    "fenced/pending) — proceeding to the "
                                    "torch rung",
                                    dev.str(), family ? family : "?",
                                    stage ? stage : "?",
                                    std::chrono::duration_cast<
                                        std::chrono::milliseconds>(
                                        clock::now() - t0).count(),
                                    (arw->fenced_slot_bytes()
                                     + arw->pending_free_bytes()) >> 20);
                                break;
                            }
                            std::this_thread::sleep_for(
                                std::chrono::milliseconds(20));
                        }
                    }
                }
            }
            // SELF-SACRIFICE RUNG (the LTX torch class, glucose 04:09-04:26:
            // 5 of the hour's 6 torches). ltx/dit_sample's reserve found the
            // SAME job's own just-used components — gemma 8845, connector
            // 3076, audio connector 770, tae 1385 MiB — hot-vetoed (idle
            // < 5 s because THIS job had just used them), read the 14,075
            // hot-spared MiB as torch-only-reachable, and torched a card
            // whose torch then dropped exactly those 4 rows, 0 peers killed,
            // 0 declined. The h3 shape (9360f75) was fixed by releasing
            // before the reserve, but LTX DELIBERATELY keeps these
            // store-warm (tae is reused at decode, gemma by the next job),
            // so a release hoist would destroy wanted warmth on every job
            // including the roomy-card majority. Instead the stage NAMES
            // them sacrificial and this rung — which runs only when the
            // alternative is the torch — converts them.
            //
            // SAFETY (why this does not reopen the context-death class the
            // hot veto exists for — the CLIP-L evicted 20 ms after a peer
            // lane loaded it, cuMemUnmap under an in-flight read): this is
            // NOT a veto exemption at the market/backstop (that stays
            // rejected — see the veto comment in evict_unpinned_for: idle_s
            // is label-level and "no peer lane is mid load->pin" is
            // unprovable there). Four interlocking guards, each honest
            // about what it covers:
            //   1. drain_lane_streams — the torch's deadline-bounded
            //      per-lane-stream event drain (one implementation, shared;
            //      torch_card runs it after its peer kills, this rung runs
            //      it with peers alive, which is why guards 2-4 exist).
            //      After a clean drain no already-enqueued kernel, on ANY
            //      lane, can still be reading the victims' bytes. A drain
            //      that TIMES OUT or ERRORS aborts the sacrifice outright —
            //      unlike the torch, nothing here has killed the enqueuers,
            //      so "proceed under the vacate fence" is not enough; the
            //      ladder falls through to the torch, which re-drains after
            //      its kills.
            //   2. Any use enqueued AFTER the drain must come from a stage
            //      that holds the component's DeviceCopy — copy handles are
            //      minted under the store's own lock, so a handed-out copy
            //      is holder-visible before its holder can enqueue — and
            //      then unload_model's hook sees holders_on > 0 and
            //      DECLINES: the bytes stay, the shortfall stands, and the
            //      ladder escalates exactly as before. Pinned rows likewise
            //      decline. Nothing is ripped from a reader.
            //   3. The residue guard 2 could not prove on its own: a peer
            //      between the store PUBLISHING a copy and ADOPTING it —
            //      copy_on() has returned, the caller has not yet taken the
            //      inner holder, holders_on reads 0 (the CLIP-L class,
            //      measured 20-38 ms). CLOSED AT THE SOURCE: ComponentStore::
            //      get holds a handout count on the master from copy_on_held
            //      (taken under the same lock that publishes the copy) until
            //      the Loaded has adopted the module, and Model::drop_copy
            //      DECLINES while that count is non-zero — so the unload
            //      below either lands before the peer's copy_on (the peer
            //      then materialises fresh) or declines. This rung used to
            //      bound that window with a 1 s idle floor instead, and the
            //      floor spared EXACTLY the rows the rung exists to spend:
            //      a stage's own just-finished components are idle ~0 s at
            //      the next stage's reserve by construction (lactose
            //      05:57:37.740: connectors idle 0.0 s, 3845 MiB hot-vetoed,
            //      the rung ran, freed nothing, and the second torch hit
            //      the cooldown). No time bound remains here; the guard is
            //      structural.
            //   4. Even past all that, the frees behind a granted unload
            //      stay stream-ordered (pending-free events) and vacates
            //      stay behind the arena's vacate fence — the durable
            //      guarantee, belt and braces here rather than the whole
            //      argument.
            // No lock is held across the drain or the unloads (mu_-under-
            // s.mu cannot arise: nothing here takes either).
            //
            // WARMTH IS PRESERVED where it is wanted: only the stage that
            // passed the set can spend it, only at this rung — every other
            // job's reserve still hot-vetoes these tenants, and this job's
            // own routine path (cold eviction met the need, or fence-settle
            // covered it) never reaches here.
            if (torch_reachable < room_ask && !sacrificial.empty()
                && drain_lane_streams(dev.index(),
                                      std::chrono::milliseconds(2000),
                                      "self-sacrifice")) {
                std::size_t sac_freed    = 0;
                std::size_t sac_rows     = 0;
                std::size_t sac_declined = 0;   // held/pinned/handout — stays
                std::size_t sac_gone     = 0;   // granted with 0 bytes: row
                                                // already retired, or empty
                for (const TenantId t : sacrificial) {
                    if (t == kNoTenant || keep.count(t) != 0) continue;
                    bool fg = false;
                    const std::size_t got = card.unload_model(t, &fg);
                    sac_freed += got;
                    if (got > 0) ++sac_rows;   // rows that FREED, not
                                               // already-gone grants
                    else if (fg) ++sac_gone;
                    else ++sac_declined;
                }
                // The rung's outcome is ALWAYS said (audit of the lactose
                // incident: a silent rung — nothing freed, no line — left
                // the torch that followed unexplained in the log).
                if (sac_freed == 0)
                    spdlog::warn(
                        "[{}] stage reserve ({}/{}) self-sacrifice freed "
                        "NOTHING: {} named, {} declined (pinned/held), {} "
                        "granted empty (row gone) — need={} MiB, "
                        "torch-reachable {} MiB",
                        dev.str(), family ? family : "?",
                        stage ? stage : "?", sacrificial.size(), sac_declined,
                        sac_gone, room_ask >> 20, torch_reachable >> 20);
                if (sac_freed > 0) {
                    if (fb::Arena* arw = card.arena(); arw != nullptr) {
                        // Streams just drained, so the fences/pendings the
                        // unloads parked are retirable NOW; lift and harvest
                        // them, then vacate the emptied slots (band-backed
                        // components reap to nothing, harmlessly).
                        arw->sweep_slot_fences();
                        (void)arw->settle_pending();
                        (void)arw->reap_free_slots();
                    }
                    // Fresh hot accounting: the sacrifice shrank the
                    // hot-spared pool, and cold eviction may now finish the
                    // job (early-exits and zeroes hot_spared if the need is
                    // already met).
                    (void)evict_unpinned_for(card, room_ask, keep,
                                             &hot_spared);
                    const auto fits = ar->can_fit(room_ask);
                    structural = fits.ceiling > fits.stage_pinned_bytes
                                     ? fits.ceiling - fits.stage_pinned_bytes
                                     : 0;
                    torch_reachable = structural > hot_spared
                                          ? structural - hot_spared : 0;
                    spdlog::info(
                        "[{}] stage reserve ({}/{}) self-sacrifice: dropped "
                        "{} of this job's own warm component(s) ({} MiB) — "
                        "need={} MiB, torch-reachable now {} MiB{}",
                        dev.str(), family ? family : "?",
                        stage ? stage : "?", sac_rows, sac_freed >> 20,
                        room_ask >> 20, torch_reachable >> 20,
                        torch_reachable >= room_ask ? " — torch averted"
                                                    : "");
                }
            }
            // NO torch_can_help GATE (D4 reverted per its own audit): the
            // gate assumed a torch cannot move stage_pinned_bytes, but
            // torch_card KILLS peer jobs and their stage pins lift as their
            // stages unwind — asynchronously, i.e. AFTER the fit2 re-measure
            // below, which is why the "ten byte-identical refusals,
            // pinned invariant" evidence was a measured-too-early artifact,
            // not proof of futility. Gating on it foreclosed torches that
            // would have helped one beat later. The leaked-pin incident this
            // branch was built for is now prevented at the SOURCE
            // (HandleScope, D2), and the phantom-credit fix (D1) means the
            // ladder above actually works — so reaching here at all should
            // be exceedingly rare.
            if (torch_reachable < room_ask) {
                // R2 (owner ruling): torch once, progress-guarded by the
                // ledger, re-measure; only then is refusal honest physics.
                if (const auto* sc = current_stage_ctx();
                    sc != nullptr && sc->live != nullptr
                    && TorchLedger::instance().request(
                           dev.index(), sc->job, sc->stage,
                           {sc->live->oom_attempts(),
                            sc->live->requeue_count()})) {
                    spdlog::warn("[{}] stage reserve ({}/{}) {} MiB short of "
                                 "torch-reachable bytes (hot-vetoed {} MiB) "
                                 "— TORCHING the card (owner ruling R2)",
                                 dev.str(), family ? family : "?",
                                 stage ? stage : "?",
                                 (room_ask - torch_reachable) >> 20,
                                 hot_spared >> 20);
                    bool torch_denied = false;
                    (void)torch_card(dev.index(), sc->job, sc->op_tag,
                                     &torch_denied);
                    // A cooldown denial must not burn the futility stamp —
                    // no torch ran, and the stale stamp made this stage's
                    // next same-progress request falsely futile for as long
                    // as its counters stood still (gate #5 re-check).
                    if (torch_denied)
                        TorchLedger::instance().cancel(
                            dev.index(), sc->job, sc->stage,
                            {sc->live->oom_attempts(),
                             sc->live->requeue_count()});
                    VideoPreemption::instance().disarm(dev.index());
                    (void)fb::FbCudaAllocator::make_room(dev.index(), room_ask);
                    (void)evict_unpinned_for(card, room_ask, keep);
                    // HONEST FLAG (audit r5 F4): a cooldown denial means no
                    // torch ran, and this flag feeds only the words — the
                    // recovered/REFUSED lines' torched= and the thrown
                    // "...and a full torch" suffix. Claiming a torch that
                    // never happened sent refusal triage down the wrong
                    // path (the function's own decision-before-words rule).
                    // The ledger side is already handled by the cancel
                    // above; the re-measure below is right either way.
                    torched = !torch_denied;
                    const auto fit2 = ar->can_fit(room_ask);
                    structural = fit2.ceiling > fit2.stage_pinned_bytes
                                     ? fit2.ceiling - fit2.stage_pinned_bytes
                                     : 0;
                }
            }
            if (structural < room_ask) {
                // CURRENT numbers, one sample (audit r2 G1): the old line
                // printed the PRE-torch fit while structural came from the
                // post-torch fit2 — three figures that never reconciled,
                // which is exactly the measured-too-early artifact that
                // produced the D4 mistake. Re-measure once, print that.
                const auto fitn = ar->can_fit(room_ask);
                // Decision variable = the SAME fresh sample any line below
                // prints (r3 F5), and the DECISION comes before the WORDS
                // (r4 F5): a "REFUSED" warn followed by a successful
                // fall-through reserve was a lie in the log.
                const std::size_t structural_now =
                    fitn.ceiling > fitn.stage_pinned_bytes
                        ? fitn.ceiling - fitn.stage_pinned_bytes : 0;
                if (structural_now >= room_ask) {
                    // The re-measure says it fits after all (a peer's pins
                    // lifted between samples) — fall through and reserve.
                    spdlog::info("[{}] stage reserve ({}/{}) recovered on "
                                 "re-measure: need={} MiB, {} MiB structural "
                                 "now (torched={})",
                                 dev.str(), family ? family : "?",
                                 stage ? stage : "?", room_ask >> 20,
                                 structural_now >> 20, torched);
                } else {
                    spdlog::warn("[{}] stage reserve ({}/{}) REFUSED: need={} "
                                 "MiB, {} MiB structurally admissible "
                                 "(ceiling={} stage-pinned={} immovable={} "
                                 "free-now={} torched={}). {}",
                                 dev.str(), family ? family : "?",
                                 stage ? stage : "?", room_ask >> 20,
                                 structural_now >> 20,
                                 fitn.ceiling >> 20,
                                 fitn.stage_pinned_bytes >> 20,
                                 fitn.immovable_bytes >> 20,
                                 card.available_bytes() >> 20, torched,
                                 ar->occupancy());
                    // OOM-WORDED so the runner's is_oom substring classifier
                    // routes it to reassign, exactly as anima_pipeline does.
                    throw std::runtime_error(
                        "CUDA out of memory: " +
                        std::string(family ? family : "?") + "/" +
                        std::string(stage ? stage : "?") + " needs " +
                        std::to_string(room_ask >> 20) + " MiB, card has " +
                        std::to_string(structural_now >> 20) +
                        " MiB structurally after reclaim" +
                        (torched ? " and a full torch" : "") +
                        // Tagged byte-gate: this is minted AFTER reclaim and
                        // (possibly) a torch already ran. Untagged, the
                        // runner's default class was the destructive one and
                        // it requested a SECOND torch for it.
                        " [fb-class=byte-gate]");
                }
            }
        }
    }

    auto pins = card.pin(keep);
    // The grant lives exactly as long as the stage: released by the pin
    // guard's RAII, so contention between real concurrent stages shows up in
    // the book as real held reservations.
    if (verdict.id != 0)
        pins.adopt_shadow_reservation(dev.index(), verdict.id);
    grant_unwind.armed = false;   // adopted — the pins' RAII owns it now

    // Say what was asked for and what the card had afterwards. Without this the
    // whole path was silent -- the family/stage parameters were unnamed, so a
    // reservation left no trace and "did this stage reserve at all?" could only
    // be answered by reading the source.
    spdlog::info("[{}] stage reserve ({}/{}): need={:.0f} MiB keep={} tenant(s) "
                 "available={:.0f} MiB",
                 dev.str(), family ? family : "?", stage ? stage : "?",
                 need / (1024.0 * 1024.0), keep.size(),
                 card.available_bytes() / (1024.0 * 1024.0));
    return pins;
}

TenancyPins reserve_for_stage(Gpu& card, const char* family,
                              const std::string& keep_summary,
                              std::size_t activation_bytes,
                              const std::vector<StageComponent>& comps) {
    if (!card.has_residency()) return {};

    std::unordered_set<TenantId> keep;
    for (const auto& c : comps) {
        if (c.token == kNoTenant) continue;
        // ONLY what the stage actually declared. in_keep exists for exactly this
        // and was being ignored: every component the family listed got pinned,
        // including the ones the stage had just finished with.
        //
        // The justification for pinning them all was that hard/soft only ever
        // fed an eviction planner that no longer exists. That is true of the
        // ORDERING and false of the pin: a pin is an absolute refusal, so
        // extending it to components outside the keep set means a stage cannot
        // reclaim the memory of the stage before it. On SDXL that left 6,460 MiB
        // of finished UNet and CLIP pinned through the VAE decode, and the
        // decode's tile activation fell through to stock on a card covered in
        // evictable weights.
        //
        // Unpinned is not evicted. A component stays resident until something
        // needs its slot, which is the preference "soft" was trying to express;
        // the arena expresses it structurally, because a refill displaces its
        // own slot's occupant and nothing else.
        if (!c.in_keep) continue;
        keep.insert(c.token);
    }

    // MAKE ROOM FIRST, THEN PIN. A stage knows its working set before it pins
    // anything, and that is the only moment the card is still negotiable: once
    // every concurrent stage has pinned what it needs, a later reclaim finds
    // nothing and the allocation falls through to stock. Charged for the
    // activation plus the keep-set components that are not resident yet.
    {
        // Publish the keep set for the R1 reclaim hook across this window
        // (audit follow-up: reserve_stage_run got this scope, its twin here
        // did not — same load->pin self-eviction gap, same fix).
        struct KeepScope {
            ~KeepScope() { if (sc) const_cast<StageCtx*>(sc)->keep = nullptr; }
            const StageCtx* sc;
        } keep_scope{current_stage_ctx()};
        if (keep_scope.sc)
            const_cast<StageCtx*>(keep_scope.sc)->keep = &keep;
        std::size_t need = activation_bytes;
        for (const auto& c : comps)
            if (c.in_keep && !c.resident) need += c.expected_bytes;
        if (need > 0 && card.device().is_cuda())
            (void)fb::FbCudaAllocator::make_room(card.device().index(), need);
    }

    spdlog::info("[{}] stage pins ({}): keep={{{}}} act={:.0f} MiB "
                 "available={:.0f} MiB (exact)",
                 card.device().str(), family, keep_summary,
                 activation_bytes / (1024.0 * 1024.0),
                 card.available_bytes() / (1024.0 * 1024.0));

    return card.pin(keep);
}

// Match declared keys against what is resident, BY PAYLOAD.
//
// Entry::payload is the §7.6.2 content identity — the raw payload for
// ComponentModel (deliberately not its dtype-qualified ContentKey hash), and
// key().hash for the VAE/upscaler/bgremover/VLM masters. A ContentKey whose
// hash is invalid (a component whose payload has never been computed, e.g. a
// checkpoint this daemon has not loaded yet) matches nothing, which is correct:
// it cannot be resident if we have never read it.
std::vector<TenantId> Gpu::tokens_for(const std::vector<ContentKey>& keys) const {
    std::vector<TenantId> out;
    if (keys.empty()) return out;
    for (const auto& e : residency_snapshot()) {
        for (const auto& k : keys) {
            if (!key_matches_entry(k, e)) continue;
            out.push_back(e.token);
            break;
        }
    }
    return out;
}

// Does this declared key name this resident entry?
//
// TWO predicates, and which one applies is the caller's DECLARATION, not a
// fallback ladder:
//
//   hash valid  -> CONTENT. "the same bytes, whoever loaded them." This is what
//                  warmth wants: another checkpoint's byte-identical CLIP-L is
//                  genuinely reusable, and a label comparison cannot see that.
//   hash absent -> REFERENCE (family, subkind, label). This is what a KEEP set
//                  wants: "pin MY component for this forward." Content identity
//                  is the wrong question there -- a stage is not asking whether
//                  someone else's copy would do, it is asking not to have its
//                  own weights evicted out from under it.
//
// Supporting the reference form is what made Stage::keep_set() writable at all.
// Every family except SDXL computes its payloads INSIDE the pipeline from
// content_tag(file), so a stage had nothing to consult to name its components by
// content -- which is why 39 of 43 keep_set() bodies were empty stubs and the
// keep_set -> tokens_for -> reserve chain was built at both ends and joined
// nowhere. It was not joinable, and this is the missing half.
bool Gpu::key_matches_entry(const ContentKey& k, const ResidentComponent& e) noexcept {
    if (k.hash.valid()) return e.payload.valid() && k.hash == e.payload;
    if (k.ref.label.empty() || e.label != k.ref.label) return false;
    const std::string_view fam = family_to_string(k.ref.family);
    if (e.family != fam) return false;

    // TWO SPELLINGS, and both are required. The enum's name and the string the
    // ledger entry actually carries DISAGREE for most components:
    //
    //   ModelSubkind::SdxlUnet   -> "sdxl_unet"    ledger entry: "unet"
    //   ModelSubkind::AnimaQwen3 -> "anima_qwen3"  ledger entry: "qwen3"
    //   ModelSubkind::ZImageS3Dit-> "zimage_s3_dit" ledger entry: "s3_dit"
    //   ModelSubkind::AnimaDit   -> "anima_dit"    ledger entry: "anima_dit"  (agree)
    //
    // because each ComponentStore::get() passes its own bare subkind literal
    // while to_string() is family-qualified. Comparing only the qualified form
    // would match NOTHING for sdxl/zimage and for the shared Qwen3 encoders --
    // silently, since a keep set that resolves to no tokens looks exactly like a
    // stage that legitimately keeps nothing.
    //
    // So accept the qualified name or the same name with its "<family>_" prefix
    // stripped. This is the identical accommodation scheduler.cpp's warmth check
    // already makes, and it is recorded in the plan as an argument for
    // content-keyed residency: the registry's identity strings disagree.
    const std::string_view sk = to_string(k.ref.subkind);
    if (e.subkind == sk) return true;
    if (sk.size() > fam.size() + 1 && sk.compare(0, fam.size(), fam) == 0
        && sk[fam.size()] == '_') {
        return e.subkind == sk.substr(fam.size() + 1);
    }
    return false;
}

std::size_t Gpu::warm_bytes(const std::vector<ContentKey>& keys) const {
    std::size_t n = 0;
    if (keys.empty()) return n;
    // SAME PREDICATE AS tokens_for. This used to match payload ONLY, which I
    // justified as "warmth should be content-based" -- and that was wrong the
    // moment 22 stages started declaring REFERENCE keys (no payload), because
    // only SDXL can name its components by content. The result was
    // warm_bytes() == 0 for Z-Image, Flux2, Anima, Wan and LTX: placement
    // affinity and retention heat silently dead for five of six families, with
    // the scheduler reporting every card cold.
    //
    // Content matching still applies wherever a key carries a payload, so the
    // cross-checkpoint sharing SDXL gets is unchanged; reference keys simply
    // stop being invisible.
    for (const auto& e : residency_snapshot()) {
        for (const auto& k : keys) {
            if (!key_matches_entry(k, e)) continue;
            n += e.bytes;
            break;
        }
    }
    return n;
}

std::unordered_set<TenantId> Gpu::pinned_model_tokens() const {
    const auto v = residency_of(device().index()).pinned_tokens();
    return std::unordered_set<TenantId>(v.begin(), v.end());
}

bool Gpu::model_resident(TenantId t) const {
    return residency_of(device().index()).is_resident(t);
}

bool Gpu::model_pinned(TenantId t) const {
    return residency_of(device().index()).is_pinned(t);
}

bool Gpu::commit_job(const std::string& job, std::size_t bytes,
                     const std::string& family, const std::string& model) {
    if (job.empty()) return false;
    std::lock_guard lk(commit_mu_);
    // ASSIGN, never accumulate. A job that is re-admitted (requeue after an
    // OOM, a mobile stage bringing it back, or take_card's re-commit moving
    // its charge to the card it actually runs on — see recommit_on_take_)
    // would otherwise stack a second full commitment on top of its first and
    // permanently shrink the card's admissible budget for process life.
    // Callers: accept (co_resident_admit) and take_card; promote() and the
    // terminal sweeps release.
    commits_[job] = JobCommit{bytes, family, model};
    return true;
}

bool Gpu::model_committed(const std::string& model,
                          std::string_view except_job) const {
    if (model.empty()) return false;
    std::lock_guard lk(commit_mu_);
    for (const auto& [id, c] : commits_)
        if (id != except_job && c.model == model) return true;
    return false;
}

bool Gpu::family_committed(const std::string& family,
                           std::string_view except_job) const {
    if (family.empty()) return false;
    std::lock_guard lk(commit_mu_);
    for (const auto& [id, c] : commits_)
        if (id != except_job && c.family == family) return true;
    return false;
}

std::size_t Gpu::family_job_count(const std::string& family,
                                  std::string_view except_job) const {
    if (family.empty()) return 0;
    std::lock_guard lk(commit_mu_);
    std::size_t n = 0;
    for (const auto& [id, c] : commits_)
        if (id != except_job && c.family == family) ++n;
    return n;
}

namespace {
inline std::int64_t steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
}
void Gpu::mark_video_active() {
    last_video_ms_.store(steady_now_ms(), std::memory_order_relaxed);
}
void Gpu::note_video_streamed(bool streamed) {
    last_video_streamed_.store(streamed, std::memory_order_relaxed);
}

namespace {
bool cas_video_state(std::atomic<int>& st, std::atomic<std::int64_t>& since,
                     int from, int to) {
    int expect = from;
    if (!st.compare_exchange_strong(expect, to, std::memory_order_acq_rel))
        return false;
    since.store(steady_now_ms(), std::memory_order_release);
    return true;
}
}  // namespace

bool Gpu::begin_draining() noexcept {
    return cas_video_state(video_state_, video_state_since_ms_,
                           static_cast<int>(CardVideoState::Image),
                           static_cast<int>(CardVideoState::Draining));
}
bool Gpu::enter_video() noexcept {
    return cas_video_state(video_state_, video_state_since_ms_,
                           static_cast<int>(CardVideoState::Draining),
                           static_cast<int>(CardVideoState::Video));
}
bool Gpu::exit_video() noexcept {
    return cas_video_state(video_state_, video_state_since_ms_,
                           static_cast<int>(CardVideoState::Video),
                           static_cast<int>(CardVideoState::Image));
}
std::int64_t Gpu::draining_ms() const noexcept {
    if (video_state() != CardVideoState::Draining) return 0;
    return steady_now_ms() - video_state_since_ms_.load(std::memory_order_acquire);
}
bool Gpu::card_accepts_family(ModelFamily f) const noexcept {
    if (f == ModelFamily::Unknown) return true;   // small ops: exempt, as today
    switch (video_state()) {
        // Video defers on an IMAGE card — its enqueue IS the drain trigger.
        case CardVideoState::Image:    return !family_is_video(f);
        case CardVideoState::Draining: return false;
        case CardVideoState::Video:    return family_is_video(f);
    }
    return false;
}
bool Gpu::job_committed(const std::string& job) const {
    std::lock_guard lk(commit_mu_);
    return commits_.count(job) != 0;
}
void Gpu::set_max_parallel(std::map<std::string, int> caps) {
    std::lock_guard lk(commit_mu_);
    max_parallel_ = std::move(caps);
    for (const auto& [k, v] : max_parallel_) {
        spdlog::info("[cuda:{}] max_parallel {} = {}{}", cuda_index_, k, v,
                     v == 0 ? " (disabled on this card)" : "");
    }
}

int Gpu::max_parallel_for(const std::string& type) const {
    if (type.empty()) return -1;
    std::lock_guard lk(commit_mu_);
    auto it = max_parallel_.find(type);
    // NO ENTRY = UNCAPPED. The type inherits parallel_stages, which is what
    // makes "cap only ltx" leave bgremove free to use every lane.
    return it == max_parallel_.end() ? -1 : it->second;
}

void Gpu::release_job(const std::string& job) {
    std::lock_guard lk(commit_mu_);
    commits_.erase(job);
}

std::vector<std::string> Gpu::committed_jobs() const {
    std::lock_guard lk(commit_mu_);
    std::vector<std::string> out;
    out.reserve(commits_.size());
    for (const auto& [id, c] : commits_) { (void)c; out.push_back(id); }
    return out;
}

std::vector<std::pair<std::string, std::string>> Gpu::committed_slots(
    std::string_view except_job) const {
    std::lock_guard lk(commit_mu_);
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(commits_.size());
    for (const auto& [id, c] : commits_) {
        if (!except_job.empty() && id == except_job) continue;
        out.emplace_back(c.family, c.model);
    }
    return out;
}

std::size_t Gpu::committed_bytes(std::string_view except_job) const {
    std::lock_guard lk(commit_mu_);
    std::size_t n = 0;
    for (const auto& [id, c] : commits_)
        if (id != except_job) n += c.bytes;
    return n;
}

bool Gpu::set_model_bytes(TenantId t, std::size_t bytes) {
    return residency_of(device().index()).set_bytes(t, bytes);
}

std::uint64_t Gpu::residency_store_id() const {
    // Identifies THIS card's residency generation, so a stale token minted
    // against a previous arena cannot be mistaken for a live one. The arena's
    // base address is that identity: it changes exactly when the card is
    // re-carved, which is exactly when every prior tenancy became meaningless.
    auto* a = fb::FbCudaAllocator::instance().arena(device().index());
    return a != nullptr ? static_cast<std::uint64_t>(a->span().base) : 0;
}

// reclaimable_bytes / reserved_bytes / offpool_bytes / card_total_bytes /
// fence_fraction / fence_set_unix_s / cached_available_bytes are GONE.
//
// Each was a different guess at "memory that is spoken for but not live",
// derived by subtracting driver figures from allocator figures, and the guesses
// existed only because no single component knew the truth. Their last surviving
// caller was the /vram JSON, which now prints the arena's own map instead: per
// band, live vs capacity vs virgin, plus the slot table. Three of them had
// already decayed to `return 0` and were kept so a dashboard need not tell a
// missing key from an explicit zero -- which is a reason to emit a zero, not to
// keep a method on Gpu that computes one.
//
// cached_available_bytes had become a verbatim forward to available_bytes():
// the cache existed to avoid a cudaMemGetInfo syscall, and reading our own
// counters costs a lock and a subtraction.

std::size_t Gpu::resident_bytes() const {
    return residency_of(device().index()).bytes_resident();
}

std::size_t Gpu::resident_bytes_for(const std::string& family,
                                    const std::string& label) const {
    return residency_of(device().index()).resident_bytes_for(family, label);
}

std::size_t Gpu::warm_model_bytes(const std::string& family,
                                  const std::string& label) const {
    return residency_of(device().index()).warm_model_bytes(family, label);
}

std::size_t Gpu::policy_pinned_bytes(const std::string& family) const {
    return residency_of(device().index()).policy_pinned_bytes(family);
}

// Was ledger_free_vram, to distinguish "what the ledger believes" from "what
// the driver reports", back when those could differ. They cannot now: the arena
// is the only thing handing out VRAM on this card, so its own accounting IS the
// free figure.
std::size_t Gpu::arena_free_vram() const { return available_bytes(); }

std::size_t Gpu::arena_max_contiguous() const {
    const auto* a = arena();
    // No arena means we are not the allocator here: fall back to the free
    // figure rather than 0, which would collapse every tile to the minimum.
    return a != nullptr ? a->max_contiguous_bytes() : available_bytes();
}

std::size_t Gpu::host_pixels(double bpp, std::size_t keep_reserve,
                             std::size_t fallback, bool assume_idle) const {
    if (bpp <= 0.0) return SIZE_MAX;
    const std::size_t total = arena_total_vram();
    if (total == 0) return SIZE_MAX;          // no arena → unknown, do not gate

    // POLICY pins only, and only when we are not answering the idle form.
    // Counting stage pins here is what made the advertised ceiling move with
    // load: a config-pinned tagger is permanently unavailable, but a stage pin
    // is released the moment that forward ends and says nothing about what the
    // card can host.
    std::size_t pinned = 0;
    if (!assume_idle) {
        for (const auto& e : residency_snapshot())
            if (e.policy_pinned) pinned += e.bytes;
    }
    // THE KEEP-RESERVE IS NOT SUBTRACTED, and that is the point of this gate.
    //
    // It used to be: `fixed = reserved + keep_reserve + pinned`. keep_reserve is
    // a family's whole component set -- for H3 the DiT plus the text encoder
    // plus both VAEs -- charged against the card whether or not any of it is
    // loaded. That is a reservation for work that has not arrived, and every
    // byte of it is evictable the moment something else needs it.
    //
    // On a card big enough to hold the set it was harmless. On one that is not,
    // it does not merely tighten the answer, it DELETES the card: total <= fixed
    // returns 0, and "capacity 0 px" then refuses every stage of that family at
    // any resolution. Measured on the 12 GiB 5070 -- an 18225 MiB keep against a
    // 10496 MiB arena -- which is how a card that streams the work perfectly
    // well came to advertise that it could not run a single frame.
    //
    // What genuinely cannot be given up is what is POLICY-pinned, and that is
    // already in `pinned` above. Everything else the arena evicts on demand, so
    // the honest ceiling is the arena minus the immovable part. Over-admission
    // is answered where it should be -- the per-stage reserve, which asks about
    // real bytes at the moment they are needed.
    (void)keep_reserve; (void)fallback;
    // NOT reserved_vram_bytes() (round-6 audit): `total` is the ARENA SPAN,
    // carved as card total minus fb_arena_reserve precisely to leave the
    // CUDA context OUTSIDE it, and cuda_ctx_bytes_ ratchets upward over the
    // boot — subtracting it here double-counted ~0.7-1.5 GiB per card and
    // made the advertised ceiling shrink mid-run, the moving-ceiling defect
    // this function's header says it removed. The cuDNN workspace grant IS
    // arena-served (ws band, set_workspace_grant), so it stays as the one
    // in-span immovable transient.
    const std::size_t fixed =
        pinned + cudnn_ws_bytes_.load(std::memory_order_acquire);
    if (total <= fixed) return 0;
    return static_cast<std::size_t>(static_cast<double>(total - fixed) / bpp);
}

bool Gpu::can_ever_fit(std::size_t bytes) const {
    return residency_of(device().index()).can_ever_fit(bytes);
}

std::size_t Gpu::max_available_bytes() const {
    return residency_of(device().index()).max_available_bytes();
}

// reclaim_pool_if_tight is GONE. It existed to hand fully-free caching-pool
// segments back to the driver because the pool bloated and fragmented across
// stages -- the "OOM on a roomy card" with 11.5 GB reserved against 5.7 GB
// live. The arena never returns memory to the driver and coalesces its own
// free blocks, so there is no bloat to reclaim and no fragmentation to chase.

void Gpu::touch_model(TenantId t) {
    residency_of(device().index()).touch(t);
}

void Gpu::pin_model(TenantId t, bool pinned, bool policy) {
    auto& r = residency_of(device().index());
    if (pinned) {
        // policy=true lands a POLICY pin on the slot (audit C7): the
        // tagger/upscaler/bgremover caches pin their masters permanently,
        // and taking those as stage pins left policy_pins_ = 0 — so
        // max_admissible_bytes advertised their bytes as obtainable and
        // admission overcommitted the utility cards.
        if (!r.pin(t, nullptr, policy)) {
            spdlog::warn("[gpu] dev={} pin_model: pin did not land on token={} "
                         "(stale or retiring); caller believes it is pinned",
                         device().index(), static_cast<unsigned long long>(t));
        }
    } else {
        r.unpin(t, 0, policy);
    }
}

// THE RETIREMENT INVARIANT (root-cause D3). A residency row and an arena
// slot are two records of ONE tenancy; retiring the row without vacating the
// span leaves an orphan that no evictor can reach (plan_reclaim names it,
// main.cpp's evict hook used to veto it, reap keeps it because
// sl.occupied()). Every path that ends a row goes through here so no caller
// can forget — the old spelling had three divergent implementations, two of
// which (forget_model, retire_tenant) never vacated at all, and this one
// recomputed component_tenant(label, subkind) instead of using e.tenant, the
// field residency.hpp declares to be THE matching key and which the fp8 UNet
// sets explicitly ("unet-fp8:<ckpt>") — recomputing evicted a name no slot
// carries and orphaned a 4.9 GiB span per fp8 unload.
std::size_t Gpu::retire_row_and_vacate_(TenantId t, bool* forgot) {
    if (forgot) *forgot = false;
    auto& r = residency_of(device().index());
    std::string tenant;
    bool row_found = false;
    for (const auto& e : r.snapshot())
        if (e.token == t) {
            // e.tenant is always populated (adopt() sets it before storing
            // and refuses empty labels — audit A7); no derived-key fallback.
            tenant = e.tenant;
            row_found = true;
            break;
        }
    // ABSENT != DECLINED (r4 BLOCK-3): a token whose row is already gone
    // (a concurrent retirement won the race) is a fait accompli, not a
    // refusal — reporting it as a decline taught callers (ModelPool's
    // decline honouring, the evict hook) to treat vanished rows as wedged.
    // It is a grant with nothing to do, and it says so.
    if (!row_found) {
        spdlog::info("[residency] dev={} token {} has no live row (already "
                     "retired, or abandoned wholesale) — treating as granted",
                     device().index(), t);
        if (forgot) *forgot = true;
        return 0;
    }
    // SLOT IDENTITY CAPTURED BEFORE THE HOOK (audit r3 B2): two live rows
    // can name one tenant (a declined retirement + a band-backed reload),
    // so a name-keyed release after forget() resolved to the WRONG slot —
    // the old fresh-unpinned copy a live forward may still be reading. The
    // grant below is about THIS row; the release must be about the exact
    // slot this row's tenant occupied at capture time, or nothing.
    std::optional<fb::Arena::SlotIdent> ident;
    if (!tenant.empty())
        if (auto* a = arena(); a != nullptr)
            ident = a->tenant_slot_identity(tenant);
    // The bytes credited to the caller are the row's bytes AT ERASE TIME (see
    // CardResidency::forget); the pre-hook snapshot above is used for the
    // tenant name and slot identity only. A row zeroed by its successor
    // registration while the hook ran used to be credited at its old size.
    std::size_t erased_bytes = 0;
    if (!r.forget(t, &erased_bytes)) {
        // Self-reporting (fix 8b): an unevictable tenant was previously
        // indistinguishable from "nothing there". Rate-limited per call
        // site by the 2s inventory limiter downstream; this line names the
        // decline every time so the wedge is visible the moment it forms.
        if (!tenant.empty())
            spdlog::warn("[residency] dev={} tenant '{}' DECLINED retirement "
                         "(holders still reference the module, pins held, or "
                         "the row is mid-retire) — bytes unevictable until "
                         "the blocker clears",
                         device().index(), tenant);
        return 0;
    }
    // forget() only granted because the unload hook saw holders_on()==0, so
    // no lane is forwarding through the slot; evict_tenant is a no-op for a
    // band-backed tenant with no slot. The freed span returns on the next
    // reap.
    if (forgot) *forgot = true;
    // OWNER RELEASE by EXACT IDENTITY + LAST-ROW invariant (r2 B1-1 + r3
    // B2): forget() GRANTED for THIS row — but two live rows can name one
    // tenant (a declined retirement + a band-backed reload), and a capture
    // by name cannot tell whose slot it found. The release is safe only
    // when the retired row was the LAST live row naming the tenant: if any
    // survivor still names it, the slot is that survivor's (its own
    // retirement will release it) and touching it now is the UAF the r3
    // audit proved reachable. The exact {base, gen} check then guards the
    // remaining rename/refill races.
    if (ident) {
        bool survivor = false;
        for (const auto& e : r.snapshot())
            if (e.tenant == tenant) { survivor = true; break; }
        if (!survivor)
            if (auto* a = arena(); a != nullptr)
                if (!a->evict_tenant_exact(tenant, *ident))
                    // Veto or identity mismatch — bytes stay credited (the
                    // row's unload hook DID free them; the surviving slot
                    // belongs to whoever re-stamped it — r6 ARF-2: do NOT
                    // zero the credit here), but say the slot outlived its
                    // row so a wedge is visible the moment it forms.
                    spdlog::warn("[residency] dev={} tenant '{}' exact slot "
                                 "release skipped (mid-fill veto or the slot "
                                 "was re-stamped) — slot outlives the row",
                                 device().index(), tenant);
    }
    return erased_bytes;
}

std::size_t Gpu::unload_model(TenantId t, bool* forgot) {
    // forget() (inside the helper) runs the tenancy's unload hook, which is
    // what actually drops the owner's module and releases the tensors. That
    // ordering is load-bearing: the bytes must not be reused until the
    // module referencing them is gone. *forgot carries the tri-state (audit
    // M3): a zero-byte row that was GRANTED must not count as a decline.
    return retire_row_and_vacate_(t, forgot);
}


std::size_t Gpu::resident_model_bytes() const {
    return residency_of(device().index()).bytes_resident();
}

void Gpu::go_offline(std::string reason, bool announce) {
    Power prev = power_.exchange(Power::Offline, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        // First reason wins: only the transition INTO Offline records the root
        // cause. A later/concurrent go_offline (prev already Offline) is a
        // cascade — overwriting offline_reason_ here would lose the meaningful
        // original. error_count_/last_error_at_ still track every call.
        if (prev != Power::Offline) {
            offline_reason_ = std::move(reason);
        }
        last_error_at_  = std::chrono::steady_clock::now();
    }
    error_count_.fetch_add(1, std::memory_order_acq_rel);
    // announce=false → a LOCAL sticky-fault card exclusion: the card is Offline (scheduler_driver skips
    // non-Online) but we do NOT publish GpuOffline, which the bot would treat as a whole-burrow-down
    // (MarkBurrowDown + re-queue every job on the burrow's healthy cards). The bot instead picks up the
    // reduced capacity on the next status_update. (audit B3 — a sticky context fault bricks ONE card.)
    // Fan out across EVERY lane on this card. The events are lane-keyed --
    // ?gpu=N and jobs_on_gpu() match on the scheduler slot -- and the hardware
    // fault affects all of them. When Gpu was per-lane this published for one
    // sibling only, leaving the others advertising Online on a dead card.
    if (prev != Power::Offline && bus_ && announce) {
        const std::string why = offline_reason();
        for (int lane : lane_indices_) bus_->publish(GpuOffline{lane, why});
    }
}

void Gpu::go_online() {
    // AN ABANDONED (OR STILL-DYING) ARENA IS STILL CARVED: FbCudaAllocator::
    // arena() returns it and has_residency() answers true, but every allocate
    // on it throws the dead-device text. Online with it is a blackhole — each
    // job placed here bounces once and the scheduler re-picks the idle card.
    // poisoned_bytes()>0 covers the 120 s quiesce BEFORE abandon lands, when
    // a passing 16 MiB probe would otherwise flap the card Online mid-death.
    // Nothing recovers an abandoned carve in-process, so the card stays
    // Offline until restart (round-9 audit).
    if (const auto* a = arena(); a != nullptr && (a->abandoned() || a->poisoned_bytes() > 0)) {
        std::string why;
        { std::lock_guard<std::mutex> lk(state_mu_); why = offline_reason_; }
        spdlog::error("[cuda:{}] go_online REFUSED: the VMM arena is {} (context "
                      "death: {}); the card stays Offline until foxburrowd restarts",
                      cuda_index_, a->abandoned() ? "abandoned" : "poisoned", why);
        return;
    }
    Power prev = power_.exchange(Power::Online, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        offline_reason_.clear();
    }
    // The fence quarantine for this card is lifted here and ONLY here: a
    // context seen dying latches the guard's per-device poison, and the
    // recovery probe that brought us back Online is the one proof the new
    // context is healthy. Without this a recovered card parked one event per
    // module release for the process life (round-7/8 audits).
    foxburrow::unpoison_device(cuda_index());
    if (prev != Power::Online && bus_) {
        for (int lane : lane_indices_) bus_->publish(GpuOnline{lane});
    }
}

void Gpu::record_error() {
    error_count_.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> lk(state_mu_);
    last_error_at_ = std::chrono::steady_clock::now();
}

// Active-model / current-op / busy / pending_work moved to Lane (lane.cpp):
// they describe the scheduler slot, not the silicon.

void Gpu::set_throttling(bool throttling, int temperature_c, std::string reason) {
    temperature_c_.store(temperature_c, std::memory_order_release);
    const bool prev = throttled_.exchange(throttling, std::memory_order_acq_rel);
    if (prev != throttling) {
        spdlog::info("[cuda:{}] {} @ {}°C{}", cuda_index_,
                     throttling ? "THROTTLING" : "throttle cleared",
                     temperature_c,
                     throttling && !reason.empty() ? " [" + reason + "]" : "");
        if (bus_) {
            // Lane-keyed like the other GPU events (the bot's gpu_index is a
            // scheduler slot), but the condition is the card's, so every lane
            // on it reports throttling.
            for (int lane : lane_indices_) {
                bus_->publish(GpuThrottle{lane, temperature_c, throttling, reason});
            }
        }
    }
}

namespace {

// One-shot lazy NVML init. Driver-loaded library, ref-counted by NVML
// itself, so calling nvmlInit_v2 + nvmlShutdown per Gpu is safe; we
// just init once at first use for simplicity.
std::once_flag g_nvml_init_flag;
std::atomic<bool> g_nvml_ok{false};

void ensure_nvml_init() {
    std::call_once(g_nvml_init_flag, []{
        if (nvmlInit_v2() == NVML_SUCCESS) {
            g_nvml_ok.store(true, std::memory_order_release);
        } else {
            spdlog::warn("nvml: init failed; GpuThrottle producer disabled");
        }
    });
}

// Decode the active NVML clock-throttle reason bits into a comma-joined
// human string (e.g. "hw_thermal", "sw_power_cap,hw_power_brake"). 86°C with
// "hw_thermal" is a real heat problem; 58°C with "sw_power_cap" is just the
// card hitting its power limit — same boolean, very different meaning, which
// is exactly why the specific reason is worth recording.
std::string decode_throttle_reasons(unsigned long long bits) {
    struct R { unsigned long long bit; const char* name; };
    static const R kReasons[] = {
        { nvmlClocksThrottleReasonSwPowerCap,           "sw_power_cap"   },
        { nvmlClocksThrottleReasonHwSlowdown,           "hw_slowdown"    },
        { nvmlClocksThrottleReasonHwThermalSlowdown,    "hw_thermal"     },
        { nvmlClocksThrottleReasonSwThermalSlowdown,    "sw_thermal"     },
        { nvmlClocksThrottleReasonHwPowerBrakeSlowdown, "hw_power_brake" },
        { nvmlClocksThrottleReasonSyncBoost,            "sync_boost"     },
        { nvmlClocksThrottleReasonDisplayClockSetting,  "display_clock"  },
    };
    std::string out;
    for (const auto& r : kReasons) {
        if (bits & r.bit) { if (!out.empty()) out += ","; out += r.name; }
    }
    if (out.empty() && bits != 0) out = "unknown";   // a bit we don't name
    return out;
}

}  // namespace

void Gpu::start_recovery_probe(int probe_interval_s) {
    // Idempotent — already running, don't start again.
    bool expected = false;
    if (!recovery_probe_running_.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel)) {
        return;
    }
    recovery_probe_stop_.store(false, std::memory_order_release);
    // Join any prior probe thread that already exited (rare; CAS above
    // prevents two-running, but a previous run that returned voluntarily
    // leaves the thread joinable).
    if (recovery_probe_thread_.joinable()) recovery_probe_thread_.join();

    const int idx = cuda_index_;   // recovery probe targets the PHYSICAL device
    const int interval = std::max(1, probe_interval_s);
    recovery_probe_thread_ = std::thread([this, idx, interval]{
      try {
        spdlog::info("[cuda:{}] recovery probe: started (interval={}s)",
                     idx, interval);
        while (!recovery_probe_stop_.load(std::memory_order_acquire)) {
            // Sleep first so we don't probe the moment the OOM fired.
            for (int s = 0; s < interval && !recovery_probe_stop_.load(); ++s) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
            if (recovery_probe_stop_.load()) break;
            // Already online? (External admin recovery, maybe.)
            if (power_status() == Power::Online) {
                recovery_probe_running_.store(false, std::memory_order_release);
                spdlog::info("[cuda:{}] recovery probe: already online; exiting",
                             idx);
                return;
            }
            // Probing an abandoned or dying carve is futile (go_online would
            // refuse anyway) and each tick pays a process-wide emptyCache;
            // exit and leave the card Offline until restart (round-9 audit).
            if (const auto* a = arena(); a != nullptr && (a->abandoned() || a->poisoned_bytes() > 0)) {
                recovery_probe_running_.store(false, std::memory_order_release);
                spdlog::error("[cuda:{}] recovery probe: arena {} — exiting; card "
                              "stays Offline until restart",
                              idx, a->abandoned() ? "abandoned" : "poisoned");
                return;
            }
            // Small allocation test on the device. Drain PyTorch's
            // caching allocator FIRST — the OOM cascade exhausted
            // recovery, but PyTorch may still be holding allocator
            // pool memory it hasn't returned to the driver. emptyCache
            // hands those blocks back. If the driver can then satisfy
            // 16 MiB the card has effectively recovered.
            void* p = nullptr;
            cudaError_t err = cudaSuccess;
            {
                c10::cuda::CUDAGuard g(static_cast<int8_t>(idx));
                c10::cuda::CUDACachingAllocator::emptyCache();
                err = cudaMalloc(&p, 16ULL * 1024 * 1024);
                if (err == cudaSuccess && p) cudaFree(p);
            }
            if (err == cudaSuccess) {
                spdlog::warn("[cuda:{}] recovery probe: 16 MiB alloc passed — "
                             "bringing GPU back ONLINE",
                             idx);
                go_online();
                recovery_probe_running_.store(false, std::memory_order_release);
                return;
            }
            spdlog::info("[cuda:{}] recovery probe: 16 MiB alloc failed ({}); "
                         "retrying in {}s",
                         idx, cudaGetErrorString(err), interval);
        }
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::info("[cuda:{}] recovery probe: stop requested; exiting", idx);
      } catch (const std::exception& e) {
        // A probe failure (e.g. CUDAGuard/emptyCache throwing, or a Boost
        // system_error) must NEVER escape the thread body — an uncaught
        // exception here would call std::terminate and abort the whole
        // daemon. Log and swallow so the card just stays offline.
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::error("[cuda:{}] recovery probe: aborted by exception ({}); "
                      "probe stopped", idx, e.what());
      } catch (...) {
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::error("[cuda:{}] recovery probe: aborted by unknown exception; "
                      "probe stopped", idx);
      }
    });
}

// On-disk thermal trace. One CSV line per sample per GPU, appended and FLUSHED, so
// the last samples before an Xid 79 / node-condemn survive the event that destroys
// every in-memory copy. Small and bounded: the file is truncated at ~8 MiB.
// Path is [defaults] thermal_trace (INI); empty disables it.
void Gpu::append_thermal_trace(int core_c, int mem_margin_c, int gpu_margin_c,
                               int slowdown_margin_c, int watts, bool throttling) {
    const std::string& path = runtime_tuning().thermal_trace_path;
    if (path.empty()) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    std::error_code ec;
    if (std::filesystem::exists(path, ec)
        && std::filesystem::file_size(path, ec) > (8ull << 20)) {
        std::filesystem::remove(path, ec);   // simple bounded rotation
    }
    std::ofstream f(path, std::ios::app);
    if (!f) return;
    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::duration_cast<std::chrono::seconds>(
        now.time_since_epoch()).count();
    f << secs << ',' << uuid_ << ",cuda:" << cuda_index_
      << ',' << core_c << ',' << mem_margin_c << ',' << gpu_margin_c
      << ',' << slowdown_margin_c << ',' << watts
      << ',' << (throttling ? 1 : 0) << '\n';
    f.flush();   // the whole point: it must be on disk before the card dies
}

void Gpu::start_nvml_probe() {
    if (nvml_probe_thread_.joinable()) return;
    ensure_nvml_init();
    if (!g_nvml_ok.load(std::memory_order_acquire)) return;
    nvml_probe_thread_ = std::thread([this]{
      // Telemetry must never be able to kill the daemon. This body publishes to
      // the EventBus (arbitrary subscriber callbacks), formats strings and logs
      // — any of which can throw — and an exception escaping a thread entry is
      // an unconditional std::terminate for the whole process. A card losing its
      // temperature readings is a diagnostic loss; the fleet dying with it is not.
      try {
        nvmlDevice_t dev{};
        // Resolve the NVML handle by UUID, NOT by index: NVML enumerates by PCI
        // bus order while CUDA uses its own order (and CUDA_VISIBLE_DEVICES
        // remaps CUDA indices entirely), so the NVML index ≠ this->cuda_index_. Using
        // the index read temperature/power/throttle off the WRONG card. The UUID
        // is the same string on both sides (CUDA cudaGetDeviceProperties →
        // canonical "GPU-..."; NVML resolves it directly), so it's unambiguous.
        if (nvmlDeviceGetHandleByUUID(uuid_.c_str(), &dev) != NVML_SUCCESS) {
            spdlog::warn("nvml: GetHandleByUUID({}) failed for cuda:{}", uuid_, cuda_index_);
            return;
        }
        // Foreign-fence watchdog state (redesign P1, plan §5.1.3). The carve
        // takes the card minus a measured reserve; everything the driver
        // hands out beyond that reserve — CUDA context growth, NVENC
        // sessions — comes out of what cudaMemGetInfo reports free. When
        // that figure approaches zero the next foreign allocation fails IN
        // THE FOREIGN CODE (measured: a 5090 at 30,568/32,607 MiB refusing
        // to open an NVENC session), so the fence names the pressure BEFORE
        // the driver refuses. Drift-vs-ledger arithmetic (the stronger
        // check) becomes meaningful in P2 when the stock fallback stops
        // serving; today stock legitimately grows and shrinks with arena
        // misses, so only the floor is armed.
        auto last_fence_warn = std::chrono::steady_clock::time_point{};
        auto last_fence_rescue = std::chrono::steady_clock::time_point{};   // see rescue_now
        std::size_t last_fence_free = SIZE_MAX;
        auto last_drift_warn = std::chrono::steady_clock::time_point{};
        // Ctx-reserve ratchet state (see the drift branch): consecutive
        // shortfall cycles, the per-boot raise ceiling, and the NVML-self
        // baseline captured at the probe's first successful per-process read
        // (i.e. ~boot, before real jobs grow the context) so self_grow
        // measures GROWTH instead of subtracting the mixed reserve — the old
        // form subtracted ~620 MiB of non-attributed driver carve from an
        // attributed-only quantity and printed 0 while we grew ~600 MiB.
        int         drift_streak        = 0;
        // TRIM ENGINE min_retain state (WORKING_PLAN 2.6.b), PER CARD.
        //
        // These were a pair of process-wide `static std::array<...,32>` indexed
        // by cuda_index_, with the WRITE guarded on `cuda_index_ < 32` and the
        // READ clamped with `min(cuda_index_, 31)`. Those two disagree: a card at
        // index >= 32 would never write, but would READ index 31 — trimming
        // against ANOTHER card's committed-demand high-water, which either
        // starves the fence or trims a job's own warm set mid-job, the exact
        // failure min_retain exists to prevent.
        //
        // Unreachable today only because kMaxDevices is 16 in a DIFFERENT header
        // (cuda_arena.hpp) and arena() returns nullptr above it — i.e. the safety
        // was a proof about someone else's one-line edit. Raising that constant
        // would have armed this silently, exactly as the multi-chunk trim
        // underflow was armed. This probe thread is per-Gpu and lives for the
        // Gpu's lifetime, so the state belongs here: no array, no index, nothing
        // to mismatch. Losing the process-wide persistence costs nothing — it is
        // written earlier in the same probe cycle than it is read.
        std::size_t live_hw            = 0;
        int         hw_age             = 0;
        std::chrono::steady_clock::time_point last_hires_warn{};
        std::size_t ctx_ratchet_ceiling = 0;
        std::size_t nvml_self_baseline  = 0;

        // ENERGY METER SOURCE. The driver keeps a per-card energy counter
        // (millijoules since driver load, integrated on the card far faster
        // than any host sampler could poll) on every architecture this fleet
        // runs; differencing it is exact to the counter's resolution. Where a
        // card does not expose it, fall back to trapezoid-integrating the
        // instantaneous power reading at the sampler's own cadence -- the
        // reading itself only refreshes every ~100 ms in the driver, so
        // sampling any faster than that buys nothing, and much slower than
        // that misses whole stages: an SDXL VAE decode is a few hundred ms.
        energy_reset();   // sized once, here; every later sample is a plain store
        unsigned long long energy0_mj = 0;
        bool energy_counter =
            nvmlDeviceGetTotalEnergyConsumption(dev, &energy0_mj) == NVML_SUCCESS;
        if (!energy_counter)
            spdlog::info("nvml: cuda:{} has no energy counter; integrating power draw",
                         cuda_index_);
        std::uint64_t integ_uj  = 0;
        unsigned int  last_mw   = 0;
        auto          last_t    = std::chrono::steady_clock::now();
        bool          have_last = false;
        // ONE SOURCE, EVER. The two sources have unrelated baselines -- the
        // counter is mJ since driver load, the integrator is mJ since it
        // started -- and a ring that mixes them reads a zero interval going
        // into the switch and a spurious spike coming out of it. So the
        // first counter failure latches the fallback for good and voids the
        // ring, so no interval ever straddles two baselines. The switching
        // call then seeds the empty ring with the integrator's first sample
        // (0 mJ, since it has integrated nothing yet), which is what the
        // next sample needs as its interval partner.
        auto take_energy_sample = [&]() {
            const std::int64_t wall_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
            if (energy_counter) {
                unsigned long long mj = 0;
                if (nvmlDeviceGetTotalEnergyConsumption(dev, &mj) == NVML_SUCCESS) {
                    // The counter is millijoules; the ring is microjoules.
                    energy_sample(wall_ms, (mj >= energy0_mj ? mj - energy0_mj : 0) * 1000);
                    return;
                }
                energy_counter = false;
                spdlog::warn("nvml: cuda:{} energy counter failed after start; "
                             "integrating power draw from here on", cuda_index_);
                energy_reset();   // the ring's old baseline is void from here
            }
            unsigned int mw = 0;
            if (nvmlDeviceGetPowerUsage(dev, &mw) != NVML_SUCCESS) return;
            const auto now = std::chrono::steady_clock::now();
            if (have_last) {
                // Trapezoid, in integers: mean mW x ms IS microjoules.
                const std::uint64_t dt_ms = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - last_t).count());
                integ_uj += (std::uint64_t(mw) + std::uint64_t(last_mw)) * dt_ms / 2;
            }
            last_mw = mw; last_t = now; have_last = true;
            energy_sample(wall_ms, integ_uj);
        };

        while (!nvml_stop_.load(std::memory_order_acquire)) {
            // The configured power cap (nvidia-smi -pl). Read on the slow pass:
            // it changes when an operator changes it, not per stage. Recorded
            // on every queue_stages row so a card's draw can always be read
            // against what it was allowed to draw at the time.
            {
                unsigned int cap_mw = 0;
                if (nvmlDeviceGetPowerManagementLimit(dev, &cap_mw) == NVML_SUCCESS)
                    power_limit_w_.store(static_cast<int>(cap_mw / 1000),
                                         std::memory_order_release);
            }
            unsigned int temp = 0;
            unsigned long long throttle_reasons = 0;
            unsigned int power_mw = 0;
            // These two are deprecated in newer NVML headers in favor of the
            // *V / *EventReasons variants, which aren't uniformly available
            // across the driver versions the fleet runs. The legacy calls work
            // identically; suppress the deprecation locally rather than change
            // telemetry behavior across the fleet.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
            nvmlDeviceGetCurrentClocksThrottleReasons(dev, &throttle_reasons);
#pragma GCC diagnostic pop
            nvmlDeviceGetPowerUsage(dev, &power_mw);
            // The "non-throttling" mask: GpuIdle + Applications Clocks
            // Setting. Anything else is a real throttle reason.
            constexpr unsigned long long kNonThrottle =
                nvmlClocksThrottleReasonGpuIdle
              | nvmlClocksThrottleReasonApplicationsClocksSetting
              | nvmlClocksThrottleReasonNone;
            const unsigned long long real = throttle_reasons & ~kNonThrottle;
            const bool throttling = real != 0;
            // Thermal throttling SPECIFICALLY — a power cap is not heat, and the
            // margin check below uses this as corroboration.
            const bool thermal_throttle =
                (throttle_reasons & (nvmlClocksThrottleReasonHwThermalSlowdown
                                   | nvmlClocksThrottleReasonSwThermalSlowdown)) != 0;
            set_throttling(throttling, static_cast<int>(temp),
                           throttling ? decode_throttle_reasons(real)
                                      : std::string{});
            power_draw_w_.store(static_cast<int>(power_mw / 1000),
                                std::memory_order_release);

            // THERMAL MARGINS + PERSISTED TRACE.
            //
            // Core temperature alone does NOT predict the failure we actually hit: a card
            // whose thermal interface has degraded reads a comfortable core temp while its
            // HOTSPOT / memory junction runs 30 C hotter, and the first symptom is Xid 79
            // ("GPU has fallen off the bus") — which condemns the whole node, so every
            // in-memory sample dies with it. Consumer cards expose the margin-to-limit
            // fields rather than a raw hotspot, so sample those and APPEND TO DISK: the
            // trace has to outlive the crash to be worth anything.
            {
                nvmlFieldValue_t f[3]{};
                f[0].fieldId = NVML_FI_DEV_TEMPERATURE_MEM_MAX_TLIMIT;   // memory-junction margin
                f[1].fieldId = NVML_FI_DEV_TEMPERATURE_GPU_MAX_TLIMIT;   // core-max margin
                f[2].fieldId = NVML_FI_DEV_TEMPERATURE_SLOWDOWN_TLIMIT;  // margin to slowdown
                auto val = [&](const nvmlFieldValue_t& v) -> int {
                    if (v.nvmlReturn != NVML_SUCCESS) return -1;
                    switch (v.valueType) {
                        case NVML_VALUE_TYPE_SIGNED_INT:   return v.value.siVal;
                        case NVML_VALUE_TYPE_UNSIGNED_INT: return static_cast<int>(v.value.uiVal);
                        case NVML_VALUE_TYPE_UNSIGNED_LONG:return static_cast<int>(v.value.ulVal);
                        case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
                                                           return static_cast<int>(v.value.ullVal);
                        default: return -1;
                    }
                };
                int mem_margin = -1, gpu_margin = -1, slow_margin = -1;
                if (nvmlDeviceGetFieldValues(dev, 3, f) == NVML_SUCCESS) {
                    mem_margin  = val(f[0]);
                    gpu_margin  = val(f[1]);
                    slow_margin = val(f[2]);
                }
                mem_margin_c_.store(mem_margin, std::memory_order_relaxed);
                gpu_margin_c_.store(gpu_margin, std::memory_order_relaxed);

                // A shrinking margin under load is the degraded-interface signature the
                // operator can act on (repaste / repad) BEFORE the card drops off the bus.
                // Rate-limited so a hot run doesn't flood the log.
                // NVML coverage for these fields is UNEVEN, and the naive combine
                // (max over the two, so a missing field can't mask a real one) was
                // exactly backwards: on this fleet the mem-junction field returns
                // NOT_SUPPORTED (-1) while the core-max field returns SUCCESS with a
                // constant 0, so max(-1, 0) = 0 tripped the threshold on every card at
                // every temperature — including a 27 C card idling at 24 W. Months of
                // "consider repaste" on healthy hardware.
                //
                // The mem-junction margin is the reading this check EXISTS for: core
                // can look comfortable while the junction runs 30 C hotter, which is
                // the whole premise. So require that field to be valid. A core-only
                // margin is not evidence of a degraded interface by itself — the core
                // number is the one we already have as a plain temperature — and is
                // only trusted when the card is genuinely THERMALLY throttling (a power
                // cap doesn't count).
                const bool mem_valid = mem_margin >= 0;
                const bool gpu_valid = gpu_margin >= 0;
                int worst = -1;
                if (mem_valid && gpu_valid)        worst = std::min(mem_margin, gpu_margin);
                else if (mem_valid)                worst = mem_margin;
                else if (gpu_valid && thermal_throttle) worst = gpu_margin;
                if (worst >= 0 && worst <= 5) {
                    const auto tnow = std::chrono::steady_clock::now();
                    if (last_thermal_warn_.time_since_epoch().count() == 0
                        || tnow - last_thermal_warn_ >= std::chrono::seconds(60)) {
                        last_thermal_warn_ = tnow;
                        spdlog::warn("[cuda:{}] THERMAL MARGIN {} C from limit (core {} C, "
                                     "mem-junction margin {} C, core margin {} C, {} W){} — a "
                                     "shrinking margin under load is the classic degraded "
                                     "thermal-interface signature; consider repaste/repad "
                                     "before this card falls off the bus.",
                                     cuda_index_, worst, static_cast<int>(temp),
                                     mem_margin, gpu_margin, power_mw / 1000,
                                     throttling ? " THROTTLING" : "");
                    }
                }
                append_thermal_trace(static_cast<int>(temp), mem_margin, gpu_margin,
                                     slow_margin, static_cast<int>(power_mw / 1000),
                                     throttling);
            }
            // Foreign-fence floor check, once per probe cycle (~5 s). This
            // thread does no other CUDA work, so binding it to the card once
            // per cycle is safe and cheap.
            {
                std::size_t free_b = 0, total_b = 0;
                // ONE SNAPSHOT for this whole probe cycle: driver free/total
                // AND stock's reserved/live, taken together BEFORE the
                // fence-floor branch can emptyCache(). The first cut queried
                // stock AFTER the flush, so in exactly the fence-pressure
                // cycles the drift note below saw post-flush stock ≈ 0
                // against pre-flush free_b — and persisted the just-flushed
                // cache as permanent context overhead (audit of 2f8bace,
                // CRITICAL). A failed stats query marks the snapshot invalid
                // rather than zero: zero means "no stock", not "unknown".
                std::size_t stock_resv = 0, stock_live = 0;
                bool stock_ok = false;
                const bool meminfo_ok =
                    cudaSetDevice(cuda_index_) == cudaSuccess &&
                    cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
                if (meminfo_ok) {
                    // ASK THE STOCK ALLOCATOR BY NAME.
                    //
                    // This read cca::getDeviceStats(), which resolves through
                    // c10's INSTALLED allocator — and that is US. In Own mode on
                    // a carved card FbCudaAllocator::getDeviceStats answers from
                    // the ARENA ledger (allocated = va_live, reserved =
                    // committed + pool_held), so the "[fence-floor] stock cache
                    // flushed" line below has been printing ARENA bytes under the
                    // word "stock" for its entire life.
                    //
                    // The log proves it: 411 of 1058 samples report live >
                    // reserved, which no caching allocator can do and the arena
                    // does routinely under lazy decommit, and the largest printed
                    // "stock" reserved is 30994 MiB on a 32 GiB card. stock() is
                    // the fallback handle itself and cannot be re-routed through
                    // us.
                    try {
                        if (auto* fa = fb::FbCudaAllocator::instance().stock()) {
                            const auto st = fa->getDeviceStats(
                                static_cast<c10::DeviceIndex>(cuda_index_));
                            stock_resv = static_cast<std::size_t>(
                                st.reserved_bytes[0].current);
                            stock_live = static_cast<std::size_t>(
                                st.allocated_bytes[0].current);
                            stock_ok = true;
                        } else {
                            // install() bailed ("no stock allocator to forward
                            // to; NOT installing"), so c10's installed allocator
                            // IS the stock one and cca is correct here. Without
                            // this branch the daemon would print UNAVAILABLE in
                            // the one configuration where the old code was right.
                            namespace cca = c10::cuda::CUDACachingAllocator;
                            const auto st = cca::getDeviceStats(cuda_index_);
                            stock_resv = static_cast<std::size_t>(
                                st.reserved_bytes[0].current);
                            stock_live = static_cast<std::size_t>(
                                st.allocated_bytes[0].current);
                            stock_ok = true;
                        }
                    } catch (...) {}
                }
                // TRIM ENGINE (WORKING_PLAN 2.6): this probe cycle IS the
                // trim cadence — never per-allocation. The committed-demand
                // high-water over a ~60 s sliding window is the min-retain,
                // so a job's own warm set never trims mid-job.
                fb::Arena* fence_ar =
                    fb::FbCudaAllocator::instance().arena(cuda_index_);
                if (fence_ar != nullptr) {
                    const auto st = fence_ar->space_stats();
                    if (st.va_live >= live_hw) { live_hw = st.va_live; hw_age = 0; }
                    else if (++hw_age >= 12) { live_hw = st.va_live; hw_age = 0; }  // ~60 s window
                    // FENCE RECONCILIATION (2.2.e): measure what the foreign
                    // set holds beyond the boot model and post it as a
                    // budget squeeze, fresh each cycle (relaxes when the
                    // foreign set shrinks — nothing ratchets, nothing
                    // persists). Without this the space re-commits to its
                    // boot-time B while cuDNN plans and NVENC sessions grow,
                    // and cuBLAS' INTERNAL cudaMallocs die in the tug-of-war
                    // (measured: driver-free 1-15 MiB, GEMM INTERNAL_ERROR,
                    // first soak hour).
                    {
                        // REACTIVE ONLY (owner design rule, 2026-08-26): the
                        // budget was assigned at boot precisely so runtime
                        // policy never depends on NVML/cudaMemGetInfo. The
                        // measured-identity posting that sat here was a
                        // night-long source of self-strangulation: it read
                        // our own in-flight commits, trim stashes, mid-trim
                        // victims, and NVML attribution lag as FOREIGN
                        // pressure and shrank eff_budget with them — four
                        // accounting patches later it still lagged bursts.
                        // The one honest foreign-pressure signal is the
                        // driver itself refusing MemCreate, and the ladder's
                        // AIMD attack already raises the squeeze on exactly
                        // that. The watchdog's job is now only to DECAY it:
                        // halve per 5 s tick, so a burst's squeeze is gone
                        // within ~30 s of the pressure ending, and a genuine
                        // sustained storm re-arms itself faster than we
                        // decay (attacks are rate-limited to 128 MiB/250 ms;
                        // one failure per ~5 s sustains the level). Driver
                        // free/NVML readings below remain telemetry only.
                        //
                        // AND THE DECAY NOW REACHES ZERO. A LEARNED FLOOR was
                        // raised here on quiescent ticks and clamped that
                        // decay; it is deleted. Six iterations, six production
                        // failure modes, and it never measured what it claimed
                        // to — see the derivation on
                        // VmmSpace::set_budget_squeeze. The short version: its
                        // input (the AIMD squeeze) counts how LONG an episode
                        // lasted, not how many bytes are missing; its arming
                        // gate ANTI-correlated with genuine refusals (dev=5
                        // armed 2305 times with zero refusals and carried the
                        // highest floor); and its cap had degenerated to a
                        // hardcoded 512 MiB on every card that fills.
                        //
                        // What this buys: a card that has one bad hour now
                        // recovers to the flat reserve in ~30 s instead of
                        // carrying a fraction of that hour for the rest of the
                        // boot.
                        //
                        // BE PRECISE ABOUT WHAT THIS DOES NOT BUY. The maltose
                        // catastrophe (floors at budget/4 = 2840 MiB, tiled VAE
                        // decode median 22,420 ms, cured by a restart) was
                        // caused by the RATCHET, and ca1c8ba had ALREADY capped
                        // that at max(budget - granted, 512 MiB); the largest
                        // floor anywhere in the log after it is 542 MiB. So
                        // this deletion buys correctness and ~200 lines, not
                        // that 8.8x. Do not credit it with that number, and do
                        // not expect a latency change from it.
                        // ...BUT NOT BELOW THE OUT-OF-ARENA RESERVE.
                        //
                        // The LEARNER was junk and is gone. The ~512 MiB
                        // STANDING RESERVE it incidentally held is NOT, and
                        // the distinction is the whole result of this redesign:
                        // there is no wall to learn, there is a flat reserve.
                        //
                        // committed rides budget - squeeze (53 of 53 samples
                        // this boot, MINIMUM slack 24 MiB, median 264), so
                        // letting the squeeze decay to zero lifts the ledger
                        // ceiling ~450 MiB into physical the card does not
                        // have, and admissible_bytes() spends the same term so
                        // the scheduler offers work to fill it. The AIMD cannot
                        // cover that: it only fires when the ARENA's
                        // cuMemCreate fails, while this consumer class fails
                        // INSIDE cuBLAS/cuDNN/NVENC, and cublasGemmEx has no
                        // unfused fallback — the stage dies.
                        //
                        // Single-variable evidence, 9 boots / ~48 h on glucose:
                        // b6 (15:51-16:15) is the ONLY boot whose squeeze
                        // median fell below ~416 (it was 326) and the ONLY one
                        // with cublasGemmEx kills (6). The obvious confounder
                        // is refuted: b6 also had the LOWEST out-of-arena video
                        // demand of all nine (6 nvenc lines against 374 in b7),
                        // so the kills were not extra NVENC pressure.
                        //
                        // Same constant the other out-of-arena rescue sites
                        // already use (video_encoder.cpp and gpu_runner.cpp's
                        // single OOM-path site — both deficit-sized) and the
                        // same one the yield below uses — not a new guess. No stamp, no streak, no
                        // CAS, no quiescence gate, no ratchet, and bounded by
                        // construction, so nothing can grow over a multi-week
                        // run. A transient co-tenant's squeeze ABOVE 512 MiB
                        // still decays away in ~30 s exactly as before.
                        //
                        // Deliberately NOT folded into the carve/budget
                        // instead: cuda_allocator.cpp:938 refuses hires on
                        // <=13 GiB cards when budget < kHiresFloor (10276 MiB)
                        // and maltose carries only 63-166 MiB of margin, so
                        // taking ~400 MiB off the budget would silently stop
                        // max-dims hires being placed on every 12 GiB card.
                        // This touches neither span() nor budget.
                        // CONVERGE TO THE RESERVE FROM BOTH DIRECTIONS, and
                        // only on a card that has actually shown pressure.
                        //
                        // `if (cur > reserve) set(max(cur/2, reserve))` was the
                        // first cut and it does NOT deliver a reserve: a card
                        // sitting BELOW 512 fails the test, so it never decays
                        // and never rises either. Measured within 5 minutes of
                        // the first deploy — maltose cards latched at
                        // squeeze=128MiB and glucose sat at squeeze=0MiB, i.e.
                        // the standing reserve this whole clamp exists to
                        // provide was absent on every card, and 128 is BELOW
                        // the 326 median that produced b6's cublasGemmEx kills.
                        // That is the regression the audit blocked on, shipped
                        // by the fix meant to prevent it.
                        //
                        // Honesty gate, two levels (superseding the old
                        // bare cur>0 rationale): a card that never had a
                        // cuMemCreate failure is charged NOTHING — the
                        // `attacked` test below distinguishes a real
                        // shortfall (arms the flat 512 MiB reserve for the
                        // boot; spikes above it halve away per ~5 s tick)
                        // from a yield-only squeeze, which decays to zero.
                        // Bounded, unlearned, symmetric.
                        const std::size_t cur = st.budget_squeeze;
                        if (cur > 0) {
                            // The flat standing reserve is armed ONLY by a
                            // real cuMemCreate shortfall (r-w1 SQ-3): a
                            // squeeze raised solely by yield_to_driver's
                            // reserve-what-you-gave path — a card that has
                            // never refused a MemCreate — decays all the
                            // way to zero, keeping the documented "charged
                            // NOTHING absent demonstrated pressure" policy
                            // and keeping 12 GiB cards clear of kHiresFloor.
                            const bool attacked =
                                st.last_shortfall_ms != 0;
                            const std::size_t floor_b =
                                attacked ? fb::kDriverRescueBytes
                                         : std::size_t{0};
                            const std::size_t next =
                                cur / 2 > floor_b ? cur / 2 : floor_b;
                            if (next != cur)
                                fence_ar->set_budget_squeeze(next);
                        }

                        // THE RESERVE MUST NOT SILENTLY EAT HIRES CAPABILITY.
                        // The boot check in cuda_allocator.cpp tests the carved
                        // budget, but the dispatch-side reject gate compares
                        // against planner_discounted_ceiling() = span - squeeze
                        // - settle discount. A flat 512 MiB reserve is more
                        // than 3x the 63-166 MiB of margin a 12 GiB card clears
                        // carve with, so the card could stop being offered
                        // max-dims hires jobs mid-boot with nothing in the log
                        // saying so -- a silent violation of the owner rule
                        // that 12 GiB cards MUST place max dims.
                        //
                        // span - squeeze is an UPPER BOUND on that ceiling (the
                        // settle discount only subtracts further), so if even
                        // this is under the floor the card definitely cannot
                        // advertise hires. Cheap: two atomics, no stats() scan.
                        // Measured maltose 2026-08-30: live ceilings 10710-11360
                        // against a 10276 floor, so this is a tripwire for a
                        // margin that exists today, not a live alarm.
                        {
                            const std::size_t span_b = fence_ar->span().bytes;
                            const std::size_t upper  =
                                span_b > cur ? span_b - cur : 0;
                            // ONLY when the SQUEEZE is what pushed it under.
                            // A card whose span was never above the floor is
                            // simply not a hires card — lactose's 4060 Ti
                            // (7352 MiB, tag+upscale only) tripped the first
                            // version of this check with squeeze=0, which is
                            // pure noise: it was never going to serve max-dims
                            // hires and the boot check already owns that case.
                            // span >= floor > span - squeeze is precisely "the
                            // reserve ate hires capability", which is the only
                            // thing this tripwire is for.
                            if (span_b >= fb::kHiresFloor &&
                                upper < fb::kHiresFloor &&
                                (last_hires_warn.time_since_epoch().count() == 0 ||
                                 std::chrono::steady_clock::now() - last_hires_warn >=
                                     std::chrono::seconds(300))) {
                                last_hires_warn = std::chrono::steady_clock::now();
                                spdlog::warn(
                                    "[cuda:{}] HIRES CAPABILITY AT RISK: span {} MiB "
                                    "- squeeze {} MiB = {} MiB is under the {} MiB "
                                    "max-dims hires floor, before the settle "
                                    "discount. This card will be REJECTED for "
                                    "max-dims hires at admission while this holds.",
                                    cuda_index_, span_b >> 20, cur >> 20,
                                    upper >> 20, fb::kHiresFloor >> 20);
                            }
                        }
                    }
                }
                // The drift check further down must see the POST-trim free,
                // or every successful trim is followed by a stale-snapshot
                // FOREIGN DRIFT error (measured on the first soak minute:
                // trim released 378 MiB at .562 and the drift line printed
                // free=1 MiB at .574 from the cycle-top snapshot).
                std::size_t free_cur = free_b;
                if (meminfo_ok && free_b < fb::kDriverFenceFloor) {
                    // Release physical back to the driver: POOLED handles
                    // first (free to give), then ref==0 idle granules LRU,
                    // until the floor plus a 256 MiB margin is restored.
                    if (fence_ar != nullptr) {
                        const auto tr = fence_ar->trim_space(
                            free_b,
                            fb::kDriverFenceFloor + (256ull << 20),
                            live_hw);
                        if (tr.pooled_released + tr.bytes_unmapped > 0)
                            spdlog::info(
                                "[cuda:{}] [fence-trim] released {} MiB of "
                                "pooled handles, decommitted {} granules "
                                "({} MiB) back to the driver",
                                cuda_index_, tr.pooled_released >> 20,
                                tr.granules_unmapped,
                                tr.bytes_unmapped >> 20);
                    }
                    std::size_t free_now = free_b;
                    {
                        std::size_t t2 = 0;
                        if (cudaMemGetInfo(&free_now, &t2) != cudaSuccess) {
                            free_now = free_b;
                            cudaGetLastError();
                        }
                    }
                    free_cur = free_now;
                    const auto tnow = std::chrono::steady_clock::now();
                    if (free_now < fb::kDriverFenceFloor) {
                        // The WARN is rate-limited; the rescue below is NOT --
                        // nesting it inside the limiter made the emergency
                        // give-back fire once a minute instead of every probe.
                        const bool warn_now =
                            last_fence_warn.time_since_epoch().count() == 0 ||
                            tnow - last_fence_warn >= std::chrono::seconds(60);
                        if (warn_now) last_fence_warn = tnow;
                        // The rescue fires on the first breach, then every 30 s
                        // while the card stays under the floor, or sooner if
                        // free keeps FALLING -- not every 5 s probe: on a card
                        // permanently under the floor (a resident foreign
                        // consumer) that was a process-wide stock flush plus a
                        // decommit/recommit cycle twelve times a minute.
                        const bool rescue_now = warn_now
                            || last_fence_rescue.time_since_epoch().count() == 0
                            || tnow - last_fence_rescue >= std::chrono::seconds(30)
                            || free_now < last_fence_free;
                        last_fence_free = free_now;
                        if (rescue_now) {   // (closes before the watchdog below; a `continue` here skipped it)
                        last_fence_rescue = tnow;
                        if (warn_now) spdlog::warn("[cuda:{}] FOREIGN FENCE PRESSURE: {} MiB free "
                                     "outside managed memory (total {} MiB) even "
                                     "after trim. The next driver-side allocation — "
                                     "an NVENC session, context growth — will fail "
                                     "in the foreign code, not ours.",
                                     cuda_index_, free_now >> 20, total_b >> 20);
                        // Stock flush PLUS the squeeze converter (audit
                        // findings C2/C3): the AIMD squeeze measures how
                        // much the foreign set needs, but on a warm card the
                        // zero-commit fast path never pays it down — nothing
                        // turned squeeze into DRIVER-free bytes once the full
                        // sweep here was retired. Yield exactly the measured
                        // squeeze from this card's idle set, bounded, so a
                        // genuine foreign consumer (or NVENC, or cuBLAS)
                        // actually receives the memory the fence identity
                        // says it is owed.
                        fb::FbCudaAllocator::instance().emptyStockCache();
                        // fence_ar is nullptr on an uncarved card (carve
                        // failure is a survived degraded mode) — and a
                        // stock-run card is exactly the card likely to
                        // breach the fence floor. Guard like trim_space
                        // above does (verify audit F1/C2).
                        if (fence_ar != nullptr) {
                            // FUND THE RESCUE FROM THE SHORTFALL THIS TICK
                            // JUST MEASURED, NOT FROM A LEDGER COUNTER.
                            //
                            // This used to read space_stats().budget_squeeze,
                            // and in practice that meant the LEARNED FLOOR:
                            // measured on glucose 2026-08-29, `squeeze` equalled
                            // `floor` on 34 of 36 samples, and every yield taken
                            // on this branch asked 398-484 MiB while the live
                            // AIMD had already decayed away. Deleting the floor
                            // without touching this line would therefore have
                            // silently set owed to 0 — yield_to_driver returns
                            // immediately at bytes == 0 — and turned the ONLY
                            // proactive driver-side give-back in the process
                            // into a no-op. cuBLAS and cuDNN have no yield call
                            // site of their own; their internal cudaMalloc fails
                            // inside the library, and cublasGemmEx has no
                            // unfused fallback, so it kills the stage. That is
                            // ca1c8ba's incident exactly (2x
                            // CUBLAS_STATUS_INTERNAL_ERROR + 2x "CUDA error:
                            // unknown error" within 20 minutes of deploy).
                            //
                            // The honest amount is the distance from measured
                            // driver-free up to kDriverRescueBytes — the SAME
                            // form and the SAME constant the other rescue
                            // sites in this process already use
                            // (video_encoder.cpp's
                            // `yield_to_driver(kDriverRescueBytes - free_b)`
                            // and gpu_runner.cpp's single OOM-path site,
                            // deficit-sized since r-w1b B1). No new constant,
                            // and every out-of-arena rescue agrees on the
                            // target.
                            //
                            // Deliberately NOT trim_space's target
                            // (kDriverFenceFloor + 256 MiB = 384): that is the
                            // ROUTINE give-back's goal, and we only reach this
                            // branch BECAUSE that trim already ran and failed
                            // to get there. This is the emergency path for the
                            // out-of-arena class, so it targets the constant
                            // measured for that class. 512 MiB also sits ABOVE
                            // what the deleted floor was actually delivering
                            // here (398-484 MiB on glucose), so this is not a
                            // reduction in headroom on any measured event.
                            // RE-MEASURE AFTER THE STOCK FLUSH. free_now was
                            // taken before emptyStockCache() a few lines up,
                            // and that flush can hand a lot of reserved-but-
                            // unallocated memory straight back to the driver.
                            // Sizing the yield off the pre-flush reading meant
                            // decommitting arena idle granules to fix pressure
                            // the flush had already fixed — the error is in the
                            // safe direction (we give back too much, and pay to
                            // re-commit later) but it is still wasted driver
                            // work at the worst possible moment.
                            std::size_t free_post = free_now;
                            {
                                std::size_t t3 = 0;
                                if (cudaMemGetInfo(&free_post, &t3) != cudaSuccess) {
                                    free_post = free_now;
                                    cudaGetLastError();
                                }
                            }
                            const std::size_t owed =
                                fb::kDriverRescueBytes > free_post
                                    ? fb::kDriverRescueBytes - free_post
                                    : 0;
                            if (owed > 0)
                                (void)fence_ar->yield_to_driver(owed);
                        }
                        std::size_t free_after = 0, tot_after = 0;
                        if (cudaMemGetInfo(&free_after, &tot_after) ==
                            cudaSuccess) {
                            // THE stock_ok FLAG IS THE WHOLE POINT, and it had no
                            // reader. A failed stats query leaves both counters
                            // at zero, and zero here reads as "the stock cache
                            // held nothing, so this fence pressure is entirely
                            // foreign" — the exact wrong conclusion to hand an
                            // operator, in the one branch that fires only when
                            // the card is ALREADY out of driver memory. Unknown
                            // now prints as unknown.
                            //
                            // BOTH allocators are named, because the old line
                            // printed arena bytes labelled "stock". In Own mode
                            // the stock figures are usually ~0 and the
                            // informative half is the arena's.
                            std::size_t arena_resv = 0, arena_live = 0;
                            if (fence_ar != nullptr) {
                                const auto ast = fence_ar->space_stats();
                                arena_resv = ast.committed + ast.pool_held;
                                arena_live = ast.va_live;
                            }
                            const std::string held =
                                stock_ok
                                    ? ("stock held " + std::to_string(stock_resv >> 20) +
                                       " MiB reserved (" + std::to_string(stock_live >> 20) +
                                       " MiB live) before the flush")
                                    : std::string("stock stats UNAVAILABLE");
                            spdlog::info(
                                "[cuda:{}] [fence-floor] stock cache flushed: {}; "
                                "arena {} MiB committed+pooled ({} MiB live) — "
                                "driver-free {} -> {} MiB",
                                cuda_index_, held, arena_resv >> 20,
                                arena_live >> 20, free_now >> 20,
                                free_after >> 20);
                        }
                        // No hint writer here any more: the ctx-overhead
                        // ratchet is DELETED with the reserve model (plan
                        // 2.11.c). Nothing persists, nothing can poison the
                        // next boot — the budget is re-measured fresh there.
                        }   // rescue_now
                    }
                }
                // Foreign-fence WATCHDOG (reconcile, not just floor). Under
                // lazy decommit our real driver-side footprint is COMMITTED
                // physical (mapped granules + pooled handles), not the
                // budget: the driver should hold total − committed − pool −
                // modeled-reserve. Persistent shortfall means something
                // un-modeled is growing in the foreign region — the drift
                // the fence exists to make LOUD instead of silently eating
                // the reserve until a session open dies. The WARN survives
                // the redesign; only the hint writers died (plan 2.6.d).
                if (total_b > 0) {
                    const auto* ar =
                        fb::FbCudaAllocator::instance().arena(cuda_index_);
                    std::size_t carve = 0;   // our committed driver footprint
                    // SAME-INSTANT PAIR, or the line lies: free_cur from the
                    // cycle top vs a carve read here straddles any flush or
                    // commit burst the probe body itself triggered — measured
                    // as phantom "27 GiB un-modeled, self-growth 0" lines
                    // every warm-up (2026-08-26 08:57-09:03). Telemetry only,
                    // but a diagnostic that cries wolf at [error] is worse
                    // than none.
                    {
                        std::size_t f2 = 0, t2 = 0;
                        if (cudaMemGetInfo(&f2, &t2) == cudaSuccess)
                            free_cur = f2;
                        cudaGetLastError();
                    }
                    std::size_t space_in_flight = 0;   // ratchet quiescence
                    if (ar != nullptr && ar->carved()) {
                        const auto st = ar->space_stats();
                        // st.physical — see the identity squeeze above.
                        carve = st.physical;
                        space_in_flight = st.in_flight;
                    }
                    constexpr std::size_t kDriftSlack = 256ull << 20;
                    // STATIC model. reserved_vram_bytes() is re-anchored at
                    // startup AFTER the pinned taggers load and warm
                    // (main.cpp), so everything our own startup costs
                    // driver-side is in the reserve, not in this check's
                    // shortfall.
                    const std::size_t modeled =
                        carve + reserved_vram_bytes() + kDriftSlack;
                    // Dead-band: a shortfall inside one fence floor is
                    // measurement noise between two racing snapshots
                    // (observed: a 10 MiB "drift" line mid-soak), not a
                    // foreign consumer worth an [error].
                    // CTX-RESERVE RATCHET (in-run, upward-only, never
                    // persisted — plan 2.11.c holds; the squeeze stays
                    // purely reactive per the no-NVML-in-policy rule, this
                    // adjusts TELEMETRY's model only). The empirical hunt
                    // (2026-08-26 evening) proved the recurring ~300 MiB
                    // shortfall is our own lazy first-use context — each
                    // family's first real job loads its cubins/cuDNN plans/
                    // handle scratch, saturating in ~90 min to a per-boot
                    // ceiling ~830 MiB above the post-warm anchor, then flat
                    // for hours while drv_calls grew 5.5x. Absorb it: after
                    // a persistent shortfall (~2 min of 5 s cycles), sampled
                    // only while QUIESCENT (no in-flight commits, no NVENC
                    // session whose transient memory would pollute the
                    // sample), raise the ctx term to the measured non-arena
                    // footprint, capped at boot ctx + 512 MiB so a genuine
                    // foreign co-tenant stays LOUD instead of being modeled
                    // away.
                    if (ctx_ratchet_ceiling == 0)
                        ctx_ratchet_ceiling =
                            cuda_ctx_bytes_.load(std::memory_order_acquire) +
                            (512ull << 20);
                    // NVML-self helper + first-cycle baseline (see the
                    // declarations at the loop top).
                    const auto nvml_self_used = [&]() -> long long {
                        unsigned int n = 0;
                        if (nvmlDeviceGetComputeRunningProcesses(dev, &n,
                                                                 nullptr)
                                != NVML_ERROR_INSUFFICIENT_SIZE || n == 0)
                            return -1;
                        std::vector<nvmlProcessInfo_t> procs(n + 4);
                        unsigned int cap =
                            static_cast<unsigned int>(procs.size());
                        if (nvmlDeviceGetComputeRunningProcesses(
                                dev, &cap, procs.data()) != NVML_SUCCESS)
                            return -1;
                        const auto self_pid =
                            static_cast<unsigned int>(::getpid());
                        for (unsigned int k = 0; k < cap; ++k)
                            if (procs[k].pid == self_pid &&
                                procs[k].usedGpuMemory != ~0ull)
                                return static_cast<long long>(
                                    procs[k].usedGpuMemory);
                        return -1;
                    };
                    if (nvml_self_baseline == 0) {
                        const long long u = nvml_self_used();
                        if (u >= 0)
                            nvml_self_baseline =
                                static_cast<std::size_t>(u) > carve
                                    ? static_cast<std::size_t>(u) - carve
                                    : 1;
                    }
                    if (carve > 0 && total_b > modeled &&
                        free_cur + fb::kDriverFenceFloor < total_b - modeled) {
                        ++drift_streak;
                        if (drift_streak >= 24 && space_in_flight == 0 &&
                            nvenc_sessions_in_use() == 0) {
                            const std::size_t occupied =
                                total_b > free_cur ? total_b - free_cur : 0;
                            const std::size_t nonarena =
                                occupied > carve + cudnn_ws_bytes_.load(
                                                        std::memory_order_acquire)
                                    ? occupied - carve -
                                          cudnn_ws_bytes_.load(
                                              std::memory_order_acquire)
                                    : 0;
                            const std::size_t want =
                                std::min(nonarena, ctx_ratchet_ceiling);
                            if (want > cuda_ctx_bytes_.load(
                                           std::memory_order_acquire)) {
                                spdlog::info(
                                    "[cuda:{}] ctx-reserve ratchet: absorbing "
                                    "{} MiB of measured first-use context "
                                    "growth into the modeled reserve (was {} "
                                    "MiB, ceiling {} MiB) — drift telemetry "
                                    "now measures beyond this level",
                                    cuda_index_, want >> 20,
                                    cuda_ctx_bytes_.load(
                                        std::memory_order_acquire) >> 20,
                                    ctx_ratchet_ceiling >> 20);
                                raise_ctx_overhead(want);
                            }
                            drift_streak = 0;
                        }
                    } else {
                        drift_streak = 0;
                    }
                    if (carve > 0 && total_b > modeled &&
                        free_cur + fb::kDriverFenceFloor < total_b - modeled) {
                        const auto tnow = std::chrono::steady_clock::now();
                        if (last_drift_warn.time_since_epoch().count() == 0 ||
                            tnow - last_drift_warn >=
                                std::chrono::seconds(120)) {
                            last_drift_warn = tnow;
                            // The ctx-overhead hint writer that sat here is
                            // DELETED with the reserve model (plan 2.11.c):
                            // nothing measured mid-run persists to the next
                            // boot, so a poisoned figure cannot shrink any
                            // card's budget again. The measurement below is
                            // for THIS log line only.
                            // ATTRIBUTION, not suppression: the shortfall is
                            // real either way, but "our own process grew
                            // after startup" (a family's first job lazily
                            // loading its cubins/plans) and "another process
                            // moved in" are different pages of the runbook.
                            // Split the number via NVML per-process usage so
                            // the line says which it is. A failed query
                            // reports the split as unknown.
                            // GROWTH vs the first-cycle baseline — the old
                            // form subtracted reserved_vram_bytes(), a MIXED
                            // quantity whose ~620 MiB of non-attributed
                            // driver/GSP carve does not appear in the
                            // attributed nvml figure, so up to that much
                            // genuine self growth printed as 0 (measured
                            // 2026-08-26: '0' beside ~600 MiB of real
                            // first-use context growth).
                            long long self_grow = -1;
                            {
                                const long long u = nvml_self_used();
                                if (u >= 0 && nvml_self_baseline > 0) {
                                    const std::size_t nonarena =
                                        static_cast<std::size_t>(u) > carve
                                            ? static_cast<std::size_t>(u) -
                                                  carve
                                            : 0;
                                    self_grow =
                                        nonarena > nvml_self_baseline
                                            ? static_cast<long long>(
                                                  (nonarena -
                                                   nvml_self_baseline) >> 20)
                                            : 0;
                                }
                            }
                            // ERROR only when the fence is actually breached;
                            // a modeled shortfall with a healthy driver floor
                            // is the squeeze doing its job (first VMM soak
                            // printed ~20 of these an hour at free >= 600 MiB
                            // and every one read as an incident).
                            spdlog::log(
                                free_cur < fb::kDriverFenceFloor
                                    ? spdlog::level::err
                                    : spdlog::level::warn,
                                "[cuda:{}] FOREIGN DRIFT: driver-free {} MiB "
                                "but the model says >= {} MiB should be free "
                                "(total {} − committed {} − reserve+slack {}). "
                                "~{} MiB un-modeled (of which self-process "
                                "growth: {}) is eating the fence.",
                                cuda_index_, free_cur >> 20,
                                (total_b - modeled) >> 20, total_b >> 20,
                                carve >> 20, (modeled - carve) >> 20,
                                ((total_b - modeled) - free_cur) >> 20,
                                self_grow < 0 ? std::string("unknown")
                                              : std::to_string(self_grow)
                                                    + " MiB");
                            // ACT ON THE DRIFT, not only on the 128 MiB fence
                            // floor. maltose dev=8, 2026-08-31 01:24-01:35:
                            // this line WARNED four times over eleven minutes
                            // (driver-free 384 -> 304 -> 140 -> 222) while
                            // 3,590 MiB of idle arena granules sat mapped —
                            // and then cublasGemmEx, which has no unfused
                            // fallback, lost the burst race FIVE times in
                            // seven minutes, each one a killed user job. The
                            // fence branch never engaged because free never
                            // crossed 128 at a tick; the kills lived in the
                            // gap between this warning and that floor.
                            //
                            // Same rescue the fence branch runs, same target
                            // constant the other three out-of-arena sites use
                            // (kDriverRescueBytes), same meminfo-driven-action
                            // precedent as the fence branch itself. Fires only
                            // while a MEASURED identity violation is on the
                            // books AND free is under the rescue line — on a
                            // healthy card this is dead code, and its natural
                            // rate limit is the drift check's own cadence.
                            if (free_cur < fb::kDriverRescueBytes &&
                                fence_ar != nullptr) {
                                fb::FbCudaAllocator::instance().emptyStockCache();
                                const std::size_t got = fence_ar->yield_to_driver(
                                    fb::kDriverRescueBytes - free_cur);
                                if (got > 0)
                                    spdlog::info(
                                        "[cuda:{}] drift rescue: yielded {} MiB "
                                        "of idle arena to the driver (free was "
                                        "{} MiB, target {} MiB)",
                                        cuda_index_, got >> 20, free_cur >> 20,
                                        fb::kDriverRescueBytes >> 20);
                            }
                        }
                    }
                }
            }
            // The fast pass: an energy sample every 100 ms between the slow
            // thermal/fence passes above.
            for (int i = 0; i < 50 && !nvml_stop_.load(std::memory_order_acquire); ++i) {
                take_energy_sample();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
      } catch (const std::exception& e) {
          spdlog::error("[cuda:{}] NVML telemetry probe stopped after an unhandled "
                        "exception (card keeps serving, telemetry is lost): {}",
                        cuda_index_, e.what());
      } catch (...) {
          spdlog::error("[cuda:{}] NVML telemetry probe stopped after a non-std "
                        "exception (card keeps serving, telemetry is lost)",
                        cuda_index_);
      }
    });
}

}  // namespace foxburrow
