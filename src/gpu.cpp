#include "foxburrow/ascii_case.hpp"
#include "foxburrow/gpu_recovery.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/cuda_allocator.hpp"   // the arena IS residency now
#include "foxburrow/gpu.hpp"
#include "foxburrow/scheduler_driver.hpp"   // request_pass (a retired encode hold is let go by the next pass)
#include "foxburrow/tagger_kind.hpp"   // tagger_seat_plan
#include "foxburrow/cuda_thread.hpp"
#include "foxburrow/native_kernel_residency.hpp"
#include "foxburrow/torch.hpp"
#include "foxburrow/torch_ledger.hpp"
#include "foxburrow/video_preemption.hpp"
#include "foxburrow/video_encoder.hpp"   // nvenc_sessions_in_use (ctx ratchet quiescence)

#include "foxburrow/content_key.hpp"   // complete ContentKey for tokens_for/warm_bytes
#include "foxburrow/model.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/family_traits.hpp"   // drains_for_image_family: the family's defining stage
#include "foxburrow/scheduler.hpp"   // gate_streamed_plans: stream_when_best at the claim
#include "foxburrow/gpus.hpp"      // Gpus::instance() for reserve_stage_run
#include "foxburrow/stage.hpp"     // dyncast in the vram map (stage progress)
#include "foxburrow/demand_tracker.hpp"   // heat for the eviction market
#include "foxburrow/broker.hpp"           // a baked model's use at the claim
#include "foxburrow/model_type.hpp"       // is_bake_label
#include "foxburrow/eviction_market.hpp"
#include "foxburrow/shared_module_guard.hpp"   // unpoison_device on recovery
#include "foxburrow/scheduler.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/dit_fit_record.hpp"   // member_lanes_: a DiT that never fits a card

#include <cuda_runtime.h>
#include <nvml.h>
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/plan_offsets.hpp"   // [stage-plan]'s served= (StageOffsetsSource::serve)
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
#include <set>
#include <string>
#include <vector>
#include <utility>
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
    for (auto* p = busid; *p; ++p) *p = ascii_lower(*p);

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
    // (the pulse thread is told to end and is not waited for: see start_pulse)
    stop_pulse();
    // A pulse action still out is given a moment to end before the bus goes
    // from under it. One stuck on a dead card never ends: it has loaded the
    // bus pointer it uses, and main() ends the process without tearing this
    // object down (pulse_acting).
    for (int waited = 0; waited < 40 && pulse_acting(); ++waited)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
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

std::size_t Gpu::evict_foreign_video_dits(ModelSubkind keep) {
    // The video DiT subkinds. A new video engine adds its subkind here the day
    // it lands -- the same "bound by property, not by a list someone remembers"
    // rule the scheduler's kVideoFamilies group cap follows.
    static constexpr std::array<ModelSubkind, 2> kVideoDitSubkinds{ModelSubkind::H3Dit, ModelSubkind::LtxDit};
    std::size_t freed = 0;
    // Snapshot first: unload_model() mutates the residency, so iterate a copy.
    for (const auto& e : residency_snapshot()) {
        // (by the row's typed kind: its subkind string is display)
        const bool is_video_dit = std::find(kVideoDitSubkinds.begin(), kVideoDitSubkinds.end(), e.kind)
                                  != kVideoDitSubkinds.end();
        if (!is_video_dit || e.kind == keep) continue;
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
                         to_string(keep));
        else if (fg)
            // A zero-byte GRANT is not a decline (r4 BLOCK-3, applied here
            // r5 ID-8): the row went, there was just nothing left to free.
            spdlog::info("[video-evict] dev={} foreign video DiT '{}.{}' "
                         "retired with 0 bytes to free", device().index(),
                         e.label, e.subkind);
        else
            spdlog::info("[video-evict] dev={} foreign video DiT '{}.{}' still "
                         "held — declined; '{}' may spill to the middle",
                         device().index(), e.label, e.subkind, to_string(keep));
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
    energy_occupancy(prev + 1);
    if (prev + 1 >= 2 && !contended_open_) {
        contended_since_ = std::chrono::steady_clock::now();
        contended_open_  = true;
    }
}

void Gpu::note_run_end() {
    std::lock_guard<std::mutex> lk(occ_mu_);
    const int prev = inflight_stages_.fetch_sub(1, std::memory_order_relaxed);
    energy_occupancy(prev - 1);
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

void Gpu::energy_occupancy(int runs) {
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::lock_guard<std::mutex> lk(energy_mu_);
    const auto when = energy_occupancy_.empty() ? now : std::max(now, energy_occupancy_.back().wall_ms);
    if (!energy_occupancy_.empty() && energy_occupancy_.back().wall_ms == when)
        energy_occupancy_.back().runs = runs;
    else energy_occupancy_.push_back({when, runs});
}

void Gpu::energy_reset() {
    std::lock_guard<std::mutex> lk(energy_mu_);
    energy_ring_.assign(kEnergyRing, EnergySample{});
    energy_head_  = 0;
    energy_count_ = 0;
    energy_occupancy_.clear();
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    energy_occupancy_.push_back({now, inflight_stages_.load(std::memory_order_relaxed)});
}

void Gpu::energy_sample(std::int64_t wall_ms, std::uint64_t uj) {
    std::lock_guard<std::mutex> lk(energy_mu_);
    energy_ring_[energy_head_] = EnergySample{
        wall_ms, uj, inflight_stages_.load(std::memory_order_relaxed)};
    energy_head_ = (energy_head_ + 1) % kEnergyRing;
    if (energy_count_ < kEnergyRing) ++energy_count_;
    const auto oldest = energy_ring_[energy_count_ == kEnergyRing ? energy_head_ : 0].wall_ms;
    while (energy_occupancy_.size() > 1 && energy_occupancy_[1].wall_ms <= oldest)
        energy_occupancy_.pop_front();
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

    // Split at actual execution start/end boundaries, not the sampled count.
    // A short job may begin AND end between two power samples. Sampling only
    // the count made that job receive a whole-card share beside another job.
    const auto split = [&](std::int64_t lo, std::int64_t hi,
                           std::uint64_t duj, std::uint64_t dt) {
        auto next = std::upper_bound(energy_occupancy_.begin(), energy_occupancy_.end(), lo,
            [](std::int64_t t, const EnergyOccupancy& e) { return t < e.wall_ms; });
        int runs = next == energy_occupancy_.begin() ? 0 : std::prev(next)->runs;
        std::uint64_t total = 0;
        while (lo < hi) {
            const auto end = next == energy_occupancy_.end() ? hi : std::min(hi, next->wall_ms);
            if (runs > 0)
                total += static_cast<std::uint64_t>(static_cast<__uint128_t>(duj) * (end - lo)
                                                    / dt / static_cast<unsigned>(runs));
            lo = end;
            if (next != energy_occupancy_.end() && next->wall_ms <= lo) {
                runs = next->runs;
                ++next;
            }
        }
        return total;
    };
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
        uj += split(lo, hi, duj, dt);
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
            uj += split(lo, tail_end, last_duj, last_dt);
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
                 card.policy_pinned_bytes() >> 20);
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
        // Capacity diagnostics also run on HTTP pool threads. Those threads
        // may never have touched CUDA, and CUDAGuard queries the current
        // runtime device before selecting this one. Establish a primary
        // context first when the driver reports that the thread has none.
        attach_cuda_thread(device);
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
                         (!sl.tenant.empty() && !row_names.count(sl.tenant) &&
                          !sl.tenant.starts_with(fb::kCardConstantTenantPrefix))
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

// Price all idle tenants, including recently used ones. Pins and the owner's
// atomic retirement check protect active lifetimes; recency only changes cost.
//
// `upcoming` (WorkQueue::upcoming_component_uses for this card) counts the queued
// stages that will need each resident next. Each is a certain request: one is
// added to the victim's heat per stage, undecayed (the heat's recent-demand part
// decays with the resident's idle time; a queued stage's need does not). A job's
// hires pass no longer loses the UNet its base pass just used (15 % of maltose's
// hires stages reloaded it, 2026-10-28). The allocator's own reclaim hook passes
// none: it must not walk the work queue from inside a claim. Applied after the
// video-active override on purpose: a queued stage's certain need outranks that
// preference.
static std::size_t evict_unpinned_for(Gpu& card, std::size_t need,
                                      const std::unordered_set<TenantId>& keep,
                                      const UpcomingComponentUses* upcoming = nullptr) {
    const auto covered = [&] {
        const auto* arena = card.arena();
        return arena ? arena->admissible_after_fences() : card.available_bytes();
    };
    std::size_t freed = 0;
    if (covered() >= need) return 0;
    const auto snap = card.residency_snapshot();
    auto& demand = DemandTracker::instance();
    std::vector<const ResidentComponent*> eligible;
    std::vector<market::Cand> candidates;
    for (const auto& resident : snap) {
        if (resident.pinned || resident.policy_pinned || keep.count(resident.token)) continue;
        const double rate = resident.label.empty() ? 0.0 : demand.demand(resident.label);
        double heat = std::max(1e-3, (0.1 + rate) * std::exp2(-resident.idle_s / 60.0));
        if (card.video_stages_active()) {
            const auto family = kind_family(resident.kind);   // (typed: a row's family string is display)
            if (family != ModelFamily::Unknown && !family_is_video(family)) heat = 1e-3;
        }
        if (upcoming && resident.payload.valid())
            if (const auto queued = upcoming->find(resident.payload); queued != upcoming->end())
                heat += queued->second;
        eligible.push_back(&resident);
        candidates.push_back({resident.bytes, heat});
    }
    const auto deficit = need - std::min(need, covered());
    const auto quote = market::price_cover(deficit, candidates);
    auto retire = [&](std::size_t index) {
        const auto& resident = *eligible[index];
        bool granted = false;
        const auto bytes = card.unload_model(resident.token, &granted);
        if (!granted) return;
        freed += bytes;
        // A slot tenant's release is counted once its slot is reaped; a band tenant's blocks are freed behind the
        // stream events of their last use and counted only once those are drained: settle them, NON-BLOCKING (an
        // event already fired is a query; none is waited on), so the cover shows what this eviction released and
        // the loop stops there. Without it every warm LTX component (band-loaded) was retired for one ask, its
        // bytes all parked in pending: 25,755 MiB on glucose 12-20 for a 6,112 MiB need (E27).
        if (auto* arena = card.arena()) {
            (void)arena->reap_free_slots();
            (void)arena->settle_pending();
        }
        // (with what it covers after, against the need, and where the card's bytes are: the record that found E27's
        //  cause, pending frees an eviction did not settle; kept to say at once if a release goes uncounted again)
        if (bytes) {
            const auto* arena = card.arena();
            const auto space = arena ? arena->space_stats() : fb::VmmSpace::Stats{};
            spdlog::info("[{}] reserve evict: dropped {} ({} MiB, heat={:.3f}) covered={} MiB need={} MiB "
                         "[committed={} idle={} pool={} harvest={} in_flight={} pending={} budget={}] MiB",
                         card.device().str(), resident.tenant, bytes >> 20, candidates[index].heat,
                         covered() >> 20, need >> 20, space.committed >> 20, space.committed_idle >> 20,
                         space.pool_held >> 20, space.harvest_inflight >> 20, space.in_flight >> 20,
                         (arena ? arena->pending_free_bytes() : 0) >> 20, space.budget >> 20);
        }
    };
    std::vector<bool> visited(candidates.size(), false);
    for (const auto index : quote.picks) {
        if (covered() >= need) break;
        visited[index] = true;
        retire(index);
    }
    // A selected owner may decline after the quote. Try the remaining owners
    // once each, stopping as soon as actual released backing covers the ask.
    std::vector<std::size_t> remaining;
    for (std::size_t index = 0; index < candidates.size(); ++index)
        if (!visited[index]) remaining.push_back(index);
    std::sort(remaining.begin(), remaining.end(), [&](auto left, auto right) {
        return candidates[left].heat < candidates[right].heat;
    });
    for (const auto index : remaining) {
        if (covered() >= need) break;
        retire(index);
    }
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
    // Target = current free + the ask: evict_unpinned_for early-exits once
    // what it covers reaches the target, so the ask is expressed beyond what
    // is already free. Empty keep set: accepted work outranks every warm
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

void require_stage_capacity(Gpu& card, std::size_t bytes) {
    const auto* context = current_stage_ctx();
    if (!context || context->stage.empty())
        throw std::logic_error("GPU execution has no stage claim");
    if (!card.validate_stage_capacity(context->stage, bytes))
        throw std::runtime_error("stage resource plan exceeded its committed capacity: " + context->stage);
}

TenancyPins reserve_stage_run(torch::Device dev, const char* family,
                              const char* stage, std::size_t need,
                              const std::unordered_set<TenantId>& keep,
                              std::size_t /*churn_floor*/,
                              const std::unordered_set<TenantId>& /*sacrificial*/) {
    Gpu& card = Gpus::instance().card(dev.index());
    require_stage_capacity(card, need);
    // Protect the exact resident inputs before eviction. Missing components
    // transfer their load leases to the execution guard when published.
    auto pins = card.pin(keep);
    std::size_t resident_keep = 0;
    for (const auto& row : card.residency_snapshot())
        if (keep.count(row.token)) resident_keep += row.bytes;
    const auto additional = need - std::min(need, resident_keep);
    if (additional) {
        (void)evict_unpinned_for(card, additional, keep);
        (void)fb::FbCudaAllocator::make_room(dev.index(), additional);
    }
    spdlog::debug("[cuda:{}] stage resources {}/{}: envelope={} MiB, additional={} MiB, pins={}",
                  dev.index(), family ? family : "?", stage ? stage : "?",
                  need >> 20, additional >> 20, pins.count());
    return pins;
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
//   hash absent -> REFERENCE (subkind, label). This is what a KEEP set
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
    if (k.ref.label.empty() || e.label != k.ref.label || k.ref.subkind == ModelSubkind::Unknown) return false;
    // (by the row's TYPED kind, the loaders' own: the strings a row is spelled by for /vram -- "unet" for
    // SdxlUnet, "qwen3" for AnimaQwen3, the SDXL VAE's family "vae" -- are display only and disagreed with the
    // enum's names, which this compared through a prefix-stripping accommodation)
    return e.kind == k.ref.subkind;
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

bool Gpu::try_claim_stage(const Stage& stage, WorkClass work,
                          const std::vector<torch::Tensor>& inputs, int copy_lane, std::string& reason) {
    if (copy_lane < 0 || copy_lane >= static_cast<int>(lane_indices_.size()))
        throw std::logic_error("stage admission has an invalid physical-card lane");
    if (!gpu_stage_allowed(lane_indices_[copy_lane], stage)) {
        reason = "stage is forbidden by GPU policy";
        return false;
    }
    if (power_status() != Power::Online) { reason = "card offline"; return false; }
    if (!arena() || arena()->failed_completion()) { reason = "physical arena unavailable"; return false; }
    const auto member_lanes = member_lanes_(stage);
    // A job whose weights are done (Job::weights_done, never cleared) holds no lane and counts in no limit:
    // a weighted stage of it would run outside every rule a card keeps. It is a defect wherever it comes
    // from (a requeue of a finished decode, a decomposer's error), and it fails loudly here.
    for (const auto& member : member_lanes)
        if (member.weights_done && stage.uses_model_weights())
            throw std::logic_error("stage " + stage.id() + " (" + stage.op_tag() + ") runs model weights for job "
                                   + member.key + ", whose weights are done");
    // AN ENCODE RUNS UNDER ITS HOLD, ALWAYS (design 1.1): the card's encoder session and the encode's memory
    // are reserved together, at the mark (reserve_encode) or, when that could not be, here (the inline hold
    // below). One path: no encode is planned or claimed as other stages are.
    const bool encode = !stage.uses_model_weights();
    if (encode) {
        // (none: refused below, as any stage with no ownership members)
        if (member_lanes.size() > 1)
            throw std::logic_error("encode stage " + stage.id() + " names " + std::to_string(member_lanes.size())
                                   + " jobs; an encode is one job's");
        std::optional<EncodeHold> superseded;   // (let go after the lock)
        {
            std::unique_lock held(stage_claim_mu_);
            const auto row = job_reservations_.find(member_lanes.front().key);
            if (row != job_reservations_.end() && row->second.encode_hold) {
                if (row->second.encode_hold->stage != stage.id()) {
                    superseded = std::move(row->second.encode_hold);
                    row->second.encode_hold.reset();
                    superseded->release_reason = "superseded";
                } else {
                    // The job was admitted here when its hold was taken, and the hold is its commitment:
                    // no admission rule applies again, nothing is planned and nothing more is claimed.
                    if (stage_claims_.count(stage.id())) { reason = "stage already claimed"; return false; }
                    auto claim = make_stage_claim_(stage, work, inputs, row->second.encode_hold->execution, reason);
                    if (!claim) return false;
                    claim->budget = row->second.encode_hold->budget;
                    const auto plan = row->second.encode_hold->plan;
                    claim->encode_hold = std::move(row->second.encode_hold);
                    row->second.encode_hold.reset();
                    row->second.moved = false;
                    for (auto& [id, other] : stage_claims_) other.alone = false;
                    stage_claims_.emplace(stage.id(), std::move(*claim));
                    held.unlock();
                    stage.commit_resource_plan(cuda_index(), StageResourcePlan(*plan));
                    spdlog::info("[encode-hold] action=commit job={} attempt={} stage={} cuda={}",
                                 stage.job_id(), stage.attempt_id(), stage.id(), cuda_index_);
                    return true;
                }
            }
        }
        if (superseded)
            spdlog::error("[encode-hold] job={} cuda={} held stage {} while its encode is {} (defect: the hold is "
                          "released and the encode takes its own)", stage.job_id(), cuda_index_, superseded->stage,
                          stage.id());
        // Held on another card that can still run it: it runs there, where its session and room wait.
        if (Gpus::initialised()) {
            auto& gpus = Gpus::instance();
            for (std::size_t i = 0; i < gpus.card_count(); ++i) {
                const auto& other = gpus.card(static_cast<int>(i));
                if (&other == this || !other.encode_hold_plan(stage.id())) continue;
                if (other.power_status() != Power::Online || !other.arena() || other.arena()->failed_completion()
                    || stage.oom_devices().count(other.cuda_index())) continue;
                reason = "its encode is held on cuda:" + std::to_string(other.cuda_index());
                return false;
            }
        }
    }
    // One job per lane: refused before any planning when there is no lane for
    // it (checked again, authoritatively, under the claim lock below).
    {
        std::lock_guard lk(stage_claim_mu_);
        if (!lanes_admit_locked_(member_lanes)) {
            reason = "every lane of this card is held by another job";
            return false;
        }
    }
    // (an encode has no components to bring: neither figure is asked for one)
    const auto transfer_demand = encode ? nullptr : capture_component_demand(stage);
    // (read as placement read them, never traced on the scheduler's thread: PlanNoTraceScope)
    // (an encode's one plan is made inside its hold, under its earmark: take_encode_hold_)
    std::vector<StageResourcePlan> alternatives;
    if (!encode) {
        try {
            const PlanNoTraceScope no_trace;
            alternatives = stage.resource_plans_for_inputs(*this, inputs);
        } catch (const PlanNotBuilt& missing) {
            reason = std::string("its plans are not built for this card: ") + missing.what();
            return false;
        }
        alternatives.erase(std::remove_if(alternatives.begin(), alternatives.end(),
            [](const auto& plan) { return !plan.complete; }), alternatives.end());
        if (alternatives.empty()) { reason = "stage resource preparation is incomplete"; return false; }
    }
    // The claim is the authority: a streamed plan this card may use only when
    // clearly best is not used unless it is now (stream_clearly_best).
    // The queued stages' next uses of this card's residents, once for the whole claim (the
    // selection below may run several times).
    const auto upcoming = encode ? UpcomingComponentUses{}
                                 : WorkQueue::instance().upcoming_component_uses(*this, stage.id());
    if (!encode) {
        gate_streamed_plans(*this, stage.job_id(), stage.id(), stage.op(), copy_lane,
                            transfer_demand.get(), alternatives, &upcoming, true, &stage);
        if (alternatives.empty()) { reason = "streaming here is not clearly best now"; return false; }
    }
    auto made = make_stage_claim_(stage, work, inputs, std::make_shared<const std::string>(stage.id()), reason);
    if (!made) return false;
    StageClaim claim = std::move(*made);
    const auto claim_members = claim.members;
    // Every member is a job in its encode (Job::weights_done): it gave up its
    // lane and slot so the next job could start, and is admitted whatever that
    // job is, and before a tagger waiting for its seat -- refusing it would
    // leave a finished video unencoded. (On any card: one that has no
    // reservation for it yet makes one that holds no lane either.)
    const bool encoding_only = !member_lanes.empty()
        && std::all_of(member_lanes.begin(), member_lanes.end(),
                       [](const auto& member) { return member.weights_done; });
    // The finished videos held here (an encode hold not yet taken by its claim) whose encode is ready to
    // run on this card now (see "A LANE FOR A FINISHED VIDEO'S ENCODE" below). Read before the claim
    // lock: the work queue is not asked under it.
    std::set<std::string> encodes_ready;
    if (!encoding_only) {
        std::vector<std::pair<std::string, std::uint64_t>> encoding;
        {
            std::lock_guard held(stage_claim_mu_);
            for (const auto& [key, reservation] : job_reservations_)
                if (reservation.encode_hold)
                    encoding.emplace_back(reservation.job, reservation.attempt);
        }
        auto& queue = WorkQueue::instance();
        for (const auto& [job, attempt] : encoding) {
            const auto owner = queue.get_job(job);
            if (!owner || owner->attempt_id() != attempt) continue;
            for (const auto& waiting : queue.stages_of(job))
                // (Pending too: its host-storage prep is still running, the
                // usual case right after the mark, and it is Ready within moments)
                if (!waiting->prep() && !waiting->uses_model_weights()
                    && (waiting->state() == StageState::Ready || waiting->state() == StageState::Pending)
                    && !waiting->oom_devices().count(cuda_index_)
                    && stage_allowed_on(*waiting, *this, owner)) {
                    encodes_ready.insert(job_attempt_key(job, attempt));
                    break;
                }
        }
    }
    std::unique_lock lk(stage_claim_mu_);
    if (stage_claims_.count(stage.id())) { reason = "stage already claimed"; return false; }
    // THE TAGGER COMES FIRST. A tagging card whose tagger is to be seated (at
    // once after the training job it was withheld for has left) starts no
    // stage of any job until the seat's reservation is held: what is running
    // finishes, and the tagger has its memory before anything else is given
    // the card. Bounded: see claim_tagger_seat.
    if (tagger_seat_due_locked_() && !encoding_only) {
        reason = "card is seating its tagger first";
        return false;
    }
    const auto incoming_family = work.family;
    const bool incoming_video = family_is_video(incoming_family);
    std::vector<std::string> reservation_keys;
    reservation_keys.reserve(claim.members.size());
    for (const auto& member : claim_members) {
        if (member.stage.empty() || member.job.empty() || !member.attempt) {
            reason = "stage execution member has incomplete identity";
            return false;
        }
        reservation_keys.push_back(job_attempt_key(member.job, member.attempt));
    }
    std::sort(reservation_keys.begin(), reservation_keys.end());
    reservation_keys.erase(std::unique(reservation_keys.begin(), reservation_keys.end()), reservation_keys.end());
    const auto is_member_reservation = [&](const std::string& key) {
        return std::binary_search(reservation_keys.begin(), reservation_keys.end(), key);
    };
    const bool all_reserved = std::all_of(reservation_keys.begin(), reservation_keys.end(),
        [&](const auto& key) { return job_reservations_.count(key); });
    // Training owns its card (see set_training_owner). A training stage is
    // admitted only on its designated card and only while no other job holds
    // a reservation there; on a designated card every other job is admitted
    // only to finish a graph it already started here.
    // (Tag stages never come here: they run on the card's tagger, in its
    // standing reservation, and hold no claim or reservation among these.
    // See claim_tag_stage.)
    if (work.kind == JobKind::Train) {
        if (reservation_keys.size() != 1 || training_owner_ != reservation_keys.front()) {
            reason = "card is not designated to this training job";
            return false;
        }
        for (const auto& [key, held] : job_reservations_)
            if (!is_member_reservation(key) && !held.weights_done) {
                reason = "training waits for the jobs already on its card to finish";
                return false;
            }
    } else if (!training_owner_.empty() && !all_reserved) {
        reason = "card is designated to a training job";
        return false;
    }
    // Draining for video starts no new job of any kind but video (owner,
    // 2026-10-16): image generation, upscale, background removal and EMBED
    // alike. Stages of jobs already reserved here finish. A card held for EMBED
    // as well takes its EMBEDs, which are what the hold waits on: refusing them
    // would hold the card for neither (the hold refuses the video meanwhile).
    if (video_demanded() && !incoming_video && work.kind != JobKind::Train
        && !(work.kind == JobKind::Embed && embed_exclusive()) && !all_reserved) {
        reason = "card is draining for queued video work";
        return false;
    }
    // Kept for a video's next stage (set_video_awaited_by): no other video
    // starts here before it.
    // (every member new to the card must be a job it is kept for)
    if (incoming_video && !all_reserved && !video_awaited_by_.empty()
        && std::any_of(claim_members.begin(), claim_members.end(), [&](const auto& member) {
               return !job_reservations_.count(job_attempt_key(member.job, member.attempt))
                   && !std::binary_search(video_awaited_by_.begin(), video_awaited_by_.end(), member.job);
           })) {
        reason = "card is kept for the next stage of video job " + video_awaited_by_.front();
        return false;
    }
    // Held for EMBED: the work already reserved here finishes, nothing else starts.
    if (embed_exclusive() && work.kind != JobKind::Embed && !all_reserved) {
        reason = "card is held for image embedding";
        return false;
    }
    if (const auto wanted = image_family_demanded();
        family_is_image(incoming_family) && !all_reserved
        && image_family_priority(incoming_family) < image_family_priority(wanted)) {
        reason = "card is draining for queued " + std::string(family_to_string(wanted))
            + " work and starts no new " + std::string(to_wire(work)) + " job";
        return false;
    }
    if (family_is_image(incoming_family) && !encoding_only) {
        const auto limit = max_parallel_.find(ParallelKey::group_of(ParallelGroup::ImageFamilies));
        if (limit != max_parallel_.end()) {
            std::set<ModelFamily> families{incoming_family};
            for (const auto& [key, held] : job_reservations_)
                if (!is_member_reservation(key) && !held.weights_done && family_is_image(held.work.family))
                    families.insert(held.work.family);
            if (families.size() > static_cast<std::size_t>(limit->second)) {
                reason = "configured concurrent image-family limit";
                return false;
            }
        }
    }
    for (const auto& [key, held] : job_reservations_) {
        if (encoding_only) break;
        if (is_member_reservation(key) || held.weights_done) continue;
        const auto held_family = held.work.family;
        const bool held_video = family_is_video(held_family);
        if ((incoming_video && family_is_image(held_family))
            || (family_is_image(incoming_family) && held_video)) {
            reason = "video and image generation are mutually exclusive on one card";
            return false;
        }
    }
    auto at_limit = [&](ParallelKey limit_key) {
        auto limit = max_parallel_.find(limit_key);
        if (limit == max_parallel_.end() || limit->second < 0) return false;
        if (encoding_only) return false;
        std::size_t jobs = 0;
        for (const auto& [key, held] : job_reservations_)
            if (!held.weights_done && counts_under(held.work, limit_key)) ++jobs;
        std::size_t incoming = 0;
        for (const auto& key : reservation_keys)
            if (!job_reservations_.count(key)) ++incoming;
        return jobs + incoming > static_cast<std::size_t>(limit->second);
    };
    if (at_limit(parallel_key_of(work))
        || (incoming_video && at_limit(ParallelKey::group_of(ParallelGroup::Video)))) {
        reason = "configured parallelism limit";
        return false;
    }
    // A LANE FOR A FINISHED VIDEO'S ENCODE. A video in its encode holds no lane
    // (Job::weights_done), but its encode still runs on one of this card's lane
    // threads: while its hold is here and its encode is ready to run and not yet
    // claimed, nothing else takes the card's last idle lane (a training stage
    // included), so the encode (tenths of a second) never waits behind another
    // job's whole stage. The other job's host work goes on meanwhile. The keep
    // lasts from the mark until the encode's claim, which the hold cannot be
    // refused: its session and its room are the hold's already. (Not for an
    // encode this card may not run -- policy, the job's pin, a failed arena --
    // nor one that ran out of memory here and was requeued: that one holds
    // nothing here any more and takes its hold where it is claimed.)
    if (!encoding_only && !encodes_ready.empty()) {
        const bool encode_pending = std::any_of(job_reservations_.begin(), job_reservations_.end(),
            [&](const auto& item) {
                return item.second.encode_hold && !is_member_reservation(item.first)
                    && encodes_ready.count(item.first)
                    && !job_claimed_locked_(item.second.job, item.second.attempt);
            });
        if (encode_pending && Gpus::initialised()) {
            auto& gpus = Gpus::instance();
            std::size_t idle_other = 0;
            for (std::size_t lane = 0; lane < lane_indices_.size(); ++lane) {
                if (static_cast<int>(lane) == copy_lane) continue;
                const auto& other = gpus.lane(lane_indices_[lane]);
                if (other.busy_status() != Busy::Busy && other.pending_work() == 0) ++idle_other;
            }
            if (idle_other == 0) {
                reason = "a lane is kept for a finished video's encode";
                return false;
            }
        }
    }
    // ONE JOB PER LANE (lanes_admit_locked_).
    if (!all_reserved && !lanes_admit_locked_(member_lanes)) {
        reason = "every lane of this card is held by another job";
        return false;
    }
    std::vector<std::string> inserted_reservations;
    for (const auto& member : claim_members) {
        const auto key = job_attempt_key(member.job, member.attempt);
        JobReservation reservation{member.job, member.attempt, work, false, false, false};
        // (read again, under this lock: the mark sets the Job's flag under its card's claim lock, and a row
        // made here after that must not hold a lane the job has let go)
        for (const auto& entry : member_lanes)
            if (entry.key == key) {
                reservation.takes_lane = !entry.job || entry.job->counts_toward_main_lane();
                reservation.weights_done = entry.job && entry.job->weights_done();
            }
        if (job_reservations_.try_emplace(key, std::move(reservation)).second)
            inserted_reservations.push_back(key);
    }
    const auto execution = claim.execution;
    // (another stage now shares the card: what the driver takes from here on
    // is no longer any one stage's own)
    for (auto& [id, other] : stage_claims_) other.alone = false;
    stage_claims_.emplace(stage.id(), std::move(claim));
    // Provisional metadata closes duplicate dispatch and parallelism races.
    // Physical admission may evict idle residents and must not hold this lock.
    lk.unlock();
    // What a claim that did not come to hold its room leaves behind is taken back: the provisional claim, and
    // the rows made for it that no claim established.
    const auto roll_back = [&] {
        release_stage_claim(stage.id());
        std::lock_guard lock(stage_claim_mu_);
        for (const auto& key : inserted_reservations) {
            const auto found = job_reservations_.find(key);
            if (found != job_reservations_.end() && !found->second.established)
                job_reservations_.erase(found);
        }
    };
    struct Established { std::string job; std::uint64_t attempt = 0; WorkClass work; };
    const auto establish_locked = [&](std::vector<Established>& established) {
        for (const auto& reservation_key : reservation_keys) {
            auto reservation = job_reservations_.find(reservation_key);
            if (reservation == job_reservations_.end()) continue;
            if (!reservation->second.established) {
                reservation->second.established = true;
                established.push_back({reservation->second.job, reservation->second.attempt,
                                       reservation->second.work});
            }
            // This card is the destination again. A row marked moved
            // during an earlier A→B handoff must become durable when a
            // later branch returns B→A, or the next zero-claim gap
            // erases the live job's class/cap protection.
            reservation->second.moved = false;
        }
    };
    const auto log_established = [&](const std::vector<Established>& established) {
        for (const auto& reservation : established)
            spdlog::info("[job-reservation] action=acquire job={} attempt={} family={} cuda={}",
                         reservation.job, reservation.attempt, to_wire(reservation.work), cuda_index_);
    };
    if (encode) {
        // THE INLINE HOLD: an encode with no hold anywhere usable (the mark could not take one, or it was
        // requeued or moved) takes it here, at the first moment it can be had. A refusal is transient: the
        // session is another encode's, or the room another stage's, and both end.
        std::optional<EncodeHold> hold;
        try {
            hold = take_encode_hold_(stage, claim_members.front().job, claim_members.front().attempt, inputs, reason);
        } catch (...) {
            roll_back();
            throw;
        }
        std::shared_ptr<const StageResourcePlan> plan;
        std::vector<Established> established;
        if (hold) {
            std::lock_guard lock(stage_claim_mu_);
            const auto found = stage_claims_.find(stage.id());
            if (found == stage_claims_.end()) reason = "stage claim retired during admission";
            else {
                plan = hold->plan;
                found->second.execution = hold->execution;
                found->second.budget = hold->budget;
                found->second.encode_hold = std::move(hold);
                hold.reset();
                establish_locked(established);
            }
        }
        if (!plan) {
            roll_back();
            if (reason.empty()) reason = "execution storage and commitments require capacity";
            return false;   // (a hold taken and not committed is let go here, outside the lock)
        }
        stage.commit_resource_plan(cuda_index(), StageResourcePlan(*plan));
        log_established(established);
        spdlog::info("[encode-hold] action=commit job={} attempt={} stage={} cuda={} (taken at its claim)",
                     stage.job_id(), stage.attempt_id(), stage.id(), cuda_index_);
        return true;
    }
    try {
        // Re-select against current residency after each unsuccessful claim.
        // Every alternative is attempted at most once; a stale resident plan
        // cannot indefinitely conceal a fitting streamed or tiled alternative.
        while (!alternatives.empty()) {
            auto selection = select_stage_resource_plan(*this, alternatives, copy_lane, {}, true,
                transfer_demand.get(), stage.id(), &upcoming);
            if (!selection) break;
            if (selection->completion_wait_ms > 0.0) {
                bool first_wait = false;
                if (stage.allow_resource_completion_wait(selection->completion_wait_ms, first_wait)) {
                    reason = "cheaper representation awaits active peer completion";
                    if (first_wait) spdlog::info("[stage-plan-wait] stage={} cuda={} representation={} wait_ms={:.3f} total_ms={:.3f}",
                        stage.id(), cuda_index(), selection->plan.representation,
                        selection->completion_wait_ms, selection->total_cost_ms);
                    break;
                }
                // The original deadline expired. Price only work that can be
                // admitted now; repeated quotes cannot extend the wait.
                selection = select_stage_resource_plan(*this, alternatives, copy_lane, {}, false,
                    transfer_demand.get(), stage.id(), &upcoming);
                if (!selection) break;
            }
            auto plan = selection->plan;
            alternatives.erase(alternatives.begin() + selection->alternative_index);
            const fb::VmmSpace::ExecutionBudget budget{{plan.durable_bytes(),
                plan.workspace_bytes(), plan.external_bytes}};
            // Collect the selected phase's mandatory retirements before any
            // execution pool or model load can coexist with the old phase.
            bool phase_ready = true;
            std::size_t phase_retired_count = 0;
            std::size_t phase_retired_bytes = 0;
            const auto excluded = [&](const auto& row) {
                return std::find(plan.required_absent_subkinds.begin(),
                    plan.required_absent_subkinds.end(), row.subkind)
                    != plan.required_absent_subkinds.end();
            };
            for (const auto& row : residency_snapshot()) {
                if (!excluded(row)) continue;
                if (row.pinned || row.policy_pinned) { phase_ready = false; break; }
                bool forgotten = false;
                (void)unload_model(row.token, &forgotten);
                if (!forgotten) { phase_ready = false; break; }
                ++phase_retired_count;
                phase_retired_bytes = checked_resource_add(phase_retired_bytes, row.bytes);
            }
            if (!phase_ready) continue;
            for (const auto& row : residency_snapshot())
                if (excluded(row)) { phase_ready = false; break; }
            if (!phase_ready) continue;
            if (!plan.required_absent_subkinds.empty()) {
                // A preceding stage may already have erased the row while
                // its released storage still carries a completion fence.
                (void)arena()->reap_free_slots();
                (void)arena()->settle_wait_all();
            }
            for (const auto& subkind : plan.required_absent_subkinds)
                spdlog::info("[stage-phase] job={} stage={} cuda={} required_absent={} "
                             "absent=true retired_count={} retired_mib={:.3f} settled={}",
                             stage.job_id(), stage.id(), cuda_index_, subkind,
                             phase_retired_count, phase_retired_bytes / (1024.0 * 1024.0),
                             !plan.required_absent_subkinds.empty());
            const auto& keys = plan.retained_components;
            std::vector<TenantId> tokens;
            std::unordered_set<TenantId> selected;
            for (const auto& row : residency_snapshot()) {
                if (!row.payload.valid()) continue;
                if (row.copy_lane >= 0 && row.copy_lane != copy_lane) continue;
                for (const auto& key : keys) {
                    if (!key.valid() || key.hash != row.payload) continue;
                    if (selected.insert(row.token).second) tokens.push_back(row.token);
                    break;
                }
            }
            // Capacity credit requires exact allocation generations and an
            // active resident hold; a snapshot alone never grants that credit.
            auto resident_hold = std::make_shared<TenancyPins>(pin(tokens));
            // ONE resident copy per component. The plan's durable budget holds
            // each retained component once; two rows with the same payload
            // (a slot copy and a band copy of one CLIP-L, left by an earlier
            // refused slot commit) both credited as shared subtracted the
            // component twice. glucose 2026-09-23 02:43-02:56: shared=469 MiB
            // for a 235 MiB CLIP-L, the CLIP-G load then exceeded what was
            // left, and every waiIllustrious job on cuda:0 failed its text
            // encode as param_invalid.
            std::vector<fb::VmmSpace::SharedAllocation> shared;
            std::unordered_set<std::size_t> credited_keys;
            for (const auto& row : residency_snapshot()) {
                if (!resident_hold->holds(row.token) || !row.payload.valid()) continue;
                for (std::size_t k = 0; k < keys.size(); ++k) {
                    const auto& key = keys[k];
                    if (!key.valid() || key.hash != row.payload) continue;
                    if (!credited_keys.insert(k).second) break;
                    const auto allocations = residency_of(device().index()).allocation_refs(row.token, row.payload);
                    shared.insert(shared.end(), allocations.begin(), allocations.end());
                    break;
                }
            }
            if (!arena()->claim_execution_settled(execution, budget, shared)) continue;
            stage.commit_resource_plan(cuda_index(), std::move(plan));
            std::vector<Established> established_reservations;
            bool retired_in_admission = false;
            {
                std::lock_guard lock(stage_claim_mu_);
                auto found = stage_claims_.find(stage.id());
                if (found == stage_claims_.end()) retired_in_admission = true;
                else {
                found->second.budget = budget;
                const double duration_ms = selection->plan.compute_ms + selection->transfer_cost_ms
                    + selection->producer_wait_ms;
                const auto claim_time = std::chrono::steady_clock::now();
                const double representable_ms = std::chrono::duration<double, std::milli>(
                    (std::chrono::steady_clock::time_point::max() - claim_time) / 2).count();
                if (duration_ms > 0.0 && std::isfinite(duration_ms) && duration_ms < representable_ms)
                    found->second.predicted_completion = claim_time +
                        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double, std::milli>(duration_ms));
                if (!selection->plan.streamed && selection->transfer_cost_ms > 0.0
                    && std::isfinite(selection->transfer_cost_ms)
                    && selection->transfer_cost_ms < representable_ms) {
                    for (const auto& component : selection->plan.component_transfers)
                        found->second.transfer_producers.emplace_back(component.resident_key.hash, component.copy_lane);
                    found->second.predicted_upload_ready = claim_time +
                        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double, std::milli>(selection->transfer_cost_ms));
                }
                found->second.shared = std::move(shared);
                found->second.resident_hold = std::move(resident_hold);
                establish_locked(established_reservations);
                }
            }
            if (retired_in_admission) {
                arena()->release_execution(stage.id());
                stage.clear_resource_plan();
                roll_back();   // (the rows this claim made and never established go too, as on every refusal)
                reason = "stage claim retired during admission";
                return false;
            }
            log_established(established_reservations);
            const auto& committed = selection->plan;
            spdlog::info("[stage-plan] job={} stage={} op={} cuda={} representation={} "
                         "tile={}x{}x{} batch={} attention_tile={} streamed={} "
                         "workspace_mib={:.1f} operators={} once_operators={} compute_ms={:.3f} "
                         "transfer_ms={:.3f} eviction_ms={:.3f} total_ms={:.3f} "
                         "shared_weight_mib={:.3f} initial_h2d_mib={:.3f} "
                         "forward_h2d_mib={:.3f} forwards={} compute_reference={} "
                         "demand_h2d_ms={:.3f} producer_wait_ms={:.3f} demand_consumers={} "
                         "demand_minimum_forward_bound={} answer={} served={}",
                         stage.job_id(), stage.id(), stage.op_tag(), cuda_index_,
                         committed.representation, committed.tile_width,
                         committed.tile_height, committed.tile_frames, committed.tile_batch,
                         committed.attention_query_tile, committed.streamed,
                         committed.workspace_bytes() / (1024.0 * 1024.0),
                         committed.operator_invocations, committed.once_operator_invocations, committed.compute_ms,
                         selection->transfer_cost_ms, selection->eviction_cost_ms,
                         selection->total_cost_ms,
                         selection->shared_weight_bytes / (1024.0 * 1024.0),
                         committed.initial_h2d_bytes / (1024.0 * 1024.0),
                         committed.h2d_bytes_per_forward / (1024.0 * 1024.0),
                         committed.forward_count, committed.compute_reference,
                         selection->demand_h2d_ms, selection->producer_wait_ms,
                         selection->demand_consumers, selection->demand_minimum_forward_bound,
                         committed.answer.empty() ? std::string_view("-") : std::string_view(committed.answer),
                         committed.offsets && committed.offsets->serve);
            // A baked model's use, under the label its residency carries: placement's heat and the
            // eviction market's demand both look it up by that label, and the claim only ever
            // recorded the bare checkpoint. Once per job, at its first claimed stage that carries
            // the label (normally its text encode: the bake's CLIPs share it).
            if (const auto model = stage.model_ref(); is_bake_label(model.label)) {
                const double now_ms = static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
                if (broker_instance().on_bake_use(stage.job_id(), model.label, now_ms))
                    DemandTracker::instance().record_request(model.label);
            }
            return true;
        }
    } catch (...) {
        roll_back();
        stage.clear_resource_plan();
        throw;
    }
    roll_back();
    if (reason.empty()) reason = "execution storage and commitments require capacity";
    return false;
}

bool Gpu::validate_stage_capacity(const std::string& stage, std::size_t bytes) const {
    std::size_t planned = 0;
    {
        std::lock_guard lock(stage_claim_mu_);
        if (const auto tag = tag_claims_.find(stage); tag != tag_claims_.end()) {
            planned = tag->second.budget.total();
        } else {
            const auto found = stage_claims_.find(stage);
            if (found == stage_claims_.end()) return false;
            planned = found->second.budget.total();
        }
    }
    if (bytes <= planned) return true;
    // The same overdraft rule the allocator applies (VmmSpace::
    // execution_fits_locked_): beyond its plan, a stage may use what the
    // card has left after every commitment, its own unspent plan included.
    // The arena is asked outside stage_claim_mu_, which never nests over it.
    return bytes - planned <= stage_claim_headroom();
}

std::shared_ptr<const std::string> Gpu::stage_execution_owner(const std::string& stage) const {
    std::lock_guard lock(stage_claim_mu_);
    if (const auto tag = tag_claims_.find(stage); tag != tag_claims_.end()) return tag->second.execution;
    const auto found = stage_claims_.find(stage);
    return found == stage_claims_.end() ? nullptr : found->second.execution;
}

void Gpu::release_stage_claim(const std::string& stage) {
    decltype(stage_claims_)::node_type retired;
    std::vector<JobReservation> released_reservations;
    {
        std::unique_lock lk(stage_claim_mu_);
        if (auto tag = tag_claims_.extract(stage); !tag.empty()) {
            // A tag stage leaves the tagger. The standing reservation stays,
            // and so does its workspace pool: the next tag job reuses the same
            // blocks. Only a pool that has come to hold more than the
            // reservation's working memory (blocks cached for sizes that did
            // not come back) is closed, and the next tag job opens a fresh one.
            const auto execution = tag.mapped().execution;
            const auto reserved = tagger_budget_.bytes[1];
            lk.unlock();
            // The tagger's kernels are charged too (it shares the card, so its
            // growth is never recorded as a first run's).
            try {
                // (a tag claim the tagger never ran loaded nothing)
                if (tag.mapped().started) account_native_code(cuda_index_, kTagOp, false);
            } catch (const std::exception& error) {
                spdlog::warn("[native-code] cuda:{} accounting after a tag stage failed: {}", cuda_index_, error.what());
            }
            if (auto* space = arena(); space && execution
                && space->execution_usage(*execution).bytes[1] > reserved)
                space->retire_execution_pool(*execution);
            // (the claim, its inputs and its resident hold are let go here,
            // outside the card's admission lock)
            return;
        }
        retired = stage_claims_.extract(stage);
        if (!retired.empty()) {
            const auto& claim = retired.mapped();
            for (const auto& member : claim.members) {
                const auto key = job_attempt_key(member.job, member.attempt);
                auto reservation = job_reservations_.find(key);
                if (!job_claimed_locked_(member.job, member.attempt) && reservation != job_reservations_.end()
                    && (reservation->second.terminal || reservation->second.moved)) {
                    // (a hold its claim never took goes with the row, let go after this lock)
                    if (reservation->second.encode_hold)
                        reservation->second.encode_hold->release_reason =
                            reservation->second.terminal ? "terminal" : "moved";
                    released_reservations.push_back(std::move(reservation->second));
                    job_reservations_.erase(reservation);
                }
            }
        }
    }
    // Code the driver loaded for this stage's kernels is charged before the
    // claim's room (which held it free) is let go (native_kernel_residency.hpp).
    if (!retired.empty() && arena()) {
        try {
            // (a claim rolled back, or retired before it ran, loaded nothing)
            if (retired.mapped().started)
                account_native_code(cuda_index_, retired.mapped().op, retired.mapped().alone);
        } catch (const std::exception& error) {
            spdlog::warn("[native-code] cuda:{} accounting after {} failed: {}", cuda_index_,
                         op_tag(retired.mapped().op), error.what());
        }
        // (by the claim's own execution name: an encode's is its hold's, every other claim's its stage id)
        arena()->release_execution(retired.mapped().execution ? *retired.mapped().execution : stage);
    }
    for (const auto& released_reservation : released_reservations)
        spdlog::info("[job-reservation] action=release job={} attempt={} family={} cuda={} reason={}",
                     released_reservation.job, released_reservation.attempt,
                     to_wire(released_reservation.work), cuda_index_,
                     released_reservation.terminal ? "terminal" : "moved");
    // Releasing resident ownership may synchronize captured streams. Never
    // hold the card's admission lock while a driver operation can block.
}
bool Gpu::stage_claimed(const std::string& stage) const {
    std::lock_guard lk(stage_claim_mu_);
    return stage_claims_.count(stage) != 0 || tag_claims_.count(stage) != 0;
}
std::size_t Gpu::stage_claim_headroom() const {
    return arena() ? arena()->execution_headroom() : 0;
}
std::vector<Gpu::ComponentProducerQuote> Gpu::component_producer_quotes() const {
    const auto now = std::chrono::steady_clock::now();
    std::vector<ComponentProducerQuote> quotes;
    std::lock_guard lock(stage_claim_mu_);
    for (const auto& [id, claim] : stage_claims_) {
        if (!claim.budget.total() || claim.predicted_upload_ready <= now) continue;
        const auto remaining = std::chrono::duration<double, std::milli>(claim.predicted_upload_ready - now).count();
        for (const auto& [payload, lane] : claim.transfer_producers)
            quotes.push_back({id, payload, lane, remaining});
    }
    return quotes;
}

std::vector<Gpu::StageCompletionQuote> Gpu::stage_completion_quotes() const {
    const auto now = std::chrono::steady_clock::now();
    std::vector<StageCompletionQuote> quotes;
    std::lock_guard lock(stage_claim_mu_);
    for (const auto& [id, claim] : stage_claims_) {
        (void)id;
        // Provisional admission and overdue predictions provide no completion
        // credit. Established peers alone may justify one bounded ready wait.
        if (!claim.budget.total() || claim.predicted_completion <= now) continue;
        quotes.push_back({claim.execution,
            std::chrono::duration<double, std::milli>(claim.predicted_completion - now).count()});
    }
    std::sort(quotes.begin(), quotes.end(), [](const auto& left, const auto& right) {
        return left.remaining_ms < right.remaining_ms;
    });
    return quotes;
}
std::vector<std::string> Gpu::active_stage_jobs() const {
    std::lock_guard lk(stage_claim_mu_);
    std::set<std::string> jobs;
    for (const auto& [id, claim] : stage_claims_)
        for (const auto& member : claim.members) jobs.insert(member.job);
    return {jobs.begin(), jobs.end()};
}
std::size_t Gpu::active_stage_count() const {
    std::lock_guard lk(stage_claim_mu_);
    return stage_claims_.size();
}
std::size_t Gpu::job_reservation_count() const {
    std::lock_guard lk(stage_claim_mu_);
    // (a video in its encode -- Job::weights_done -- no longer occupies the card)
    return static_cast<std::size_t>(std::count_if(job_reservations_.begin(), job_reservations_.end(),
        [](const auto& item) { return !item.second.weights_done; }));
}
std::size_t Gpu::occupied_lane_count() const {
    std::lock_guard lk(stage_claim_mu_);
    return occupied_lanes_locked_();
}
std::size_t Gpu::occupied_lanes_locked_() const {
    // A lane-holding job takes one lane for its reservation, and one more for
    // each further claim of it running here at once (parallel DAG branches).
    // A claim counts each job once, however many of its stages it carries. A
    // job that holds no lane (a text embed) takes none.
    std::size_t occupied = 0;
    for (const auto& [key, held] : job_reservations_)
        if (held.takes_lane) ++occupied;
    std::unordered_map<std::string, std::size_t> claims_by_attempt;
    for (const auto& [id, claim] : stage_claims_) {
        std::set<std::string> jobs;
        for (const auto& member : claim.members)
            jobs.insert(job_attempt_key(member.job, member.attempt));
        for (const auto& key : jobs) ++claims_by_attempt[key];
    }
    for (const auto& [attempt, claims] : claims_by_attempt) {
        const auto held = job_reservations_.find(attempt);
        if (held != job_reservations_.end() && !held->second.takes_lane) continue;
        const std::size_t covered = held != job_reservations_.end() ? 1 : 0;
        occupied += claims > covered ? claims - covered : 0;
    }
    return occupied;
}

std::vector<Gpu::MemberLane> Gpu::member_lanes_(const Stage& stage) const {
    std::vector<MemberLane> out;
    std::set<std::string> seen;
    auto& gpus = Gpus::instance();
    for (const auto& member : stage.execution_members()) {
        MemberLane entry;
        entry.key = job_attempt_key(member.job, member.attempt);
        // One lane per job, however many of its stages a composite carries.
        if (!seen.insert(entry.key).second) continue;
        const auto job = WorkQueue::instance().get_job_for_stage(member.stage);
        entry.takes_lane = !job || job->counts_toward_main_lane();
        entry.weights_done = job && job->weights_done();
        entry.job = job;
        // A FORCED MOVE. A job holding another card that cannot run this stage
        // has to move, and when no card that could take it would, refusing it
        // everywhere could hold two cards against each other for good (each
        // full, each job needing the other card next). Only then may it take
        // this card over its lanes, and only one such job at a time
        // (lanes_admit_locked_); while another card would admit it, it goes there.
        if (entry.takes_lane && member.attempt && job) {
            const auto* generate_job = dynamic_cast<const GenerateJob*>(job.get());
            // Whether `card` can run this stage at all: online, it has not run
            // out of memory there, and stage_allowed_on (a working arena, policy
            // under the job's pin, a DiT not known never to fit). (Whether a
            // complete plan fits right now is the claim's to find: too costly to
            // build here for every card.)
            const auto can_run = [&](const Gpu& card) {
                if (card.power_status() != Power::Online || stage.oom_devices().count(card.cuda_index())) return false;
                return stage_allowed_on(stage, card, job);
            };
            // The job's family, not the stage's: a VAE or upscale stage of an
            // image job carries its job's caps and image/video exclusion.
            const auto family = generate_job ? generate_job->family() : stage.model_ref().family;
            const bool embed = job->kind() == JobKind::Embed;
            bool held_elsewhere = false, runnable_where_held = false, admitted_elsewhere = false;
            for (std::size_t i = 0; i < gpus.card_count(); ++i) {
                const auto& card = gpus.card(static_cast<int>(i));
                if (&card == this) continue;
                if (card.has_job_reservation(member.job, member.attempt)) {
                    held_elsewhere = true;
                    if (can_run(card)) runnable_where_held = true;
                } else if (can_run(card) && card.occupied_lane_count() < card.lane_indices().size()
                           // every other admission rule there: training, tagger
                           // seat, EMBED hold, video drain, family caps
                           && card.accepts_job_family(family, member.job, member.attempt, embed)) {
                    admitted_elsewhere = true;
                }
            }
            entry.forced_move = held_elsewhere && !runnable_where_held && !admitted_elsewhere;
        }
        out.push_back(std::move(entry));
    }
    return out;
}

bool Gpu::lanes_admit_locked_(const std::vector<MemberLane>& members) const {
    // ONE JOB PER LANE, whatever its family (owner, 2026-11-24: two jobs never
    // run on a card at once except where its parallel_stages and max_parallel
    // say so). A job's reservation holds its lane through every gap in its DAG,
    // so a job new to this card starts only on a lane no other job holds. The
    // 5080 (one lane) admitted a second SDXL, upscale or MOSS job in the first
    // job's gaps over 5,500 times before this was checked here.
    std::size_t incoming = 0, forced = 0;
    for (const auto& member : members) {
        if (!member.takes_lane || job_reservations_.count(member.key)) continue;
        ++(member.forced_move ? forced : incoming);
    }
    if (incoming == 0 && forced == 0) return true;
    const auto occupied = occupied_lanes_locked_();
    const auto lanes = lane_indices_.size();
    // A forced move (member_lanes_) may take the card one job over its lanes,
    // never further: the next one waits for a job here to finish.
    if (forced) return incoming == 0 && forced == 1 && occupied <= lanes;
    return occupied + incoming <= lanes;
}
bool Gpu::has_job_reservation(const std::string& job, std::uint64_t attempt) const {
    std::lock_guard lk(stage_claim_mu_);
    return job_reservations_.count(job_attempt_key(job, attempt)) != 0;
}
bool Gpu::video_stages_active() const {
    std::lock_guard lk(stage_claim_mu_);
    // (a job in its encode -- Job::weights_done -- no longer makes the card a video card)
    for (const auto& [id, claim] : stage_claims_) {
        if (!family_is_video(claim.work.family)) continue;
        const bool encoding = std::all_of(claim.members.begin(), claim.members.end(), [&](const auto& member) {
            const auto held = job_reservations_.find(job_attempt_key(member.job, member.attempt));
            return held != job_reservations_.end() && held->second.weights_done;
        });
        if (!encoding) return true;
    }
    return false;
}
std::size_t Gpu::active_jobs(ParallelKey key) const {
    std::lock_guard lk(stage_claim_mu_);
    std::size_t jobs = 0;
    for (const auto& [id, reservation] : job_reservations_)
        if (counts_under(reservation.work, key) && !reservation.weights_done) ++jobs;
    return jobs;
}

bool Gpu::set_training_owner(std::string job_key) {
    std::lock_guard lk(stage_claim_mu_);
    if (training_owner_ != job_key) {
        spdlog::info("[train-card] cuda={} owner='{}' -> '{}'", cuda_index_, training_owner_, job_key);
        training_owner_ = std::move(job_key);
    }
    // The tagger is this card's again once the job it was withheld for has
    // LEFT the card, whichever way the job ended. A job that is no longer the
    // owner may still be on the card: a cancelled job's running segment keeps
    // its memory until it returns, and a tagger advertised then is one that
    // cannot be placed. Asked on every pass, so the pass after the job's last
    // reservation here is released restores it.
    //
    // RESTORED EVEN WHEN ANOTHER TRAINING JOB IS ALREADY THIS CARD'S OWNER,
    // which may turn out to need the card whole as well: the tagger is then
    // loaded and unloaded again (a third of a second each way, glucose), and
    // that job starts that much later. Deliberately so. Whether the next job
    // needs the room is known only when one of its stages is planned on this
    // card (set_tagger_withheld), which may be a long while after it became
    // the owner, or never; keeping the tagger out on the strength of a job
    // that has not asked would be a burrow without its tagger for nothing.
    // The tagger comes first.
    if (!tagger_withheld_ || tagger_decided_for_ == training_owner_
        || job_reservations_.count(tagger_decided_for_)) return false;
    tagger_decided_for_.clear();
    tagger_withheld_ = false;
    spdlog::info("[train-card] cuda={} tagger restored: the training job that needed its room has left",
                 cuda_index_);
    return true;
}

bool Gpu::set_tagger_withheld(const std::string& job_key, bool withheld) const {
    std::lock_guard lk(stage_claim_mu_);
    // Only for the job the card is designated to. Kept by default; any stage
    // of the job may find that it cannot be, once, and nothing takes that back
    // until the job leaves the card: the advert changes at most once a job.
    if (job_key.empty() || training_owner_ != job_key) return false;
    if (tagger_decided_for_ == job_key && (tagger_withheld_ || !withheld)) return false;
    // (the job it is still withheld for has not left the card yet: see
    // set_training_owner; this job is decided once it has)
    if (tagger_withheld_ && tagger_decided_for_ != job_key && job_reservations_.count(tagger_decided_for_))
        return false;
    tagger_decided_for_ = job_key;
    const bool changed = tagger_withheld_ != withheld;
    tagger_withheld_ = withheld;
    // (a seat that is withheld is not due: whatever it was waiting for is over)
    if (withheld) tagger_refused_since_ = {};
    if (withheld)
        spdlog::warn("[train-card] cuda={} TAGGER WITHHELD for training job {}: no plan of the job fits this "
                     "card with the tagger's memory held. The card is not advertised as a tagger, and its "
                     "tagger is unloaded, until the job leaves it.", cuda_index_, job_key);
    return changed;
}

bool Gpu::tagger_withheld() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_withheld_;
}

std::optional<bool> Gpu::tagger_decision(const std::string& job_key) const {
    std::lock_guard lk(stage_claim_mu_);
    if (job_key.empty() || tagger_decided_for_ != job_key) return std::nullopt;
    return tagger_withheld_;
}

namespace {
// How long a tagger whose load failed is left before it is tried again: a
// missing or unreadable file is not read on every scheduler pass.
constexpr auto kTaggerRetry = std::chrono::seconds(30);
// How long a card that cannot give its tagger's seat the reservation keeps
// starting nothing else, so that what is running on it finishes and the seat
// is taken. Past that the card cannot hold its tagger at all (it is too small
// for what its section pins): it goes back to its other work, says so, and
// the seat is tried again after kTaggerRetry.
constexpr auto kTaggerSeatPatience = std::chrono::seconds(20);
// How long a tagger whose unload was declined is left before it is asked again.
constexpr auto kTaggerLeaveRetry = std::chrono::seconds(2);
// How long a card that has just refused its tagger's seat is left before it
// is asked again.
constexpr auto kTaggerClaimPause = std::chrono::seconds(1);
}

bool Gpu::tagger_seat_due_locked_() const {
    return tagger_seat_ == TaggerSeat::Empty && !tagger_withheld_
        && std::chrono::steady_clock::now() >= tagger_retry_at_;
}

void Gpu::mark_tagger(std::string model) {
    std::lock_guard lk(stage_claim_mu_);
    if (model.empty()) throw std::invalid_argument("a tagging card needs its tagger's name");
    if (tagger_seat_ != TaggerSeat::None && tagger_model_ != model)
        throw std::logic_error("cuda:" + std::to_string(cuda_index_) + " already runs tagger '" + tagger_model_
                               + "'; a card runs one tagger");
    tagger_model_ = std::move(model);
    if (tagger_seat_ == TaggerSeat::None) tagger_seat_ = TaggerSeat::Empty;
}

std::string Gpu::tagger_model() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_model_;
}

Gpu::TaggerSeat Gpu::tagger_seat() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_seat_;
}

bool Gpu::tagger_ready() const {
    if (power_status() != Power::Online) return false;
    const auto* space = arena();
    if (!space || space->failed_completion()) return false;
    std::lock_guard lk(stage_claim_mu_);
    return tagger_seat_ == TaggerSeat::Ready && !tagger_withheld_;
}

bool Gpu::tagger_seat_due() const {
    if (power_status() != Power::Online) return false;
    const auto* space = arena();
    if (!space || space->failed_completion()) return false;
    std::lock_guard lk(stage_claim_mu_);
    return tagger_seat_due_locked_();
}

void Gpu::defer_tagger_seat() {
    std::lock_guard lk(stage_claim_mu_);
    tagger_retry_at_ = std::chrono::steady_clock::now() + kTaggerRetry;
    tagger_refused_since_ = {};
}

std::optional<std::chrono::steady_clock::time_point> Gpu::tagger_seat_asked_at() const {
    std::lock_guard lk(stage_claim_mu_);
    // (a withheld tagger whose unload was declined is asked again then; one
    // that has gone waits for nothing)
    if (tagger_withheld_) {
        if (tagger_seat_ == TaggerSeat::Ready || tagger_seat_ == TaggerSeat::Claimed) return tagger_leave_at_;
        return std::nullopt;
    }
    // (a seat held while its failed load waits is next acted on when that
    // wait is over: tagger_load_due)
    if (tagger_seat_ == TaggerSeat::Claimed) return tagger_load_at_;
    if (tagger_seat_ != TaggerSeat::Empty) return std::nullopt;
    return std::max(tagger_retry_at_, tagger_next_claim_at_);
}

bool Gpu::tagger_load_deferred() const {
    std::lock_guard lk(stage_claim_mu_);
    return std::chrono::steady_clock::now() < tagger_load_at_;
}

bool Gpu::tagger_load_due() const {
    if (power_status() != Power::Online) return false;
    const auto* space = arena();
    if (!space || space->failed_completion()) return false;
    std::lock_guard lk(stage_claim_mu_);
    return tagger_seat_ == TaggerSeat::Claimed && !tagger_loading_ && !tagger_withheld_
        && std::chrono::steady_clock::now() >= tagger_load_at_;
}

void Gpu::defer_tagger_load() {
    std::lock_guard lk(stage_claim_mu_);
    tagger_load_at_ = std::chrono::steady_clock::now() + kTaggerRetry;
}

fb::VmmSpace::ExecutionBudget Gpu::tagger_last_size() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_room_;
}

void Gpu::note_tagger_size(fb::VmmSpace::ExecutionBudget sized) {
    auto* space = arena();
    if (!space) return;
    // (in whole granules, as the seat holds it: see claim_tagger_seat)
    for (auto& bytes : sized.bytes) bytes = space->external_allocation_size(bytes);
    std::lock_guard lk(stage_claim_mu_);
    tagger_room_ = sized;
    tagger_room_stale_ = false;
}

Gpu::TaggerSeatCheck Gpu::keep_tagger_seat(fb::VmmSpace::ExecutionBudget sized) {
    auto* space = arena();
    if (!space) return TaggerSeatCheck::No;
    // (in whole granules, as the seat holds it: see claim_tagger_seat)
    for (auto& bytes : sized.bytes) bytes = space->external_allocation_size(bytes);
    std::lock_guard lk(stage_claim_mu_);
    // (withheld while the seat was being sized: nothing is loaded into a seat
    // that is on its way to the card's training job)
    if (tagger_seat_ != TaggerSeat::Claimed || tagger_withheld_ || tagger_loading_) return TaggerSeatCheck::No;
    // The tagger's file is not what the held seat was sized for: the caller
    // has the seat leave (begin_tagger_leave), so that whatever an earlier
    // load left on the card goes before the reservation that pays for it.
    if (tagger_budget_.bytes != sized.bytes) return TaggerSeatCheck::Resize;
    tagger_room_ = sized;
    tagger_room_stale_ = false;
    tagger_loading_ = true;
    return TaggerSeatCheck::Keep;
}

void Gpu::hold_tagger_seat() {
    std::lock_guard lk(stage_claim_mu_);
    if (tagger_seat_ == TaggerSeat::Claimed) tagger_loading_ = false;
}

bool Gpu::claim_tagger_seat(fb::VmmSpace::ExecutionBudget budget, bool sized) {
    auto* space = arena();
    if (!space || space->failed_completion() || power_status() != Power::Online) return false;
    std::shared_ptr<const std::string> execution;
    bool claimed = false;
    try {
        // In whole granules, kind by kind, as the ledger holds a reservation
        // (VmmSpace::prepare_execution_claim_locked_): every figure taken
        // from this budget below is then the figure the ledger works with.
        for (auto& bytes : budget.bytes) bytes = space->external_allocation_size(bytes);
        {
            std::lock_guard lk(stage_claim_mu_);
            if (!tagger_seat_due_locked_()) return false;
            // (a card that has just refused is asked again after
            // kTaggerClaimPause, not by every pass of the scheduler: each
            // asking runs the reclaim and a settle on that thread)
            if (std::chrono::steady_clock::now() < tagger_next_claim_at_) return false;
            // A new owner name for every seating: the ledger keys its usage
            // rows on the name, and blocks of an earlier seat may still be
            // retiring.
            static std::atomic<std::uint64_t> seatings{0};
            execution = std::make_shared<const std::string>("tagger@cuda:" + std::to_string(cuda_index_)
                + "#" + std::to_string(seatings.fetch_add(1, std::memory_order_relaxed) + 1));
            tagger_seat_ = TaggerSeat::Claimed;
            // (from here until the load into it is over, or the caller says
            // that none follows: hold_tagger_seat)
            tagger_loading_ = true;
            tagger_execution_ = execution;
            tagger_budget_ = budget;
            tagger_room_ = budget;
            // (a seat taken with its last size, to hold the room while a
            // failed load waits, is still sized anew before that load)
            if (sized) tagger_room_stale_ = false;
        }
        // Outside the card's admission lock: the claim may evict idle
        // residents to make its room (VmmSpace::claim_execution's reclaim).
        claimed = space->claim_execution_settled(execution, budget, {});
    } catch (const std::exception& error) {
        claimed = false;
        spdlog::error("[tagger] cuda={} the claim of tagger '{}' its seat threw: {}", cuda_index_,
                      tagger_model(), error.what());
    } catch (...) {
        claimed = false;
        spdlog::error("[tagger] cuda={} the claim of a tagger's seat threw (unknown error)", cuda_index_);
    }
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard lk(stage_claim_mu_);
    if (claimed) {
        tagger_refused_since_ = {};
        tagger_cannot_hold_ = 0;
        // (the working memory beside the pinned weights: the ceiling figures
        // leave it out, as they leave out a policy pin)
        space->set_standing_reservation(budget.bytes[1] + budget.bytes[2]);
        return true;
    }
    if (tagger_execution_ == execution && execution) {
        tagger_seat_ = TaggerSeat::Empty;
        tagger_loading_ = false;
        tagger_execution_.reset();
        tagger_budget_ = {};
    }
    tagger_next_claim_at_ = now + kTaggerClaimPause;
    // THE CARD CANNOT GIVE THE SEAT NOW. While the seat stays due the card
    // starts nothing else (tagger_seat_due_locked_ in try_claim_stage), so
    // what is running finishes and a later asking takes it.
    //
    // A card that cannot give it with NOTHING running, or still cannot after
    // kTaggerSeatPatience, is too small for the tagger its section pins:
    // waiting changes nothing there. It is given back to its other work, says
    // so, and the seat is tried again after a pause that doubles each time
    // (kTaggerRetry, up to an hour), so that such a card does not spend a
    // third of its time holding work off for a tagger it can never seat.
    //
    // "Nothing running" is decided on the SECOND refusal, a pause after the
    // first (kTaggerClaimPause): a stage that has only just retired can still
    // have its memory behind completion fences, and one asking later that is
    // settled. One refusal on an idle card is not yet a card that is too small.
    const bool idle = stage_claims_.empty() && job_reservations_.empty();
    const bool first = tagger_refused_since_ == std::chrono::steady_clock::time_point{};
    if (first) tagger_refused_since_ = now;
    if ((idle && !first) || now - tagger_refused_since_ >= kTaggerSeatPatience) {
        const auto pause = std::min<std::chrono::seconds>(
            kTaggerRetry * (1 << std::min(tagger_cannot_hold_, 7)), std::chrono::hours(1));
        ++tagger_cannot_hold_;
        tagger_refused_since_ = {};
        tagger_retry_at_ = now + pause;
        spdlog::error("[tagger] cuda={} CANNOT HOLD tagger '{}' ({:.0f} MiB){}; the card runs no tagger and "
                      "returns to its other work. Tried again in {} s.",
                      cuda_index_, tagger_model_, budget.total() / 1048576.0,
                      idle ? " with nothing else on it" : " even after starting nothing else for a while",
                      pause.count());
    } else if (first) {
        spdlog::warn("[tagger] cuda={} cannot give tagger '{}' its {:.0f} MiB yet: the card starts nothing "
                     "else until it can", cuda_index_, tagger_model_, budget.total() / 1048576.0);
    }
    return false;
}

void Gpu::tagger_seated() {
    std::lock_guard lk(stage_claim_mu_);
    if (tagger_seat_ != TaggerSeat::Claimed)
        throw std::logic_error("a tagger is seated only on the reservation it claimed");
    tagger_seat_ = TaggerSeat::Ready;
    tagger_loading_ = false;
    tagger_retry_at_ = {};
}

void Gpu::release_tagger_seat() {
    std::shared_ptr<const std::string> execution;
    {
        std::lock_guard lk(stage_claim_mu_);
        if (tagger_seat_ != TaggerSeat::Claimed && tagger_seat_ != TaggerSeat::Leaving) return;
        execution = std::move(tagger_execution_);
        tagger_execution_.reset();
        tagger_budget_ = {};
        tagger_seat_ = TaggerSeat::Empty;
        tagger_loading_ = false;
    }
    if (auto* space = arena()) {
        space->set_standing_reservation(0);
        if (execution) space->release_execution(*execution);
    }
}

void Gpu::tagger_load_failed() {
    std::lock_guard lk(stage_claim_mu_);
    if (tagger_seat_ != TaggerSeat::Claimed) return;
    // THE SEAT IS KEPT, reservation and all (see the header): only the next
    // load waits.
    tagger_loading_ = false;
    tagger_load_at_ = std::chrono::steady_clock::now() + kTaggerRetry;
    // (that load sizes the seat anew: the tagger's file may be what changed)
    tagger_room_stale_ = true;
}

bool Gpu::begin_tagger_leave(bool resize) {
    std::lock_guard lk(stage_claim_mu_);
    if ((tagger_seat_ != TaggerSeat::Ready && tagger_seat_ != TaggerSeat::Claimed)
        || !tag_claims_.empty()) return false;
    // (never under a load, or a claim still being taken: the seat says so
    // itself, whatever its caller knows)
    if (tagger_loading_) return false;
    // For the card's training job, or (a seat with nothing loaded) because
    // the seat has to be taken again at another size.
    if (!tagger_withheld_ && !(resize && tagger_seat_ == TaggerSeat::Claimed)) return false;
    // (an unload that was declined is asked again after kTaggerLeaveRetry)
    if (std::chrono::steady_clock::now() < tagger_leave_at_) return false;
    tagger_left_ = tagger_seat_;
    tagger_seat_ = TaggerSeat::Leaving;
    return true;
}

void Gpu::tagger_leave_declined() {
    std::lock_guard lk(stage_claim_mu_);
    if (tagger_seat_ != TaggerSeat::Leaving) return;
    tagger_seat_ = tagger_left_;
    tagger_leave_at_ = std::chrono::steady_clock::now() + kTaggerLeaveRetry;
}

std::shared_ptr<const std::string> Gpu::tagger_execution() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_execution_;
}

std::size_t Gpu::tagger_reserved_bytes() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_execution_ ? tagger_budget_.total() : 0;
}

std::size_t Gpu::tagger_room_bytes() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_room_.total();
}

fb::VmmSpace::ExecutionBudget Gpu::tagger_seat_size() const {
    std::lock_guard lk(stage_claim_mu_);
    return tagger_room_stale_ ? fb::VmmSpace::ExecutionBudget{} : tagger_room_;
}

std::size_t Gpu::tag_jobs() const {
    std::lock_guard lk(stage_claim_mu_);
    return tag_claims_.size();
}

std::size_t Gpu::whole_vram() const {
    // THE SEALED BUDGET, not the arena's span. The ledger admits a claim
    // against the budget and nothing else (VmmSpace::claim_execution), and
    // the span is larger: it is address space, carved before the context and
    // the libraries were measured. A plan between the two was called able to
    // run here and then never admitted: it waited on the card until the stall
    // watchdog took the job (glucose 2026-10-08, a training plan of 13,732
    // MiB against a budget of 13,640 and a span of 15,555).
    const auto* space = arena();
    if (!space) return 0;
    const auto span = arena_total_vram();
    // (one atomic read: this is asked of every card on every placement pass)
    const auto budget = space->budget_bytes();
    // A carved card whose sealed budget is nothing can run nothing: one byte,
    // which no plan fits, and never the 0 that callers read as "unknown, do
    // not gate".
    if (!budget) return span ? 1 : 0;
    return std::min(span, budget);
}

std::size_t Gpu::placeable_vram() const {
    const auto total = whole_vram();
    std::size_t reserved = 0;
    {
        std::lock_guard lk(stage_claim_mu_);
        // A WITHHELD tagger is on its way out: what it holds is the training
        // job's the moment its tag jobs are done, and the job's stages are
        // tested against the whole card from the instant it is withheld.
        // (Counted until the unload had finished, the stage that had just
        // withheld it for a plan that fits the whole card was found to fit
        // no card at all in the same placement, and the job was moved or
        // failed for it.)
        //
        // Otherwise a tagging card is the card less its tagger's SEAT AS
        // SIZED, whether the seat is held at this instant or about to be
        // (startup, the moment after a training job has left, the wait after
        // a failed load): a plan called able to run in the tagger's room
        // while the seat was empty would never be admitted once it was taken.
        // Only a card that has been found unable to hold its tagger at all
        // (claim_tagger_seat), and holds none now, is counted whole: it runs
        // none.
        //
        // A card found unable to hold its tagger stays counted whole WHILE IT
        // IS ASKED AGAIN, until an asking succeeds (which is what clears the
        // finding): each asking sets the seat Claimed for the length of the
        // ledger's answer, and taking the room off for just that long made
        // the card's capacity jump by the tagger's room once a second, and
        // every plan keyed on it with it. (The asking that does succeed is
        // counted from the moment claim_tagger_seat has the lock again, an
        // instant after the ledger holds the room: a plan tested against the
        // whole card in that instant is refused by the ledger, once, and
        // tested against the right figure by the next pass.)
        if (tagger_seat_ != TaggerSeat::None && !tagger_withheld_ && tagger_cannot_hold_ == 0)
            reserved = tagger_execution_ ? tagger_budget_.total() : tagger_room_.total();
    }
    // (never the 0 that callers read as "unknown, do not gate": a card whose
    // tagger leaves it nothing can run no plan, which is what one byte says)
    if (!total) return 0;
    return total > reserved ? total - reserved : 1;
}

bool Gpu::claim_tag_stage(const Stage& stage, const std::vector<torch::Tensor>& inputs,
                          std::string& reason) {
    if (power_status() != Power::Online) { reason = "card offline"; return false; }
    if (!arena() || arena()->failed_completion()) { reason = "physical arena unavailable"; return false; }
    // A TAG JOB IS NEVER PLANNED: it commits its seat's plan (tagger_seat_plan), made once when the seat was
    // sized for every token grid a picture can make, so it fits the seat by construction.
    const auto seat_plan = tagger_seat_plan(*this);
    if (!seat_plan || !seat_plan->complete) { reason = "this card's tagger is not loaded in its seat"; return false; }
    auto plan = *seat_plan;
    // (its execution is the seat's, read under the lock below)
    auto made = make_stage_claim_(stage, WorkClass{JobKind::Tag, ModelFamily::Unknown}, inputs, nullptr, reason);
    if (!made) return false;
    StageClaim claim = std::move(*made);
    claim.budget = fb::VmmSpace::ExecutionBudget{{plan.durable_bytes(), plan.workspace_bytes(),
        plan.external_bytes}};
    // The tagger's weights are held for the stage as any stage holds its
    // residents. (They are policy-pinned as well; this is the hold that says a
    // forward is reading them.) Taken before the card's admission lock:
    // resident ownership never nests under it.
    std::vector<TenantId> tokens;
    for (const auto& row : residency_snapshot()) {
        if (!row.payload.valid()) continue;
        for (const auto& key : plan.retained_components)
            if (key.valid() && key.hash == row.payload) {
                tokens.push_back(row.token);
                break;
            }
    }
    claim.resident_hold = std::make_shared<TenancyPins>(pin(tokens));
    {
        std::lock_guard lk(stage_claim_mu_);
        if (tagger_seat_ != TaggerSeat::Ready || tagger_withheld_ || !tagger_execution_) {
            reason = "this card's tagger is not seated";
            return false;
        }
        if (tagger_model_ != claim.model) {
            reason = "this card runs tagger '" + tagger_model_ + "'";
            return false;
        }
        if (tag_claims_.count(stage.id()) || stage_claims_.count(stage.id())) {
            reason = "stage already claimed";
            return false;
        }
        claim.execution = tagger_execution_;
        for (auto& [id, other] : stage_claims_) other.alone = false;
        tag_claims_.emplace(stage.id(), std::move(claim));
    }
    stage.commit_resource_plan(cuda_index(), std::move(plan));
    return true;
}

std::string Gpu::training_owner() const {
    std::lock_guard lk(stage_claim_mu_);
    return training_owner_;
}

void Gpu::note_training_misfit(const std::string& job_key) const {
    std::lock_guard lk(stage_claim_mu_);
    if (training_misfits_.insert(job_key).second)
        spdlog::info("[train-card] cuda={} cannot hold '{}': no plan of one of its stages fits this card",
                     cuda_index_, job_key);
}

bool Gpu::training_misfit(const std::string& job_key) const {
    std::lock_guard lk(stage_claim_mu_);
    return training_misfits_.count(job_key) != 0;
}

std::size_t Gpu::training_misfit_count() const {
    std::lock_guard lk(stage_claim_mu_);
    return training_misfits_.size();
}

void Gpu::retain_training_misfits(const std::set<std::string>& live_job_keys) {
    std::lock_guard lk(stage_claim_mu_);
    std::erase_if(training_misfits_, [&](const std::string& key) { return !live_job_keys.count(key); });
}

bool Gpu::accepts_training_job(const std::string& job, std::uint64_t attempt) const {
    const auto own = job_attempt_key(job, attempt);
    std::lock_guard lk(stage_claim_mu_);
    if (training_owner_ != own) return false;
    // (the tagger first: see try_claim_stage)
    if (tagger_seat_due_locked_()) return false;
    // (a job in its encode -- Job::weights_done -- does not keep the run off the card)
    for (const auto& [key, held] : job_reservations_)
        if (key != own && !held.weights_done) return false;
    return true;
}

void Gpu::mark_stage_started(const std::string& stage) {
    std::lock_guard lk(stage_claim_mu_);
    // (a tag stage runs on the tagger, in tag_claims_: started all the same)
    if (const auto tag = tag_claims_.find(stage); tag != tag_claims_.end()) {
        tag->second.started = true;
        return;
    }
    const auto found = stage_claims_.find(stage);
    if (found == stage_claims_.end()) return;
    found->second.started = true;
    found->second.alone = stage_claims_.size() == 1 && tag_claims_.empty() && foreign_activity_ == 0;
}

void Gpu::begin_foreign_activity() {
    std::lock_guard lk(stage_claim_mu_);
    ++foreign_activity_;
    for (auto& [id, claim] : stage_claims_) claim.alone = false;
}

void Gpu::end_foreign_activity() {
    std::lock_guard lk(stage_claim_mu_);
    if (foreign_activity_ > 0) --foreign_activity_;
}

void Gpu::keep_for_video(const std::string& key) {
    {
        std::lock_guard lk(stage_claim_mu_);
        const auto at = std::lower_bound(video_awaited_by_.begin(), video_awaited_by_.end(), key);
        if (at != video_awaited_by_.end() && *at == key) return;
        video_awaited_by_.insert(at, key);
    }
    // (debug: a hold until a stream verdict comes and goes between a job's
    // stages; [video-drain] job=… holds … and [stream-decision] say it at info)
    spdlog::debug("[video-drain] cuda:{} kept for the next stage of {}", cuda_index_, key);
}

bool Gpu::video_awaited() const {
    std::lock_guard lk(stage_claim_mu_);
    return !video_awaited_by_.empty();
}

void Gpu::set_video_awaited_by(std::vector<std::string> keys) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::string list;
    for (const auto& key : keys) list += (list.empty() ? "" : ", ") + key;
    bool changed;
    {
        std::lock_guard lk(stage_claim_mu_);
        changed = keys != video_awaited_by_;
        video_awaited_by_ = std::move(keys);
    }
    if (!changed) return;
    if (list.empty()) spdlog::debug("[video-drain] cuda:{} no longer kept for a video's next stage", cuda_index_);
    else spdlog::debug("[video-drain] cuda:{} kept for the next stage of [{}]", cuda_index_, list);
}

bool Gpu::accepts_job_family(ModelFamily family, const std::string& job,
                             std::uint64_t attempt, std::optional<bool> embed, const Stage* stage) const {
    const auto own = job.empty() ? std::string{} : job_attempt_key(job, attempt);
    // Read before this card's lock (the work queue and other cards lock their
    // own). With the stage at hand, the lane rule is exactly the claim's
    // (member_lanes_: a forced move included). Without it, a job already on
    // another card is left to the claim, which knows the stage.
    std::optional<std::vector<MemberLane>> member_lanes;
    bool takes_lane = true, held_elsewhere = false;
    if (stage) {
        member_lanes = member_lanes_(*stage);
    } else if (!job.empty()) {
        if (const auto owner = WorkQueue::instance().get_job(job)) takes_lane = owner->counts_toward_main_lane();
        auto& gpus = Gpus::instance();
        for (std::size_t i = 0; i < gpus.card_count(); ++i) {
            const auto& card = gpus.card(static_cast<int>(i));
            if (&card != this && card.has_job_reservation(job, attempt)) held_elsewhere = true;
        }
    }
    std::lock_guard lk(stage_claim_mu_);
    // A card designated to a training job starts nothing new for anyone else:
    // jobs already reserved here finish, every other job waits or goes
    // elsewhere. Checked before the Unknown-family exemption below, because
    // upscale and background-removal work must be held off too. (Tag jobs are
    // not asked: they run on the card's tagger, see claim_tag_stage.)
    if (!training_owner_.empty() && training_owner_ != own
        && (own.empty() || !job_reservations_.count(own))) return false;
    // A job in its encode (Job::weights_done) holds its reservation for its
    // own stages, whatever has started here since, and before the tagger (see
    // try_claim_stage).
    if (const auto held = own.empty() ? job_reservations_.end() : job_reservations_.find(own);
        held != job_reservations_.end() && held->second.weights_done) return true;
    // (the tagger first: see try_claim_stage)
    if (tagger_seat_due_locked_()) return false;
    // EMBED, upscale and background removal share the Unknown family: `embed`
    // says which, when the caller knows (placement does). try_claim_stage tells
    // them apart by their stage family in any case.
    const bool not_embed = family != ModelFamily::Unknown || embed == false;
    // Held for EMBED: nothing new starts but EMBED.
    if (embed_exclusive() && not_embed
        && (own.empty() || !job_reservations_.count(own))) return false;
    // Draining for video starts no new job of any kind but video (owner,
    // 2026-10-16: switch to video as fast as possible), the Unknown family
    // included; jobs already reserved here finish. On a card also held for
    // EMBED, EMBED passes: the hold waits on it.
    if (video_demanded() && !family_is_video(family)
        && !(embed_exclusive() && !not_embed)
        && (own.empty() || !job_reservations_.count(own))) return false;
    // Kept for a video's next stage (set_video_awaited_by): no other video
    // starts here before it.
    if (family_is_video(family) && !video_awaited_by_.empty()
        && (own.empty() || (!job_reservations_.count(own)
                            && !std::binary_search(video_awaited_by_.begin(), video_awaited_by_.end(), job))))
        return false;
    // One job per lane (lanes_admit_locked_): a job new to this card needs a
    // lane no other job holds. Not asked of a job that holds no lane (a text
    // embed).
    if (own.empty() || !job_reservations_.count(own)) {
        if (member_lanes) {
            if (!lanes_admit_locked_(*member_lanes)) return false;
        } else if (takes_lane && !held_elsewhere && occupied_lanes_locked_() >= lane_indices_.size()) {
            return false;
        }
    }
    if (family == ModelFamily::Unknown) return true;
    // Draining stops new jobs. Existing image owners must finish their DAGs
    // before video can acquire the mutually exclusive whole-job reservation.
    if (family_is_image(family) && video_demanded()
        && (own.empty() || !job_reservations_.count(own))) return false;
    // Draining for an image family of higher priority (image_family_demanded).
    if (family_is_image(family) && (own.empty() || !job_reservations_.count(own))
        && image_family_priority(family) < image_family_priority(image_family_demanded())) return false;
    if (family_is_image(family)) {
        const auto limit = max_parallel_.find(ParallelKey::group_of(ParallelGroup::ImageFamilies));
        if (limit != max_parallel_.end()) {
            std::set<ModelFamily> families{family};
            for (const auto& [key, held] : job_reservations_)
                if (key != own && !held.weights_done && family_is_image(held.work.family))
                    families.insert(held.work.family);
            if (families.size() > static_cast<std::size_t>(limit->second)) return false;
        }
    }
    std::size_t same_family = 0;
    std::size_t same_group = 0;
    for (const auto& [key, held] : job_reservations_) {
        if ((!own.empty() && key == own) || held.weights_done) continue;
        const auto held_family = held.work.family;
        if ((family_is_video(family) && family_is_image(held_family))
            || (family_is_image(family) && family_is_video(held_family)))
            return false;
        if (counts_under(held.work, ParallelKey::of(family))) ++same_family;
        if (family_is_video(family) && family_is_video(held_family)) ++same_group;
    }
    if (const auto limit = max_parallel_.find(ParallelKey::of(family));
        limit != max_parallel_.end() && limit->second >= 0
        && same_family >= static_cast<std::size_t>(limit->second))
        return false;
    if (family_is_video(family)) {
        if (const auto limit = max_parallel_.find(ParallelKey::group_of(ParallelGroup::Video));
            limit != max_parallel_.end() && limit->second >= 0
            && same_group >= static_cast<std::size_t>(limit->second))
            return false;
    }
    return true;
}

void Gpu::end_job_reservation_(const std::string& job, std::uint64_t attempt, bool terminal) {
    decltype(job_reservations_)::node_type ended;
    bool retired = false;
    {
        std::lock_guard lk(stage_claim_mu_);
        const auto found = job_reservations_.find(job_attempt_key(job, attempt));
        if (found == job_reservations_.end()) return;
        if (job_claimed_locked_(job, attempt)) {
            // Its claims here still run. A migration establishes the destination before retiring the
            // source: exclusion and parallelism accounting stay on this card until CUDA completion
            // releases its final local stage claim (release_stage_claim), which then lets the row go.
            (terminal ? found->second.terminal : found->second.moved) = true;
            return;
        }
        ended = job_reservations_.extract(found);
        // An unconsumed hold is NOT let go here: a job's end runs under WorkQueue::mu_ (cancel and the
        // terminal doors call Job::set_state inside it), and the arena and the encoder pool are not to be
        // asked under that lock. It is set aside for the scheduler's next pass (retain_encode_holds).
        if (auto& hold = ended.mapped().encode_hold) {
            hold->release_reason = terminal ? "terminal" : "moved";
            retired_encode_holds_.push_back(std::move(*hold));
            hold.reset();
            retired = true;
        }
    }
    spdlog::info("[job-reservation] action=release job={} attempt={} family={} cuda={} reason={}",
                 job, attempt, to_wire(ended.mapped().work), cuda_index_, terminal ? "terminal" : "moved");
    if (retired)
        if (auto* driver = scheduler_driver_instance()) driver->request_pass();
}
void Gpu::release_job_reservation(const std::string& job, std::uint64_t attempt) {
    end_job_reservation_(job, attempt, false);
}
void Gpu::mark_job_reservation_terminal(const std::string& job, std::uint64_t attempt) {
    end_job_reservation_(job, attempt, true);
}

void Gpu::mark_job_reservation_weights_done(const std::string& job, std::uint64_t attempt) {
    std::lock_guard lk(stage_claim_mu_);
    const auto reservation = job_reservations_.find(job_attempt_key(job, attempt));
    if (reservation == job_reservations_.end() || reservation->second.weights_done) return;
    reservation->second.weights_done = true;
    reservation->second.takes_lane = false;   // (Job::counts_toward_main_lane, from now on)
    spdlog::info("[job-reservation] action=weights-done job={} attempt={} family={} cuda={} "
                 "(its encode holds no lane or slot)", job, attempt, to_wire(reservation->second.work),
                 cuda_index_);
}

// ---- THE ENCODE HOLD (design 1.1) ------------------------------------------------------------------------
Gpu::EncodeHold& Gpu::EncodeHold::operator=(EncodeHold&& other) noexcept {
    if (this == &other) return *this;
    release();
    arena = std::exchange(other.arena, nullptr);
    execution = std::move(other.execution);
    other.execution.reset();
    budget = other.budget;
    plan = std::move(other.plan);
    other.plan.reset();
    earmark = std::exchange(other.earmark, 0);
    stage = std::move(other.stage);
    job = std::move(other.job);
    attempt = other.attempt;
    cuda = other.cuda;
    release_reason = other.release_reason;
    return *this;
}
void Gpu::EncodeHold::release() noexcept {
    if (!execution) return;
    // (both idempotent: an earmark its encode leased is gone, and so is a claim its stage claim released)
    release_video_encoder_earmark(earmark);
    if (arena) arena->release_execution(*execution);
    // (said only of a hold that was taken whole: one refused its memory gave back its earmark and no more,
    // and its refusal is its claim's reason)
    if (plan) {
        try {
            spdlog::info("[encode-hold] action=release job={} attempt={} cuda={} reason={}", job, attempt, cuda,
                         release_reason);
        } catch (...) {}
    }
    execution.reset();
    plan.reset();
    arena = nullptr;
    earmark = 0;
}

std::optional<Gpu::StageClaim> Gpu::make_stage_claim_(const Stage& stage, WorkClass work,
    const std::vector<torch::Tensor>& inputs, std::shared_ptr<const std::string> execution,
    std::string& reason) const {
    StageClaim claim;
    claim.stage = stage.id();
    claim.execution = std::move(execution);
    claim.job = stage.job_id();
    claim.attempt = stage.attempt_id();
    claim.members = stage.execution_members();
    if (claim.members.empty()) {
        reason = "stage execution has no ownership members";
        return std::nullopt;
    }
    claim.work = work;
    claim.op = stage.op();
    claim.model = stage.model_ref().label;
    // Keep the same input owners used by placement until execution completion.
    // Cancellation may remove their bus entries while dispatch is committing.
    claim.inputs = inputs;
    return claim;
}

bool Gpu::job_claimed_locked_(const std::string& job, std::uint64_t attempt) const {
    return std::any_of(stage_claims_.begin(), stage_claims_.end(), [&](const auto& item) {
        return std::any_of(item.second.members.begin(), item.second.members.end(),
            [&](const auto& member) { return member.job == job && member.attempt == attempt; });
    });
}

std::optional<Gpu::EncodeHold> Gpu::take_encode_hold_(const Stage& stage, const std::string& job,
    std::uint64_t attempt, const std::vector<torch::Tensor>& inputs, std::string& reason) {
    auto* space = arena();
    if (!space || space->failed_completion()) { reason = "physical arena unavailable"; return std::nullopt; }
    // (a fresh name each time, as the tagger's seat: the ledger's usage rows are keyed by name)
    const auto owner = std::make_shared<const std::string>("encode:" + job_attempt_key(job, attempt) + "@cuda:"
        + std::to_string(cuda_index_) + "#" + std::to_string(encode_hold_seq_.fetch_add(1) + 1));
    const auto [width, height] = video_encoder_frame_size(inputs);
    const auto earmark = earmark_video_encoder(cuda_index_, width, height, *owner, reason);
    if (!earmark) return std::nullopt;
    // (from here the hold gives back what it has taken on every way out)
    EncodeHold hold;
    hold.arena = space;
    hold.execution = owner;
    hold.earmark = earmark->id;
    hold.stage = stage.id();
    hold.job = job;
    hold.attempt = attempt;
    hold.cuda = cuda_index_;
    hold.release_reason = "not taken";
    std::vector<StageResourcePlan> plans;
    try {
        // The encode's plan is a formula over its clip and its earmark (video_encoder_resource_plan reads
        // the earmark of this execution): nothing is traced.
        const PlanNoTraceScope no_trace;
        const fb::ExecutionScope scope(owner);
        plans = stage.resource_plans_for_inputs(*this, inputs);
    } catch (const PlanNotBuilt& missing) {
        reason = std::string("its plans are not built for this card: ") + missing.what();
        return std::nullopt;
    }
    plans.erase(std::remove_if(plans.begin(), plans.end(), [](const auto& plan) { return !plan.complete; }),
                plans.end());
    if (plans.empty()) { reason = "stage resource preparation is incomplete"; return std::nullopt; }
    if (plans.size() != 1)
        throw std::logic_error("encode stage " + stage.id() + " has " + std::to_string(plans.size())
                               + " plans; an encode has one");
    hold.budget = fb::VmmSpace::ExecutionBudget{{plans.front().durable_bytes(), plans.front().workspace_bytes(),
                                                 plans.front().external_bytes}};
    if (!space->claim_execution_settled(owner, hold.budget, {})) {
        reason = "the encode's memory is not free on cuda:" + std::to_string(cuda_index_);
        return std::nullopt;
    }
    spdlog::info("[encode-hold] action=take job={} attempt={} cuda={} session={} {}x{} workspace_mib={:.1f} "
                 "external_mib={:.1f}", job, attempt, cuda_index_,
                 earmark->reuse ? "reuse" : earmark->replaces ? "open-replacing" : "open", width, height,
                 plans.front().workspace_bytes() / (1024.0 * 1024.0),
                 plans.front().external_bytes / (1024.0 * 1024.0));
    hold.plan = std::make_shared<const StageResourcePlan>(std::move(plans.front()));
    hold.release_reason = "claim-ended";
    return hold;
}

bool Gpu::reserve_encode(const Stage& encode, const std::shared_ptr<Job>& job,
                         const std::vector<torch::Tensor>& inputs, std::string& reason) {
    if (!job) { reason = "the encode has no job"; return false; }
    if (power_status() != Power::Online) { reason = "card offline"; return false; }
    if (!arena() || arena()->failed_completion()) { reason = "physical arena unavailable"; return false; }
    if (!stage_allowed_on(encode, *this, job)) { reason = "its encode may not run on this card"; return false; }
    if (encode.oom_devices().count(cuda_index_)) { reason = "its encode ran out of memory on this card"; return false; }
    auto hold = take_encode_hold_(encode, job->id(), job->attempt_id(), inputs, reason);
    if (!hold) return false;
    hold->release_reason = "not kept";   // (until the row takes it)
    const auto key = job_attempt_key(job->id(), job->attempt_id());
    const auto work = work_class_of(*job, encode);
    bool defect = false;
    {
        std::lock_guard lk(stage_claim_mu_);
        // (Job::set_state stores a terminal state before it takes each card's lock for the terminal mark: it is
        // either seen here, or that mark runs after this section and lets the hold go with the row)
        const auto state = job->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) {
            reason = "job ended";
            return false;
        }
        auto row = job_reservations_.find(key);
        if (row == job_reservations_.end()) {
            // The clip's card is not the one that holds the job's row (H3: the audio decode ran last, on
            // another card). The rules a card applies to an encode it has no row for:
            if (!training_owner_.empty() && training_owner_ != key) {
                reason = "card is designated to a training job";
                return false;
            }
            if (embed_exclusive()) { reason = "card is held for image embedding"; return false; }
            if (!video_awaited_by_.empty()
                && !std::binary_search(video_awaited_by_.begin(), video_awaited_by_.end(), job->id())) {
                reason = "card is kept for the next stage of video job " + video_awaited_by_.front();
                return false;
            }
            JobReservation made{job->id(), job->attempt_id(), work, true, false, false};
            row = job_reservations_.emplace(key, std::move(made)).first;
            spdlog::info("[job-reservation] action=acquire job={} attempt={} family={} cuda={} (for its encode)",
                         job->id(), job->attempt_id(), to_wire(work), cuda_index_);
        } else if (row->second.terminal) {
            reason = "job ended";
            return false;
        } else if (stage_claims_.count(encode.id())) {
            // (claimed inline while this hold was being taken: that claim has its own)
            reason = "its encode is already claimed here";
            return false;
        } else if (row->second.encode_hold) {
            reason = "its encode is already held here";
            defect = true;
        }
        if (!defect) {
            // Job first, then the row: both inside this lock, so no claim on this card sees one without the other.
            job->mark_weights_done();
            row->second.weights_done = true;
            row->second.takes_lane = false;   // (Job::counts_toward_main_lane, from now on)
            row->second.established = true;
            row->second.moved = false;
            hold->release_reason = "claim-ended";
            row->second.encode_hold = std::move(hold);
            hold.reset();
        }
    }
    if (defect) {
        spdlog::error("[encode-hold] job={} attempt={} cuda={}: a second hold for one encode (defect: refused)",
                      job->id(), job->attempt_id(), cuda_index_);
        return false;
    }
    spdlog::info("[job-reservation] action=weights-done job={} attempt={} family={} cuda={} "
                 "(its encode is held here; it holds no lane or slot)", job->id(), job->attempt_id(), to_wire(work),
                 cuda_index_);
    return true;
}

std::optional<Gpu::EncodeHoldPlan> Gpu::encode_hold_plan(const std::string& stage) const {
    std::lock_guard lk(stage_claim_mu_);
    for (const auto& [key, row] : job_reservations_)
        if (row.encode_hold && row.encode_hold->stage == stage)
            return EncodeHoldPlan{row.encode_hold->plan, row.encode_hold->execution};
    return std::nullopt;
}

void Gpu::retain_encode_holds(const std::set<std::string>& live) {
    std::vector<EncodeHold> retired, swept;   // (let go after the lock)
    {
        std::lock_guard lk(stage_claim_mu_);
        retired.swap(retired_encode_holds_);
        for (auto& [key, row] : job_reservations_)
            if (row.encode_hold && !live.count(key)) {
                row.encode_hold->release_reason = "swept";
                swept.push_back(std::move(*row.encode_hold));
                row.encode_hold.reset();
            }
    }
    for (const auto& hold : swept)
        spdlog::error("[encode-hold] job={} attempt={} cuda={}: a hold outlived its job (defect: released)",
                      hold.job, hold.attempt, hold.cuda);
}

void Gpu::set_max_parallel(ParallelLimits caps) {
    std::lock_guard lk(stage_claim_mu_);
    max_parallel_ = std::move(caps);
    for (const auto& [k, v] : max_parallel_) {
        spdlog::info("[cuda:{}] max_parallel {} = {}{}", cuda_index_, to_wire(k), v,
                     v == 0 ? " (disabled on this card)" : "");
    }
}

bool Gpu::image_family_excluded(ModelFamily family) const {
    if (!family_is_image(family)) return false;
    std::lock_guard lk(stage_claim_mu_);
    const auto limit = max_parallel_.find(ParallelKey::group_of(ParallelGroup::ImageFamilies));
    if (limit == max_parallel_.end()) return false;
    std::set<ModelFamily> families{family};
    for (const auto& [key, held] : job_reservations_)
        if (family_is_image(held.work.family))
            families.insert(held.work.family);
    return families.size() > static_cast<std::size_t>(limit->second);
}

bool Gpu::drains_for_image_family(ModelFamily family) const {
    if (image_family_priority(family) <= 0) return false;
    // (a card that is given to video, to EMBED or to a training run, or that
    // is off or being defragmented, takes no job of the family whatever it is
    // cleared of: accepts_job_family)
    if (video_demanded() || embed_exclusive() || !training_owner().empty()
        || power_status() != Power::Online || defragging()) return false;
    const auto* traits = FamilyRegistry::instance().find(family);
    if (!traits) return false;
    if (max_parallel_for(ParallelKey::of(family)) == 0) return false;
    bool runs = false;
    for (const int lane : lane_indices())
        runs = runs || gpu_op_allowed(lane, traits->defining_op());
    if (!runs) return false;
    return image_family_excluded(family)
        || (image_family_demanded() == family && active_jobs(ParallelKey::of(family)) == 0);
}

int Gpu::max_parallel_for(ParallelKey key) const {
    std::lock_guard lk(stage_claim_mu_);
    auto it = max_parallel_.find(key);
    // NO ENTRY = UNCAPPED. The type inherits parallel_stages, which is what
    // makes "cap only ltx" leave bgremove free to use every lane.
    return it == max_parallel_.end() ? -1 : it->second;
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

std::size_t Gpu::resident_bytes_for(ModelSubkind kind, const std::string& label) const {
    return residency_of(device().index()).resident_bytes_for(kind, label);
}

std::size_t Gpu::policy_pinned_bytes() const {
    return residency_of(device().index()).policy_pinned_bytes();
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
    // THE ARENA'S SPAN, deliberately, and not the sealed budget the exact fit
    // tests use (whole_vram): this is the coarse per-family pixel ceiling the
    // burrow ADVERTISES, and each family's gate coefficient (bytes a pixel)
    // was fitted against this figure. Dividing a smaller base by the same
    // coefficients would lower every card's advertised ceiling by the gap
    // (1.9 GiB on a 16 GiB card) without a single plan having changed. A job
    // this lets through is still placed, or re-routed, by its exact plan.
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
    // The tagger's standing reservation is immovable too. Its weights are the
    // policy-pinned rows counted above; what is added here is the working
    // memory it holds beside them.
    std::size_t tagger_working = 0;
    if (!assume_idle) {
        std::lock_guard lk(stage_claim_mu_);
        if (tagger_execution_) tagger_working = tagger_budget_.bytes[1] + tagger_budget_.bytes[2];
    }
    const std::size_t fixed =
        pinned + tagger_working + cudnn_ws_bytes_.load(std::memory_order_acquire);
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

std::optional<Gpu::TaggerSeatRecord> Gpu::tagger_record() const {
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    return tagger_record_;
}

void Gpu::set_tagger_record(TaggerSeatRecord record) {
    // (the replaced record's last reference may free device memory: dropped after the lock)
    std::optional<TaggerSeatRecord> replaced;
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    replaced.swap(tagger_record_);
    tagger_record_ = std::move(record);
}

bool Gpu::mark_tagger_record_loaded(const std::shared_ptr<const StageResourcePlan>& plan) {
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    if (!tagger_record_ || tagger_record_->plan != plan) return false;
    tagger_record_->loaded = true;
    return true;
}

bool Gpu::tagger_sizing_failed(const std::string& source) const {
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    return !tagger_failed_sizing_.empty() && tagger_failed_sizing_ == source;
}

void Gpu::note_tagger_sizing_failed(std::string source) {
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    tagger_failed_sizing_ = std::move(source);
}

bool Gpu::tagger_decline_to_say() {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    if (tagger_decline_said_ != std::chrono::steady_clock::time_point{} &&
        now - tagger_decline_said_ < std::chrono::minutes(1))
        return false;
    tagger_decline_said_ = now;
    return true;
}

void Gpu::tagger_decline_cleared() {
    std::lock_guard<std::mutex> lk(tagger_record_mu_);
    tagger_decline_said_ = {};
}

void Gpu::release_tagger_record() noexcept {
    std::optional<TaggerSeatRecord> dropped;   // (destroyed after the lock)
    try {
        std::lock_guard<std::mutex> lk(tagger_record_mu_);
        dropped.swap(tagger_record_);
    } catch (...) {}   // (a lock error: left to the card's own destruction)
}

void Gpu::pin_policy(ModelSubkind kind, const std::string& label) {
    {
        std::lock_guard<std::mutex> lk(policy_pins_mu_);
        policy_pins_.emplace(static_cast<std::uint8_t>(kind), label);
    }
    for (const auto& row : residency_snapshot())
        if (row.kind == kind && row.label == label) pin_model(row.token, true, /*policy=*/true);
}

bool Gpu::policy_pinned(ModelSubkind kind, const std::string& label) const {
    std::lock_guard<std::mutex> lk(policy_pins_mu_);
    return policy_pins_.count({static_cast<std::uint8_t>(kind), label}) > 0;
}

void Gpu::pin_model(TenantId t, bool pinned, bool policy) {
    auto& r = residency_of(device().index());
    if (pinned) {
        // policy=true lands a POLICY pin on the slot (audit C7): the
        // tagger/upscaler/bgremover caches pin their masters permanently,
        // and taking those as stage pins left policy_pins_ = 0 — so
        // max_admissible_bytes advertised their bytes as obtainable and
        // admission overcommitted the utility cards.
        if (!(policy ? r.pin_policy_once(t) : r.pin(t, nullptr, false))) {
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
    // (a retirement destroys the model on the asking thread -- a host-preparation thread evicting to fit host RAM
    //  has never entered CUDA, and a destructor's device guard then asks the driver with no context current:
    //  "No CUDA context is current", 12-21 17:56, a streamed Qwen3's BlockPrefetcher. A context made current first
    //  when the thread has none; a thread already in CUDA is left as it is)
    attach_cuda_thread_or_say(device().index(), "a retirement");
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
        if (!survivor) {
            if (auto* a = arena(); a != nullptr) {
                if (a->evict_tenant_exact(tenant, *ident)) {
                    // Retirement empties the slot but does not vacate its
                    // physical span. Reap now, while its owner is known gone:
                    // otherwise planning sees charged bytes without any live
                    // residency row to price and never reaches a claim that
                    // could reclaim them. The reap preserves CUDA vacate fences.
                    (void)a->reap_free_slots();
                } else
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
        }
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

void Gpu::go_offline(std::string reason, bool announce, bool restart) {
    if (restart) GpuRecovery::request(cuda_index_);
    // Quiet exclusions can originate in storage destructors under other
    // ownership locks. They only remove capacity and must not wait behind an
    // announced transition which is taking a queue snapshot.
    std::unique_lock lifecycle(lifecycle_mu_, std::defer_lock);
    if (announce) lifecycle.lock();
    Power prev;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        prev = power_.exchange(Power::Offline, std::memory_order_acq_rel);
        // First reason wins: only the transition INTO Offline records the root
        // cause. A later/concurrent go_offline (prev already Offline) is a
        // cascade — overwriting offline_reason_ here would lose the meaningful
        // original. error_count_/last_error_at_ still track every call.
        if (prev != Power::Offline) {
            offline_reason_ = std::move(reason);
            offline_announced_ = announce;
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
    if (prev != Power::Offline && announce) announce_offline_();
}

void Gpu::announce_offline_() {
    auto* bus = bus_.load(std::memory_order_acquire);
    if (!bus) return;
    const std::string why = offline_reason();
    for (int lane : lane_indices_) {
        GpuOffline event{lane, why, {}};
        for (const auto& job : WorkQueue::instance().jobs_on_execution_lane(lane))
            event.affected.emplace_back(job);
        bus->publish(event);
    }
}

std::int64_t Gpu::go_offline_for_pulse_(std::string reason) {
    std::lock_guard lifecycle(lifecycle_mu_);
    bool announce = false;
    std::int64_t errors = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        const auto prev = power_.exchange(Power::Offline, std::memory_order_acq_rel);
        // (first reason wins, as in go_offline)
        if (prev != Power::Offline) offline_reason_ = std::move(reason);
        announce = prev != Power::Offline || !offline_announced_;
        offline_announced_ = true;
        last_error_at_ = std::chrono::steady_clock::now();
        errors = error_count_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }
    if (announce) announce_offline_();
    return errors;
}

void Gpu::mark_runner_unavailable(std::string reason) {
    GpuRecovery::request(cuda_index_);
    {
        std::lock_guard lock(state_mu_);
        runner_unavailable_ = true;
    }
    recovery_probe_stop_.store(true, std::memory_order_release);
    go_offline(std::move(reason), /*announce=*/true, /*restart=*/false);   // (asked for above, before the flag)
}

void Gpu::go_online() {
    std::lock_guard lifecycle(lifecycle_mu_);
    // AN ABANDONED (OR STILL-DYING) ARENA IS STILL CARVED: FbCudaAllocator::
    // arena() returns it and has_residency() answers true, but every allocate
    // on it throws the dead-device text. Online with it is a blackhole — each
    // job placed here bounces once and the scheduler re-picks the idle card.
    // poisoned_bytes()>0 covers the 120 s quiesce BEFORE abandon lands, when
    // a passing 16 MiB probe would otherwise flap the card Online mid-death.
    // Nothing recovers an abandoned carve in-process, so the card stays
    // Offline until restart (round-9 audit).
    if (const auto* a = arena(); a != nullptr && (a->abandoned() || a->failed_completion())) {
        std::string why;
        { std::lock_guard<std::mutex> lk(state_mu_); why = offline_reason_; }
        spdlog::error("[cuda:{}] go_online REFUSED: the VMM arena is {} (context "
                      "death: {}); the card stays Offline until foxburrowd restarts",
                      cuda_index_, a->abandoned() ? "abandoned" : "poisoned", why);
        return;
    }
    Power prev;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (runner_unavailable_) {
            spdlog::error("[cuda:{}] go_online refused: an execution thread exited; restart required",
                          cuda_index_);
            return;
        }
        prev = power_.exchange(Power::Online, std::memory_order_acq_rel);
        offline_reason_.clear();
        offline_announced_ = false;
    }
    // The fence quarantine for this card is lifted here and ONLY here: a
    // context seen dying latches the guard's per-device poison, and the
    // recovery probe that brought us back Online is the one proof the new
    // context is healthy. Without this a recovered card parked one event per
    // module release for the process life (round-7/8 audits).
    foxburrow::unpoison_device(cuda_index());
    if (auto* bus = bus_.load(std::memory_order_acquire); prev != Power::Online && bus) {
        for (int lane : lane_indices_) bus->publish(GpuOnline{lane});
    }
}

bool Gpu::record_execution_failure(const Failure& failure) {
    if (card_effect(failure.reason) != CardEffect::CountExecutionFailure) return false;
    if (execution_failures_.fetch_add(1) + 1 < GpuRecovery::execution_failures.load())
        return false;
    go_offline("repeated GPU execution failure: " + failure.message, /*announce=*/false, /*restart=*/true);
    return true;
}

void Gpu::record_error() {
    error_count_.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> lk(state_mu_);
    last_error_at_ = std::chrono::steady_clock::now();
}

// Active-model / current-op / busy / pending_work moved to Lane (lane.cpp):
// they describe the scheduler slot, not the silicon.

void Gpu::set_throttling(bool throttling, int temperature_c, std::string reason, bool serious) {
    temperature_c_.store(temperature_c, std::memory_order_release);
    const bool prev = throttled_.exchange(throttling, std::memory_order_acq_rel);
    // Announced when the card starts or stops throttling, and also when, still throttling, it begins or ceases
    // to have a reason other than the routine ones: a card at its power cap that then starts to slow down for
    // heat is a different thing, and whoever reads this must hear of it. (Not at every change of the reasons:
    // the routine ones, the power cap and the board's own limit, come and go by the second.)
    const bool was_serious = throttle_serious_;
    throttle_serious_ = throttling && serious;
    if (prev != throttling || was_serious != throttle_serious_) {
        spdlog::info("[cuda:{}] {} @ {}°C{}", cuda_index_,
                     throttling ? "THROTTLING" : "throttle cleared",
                     temperature_c,
                     throttling && !reason.empty() ? " [" + reason + "]" : "");
        if (auto* bus = bus_.load(std::memory_order_acquire)) {
            // Lane-keyed like the other GPU events (the bot's gpu_index is a
            // scheduler slot), but the condition is the card's, so every lane
            // on it reports throttling.
            for (int lane : lane_indices_) {
                bus->publish(GpuThrottle{lane, temperature_c, throttling, reason});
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
        // Two reasons newer drivers report (nvml.h of CUDA 13.4, driver 615: nvmlClocksEventReasonBoardLimit
        // and ...Reliability). By value: the fleet builds against headers that do not all have them yet.
        { 0x0000000000000200ULL,                        "board_limit"    },
        { 0x0000000000000400ULL,                        "reliability"    },
    };
    std::string out;
    unsigned long long named = 0;
    for (const auto& r : kReasons) {
        named |= r.bit;
        if (bits & r.bit) { if (!out.empty()) out += ","; out += r.name; }
    }
    // A bit with no name here (a driver newer than this list) is said by its value, never as "unknown":
    // which bit it is is the one thing worth knowing about it.
    if (const unsigned long long rest = bits & ~named; rest != 0) {
        if (!out.empty()) out += ",";
        out += fmt::format("0x{:x}", rest);
    }
    return out;
}

}  // namespace

void Gpu::start_recovery_probe(int probe_interval_s) {
    {
        std::lock_guard lock(state_mu_);
        if (runner_unavailable_) return;
    }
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
    GpuRecovery::arm_probe(idx, interval);
    recovery_probe_thread_ = std::thread([this, idx, interval]{
      struct ProbeDeadline {
          int device;
          ~ProbeDeadline() { GpuRecovery::disarm_probe(device); }
      } deadline{idx};
      try {
        spdlog::info("[cuda:{}] recovery probe: started (interval={}s)",
                     idx, interval);
        int failures = 0;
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
            // A poisoned arena cannot be revived by an allocation-only probe.
            // Request fresh process-owned CUDA state instead.
            if (const auto* a = arena(); a != nullptr && (a->abandoned() || a->failed_completion())) {
                GpuRecovery::request(idx);
                recovery_probe_running_.store(false, std::memory_order_release);
                spdlog::error("[cuda:{}] recovery probe: arena {} — exiting; card "
                              "requests supervised context rebuild",
                              idx, a->abandoned() ? "abandoned" : "poisoned");
                return;
            }
            // Probe only the offline card. A process-wide cache flush would
            // synchronize and evict allocator caches serving healthy siblings.
            // Both allocation and release must succeed before declaring recovery.
            void* p = nullptr;
            cudaError_t err = cudaSuccess;
            {
                c10::cuda::CUDAGuard g(static_cast<int8_t>(idx));
                err = cudaMalloc(&p, 16ULL * 1024 * 1024);
                if (err == cudaSuccess && p) err = cudaFree(p);
            }
            if (err == cudaSuccess) {
                spdlog::warn("[cuda:{}] recovery probe: 16 MiB alloc/free passed — "
                             "bringing GPU back ONLINE",
                             idx);
                go_online();
                if (power_status() != Power::Online) GpuRecovery::request(idx);
                recovery_probe_running_.store(false, std::memory_order_release);
                return;
            }
            if (++failures >= GpuRecovery::probe_attempts.load()) {
                GpuRecovery::request(idx);
                break;
            }
            spdlog::info("[cuda:{}] recovery probe: 16 MiB alloc/free failed ({}); "
                         "retrying in {}s",
                         idx, cudaGetErrorString(err), interval);
        }
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::info("[cuda:{}] recovery probe: stopped; rebuild_requested={}",
                     idx, GpuRecovery::requested());
      } catch (const std::exception& e) {
        // A probe failure (e.g. CUDAGuard/emptyCache throwing, or a Boost
        // system_error) must NEVER escape the thread body — an uncaught
        // exception here would call std::terminate. Escalate through the
        // bounded shutdown watcher instead.
        recovery_probe_running_.store(false, std::memory_order_release);
        GpuRecovery::request(idx);
        spdlog::error("[cuda:{}] recovery probe: aborted by exception ({}); "
                      "probe stopped", idx, e.what());
      } catch (...) {
        recovery_probe_running_.store(false, std::memory_order_release);
        GpuRecovery::request(idx);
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

// ---------------------------------------------------------------------------
// THE CARD'S PULSE (see gpu.hpp, start_pulse).
// ---------------------------------------------------------------------------
namespace {
// Between two beats.
constexpr auto kPulseInterval = std::chrono::seconds(5);
// Beats that came back with an error, in a row, before the card is taken to
// have stopped answering. Half a minute of nothing but errors: a launch that
// fails once under driver starvation is not that (cudaErrorUnknown, the reason
// CudaTransient), and the card serves right through it.
constexpr int kPulseBadBeats = 6;
// Beats answered without error, in a row, before a card the pulse took offline
// is brought back.
constexpr int kPulseGoodBeats = 3;

std::int64_t pulse_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

void Gpu::start_pulse(int hang_seconds) {
    if (hang_seconds <= 0 || pulse_) return;
    pulse_hang_ms_ = 1000LL * hang_seconds;
    pulse_ = std::make_shared<PulseState>();
    const int device = cuda_index_;
    // Detached, and holding nothing of this object: a beat on a dead card
    // never returns, and a thread that may never return cannot be joined.
    std::thread([state = pulse_, device] {
        try {
            // Its own stream and its own few bytes, made once and kept for the
            // life of the process: neither is ever seen by the arena, which
            // records the streams that used ITS blocks, and neither is destroyed.
            cudaStream_t stream = nullptr;
            void* bytes = nullptr;
            // (the setup is the first beat: a card dead before it is watched
            // never returns from it either)
            state->beat_started_ms.store(pulse_now_ms(), std::memory_order_release);
            cudaError_t error = cudaSetDevice(device);
            // THE GREATEST PRIORITY. A busy card is not a dead one: an LTX decode on the
            // 5080 kept its launch queue full for 84 s, and a beat on an ordinary stream
            // shared a hardware queue with it and waited behind that backlog for 31 s,
            // so the card was taken offline mid-job (glucose, 2026-12-15). A beat on the
            // highest-priority stream is dispatched ahead of pending lower-priority work.
            // (Dispatch order only: a stall in the driver itself, a context-wide free or
            // map for one, can still hold a beat back.)
            int least_priority = 0, greatest_priority = 0;
            if (error == cudaSuccess) error = cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
            if (error == cudaSuccess)
                error = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_priority);
            if (error == cudaSuccess) error = cudaMalloc(&bytes, 4096);
            state->beat_started_ms.store(0, std::memory_order_release);
            if (error != cudaSuccess) {
                spdlog::warn("[cuda:{}] pulse: could not be set up ({}); this card is not watched for hangs",
                             device, cudaGetErrorString(error));
                return;
            }
            spdlog::info("[cuda:{}] pulse: started", device);
            while (!state->stop.load(std::memory_order_acquire)) {
                state->beat_started_ms.store(pulse_now_ms(), std::memory_order_release);
                error = cudaMemsetAsync(bytes, 0, 64, stream);
                if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
                state->beat_started_ms.store(0, std::memory_order_release);
                if (error == cudaSuccess) {
                    state->bad_beats.store(0, std::memory_order_release);
                    state->good_beats.fetch_add(1, std::memory_order_acq_rel);
                } else {
                    state->last_error.store(static_cast<int>(error), std::memory_order_release);
                    state->good_beats.store(0, std::memory_order_release);
                    state->bad_beats.fetch_add(1, std::memory_order_acq_rel);
                }
                const auto next = std::chrono::steady_clock::now() + kPulseInterval;
                while (!state->stop.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < next)
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
        } catch (...) {
            // (nothing above throws but the logger; a pulse must never end the process)
        }
    }).detach();
}

void Gpu::stop_pulse() {
    if (pulse_) pulse_->stop.store(true, std::memory_order_release);
}

void Gpu::check_pulse() {
    if (!pulse_ || pulse_->stop.load(std::memory_order_acquire)) return;
    const auto now = pulse_now_ms();
    // A process that was itself not running (stopped, under a debugger, the
    // host swapping) finds every beat "silent" on its way back. A card counts
    // as silent only once two of this thread's own checks, a second apart and
    // with no gap between them, have both found it so.
    if (now - pulse_last_check_ms_ > 2000) {
        // (said when it costs a card its count: a watch thread that is always
        // this slow would never find a hang)
        if (pulse_dead_since_ms_)
            spdlog::warn("[cuda:{}] pulse: {} ms between two checks; the card's silence is counted afresh",
                         cuda_index_, now - pulse_last_check_ms_);
        pulse_dead_since_ms_ = 0;
    }
    pulse_last_check_ms_ = now;
    const auto started = pulse_->beat_started_ms.load(std::memory_order_acquire);
    const auto silent_ms = started > 0 ? now - started : 0;
    const bool silent = silent_ms >= pulse_hang_ms_;
    const int bad = pulse_->bad_beats.load(std::memory_order_acquire);
    const bool failing = bad >= kPulseBadBeats;
    if (!silent && !failing) {
        pulse_dead_since_ms_ = 0;
        if (pulse_lost_reason_.empty() || pulse_acting_.load(std::memory_order_acquire)) return;
        if (pulse_->good_beats.load(std::memory_order_acquire) < kPulseGoodBeats) return;
        // Answering again. Brought back only if nothing else has found fault
        // with it since: still offline for the pulse's reason, and not one
        // error counted after the pulse's own (a fault reported while it was
        // offline keeps the first reason, the pulse's, and would be lost).
        const auto errors = pulse_offline_errors_.load(std::memory_order_acquire);
        if (power_status() == Power::Offline && offline_reason() == pulse_lost_reason_
            && errors >= 0 && error_count() == errors) {
            spdlog::warn("[cuda:{}] pulse: the card answers again ({} beats in a row); bringing it back ONLINE",
                         cuda_index_, kPulseGoodBeats);
            pulse_act_([this] { go_online(); });
        }
        pulse_lost_reason_.clear();
        return;
    }
    if (!pulse_dead_since_ms_) pulse_dead_since_ms_ = now;
    if (now - pulse_dead_since_ms_ < 1000) return;
    if (pulse_acting_.load(std::memory_order_acquire)) return;
    // (taken offline by the pulse already, and still offline: nothing more.
    // One that something else has brought back while it is still silent is
    // taken offline again.)
    if (!pulse_lost_reason_.empty() && power_status() != Power::Online) return;
    pulse_lost_reason_ = silent
        ? fmt::format("card stopped answering: no reply to a pulse for {} s", silent_ms / 1000)
        : fmt::format("card stopped answering: {} pulses in a row failed (cuda error {})",
                      bad, pulse_->last_error.load(std::memory_order_acquire));
    pulse_->good_beats.store(0, std::memory_order_release);
    pulse_offline_errors_.store(-1, std::memory_order_release);
    spdlog::error("[cuda:{}] {}; taking the card OFFLINE (its work is given back to the bot; "
                  "the burrow's other cards go on)", cuda_index_, pulse_lost_reason_);
    pulse_act_([this, reason = pulse_lost_reason_] {
        // The card's events are parked from here, not destroyed (go_online
        // lifts this).
        foxburrow::poison_device(cuda_index_);
        // A card already offline quietly, for a reason of its own, keeps its
        // reason, but the bot was never told: it is told now, so that the work
        // on the card is given back and not left to the stall watchdog.
        pulse_offline_errors_.store(go_offline_for_pulse_(reason), std::memory_order_release);
    });
}

// What check_pulse decides is done here, on a thread of its own: taking a
// card offline tells the bot and cancels the card's jobs, which lets go of
// tensors that live on the card, and on a card that has stopped answering
// that may never return. The watch thread, which also hears SIGTERM and keeps
// the recovery deadline, must not be the one stuck there.
void Gpu::pulse_act_(std::function<void()> action) {
    pulse_acting_.store(true, std::memory_order_release);
    try {
        std::thread([this, action = std::move(action)] {
            try {
                action();
            } catch (const std::exception& error) {
                try { spdlog::error("[cuda:{}] pulse: {}", cuda_index_, error.what()); } catch (...) {}
            } catch (...) {
            }
            pulse_acting_.store(false, std::memory_order_release);
        }).detach();
    } catch (const std::exception& error) {
        pulse_acting_.store(false, std::memory_order_release);
        spdlog::error("[cuda:{}] pulse: no thread to act on ({}); tried again at the next check",
                      cuda_index_, error.what());
        pulse_lost_reason_.clear();
    }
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
            // The reasons that matter: every one but the two that are a card working within what it was
            // given, its software power cap and the board's own limit (0x200, see decode_throttle_reasons).
            // Heat, a hardware slowdown, the power brake, and any reason this build has no name for.
            constexpr unsigned long long kRoutineThrottle =
                nvmlClocksThrottleReasonSwPowerCap | 0x0000000000000200ULL;
            const bool serious_throttle = (real & ~kRoutineThrottle) != 0;
            set_throttling(throttling, static_cast<int>(temp),
                           throttling ? decode_throttle_reasons(real)
                                      : std::string{},
                           serious_throttle);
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
            // Driver memory is telemetry only. Runtime allocation and eviction
            // use owned physical charges; sampling cannot resize their budget.
            nvmlMemory_t memory{};
            if (nvmlDeviceGetMemoryInfo(dev, &memory) == NVML_SUCCESS) {
                if (const auto* arena = fb::FbCudaAllocator::instance().arena(cuda_index_)) {
                    const auto state = arena->space_stats();
                    spdlog::debug("[cuda:{}] memory telemetry: driver used={} MiB free={} MiB; "
                                  "VMM physical={} MiB external claimed={} MiB failed release={} MiB",
                                  cuda_index_, memory.used >> 20, memory.free >> 20,
                                  state.physical >> 20, state.external >> 20,
                                  state.failed_release >> 20);
                }
            }
            // The fast pass: an energy sample every 100 ms between the slow
            // thermal passes above.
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
