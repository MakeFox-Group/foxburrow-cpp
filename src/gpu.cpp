#include "foxburrow/gpu.hpp"

#include "foxburrow/content_key.hpp"   // complete ContentKey for tokens_for/warm_bytes
#include "foxburrow/model.hpp"          // to_string(ModelSubkind) for key_matches_entry
#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpu_ledger.hpp"
#include "foxburrow/gpus.hpp"      // Gpus::instance() for reserve_stage_run

#include <cuda_runtime.h>
#include <nvml.h>
#include "foxburrow/runtime_tuning.hpp"
#include <filesystem>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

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

bool Gpu::has_ledger() const {
    return ledger() != nullptr;
}

std::size_t Gpu::available_bytes() const {
    auto* reg = ledger();
    return reg ? reg->available_bytes() : SIZE_MAX;
}

std::size_t Gpu::cached_available_bytes() const {
    auto* reg = ledger();
    return reg ? reg->cached_available_bytes() : SIZE_MAX;
}

std::size_t Gpu::budget_bytes() const {
    auto* reg = ledger();
    return reg ? reg->budget_bytes() : 0;
}

std::vector<ledger::EntrySnapshot> Gpu::residency_snapshot() const {
    auto* reg = ledger();
    return reg ? reg->snapshot() : std::vector<ledger::EntrySnapshot>{};
}

std::size_t Gpu::evict_for(std::size_t bytes_needed,
                           const std::unordered_set<ledger::Token>& hard_active,
                           const std::unordered_set<ledger::Token>& soft_active,
                           bool allow_soft) {
    auto* reg = ledger();
    return reg ? reg->reserve_for(bytes_needed, hard_active, soft_active, allow_soft) : 0;
}

std::size_t Gpu::recover_one_oom(const std::unordered_set<ledger::Token>& active) {
    auto* reg = ledger();
    return reg ? reg->recover_one_oom(active) : 0;
}

bool Gpu::has_evictable(const std::unordered_set<ledger::Token>& active) const {
    auto* reg = ledger();
    return reg && reg->has_evictable(active);
}

std::size_t Gpu::hard_teardown(const std::unordered_set<ledger::Token>& active) {
    auto* reg = ledger();
    return reg ? reg->hard_teardown(active) : 0;
}

std::size_t Gpu::retire_tenant(const std::string& tenant) {
    auto* reg = ledger();
    if (reg == nullptr || tenant.empty()) return 0;
    std::size_t n = 0;
    // The slot tenant is "<checkpoint>.<component>"; ledger entries may carry
    // either that or the bare checkpoint, so retire when either names the other.
    for (const auto& e : reg->snapshot()) {
        if (e.label.empty()) continue;
        if (e.label == tenant
            || tenant.rfind(e.label + ".", 0) == 0
            || e.label.rfind(tenant + ".", 0) == 0) {
            reg->forget(e.token);
            ++n;
        }
    }
    return n;
}

void Gpu::log_breakdown(std::string_view label) {
    if (auto* reg = ledger())
        reg->log_vram_breakdown(std::string(label));
}

int Gpu::inflight_stages() const {
    auto* reg = ledger();
    return reg ? reg->inflight() : 0;
}

std::int64_t Gpu::contended_ms() const {
    auto* reg = ledger();
    return reg ? reg->contended_ms() : 0;
}

int Gpu::foreign_aux_inflight() const {
    auto* reg = ledger();
    return reg ? reg->foreign_aux_inflight() : 0;
}

Gpu::ForeignScope::ForeignScope(Gpu& g) {
    if (auto* reg = g.ledger())
        inner_ = std::make_shared<GpuLedger::ForeignAuxScope>(reg);
}

Gpu::ForeignScope::~ForeignScope() = default;

std::shared_mutex& Gpu::quiesce_mu() {
    if (auto* reg = ledger()) return reg->frag_quiesce_mu();
    static std::shared_mutex s_dummy;   // ledger-less card: nothing to quiesce
    return s_dummy;
}

ledger::EvictionEstimate Gpu::estimate_eviction(
    std::size_t bytes_needed,
    const std::unordered_set<ledger::Token>& hard_active,
    const std::unordered_set<ledger::Token>& soft_active) const {
    auto* reg = ledger();
    return reg ? reg->estimate_eviction(bytes_needed, hard_active, soft_active)
               : ledger::EvictionEstimate{};
}

ledger::Token Gpu::register_model(ledger::Entry e) {
    auto* reg = ledger();
    return reg ? reg->register_entry(std::move(e)) : ledger::kInvalidToken;
}

void Gpu::forget_model(ledger::Token t) {
    if (auto* reg = ledger()) reg->forget(t);
}

void Gpu::reserve_pinned_workspace(std::size_t bytes) {
    if (auto* reg = ledger()) reg->reserve_pinned_workspace(bytes);
}

std::size_t Gpu::pinned_workspace_bytes() const {
    auto* reg = ledger();
    return reg ? reg->pinned_workspace_bytes() : 0;
}

// The card's ledger, created on first use. One per Gpu, and Gpus builds one Gpu
// per PHYSICAL cuda_index, so "one ledger per card shared by all of its split
// lanes" is now a property of the object graph instead of an invariant a global
// table had to maintain. That is the 3c2c103 split-brain fix made structural.
GpuLedger* Gpu::ledger() const {
    if (cuda_index_ < 0) return nullptr;
    std::call_once(ledger_once_, [this] {
        ledger_ = std::make_shared<GpuLedger>(device());
    });
    return ledger_.get();
}

std::shared_ptr<GpuLedger> Gpu::ledger_handle() const {
    (void)ledger();          // force creation, then hand out the owner
    return ledger_;
}

VRAMReservation reserve_stage_run(torch::Device dev, const char* family,
                                  const char* stage, std::size_t need,
                                  const std::unordered_set<ledger::Token>& keep,
                                  std::size_t churn_floor)
{
    if (need == 0) return {};
    Gpu& card = Gpus::instance().card(dev.index());
    if (!card.has_ledger()) return {};

    // Target need + churn floor so the forward runs with caching headroom
    // (prevents near-ceiling syscall thrash). Evict only the SHORTFALL:
    // evict_for(n) evicts n UNCONDITIONALLY with no free-room check, so passing
    // the full target cleared resident weights every stage even on a roomy card.
    const std::size_t target = need + churn_floor;
    const std::size_t avail0 = card.available_bytes();
    const std::size_t freed  = (target > avail0) ? card.evict_for(target - avail0, keep) : 0;

    // The reserved-but-free caching pool bloats toward the whole card across
    // stages and FRAGMENTS, so a fresh contiguous alloc faults against a "full"
    // driver even though available_bytes() credits that pool (the enhance/hires
    // "OOM on a roomy card": reserved 11.5 GB / live 5.7 GB / driver-free
    // 157 MiB). Hand back fully-free segments only -- safe and non-evicting.
    card.reclaim_pool_if_tight(need);

    // The hard requirement is the activation ALONE. The floor is a best-effort
    // margin, not a gate: rejecting a tight-but-fittable job would be worse than
    // running with a slightly smaller cache. Only a genuine won't-fit throws.
    const std::size_t avail = card.available_bytes();
    if (avail < need)
        // Report what ACTUALLY happened, not what was attempted: how much the
        // eviction ladder really released and what is available now.
        // (reserve_for logs the per-victim breakdown, including any victim that
        // DECLINED because a live holder still references it.)
        throw std::runtime_error(
            std::string("CUDA out of memory: ") + family + " " + stage
            + " working set (" + std::to_string(need >> 20) + " MiB) does not fit on "
            + dev.str() + ": eviction freed " + std::to_string(freed >> 20)
            + " MiB, only " + std::to_string(avail >> 20) + " MiB available");

    return card.pin_hold(keep);   // pins only; byte accounting is evict_for's
}

VRAMReservation reserve_for_stage(Gpu& card, const char* family,
                                  const std::string& keep_summary,
                                  std::size_t activation_bytes,
                                  const std::vector<StageComponent>& comps) {
    if (!card.has_ledger()) return {};

    // cuDNN workspace allowance — the same 256 MiB constant the SDXL path uses.
    // It was duplicated as a file-local kCudnnWs in each family; a divergence
    // here would silently under-reserve for one family only.
    constexpr std::size_t kCudnnWs = 256ULL * 1024 * 1024;

    std::unordered_set<ledger::Token> hard_active;
    std::unordered_set<ledger::Token> soft_active;
    std::size_t unloaded_keep_bytes = 0;
    for (const auto& c : comps) {
        if (c.in_keep && !c.resident) unloaded_keep_bytes += c.expected_bytes;
        if (c.token == ledger::kInvalidToken) continue;
        if (c.in_keep) hard_active.insert(c.token);
        else           soft_active.insert(c.token);
    }

    const std::size_t hold = activation_bytes + kCudnnWs;
    const std::size_t room = hold + unloaded_keep_bytes;
    spdlog::info("[{}] ensure_vram ({}, ledger): keep={{{}}} hold={:.0f} MiB "
                 "[act={:.0f}+cudnn=256] room={:.0f} MiB [+unloaded-keep={:.0f}] "
                 "available={:.0f} MiB",
                 card.device().str(), family, keep_summary,
                 hold / (1024.0 * 1024.0),
                 activation_bytes / (1024.0 * 1024.0),
                 room / (1024.0 * 1024.0),
                 unloaded_keep_bytes / (1024.0 * 1024.0),
                 card.available_bytes() / (1024.0 * 1024.0));

    // Pin the hard set for the whole forward, not just across admission.
    const std::vector<ledger::Token> stage_pins(hard_active.begin(), hard_active.end());
    return card.reserve(room, hold, hard_active, soft_active, stage_pins);
}

void Gpu::set_ceiling(std::size_t offpool_bytes, std::size_t safety_bytes) {
    if (auto* reg = ledger()) reg->set_ceiling(offpool_bytes, safety_bytes);
}

void Gpu::set_fence_floor(std::size_t bytes) {
    if (auto* reg = ledger()) reg->set_fence_floor(bytes);
}

// Match declared keys against what is resident, BY PAYLOAD.
//
// Entry::payload is the §7.6.2 content identity — the raw payload for
// ComponentModel (deliberately not its dtype-qualified ContentKey hash), and
// key().hash for the VAE/upscaler/bgremover/VLM masters. A ContentKey whose
// hash is invalid (a component whose payload has never been computed, e.g. a
// checkpoint this daemon has not loaded yet) matches nothing, which is correct:
// it cannot be resident if we have never read it.
std::vector<ledger::Token> Gpu::tokens_for(const std::vector<ContentKey>& keys) const {
    std::vector<ledger::Token> out;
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
bool Gpu::key_matches_entry(const ContentKey& k, const ledger::EntrySnapshot& e) noexcept {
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

std::unordered_set<ledger::Token> Gpu::pinned_model_tokens() const {
    auto* reg = ledger();
    return reg ? reg->pinned_tokens() : std::unordered_set<ledger::Token>{};
}

bool Gpu::model_resident(ledger::Token t) const {
    auto* reg = ledger();
    return reg && reg->is_resident(t);
}

bool Gpu::model_pinned(ledger::Token t) const {
    auto* reg = ledger();
    return reg && reg->is_pinned(t);
}

bool Gpu::commit_job(const std::string& job, std::size_t bytes,
                     const std::string& family, const std::string& model) {
    if (job.empty()) return false;
    std::lock_guard lk(commit_mu_);
    // ASSIGN, never accumulate. A job that is re-admitted (requeue after an OOM,
    // or a mobile stage bringing it back to this card) would otherwise stack a
    // second full commitment on top of its first and permanently shrink the
    // card's admissible budget for the life of the process.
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

std::size_t Gpu::committed_bytes(std::string_view except_job) const {
    std::lock_guard lk(commit_mu_);
    std::size_t n = 0;
    for (const auto& [id, c] : commits_)
        if (id != except_job) n += c.bytes;
    return n;
}

bool Gpu::set_model_bytes(ledger::Token t, std::size_t bytes) {
    auto* reg = ledger();
    return reg && reg->set_bytes(t, bytes);
}

std::uint64_t Gpu::residency_store_id() const {
    auto* reg = ledger();
    return reg ? reg->store_id() : 0;
}

std::size_t Gpu::reclaimable_bytes() const {
    auto* reg = ledger();
    return reg ? reg->reclaimable_bytes() : 0;
}

std::size_t Gpu::reserved_bytes() const {
    auto* reg = ledger();
    return reg ? reg->reserved_bytes() : 0;
}

std::size_t Gpu::offpool_bytes() const {
    auto* reg = ledger();
    return reg ? reg->offpool_bytes() : 0;
}

std::size_t Gpu::card_total_bytes() const {
    auto* reg = ledger();
    return reg ? reg->card_total_bytes() : 0;
}

double Gpu::fence_fraction() const {
    auto* reg = ledger();
    return reg ? reg->fence_fraction() : 0.0;
}

std::int64_t Gpu::fence_set_unix_s() const {
    auto* reg = ledger();
    return reg ? reg->fence_set_unix_s() : 0;
}

std::size_t Gpu::resident_bytes() const {
    auto* reg = ledger();
    return reg ? reg->bytes_resident() : 0;
}

std::size_t Gpu::resident_bytes_for(const std::string& family,
                                    const std::string& label) const {
    auto* reg = ledger();
    return reg ? reg->resident_bytes_for(family, label) : 0;
}

std::size_t Gpu::ledger_free_vram() const {
    auto* reg = ledger();
    return reg ? reg->free_vram() : 0;
}

std::size_t Gpu::ledger_total_vram() const {
    auto* reg = ledger();
    return reg ? reg->total_vram() : 0;
}

StagePeakMeter* Gpu::peaks() {
    auto* reg = ledger();
    return reg ? &reg->peaks() : nullptr;
}

void Gpu::reclaim_pool_if_tight(std::size_t need) {
    if (auto* reg = ledger()) reg->reclaim_pool_if_tight(need);
}

void Gpu::touch_model(ledger::Token t) {
    if (auto* reg = ledger()) reg->touch(t);
}

void Gpu::pin_model(ledger::Token t, bool pinned) {
    if (auto* reg = ledger()) reg->pin(t, pinned);
}

std::size_t Gpu::unload_model(ledger::Token t) {
    auto* reg = ledger();
    return reg ? reg->unload(t) : 0;
}

Gpu::Hold Gpu::pin_hold(const std::unordered_set<ledger::Token>& tokens) {
    auto* reg = ledger();
    if (!reg) return Hold{};
    Hold hold(reg, 0);
    // Reserve FIRST so hold_pin() cannot allocate, hence cannot throw. Then each
    // successful pin is recorded unconditionally, and ~Hold releases exactly the
    // recorded set if anything below throws.
    //
    // This replaces a catch that unpinned every token in `tokens`. That was a
    // double-release: unwinding also destroys `hold`, whose release() unpins
    // everything it had already recorded — and pin() is a REFERENCE COUNT (see
    // GpuLedger::pin), not the idempotent boolean the old comment assumed, so the
    // second decrement drops a pin some other holder still owns, exposing a
    // component mid-forward to eviction. It also unpinned tokens whose
    // pin(t,true) had never run.
    hold.reserve_pins(tokens.size());
    for (auto t : tokens) { reg->pin(t, true); hold.hold_pin(t); }
    return hold;
}

Gpu::Hold Gpu::reserve_aux(std::size_t bytes,
                           const std::unordered_set<ledger::Token>& keep) {
    auto* reg = ledger();
    return reg ? reg->reserve_aux(bytes, keep) : Hold{};
}

Gpu::Hold Gpu::reserve(
    std::size_t room_needed, std::size_t transient_bytes,
    const std::unordered_set<ledger::Token>& keep_hard,
    const std::unordered_set<ledger::Token>& keep_soft,
    const std::vector<ledger::Token>& stage_pins)
{
    // last_resort=true => never Rejected/Deferred, so the Hold is always the
    // answer. Callers that need the reroute vocabulary use try_reserve.
    return try_reserve(room_needed, transient_bytes, keep_hard, keep_soft,
                       stage_pins, /*unloaded_keep_bytes=*/0,
                       /*last_resort=*/true, /*defer_count=*/0).reservation;
}

AdmissionResult Gpu::try_reserve(
    std::size_t room_needed, std::size_t transient_bytes,
    const std::unordered_set<ledger::Token>& keep_hard,
    const std::unordered_set<ledger::Token>& keep_soft,
    const std::vector<ledger::Token>& stage_pins,
    std::size_t unloaded_keep_bytes, bool last_resort, unsigned defer_count)
{
    auto* reg = ledger();
    if (!reg) return {};   // no ledger on this device (CPU) — admit trivially
    return reg->admit_activation_pinned(room_needed, transient_bytes,
                                        keep_hard, keep_soft, stage_pins,
                                        unloaded_keep_bytes, last_resort,
                                        defer_count);
}

std::size_t Gpu::resident_model_bytes() const {
    auto* reg = ledger();
    return reg ? reg->bytes_resident() : 0;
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
    Power prev = power_.exchange(Power::Online, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        offline_reason_.clear();
    }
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
        while (!nvml_stop_.load(std::memory_order_acquire)) {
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
            for (int i = 0; i < 50 && !nvml_stop_.load(std::memory_order_acquire); ++i) {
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
