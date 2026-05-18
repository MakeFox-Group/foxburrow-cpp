#include "foxburrow/vram_registry.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace foxburrow {

namespace {

// Per-device global registry table. Caches look up the registry for a device
// when they need to register a freshly-loaded item (or evict via the hook).
// The Dispatcher installs the table at Worker construction; cross-thread
// callers (HTTP threads doing image_ops::run_*) read it.
std::shared_mutex                          g_registry_table_mu;
std::unordered_map<int, VRAMRegistry*>     g_registry_table;  // keyed by device.index()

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

double score_entry(const VRAMRegistry::Entry& e,
                   std::uint64_t access_count,
                   std::chrono::steady_clock::time_point now)
{
    return recency_factor(e.last_used, now)
         * frequency_factor(access_count)
         * reload_cost_factor(e.bytes);
}

}  // namespace

// ---------------------------------------------------------------------------
// VRAMRegistry
// ---------------------------------------------------------------------------

VRAMRegistry::VRAMRegistry(torch::Device device)
    : device_(device), peaks_(device) {}

VRAMRegistry::Token VRAMRegistry::register_entry(Entry e) {
    const auto now = std::chrono::steady_clock::now();
    if (e.loaded_at.time_since_epoch().count() == 0) e.loaded_at = now;
    if (e.last_used.time_since_epoch().count() == 0) e.last_used = now;
    // The act of loading IS the first access — without this seed, brand-new
    // entries have access_count=0 → frequency_factor = log1p(0) = 0 → score
    // collapses to 0, making them immediately top-of-evict-list.
    if (e.access_count == 0) e.access_count = 1;

    Token tok = next_token_.fetch_add(1, std::memory_order_relaxed);
    e.token = tok;

    std::unique_lock lk(mu_);
    InternalEntry ie;
    ie.e = std::move(e);
    resident_bytes_ += ie.e.bytes;
    entries_.emplace(tok, std::move(ie));
    spdlog::info("[{}] vram-registry: + {}:{} '{}' ({:.1f} MiB) — resident now {:.1f} MiB",
                 device_.str(),
                 entries_.at(tok).e.family,
                 entries_.at(tok).e.subkind,
                 entries_.at(tok).e.label,
                 entries_.at(tok).e.bytes / (1024.0 * 1024.0),
                 resident_bytes_ / (1024.0 * 1024.0));
    return tok;
}

void VRAMRegistry::touch(Token t) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return;
    it->second.e.last_used = std::chrono::steady_clock::now();
    ++it->second.e.access_count;
}

void VRAMRegistry::pin(Token t, bool pinned) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return;
    it->second.e.pinned = pinned;
}

void VRAMRegistry::forget(Token t) {
    std::unique_lock lk(mu_);
    auto it = entries_.find(t);
    if (it == entries_.end()) return;
    resident_bytes_ -= std::min(resident_bytes_, it->second.e.bytes);
    entries_.erase(it);
}

std::size_t VRAMRegistry::unload(Token t) {
    std::function<void()> hook;
    std::size_t freed = 0;
    {
        std::unique_lock lk(mu_);
        auto it = entries_.find(t);
        if (it == entries_.end()) return 0;
        freed = it->second.e.bytes;
        hook  = std::move(it->second.e.unload);
        resident_bytes_ -= std::min(resident_bytes_, freed);
        spdlog::info("[{}] vram-registry: - {}:{} '{}' ({:.1f} MiB) — resident now {:.1f} MiB",
                     device_.str(), it->second.e.family, it->second.e.subkind,
                     it->second.e.label, freed / (1024.0 * 1024.0),
                     resident_bytes_ / (1024.0 * 1024.0));
        entries_.erase(it);
    }
    // Hook runs OUTSIDE the lock so it can do heavy work (CUDA frees,
    // empty_cache) without blocking other registrations.
    if (hook) hook();
    return freed;
}

std::size_t VRAMRegistry::reserve_for(std::size_t bytes_needed,
                                      const std::unordered_set<Token>& active)
{
    if (bytes_needed == 0) return 0;
    const auto now = std::chrono::steady_clock::now();

    // Sort candidates by score ascending — lowest first.
    struct Cand {
        Token token;
        double score;
        std::size_t bytes;
    };
    std::vector<Cand> cands;
    {
        std::shared_lock lk(mu_);
        cands.reserve(entries_.size());
        for (const auto& [tok, ie] : entries_) {
            if (ie.e.pinned) continue;
            if (active.count(tok)) continue;
            cands.push_back({tok, score_entry(ie.e, ie.e.access_count, now),
                             ie.e.bytes});
        }
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b){ return a.score < b.score; });

    std::size_t freed = 0;
    for (const auto& c : cands) {
        if (freed >= bytes_needed) break;
        freed += unload(c.token);
    }
    if (freed > 0) {
        c10::cuda::CUDAGuard g(device_);
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    return freed;
}

std::size_t VRAMRegistry::recover_one_oom(const std::unordered_set<Token>& active) {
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
    const auto freed = unload(victim);
    c10::cuda::CUDAGuard g(device_);
    c10::cuda::CUDACachingAllocator::emptyCache();
    spdlog::warn("[{}] vram-registry: OOM recovery freed {:.1f} MiB",
                 device_.str(), freed / (1024.0 * 1024.0));
    return freed;
}

bool VRAMRegistry::has_evictable(const std::unordered_set<Token>& active) const {
    std::shared_lock lk(mu_);
    for (const auto& [tok, ie] : entries_) {
        if (ie.e.pinned) continue;
        if (active.count(tok)) continue;
        return true;
    }
    return false;
}

std::size_t VRAMRegistry::bytes_resident() const {
    std::shared_lock lk(mu_);
    return resident_bytes_;
}

std::size_t VRAMRegistry::resident_bytes_for(
    const std::string& family, const std::string& label) const
{
    std::shared_lock lk(mu_);
    for (const auto& [tok, ie] : entries_) {
        if (ie.e.family == family && ie.e.label == label) return ie.e.bytes;
    }
    return 0;
}

std::size_t VRAMRegistry::resident_bytes_for_sdxl(
    const std::string& checkpoint_label) const
{
    std::shared_lock lk(mu_);
    std::size_t total = 0;
    for (const auto& [tok, ie] : entries_) {
        const auto& e = ie.e;
        // SDXL-family components are per-checkpoint — label must match.
        if (e.family == "sdxl" && e.label == checkpoint_label) {
            total += e.bytes;
            continue;
        }
        // Standalone VAEs are operator-configured overrides shared across
        // all SDXL checkpoints (see [vae] sdxl = ... in foxburrow.ini),
        // so they're locality wins regardless of which checkpoint first
        // loaded them. The VAECache's `label` field reflects only the
        // first user, which is misleading for routing — match by
        // family+subkind instead.
        if (e.family == "vae" && e.subkind == "standalone") {
            total += e.bytes;
            continue;
        }
        // Embedded VAEs are per-checkpoint (loaded from the checkpoint's
        // own first_stage_model.* keys), so they only match when the
        // label matches.
        if (e.family == "vae" && e.subkind == "embedded" && e.label == checkpoint_label) {
            total += e.bytes;
        }
    }
    return total;
}

std::size_t VRAMRegistry::free_vram() const {
    if (!device_.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device_);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

std::size_t VRAMRegistry::total_vram() const {
    if (!device_.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device_);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b;
}

std::vector<VRAMRegistry::EntrySnapshot> VRAMRegistry::snapshot() const {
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

void install_vram_registry(VRAMRegistry* reg) {
    if (!reg) return;
    std::unique_lock lk(g_registry_table_mu);
    g_registry_table[reg->device().index()] = reg;
}

void uninstall_vram_registry(VRAMRegistry* reg) {
    if (!reg) return;
    std::unique_lock lk(g_registry_table_mu);
    auto it = g_registry_table.find(reg->device().index());
    if (it != g_registry_table.end() && it->second == reg) {
        g_registry_table.erase(it);
    }
}

VRAMRegistry* vram_registry_for(torch::Device device) {
    if (!device.is_cuda()) return nullptr;
    std::shared_lock lk(g_registry_table_mu);
    auto it = g_registry_table.find(device.index());
    return (it == g_registry_table.end()) ? nullptr : it->second;
}

}  // namespace foxburrow
