#include "foxburrow/tagger_cache.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/jtp3.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/safetensors.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <ATen/cuda/MemPool.h>
#include <spdlog/spdlog.h>

#include <cassert>
#include <set>
#include <map>
#include <mutex>
#include <memory>
#include <thread>

namespace foxburrow {

namespace {

// Exact resident weight footprint of an already-loaded tagger module, on
// whatever device its parameters currently live on. The tagger runs no forward
// during load, so its weights ARE its load footprint; the forward's transient
// workspace is accounted separately via reserve_pinned_workspace.
template <typename Module>
std::size_t loaded_module_bytes(const Module& m) {
    torch::Device dev = torch::kCPU;
    for (const auto& p : m->parameters()) {
        if (p.defined()) { dev = p.device(); break; }
    }
    return resident_module_bytes(*m, dev);
}

}  // namespace

// ---------- Tagger workspace: physically-pinned private VRAM pool ----------
// The tagger forward's transient activations (silu/swiglu/attention) were
// allocated fresh from the GLOBAL caching pool every call, so under concurrent
// generation the pool fragmented and the forward OOM'd even though the ledger
// "reserved" bytes for it — a reservation is just a number; fragmentation is
// physical. Fix: give each tagger-capable device a RETAINED private MemPool.
// The first forward grows it to the (fixed input ⇒ constant) peak; the pool is
// held for process lifetime so its segments persist, and every later forward
// reuses those exact physical segments — immune to global fragmentation and to
// anything generation does to the global pool. The pool's reserved size is
// reported to the ledger via reserve_pinned_workspace so generation admission
// excludes it (the ledger treats cached-free segments as reusable, which they
// are NOT across the private-pool boundary — that would over-admit and OOM the
// generate). Default allocator ⇒ the caching allocator manages reuse WITHIN the
// pool (handles arbitrary-order intra-forward frees correctly — no bump/freelist).
namespace {

// INVARIANT (defrag-design §2): the tagger is the ONLY op in foxburrow that gets
// a retained private MemPool. The fragmentation detector (vram_registry.cpp
// sample_fragmentation) scopes its ratio + largest-free-run to the DEFAULT pool
// ({0,0}) PRECISELY so this one private pool cannot trip a phantom teardown, and
// the proactive/teardown emptyCache({0,0}) deliberately cannot reach it. Adding a
// second private pool for another op would (a) blind the default-pool detector to
// that op's fragmentation and (b) wall off VRAM that emptyCache can't reclaim —
// both break the never-OOM guarantees. If you think another op needs a private
// pool, it doesn't: share the global pool and free promptly (see image_ops.cpp's
// per-call emptyCache for the variable-input aux ops).
std::mutex g_tagger_pool_mu;
std::map<int, std::shared_ptr<at::cuda::MemPool>> g_tagger_pools;

at::cuda::MemPool* tagger_pool_for(torch::Device device) {
    if (!device.is_cuda()) return nullptr;
    std::lock_guard<std::mutex> lk(g_tagger_pool_mu);
    auto& p = g_tagger_pools[device.index()];
    if (!p) {
        c10::cuda::CUDAGuard g(device);
        p = std::make_shared<at::cuda::MemPool>(nullptr, /*is_user_created=*/true);
        // The detector filters private pools by owner_private_pool_id != {0,0};
        // a private pool that aliased the default id would silently defeat that
        // (and the emptyCache scoping). Assert the allocator never hands one back.
        const auto pid = p->id();
        assert((pid.first != 0 || pid.second != 0) &&
               "tagger private MemPool must NOT alias the default pool {0,0}");
        (void)pid;
    }
    return p.get();
}

// RAII: route THIS thread's CUDA allocations into `pool` for the scope. Keyed on
// the calling thread id (NOT the stream): the tagger forward shares the device
// default stream with any concurrent generation on the runner thread, so a
// stream filter would wrongly capture generation's allocations too. The forward
// is fully synchronous on this one thread (ends in cuda::synchronize), so a
// thread filter captures exactly its allocations and nothing else.
struct ScopedTaggerPool {
    c10::DeviceIndex dev{};
    c10::cuda::MempoolId_t id{};
    bool active = false;
    ScopedTaggerPool(torch::Device device, at::cuda::MemPool* pool) {
        if (!pool || !device.is_cuda()) return;
        dev = static_cast<c10::DeviceIndex>(device.index());
        id  = pool->id();
        const auto tid = std::this_thread::get_id();
        c10::cuda::CUDACachingAllocator::beginAllocateToPool(
            dev, id, [tid](cudaStream_t) { return std::this_thread::get_id() == tid; });
        active = true;
    }
    ~ScopedTaggerPool() {
        if (active) c10::cuda::CUDACachingAllocator::endAllocateToPool(dev, id);
    }
    ScopedTaggerPool(const ScopedTaggerPool&) = delete;
    ScopedTaggerPool& operator=(const ScopedTaggerPool&) = delete;
};

}  // namespace

// ---------- PILOT2 wrapper ----------

PILOT2Tagger::PILOT2Tagger(LoadedTagger&& inner)
    : model_(std::move(inner.model)), tags_(std::move(inner.tags)) {
    bytes_ = loaded_module_bytes(model_);
}

torch::Tensor PILOT2Tagger::forward_image(const torch::Tensor& rgba_u8_hwc,
                                          torch::Device device,
                                          c10::ScalarType dtype)
{
    // See JTP3Tagger::forward_image — route this forward's device allocations
    // into the device's retained private pool (fixed-size input ⇒ constant peak,
    // reused every call, immune to global fragmentation). Result is on the CPU.
    ScopedTaggerPool pool_scope(device, tagger_pool_for(device));

    auto x = jtp_preprocess(rgba_u8_hwc, device, dtype);
    torch::Tensor probs;
    {
        torch::NoGradGuard ng;
        probs = model_->forward(x)[0];   // [num_tags] (post-GatedHead, already sigmoid×sigmoid)
        if (device.is_cuda()) torch::cuda::synchronize();
    }
    return probs.to(torch::kFloat32).cpu().contiguous();
}

// ---------- JTP-3 wrapper ----------

JTP3Tagger::JTP3Tagger(LoadedJTP3&& inner)
    : model_(std::move(inner.model)), tags_(std::move(inner.tags)) {
    bytes_ = loaded_module_bytes(model_);
}

torch::Tensor JTP3Tagger::forward_image(const torch::Tensor& rgba_u8_hwc,
                                        torch::Device device,
                                        c10::ScalarType /*requested_dtype*/)
{
    // Route every device allocation of this forward (input transfer +
    // activations) into the device's RETAINED private pool, so they reuse the
    // same physical segments every call and cannot OOM from global pool
    // fragmentation. The returned tensor is on the CPU, so nothing pool-allocated
    // escapes the scope — the pool is fully reusable on the next forward.
    ScopedTaggerPool pool_scope(device, tagger_pool_for(device));

    // JTP-3 weights live in bf16. Force the input to match — ignore the
    // caller's requested dtype (which may have been chosen for PILOT2).
    auto p = jtp3_preprocess(rgba_u8_hwc, device, c10::kBFloat16);
    torch::Tensor logits;
    {
        torch::NoGradGuard ng;
        logits = model_->forward(p.patches, p.patch_coord, p.patch_valid)[0];
        if (device.is_cuda()) torch::cuda::synchronize();
    }
    // JTP-3 outputs raw logits. Apply sigmoid → [0, 1], then the RR Hydra
    // display rescale `2σ-1` that the official HF demo uses (app.py:
    //   `probits = logits[0].float().sigmoid_().mul_(2.0).sub_(1.0)  # scale to -1 to 1`).
    // In JTP-3's training convention `logit = 0` (sigmoid 0.5) means "no
    // opinion / absent" — NOT 50% probability of presence. The rescale shifts
    // that baseline to 0 so a threshold like 0.2 matches HF's slider.
    // We clamp negatives to 0 (definitely absent → filtered out by any
    // non-negative threshold). Returned tensor is in [0, 1], same interface
    // as PILOT2 — but interpreted on the HF scale. Threshold filtering MUST
    // happen on this post-rescale value (which jtp_top_tags does).
    auto probs = logits.to(torch::kFloat32).cpu().contiguous().sigmoid_();
    probs.mul_(2.0f).sub_(1.0f).clamp_(0.0f, 1.0f);
    return probs;
}

// ---------- Cache ----------

namespace {

std::string make_key(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

// Identify which model is in `dir/<name>` (or the bare file path).
// Returns one of "pilot2", "jtp3", or "" if not recognized.
struct ResolvedTaggerFiles {
    std::string kind;                       // "pilot2" or "jtp3"
    std::filesystem::path weights;
    std::filesystem::path tags_json;        // only for pilot2; empty for jtp3
};

ResolvedTaggerFiles resolve_tagger(const std::vector<std::filesystem::path>& dirs,
                                   const std::string& name)
{
    namespace fs = std::filesystem;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;

        // 1) <root>/<name>/ — could be either PILOT2 (model.safetensors+tags.json)
        //    or JTP-3 (single .safetensors with arch metadata).
        auto sub = d / name;
        if (fs::is_directory(sub, ec)) {
            auto pilot_w = sub / "model.safetensors";
            auto pilot_t = sub / "tags.json";
            if (fs::exists(pilot_w, ec) && fs::exists(pilot_t, ec)) {
                return {"pilot2", pilot_w, pilot_t};
            }
            // Any .safetensors in the subdir → assume JTP-3 single-file layout.
            for (auto& de : fs::directory_iterator(sub, ec)) {
                if (de.is_regular_file(ec) && de.path().extension() == ".safetensors") {
                    return {"jtp3", de.path(), {}};
                }
            }
        }

        // 2) <root>/<name>.safetensors with sibling tags.json (legacy single-tagger).
        auto pilot_w_flat = d / (name + ".safetensors");
        auto pilot_t_flat = d / "tags.json";
        if (fs::exists(pilot_w_flat, ec) && fs::exists(pilot_t_flat, ec)) {
            return {"pilot2", pilot_w_flat, pilot_t_flat};
        }
    }
    return {};
}

}  // namespace

void TaggerCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> TaggerCache::dirs() const {
    std::shared_lock lk(mu_);
    return dirs_;
}

std::vector<std::string> TaggerCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(mu_);
    std::set<std::string> uniq;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (const auto& de : fs::directory_iterator(d, ec)) {
            std::error_code ec2;
            if (de.is_directory(ec2)) {
                auto pilot_w = de.path() / "model.safetensors";
                auto pilot_t = de.path() / "tags.json";
                if (fs::exists(pilot_w, ec2) && fs::exists(pilot_t, ec2)) {
                    uniq.insert(de.path().filename().string());
                    continue;
                }
                // JTP-3 single-file in subdir
                for (auto& d2 : fs::directory_iterator(de.path(), ec2)) {
                    if (d2.is_regular_file(ec2) && d2.path().extension() == ".safetensors") {
                        uniq.insert(de.path().filename().string());
                        break;
                    }
                }
                continue;
            }
            if (de.is_regular_file(ec2) && de.path().extension() == ".safetensors") {
                if (fs::exists(d / "tags.json", ec2)) {
                    uniq.insert(de.path().stem().string());
                }
            }
        }
    }
    return {uniq.begin(), uniq.end()};
}

std::shared_ptr<Tagger> TaggerCache::get(const std::string& name,
                                          torch::Device device,
                                          c10::ScalarType /*dtype*/)
{
    const std::string k = make_key(name, device);
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) {
            // Touch the registry entry on hit so it doesn't drift to the back
            // of the LRU just because we haven't reloaded the model.
            if (auto* reg = vram_registry_for(device); reg && it->second.token) {
                reg->touch(it->second.token);
            }
            return it->second.tagger;
        }
    }
    std::shared_ptr<std::mutex> lock_ptr;
    {
        std::unique_lock wl(mu_);
        auto& slot = load_locks_[k];
        if (!slot) slot = std::make_shared<std::mutex>();
        lock_ptr = slot;
    }
    std::lock_guard load_guard(*lock_ptr);

    // Bound load_locks_ WITHOUT breaking per-key serialization. `name` is
    // request-controlled (unknown ?model= throws below), so the error path
    // must erase to stay bounded; the SUCCESS path erases inside the by_key_
    // publish critical section so a concurrent waiter / new entrant's fast
    // path never re-creates the lock and two loads can't race. This guard
    // covers only the throw / early-return paths.
    bool load_published = false;
    struct LoadLockGuard {
        TaggerCache* self; const std::string& key; const bool& published;
        ~LoadLockGuard() {
            if (published) return;
            std::unique_lock wl(self->mu_);
            self->load_locks_.erase(key);
        }
    } load_lock_guard{this, k, load_published};

    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) {
            if (auto* reg = vram_registry_for(device); reg && it->second.token) {
                reg->touch(it->second.token);
            }
            return it->second.tagger;
        }
    }

    auto resolved = resolve_tagger(dirs_, name);
    if (resolved.kind.empty()) {
        throw std::runtime_error("tagger not found: '" + name +
            "' (checked " + std::to_string(dirs_.size()) + " dir(s))");
    }

    spdlog::info("TaggerCache: loading '{}' ({}) on {}", name, resolved.kind, device.str());

    std::shared_ptr<Tagger> tagger;
    if (resolved.kind == "pilot2") {
        auto loaded = build_jtp_tagger(resolved.weights, resolved.tags_json, device, c10::kHalf);
        tagger = std::make_shared<PILOT2Tagger>(std::move(loaded));
    } else if (resolved.kind == "jtp3") {
        auto loaded = build_jtp3_tagger(resolved.weights, device, c10::kBFloat16);
        tagger = std::make_shared<JTP3Tagger>(std::move(loaded));
    } else {
        throw std::runtime_error("internal: unknown tagger kind '" + resolved.kind + "'");
    }

    // Register with the per-device VRAMRegistry so cross-cache eviction sees
    // taggers in its LRU view. The unload hook drops our map entry; we use
    // weak_ptr-by-name to avoid capturing `this` lifetime issues (the
    // TaggerCache is a process-wide singleton).
    VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    if (auto* reg = vram_registry_for(device)) {
        const bool is_pinned = pinned_.count(k) > 0;
        VRAMRegistry::Entry re;
        re.family  = "tagger";
        re.subkind = resolved.kind;       // "pilot2" or "jtp3"
        re.label   = name;
        re.bytes   = tagger->parameter_bytes();
        re.pinned  = is_pinned;
        re.unload  = [this, k]() -> bool {
            std::unique_lock wl(mu_);
            auto it = by_key_.find(k);
            // audit: slot not yet published into by_key_ (register_entry runs before the emplace) —
            // DECLINE so the registry keeps tracking the still-resident model instead of orphaning it.
            if (it == by_key_.end()) return false;
            spdlog::info("TaggerCache: registry-unload '{}' on {}",
                         k.substr(0, k.find('|')), k.substr(k.find('|') + 1));
            by_key_.erase(it);
            return true;
        };
        token = reg->register_entry(std::move(re));
    }

    {
        std::unique_lock wl(mu_);
        Entry ent;
        ent.tagger = tagger;
        ent.token  = token;
        ent.device = device;
        by_key_[k] = std::move(ent);
        load_locks_.erase(k);   // erase atomically with publish
        load_published = true;
        return tagger;
    }
}

// ---------- EvictableCache surface ----------

namespace {
// Extract the device half of a "name|device" cache key.
std::string device_of_key(const std::string& key) {
    auto bar = key.find('|');
    return bar == std::string::npos ? "" : key.substr(bar + 1);
}
}  // namespace

std::size_t TaggerCache::bytes_on_device(torch::Device device) const {
    std::shared_lock rl(mu_);
    const std::string dev_str = device.str();
    std::size_t total = 0;
    for (const auto& [key, ent] : by_key_) {
        if (device_of_key(key) != dev_str) continue;
        if (!ent.tagger) continue;
        total += ent.tagger->parameter_bytes();
    }
    return total;
}

std::size_t TaggerCache::evict_from(torch::Device device) {
    // Collect tokens to unload BEFORE we touch the map — the registry's
    // unload hook acquires our mu_ and would deadlock if we held it.
    std::vector<VRAMRegistry::Token> to_unload;
    std::size_t skipped_pinned = 0;
    {
        std::shared_lock rl(mu_);
        const std::string dev_str = device.str();
        for (const auto& [key, ent] : by_key_) {
            if (device_of_key(key) != dev_str) continue;
            if (pinned_.count(key)) {
                if (ent.tagger) skipped_pinned += ent.tagger->parameter_bytes();
                continue;
            }
            if (ent.token) to_unload.push_back(ent.token);
        }
    }
    std::size_t freed = 0;
    if (auto* reg = vram_registry_for(device)) {
        for (auto t : to_unload) freed += reg->unload(t);
    } else {
        // No registry installed — fall back to direct erasure (test paths).
        std::unique_lock wl(mu_);
        const std::string dev_str = device.str();
        for (auto it = by_key_.begin(); it != by_key_.end(); ) {
            if (device_of_key(it->first) != dev_str) { ++it; continue; }
            if (pinned_.count(it->first)) { ++it; continue; }
            if (it->second.tagger) freed += it->second.tagger->parameter_bytes();
            it = by_key_.erase(it);
        }
    }
    if (skipped_pinned > 0) {
        spdlog::info("TaggerCache: evicted {:.1f} MiB from {} ({:.1f} MiB pinned, kept)",
                     freed / (1024.0 * 1024.0), device.str(),
                     skipped_pinned / (1024.0 * 1024.0));
    } else {
        spdlog::info("TaggerCache: evicted {:.1f} MiB from {}",
                     freed / (1024.0 * 1024.0), device.str());
    }
    return freed;
}

void TaggerCache::pin_model(const std::string& name, torch::Device device) {
    const std::string k = make_key(name, device);
    VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    {
        std::unique_lock wl(mu_);
        pinned_.insert(k);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) token = it->second.token;
    }
    if (token != VRAMRegistry::kInvalidToken) {
        if (auto* reg = vram_registry_for(device)) reg->pin(token, true);
    }
}

bool TaggerCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

TaggerCache& global_tagger_cache() {
    static TaggerCache inst;
    return inst;
}

}  // namespace foxburrow
