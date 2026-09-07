#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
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
        // beginAllocateToPool takes a temporary pool reference; closing routing
        // does not release it. The retained MemPool keeps its own base reference.
        try {
            if (active) {
                c10::cuda::CUDACachingAllocator::endAllocateToPool(dev, id);
                c10::cuda::CUDACachingAllocator::releasePool(dev, id);
            }
        } catch (const std::exception& error) {
            spdlog::error("tagger pool scope cleanup failed: {}", error.what());
        } catch (...) {
            spdlog::error("tagger pool scope cleanup failed");
        }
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
    // This forward may run on a boost.asio pool thread (WS tag path) whose
    // CURRENT CUDA device is undefined. Pin the thread's current device to the
    // tagger's device for the WHOLE forward (preprocess + model + sync), so every
    // kernel launch — including any raw/no-stream-arg launch inside the model —
    // targets the correct device. A wrong current device is a cross-device launch
    // → illegal memory access that bricks the daemon (the NF4/raw-launch class).
    c10::cuda::OptionalCUDAGuard dev_guard;
    if (device.is_cuda())
        dev_guard.set_index(static_cast<c10::DeviceIndex>(device.index()));

    // See JTP3Tagger::forward_image — route this forward's device allocations
    // into the device's retained private pool (fixed-size input ⇒ constant peak,
    // reused every call, immune to global fragmentation). Result is on the CPU.
    ScopedTaggerPool pool_scope(device, tagger_pool_for(device));

    auto x = jtp_preprocess(rgba_u8_hwc, device, dtype);
    torch::Tensor probs;
    {
        torch::NoGradGuard ng;
        probs = model_->forward(x)[0];   // [num_tags] (post-GatedHead, already sigmoid×sigmoid)
        // Fence the TAGGER's device explicitly. A bare synchronize() syncs the
        // current device, which off the runner thread may not be the tagger's
        // device → the forward's stream is never actually fenced.
        if (device.is_cuda()) at::cuda::getCurrentCUDAStream(device.index()).synchronize();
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
    // This forward may run on a boost.asio pool thread (WS tag path) whose
    // CURRENT CUDA device is undefined. Pin the thread's current device to the
    // tagger's device for the WHOLE forward (preprocess + model + sync), so every
    // kernel launch — including any raw/no-stream-arg launch inside the model —
    // targets the correct device. A wrong current device is a cross-device launch
    // → illegal memory access that bricks the daemon (the NF4/raw-launch class).
    c10::cuda::OptionalCUDAGuard dev_guard;
    if (device.is_cuda())
        dev_guard.set_index(static_cast<c10::DeviceIndex>(device.index()));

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
        logits = model_->forward(p.patches, p.patch_coord, p.patch_valid,
                                 /*grid_h=*/p.Hp, /*grid_w=*/p.Wp)[0];
        // Fence the TAGGER's device explicitly (see PILOT2 path): a bare
        // synchronize() syncs the current device, which off the runner thread
        // may not be the tagger's device → the forward's stream isn't fenced.
        if (device.is_cuda()) at::cuda::getCurrentCUDAStream(device.index()).synchronize();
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

// ---------- Hydra 3.5 wrapper ----------

Hydra35Tagger::Hydra35Tagger(LoadedHydra35&& inner)
    : model_(std::move(inner.model)), tags_(std::move(inner.tags)) {
    bytes_ = loaded_module_bytes(model_);
}

torch::Tensor Hydra35Tagger::forward_image(const torch::Tensor& rgba_u8_hwc,
                                           torch::Device device,
                                           c10::ScalarType /*requested_dtype*/)
{
    // Same thread-safety shape as JTP3Tagger: pin the current device for the
    // whole forward (asio-pool threads have an undefined current device) and
    // route allocations into the retained tagger pool.
    c10::cuda::OptionalCUDAGuard dev_guard;
    if (device.is_cuda())
        dev_guard.set_index(static_cast<c10::DeviceIndex>(device.index()));
    ScopedTaggerPool pool_scope(device, tagger_pool_for(device));

    auto p = hydra35_preprocess(rgba_u8_hwc, device, c10::kBFloat16);
    torch::Tensor logits;
    {
        torch::NoGradGuard ng;
        logits = model_->forward(p.patches, p.patch_coord, p.patch_valid,
                                 /*grid_h=*/p.Hp, /*grid_w=*/p.Wp)[0];
        if (device.is_cuda())
            at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    // Hydra 3.5 scores are plain sigmoid(logit) — the axis its own
    // calibration (classification.py) thresholds on. Deliberately NO JTP-3
    // 2σ−1 rescale: that convention was JTP-3's "logit 0 = absent" baseline.
    return logits.to(torch::kFloat32).cpu().contiguous().sigmoid_();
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
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> TaggerCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> TaggerCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(meta_mu_);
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

    // Snapshot the discovery dirs + pin state for this load (the template runs
    // the loader out of its own lock; dirs_/pinned_ are our state under meta_mu_).
    std::vector<std::filesystem::path> dirs_snapshot;
    bool is_pinned = false;
    {
        std::shared_lock lk(meta_mu_);
        dirs_snapshot = dirs_;
        is_pinned     = pinned_.count(k) > 0;
    }

    // Resolve the on-disk files up front. The kind ("pilot2"/"jtp3") is the
    // registry Entry's subkind (meta() runs before the loader), and resolving
    // here also lets a missing tagger throw before we touch the load lock.
    auto resolved = resolve_tagger(dirs_snapshot, name);
    if (resolved.kind.empty()) {
        throw std::runtime_error("tagger not found: '" + name +
            "' (checked " + std::to_string(dirs_snapshot.size()) + " dir(s))");
    }

    auto meta = [&]() -> ComponentTenancy {
        ComponentTenancy re;
        re.family  = "tagger";
        re.subkind = resolved.kind;   // "pilot2" or "jtp3"
        re.label   = name;
        // Config-driven "keep this tagger resident", not a stage guard — it has
        // no scope to be released at, so it belongs on the tenancy rather than
        // in a TenancyPins.
        re.pinned_by_policy = is_pinned;
        return re;
    };

    auto load = [&](torch::Device dev, std::size_t& footprint)
        -> std::shared_ptr<Tagger>
    {
        spdlog::info("TaggerCache: loading '{}' ({}) on {}", name, resolved.kind,
                     dev.str());
        std::shared_ptr<Tagger> tagger;
        if (resolved.kind == "pilot2") {
            auto loaded = build_jtp_tagger(resolved.weights, resolved.tags_json, dev, c10::kHalf);
            tagger = std::make_shared<PILOT2Tagger>(std::move(loaded));
        } else if (resolved.kind == "jtp3") {
            // Same single-file layout serves both JTP generations; the
            // architecture metadata says which head the file carries.
            //   +rr_hydra  → JTP-3 Hydra
            //   +rr_hydra2 → Hydra 3.5
            std::string arch;
            {
                auto probe = SafetensorsFile::open(resolved.weights);
                auto it = probe->metadata().find("modelspec.architecture");
                if (it != probe->metadata().end()) arch = it->second;
            }
            if (arch == "naflexvit_so400m_patch16_siglip+rr_hydra2") {
                auto loaded = build_hydra35_tagger(resolved.weights, dev, c10::kBFloat16);
                tagger = std::make_shared<Hydra35Tagger>(std::move(loaded));
            } else {
                auto loaded = build_jtp3_tagger(resolved.weights, dev, c10::kBFloat16);
                tagger = std::make_shared<JTP3Tagger>(std::move(loaded));
            }
        } else {
            throw std::runtime_error("internal: unknown tagger kind '" + resolved.kind + "'");
        }
        footprint = tagger->parameter_bytes();
        return tagger;
    };

    return cache_.get(k, device, meta, load);
}

// ---------- Residency + pinning ----------

namespace {
// Extract the device half of a "name|device" cache key.
std::string device_of_key(const std::string& key) {
    auto bar = key.find('|');
    return bar == std::string::npos ? "" : key.substr(bar + 1);
}
}  // namespace

std::size_t TaggerCache::bytes_on_device(torch::Device device) const {
    const std::string dev_str = device.str();
    auto on_dev   = [&](const std::string& key, torch::Device) {
        return device_of_key(key) == dev_str;
    };
    auto bytes_of = [](const Tagger& t, torch::Device) { return t.parameter_bytes(); };
    return cache_.bytes_on_device(device, bytes_of, on_dev);
}

void TaggerCache::pin_model(const std::string& name, torch::Device device) {
    const std::string k = make_key(name, device);
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(k);
    }
    TenantId token = cache_.token_of(k);
    if (token != kNoTenant) {
        if (device.is_cuda()) {
            Gpu& g = Gpus::instance().card(device.index());
            if (g.has_residency()) g.pin_model(token, true, /*policy=*/true);
        }
    }
}

bool TaggerCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

TaggerCache& global_tagger_cache() {
    static TaggerCache inst;
    return inst;
}

}  // namespace foxburrow
