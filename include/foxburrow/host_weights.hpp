#pragma once

// HostWeights — the MATERIALISED host copy of one model component.
//
// Plan §2: `Model<Module>` owns `HostWeights master_`, and §6: "the raw-file
// layer is NOT a pool -- it is transient input to produce(), released when the
// master publishes. Make that mandatory: Model<Module>::produce opens,
// converts, closes."
//
// So this is the ONLY durable host-side representation of a component's
// weights, and it is deliberately POST-MATH: every tensor here is already in
// the dtype the device wants, already contiguous, and owns its own memory. A
// device materialisation from one of these is a straight H2D memcpy -- no disk
// read, no header parse, no dtype conversion, no layout fix-up.
//
// WHY THIS EXISTS AT ALL, stated plainly because the tree has now learned it
// twice and lost it twice:
//
//   * SafetensorsFile::materialize_ready() already produced post-math tensors
//     and memoised them in a `ready_` member -- but `ready_` dies with the file
//     object, and every submission re-opens the file, so it was cold on arrival.
//   * The Cache<CachedSafetensors> stores used to keep those file objects (and
//     therefore `ready_`) alive across submissions. They were deleted on the
//     reasoning that SafetensorsFile::open "reads no tensor data" -- true of
//     open(), false of the object's life, because materialize_ready accumulates
//     into it. Deleting them removed the post-math cache.
//   * The kernel page cache is NOT a substitute. It caches RAW file bytes, so it
//     cannot save the parse or the conversion -- which is where the time goes --
//     and on a box with real churn it does not reliably survive either. The
//     file's own history records the failure mode: "a 2-second H2D blew up into
//     70-90 seconds ... `loaded UNet (...) in 83203 ms`".
//
// GRANULARITY IS PER COMPONENT, never per file. One HostWeights belongs to one
// master (sdxl:unet, sdxl:clip_l, ltx:dit, anima:qwen3, ...), so the pool can
// evict a 5 GiB UNet without dragging its 240 MiB CLIP-L along, and two
// checkpoints that ship the same encoder payload resolve to ONE master and hold
// ONE copy. Tensors a configuration never asks for -- the embedded VAE when a
// standalone override is set -- are never materialised, so they cost nothing.

#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <torch/torch.h>

namespace foxburrow {

class HostWeights {
public:
    HostWeights() = default;
    HostWeights(const HostWeights&)            = delete;
    HostWeights& operator=(const HostWeights&) = delete;

    // Install one post-math tensor. `t` MUST be CPU, contiguous and already in
    // its final dtype -- this is the contract that makes materialise a memcpy.
    // Debug-checked rather than silently corrected: a caller handing over a CUDA
    // tensor or a non-contiguous view has a bug at the call site, and quietly
    // fixing it here would hide the cost it was meant to avoid.
    void set(std::string name, torch::Tensor t) {
        TORCH_CHECK(t.defined(), "HostWeights: undefined tensor for '", name, "'");
        TORCH_CHECK(t.device().is_cpu(), "HostWeights: '", name, "' must be CPU");
        TORCH_CHECK(t.is_contiguous(), "HostWeights: '", name, "' must be contiguous");
        std::lock_guard<std::mutex> lk(mu_);
        auto [it, fresh] = t_.insert_or_assign(std::move(name), std::move(t));
        (void)it; (void)fresh;
        bytes_dirty_ = true;
    }

    [[nodiscard]] bool has(std::string_view name) const {
        std::lock_guard<std::mutex> lk(mu_);
        return t_.find(std::string(name)) != t_.end();
    }

    // The tensor, or an undefined one. Returned BY VALUE: a reference into the
    // map would dangle the moment another thread set() a key and rehashed, and
    // a torch::Tensor copy is a refcount bump, not a data copy.
    [[nodiscard]] torch::Tensor get(std::string_view name) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = t_.find(std::string(name));
        return it == t_.end() ? torch::Tensor{} : it->second;
    }

    [[nodiscard]] std::size_t count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return t_.size();
    }

    [[nodiscard]] bool empty() const { return count() == 0; }

    // Host bytes this master is responsible for.
    //
    // Deduped BY STORAGE, and summing storage().nbytes() rather than
    // tensor.nbytes(), for exactly the reasons resident_module_bytes documents
    // on the device side: a view's nbytes() is the view's extent, not the
    // allocation, and tied weights (Qwen3 ties embed_tokens with lm_head) share
    // ONE allocation that must be charged once. Getting this wrong makes
    // [cache-N] size_gib wrong, which is the whole point of having it.
    [[nodiscard]] std::size_t bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!bytes_dirty_) return bytes_;
        std::unordered_set<const void*> seen;
        std::size_t total = 0;
        for (const auto& [name, t] : t_) {
            (void)name;
            if (!t.defined() || !t.has_storage()) continue;
            const void* p = t.storage().data();
            if (p && !seen.insert(p).second) continue;   // already charged
            total += t.storage().nbytes();
        }
        bytes_      = total;
        bytes_dirty_ = false;
        return bytes_;
    }

    // Names, for a builder that wants to drive the copy from the master rather
    // than from a module walk.
    [[nodiscard]] std::vector<std::string> names() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out;
        out.reserve(t_.size());
        for (const auto& [k, v] : t_) { (void)v; out.push_back(k); }
        return out;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        t_.clear();
        bytes_       = 0;
        bytes_dirty_ = false;
    }

private:
    // Populated once under ModelPool's per-key single-flight latch, then read
    // concurrently by every card materialising from it. The mutex costs nothing
    // on the read path relative to an H2D copy and removes any question about
    // a late set() racing a reader.
    mutable std::mutex mu_;
    std::unordered_map<std::string, torch::Tensor> t_;
    mutable std::size_t bytes_       = 0;
    mutable bool        bytes_dirty_ = false;
};

}  // namespace foxburrow
