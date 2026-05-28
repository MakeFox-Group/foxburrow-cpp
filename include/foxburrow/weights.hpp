#pragma once

#include "foxburrow/state_dict_loader.hpp"   // LoadStats

#include <torch/torch.h>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// Weights — the materialised host-side tensors for ONE component of a
// checkpoint (UNet, CLIP-L, CLIP-G, VAE, ...) at a specific inference
// dtype, held in malloc'd pageable CPU memory.
//
// (Name note: the user's verbatim ask was "Model", but that name is
// already taken by the abstract per-(family,subkind) hierarchy in
// `foxburrow/model.hpp`. `Weights` describes what this thing actually
// is — a labeled bag of parameter tensors — without colliding.)
//
// Built ONCE by a loader (e.g. `load_sdxl_checkpoint`). After the
// loader's `finalize()` call, the Weights object is logically immutable
// and the cache hands it out via `shared_ptr<const SDXLCheckpoint>` (so
// callers cannot touch the mutators below).
//
// Thread-safety: every const method is safe for unlimited concurrent
// reads. `load_into` only READS `params_`; std::unordered_map is safe
// for concurrent reads when no writer is active, and after `finalize()`
// no writer exists. Result: N GpuRunner threads can call
// `weights.load_into(...)` simultaneously on different GPUs with zero
// lock contention — the whole point of this refactor.
class Weights {
public:
    // `label`     — for logs, e.g. "novaFurryXL_V160.unet".
    // `prefix`    — the original safetensors key prefix this component
    //               owned, e.g. "model.diffusion_model.". Kept for
    //               diagnostics + so any future mapper code can translate
    //               module-relative names back to full safetensors keys.
    // `dtype`     — every tensor in `params_` is stored at this dtype.
    // `home_node` — NUMA node these tensors were first-touched on, or -1
    //               if unknown. Read by the scheduler's affinity term.
    Weights(std::string label,
            std::string prefix,
            c10::ScalarType dtype,
            int home_node);

    // Loader-internal: take ownership of one already-converted CPU
    // tensor. `stripped_key` is the safetensors key WITH this
    // component's prefix already removed (i.e. the same name the
    // nn::Module reports for the matching parameter). Not for use after
    // publication.
    void insert(std::string stripped_key, torch::Tensor cpu_tensor);

    // Loader-internal: freeze. Computes `bytes_`. Subsequent `insert`
    // calls are still mechanically possible but logically a bug.
    void finalize();

    // --- Read API (all noexcept, safe for concurrent reads) ---
    const std::string&    label()       const noexcept { return label_; }
    const std::string&    prefix()      const noexcept { return prefix_; }
    c10::ScalarType       dtype()       const noexcept { return dtype_; }
    int                   home_node()   const noexcept { return home_node_; }
    std::size_t           bytes()       const noexcept { return bytes_; }
    std::size_t           param_count() const noexcept { return params_.size(); }

    // Look up by stripped key. Returns nullptr if absent.
    const torch::Tensor* get(std::string_view stripped_key) const;

    // Iterate stripped keys (informational; mirrors
    // `SafetensorsFile::keys()` shape for diagnostics).
    std::vector<std::string> keys() const;

    // Load every parameter and buffer of `module` from this Weights
    // bag onto the target GPU device.
    //
    // For each `module.named_parameters()` / `named_buffers()` entry,
    // looks up the same name (verbatim) in `params_` and DMAs the
    // tensor via `PinnedStagingRing::copy_h2d`. Tensors not present in
    // `params_` are recorded in `LoadStats::missing`; tensors in
    // `params_` that the module didn't ask for are recorded in
    // `LoadStats::unused`.
    //
    // When `target_dtype` is set and disagrees with this Weights's
    // `dtype_`, an on-the-fly CPU `.to(dtype).contiguous()` clone is
    // done per tensor before the DMA (slow path; the steady state is
    // matched dtype, single staged byte copy).
    //
    // Stream is synchronised before return so callers can use the
    // params immediately. Same contract as
    // `load_state_dict_with_prefix` today.
    LoadStats load_into(torch::nn::Module& module,
                        torch::Device device,
                        std::optional<c10::ScalarType> target_dtype = std::nullopt) const;

private:
    std::string                                    label_;
    std::string                                    prefix_;
    c10::ScalarType                                dtype_;
    int                                            home_node_;
    std::size_t                                    bytes_ = 0;
    std::unordered_map<std::string, torch::Tensor> params_;
};

}  // namespace foxburrow
