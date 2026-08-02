#pragma once

#include "foxburrow/component_id.hpp"        // §7.6.2 ComponentPayloadHash
#include "foxburrow/state_dict_loader.hpp"   // LoadStats

#include <torch/torch.h>
#include <spdlog/spdlog.h>

#include <algorithm>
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

// ---------------------------------------------------------------------------
// HOST MASTER capture / restore — plan §2's two phases, as generic primitives.
//
// Both existed already as Anima statics (capture_anima_dit_to_host /
// materialize_anima_dit_from_weights) and were generic over torch::nn::Module in
// everything but their label. Promoted rather than copied: a per-family copy of
// either is the divergent-twin defect this rewrite keeps deleting, and the
// restore side in particular hides a trap worth having in exactly one place.
// ---------------------------------------------------------------------------

// PHASE A. D2H-capture every parameter of a loaded module into a host master.
//
// Deliberately a capture rather than a second file reader: it reuses whatever
// the family's own loader produced -- quantised, packed, fused, fixed-up -- so
// the master cannot disagree with what that loader would build. The cost is one
// D2H per cold load; the return is that every later materialise is an H2D from
// RAM with no disk read, no header parse and no dtype conversion.
// Host-RAM charge for a slice that MAY be shared by several pool entries.
//
// The pool bounds host RAM by summing host_bytes() over its entries, so a slice
// referenced by N of them must not be counted N times. Splitting it N ways makes
// the sum equal the real allocation no matter how the sharing is arranged, and
// no entry has to know who the other holders are.
//
// The alternatives are both wrong in a way that matters: charging the full bytes
// at every holder over-counts (the pool evicts while under its real budget), and
// charging only a "sole owner" over-counts nothing but UNDER-counts to zero as
// soon as two entries share -- so a shared slice would become invisible to the
// budget entirely, which is how a pool ends up unbounded.
//
// SDXL is where this is live: an SDXL bag and the four component masters carved
// out of it hold the same allocations. Everything else has use_count() == 1 and
// is charged in full, unchanged.
inline std::size_t amortised_host_bytes(const std::shared_ptr<const Weights>& w) noexcept {
    if (!w) return 0;
    const auto n = w.use_count();
    if (n <= 1) return w->bytes();
    return w->bytes() / static_cast<std::size_t>(n);
}

inline Weights capture_module_to_host(torch::nn::Module& m,
                                      std::string label,
                                      c10::ScalarType dt) {
    torch::NoGradGuard ng;
    const std::string label_copy = label;
    Weights w(std::move(label), /*prefix=*/"", dt, /*home_node=*/-1);
    // A DEFINED parameter with zero elements is the signature of a module whose
    // weights have been moved somewhere this function cannot see. The concrete
    // case is in-place fp8 quantisation: LinearImpl::quantize_to_fp8 stores
    // weight_fp8 + weight_scale as PLAIN MEMBERS (neither parameters nor buffers)
    // and set_data()s `weight` to an empty tensor. Capturing such a module yields
    // a master that holds nothing for those layers while looking like a perfectly
    // successful capture -- so the failure would surface much later, as a restored
    // module full of missing weights.
    //
    // Counted and reported rather than thrown: a genuinely empty parameter is
    // legal, and the callers that quantise deliberately withhold their BuildFn so
    // they never reach here. This is the tripwire for the NEXT family that adds an
    // in-place transform and does not realise it has to.
    std::size_t stripped = 0;
    for (const auto& kv : m.named_parameters(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined()) continue;
        if (t.numel() == 0) { ++stripped; continue; }
        w.insert(kv.key(), t.detach().to(torch::kCPU).contiguous());
    }
    if (stripped) {
        spdlog::warn("[weights] capture '{}': {} defined parameter(s) had zero "
                     "elements and were NOT captured — if this module was "
                     "quantised or otherwise transformed in place, its master is "
                     "incomplete and it must not pass a BuildFn",
                     label_copy, stripped);
    }
    for (const auto& kv : m.named_buffers(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        w.insert(kv.key(), t.detach().to(torch::kCPU).contiguous());
    }
    w.finalize();
    return w;
}

// PHASE B. Allocate every parameter on-device and DMA the master in.
//
// NON-FLOATING TENSORS KEEP THEIR OWN DTYPE. Casting an integer index buffer to
// the inference dtype is not a theoretical hazard: libtorch's
// Module::to(device, dtype) does exactly that (PyTorch's Python equivalent skips
// integers), and it is what makes BiRefNet's Swin relative_position_index blow
// up inside index_select with "gather(): Expected dtype int32/int64". Keeping
// the rule here means no caller has to remember it.
inline void restore_module_from_host(torch::nn::Module& m, const Weights& w,
                                     torch::Device dev, c10::ScalarType dt) {
    torch::NoGradGuard ng;
    auto alloc = [&](torch::Tensor& t) {
        if (!t.defined() || t.numel() == 0) return;
        const auto td = at::isFloatingType(t.scalar_type()) ? dt : t.scalar_type();
        t.set_data(at::empty(t.sizes(), at::TensorOptions().device(dev).dtype(td)));
    };
    for (auto& kv : m.named_parameters(/*recurse=*/true)) alloc(kv.value());
    for (auto& kv : m.named_buffers(/*recurse=*/true))    alloc(kv.value());
    // load_into DMAs through PinnedStagingRing::copy_h2d and reports
    // missing/unused, so a master that disagrees with its module says so.
    (void)w.load_into(m, dev, dt);
}

// §7.6.2 content payload hash of a component's (host-side) Weights: a deterministic
// fingerprint over a bounded-per-tensor sample of EVERY tensor — each tensor's
// (stripped key, dtype, shape) plus a few bytes of its data — so two byte-identical
// components hash EQUAL without hashing GBs (the stock CLIP shared across SDXL
// checkpoints is the case this exists for), while an fp8-vs-bf16 variant of the same
// logical component hashes APART (its dtype + raw sample bytes differ). The
// checkpoint label is DELIBERATELY not folded in — the hash is content-only, so a
// different checkpoint's identical stock component collides on purpose.
//
// We sample EVERY tensor (not a first-N subset): a UNet/CLIP LoRA bake only modifies
// the ATTENTION projections (to_q/k/v/out, proj_in/out), which a first-32-sorted-keys
// sample misses entirely (those are pre-attention ResBlocks) — so a sampled subset
// would let a baked component FALSE-MATCH its clean parent (#12). The Weights are
// host-side, so reading a 64-element head of each tensor is cheap (~ms at load).
inline ComponentPayloadHash sampled_payload(const Weights& w) {
    auto keys = w.keys();
    std::sort(keys.begin(), keys.end());            // determinism across loads
    std::string fp;
    fp.reserve(keys.size() * 64 + 64);
    fp += std::to_string(static_cast<int>(w.dtype()));
    fp += ';';
    for (const auto& k : keys) {
        const torch::Tensor* t = w.get(k);
        if (!t) continue;
        fp += k; fp += ':';
        fp += std::to_string(static_cast<int>(t->scalar_type())); fp += ':';
        for (auto d : t->sizes()) { fp += std::to_string(d); fp += ','; }
        fp += ';';
        if (t->defined() && t->numel() > 0) {
            auto head = t->flatten().slice(0, 0, std::min<int64_t>(t->numel(), 64))
                            .contiguous();
            fp.append(reinterpret_cast<const char*>(head.data_ptr()),
                      static_cast<std::size_t>(head.numel() * head.element_size()));
        }
    }
    return payload_hash_of(fp);
}

}  // namespace foxburrow
