#pragma once

#include "foxburrow/host_storage_claim.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/component_id.hpp"        // §7.6.2 ComponentPayloadHash
#include "foxburrow/state_dict_loader.hpp"   // LoadStats
#include "foxburrow/io_meter.hpp"           // per-phase load accounting

#include <torch/torch.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// H3 keeps multiplicative conditioning and rotary metadata in fp32, and its
// patch projections and output heads, which run in fp32 whatever the file holds
// (Comfy-Org's releases store them F32; a merge such as 10Eros-Max stores them
// BF16, and the loader asks for F32: MinimaxH3DiTImpl::load). Packed payloads
// never enter a numeric cast even when a newer export reuses a name.
inline bool h3_host_fp32_weight(std::string_view key, c10::ScalarType dtype) {
    return at::isFloatingType(dtype) && dtype != at::kFloat8_e4m3fn &&
        dtype != at::kFloat8_e5m2 && dtype != at::kFloat8_e4m3fnuz && dtype != at::kFloat8_e5m2fnuz &&
        (key.find("adaln_proj.linear.") != std::string_view::npos ||
         key == "adaln_t_table" || key == "rope.inv_freq" ||
         key.rfind("video_patch_proj.", 0) == 0 || key.rfind("audio_patch_proj.", 0) == 0 ||
         key.rfind("final_layer.video_out.", 0) == 0 || key.rfind("final_layer.audio_out.", 0) == 0);
}

// Copy a prepared CPU tensor through the boot-owned staging ring. Dense inputs
// preserve strides; sliced/expanded inputs compact directly through the ring,
// matching native Preserve format without a whole-input host temporary.
torch::Tensor transfer_prepared_tensor(const torch::Tensor& source, torch::Device device);

// Read a scalar without entering LibTorch's lazy pinned-host scalar cache.
// CUDA values use the boot-owned staging ring; CPU values keep the native path.
template<class T>
T transfer_prepared_scalar(const torch::Tensor& source) {
    if (!source.defined() || source.numel() != 1)
        throw std::logic_error("scalar transfer requires exactly one element");
    if (!source.device().is_cuda()) return source.item<T>();
    return transfer_prepared_tensor(source, torch::Device(torch::kCPU)).item<T>();
}

// One funded pageable allocation per component storage layout. CUDA pinning is
// confined to the boot-owned transport buffers; masters never create device
// page-table storage while another job is executing.
class HostWeightSlab {
public:
    static std::shared_ptr<HostWeightSlab> make(std::size_t bytes,
                                               std::shared_ptr<HostStorageClaim> lifetime = {}) noexcept;
    static std::size_t aligned_bytes(std::size_t bytes);
    HostWeightSlab(const HostWeightSlab&) = delete;
    HostWeightSlab& operator=(const HostWeightSlab&) = delete;
    ~HostWeightSlab();

    std::uint8_t* take(std::size_t n) noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] std::uint8_t* data() const noexcept { return p_; }
    [[nodiscard]] const void* accounting_owner() const noexcept {
        return lifetime_ ? lifetime_->accounting_owner() : nullptr;
    }
    [[nodiscard]] bool contains(const void* pointer) const noexcept;
    [[nodiscard]] std::size_t used() const noexcept {
        return used_.load(std::memory_order_relaxed);
    }
    // Call after the slab's final contents have been populated and before
    // publication for repeated GPU restores.
    void stabilize_numa() noexcept;
    // Pre-fault the whole slab (MADV_POPULATE_WRITE) so a producer writing
    // it row by row never stalls on page faults; run it on a helper thread
    // while the producer computes. Advisory.
    void populate() noexcept;
private:
    HostWeightSlab() = default;
    std::shared_ptr<HostStorageClaim> lifetime_;
    std::uint8_t* p_ = nullptr;
    std::size_t cap_ = 0;
    std::atomic<std::size_t> used_{0};
    std::atomic<bool> numa_stabilized_{false};
};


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

    // Reserve one complete storage layout before worker fan-out. Pinned and
    // pageable storage use the same capacity and offsets. False means no
    // allocation was obtained; staging never grows an underestimated layout.
    bool reserve_storage(std::size_t bytes);
    using StorageAllocator = std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>;
    void set_storage_allocator(StorageAllocator allocator) { storage_allocator_ = std::move(allocator); }
    // Install before allocating this component's storage.
    void retain_preparation(std::shared_ptr<HostStorageClaim> lifetime);
    // Retain a shared physical source allocation without making another copy.
    void retain_storage(std::shared_ptr<HostWeightSlab> storage);
    void retain_shared_storage(const Weights& source);
    void insert_host(std::string stripped_key, const torch::Tensor& cpu_tensor);

    // Thread-safe placement into declared storage, before bounded source reads.
    [[nodiscard]] torch::Tensor allocate_host(at::IntArrayRef shape, c10::ScalarType dtype);
    // Placement followed by direct conversion into the final storage.
    [[nodiscard]] torch::Tensor stage_host(const torch::Tensor& cpu_tensor,
                                              std::optional<c10::ScalarType> dtype = std::nullopt);

    // Actual allocations, including slab padding and shared external storages.
    // Pool accounting uses these identities rather than this bag's logical bytes.
    void for_each_host_alloc(const HostAllocationVisitor&) const;

    // A DEVICE MIRROR of this bag: every slab uploaded in one copy and each
    // tensor returned as a view into it (tensors outside a slab are uploaded
    // on their own). The GPU LoRA bake reads a stack's factors ~20,000 times
    // per UNet; uploading them one pageable copy at a time was 1.9 s of the
    // bake. Device bytes = device_mirror_bytes(), which the bake's device
    // plan must declare. Storage is the caller's for the map's lifetime.
    struct DeviceMirror {
        std::unordered_map<std::string, torch::Tensor> tensors;
        std::vector<torch::Tensor> storage;
    };
    // `cast`: floating tensors are converted to this dtype on the card, one
    // kernel per slab, so a reader needing that dtype does no per-tensor
    // cast (the GPU bake merges in fp32; ~20,000 small casts per bake were
    // its CPU wall on maltose). Charged at raw + cast bytes.
    // `account` charges the transient host packing buffer (loose-tensor
    // bags) to a host pool for as long as it exists; the claim is released
    // when the upload has finished with it.
    using HostAccount = std::function<std::shared_ptr<HostStorageClaim>(std::size_t, const void*)>;
    [[nodiscard]] DeviceMirror device_mirror(torch::Device device,
                                             std::optional<c10::ScalarType> cast = std::nullopt,
                                             const HostAccount& account = {}) const;
    // This bag's own slabs (for populate()).
    [[nodiscard]] const std::vector<std::shared_ptr<HostWeightSlab>>& storage_slabs() const noexcept { return slabs_; }
    [[nodiscard]] std::size_t device_mirror_bytes(std::optional<c10::ScalarType> cast = std::nullopt) const;
    // The dtype device_mirror(cast) holds `key` in (nullopt: not mirrored),
    // by the same slab / packed-group / per-tensor rules, so a planner can
    // price a read of the mirror as the executor pays it.
    [[nodiscard]] std::optional<c10::ScalarType> device_mirror_dtype(const std::string& key,
        std::optional<c10::ScalarType> cast = std::nullopt) const;

    // CONVERT SELECTED ENTRIES ONCE, AT CAPTURE, instead of on every load.
    //
    // A family whose module wants a tensor at a dtype the checkpoint does not
    // store it at pays a HOST-side `.to()` per tensor per load. Measured on the H3
    // DiT: 102 tensors upcast f16->fp32 on every materialise, costing 638-771 ms
    // against 159 ms of actual transfer, i.e. the conversion was four times the
    // copy it was feeding.
    //
    // The master is built once and read many times, so the conversion belongs
    // here. `pred` picks the keys by name; the result uses the same funded
    // pageable storage as the rest of the master. Call before
    // finalize(), or after -- bytes_ is recomputed either way.
    void retype_if(const std::function<bool(const std::string&)>& pred,
                   c10::ScalarType to);

    // Rename entries in place, before publication: `fn` returns the new key, or
    // nullopt to keep the old one. Tensors and storage are untouched. Two
    // entries landing on one key throw -- keeping either would silently drop
    // the other. Used to normalise LoRA key conventions once, at capture.
    void rename_keys(const std::function<std::optional<std::string>(const std::string&)>& fn);

    // Loader-internal: freeze. Computes `bytes_`. Subsequent `insert`
    // calls are still mechanically possible but logically a bug.
    void finalize();

    // Full SHA-256 over sorted keys, each tensor's dtype/shape and EVERY byte.
    // Memoized for this immutable bag; representation changes invalidate it.
    // No label/path enters the digest, so identical components share residency.
    ComponentPayloadHash content_payload() const;

    // --- Read API (all noexcept, safe for concurrent reads) ---
    const std::string&    label()       const noexcept { return label_; }
    const std::string&    prefix()      const noexcept { return prefix_; }
    c10::ScalarType       dtype()       const noexcept { return dtype_; }
    int                   home_node()   const noexcept { return home_node_; }
    std::size_t           bytes()       const noexcept { return bytes_; }
    std::size_t           param_count() const noexcept { return params_.size(); }
    // Counts this bag's mutations (insert, rename, retype: every change that invalidates its digest), for
    // memos of what it holds (plan::layout_of).
    std::uint64_t         revision()    const noexcept { return revision_; }

    // Storage after casting floating tensors; integer buffers retain their dtype.
    std::size_t bytes_as(c10::ScalarType target_dtype) const;
    // The logical bytes of the tensors whose (stripped) key starts with `key_prefix` ("" = every tensor): a
    // component's streamed blocks, or one part of its upload.
    std::size_t bytes_under(std::string_view key_prefix) const;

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
    // Declared first so storage is destroyed before its preparation claim.
    std::shared_ptr<HostStorageClaim> preparation_lifetime_;
    StorageAllocator storage_allocator_;
    struct DigestCache;
    void invalidate_digest();
    std::shared_ptr<DigestCache> digest_cache_;
    std::uint64_t revision_ = 0;
    std::string                                    label_;
    std::string                                    prefix_;
    c10::ScalarType                                dtype_;
    int                                            home_node_;
    std::size_t                                    bytes_ = 0;
    std::unordered_map<std::string, torch::Tensor> params_;
    // The master's funded pageable buffers. Each tensor in params_ is a view
    // into one of them, and each slab outlives
    // this object if any of its views does.
    std::vector<std::shared_ptr<HostWeightSlab>>   slabs_;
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
// PHASE A for a BLOCK-STREAMED component: capture straight from the FILE.
//
// capture_module_to_host cannot serve these -- it walks named_parameters() of a
// module that never holds all its blocks, so it would snapshot whichever one was
// seated. This reads every tensor under `prefix` once, keyed by its FULL file key
// so the streaming loop's lookups are unchanged.
//
// AT FILE DTYPE, deliberately: packed NVFP4 stays u8, fp8 stays fp8. The purpose
// is to replace the mmap as the streaming SOURCE, not to re-quantise -- the
// per-block dequant still happens on the GPU exactly as before, just fed from RAM.
//
// DEFINED in component_model.hpp, which already owns both this vocabulary and
// SafetensorsFile; weights.hpp must not take that dependency. Deliberately NOT
// forward-declared here: a 4-arg declaration alongside that file's 5-arg
// definition (with its `ready` default) makes every 4-arg call ambiguous.

inline Weights capture_module_to_host(torch::nn::Module& m,
                                      std::string label,
                                      c10::ScalarType dt,
                                      Weights::StorageAllocator allocator) {
    torch::NoGradGuard ng;
    const std::string label_copy = label;
    Weights w(std::move(label), /*prefix=*/"", dt, /*home_node=*/-1);
    w.set_storage_allocator(std::move(allocator));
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
    // Fund one pageable slab from the complete final host layout, then capture
    // tensor views into it. Restores use the boot-owned pinned transport ring.
    const auto host_bytes_of = [](const torch::Tensor& t) -> std::size_t {
        return static_cast<std::size_t>(t.numel())
             * static_cast<std::size_t>(c10::elementSize(t.scalar_type()));
    };
    std::size_t want = 0;
    const auto add_storage = [&](const torch::Tensor& tensor) {
        const auto bytes = HostWeightSlab::aligned_bytes(host_bytes_of(tensor));
        if (want > SIZE_MAX - bytes) throw std::overflow_error("captured host storage size overflow");
        want += bytes;
    };
    for (const auto& kv : m.named_parameters(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        add_storage(t);
    }
    for (const auto& kv : m.named_buffers(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        add_storage(t);
    }
    // Per-tensor 256-byte alignment slack, so the sizing pass cannot come up
    // short and spill tensors onto the pageable fallback.
    if (!w.reserve_storage(want)) throw std::runtime_error("captured host storage allocation failed");
    const auto to_host = [&host_bytes_of, &w](const torch::Tensor& t) {
        // D2H phase (io_meter): capturing a live module back to host is the
        // only device->host bulk move on the load paths, and it is what a
        // module-captured master (the encoders, the VAEs) pays at capture.
        IoScope _io(IoPhase::D2H, host_bytes_of(t));
        return w.stage_host(t.detach());
    };
    std::size_t stripped = 0;
    for (const auto& kv : m.named_parameters(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined()) continue;
        if (t.numel() == 0) { ++stripped; continue; }
        w.insert(kv.key(), to_host(t));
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
        w.insert(kv.key(), to_host(t));
    }
    w.finalize();
    return w;
}

// Allocate the exact prepared representation, including floating statistics,
// integer indices and channel-last strides, then DMA directly into it.
inline LoadStats restore_module_from_host(torch::nn::Module& m, const Weights& w,
                                          torch::Device dev, c10::ScalarType dt) {
    torch::NoGradGuard ng;
    std::vector<std::pair<torch::Tensor, const torch::Tensor*>> bindings;
    const auto validate = [&](const auto& named) {
        for (const auto& kv : named) {
            const auto& target = kv.value();
            if (!target.defined() || target.numel() == 0) continue;
            const auto* source = w.get(kv.key());
            if (!source || !source->defined() || source->sizes() != target.sizes() ||
                !source->device().is_cpu() || !source->is_non_overlapping_and_dense() ||
                (!target.is_floating_point() && source->scalar_type() != target.scalar_type()))
                throw std::logic_error("prepared module storage disagrees with target: " + kv.key());
            bindings.emplace_back(target, source);
        }
    };
    validate(m.named_parameters(true));
    validate(m.named_buffers(true));
    const auto t_alloc0 = std::chrono::steady_clock::now();
    for (auto& [target, source] : bindings)
        bind_inference_tensor(target, at::empty_strided(source->sizes(), source->strides(),
            at::TensorOptions().device(dev).dtype(source->scalar_type())));
    const double alloc_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_alloc0).count();
    // load_into DMAs through PinnedStagingRing::copy_h2d and reports
    // missing/unused, so a master that disagrees with its module says so.
    // The stats come back rather than being dropped: the caller is the only
    // place that knows how long the copy took, so it is the only place that
    // can turn "N bytes, M transfers, K conversions" into a link rate.
    LoadStats st = w.load_into(m, dev, dt);
    st.alloc_ms = alloc_ms;
    return st;
}

// Shared, memoized full-content payload for component residency and bakes.
inline ComponentPayloadHash component_payload(const Weights& weights) {
    return weights.content_payload();
}
// Shared preparation retains no cache ownership or independent byte budget.
// Live masters remain owned and charged by their normal model-pool entries.
// Producers publish their components before waiting for other producers.
class WeightPreparation {
public:
    struct Result { std::shared_ptr<Weights> weights; ComponentPayloadHash payload; };
    static WeightPreparation claim(std::string domain, std::string source_identity,
                                   ComponentPayloadHash known_payload = {});
    // Read-only physical reuse snapshot. Never becomes a producer or waits for
    // one; callers must retain the returned weights while spending the quote.
    static std::optional<Result> lookup(const std::string& domain, const std::string& source_identity,
                                        ComponentPayloadHash known_payload = {});
    ~WeightPreparation();
    WeightPreparation(WeightPreparation&&) noexcept = default;
    WeightPreparation& operator=(WeightPreparation&&) = delete;
    WeightPreparation(const WeightPreparation&) = delete;
    WeightPreparation& operator=(const WeightPreparation&) = delete;
    [[nodiscard]] bool producer() const noexcept { return producer_; }
    Result get() const;
    std::optional<Result> ready() const;
    void publish(std::shared_ptr<Weights> weights, ComponentPayloadHash payload);
private:
    struct State;
    WeightPreparation(std::shared_ptr<State> state, bool producer)
        : state_(std::move(state)), producer_(producer) {}
    std::shared_ptr<State> state_;
    bool producer_ = false;
};

}  // namespace foxburrow
