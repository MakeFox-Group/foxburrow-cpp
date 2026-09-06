#pragma once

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

// ONE PAGE-LOCK PER MASTER. NEVER ONE PER TENSOR.
//
// Page-locking is cheap in bytes and expensive in COUNT. Every cudaHostAlloc
// is a separate driver-tracked mapping, and the per-tensor `pin_memory()` this
// class replaces made one for every parameter in every host master: measured on
// maltose 2026-09-05, 54,488 page-locked mappings holding 549 GiB, against a
// pool that believed it held 590 GiB of models. Three separate diseases, all
// from the granularity:
//
//   1. THE COUNT ITSELF. 54k driver mappings make the driver's own bookkeeping
//      crawl — nvidia-smi took tens of seconds, and every CUDA call on the box
//      paid the same walk. The owner's rule, verbatim: ~50 pins of 5 GiB is
//      fine, 900,000 tiny pins is not.
//
//   2. POWER-OF-TWO WASTE. Per-tensor pin_memory() goes through PyTorch's
//      CachingHostAllocator, which rounds every block up to a power of two. An
//      SDXL checkpoint averages ~2.6 MiB per tensor, so a 2.1 MiB weight took a
//      4 MiB block. The pool's byte accounting counted the tensor; the kernel
//      charged the block.
//
//   3. EVICTION FREED NOTHING. That allocator serves from a free list and
//      NEVER returns a segment to the OS. Dropping a master returned its blocks
//      to torch's cache, not to the machine — so the host pool's evictions,
//      which exist precisely to bound host memory, could not move the number
//      the kernel reports. That is what let a 590 GiB pool sit on a 755 GiB box
//      with 92 GiB available and every load crawling.
//
// One slab per master fixes all three at once: one mapping, no rounding, and
// cudaFreeHost on the last reference so an eviction actually gives the RAM
// back. Tensors are VIEWS into the slab, and the slab dies with the last view.
//
// Falls back to pageable memory when page-locking is refused — a slow master,
// never a failed load.
class PinnedHostSlab {
public:
    // nullptr when `bytes` is 0 or page-locking was refused.
    static std::shared_ptr<PinnedHostSlab> make(std::size_t bytes) noexcept;

    PinnedHostSlab(const PinnedHostSlab&)            = delete;
    PinnedHostSlab& operator=(const PinnedHostSlab&) = delete;
    ~PinnedHostSlab();

    // Bump-allocate `n` bytes, 256-byte aligned (DMA-friendly, and it keeps
    // every tensor's base independently addressable). Returns nullptr when the
    // slab is exhausted — the caller falls back to a pageable tensor rather
    // than starting a second slab, so the one-mapping-per-master rule holds.
    //
    // THREAD-SAFE (lock-free CAS): the SDXL checkpoint loader fills one bag
    // from several worker threads at once, and each must be able to place its
    // own tensor without a mutex on the hot loop.
    std::uint8_t* take(std::size_t n) noexcept;

    [[nodiscard]] std::size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] std::size_t used() const noexcept {
        return used_.load(std::memory_order_relaxed);
    }

    // Process-wide census, for the tripwire that keeps this fixed FOREVER:
    // these two must stay in the tens/hundreds and the low hundreds of GiB.
    static std::size_t live_slabs() noexcept;
    static std::size_t live_bytes() noexcept;
    // Time OUR OWN page-locking (the slabs), separately from torch's: this is
    // the cost the master-capture path pays, and the number to watch when
    // judging whether one big pin beats many small ones.
    static std::int64_t alloc_us() noexcept;
    static std::int64_t free_us() noexcept;
    // Monotonic count of page-lock requests the driver REFUSED even after a
    // cache reclaim. This is the honest "the host is actually out" signal —
    // unlike a low MemAvailable, which is the designed steady state on a box
    // whose whole job is holding a large resident pool. The host monitor sheds
    // masters only when this MOVES.
    static std::size_t refusals() noexcept;

    // How many slabs one master may hold. The point of this class is that the
    // number is SMALL; the halving retry in Weights::reserve_pinned exists so
    // a fragmented host degrades to a handful of slabs instead of falling off
    // a cliff to fully pageable, never so a master grows a mapping per tensor.
    static constexpr std::size_t kMaxSlabsPerMaster = 8;
    static constexpr std::size_t kMinSlabBytes      = std::size_t(64) << 20;

private:
    explicit PinnedHostSlab(std::uint8_t* p, std::size_t cap) noexcept
        : p_(p), cap_(cap) {}
    std::uint8_t*            p_   = nullptr;
    std::size_t              cap_ = 0;
    std::atomic<std::size_t> used_{0};
};

// What PyTorch's caching host allocator is holding right now. It is the one
// pinning path we do not own — every `.pin_memory()` and every non-blocking
// D2H destination lands there — and it never returns a segment to the OS on
// its own, so it is also the one that can quietly accumulate. It reports
// itself cheaply (an internal counter read, no /proc scan, no kernel lock),
// which is what makes it safe to sample beside a live allocator.
struct PinnedHostCensus {
    std::size_t blocks      = 0;   // page-locked blocks it holds (in use + cached)
    std::size_t bytes       = 0;
    std::size_t idle_blocks = 0;   // cached and reclaimable RIGHT NOW
    std::size_t idle_bytes  = 0;
    // WHAT PAGE-LOCKING ACTUALLY COSTS IN TIME. cudaHostAlloc is not a
    // bookkeeping call: the driver has to pin and map every page, so the cost
    // scales with BYTES, and cudaHostFree scales the same way. The allocator
    // has always tracked this and we were not reading it.
    std::int64_t alloc_us    = 0;  // cumulative time inside cudaHostAlloc
    std::int64_t alloc_calls = 0;
    std::int64_t alloc_max_us= 0;  // worst single call
    std::int64_t free_us     = 0;  // cumulative time inside cudaHostFree
    std::int64_t free_calls  = 0;
};
[[nodiscard]] PinnedHostCensus pinned_host_census() noexcept;

// RECOVERY, not just a diagnosis.
//
// Returns every cached-but-unreferenced page-locked block held by PyTorch's
// caching host allocator to the OS (its empty_cache: process the pending
// events, then cudaFreeHost the free lists). Live tensors are untouched, so
// this is safe to call at any time from any thread.
//
// Called from two places, and both matter: the point of PAIN — a master that
// cannot get its slab retries after this — and the host monitor's periodic
// guard. Without it the daemon could sit on hundreds of GiB of page-locked
// cache that no eviction could reach, which is exactly the state that took
// maltose out of production on 2026-09-05. Rate-limited internally (the free
// list can be tens of thousands of blocks and each cudaFreeHost is a driver
// call), except when `force` is set by an allocation that has already failed.
// Returns bytes handed back. Never throws.
std::size_t reclaim_pinned_host(const char* why, bool force = false) noexcept;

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

    // THE PAGE-LOCKED PATH, and the only one a capture should use.
    //
    // reserve_pinned() takes ONE slab for the whole master (see
    // PinnedHostSlab); insert_pinned() copies each tensor into it and stores a
    // view. Callers do a sizing pass first, then reserve, then insert. A
    // caller that skips reserve_pinned — or whose slab could not be had, or
    // that under-sized it — still works: insert_pinned falls back to an
    // ordinary pageable clone for whatever does not fit, so the master is
    // slower and never wrong. Returns false when no slab was obtained.
    // Not necessarily ONE slab: if the host is too fragmented to hand over
    // `bytes` in one piece, this halves the request and retries, so a tight
    // box degrades to a handful of slabs rather than dropping the whole
    // master to pageable. Bounded by kMaxSlabsPerMaster — the invariant is
    // "a small number of big pins", never one per tensor. Appending is NOT
    // thread-safe against concurrent stage_pinned: reserve before the fan-out.
    bool reserve_pinned(std::size_t bytes) noexcept;
    void insert_pinned(std::string stripped_key, const torch::Tensor& cpu_tensor);

    // The slab half of insert_pinned, WITHOUT the map write: copies the tensor
    // into this master's page-locked slab and returns a view of it, or returns
    // an owning pageable clone when there is no room. Thread-safe, so a
    // multi-threaded loader can place bytes in parallel and emplace the
    // results into the bag serially afterwards (the SDXL checkpoint loader
    // does exactly that). The returned tensor keeps the slab alive.
    [[nodiscard]] torch::Tensor stage_pinned(const torch::Tensor& cpu_tensor);

    // Page-locked bytes this master actually holds (0 when it went pageable),
    // and how many slabs carry them (normally 1, at most kMaxSlabsPerMaster).
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;
    [[nodiscard]] std::size_t pinned_slabs() const noexcept;

    // CONVERT SELECTED ENTRIES ONCE, AT CAPTURE, instead of on every load.
    //
    // A family whose module wants a tensor at a dtype the checkpoint does not
    // store it at pays a HOST-side `.to()` per tensor per load -- and the result
    // is pageable, so it also drops off the DMA fast path. Measured on the H3
    // DiT: 102 tensors upcast f16->fp32 on every materialise, costing 638-771 ms
    // against 159 ms of actual transfer, i.e. the conversion was four times the
    // copy it was feeding.
    //
    // The master is built once and read many times, so the conversion belongs
    // here. `pred` picks the keys by name; the result is page-locked like the
    // rest of the master so the load stays on the direct-DMA path. Call before
    // finalize(), or after -- bytes_ is recomputed either way.
    void retype_if(const std::function<bool(const std::string&)>& pred,
                   c10::ScalarType to);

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
    // The master's page-locked buffers (normally exactly one). Every pinned
    // tensor in params_ is a view into one of them, and each slab outlives
    // this object if any of its views does.
    std::vector<std::shared_ptr<PinnedHostSlab>>   slabs_;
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
    // PAGE-LOCK WHAT WE CAPTURE. `.to(kCPU)` lands in ordinary pageable memory,
    // so every master captured from a live module -- the text encoders, the
    // VAEs, anything restored rather than read from a file -- was a pageable
    // H2D source, and each restore had to be staged through the pinned ring
    // instead of DMA'd straight to the card.
    //
    // Measured once the FILE-captured masters were pinned and the gap showed:
    // CLIP-G moved 1325 MiB at 4.48 GB/s, CLIP-L at 3.46, the VAE at 1.99,
    // while H3's pinned DiT reached 13.4 GB/s across the same 15.76 GB/s link.
    // Same hardware, same ring -- the only difference was where the bytes sat.
    //
    // The extra host copy is paid ONCE, at capture. Every later restore is a
    // direct DMA out of page-locked memory. Falls back to pageable when
    // page-locking is refused: slower, never a failed capture.
    //
    // ONE SLAB FOR THE WHOLE MASTER (2026-09-05). This used to be a per-tensor
    // `.pin_memory()`, i.e. one driver mapping and one power-of-two-rounded
    // block per parameter — 54,488 mappings holding 549 GiB on maltose, none of
    // which an eviction could give back (PyTorch's caching host allocator never
    // returns a segment). Size first, page-lock once, then copy each tensor in
    // as a view. See PinnedHostSlab.
    const auto host_bytes_of = [](const torch::Tensor& t) -> std::size_t {
        return static_cast<std::size_t>(t.numel())
             * static_cast<std::size_t>(c10::elementSize(t.scalar_type()));
    };
    std::size_t want = 0, n_pinned = 0;
    for (const auto& kv : m.named_parameters(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        want += host_bytes_of(t); ++n_pinned;
    }
    for (const auto& kv : m.named_buffers(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        want += host_bytes_of(t); ++n_pinned;
    }
    // Per-tensor 256-byte alignment slack, so the sizing pass cannot come up
    // short and spill tensors onto the pageable fallback.
    w.reserve_pinned(want + n_pinned * 256);
    // D2H into a temporary, then straight into the slab: peak host cost is the
    // slab plus ONE tensor, never a second full copy of the model.
    const auto to_host = [&host_bytes_of](const torch::Tensor& t) {
        // D2H phase (io_meter): capturing a live module back to host is the
        // only device->host bulk move on the load paths, and it is what a
        // module-captured master (the encoders, the VAEs) pays at capture.
        IoScope _io(IoPhase::D2H, host_bytes_of(t));
        return t.detach().to(torch::kCPU).contiguous();
    };
    std::size_t stripped = 0;
    for (const auto& kv : m.named_parameters(/*recurse=*/true)) {
        const auto& t = kv.value();
        if (!t.defined()) continue;
        if (t.numel() == 0) { ++stripped; continue; }
        w.insert_pinned(kv.key(), to_host(t));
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
        w.insert_pinned(kv.key(), to_host(t));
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
inline LoadStats restore_module_from_host(torch::nn::Module& m, const Weights& w,
                                          torch::Device dev, c10::ScalarType dt) {
    torch::NoGradGuard ng;
    auto alloc = [&](torch::Tensor& t) {
        if (!t.defined() || t.numel() == 0) return;
        const auto td = at::isFloatingType(t.scalar_type()) ? dt : t.scalar_type();
        t.set_data(at::empty(t.sizes(), at::TensorOptions().device(dev).dtype(td)));
    };
    const auto t_alloc0 = std::chrono::steady_clock::now();
    for (auto& kv : m.named_parameters(/*recurse=*/true)) alloc(kv.value());
    for (auto& kv : m.named_buffers(/*recurse=*/true))    alloc(kv.value());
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
