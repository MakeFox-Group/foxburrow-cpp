#pragma once

// Content-addressed shared components as Model<Module> masters.
//
// Drop-in replacement for ComponentModuleCache<HolderT>: same get()/drop()
// signatures, same measurement bracket, same registry entry, same
// inner-refcount DECLINE contract. The difference is that the master is a
// Model<Module> whose per-card DeviceCopy the residency ledger owns directly,
// instead of a second store that can disagree with it.
//
// LIFETIME CONTRACT, and it is not the same as the cache this replaces.
// ComponentModuleCache invoked the loader synchronously inside get() and threw
// it away; a master STORES the loader and re-invokes it on every
// re-materialise after an eviction. So every capture must be BY VALUE and must
// own what it names -- a [&] or a raw pointer to caller state dangles on the
// second load, not the first, which no cold-load test can see. (That is
// exactly the bug the SDXL VAE port shipped; see 4ef8dd1.) All 17 existing
// call sites were audited and already capture owning shared_ptrs by value.

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/numa.hpp"          // AllocSteer — place the SURVIVING master
#include "foxburrow/residency.hpp"
#include "foxburrow/safetensors.hpp"   // capture_file_to_host
#include "foxburrow/stage_bus.hpp"     // ComponentLoadScope for the host-master build
#include "foxburrow/shared_module_guard.hpp"   // publish_writer_fence at the tail of materialise

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include "foxburrow/broker.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"         // masters live in ModelPool, not here
#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/pcie_topology.hpp"

namespace foxburrow {

// See the declaration in weights.hpp for why streamed components need this
// instead of capture_module_to_host.
// `ready` selects WHICH form the master holds, and the choice is per-consumer:
//
//   ready=false  materialize()       -- FILE dtype, packed NVFP4/fp8 preserved.
//                For sources that DMA raw bytes and dequant on the GPU
//                (Qwen3's block loader).
//   ready=true   materialize_ready() -- converted to `dt`, i.e. exactly what
//                BlockPrefetcher asks the file for. Holding the file form here
//                would move a per-block CPU convert onto the hot path, which is
//                the cost materialize_ready's own memo exists to avoid.
inline Weights capture_file_to_host(SafetensorsFile& f, std::string_view prefix,
                                    std::string label, c10::ScalarType dt,
                                    bool ready = false) {
    const std::string label_for_log = label;
    Weights w(std::move(label), std::string(prefix), dt, f.home_node());
    std::size_t n = 0;
    std::size_t pinned = 0;   // zero-copy branch only; the slab reports itself
    const auto file_keys = f.keys();   // keys() returns BY VALUE; one copy, reused
                                       // by the sizing pass and the main loop

    // STEER THE SURVIVOR, NOT ONLY THE TRANSIENT — BUT ONLY WHEN THERE IS ONE.
    //
    // On the zero-copy branch below (f.host_pinned() && !ready) the master IS the
    // file's data section, which the AllocSteer in SafetensorsFile::open already
    // steered; there is nothing here to place, and AllocSteer(0) returns before
    // it opens a single sysfs file. Only the COPYING branch allocates, and what
    // it allocates OUTLIVES the file — so on ready=true masters and on the
    // pin-failed-at-read-time fallback, this is what decides the node.
    //
    // Both conditions are LOOP-INVARIANT, so it is decided once. Never inside
    // the loop: an AllocSteer ctor is ~100-220 us of sysfs and this loop runs
    // 1,600-8,635 times.
    const bool zero_copy = f.host_pinned() && !ready;
    std::size_t copy_bytes = 0;
    if (!zero_copy) {
        // From the parsed header — no guessed size. materialize_ready converts to
        // `dt`, so the master's bytes are numel * elementSize(dt), NOT the file's
        // byte count when the stored dtype differs (the packed fp8/NVFP4 case).
        const std::size_t esz = static_cast<std::size_t>(c10::elementSize(dt));
        for (const auto& k : file_keys) {
            if (k.size() < prefix.size() ||
                k.compare(0, prefix.size(), prefix) != 0) continue;
            const auto e = f.get(k);
            if (!e) continue;
            if (!ready) { copy_bytes += e->bytes; continue; }
            std::size_t numel = 1;
            for (const auto d : e->shape) numel *= static_cast<std::size_t>(d);
            copy_bytes += numel * esz;
        }
    }
    const numa::AllocSteer steer(copy_bytes);   // no-op at 0 bytes

    // ONE PAGE-LOCK FOR THE WHOLE MASTER, taken here from the sizing pass
    // above (2026-09-05). The copying branch below used to `pin_memory()`
    // EVERY TENSOR, i.e. one driver mapping and one power-of-two-rounded block
    // each: 54,488 mappings holding 549 GiB on maltose, none of it returnable
    // to the machine when the pool evicted the master. The zero-copy branch
    // never had this disease — the file's data section is already one
    // page-locked buffer — and this gives the copying branch the same shape.
    // Slack for the per-tensor 256-byte alignment inside the slab.
    if (!zero_copy && copy_bytes > 0) {
        std::size_t n_keys = 0;
        for (const auto& k : file_keys)
            if (k.size() >= prefix.size() && k.compare(0, prefix.size(), prefix) == 0)
                ++n_keys;
        w.reserve_pinned(copy_bytes + n_keys * 256);
    }

    for (const auto& k : file_keys) {
        if (k.size() < prefix.size() || k.compare(0, prefix.size(), prefix) != 0) continue;
        // materialize(), NOT materialize_ready(): the latter converts to an
        // inference dtype, which would unpack NVFP4/fp8 and defeat the point.
        //
        // .clone() ON BOTH BRANCHES, and it is the whole point. materialize()
        // returns a from_blob VIEW into the file's buffer whose deleter holds
        // the SafetensorsFile alive; inserting that view made the "master" a
        // hat on the file -- ~1,600 tensor deleters keeping a multi-GiB
        // SafetensorsFile resident for as long as the master lived, which is
        // exactly the retained-file design the master exists to replace. The
        // master OWNS its bytes. The file is transient input to this call and
        // dies when the caller drops it.
        // PINNED, not merely owned. This was .clone(), which allocates through
        // the default CPU allocator -- i.e. PAGEABLE memory -- and every H2D
        // out of this master then runs at pageable speed. Measured on the H3
        // bf16 DiT: 737 MiB blocks moving at 3.73 GB/s on a Gen3 x16 link whose
        // practical ceiling is ~12 GB/s, which put 207 ms of transfer against
        // 20 ms of compute and made a 20-step HQ clip ~215 s of almost pure
        // PCIe wait. Pageable H2D at ~1/3 of link rate is the textbook
        // signature and it is exactly what we had.
        //
        // pin_memory() ALSO replaces the clone rather than following it:
        // materialize() hands back a from_blob view into the file's buffer, and
        // pin_memory() copies that view into fresh page-locked memory. One copy
        // instead of two, and the result owns its bytes just as the clone did,
        // so "the master owns its bytes, the file dies" still holds.
        //
        // Falls back to clone() if pinned memory cannot be had. Page-locking is
        // a finite system resource and a burrow holding many masters can exhaust
        // it; a pageable master is slow, while a throw here would fail the load
        // outright.
        auto src_t = ready ? f.materialize_ready(k, dt) : f.materialize(k);
        at::Tensor host_t;
        if (f.host_pinned() && !ready) {
            // NO COPY. THE FILE'S DATA SECTION IS ALREADY THE PINNED CACHE.
            //
            // This used to pin_memory() every tensor, which allocated a second
            // full-size page-locked buffer and copied the whole model into it
            // while the first was still live -- peak host cost TWICE the file,
            // 96 GiB for the 48 GiB bf16 text encoder, which does not fit the
            // 64 GB video host at all.
            //
            // open() now reads straight into page-locked memory, so the bytes
            // materialize() hands back are already exactly what the DMA engine
            // wants. Taking the view is the whole capture: one allocation for
            // the model, no copy, and the H2D is still a direct DMA.
            //
            // The view keeps the file alive (materialize's deleter holds it),
            // and that is now CORRECT rather than the leak the old comment
            // warned about: the buffer IS the master's storage. What the file
            // carries besides it -- the index, the header map -- is kilobytes
            // against gigabytes.
            host_t = src_t;
            pinned += static_cast<std::size_t>(src_t.numel()) * src_t.element_size();
        } else {
            // Fallback: page-locking was refused at read time, or `ready` asked
            // for a dtype conversion whose result is a fresh pageable tensor.
            // Copy into the master's ONE page-locked slab (never a per-tensor
            // pin — see the reserve above) so the upload still DMAs directly.
            // insert_pinned degrades to a pageable clone by itself when no slab
            // was obtained, so there is nothing to catch here.
            const std::size_t nb =
                static_cast<std::size_t>(src_t.numel()) * src_t.element_size();
            w.insert_pinned(k, src_t);
            pinned += nb;
            ++n;
            continue;
        }
        w.insert(k, std::move(host_t));
        ++n;
    }
    w.finalize();
    // Page-locked bytes reported from what the SLAB actually holds, not from
    // what the loop hoped to pin: insert_pinned degrades to pageable on its
    // own, and a master that silently went pageable must say so. The
    // zero-copy branch pins nothing of its own (it views the file's buffer),
    // so `pinned` still carries that case.
    spdlog::info("weights: captured {} tensor(s) under '{}' -> {:.0f} MiB host master "
                 "({:.0f} MiB page-locked in {} slab; the source file is released)",
                 n, prefix, w.bytes() / (1024.0 * 1024.0),
                 (zero_copy ? pinned : w.pinned_bytes()) / (1024.0 * 1024.0),
                 zero_copy ? std::string("the file's")
                           : std::to_string(w.pinned_slabs()));
    return w;
}

template <typename HolderT>
class ComponentModel final : public Model<HolderT> {
public:
    // The loader gains the component's HOST MASTER as a 4th argument.
    //
    // Non-streaming families ignore it -- they fill the module from the file and
    // the master is captured from the module afterwards. STREAMING families point
    // their block source at it instead of at a raw SafetensorsFile*, which is
    // what makes "stream from the cache, not from disk" a property of the MODEL
    // rather than of which function the caller happened to reach for.
    //
    // nullptr when this component has no master (the family opted into neither
    // BuildFn nor HostFn), which is the pre-existing behaviour for everything
    // that has not been converted.
    // OWNING, not a raw pointer.
    //
    // A streaming loader RETAINS this for the life of the device copy (LTX's
    // set_stream_host, Wan/Z-Image/Flux2's set_host_src) and dereferences it for
    // every block of every step. As a raw pointer its lifetime was the pool's:
    // ModelPool::evict_to_fit_ erasing the master destroyed the Weights while a
    // lane was still reading them -- silent garbage, real stage durations, noise
    // output. Handing over a shared_ptr makes the master outlive any consumer
    // that kept it, so host eviction stays free to run and correctness no longer
    // depends on eviction ORDER.
    using LoadFn = std::function<void(HolderT&, torch::Device, c10::ScalarType,
                                      const std::shared_ptr<const Weights>&)>;

    // Build the master FROM THE SOURCE FILE rather than by capturing a module.
    //
    // capture_module_to_host walks named_parameters(), which is the wrong
    // instrument for a block-streamed component: the module never holds all its
    // blocks at once, so a capture snapshots whichever one happened to be seated.
    // A streamed master is read once from the file, covering EVERY block, at file
    // dtype -- packed NVFP4/fp8 stay packed, because the point is to replace the
    // mmap as the streaming source, not to re-quantise.
    using HostFn = std::function<Weights(torch::Device, c10::ScalarType)>;

    // OPT-IN structure builder — plan §2's phase B, per family.
    //
    // The host master can only replace a file read if something can build the
    // module's SHAPE without the file. LoadFn cannot: it builds structure and
    // fills weights in one opaque call. Rather than split all 17 loaders at
    // once, a family opts in by passing this -- usually one line, e.g.
    // `[](AnimaDiT& m, torch::Device, c10::ScalarType){ m = AnimaDiT(); }` for a
    // fixed architecture, or a config-capturing lambda where the shape comes
    // from the checkpoint (LTX reads dim/layers/heads from its metadata).
    //
    // Absent => that family keeps today's behaviour exactly: LoadFn every time,
    // no master, host_bytes() 0. So conversion is incremental and a family that
    // has not been done cannot regress.
    using BuildFn = std::function<void(HolderT&, torch::Device, c10::ScalarType)>;

    // PER-CARD FINISH, run after BOTH the cold load and a master restore, and
    // ALWAYS after the host master is captured.
    //
    // This is where arch-dependent work goes, and it is not optional bookkeeping
    // -- getting it wrong silently corrupts output. §4: "Quantization is a
    // per-card fork of one master." Anima's DiT calls
    // quantize_fp8(payload, arch), and cosmos_dit keys those scales per-arch
    // precisely "so the 4070S (sm_89) and 5080 (sm_120) instances never
    // cross-use scales". A master is shared by every card and its ContentKey
    // carries no arch, so capturing a QUANTISED module would hand one card's
    // fp8 scales to a different architecture -- no crash, no log line, wrong
    // numbers. The master therefore holds the canonical form and each card
    // re-derives its own quantisation here.
    using FinishFn = std::function<void(HolderT&, torch::Device, c10::ScalarType)>;

    ComponentModel(ContentKey key, ComponentPayloadHash payload, std::string label,
                   std::string family, std::string subkind, c10::ScalarType dtype,
                   double evict_priority,
                   LoadFn loader, std::shared_ptr<std::size_t> min_bytes,
                   BuildFn builder = {}, FinishFn finish = {},
                   std::size_t stream_total_bytes = 0, HostFn host_fn = {})
        : Model<HolderT>(std::move(key)), payload_(payload), label_(std::move(label)),
          family_(std::move(family)), subkind_(std::move(subkind)), dtype_(dtype),
          evict_priority_(evict_priority),
          loader_(std::move(loader)), min_bytes_(std::move(min_bytes)),
          builder_(std::move(builder)), finish_(std::move(finish)),
          stream_total_bytes_(stream_total_bytes), host_fn_(std::move(host_fn)) {}

    // A component that BLOCK-STREAMS says so once, here, and every residency
    // consumer can then tell its working set from its weight total.
    [[nodiscard]] bool streamed() const noexcept override {
        return stream_total_bytes_ > 0;
    }

    // Opt out of copy sharing, per model_base.hpp's own terms: sharing is sound
    // only while the family's guard SERIALISES the forward, so a component whose
    // forward runs concurrently across lanes has to pay for a copy per lane.
    [[nodiscard]] bool needs_private_copy() const noexcept override {
        return private_copy_;
    }
    void set_private_copy(bool v) noexcept { private_copy_ = v; }

    // host_bytes() DELIBERATELY NOT OVERRIDDEN — it falls through to
    // Model<HolderT>'s default, which reports master_->bytes().
    //
    // This class used to hard-code `return 0`, with a long comment arguing the
    // zero was a MEASUREMENT: the loader materialises straight to the device, so
    // the only host-side residue is a closure and an mmap, and mmap pages are
    // reclaimable page cache the pool has no business budgeting.
    //
    // That was true of the code as it stood and is now the thing being fixed. A
    // converted family (one that passes a BuildFn) captures a real host master,
    // and the override would have hidden it: the Anima VAE held a full Weights
    // bag while the pool total read 0.00 GiB. An unconverted family has no
    // master, so the default returns 0 anyway -- the honest zero, without a
    // hard-coded one that outlives its own justification.


    // DECLINE on the INNER torch holder's refcount. Callers adopt the module out
    // of the DeviceCopy (`copy.as<HolderT>()`), so the OUTER shared_ptr stays
    // unique -- the generic outer-pointer test in Model<> would report 0 holders
    // while a forward was running on these weights and free them mid-flight.
    [[nodiscard]] std::size_t holders_on(const Gpu& g) const noexcept override {
        // SUM over every lane slot's copy on the card: a per-lane (streamed /
        // private) component has one copy per lane, and lane 0's count says
        // nothing about a forward running on lane 1's copy.
        std::size_t n = 0;
        for (const auto& c : this->copies_on(g)) n += inner_holders_of<HolderT>(c);
        return n;
    }

    const std::string& label() const noexcept { return label_; }

    // ONE key space. The base composes its owner name from the SUBKIND ENUM's
    // spelling ('sdxl_clip_l'); residency composes tenants from the
    // REGISTRATION string this instance was created with ('clip_l' for SDXL).
    // The mismatch made every Ledger-side lookup keyed by residency tenants
    // silently miss SDXL components — measured as GENERATION DISAGREEMENT
    // ledger=0, which also falsified the pin transfer's clean scores. The
    // owner name is now the exact residency composition from the exact
    // registration strings: one spelling, everywhere, for every family.
    [[nodiscard]] std::string alloc_owner_name() const override {
        return component_tenant(label_, subkind_);
    }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(this->alloc_owner_ref());
        const torch::Device device = g.device();

        auto model = std::make_shared<HolderT>();
        // Bracket the load with the per-process allocated_bytes counter (NOT
        // cudaMemGetInfo -- system-wide + races other procs). The loader
        // allocates storage + DMAs the weights and syncs internally; floor the
        // delta with the exact module footprint so a pool with free blocks
        // can't undercount.
        // Snapshot the loader + floor for THIS materialise — a concurrent get()
        // for the same key may be installing a newer pair (see refresh_loader).
        const LoadParams lp = load_params_();
        const auto& loader    = lp.loader;
        const auto& min_bytes = lp.min_bytes;
        const auto before = allocated_bytes_on(device);
        // DISK-LOADER GATE. `loader` is the multi-GiB read off the mmap, and this
        // is the path EVERY non-SDXL family materialises through — Z-Image,
        // Flux2, Anima, Wan, LTX, the VAEs. The gate originally wrapped
        // FileCache::get, which served exactly those; FileCache was deleted and
        // the permit went with it, leaving `max_parallel_loads` governing only
        // the SDXL checkpoint pool and the VLM while the header still advertised
        // whole-daemon coverage. Model::on()'s latch does not substitute: it
        // serialises the same model on the same CARD, so four cards cold-loading
        // one DiT issued four unbounded concurrent reads.
        //
        // Held across the loader only. The GPU phase below (sync, accounting,
        // registration) is not disk work, and holding a permit through it would
        // shrink effective read concurrency for no benefit.
        // PHASE B when this family has opted in AND a master exists: build the
        // shape and DMA the host master into it. No gate permit -- there is no
        // disk read to bound. This is the whole point of the master: a VRAM
        // eviction costs an H2D, not a re-read plus a re-parse plus a re-convert.
        // HOST MASTER for a streamed component: built from the file ONCE, before
        // the loader runs, so the loader can point its block source at RAM.
        //
        // install_master_once() is single-flight across ALL CARDS. The plain
        // check-then-set this replaced was guarded only by ensure_locked_'s
        // PER-CARD latch, so two cards both saw no master, both built one, and
        // both assigned -- freeing the loser's Weights while `master().get()`
        // below had already handed the raw pointer to the family loader.
        // ---- LIFETIME AND TENANT, FOR EVERY FAMILY, AT ONE PLACE ----------
        //
        // Section 0.1: one loading path, every engine, no exceptions. Families
        // that route through allocate_storage_on got both of these for free;
        // the ones that build their device tensors themselves -- H3 and LTX
        // hand-place mixed fp8/NVFP4/bf16 triples, which no uniform walk can
        // reproduce -- got neither, and nothing about their loop needed to be
        // different for that to be true. This store is the one thing on BOTH
        // paths, and it is the only place that knows the label, so it is where
        // the two scopes belong.
        //
        // WITHOUT THE LIFETIME, a family loader inherits whatever the enclosing
        // stage set, which is Transient. That is not a tidiness point: measured
        // on Glucose, ~12 GiB of H3 DiT tagged Transient was served out of a
        // ~384 MiB lane band, missed, and fell through to the stock allocator on
        // a card whose arena holds 30 GiB. The stage then OOM'd against 336 MiB
        // of driver memory, twice, before a third attempt happened to fit.
        //
        // WITHOUT THE TENANT, the bytes are anonymous while residency files them
        // under component_tenant(label, subkind), so pin_tenant finds nothing.
        // Every H3 component logged "unpin found NO slot for tenant" on the way
        // out -- the visible half. The invisible half is that the DiT a denoise
        // was reading was never protected from reclaim.
        //
        // Both cover the restore path too: restore_module_from_host allocates
        // exactly the same weights, and a component that is Weights when cold
        // and Transient when restored is worse than one that is consistently
        // wrong, because only one of the two reproduces.
        fb::LifetimeScope     _fb_weights(fb::Lifetime::Weights);
        fb::WeightTenantScope _fb_tenant(component_tenant(label_, subkind_));

        if (host_fn_) {
            const bool had = static_cast<bool>(this->master());
            // BILL THE COLD HOST-MASTER BUILD AS LOAD. This multi-GiB
            // build-from-source (49 GiB for Qwen3VL) runs lazily on the first
            // use per process, OUTSIDE the family loader's ComponentLoadScope
            // below — so the stage that drew the short straw billed it as
            // COMPUTE: measured 2026-08-26 09:26, 'loading text encoder
            // 255ms / text encode 1m' on the first H3 after a restart. Open
            // the scope only when the master is actually absent, so the warm
            // path publishes nothing.
            std::optional<foxburrow::ComponentLoadScope> _host_build_ls;
            if (!had) {
                using foxburrow::StageKind;
                StageKind k = StageKind::LOAD_CHECKPOINT;
                if (subkind_.find("text") != std::string::npos)     k = StageKind::LOAD_TEXT_ENCODER;
                else if (subkind_.find("dit") != std::string::npos) k = StageKind::LOAD_DIT;
                else if (subkind_.find("vae") != std::string::npos) k = StageKind::LOAD_VAE;
                else if (subkind_.find("vlm") != std::string::npos) k = StageKind::LOAD_VLM;
                _host_build_ls.emplace(k, label_);
            }
            const auto installed = this->install_master_once([&] {
                // GATE THE FILE READ. The permit used to be taken only in the
                // `else` branch below, around the family loader -- but when
                // host_fn_ is set this multi-GiB capture_file_to_host IS the cold
                // path, and for families that also pass a builder (Wan) `restored`
                // then becomes true and that else branch never runs at all. So the
                // single largest read in the daemon was the one read nothing
                // bounded: N cards cold-loading Gemma/Qwen3 issued N unbounded
                // concurrent reads.
                //
                // install_master_once already serialises the SAME component across
                // cards; this bounds DIFFERENT components against each other.
                auto gate_token = model_loader_gate().acquire();
                return host_fn_(device, dtype_);
            });
            if (!had && installed)
                spdlog::info("component-model: {} '{}' host master built from source — "
                             "{:.0f} MiB, streaming will read RAM not disk",
                             subkind_, label_, installed->bytes() / (1024.0 * 1024.0));
        }
        // ONE refcounted handle for the whole of materialise(). Every use below
        // was an independent master() call, so each re-read the member and the
        // raw pointer passed to the loader belonged to a temporary. Holding it
        // here is what keeps the pointee alive for the loader's lifetime.
        const std::shared_ptr<const Weights> master_pin = this->master();
        const bool restored = builder_ && master_pin;
        // Pure H2D time for the restore path, fed to the bandwidth ledger below.
        double restore_ms = 0.0;
        if (restored) {
            // OBSERVABILITY, and it is load-bearing rather than decorative. A
            // restore does NOT run the family's loader, so it emits none of the
            // LOAD_DIT / LOAD_TEXT_ENCODER queue_stages rows a cold load does --
            // which means that without this line the fast path is INVISIBLE and
            // indistinguishable from the slow one in a log. "Every job passed" is
            // not evidence a re-materialise took the master; proving the pipeline
            // actually ran needs the pipeline to say so.
            const auto t0 = std::chrono::steady_clock::now();
            builder_(*model, device, dtype_);
            // BUILD IS NOT TRANSFER. builder_ constructs the module and
            // allocates its VRAM -- which can trigger an eviction, a Band
            // drain, or a make_room() -- and none of that is bytes on the
            // link. Folding it into the H2D number made the link look slow
            // whenever the card was merely full, i.e. exactly when someone
            // would go looking. Timed separately so "GB/s" below means the
            // copy and nothing else.
            const auto t_build = std::chrono::steady_clock::now();
            const LoadStats rs =
                restore_module_from_host(**model, *master_pin, device, dtype_);
            // CURRENT STREAM, NOT THE DEVICE.
            //
            // torch::cuda::synchronize(index) waits for EVERY stream on the
            // card. With parallel_stages > 1 that means this lane blocks on its
            // peers' in-flight work — and the restore that most often happens
            // mid-job is the VAE, pulled back for the decode while another lane
            // is 26 s into a denoise. Measured: the LTX VAE reported
            // "1384.9 MiB H2D in 4244 ms" (0.32 GiB/s) against 3075.7 MiB in
            // 603 ms (4.98 GiB/s) for a connector restored while the card was
            // quiet. Same link, same code — the 15x gap was peer waiting, not
            // bandwidth, and the log line blamed the transfer for it.
            //
            // All this has to guarantee is that THIS lane's copies have landed
            // before it uses the module, which is exactly a current-stream sync.
            if (device.is_cuda()) {
                c10::cuda::CUDAGuard guard(device);
                at::cuda::getCurrentCUDAStream(device.index()).synchronize();
            }
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
            const double build_ms = std::chrono::duration<double, std::milli>(
                                        t_build - t0).count();
            // The copy alone: total-since-build minus the device-allocation
            // walk, which restore_module_from_host times for us.
            const double xfer_ms  = std::max(
                0.0, std::chrono::duration<double, std::milli>(t_end - t_build).count()
                         - rs.alloc_ms);
            // THE BROKER SAMPLE IS A BANDWIDTH SAMPLE, so it gets the copy time
            // only. It used to get the build-inclusive total, which meant every
            // restore onto a full card -- the ones that had to evict first --
            // taught the broker that the LINK was slow, and everything that
            // prices a reload off the broker inherited that lie.
            restore_ms = xfer_ms;
            (void)ms;
            // GB/s ON THE COPY ALONE, against the card's own measured PCIe
            // ceiling. A restore is the ONLY pure RAM->VRAM path in the daemon,
            // so this is the one number that says whether the link is
            // saturated; printing the percentage beside it removes the step
            // where a reader has to remember what Gen3 x16 is worth on this box.
            // RATE OFF THE BYTES THAT ACTUALLY CROSSED, not off the master's
            // size. When a dtype conversion fires, what moves is the CONVERTED
            // tensor -- bf16 master into an fp32 module uploads twice the
            // master's bytes -- so dividing the master's size by the elapsed
            // time reports half the true link rate and sends the reader hunting
            // a bandwidth problem that does not exist.
            const double mib   = (rs.bytes_copied ? rs.bytes_copied
                                                  : master_pin->bytes()) / (1024.0 * 1024.0);
            const double gbps  = xfer_ms > 0.0 ? (mib * 1048576.0 / 1e9) / (xfer_ms / 1000.0) : 0.0;
            // Against the ACHIEVABLE ceiling, not the signalling one: a copy at
            // 13.8 GB/s on Gen3 x16 is saturated, and calling that "88%" sent
            // this exact investigation looking for 12% of bandwidth that the
            // protocol never had to give.
            const double ceil_ = device.is_cuda()
                ? PcieTopology::instance().leaf_achievable_bpms(device.index()) * 1000.0 / 1e9
                : 0.0;
            spdlog::info("component-model: {} '{}' HOST-MASTER RESTORE on {} — "
                         "{:.1f} MiB H2D in {:.0f} ms = {:.2f} GB/s{} "
                         "(build {:.0f} ms, alloc {:.0f} ms; {} direct + {} packed in {} slab(s){}) "
                         "(no disk read, no re-parse, no re-convert)",
                         subkind_, label_, device.str(), mib, xfer_ms, gbps,
                         ceil_ > 0.0 ? fmt::format(" [{:.0f}% of {:.2f} link]",
                                                   100.0 * gbps / ceil_, ceil_)
                                     : std::string{},
                         build_ms, rs.alloc_ms, rs.direct_tensors, rs.packed_tensors,
                         rs.slabs_flushed,
                         rs.converted ? fmt::format("; {} CONVERTED -> {:.0f} MiB",
                                                    rs.converted,
                                                    rs.converted_bytes / (1024.0 * 1024.0))
                                      : std::string{});
        } else {
            auto gate_token = model_loader_gate().acquire();
            loader(*model, device, dtype_, master_pin);
        }
        // Same again for the cold-load path: this lane's uploads must be visible
        // before the capture below reads them back, but a peer lane's denoise is
        // none of our business. A device-wide sync here made every cold load on
        // a busy card wait out whatever else the card was doing.
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard guard(device);
            at::cuda::getCurrentCUDAStream(device.index()).synchronize();
        }
        // PHASE A, done as a CAPTURE of what the family's own loader produced
        // rather than as a second file reader -- so the master cannot disagree
        // with the loader about quantisation, fusion or fix-ups. One D2H per
        // cold load buys an H2D on every later one.
        //
        // Only for opted-in families: without a builder there is no way to
        // rebuild the shape later, so a master would be dead weight that the
        // pool budget would nonetheless charge for.
        if (builder_ && !restored && !host_fn_) {
            this->set_master(std::make_shared<const Weights>(
                capture_module_to_host(**model, subkind_ + ":" + label_, dtype_)));
        }
        // AFTER the capture, on BOTH paths: arch-dependent work that must never
        // enter the shared master. See FinishFn.
        if (finish_) finish_(*model, device, dtype_);
        const auto after = allocated_bytes_on(device);
        const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
        const std::size_t module_bytes = resident_module_bytes(**model, device);
        // THE ALLOCATOR DELTA IS DEVICE-WIDE, AND SO IS EVERY SIBLING LANE.
        //
        // `before`/`after` come from allocated_bytes_on(device), which counts the
        // WHOLE CARD. With parallel_stages > 1 several runner threads allocate
        // concurrently on one device, so this lane's "delta" absorbs whatever its
        // siblings allocated during the same window. Measured on Glucose at 4
        // lanes: ONE payload (db98d4266835, the LTX DiT) recorded 10011.0,
        // 14427.4, 10643.8 and 11637.1 MiB across four loads of byte-identical
        // weights, and the ledger went on to report 37984.7 MiB resident on a
        // 31855 MiB card.
        //
        // Everything downstream is fed that number: admission, the eviction
        // planner's victim scoring, the co-residency commitment. A predictive
        // admission scheme cannot be built on a footprint that depends on what
        // OTHER lanes happened to be doing while this one loaded.
        //
        // resident_module_bytes() walks THIS module's own tensors, so it is
        // lane-local and reproducible. Prefer it, and fall back to the delta only
        // when the walk sees nothing (an unconverted component whose bytes live
        // somewhere named_parameters() cannot reach) — where a polluted number is
        // still better than zero, and where min_bytes below is the real answer.
        std::size_t measured = module_bytes > 0 ? module_bytes : delta_bytes;
        if (module_bytes > 0 && delta_bytes > module_bytes) {
            // Not an error — activations, workspaces and sibling lanes all land
            // in the delta. Logged because a persistent large gap on an IDLE card
            // is the signal that the module walk is blind to part of a component.
            spdlog::debug("component-model: {} '{}' module walk {:.1f} MiB, device delta "
                          "{:.1f} MiB (delta is card-wide; siblings included)",
                          subkind_, label_, module_bytes / (1024.0 * 1024.0),
                          delta_bytes / (1024.0 * 1024.0));
        }
        if (min_bytes && *min_bytes > measured) {
            // Caller-known footprint wins. Log it: a large gap means an
            // automatic measure is blind to part of this component, which is
            // exactly the condition that starves the eviction planner.
            spdlog::info("component-model: {} measured {:.1f} MiB but caller floor is "
                         "{:.1f} MiB — recording the floor (automatic measure is blind to "
                         "{:.1f} MiB of this component)",
                         subkind_, measured / (1024.0 * 1024.0),
                         *min_bytes / (1024.0 * 1024.0),
                         (*min_bytes - measured) / (1024.0 * 1024.0));
            measured = *min_bytes;
        }

        // §7.6.4 bandwidth-ledger feed — RESTORE PATH ONLY.
        //
        // This sampled `measured / (now - t0)` where t0 is set at the TOP of
        // materialise, so the denominator included the loader-gate wait, the
        // multi-GiB host-master build (a disk read + parse + convert) and the
        // family loader. Dividing device bytes by that is end-to-end
        // materialisation throughput, not link bandwidth, and it under-reported
        // by ~3x: the broker saw 1.5-1.9 GB/s on a Gen3 x16 link whose real
        // measured H2D is ~4.9 GiB/s. Everything that prices a reload off the
        // broker was reading a number three times too pessimistic.
        //
        // A restore IS a pure RAM->VRAM copy, so it is the only path here that
        // measures the link honestly. Cold loads are disk-bound and are no
        // longer sampled at all — a wrong number is worse than none.
        if (device.is_cuda() && measured > 0 && restored) {
            const double load_ms = restore_ms;
            if (load_ms > 0.5) {   // ignore sub-ms loads (timer noise dominates)
                const int sw = PcieTopology::instance().switch_of(device.index());
                broker_instance().add_switch_sample(
                    sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
            }
        }

        spdlog::info("component-model: loaded {} on {} ({:.1f} MiB) payload={}",
                     subkind_, device.str(), measured / (1024.0 * 1024.0),
                     payload_.digest.hex().substr(0, 12));

        // STREAMED components declare what a FULL materialisation would cost, so
        // bytes() stays the honest resident working set while total_weight_bytes()
        // can still answer "could this card ever hold it outright". A family that
        // passes 0 (the default) keeps Form::Full and today's behaviour exactly.
        // FORM FOLLOWS THE MEASUREMENT, not merely "a total was supplied".
        //
        // The LTX DiT runs EITHER block-streamed or fully resident, decided per
        // job (cfg.stream_blocks = !resident), from ONE registration that passes
        // one stream total. Keying the form off `stream_total_bytes_ != 0` would
        // therefore label a fully-resident DiT Streamed, and Streamed asserts
        // "bytes() is a working set, the rest is elsewhere" -- false for a copy
        // that holds every block. Comparing against what was actually measured
        // gets both cases right from the same declaration.
        const bool is_streamed = stream_total_bytes_ > measured;
        DeviceCopy copy(model, measured,
                        is_streamed ? DeviceCopy::Form::Streamed
                                    : DeviceCopy::Form::Full,
                        stream_total_bytes_);
        // THE WRITER FENCE, RECORDED WHERE THE WRITE HAPPENED (round-6 re-audit;
        // same reasoning as UnetModel::materialise). Model::ensure_locked_
        // publishes this copy and wakes latch waiters BEFORE copy_on returns
        // to the loading lane, so the getters' `if (loaded.fresh)
        // publish_writer_fence(...)` ran after peers had already passed
        // fence_acquire and ordered nothing. Recorded on the CURRENT stream
        // (the loading lane's) on the copy's own mutation mutex; no locks
        // held here. BEFORE register_model: the publish can throw (event
        // create on a starved driver), and a throw after registration would
        // leave a live row whose hook finds no copy and declines forever.
        publish_writer_fence(copy.mutation_mu_ptr(), g.device());
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family         = family_;
            re.subkind        = subkind_;
            re.label          = label_;
            re.payload        = payload_;   // §7.6.2 CRITICAL — scheduler credit key.
                                            // Deliberately the RAW payload, not the
                                            // dtype-qualified ContentKey hash.
            re.bytes          = measured;
            re.evict_priority = evict_priority_;
            // DECLINE on the INNER module's refcount, exactly as
            // ComponentModuleCache did: callers adopt the holder out of the
            // copy, so the outer shared_ptr stays unique and a wrapper-level
            // test would free a module still in use mid-forward.
            std::weak_ptr<HolderT> weak = model;
            // weak_from_this(), NEVER a raw `this`. The hook outlives no master
            // today only because nothing erased one; the pool's reaper changes
            // that, and a raw capture would leave this lambda calling into freed
            // memory on the next eviction. See ModelBase's enable_shared_from_this.
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload = [weak, wself, idx = g.cuda_index()]() -> bool {
                auto self = wself.lock();
                if (!self) return true;   // master reaped; the copy went with it
                auto sp = weak.lock();
                if (!sp) {
                    // The inner module is already gone but the master may still
                    // hold the DeviceCopy shell in its map -- and it did: this
                    // returned true WITHOUT dropping the copy, residency erased
                    // the row, and every later copy_on() handed back a valid()-
                    // looking corpse whose token no pin could land on (maltose
                    // 2026-08-17 01:27, cuda:5 token 543: 84 misses in 3 s).
                    // ensure_locked_ now also detects that state, but the hook
                    // must not create it in the first place.
                    self->drop_copy_idx(idx);
                    return true;
                }
                // ONE NAMED TEST. This was an open-coded `(*sp).ptr().use_count()
                // > 1`, one of six such comparisons whose polarity had to be
                // re-derived at every site. holders_on() is ModelBase's, and
                // ComponentModel overrides it with exactly the inner-refcount
                // reading this site needs, so the behaviour is unchanged and the
                // rule now lives in one place.
                //
                // Guarded on initialised(): during static destruction there is no
                // Gpus to ask, and nothing is mid-forward either, so falling
                // through to the drop is correct rather than declining forever.
                if (Gpus::initialised() &&
                    self->holders_on(Gpus::instance().card(idx)) > 0) return false;
                // Propagate the real outcome — `false` means the copy is not
                // published yet (materialise registers before on() publishes), so
                // the ledger declines and retries instead of erasing an Entry
                // whose token is about to be stamped onto an unreclaimable copy.
                return self->drop_copy_idx(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        return copy;
    }

public:
    // Adopt a LATER caller's loader + footprint floor.
    //
    // A master is never erased, so without this the FIRST get() for a key
    // governs re-materialisation for the life of the process — and these
    // closures capture PER-JOB state. LTX is the sharp case: its loader captures
    // that job's activation reserve and decides resident-vs-streaming from it, so
    // after one small clip every later cold reload made that decision against the
    // small clip's number, re-opening the OOM the reserve exists to prevent. Its
    // `resident_floor` cell is only ever written on the resident branch, so a
    // streaming reload also kept the earlier resident run's ~9.8 GiB as the
    // ledger floor — which evictable_bytes_on sums into the can-host view,
    // advertising headroom the card does not have.
    //
    // NO SOURCE TRAVELS WITH THE LOADER. A loader captures a ModelSource (a
    // path + header, never bytes) and calls .read() for a transient file that
    // dies when the loader returns; a streamed component streams from its host
    // master. So replacing loader_ frees nothing anyone is reading -- the
    // "refresh freed the mmap under a live streamer" hazard this comment used
    // to describe cannot occur, because nothing streams from a file any more.
    // builder_ and finish_ are deliberately NOT refreshed, and that is an
    // invariant rather than an oversight: a ContentKey identifies CONTENT, so
    // every get() for one key must describe the same module shape and the same
    // per-card finishing work. The first one wins, and any later one that
    // disagreed would be a bug in the caller, not something to hot-swap.
    //
    // This is what lets one store be shared by families that build different
    // geometries -- qwen_module_cache() serves Anima's 0.6B, Z-Image's 4B and
    // Flux2's 8B -- because a different encoder file is a different key and gets
    // its own master with its own builder. Keying on anything coarser than file
    // content would break it silently.
    void refresh_loader(const LoadFn& loader,
                        std::shared_ptr<std::size_t> min_bytes) {
        std::lock_guard<std::mutex> lk(load_mu_);
        loader_    = loader;
        min_bytes_ = std::move(min_bytes);
    }

    // Called by Model<> when a card's copy is actually erased. There is no
    // per-copy source to release any more: a loader reads its file transiently
    // (ModelSource::read()) and drops it before returning, and a streamed
    // component streams from its host master. Nothing outlives the load.
    void on_copy_dropped(int) override {}

private:
    struct LoadParams {
        LoadFn                       loader;
        std::shared_ptr<std::size_t> min_bytes;
    };
    // Snapshot under load_mu_ — materialise() runs outside the store's map lock,
    // so a concurrent get() may be refreshing these while we read them.
    LoadParams load_params_() const {
        std::lock_guard<std::mutex> lk(load_mu_);
        return {loader_, min_bytes_};
    }

    ComponentPayloadHash         payload_;
    std::string                  label_;
    std::string                  family_;
    std::string                  subkind_;
    c10::ScalarType              dtype_;
    double                       evict_priority_;
    mutable std::mutex           load_mu_;
    LoadFn                       loader_;
    std::shared_ptr<std::size_t> min_bytes_;
    // Structure-only builder. Set => this family is converted to the host
    // master; unset => it keeps the loader-every-time path unchanged. Never
    // refreshed by refresh_loader: the SHAPE is a property of the model, not of
    // the requesting job, and the per-job state refresh_loader exists to adopt
    // lives in the loader.
    BuildFn                      builder_;
    FinishFn                     finish_;       // per-card, post-capture
    // >0 ⇒ this component streams, and this is what a FULL materialisation
    // would cost. 0 ⇒ fully resident (Form::Full), which is the default.
    // Declared last to match the constructor's initialiser order.
    std::size_t                  stream_total_bytes_ = 0;
    // See needs_private_copy(): set when the family forwards this component
    // concurrently across lanes rather than under an exclusive guard.
    bool                         private_copy_ = false;
    HostFn                       host_fn_;
};

// One store per component slot, keyed by content. Mirrors
// ComponentModuleCache's surface so the call sites are a rename.
template <typename HolderT>
class ComponentStore {
public:
    using LoadFn   = typename ComponentModel<HolderT>::LoadFn;
    using BuildFn  = typename ComponentModel<HolderT>::BuildFn;
    using FinishFn = typename ComponentModel<HolderT>::FinishFn;
    using HostFn   = typename ComponentModel<HolderT>::HostFn;

    struct Loaded {
        HolderT             model{nullptr};
        TenantId token = kNoTenant;
        // The SHARED copy's mutation guard and applied-stack signature.
        //
        // These copies are keyed by physical cuda ordinal, never by lane — and
        // ContentKey compares the payload hash only, so two checkpoints shipping
        // the same encoder file resolve to ONE copy. Any family applying
        // at-output LoRA factors to it is mutating state every other lane on
        // that card is reading, which under parallel_stages > 1 is a data race
        // on the module's own std::vector of factors, not merely wrong
        // conditioning. SDXL has had this guard since the copies became shared;
        // the store never handed it to anyone else, so Anima/Z-Image/Flux2 could
        // not take one even in principle. Build a LoraScope from these.
        std::shared_ptr<std::shared_mutex> mu;
        std::shared_ptr<std::string>       sig;
        // True iff THIS call's copy_on actually materialised (wrote device
        // memory on the calling stream). What a publish_writer_fence call
        // must gate on — a warm hit publishing on its own idle stream is a
        // fence for writes that never happened (the SDXL *_loaded_ bug
        // class, generalised).
        bool fresh = false;
    };

    Loaded get(const ComponentPayloadHash& payload,
               torch::Device device,
               c10::ScalarType dtype,
               const char* subkind,
               std::string label,
               double evict_priority,
               // Identity of the source file. Used ONLY as the fallback key
               // when the payload hash is invalid; nothing is pinned or held.
               const std::filesystem::path& src_path,
               const LoadFn& loader,
               const char* family = "sdxl",
               std::shared_ptr<std::size_t> min_bytes = nullptr,
               // Opt-in host master: pass a structure-only builder and this
               // component gains a Weights master, so a VRAM eviction costs an
               // H2D instead of a full re-read. Omit and nothing changes.
               BuildFn builder = {},
               // Arch-dependent per-card work (fp8/nvfp4 quantisation). Runs
               // after the master is captured, so it never enters it.
               FinishFn finish = {},
               // >0 ⇒ this component BLOCK-STREAMS, and this is what a full
               // materialisation would cost. Marks the DeviceCopy Form::Streamed
               // so bytes() stays the resident working set while
               // total_weight_bytes() answers "could this card hold it outright".
               // 0 (default) = fully resident, unchanged.
               std::size_t stream_total_bytes = 0,
               // Streamed components: build the master from the file (see HostFn).
               HostFn host_fn = {},
               // WHICH LANE of the card is asking (Pipeline::lane_slot).
               //
               // A STREAMED component gets one device copy PER LANE, because
               // stream_unload_block re-seats block parameters in place and
               // drives a module-member prefetcher -- two lanes on one module
               // corrupt each other mid-forward. A fully-resident component
               // ignores this entirely: Model::slot_of() collapses it to 0
               // unless the model reports streamed(), so every lane keeps
               // sharing one 5 GiB UNet as before.
               //
               // Passed by EVERY caller rather than only the streamed ones, so
               // the decision lives in one place (slot_of) instead of being
               // re-made, and mis-made, at each call site.
               int lane_slot = 0,
               // Opt out of copy sharing entirely: one device copy PER LANE even
               // though this component is fully resident. Only for a component
               // whose forward runs CONCURRENTLY across lanes — model_base.hpp
               // makes sharing conditional on the family's guard serialising the
               // forward, and a Shared-mode guard does not.
               bool private_copy = false)
    {
        remember_slot(subkind);
        const ContentKey key = key_for(payload, dtype, subkind, family, label, src_path);

        // ONE master store, for every family.
        //
        // These used to live in a private `models_` map right here, outside
        // ModelPool entirely — so `[cache-N]` governed nothing for LTX, Anima,
        // Wan, Z-Image or Flux2, the masters had no LRU, and NOTHING ever erased
        // one: a store with no drop path is a store whose entries are immortal.
        // That is the "two ways to do the same thing" this rewrite exists to
        // remove, and it is why a burrow could declare `types = ltx` and have it
        // mean nothing at all.
        auto& pool = ModelCache::system().pool_for(key.type());
        auto base = pool.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
            return std::make_shared<ComponentModel<HolderT>>(
                key, payload, label, family, subkind, dtype,
                evict_priority, loader, min_bytes, builder, finish,
                stream_total_bytes, host_fn);
        });
        auto master = std::dynamic_pointer_cast<ComponentModel<HolderT>>(base);
        if (!master) {
            // Only reachable if two slots hashed to one key, which key_for now
            // prevents by folding the slot in. Throw rather than static_cast:
            // in a SHARED pool namespace a key collision is type confusion, and
            // the old per-store maps made that structurally impossible, so this
            // hazard is new with the unification and gets a real check.
            throw std::runtime_error("component-store: key collision on " +
                                     key.describe() + " — a master of another "
                                     "component type already owns this key");
        }
        // Set on the master (which get_or_produce may have returned from an
        // earlier call), so the slot decision is consistent for every requester
        // of this key rather than depending on who created it first.
        if (private_copy) master->set_private_copy(true);
        // ADOPT THIS CALLER'S loader + floor (see refresh_loader). Unconditional:
        // on a hit this replaces the previous job's captures, and on a miss the
        // producer just installed exactly these, so it is a no-op.
        master->refresh_loader(loader, min_bytes);

        Gpu& card = Gpus::instance().card(device.index());
        // OWNING copy. This used to hold `HolderT& m = master->module_on(card)`
        // across device_token_on() and touch_model() -- two more lock
        // acquisitions -- while a concurrent eviction could erase the very map
        // node `m` points into. copy_on() takes the handle under the master's own
        // lock, so the module stays alive for the rest of this function and the
        // unload hook's use_count() test sees a real holder instead of deciding
        // nobody has adopted it yet.
        // HELD handout: counted under the master's copies_mu_ from the moment
        // the copy is published/handed back until the Loaded below has adopted
        // the inner holder (the return value is constructed before `_handout`
        // unwinds). Across that span the unload hook's holders_on() reads 0 —
        // the refcount only counts adopters — and this count is what makes
        // drop_copy DECLINE instead of erasing a copy this call is about to
        // forward on. touch_model() and trim_to_budget() both run inside the
        // span, so neither the pre-touch nor the post-touch instant is exposed.
        // Without it the reserve path's self-sacrifice rung had to bound this
        // window with a 1 s idle floor, which spared exactly the components
        // the rung exists to spend (lactose 05:57:37: connectors idle 0.0 s,
        // torch cooldown hit).
        struct HandoutScope {
            ComponentModel<HolderT>* m; const Gpu& g;
            ~HandoutScope() { m->release_handout(g); }
        };
        const DeviceCopy copy = master->copy_on_held(card, lane_slot);
        const HandoutScope _handout{master.get(), card};

        // TRIM NOW -- this is the only moment the pool can learn this entry's
        // real size. get_or_produce inserted and charged it while its master did
        // not exist yet (host_bytes() == 0), and the master is built inside
        // materialise(), which runs inside copy_on() immediately above. So the
        // insert-time evict_to_fit_ measured nothing and the pool has been over
        // budget ever since; in steady state (fixed model set, no new cold
        // produces) there is no later insert to discover it, and it stays over
        // for the life of the process. reap_dead cannot help -- it deliberately
        // skips host_bytes()==0 entries.
        //
        // `key` is protected so the trim cannot evict the very master this call
        // just built.
        pool.trim_to_budget(&key);

        const auto token = copy.token();
        if (token) card.touch_model(token);
        return {copy.template as<HolderT>(), token,
                copy.mutation_mu_ptr(), copy.applied_lora_sig_ptr(),
                copy.freshly_materialised()};
    }

    // The device copy already resident for `payload` on `device`, or an INVALID
    // DeviceCopy if there is none. Never materialises.
    //
    // A pipeline's own handle is NOT a reliable answer to "is this warm": the
    // store keeps the DeviceCopy alive independently, so a pipeline that dropped
    // its handle (LTX's load_tae unconditionally unload_dit()s) still has a warm
    // copy on the card. Reading the local handle instead reported cold on every
    // warm job, which is exactly what made LTX's sticky-residency reserve dead.
    // `lane_slot` MUST be the caller's own lane (Pipeline::lane_slot()). A
    // streamed component has one copy per lane, and answering with a peer's
    // copy hands back a token and guard belonging to a module this caller will
    // never touch — see Model::try_copy_on.
    [[nodiscard]] DeviceCopy resident_copy(const ComponentPayloadHash& payload,
                                           torch::Device device,
                                           c10::ScalarType dtype,
                                           int lane_slot = 0) const
    {
        auto master = find_master(payload, dtype);
        if (!master) return {};
        return master->try_copy_on(Gpus::instance().card(device.index()), lane_slot);
    }

    void drop(const ComponentPayloadHash& payload, torch::Device device,
              c10::ScalarType dtype)
    {
        // Route through the registry's unload hook so the inner-refcount
        // recheck happens under its lock -- a copy another pipeline still
        // holds stays resident and the drop is DECLINED.
        auto master = find_master(payload, dtype);
        if (!master) return;
        Gpu& card = Gpus::instance().card(device.index());
        if (const auto token = master->device_token_on(card)) card.unload_model(token);
    }

private:
    // The component slot this store serves ("ltx_dit", "qwen3", ...). One
    // ComponentStore instance is one slot, so this is set on the first get() and
    // never changes. It exists because the masters now share ONE pool namespace
    // with every other store: without it, ltx_conn_cache() and
    // ltx_audio_conn_cache() -- both ComponentStore<LtxConnector> -- would be
    // one key apart from their payloads, and the old per-store maps are no
    // longer there to keep them separate.
    void remember_slot(const char* subkind) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_.empty()) slot_ = subkind;
    }

    // Look a master up by content, across every pool. Returns null when this
    // store has never produced one (slot_ still empty) or nothing matches.
    [[nodiscard]] std::shared_ptr<ComponentModel<HolderT>> find_master(
        const ComponentPayloadHash& payload, c10::ScalarType dtype) const
    {
        std::string slot;
        {
            std::lock_guard<std::mutex> lk(mu_);
            slot = slot_;
        }
        if (slot.empty()) return nullptr;
        ContentKey probe;
        probe.hash = key_hash(payload, dtype, slot);
        // Payload-only equality (content_key.hpp:65) means a hash-only probe
        // matches the stored key regardless of its ref.
        return std::dynamic_pointer_cast<ComponentModel<HolderT>>(
            ModelCache::system().find(probe));
    }

    static ComponentPayloadHash key_hash(const ComponentPayloadHash& payload,
                                         c10::ScalarType dtype,
                                         std::string_view slot)
    {
        // dtype AND slot. dtype because one card holds one materialisation;
        // slot because the pool namespace is now shared across every store, and
        // two slots that happen to load the same file at the same dtype must
        // still be two masters -- which is exactly what the private per-store
        // maps used to guarantee for free.
        return payload_hash_of(payload.digest.hex() + ":" +
                               std::to_string(static_cast<int>(dtype)) + ":" +
                               std::string(slot));
    }

    static ContentKey key_for(const ComponentPayloadHash& payload, c10::ScalarType dtype,
                              const char* subkind, const char* family,
                              const std::string& label, const std::filesystem::path& src)
    {
        ComponentPayloadHash base = payload;
        if (!base.valid()) {
            // No content handle -- fall back to the source PATH so distinct
            // sources still get distinct masters rather than colliding into
            // one. This used to be the pointer of a per-job SafetensorsFile,
            // which changed on every submission and so never matched itself.
            base = payload_hash_of(src.string() + ":" + subkind);
        }
        ContentKey k;
        // The ref carries the FAMILY, which is what ModelType::of() reads to
        // resolve the pool -- so `types = ltx` really does claim these masters.
        k.ref  = ModelRef{family_from_string(family), ModelSubkind::Unknown, label};
        k.hash = key_hash(base, dtype, subkind);
        return k;
    }

    // Guards slot_ ONLY. The master map that used to live here is gone — masters
    // are in ModelPool now, which brings its own lock, its own single-flight
    // latch and its own LRU. Keeping a second map beside it would reintroduce
    // the two-stores split this change removes.
    mutable std::mutex  mu_;
    mutable std::string slot_;
};

}  // namespace foxburrow
