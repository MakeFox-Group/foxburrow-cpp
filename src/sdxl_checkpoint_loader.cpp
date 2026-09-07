#include "foxburrow/sdxl_checkpoint_loader.hpp"

#include "foxburrow/numa.hpp"
#include "foxburrow/residency.hpp"   // component_tenant — the ONE composer
#include "foxburrow/safetensors.hpp"
#include "foxburrow/stage_bus.hpp"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace foxburrow {

namespace {

// SDXL component prefixes — kept in lock-step with
// `SdxlComponentOwner::prefix_for` (`src/component_manager.cpp:95-103`).
// Keys whose prefix matches one of these are routed into the
// corresponding `Weights` bag with the prefix stripped, so the stripped
// key matches the name `nn::Module::named_parameters()` will report.
constexpr const char* kPrefixUnet   = "model.diffusion_model.";
constexpr const char* kPrefixClipL  = "conditioner.embedders.0.transformer.text_model.";
constexpr const char* kPrefixClipG  = "conditioner.embedders.1.model.";
constexpr const char* kPrefixVae    = "first_stage_model.";

// Marker tensors (zero-bytes) some checkpoints carry at top-level to
// signal v-prediction / zero-terminal-SNR. They have no parameter
// prefix and are NOT module weights, so route_tensor skips them. They
// are read separately to populate SDXLCheckpoint::v_pred / ::ztsnr.
constexpr const char* kMarkerVPred = "v_pred";
constexpr const char* kMarkerZtsnr = "ztsnr";

inline bool starts_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && std::memcmp(s.data(), p.data(), p.size()) == 0;
}

// Returns (Weights* bucket, stripped_key) for the matching component, or
// (nullptr, "") if the key isn't a component parameter. The `vae`
// pointer is null when the caller has asked to skip the embedded VAE.
std::pair<Weights*, std::string_view> route_tensor(
    std::string_view key,
    Weights& unet, Weights& clip_l, Weights& clip_g, Weights* vae)
{
    const std::string_view pu = kPrefixUnet;
    if (starts_with(key, pu)) return {&unet,   key.substr(pu.size())};
    const std::string_view pl = kPrefixClipL;
    if (starts_with(key, pl)) return {&clip_l, key.substr(pl.size())};
    const std::string_view pg = kPrefixClipG;
    if (starts_with(key, pg)) return {&clip_g, key.substr(pg.size())};
    if (vae) {
        const std::string_view pv = kPrefixVae;
        if (starts_with(key, pv)) return {vae, key.substr(pv.size())};
    }
    return {nullptr, {}};
}

}  // namespace

namespace {
std::atomic<int> g_materialise_threads{0};
}

void set_materialise_threads(int n) {
    if (n < 0) n = 0;
    if (n > 64) n = 64;
    g_materialise_threads.store(n, std::memory_order_release);
}
int materialise_threads() {
    return g_materialise_threads.load(std::memory_order_acquire);
}

SDXLCheckpoint load_sdxl_checkpoint(
    const std::filesystem::path& path,
    c10::ScalarType target_dtype,
    bool want_embedded_vae,
    std::function<void()> release_disk_gate,
    const SDXLCheckpointPayloads* cached_payloads,
    std::optional<FileContentIdentity> source_identity)
{
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point a) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            clk::now() - a).count();
    };

    const auto t_start = clk::now();
    const int home = numa::current_node();
    const std::string stem = path.stem().string();

    spdlog::info("sdxl_checkpoint[{}]: load begin (dtype={}, want_embedded_vae={}, home_node={})",
                 stem,
                 target_dtype == c10::kHalf  ? "fp16"
                   : target_dtype == c10::kBFloat16 ? "bf16"
                   : target_dtype == c10::kFloat ? "fp32" : "?",
                 want_embedded_vae, home);

    // Time the cold checkpoint disk read as a LOAD_CHECKPOINT row + show "loading checkpoint" live —
    // this loader runs only on a host-cache MISS (the slow ~30-60s path). No-op outside a stage run.
    ComponentLoadScope load_scope(StageKind::LOAD_CHECKPOINT, stem);

    // STAGE 1 — open + parse the file. mmap + parse_header() inside
    // SafetensorsFile::open. The SafetensorsFile destructor at the end
    // of this function closes the fd, munmaps the data, and frees any
    // per-tensor `ready_` entries we built. Nothing the loader returns
    // retains a handle.
    const auto t_open_begin = clk::now();
    const auto identity = source_identity ? *source_identity : file_content_identity(path);
    auto file = SafetensorsFile::open(path, identity.version);
    const auto t_open_end = clk::now();
    spdlog::info("sdxl_checkpoint[{}]:   stage1 open+parse  = {} ms ({} keys, {} MiB on disk)",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_open_end - t_open_begin).count(),
                 file->keys().size(),
                 file->file_size() / (1024.0 * 1024.0));

    // STAGE 2 — construct empty Weights bags. The optional VAE is only
    // materialised when the dispatcher hasn't already chosen a standalone
    // override.
    const auto t_bags_begin = clk::now();
    // component_tenant(), not string concatenation. The Weights label IS the
    // arena slot's occupant name and the residency row's matching key, and the
    // two drifting apart is what let a refill evict the wrong component.
    SDXLCheckpoint out(
        Weights(component_tenant(stem, "unet"),   kPrefixUnet,  target_dtype, home),
        Weights(component_tenant(stem, "clip_l"), kPrefixClipL, target_dtype, home),
        Weights(component_tenant(stem, "clip_g"), kPrefixClipG, target_dtype, home));
    // vae stays nullopt (populated below); payloads set in stage 5; v_pred/ztsnr/metadata
    // set in stage 3; the rest default. Only home_node + source_path need setting now.
    out.home_node   = home;
    out.source_path = path;
    out.source_version = file->source_version();
    out.source_sha256 = identity.sha256;
    if (want_embedded_vae) {
        out.vae = std::make_shared<Weights>(component_tenant(stem, "vae"),
                                            kPrefixVae, target_dtype, home);
    }

    // STAGE 3 — markers + metadata (top-level, no component prefix).
    out.v_pred   = file->get(kMarkerVPred).has_value();
    out.ztsnr    = file->get(kMarkerZtsnr).has_value();
    out.metadata = file->metadata();
    const auto t_bags_end = clk::now();
    spdlog::info("sdxl_checkpoint[{}]:   stage2 init bags    = {} ms",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_bags_end - t_bags_begin).count());

    // STAGE 3.5 — PHASE 1 (gate-held, serial): force every data byte into
    // the kernel page cache via one sequential pread pass. The MADV_WILLNEED
    // hint set in SafetensorsFile::open is async — without this explicit
    // prefetch the first materialise on each page blocks on a fault that
    // serialises with the disk-loader gate. Doing it once here means the
    // gate-held window covers just the disk-bound work (which DOES want to
    // be serial on ZFS+SAS), and the CPU-bound dtype convert that follows
    // can safely run in parallel with other cold loads.
    const auto t_prefetch_begin = clk::now();
    file->prefetch_data();
    const auto t_prefetch_end = clk::now();
    spdlog::info("sdxl_checkpoint[{}]:   stage3.5 prefetch  = {} ms (gate-held, serial disk read)",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_prefetch_end - t_prefetch_begin).count());

    // === RELEASE THE DISK-LOADER GATE ===
    // From here on we're CPU-bound (memcpy + dtype convert from RAM); other
    // cold loads waiting for the gate can start their disk reads in parallel
    // with our conversions. Idempotent — safe if the caller didn't supply a
    // callback (e.g. tests).
    if (release_disk_gate) release_disk_gate();

    // STAGE 4 — PHASE 2 (gate released, parallel CPU): walk every tensor,
    // route by prefix, materialise at target_dtype. Pure CPU work now that
    // the bytes are in RAM. Per-component timings + byte tallies captured
    // so the log shows where the time goes (typically UNet dominates).
    auto component_t0 = clk::now();
    std::atomic<std::size_t> routed{0};
    std::atomic<std::size_t> skipped_no_prefix{0};
    std::atomic<std::size_t> skipped_vae{0};
    struct PerComp {
        std::atomic<std::int64_t> ms{0};
        std::atomic<std::size_t>  params{0};
        std::atomic<std::size_t>  bytes{0};
    };
    PerComp pc_unet, pc_clip_l, pc_clip_g, pc_vae;
    const auto t_materialise_begin = clk::now();

    // Snapshot keys ONCE. file->keys() is O(n) and we need a stable index.
    const auto keys_snapshot = file->keys();
    const std::size_t n_keys = keys_snapshot.size();

    // Per-thread output: avoids any contention on the Weights bags during
    // the parallel phase. Merged serially at the end (microseconds — the
    // tensor MOVE into params_ is essentially three-pointer copies).
    struct Out { Weights* bucket; std::string stripped; torch::Tensor tensor; };
    // Thread count is INI-tunable via [caches] materialise_threads.
    // 0 = auto = min(8, hw_threads).
    int cfg_threads = materialise_threads();
    unsigned n_threads;
    if (cfg_threads > 0) {
        n_threads = static_cast<unsigned>(cfg_threads);
    } else {
        const unsigned hw = std::thread::hardware_concurrency();
        n_threads = std::max(1u, std::min(hw, 8u));
    }
    if (n_threads < 1) n_threads = 1;
    std::vector<std::vector<Out>> per_thread(n_threads);

    auto worker = [&](unsigned tid) {
        auto& my_out = per_thread[tid];
        my_out.reserve((n_keys + n_threads - 1) / n_threads);
        for (std::size_t i = tid; i < n_keys; i += n_threads) {
            const std::string& key = keys_snapshot[i];
            Weights* bucket = nullptr;
            std::string_view stripped;
            std::tie(bucket, stripped) = route_tensor(
                key, *out.unet, *out.clip_l, *out.clip_g,
                out.vae ? out.vae.get() : nullptr);
            if (!bucket) {
                if (!want_embedded_vae &&
                    starts_with(key, std::string_view{kPrefixVae})) {
                    skipped_vae.fetch_add(1, std::memory_order_relaxed);
                } else {
                    skipped_no_prefix.fetch_add(1, std::memory_order_relaxed);
                }
                continue;
            }
            const auto t0 = clk::now();
            // materialize_ready: cheap on hot bytes (already in RAM thanks
            // to prefetch_data above). Per-tensor lock contention inside
            // SafetensorsFile is negligible since each thread hits a
            // different key.
            // PINNED AND OWNING -- the bag is a sysRAM cache pool entry.
            //
            // materialize_ready() returns a VIEW into the file's data section
            // when the dtype already matches, so inserting it straight into the
            // bag did two wrong things at once: the bag's bytes were pageable
            // (every later H2D had to be staged instead of DMA'd) and the bag
            // held the FILE alive to back those views.
            //
            // It is the path that feeds CLIP, and the numbers said so plainly.
            // Once the fp8 UNet pool and the module-captured VAE were pinned
            // they hit 13.44 and 12.87 GB/s on a 15.76 GB/s link, while CLIP-G
            // and CLIP-L stayed at 4.37 and 2.96 -- same card, same ring, the
            // only difference being that their bytes were still pageable views.
            //
            // pin_memory() copies into page-locked memory the bag owns, so the
            // file is released with the loader and nothing downstream touches
            // it again.
            // INTO THE BUCKET'S ONE SLAB, never a per-tensor pin_memory().
            // stage_pinned copies the bytes into the page-locked slab reserved
            // above and hands back a view that owns a reference to it; when
            // the slab could not be had (or was under-sized) it returns an
            // owning pageable clone instead. Either way the bag owns its bytes
            // and the file is released with the loader. Thread-safe: the slab
            // is a lock-free bump allocator and the map write happens in the
            // serial merge below.
            torch::Tensor ready =
                bucket->stage_pinned(file->materialize_ready(key, target_dtype));
            const auto t1 = clk::now();
            const auto dms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            const std::size_t nb = static_cast<std::size_t>(ready.nbytes());
            PerComp* pc = (bucket == out.unet.get())   ? &pc_unet
                        : (bucket == out.clip_l.get()) ? &pc_clip_l
                        : (bucket == out.clip_g.get()) ? &pc_clip_g
                                                       : &pc_vae;
            pc->ms.fetch_add(dms, std::memory_order_relaxed);
            pc->params.fetch_add(1, std::memory_order_relaxed);
            pc->bytes.fetch_add(nb, std::memory_order_relaxed);
            my_out.push_back({bucket, std::string(stripped), std::move(ready)});
            routed.fetch_add(1, std::memory_order_relaxed);
        }
    };

    // TWO terminate hazards here, both silent:
    //   1. workers 1..N-1 ran as bare std::threads, so a throw inside one escaped
    //      the thread entry — std::terminate, and the caller's catch (on the
    //      thread blocked in join) could never see it;
    //   2. worker(0) runs INLINE, so a throw there unwound through a live vector
    //      of still-joinable std::threads, and ~std::thread on a joinable thread
    //      also calls std::terminate. The second failure would destroy any report
    //      the first was producing.
    // Collect instead, always join, then rethrow on this thread where the
    // caller's handler is.
    // STEER THE SURVIVORS, ONCE, ON THE PARENT.
    //
    // SafetensorsFile::open already runs an AllocSteer around the file's data
    // section — and on THIS path that buffer is a pure TRANSIENT: worker()
    // pin_memory()s every routed tensor into fresh page-locked memory the bags
    // own, and the file dies with this function. Steering only the transient
    // INVERTS the intent. Measured on glucose 2026-08-30:
    //   02:07:30.961 numa: steering a 6616 MiB host allocation from node 2
    //                (1301 MiB free) to node 0 (90755 MiB free)
    //   02:07:45.409 load done — TOTAL 14472 ms, 6456.7 MiB resident
    // The 6616 MiB transient moved to the roomy node; the 6456.7 MiB SURVIVOR
    // was then allocated unsteered, back onto the node with 1301 MiB free.
    //
    // ON THE PARENT, BEFORE THE SPAWN, because a pthread inherits a copy of the
    // creating thread's affinity mask: one AllocSteer covers every worker.
    // Per-worker steers would race the same node_free_bytes() reading and
    // multiply the ctor cost by n_threads. It must outlive the join below.
    //
    // NOT per tensor: an AllocSteer ctor is ~16-35 sysfs reads (~100 us
    // declining, ~220 us steering). 2,267 of those is 227 ms of pure syscall on
    // a path that is otherwise memcpy.
    //
    // Sized from the parsed header (no guessed constant): the master is
    // materialize_ready(key, target_dtype), so its bytes are
    // numel * elementSize(target_dtype) over the keys that actually route.
    // DELIBERATELY UNDER-STATED: materialize_ready memoizes the converted
    // tensor on the file, so when the file dtype differs from target_dtype the
    // real stage-4 peak is up to ~2x this. Under-sizing errs toward declining a
    // steer or picking a node that fits 1x — the safe direction. Over-sizing
    // would decline steers that should fire.
    //
    // CAVEAT so nobody over-reads this: pin_memory() goes through PyTorch's
    // CachingHostAllocator, which serves from a free list and never returns its
    // large reserved segment. A steer therefore governs cache MISSES only; a
    // block reused from the free list keeps the node of its FIRST allocation.
    std::size_t master_bytes = 0;
    {
        const std::size_t esz =
            static_cast<std::size_t>(c10::elementSize(target_dtype));
        // PER-COMPONENT sizing, so each bag can take ONE page-locked slab
        // before the workers run. This is the fix for the defect that took
        // maltose out of prod on 2026-09-05: the worker loop below used to
        // `pin_memory()` EVERY key, i.e. one driver mapping per tensor —
        // 2,515 per checkpoint, 54,488 across the resident set, 549 GiB that
        // no eviction could return (PyTorch's caching host allocator never
        // releases a segment). Four slabs per checkpoint instead of 2,515
        // pins, and dropping the bag now actually frees the RAM.
        std::unordered_map<Weights*, std::size_t> per_bucket;
        for (const std::string& k : keys_snapshot) {
            Weights* bucket = route_tensor(k, *out.unet, *out.clip_l, *out.clip_g,
                                           out.vae ? out.vae.get() : nullptr).first;
            if (bucket == nullptr) continue;
            const auto e = file->get(k);
            if (!e) continue;
            std::size_t numel = 1;
            for (const auto d : e->shape) numel *= static_cast<std::size_t>(d);
            // The bag stores at target_dtype (materialize_ready converts), so
            // the master's bytes are numel * elementSize(target_dtype) — never
            // the file's own byte count when the stored dtype differs.
            const std::size_t nb = numel * esz;
            master_bytes += nb;
            per_bucket[bucket] += nb + 256;   // + per-tensor alignment slack
        }
        for (auto& [bucket, want] : per_bucket) bucket->reserve_pinned(want);
    }
    // materialise_threads is INI-tunable and used verbatim when > 0. A steer
    // binds every worker to ONE node's CPUs for the materialise, so an operator
    // setting it above that node's CPU count would oversubscribe it. Cap the
    // STEER, not the threads: decline rather than pack.
    //
    // The cap is passed IN and checked inside, against the node AllocSteer
    // actually picks. An earlier version tested node_cpu_count(current_node())
    // here — the caller's HOME node — which is the wrong node: the target is
    // chosen by free FRACTION and has no relationship to home's CPU count, so
    // on any host where the roomiest-memory node is not also the widest node
    // that guard passed while still packing n_threads onto a narrower one.
    const numa::AllocSteer steer(master_bytes, static_cast<int>(n_threads));

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto guarded = [&](unsigned t) {
        try {
            worker(t);
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
        }
    };
    for (unsigned t = 1; t < n_threads; ++t) threads.emplace_back(guarded, t);
    guarded(0);
    for (auto& th : threads) th.join();
    if (first_err) std::rethrow_exception(first_err);

    // Merge phase: serial, microseconds. Weights::insert moves a tensor
    // into params_; map insertion is the only real cost.
    for (auto& vec : per_thread) {
        for (auto& o : vec) {
            o.bucket->insert(std::move(o.stripped), std::move(o.tensor));
        }
    }
    const auto t_materialise_end = clk::now();
    (void)component_t0;

    spdlog::info("sdxl_checkpoint[{}]:   stage4 materialise = {} ms total ({} threads, routed={}, skipped_vae={}, other_top_level={})",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_materialise_end - t_materialise_begin).count(),
                 n_threads,
                 routed.load(), skipped_vae.load(), skipped_no_prefix.load());
    spdlog::info("sdxl_checkpoint[{}]:     unet   {} params, {:.1f} MiB, {} ms aggregate CPU",
                 stem, pc_unet.params.load(),
                 pc_unet.bytes.load() / (1024.0 * 1024.0), pc_unet.ms.load());
    spdlog::info("sdxl_checkpoint[{}]:     clip_l {} params, {:.1f} MiB, {} ms aggregate CPU",
                 stem, pc_clip_l.params.load(),
                 pc_clip_l.bytes.load() / (1024.0 * 1024.0), pc_clip_l.ms.load());
    spdlog::info("sdxl_checkpoint[{}]:     clip_g {} params, {:.1f} MiB, {} ms aggregate CPU",
                 stem, pc_clip_g.params.load(),
                 pc_clip_g.bytes.load() / (1024.0 * 1024.0), pc_clip_g.ms.load());
    if (want_embedded_vae) {
        spdlog::info("sdxl_checkpoint[{}]:     vae    {} params, {:.1f} MiB, {} ms aggregate CPU",
                     stem, pc_vae.params.load(),
                     pc_vae.bytes.load() / (1024.0 * 1024.0), pc_vae.ms.load());
    } else {
        spdlog::info("sdxl_checkpoint[{}]:     vae    skipped (standalone override in use)", stem);
    }

    // STAGE 5 — finalise the bags (computes bytes_).
    const auto t_finalize_begin = clk::now();
    out.unet->finalize();
    out.clip_l->finalize();
    out.clip_g->finalize();
    if (out.vae) out.vae->finalize();
    spdlog::info("sdxl_checkpoint[{}]:   stage5 finalize    = {} ms",
                 stem, ms_since(t_finalize_begin));

    // §7.6.2 per-component content payload hashes, stored ON the (cache-resident)
    // checkpoint. Computed ONCE — from the .fpcache when the caller supplied them
    // (cold reload / restart hits the persisted value), else from the materialised
    // Weights (the caller then persists). Every later generate / placement only ever
    // READS the stored value off the cached checkpoint + GPU registry entry.
    const auto t_payload_begin = clk::now();
    if (cached_payloads && cached_payloads->complete()) {
        out.unet_payload   = cached_payloads->unet;
        out.clip_l_payload = cached_payloads->clip_l;
        out.clip_g_payload = cached_payloads->clip_g;
        out.vae_payload    = cached_payloads->vae;   // zero if cache had no embedded VAE
        // Edge case: the cache was written for a load WITHOUT the embedded VAE, but
        // this load materialised one — fill just that component's payload.
        if (out.vae && !out.vae_payload.valid()) out.vae_payload = component_payload(*out.vae);
        spdlog::info("sdxl_checkpoint[{}]:   stage5 payload-hash = cached", stem);
    } else {
        out.unet_payload   = component_payload(*out.unet);
        out.clip_l_payload = component_payload(*out.clip_l);
        out.clip_g_payload = component_payload(*out.clip_g);
        if (out.vae) out.vae_payload = component_payload(*out.vae);
        spdlog::info("sdxl_checkpoint[{}]:   stage5 payload-hash = {} ms (computed)",
                     stem, ms_since(t_payload_begin));
    }

    // STAGE 6 — sanity. If any required component came up empty, fail
    // loudly; a 0-param UNet means the prefix dictionary is out of sync
    // with the file's tensor layout (e.g. someone shipped a non-SDXL
    // checkpoint to this loader).
    auto require_nonempty = [&path](const char* name, const Weights& w) {
        if (w.param_count() == 0) {
            throw std::runtime_error(
                "load_sdxl_checkpoint(" + path.string() +
                "): no tensors matched the " + name + " prefix — wrong family?");
        }
    };
    require_nonempty("UNet (model.diffusion_model.*)", *out.unet);
    require_nonempty("CLIP-L (conditioner.embedders.0.transformer.text_model.*)", *out.clip_l);
    require_nonempty("CLIP-G (conditioner.embedders.1.model.*)", *out.clip_g);
    if (want_embedded_vae) {
        require_nonempty("VAE (first_stage_model.*)", *out.vae);
    }

    const auto total_ms = ms_since(t_start);
    const double total_mib = out.bytes() / (1024.0 * 1024.0);

    spdlog::info(
        "sdxl_checkpoint[{}]: load done — TOTAL {} ms, {:.1f} MiB resident ({:.1f} MiB/s) "
        "v_pred={} ztsnr={}",
        stem, total_ms, total_mib,
        total_ms > 0 ? total_mib / (total_ms / 1000.0) : 0.0,
        out.v_pred, out.ztsnr);

    // `file` drops here — fd closed, mmap freed, ready_ map destroyed.
    // The tensors we moved into the Weights bags are self-owning, so
    // they're unaffected.
    return out;
}

}  // namespace foxburrow
