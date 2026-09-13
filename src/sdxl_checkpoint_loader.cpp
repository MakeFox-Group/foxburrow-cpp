#include "foxburrow/sdxl_checkpoint_loader.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/numa.hpp"
#include "foxburrow/residency.hpp"   // component_tenant — the ONE composer
#include "foxburrow/safetensors.hpp"
#include "foxburrow/stage_bus.hpp"

#include <spdlog/spdlog.h>

#include <array>
#include <atomic>
#include <unordered_set>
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
    ModelPool::Preparation& preparation,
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

    // Resolve shared preparation before opening tensor storage. A warm or
    // already-in-progress component contributes no disk range or new slab.
    const auto t_open_begin = clk::now();
    const auto identity = source_identity ? *source_identity : file_content_identity(path);
    const std::array<const char*, 4> prefixes{kPrefixUnet, kPrefixClipL, kPrefixClipG, kPrefixVae};
    const std::array<ComponentPayloadHash, 4> known = cached_payloads
        ? std::array{cached_payloads->unet, cached_payloads->clip_l,
                     cached_payloads->clip_g, cached_payloads->vae}
        : std::array<ComponentPayloadHash, 4>{};
    std::array<std::optional<WeightPreparation>, 4> preparations;
    std::vector<std::string> selected;
    const std::size_t component_count = want_embedded_vae ? 4 : 3;
    for (std::size_t i = 0; i < component_count; ++i) {
        const auto domain = std::string("sdxl/") + prefixes[i] + "/" +
                            std::to_string(static_cast<int>(target_dtype));
        preparations[i].emplace(WeightPreparation::claim(domain, identity.sha256, known[i]));
        if (preparations[i]->producer()) selected.emplace_back(prefixes[i]);
    }
    std::vector<const void*> reused_allocations;
    for (std::size_t i = 0; i < component_count; ++i) {
        if (const auto ready = preparations[i]->ready())
            ready->weights->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
                reused_allocations.push_back(identity);
            });
    }
    preparation.protect(reused_allocations);
    std::array<std::size_t, 4> component_storage{};
    std::size_t master_bytes = 0;
    ModelLoaderGate::Token disk_token;
    auto file = SafetensorsFile::open_selected(path, selected, identity.version,
        [&](const SafetensorsFile& header, std::size_t source_bytes) -> std::shared_ptr<HostStorageClaim> {
            // Each tensor owns a padded slot. Summing aligned sizes bounds
            // every worker ordering with the same declared contiguous storage.
            for (const auto& key : header.keys()) {
                for (std::size_t i = 0; i < component_count; ++i) {
                    if (!preparations[i]->producer() || !starts_with(key, prefixes[i])) continue;
                    const auto entry = header.get(key);
                    if (!entry) throw std::logic_error("selected SDXL tensor is absent");
                    const auto stored = safetensors_dtype_to_torch(entry->dtype);
                    const auto source_element = static_cast<std::size_t>(c10::elementSize(stored));
                    const auto target = at::isFloatingType(stored) ? target_dtype : stored;
                    const auto target_element = static_cast<std::size_t>(c10::elementSize(target));
                    const auto elements = entry->bytes / source_element;
                    if (elements > SIZE_MAX / target_element)
                        throw std::overflow_error("SDXL destination tensor size overflow");
                    const auto bytes = HostWeightSlab::aligned_bytes(elements * target_element);
                    if (bytes > SIZE_MAX - component_storage[i] || bytes > SIZE_MAX - master_bytes)
                        throw std::overflow_error("SDXL destination layout size overflow");
                    component_storage[i] += bytes;
                    master_bytes += bytes;
                    break;
                }
            }
            if (master_bytes > SIZE_MAX - source_bytes)
                throw std::overflow_error("SDXL source/conversion peak size overflow");
            preparation.reserve(source_bytes + master_bytes);
            // Shared components were claimed before reservation and eviction.
            // No disk permit is held during eviction or component waits.
            if (source_bytes == 0) return {};
            auto source_claim = preparation.storage(source_bytes);
            disk_token = model_loader_gate().acquire();
            return source_claim;
        });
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
    out.source_read_bytes = file->data_bytes_read();
    if (want_embedded_vae) {
        out.vae = std::make_shared<Weights>(component_tenant(stem, "vae"),
                                            kPrefixVae, target_dtype, home);
    }

    const std::array<std::shared_ptr<Weights>*, 4> components{
        &out.unet, &out.clip_l, &out.clip_g, &out.vae};
    const std::array<ComponentPayloadHash*, 4> payloads{
        &out.unet_payload, &out.clip_l_payload, &out.clip_g_payload, &out.vae_payload};
    std::unordered_set<Weights*> producing;
    for (std::size_t i = 0; i < component_count; ++i) {
        if (!preparations[i]->producer()) continue;
        if (component_storage[i] != 0)
            (*components[i])->retain_preparation(preparation.storage(component_storage[i]));
        producing.insert(components[i]->get());
    }

    // STAGE 3 — markers + metadata (top-level, no component prefix).
    out.v_pred   = file->get(kMarkerVPred).has_value();
    out.ztsnr    = file->get(kMarkerZtsnr).has_value();
    out.metadata = file->metadata();
    const auto t_bags_end = clk::now();
    spdlog::info("sdxl_checkpoint[{}]:   stage2 init bags    = {} ms",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_bags_end - t_bags_begin).count());

    // Selected disk ranges are resident. Release disk serialization before
    // conversion or waiting for a peer's component publication.
    disk_token.release();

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
    const auto keys_snapshot = producing.empty() ? std::vector<std::string>{} : file->keys();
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
    n_threads = static_cast<unsigned>(std::max<std::size_t>(1, std::min<std::size_t>(n_threads, n_keys)));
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
            if (!producing.count(bucket)) continue;
            const auto t0 = clk::now();
            // Copy and convert once, directly into the final master slab.
            // The source view is temporary; no file reference escapes the copy.
            torch::Tensor ready =
                bucket->stage_host(file->materialize(key), target_dtype);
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
    // Use the same component layouts declared before reading the source.
    for (std::size_t i = 0; i < component_count; ++i) {
        if (preparations[i]->producer() &&
            !(*components[i])->reserve_storage(component_storage[i]))
            throw std::runtime_error("cannot allocate declared SDXL component storage: " + std::string(prefixes[i]));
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
    // Join workers before destroying their error state if thread creation fails.
    std::vector<std::jthread> threads;
    threads.reserve(n_threads);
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
    // No worker retains a source view after conversion. Release the read
    // allocation before publication or waiting for peer components.
    file.reset();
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

    // Publish every component produced here before waiting for any component
    // owned by another loader. Overlapping selections cannot wait in a cycle.
    for (std::size_t i = 0; i < component_count; ++i) {
        if (!preparations[i]->producer()) continue;
        auto& weights = *components[i];
        weights->finalize();
        if (weights->param_count() == 0)
            throw std::runtime_error("SDXL checkpoint has no tensors for " + std::string(prefixes[i]));
        const auto payload = known[i].valid() ? known[i] : component_payload(*weights);
        preparations[i]->publish(weights, payload);
    }
    for (std::size_t i = 0; i < component_count; ++i) {
        auto shared = preparations[i]->get();
        *components[i] = std::move(shared.weights);
        *payloads[i] = shared.payload;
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

    return out;
}

}  // namespace foxburrow
