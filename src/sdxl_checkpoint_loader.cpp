#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/clip_l.hpp"   // clip_l_reads: the CLIP-L keys SDXL reads

#include "foxburrow/dtype.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/numa.hpp"
#include "foxburrow/residency.hpp"   // component_tenant — the ONE composer
#include "foxburrow/safetensors.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <optional>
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

// Whether `key` is a tensor of the component under `prefix` that the engine
// reads: under the prefix, and for CLIP-L one of the layers SDXL runs (its last
// layer and final norm never run: clip_l.hpp). The sizing pass and the router
// both ask this, so nothing unread is sized, read, kept or hashed.
bool reads_key(std::string_view prefix, std::string_view key) {
    if (!starts_with(key, prefix)) return false;
    return prefix != std::string_view{kPrefixClipL} || clip_l_reads(key.substr(prefix.size()));
}

// Returns (Weights* bucket, stripped_key) for the matching component, or
// (nullptr, "") if the key isn't a component parameter the engine reads. The `vae`
// pointer is null when the caller has asked to skip the embedded VAE.
std::pair<Weights*, std::string_view> route_tensor(
    std::string_view key,
    Weights& unet, Weights& clip_l, Weights& clip_g, Weights* vae)
{
    const std::string_view pu = kPrefixUnet;
    if (starts_with(key, pu)) return {&unet,   key.substr(pu.size())};
    const std::string_view pl = kPrefixClipL;
    if (starts_with(key, pl))
        return reads_key(pl, key) ? std::pair<Weights*, std::string_view>{&clip_l, key.substr(pl.size())}
                                  : std::pair<Weights*, std::string_view>{nullptr, {}};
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
    const FileContentIdentity& identity,
    c10::ScalarType target_dtype,
    bool want_embedded_vae,
    ModelPool::Preparation& preparation,
    const SDXLCheckpointPayloads* cached_payloads,
    bool include_unet, SdxlHostReadOptions read_options)
{
    const std::filesystem::path& path = identity.path;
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
    const std::array<const char*, 4> prefixes{kPrefixUnet, kPrefixClipL, kPrefixClipG, kPrefixVae};
    const std::array<ComponentPayloadHash, 4> known = cached_payloads
        ? std::array{cached_payloads->unet, cached_payloads->clip_l,
                     cached_payloads->clip_g, cached_payloads->vae}
        : std::array<ComponentPayloadHash, 4>{};
    std::array<std::optional<WeightPreparation>, 4> preparations;
    std::vector<std::string> selected;
    const std::size_t component_count = want_embedded_vae ? 4 : 3;
    const std::size_t component_begin = include_unet ? 0 : 1;
    for (std::size_t i = component_begin; i < component_count; ++i) {
        const auto domain = std::string("sdxl/") + prefixes[i] + "/" +
                            std::to_string(static_cast<int>(target_dtype));
        preparations[i].emplace(WeightPreparation::claim(domain, identity.sha256, known[i]));
        if (preparations[i]->producer()) selected.emplace_back(prefixes[i]);
    }
    std::vector<const void*> reused_allocations;
    for (std::size_t i = component_begin; i < component_count; ++i) {
        if (const auto ready = preparations[i]->ready())
            ready->weights->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
                reused_allocations.push_back(identity);
            });
    }
    preparation.protect(reused_allocations);
    std::array<std::size_t, 4> component_storage{};
    std::size_t master_bytes = 0;
    auto file = SafetensorsFile::open_header_selected(path, selected, identity.version);
    std::vector<std::pair<std::size_t, std::string>> source_order;
    std::vector<std::string> keys_snapshot;
    for (const auto& key : file->keys()) {
        for (std::size_t i = component_begin; i < component_count; ++i) {
            if (!preparations[i]->producer() || !reads_key(prefixes[i], key)) continue;
            const auto entry = file->get(key);
            source_order.emplace_back(entry->data_offset, key);
            const auto stored = safetensors_dtype_to_torch(entry->dtype);
            const auto target = at::isFloatingType(stored) ? target_dtype : stored;
            const auto elements = entry->bytes / static_cast<std::size_t>(c10::elementSize(stored));
            const auto element_bytes = static_cast<std::size_t>(c10::elementSize(target));
            if (elements > SIZE_MAX / element_bytes)
                throw std::overflow_error("SDXL destination tensor size overflow");
            const auto bytes = HostWeightSlab::aligned_bytes(elements * element_bytes);
            if (bytes > SIZE_MAX - component_storage[i] || bytes > SIZE_MAX - master_bytes)
                throw std::overflow_error("SDXL destination layout size overflow");
            component_storage[i] += bytes;
            master_bytes += bytes;
            break;
        }
    }
    std::sort(source_order.begin(), source_order.end());
    keys_snapshot.reserve(source_order.size());
    for (auto& [offset, key] : source_order) keys_snapshot.push_back(std::move(key));
    const std::size_t n_keys = keys_snapshot.size();
    const auto configured = materialise_threads();
    auto n_threads = configured > 0 ? static_cast<unsigned>(configured)
        : std::max(1u, std::min(std::thread::hardware_concurrency(), 8u));
    n_threads = std::min(n_threads, static_cast<unsigned>(std::clamp(runtime_tuning().safetensors_read_threads, 1, 64)));
    if (read_options.threads) n_threads = std::min(n_threads, read_options.threads);
    n_threads = static_cast<unsigned>(std::max<std::size_t>(1, std::min<std::size_t>(n_threads, n_keys)));
    auto window_limit = static_cast<std::size_t>(std::clamp(
        runtime_tuning().safetensors_read_chunk_mib, 1, 256)) << 20;
    if (read_options.chunk_bytes) window_limit = std::min(window_limit, read_options.chunk_bytes);
    std::vector<std::size_t> window_bytes;
    std::size_t peak = 0;
    // Fund only conversion windows: matching representations read directly into
    // final slabs. Under pressure reduce CPU fan-out and then the window, with
    // a finite admission ladder and no allocation or disk IO before success.
    for (;;) {
        window_bytes.assign(n_threads, 0);
        for (std::size_t i = 0; i < n_keys; ++i) {
            const auto entry = file->get(keys_snapshot[i]);
            const auto stored = safetensors_dtype_to_torch(entry->dtype);
            if (!at::isFloatingType(stored) || stored == target_dtype) continue;
            window_bytes[i % n_threads] = std::max(window_bytes[i % n_threads],
                HostWeightSlab::aligned_bytes(std::min(entry->bytes, window_limit)));
        }
        peak = master_bytes;
        for (const auto bytes : window_bytes) {
            if (bytes > SIZE_MAX - peak) throw std::overflow_error("SDXL bounded-read peak overflow");
            peak += bytes;
        }
        const auto reduce = [&] {
            if (peak == master_bytes) return false;
            if (n_threads > 1) n_threads = std::max(1u, n_threads / 2);
            else if (window_limit > HostWeightSlab::aligned_bytes(1))
                window_limit = std::max(HostWeightSlab::aligned_bytes(1), window_limit / 2);
            else return false;
            return true;
        };
        // The initial CPU fan-out may exceed the whole domain although a
        // smaller window fits. Reduce it before reserve's permanent-size check.
        const auto limit = preparation.capacity_limit();
        if (master_bytes < limit && peak > limit && reduce()) continue;
        try {
            preparation.reserve(peak);
            break;
        } catch (const HostCapacityUnavailable&) {
            if (!reduce()) throw;
        }
    }
    std::vector<std::shared_ptr<HostWeightSlab>> windows(n_threads);
    for (std::size_t i = 0; i < windows.size(); ++i) if (window_bytes[i]) {
        windows[i] = HostWeightSlab::make(window_bytes[i], preparation.storage(window_bytes[i]));
        if (!windows[i]) throw std::runtime_error("SDXL funded read-window allocation failed");
    }
    ModelLoaderGate::Token disk_token;
    std::optional<SafetensorsReadSession> reader;
    if (!keys_snapshot.empty()) {
        disk_token = model_loader_gate().acquire();
        reader.emplace(path, file);
    }
    spdlog::info("sdxl_checkpoint[{}]: bounded preparation final={:.1f} MiB read_windows={:.1f} MiB workers={}",
        stem, master_bytes / (1024.0 * 1024.0), (peak - master_bytes) / (1024.0 * 1024.0), n_threads);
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
    out.source_read_bytes = 0;
    if (want_embedded_vae) {
        out.vae = std::make_shared<Weights>(component_tenant(stem, "vae"),
                                            kPrefixVae, target_dtype, home);
    }

    const std::array<std::shared_ptr<Weights>*, 4> components{
        &out.unet, &out.clip_l, &out.clip_g, &out.vae};
    const std::array<ComponentPayloadHash*, 4> payloads{
        &out.unet_payload, &out.clip_l_payload, &out.clip_g_payload, &out.vae_payload};
    std::unordered_set<Weights*> producing;
    for (std::size_t i = component_begin; i < component_count; ++i) {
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

    // CPU readers reuse their exact funded source windows and convert directly
    // into final component slabs. No whole selected-file payload is retained.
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

    // Each worker owns a reusable source window and writes disjoint final slots.
    struct Out { Weights* bucket; std::string stripped; torch::Tensor tensor; };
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
            const auto entry = file->get(key);
            const auto stored = safetensors_dtype_to_torch(entry->dtype);
            const auto target = at::isFloatingType(stored) ? target_dtype : stored;
            auto ready = bucket->allocate_host(entry->shape, target);
            reader->read_into(key, ready, windows[tid]);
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

    // Every worker is joined before publishing or destroying its source window.
    // Use the same component layouts declared before reading the source.
    for (std::size_t i = component_begin; i < component_count; ++i) {
        if (preparations[i]->producer() &&
            !(*components[i])->reserve_storage(component_storage[i]))
            throw std::runtime_error("cannot allocate declared SDXL component storage: " + std::string(prefixes[i]));
    }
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
    if (reader) {
        reader->verify_complete();
        out.source_read_bytes = reader->bytes_read();
        reader.reset();
    }
    disk_token.release();
    windows.clear();


    // Merge phase: serial, microseconds. Weights::insert moves a tensor
    // into params_; map insertion is the only real cost.
    for (auto& vec : per_thread) {
        for (auto& o : vec) {
            o.bucket->insert(std::move(o.stripped), std::move(o.tensor));
        }
    }
    // Drop header metadata before publication or waiting for peer components.
    file.reset();
    const auto t_materialise_end = clk::now();
    (void)component_t0;

    spdlog::info("sdxl_checkpoint[{}]:   stage4 read+materialise = {} ms total ({} threads, routed={}, skipped_vae={}, other_top_level={})",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_materialise_end - t_materialise_begin).count(),
                 n_threads,
                 routed.load(), skipped_vae.load(), skipped_no_prefix.load());
    spdlog::info("sdxl_checkpoint[{}]:     unet   {} params, {:.1f} MiB, {} ms aggregate read+convert",
                 stem, pc_unet.params.load(),
                 pc_unet.bytes.load() / (1024.0 * 1024.0), pc_unet.ms.load());
    spdlog::info("sdxl_checkpoint[{}]:     clip_l {} params, {:.1f} MiB, {} ms aggregate read+convert",
                 stem, pc_clip_l.params.load(),
                 pc_clip_l.bytes.load() / (1024.0 * 1024.0), pc_clip_l.ms.load());
    spdlog::info("sdxl_checkpoint[{}]:     clip_g {} params, {:.1f} MiB, {} ms aggregate read+convert",
                 stem, pc_clip_g.params.load(),
                 pc_clip_g.bytes.load() / (1024.0 * 1024.0), pc_clip_g.ms.load());
    if (want_embedded_vae) {
        spdlog::info("sdxl_checkpoint[{}]:     vae    {} params, {:.1f} MiB, {} ms aggregate read+convert",
                     stem, pc_vae.params.load(),
                     pc_vae.bytes.load() / (1024.0 * 1024.0), pc_vae.ms.load());
    } else {
        spdlog::info("sdxl_checkpoint[{}]:     vae    skipped (standalone override in use)", stem);
    }

    // Publish every component produced here before waiting for any component
    // owned by another loader. Overlapping selections cannot wait in a cycle.
    for (std::size_t i = component_begin; i < component_count; ++i) {
        if (!preparations[i]->producer()) continue;
        auto& weights = *components[i];
        weights->finalize();
        if (weights->param_count() == 0)
            throw std::runtime_error("SDXL checkpoint has no tensors for " + std::string(prefixes[i]));
        const auto payload = known[i].valid() ? known[i] : component_payload(*weights);
        preparations[i]->publish(weights, payload);
    }
    for (std::size_t i = component_begin; i < component_count; ++i) {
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
    if (include_unet) require_nonempty("UNet (model.diffusion_model.*)", *out.unet);
    else {
        out.unet.reset();
        // A verified file commitment is intentionally distinct from a complete
        // materialised payload hash; no partial master can alias the full one.
        out.unet_payload = payload_hash_of(identity.sha256 + ":sdxl-unet-descriptor:"
            + std::to_string(static_cast<int>(target_dtype)));
    }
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
