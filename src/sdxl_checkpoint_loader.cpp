#include "foxburrow/sdxl_checkpoint_loader.hpp"

#include "foxburrow/numa.hpp"
#include "foxburrow/safetensors.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace foxburrow {

namespace {

// SDXL component prefixes — kept in lock-step with
// `ComponentManager::prefix_for` (`src/component_manager.cpp:95-103`).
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

SDXLCheckpoint load_sdxl_checkpoint(
    const std::filesystem::path& path,
    c10::ScalarType target_dtype,
    bool want_embedded_vae)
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

    // STAGE 1 — open + parse the file. mmap + parse_header() inside
    // SafetensorsFile::open. The SafetensorsFile destructor at the end
    // of this function closes the fd, munmaps the data, and frees any
    // per-tensor `ready_` entries we built. Nothing the loader returns
    // retains a handle.
    const auto t_open_begin = clk::now();
    auto file = SafetensorsFile::open(path);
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
    SDXLCheckpoint out{
        Weights(stem + ".unet",   kPrefixUnet,  target_dtype, home),
        Weights(stem + ".clip_l", kPrefixClipL, target_dtype, home),
        Weights(stem + ".clip_g", kPrefixClipG, target_dtype, home),
        std::nullopt,   // vae, populated below
        /*v_pred=*/false, /*ztsnr=*/false,
        /*metadata=*/{}, /*sha256=*/{}, /*home_node=*/home,
        /*source_path=*/path,
    };
    if (want_embedded_vae) {
        out.vae.emplace(stem + ".vae", kPrefixVae, target_dtype, home);
    }

    // STAGE 3 — markers + metadata (top-level, no component prefix).
    out.v_pred   = file->get(kMarkerVPred).has_value();
    out.ztsnr    = file->get(kMarkerZtsnr).has_value();
    out.metadata = file->metadata();
    const auto t_bags_end = clk::now();
    spdlog::info("sdxl_checkpoint[{}]:   stage2 init bags    = {} ms",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_bags_end - t_bags_begin).count());

    // STAGE 4 — walk every tensor, route by prefix, materialise at
    // target_dtype. Per-component timings + byte tallies captured so the
    // log shows where the time goes (typically UNet dominates).
    auto component_t0 = clk::now();
    std::size_t routed = 0;
    std::size_t skipped_no_prefix = 0;
    std::size_t skipped_vae = 0;
    struct PerComp {
        std::int64_t   ms = 0;
        std::size_t    params = 0;
        std::size_t    bytes  = 0;
    };
    PerComp pc_unet, pc_clip_l, pc_clip_g, pc_vae;
    const auto t_materialise_begin = clk::now();
    for (const auto& key : file->keys()) {
        Weights* bucket = nullptr;
        std::string_view stripped;
        std::tie(bucket, stripped) = route_tensor(
            key, out.unet, out.clip_l, out.clip_g,
            out.vae ? &*out.vae : nullptr);
        if (!bucket) {
            if (!want_embedded_vae &&
                starts_with(key, std::string_view{kPrefixVae})) {
                ++skipped_vae;
            } else {
                ++skipped_no_prefix;
            }
            continue;
        }
        const auto t0 = clk::now();
        const torch::Tensor& ready = file->materialize_ready(key, target_dtype);
        const auto t1 = clk::now();
        const auto dms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        const std::size_t nb = static_cast<std::size_t>(ready.nbytes());
        if (bucket == &out.unet)       { pc_unet.ms   += dms; ++pc_unet.params;   pc_unet.bytes   += nb; }
        else if (bucket == &out.clip_l) { pc_clip_l.ms += dms; ++pc_clip_l.params; pc_clip_l.bytes += nb; }
        else if (bucket == &out.clip_g) { pc_clip_g.ms += dms; ++pc_clip_g.params; pc_clip_g.bytes += nb; }
        else                           { pc_vae.ms    += dms; ++pc_vae.params;    pc_vae.bytes    += nb; }
        bucket->insert(std::string(stripped), ready);
        ++routed;
    }
    const auto t_materialise_end = clk::now();
    (void)component_t0;

    spdlog::info("sdxl_checkpoint[{}]:   stage4 materialise = {} ms total (routed={}, skipped_vae={}, other_top_level={})",
                 stem,
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_materialise_end - t_materialise_begin).count(),
                 routed, skipped_vae, skipped_no_prefix);
    spdlog::info("sdxl_checkpoint[{}]:     unet   {} params, {:.1f} MiB, {} ms ({:.1f} MiB/s)",
                 stem, pc_unet.params, pc_unet.bytes / (1024.0 * 1024.0),
                 pc_unet.ms,
                 pc_unet.ms > 0 ? (pc_unet.bytes / (1024.0 * 1024.0)) / (pc_unet.ms / 1000.0) : 0.0);
    spdlog::info("sdxl_checkpoint[{}]:     clip_l {} params, {:.1f} MiB, {} ms",
                 stem, pc_clip_l.params, pc_clip_l.bytes / (1024.0 * 1024.0), pc_clip_l.ms);
    spdlog::info("sdxl_checkpoint[{}]:     clip_g {} params, {:.1f} MiB, {} ms",
                 stem, pc_clip_g.params, pc_clip_g.bytes / (1024.0 * 1024.0), pc_clip_g.ms);
    if (want_embedded_vae) {
        spdlog::info("sdxl_checkpoint[{}]:     vae    {} params, {:.1f} MiB, {} ms",
                     stem, pc_vae.params, pc_vae.bytes / (1024.0 * 1024.0), pc_vae.ms);
    } else {
        spdlog::info("sdxl_checkpoint[{}]:     vae    skipped (standalone override in use)", stem);
    }

    // STAGE 5 — finalise the bags (computes bytes_).
    const auto t_finalize_begin = clk::now();
    out.unet.finalize();
    out.clip_l.finalize();
    out.clip_g.finalize();
    if (out.vae) out.vae->finalize();
    spdlog::info("sdxl_checkpoint[{}]:   stage5 finalize    = {} ms",
                 stem, ms_since(t_finalize_begin));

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
    require_nonempty("UNet (model.diffusion_model.*)", out.unet);
    require_nonempty("CLIP-L (conditioner.embedders.0.transformer.text_model.*)", out.clip_l);
    require_nonempty("CLIP-G (conditioner.embedders.1.model.*)", out.clip_g);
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
