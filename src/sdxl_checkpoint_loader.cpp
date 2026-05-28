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
    const auto t_start = std::chrono::steady_clock::now();
    const int home = numa::current_node();
    const std::string stem = path.stem().string();

    // STEP 1 — open + parse the file. The SafetensorsFile destructor at
    // the end of this function closes the fd, munmaps the data, and
    // frees any per-tensor `ready_` entries we built. Nothing the loader
    // returns retains a handle.
    auto file = SafetensorsFile::open(path);

    // STEP 2 — construct empty Weights bags. The optional VAE is only
    // materialised when the dispatcher hasn't already chosen a standalone
    // override. Per user directive: "the cache shouldn't give two fucks
    // about if we're using an embedded VAE or not. If there's no embedded
    // vae, leave the VAE model null."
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

    // STEP 3 — markers + metadata (top-level, no component prefix).
    out.v_pred   = file->get(kMarkerVPred).has_value();
    out.ztsnr    = file->get(kMarkerZtsnr).has_value();
    out.metadata = file->metadata();

    // STEP 4 — walk every tensor in the file, route by prefix, materialise
    // at target_dtype. Keys matching no component prefix (the v_pred /
    // ztsnr markers, anything else) are skipped — markers are already
    // captured above. Keys matching the VAE prefix are skipped when
    // `want_embedded_vae` is false.
    std::size_t routed = 0;
    std::size_t skipped_no_prefix = 0;
    std::size_t skipped_vae = 0;
    for (const auto& key : file->keys()) {
        Weights* bucket = nullptr;
        std::string_view stripped;
        std::tie(bucket, stripped) = route_tensor(
            key, out.unet, out.clip_l, out.clip_g,
            out.vae ? &*out.vae : nullptr);
        if (!bucket) {
            // Could be a top-level marker, kohya-bolted-on, or the
            // embedded VAE we're explicitly skipping.
            if (!want_embedded_vae &&
                starts_with(key, std::string_view{kPrefixVae})) {
                ++skipped_vae;
            } else {
                ++skipped_no_prefix;
            }
            continue;
        }
        // materialize_ready produces a malloc'd, dtype-converted,
        // contiguous CPU tensor independent of the mmap (the
        // implementation does raw.clone() or raw.to(dtype).contiguous()
        // — see src/safetensors.cpp:407-409). We move it into the
        // Weights bag; it outlives the SafetensorsFile destructor that
        // runs when `file` goes out of scope.
        const torch::Tensor& ready = file->materialize_ready(key, target_dtype);
        bucket->insert(std::string(stripped), ready);
        ++routed;
    }

    // STEP 5 — finalise the bags (computes bytes_).
    out.unet.finalize();
    out.clip_l.finalize();
    out.clip_g.finalize();
    if (out.vae) out.vae->finalize();

    // STEP 6 — sanity. If any required component came up empty, fail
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

    const auto t_end = std::chrono::steady_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        t_end - t_start).count();
    const double total_mib = out.bytes() / (1024.0 * 1024.0);

    spdlog::info(
        "sdxl_checkpoint: loaded {} ({:.1f} MiB total: unet={:.1f} clip_l={:.1f} "
        "clip_g={:.1f} vae={:s}) in {} ms — v_pred={} ztsnr={} home_node={} "
        "[routed={} skipped_vae={} other_top_level={}]",
        stem, total_mib,
        out.unet.bytes()   / (1024.0 * 1024.0),
        out.clip_l.bytes() / (1024.0 * 1024.0),
        out.clip_g.bytes() / (1024.0 * 1024.0),
        out.vae ? (std::to_string(out.vae->bytes() / (1024.0 * 1024.0)) + " MiB")
                : std::string{"(skipped — standalone override in use)"},
        ms, out.v_pred, out.ztsnr, home,
        routed, skipped_vae, skipped_no_prefix);

    // `file` drops here — fd closed, mmap freed, ready_ map destroyed.
    // The tensors we moved into the Weights bags are self-owning, so
    // they're unaffected.
    return out;
}

}  // namespace foxburrow
