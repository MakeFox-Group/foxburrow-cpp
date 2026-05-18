#pragma once

// INI-format daemon config (foxburrow.ini). Layout:
//
//   [server]      address, port, io_threads, hasher_threads, enabled
//   [dirs]        checkpoints, loras, zimage, upscalers, vaes
//   [tokenizers]  clip, qwen3
//   [caches]      checkpoint_gib, lora_gib
//   [defaults]    batch_window_ms, batch_max, vae_tile_batch,
//                 vae_safety_margin_mib, max_input_edge, max_output_edge
//   [vae]         sdxl, sd15, zimage — per-family default VAE override.
//                 Value is either a bare stem (looked up in [dirs].vaes as
//                 "<name>.safetensors") or an absolute path. Empty/missing =
//                 use the checkpoint's embedded VAE.
//   [GPU-<uuid>]  name, enabled, capabilities, vae_tile_batch,
//                 vae_safety_margin_mib, batch_window_ms, batch_max,
//                 max_input_edge, max_output_edge
//
// GPU sections are keyed by the canonical CUDA UUID
// (e.g. `GPU-1a2b3c4d-...`). At startup the daemon discovers all CUDA devices
// via `cudaDeviceGetUuid` and matches each to a [GPU-<uuid>] section. Cards
// without a section are NOT enabled. The master [server] enabled flag must be
// `true` for the daemon to start at all (safety, per old foxburrow).

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace foxburrow {

// All currently-recognized capability tags. Daemon validates against this list
// when parsing GPU sections; unknown tags log a warning. Tags marked
// "reserved" are accepted into the config but the daemon can't dispatch to
// them yet — they document intent for future features.
//
//   sdxl          implemented
//   sdxl_hires    implemented
//   sd15          reserved
//   sd15_hires    reserved
//   zimage        implemented
//   zimage_hires  reserved
//   upscale       partial (needs /upscale route)
//   tags          reserved
//   bgremove      reserved
extern const std::set<std::string>& known_capabilities();

struct ServerConfig {
    std::string address = "0.0.0.0";
    int  port = 8080;
    int  io_threads     = 4;
    int  hasher_threads = 4;
    // Master switch — daemon refuses to start unless explicitly true.
    bool enabled = false;
    // Shared bearer token for the API. Accepted as `Authorization: Bearer
    // <token>` or `?apikey=<token>`. Empty = auth disabled (dev mode, with
    // a startup warning). Constant-time compare on every request.
    std::string api_token;
};

struct DirsConfig {
    std::filesystem::path checkpoints;
    std::filesystem::path loras;
    std::filesystem::path zimage;
    std::filesystem::path upscalers;
    std::filesystem::path taggers;
    std::filesystem::path bgremovers;
    // JoyCaption (or other LLaVA-based) VLM model directory.
    std::filesystem::path vlm;
    // Directory of standalone VAE .safetensors files (e.g. sdxl-vae-fp16-fix).
    // Bare-name overrides in the [vae] section resolve against this dir.
    std::filesystem::path vaes;
};

struct TokenizersConfig {
    std::filesystem::path clip;    // dir with vocab.json + merges.txt
    std::filesystem::path qwen3;   // dir with tokenizer.json
};

struct CachesConfig {
    int checkpoint_gib = 20;
    int lora_gib       =  4;
    int vae_gib        =  4;
};

// Per-card knobs that may live in [defaults] (apply to all GPUs unless
// overridden in a [GPU-<uuid>] section).
struct DefaultsConfig {
    int batch_window_ms       = 0;
    int batch_max             = 1;
    // Tile-batched VAE forward — applied to BOTH encode and decode paths.
    // The pipeline reads the per-card value and uses it for tiled_vae_decode
    // and tiled_vae_encode_mean. A request can still override per-call via
    // ?tile_batch=N (decode) or ?enc_tile_batch=N (encode-only, mainly for
    // benchmarking).
    int vae_tile_batch        = 1;
    // Tile-batched RealESRGAN upscaler (rrdbnet_tiled_forward). Same idea
    // as vae_tile_batch — pack N tiles into one net->forward(). Cards with
    // small L2 / few SMs benefit most because per-launch overhead dominates.
    int upscale_tile_batch    = 1;
    // Headroom reserved on each GPU for cuDNN convolution workspaces.
    // 256 MiB suits typical SDXL/Z-Image conv stacks at fp16; bump higher if
    // you hit OOM during a forward pass.
    int cudnn_workspace_mib   = 256;
    int max_input_edge        = 4096;
    int max_output_edge       = 4096;
    // DeepCache (SDXL UNet block-level feature caching). interval ≤ 1
    // disables. branch_id ∈ {0, 1, 2}. OFF by default; opt in via
    // foxburrow.ini [defaults] cache_interval / hires_cache_interval.
    // The recommended hires-only setting (interval=5, branch=1) gives
    // ~1.8× on the hires denoise pass with no perceptible quality loss —
    // see scripts/bench_hires_quality.
    int cache_interval        = 1;
    int cache_branch_id       = 1;
    int hires_cache_interval  = 1;
};

// What this card primarily serves. Drives the endpoint-aware router.
//   primary — full SDXL/Z-Image worker. Runs /generate. May still serve
//             /upscale etc. as a fallback when no aux is available.
//   aux     — dedicated to small/fast endpoints (/upscale, /tag, /bgremove,
//             VAE-only handoffs from primaries). Won't be picked for
//             /generate unless no primary has capacity.
//   mixed   — no preference; treated as both. The default when role is
//             unset in the INI.
enum class GpuRole { Primary, Aux, Mixed };

struct GpuConfig {
    std::string uuid;                       // canonical "GPU-1a2b..." form
    std::string name;                       // human label (display only)
    bool enabled = true;
    GpuRole role = GpuRole::Mixed;
    // Model stems (e.g. "RealESRGAN_x2plus", "RMBG-2.0", "JTP_PILOT2") that
    // should NEVER be evicted from this card. ComponentManager + the caches
    // honor this in their eviction loops. Typical aux-card config pins the
    // upscaler + tagger + bgremover so they stay warm forever.
    std::set<std::string> pinned_models;
    std::set<std::string> capabilities;
    // Per-card overrides — std::nullopt = inherit from [defaults]
    std::optional<int> batch_window_ms;
    std::optional<int> batch_max;
    std::optional<int> vae_tile_batch;
    std::optional<int> upscale_tile_batch;
    std::optional<int> cudnn_workspace_mib;
    std::optional<int> max_input_edge;
    std::optional<int> max_output_edge;
};

// Per-family default VAE overrides. Each entry is either a bare stem
// (resolved against [dirs].vaes as `<name>.safetensors`) or an absolute
// path. Empty string = no override (use the checkpoint's embedded VAE).
struct VAEConfig {
    std::string sdxl;
    std::string sd15;
    std::string zimage;
};

struct Config {
    ServerConfig     server;
    DirsConfig       dirs;
    TokenizersConfig tokenizers;
    CachesConfig     caches;
    DefaultsConfig   defaults;
    VAEConfig        vae;
    std::vector<GpuConfig> gpus;            // one per [GPU-...] section
};

// Parse an INI file. Throws std::runtime_error on parse error.
// Returns the populated Config. Missing keys take their struct-default values.
Config load_config_from_ini(const std::filesystem::path& path);

// Helper: query whether a given GpuConfig declares the capability.
bool gpu_has_capability(const GpuConfig& g, const std::string& cap);

// Helper: resolve effective per-card value (override > defaults).
inline int eff_batch_window_ms(const GpuConfig& g, const DefaultsConfig& d) {
    return g.batch_window_ms.value_or(d.batch_window_ms);
}
inline int eff_batch_max(const GpuConfig& g, const DefaultsConfig& d) {
    return g.batch_max.value_or(d.batch_max);
}
inline int eff_vae_tile_batch(const GpuConfig& g, const DefaultsConfig& d) {
    return g.vae_tile_batch.value_or(d.vae_tile_batch);
}
inline int eff_upscale_tile_batch(const GpuConfig& g, const DefaultsConfig& d) {
    return g.upscale_tile_batch.value_or(d.upscale_tile_batch);
}
inline int eff_cudnn_workspace_mib(const GpuConfig& g, const DefaultsConfig& d) {
    return g.cudnn_workspace_mib.value_or(d.cudnn_workspace_mib);
}
inline int eff_max_input_edge(const GpuConfig& g, const DefaultsConfig& d) {
    return g.max_input_edge.value_or(d.max_input_edge);
}
inline int eff_max_output_edge(const GpuConfig& g, const DefaultsConfig& d) {
    return g.max_output_edge.value_or(d.max_output_edge);
}

// CUDA UUID discovery — for an active CUDA device index, returns the canonical
// "GPU-1a2b3c4d-..." form that matches nvidia-smi -L. Throws on cuda failure.
std::string cuda_device_uuid(int device_index);

// Resolve a VAE override string against the configured vaes dir.
//   ""                  → empty path (no override)
//   absolute path       → as-is
//   relative w/ slash   → as-is, interpreted relative to cwd
//   bare stem           → <vaes_dir>/<stem>.safetensors
// Does NOT check existence — caller decides whether to throw / warn.
std::filesystem::path resolve_vae_path(const std::string& name_or_path,
                                       const std::filesystem::path& vaes_dir);

}  // namespace foxburrow
