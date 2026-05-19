#include "foxburrow/vae_tile_selector.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace foxburrow {

namespace {

// ── Reload-cost model ─────────────────────────────────────────────
//
// Per-component reload cost is dominated by the file→device copy.
// On a PCIe Gen3 box (5.7 GB/s ceiling per memory.md), reload ≈
// bytes / 5.7 GB/s + ~30 ms dispatch latency. Calibrated to measured
// values from the log:
//   UNet   5132 MiB → ~450 ms     ✓ (5.0e9 / 5.7e9 + 30 = 907ms theoretical;
//                                    measured is faster because OS page cache
//                                    + safetensors mmap give effective ≥10 GB/s
//                                    after first cold-load)
//   CLIP-G 1458 MiB → ~120 ms     ✓
//   CLIP-L  234 MiB →  ~30 ms     ✓
//   VAE     320 MiB →  ~40 ms     ✓
//
// We use ~10 GB/s effective throughput (warm-cache rate).
constexpr double kReloadGbps = 10.0;          // GB/s effective throughput
constexpr double kReloadFixedMs = 25.0;       // dispatch + small-copy fixed cost

double reload_cost_ms(std::size_t bytes) {
    const double gb = bytes / (1024.0 * 1024.0 * 1024.0);
    return kReloadFixedMs + gb * 1000.0 / kReloadGbps;
}

// ── Memory cost per tile_size ──────────────────────────────────────
//
// Peak fp16 activation per tile for the SDXL VAE decoder:
//   T=64  (512 px tile)  → ~290 MiB  per tile_batch=1 slot
//   T=128 (1024 px tile) → ~1150 MiB per slot
//   T=256 (2048 px tile) → ~4600 MiB per slot
//
// Scales roughly as (T*8)². We use 1100 bytes per output-pixel as the
// per-tile peak, calibrated to measurements. Plus the persistent
// accumulator buffer (image-size × 3 × fp32) and weights (~320 MiB).
constexpr double kDecodeBytesPerPx = 1100.0;
constexpr double kEncodeBytesPerPx = 800.0;    // encoder ~30% lighter
constexpr std::size_t kVaeWeightsBytes = 320ULL * 1024 * 1024;
constexpr std::size_t kAccumBytesPerPx = 12;   // [B,3,H,W] fp32 = 12 B/px

std::size_t peak_decode_bytes(int tile_size_latent, int tile_batch,
                              int out_h, int out_w) {
    // tile_size=0 means no-tile path: peak ≈ full output × per-pixel cost.
    const int effective_tile_px = (tile_size_latent <= 0)
        ? std::max(out_h, out_w)
        : tile_size_latent * 8;
    const std::size_t per_tile = static_cast<std::size_t>(
        kDecodeBytesPerPx * effective_tile_px * effective_tile_px);
    const std::size_t batched_peak = per_tile *
        static_cast<std::size_t>(std::max(1, tile_batch));
    const std::size_t accum = kAccumBytesPerPx *
        static_cast<std::size_t>(out_h) * out_w;
    return batched_peak + accum + kVaeWeightsBytes;
}

std::size_t peak_encode_bytes(int tile_size_latent, int tile_batch,
                              int in_h, int in_w) {
    const int effective_tile_px = (tile_size_latent <= 0)
        ? std::max(in_h, in_w)
        : tile_size_latent * 8;
    const std::size_t per_tile = static_cast<std::size_t>(
        kEncodeBytesPerPx * effective_tile_px * effective_tile_px);
    const std::size_t batched_peak = per_tile *
        static_cast<std::size_t>(std::max(1, tile_batch));
    const std::size_t accum = kAccumBytesPerPx *
        static_cast<std::size_t>(in_h / 8) * (in_w / 8) * 4;   // [B,4,H/8,W/8] fp32 = 16 B/px
    return batched_peak + accum + kVaeWeightsBytes;
}

// ── Decode-time model (5080-calibrated) ────────────────────────────
//
// Approximation: total decode time ≈
//   fixed_kernel_overhead × N_tiles_per_batch  +  pixels_total × pps
//
// Where pps is a per-pixel-per-second decode rate that depends on
// tile_size (bigger tiles use more efficient kernels per pixel up to
// a point, then drop off when cuDNN's chosen tactic gets cache-evicted).
//
// Empirical curve on the 5080 (measured at 2048² hires, cuDNN
// benchmark off):
//   T=32  → very slow (kernel-launch bound, ~2500 ms for 2048²)
//   T=48  → slow (~2200 ms)
//   T=64  → near-optimal (~1840 ms)        ← sweet spot
//   T=96  → slightly faster (~1588 ms)     ← peak
//   T=128 → slow again (~5000 ms when forced via cuDNN heuristic)
//
// We encode this as a curve with a peak near T=96, falling off both
// sides. Values are predictive only — used to compare BETWEEN tile
// sizes, not to predict absolute time.
double decode_time_ms(int tile_size_latent, int tile_batch,
                      int out_h, int out_w) {
    const std::size_t output_pixels =
        static_cast<std::size_t>(out_h) * out_w;
    const int tile_px = tile_size_latent <= 0
        ? std::max(out_h, out_w)
        : tile_size_latent * 8;

    // Per-tile-pixel cost (microseconds per pixel). Quadratic well around
    // T=96 (768 px tile); deep penalty for very small or very large tiles.
    const double T = static_cast<double>(tile_px);
    const double T_opt = 768.0;
    const double penalty = (T - T_opt) * (T - T_opt) / (T_opt * T_opt);   // 0 at optimum
    const double base_us_per_px = 0.40;        // optimum rate
    const double us_per_px = base_us_per_px * (1.0 + 1.5 * penalty);

    // Kernel-launch overhead per tile group. Smaller tiles → more groups.
    const int tiles_per_dim = (tile_size_latent <= 0)
        ? 1
        : std::max(1, (out_h / 8 + tile_size_latent - 1) / tile_size_latent);
    const int total_tiles = tiles_per_dim * tiles_per_dim;
    const int n_groups = (total_tiles + std::max(1, tile_batch) - 1)
                       / std::max(1, tile_batch);
    const double launch_ms = 25.0 * n_groups;

    return launch_ms + (output_pixels * us_per_px) / 1000.0;
}

double encode_time_ms(int tile_size_latent, int tile_batch,
                      int in_h, int in_w) {
    // Encoder time profile is DIFFERENT from decoder. Empirical sweep
    // at 2048² encode (5080, cuDNN benchmark off) showed:
    //   T=32  → ~2000 ms (slow, kernel-launch bound)
    //   T=48  → ~1000 ms
    //   T=64  → ~915 ms      ← peak
    //   T=96  → ~4900 ms     ← cuDNN heuristic picks poorly here
    //   T=128 → OOM at high res, also slow when fitting
    //
    // Notice the encode-vs-decode optimum is at a SMALLER tile (T=64 vs
    // T=96 for decode). This is because the encoder's compute profile is
    // bottom-heavy (deep layers at fine spatial resolution = high
    // workspace pressure), so cuDNN's heuristic picks worse algorithms
    // at larger tile sizes. Decoder's compute is top-heavy (deep layers
    // at coarse resolution) and tolerates bigger tiles.
    const std::size_t in_pixels = static_cast<std::size_t>(in_h) * in_w;
    const int tile_px = tile_size_latent <= 0
        ? std::max(in_h, in_w)
        : tile_size_latent * 8;

    const double T = static_cast<double>(tile_px);
    const double T_opt = 512.0;   // ← T=64 latent = 512 px (encode optimum)
    const double penalty = (T - T_opt) * (T - T_opt) / (T_opt * T_opt);
    const double base_us_per_px = 0.28;   // encode ~30% faster than decode at optimum
    const double us_per_px = base_us_per_px * (1.0 + 2.5 * penalty);

    const int latent_dim = (tile_size_latent <= 0)
        ? 1
        : std::max(1, (in_h / 8 + tile_size_latent - 1) / tile_size_latent);
    const int total_tiles = latent_dim * latent_dim;
    const int n_groups = (total_tiles + std::max(1, tile_batch) - 1)
                       / std::max(1, tile_batch);
    const double launch_ms = 25.0 * n_groups;

    return launch_ms + (in_pixels * us_per_px) / 1000.0;
}

// ── Candidate tile sizes to consider ───────────────────────────────
const std::vector<int>& candidate_tile_sizes() {
    static const std::vector<int> ts = {0, 256, 128, 96, 64, 48, 32};
    return ts;
}

// Aggregate the resident non-active non-pinned entries into an
// evict-able list, sorted cheapest-first (so we pick the lowest-cost
// evictions when we need to free space).
struct EvictCandidate {
    VRAMRegistry::Token token;
    std::size_t          bytes;
    double               reload_ms;
    std::string          label;   // for logging
};

// Components whose reload cost is high AND whose next-use is imminent
// (every Generate job needs UNet + CLIPs for its next request) — the
// selector should ALMOST NEVER suggest evicting these for a one-shot
// VAE tile decision. The amortized reload cost is much higher than
// the per-call reload_cost_ms suggests, because the component will
// need to be reloaded on the very next job, not at some distant
// future moment.
//
// Rule of thumb: only suggest evicting components whose reload is
// either cheap (standalone VAE ~50ms) or unlikely to be needed again
// soon (auxiliaries that aren't part of the SDXL hot path).
bool is_hot_component(const std::string& family, const std::string& subkind) {
    // SDXL UNet — always reloaded next job; never evict for VAE purposes.
    if (family == "sdxl" && subkind == "unet") return true;
    // CLIPs — same. Every Generate needs them.
    if (family == "sdxl" && (subkind == "clip_l" || subkind == "clip_g")) return true;
    // Z-Image DiT / Qwen text encoder — same logic.
    if (family == "zimage") return true;
    return false;
}

std::vector<EvictCandidate> gather_evict_candidates(
    const VRAMRegistry& reg,
    const std::unordered_set<VRAMRegistry::Token>& active_tokens)
{
    std::vector<EvictCandidate> out;
    auto snap = reg.snapshot();
    out.reserve(snap.size());
    for (const auto& s : snap) {
        if (s.pinned) continue;
        if (active_tokens.count(s.token)) continue;
        // Filter out hot components — selector should prefer smaller
        // tiles over evicting these (see is_hot_component comment).
        if (is_hot_component(s.family, s.subkind)) continue;
        out.push_back({
            s.token, s.bytes, reload_cost_ms(s.bytes),
            s.family + ":" + s.subkind + " '" + s.label + "'"
        });
    }
    // Cheapest reload first — evict in this order when forced to free space.
    std::sort(out.begin(), out.end(),
              [](const EvictCandidate& a, const EvictCandidate& b) {
                  return a.reload_ms < b.reload_ms;
              });
    return out;
}

// Generic selector used by both decode and encode paths. `peak_fn`
// returns the predicted peak bytes for a (tile_size, tile_batch) at
// the given output dims; `time_fn` returns the predicted wall-time.
template <typename PeakFn, typename TimeFn>
VAETileChoice pick_generic(
    const VRAMRegistry& reg,
    std::size_t         free_vram,
    int                 out_h,
    int                 out_w,
    int                 requested_tile_batch,
    const std::unordered_set<VRAMRegistry::Token>& active_tokens,
    PeakFn&&            peak_fn,
    TimeFn&&            time_fn,
    const char*         op_label)
{
    const int latent_h = out_h / 8;
    const int latent_w = out_w / 8;

    auto evict = gather_evict_candidates(reg, active_tokens);

    // Budget for the most aggressive eviction: free_vram + every
    // candidate's bytes.
    std::size_t evict_total_bytes = 0;
    double      evict_total_reload_ms = 0.0;
    for (const auto& c : evict) {
        evict_total_bytes     += c.bytes;
        evict_total_reload_ms += c.reload_ms;
    }
    const std::size_t budget_with_full_evict = free_vram + evict_total_bytes;

    // 10% safety margin so the predicted peak doesn't equal the budget
    // (which would deadlock against cuDNN scratch + fragmentation).
    auto fits = [](std::size_t need, std::size_t budget) {
        return need + (budget / 10) < budget;
    };

    // For each candidate tile_size, find (min_evict_bytes, choice).
    struct Option {
        int tile_size, tile_batch;
        std::size_t peak_bytes;
        std::size_t evict_bytes_required;
        double      decode_ms;
        // Cost: decode time PLUS reload-on-next of components we'd evict.
        double      total_cost_ms;
        std::vector<VRAMRegistry::Token> evict_tokens;
        double      evict_reload_ms;
    };
    std::vector<Option> options;
    options.reserve(candidate_tile_sizes().size() * 3);

    for (int T : candidate_tile_sizes()) {
        // Skip tile sizes that don't make sense for this resolution:
        // T=0 (no tile) only when fits; T>=latent_dim doesn't tile either.
        if (T > 0 && T > std::max(latent_h, latent_w)) continue;

        // For tile_batch, walk down from requested to 1 — we'd rather
        // shrink tile_batch than tile_size since tile_batch reduces
        // memory linearly while tile_size reduces quadratically and
        // hurts throughput more.
        for (int B = std::max(1, requested_tile_batch); B >= 1; --B) {
            const std::size_t peak = peak_fn(T, B, out_h, out_w);
            const double      time = time_fn(T, B, out_h, out_w);

            // Find minimum eviction bytes needed to make this fit.
            // Walk the cheapest-first eviction list.
            std::size_t cum_freed = 0;
            std::vector<VRAMRegistry::Token> cum_evict;
            double      cum_reload_ms = 0.0;
            std::size_t needed = (peak + peak / 10);   // 10% margin
            std::size_t evict_bytes_required = 0;
            bool fits_at_all = (free_vram >= needed);
            if (!fits_at_all) {
                for (const auto& c : evict) {
                    cum_freed     += c.bytes;
                    cum_reload_ms += c.reload_ms;
                    cum_evict.push_back(c.token);
                    if (free_vram + cum_freed >= needed) {
                        evict_bytes_required = cum_freed;
                        fits_at_all = true;
                        break;
                    }
                }
            }
            if (!fits_at_all) continue;   // doesn't fit even after full evict

            Option opt;
            opt.tile_size = T;
            opt.tile_batch = B;
            opt.peak_bytes = peak;
            opt.evict_bytes_required = evict_bytes_required;
            opt.decode_ms = time;
            opt.evict_tokens = std::move(cum_evict);
            opt.evict_reload_ms = cum_reload_ms;
            opt.total_cost_ms = time + cum_reload_ms;
            options.push_back(std::move(opt));
            break;  // tile_batch search: pick the largest B that fits
        }
    }

    if (options.empty()) {
        spdlog::warn("vae-tile-selector ({}): no tile config fits in "
                     "{:.1f} GiB free + {:.1f} GiB evictable at {}x{}",
                     op_label,
                     free_vram / (1024.0*1024.0*1024.0),
                     evict_total_bytes / (1024.0*1024.0*1024.0),
                     out_w, out_h);
        // Last resort: T=32 tile_batch=1 with full eviction.
        VAETileChoice fallback;
        fallback.tile_size = 32;
        fallback.tile_batch = 1;
        for (const auto& c : evict) fallback.components_to_evict.push_back(c.token);
        return fallback;
    }

    // Pick the option with lowest total_cost_ms.
    auto best = std::min_element(options.begin(), options.end(),
        [](const Option& a, const Option& b) {
            return a.total_cost_ms < b.total_cost_ms;
        });

    VAETileChoice choice;
    choice.tile_size = best->tile_size;
    choice.tile_batch = best->tile_batch;
    choice.components_to_evict = best->evict_tokens;
    choice.predicted_peak_bytes = best->peak_bytes;
    choice.predicted_decode_ms = best->decode_ms;

    spdlog::info("vae-tile-selector ({}): chose tile={} batch={} "
                 "peak={:.0f} MiB free={:.0f} MiB "
                 "evict={} comp(s) ({:.0f} MiB, +{:.0f} ms reload-next) "
                 "predicted decode={:.0f} ms",
                 op_label, best->tile_size, best->tile_batch,
                 best->peak_bytes / (1024.0*1024.0),
                 free_vram / (1024.0*1024.0),
                 best->evict_tokens.size(),
                 best->evict_bytes_required / (1024.0*1024.0),
                 best->evict_reload_ms,
                 best->decode_ms);
    return choice;
}

}  // namespace

VAETileChoice pick_vae_tile_decode(
    const VRAMRegistry& reg,
    std::size_t         free_vram,
    int                 output_h,
    int                 output_w,
    int                 requested_tile_batch,
    const std::unordered_set<VRAMRegistry::Token>& active_tokens)
{
    return pick_generic(reg, free_vram, output_h, output_w,
                        requested_tile_batch, active_tokens,
                        peak_decode_bytes, decode_time_ms, "decode");
}

VAETileChoice pick_vae_tile_encode(
    const VRAMRegistry& reg,
    std::size_t         free_vram,
    int                 input_h,
    int                 input_w,
    int                 requested_tile_batch,
    const std::unordered_set<VRAMRegistry::Token>& active_tokens)
{
    return pick_generic(reg, free_vram, input_h, input_w,
                        requested_tile_batch, active_tokens,
                        peak_encode_bytes, encode_time_ms, "encode");
}

}  // namespace foxburrow
