#include "foxburrow/vae_tile_selector.hpp"

#include "foxburrow/cost_model.hpp"   // vram_coeff coefficient home

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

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

// Fixed overhead the tiled path pays that the whole-image path does NOT:
// allocating + zeroing the fp32 accum/weights canvases, the cat/split of
// tile groups, the per-tile feather multiply, and the final divide. The
// per-pixel decode rate below does not capture any of this, so without it
// the model wrongly prefers tiling a small image by a sub-2ms margin even
// though tiling is measurably slower there (480×832: ~117ms tiled vs
// ~70ms whole). For large images the cuDNN-efficiency win from smaller
// tiles dwarfs this term, so it never blocks beneficial tiling — it only
// stops gratuitous tiling of images that comfortably decode whole.
constexpr double kTileSetupMs = 35.0;

// Hard cap on VAE tile size (latent units; 128 latent = 1024 px image). The
// selector never runs a tile larger than this: for images above 1024 px the
// untiled (T=0) and oversized candidates are skipped, so the VAE tiles into
// <=1024 px tiles. Bounds the per-tile peak (~1.15 GiB at T=128) so a hires
// pass fits WITHOUT evicting the resident gen model — keeping models in VRAM is
// worth more than an untiled VAE. (Tunable; promote to an INI knob if wanted.)
constexpr int kMaxVaeTileLatent = 128;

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
// Scales roughly as (T*8)². Per-tile-px coefficients + the persistent
// accumulator buffer (image-size × 3 × fp32) come from the ONE coefficient
// home (vram_coeff). peak_*_bytes return TRANSIENT activation only — VAE
// WEIGHTS are deliberately excluded: the ledger's available_bytes already
// nets out the resident VAE, and ensure_vram_for_stage adds the weight bytes
// (exact, real_size_for) itself via its unloaded-keep accounting. Folding a
// weight constant in here too would double-count (the bug that drove the old
// `selector_peak − 400 MiB guess` re-derivation in sdxl_helpers).
constexpr double kDecodeBytesPerPx = vram_coeff::kSdxlVaeDecodeTilePxBpp;
constexpr double kEncodeBytesPerPx = vram_coeff::kSdxlVaeEncodeTilePxBpp;
constexpr double kAccumBytesPerPx  = vram_coeff::kVaeAccumBytesPerPx;

// Tiles are not required to be square: the nominal latent edge `T` is
// clamped independently per axis to the image's latent extent (matching
// tiled_vae_*’s runtime behaviour). A 60-wide / 104-tall latent with T=96
// is scored as a 60×96 tile, not a 96×96 one — so the selector sees the
// real (smaller) peak and real (fewer) tile count for non-square images
// and can pick a larger, more efficient tile than a square-only model would.
struct ClampedTile {
    int h_px, w_px;     // actual tile size in IMAGE pixels
    int n_tiles;        // total tiles across the image
    int long_edge_px;   // larger tile edge — drives the cuDNN-tactic curve
};
ClampedTile clamp_tile(int tile_size_latent, int latent_h, int latent_w) {
    if (tile_size_latent <= 0) {           // no-tile: one tile = whole image
        return {latent_h * 8, latent_w * 8, 1, std::max(latent_h, latent_w) * 8};
    }
    const int th = std::min(tile_size_latent, latent_h);
    const int tw = std::min(tile_size_latent, latent_w);
    const int n_h = (latent_h + th - 1) / th;
    const int n_w = (latent_w + tw - 1) / tw;
    return {th * 8, tw * 8, std::max(1, n_h * n_w), std::max(th, tw) * 8};
}

std::size_t peak_decode_bytes(int tile_size_latent, int tile_batch,
                              int out_h, int out_w, double bytes_per_tile_px) {
    const ClampedTile ct = clamp_tile(tile_size_latent, out_h / 8, out_w / 8);
    const std::size_t per_tile = static_cast<std::size_t>(
        (bytes_per_tile_px > 0.0 ? bytes_per_tile_px : kDecodeBytesPerPx)
        * ct.h_px * ct.w_px);
    const std::size_t batched_peak = per_tile *
        static_cast<std::size_t>(std::max(1, tile_batch));
    const std::size_t accum = static_cast<std::size_t>(
        kAccumBytesPerPx * static_cast<double>(out_h) * out_w);
    return batched_peak + accum;   // TRANSIENT only — weights handled by ensure_vram
}

std::size_t peak_encode_bytes(int tile_size_latent, int tile_batch,
                              int in_h, int in_w) {
    const ClampedTile ct = clamp_tile(tile_size_latent, in_h / 8, in_w / 8);
    const std::size_t per_tile = static_cast<std::size_t>(
        kEncodeBytesPerPx * ct.h_px * ct.w_px);
    const std::size_t batched_peak = per_tile *
        static_cast<std::size_t>(std::max(1, tile_batch));
    // audit: the encode accumulator is [B,4,H/8,W/8] fp32 = 4ch × 4B = 16 B per LATENT pixel.
    // The old `kAccumBytesPerPx (12, a 3ch image-space coeff) × latents × 4` gave 48 B/latent-px,
    // ~3× the truth — conservative but biased the selector toward smaller tiles / more eviction.
    constexpr double kEncodeAccumBytesPerLatentPx = 16.0;  // 4 fp32 channels
    const std::size_t accum = static_cast<std::size_t>(
        kEncodeAccumBytesPerLatentPx * static_cast<double>(in_h / 8) * (in_w / 8));
    return batched_peak + accum;   // TRANSIENT only — weights handled by ensure_vram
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
    const ClampedTile ct = clamp_tile(tile_size_latent, out_h / 8, out_w / 8);

    // Per-tile-pixel cost (microseconds per pixel). Quadratic well around
    // T=96 (768 px tile); deep penalty for very small or very large tiles.
    // The cuDNN tactic is driven by the LONGER tile edge, so the penalty
    // curve keys on that (a 60×768 tile behaves like a 768 tile, not 60).
    const double T = static_cast<double>(ct.long_edge_px);
    const double T_opt = 768.0;
    const double penalty = (T - T_opt) * (T - T_opt) / (T_opt * T_opt);   // 0 at optimum
    const double base_us_per_px = 0.40;        // optimum rate
    const double us_per_px = base_us_per_px * (1.0 + 1.5 * penalty);

    // Kernel-launch overhead per tile group. Fewer (non-square) tiles → fewer groups.
    const int n_groups = (ct.n_tiles + std::max(1, tile_batch) - 1)
                       / std::max(1, tile_batch);
    const double launch_ms = 25.0 * n_groups;
    const double setup_ms = (tile_size_latent > 0) ? kTileSetupMs : 0.0;

    return setup_ms + launch_ms + (output_pixels * us_per_px) / 1000.0;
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
    const ClampedTile ct = clamp_tile(tile_size_latent, in_h / 8, in_w / 8);

    const double T = static_cast<double>(ct.long_edge_px);
    const double T_opt = 512.0;   // ← T=64 latent = 512 px (encode optimum)
    const double penalty = (T - T_opt) * (T - T_opt) / (T_opt * T_opt);
    const double base_us_per_px = 0.28;   // encode ~30% faster than decode at optimum
    const double us_per_px = base_us_per_px * (1.0 + 2.5 * penalty);

    const int n_groups = (ct.n_tiles + std::max(1, tile_batch) - 1)
                       / std::max(1, tile_batch);
    const double launch_ms = 25.0 * n_groups;
    const double setup_ms = (tile_size_latent > 0) ? kTileSetupMs : 0.0;

    return setup_ms + launch_ms + (in_pixels * us_per_px) / 1000.0;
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
    TenantId token;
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
    // Anima (Cosmos DiT + Qwen3 + T5) and Flux2 — the DiT is needed again the very next stage
    // (dit_sample_hires follows hires_encode), and it's small, so a VAE tile decision must NEVER
    // evict it: shrink the tile instead. This is the "don't evict the DiT" invariant.
    if (family == "anima" || family == "flux2") return true;
    // Wan (video): the DiT is 9.6 GiB fp16 and takes ~30 s to reload, so a tile
    // decision must never evict it either. The umT5 is deliberately NOT hot — it
    // runs once, first, and is expected to be evicted before dit_sample.
    if (family == "wan" && subkind == "wan_dit") return true;
    return false;
}

std::vector<EvictCandidate> gather_evict_candidates(
    const Gpu& card,
    const std::unordered_set<TenantId>& active_tokens)
{
    std::vector<EvictCandidate> out;
    auto snap = card.residency_snapshot();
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
    const Gpu&          card,
    std::size_t         free_vram,
    int                 out_h,
    int                 out_w,
    int                 requested_tile_batch,
    const std::unordered_set<TenantId>& active_tokens,
    PeakFn&&            peak_fn,
    TimeFn&&            time_fn,
    const char*         op_label,
    int                 max_tile_latent,
    bool                allow_whole_frame)
{
    const int latent_h = out_h / 8;
    const int latent_w = out_w / 8;

    auto evict = gather_evict_candidates(card, active_tokens);

    // Budget for the most aggressive eviction: free_vram + every
    // candidate's bytes.
    std::size_t evict_total_bytes = 0;
    double      evict_total_reload_ms = 0.0;
    for (const auto& c : evict) {
        evict_total_bytes     += c.bytes;
        evict_total_reload_ms += c.reload_ms;
    }
    // For each candidate tile_size, find (min_evict_bytes, choice).
    struct Option {
        int tile_size, tile_batch;
        std::size_t peak_bytes;
        std::size_t evict_bytes_required;
        double      decode_ms;
        // Cost: decode time PLUS reload-on-next of components we'd evict.
        double      total_cost_ms;
        std::vector<TenantId> evict_tokens;
        double      evict_reload_ms;
    };
    std::vector<Option> options;
    options.reserve(candidate_tile_sizes().size() * 3);

    std::set<std::pair<int,int>> seen_rects;   // dedupe identical clamped tiles
    for (int T : candidate_tile_sizes()) {
        if (T <= 0 && !allow_whole_frame) continue;   // encode path forbids whole-frame
        // Max-tile cap: never exceed max_tile_latent. Skips untiled (T=0) and oversized
        // tiles for images above the cap → forces <=cap-px tiling that fits without
        // evicting the resident model on hires passes.
        {
            const int eff_h = (T <= 0) ? latent_h : std::min(T, latent_h);
            const int eff_w = (T <= 0) ? latent_w : std::min(T, latent_w);
            if (eff_h > max_tile_latent || eff_w > max_tile_latent) continue;
        }
        // A tile that clamps to ≥ BOTH axes covers the whole image. Skip it as redundant with
        // the no-tile case (T=0) ONLY when whole-frame is allowed; when it's forbidden (encode
        // safety) keep it so a small image still gets a valid single-tile option (dedup below
        // collapses the several oversized T to one rect) instead of falling to the evict-fallback.
        if (T > 0) {
            if (allow_whole_frame && T >= latent_h && T >= latent_w) continue;
            const auto rect = std::make_pair(std::min(T, latent_h),
                                             std::min(T, latent_w));
            if (!seen_rects.insert(rect).second) continue;
        }

        // For tile_batch, walk down from requested to 1 — we'd rather
        // shrink tile_batch than tile_size since tile_batch reduces
        // memory linearly while tile_size reduces quadratically and
        // hurts throughput more.
        for (int B = std::max(1, requested_tile_batch); B >= 1; --B) {
            const std::size_t peak = peak_fn(T, B, out_h, out_w);
            const double      time = time_fn(T, B, out_h, out_w);

            // Find minimum eviction bytes needed to make this fit.
            // Walk the cheapest-first eviction list.
            //
            // KNOWN BLIND SPOT (pre-band shape, unchanged by the split):
            // free_vram arrives as arena_max_contiguous =
            // min(workspace-band VA run, obtainable physical), and eviction
            // credit can only ever raise the PHYSICAL term — evicting
            // durable tenants returns not one byte of workspace-band VA. If
            // the min() was VA-bound (gap drained + fragmented territory:
            // the va_alarm arm-2 state), a tile admitted here can still
            // refuse va_exhausted mid-decode. Mitigations: the 4x VA reserve
            // makes VA-bound rare, and the decode's step-down OOM fallback
            // re-consults arena_max_contiguous at failure time.
            std::size_t cum_freed = 0;
            std::vector<TenantId> cum_evict;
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

    // Report the actual (possibly non-square) latent tile the impl will use.
    const ClampedTile rect = clamp_tile(best->tile_size, latent_h, latent_w);
    spdlog::info("vae-tile-selector ({}): chose tile={} ({}x{} latent, {} tiles) "
                 "batch={} peak={:.0f} MiB free={:.0f} MiB "
                 "evict={} comp(s) ({:.0f} MiB, +{:.0f} ms reload-next) "
                 "predicted decode={:.0f} ms",
                 op_label, best->tile_size,
                 rect.h_px / 8, rect.w_px / 8, rect.n_tiles,
                 best->tile_batch,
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
    const Gpu&          card,
    std::size_t         free_vram,
    int                 output_h,
    int                 output_w,
    int                 requested_tile_batch,
    const std::unordered_set<TenantId>& active_tokens,
    int                 max_tile_latent,
    bool                allow_whole_frame,
    double              bytes_per_tile_px)
{
    // Bind the caller's per-tile-pixel cost into the peak function so the
    // selector sizes against the SAME coefficient the caller's own reservation
    // will charge. Anima passes its Wan-VAE figure; SDXL takes the default.
    auto peak = [bytes_per_tile_px](int t, int b, int h, int w) {
        return peak_decode_bytes(t, b, h, w, bytes_per_tile_px);
    };
    return pick_generic(card, free_vram, output_h, output_w,
                        requested_tile_batch, active_tokens,
                        peak, decode_time_ms, "decode",
                        max_tile_latent, allow_whole_frame);
}

VAETileChoice pick_vae_tile_encode(
    const Gpu&          card,
    std::size_t         free_vram,
    int                 input_h,
    int                 input_w,
    int                 requested_tile_batch,
    const std::unordered_set<TenantId>& active_tokens,
    int                 max_tile_latent,
    bool                allow_whole_frame)
{
    return pick_generic(card, free_vram, input_h, input_w,
                        requested_tile_batch, active_tokens,
                        peak_encode_bytes, encode_time_ms, "encode",
                        max_tile_latent, allow_whole_frame);
}

}  // namespace foxburrow
