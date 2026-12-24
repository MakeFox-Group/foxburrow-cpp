#pragma once

// Regional prompting — A1111 / sd-webui-regional-prompter "ADDCOMM/ADDCOL/
// ADDROW/ADDBASE" syntax in the positive (and optionally the negative)
// prompt. Splits a single prompt into N spatial regions, each with its
// own text conditioning and a binary spatial mask. The UNet's cross-
// attention (attn2) layers then composite per-region attention outputs
// via the masks; self-attention (attn1) passes through unchanged.
//
// Syntax:
//   "<base> ADDBASE <a> ADDCOL <b>"                → ADDBASE prefix, 2 cols
//   "<common> ADDCOMM <a> ADDCOL <b>"              → ADDCOMM is appended
//                                                     to every region
//   "<a> ADDCOL <b> ADDCOL <c>"                    → 3 cols (default 1:1:1)
//   "<a> ADDCOL:2 <b> ADDCOL <c>"                  → widths 1/4 : 2/4 : 1/4
//   "<top> ADDROW <bot>"                           → 2 rows
//   "<a> ADDROW <b> ADDCOL <c>"                    → 2D grid, row-major
//
// Negative prompt: if it contains matching keywords, it gets split the
// same way and paired region-by-region. Otherwise the same negative is
// used for every region. ADDCOMM in the negative is appended to every
// region's negative.
//
// Threading model: regional state is held in a thread_local pointer (see
// current_regional_state). One pipeline session per worker thread; the
// pipeline pushes its state before the denoise loop and pops on exit
// (RAII via RegionalScope).

#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

struct RegionInfo {
    std::string prompt;
    std::string negative;       // per-region negative
    float x0, y0, x1, y1;       // normalized [0, 1]
};

struct RegionalPromptResult {
    std::vector<RegionInfo> regions;
    std::string              base_prompt;          // ADDBASE prefix or "" if none
    std::string              negative_prompt;      // original full negative
    float                    base_ratio = 0.2f;    // unused for now
    bool                     has_per_region_neg = false;
};

// Lightweight keyword sniff. Avoids building the full result when the
// caller just wants to gate "is this a regional prompt at all?".
bool detect_regional_keywords(const std::string& prompt);

// Hard ceiling on region count. Every region costs a FULL CLIP-L + CLIP-G
// encode and a row in the [N, 77*chunks, 2048] stack, and the region count is
// linear in the number of ADDCOL/ADDROW keywords — so with the 64 MiB body cap
// a caller could reach tens of thousands of regions (a ~500 KB prompt gives
// ~70,000, i.e. a ~21 GiB stack) against an encode reservation sized for ONE.
// 64 is far beyond any real regional prompt: an 8x8 grid is already unusable.
inline constexpr std::size_t kMaxRegions = 64;

// Parse positive (+ negative). Always returns at least one region — if no
// keywords are present, returns a single full-image region with the
// original prompts verbatim. has_per_region_neg = true iff the negatives
// differ across regions.
//
// Throws std::runtime_error if the prompt asks for more than kMaxRegions.
// Rejecting rather than truncating is deliberate: silently dropping regions
// renders a DIFFERENT image with no signal to the caller.
RegionalPromptResult parse_regional_prompt(const std::string& positive,
                                           const std::string& negative);

// Build per-region masks at latent resolution. Output shape [N, 1, lat_h, lat_w]
// in `dtype` on `device`. Renormalised so every spatial position has masks
// summing to 1.0; pixels not covered by any region (integer rounding) get 1/N.
//
// The region boundaries are feathered with a separable Gaussian of sigma = 0.12 * min(lat_h, lat_w). This is
// what makes ATTENTION-mode regional a SOFT spatial influence on the cross-attn conditioning (left→A, right→B,
// blended across a wide seam) rather than a hard image split down the middle. On Dims: the sides may be a
// plan's symbols; the regions' rectangles are contents (scalars), the blur's radius a formula of the sides.
torch::Tensor build_region_masks(const std::vector<RegionInfo>& regions,
                                 const plan::Dim& lat_h, const plan::Dim& lat_w,
                                 torch::Device device, c10::ScalarType dtype);

// Active regional state shared by all cross-attention layers in one denoise.
//
// region_embeds:        [N, L, embed_dim] bf16/fp16 — cond text embeddings
//                       per region (the pipeline encodes each region's
//                       prompt separately): SDXL's L is 77 x chunks, aligned;
//                       Anima's the longest region's, region_lengths naming
//                       each region's own.
// region_masks:         [N, 1, lat_h, lat_w] bf16/fp16 — spatial gating
//                       mask, sums to 1 across N at every (y, x).
// uncond_region_embeds: optional [N, 77, embed_dim]. Set when negatives
//                       differ across regions. The cross-attn layer
//                       uses these for the uncond half of CFG.
// uncond_text_embeds:   optional [1, 77, embed_dim]. Used for the uncond
//                       half when negatives are shared across regions —
//                       a single SDPA pass, no compositing.
//
// Caching: cross-attention is called many times per denoise step (one per
// SpatialTransformer block) at different spatial resolutions. We cache
// the down-sampled masks by sequence length.
class RegionalAttnState {
public:
    RegionalAttnState() = default;

    bool                active = false;     // disabled by default
    torch::Tensor       region_embeds;
    // Each region's own context length, when the stack is padded past some of them (Anima: an uncapped prompt's
    // context can be longer than the adapter's 512; the stack takes the longest, the shorter zero-padded only to
    // stack): regional_attend narrows each region's keys and values back to its own, so a region attends what it
    // would alone (equal in value: per-token projections, the padding narrowed off; the batched projection may
    // round differently from a lone one). Empty: every region spans the stack's full length (SDXL, aligned by
    // chunks).
    std::vector<plan::Dim> region_lengths;
    torch::Tensor       region_masks;       // [N, 1, lat_h, lat_w]
    torch::Tensor       uncond_region_embeds;
    torch::Tensor       uncond_text_embeds;

    // ADDBASE for attention mode. When base_embeds is defined and
    // base_ratio > 0, the cross-attention layer runs an extra non-
    // regional SDPA with base_embeds and blends its output into the
    // mask-composited cond output as:
    //   cond_out = cond_out * (1 - base_ratio) + base_out * base_ratio
    // Cost: one extra SDPA per cross-attn layer per step (no mask
    // compositing — base is full-image). Skipped when undefined or
    // base_ratio == 0.
    torch::Tensor       base_embeds;        // [1, S, embed_dim] — cond half only
    float               base_ratio = 0.0f;  // [0, 1]

    // Actual DiT patch grid [grid_h, grid_w] for the CURRENT forward, published by the model
    // right after patchify (Anima/Cosmos: AnimaDiTImpl::forward). mask_for_seq_len uses it to
    // resize region_masks to the EXACT grid: the cross-attn only sees a scalar seq_len, and a
    // NON-square grid (e.g. 6×23 = 138) can't be recovered from that scalar by uniform-downscale
    // guessing. Not published (grid_published false: SDXL) → the square-ish k-heuristic.
    plan::Dim grid_h, grid_w;
    bool grid_published = false;
    void set_grid(const plan::Dim& h, const plan::Dim& w) { grid_h = h; grid_w = w; grid_published = true; }

    // Get the per-region mask resized for an attention layer at the given
    // sequence length (lat_h × lat_w → some lh × lw such that lh*lw == seq_len).
    // The result is [N, 1, lh, lw], renormalised. Cached.
    torch::Tensor mask_for_seq_len(const plan::Dim& seq_len);

private:
    struct CachedMask { plan::Dim seq_len; torch::Tensor mask; };
    std::vector<CachedMask> cache_;
    // Identity of the region_masks the cache_ entries were derived from. When
    // region_masks is reassigned (e.g. a hires pass rebuilds it at a new resolution),
    // mask_for_seq_len detects the change and drops the now-stale cache.
    const void*             cache_basis_ = nullptr;
};

// Thread-local active state pointer. Set to non-null by the pipeline
// during regional denoise; nullptr otherwise. The cross-attention layer
// reads this once per call.
RegionalAttnState* current_regional_state();
void               set_current_regional_state(RegionalAttnState* s);

// RAII guard: sets the thread-local on construction, clears on destruction.
class RegionalScope {
public:
    explicit RegionalScope(RegionalAttnState* s) : prev_(current_regional_state()) {
        set_current_regional_state(s);
    }
    ~RegionalScope() { set_current_regional_state(prev_); }
    RegionalScope(const RegionalScope&) = delete;
    RegionalScope& operator=(const RegionalScope&) = delete;
private:
    RegionalAttnState* prev_;
};

// The regional cross-attention itself: the image queries attended to each
// region's text and the results composited by the regions' spatial masks.
// Shared by every backbone's regional cross-attention (SDXL UNet
// CrossAttention, Anima/Cosmos CosmosAttention).
//
//   q       : [1, H, Lq, Dh]  — the image queries, heads split (projected, and
//                               normalised where the backbone normalises).
//   k, v    : [N, H, Lk, Dh]  — each region's text keys and values.
//   mask    : [N, Lq] (or any shape of N*Lq) — spatial mask at the query grid;
//                               sums to 1 per token.
//   returns : [1, Lq, H*Dh]   — heads merged, before the output projection.
//                               The caller blends ADDBASE in and projects.
//
// ONE REGION AT A TIME, summed as it goes. The regions used to be attended as
// one batch: the query copied N times, an [N, H, Lq, Dh] result, its merged
// copy and its masked copy, all alive together, each N times the size of
// anything else the backbone allocates at that grid. At a 2048x2048 SDXL hires
// pass (Lq 16384) three regions put some 335 MiB on the denoise stage's plan:
// the difference between a plan a 12 GB card admits and one that no card on
// maltose ever did (jobs 34483739.., 2026-11-17). Nothing needs the regions
// side by side: each one's attention reads only its own K/V, and the
// composite is a sum over regions.
//
// The arithmetic is the batched form's: each region's masked output is formed
// at the working precision, the sum over regions is carried in fp32 in region
// order, and it is rounded once at the end. (Byte for byte what the batched
// reduction gave for up to four regions, which is as many partial sums as
// that kernel keeps; from five up it may have added them in another order,
// and the last bit of the sum can differ from it.)
// `lengths` (RegionalAttnState::region_lengths): each region's own key length, its keys and values narrowed to it;
// empty, every region spans k's full length.
torch::Tensor regional_attend(const torch::Tensor& q, const torch::Tensor& k,
                              const torch::Tensor& v, const torch::Tensor& mask,
                              const std::vector<plan::Dim>& lengths = {});

}  // namespace foxburrow
