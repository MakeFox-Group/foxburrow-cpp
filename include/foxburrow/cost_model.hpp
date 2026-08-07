// cost_model — activation-memory formulas + measurement-backed store.
//
// Architecture (per ARCHITECTURE.md §2):
//   - Each Job / Stage's `expected_vram_cost` consults this module.
//   - First check the MeasurementStore for an existing measured peak for
//     this (op_tag, shape, arch, dtype) tuple.
//   - If absent, fall back to a per-op formula. Formulas are intentionally
//     pessimistic (better to over-reserve and not OOM than to under-reserve
//     and crash). The first successful run with StagePeakMeter records the
//     true peak, which then replaces the formula's estimate for future
//     placements.
//
// Step 0 scope: API + three representative formulas (SDXL UNet, SDXL VAE
// decode, CLIP-L text encode) + JSON-backed MeasurementStore. The rest of
// the formula table lands as the corresponding Stage subclasses get built
// in Step 1.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/stage_peak_meter.hpp"

#include <c10/core/ScalarType.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

// ============================================================================
// Per-pixel VRAM coefficients — the ONE home for every activation byte/pixel
// constant in the daemon. Anything that sizes VRAM (reservation seeds, the
// scheduler's expected_vram_cost, the dispatcher's pixel_limits gate) reads
// from here so they can never silently drift apart.
//
// TWO intentionally-different roles (NOT redundant fudge):
//   • *_seed_bpp — RESERVATION upper-bound seed. Pessimistic on purpose; used
//     only until a real StagePeakMeter measurement exists, then the measured
//     max ratchets the reservation. Guarantees first-run never OOMs.
//   • *_gate_bpp — capability/placement GATE (advertise-able resolution,
//     scheduler cost). Steady-state, optimistic — eviction + the ledger
//     enforce real safety at run time, so the gate is allowed to be looser
//     than the seed. This is a different question ("can this card ever host
//     it?") from the seed ("how much do I need this instant?").
// ============================================================================
namespace vram_coeff {

// Reservation seeds (bytes per pixel).
// SDXL UNet: the PRODUCTION-PROVEN steady-state coefficient (600 MiB /
// (640×768) = 1280 B/px) — the daemon reserved this successfully for months;
// the historical OOMs were ledger over-subscription (now fixed), never UNet
// activation under-estimates. Equals the gate coefficient (they unify: 1280
// IS reality). A larger "pessimistic" value (a prior 2660 guess) only forced
// needless hires eviction churn without preventing any real OOM. The hires
// path multiplies this by 1.5 in the formula. VAE seeds stay genuinely
// pessimistic because the VAE IS probed and the measured max ratchets them.
inline constexpr double kSdxlUnetSeedBpp      = 1280.0;
inline constexpr double kSdxlVaeDecodeSeedBpp = 700.0;   // per OUTPUT pixel, full image (no-selector seed)
// VAE tile-selector per-TILE-pixel transient coefficients (used when the
// selector explores tile sizes; ≥ the full-image output-px seed above so the
// selector-driven reservation is the more conservative of the two).
inline constexpr double kSdxlVaeDecodeTilePxBpp = 1100.0; // per tile px (decode)
// Anima/Wan VAE, per TILE pixel (decode). Anima's decode reservation has always
// charged 2048 B/px while its tile SELECTOR silently used the SDXL 1100 above —
// so the selector sized against a budget ~1.9x looser than admission would then
// enforce, and could pick a tile the reservation refused. Both now read this one
// constant, which is the conservative side of the disagreement (the reservation's
// figure), so unifying cannot make admission MORE permissive than it was.
// It is a legacy estimate rather than a measurement: it entered as a whole-frame
// per-decoded-pixel figure and was later reused per-tile-pixel. Worth measuring
// on a card that can run a large Anima decode; until then the safe side is right.
inline constexpr double kAnimaVaeDecodeTilePxBpp = 2048.0;
inline constexpr double kSdxlVaeEncodeTilePxBpp = 800.0;  // per tile px (encode, ~30% lighter)
// [B,3,H,W] fp32 blend accumulator = 12 B/px. NOT "exact" for the whole decode,
// as this used to claim: tiled_vae_decode_impl allocates a [1,1,H,W] fp32
// WEIGHTS plane beside it (a further 4 B/px) plus transient output+clamp buffers
// for the final divide. 12 is the accumulator alone. Deliberately left at 12
// rather than raised: it is one term in a sum whose per-tile coefficient already
// carries a fudge factor, and inflating a second term to cover the first's
// slack would double-count. The claim was the bug, not the number.
inline constexpr double kVaeAccumBytesPerPx     = 12.0;
inline constexpr double kZImageDitSeedBpp     = 1200.0;  // pessimistic; gate uses 600
inline constexpr double kFlux2DitSeedBpp      = 2200.0;  // pessimistic; gate uses 1100
inline constexpr double kEsrganSeedBpp        = 4500.0;  // per OUTPUT pixel
// Z-Image (Flux) VAE decode, per image pixel. MEASURED ~5090 B/px on a real
// 2048²/1792² decode (a 2.77 Mpx tile peaked ~14 GiB); the old 4500 was NOT
// the "guaranteed over-estimate" this seed is supposed to be, so a tile sized
// against it (budget/bpp) came out too big and OOM'd. 5300 = measured + ~4%.
// NOTE: this only makes the reservation/tile-sizing honest (no OOM); high-res
// Z-Image still hits the flux-VAE tiling-degradation >1152² — a real tile/gate
// fix is needed before Z-Image high-res is production-quality.
inline constexpr double kFluxVaeDecodeSeedBpp = 5300.0;  // Z-Image VAE, per image pixel
// Flux2 VAE decode seed — SEPARATE from the Z-Image constant, but the SAME
// magnitude because it is the SAME problem. AUDIT-CORRECTED: Flux2VAEImpl::decode
// (flux2_vae.cpp) runs the decoder WHOLE-IMAGE — it does NOT tile. The prior
// 1400 B/px seed was justified by a "Flux2's VAE decode tiles" comment that was
// simply false, so it UNDER-reserved at hi-res and a large untiled decode OOM'd.
// Because the decode is untiled, the seed must scale with the FULL H*W footprint
// (the reserve site already multiplies by req.width*req.height — full frame, no
// tile divisor). This is the SAME flux-family VAE topology as Z-Image's untiled
// decode (ch=128, ch_mult=[1,2,4,4]) which MEASURED ~5090 B/px on a real
// high-res decode; the Flux2 decoder is if anything slightly heavier (3 res
// blocks/level vs 2). 5300 B/px = that measured value + ~4% — a guaranteed
// over-estimate StagePeakMeter ratchets down after the first real run. This is a
// RESERVATION-ONLY change: decode pixels are untouched (no tiling added); only
// the reserved byte estimate now matches the real untiled footprint.
inline constexpr double kFlux2VaeDecodeSeedBpp = 5300.0;

// Capability/placement gate coefficients (steady-state).
inline constexpr double kSdxlUnetGateBpp      = 1280.0;  // 600 MiB / (640×768)
inline constexpr double kZImageDitGateBpp     = 600.0;
inline constexpr double kFlux2DitGateBpp      = 1100.0;
// Cosmos-Predict2-2B DiT activation working set / output px. MEASURED (caching-allocator
// peak − baseline, CFG double-forward) at ~264 B/px and near-perfectly LINEAR: 263/263/263/282
// B/px across 1024²/1280²/1536²/1792². The old 2048.0 guess over-reserved ~8× — it alone made
// 2048² 'cold_infeasible' (reserved ~8 GiB for a ~1.1 GiB real activation). 512 = ~2× the
// measured peak (fragmentation + margin); still only ~2.1 GiB reserved at 2048².
inline constexpr double kAnimaDitGateBpp      = 512.0;
inline constexpr double kEsrganGateBpp        = 4500.0;
// ---- Wan 2.2 TI2V-5B (video) ------------------------------------------------
// Wan's working set is NOT a function of image area: the DiT attends over
// T_latent × (H/32) × (W/32) tokens, so a 49-frame 832×480 clip and a 121-frame
// 1280×704 clip differ by 5.4× in tokens at only 4× in pixels. Every Wan gate
// therefore sizes by "effective pixels" = width × height × T_latent, which is
// exactly 1024 × tokens — so one Bpp constant serves both the scheduler's
// per-card pixel ceiling and the stages' own formulas.
//
// MEASURED (peak − resident), two points, fitted linear in tokens. RE-FITTED
// after the FFN was token-sliced: the original fit predated that change and so
// carried the cost of a full-sequence 3072→14336 intermediate that no longer
// exists. It over-quoted dit_sample at 11620 MiB against a real 9.95 GiB peak,
// which is more than the whole margin on a 12 GiB card — the accept gate then
// refused 1280×704×121f outright. An estimate fitted to a superseded code path
// is worse than no estimate, because it fails closed and looks principled.
//   832×480×49f   (T_lat 13,  5 070 tok) → 1.85 GiB activation, fp8, 5080
//   1280×704×121f (T_lat 31, 27 280 tok) → 4.63 GiB activation, fp8, 4070S
//   ⇒ ~131 B per effective pixel + ~1.22 GiB fixed.
// Shipped at 145 B (+10%) and 1450 MiB (+16%): at 27 280 tok that predicts
// 5.19 GiB against a measured 4.63, and at 5 070 tok 2.12 against 1.85 — always
// over, never under, which is the only safe direction for an admission gate.
inline constexpr double      kWanDitGateBpp        = 145.0;   // per (px × latent frame)
// The token-linear term does NOT extrapolate to zero: cross-attention over the
// 512-token umT5 context, the RoPE tables and the cuBLAS workspace are geometry
// independent. Carried as a separate additive term, never folded into the Bpp
// (folding it would over-reserve ~4× at 1280×704×121 and under-reserve at 480p).
inline constexpr std::size_t kWanDitFixedActBytes  = 1450ull * 1024 * 1024;
// Resident DiT weights. fp16/bf16 is the default; quantize_blocks_to_fp8 roughly
// halves it. Both MEASURED; the gate uses the fp16 figure unless [wan] fp8 is on.
inline constexpr std::size_t kWanDitBytesFp16      = 9830ull * 1024 * 1024;   // ~9.6 GiB
inline constexpr std::size_t kWanDitBytesFp8       = 5325ull * 1024 * 1024;   // ~5.2 GiB
// umT5-XXL bf16 (fp8-native file, dequant-free) and the Wan 2.2 3D VAE bf16.
// LTX-2.3, measured on the 5080 (see the --ltx-generate logs): Gemma reports
// 10.91 GiB resident, the DiT 13.87 with the connector already released, and
// the DiT peaks 15.32 at 720p — which is why the connector is a separate stage.
// Gemma's resident cost is NOT a single number -- it depends on which file was
// installed AND on the card it lands on, so use ltx_gemma_resident_bytes(device)
// rather than any one of these directly.
//
//   fp8 build              : 10.91 GiB, measured on the 5080.
//   NVFP4 build, Blackwell : 8.87 GiB, weights stay PACKED at 4 bits.
//   NVFP4 build, Ada       : gemma3_encoder.cpp runs dequant_nvfp4_to_bf16 at
//                            load, materialising 12B params in BF16. Declaring
//                            the packed figure here would admit the stage onto a
//                            card where it cannot possibly fit, so the honest
//                            (huge) number is what makes admission refuse it.
inline constexpr std::size_t kLtxGemmaBytesFp8    = 11172ull * 1024 * 1024;  // ~10.9 GiB
// REGISTRY-MEASURED, not derived from the "8.87 GiB" prose elsewhere in the
// tree: ComponentModuleCache loads this at 8860.5-8865.5 MiB on cuda:1 across
// runs. Converting the rounded-up prose figure gave 9083 MiB, and those extra
// ~220 MiB were not free -- ltx_text_encode declared 11131 against a card with
// 10249 free and 815 MiB of evictable DiT, an 882 MiB deficit the planner could
// miss by 67 MiB. It then deferred forever rather than evicting. Seeded just
// above the measurement so the true peak still fits.
inline constexpr std::size_t kLtxGemmaBytesNvfp4  =  8900ull * 1024 * 1024;  // measured 8865.5
inline constexpr std::size_t kLtxGemmaBytesNvfp4OnAda = 24576ull * 1024 * 1024;  // ~24 GiB BF16
inline constexpr std::size_t kLtxGemmaBytes       = kLtxGemmaBytesFp8;
inline constexpr std::size_t kLtxConnBytes        = 3140ull * 1024 * 1024;   // registry-measured 3075.7 MiB
// Audio twin of the connector: same 8 blocks + 128 registers at half the width,
// so ~1/4 the parameters. Loaded in the SAME stage as the video connector, so
// the connect stage must reserve both or it admits itself into an OOM.
inline constexpr std::size_t kLtxAudioConnBytes   =  820ull * 1024 * 1024;
// The DiT BLOCK-STREAMS its 48 blocks: they live on the host and only the block
// being computed is resident, so what stays on the card is the embeddings, the
// connector-adjacent projections and ONE block. Measured 0.85 GiB resident and
// a 2.55 GiB denoise peak at 960x544x73 (it was 13.88/15.19 before streaming).
// Reserving the old full-weights figure made every LTX DAG cold_infeasible on a
// 16 GiB card: 13.9 GiB of weights that are not there, plus real activations,
// does not fit under the budget.
inline constexpr std::size_t kLtxDitBytes         =  1024ull * 1024 * 1024;
// ...BUT STREAMING IS THE FALLBACK, NOT THE PLAN.
//
// load_dit() prefers a RESIDENT load and only streams when the blocks do not
// fit what eviction left (`resident = card.available_bytes() >= need`). On a
// 32 GiB card they nearly always fit, so the figure above under-declares the
// real footprint by 10x: measured `[ltx-dit] RESIDENT load: blocks 9.8 GiB` and
// `component-model: loaded ltx_dit ... 10011.0 MiB` on Glucose.
//
// Everything that plans ahead reads expected_vram_cost — placement feasibility,
// the eviction planner, and the co-residency commitment that decides whether a
// SECOND LTX job may be accepted. Feeding all of them 1 GiB for a 10 GiB
// component is why a 31.8 GiB card admitted four concurrent LTX jobs and the
// ledger reported 37984.7 MiB resident: the admission arithmetic was never
// wrong about the budget, it was lied to about the shape.
//
// Kept as a SEPARATE constant rather than raising kLtxDitBytes, because the
// streaming figure is still the honest answer on a card too small to hold the
// blocks — which is exactly the 16 GiB case the comment above records. The
// stage picks between them from the Gpu it is being costed against.
inline constexpr std::size_t kLtxDitResidentBytes = 10240ull * 1024 * 1024;
// The FULL CausalVideoAutoencoder decoder, not the 23 MB TAE. Measured
// 7.04 GiB peak decoding 25 frames at 1280x704.
inline constexpr std::size_t kLtxTaeBytes         = 1440ull * 1024 * 1024;   // registry-measured 1395.4 MiB

// ---- MiniMax-H3 -----------------------------------------------------------
// The text encoder is RESIDENT AND PACKED: ~14 GiB of NVFP4 weights, the int8
// embedding table (~0.8 GiB) and the 27-block vision tower (~0.9 GiB).
//
// It used to stream, and this constant used to say 4200 MiB — the prefetch
// window. When the layers became resident and this did not follow, the ledger
// believed the encoder cost a quarter of what it does, declined to evict it
// before the DiT's 11.9 GiB landed, and the card went to ~510 MiB free with
// allocator OOM-retries in the middle of h3_dit_sample.
//
// A component's declared cost is what the ledger evicts against; it is not
// documentation.
inline constexpr std::size_t kH3TextResidentBytes = 16000ull * 1024 * 1024;
// The same encoder loaded STREAMING. The 50 decoder layers (~14 GiB packed) are
// no longer resident; what remains is the int8 embedding table and its scales,
// the vision tower, and the BlockPrefetcher's window of a few layers. Sized
// generously against the ~1.7 GiB of non-layer weights plus a 3-deep window at
// ~285 MiB per layer, because the failure mode of UNDER-declaring here is the
// one documented above: the ledger declines to evict, and the DiT lands on a
// card that has no room for it.
inline constexpr std::size_t kH3TextStreamedResidentBytes = 4000ull * 1024 * 1024;
// Sampler activations at the reference 1344x768x124 shape. The pack is one
// sequence of ~text + 2*audio_t + video_tokens rows at 5376 wide, and attention
// over it is what dominates — not the weights.
inline constexpr std::size_t kH3DitActBytes       = 3600ull * 1024 * 1024;
// The ViT decoder's working set per temporal chunk, plus the pixel clip. Scaled
// per-pixel at the call site; this is the floor.
inline constexpr std::size_t kH3VideoVaeBytes     = 5300ull * 1024 * 1024;
inline constexpr std::size_t kH3AudioVaeBytes     = 700ull  * 1024 * 1024;
// The DiT stays PACKED at ~4 bits only where there are fp4 tensor cores.
// Elsewhere it must dequantise on load, which COSTS VRAM rather than saving it —
// the same trap as LTX's Gemma, in the same dangerous direction.
inline constexpr std::size_t kH3DitBytesNvfp4     = 12200ull * 1024 * 1024;
inline constexpr std::size_t kH3DitBytesDequant   = 48800ull * 1024 * 1024;
// Per OUTPUT pixel (frames x H x W) for the video decode. Calibrated against
// behaviour, not against the two older comments in this file and in
// ltx_pipeline.cpp, which claim 335 B/px (7.04 GiB at 25x1280x704) and
// 377 B/px (13.4 GiB at 73x960x544). Both are refuted by the live path:
// production geometry is 97x736x960 = 68.5M output pixels and decoded UNTILED,
// repeatedly, with ~13.8 GiB available -- which caps the real cost at 211 B/px.
// Seeded below that so the common shape is not forced into needless tiling;
// the StagePeakMeter ratchets the reservation UP to the true peak after one
// run, so an under-seed self-corrects while an over-seed would tile forever
// (resolve() takes max(measured, seed) -- the seed is a floor that measurement
// can never pull back down).
inline constexpr double      kLtxVaeDecodeSeedBpp = 180.0;
// Gemma's 49 hidden states at 1024 tokens plus the 188160-wide projection.
inline constexpr std::size_t kLtxTextActBytes     = 2048ull * 1024 * 1024;
inline constexpr std::size_t kWanUmT5Bytes         = 6349ull * 1024 * 1024;   // ~6.2 GiB
inline constexpr std::size_t kWanVaeBytes          = 1383ull * 1024 * 1024;   // ~1.35 GiB
// Turbo LoRA, applied AT-OUTPUT (survives an fp8 base) — a flat adder, not a
// re-baked DiT, so it is the same 316 MiB at every geometry.
inline constexpr std::size_t kWanLoraBytes         =  316ull * 1024 * 1024;
// Per-card pixel-ceiling keep-reserve for a Wan stage: the DiT is the resident
// component through the pixel-bound stage (umT5 and the VAE are dropped before
// it — see the residency discipline in wan_generate.cpp).
inline constexpr std::size_t kWanDitReserveBytes   = kWanDitBytesFp16;
// What the scheduler keeps reserved for a resident LTX DiT when it has no
// measured figure yet. Falling back to the SDXL UNet's number here would let
// the gate admit work against 13.9 GiB of weights it thinks are ~2.
// Keep-reserve for the pixel gate: the streamed DiT's resident bytes (measured
// 815 MiB: embeddings, projections and ONE block) plus the prefetch window,
// which holds `depth` more blocks at ~490 MiB each. Fixed cost, so it belongs
// here rather than in the per-pixel term.
inline constexpr std::size_t kLtxDitReserveBytes   = 2048ull * 1024 * 1024;

// Activation headroom kept free when deciding whether the DiT can load
// RESIDENT (all blocks on-card) instead of streaming them per step. The DiT
// attends via SDPA, so no T×T score matrix is materialised and the real peak
// is the token stream plus the [.,.,16384] FF intermediate — a couple of GiB
// at video sizes. 3 GiB is a deliberately safe margin: choosing resident when
// it does not fit would OOM the job, so this errs toward streaming. Packed
// NVFP4 blocks (~9.8 GiB) clear this on a 16 GiB card; fp8 blocks (~13 GiB) do
// not, so fp8 keeps streaming exactly as before.
inline constexpr std::size_t kLtxDitResidentActReserve = 3072ull * 1024 * 1024;

// Per-pixel term for the fit gate. LTX had NO branch in scheduler.cpp's
// gate_bpp chain and silently inherited kSdxlUnetGateBpp (1280) -- a constant
// calibrated for a fully-resident SDXL UNet at image sizes, which is meaningless
// for a block-streamed video DiT. It refused work that fits comfortably: a
// 960x960x97 job (11700 tokens = 11.98M gate px) was rejected against an
// 11.57M px capacity while its real denoise peak is around 3.4 GiB on a 15.4 GiB
// card.
//
// Derived from the same measurement as ltx_dit_activation_bytes: ~200 KiB per
// token over 1024 gate-px per token = 200 B/px, rounded up for headroom.
inline constexpr double      kLtxDitGateBpp        = 256.0;
// MiniMax-H3, in the same units as LTX (footprint_pixels = DiT tokens x 1024).
// Scaled from LTX's 256 by the hidden-width ratio 5376/4096 = 1.31, because the
// packed sequence's activation cost is linear in hidden width and both families
// count a token the same way. Measured against the reference 124-frame shape:
// 25752 video tokens -> 6.8 GiB of activations, i.e. ~276 B per gate-pixel, so
// 340 is a deliberate ~20% margin rather than a fit.
inline constexpr double      kH3DitGateBpp         = 340.0;

// Per-family "one kept model component" reserve the per-card pixel gate carves
// out of total VRAM before dividing the remainder by the family Bpp. For SDXL
// this is the resident UNet (~5 GiB, kept through denoise). Z-Image and Flux2
// BLOCK-STREAM their DiT via the BlockPrefetcher — only a window of in-flight
// blocks is co-resident — so the kept reserve is the STREAMED RESIDENT PEAK, not
// the full DiT file. These mirror stage_decomposers.cpp's streamed-DiT
// feasibility sizing (kFlux2DitStreamPeakBytes) so the placement gate and the
// stage feasibility math agree on what a Z-Image/Flux2 job actually occupies.
inline constexpr std::size_t kSdxlUnetReserveBytes  = 5100ull * 1024 * 1024; // == ComponentSizes::unet_bytes
inline constexpr std::size_t kZImageDitReserveBytes = 1057ull * 1024 * 1024; // resident DiT weights (not streamed)
// Z-Image's Qwen3 text encoder, MEASURED. Promoted here from a file-local
// constexpr in stage_decomposers.cpp: while it lived there,
// family_resident_estimate_bytes could carry a hardcoded 4000 MiB for the same
// component -- a 3x disagreement between two figures in the same build, with
// nothing to make them meet. One constant, one number.
inline constexpr std::size_t kZImageQwen3WeightsBytes = 1319ull * 1024 * 1024;
inline constexpr std::size_t kFlux2DitReserveBytes  = 3400ull * 1024 * 1024; // klein-9b streamed resident peak
// Anima (Cosmos-Predict2-2B) is a RESIDENT-load pipeline: DiT (4.4 GiB) + Qwen3-0.6B (1.4 GiB) +
// Qwen-Image VAE (0.6 GiB). During the pixel-BOUND stage (DiT sampling) the working set kept
// resident alongside the activation is DiT + VAE (~5 GiB): the Qwen MODEL is evicted by
// run_dit_sampler when a large hires activation needs the room (only its precomputed hidden states
// are used in the forward, not its weights). So the per-card pixel-capacity keep-reserve is
// DiT+VAE, NOT the full stack — counting the whole 6.4 GiB dropped a 15 GiB card's Anima ceiling
// below 2048² even though the denoise fits there once Qwen is evicted.
inline constexpr std::size_t kAnimaStackReserveBytes = 5000ull * 1024 * 1024; // DiT+VAE kept during DiT-sample

// Roughly what ONE model of `fam` makes resident once loaded — the figure the
// dispatcher uses to decide whether a card can afford to KEEP another family's
// pipeline rather than tearing it down on every switch. Deliberately the declared
// (slightly generous) size: this is consulted BEFORE the load, and over-estimating
// only costs one extra teardown, whereas under-estimating risks an OOM.
//
// Cross-family co-residency is the point. On a 12 GiB card almost nothing shares,
// and these numbers make that fall out naturally. On 24-32 GiB, SDXL + Anima + LTX
// genuinely fit together and the card should hold them instead of thrashing.
// MOVED to FamilyTraits::keep_estimate (family_traits.hpp).
//
// It could not stay here. Every figure in it was card-blind, and the two that
// matter most are per-card forks of one master: Anima's DiT is 2441 MiB where
// there are fp8 tensor cores and 4016 MiB where there are not, and LTX's Gemma
// is 8900 MiB packed NVFP4 against 24576 MiB dequantised on Ada. A constexpr
// switch on ModelFamily alone has nowhere to put the card, so it was wrong on
// one side or the other for every mixed fleet. It also carried a hardcoded
// 4000 MiB for Z-Image's Qwen3 against a measured 1319 in the same build.
//
// The replacement takes a GpuClass and lives beside the family's other facts,
// so a family cannot be added while forgetting this one.

}  // namespace vram_coeff

// Canonical key for caching measurements / formula results. Each Stage
// subclass builds its own key from its runtime params.
struct CostKey {
    std::string     op_tag;       // "sdxl_unet_sample", "sdxl_vae_decode", ...
    std::string     shape_hash;   // canonical "B=1,H=1024,W=1024,dtype=fp16"
    GpuArch         arch;
    c10::ScalarType dtype;

    bool operator==(const CostKey&) const noexcept;
};

struct CostKeyHash {
    std::size_t operator()(const CostKey& k) const noexcept;
};

// JSON-backed store of measured activation peaks. Singleton; init at
// daemon startup with the path to measurements.json, recorded incrementally
// by StagePeakMeter as each (op, shape) tuple is first executed.
class MeasurementStore {
public:
    static void              init(std::filesystem::path path);
    static MeasurementStore& instance();
    static bool              initialised();
    static void              reset_for_tests();

    // Returns nullopt if no measurement recorded for this key.
    std::optional<std::size_t> lookup(const CostKey& key) const;

    // Record a peak. Persisted to JSON synchronously (cheap; the file
    // grows by one entry on first-of-shape runs only).
    void record(const CostKey& key, std::size_t bytes);

    // Test introspection.
    std::size_t size() const;

private:
    explicit MeasurementStore(std::filesystem::path path);
    void load_from_disk();
    void flush_to_disk_locked();

    std::filesystem::path path_;
    mutable std::mutex    mu_;
    std::unordered_map<CostKey, std::size_t, CostKeyHash> data_;

    static std::unique_ptr<MeasurementStore>& holder();
};

// Resolve activation bytes for `key`. If the store has a measurement, use
// it. Otherwise call `formula_fn` (caller-supplied lambda that runs the
// per-op formula). Returns the size_t to reserve.
std::size_t resolve_activation_bytes(
    const CostKey& key,
    const std::function<std::size_t()>& formula_fn);

// ---- Concrete formula implementations ----
namespace cost_formulas {

// SDXL UNet sample step. Pessimistic empirical formula:
// bytes_per_pixel × batch × H × W, with an hires bump. Within ~2× of
// measured at 1024² batch=1 fp16; measurement corrects later.
std::size_t sdxl_unet_activation_bytes(int batch, int height, int width,
                                       c10::ScalarType dtype, bool hires);

// SDXL VAE decode. Per-tile cost scaled by tile_batch.
std::size_t sdxl_vae_decode_activation_bytes(
    int latent_h, int latent_w, int tile_size, int tile_batch,
    c10::ScalarType dtype);

// LTX CausalVideoAutoencoder decode. `px_frames` is the OUTPUT frame count
// (8T-7 for T latent frames); the latent dims are scaled by kSpatialScale to
// output pixels inside. Pass the tile dims to cost a tiled decode.
std::size_t ltx_vae_decode_activation_bytes(
    int px_frames, int latent_h, int latent_w, c10::ScalarType dtype);

// CLIP-L text encode (also covers CLIP-G with the larger-channel constant).
// Small, near-trivial; included as a sanity-check baseline.
std::size_t clip_text_encode_activation_bytes(int batch, int seq,
                                              c10::ScalarType dtype,
                                              bool is_clip_g);

}  // namespace cost_formulas

// ============================================================================
// VramCost — THE single authority for "how much VRAM does this stage need
// right now". Every reservation site calls resolve(); every fit/gate site
// reads the vram_coeff constants. Nothing computes its own activation guess.
// ============================================================================

// What a stage needs, split into the two kinds of VRAM the ledger tracks
// separately: transient activation/workspace (held only during the forward)
// and resident weights (persist, evictable).
struct StageCost {
    std::size_t transient_bytes  = 0;   // max(measured_max, formula seed)
    std::size_t weight_bytes     = 0;   // EXACT — caller supplies from header/registry
    bool        from_measurement = false;
};

namespace vram_cost {

// transient = max(measured_max_for(key), formula_upper_bound).
//   • measured_max — worst real peak ever observed for this exact shape
//     (StagePeakMeter::predicted_max). 0 until first run.
//   • formula_upper_bound — the conservative seed (cost_formulas::*), a
//     guaranteed over-estimate. Acts as the FLOOR so a probe that misses a
//     transient peak can't cause an under-reservation; the measured max acts
//     as the RATCHET so a formula that under-estimates self-corrects after one
//     run. Either way the reservation is never below a real peak → never OOM.
// `exact_weight_bytes` is passed straight through (the authority never guesses
// weights — callers supply real_size_for / registry-measured bytes).
inline StageCost resolve(const StagePeakMeter& peaks,
                         const StagePeakMeter::Key& key,
                         std::size_t formula_upper_bound,
                         std::size_t exact_weight_bytes) {
    const std::size_t measured = peaks.predicted_max(key);
    StageCost c;
    c.from_measurement = (measured > 0);
    c.transient_bytes  = std::max(measured, formula_upper_bound);
    c.weight_bytes     = exact_weight_bytes;
    return c;
}

}  // namespace vram_cost

// Helpers shared by formulas (and by Stage subclasses building shape_hash).
std::size_t scalar_type_size(c10::ScalarType dtype);
std::string canonical_shape_hash(int batch, int height, int width,
                                 c10::ScalarType dtype);

}  // namespace foxburrow
