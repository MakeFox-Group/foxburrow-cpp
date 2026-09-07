#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/pipeline.hpp"

#include <limits>

// allocated_bytes_on -- previously reached transitively through
// vae_cache.hpp -> device_module_cache.hpp, which the VAE port removed.
#include "foxburrow/module_bytes.hpp"

#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/sdxl_helpers.hpp"
#include "foxburrow/sdxl_pipeline.hpp"

#include "foxburrow/sdxl_component_owner.hpp"
#include "foxburrow/cost_model.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae_cache.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <cstdio>
#include <map>
#include <thread>
#include <random>
#include <stdexcept>

namespace foxburrow {

namespace {

// PER-LANE cuBLAS/cuBLASLt IDENTITY, recorded on every denoise forward and
// printed when a forward returns NaN. See the recording site for why: cuBLASLt
// keeps one workspace per (handle, stream), and two lanes sharing either one
// share that scratch. Plain non-atomic stores of pointers written by the owning
// lane's own thread and read only from a failure path -- a torn read here would
// at worst print a bad pointer, and the whole point is to see collisions.
constexpr int kMaxDevs = 16;
struct LaneGemmState {
    const void* stream = nullptr;
    const void* lt     = nullptr;
    const void* blas   = nullptr;
    const void* ws     = nullptr;
    bool        live   = false;
};
LaneGemmState g_lane_gemm_state[kMaxDevs][fb::kMaxLanes];

// Separable Gaussian blur of a [1,C,H,W] float mask/image, matching Forge's
// cv2.GaussianBlur (processing.py:1703-1713): kernel = 2*int(2.5*sigma+0.5)+1,
// true normalized Gaussian, reflect-101 edges (== PyTorch 'reflect'). For very
// large sigma (masking.fill's 256/64 radii) downsample first so the kernel stays
// small — PIL's GaussianBlur is itself a box approximation, so this is visually
// equivalent and avoids a >1000-tap convolution.
// (inpaint_gauss_blur moved VERBATIM to inpaint_common.{hpp,cpp} as mask_feather —
// external linkage so Anima can share it instead of keeping a divergent re-paste.)

// PIL Image.getbbox() + pad clamp on a [1,1,H,W] float mask (1=repaint). thr
// matches uint8 non-zero (round(v*255) >= 1). x2/y2 EXCLUSIVE (PIL). Returns
// false on an all-black mask. (masking.py get_crop_region_v2)

// Port of masking.expand_crop_region — grow the crop box to the processing
// aspect ratio (verbatim integer logic; diff>0 in the taken branch so C++ trunc
// == Python //). (masking.py:39-77)

// Fill the masked (repaint) region by propagating surrounding colors inward —
// Forge masking.fill's intent (bleed the surroundings via blur so the init isn't
// anchored to the original masked content; processing.py:1782). Normalized
// coarse-to-fine push: a large weighted blur of the KNOWN (keep) pixels reaches
// the hole centre, then progressively finer blurs of the filled image (always
// restoring the known pixels) refine toward the edges. Robust at every size —
// the literal PIL premult-ladder port degenerated to a flat hard-edged slab at
// 1024 and crashed at 640 (PIL's box-blur approximation isn't byte-reproducible
// anyway, so this is the visual equivalent). img01 [1,3,H,W] [0,1]; mask01 1=repaint.

// Single source of the Forge inpaint pixel prep, shared by the encode path
// (sdxl_generate_impl init block) and the decode/paste-back path
// (vae_decode_x_final) so both agree on the crop box deterministically. Decodes
// the init image + mask at processing res, applies invert + Gaussian feather,
// and (for inpaint_full_res) computes the padded/aspect-expanded crop box.
struct InpaintPrep {
    bool active = false;       // image + mask both present
    bool full_res = false;     // "Only masked" crop active
    int  x1 = 0, y1 = 0, x2 = 0, y2 = 0;   // crop box (processing res)
    torch::Tensor orig_img;     // [1,3,Hp,Wp] f32 [0,1] — clean original (paste-back base)
    torch::Tensor overlay_mask; // [1,1,Hp,Wp] f32, 1=repaint (feathered, mask_for_overlay)
    torch::Tensor img_proc_hwc; // [Hp,Wp,3] u8 — cropped+resized (or whole) → VAE encode
    torch::Tensor mask_proc;    // [1,1,Hp,Wp] f32, 1=repaint — cropped (or whole) → fill+latmask
};

InpaintPrep prepare_inpaint(const GenerateParams& req, torch::Device device) {
    InpaintPrep p;
    if (req.init_image.empty() || req.init_mask.empty()) return p;
    const int W = req.width, H = req.height;
    auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
    if (img_hwc.size(2) == 4)      img_hwc = img_hwc.slice(2, 0, 3).contiguous();
    else if (img_hwc.size(2) == 1) img_hwc = img_hwc.expand({img_hwc.size(0), img_hwc.size(1), 3}).contiguous();
    if (img_hwc.size(0) != H || img_hwc.size(1) != W) img_hwc = lanczos_resize_u8(img_hwc, H, W);

    auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
    // `> 1`, not `>= 3`: a 2-channel grey+alpha PNG is a legal mask and was NOT
    // collapsed, so it reached the downstream single-channel math with two
    // channels and the job failed. Every Anima mask site already uses this test.
    if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
    if (mh.size(0) != H || mh.size(1) != W)
        mh = lanczos_resize_u8(mh.expand({mh.size(0), mh.size(1), 3}).contiguous(), H, W)
                 .slice(2, 0, 1).contiguous();
    auto m = mh.to(at::kFloat).div_(255.0f).permute({2, 0, 1}).contiguous()
               .unsqueeze(0).to(device, torch::kFloat32);   // 1 = repaint
    if (req.mask_invert) m = (1.0 - m);
    m = mask_feather(m, static_cast<double>(req.mask_blur));

    p.active       = true;
    p.orig_img     = img_hwc.to(at::kFloat).div(255.0f).permute({2, 0, 1})
                            .contiguous().unsqueeze(0).to(device, torch::kFloat32);
    p.img_proc_hwc = img_hwc;
    p.mask_proc    = m;
    if (req.inpaint_full_res) {
        int x1, y1, x2, y2;
        if (crop_region(m, req.inpaint_full_res_padding, W, H, x1, y1, x2, y2)) {
            expand_region(x1, y1, x2, y2, W, H, W, H);
            p.full_res = true; p.x1 = x1; p.y1 = y1; p.x2 = x2; p.y2 = y2;
            p.overlay_mask = m.clone();
            auto ic = img_hwc.slice(0, y1, y2).slice(1, x1, x2).contiguous();
            p.img_proc_hwc = lanczos_resize_u8(ic, H, W);
            auto mc = m.slice(2, y1, y2).slice(3, x1, x2);
            p.mask_proc = torch::nn::functional::interpolate(
                              mc, torch::nn::functional::InterpolateFuncOptions()
                                  .size(std::vector<int64_t>{H, W})
                                  .mode(torch::kBilinear).align_corners(false)).clamp(0.0f, 1.0f);
        }
    }
    if (!p.full_res) p.overlay_mask = (m * 2.0).clamp(0.0f, 1.0f);   // processing.py:1741
    return p;
}
}  // namespace

// Advisory wire/display value only; exact ownership uses resolved_stack_sig.
std::string canonical_stack_sig(const std::vector<LoraRequest>& loras) {
    if (loras.empty()) return {};
    std::vector<std::string> parts;
    parts.reserve(loras.size());
    for (const auto& l : loras) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), ":%.4f", l.scale);
        parts.push_back(l.name + buf);
    }
    std::sort(parts.begin(), parts.end());
    std::string sig;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) sig += '|';
        sig += parts[i];
    }
    return sig;
}

std::string resolved_stack_sig(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack) {
    if (stack.empty()) return {};
    ContentDigest digest;
    digest.field("foxburrow-lora-stack-v1");
    digest.integer(stack.size());
    for (const auto& [weights, scale] : stack) {
        if (!weights || !std::isfinite(scale))
            throw std::invalid_argument("LoRA stack requires resolved weights and finite scales");
        digest.field(weights->content_payload().digest.hex());
        digest.integer(std::bit_cast<std::uint32_t>(scale));
    }
    return digest.finish();
}

std::string baked_label(const std::string& stem, const std::string& sig) {
    if (sig.empty()) return stem;
    // FNV-1a 64-bit (stable across runs). 64 bits, not 32 (#20): a 32-bit digest
    // birthday-collides at ~65k distinct stacks → two different LoRA stacks could alias
    // to one baked cache entry and serve the WRONG baked checkpoint. 64 bits makes that
    // astronomically unlikely for any realistic number of distinct stacks.
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : sig) { h ^= c; h *= 1099511628211ull; }
    char hx[28];
    std::snprintf(hx, sizeof(hx), "#bake=%016llx", static_cast<unsigned long long>(h));
    return stem + hx;
}

namespace {

// ── Stage activation figures ────────────────────────────────────────────────
// Each returns the TRANSIENT activation bytes for a stage. Weight bytes are
// separate: the component is in ensure_vram_for_stage's keep set and sized via
// real_size_for. No inline byte guesses.
//
// These used to be max(measured_max, formula_seed) through vram_cost::resolve.
// The measured half is gone with the peak meter, and for these two stages it was
// never doing anything anyway: the UNet's and CLIP's activation peak occurs
// MID-forward and is freed by the time the call returns, so a before/after probe
// sees ~0 and the max() always fell through to the seed. The formulas are the
// authority now, which is what they already were in practice.
//
// The seeds are pessimistic on purpose and that is affordable: they fit
// physically at base and batch resolution, and the over-estimate at hires costs
// nothing real -- with one runner per GPU there is no second job those bytes
// could have gone to, and the arena hands them back at stage end regardless.

std::size_t sdxl_unet_activation_reservation(SDXLPipeline& mgr,
                                             int width, int height,
                                             int batch, bool hires) {
    return cost_formulas::sdxl_unet_activation_bytes(
        batch, height, width, mgr.inference_dtype(), hires);
}

std::size_t sdxl_clip_activation_reservation(SDXLPipeline& mgr, int batch) {
    // Conservative seq seed (77×8 ≈ 8 chunks) covers typical prompts. The
    // formula sums CLIP-L + CLIP-G (both encoders run) and over-counts layers
    // (not all coexist), so it's a safe upper bound — and it replaced a flat
    // 128 MiB that actually UNDER-sized long multi-chunk prompts.
    constexpr int kSeedSeq = 77 * 8;
    return cost_formulas::clip_text_encode_activation_bytes(
               batch, kSeedSeq, mgr.inference_dtype(), false)
         + cost_formulas::clip_text_encode_activation_bytes(
               batch, kSeedSeq, mgr.inference_dtype(), true);
}

// Convert a vector<int32_t> of token ids into a [1, T] int64 tensor on device.
torch::Tensor ids_to_tensor(const std::vector<int32_t>& ids, torch::Device device) {
    std::vector<int64_t> v(ids.begin(), ids.end());
    auto t = torch::from_blob(v.data(), {1, static_cast<int64_t>(v.size())},
                              torch::TensorOptions().dtype(torch::kLong)).clone();
    return t.to(device);
}

// Run CLIP-L over a chunk; returns penultimate hidden state [1, 77, 768].
torch::Tensor encode_clip_l_chunk(CLIPLEncoder& clip, const PromptChunk& chunk, torch::Device device) {
    auto input_ids = ids_to_tensor(chunk.tokens, device);
    return clip->forward(input_ids, /*return_layer=*/-2);
}

// Run CLIP-G over a chunk; returns {penultimate [1,77,1280], pooled [1,1280]}.
std::pair<torch::Tensor, torch::Tensor>
encode_clip_g_chunk(CLIPGEncoder& clip, const PromptChunk& chunk, torch::Device device) {
    auto input_ids = ids_to_tensor(chunk.tokens, device);
    return clip->forward(input_ids, /*return_layer=*/-2);
}

// A1111 "EmphasisOriginal": scale token embeddings by per-token weights, then
// renormalize so the CHUNK's mean magnitude is preserved. Without the renorm
// (the old no-renorm variant), extreme weights (e.g. (...:5.0)) inflate the
// overall conditioning magnitude — the UNet then behaves as if CFG were cranked
// way up and the image overcooks into oversaturated, fragmented garbage
// (reported on novaFurryXL with a (...:5.0)/(...:3.0)-heavy prompt). Renorm
// keeps the magnitude fixed so weights change only the RELATIVE emphasis.
//
// orig_mean / new_mean can blow up if new_mean lands near zero (SDXL CLIP
// penultimate-layer outputs are roughly zero-centered), so we compute the
// means in fp32 and skip the rescale when it would be degenerate — that was
// the instability the old code sidestepped by dropping renorm entirely.
torch::Tensor apply_emphasis(const torch::Tensor& z, const std::vector<float>& weights) {
    // A1111 PARITY, and the fix for job 31862023. Upstream keeps the multipliers
    // in fp32 (`torch.asarray(batch_multipliers).to(devices.device)` — device
    // only, never a dtype cast) and lets `z(fp16) * w(fp32)` promote to fp32.
    // This code used to cast them to z.dtype(), which is kHalf everywhere
    // (main.cpp's inference_dtype). parse_attention multiplies by 1.1 per
    // nesting level with no bound, so ~117 levels exceed 65504 and the WEIGHT
    // TENSOR became inf before the renorm below — which exists precisely to
    // divide that magnitude back out — ever got to run. Every path out of an
    // inf weight is NaN: inf*0 at the zero elements, or a NaN/inf mean that
    // skips the rescale, or ratio == 0 (finite!) turning the whole chunk into
    // inf*0. Measured in prod 2026-08-31: the SAME USER's depth-80 jobs
    // (1.1^80 = 2048.4) FINISHED while depth 152/180/200 all died on the
    // encode tripwire — the fp16 cliff is at depth 117 (1.1^117 = 69654),
    // and they bisected it for us. In fp32, 1.1^200 = 1.9e8 is an ordinary
    // number and the renorm just works.
    std::vector<float> wv = weights;

    // The renorm makes EmphasisOriginal invariant to a GLOBAL scale of the
    // weight vector (it divides any common factor straight back out), so when
    // the vector is large enough that z*w could leave the fp32 range we can
    // scale it down first with no change of meaning. Both bounds are hardware
    // facts, not tuning constants: |z| <= 65504 because z is half, and the
    // product must stay under FLT_MAX. The branch is unreachable below weight
    // ~5e33 (nesting depth ~800), so it changes nothing for real prompts —
    // it exists so that no WEIGHT VECTOR can make this function produce a
    // non-finite tensor when z is kHalf (a non-finite z is a different fault
    // and must pass through — see the clamp at the bottom), which is the
    // property the encode tripwire kills jobs for.
    float wmax = 0.0f;
    float wmin = std::numeric_limits<float>::infinity();
    for (float v : wv) {
        const float a = std::fabs(v);
        if (!(a <= wmax)) wmax = a;   // NaN-propagating: !(NaN<=x) is true,
        if (!(a >= wmin)) wmin = a;   // so a NaN weight lands in wmax and is
    }                                 // saturated by the isfinite branch below.
    constexpr float kHalfMax  = 65504.0f;                            // max finite fp16
    const float     kSafeWMax = std::numeric_limits<float>::max() / kHalfMax;
    if (!std::isfinite(wmax)) {                 // saturated weights (see tokenization.cpp)
        for (float& v : wv) if (!std::isfinite(v))
            v = std::copysign(std::numeric_limits<float>::max(), v);
        wmax = std::numeric_limits<float>::max();
    }
    // >= because FLT_MAX/65504 rounds UP: 65504 * (FLT_MAX/65504) == inf.
    if (wmax >= kSafeWMax) for (float& v : wv) v /= wmax;

    auto w = torch::from_blob(
        wv.data(),
        {static_cast<int64_t>(wv.size())},
        torch::TensorOptions().dtype(torch::kFloat32))
        .clone()
        .to(z.device());                        // NO .to(z.dtype()) — that was the bug.

    const auto  zf        = z.to(torch::kFloat32);
    const float orig_mean = zf.mean().item<float>();
    auto        zw        = zf * w.unsqueeze(0).unsqueeze(-1);   // fp32 throughout
    const float new_mean  = zw.mean().item<float>();

    // The mean can still land near zero (SDXL penultimate outputs are roughly
    // zero-centered), which is what the 1e-4 skip is for. Make every rejection
    // EXPLICIT: the old form relied on NaN comparing false at the 1e-4 test and
    // never reached the isfinite() check below it, and it admitted ratio == 0
    // (from an infinite mean), which then manufactured NaN via inf*0.
    const float ratio = orig_mean / new_mean;
    if (std::isfinite(new_mean) && std::abs(new_mean) > 1e-4f &&
        std::isfinite(ratio)    && ratio != 0.0f) {
        zw = zw * ratio;
    } else if (wmax > 1.0e4f || wmin < 1.0e-4f) {
        // Host-side wmin/wmax only — no device sync. Two distinct silent
        // faults land here: a huge vector whose renorm skipped (output gets
        // clamped below), and a [[[...]]] de-emphasis bomb whose kSquareMult
        // product underflowed toward zero — that one produces near-null
        // conditioning that trips NOTHING downstream, so this log line is
        // the only witness. Both thresholds are log gates, not numerics.
        spdlog::warn("[emphasis] renorm skipped (mean={:.3e}) with |w| in "
                     "[{:.3e}, {:.3e}]", new_mean, wmin, wmax);
    }

    // Last net: the WEIGHTS must never manufacture an inf on the cast back —
    // 65504 is the largest finite half, the same class of hardware bound as
    // the 448 e4m3 clamp. But an inf that was already IN z is an upstream
    // encoder fault (torn weights, the clip_l layer-11 class) and MUST reach
    // the encode tripwire, so it is passed through, not laundered into a
    // finite 65504. at::where keeps this sync-free.
    // (Deliberately AFTER the renorm, so it is a no-op on every normal path.)
    if (z.scalar_type() == torch::kHalf)
        zw = at::where(at::isinf(zf), zf, zw.clamp(-kHalfMax, kHalfMax));
    return zw.to(z.dtype());
}

// Encode one side (positive OR negative) of a prompt: produces the full
// concatenated [1, 77*N, 2048] sequence and the pooled [1, 1280] from the
// first chunk (A1111 convention).
struct EncodedSide {
    torch::Tensor sequence;   // [1, 77*N, 2048]
    torch::Tensor pooled;     // [1, 1280]
    int num_chunks;
};

EncodedSide encode_prompt(CLIPLEncoder& clip_l, CLIPGEncoder& clip_g,
                          const ClipBPE& bpe, const std::string& prompt,
                          torch::Device device)
{
    auto frags = parse_attention(prompt);
    auto chunks_l = build_chunks(frags, bpe, PadTokenPolicy::EOS);
    auto chunks_g = build_chunks(frags, bpe, PadTokenPolicy::Zero);
    if (chunks_l.size() != chunks_g.size()) {
        // Should be identical for same input — both produced from the same fragments.
        throw std::logic_error("Chunk count mismatch between CLIP-L and CLIP-G chunking");
    }
    const int N = static_cast<int>(chunks_l.size());

    std::vector<torch::Tensor> l_pieces;
    std::vector<torch::Tensor> g_pieces;
    torch::Tensor first_pooled;

    for (int i = 0; i < N; ++i) {
        auto z_l = encode_clip_l_chunk(clip_l, chunks_l[i], device);
        auto [z_g, p_g] = encode_clip_g_chunk(clip_g, chunks_g[i], device);
        z_l = apply_emphasis(z_l, chunks_l[i].weights);
        z_g = apply_emphasis(z_g, chunks_g[i].weights);
        l_pieces.push_back(z_l);
        g_pieces.push_back(z_g);
        if (i == 0) first_pooled = p_g;  // A1111: pooled comes from first chunk only.
    }

    auto seq_l = torch::cat(l_pieces, /*dim=*/1);   // [1, 77N, 768]
    auto seq_g = torch::cat(g_pieces, /*dim=*/1);   // [1, 77N, 1280]
    auto seq   = torch::cat({seq_l, seq_g}, /*dim=*/-1);  // [1, 77N, 2048]
    return {seq, first_pooled, N};
}

// Pad an EncodedSide up to `target` chunks by appending empty-prompt
// encodings. Idempotent when already at target. Used both by
// align_chunk_counts (pos/neg pairing) and by the regional encoder
// (aligning N regions to the longest among them).
void pad_encoded_to(EncodedSide& s, int target_chunks,
                    CLIPLEncoder& clip_l, CLIPGEncoder& clip_g,
                    const ClipBPE& bpe, torch::Device device)
{
    const int need = target_chunks - s.num_chunks;
    if (need <= 0) return;

    auto frags_empty = parse_attention("");
    auto chunk_l = build_chunks(frags_empty, bpe, PadTokenPolicy::EOS)[0];
    auto chunk_g = build_chunks(frags_empty, bpe, PadTokenPolicy::Zero)[0];

    std::vector<torch::Tensor> extra_l, extra_g;
    for (int i = 0; i < need; ++i) {
        auto z_l = encode_clip_l_chunk(clip_l, chunk_l, device);
        auto [z_g, p_g] = encode_clip_g_chunk(clip_g, chunk_g, device);
        extra_l.push_back(z_l);
        extra_g.push_back(z_g);
    }
    auto extra_l_cat = torch::cat(extra_l, /*dim=*/1);
    auto extra_g_cat = torch::cat(extra_g, /*dim=*/1);
    auto extra = torch::cat({extra_l_cat, extra_g_cat}, /*dim=*/-1);
    s.sequence = torch::cat({s.sequence, extra}, /*dim=*/1);
    s.num_chunks = target_chunks;
}

// Pad the smaller side (positive/negative) so both have the same chunk count
// by appending empty-prompt chunks to whichever is shorter.
void align_chunk_counts(EncodedSide& a, EncodedSide& b,
                        CLIPLEncoder& clip_l, CLIPGEncoder& clip_g,
                        const ClipBPE& bpe, torch::Device device)
{
    const int target = std::max(a.num_chunks, b.num_chunks);
    pad_encoded_to(a, target, clip_l, clip_g, bpe, device);
    pad_encoded_to(b, target, clip_l, clip_g, bpe, device);
}

// ---- CONDITIONING TRIPWIRE for the paths encode_prompts_only does NOT cover.
//
// The tripwire added earlier guarded only SDXLPipeline::encode_prompts_only.
// Four paths encode LOCALLY and were unguarded: regional prompting (that
// function early-returns on detect_regional_keywords), advanced conditioning
// (forces can_use_pre = false), the plain !can_use_pre fallback, and
// sdxl_generate_batch_impl. A NaN on any of them reproduces lactose job
// 31823940 exactly — 16 steps x 3 retries x two runs before the user cancelled.
//
// PLACED AT THE CONVERGENCE POINTS, not per encode: every local encode site ends
// in the CFG batch or the regional stacks, so 2-3 readbacks cover all of them
// rather than nine.
//
// COST — AND THIS IS NOT THE SYNC THE ORIGINAL DEFERRAL FEARED. That note said
// these paths "do not otherwise sync". They do: encode_prompt -> apply_emphasis
// blocks on .item<float>() TWICE per chunk PER ENCODER, unconditionally, with no
// early-out for all-1.0 weights — 4N blocking readbacks per encode_prompt call.
// The CPU is already serialised against the CLIP forward at chunk granularity;
// there is no run-ahead to lose. This adds ONE readback of ONE stacked flag
// vector on a stream those .item()s have already drained.
void check_conditioning_finite(
    const std::vector<std::pair<std::string, torch::Tensor>>& ts,
    torch::Device device, const char* where)
{
    std::vector<torch::Tensor> flags;
    std::vector<const std::string*> names;
    for (const auto& [n, t] : ts) {
        if (!t.defined() || !t.is_floating_point()) continue;
        flags.push_back(at::isfinite(t).all());
        names.push_back(&n);
    }
    if (flags.empty()) return;
    // ONE stack, ONE readback — not one .item() per tensor. Same rule the
    // encode_prompts_only probe follows: this can run while the CLIP LoraScope
    // is held EXCLUSIVELY, so a per-tensor block would make every sibling lane
    // on the card wait out all of it.
    const torch::Tensor probe = torch::stack(flags).to(torch::kCPU);
    const bool* ok = probe.data_ptr<bool>();
    std::string bad;
    for (std::size_t i = 0; i < names.size(); ++i)
        if (!ok[i]) { if (!bad.empty()) bad += ", "; bad += *names[i]; }
    if (bad.empty()) return;
    // NO PROMPT TEXT — same rule as the encode_prompts_only fingerprint: this is
    // an adult-content workload and this line lands in a log everyone greps.
    // Tensor names only.
    spdlog::error("[{}] [encode-tripwire] NON-FINITE CONDITIONING at {}: {} — "
                  "failing the stage at the point of production; the encoders "
                  "are dropped so the re-run reloads them COLD.",
                  device.str(), where, bad);
    throw NonFiniteConditioning(
        "text encoder produced a non-finite conditioning tensor (" +
        std::string(where) + ": " + bad + ")");
}

// Static helper holding the full SDXL generation pipeline. Called by
// SDXLPipeline::generate() at the bottom of this file.
// Stage-DAG resume mode. When `resume_base_image` is non-null, the function
// skips img2img encode + initial-noise + the base UNet sample loop entirely,
// and populates img01 inside the hires-fix block directly from the provided
// image. Text-encode + schedule + UNet/LoRA setup still run (the hires
// sample needs them all). Caller must set req.hires_upscale > 1 — resume
// mode without hires is meaningless (the function would have nothing to do).
//
// `resume_image_pre_upscaled`: relevant only when resume_base_image is set.
//   false (default) — the image is at BASE resolution (req.height×req.width).
//                     The hires-fix block runs ESRGAN + bicubic to the
//                     target before encode+sample+decode. Used by the
//                     2-stage SDXL graph (base → hires_tail) and by direct
//                     `generate_hires_from_image()` callers.
//   true            — the image is ALREADY at hires resolution
//                     (hr_height×hr_width). The hires-fix block skips
//                     ESRGAN+bicubic and goes straight to encode. Used by
//                     the 3-stage SDXL graph (base → hires_pre →
//                     hires_post) where hires_pre already did the
//                     pixel-space upscale on a (possibly different)
//                     worker.
// Out-parameter pack so callers that want only x_final (the four-stage
// SDXL DAG's vae_decode_final boundary) can pull the latent + dims out
// of sdxl_generate_impl WITHOUT running the VAE decode locally. Set
// out_skip_decode to true; when populated, `out_x_final` carries the
// post-denoise latent in CPU memory and the returned GeneratedImage's
// rgb buffer is empty (only width/height are populated).
//
// skip_after_hires_encode = true ⟹ HIRES path only: bail right after
// VAE-encode-hires produces x_hr (before noise add + UNet denoise).
// Populates out.x_hr_pre_noise + hr_width/hr_height. Used by
// SdxlVaeEncodeHiresStage.
struct SdxlSplitDecodeOut {
    bool                skip_decode = false;
    bool                skip_after_hires_encode = false;
    torch::Tensor       x_final;
    torch::Tensor       x_hr_pre_noise;
    int                 width  = 0;
    int                 height = 0;
};

// Resume hires path from a precomputed x_hr CPU latent. When set,
// sdxl_generate_impl's hires block skips the VAE-decode-base + ESRGAN
// + bicubic + VAE-encode steps and uses this latent directly for
// noise-add + UNet denoise. Used by SdxlDenoiseStage to consume
// what SdxlVaeEncodeHiresStage produced.
struct SdxlHiresLatentResume {
    torch::Tensor       x_hr_cpu;       // [1, 4, hr_h/8, hr_w/8]
    int                 hr_width  = 0;
    int                 hr_height = 0;
    bool valid() const { return x_hr_cpu.defined() && hr_width > 0 && hr_height > 0; }
};

// Pre-encoded prompts passed in by SdxlTextEncodeStage when it ran
// CLIPs on its own GPU. sdxl_generate_impl skips its own encode block
// and hydrates the device-side tensors from these CPU tensors via
// .to(device, dtype). Regional + CLIP-LoRA jobs force pre=nullptr.
struct SdxlPreEncodedIn {
    torch::Tensor pos_sequence;   // CPU
    torch::Tensor pos_pooled;
    int           pos_chunks = 0;
    torch::Tensor neg_sequence;   // CPU
    torch::Tensor neg_pooled;
    int           neg_chunks = 0;
    bool valid() const { return pos_sequence.defined() && neg_sequence.defined(); }
};

static GeneratedImage sdxl_generate_impl(SDXLPipeline& mgr,
                                         const ClipBPE& bpe,
                                         const AuxDeviceFinder& aux_finder,
                                         const VAEAuxFinder& vae_aux_finder,
                                         const UpscalerAuxFinder& upscaler_aux_finder,
                                         const GenerateParams& req_in,
                                         const GeneratedImage* resume_base_image = nullptr,
                                         bool resume_image_pre_upscaled = false,
                                         SdxlSplitDecodeOut* split_out = nullptr,
                                         const SdxlPreEncodedIn* pre = nullptr,
                                         const SdxlHiresLatentResume* hires_resume = nullptr);

}  // anonymous namespace

namespace {
GeneratedImage sdxl_generate_impl(SDXLPipeline& mgr, const ClipBPE& bpe,
                                  const AuxDeviceFinder& aux_finder,
                                  const VAEAuxFinder& vae_aux_finder,
                                  const UpscalerAuxFinder& upscaler_aux_finder,
                                  const GenerateParams& req_in,
                                  const GeneratedImage* resume_base_image,
                                  bool resume_image_pre_upscaled,
                                  SdxlSplitDecodeOut* split_out,
                                  const SdxlPreEncodedIn* pre,
                                  const SdxlHiresLatentResume* hires_resume) {
    auto aux_finder_ = aux_finder;
    auto vae_aux_finder_ = vae_aux_finder;
    auto upscaler_aux_finder_ = upscaler_aux_finder;
    // Handles released on EVERY exit, throws included (D2). The staged
    // mid-function releases stay — they free bytes earlier on success; this
    // guarantees the floor.
    SDXLPipeline::HandleScope _handles{&mgr};
    GenerateParams req = req_in;  // local copy we may patch with auto-detected defaults
    const bool resume_mode = (resume_base_image != nullptr);
    // Resume + a LATENT hires upscaler has no x_final to interpolate (the base
    // pass was not run here); generate_hires_pre rejects the same combination.
    if (resume_mode && req.hires_upscale > 1.001f
        && (req.hires_upscaler.empty() || req.hires_upscaler == "latent")
        && !(hires_resume && hires_resume->valid()))
        throw std::invalid_argument(
            "resume mode requires a pixel-space hires upscaler (latent upscale needs the base latent)");

    // GPU-SPLIT GUARD over the shared UNet device copy, held for this whole
    // generate. The UNet is a content-keyed master, so every lane on this card
    // gets the SAME module; at-output LoRA writes factors into it and they stay
    // there until clear_loras. A guard released after apply() would let the
    // other lane read mutated weights mid-forward, so it spans the call.
    //
    // A GPU-resident bake is NOT a mutation of a shared copy: the merged stack
    // is its own keyed master (unet_content_key folds the bake sig in), so it
    // takes the shared mode and two baked lanes still run concurrently.
    // Uncontended at parallel_stages = 1, which is every card in prod today.
    // The stack this request wants at-output on the UNet. Empty when the LoRAs
    // are baked (CPU bake clears resolved_loras; a GPU-resident bake merges
    // them into their own keyed master), so a baked job needs no mutation and
    // runs fully parallel with any other baked job.
    //
    // The scope decides SHARING only; the inline apply code below stays where
    // it is because it also measures the allocator delta and registers LoRA
    // residency. It reports whether an apply is still needed, and is told when
    // one has happened — the sig is never recorded for an apply that did not
    // occur, or the next lane would take the shared path against clean weights.
    const std::string unet_at_output_sig =
        (!req.resolved_loras.empty() && !mgr.has_pending_bake())
            ? resolved_stack_sig(req.resolved_loras) : std::string{};
    // ENGAGED WHERE THE COPY EXISTS, not here. access_unet() reads the guard and
    // applied-sig that get_unet() cached on the manager, and get_unet() is lazy —
    // only the denoise stage calls it, ~780 lines below. Acquiring the scope here
    // therefore locked NOTHING on a cold manager (null handles yield a scope over
    // nothing), and on a warm one it locked the PREVIOUS variant's copy, which a
    // bake-sig change is about to replace. Either way it guarded the wrong object
    // for the whole generate.
    LoraScope unet_access;
    // Declared here, engaged where the CLIP factors are applied below. They
    // must outlive the ENCODE, not just the apply: the factors sit in the
    // weights until replaced, so releasing after apply() would let another lane
    // rewrite them mid-encode.
    LoraScope clip_l_access;
    LoraScope clip_g_access;

    // Transient VRAM reservation held against the deterministic ledger for the
    // duration of whichever stage is currently running on this card. Each
    // stage boundary REASSIGNS it (move-assign releases the prior stage's hold,
    // acquires the new), so exactly one stage's activation peak is reserved at
    // a time and it stays held across the forward — closing the parallel-job
    // over-subscription race. Released when this function returns.
    TenancyPins vram_hold;
    if (resume_mode && req.hires_upscale <= 1.001f) {
        throw std::invalid_argument(
            "sdxl_generate_impl: resume mode requires hires_upscale > 1.0 "
            "(nothing to do otherwise)");
    }
    // The VAE down/upsamples by 8, so the working dimensions must be multiples
    // of 8 and the decoded image is inherently 8×(latent grid). Rather than
    // reject a non-/8 request, round it to the nearest multiple of 8 and operate
    // there — the daemon accepts any input size. A normal SDXL image is already
    // /8, so this is a no-op for it.
    {
        // Finding C (defense in depth): clamp to a sane max edge BEFORE the
        // `(v+4)/8*8` round so a hostile huge dimension can't overflow the
        // signed-int add. The HTTP boundary already rejects out-of-range
        // sizes with a 400; this guards any other caller. 8192 leaves the
        // round8 result identical for every legitimate size.
        constexpr int kMaxEdge = 8192;
        req.width  = std::clamp(req.width,  1, kMaxEdge);
        req.height = std::clamp(req.height, 1, kMaxEdge);
        auto round8 = [](int v) { return std::max(8, ((v + 4) / 8) * 8); };
        const int rw = round8(req.width), rh = round8(req.height);
        if (rw != req.width || rh != req.height) {
            spdlog::info("sdxl: rounding requested {}×{} to nearest /8 {}×{}",
                         req.width, req.height, rw, rh);
            req.width  = rw;
            req.height = rh;
        }
    }

    const auto device = mgr.device();
    const auto dtype  = mgr.inference_dtype();

    // Auto-detect prediction type from checkpoint markers (forge convention:
    // a "v_pred" key in the state_dict means v-prediction; "ztsnr" means use
    // zero-terminal-SNR sigma rescaling). Request defaults inherit from the
    // checkpoint; an explicit request override always wins.
    if (req.prediction == PredictionType::Epsilon && mgr.detected_v_prediction()) {
        req.prediction = PredictionType::VPrediction;
        spdlog::info("auto-detected v_prediction from checkpoint state_dict marker");
    }
    // Resolve the zSNR auto sentinel (-1) FULLY from the checkpoint's ztsnr
    // marker — Forge only zero-terminal-SNR-rescales when the model declares
    // "ztsnr", NOT for every v-prediction model. A v-pred model WITHOUT the
    // ztsnr marker (e.g. 3wolfmondaiSDG_v10) keeps its natural sigma range
    // (sigma_max ~14.6); rescaling it would inflate sigma_max to ~4519, which
    // ancestral samplers tolerate but deterministic ones (Heun/Euler/DPM++/
    // UniPC) diverge on → raw-noise output. Resolve to 0 (off) when absent so
    // the use_zsnr default below can't blanket-enable on v-prediction.
    if (req.zsnr < 0) {
        req.zsnr = mgr.detected_ztsnr() ? 1 : 0;
        if (req.zsnr)
            spdlog::info("auto-detected ztsnr from checkpoint state_dict marker");
    }

    // How SDXL LoRAs reach the weights on this path, since the two spellings
    // below are easy to mix up:
    //   • CPU bake      — the dispatcher merges the stack into a whole baked
    //                     SDXLCheckpoint variant and CLEARS resolved_loras.
    //   • GPU-resident  — the stack is merged into its own keyed UNet master;
    //     bake            resolved_loras is KEPT so the CLIPs, which are never
    //                     baked, still get their factors at-output below.
    // So resolved_loras is NOT always empty here — the CLIP at-output apply a few
    // dozen lines down is reached on every GPU-resident bake. What IS always true
    // is that the UNet needs no at-output apply for a baked stack, which is what
    // has_pending_bake() gates.

    torch::NoGradGuard no_grad;

    // ---------- Stage 1: text encoding (positive + negative) ----------
    //
    // Cross-GPU fast path: when SdxlTextEncodeStage ran CLIPs on its
    // own GPU and passed `pre`, AND this isn't a regional prompt AND
    // there are no CLIP-LoRAs to apply, skip the local encode block
    // entirely. Hydrate pos/neg EncodedSides from the CPU tensors via
    // .to(device, dtype). Saves 0.5-1s of CLIP work on the denoise
    // card AND keeps CLIPs off the denoise card's VRAM.
    // ---- A1111/Forge prompt editing: parse upfront (no CLIP needed) so the
    // pre-encode fast path can be disabled when advanced conditioning is needed.
    // scheduling [a:b:N] / alternation [a|b] / composable AND (+ per-sub weight).
    struct CondEntry { int end_at_step; EncodedSide side; };
    struct ComposableCond { float weight; std::vector<CondEntry> sched; };
    std::vector<ComposableCond> adv_pos, adv_pos_hr;     // positive (base / hires)
    std::vector<CondEntry>      adv_neg, adv_neg_hr;      // negative (base / hires)
    EncodedSide pos;
    EncodedSide neg;
    const int base_sched_steps = std::max(1, req.steps);
    const int hr_sched_steps   = (req.hires_steps > 0) ? req.hires_steps : req.steps;

    const bool prompt_is_regional = detect_regional_keywords(req.positive_prompt);
    auto pos_subs   = parse_composable(req.positive_prompt);
    auto neg_sched0 = parse_prompt_schedule(req.negative_prompt, base_sched_steps);
    std::vector<std::vector<ScheduledPrompt>> pos_sched0;
    pos_sched0.reserve(pos_subs.size());
    for (auto& s : pos_subs)
        pos_sched0.push_back(parse_prompt_schedule(s.text, base_sched_steps));
    bool advanced_cond = false;
    if (!prompt_is_regional) {
        bool any_pos_multi = false;
        for (auto& ps : pos_sched0) if (ps.size() > 1) any_pos_multi = true;
        bool any_weight = false;
        for (auto& s : pos_subs) if (std::abs(s.weight - 1.0f) > 1e-6f) any_weight = true;
        advanced_cond = (pos_subs.size() > 1) || any_pos_multi || any_weight
                      || (neg_sched0.size() > 1);
    }
    // Cross-check the shared predicate against what this function just derived.
    // generate_needs_advanced_cond() is what the BATCH gate consults, and the two
    // must agree or a prompt the batched executor cannot serve slips into a fused
    // pass. A mismatch is a programming error, not a runtime condition, so it is
    // worth saying loudly rather than silently rendering the wrong image.
    if (const bool shared = generate_needs_advanced_cond(req);
        shared != (prompt_is_regional || advanced_cond)) {
        spdlog::warn("sdxl: advanced-cond predicate disagreement (shared={}, local "
                     "regional={} advanced={}) — the batch gate and the single-shot "
                     "path have drifted", shared, prompt_is_regional, advanced_cond);
    }

    // resolved_loras being non-empty no longer blocks the pre fast-path: the SdxlTextEncodeStage's
    // encode_prompts_only already applied the CLIP LoRAs at-output into `pre` (GPU-resident bake keeps
    // resolved_loras populated precisely so CLIP is applied there — only the UNet is baked in place). So a
    // valid `pre` already carries this request's exact CLIP LoRA stack; re-encoding locally would just drop
    // it (the local encode block applies no LoRAs). Regional/advanced-cond paths still re-encode (guarded
    // below) and would need a local CLIP apply for LoRAs — not exercised by the simple denoise path.
    const bool can_use_pre = pre && pre->valid()
        && !detect_regional_keywords(req.positive_prompt)
        && !advanced_cond;
    CLIPLEncoder* clip_l_ptr = nullptr;
    CLIPGEncoder* clip_g_ptr = nullptr;
    // Parsed HERE, above the reservation, because the reservation has to be
    // sized from the region count. The regional path runs one full CLIP-L +
    // CLIP-G encode per region and cats them into one stack, but the hold taken
    // across that whole loop was sized for a SINGLE batch=1 encode — so every
    // region past the first allocated against a reservation that never saw it.
    // parse_regional_prompt is pure string work (no GPU, no allocation of
    // consequence) and nothing between here and the old parse site touches the
    // prompts, so hoisting it is free and keeps ONE parse rather than two that
    // could diverge.
    RegionalPromptResult rp_parsed;   // populated only when regional path is active
    if (detect_regional_keywords(req.positive_prompt) && req.regional_mode != "off")
        rp_parsed = parse_regional_prompt(req.positive_prompt, req.negative_prompt);
    // Composable-conditioning (AND) subprompts encode independently too, and
    // the advanced-cond cache holds one device encoding per distinct rendered
    // text — so the encode batch is whichever of the two paths is active.
    // kMaxRegions / kMaxComposableSubprompts bound both, which is what makes
    // this a reservation rather than an unbounded promise.
    const std::size_t encode_batch =
        std::max<std::size_t>({1, rp_parsed.regions.size(),
                               advanced_cond ? pos_subs.size() : 1});
    if (!can_use_pre) {
        vram_hold = mgr.ensure_vram_for_stage(
            sdxl_clip_activation_reservation(mgr, static_cast<int>(encode_batch)),
            {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
        clip_l_ptr = &mgr.get_clip_l();
        clip_g_ptr = &mgr.get_clip_g();
        // GPU-RESIDENT bake keeps req.resolved_loras (only the UNet is baked; the clean checkpoint's CLIP
        // is unbaked), on the contract that CLIP LoRAs apply at-output. That normally happens in
        // encode_prompts_only and rides in via `pre` — but regional / advanced-cond prompts force this
        // LOCAL re-encode (can_use_pre=false), and without this block the local encode would use CLEAN CLIP
        // and silently drop the CLIP-side LoRA contribution. Apply the stack at-output now, before any local
        // encode below (covers regional + advanced-cond + plain fallback). clear_loras first so a shared
        // cached CLIP module never carries a prior request's factors. (cpu-bake clears resolved_loras, so
        // this is a no-op there; the UNet at-output apply stays skipped via has_pending_bake().)
        {
            // GPU-SPLIT GUARD. These CLIP copies are shared content-keyed
            // masters, and CLIP LoRA is ALWAYS at-output -- there is no CLIP
            // equivalent of the UNet's per-stack baked master -- so this block
            // mutates weights every other lane on this card is also using.
            // Same stack => shared, parallel, and the re-apply is skipped
            // entirely; a different stack => exclusive for the encode.
            //
            // Entered UNCONDITIONALLY, including with no LoRAs: an empty want-sig
            // against a copy that still carries factors is a mismatch, so the
            // scope goes exclusive and the clear below runs. Gating this on
            // `!resolved_loras.empty()` is what let a clean request encode
            // against another request's conditioning.
            const std::string clip_sig = req.resolved_loras.empty()
                ? std::string{} : resolved_stack_sig(req.resolved_loras);
            clip_l_access = mgr.access_clip_l(clip_sig);
            clip_g_access = mgr.access_clip_g(clip_sig);
            // PER-ENCODER. CLIP-L and CLIP-G are separate copies with separate
            // applied-sigs, so `needs_apply` must be honoured separately. Under
            // the old `l.needs_apply() || g.needs_apply()` an encoder whose scope
            // had taken the SHARED path got its weights rewritten and its sig
            // written while holding only a shared_lock — a data race against
            // every other lane reading those same weights, and exactly the case
            // the shared path exists to make parallel.
            int nl = 0, ng = 0;
            const std::size_t before = allocated_bytes_on(device);
            if (clip_l_access.needs_apply()) {
                foxburrow::clear_loras(**clip_l_ptr);   // ptr -> holder -> Impl& (torch::nn::Module&)
                for (const auto& [lfile, lscale] : req.resolved_loras) {
                    if (!lfile) continue;
                    nl += apply_lora(**clip_l_ptr, WeightSource(*lfile), "lora_te1_text_model_", lscale);
                }
                clip_l_access.mark_applied();
            }
            if (clip_g_access.needs_apply()) {
                foxburrow::clear_loras(**clip_g_ptr);
                for (const auto& [lfile, lscale] : req.resolved_loras) {
                    if (!lfile) continue;
                    ng += apply_lora_clip_g(**clip_g_ptr, WeightSource(*lfile), lscale);
                }
                clip_g_access.mark_applied();
            }
            const std::size_t after = allocated_bytes_on(device);
            mgr.register_lora_residency(SDXLPipeline::LoraSlot::Clip,
                                        after > before ? after - before : 0,
                                        &vram_hold);
            if (!req.resolved_loras.empty()) {
                spdlog::info("sdxl: applied CLIP LoRAs at-output for local encode (te1={} + te2={} modules, "
                             "{} lora(s)) — gpu-resident bake / regional / advanced-cond path", nl, ng,
                             req.resolved_loras.size());
            }
        }
    } else {
        spdlog::info("sdxl: using upstream-encoded prompts (pos_chunks={}, neg_chunks={})",
                     pre->pos_chunks, pre->neg_chunks);
    }
    // Accessors for the regional path (forbidden when can_use_pre is true):
    // binding references through the null pointers on the fast path was UB
    // executed on the common path, so dereference lazily instead.
    // (uses below dereference clip_l_ptr / clip_g_ptr directly, inside the
    // branches that already require !can_use_pre)

    // Regional prompting (sd-webui-regional-prompter syntax: ADDCOMM /
    // ADDCOL / ADDROW / ADDBASE). If the positive prompt contains any of
    // these keywords, we encode each region separately.
    //
    // Two modes:
    //   "attn"   — per-region cross-attention, single UNet pass per step.
    //              Implemented via RegionalAttnState + thread_local hook
    //              inside CrossAttentionImpl::forward.
    //   "latent" — N UNet passes per step (one per region's conditioning);
    //              the per-region x_denoised values are mixed by mask
    //              inside the denoise lambda. UNet sees no regional state.
    //   "off"    — keyword present but caller asked to disable; treated
    //              as a non-regional generate (the ADDCOL etc. keywords
    //              flow through to CLIP verbatim and most likely produce
    //              garbage — only useful as a debugging escape hatch).
    // rp_parsed was filled ABOVE the encode reservation (it has to be, to size
    // it); this block only selects the mode from the already-parsed result.
    bool regional_attn   = false;     // attention-mode active
    bool regional_latent = false;     // latent-mode active
    if (!rp_parsed.regions.empty()) {
        if (rp_parsed.regions.size() > 1) {
            if (req.regional_mode == "latent")  regional_latent = true;
            else /* "attn" */                    regional_attn   = true;
        }
        if (regional_attn || regional_latent) {
            spdlog::info("regional: mode={}, {} region(s), per-region-neg={}",
                         req.regional_mode,
                         rp_parsed.regions.size(),
                         int(rp_parsed.has_per_region_neg));
            for (std::size_t i = 0; i < rp_parsed.regions.size(); ++i) {
                const auto& r = rp_parsed.regions[i];
                spdlog::info("  region {}: ({:.3f},{:.3f})-({:.3f},{:.3f})  pos='{}'  neg='{}'",
                             i, r.x0, r.y0, r.x1, r.y1, r.prompt, r.negative);
            }
        }
    }
    const bool regional_active = regional_attn || regional_latent;

    // ---- Build advanced conditioning (scheduling / alternation / composable AND) ----
    // Parsed above; CLIP is loaded here because can_use_pre is forced false
    // whenever advanced_cond is true. Encodes one conditioning per (composable
    // subprompt × schedule step), with the base and hires reschedules sharing
    // one encode cache.
    if (advanced_cond) {
        // Hires reschedule (Forge offsets: int=base_steps, flt=1.0).
        auto neg_hr = parse_prompt_schedule(req.negative_prompt, hr_sched_steps,
                                            base_sched_steps, 1.0);
        std::vector<std::vector<ScheduledPrompt>> pos_hr;
        pos_hr.reserve(pos_subs.size());
        for (auto& s : pos_subs)
            pos_hr.push_back(parse_prompt_schedule(s.text, hr_sched_steps,
                                                   base_sched_steps, 1.0));

        // Encode every distinct text once (base + hires share the cache).
        std::unordered_map<std::string, EncodedSide> cache;
        auto touch = [&](const std::string& t) {
            if (!cache.count(t)) cache.emplace(t, encode_prompt((*clip_l_ptr), (*clip_g_ptr), bpe, t, device));
        };
        for (auto& e : neg_sched0) touch(e.text);
        for (auto& ps : pos_sched0) for (auto& e : ps) touch(e.text);
        for (auto& e : neg_hr) touch(e.text);
        for (auto& ps : pos_hr) for (auto& e : ps) touch(e.text);

        // Pad all to a common chunk count BEFORE wiring (so copies are padded).
        int target = 0;
        for (auto& kv : cache) target = std::max(target, kv.second.num_chunks);
        for (auto& kv : cache) pad_encoded_to(kv.second, target, (*clip_l_ptr), (*clip_g_ptr), bpe, device);

        // EVERY cache entry can be swapped in by the step schedule (build_neg /
        // build_pos below wire them into adv_neg/adv_pos), so checking only the
        // one that reaches context_batch would miss most of them. One stacked
        // readback for the whole cache; bounded by the composable-subprompt cap
        // times schedule entries, which is what keeps this a bounded check.
        {
            std::vector<std::pair<std::string, torch::Tensor>> probe;
            probe.reserve(cache.size() * 2);
            int ci = 0;
            for (auto& kv : cache) {
                const std::string tag = "cache[" + std::to_string(ci++) + "]";
                probe.emplace_back(tag + ".sequence", kv.second.sequence);
                probe.emplace_back(tag + ".pooled",   kv.second.pooled);
            }
            check_conditioning_finite(probe, device, "advanced-cond cache");
        }

        auto build_neg = [&](std::vector<ScheduledPrompt>& sch, std::vector<CondEntry>& out) {
            for (auto& e : sch) out.push_back({e.end_at_step, cache.at(e.text)});
        };
        auto build_pos = [&](std::vector<std::vector<ScheduledPrompt>>& schs,
                             std::vector<ComposableCond>& out) {
            for (std::size_t k = 0; k < pos_subs.size(); ++k) {
                ComposableCond cc; cc.weight = pos_subs[k].weight;
                for (auto& e : schs[k]) cc.sched.push_back({e.end_at_step, cache.at(e.text)});
                out.push_back(std::move(cc));
            }
        };
        build_neg(neg_sched0, adv_neg); build_pos(pos_sched0, adv_pos);
        build_neg(neg_hr, adv_neg_hr);  build_pos(pos_hr, adv_pos_hr);

        pos = adv_pos[0].sched.back().side;   // for any downstream pos/neg reads
        neg = adv_neg.back().side;

        std::string wlog;
        for (auto& s : pos_subs) wlog += fmt::format("{:.2f} ", s.weight);
        spdlog::info("prompt: advanced conditioning — {} composable subprompt(s) "
                     "(weights {}), neg base sched {} / pos base sched up to {} entries; "
                     "chunks={}",
                     adv_pos.size(), wlog, adv_neg.size(),
                     [&]{ std::size_t m=0; for(auto&c:adv_pos) m=std::max(m,c.sched.size()); return m; }(),
                     target);
    }

    if (!advanced_cond) {
        if (can_use_pre) {
            pos.sequence   = pre->pos_sequence.to(device, dtype);
            pos.pooled     = pre->pos_pooled.to(device, dtype);
            pos.num_chunks = pre->pos_chunks;
            neg.sequence   = pre->neg_sequence.to(device, dtype);
            neg.pooled     = pre->neg_pooled.to(device, dtype);
            neg.num_chunks = pre->neg_chunks;
        } else {
            pos = encode_prompt((*clip_l_ptr), (*clip_g_ptr), bpe, req.positive_prompt, device);
            neg = encode_prompt((*clip_l_ptr), (*clip_g_ptr), bpe, req.negative_prompt, device);
            align_chunk_counts(pos, neg, (*clip_l_ptr), (*clip_g_ptr), bpe, device);
        }
    }
    // Don't unload here — keep CLIPs warm for the next request. ensure_vram_for
    // in the next stage will evict if (and only if) VRAM is tight.

    // Per-region encodings (regional path only). Stacked sequence tensors
    // [N, 77*chunks, 2048] feed into the cross-attention layers. Pooled
    // embeds use the first region's positive pooled and the shared neg
    // pooled (matching the sd-webui-regional-prompter convention).
    std::vector<EncodedSide> region_pos_sides;
    std::vector<EncodedSide> region_neg_sides;
    torch::Tensor region_embeds_stack;          // [N, 77*chunks, 2048] bf16/fp16
    torch::Tensor uncond_region_embeds_stack;   // [N, 77*chunks, 2048] when per-region-neg
    torch::Tensor base_embeds_stack;            // [1, 77*chunks, 2048] ADDBASE layer
    if (regional_active) {
        region_pos_sides.reserve(rp_parsed.regions.size());
        for (const auto& r : rp_parsed.regions) {
            region_pos_sides.push_back(
                encode_prompt((*clip_l_ptr), (*clip_g_ptr), bpe, r.prompt, device));
        }
        // ADDBASE: parse_regional_prompt strips the text before ADDBASE out of
        // the body and parks it in base_prompt. Nothing here used to read it,
        // so those words were removed from the prompt and then conditioned
        // NOTHING — with base_ratio defaulting to 0 the ADDBASE branch in
        // CrossAttentionImpl::forward never fired either. Encode it as a
        // full-image (unmasked) layer, exactly as the Anima path does.
        EncodedSide base_side;
        const bool have_base = !rp_parsed.base_prompt.empty();
        if (have_base)
            base_side = encode_prompt((*clip_l_ptr), (*clip_g_ptr), bpe,
                                      rp_parsed.base_prompt, device);

        // Align all positive regions to the same chunk count. The base layer
        // participates in the max: it is concatenated against the same token
        // axis, so a longer base prompt must widen everyone, not get truncated.
        int max_pos_chunks = 0;
        for (const auto& s : region_pos_sides)
            max_pos_chunks = std::max(max_pos_chunks, s.num_chunks);
        if (have_base)
            max_pos_chunks = std::max(max_pos_chunks, base_side.num_chunks);
        for (auto& s : region_pos_sides)
            pad_encoded_to(s, max_pos_chunks, (*clip_l_ptr), (*clip_g_ptr), bpe, device);
        if (have_base) {
            pad_encoded_to(base_side, max_pos_chunks, (*clip_l_ptr), (*clip_g_ptr), bpe, device);
            base_embeds_stack = base_side.sequence.to(dtype);   // [1, 77*chunks, 2048]
        }
        std::vector<torch::Tensor> seq_pieces;
        for (auto& s : region_pos_sides) seq_pieces.push_back(s.sequence);
        region_embeds_stack = torch::cat(seq_pieces, /*dim=*/0).to(dtype);

        if (rp_parsed.has_per_region_neg) {
            region_neg_sides.reserve(rp_parsed.regions.size());
            for (const auto& r : rp_parsed.regions) {
                region_neg_sides.push_back(
                    encode_prompt((*clip_l_ptr), (*clip_g_ptr), bpe, r.negative, device));
            }
            int max_neg_chunks = 0;
            for (const auto& s : region_neg_sides)
                max_neg_chunks = std::max(max_neg_chunks, s.num_chunks);
            for (auto& s : region_neg_sides)
                pad_encoded_to(s, max_neg_chunks, (*clip_l_ptr), (*clip_g_ptr), bpe, device);
            std::vector<torch::Tensor> neg_pieces;
            for (auto& s : region_neg_sides) neg_pieces.push_back(s.sequence);
            uncond_region_embeds_stack = torch::cat(neg_pieces, /*dim=*/0).to(dtype);
        }
    }

    // The regional stacks are the ONLY conditioning the attn-mode UNet reads;
    // they never reach context_batch, so they need their own check.
    if (regional_active)
        check_conditioning_finite(
            {{"region_embeds_stack",        region_embeds_stack},
             {"uncond_region_embeds_stack", uncond_region_embeds_stack},
             {"base_embeds_stack",          base_embeds_stack}},
            device, "regional stacks");

    // ---------- SDXL added cond (size cond + pooled) ----------
    // For regional attention, the cond pooled comes from the first region's
    // prompt (A1111 / regional-prompter convention). Shared negative pooled
    // continues to come from `neg`. Latent mode builds its own per-region
    // (uncond, cond) batches below — `pooled_for_cond` here only feeds the
    // non-latent path's single context_batch.
    auto pooled_for_cond = regional_active
                         ? region_pos_sides[0].pooled
                         : pos.pooled;
    auto added_cond_pos = make_added_cond(
        pooled_for_cond, req.height, req.width, 0, 0, req.height, req.width).to(device);
    auto added_cond_neg = make_added_cond(
        neg.pooled, req.height, req.width, 0, 0, req.height, req.width).to(device);

    // Batch [uncond, cond] together for CFG.
    auto context_batch    = torch::cat({neg.sequence, pos.sequence}, /*dim=*/0).to(dtype);
    auto added_cond_batch = torch::cat({added_cond_neg, added_cond_pos}, /*dim=*/0).to(dtype);

    // GATED ON !can_use_pre — and that gate IS the cost argument.
    //
    // When can_use_pre is true, pos/neg are async H2D copies from `pre`: NO
    // apply_emphasis runs on that path, so there are no existing .item() syncs
    // to ride and this check would be a genuinely NEW device sync on the common
    // path. It would also buy nothing — encode_prompts_only already probed those
    // exact tensors before its D2H.
    //
    // When can_use_pre is false, this function encoded locally (plain fallback)
    // or the regional path shares pos/neg — both already carrying 4N blocking
    // readbacks per encode.
    if (!can_use_pre)
        check_conditioning_finite({{"context_batch",    context_batch},
                                   {"added_cond_batch", added_cond_batch}},
                                  device, "cfg batch");

    // Latent-mode prep: pre-build N (uncond, cond) context_batch/added_cond
    // pairs, one per region. The UNet sees a different conditioning each
    // call, so we materialize these once here rather than per-step.
    std::vector<torch::Tensor> latent_context_batches;
    std::vector<torch::Tensor> latent_added_cond_batches;
    if (regional_latent) {
        // All [uncond, cond] pairs must share seq_len. Find the global max
        // chunk count across {shared neg, all region pos, all region neg if
        // per-region-neg} and pad everyone up. pad_encoded_to is a no-op
        // when already at target.
        int target_chunks = neg.num_chunks;
        for (auto& s : region_pos_sides) target_chunks = std::max(target_chunks, s.num_chunks);
        for (auto& s : region_neg_sides) target_chunks = std::max(target_chunks, s.num_chunks);
        pad_encoded_to(neg, target_chunks, (*clip_l_ptr), (*clip_g_ptr), bpe, device);
        for (auto& s : region_pos_sides) pad_encoded_to(s, target_chunks, (*clip_l_ptr), (*clip_g_ptr), bpe, device);
        for (auto& s : region_neg_sides) pad_encoded_to(s, target_chunks, (*clip_l_ptr), (*clip_g_ptr), bpe, device);

        latent_context_batches.reserve(rp_parsed.regions.size());
        latent_added_cond_batches.reserve(rp_parsed.regions.size());

        for (std::size_t i = 0; i < rp_parsed.regions.size(); ++i) {
            // Per-region uncond: per-region neg or shared neg.
            const auto& uncond_side = rp_parsed.has_per_region_neg
                                    ? region_neg_sides[i]
                                    : neg;
            const auto& cond_side = region_pos_sides[i];

            auto ctx = torch::cat({uncond_side.sequence, cond_side.sequence},
                                  /*dim=*/0).to(dtype);

            auto ap = make_added_cond(cond_side.pooled,
                                      req.height, req.width, 0, 0,
                                      req.height, req.width).to(device);
            auto an = make_added_cond(uncond_side.pooled,
                                      req.height, req.width, 0, 0,
                                      req.height, req.width).to(device);
            auto added = torch::cat({an, ap}, /*dim=*/0).to(dtype);

            latent_context_batches.push_back(std::move(ctx));
            latent_added_cond_batches.push_back(std::move(added));
        }
        spdlog::info("regional/latent: pre-built {} context_batches (chunks={}), "
                     "expect {}× UNet cost per step",
                     latent_context_batches.size(), target_chunks,
                     latent_context_batches.size());
    }

    // ---------- Sigmas + initial noise ----------
    DDPMSchedule schedule;
    // Natural (never zSNR-rescaled) copy. Used ONLY for the img2img / hires
    // PARTIAL-denoise start-sigma mapping below. zSNR inflates sigma_max to
    // thousands, which is correct for txt2img (start from pure noise) but
    // breaks denoising_strength for partial denoise: a 0.33 strength would land
    // at sigma ~9.6 instead of ~0.32 (measured), dumping 30× the intended noise
    // and leaving the few hires steps unable to clean it → corrupt/blurry
    // output on v-pred models. Partial denoise never touches the terminal, so
    // the zSNR terminal fix is irrelevant there; the natural schedule makes
    // strength mean the same thing for eps and v-pred. (eps models don't
    // rescale, so schedule_natural == schedule and behavior is unchanged.)
    DDPMSchedule schedule_natural;
    // For v-pred models we usually rescale to zero terminal SNR. This makes
    // sigma_max effectively infinite (well, ~very large) and is what forge /
    // NoobAI-VPred / similar expect. Without it, v-pred outputs are washed
    // out / off-color. eps models leave this alone.
    // req.zsnr is fully resolved above (0/1 from the ztsnr marker, or an
    // explicit request override). The legacy `-1 → VPrediction` fallback is
    // gone: it blanket-enabled zSNR on every v-pred model and corrupted
    // non-ztsnr v-pred checkpoints (sigma_max 14.6 → ~4519).
    const bool use_zsnr = (req.zsnr > 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
        spdlog::info("zSNR sigma rescale applied (sigma_max {:.2f} -> {:.2f})",
                     /*orig*/ 14.6f, schedule.sigmas[schedule.num_timesteps - 1].item<float>());
    }
    const double sigma_max = schedule.sigmas[schedule.num_timesteps - 1].item<double>();
    const double sigma_min = schedule.sigmas[0].item<double>();
    (void)sigma_max; (void)sigma_min;   // txt2img scales by sigmas[0]; img2img/
                                        // hires now build from schedule_natural.

    // REJECT an unparseable sampler/scheduler instead of silently substituting.
    // `.value_or()` below meant a typo — or a sampler this family does not have
    // — quietly ran euler_a/karras and reported SUCCESS, so a caller comparing
    // two samplers could get identical images and no indication why. Anima
    // already rejects; SDXL did not.
    //
    // Gated on the PARSERS, not on the advertised menu: the parsers accept every
    // alias the menu does plus historical spellings, so this rejects only what
    // genuinely cannot run. "invalid" makes classify_error mark it ParamInvalid
    // — terminal, never re-queued, so a permanent mismatch cannot drive a retry
    // loop. An EMPTY string still takes the default, which is what a request
    // that simply omits the field means.
    if (!req.sampler.empty() && !parse_sampler(req.sampler))
        throw std::runtime_error("invalid sampler '" + req.sampler + "' for SDXL models");
    if (!req.scheduler.empty() && !parse_scheduler(req.scheduler))
        throw std::runtime_error("invalid scheduler '" + req.scheduler + "' for SDXL models");
    // Resolve sampler + scheduler from request (default = Euler A + Karras).
    const auto sampler_choice   = parse_sampler(req.sampler).value_or(Sampler::EulerA);
    const auto scheduler_choice = parse_scheduler(req.scheduler).value_or(SigmaScheduler::Karras);
    spdlog::info("sampler={} scheduler={}",
                 to_string(sampler_choice), to_string(scheduler_choice));
    auto sigmas = build_sigmas_for_sampler(sampler_choice, scheduler_choice,
                                           req.steps, schedule, device)
                      .to(torch::kFloat32);

    const int64_t H_latent = req.height / 8;
    const int64_t W_latent = req.width  / 8;

    // ---------- img2img: encode init image, truncate sigma schedule ----------
    // Runs BEFORE the UNet stage so it can borrow the VAE and let the UNet
    // eviction predictor see VAE freshly resident afterwards. Same A1111 /
    // forge convention as the hires-fix tail path: clamp denoising_strength
    // to [0, 1], start at idx = round((1 - strength) * (N - 1)), keep the
    // suffix of sigmas.
    //
    // Skipped in stage-DAG resume mode: there's no base sample, so nothing
    // would consume init_latent. The hires-fix block populates img01 from
    // resume_base_image directly.
    torch::Tensor init_latent;          // defined only when img2img

    // Inpaint paste-back state (Forge apply_overlay, processing.py:68-91): the
    // processing-resolution source + a feathered pixel mask (mask_for_overlay,
    // 1=repaint) + the only-masked crop box, carried to the final decode so the
    // unmasked region is restored exactly and a full-res crop is pasted back.
    torch::Tensor inpaint_overlay_img;   // [1,3,Hp,Wp] f32 [0,1]
    torch::Tensor inpaint_overlay_mask;  // [1,1,Hp,Wp] f32, 1=repaint (feathered)
    bool inpaint_full_res_active = false;
    int  inpaint_cx1 = 0, inpaint_cy1 = 0, inpaint_cx2 = 0, inpaint_cy2 = 0;

    // Inpaint blend params (consumed in the denoise loop below).
    // mask_proc is the processed mask at PROCESSING-pixel res (1=repaint). It lives at
    // FUNCTION scope because the hires pass must rebuild the latent keep-mask at ITS OWN
    // grid — the base-res inpaint_nmask below is the wrong shape for the hires latent.
    torch::Tensor mask_proc;            // [1,1,Hp,Wp] f32, 1=repaint
    torch::Tensor inpaint_nmask;        // [1, 1, Hlat, Wlat], 1.0 = keep original
    bool          inpaint_active = false;
    bool          inpaint_soft   = false;
    double        soft_power     = 1.0;
    double        soft_scale     = 0.5;
    double        soft_detail    = 4.0;

    if (!resume_mode && !req.init_image.empty()) {
        spdlog::info("img2img: init_image={} bytes, denoising_strength={:.3f}, target {}×{}",
                     req.init_image.size(), req.denoising_strength,
                     req.width, req.height);

        // 1. Decode init image → HWC u8, 3ch, Lanczos to the processing W×H. The
        //    bot uploads at gen res, so this is Forge's "original" for apply_overlay.
        auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
        if (img_hwc.size(2) == 4)
            img_hwc = img_hwc.slice(2, 0, 3).contiguous();
        else if (img_hwc.size(2) == 1)
            img_hwc = img_hwc.expand({img_hwc.size(0), img_hwc.size(1), 3}).contiguous();
        if (img_hwc.size(0) != req.height || img_hwc.size(1) != req.width)
            img_hwc = lanczos_resize_u8(img_hwc, req.height, req.width);

        // 2. Mask PIXEL prep BEFORE encode (Forge order: invert → separable
        //    Gaussian feather → [full-res crop] → fill → encode). m: 1=repaint.
        torch::Tensor mask_px;
        const bool have_mask = !req.init_mask.empty();
        if (have_mask) {
            auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
            // `> 1`, not `>= 3`: a 2-channel grey+alpha PNG is a legal mask and was NOT
    // collapsed, so it reached the downstream single-channel math with two
    // channels and the job failed. Every Anima mask site already uses this test.
    if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
            if (mh.size(0) != req.height || mh.size(1) != req.width)
                mh = lanczos_resize_u8(
                         mh.expand({mh.size(0), mh.size(1), 3}).contiguous(),
                         req.height, req.width).slice(2, 0, 1).contiguous();
            auto m = mh.to(at::kFloat).div_(255.0f)
                       .permute({2, 0, 1}).contiguous().unsqueeze(0)
                       .to(device, torch::kFloat32);          // 1 = repaint
            if (req.mask_invert) m = (1.0 - m);
            m = mask_feather(m, static_cast<double>(req.mask_blur));
            mask_px = m;
            inpaint_overlay_img = img_hwc.to(at::kFloat).div(255.0f)
                                    .permute({2, 0, 1}).contiguous().unsqueeze(0)
                                    .to(device, torch::kFloat32);
        }

        // 3. inpaint_full_res ("Only masked"): crop the padded+aspect-expanded
        //    masked bbox, upscale it to the processing size, generate, paste back.
        //    (processing.py:1718-1737 + masking.get_crop_region_v2/expand_crop_region)
        torch::Tensor img_proc_hwc = img_hwc;   // [Hp,Wp,3] u8 → encode
        mask_proc                  = mask_px;   // [1,1,Hp,Wp] → fill + latmask (hoisted)
        if (have_mask) {
            // Full-res ("only masked") crop is incompatible with hires/Enhance:
            // the whole frame gets ESRGAN+hires-refined, so cropping to the mask
            // (and pasting back) would leave the rest un-enhanced + can duplicate
            // the subject when the crop overlaps it. When hires is active, inpaint
            // the WHOLE frame (the latent per-step composite still preserves the
            // unmasked region) and let hires enhance everything.
            if (req.inpaint_full_res && req.hires_upscale <= 1.001f) {
                int x1, y1, x2, y2;
                if (crop_region(mask_px, req.inpaint_full_res_padding,
                                        req.width, req.height, x1, y1, x2, y2)) {
                    expand_region(x1, y1, x2, y2, req.width, req.height,
                                          req.width, req.height);
                    inpaint_cx1 = x1; inpaint_cy1 = y1;
                    inpaint_cx2 = x2; inpaint_cy2 = y2;
                    inpaint_full_res_active = true;
                    inpaint_overlay_mask = mask_px.clone();     // feathered, full res
                    auto img_crop = img_hwc.slice(0, y1, y2).slice(1, x1, x2).contiguous();
                    img_proc_hwc  = lanczos_resize_u8(img_crop, req.height, req.width);
                    auto mcrop = mask_px.slice(2, y1, y2).slice(3, x1, x2);
                    mask_proc  = torch::nn::functional::interpolate(
                                     mcrop, torch::nn::functional::InterpolateFuncOptions()
                                         .size(std::vector<int64_t>{req.height, req.width})
                                         .mode(torch::kBilinear).align_corners(false))
                                     .clamp(0.0f, 1.0f);
                    spdlog::info("inpaint full-res: crop [{},{}→{},{}] {}×{} → {}×{}",
                                 x1, y1, x2, y2, x2 - x1, y2 - y1, req.width, req.height);
                } else {
                    spdlog::info("inpaint full-res: mask blank — whole-image fallback");
                }
            }
            if (!inpaint_full_res_active)
                inpaint_overlay_mask = (mask_px * 2.0).clamp(0.0f, 1.0f);  // clip(*2)
        }

        // 4. To fp [0,1] NCHW. masking.fill mode 0 (default) bleeds surroundings
        //    into the masked region before encode so the init isn't anchored to it.
        //    Mode 1 = Original (no-op); modes 2/3 act in latent space after encode.
        auto img01 = img_proc_hwc.to(at::kFloat).div_(255.0f)
                            .permute({2, 0, 1}).contiguous()
                            .unsqueeze(0).to(device, dtype);
        if (have_mask && req.inpaint_fill == 0)
            img01 = masking_fill(img01, mask_proc.to(device, img01.dtype()), /*clamp01=*/true);

        // 5. VAE encode (VRAM-aware tiled; tile_size=0 → selector auto-tiles).
        const int enc_tile_batch = (req.vae_enc_tile_batch > 0)
                                 ? req.vae_enc_tile_batch
                                 : std::max(1, req.vae_tile_batch);
        auto t_enc0 = std::chrono::steady_clock::now();
        init_latent = sdxl_vae_encode_to_latent(
            mgr, img01, device, dtype,
            /*tile_size=*/req.vae_tile_size,
            req.vae_tile_overlap, enc_tile_batch,
            {ComponentKind::VAE});
        auto t_enc1 = std::chrono::steady_clock::now();
        spdlog::info("img2img VAE.encode: {} ms (latent [{},{},{},{}])",
                     std::chrono::duration_cast<std::chrono::milliseconds>(t_enc1 - t_enc0).count(),
                     init_latent.size(0), init_latent.size(1),
                     init_latent.size(2), init_latent.size(3));

        // 6. Truncate the sigma schedule (Forge img2img t_enc math).
        sigmas = build_sigmas_for_sampler(sampler_choice, scheduler_choice,
                                          req.steps, schedule_natural, device)
                     .to(torch::kFloat32);
        const float strength = std::clamp(req.denoising_strength, 0.0f, 1.0f);
        const int total = static_cast<int>(sigmas.size(0));
        const int steps_n = total - 1;
        const int t_enc = static_cast<int>(std::min(strength, 0.999f)
                                           * static_cast<float>(steps_n));
        const int start_idx = std::clamp(steps_n - t_enc - 1, 0, total - 1);
        sigmas = sigmas.slice(0, start_idx, total).contiguous();
        spdlog::info("img2img: sigma start_idx={}/{} → {} sigmas, {} denoise steps, "
                     "sigma_start={:.3f}",
                     start_idx, total - 1, sigmas.size(0), sigmas.size(0) - 1,
                     sigmas[0].item<double>());

        // 7. Latent mask (Forge latmask): BICUBIC to the latent grid, clamped to
        //    [0,1]. nmask = 1 - latmask (1 = keep, 0 = repaint).
        //
        //    A1111/Forge binary inpaint additionally rounds latmask to 0/1, which
        //    snaps the keep/repaint boundary to the 8-px latent grid; the per-step
        //    composite (binary blend below) then HARD-switches there, producing an
        //    8-px staircase along the mask edge. On the normal path the feathered
        //    pixel paste-back (Forge apply_overlay) hides it, but on the hires/
        //    Enhance path paste-back is skipped, so the staircase survives into the
        //    final image — the reported square/block artifact at the mask edge.
        //
        //    We keep the fractional clamped-bicubic mask in BOTH modes. Bicubic of a
        //    {0,1} pixel mask is still exactly 0/1 deep inside the keep/repaint
        //    regions (freeze guarantee preserved) and only ramps across a ~1-latent
        //    transition band — which the binary blend below already handles
        //    proportionally. This removes the staircase without widening the masked
        //    region. The soft path was already fractional; this aligns binary to it.
        if (have_mask) {
            auto latmask = torch::nn::functional::interpolate(
                               mask_proc.to(device, torch::kFloat32),
                               torch::nn::functional::InterpolateFuncOptions()
                                   .size(std::vector<int64_t>{H_latent, W_latent})
                                   .mode(torch::kBicubic).align_corners(false))
                               .clamp(0.0f, 1.0f);
            inpaint_nmask  = (1.0 - latmask).to(device, dtype).contiguous();
            inpaint_active = true;
            inpaint_soft   = req.soft_inpainting;
            soft_power     = std::max(0.0, static_cast<double>(req.soft_mask_blend_power));
            soft_scale     = std::max(0.0, static_cast<double>(req.soft_mask_blend_scale));
            soft_detail    = std::max(0.01,
                static_cast<double>(req.soft_inpaint_detail_preservation));
            spdlog::info("inpaint: mask→latent {}×{}, mode={} fill={} full_res={} "
                         "(soft.power={:.2f} scale={:.2f} detail={:.2f})",
                         H_latent, W_latent, inpaint_soft ? "soft" : "binary",
                         req.inpaint_fill, inpaint_full_res_active,
                         soft_power, soft_scale, soft_detail);
        }
    }

    // ── RESUME MODE: rebuild the inpaint mask state the hires pass needs ────────────
    // The big img2img/inpaint block above is gated on !resume_mode, so on the stage-DAG
    // path (base and hires run as SEPARATE invocations, the hires one in resume mode) the
    // hires pass had inpaint_active == false. It therefore silently DROPPED the inpaint
    // composite: the whole frame was re-denoised unfrozen at hires_denoise, so the
    // UNMASKED region drifted instead of being preserved. Only the monolithic single-call
    // path ever kept the mask — which is why this never surfaced as the shape-mismatch
    // crash the audit predicted; over HTTP the state simply wasn't there.
    //
    // Rebuild ONLY the mask state. Deliberately NOT redone here:
    //   * the img2img encode / fill / init_latent — resume mode is handed the finished
    //     base image, and the hires block snapshots init_latent from x_hr PRE-noise,
    //     which IS the ESRGAN-enhanced original at hires res (what the keep region must
    //     be restored to). Fill modes only ever seed the base pass.
    //   * inpaint_full_res — always off here: it is disabled whenever hires is active,
    //     and resume mode REQUIRES hires (see the guard at the top).
    //   * the overlay paste-back — it is gated on hires_upscale <= 1.001, so it never
    //     runs on this path; no overlay tensors are needed.
    // The hires block then interpolates mask_proc to the hires latent grid and builds
    // inpaint_nmask + init_latent there.
    if (resume_mode && !req.init_mask.empty()) {
        auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
        if (mh.size(2) > 1) mh = mh.slice(2, 0, 1).contiguous();
        if (mh.size(0) != req.height || mh.size(1) != req.width)
            mh = lanczos_resize_u8(
                     mh.expand({mh.size(0), mh.size(1), 3}).contiguous(),
                     req.height, req.width).slice(2, 0, 1).contiguous();
        auto m = mh.to(at::kFloat).div_(255.0f)
                   .permute({2, 0, 1}).contiguous().unsqueeze(0)
                   .to(device, torch::kFloat32);          // 1 = repaint
        if (req.mask_invert) m = (1.0 - m);
        m = mask_feather(m, static_cast<double>(req.mask_blur));
        mask_proc      = m;
        inpaint_active = true;
        inpaint_soft   = req.soft_inpainting;
        soft_power     = std::max(0.0, static_cast<double>(req.soft_mask_blend_power));
        soft_scale     = std::max(0.0, static_cast<double>(req.soft_mask_blend_scale));
        soft_detail    = std::max(0.01,
            static_cast<double>(req.soft_inpaint_detail_preservation));
        spdlog::info("hires-resume: rebuilt inpaint mask state (mode={}) — the hires pass "
                     "previously dropped the composite and re-denoised the unmasked region",
                     inpaint_soft ? "soft" : "binary");
    }

    // Seed RNG (process-global). For the single-threaded prototype this is fine;
    // multi-GPU dispatcher will move to per-call generators.
    // -1 means "pick a random seed". Any other negative is a valid signed
    // seed (bot's GetRandomInt32 returns signed int32).
    int64_t seed = req.seed;
    if (seed == -1) {
        std::random_device rd;
        seed = (static_cast<int64_t>(rd()) << 32) | rd();
        if (seed < 0) seed = -seed;
    }
    // Per-call CUDA generator (matches Z-Image / Flux2 — isolates this
    // request's noise from any other RNG-consuming ops that ran on the
    // same device, including the VAE encode above when img2img/inpaint
    // is active). NO torch::manual_seed here — it mutates the process-global
    // default generator and is raced by every other GPU runner thread; the
    // per-job `gen` below is the only RNG this path consumes.
    auto gen = foxburrow::make_job_generator(device, static_cast<uint64_t>(seed));

    // Forge inpainting_fill latent modes (processing.py:1834-1840): mode 2 (latent
    // noise) overwrites the masked latent with fresh seeded noise; mode 3 (latent
    // nothing) zeroes it. Applied to init_latent BEFORE x_init + the per-step
    // composite so every reference sees the same init. Modes 0/1 act in pixel space.
    if (inpaint_active && init_latent.defined()
        && (req.inpaint_fill == 2 || req.inpaint_fill == 3)) {
        auto keep    = inpaint_nmask.to(init_latent.device(), init_latent.dtype());
        auto repaint = (1.0 - keep);
        if (req.inpaint_fill == 2) {
            auto n = at::randn(init_latent.sizes(), gen, init_latent.options());
            init_latent = init_latent * keep + n * repaint;
        } else {  // mode 3 — latent nothing
            init_latent = init_latent * keep;
        }
    }

    torch::Tensor x;
    if (resume_mode) {
        // No base sample to seed — x stays empty (unused below in resume).
    } else if (init_latent.defined()) {
        // img2img / inpaint: x_init = init_latent + noise * sigma_start.
        auto noise = foxburrow::build_init_noise_for(gen,
            req.subseed, req.subseed_strength,
            {1, 4, H_latent, W_latent}, device);
        const double sigma_start = sigmas[0].item<double>();
        x = init_latent.to(torch::kFloat32) + noise * sigma_start;
        x = x.to(dtype);
    } else {
        // t2i: pure noise at sigma_max.
        x = foxburrow::build_init_noise_for(gen,
            req.subseed, req.subseed_strength,
            {1, 4, H_latent, W_latent}, device);
        // k-diffusion convention: scale initial noise by sigma_max.
        x = x * sigmas[0].item<double>();
        x = x.to(dtype);
    }

    // Release the CLIP handles before the denoise reservation, for the same
    // reason as the stage path: holding them makes the cache's unload hook see
    // use_count() > 1 and DECLINE, so the reservation below cannot free the
    // 1567 MiB pair even when that is exactly the deficit. The modules stay
    // resident and evictable; a later re-encode is a cache hit.
    mgr.release_clip_handles();
    // AND THE LORA SCOPES (round-6 audit): a LoraScope holds the shared
    // CLIP copy's mutation mutex for its lifetime — exclusive whenever the
    // applied sig differs — and these were function-scope, so every peer
    // lane's text-encode on the card blocked behind this lane's whole
    // denoise+decode. The last CLIP forward is behind us; releasing here
    // records the reader/writer fence on this lane's stream at the right
    // point (after the encode kernels, before any UNet work).
    clip_l_access = LoraScope{};
    clip_g_access = LoraScope{};

    // ---------- Stage 2: denoise with UNet ----------
    //
    // The hires VAE-ENCODE-ONLY phase never gets here in any meaningful sense: it
    // runs in resume mode, so the base sampler below is skipped, and it returns
    // at the phase-split exit before the hires denoise. It has no use for the
    // UNet at all. Loading one anyway cost a ~5 GiB H2D on a stage the scheduler
    // had priced and placed as a ~0.5 GiB VAE job, and — because the manager then
    // held the handle — made the UNet entry's unload hook DECLINE every later
    // eviction on that card until some other generate through the same pipeline
    // reached release_unet_handle().
    //
    // The reference is bound to the manager's SLOT rather than to get_unet()'s
    // return, so it stays valid whether or not the load happens; get_unet() fills
    // that slot in place, which is the same property the hires reload relies on.
    const bool need_base_unet = !(split_out && split_out->skip_after_hires_encode);
    auto& unet = mgr.unet_slot();
    if (need_base_unet) {
        vram_hold = mgr.ensure_vram_for_stage(
            sdxl_unet_activation_reservation(mgr, req.width, req.height,
                                             /*batch=*/1, /*hires=*/false),
            {ComponentKind::UNet},
            static_cast<std::size_t>(req.width) * req.height);
        (void)mgr.get_unet();
        // PIN THE UNet NOW IT EXISTS.
        //
        // ensure_vram_for_stage above pins what is ALREADY resident, and on a
        // cold load the UNet is not: it is loaded by the get_unet() on the line
        // above. So the pin was never taken, and the weights a 20-second denoise
        // is reading stayed EVICTABLE for its whole duration -- any concurrent
        // load of another checkpoint could refill the slot underneath it.
        //
        // Measured directly: sampling /vram/map 50 times across a 20-step 1024x1024
        // denoise, the only pinned slot on either card was the VAE. No UNet slot
        // was ever pinned. Torn weights read as a NaN LATENT, which is what the
        // decode tripwire has been catching -- and the fp8 UNet is the one that
        // showed it, because its smaller slot lets more checkpoints stay resident
        // and so makes a concurrent refill far more likely.
        //
        // adopt() is the same mechanism the LoRA pin uses, and TenancyPins
        // releases it with the rest of the stage's holds.
        //
        // AND CHECK THAT IT LANDED. adopt() on a token whose row was retired or
        // refilled in the gap pins NOTHING and says so to no one, which is the
        // hole TenancyPins::holds() documents ("no pin landed = no snapshot").
        // A kNoTenant token was equally silent: the `if` simply fell through and
        // the denoise ran on an unpinned slot for its whole duration.
        //
        // Both cases are the same failure -- twenty seconds of forwards reading
        // weights any concurrent load may reclaim -- and neither left a trace,
        // so "the UNet slot was never pinned" stayed a hypothesis for as long as
        // it did precisely because nothing here ever complained.
        //
        // Logged, not thrown. This has never been observed at a failure (the one
        // report that looked like it was reading uninitialised pre-state), so I
        // do not yet know whether it fires at all, and turning an unknown into a
        // job failure is how a diagnostic becomes an outage. If it does fire the
        // line names the model and the card, and THEN it can be made fatal.
        {
            const auto tu = mgr.token_unet();
            if (tu == kNoTenant) {
                spdlog::error("[unet-pin] {} '{}': token_unet() is kNoTenant right after "
                              "get_unet() — nothing to pin, so this denoise runs on an "
                              "EVICTABLE UNet slot for its whole duration.",
                              mgr.device().str(), mgr.label());
            } else {
                vram_hold.adopt(mgr.device().index(), tu);
                if (!vram_hold.holds(tu))
                    spdlog::error("[unet-pin] {} '{}': adopt(token {}) DID NOT LAND — the "
                                  "row was retired or refilled in the gap. This denoise "
                                  "runs on an EVICTABLE UNet slot; a peer load can refill "
                                  "it mid-forward and the weight scan would call the "
                                  "result clean.",
                                  mgr.device().str(), mgr.label(),
                                  static_cast<unsigned long long>(tu));
            }
        }
        // NOW the copy exists, so the guard has something to guard. Held for the rest
        // of the function: at-output factors sit in the weights until replaced, so
        // releasing after the apply would let another lane rewrite them mid-sample.
        unet_access = mgr.access_unet(unet_at_output_sig);
    }

    // ENFORCE the UNet's at-output stack — the scope answers "does this copy
    // already carry the stack I want", and nothing used to act on the answer.
    //
    // On this path unet_at_output_sig is always EMPTY: a CPU bake clears
    // resolved_loras and a GPU-resident bake merges the stack into its own keyed
    // master, so the single-request path never applies UNet factors at-output.
    // But "we never apply them" is not "they are not there" — the UNet is a
    // SHARED content-keyed master, and the batch path does apply at-output to it.
    // A batch job followed by a single job on the same card left the previous
    // request's factors in the weights, and this denoise used them silently.
    //
    // needs_apply() is exactly the question "does the copy already carry the
    // stack I want"; answering it and doing nothing is what made the scope
    // decorative.
    if (unet_access.needs_apply()) {
        foxburrow::clear_loras(*unet);
        if (!unet_at_output_sig.empty()) {
            const std::size_t before = allocated_bytes_on(device);
            for (const auto& [lfile, lscale] : req.resolved_loras) {
                if (!lfile) continue;
                apply_lora(*unet, WeightSource(*lfile), "lora_unet_", lscale);
            }
            const std::size_t after = allocated_bytes_on(device);
            mgr.register_lora_residency(SDXLPipeline::LoraSlot::Unet,
                                        after > before ? after - before : 0,
                                        &vram_hold);
        } else {
            mgr.register_lora_residency(SDXLPipeline::LoraSlot::Unet, 0,
                                        &vram_hold);
        }
        unet_access.mark_applied();
    }

    const bool v_pred = (req.prediction == PredictionType::VPrediction);

    // DeepCache state — one instance shared across the whole sampler loop.
    // CFG runs in a single batched UNet call (uncond + cond) so a single
    // cache slot serves both branches.
    UNetCache deepcache;
    // DeepCache caches deep features assuming the same conditioning across
    // steps. Latent mode calls the UNet with a different conditioning each
    // region within a step, so the cache is invalid by construction — force
    // it off there. (User-set cache_interval would otherwise corrupt outputs.)
    // Advanced conditioning swaps cross-attn context across steps / batches the
    // CFG over K+1 conds, so cached deep features would be stale — force off.
    deepcache.interval  = (regional_latent || advanced_cond) ? 1 : std::max(1, req.cache_interval);
    deepcache.branch_id = std::clamp(req.cache_branch_id, 0, 2);
    if (advanced_cond && req.cache_interval > 1) {
        spdlog::info("DeepCache: forced off (advanced prompt conditioning)");
    } else if (regional_latent && req.cache_interval > 1) {
        spdlog::info("DeepCache: forced off (regional latent mode)");
    } else if (deepcache.interval > 1) {
        spdlog::info("DeepCache: enabled (interval={}, branch_id={})",
                     deepcache.interval, deepcache.branch_id);
    }

    // Latent-mode mask, materialised lazily on first denoise call once we
    // know the latent dims (could compute upfront from req.height/width but
    // this keeps the regional helpers all in one place).
    torch::Tensor latent_masks;   // [N, 1, H_lat, W_lat] in inference dtype

    // Step counter for live progress reporting. The pipeline doesn't
    // know its job_id; instead the dispatcher publishes a thread-local
    // hook (set_thread_progress_hook) before calling generate(), and
    // we ping it once per sampling step here. The hook translates
    // (step/total) → 0..99 % into a JobStore::set_progress call, which
    // fires a job_event so WS subscribers get the update without
    // polling.
    int progress_step = 0;
    int progress_total = static_cast<int>(sigmas.size(0)) - 1;   // audit: non-const so the hires pass can reset it (was overshooting >100%)

    // Active conditioning selection for the advanced (scheduling/AND) path.
    // Re-pointed for the hires pass. `active_sigmas` maps a sampler sigma to a
    // 0-based current_step (A1111 reconstruct_*_batch); `active_total` is the
    // step domain of the schedule entries for this pass.
    const std::vector<ComposableCond>* active_pos = &adv_pos;
    const std::vector<CondEntry>*      active_neg = &adv_neg;
    int active_cond_h = req.height, active_cond_w = req.width;
    // SDXL size micro-conditioning has TWO sizes: original_size and target_size.
    // active_cond_* is the TARGET and is deliberately reassigned to the hires dims for
    // the hires pass (see the hr swap below). original_size must stay pinned to the BASE
    // request dims — that's what the standard hires path emits (make_added_cond(pooled,
    // req.height, req.width, 0,0, hr_height, hr_width)). const so it can never drift.
    const int active_orig_h = req.height, active_orig_w = req.width;
    std::vector<float> active_sigmas;
    int active_total = base_sched_steps;
    auto load_active_sigmas = [&](const torch::Tensor& sg) {
        auto sc = sg.to(torch::kCPU, torch::kFloat32).contiguous();
        active_sigmas.assign(sc.data_ptr<float>(), sc.data_ptr<float>() + sc.numel());
        active_total = std::max(1, static_cast<int>(sc.numel()) - 1);
    };
    if (advanced_cond) load_active_sigmas(sigmas);

    // Inpaint blend applied to x_denoised at every step. Binary blend
    // (Forge default) when soft_inpainting=false; soft path uses the
    // magnitude-preserving latent_blend from operators.cpp.
    // Thin adapter over the shared inpaint_common::apply_inpaint_blend (the formula lives
    // in exactly one place now — see the KEEP-vs-REPAINT note there).
    auto apply_inpaint_blend =
        [&](const torch::Tensor& denoised, double sigma) -> torch::Tensor
    {
        if (!inpaint_active || !init_latent.defined()) return denoised;
        return foxburrow::apply_inpaint_blend(denoised, init_latent, inpaint_nmask, sigma,
                                              inpaint_soft, soft_power, soft_scale, soft_detail);
    };

    // sigma->t is a pure deterministic function of sigma. The DDPM schedule is
    // step-invariant, so memoize per exact sigma value: every step that revisits
    // a sigma skips the searchsorted/interp and (crucially) the per-step .item()
    // D2H sync. Byte-identical: same double sigma -> same float t.
    std::map<double, float> sigma_t_cache;
    auto sigma_to_t_f = [&](double sigma) -> float {
        auto it = sigma_t_cache.find(sigma);
        if (it != sigma_t_cache.end()) return it->second;
        auto sigma_t = torch::tensor({sigma}, torch::kFloat32);
        float t = schedule.sigma_to_t(sigma_t).item<float>();
        sigma_t_cache.emplace(sigma, t);
        return t;
    };

    // NaN PROVENANCE. The decode tripwire can only say the latent arrived NaN,
    // and the x_final stats below only that the sampler produced it. Neither
    // separates the two causes that need opposite fixes: weights or conditioning
    // already bad when sampling STARTED (first forward NaN), versus something
    // going wrong MID-RUN (first forward clean, a later one not).
    //
    // Device-side flags, never synced in the loop. Read once, in the x_final
    // block below, and only when that latent is actually NaN.
    at::Tensor nanp_ctx, nanp_first, nanp_last;
    // Magnitudes alongside the flags: they separate the two mid-run causes.
    // Numeric DIVERGENCE grows step over step and only then overflows, so the
    // mid magnitude is already large. A weight OVERWRITE jumps straight from a
    // normal magnitude to NaN with nothing in between.
    at::Tensor nanp_absmax_first, nanp_absmax_mid, nanp_absmax_last;
    // FULL PER-STEP TRAJECTORY. Two samples cannot distinguish a growth curve
    // from a jump, and that distinction is the whole question: numeric overflow
    // climbs, corrupted memory does not. One tiny device tensor per forward, no
    // syncs in the loop; read only when the latent came out NaN.
    std::vector<at::Tensor> nanp_traj;
    // THE INPUT SIDE OF THE SAME STEP — the half the output trajectory cannot
    // supply. `nanp_traj` showed 19 healthy forwards and then NaN, which is
    // consistent with two different faults and does not separate them: either
    // the UNet turned a clean latent into NaN, or the scheduler update after
    // the previous step already wrote NaN into the latent and this forward
    // merely reported it. Recording |x_in| for the same step decides it — a
    // clean input with a NaN output indicts the forward, a NaN input indicts
    // the update that produced it. Sigma is carried alongside because the
    // scheduler's divisions are functions of sigma.
    std::vector<at::Tensor> nanp_traj_in;
    std::vector<double>     nanp_sigmas;
    // NaN forward retry (see the [nan-retry] block in the denoise lambda).
    constexpr bool nan_retry_on  = true;
    constexpr int  kNanRetries   = 3;
    int            nanp_retries  = 0;
    // Peak concurrent forwards observed on this UNet instance (0 = this lane
    // was alone in it for every step of the job).
    int            nanp_peak_peers = 0;
    int        nanp_forwards = 0;
    auto denoise = [&](const torch::Tensor& x_in, double sigma) -> torch::Tensor {
        report_step(progress_step, progress_total);
        ++progress_step;
        // Forge CFGDenoiser pre-model re-injection (sd_samplers_cfg_denoiser.py:178-181,
        // UNCONDITIONAL in this Forge fork): noise the CLEAN init to the current sigma
        // and paste it into the KEPT region BEFORE the UNet, so the model always sees
        // a correctly-noised original around the mask instead of a freely-drifted
        // latent. init + randn*sigma == predictor.noise_scaling(max_denoise=False).
        torch::Tensor x_eff = x_in;
        if (inpaint_active && !regional_latent && init_latent.defined()) {
            auto init_l = init_latent.to(x_in.device(), x_in.dtype());
            auto keep   = inpaint_nmask.to(x_in.device(), x_in.dtype());
            auto noised = init_l
                + at::randn(init_l.sizes(), gen, init_l.options()) * sigma;
            x_eff = x_in * (1.0 - keep) + noised * keep;
        }
        // Same preconditioning for both eps and v-pred: scale x by 1/sqrt(σ²+1)
        // before the UNet (sigma_data = 1).
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_eff * c_in;
        // Input-side sample for this step (see nanp_traj_in). Device-side, no
        // sync; read only if the run ends NaN.
        if (nanp_traj_in.size() < 64) {
            nanp_traj_in.push_back(x_in.abs().max());
            nanp_sigmas.push_back(sigma);
        }

        // sigma -> continuous t via DDPM schedule (memoized; see sigma_to_t_f).
        float t = sigma_to_t_f(sigma);
        // FRACTIONAL timestep (k-diffusion/Forge): sigma_to_t interpolates in
        // log-sigma space, so t carries a fractional part. timestep_embedding
        // floats it anyway; truncating to kLong here dropped the interpolation
        // (e.g. 543.7 -> 543), perturbing the conditioning every step. Keep fp32.
        auto t_batched = torch::full({2}, t, torch::TensorOptions().dtype(torch::kFloat32).device(device));

        // calculate_denoised (forge's parameterisation, sigma_data = 1):
        //   eps:   x_denoised = x_in - sigma * out
        //   vpred: x_denoised = x_in / (sigma² + 1) - out * sigma / sqrt(sigma² + 1)
        auto calc_denoised = [&](const torch::Tensor& out) {
            if (v_pred) {
                const double c_skip = 1.0 / (sigma * sigma + 1.0);
                const double c_out  = -sigma / std::sqrt(sigma * sigma + 1.0);
                return x_eff * c_skip + out * c_out;
            }
            return x_eff - sigma * out;
        };

        // ---- Latent regional mode: per-region UNet pass + mask composite ----
        if (regional_latent) {
            // Materialise per-region masks on first call (we know the latent
            // dims from x_in here, which is the right device/dtype).
            if (!latent_masks.defined()) {
                latent_masks = build_region_masks(
                    rp_parsed.regions,
                    x_in.size(2), x_in.size(3),
                    x_in.device(), x_in.scalar_type());
                spdlog::info("regional/latent: masks built {}x{}x{}x{}",
                             latent_masks.size(0), latent_masks.size(1),
                             latent_masks.size(2), latent_masks.size(3));
            }

            auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);

            torch::Tensor composite = torch::zeros_like(x_in);
            for (std::size_t i = 0; i < latent_context_batches.size(); ++i) {
                auto& ctx_i   = latent_context_batches[i];
                auto& added_i = latent_added_cond_batches[i];

                auto model_out = ([&]{ return unet->forward(x_batched, t_batched,
                                              ctx_i, added_i,
                                              /*cache=*/nullptr); })();
                auto ch = model_out.chunk(2, /*dim=*/0);
                auto out_cfg = ch[0] + req.cfg_scale * (ch[1] - ch[0]);
                out_cfg = out_cfg.to(x_in.dtype());

                auto xden_i = calc_denoised(out_cfg);
                // mask: [1, 1, H, W] (index_select preserves the leading dim)
                auto mask_i = latent_masks.slice(0, i, i + 1);
                composite = composite + xden_i * mask_i;
            }
            return apply_inpaint_blend(composite, sigma);
        }

        // ---- Advanced conditioning (scheduling / alternation / composable AND) ----
        // A1111 reconstruct_multicond_batch + combine_denoised: select each
        // composable cond's scheduled tensor for the current step, batch
        // [uncond, cond_0…cond_{K-1}], then
        //   out = uncond + Σ_k weight_k · cfg · (cond_k − uncond).
        if (advanced_cond) {
            int cnt = 0;
            for (int i = 0; i < active_total && i < static_cast<int>(active_sigmas.size()); ++i)
                if (active_sigmas[i] >= sigma) ++cnt;
            const int cur = std::clamp(cnt - 1, 0, active_total - 1);
            auto pick = [&](const std::vector<CondEntry>& sch) -> const EncodedSide& {
                for (auto& e : sch) if (cur <= e.end_at_step) return e.side;
                return sch.back().side;
            };
            auto added_of = [&](const EncodedSide& s) {
                // original_size = BASE dims (pinned), target_size = active (hires-swapped)
                // dims. Passing active_cond_* for BOTH made advanced-conditioning + hires
                // emit original_size=(hires,hires) instead of (base,base), diverging from
                // the standard hires path at the same job's step 4.
                return make_added_cond(s.pooled, active_orig_h, active_orig_w,
                                       0, 0, active_cond_h, active_cond_w).to(device);
            };
            const EncodedSide& un = pick(*active_neg);
            std::vector<torch::Tensor> ctx_pieces{un.sequence};
            std::vector<torch::Tensor> add_pieces{added_of(un)};
            std::vector<float> weights;
            for (auto& cc : *active_pos) {
                const EncodedSide& cs = pick(cc.sched);
                ctx_pieces.push_back(cs.sequence);
                add_pieces.push_back(added_of(cs));
                weights.push_back(cc.weight);
            }
            const int B = static_cast<int>(ctx_pieces.size());   // K + 1
            auto ctx  = torch::cat(ctx_pieces, /*dim=*/0).to(dtype);
            auto addc = torch::cat(add_pieces, /*dim=*/0).to(dtype);
            auto x_b  = x_scaled.repeat({B, 1, 1, 1});
            auto t_b  = torch::full({B}, t, torch::TensorOptions().dtype(torch::kFloat32).device(device));  // fractional t (k-diff/Forge)
            auto mo = ([&]{ return unet->forward(x_b, t_b, ctx, addc, /*cache=*/&deepcache); })();
            auto ch = mo.chunk(B, /*dim=*/0);
            auto out_un = ch[0];
            auto out = out_un.clone();
            for (int k = 0; k < B - 1; ++k)
                out = out + (ch[k + 1] - out_un) * (weights[k] * req.cfg_scale);
            return apply_inpaint_blend(calc_denoised(out.to(x_in.dtype())), sigma);
        }

        // ---- Default / attention-mode path: single batched UNet pass ----
        auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);
        // Peers inside THIS SAME UNet instance while this forward runs. See
        // SDXLUNetImpl::in_forward. RAII so a throw cannot leak the count.
        struct FwdMark {
            std::atomic<int>& c;
            int peers;
            explicit FwdMark(std::atomic<int>& a)
                : c(a), peers(a.fetch_add(1, std::memory_order_acq_rel)) {}
            ~FwdMark() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } fwd_mark(unet->in_forward);
        if (fwd_mark.peers > nanp_peak_peers) nanp_peak_peers = fwd_mark.peers;

        // DID THE INPUTS CHANGE UNDER THE FORWARD?
        //
        // The INPUT SCAN in the retry block reads them AFTER the forward has
        // returned and finds them clean -- but that is exactly the trap the
        // original "all 1050 params are clean" sweep fell into. A tensor whose
        // memory is still being WRITTEN while we read it reads perfectly clean
        // once the writer lands, and the retry then sees the finished data and
        // recovers. Every property of this bug is consistent with a torn read
        // of an input that an upstream producer had not finished handing over.
        //
        // Snapshotting is cheap because it is taken ONLY on the first forward
        // of a segment, which is the only place this has ever failed: one
        // reduction over each input, no clone, no host sync here.
        // THE LAST SHARED STATE NOBODY HAS CHECKED AT THE MOMENT OF FAILURE.
        //
        // The NaN hits the frozen path and the calibrating path about equally
        // (62 all-calibrating events against 56 all-frozen across this log), so
        // whatever it is, it is common to BOTH. Those two take different
        // quantise kernels and different scale plumbing; what they share is the
        // fp8 GEMM, and _scaled_mm goes through cuBLASLt.
        //
        // cuBLASLt keeps ONE workspace per (handle, stream). Two lanes handed
        // the same handle, or drawing the same stream out of the pool, share
        // that scratch -- and one GEMM scribbling on another's workspace is
        // exactly a transient, peer-dependent, recovers-on-retry corruption
        // with clean weights and clean inputs.
        //
        // The old probe compared workspace POINTERS but only ever LOGGED the
        // handles for a human to eyeball, and the warm-up check added later
        // runs once at startup, before any of this state has been created for
        // real work. This records it per lane on every forward -- four pointer
        // loads, no sync -- so a failure can print every lane's triple at once
        // and a collision is visible rather than inferred.
        {
            const int dv = device.index();
            if (dv >= 0 && dv < kMaxDevs) {
                auto& e = g_lane_gemm_state[dv][std::min<std::size_t>(
                    fb::current_lane(), fb::kMaxLanes - 1)];
                e.stream = static_cast<const void*>(
                    at::cuda::getCurrentCUDAStream(dv).stream());
                e.lt     = static_cast<const void*>(at::cuda::getCurrentCUDABlasLtHandle());
                e.blas   = static_cast<const void*>(at::cuda::getCurrentCUDABlasHandle());
                e.ws     = at::cuda::getCUDABlasLtWorkspace();
                e.live   = true;
            }
        }

        // ARM THE BIRTHPLACE TRACE ON EVERY FORWARD. It is device-side now --
        // one extra kernel per promoted linear, no host sync -- so it can run on
        // the forward that actually fails instead of only on a retry that
        // usually succeeds. The int is seeded high; the flag kernels atomicMin
        // the lowest NaN-producing execution index into it.
        // GATED BY THE INI (defaults.fp8_nan_trace). Every per-layer probe sits
        // behind NanTrace::armed, so not arming is what turns the whole
        // instrument off -- the code stays where it is and simply does not run.
        // The cost it avoids is real: two whole-tensor reductions per promoted
        // linear, 630 of them, ~28 forwards a job, on a path measured
        // launch-bound at 47% mean GPU utilisation.
        if (foxburrow::fp8::nan_trace_on()) {
            auto& tr = foxburrow::fp8::nan_trace();
            tr.reset(1024);
            // ALLOCATED FRESH EVERY FORWARD, NOT CACHED AND REUSED.
            //
            // These were kept across forwards and only rebuilt when undefined or
            // on the wrong device, which is the same stale-device-handle shape
            // that x_scale_epoch_/act_scale_epoch_ exist to defend against: a
            // small tensor minted inside a stage lives in a band that is RESET
            // at the stage boundary, so the handle stays defined and on the
            // right device while the bytes underneath it have been reissued to
            // somebody else. The zero_()/fill_() below then land in whatever
            // owns them now, and the counts read back are that other tenant's
            // data.
            //
            // It showed: a firing reported non-finite counts of q=-1306525696,
            // k=1494220800, v=1494265964 -- NEGATIVE, and vastly larger than the
            // number of elements in the tensors being counted. Those are not
            // counts, and I nearly reasoned from them.
            //
            // Six ~4-byte allocations per forward is nothing against the ~25k
            // linear calls in the forward they instrument, and it makes the
            // numbers mean what they say.
            const auto iopt      = x_batched.options().dtype(at::kInt);
            tr.first_bad_dev     = at::empty({1},  iopt);
            tr.first_bad_in_dev  = at::empty({1},  iopt);
            tr.first_op_dev      = at::empty({1},  iopt);
            tr.attn_bad_dev      = at::zeros({4},  iopt);
            tr.scale_bad_dev     = at::zeros({2},  iopt);
            tr.gemm_amax_dev     = at::zeros({1024}, iopt);
            tr.op_amax_dev       = at::zeros({2048}, iopt);
            tr.unwritten_dev     = at::zeros({1024}, iopt);
            tr.first_block_dev   = at::empty({1},  iopt);
            tr.first_block_dev.fill_(std::numeric_limits<int>::max());
            // 1024 execution slots, matching tr.reset(1024).
            tr.gemm_scale_dev    = at::zeros({2048},
                                             x_batched.options().dtype(at::kFloat));
            tr.block_op_dev      = at::zeros({10}, iopt);
            tr.attn_mag_dev      = at::zeros({4},  iopt);
            tr.first_op_dev.fill_(std::numeric_limits<int>::max());
            tr.block_seq.store(0, std::memory_order_relaxed);
            tr.first_bad_dev.fill_(std::numeric_limits<int>::max());
            tr.first_bad_in_dev.fill_(std::numeric_limits<int>::max());

            tr.armed.store(true, std::memory_order_relaxed);
        }

        at::Tensor pre_x, pre_ctx, pre_add;
        const bool watch_inputs = (nanp_forwards == 0);

        // WAS THE UNet SLOT REFILLED UNDER THIS FORWARD, AND WAS IT EVEN PINNED?
        //
        // The WEIGHT SCAN closes less than it looks like it does. It tests the
        // weights for NaN -- but a slot refilled by a peer's load holds ANOTHER
        // CHECKPOINT'S weights, which are perfectly ordinary finite floats. That
        // scan would call them clean. So "weights clean" has never actually ruled
        // out "weights belong to a different model".
        //
        // pipeline.cpp's own note says the UNet slot was measured NEVER PINNED
        // across a 20-step denoise, and the adopt() a few hundred lines up was
        // added to fix that. Whether it took has never been checked at a failure.
        //
        // Generation only ever bumps UP on a refill, so capturing it before the
        // forward and comparing after is an exact test. Two cheap lookups.
        //
        // CAPTURED ON EVERY FORWARD, AND VALIDITY TRACKED SEPARATELY. This was
        // gated on `watch_inputs` (nanp_forwards == 0) and used 0 as the "not
        // read" sentinel, and both halves lied at exactly the moment the report
        // mattered:
        //
        //   1. The failures are at steps 0, 3 and 9. On every step but the
        //      first, the gate meant pre_* were never assigned, so the report
        //      printed their INITIALISERS -- "generation 0 -> 1, pinned NO" was
        //      not a measurement of anything. It read like a refill under an
        //      unpinned slot, which is a specific and alarming claim, and the
        //      numbers behind it had never been sampled.
        //   2. Generation 0 is a LEGITIMATE value: a freshly created slot has
        //      it. Using it as the sentinel made `moved` false for the first
        //      refill of any slot -- the most common refill there is -- and
        //      printed "same generation" over a genuine 0 -> 1 move.
        //
        // Two residency lookups per forward is nothing against a UNet forward,
        // and the whole point of this probe is to be right on the forward that
        // actually fails.
        std::uint64_t pre_unet_gen = 0;
        bool          pre_unet_pinned = false;
        bool          pre_unet_valid = false;
        const TenantId unet_tok = mgr.token_unet();
        if (unet_tok != kNoTenant && device.index() >= 0) {
            auto& res = foxburrow::residency_of(device.index());
            pre_unet_gen    = res.tenant_generation(unet_tok);
            pre_unet_pinned = res.is_pinned(unet_tok);
            pre_unet_valid  = true;
        }
        if (watch_inputs) {
            const auto sig = [](const at::Tensor& t) {
                return (t.defined() && t.numel())
                           ? t.to(at::kFloat).abs().sum()
                           : at::Tensor();
            };
            pre_x   = sig(x_batched);
            pre_ctx = sig(context_batch);
            pre_add = sig(added_cond_batch);
        }

        auto model_out = ([&]{ return unet->forward(x_batched, t_batched, context_batch,
                                       added_cond_batch, /*cache=*/&deepcache); })();
        if (nanp_forwards == 0) {
            nanp_ctx          = context_batch.isnan().any();
            nanp_first        = model_out.isnan().any();
            nanp_absmax_first = model_out.abs().max();
        }
        if (nanp_forwards == 9) {              // mid-run sample, no sync
            nanp_absmax_mid = model_out.abs().max();
        }
        nanp_last        = model_out.isnan().any();
        nanp_absmax_last = model_out.abs().max();
        if (nanp_traj.size() < 64) nanp_traj.push_back(model_out.abs().max());
        // NaN FORWARD RETRY.
        //
        // Measured on glucose 2026-08-21: an SDXL fp8 forward on a card running
        // more than one lane comes back all-NaN for one batch row in ~13% of
        // jobs. Everything that could be blamed was checked and is clean at the
        // moment of failure — all 1050 params and 1260 buffers, the context,
        // added_cond, x_batched and t_batched inputs, all 630 frozen activation
        // scales, and emb. The damage is whole-row with zero inf, and it
        // originates inside a block containing a SpatialTransformer (measured:
        // input_block[7]/[8], output_block[2]/[4] — never an attention-free
        // block). It needs BOTH fp8 and >1 lane: 0/72 jobs at one lane, 0/36
        // with fp8 off, 6/46 with both.
        //
        // The root cause is still open and lives somewhere under _scaled_mm.
        // This is a MITIGATION and is labelled as one: re-running the same
        // forward clears it about 60% of the time, so a bounded retry turns a
        // 13% job-loss into well under 1% instead of handing the user a black
        // image. It is deliberately loud — every retry logs — so the underlying
        // fault can never go quiet just because the symptom is handled.
        //
        // Cost when nothing is wrong: one 1-element device->host read per step
        // (~28 per job against a multi-second generation). The retry itself
        // only ever runs on a forward that already produced garbage.
        if (nan_retry_on) {
            for (int attempt = 1; attempt <= kNanRetries; ++attempt) {
                bool bad = false;
                try { bad = model_out.isnan().any().item<bool>(); } catch (...) { break; }
                if (!bad) break;
                ++nanp_retries;
                at::Tensor again;
                // ARM THE BIRTHPLACE TRACE for the FIRST retry only. Retries do
                // fail again often enough to catch one ("retry 1/3 ALSO NaN"),
                // and when they do this names the earliest promoted linear whose
                // output went NaN and says whether its input was already bad.
                // ~630 host syncs, so first retry only and never in steady state.
                auto& tr = foxburrow::fp8::nan_trace();
                tr.armed.store(false, std::memory_order_relaxed);
                // READ THE BIRTHPLACE off the device flag the failing forward
                // already filled in. No second forward needed, so this works
                // even when the retry succeeds -- which is what it has done on
                // every firing so far.
                if (attempt == 1 && tr.first_bad_dev.defined()) {
                    int first = std::numeric_limits<int>::max();
                    try { first = tr.first_bad_dev.item<int>(); } catch (...) {}
                    const int seen = tr.layers_seen.load(std::memory_order_relaxed);
                    // UPSTREAM FIRST. Block indices are NEGATIVE (kBlockIdxBase in
                    // unet.cpp), so they fail a `first >= 0` guard and used to fall
                    // through to "no promoted linear produced NaN" -- true, but it
                    // discarded the block that DID produce it. -10001 is `emb`,
                    // -10000 the incoming latent, then one per input block.
                    // A NEGATIVE INDEX DOES NOT MEAN "UPSTREAM".
                    //
                    // nan_flag_first is an atomicMin. Block flags are
                    // kBlockIdxBase + slot (negative); linear flags are the
                    // execution counter (0..630, positive). So a block flag wins
                    // the min over EVERY linear flag regardless of the order
                    // they ran in -- a NaN born at linear #400 that then flows
                    // into input_block 7's output records -9993 and "wins". This
                    // line then said "born before any promoted linear, in the
                    // fp16 conv stack", a conclusion the encoding guaranteed and
                    // the measurement never supported. Two firings were reported
                    // that way while the ordered block-op census, which shares
                    // one namespace across blocks and ops, named 'attn1 output'
                    // and 'norm2' for the same forwards. The census is the one
                    // to trust; this line now only says what the flag can say.
                    // BLOCK FLAGS ARE THEIR OWN TENSOR NOW, so they no longer
                    // erase the linear. Report both: the block line says how far
                    // the value had spread, the linear line says who made it.
                    int fblock = std::numeric_limits<int>::max();
                    if (tr.first_block_dev.defined()) {
                        try { fblock = tr.first_block_dev.item<int>(); } catch (...) {}
                    }
                    if (fblock < -9000) {
                        const int slot = fblock + 10000;
                        spdlog::error("[nan-retry] BLOCK FLAG: non-finite present at {} "
                                      "(spread, not origin — see BIRTHPLACE below).",
                                      slot < 0 ? std::string("the timestep embedding `emb`")
                                               : (slot == 0
                                                    ? std::string("the incoming latent")
                                                    : ("the output of input_block " +
                                                       std::to_string(slot - 1))));
                    }
                    if (first >= 0 && first < seen) {
                        const void* who = (static_cast<std::size_t>(first) < tr.order.size())
                                            ? tr.order[first] : nullptr;
                        std::string name = "<unmatched>";
                        if (who) {
                            for (auto& m : unet->named_modules()) {
                                if (static_cast<const void*>(
                                        dynamic_cast<foxburrow::nn::LinearImpl*>(m.value().get()))
                                    == who) { name = m.key(); break; }
                            }
                        }
                        int first_in = std::numeric_limits<int>::max();
                        try { first_in = tr.first_bad_in_dev.item<int>(); } catch (...) {}
                        const bool arrived = (first_in <= first);
                        // OUTPUT is NON-FINITE (inf or NaN) since nan_first_kernel
                        // went !isfinite; the INPUT flag is fp8 and e4m3 has no
                        // inf, so "ALREADY NaN" stays literally true there.
                        spdlog::error("[nan-retry] NaN BIRTHPLACE: execution #{} of {} "
                                      "promoted linears — '{}'. Its INPUT was {}. {}",
                                      first, seen, name,
                                      arrived ? "ALREADY NaN" : "clean (fp8, no NaN bytes)",
                                      arrived
                                        ? "The NaN ARRIVED here — it was born upstream, "
                                          "outside the promoted linears (convs/ResBlocks "
                                          "are not traced)."
                                        : "CLEAN IN, NON-FINITE OUT (inf or NaN) — this "
                                          "GEMM produced it. Cross-read GEMM SCALE SCAN: "
                                          "the quantiser saturates, so a finite fp8 input "
                                          "and finite weights leave only the scale "
                                          "operand or the kernel.");
                        // WHAT THAT GEMM ACTUALLY MULTIPLIED BY.
                        //
                        // Both fp8 operands are bounded by 448, so an fp16
                        // overflow out of this GEMM is arithmetically impossible
                        // unless a SCALE was far larger than it should be. The
                        // post-hoc scan re-reads the tensors and cannot see a
                        // value that was only briefly wrong; these were recorded
                        // at the GEMM. Printed beside the neighbours and the
                        // median of the whole forward, because the question is
                        // not "is it finite" but "is it the RIGHT SIZE".
                        if (tr.gemm_scale_dev.defined()) {
                            try {
                                auto sc = tr.gemm_scale_dev.to(at::kCPU);
                                const auto* sp = sc.const_data_ptr<float>();
                                // Output magnitudes, when fp8_nan_trace_amax is on.
                                // This is the discriminator between "the GEMM
                                // overflowed" and "the buffer was corrupted": an
                                // overflow leaves the largest FINITE value just under
                                // 65504, while corruption leaves an arbitrary one.
                                const int* ap = nullptr;
                                at::Tensor am;
                                if (tr.gemm_amax_dev.defined()) {
                                    am = tr.gemm_amax_dev.to(at::kCPU);
                                    ap = am.const_data_ptr<int>();
                                }
                                const auto bits_to_f = [](int b) {
                                    float f; std::memcpy(&f, &b, sizeof(float)); return f;
                                };
                                std::vector<float> xs_all, ws_all;
                                for (int i = 0; i < seen && i < 1024; ++i) {
                                    if (std::isfinite(sp[2*i])   && sp[2*i]   > 0.0f)
                                        xs_all.push_back(sp[2*i]);
                                    if (std::isfinite(sp[2*i+1]) && sp[2*i+1] > 0.0f)
                                        ws_all.push_back(sp[2*i+1]);
                                }
                                const auto med = [](std::vector<float>& v) -> float {
                                    if (v.empty()) return 0.0f;
                                    std::sort(v.begin(), v.end());
                                    return v[v.size() / 2];
                                };
                                const float xs_med = med(xs_all), ws_med = med(ws_all);
                                std::string rows;
                                for (int i = std::max(0, first - 2);
                                     i <= std::min(seen - 1, first + 2) && i < 1024; ++i) {
                                    rows += ap ? fmt::format(
                                        "{}#{} x_scale={:.6g} w_scale={:.6g} |out|={:.6g}; ",
                                        i == first ? "*" : "", i, sp[2*i], sp[2*i+1],
                                        bits_to_f(ap[i]))
                                               : fmt::format(
                                        "{}#{} x_scale={:.6g} w_scale={:.6g}; ",
                                        i == first ? "*" : "", i, sp[2*i], sp[2*i+1]);
                                }
                                // THE HARD BOUND. Both fp8 operands are <= 448 by
                                // construction, so this GEMM's output cannot exceed
                                // K * 448^2 * x_scale * w_scale whatever the data is.
                                // Print it: if the bound is UNDER 65504 then an fp16
                                // overflow is arithmetically impossible and the
                                // non-finite value did not come from this GEMM's
                                // arithmetic at all -- it came from a corrupted
                                // operand or a corrupted output buffer. Measured
                                // once already at 49,330 on a failing layer, i.e.
                                // it could not have overflowed and did anyway.
                                double bound = 0.0;
                                long long Kdim = 0;
                                if (who) {
                                    auto* lp = const_cast<foxburrow::nn::LinearImpl*>(
                                        static_cast<const foxburrow::nn::LinearImpl*>(who));
                                    if (lp->weight_fp8.defined() && lp->weight_fp8.dim() == 2)
                                        Kdim = lp->weight_fp8.size(1);
                                }
                                if (Kdim > 0)
                                    bound = static_cast<double>(Kdim) * 448.0 * 448.0
                                            * sp[2*first] * sp[2*first+1];
                                spdlog::error("[nan-retry] GEMM OPERANDS (recorded AT the "
                                              "GEMM, * = the failing one): {}— median over "
                                              "this forward: x_scale={:.6g} w_scale={:.6g}. "
                                              "HARD BOUND for the failing layer: K={} so "
                                              "|out| <= K*448^2*x_scale*w_scale = {:.6g} "
                                              "vs fp16 ceiling 65504 — {}",
                                              rows, xs_med, ws_med, Kdim, bound,
                                              (bound > 0.0 && bound < 65504.0)
                                                ? "OVERFLOW WAS IMPOSSIBLE HERE. The "
                                                  "non-finite value did not come from this "
                                                  "GEMM's arithmetic: an operand or the "
                                                  "output buffer was corrupted."
                                                : "an overflow is arithmetically reachable "
                                                  "for this layer.");
                                // WHICH BUFFER. e4m3 is bounded by 448 by
                                // construction, so an operand reading above it is
                                // proof that buffer was written into; both within
                                // bound, with the output past its arithmetic
                                // limit, moves the fault to the OUTPUT buffer.
                                if (tr.op_amax_dev.defined()) {
                                    try {
                                        auto oa = tr.op_amax_dev.to(at::kCPU);
                                        const auto* op = oa.const_data_ptr<int>();
                                        const float xa = bits_to_f(op[2*first]);
                                        const float wa = bits_to_f(op[2*first+1]);
                                        const bool x_bad = xa > 448.0f;
                                        const bool w_bad = wa > 448.0f;
                                        // DID THE KERNEL WRITE AT ALL?
                                        int unwritten = -1;
                                        if (tr.unwritten_dev.defined()) {
                                            try {
                                                auto uw = tr.unwritten_dev.to(at::kCPU);
                                                unwritten = uw.const_data_ptr<int>()[first];
                                            } catch (...) {}
                                        }
                                        if (unwritten > 0)
                                            spdlog::error("[nan-retry] UNWRITTEN OUTPUT: {} elements of "
                                                          "the failing GEMM's output still hold the "
                                                          "poison sentinel — cuBLASLt did not write "
                                                          "them. The 'corruption' is an UNRUN or "
                                                          "PARTIAL kernel, not a third party writing "
                                                          "our bytes: at::_scaled_mm allocates with "
                                                          "at::empty, so unwritten output is whatever "
                                                          "was in that memory.",
                                                          unwritten);
                                        else if (unwritten == 0)
                                            spdlog::error("[nan-retry] UNWRITTEN OUTPUT: 0 — the kernel "
                                                          "wrote every element, so the value it "
                                                          "produced is genuinely wrong rather than "
                                                          "absent.");
                                        spdlog::error("[nan-retry] OPERAND SCAN at the failing "
                                                      "GEMM: |x_fp8|={:.6g} |weight_fp8|={:.6g} "
                                                      "(e4m3 max is 448). {}",
                                                      xa, wa,
                                                      (x_bad || w_bad)
                                                        ? (x_bad && w_bad
                                                             ? "BOTH OPERANDS ARE OUT OF RANGE — "
                                                               "their buffers were written into."
                                                             : (x_bad
                                                                  ? "THE ACTIVATION is out of "
                                                                    "range — x_fp8's buffer was "
                                                                    "written into (it is shared "
                                                                    "across to_q/to_k/to_v)."
                                                                  : "THE WEIGHT is out of range — "
                                                                    "weight_fp8's buffer was "
                                                                    "written into."))
                                                        : "both operands are IN RANGE, so the "
                                                          "inputs were valid fp8 and the OUTPUT "
                                                          "BUFFER was corrupted after the GEMM "
                                                          "wrote it.");
                                    } catch (...) {}
                                }
                            } catch (...) {}
                        }
                    } else {
                        spdlog::error("[nan-retry] NaN BIRTHPLACE: no promoted linear "
                                      "produced a non-finite output in {} executions — "
                                      "it was born OUTSIDE the fp8 linears.", seen);
                    }
                }
                // ACTUALLY RE-RUN THE FORWARD. This assignment did not exist.
                //
                // `again` was declared at the top of the loop, read here and at
                // the bottom (`if (again.defined()) model_out = again;`), and
                // never once assigned. So for the whole life of this branch the
                // "retry" re-read the SAME NaN model_out, re-logged it up to
                // three times, and fell through with the NaN still in place --
                // which was then chunked, CFG-combined and returned as the
                // step's output. The mitigation this block documents ("clears it
                // about 60% of the time... turns a 13% job-loss into well under
                // 1% instead of handing the user a black image") has not been
                // running: every NaN forward became a corrupted image.
                //
                // It also invalidates how the logs read. "retry 1/3 ALSO NaN,
                // 2/3 ALSO NaN, 3/3 ALSO NaN" looked like a hard deterministic
                // fault; it was three re-reads of one stale tensor. And a single
                // root NaN then poisons the latent, so every LATER step reports
                // "the incoming latent — born before any promoted linear",
                // which is how one failure at step 5 turned into 42 reports.
                // Those are cascade, not 42 births.
                //
                // Placed AFTER the birthplace trace is read, not before: the
                // trace belongs to the forward that failed, and re-running first
                // would overwrite the evidence. `tr.armed` is already false
                // here, so this forward adds nothing to the trace and the
                // diagnostics below still describe the original failure.
                //
                // Deleted in 80c77c0 when the birthplace diagnostic moved to the
                // device-side trace and no longer needed a second forward of its
                // own -- the recovery forward went with it, leaving the
                // `again`/`still` skeleton behind.
                // THE RETRY MUST NOT MUTATE DeepCache STATE.
                //
                // SDXLUNetImpl::forward does `cache->step_idx += 1` for EVERY
                // call, and on a full step also `cache->cached_feature =
                // h.detach().clone()`. `deepcache` is one object for the whole
                // pass, so a retry forward -- an EXTRA call for one logical step
                // -- silently perturbs both:
                //
                //   * step_idx drifts by one per retry, and full_step is decided
                //     by `step_idx % interval`, so the user's requested cache
                //     cadence shifts for every remaining step of the pass;
                //   * worse, a retry that is itself NaN and lands on what the
                //     drifted counter now calls a full step STORES that NaN as
                //     cached_feature, and every later cached step starts from
                //     it. One bad step becomes a bad image.
                //
                // Inert at the default cache_interval <= 1 (cache_on is false,
                // so cached_feature is never read or written and the step_idx
                // drift has no consumer), which is why the churn set cannot see
                // it -- but DeepCache is a real opt-in and this is a corruption
                // path when it is on.
                //
                // Snapshot and restore rather than passing nullptr: the retry
                // must reproduce the SAME computation the failing forward did,
                // which means seeing the same cache state, not a disabled cache.
                const int  saved_step_idx = deepcache.step_idx;
                const auto saved_feature  = deepcache.cached_feature;
                try {
                    again = unet->forward(x_batched, t_batched, context_batch,
                                          added_cond_batch, /*cache=*/&deepcache);
                } catch (const std::exception& e) {
                    spdlog::error("[nan-retry] retry forward threw: {}", e.what());
                } catch (...) {
                    spdlog::error("[nan-retry] retry forward threw");
                }
                deepcache.step_idx       = saved_step_idx;
                deepcache.cached_feature = saved_feature;

                bool still = true;   // ArmGuard clears `armed` on every path

                try { still = again.isnan().any().item<bool>(); } catch (...) {}
                // MODEL AND PASS, because four lanes interleave in this log and
                // without them a retry line cannot be correlated with the load,
                // evict or pipeline-shed that preceded it.
                //
                // The "every failure is step 0" that used to be written here was
                // an ARTEFACT: this line prints nanp_forwards, which was never
                // incremented, so it read 0 on every event for the life of the
                // branch. With the counter fixed the real steps are 0, 3, 9 --
                // ordinary mid-denoise forwards. `pass` is likewise just
                // `sigma > 8.0`, not the real pass; it restates the sigma
                // already on this line and is not independent evidence.
                spdlog::error("[nan-retry] dev={} model='{}' pass={} step {} "
                              "sigma={:.4g}: fp8 UNet forward returned NaN "
                              "(peers-in-module={}); retry {}/{} {}.",
                              device.index(), req.model,
                              sigma > 8.0 ? "base" : "hires/late",
                              nanp_forwards, sigma,
                              fwd_mark.peers, attempt, kNanRetries,
                              still ? "ALSO NaN" : "recovered");
                // IS CALIBRATION IN PLAY AT STEP 0?
                //
                // Every failure so far is the first forward after the UNet
                // handle is acquired, in both the base and the hires pass. The
                // fp8 layers are either frozen (host scale, one fused quantise)
                // or calibrating (per-call dynamic scale) and the two take
                // different code paths, so which one is live at the moment of
                // failure decides where to look next. Counted only on a
                // failure, so it costs nothing in steady state.
                if (attempt == 1) {
                    int frozen = 0, calibrating = 0, dyn = 0;
                    float mn = std::numeric_limits<float>::infinity(), mx = 0.0f;
                    for (auto& m : unet->named_modules()) {
                        auto* l = dynamic_cast<foxburrow::nn::LinearImpl*>(m.value().get());
                        if (l == nullptr || !l->is_fp8()) continue;
                        if (l->fp8_calibrating()) { ++calibrating; continue; }
                        const float sc = l->fp8_act_scale();
                        if (sc <= 0.0f) { ++dyn; continue; }
                        ++frozen; mn = std::min(mn, sc); mx = std::max(mx, sc);
                    }
                    spdlog::error("[nan-retry] what every lane on this card was "
                              "doing: {}",
                              fb::lane_activity_snapshot(device.index()));
                spdlog::error("[nan-retry] fp8 layer state at the failing step: "
                                  "{} frozen (scale {:.4g}..{:.4g}), {} still "
                                  "CALIBRATING, {} dynamic/unset.",
                                  frozen, mn, mx, calibrating, dyn);

                    // ARE THE WEIGHTS THEMSELVES BAD? This splits the remaining
                    // hypotheses in half and has never been measured AT THE
                    // MOMENT OF FAILURE -- the earlier "all 1050 params and
                    // 1260 buffers are clean" sweep ran after recovery, by
                    // which time a torn write has landed and reads clean.
                    //
                    // NaN in weight_fp8 / weight_scale => torn or unwritten
                    //     weights: a load, refill or stream-ordering race, and
                    //     the hunt stays on the cross-lane protocol.
                    // Weights CLEAN while the output is NaN => the weights were
                    //     never the problem, no fence will fix it, and the
                    //     activation path and inputs are where to look.
                    //
                    // One host sync over ~630 small tensors, on a path that has
                    // already failed. Nothing runs in steady state.
                    int w_nan = 0, s_nan = 0, checked = 0;
                    std::string first_bad;
                    for (auto& m : unet->named_modules()) {
                        auto* l = dynamic_cast<foxburrow::nn::LinearImpl*>(m.value().get());
                        if (l == nullptr || !l->is_fp8()) continue;
                        ++checked;
                        const auto bad = [](const at::Tensor& t) {
                            if (!t.defined() || t.numel() == 0) return false;
                            // fp8 has no isnan kernel; widen to float first.
                            return at::any(at::isnan(t.to(at::kFloat))).item<bool>();
                        };
                        const bool bw = bad(l->weight_fp8);
                        const bool bs = bad(l->weight_scale);
                        if (bw) ++w_nan;
                        if (bs) ++s_nan;
                        if ((bw || bs) && first_bad.empty()) first_bad = m.key();
                    }
                    // AND THE UNPROMOTED WEIGHTS, which this scan never looked
                    // at. "630 fp8 layers clean" says nothing about the convs,
                    // ResBlocks and norms -- and the birthplace trace now shows
                    // the NaN ARRIVES at the first fp8 linear, so upstream is
                    // exactly where it comes from. Walks every parameter and
                    // buffer, promoted or not.
                    {
                        int p_bad = 0, b_bad = 0, p_n = 0, b_n = 0;
                        std::string first_p;
                        const auto bad_t = [](const at::Tensor& t) {
                            if (!t.defined() || t.numel() == 0 || !t.is_cuda()) return false;
                            try { return at::any(at::isnan(t.to(at::kFloat))).item<bool>(); }
                            catch (...) { return false; }
                        };
                        for (const auto& kv : unet->named_parameters(true)) {
                            ++p_n;
                            if (bad_t(kv.value())) {
                                ++p_bad;
                                if (first_p.empty()) first_p = kv.key();
                            }
                        }
                        for (const auto& kv : unet->named_buffers(true)) {
                            ++b_n;
                            if (bad_t(kv.value())) {
                                ++b_bad;
                                if (first_p.empty()) first_p = kv.key() + " (buffer)";
                            }
                        }
                        spdlog::error("[nan-retry] FULL MODULE SCAN: {} params, {} buffers "
                                      "— NaN in {} params, {} buffers{}. {}",
                                      p_n, b_n, p_bad, b_bad,
                                      first_p.empty() ? std::string()
                                                      : (" first='" + first_p + "'"),
                                      (p_bad || b_bad)
                                        ? "UNPROMOTED WEIGHTS ARE CORRUPT — the module "
                                          "itself is damaged, not just the fp8 path."
                                        : "every weight in the module is finite — the NaN "
                                          "is produced by ARITHMETIC upstream, not by a "
                                          "corrupt weight.");
                    }

                    spdlog::error("[nan-retry] WEIGHT SCAN: {} fp8 layers — "
                                  "weight_fp8 NaN in {}, weight_scale NaN in {}"
                                  "{}. {}",
                                  checked, w_nan, s_nan,
                                  first_bad.empty() ? std::string()
                                                    : (" first='" + first_bad + "'"),
                                  (w_nan || s_nan)
                                      ? "TORN WEIGHTS — the race is real."
                                      : "WEIGHTS CLEAN — NOT a torn weight read; "
                                        "look at activations/inputs.");

                    // THE INPUTS. The retry re-runs forward() with these exact
                    // tensors, so if any of them were NaN every retry would be
                    // NaN too -- they recover, so this should come back clean.
                    // Measured rather than assumed, because the last three
                    // hypotheses died on things that "obviously" held.
                    const auto nan_in = [](const at::Tensor& t) -> int {
                        if (!t.defined() || t.numel() == 0) return -1;
                        try { return at::any(at::isnan(t.to(at::kFloat))).item<bool>() ? 1 : 0; }
                        catch (...) { return -1; }
                    };
                    {
                        auto& tr2 = foxburrow::fp8::nan_trace();
                        // ONLY WHEN THIS FORWARD IS AN ORIGIN. If the latent
                        // arrived NaN (birthplace == the incoming latent, slot
                        // -10000) then every attention layer downstream is NaN
                        // too, the counters accumulate across all ~70 of them,
                        // and q=314572800 says nothing except "the flood was
                        // wide". 20 of 21 firings were that. Reporting it as
                        // "q/k/v ARRIVED bad — the GEMMs feeding it are the
                        // origin" was actively misleading: the GEMMs were fed a
                        // poisoned latent, they did not originate anything.
                        int bp = std::numeric_limits<int>::max();
                        if (tr2.first_bad_dev.defined()) {
                            try { bp = tr2.first_bad_dev.item<int>(); } catch (...) {}
                        }
                        const bool latent_already_bad = (bp <= -10000);
                        if (latent_already_bad) {
                            spdlog::error("[nan-retry] ATTENTION SCAN: skipped — the latent "
                                          "arrived NaN, so every attention layer in this "
                                          "forward is downstream of it. This forward is "
                                          "AFTERMATH, not an origin.");
                        } else if (tr2.attn_bad_dev.defined()) {
                            // PER-OP CENSUS, origin forwards only. The first slot
                            // with a non-zero count is the op that produced it.
                            static const char* kOps[10] = {
                                "block input", "norm1", "attn1 output", "residual 1",
                                "norm2", "attn2 output", "residual 2", "norm3",
                                "ff (GEGLU) output", "residual 3"};
                            if (tr2.block_op_dev.defined()) {
                                int o[10] = {0};
                                try {
                                    auto c = tr2.block_op_dev.to(at::kCPU);
                                    for (int i = 0; i < 10; ++i) o[i] = c[i].item<int>();
                                } catch (...) {}
                                int firstop = -1;
                                std::string all;
                                for (int i = 0; i < 10; ++i) {
                                    if (o[i] > 0 && firstop < 0) firstop = i;
                                    if (o[i] > 0) all += fmt::format(" {}={}", kOps[i], o[i]);
                                }
                                (void)firstop; (void)all;
                                // ORDERED answer. The counts above are per-slot
                                // totals across every transformer block in the
                                // forward and cannot locate anything; this is the
                                // earliest (block, op) pair in execution order.
                                int fo = std::numeric_limits<int>::max();
                                if (tr2.first_op_dev.defined()) {
                                    try { fo = tr2.first_op_dev.item<int>(); } catch (...) {}
                                }
                                if (fo >= 0 && fo < 16 * 4096) {
                                    const int blk = fo / 16, opi = fo % 16;
                                    spdlog::error("[nan-retry] BLOCK-OP CENSUS: earliest "
                                                  "non-finite is transformer block #{} at "
                                                  "'{}'. {}",
                                                  blk, kOps[opi < 10 ? opi : 0],
                                                  opi == 0
                                                    ? "The block was HANDED a bad input — the "
                                                      "NaN is born outside "
                                                      "BasicTransformerBlock::forward."
                                                    : "That op is the arithmetic that "
                                                      "produces it.");
                                } else {
                                    spdlog::error("[nan-retry] BLOCK-OP CENSUS: no intermediate "
                                                  "inside any transformer block went "
                                                  "non-finite.");
                                }
                            }
                            int a[4] = {0,0,0,0};
                            try {
                                auto c = tr2.attn_bad_dev.to(at::kCPU);
                                for (int i = 0; i < 4; ++i) a[i] = c[i].item<int>();
                            } catch (...) {}
                            if (tr2.attn_mag_dev.defined()) {
                                float m[4] = {0,0,0,0};
                                try {
                                    auto c = tr2.attn_mag_dev.to(at::kCPU);
                                    for (int i = 0; i < 4; ++i) {
                                        const int bits = c[i].item<int>();
                                        std::memcpy(&m[i], &bits, sizeof(float));
                                    }
                                } catch (...) {}
                                // REPORT THE NUMBER, NOT A VERDICT.
                                //
                                // This line used to end with "INPUTS ARE ENORMOUS —
                                // this is an fp16 magnitude problem and scaling is
                                // the fix" whenever any operand exceeded 1e4, and
                                // that sentence cost a whole debugging cycle. The
                                // probe measures the largest FINITE |x|, which is
                                // precisely the statistic that EXCLUDES inf -- so a
                                // tensor already full of inf reports its biggest
                                // surviving element, a value necessarily just under
                                // 65504, and the verdict then reads that artifact
                                // back as "enormous but finite inputs". Two firings
                                // said 5.728e4 and 6.547e4: 87% and 99.9% of the
                                // fp16 ceiling, which is what "the infs are hidden
                                // from you" looks like, not what a magnitude problem
                                // looks like. It is the same mistake as
                                // scale_from_amax_kernel clamping away the inf it
                                // existed to find.
                                //
                                // Cross-read it against ATTENTION SCAN's non-finite
                                // counts on the next line, and draw the conclusion
                                // there. A near-65504 reading here means "look at
                                // the counts", never "scale the inputs".
                                spdlog::error("[nan-retry] ATTENTION MAGNITUDES (largest "
                                              "FINITE |x|, inf/NaN EXCLUDED — read with the "
                                              "ATTENTION SCAN counts below, and note a value "
                                              "just under the 65504 fp16 ceiling is the "
                                              "signature of hidden infs, not of large "
                                              "inputs): |q|={:.4g} |k|={:.4g} |v|={:.4g} "
                                              "|out|={:.4g}",
                                              m[0], m[1], m[2], m[3]);
                            }
                            spdlog::error("[nan-retry] ATTENTION SCAN: non-finite elements — "
                                          "q={} k={} v={} SDPA-out={}. {}",
                                          a[0], a[1], a[2], a[3],
                                          (a[0] || a[1] || a[2])
                                            ? "q/k/v ARRIVED bad — the attention product is "
                                              "not the origin, the GEMMs feeding it are."
                                            : (a[3] ? "q, k and v are all finite and the SDPA "
                                                      "OUTPUT is not — flash attention "
                                                      "produced this."
                                                    : "attention is entirely clean this "
                                                      "forward; the NaN is elsewhere."));
                        }
                    }
                    spdlog::error("[nan-retry] INPUT SCAN: x={} t={} context={} "
                                  "added_cond={} (1=has NaN, 0=clean, -1=absent)",
                                  nan_in(x_batched), nan_in(t_batched),
                                  nan_in(context_batch), nan_in(added_cond_batch));

                    // THE ONE THAT A POST-HOC SCAN CANNOT ANSWER: did the input
                    // memory CHANGE while the forward was reading it? Compare
                    // the reduction taken before the forward with the same
                    // reduction now. Equal => the inputs were stable and the
                    // corruption is genuinely inside the network. DIFFERENT =>
                    // an upstream producer was still writing into them, the
                    // forward read torn data, and the retry recovered simply
                    // because by then the write had landed.
                    if (watch_inputs && pre_x.defined()) {
                        const auto cmp = [](const at::Tensor& before, const at::Tensor& t) {
                            if (!before.defined() || !t.defined() || !t.numel()) return -1;
                            try {
                                const double a = before.item<double>();
                                const double b = t.to(at::kFloat).abs().sum().item<double>();
                                if (!std::isfinite(a) || !std::isfinite(b)) return 2;
                                return (a == b) ? 0 : 1;
                            } catch (...) { return -1; }
                        };
                        const int dx = cmp(pre_x,   x_batched);
                        const int dc = cmp(pre_ctx, context_batch);
                        const int da = cmp(pre_add, added_cond_batch);
                        spdlog::error("[nan-retry] INPUT MUTATION CHECK: x={} context={} "
                                      "added_cond={} (0=unchanged, 1=CHANGED UNDER THE "
                                      "FORWARD, 2=non-finite, -1=n/a). {}",
                                      dx, dc, da,
                                      (dx == 2 || dc == 2 || da == 2)
                                        ? "ALREADY NON-FINITE AT FORWARD START — the sum "
                                          "of a NaN-bearing tensor is NaN, so code 2 means "
                                          "the input was bad BEFORE this forward ran. This "
                                          "was previously reported as 'stable', which hid "
                                          "exactly the case the check exists to find."
                                        : (dx == 1 || dc == 1 || da == 1)
                                          ? "TORN INPUT — an upstream producer was still "
                                            "writing; this is a stage-handoff ordering hole."
                                          : "inputs were stable and finite across the forward.");
                    }

                    // THE PER-LANE CACHED DEVICE SCALE. This is the direct test
                    // for the staleness the stage epoch was added to prevent:
                    // read the device value back and compare it against the
                    // value we recorded writing. A mismatch means the bytes
                    // were reissued under a live handle and the epoch guard is
                    // not covering every path.
                    const std::uint32_t li = fb::current_lane();
                    int intact = 0, stale = 0, absent = 0;
                    float bad_dev = 0.0f, bad_want = 0.0f;
                    std::string bad_layer;
                    for (auto& m : unet->named_modules()) {
                        auto* l = dynamic_cast<foxburrow::nn::LinearImpl*>(m.value().get());
                        if (l == nullptr || !l->is_fp8()) continue;
                        switch (l->fp8_dev_scale_intact(li)) {
                            case 1: ++intact; break;
                            case 0:
                                ++stale;
                                if (bad_layer.empty()) {
                                    bad_layer = m.key();
                                    bad_dev   = l->fp8_dev_scale_value(li);
                                    bad_want  = l->fp8_act_scale();
                                }
                                break;
                            default: ++absent; break;
                        }
                    }
                    // DID THE UNet SLOT MOVE UNDER US, AND WAS IT PINNED?
                    //
                    // GUARDED ON THE DEVICE ONLY. This used to also require
                    // `unet_tok != kNoTenant`, which is the SAME expression, on
                    // the same const operands, that sets pre_unet_valid at the
                    // capture site -- so the "pre-state UNREAD" branch below
                    // could never be reached, and worse, the one case this whole
                    // probe exists to catch (token kNoTenant at the forward, i.e.
                    // nothing pinned) printed NO UNet SLOT LINE AT ALL. Silence
                    // read as "not applicable" when it meant "the thing you are
                    // looking for". Report on device alone and let the
                    // pre_unet_valid branch say what it knows.
                    if (device.index() >= 0) {
                        auto& res = foxburrow::residency_of(device.index());
                        const auto now_gen = res.tenant_generation(unet_tok);
                        const bool now_pin = res.is_pinned(unet_tok);
                        // VALIDITY IS ITS OWN FLAG. `pre_unet_gen != 0` was the
                        // old test, and generation 0 is a real generation, so
                        // the first refill of a slot -- 0 -> 1 -- reported as
                        // "same generation".
                        const bool moved = pre_unet_valid && now_gen != pre_unet_gen;
                        if (!pre_unet_valid) {
                            spdlog::error("[nan-retry] UNet SLOT: pre-state UNREAD "
                                          "(token was kNoTenant at the forward); now "
                                          "generation {}, pinned {}. Cannot say whether "
                                          "the slot moved.",
                                          now_gen, now_pin ? "yes" : "NO");
                        } else {
                            spdlog::error("[nan-retry] UNet SLOT: generation {} -> {}, pinned "
                                          "{} -> {}. {}",
                                          pre_unet_gen, now_gen,
                                          pre_unet_pinned ? "yes" : "NO",
                                          now_pin ? "yes" : "NO",
                                          moved
                                            ? "REFILLED UNDER THE FORWARD — the weights that "
                                              "were scanned 'clean' may be another model's."
                                            : (pre_unet_pinned
                                                 ? "same generation, and it was pinned."
                                                 : "same generation, but the slot was NOT "
                                                   "PINNED during the forward — nothing was "
                                                   "stopping a peer refilling it."));
                        }
                    }

                    // EVERY LANE'S GEMM IDENTITY, side by side. A shared stream
                    // or a shared cuBLASLt handle between two live lanes means
                    // a shared workspace, which is one GEMM writing scratch
                    // another is reading.
                    {
                        const int dv = device.index();
                        std::string rows;
                        int collisions = 0;
                        if (dv >= 0 && dv < kMaxDevs) {
                            for (std::uint32_t a = 0; a < fb::kMaxLanes; ++a) {
                                const auto& L = g_lane_gemm_state[dv][a];
                                if (!L.live) continue;
                                rows += fmt::format(" lane{}[stream={} lt={} ws={}]",
                                                    a, L.stream, L.lt, L.ws);
                                for (std::uint32_t b = a + 1; b < fb::kMaxLanes; ++b) {
                                    const auto& M = g_lane_gemm_state[dv][b];
                                    if (!M.live) continue;
                                    if ((L.stream && L.stream == M.stream)
                                        || (L.lt && L.lt == M.lt)
                                        || (L.ws && L.ws == M.ws)) {
                                        ++collisions;
                                        spdlog::error("[nan-retry] GEMM STATE COLLISION: "
                                                      "lane{} and lane{} share{}{}{}",
                                                      a, b,
                                                      L.stream == M.stream ? " STREAM" : "",
                                                      L.lt     == M.lt     ? " LT-HANDLE" : "",
                                                      L.ws     == M.ws     ? " WORKSPACE" : "");
                                    }
                                }
                            }
                        }
                        spdlog::error("[nan-retry] GEMM STATE dev={}:{} — {}",
                                      dv, rows.empty() ? " (none recorded)" : rows,
                                      collisions ? "COLLISION ABOVE — shared cuBLASLt "
                                                   "scratch between live lanes."
                                                 : "all live lanes distinct.");
                    }

                    spdlog::error("[nan-retry] DEVICE SCALE SCAN lane={}: {} intact, "
                                  "{} STALE, {} not cached.{} {}",
                                  li, intact, stale, absent,
                                  bad_layer.empty()
                                      ? std::string()
                                      : fmt::format(" first='{}' device={} host={}",
                                                    bad_layer, bad_dev, bad_want),
                                  stale ? "STALE DEVICE SCALE — the cached scalar "
                                          "was reissued under a live handle."
                                        : "this covers the FROZEN per-lane cache "
                                          "only; on the calibrating path the scale "
                                          "comes from quantize_dynamic's ring — see "
                                          "GEMM SCALE SCAN.");
                }
                // THE SCALES AS THE GEMM ACTUALLY SAW THEM.
                //
                // The line above inspects x_scale_dev_lane_, the FROZEN path's
                // cache. Every failure has reported "630 still CALIBRATING",
                // i.e. the path that does NOT use it — so "scales intact" has
                // been answering a question nobody asked, while reading as though
                // it cleared the scales generally. These two counters are taken
                // at the GEMM itself, on whichever scale it really used.
                {
                    auto& tr3 = foxburrow::fp8::nan_trace();
                    if (tr3.scale_bad_dev.defined()) {
                        int xs = -1, ws = -1;
                        try {
                            auto c = tr3.scale_bad_dev.to(at::kCPU);
                            xs = c[0].item<int>();
                            ws = c[1].item<int>();
                        } catch (...) {}
                        spdlog::error("[nan-retry] GEMM SCALE SCAN: non-finite "
                                      "x_scale={} weight_scale={} across every promoted "
                                      "GEMM this forward. {}",
                                      xs, ws,
                                      (xs > 0 || ws > 0)
                                        ? "A SCALE WENT NON-FINITE — the GEMM was handed "
                                          "a bad multiplier, which is why clean input and "
                                          "clean weights still produced NaN."
                                        : "both scales finite everywhere — the corruption "
                                          "is not the scale operand.");
                    }
                }
                if (again.defined()) model_out = again;
                if (!still) break;
            }
        }
        // COUNT THE FORWARD. This was never incremented -- declared at the top
        // of the sampler and read in six places, none of which advanced it.
        // Everything gated on it was therefore wrong in the same direction:
        //
        //   watch_inputs == (nanp_forwards == 0)  was ALWAYS true, so the input
        //       snapshot ran three reductions on EVERY forward instead of the
        //       first of a segment, which is what its comment and its commit
        //       message both claim. Real per-forward allocation and kernel
        //       overhead, and a confound in every timing this branch measured.
        //   the `== 0` latch overwrote nanp_ctx / nanp_first / nanp_absmax_first
        //       on every forward instead of capturing the first.
        //   the `== 9` mid-run sample could never fire at all.
        //
        // Found by audit, not by reading my own comment back.
        ++nanp_forwards;
        auto chunks = model_out.chunk(2, /*dim=*/0);
        auto out_uncond = chunks[0];
        auto out_cond   = chunks[1];
        auto out_cfg = out_uncond + req.cfg_scale * (out_cond - out_uncond);
        auto out = out_cfg.to(x_in.dtype());
        return apply_inpaint_blend(calc_denoised(out), sigma);
    };

    // Diagnostics: initial noise + context stats. Skipped in resume mode
    // since x is intentionally empty there (no base sample to seed).
    if (!resume_mode) {
        auto x_f = x.to(torch::kFloat32);
        spdlog::info("init x: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     x_f.mean().item<float>(), x_f.std().item<float>(),
                     x_f.min().item<float>(), x_f.max().item<float>());
        auto ctx_f = context_batch.to(torch::kFloat32);
        spdlog::info("context: shape {}x{}x{} mean={:.4f} std={:.4f}",
                     ctx_f.size(0), ctx_f.size(1), ctx_f.size(2),
                     ctx_f.mean().item<float>(), ctx_f.std().item<float>());
    }

    // Regional state for attention mode only. Latent mode doesn't touch
    // the cross-attention hook — it composites at the denoise-output level
    // inside the lambda above using `latent_masks`.
    RegionalAttnState rstate;
    if (regional_attn) {
        rstate.active        = true;
        rstate.region_embeds = region_embeds_stack;
        if (uncond_region_embeds_stack.defined()) {
            rstate.uncond_region_embeds = uncond_region_embeds_stack;
        } else {
            rstate.uncond_text_embeds = neg.sequence.to(dtype);
        }
        if (base_embeds_stack.defined()) {
            rstate.base_embeds = base_embeds_stack;
            rstate.base_ratio  = req.regional_base_ratio > 0.0f
                               ? req.regional_base_ratio : 0.2f;
        }
        rstate.region_masks = build_region_masks(
            rp_parsed.regions, H_latent, W_latent, device, dtype);
        spdlog::info("regional/attn: state ready — region_embeds={}x{}x{}, "
                     "masks={}x{}x{}x{}, uncond={}",
                     rstate.region_embeds.size(0), rstate.region_embeds.size(1),
                     rstate.region_embeds.size(2),
                     rstate.region_masks.size(0), rstate.region_masks.size(1),
                     rstate.region_masks.size(2), rstate.region_masks.size(3),
                     rstate.uncond_region_embeds.defined() ? "per-region" : "shared");
    }

    // ---------- Sampling loop ----------
    // Tell the bot we're entering the base SDXL UNet pass on this device.
    // We emit stable lowercase IDs ("generating", "upscaling", …) rather
    // than display strings — the bot looks up "Queue.Stage.<Id>" against
    // its localized resx, so this label translates per-user. The
    // dispatcher's installed hook translates the device to a worker_index
    // and emits a single job_event.
    torch::Tensor x_final;
    if (!resume_mode) {
        RegionalScope rscope(regional_attn ? &rstate : nullptr);
        // Ancestral samplers (euler_a, dpmpp_*_sde, dpmpp_2s_a) inject noise
        // each step via this generator. It MUST be the per-call `gen` — not
        // the process-global RNG — or the injected noise is corrupted by any
        // other RNG-consuming op on the device (the other GpuRunner thread,
        // the img2img/hires VAE-encode, a concurrent job), which surfaces as
        // structured streak artifacts in the decoded image. (Regression fix:
        // the per-call generator existed for the init noise but was never
        // threaded into the sampler.)
        x_final = sample(sampler_choice, x, sigmas, denoise,
                         /*generator=*/&gen,
                         /*eta=*/1.0, /*s_noise=*/1.0);
    }
    // In resume mode x_final stays empty; the hires-fix block populates img01
    // directly from resume_base_image and never reads x_final.

    if (!resume_mode) {
        auto xf = x_final.to(torch::kFloat32);
        const float xf_mean = xf.mean().item<float>();
        spdlog::info("x_final: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     xf_mean, xf.std().item<float>(),
                     xf.min().item<float>(), xf.max().item<float>());
        if (std::isnan(xf_mean)) {
            const auto say = [](const at::Tensor& t) -> const char* {
                if (!t.defined()) return "n/a";
                try { return t.item<bool>() ? "NaN" : "clean"; } catch (...) { return "?"; }
            };
            spdlog::error("[nan-provenance] sampler produced NaN after {} forwards — "
                          "conditioning={} first-forward={} last-forward={}. "
                          "conditioning NaN => text encoder side; first-forward NaN "
                          "=> the UNet was already bad when sampling began; "
                          "clean-first + NaN-last => it went wrong MID-RUN.",
                          nanp_forwards, say(nanp_ctx), say(nanp_first), say(nanp_last));
            const auto mag = [](const at::Tensor& t) -> double {
                if (!t.defined()) return -1.0;
                try { return t.item<double>(); } catch (...) { return -2.0; }
            };
            // ARE THE WEIGHTS THEMSELVES NaN?
            //
            // This is the question that separates the last two candidates. If a
            // parameter or buffer of the UNet reads NaN after the sample, the
            // weights were overwritten while it ran -- and the generation
            // detector in TenancyPins cannot see that for a BAND-BACKED tenant,
            // because tenant_generation() is 0 there and its check is guarded on
            // `before != 0 && now != 0`. With eight checkpoints against a
            // 12800 MiB weights band most UNets are band-backed, so that
            // detector is blind to exactly the common case.
            //
            // Clean weights instead point at the activation/scratch memory,
            // which is a different owner and a different fix.
            {
                // BUFFERS TOO — and they are the ones that matter.
                //
                // A promoted Linear EMPTIES its `weight` parameter and holds the
                // real data in registered BUFFERS: weight_fp8 and weight_scale.
                // Scanning named_parameters alone therefore checked the conv and
                // bias tensors and never looked at a single fp8 weight or scale,
                // which is precisely the set under suspicion. A huge
                // weight_scale is also a direct route to an fp16 overflow in the
                // reconstructed GEMM output.
                int scanned = 0, bad = 0;
                double worst_scale = 0.0;
                std::string first_bad;
                for (auto& kv : unet->named_buffers(/*recurse=*/true)) {
                    if (scanned >= 96) break;
                    const auto& t = kv.value();
                    if (!t.defined() || t.numel() == 0) continue;
                    if (!at::isFloatingType(t.scalar_type())) continue;
                    ++scanned;
                    auto f32 = t.to(torch::kFloat32);
                    if (f32.isnan().any().item<bool>() || f32.isinf().any().item<bool>()) {
                        ++bad;
                        if (first_bad.empty()) first_bad = kv.key();
                    }
                    if (kv.key().size() >= 12 &&
                        kv.key().compare(kv.key().size() - 12, 12, "weight_scale") == 0)
                        worst_scale = std::max(worst_scale,
                                               f32.abs().max().item<double>());
                }
                spdlog::error("[nan-provenance] UNet BUFFERS: {}/{} non-finite{}; "
                              "largest weight_scale={:.4g}",
                              bad, scanned,
                              first_bad.empty() ? std::string()
                                                : (" (first: " + first_bad + ")"),
                              worst_scale);
                scanned = 0; bad = 0; first_bad.clear();
                for (auto& kv : unet->named_parameters(/*recurse=*/true)) {
                    if (scanned >= 64) break;
                    const auto& t = kv.value();
                    if (!t.defined() || t.numel() == 0) continue;
                    if (!at::isFloatingType(t.scalar_type())) continue;
                    // fp8 has no isnan kernel; compare through fp32.
                    ++scanned;
                    if (t.to(torch::kFloat32).isnan().any().item<bool>()) {
                        ++bad;
                        if (first_bad.empty()) first_bad = kv.key();
                    }
                }
                spdlog::error("[nan-provenance] UNet weights: {}/{} sampled tensors "
                              "contain NaN{}. NaN weights => overwritten mid-sample; "
                              "clean weights => the activation/scratch side.",
                              bad, scanned,
                              first_bad.empty() ? std::string()
                                                : (" (first: " + first_bad + ")"));
            }
            {
                std::string traj;
                for (std::size_t i = 0; i < nanp_traj.size(); ++i) {
                    double v = -1.0;
                    try { v = nanp_traj[i].item<double>(); } catch (...) {}
                    char buf[32];
                    std::snprintf(buf, sizeof buf, "%s%.3g",
                                  i ? "," : "", v);
                    traj += buf;
                }
                spdlog::error("[nan-provenance] |out|max per step: {}", traj);
            }
            {
                std::string traj;
                for (std::size_t i = 0; i < nanp_traj_in.size(); ++i) {
                    double v = -1.0;
                    try { v = nanp_traj_in[i].item<double>(); } catch (...) {}
                    char buf[48];
                    std::snprintf(buf, sizeof buf, "%s%.3g@s%.3g",
                                  i ? "," : "", v,
                                  i < nanp_sigmas.size() ? nanp_sigmas[i] : -1.0);
                    traj += buf;
                }
                spdlog::error("[nan-provenance] |x_in|max@sigma per step: {} — "
                              "a NaN here BEFORE the NaN in |out| means the "
                              "scheduler update wrote it, not the UNet.", traj);
            }
            spdlog::error("[nan-provenance] |out|max first={:.4g} mid(step10)={:.4g} "
                          "last={:.4g} — a growing sequence is numeric DIVERGENCE; "
                          "normal then NaN is a weight OVERWRITE mid-sample.",
                          mag(nanp_absmax_first), mag(nanp_absmax_mid),
                          mag(nanp_absmax_last));
        }
    }

    // ---------- Optional hires-fix pass (latent or ESRGAN upscale + img2img refine) ----------
    int out_width  = req.width;
    int out_height = req.height;
    if (req.hires_upscale > 1.001f) {
        // Multiple of 64 (NOT 8): the SDXL UNet's 3× latent downsample needs
        // the latent (image/8) divisible by 8, else the upsample skip-cat
        // size-mismatches (168 vs 167) and crashes. See the matching note in
        // stage_decomposers.cpp.
        const int hr_width  = static_cast<int>(std::round(req.width  * req.hires_upscale / 64.0)) * 64;
        const int hr_height = static_cast<int>(std::round(req.height * req.hires_upscale / 64.0)) * 64;
        const int64_t H_lat_hr = hr_height / 8;
        const int64_t W_lat_hr = hr_width  / 8;
        const int hr_steps = (req.hires_steps > 0) ? req.hires_steps : req.steps;
        const float hr_denoise = std::clamp(req.hires_denoise, 0.0f, 1.0f);
        const bool use_esrgan = !req.hires_upscaler.empty() && req.hires_upscaler != "latent";
        spdlog::info("hires-fix: {}x{} -> {}x{} ({}x), steps={} denoise={:.2f} upscaler={}",
                     req.width, req.height, hr_width, hr_height,
                     req.hires_upscale, hr_steps, hr_denoise,
                     use_esrgan ? req.hires_upscaler : "latent");

        torch::Tensor x_hr;

        // Phase-split resume: if SdxlVaeEncodeHiresStage already
        // produced x_hr on a (possibly different) GPU, skip the entire
        // VAE-decode-base + ESRGAN + bicubic + VAE-encode block and
        // hydrate x_hr from the CPU tensor. Validates dimensions to
        // catch a mismatched hires_upscale.
        if (hires_resume && hires_resume->valid()) {
            if (hires_resume->hr_width != hr_width
             || hires_resume->hr_height != hr_height) {
                throw std::invalid_argument(
                    std::string("sdxl hires resume: latent dims ")
                    + std::to_string(hires_resume->hr_width) + "x"
                    + std::to_string(hires_resume->hr_height)
                    + " do not match request hr "
                    + std::to_string(hr_width) + "x"
                    + std::to_string(hr_height));
            }
            x_hr = hires_resume->x_hr_cpu.to(device, dtype);
            spdlog::info("sdxl hires-resume: using upstream x_hr "
                         "[{},{},{},{}] from CPU",
                         x_hr.size(0), x_hr.size(1), x_hr.size(2), x_hr.size(3));
        } else if (use_esrgan) {
            // Pixel path: VAE decode → ESRGAN upscale → resize → VAE encode.
            //
            // Decide WHERE each stage runs BEFORE deciding what to evict.
            // Historically we computed worst_stage as if ESRGAN+encode ran
            // locally, then evicted UNet when that exceeded the budget —
            // costing a ~5 s UNet reload after the aux path completed,
            // even though the aux ran on a different card and never
            // touched local VRAM. Now: probe the upscaler placer up
            // front. If the placer would pick an aux device, exclude
            // those stages from the worst-case local budget.
            constexpr std::size_t kEsrganPredictedBytes = 1500ULL * 1024 * 1024;
            std::optional<torch::Device> aux_dev;
            // In 3-stage resume mode the prior `hires_pre` stage already
            // ran ESRGAN — don't probe the aux finder here, that would
            // trigger a wasted placement decision (with potential eviction
            // side effects) for work we're not doing.
            if (!resume_image_pre_upscaled) {
                if (upscaler_aux_finder_) {
                    aux_dev = upscaler_aux_finder_(req.hires_upscaler, kEsrganPredictedBytes);
                } else if (aux_finder_) {
                    aux_dev = aux_finder_(req.hires_upscaler);
                }
            }
            const bool esrgan_will_go_aux = aux_dev.has_value() && *aux_dev != device;

            // Cross-GPU placement estimates via the one cost authority's VAE
            // formula (no 1400 MiB guess). Full-frame decode at the base res;
            // encode at the budget tile.
            const std::size_t base_decode_act =
                cost_formulas::sdxl_vae_decode_activation_bytes(
                    req.height / 8, req.width / 8, /*tile=*/0, /*batch=*/1, c10::kHalf);
            const int enc_tile_for_budget =
                (hr_width > 1024 || hr_height > 1024) ? 512 : std::max(hr_width, hr_height);
            const std::size_t enc_act_per_tile =
                cost_formulas::sdxl_vae_decode_activation_bytes(
                    enc_tile_for_budget / 8, enc_tile_for_budget / 8,
                    /*tile=*/0, /*batch=*/1, c10::kHalf);
            // Smallest ESRGAN tile we'd ever try: 128 (+ 20 pad) at batch=1.
            const std::size_t esrgan_min_act = estimate_rrdbnet_peak_bytes(
                /*tile_in=*/148, /*batch=*/1, /*scale=*/2);
            // Resume mode: no local base VAE decode happens (the prior stage
            // already produced the RGB image), so base_decode_act doesn't
            // count toward the keep-UNet budget. When ESRGAN goes aux, VAE
            // encode follows it there too — both stages skip local VRAM.
            //   normal + esrgan_aux       → base_decode_act
            //   normal + local            → max(base_decode_act, enc_per_tile, esrgan_min)
            //   resume + esrgan_aux       → 0 (nothing local)
            //   resume + local            → max(enc_per_tile, esrgan_min)
            //   pre_upscaled (resume)     → enc_per_tile (encode runs local,
            //                                no esrgan)
            const std::size_t worst_stage = [&]() -> std::size_t {
                if (resume_mode && resume_image_pre_upscaled) {
                    return enc_act_per_tile;
                }
                if (resume_mode) {
                    return esrgan_will_go_aux
                        ? 0
                        : std::max(enc_act_per_tile, esrgan_min_act);
                }
                return esrgan_will_go_aux
                    ? base_decode_act
                    : std::max({base_decode_act, enc_act_per_tile, esrgan_min_act});
            }();

            const std::size_t budget_if_kept =
                mgr.available_for_activations({ComponentKind::UNet, ComponentKind::VAE});
            const bool can_keep_unet = worst_stage <= budget_if_kept;
            if (can_keep_unet) {
                spdlog::info("hires-fix: keeping UNet+VAE resident "
                             "(worst stage {:.1f} MiB ≤ budget {:.1f} MiB, esrgan_aux={})",
                             worst_stage / (1024.0 * 1024.0),
                             budget_if_kept / (1024.0 * 1024.0),
                             esrgan_will_go_aux);
            } else {
                spdlog::info("hires-fix: budget tight ({:.1f} MiB needed > {:.1f} MiB free w/ UNet kept, "
                             "esrgan_aux={}) — evicting UNet for decode→upscale→encode",
                             worst_stage / (1024.0 * 1024.0),
                             budget_if_kept / (1024.0 * 1024.0),
                             esrgan_will_go_aux);
                // Drop THIS function's own stage hold first (round-6 audit):
                // when it pins the UNet row (the monolithic generate path),
                // the unload below is DECLINED by residency (pins > 0) while
                // unload_unet still zeroes tok_unet_ — a 5 GiB copy resident
                // and untracked on exactly the tight card this branch exists
                // for. release() synchronises this lane's stream before
                // unpinning, so in-flight denoise reads are safe; the LoRA
                // pin/shadow reservation it drops are re-taken by the next
                // ensure_vram_for_stage.
                vram_hold = TenancyPins{};
                mgr.unload_unet();
            }

            // 1) Get the base-resolution image. Three paths:
            //   • Normal mode: VAE-decode x_final (the base latent).
            //   • resume_mode + !pre_upscaled (2-stage graph): wrap the
            //     provided base-resolution image into a tensor.
            //   • resume_mode + pre_upscaled (3-stage graph): wrap the
            //     image (already at hires res) into a tensor; the ESRGAN
            //     and bicubic-to-target steps below will be skipped.
            const std::set<ComponentKind> keep_decode = can_keep_unet
                ? std::set<ComponentKind>{ComponentKind::UNet, ComponentKind::VAE}
                : std::set<ComponentKind>{ComponentKind::VAE};
            torch::Tensor img01;
            if (resume_mode) {
                const int64_t H_in = resume_base_image->height;
                const int64_t W_in = resume_base_image->width;
                const int64_t expected_h = resume_image_pre_upscaled
                    ? hr_height : req.height;
                const int64_t expected_w = resume_image_pre_upscaled
                    ? hr_width  : req.width;
                if (H_in != expected_h || W_in != expected_w) {
                    throw std::invalid_argument(
                        std::string("resume image dimensions ")
                        + std::to_string(W_in) + "x" + std::to_string(H_in)
                        + " do not match expected "
                        + std::to_string(expected_w) + "x"
                        + std::to_string(expected_h)
                        + (resume_image_pre_upscaled ? " (hires)" : " (base)"));
                }
                auto cpu_u8 = torch::from_blob(
                    const_cast<uint8_t*>(resume_base_image->rgb.data()),
                    {H_in, W_in, 3},
                    torch::TensorOptions().dtype(torch::kUInt8)).clone();
                img01 = cpu_u8.to(device, dtype)
                              .permute({2, 0, 1})
                              .unsqueeze(0)
                              .div(255.0f)
                              .clamp(0.0f, 1.0f);
            } else {
                // Decode output resolution = latent extent × 8 (the VAE's
                // spatial upscale), always in scope here and exactly the
                // geometry that sizes the decode's peak — a 1024² and a 2048²
                // decode differ ~4× in working set, so the shadow must bucket
                // on it.
                const std::size_t dec_px =
                    x_final.dim() >= 4
                        ? static_cast<std::size_t>(x_final.size(-1) * 8) *
                              static_cast<std::size_t>(x_final.size(-2) * 8)
                        : 0;
                vram_hold = mgr.ensure_vram_for_stage(base_decode_act,
                                                      keep_decode, dec_px);
                auto vae_dec = mgr.get_vae();
                auto z_for_dec = x_final.to(torch::kFloat32) / kSDXLScalingFactor;
                auto img = vae_dec->decode(z_for_dec);  // [1,3,H,W] in [-1,1]
                // Convert to [0,1] for ESRGAN.
                img01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
                // Drop the decoded latent so we don't carry it through ESRGAN.
                x_final = torch::Tensor();
            }

            // 2) ESRGAN upscale + bicubic-to-target. In 3-stage resume mode
            //    (resume_image_pre_upscaled=true), a prior `hires_pre` stage
            //    already produced the image at the hires target — we skip
            //    both steps and pass img01 straight to the VAE encode.
            torch::Tensor up;
            torch::Device esrgan_dev = device;
            bool          esrgan_was_remote = false;
            if (resume_image_pre_upscaled) {
                up = std::move(img01);
                img01 = torch::Tensor();
                // up is on `device` already (resume_mode img01 ran .to(device)).
            } else {
                //    aux_dev was already resolved above (BEFORE the keep-UNet
                //    eviction decision) so we pass the same answer in — calling
                //    the placer a second time would risk a different device if
                //    VRAM shifted between calls.
                auto esrgan = sdxl_esrgan_upscale(
                    mgr, img01, req.hires_upscaler,
                    req.upscale_tile_batch, aux_dev, keep_decode);
                up = std::move(esrgan.img_upscaled);
                esrgan_dev = esrgan.device;
                esrgan_was_remote = esrgan.ran_remote;
                img01 = torch::Tensor();   // free original-res image

                //    RRDBNet output is 2× or 4× the input — independent of
                //    req.hires_upscale. A1111 convention: bicubic to the
                //    requested target.
                up = sdxl_bicubic_to_target(up, hr_height, hr_width);
            }

            // 4) Encode → latent mean → scale. Tile at large resolutions —
            //    a single-shot encode of a 2048² image needs >5 GiB of fp32
            //    activations. tile_size/overlap are in LATENT units (the same
            //    contract as tiled_vae_decode): 64 latent == 512 px tiles,
            //    matching the decoder tile size for seam-free reconstruction.
            //    Encode runs wherever ESRGAN landed (coordinated placement
            //    keeps the big image off PCIe; only the latent crosses back).
            const int enc_tile = (hr_width > 1024 || hr_height > 1024) ? 64 : 0;  // latent (== 512 px tile)
            const int enc_overlap = 8;   // latent (== 64 px)
            const int enc_tile_batch =
                req.vae_enc_tile_batch > 0 ? req.vae_enc_tile_batch
                                           : std::max(1, req.vae_tile_batch);
            const torch::Device encode_dev = esrgan_was_remote ? esrgan_dev : device;
            spdlog::info("hires-fix VAE.encode: image [{}x{}], tile={}, overlap={}, "
                         "tile_batch={}, on {} (esrgan_was_remote={})",
                         hr_width, hr_height, enc_tile, enc_overlap, enc_tile_batch,
                         encode_dev.str(), esrgan_was_remote);

            auto z_scaled = sdxl_vae_encode_to_latent(
                mgr, up, encode_dev, dtype,
                enc_tile, enc_overlap, enc_tile_batch, keep_decode);
            up = torch::Tensor();   // free pre-encode image

            // Transfer latent back to local device for hires denoise (UNet
            // lives there). Latent is tiny (~few hundred KiB at hires).
            if (encode_dev != device) {
                auto t_back = std::chrono::steady_clock::now();
                // BLOCKING copy. The non_blocking form + destination-stream
                // sync assumed the D2D rides the destination's stream; ATen
                // issues it on the SOURCE's current stream, so that sync
                // ordered nothing and every later use of this latent -- the
                // stats .item() below, and the .cpu() park at the phase-split
                // exit -- raced the copy. A blocking to() synchronizes the
                // stream the copy actually used before returning. Through
                // PINNED HOST (round-6): the latent is arena-backed and the
                // fleet has no peer access, so a direct D2D fails — same
                // hop as the aux decode/upscale paths.
                z_scaled = hop_via_pinned_host(z_scaled, device);
                const auto ms_back = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_back).count();
                spdlog::info("hires-fix VAE.encode: latent xfer {} → {} in {:.1f} ms ({:.1f} KiB)",
                             encode_dev.str(), device.str(), ms_back,
                             (z_scaled.numel() * z_scaled.element_size()) / 1024.0);
            }
            x_hr = z_scaled;
            spdlog::info("hires-fix ESRGAN→VAE.encode: latent [{},{},{},{}] mean={:.4f} std={:.4f}",
                         x_hr.size(0), x_hr.size(1), x_hr.size(2), x_hr.size(3),
                         x_hr.to(torch::kFloat32).mean().item<float>(),
                         x_hr.to(torch::kFloat32).std().item<float>());
        } else {
            // Latent bilinear upscale. x_final is [1, 4, H, W] in inference dtype.
            x_hr = torch::nn::functional::interpolate(
                x_final,
                torch::nn::functional::InterpolateFuncOptions()
                    .size(std::vector<int64_t>{H_lat_hr, W_lat_hr})
                    .mode(torch::kBilinear)
                    .align_corners(false));
        }

        // Phase-split exit: SdxlVaeEncodeHiresStage wants x_hr in CPU
        // memory to hand off (via StageBus) to SdxlDenoiseStage,
        // potentially on a different GPU. Bail HERE before noise-add.
        if (split_out && split_out->skip_after_hires_encode) {
            split_out->x_hr_pre_noise = x_hr.detach().cpu();
            split_out->width  = hr_width;
            split_out->height = hr_height;
            // Release before returning. `need_base_unet` above means this phase
            // normally never loaded one — but the ESRGAN branch's own
            // keep-the-UNet budgeting can still have caused a load, and an early
            // return that leaves the manager holding the handle makes every later
            // eviction on this card DECLINE. Cheap and idempotent when nothing
            // is held.
            unet_access = LoraScope{};
            mgr.release_unet_handle();
            GeneratedImage stub;
            stub.width  = hr_width;
            stub.height = hr_height;
            return stub;
        }

        // 2) Build the hires schedule and slice off the high-sigma front for
        //    img2img. Built from the NON-zSNR schedule (and honoring the
        //    requested scheduler, like the base pass) so denoising_strength maps
        //    to the same start sigma for eps and v-pred/zSNR models. The old
        //    karras_sigmas(sigma_min, sigma_max) used the zSNR-inflated
        //    sigma_max (≈4519), putting a 0.33 hires at sigma ≈9.6 vs ≈0.32 for
        //    eps → corrupt/blurry v-pred Enhance. denoise=1 → start at idx 0
        //    (full schedule); denoise=0 → start at sigma_min. A1111: keep the tail.
        auto sigmas_hr_full =
            build_sigmas_for_sampler(sampler_choice, scheduler_choice,
                                     hr_steps, schedule_natural, device)
                .to(torch::kFloat32);
        const int total = static_cast<int>(sigmas_hr_full.size(0));
        // FORGE t_enc math, the same expression img2img uses ~800 lines up.
        //
        // This used to be `round((1 - denoise) * (total - 1))`, so the SAME
        // user-facing denoise value produced a different step count on the two
        // paths: at denoise=0.5 over 6 steps, img2img runs 4 denoise steps and
        // hires ran 3. A1111/Forge treat hires-fix AS an img2img on the upscaled
        // image and use one formula for both; the img2img site here even cites
        // it. Two spellings of one concept in one function is how they drifted.
        //
        // NOTE: this CHANGES hires output for a given hires_denoise — it now
        // means what denoising_strength means. That is the point, but it is a
        // visible change, not a refactor.
        const int hr_steps_n = total - 1;
        const int hr_t_enc   = static_cast<int>(std::min(hr_denoise, 0.999f)
                                                * static_cast<float>(hr_steps_n));
        int start_idx = std::clamp(hr_steps_n - hr_t_enc - 1, 0, total - 1);
        auto sigmas_hr = sigmas_hr_full.slice(0, start_idx, total);  // keep [start_idx, total)
        const double sigma_start = sigmas_hr[0].item<double>();
        spdlog::info("hires-fix: sigma_start={:.3f} (idx {}/{}), {} sigmas → {} denoise steps",
                     sigma_start, start_idx, total - 1,
                     sigmas_hr.size(0), sigmas_hr.size(0) - 1);

        // 2b) INPAINT + HIRES: rebuild the keep-mask and init_latent at the HIRES latent
        //     grid. Both were built ONCE at the base latent res and are captured by the
        //     denoise lambda that is reused verbatim for this pass, so without this the
        //     hires-res x_in/denoised multiply a base-res mask/init — dims differ and are
        //     not 1, so it is a non-broadcastable shape mismatch that THROWS. The combo is
        //     intended and reachable: whole-frame inpaint is deliberately kept active under
        //     hires (only the full-res "only masked" crop is disabled). This mirrors what
        //     the block below already does for added_cond and the regional masks.
        //
        //     A1111 does exactly this (processing.py resizes latmask to the working latent
        //     and blends samples*nmask + init_latent*mask); ComfyUI likewise interpolates
        //     the mask to the latent dims. init_latent is snapshotted PRE-noise because
        //     that IS the ESRGAN-enhanced original at hires res — precisely what the keep
        //     region must be restored to. Fill modes 2/3 are NOT re-applied: they only ever
        //     seed the base pass's starting latent.
        // NB: do NOT require init_latent.defined() here. On the stage-DAG resume path the
        // base encode never ran, so init_latent is empty — and this block is precisely what
        // creates it (from x_hr pre-noise). Gating on it meant the composite stayed dropped
        // on exactly the path that needed rebuilding.
        if (inpaint_active && mask_proc.defined()) {
            auto latmask_hr = torch::nn::functional::interpolate(
                                  mask_proc.to(device, torch::kFloat32),
                                  torch::nn::functional::InterpolateFuncOptions()
                                      .size(std::vector<int64_t>{H_lat_hr, W_lat_hr})
                                      .mode(torch::kBicubic).align_corners(false))
                                  .clamp(0.0f, 1.0f);
            inpaint_nmask = (1.0 - latmask_hr).to(device, dtype).contiguous();
            init_latent   = x_hr.to(device, dtype).clone();
            spdlog::info("hires-fix: rebuilt inpaint keep-mask + init_latent at hires latent {}x{}",
                         H_lat_hr, W_lat_hr);
        }

        // 3) Add noise at sigma_start: x_noised = x_hr + noise * sigma_start.
        //    (k-diffusion / forge img2img convention.)
        // Per-call generator (distinct seed offset from the base pass) so the
        // hires re-noise AND the hires ancestral sampler below are both
        // isolated from the global RNG — see the generator note at the base
        // sample() call.
        auto gen_hr = foxburrow::make_job_generator(
            device, static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ULL);
        auto noise_hr = torch::randn({1, 4, H_lat_hr, W_lat_hr}, gen_hr,
                                     torch::TensorOptions().dtype(torch::kFloat32).device(device));
        x_hr = x_hr.to(torch::kFloat32) + noise_hr * sigma_start;
        x_hr = x_hr.to(dtype);

        // 4) Rebuild added_cond with the new target size — matches A1111 hires.
        auto added_cond_pos_hr = make_added_cond(
            pos.pooled, req.height, req.width, 0, 0, hr_height, hr_width).to(device);
        auto added_cond_neg_hr = make_added_cond(
            neg.pooled, req.height, req.width, 0, 0, hr_height, hr_width).to(device);
        added_cond_batch = torch::cat({added_cond_neg_hr, added_cond_pos_hr}, /*dim=*/0).to(dtype);

        // 4b) Regional conditioning must follow into the hires pass. Without
        //     this, ATTENTION mode loses its scope (hires refines with the
        //     global prompt → regions wash out) and LATENT mode slices
        //     base-resolution masks against the hires latent (shape mismatch /
        //     crash). Region TEXT embeddings are resolution-invariant, so only
        //     the masks (and the SDXL size-cond pooled) need rebuilding at the
        //     hires latent resolution. The hires sample() below is wrapped in a
        //     fresh RegionalScope so the attention hook stays active.
        if (regional_attn) {
            rstate.region_masks =
                build_region_masks(rp_parsed.regions, H_lat_hr, W_lat_hr, device, dtype);
            // Match the base pass: cond pooled = first region's, uncond = shared neg.
            auto ap = make_added_cond(region_pos_sides[0].pooled,
                                      req.height, req.width, 0, 0, hr_height, hr_width).to(device);
            auto an = make_added_cond(neg.pooled,
                                      req.height, req.width, 0, 0, hr_height, hr_width).to(device);
            added_cond_batch = torch::cat({an, ap}, /*dim=*/0).to(dtype);
            spdlog::info("regional/attn: hires masks rebuilt at {}x{} latent", H_lat_hr, W_lat_hr);
        }
        if (regional_latent) {
            // Force the denoise lambda to rebuild latent_masks at the hires
            // latent dims (it keys off `!latent_masks.defined()`).
            latent_masks = torch::Tensor();
            // Rebuild each region's [uncond,cond] size-cond at the hires target.
            for (std::size_t i = 0; i < rp_parsed.regions.size(); ++i) {
                const auto& uncond_side = rp_parsed.has_per_region_neg
                                        ? region_neg_sides[i] : neg;
                const auto& cond_side = region_pos_sides[i];
                auto ap = make_added_cond(cond_side.pooled,
                                          req.height, req.width, 0, 0, hr_height, hr_width).to(device);
                auto an = make_added_cond(uncond_side.pooled,
                                          req.height, req.width, 0, 0, hr_height, hr_width).to(device);
                latent_added_cond_batches[i] = torch::cat({an, ap}, /*dim=*/0).to(dtype);
            }
            spdlog::info("regional/latent: hires size-cond rebuilt; masks rebuild at {}x{} latent",
                         H_lat_hr, W_lat_hr);
        }

        // 5) Ensure activation budget at the new resolution, and free the VAE
        //    (we just used it for the encode and won't need it again until the
        //    final decode after this block). Then reload UNet — the ESRGAN
        //    branch evicted it for the encode.
        {
            mgr.unload_vae();
            vram_hold = mgr.ensure_vram_for_stage(
                sdxl_unet_activation_reservation(mgr, hr_width, hr_height,
                                                 /*batch=*/1, /*hires=*/true),
                {ComponentKind::UNet},
                static_cast<std::size_t>(hr_width) * hr_height);
            (void)mgr.get_unet();   // rebind the lambda's UNet reference
            // Same cold-load gap as the base denoise: ensure_vram_for_stage
            // pinned what was resident BEFORE this load, so pin the UNet now
            // that it exists or the hires sample runs on evictable weights.
            // Landed-check, same as the base denoise — this site is exposed to
            // the identical hazard its own comment above describes.
            if (const auto tu = mgr.token_unet(); tu != kNoTenant) {
                vram_hold.adopt(mgr.device().index(), tu);
                if (!vram_hold.holds(tu))
                    spdlog::error("[unet-pin] {} '{}': hires adopt(token {}) DID NOT "
                                  "LAND — the hires sample runs on an EVICTABLE UNet "
                                  "slot.",
                                  mgr.device().str(), mgr.label(),
                                  static_cast<unsigned long long>(tu));
            } else {
                spdlog::error("[unet-pin] {} '{}': token_unet() is kNoTenant after the "
                              "hires get_unet() — nothing pinned for the hires sample.",
                              mgr.device().str(), mgr.label());
            }
            // RE-TAKE the guard. The ESRGAN branch evicted the UNet, so this
            // get_unet() may have materialised a DIFFERENT DeviceCopy with its own
            // mutex and its own applied-sig — the scope taken before the denoise
            // guards the old copy and says nothing about this one. Release it
            // first: re-assigning a held scope onto the same mutex would be a
            // self-deadlock when the copy did NOT change.
            unet_access = LoraScope{};
            unet_access = mgr.access_unet(unet_at_output_sig);
            // Re-apply LoRAs onto the reloaded UNet (the unload/reload cycle lost the prior in-place patch).
            // SKIP when GPU-resident baking: the get_unet() above already reloaded the CLEAN UNet and
            // re-merged the stack W+=Δ in place, so applying them again at-output would double them.
            if (unet_access.needs_apply()) {
                foxburrow::clear_loras(*unet);  // no stacking onto a reused UNet
                const std::size_t before = allocated_bytes_on(device);
                if (!unet_at_output_sig.empty()) {
                    for (const auto& [lfile, lscale] : req.resolved_loras) {
                        if (!lfile) continue;
                        apply_lora(*unet, WeightSource(*lfile), "lora_unet_", lscale);
                    }
                }
                const std::size_t after = allocated_bytes_on(device);
                mgr.register_lora_residency(SDXLPipeline::LoraSlot::Unet,
                                            after > before ? after - before : 0,
                                            &vram_hold);
                unet_access.mark_applied();
            }
        }

        // Reset DeepCache for the hires pass: the latent resolution AND the
        // step indices both change, so the previously cached deep feature is
        // no longer compatible. Apply the hires-specific cache interval if
        // the request specified one; otherwise inherit the base interval.
        deepcache.cached_feature = torch::Tensor();
        deepcache.step_idx = 0;
        // The same two conditions that force DeepCache off for the base pass hold
        // for the hires pass: regional-latent mode calls the UNet with a
        // different conditioning per region within a step, and advanced
        // conditioning swaps cross-attn context across steps — cached deep
        // features are stale by construction either way. This used to apply
        // req.hires_cache_interval unconditionally, silently re-enabling on the
        // hires pass a cache the base pass had force-disabled for correctness,
        // and corrupting exactly the outputs that guard exists to protect.
        if (regional_latent || advanced_cond) {
            if (req.hires_cache_interval > 1) {
                spdlog::info("DeepCache (hires): forced off ({})",
                             advanced_cond ? "advanced prompt conditioning"
                                           : "regional latent mode");
            }
            deepcache.interval = 1;
        } else if (req.hires_cache_interval > 0) {
            deepcache.interval = req.hires_cache_interval;
        }
        if (deepcache.interval > 1) {
            spdlog::info("DeepCache (hires): interval={}, branch_id={}",
                         deepcache.interval, deepcache.branch_id);
        }

        // Swap the advanced-conditioning selection to the hires reschedule
        // (Forge get_learned_conditioning(hires_steps)): hires dims for the size
        // cond, hires sigma schedule for current_step (relative to the hires run,
        // matching A1111's CFGDenoiser step reset).
        if (advanced_cond) {
            active_pos = &adv_pos_hr;
            active_neg = &adv_neg_hr;
            active_cond_h = hr_height;
            active_cond_w = hr_width;
            load_active_sigmas(sigmas_hr);
        }

        // audit: reset the live-progress counters for the hires pass — they were left at the base
        // pass's values, so progress_step overshot progress_total and the bar pinned >100% for the
        // whole hires refinement.
        progress_step  = 0;
        progress_total = static_cast<int>(sigmas_hr.size(0)) - 1;

        // 6) Re-sample from the noised hires latent through the truncated schedule.
        //    Hires-fix uses the same sampler the user picked for the base pass.
        //    Regional attention must stay scoped here too (masks rebuilt above)
        //    or the hires pass refines without the per-region cross-attention.
        // Hires denoise runs on the local card (UNet was just reloaded above).
        {
            RegionalScope rscope_hr(regional_attn ? &rstate : nullptr);
            x_final = sample(sampler_choice, x_hr, sigmas_hr, denoise,
                             /*generator=*/&gen_hr, /*eta=*/1.0, /*s_noise=*/1.0);
        }
        out_width  = hr_width;
        out_height = hr_height;

        auto xf = x_final.to(torch::kFloat32);
        spdlog::info("hires-fix x_final: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     xf.mean().item<float>(), xf.std().item<float>(),
                     xf.min().item<float>(), xf.max().item<float>());
    }

    // Denoise is done with the UNet -- drop this manager's handle before the
    // decode reserves. The module stays resident (the next denoise on this
    // variant is a hit) but is now genuinely evictable, which the VAE decode
    // may well need on a 12 GiB card. Same reasoning and same shape as
    // release_clip_handles() above; hold_pin on the live reservation is what
    // protects a component mid-forward, not a strong member between stages.
    mgr.release_unet_handle();

    // ---------- Stage 3: VAE decode (tiled) ----------
    // Decoupled into sdxl_vae_decode_to_image (see sdxl_helpers.cpp) so
    // the stage-DAG builder can compose it independently of the rest
    // of the pipeline. Behavior is byte-identical to the prior inline
    // version: aux finder, OOM recovery, peak metering, cross-GPU
    // image transfer back to mgr.device().

    // Phase-split exit: when the caller wants to ship x_final cross-GPU
    // and run the VAE decode on a different card (SdxlVaeDecodeFinalStage),
    // bail out HERE with the post-denoise latent + dims. Caller invokes
    // sdxl_vae_decode_to_image itself on its own SDXLPipeline.
    if (split_out && split_out->skip_decode) {
        split_out->x_final = x_final.detach().cpu();
        split_out->width   = out_width;
        split_out->height  = out_height;
        GeneratedImage stub;
        stub.width  = out_width;
        stub.height = out_height;
        return stub;
    }

    auto img = sdxl_vae_decode_to_image(
        mgr, x_final,
        req.vae_tile_size,
        req.vae_tile_overlap,
        req.vae_tile_batch,
        vae_aux_finder_);

    // [-1, 1] → [0, 1]
    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);                 // [1, 3, H, W]

    // Inpaint paste-back (Forge apply_overlay, processing.py:78-91): composite the
    // generated result over the ORIGINAL through the feathered pixel mask so the
    // unmasked region is byte-exact original; for full-res, uncrop the generated
    // patch back into the (output-scaled) crop box first. SKIPPED when hires is
    // active: there the whole-frame latent composite + hires refine already give
    // masked=inpaint + unmasked=original-content-enhanced, and pasting the raw
    // (bilinear-upscaled) original back would un-enhance the unmasked region.
    if (inpaint_active && inpaint_overlay_img.defined()
                       && inpaint_overlay_mask.defined()
                       && req.hires_upscale <= 1.001f) {
        namespace F = torch::nn::functional;
        const int64_t Hout = img_01.size(2), Wout = img_01.size(3);
        auto to_out = [&](const torch::Tensor& t) {
            if (t.size(2) == Hout && t.size(3) == Wout) return t;
            return F::interpolate(t, F::InterpolateFuncOptions()
                .size(std::vector<int64_t>{Hout, Wout})
                .mode(torch::kBilinear).align_corners(false));
        };
        auto orig_o = to_out(inpaint_overlay_img).to(img_01.dtype());
        auto mask_o = to_out(inpaint_overlay_mask).clamp(0.0f, 1.0f).to(img_01.dtype());
        torch::Tensor decoded_full;
        if (inpaint_full_res_active) {
            const double sx = double(Wout) / double(req.width);
            const double sy = double(Hout) / double(req.height);
            int ox1 = std::clamp((int)(inpaint_cx1 * sx), 0, (int)Wout - 1);
            int oy1 = std::clamp((int)(inpaint_cy1 * sy), 0, (int)Hout - 1);
            int ox2 = std::clamp((int)(inpaint_cx2 * sx), ox1 + 1, (int)Wout);
            int oy2 = std::clamp((int)(inpaint_cy2 * sy), oy1 + 1, (int)Hout);
            auto patch = F::interpolate(img_01, F::InterpolateFuncOptions()
                .size(std::vector<int64_t>{oy2 - oy1, ox2 - ox1})
                .mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f).to(img_01.dtype());
            decoded_full = orig_o.clone();
            decoded_full.slice(2, oy1, oy2).slice(3, ox1, ox2).copy_(patch);
        } else {
            decoded_full = to_out(img_01).to(img_01.dtype());
        }
        img_01 = (orig_o * (1.0 - mask_o) + decoded_full * mask_o).clamp(0.0f, 1.0f);
    }

    // [0, 1] → uint8 RGB row-major
    auto img_u8 = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();
    auto img_chw = img_u8.squeeze(0).contiguous();                          // [3, H, W]
    auto img_hwc = img_chw.permute({1, 2, 0}).contiguous();                 // [H, W, 3]

    GeneratedImage out;
    out.width  = out_width;
    out.height = out_height;
    out.rgb.assign(img_hwc.data_ptr<uint8_t>(),
                   img_hwc.data_ptr<uint8_t>() + (out_width * out_height * 3));
    return out;
}

// Batched generation. Caller has already verified compatibility (same model,
// resolution, steps, prediction, zsnr, lora stack, no hires) via can_batch.
// All members of `reqs` are processed in one UNet+VAE pass (B = reqs.size()),
// with per-sample seeds, prompts, negative prompts, and CFG scales.
std::vector<GeneratedImage>
sdxl_generate_batch_impl(SDXLPipeline& mgr, const ClipBPE& bpe,
                         const AuxDeviceFinder& aux_finder,
                         const VAEAuxFinder& vae_aux_finder,
                         const UpscalerAuxFinder& upscaler_aux_finder,
                         const std::vector<GenerateParams>& reqs_in)
{
    throw_if_cancelled();
    const int N = static_cast<int>(reqs_in.size());
    if (N == 0) return {};
    if (N == 1) {
        std::vector<GeneratedImage> out;
        out.push_back(sdxl_generate_impl(mgr, bpe, aux_finder, vae_aux_finder,
                                          upscaler_aux_finder, reqs_in[0]));
        return out;
    }

    // Transient ledger reservation, reassigned at each stage boundary; held
    // across the forward, released on return (incl. exception unwind). See the
    // Handles released on EVERY exit, throws included (D2) — declared BEFORE
    // vram_hold so teardown order matches sdxl_generate_impl (audit L2:
    // stage pins release first, then component handles).
    SDXLPipeline::HandleScope _handles{&mgr};
    // Stage-pin hold for the whole batch — the matching declaration in
    // sdxl_generate_impl (audit r2 G3: comment re-attached to its object).
    TenancyPins vram_hold;

    // Patch all reqs with auto-detected prediction/zsnr (identical across the
    // batch by can_batch contract; do it once on a representative).
    std::vector<GenerateParams> reqs = reqs_in;
    if (reqs[0].prediction == PredictionType::Epsilon && mgr.detected_v_prediction()) {
        for (auto& r : reqs) r.prediction = PredictionType::VPrediction;
        spdlog::info("[batch] auto-detected v_prediction from checkpoint");
    }
    // Fully resolve the zSNR auto sentinel from the ztsnr marker (see the
    // txt2img path) — NOT from v-prediction. Resolve to 0 when the marker is
    // absent so use_zsnr below can't blanket-enable on every v-pred model.
    if (reqs[0].zsnr < 0) {
        const int z = mgr.detected_ztsnr() ? 1 : 0;
        for (auto& r : reqs) r.zsnr = z;
    }

    if (reqs[0].width % 8 != 0 || reqs[0].height % 8 != 0) {
        throw std::invalid_argument("width and height must be multiples of 8");
    }

    const auto device = mgr.device();
    const auto dtype  = mgr.inference_dtype();

    // REMOVED: a `static thread_local bool last_request_had_loras_batch` that
    // forced a full invalidate_loaded() whenever this request or the previous one
    // carried LoRAs.
    //
    // It was wrong three ways. The flag was per-THREAD while the state it claimed
    // to track is per-MANAGER, and one runner thread serves every checkpoint on
    // its card — so a LoRA'd job on checkpoint A tore down checkpoint B's
    // manager, unloading UNet+CLIP+VAE and calling emptyCache for a LoRA that had
    // nothing to do with it. Its comment said it mirrored "the single-shot path",
    // which has no such bookkeeping at all. And it is now unnecessary: at-output
    // correctness comes from each DeviceCopy's applied_lora_sig and the LoraScope
    // that reads it, so a stack change is handled by re-applying under an
    // exclusive guard rather than by discarding the whole checkpoint.

    torch::NoGradGuard no_grad;

    auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[batch] generating {} samples at {}x{}, steps={}",
                 N, reqs[0].width, reqs[0].height, reqs[0].steps);

    // ---------- Stage 1: text encoding for all N requests ----------
    throw_if_cancelled();
    vram_hold = mgr.ensure_vram_for_stage(
        sdxl_clip_activation_reservation(mgr, /*batch=*/N),
        {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
    auto& clip_l = mgr.get_clip_l();
    throw_if_cancelled();
    auto& clip_g = mgr.get_clip_g();
    throw_if_cancelled();

    // GPU-SPLIT GUARD — the batch path mutates the same shared CLIP masters as
    // every other lane and had no guard at all. Taken unconditionally so a
    // LoRA-free batch still clears whatever the previous request left behind.
    // Both scopes are function-scope locals: they must outlive the ENCODE below,
    // not just the apply, or another lane can rewrite the weights mid-encode.
    const std::string batch_clip_sig = reqs[0].resolved_loras.empty()
        ? std::string{} : resolved_stack_sig(reqs[0].resolved_loras);
    LoraScope clip_l_access = mgr.access_clip_l(batch_clip_sig);
    LoraScope clip_g_access = mgr.access_clip_g(batch_clip_sig);
    // Measure what the at-output factors cost on-device so the VRAM ledger can
    // see (and evict) them. Allocator delta is the same technique the component
    // cache uses; the one-active-job-per-GPU gate keeps a concurrent runner from
    // polluting it.
    const std::size_t lora_alloc_before = allocated_bytes_on(device);
    if (clip_l_access.needs_apply()) {
        foxburrow::clear_loras(*clip_l);  // apply exactly this batch's set
        for (const auto& [lfile, lscale] : reqs[0].resolved_loras) {
            if (!lfile) continue;
            int n = apply_lora(*clip_l, WeightSource(*lfile), "lora_te1_text_model_", lscale);
            if (n > 0) spdlog::info("[batch] lora: applied {} CLIP-L params (scale={:.2f})", n, lscale);
        }
        clip_l_access.mark_applied();
    }
    if (clip_g_access.needs_apply()) {
        foxburrow::clear_loras(*clip_g);
        for (const auto& [lfile, lscale] : reqs[0].resolved_loras) {
            if (!lfile) continue;
            // CLIP-G (text-encoder 2) — SDXL LoRAs target BOTH encoders; A1111/Forge
            // apply lora_te2_ as well. Omitting it changed every such LoRA's result.
            int g = apply_lora_clip_g(*clip_g, WeightSource(*lfile), lscale);
            if (g > 0) spdlog::info("[batch] lora: applied {} CLIP-G params (scale={:.2f})", g, lscale);
        }
        clip_g_access.mark_applied();
    }
    {
        const std::size_t after = allocated_bytes_on(device);
        mgr.register_lora_residency(
            SDXLPipeline::LoraSlot::Clip,
            after > lora_alloc_before ? after - lora_alloc_before : 0,
            &vram_hold);
    }

    std::vector<EncodedSide> negs, poses;
    negs.reserve(N); poses.reserve(N);
    for (int i = 0; i < N; ++i) {
        throw_if_cancelled();
        auto pos = encode_prompt(clip_l, clip_g, bpe, reqs[i].positive_prompt, device);
        auto neg = encode_prompt(clip_l, clip_g, bpe, reqs[i].negative_prompt, device);
        align_chunk_counts(pos, neg, clip_l, clip_g, bpe, device);
        // The batch path encodes locally and encode_prompts_only never runs for
        // it. PER REQUEST rather than at a convergence point because the fused
        // batch cats all N together — naming WHICH request went non-finite is
        // what makes the failure actionable. The same 4N-readback argument
        // applies: encode_prompt was just called twice, immediately above.
        check_conditioning_finite(
            {{"batch[" + std::to_string(i) + "].pos.sequence", pos.sequence},
             {"batch[" + std::to_string(i) + "].pos.pooled",   pos.pooled},
             {"batch[" + std::to_string(i) + "].neg.sequence", neg.sequence},
             {"batch[" + std::to_string(i) + "].neg.pooled",   neg.pooled}},
            device, "batch encode");
        poses.push_back(std::move(pos));
        negs.push_back(std::move(neg));
    }

    // Pad ALL sides to the global max chunk count.
    int global_max_chunks = 0;
    for (const auto& s : poses) global_max_chunks = std::max(global_max_chunks, s.num_chunks);
    for (const auto& s : negs) global_max_chunks = std::max(global_max_chunks, s.num_chunks);

    auto pad_to = [&](EncodedSide& s) {
        if (s.num_chunks >= global_max_chunks) return;
        const int need = global_max_chunks - s.num_chunks;
        auto frags_empty = parse_attention("");
        auto chunk_l = build_chunks(frags_empty, bpe, PadTokenPolicy::EOS)[0];
        auto chunk_g = build_chunks(frags_empty, bpe, PadTokenPolicy::Zero)[0];
        std::vector<torch::Tensor> extra_l, extra_g;
        for (int i = 0; i < need; ++i) {
            auto z_l = encode_clip_l_chunk(clip_l, chunk_l, device);
            auto [z_g, _] = encode_clip_g_chunk(clip_g, chunk_g, device);
            extra_l.push_back(z_l);
            extra_g.push_back(z_g);
        }
        auto extra = torch::cat({torch::cat(extra_l, 1), torch::cat(extra_g, 1)}, -1);
        s.sequence = torch::cat({s.sequence, extra}, /*dim=*/1);
        s.num_chunks = global_max_chunks;
    };
    for (auto& s : poses) pad_to(s);
    for (auto& s : negs)  pad_to(s);

    // ---------- SDXL added cond + batch context ----------
    std::vector<torch::Tensor> ac_neg, ac_pos, seq_neg, seq_pos;
    for (int i = 0; i < N; ++i) {
        ac_pos.push_back(make_added_cond(
            poses[i].pooled, reqs[i].height, reqs[i].width, 0, 0,
            reqs[i].height, reqs[i].width).to(device));
        ac_neg.push_back(make_added_cond(
            negs[i].pooled, reqs[i].height, reqs[i].width, 0, 0,
            reqs[i].height, reqs[i].width).to(device));
        seq_pos.push_back(poses[i].sequence);
        seq_neg.push_back(negs[i].sequence);
    }
    auto all_neg = torch::cat(seq_neg, /*dim=*/0);   // [N, T, 2048]
    auto all_pos = torch::cat(seq_pos, /*dim=*/0);
    auto context_batch = torch::cat({all_neg, all_pos}, /*dim=*/0).to(dtype);  // [2N, T, 2048]
    auto all_ac_neg = torch::cat(ac_neg, 0);
    auto all_ac_pos = torch::cat(ac_pos, 0);
    auto added_cond_batch = torch::cat({all_ac_neg, all_ac_pos}, 0).to(dtype); // [2N, 2816]

    // ---------- Sigmas (shared across the batch) ----------
    DDPMSchedule schedule;
    // reqs[0].zsnr is fully resolved above (0/1). No v-prediction fallback —
    // that corrupted non-ztsnr v-pred checkpoints (see txt2img path).
    const bool use_zsnr = (reqs[0].zsnr > 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
    }
    const double sigma_max = schedule.sigmas[schedule.num_timesteps - 1].item<double>();
    const double sigma_min = schedule.sigmas[0].item<double>();
    (void)sigma_max; (void)sigma_min;   // shared bounds; sigmas come from build_sigmas
    // can_batch() already gated on identical sampler+scheduler across the
    // batch, so reqs[0] is authoritative.
    // Same rejection as the single-shot path. generate_params_can_batch already
    // requires every member to parse to the SAME sampler and scheduler, so
    // checking reqs[0] covers the whole batch — but only because unparseable
    // values would all collapse to the same default and compare equal, which is
    // precisely the silent substitution being removed here.
    if (!reqs[0].sampler.empty() && !parse_sampler(reqs[0].sampler))
        throw std::runtime_error("invalid sampler '" + reqs[0].sampler + "' for SDXL models");
    if (!reqs[0].scheduler.empty() && !parse_scheduler(reqs[0].scheduler))
        throw std::runtime_error("invalid scheduler '" + reqs[0].scheduler + "' for SDXL models");
    const auto sampler_choice   = parse_sampler(reqs[0].sampler).value_or(Sampler::EulerA);
    const auto scheduler_choice = parse_scheduler(reqs[0].scheduler).value_or(SigmaScheduler::Karras);
    auto sigmas = build_sigmas_for_sampler(sampler_choice, scheduler_choice,
                                           reqs[0].steps, schedule, device)
                      .to(torch::kFloat32);

    // ---------- Per-sample seeded initial noise ----------
    const int64_t H_latent = reqs[0].height / 8;
    const int64_t W_latent = reqs[0].width  / 8;
    std::vector<torch::Tensor> noise_rows;
    noise_rows.reserve(N);
    int64_t first_seed = 0;
    for (int i = 0; i < N; ++i) {
        // -1 means "pick a random seed". Any other negative is a valid
        // signed seed (bot's GetRandomInt32 returns signed int32).
        int64_t seed = reqs[i].seed;
        if (seed == -1) {
            std::random_device rd;
            seed = (static_cast<int64_t>(rd()) << 32) | rd();
            if (seed < 0) seed = -seed;
        }
        if (i == 0) first_seed = seed;
        // Per-row per-call generator — isolates each row's init noise from
        // the global RNG (see the generator note at the base sample() call).
        auto row_gen = foxburrow::make_job_generator(device, static_cast<uint64_t>(seed));
        // VARIATION SEED, per row. This was a bare torch::randn, so the fused
        // batch path silently ignored subseed/subseed_strength — the bot's
        // re-roll came back bit-identical to the base image, with no error and
        // no log line. Exactly the drop fixed for Anima, in the other executor.
        // Per-ROW because subseed is a per-sample setting: the fusion predicate
        // requires model/dims/steps/sampler to match but explicitly allows seed,
        // prompt and cfg to differ, so two members of one batch can legitimately
        // carry different variation settings.
        auto row = foxburrow::build_init_noise_for(
            row_gen, reqs[i].subseed, reqs[i].subseed_strength,
            {1, 4, H_latent, W_latent}, device);
        noise_rows.push_back(row);
    }
    // One generator drives the batched ancestral sampler below (seeded from
    // the first row so the batch is reproducible). Isolated from global RNG.
    auto gen = foxburrow::make_job_generator(device, static_cast<uint64_t>(first_seed));
    auto x = torch::cat(noise_rows, /*dim=*/0);   // [N, 4, H, W]
    x = x * sigmas[0].item<double>();
    x = x.to(dtype);

    // Release the CLIP handles before the denoise reservation, for the same
    // reason as the stage path: holding them makes the cache's unload hook see
    // use_count() > 1 and DECLINE, so the reservation below cannot free the
    // 1567 MiB pair even when that is exactly the deficit. The modules stay
    // resident and evictable; a later re-encode is a cache hit.
    mgr.release_clip_handles();
    // And the LoRA scopes, same reason as the single path (round-6).
    clip_l_access = LoraScope{};
    clip_g_access = LoraScope{};

    // ---------- Stage 2: batched denoise ----------
    throw_if_cancelled();
    vram_hold = mgr.ensure_vram_for_stage(
        sdxl_unet_activation_reservation(mgr, reqs[0].width, reqs[0].height,
                                         /*batch=*/N, /*hires=*/false),
        {ComponentKind::UNet},
        static_cast<std::size_t>(reqs[0].width) * reqs[0].height);
    auto& unet = mgr.get_unet();
    // Same cold-load gap: the pin must be taken AFTER the load, not before.
    // Landed-check for the same reason as the other two sites.
    if (const auto tu = mgr.token_unet(); tu != kNoTenant) {
        vram_hold.adopt(mgr.device().index(), tu);
        if (!vram_hold.holds(tu))
            spdlog::error("[unet-pin] {} '{}': batch adopt(token {}) DID NOT LAND — "
                          "this batched denoise runs on an EVICTABLE UNet slot.",
                          mgr.device().str(), mgr.label(),
                          static_cast<unsigned long long>(tu));
    } else {
        spdlog::error("[unet-pin] {} '{}': token_unet() is kNoTenant after the batch "
                      "get_unet() — nothing pinned for this denoise.",
                      mgr.device().str(), mgr.label());
    }
    // GPU-SPLIT GUARD for the UNet's at-output factors, which the batch path also
    // applied unguarded. Held for the whole denoise below: the factors live in the
    // weights until replaced, so releasing after the apply would let another lane
    // rewrite them mid-sample.
    //
    // Empty want-sig under a pending bake: the baked variant is its OWN keyed
    // master with the stack already merged W+=Delta, so at-output must stay clean
    // or the deltas double.
    const std::string batch_unet_sig =
        (!reqs[0].resolved_loras.empty() && !mgr.has_pending_bake())
            ? resolved_stack_sig(reqs[0].resolved_loras) : std::string{};
    LoraScope batch_unet_access = mgr.access_unet(batch_unet_sig);
    if (batch_unet_access.needs_apply()) {
        foxburrow::clear_loras(*unet);  // apply exactly this batch's set
        const std::size_t before = allocated_bytes_on(device);
        if (!mgr.has_pending_bake()) {
            for (const auto& [lfile, lscale] : reqs[0].resolved_loras) {
                if (!lfile) continue;
                int n = apply_lora(*unet, WeightSource(*lfile), "lora_unet_", lscale);
                spdlog::info("[batch] lora: applied {} UNet params (scale={:.2f})", n, lscale);
            }
        }
        const std::size_t after = allocated_bytes_on(device);
        mgr.register_lora_residency(SDXLPipeline::LoraSlot::Unet,
                                    after > before ? after - before : 0,
                                    &vram_hold);
        batch_unet_access.mark_applied();
    }

    // Per-sample CFG scales broadcast to [N, 1, 1, 1].
    std::vector<float> cfg_vals;
    cfg_vals.reserve(N);
    for (const auto& r : reqs) cfg_vals.push_back(r.cfg_scale);
    auto cfg = torch::from_blob(cfg_vals.data(), {N},
                                torch::TensorOptions().dtype(torch::kFloat32)).clone()
                   .to(device).reshape({N, 1, 1, 1});

    const bool v_pred = (reqs[0].prediction == PredictionType::VPrediction);

    // Live progress (batched path).
    int progress_step = 0;
    const int progress_total = static_cast<int>(sigmas.size(0)) - 1;
    // Memoized sigma->t (see note on the single-shot path above). Byte-identical:
    // same double sigma -> same float t, minus the per-step searchsorted + D2H.
    std::map<double, float> sigma_t_cache;
    auto sigma_to_t_f = [&](double sigma) -> float {
        auto it = sigma_t_cache.find(sigma);
        if (it != sigma_t_cache.end()) return it->second;
        auto sigma_t = torch::tensor({sigma}, torch::kFloat32);
        float t = schedule.sigma_to_t(sigma_t).item<float>();
        sigma_t_cache.emplace(sigma, t);
        return t;
    };
    auto denoise = [&](const torch::Tensor& x_in, double sigma) -> torch::Tensor {
        report_step(progress_step, progress_total);
        ++progress_step;
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_in * c_in;                       // [N, 4, H, W]
        auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);  // [2N, 4, H, W]
        float t = sigma_to_t_f(sigma);
        auto t_batched = torch::full({2 * N}, t,
                                     torch::TensorOptions().dtype(torch::kFloat32).device(device));  // fractional t (k-diff/Forge)

        // The batched path carries the LARGEST activation footprint (2N) and so is the most
        // OOM-prone. There is NO in-forward OOM recovery wrapper anywhere in the tree (an earlier
        // comment here claimed one): an OOM propagates to the GpuRunner, whose evict + in-place
        // retry ladder is the recovery.
        auto model_out = ([&]{ return unet->forward(x_batched, t_batched, context_batch, added_cond_batch); })();
        auto chunks = model_out.chunk(2, /*dim=*/0);
        auto out_uncond = chunks[0];                       // [N, 4, H, W]
        auto out_cond   = chunks[1];
        // Per-sample CFG: out = uncond + cfg[i] * (cond - uncond)
        auto out_cfg = out_uncond + cfg.to(out_uncond.dtype()) * (out_cond - out_uncond);
        auto out = out_cfg.to(x_in.dtype());

        if (v_pred) {
            const double c_skip = 1.0 / (sigma * sigma + 1.0);
            const double c_out  = -sigma / std::sqrt(sigma * sigma + 1.0);
            return x_in * c_skip + out * c_out;
        }
        return x_in - sigma * out;
    };

    // Device-specific syncs so the timer reflects actual completion of
    // the sampler's last UNet step, not just the host-side wrapper
    // return. Without this, `sample()` may return while the last
    // denoise forward is still in flight on the GPU.
    auto sync_unet_dev = [&]{
        const auto& dev = mgr.device();
        if (dev.is_cuda()) {
            c10::cuda::CUDAGuard g(dev);
            at::cuda::getCurrentCUDAStream(dev.index()).synchronize();
        }
    };
    sync_unet_dev();
    auto t_unet0 = std::chrono::steady_clock::now();
    auto x_final = sample(sampler_choice, x, sigmas, denoise,
                          /*generator=*/&gen, /*eta=*/1.0, /*s_noise=*/1.0);
    sync_unet_dev();
    auto t_unet1 = std::chrono::steady_clock::now();
    spdlog::info("[batch] UNet sampling: {} ms ({} samples, {} steps)",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_unet1 - t_unet0).count(),
                 N, reqs[0].steps);

    // Same release as the single-image path: the batched denoise is finished
    // with the UNet, so let it become evictable before the decode reserves.
    mgr.release_unet_handle();

    // ---------- Stage 3: batched VAE decode ----------
    throw_if_cancelled();
    const int sdxl_tile_size = reqs[0].vae_tile_size > 0 ? reqs[0].vae_tile_size : 64;
    const int sdxl_tile_batch = std::max(1, reqs[0].vae_tile_batch);
    {
        // N images in flight → effective tile_batch = N × per-image tile_batch.
        const std::size_t act = cost_formulas::sdxl_vae_decode_activation_bytes(
            reqs[0].height / 8, reqs[0].width / 8, sdxl_tile_size,
            N * sdxl_tile_batch, c10::kHalf);
        vram_hold = mgr.ensure_vram_for_stage(act, {ComponentKind::VAE});
    }
    auto z_for_vae = x_final.to(torch::kFloat32) / kSDXLScalingFactor;
    auto vae = mgr.get_vae();
    sync_unet_dev();   // sync before timing the VAE
    auto t_vae0 = std::chrono::steady_clock::now();
    torch::Tensor img;
    {
        img = tiled_vae_decode(vae, z_for_vae, sdxl_tile_size, reqs[0].vae_tile_overlap, sdxl_tile_batch);  // [N, 3, H, W]
        sync_unet_dev();
    }
    auto t_vae1 = std::chrono::steady_clock::now();
    spdlog::info("[batch] VAE decode: {} ms",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_vae1 - t_vae0).count());

    // ---------- Pack outputs ----------
    throw_if_cancelled();
    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    auto img_u8 = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();   // [N, 3, H, W]
    auto img_nhwc = img_u8.permute({0, 2, 3, 1}).contiguous();           // [N, H, W, 3]

    std::vector<GeneratedImage> out;
    out.reserve(N);
    for (int i = 0; i < N; ++i) {
        const int W = reqs[i].width, H = reqs[i].height;
        auto slice = img_nhwc[i].contiguous();
        GeneratedImage g;
        g.width  = W;
        g.height = H;
        g.rgb.assign(slice.data_ptr<uint8_t>(),
                     slice.data_ptr<uint8_t>() + (W * H * 3));
        out.push_back(std::move(g));
    }

    auto t_done = std::chrono::steady_clock::now();
    spdlog::info("[batch] total: {} ms for N={}",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_done - t0).count(), N);
    return out;
}

}  // anonymous namespace

// ---------- SDXLPipeline class ----------

SDXLPipeline::SDXLPipeline(torch::Device device, c10::ScalarType inference_dtype,
                           const ClipBPE& bpe)
    : device_(device), inference_dtype_(inference_dtype), bpe_(bpe) {}

void SDXLPipeline::set_bundle(Bundle bundle) {
    // SDXL now receives a fully-parsed `SDXLCheckpoint` in
    // bundle.sdxl_ckpt. The dispatcher's old `bundle.primary` slot is
    // not used by the SDXL path anymore — it's null when this is
    // called from the SDXL branch of dispatcher.cpp bundle
    // construction. (Z-Image and Flux2 still use bundle.primary.)
    if (!bundle.sdxl_ckpt) {
        throw std::runtime_error(
            "SDXLPipeline::set_bundle: missing sdxl_ckpt (dispatcher must "
            "populate bundle.sdxl_ckpt via sdxl_checkpoint_cache().get_or_load)");
    }
    (*this).set_sdxl_checkpoint(std::move(bundle.sdxl_ckpt));
    // GPU-RESIDENT bake: hand the LoRA stack + sig to the CM so get_unet merges it W+=Δ into the resident
    // UNet on the denoise card (order matters: set AFTER set_sdxl_checkpoint, which may have kept the
    // resident unet_ when rebinding the same clean checkpoint — get_unet then compares this sig against
    // what's currently baked in and reloads+rebakes only on a mismatch). Empty for clean / cpu-baked jobs.
    (*this).set_pending_bake(std::move(bundle.pending_bake_stack), std::move(bundle.pending_bake_sig));
    // bundle.vae is optional — null means "use the VAE embedded in the
    // checkpoint", non-null means a standalone VAE file (e.g.
    // sdxl-vae-fp16-fix) supplied by the dispatcher per request.
    (*this).set_vae_override(std::move(bundle.vae));
}

// Per-request VAE compute-dtype override. Empty string → nullopt (use the
// VAECache's configured default). Applied to the SDXLPipeline so the
// VAE get()/decode/encode paths pick it up.
void SDXLPipeline::apply_vae_dtype(const GenerateParams& req) {
    std::optional<c10::ScalarType> dt;
    if (!req.vae_dtype.empty())
        dt = foxburrow::compute_dtype_from_string(req.vae_dtype, c10::kFloat);
    (*this).set_vae_dtype_override(dt);
}

GeneratedImage SDXLPipeline::generate(const GenerateParams& req) {
    apply_vae_dtype(req);
    return sdxl_generate_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                              upscaler_aux_finder_, req);
}

GeneratedImage SDXLPipeline::generate_base_only(const GenerateParams& req) {
    apply_vae_dtype(req);
    // Force hires_upscale = 1.0 so the function's hires-fix branch is skipped
    // and the final VAE decode runs at base resolution. Caller is responsible
    // for invoking generate_hires_from_image() on the result if the original
    // request was a hires job.
    GenerateParams patched = req;
    patched.hires_upscale = 1.0f;
    return sdxl_generate_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                              upscaler_aux_finder_, patched);
}

// Phase-split half: run the SDXL base pipeline through prompt-encode +
// init-latent + denoise but STOP before the VAE decode. Returns the
// post-denoise latent in CPU memory plus output dimensions. The
// SdxlVaeDecodeFinalStage on a possibly-different GPU finishes the
// pipeline via vae_decode_x_final().
SDXLPipeline::PreDecodeResult
SDXLPipeline::generate_base_no_decode(const GenerateParams& req,
                                      const EncodedPrompts* pre) {
    apply_vae_dtype(req);
    GenerateParams patched = req;
    const bool is_hires_job = req.hires_upscale > 1.001f;
    patched.hires_upscale = 1.0f;
    // Clearing hires_upscale marks this as "the base pass", but it also
    // defeats the inpaint_full_res guard, which reads
    // `req.inpaint_full_res && req.hires_upscale <= 1.001f` to mean "not a
    // hires job". On an inpaint+hires request the base pass would then crop
    // to the padded mask bbox and Lanczos-blow that crop up to the full
    // canvas; the final decode still sees the ORIGINAL hires_upscale > 1 and
    // so skips the paste-back, and the hires resume block rebuilds a
    // WHOLE-FRAME mask over cropped content. Net effect: a zoomed-in crop is
    // delivered as the finished image. Only-masked cropping belongs to the
    // single-pass path; suppress it here exactly as the monolithic path does.
    if (is_hires_job) patched.inpaint_full_res = false;
    SdxlSplitDecodeOut split;
    split.skip_decode = true;
    SdxlPreEncodedIn pin{};
    if (pre && pre->pos_sequence.defined() && pre->neg_sequence.defined()) {
        pin.pos_sequence = pre->pos_sequence;
        pin.pos_pooled   = pre->pos_pooled;
        pin.pos_chunks   = pre->pos_chunks;
        pin.neg_sequence = pre->neg_sequence;
        pin.neg_pooled   = pre->neg_pooled;
        pin.neg_chunks   = pre->neg_chunks;
    }
    (void)sdxl_generate_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                             upscaler_aux_finder_, patched,
                             /*resume_base_image=*/nullptr,
                             /*resume_image_pre_upscaled=*/false,
                             &split,
                             pin.valid() ? &pin : nullptr);
    PreDecodeResult out;
    out.x_final = split.x_final;
    out.width   = split.width;
    out.height  = split.height;
    return out;
}

// Standalone CLIP-L/CLIP-G encoder. Runs on THIS pipeline's GPU,
// returns CPU-side EncodedSides. Critical hygiene: AFTER encoding
// finishes, unload both CLIPs and emptyCache so a same-GPU
// DenoiseBase stage sees a clean slate. CLIPs reload on the next
// encode (fast — pinned safetensors).
//
// Regional path falls back: returns empty .pos_sequence so the
// consumer (DenoiseBase via generate_base_no_decode) re-encodes
// locally on its own GPU with the regional logic intact.
SDXLPipeline::EncodedPrompts
SDXLPipeline::encode_prompts_only(const GenerateParams& req) {
    EncodedPrompts out;
    if (detect_regional_keywords(req.positive_prompt)) {
        return out;   // fall back
    }
    // Handles released on EVERY exit (D2): the old release at the tail sat
    // AFTER the NonFiniteConditioning throw, so every tripwire hit leaked
    // the CLIP handles and wedged the tenant against eviction.
    SDXLPipeline::HandleScope _handles{this};
    auto vram_hold = (*this).ensure_vram_for_stage(
        sdxl_clip_activation_reservation((*this), /*batch=*/1),
        {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
    auto& clip_l = (*this).get_clip_l();
    auto& clip_g = (*this).get_clip_g();
    // GPU-SPLIT GUARD. This is the COMMON text-encode path and it had no guard at
    // all -- only the regional/advanced-cond fallback did. The CLIP copies are
    // shared content-keyed masters and CLIP LoRA is always at-output, so this
    // block rewrites weights every other lane on this card is using.
    //
    // The scope is taken UNCONDITIONALLY, including for a request with no LoRAs:
    // an empty want-sig against a copy still carrying someone's factors is a
    // MISMATCH, so it goes exclusive and the clear below actually runs. Guarding
    // this on `!resolved_loras.empty()` is what would let a clean request inherit
    // the previous request's conditioning.
    //
    // Each encoder is judged on ITS OWN scope: they are independent copies with
    // independent applied-sigs, and mutating one because the other needed it
    // would write through a shared_lock.
    const std::string clip_sig = req.resolved_loras.empty()
        ? std::string{} : resolved_stack_sig(req.resolved_loras);
    LoraScope clip_l_access = (*this).access_clip_l(clip_sig);
    LoraScope clip_g_access = (*this).access_clip_g(clip_sig);
    const std::size_t lora_before = allocated_bytes_on((*this).device());
    if (clip_l_access.needs_apply()) {
        foxburrow::clear_loras(*clip_l);  // apply exactly this request's set
        for (const auto& [lfile, lscale] : req.resolved_loras) {
            if (!lfile) continue;
            int n = apply_lora(*clip_l, WeightSource(*lfile), "lora_te1_text_model_", lscale);
            if (n > 0) spdlog::info("lora: applied {} CLIP-L params (scale={:.2f})", n, lscale);
        }
        clip_l_access.mark_applied();
    }
    if (clip_g_access.needs_apply()) {
        foxburrow::clear_loras(*clip_g);
        for (const auto& [lfile, lscale] : req.resolved_loras) {
            if (!lfile) continue;
            // CLIP-G (text-encoder 2) — match A1111/Forge, which apply lora_te2_ too.
            int g = apply_lora_clip_g(*clip_g, WeightSource(*lfile), lscale);
            if (g > 0) spdlog::info("lora: applied {} CLIP-G params (scale={:.2f})", g, lscale);
        }
        clip_g_access.mark_applied();
    }
    {
        const std::size_t after = allocated_bytes_on((*this).device());
        (*this).register_lora_residency(
            SDXLPipeline::LoraSlot::Clip,
            after > lora_before ? after - lora_before : 0,
            &vram_hold);
    }
    torch::NoGradGuard no_grad;
    auto pos = encode_prompt(clip_l, clip_g, bpe_, req.positive_prompt,
                             (*this).device());
    auto neg = encode_prompt(clip_l, clip_g, bpe_, req.negative_prompt,
                             (*this).device());
    align_chunk_counts(pos, neg, clip_l, clip_g, bpe_, (*this).device());
    // ---- ENCODER OUTPUT TRIPWIRE (MITIGATION, not the cure) --------------
    // lactose 2026-08-29 boot 23:13:26, job 31823940: this encode returned a
    // 2x1925x2048 context that was entirely NaN, and so were both pooled
    // vectors. EVERY existing tripwire fires downstream of here, so the
    // daemon spent 16 steps x 3 retries x two whole runs -- 48 s of
    // user-visible burn -- proving over and over that a conditioning which
    // was already dead produced a dead latent, and the user cancelled. Its
    // own [nan-provenance] printed the correct verdict ("conditioning NaN =>
    // text encoder side") only at the very end. Detect it where it is made.
    //
    // Checked on the DEVICE tensors, BEFORE the D2H below, so the four
    // reductions ride the synchronisation the very next line performs anyway
    // (.detach().cpu() is a blocking copy). One 4-byte readback for all four
    // flags. NO sync is added to the hot path.
    //
    // WHICH tensor is bad names the producer, and that is the diagnostic
    // value: pooled comes from CLIP-G's stack over CHUNK 0 ALONE (see
    // encode_prompt, "A1111: pooled comes from first chunk only"), so a bad
    // pooled implicates CLIP-G on 77 tokens -- identical work to a 1-chunk
    // prompt, which is why prompt LENGTH cannot be the cause however tempting
    // the 25-chunk correlation looks. A bad sequence with clean pooled
    // implicates CLIP-L (the first 768 of the 2048 channels).
    {
        const torch::Tensor probe = torch::stack({
            at::isfinite(pos.sequence).all(),
            at::isfinite(pos.pooled).all(),
            at::isfinite(neg.sequence).all(),
            at::isfinite(neg.pooled).all(),
        }).to(torch::kCPU);
        const bool* ok = probe.data_ptr<bool>();
        if (!(ok[0] && ok[1] && ok[2] && ok[3])) {
            spdlog::error("[{}] [encode-tripwire] NON-FINITE CONDITIONING from "
                          "'{}': pos.sequence={} pos.pooled={} neg.sequence={} "
                          "neg.pooled={} (1=finite) | pos_chunks={} neg_chunks={}. "
                          "pooled is CLIP-G-only (chunk 0); sequence-only means "
                          "CLIP-L. Failing the stage; the encoders are dropped so "
                          "the re-run reloads them COLD.",
                          (*this).device().str(), (*this).label(),
                          int(ok[0]), int(ok[1]), int(ok[2]), int(ok[3]),
                          pos.num_chunks, neg.num_chunks);

            // ---- DIAGNOSTIC PASS. FAILURE PATH ONLY -----------------------
            //
            // WRAPPED, AND THE WRAPPER IS LOAD-BEARING. Everything below runs
            // on a card that has ALREADY produced a non-finite tensor, i.e.
            // possibly torn weights or a poisoned context, and every reading
            // launches kernels and blocks on .item()/.to(kCPU). If any of them
            // threw, it would leave this function as its OWN type -- a
            // c10::Error, a CUDA OOM, an illegal-memory-access -- and NOT as
            // NonFiniteConditioning. The stage's catch in stage_decomposers.cpp
            // is type-specific, so the cold CLIP reacquire would never run.
            //
            // Worse, if that escaping exception were OOM-shaped, the runner's
            // OOM path keeps this stage's own CLIP-L/CLIP-G alive via
            // keep_set()/sdxl_keep_keys and retries the stage IN PLACE up to
            // twice on the very copies under suspicion -- silently reproducing
            // the warm-weights case this whole mitigation exists to break.
            //
            // So: a broken diagnostic must never suppress or replace the
            // primary signal. Swallow anything it throws and fall through to
            // the NonFiniteConditioning throw regardless.
            try {
            // Everything below runs exactly once, on an encode that has
            // already failed, and never on a healthy one. It exists because
            // the first occurrence (lactose job 31823940) left a log that
            // three independent investigations could not resolve: warm/cold
            // and prompt-content were perfectly confounded, and nothing
            // recorded WHERE in the stack the NaN appeared. These four
            // readings break that confound in a single event.

            // (1) WHICH ENCODER, WHICH CHUNK. The 2048 channels are a
            // concatenation: [0,768) is CLIP-L, [768,2048) is CLIP-G. Chunk
            // c occupies tokens [c*77,(c+1)*77). Naming the first bad
            // (chunk, channel-range) pair identifies the producer DIRECTLY,
            // instead of inferring it from pooled. If only chunk 0 is bad,
            // that matches pooled's chunk-0-only provenance and prompt
            // length is exonerated outright.
            const auto localise = [](const char* side, const torch::Tensor& seq,
                                     int chunks) {
                if (!seq.defined() || seq.dim() != 3 || chunks <= 0) return;
                const int64_t C   = seq.size(2);
                const int64_t per = seq.size(1) / chunks;
                const int64_t cut = std::min<int64_t>(768, C);
                // NaN and inf are DIFFERENT routes to a non-finite tensor (an
                // overflowed weight arrives as inf; poisoned arithmetic as NaN)
                // and the old log printed the literal "NaN" for both, which
                // cost the paren-bomb investigation a cold-reload round trip.
                int reported = 0;
                for (int c = 0; c < chunks && reported < 4; ++c) {
                    const auto sl = seq.slice(1, c * per, (c + 1) * per);
                    // ONE readback per chunk, not four: this runs while the
                    // CLIP LoraScope is held EXCLUSIVELY (see the sync note
                    // on the weight scan below) on an already-unhealthy card.
                    const auto l = sl.slice(2, 0, cut);
                    const auto g = cut < C ? sl.slice(2, cut, C) : l.slice(2, 0, 0);
                    const auto probe = torch::stack({
                        at::isnan(l).sum(), at::isinf(l).sum(),
                        at::isnan(g).sum(), at::isinf(g).sum(),
                    }).to(torch::kCPU);
                    const int64_t* n = probe.data_ptr<int64_t>();
                    const int64_t lnan = n[0], linf = n[1];
                    const int64_t gnan = n[2], ginf = n[3];
                    if (lnan || linf || gnan || ginf) {
                        ++reported;
                        spdlog::error("[encode-tripwire]   {} chunk {}/{}: "
                                      "CLIP-L[0,{}): nan={} inf={}  "
                                      "CLIP-G[{},{}): nan={} inf={}",
                                      side, c, chunks, cut, lnan, linf,
                                      cut, C, gnan, ginf);
                    }
                }
                if (reported == 0)
                    spdlog::error("[encode-tripwire]   {}: sequence itself is "
                                  "finite — only pooled is bad", side);
            };
            // (1b) THE EMPHASIS WEIGHTS THEMSELVES. Host-only re-parse on the
            // failure path (parse_attention is pure string work). max|w| is
            // 1.1^depth, so this single number indicts or exonerates a
            // nesting bomb instantly — the paren-bomb investigation had to
            // pull the prompt from the prod DB to learn it. Numbers only,
            // NEVER prompt text.
            const auto wstats = [](const char* side, const std::string& p) {
                float wmin = std::numeric_limits<float>::infinity();
                float wmax = -std::numeric_limits<float>::infinity();
                for (const auto& f : parse_attention(p)) {
                    // The sentinel is text=="BREAK" AND weight<0 — a bare
                    // weight<0 test would exclude real (x:-0.5) fragments,
                    // and apply_emphasis reasons in fabs(), so match it.
                    if (f.text == "BREAK" && f.weight < 0.0f) continue;
                    const float a = std::fabs(f.weight);
                    wmin = std::min(wmin, a);
                    wmax = std::max(wmax, a);
                }
                if (!std::isfinite(wmin)) {
                    spdlog::error("[encode-tripwire]   {} emphasis weights: "
                                  "none (empty prompt)", side);
                    return;
                }
                spdlog::error("[encode-tripwire]   {} emphasis |weights|: "
                              "min={:.4e} max={:.4e}", side, wmin, wmax);
            };
            wstats("pos", req.positive_prompt);
            wstats("neg", req.negative_prompt);

            localise("pos", pos.sequence, pos.num_chunks);
            localise("neg", neg.sequence, neg.num_chunks);

            // (2) ARE THE RESIDENT WEIGHTS THEMSELVES CORRUPT? The UNet gets
            // a FULL MODULE SCAN on every nan-retry and the text encoders got
            // nothing, which is why "the warm device copy was torn" could
            // never be tested. Clean weights + NaN output = arithmetic;
            // dirty weights = a residency/allocator fault, and that verdict
            // arrives without waiting for the cold-reload retry.
            // ONE SYNC FOR THE WHOLE MODULE, not one per tensor. The obvious
            // form calls .item<bool>() inside the loop, which blocks on the
            // device hundreds of times per encoder — and this runs while the
            // CLIP LoraScope is held EXCLUSIVELY, so every sibling lane on the
            // card wanting a different LoRA stack on these shared copies waits
            // out all of it, on a card that is already unhealthy. Build the
            // per-tensor predicates on device, stack once, read back once.
            const auto scan = [](const char* name, torch::nn::Module& m) {
                std::vector<torch::Tensor> flags;
                std::vector<std::string>   names;
                const auto add = [&](const std::string& key,
                                     const torch::Tensor& t, bool is_buf) {
                    if (!t.defined() || !t.is_floating_point()) return;
                    flags.push_back(at::isfinite(t).all());
                    names.push_back(is_buf ? key + " (buffer)" : key);
                };
                for (const auto& kv : m.named_parameters(true))
                    add(kv.key(), kv.value(), false);
                for (const auto& kv : m.named_buffers(true))
                    add(kv.key(), kv.value(), true);
                const std::size_t n = flags.size();
                std::size_t bad = 0;
                std::string first;
                if (n > 0) {
                    const torch::Tensor all = torch::stack(flags).to(torch::kCPU);
                    const bool* ok = all.data_ptr<bool>();
                    for (std::size_t i = 0; i < n; ++i) {
                        if (!ok[i]) {
                            ++bad;
                            if (first.empty()) first = names[i];
                        }
                    }
                }
                spdlog::error("[encode-tripwire]   {} WEIGHT SCAN: {} float "
                              "tensors, {} non-finite{}. {}",
                              name, n, bad,
                              first.empty() ? std::string()
                                            : (" first='" + first + "'"),
                              bad ? "RESIDENT WEIGHTS ARE CORRUPT — this is a "
                                    "residency/allocator fault, not arithmetic."
                                  : "weights are clean — the NaN is produced by "
                                    "ARITHMETIC, not a torn weight.");
            };
            scan("CLIP-L", *clip_l);
            scan("CLIP-G", *clip_g);

            // (3) REPRODUCIBILITY ON THE SAME WARM WEIGHTS. If a second
            // encode of the same prompt against the same resident copy comes
            // back clean, the first one was corrupted transiently and the
            // fault is in the allocator/stream domain. If it NaNs again, the
            // state is deterministic and the cold reload forced by the stage
            // becomes the discriminator between corrupt-weights and
            // content-dependent arithmetic.
            {
                const auto again = encode_prompt(clip_l, clip_g, bpe_,
                                                 req.positive_prompt,
                                                 (*this).device());
                const bool rep =
                    !at::isfinite(again.sequence).all().item<bool>() ||
                    !at::isfinite(again.pooled).all().item<bool>();
                spdlog::error("[encode-tripwire]   IN-PLACE RE-ENCODE, same warm "
                              "weights, same prompt: {}. {}",
                              rep ? "NaN AGAIN" : "CLEAN",
                              rep ? "Deterministic in the current state — the "
                                    "cold reload on the re-run now separates "
                                    "corrupt-weights from content-dependent "
                                    "arithmetic."
                                  : "TRANSIENT — the same weights encode this "
                                    "prompt correctly one call later, so the "
                                    "first encode was corrupted in flight. "
                                    "Look at the allocator/stream domain, NOT "
                                    "at CLIP numerics.");
            }

            // (4) MAKE IT REPRODUCIBLE OFFLINE. The prompt lives in the prod
            // DB, which is off limits for investigation, so without this the
            // failing input cannot be replayed at all. Hash + length + a
            // bounded preview identify it without dumping user text wholesale.
            // NO PROMPT TEXT. An earlier revision logged a 160-char "preview",
            // which for most real prompts is the WHOLE prompt, in cleartext at
            // ERROR level, for an adult-content workload. The prod DB is
            // already treated as off limits for investigation for exactly that
            // reason; writing the same text into a log everyone greps is not a
            // smaller version of that decision. Hash + length + chunk count is
            // enough to recognise a recurrence and to match the job by id.
            //
            // std::hash is NOT stable across builds or libstdc++ versions, so
            // it correlates occurrences WITHIN one binary only. That is the
            // intended use (is this the same prompt failing again this boot?);
            // for cross-rebuild identity, join on the job id instead.
            spdlog::error("[encode-tripwire]   PROMPT FINGERPRINT: pos hash={:016x} "
                          "len={} chunks={} | neg hash={:016x} len={} chunks={} "
                          "(text deliberately not logged; join on the job id)",
                          std::hash<std::string>{}(req.positive_prompt),
                          req.positive_prompt.size(), pos.num_chunks,
                          std::hash<std::string>{}(req.negative_prompt),
                          req.negative_prompt.size(), neg.num_chunks);
            } catch (const std::exception& de) {
                spdlog::error("[encode-tripwire]   DIAGNOSTIC PASS ITSELF FAILED: "
                              "{} — the readings above are incomplete, but the "
                              "conditioning was still non-finite and the stage "
                              "still fails cold.", de.what());
            } catch (...) {
                spdlog::error("[encode-tripwire]   DIAGNOSTIC PASS ITSELF FAILED "
                              "(non-std exception) — readings incomplete; the "
                              "stage still fails cold.");
            }

            throw NonFiniteConditioning(
                "text encoder produced a non-finite conditioning tensor — "
                "failing the stage at the point of production");
        }
    }
    out.pos_sequence = pos.sequence.detach().cpu();
    out.pos_pooled   = pos.pooled.detach().cpu();
    out.pos_chunks   = pos.num_chunks;
    out.neg_sequence = neg.sequence.detach().cpu();
    out.neg_pooled   = neg.pooled.detach().cpu();
    out.neg_chunks   = neg.num_chunks;
    // Release our HANDLES on the text encoders -- not the modules. They stay
    // resident in the content-addressed cache, so the next encode is a hit; what
    // changes is that they become genuinely evictable.
    //
    // The policy below is unchanged and correct. What was missing is that it
    // could not be carried out: holding a strong member made the cache's unload
    // hook see use_count() > 1 and DECLINE, so "lazily evict if and only if
    // there's a deficit" silently meant "never evict", and the deficit turned
    // into a placement DEFER instead. The last use of clip_l/clip_g is
    // align_chunk_counts above, so this is the correct point to let go.
    (*this).release_clip_handles();

    // Don't unconditionally unload CLIPs here. EXPECTATIONS §3 / §5(2)
    // says "Maximise model residency. Models stay loaded until something
    // else needs the space." The next stage's `ensure_vram_for_stage`
    // will lazily evict CLIPs if and only if there's a deficit — and
    // when it does, it does so via the two-tier reserve_for path with
    // the cost-aware planner, which is strictly better than blind drop.
    //
    // The b0155cd workaround that lived here predated the lazy-eviction
    // path; with that path proven, keeping CLIPs resident enables the
    // scheduler's residency_bonus to co-locate the next same-checkpoint
    // request on this GPU (UNet+LoRA placement requirement, EXPECTATIONS
    // §5).
    return out;
}

// Phase-split other half: take the CPU-side latent + dims from the
// upstream stage, run the VAE decode on THIS pipeline's GPU. The
// `(*this)` here may be a different SDXLPipeline on a different
// device than the one that ran the denoise — the spec's "VAE card"
// (EXPECTATIONS §5(4)).
GeneratedImage
SDXLPipeline::vae_decode_x_final(const torch::Tensor& x_final_cpu,
                                 int width, int height,
                                 const GenerateParams& req)
{
    // Handles released on EVERY exit (audit B2): this phase-split VAE path
    // acquires get_vae's load pin, which nothing on this path released — a
    // held load pin gives the slot pins>0, so forget() DECLINED retirement
    // permanently: the exact D2 class, left open here.
    SDXLPipeline::HandleScope _handles{this};
    apply_vae_dtype(req);
    // Don't unconditionally unload UNet+CLIPs. EXPECTATIONS §5(2)
    // requires "Maximise model residency. Models stay loaded until
    // something else needs the space." The VAE decode's
    // `ensure_vram_for_stage` (called inside sdxl_vae_decode_to_image)
    // will lazily evict via the two-tier reserve_for planner if (and
    // only if) the decode's activation budget actually requires it.
    // Keeping UNet+CLIPs resident here lets the scheduler's
    // residency_bonus co-locate subsequent same-checkpoint requests
    // (UNet+LoRA placement, EXPECTATIONS §5).
    auto x_final = x_final_cpu.to((*this).device(), (*this).inference_dtype());
    // Pass an EMPTY aux finder — the stage scheduler already placed
    // this stage on its chosen GPU based on eviction-aware scoring.
    // Letting sdxl_vae_decode_to_image's internal aux finder re-route
    // mid-stream can land the larger hires latent on a card that
    // doesn't fit it (observed: hires post-denoise UNet+CLIPs+VAE
    // accumulated → aux picks the OTHER card thinking it's roomier,
    // even though that card's true free is lower than reported).
    auto img = sdxl_vae_decode_to_image(
        (*this), x_final,
        req.vae_tile_size,
        req.vae_tile_overlap,
        req.vae_tile_batch,
        /*vae_aux_finder=*/nullptr);
    // Identical post-VAE conversion to sdxl_generate_impl: [-1,1] → uint8 HWC.
    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);

    // Inpaint paste-back (Forge apply_overlay). The DAG runs this decode in a
    // separate stage from init/denoise, so the overlay state can't be carried in
    // locals — recompute it deterministically from req (same blurred mask → same
    // crop the encode used). Restores unmasked pixels exactly and uncrops the
    // full-res patch back into the (output-scaled) crop box. SKIPPED when hires is
    // active (Enhance): the whole-frame base composite + hires refine already
    // yield masked=inpaint + unmasked=original-enhanced; pasting the raw
    // (bilinear-upscaled) original back would un-enhance the unmasked region.
    if (req.hires_upscale <= 1.001f) {
        InpaintPrep ip = prepare_inpaint(req, (*this).device());
        if (ip.active && ip.orig_img.defined() && ip.overlay_mask.defined()) {
            namespace F = torch::nn::functional;
            const int64_t Hout = img_01.size(2), Wout = img_01.size(3);
            auto to_out = [&](const torch::Tensor& t) {
                if (t.size(2) == Hout && t.size(3) == Wout) return t;
                return F::interpolate(t, F::InterpolateFuncOptions()
                    .size(std::vector<int64_t>{Hout, Wout})
                    .mode(torch::kBilinear).align_corners(false));
            };
            auto orig_o = to_out(ip.orig_img).to(img_01.dtype());
            auto mask_o = to_out(ip.overlay_mask).clamp(0.0f, 1.0f).to(img_01.dtype());
            torch::Tensor decoded_full;
            if (ip.full_res) {
                const double sx = double(Wout) / double(req.width);
                const double sy = double(Hout) / double(req.height);
                int ox1 = std::clamp((int)(ip.x1 * sx), 0, (int)Wout - 1);
                int oy1 = std::clamp((int)(ip.y1 * sy), 0, (int)Hout - 1);
                int ox2 = std::clamp((int)(ip.x2 * sx), ox1 + 1, (int)Wout);
                int oy2 = std::clamp((int)(ip.y2 * sy), oy1 + 1, (int)Hout);
                auto patch = F::interpolate(img_01, F::InterpolateFuncOptions()
                    .size(std::vector<int64_t>{oy2 - oy1, ox2 - ox1})
                    .mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f).to(img_01.dtype());
                decoded_full = orig_o.clone();
                decoded_full.slice(2, oy1, oy2).slice(3, ox1, ox2).copy_(patch);
            } else {
                decoded_full = to_out(img_01).to(img_01.dtype());
            }
            img_01 = (orig_o * (1.0 - mask_o) + decoded_full * mask_o).clamp(0.0f, 1.0f);
        }
    }

    auto img_u8 = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();
    auto img_chw = img_u8.squeeze(0).contiguous();
    auto img_hwc = img_chw.permute({1, 2, 0}).contiguous();
    GeneratedImage out;
    out.width  = width;
    out.height = height;
    out.rgb.assign(img_hwc.data_ptr<uint8_t>(),
                   img_hwc.data_ptr<uint8_t>() + (width * height * 3));
    return out;
}

GeneratedImage SDXLPipeline::generate_hires_from_image(const GeneratedImage& base,
                                                       const GenerateParams& req) {
    apply_vae_dtype(req);
    if (req.hires_upscale <= 1.001f) {
        throw std::invalid_argument(
            "generate_hires_from_image called with hires_upscale <= 1");
    }
    return sdxl_generate_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                              upscaler_aux_finder_, req, /*resume_base_image=*/&base);
}

GeneratedImage SDXLPipeline::generate_hires_pre(const GeneratedImage& base,
                                                const GenerateParams& req)
{
    // hires_pre is purely pixel-space: load the base image as a tensor,
    // run RealESRGAN tile-batched on this worker's device, then bicubic
    // to the requested hires target. Returns the upscaled RGB image so
    // it can flow over the StageBus to a hires_post stage on another
    // (possibly different) worker.
    if (req.hires_upscale <= 1.001f) {
        throw std::invalid_argument(
            "generate_hires_pre called with hires_upscale <= 1");
    }
    if (req.hires_upscaler.empty() || req.hires_upscaler == "latent") {
        throw std::invalid_argument(
            "generate_hires_pre requires a pixel-space upscaler (req.hires_upscaler)");
    }
    const auto device = (*this).device();
    const auto dtype  = (*this).inference_dtype();
    // /64, matching the decomposer + hires denoise (latent must be /8 through
    // the UNet's 3 downsamples). Must agree with stage_decomposers.cpp's hw/hh
    // or the vae_encode_hires "resume image dimensions" check mismatches.
    const int hr_width  = static_cast<int>(std::round(req.width  * req.hires_upscale / 64.0)) * 64;
    const int hr_height = static_cast<int>(std::round(req.height * req.hires_upscale / 64.0)) * 64;

    // base image (uint8 H×W×3) → device tensor [1,3,H,W] in [0,1] in dtype.
    if (base.height != req.height || base.width != req.width) {
        throw std::invalid_argument(
            "generate_hires_pre: base image dimensions do not match req");
    }
    auto cpu_u8 = torch::from_blob(
        const_cast<uint8_t*>(base.rgb.data()),
        {base.height, base.width, 3},
        torch::TensorOptions().dtype(torch::kUInt8)).clone();
    auto img01 = cpu_u8.to(device, dtype)
                       .permute({2, 0, 1})
                       .unsqueeze(0)
                       .div(255.0f)
                       .clamp(0.0f, 1.0f);

    // We're standalone — no aux_dev probing, the stage scheduler already
    // routed us to the card it picked. Pass keep={} so ESRGAN can use
    // the maximum available activations budget (we don't need to
    // preserve any SDXL components on this stage).
    auto esrgan = sdxl_esrgan_upscale(
        (*this), img01, req.hires_upscaler,
        req.upscale_tile_batch, /*aux_dev=*/std::nullopt,
        /*keep_components=*/{});
    auto up = std::move(esrgan.img_upscaled);
    up = sdxl_bicubic_to_target(up, hr_height, hr_width);

    // Convert back to GeneratedImage (uint8 row-major H×W×3).
    auto up_u8 = (up * 255.0f).round().to(torch::kUInt8).cpu();   // [1, 3, H, W]
    auto chw = up_u8.squeeze(0).contiguous();
    auto hwc = chw.permute({1, 2, 0}).contiguous();
    GeneratedImage out;
    out.height = hr_height;
    out.width  = hr_width;
    out.rgb.assign(hwc.data_ptr<uint8_t>(),
                   hwc.data_ptr<uint8_t>() + (hr_width * hr_height * 3));
    return out;
}

// Phase-split hires step 1: take the ESRGAN-upscaled RGB image, run
// the VAE encode (matching what generate_hires_post does internally
// up to and including x_hr = z_scaled), bail before noise-add. Returns
// the x_hr latent on CPU + the hires dimensions so the downstream
// SdxlDenoiseStage can resume on a possibly-different GPU.
SDXLPipeline::HiresEncodeResult
SDXLPipeline::hires_vae_encode_only(const GeneratedImage& upscaled,
                                    const GenerateParams& req,
                                    const EncodedPrompts* pre)
{
    apply_vae_dtype(req);
    if (req.hires_upscale <= 1.001f) {
        throw std::invalid_argument(
            "hires_vae_encode_only called with hires_upscale <= 1");
    }
    SdxlSplitDecodeOut split;
    split.skip_after_hires_encode = true;
    // Same hydration as hires_denoise_only. This phase returns at the
    // phase-split exit before the conditioning is ever read, so a local
    // encode here is pure waste — but sdxl_generate_impl's Stage 1 runs
    // unconditionally, and without `pre` it re-loaded both CLIPs, re-applied
    // the at-output LoRA stack and re-encoded every chunk (32 s on a
    // 123-chunk prompt, billed as VAE_ENCODE compute). The fast path's own
    // guards (regional / advanced-cond) still force the local encode where
    // the precomputed tensors would be wrong.
    SdxlPreEncodedIn pin{};
    if (pre && pre->pos_sequence.defined() && pre->neg_sequence.defined()) {
        pin.pos_sequence = pre->pos_sequence;
        pin.pos_pooled   = pre->pos_pooled;
        pin.pos_chunks   = pre->pos_chunks;
        pin.neg_sequence = pre->neg_sequence;
        pin.neg_pooled   = pre->neg_pooled;
        pin.neg_chunks   = pre->neg_chunks;
    }
    (void)sdxl_generate_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                             upscaler_aux_finder_, req,
                             /*resume_base_image=*/&upscaled,
                             /*resume_image_pre_upscaled=*/true,
                             &split,
                             pin.valid() ? &pin : nullptr);
    HiresEncodeResult out;
    out.x_hr_pre_noise = split.x_hr_pre_noise;
    out.hr_width       = split.width;
    out.hr_height      = split.height;
    return out;
}

// Phase-split hires step 2: take the x_hr latent from upstream,
// run noise-add + UNet denoise loop, bail before final VAE decode.
// Returns x_final on CPU. The downstream SdxlVaeDecodeFinalHiresStage
// can then call vae_decode_x_final (shared with the non-hires path).
//
// `hr_width`/`hr_height` are passed alongside x_hr_cpu because they
// can't be inferred safely from the latent shape — request validation
// inside sdxl_generate_impl wants the user's claimed dims.
SDXLPipeline::PreDecodeResult
SDXLPipeline::hires_denoise_only(const torch::Tensor& x_hr_cpu,
                                 int hr_width, int hr_height,
                                 const GenerateParams& req,
                                 const EncodedPrompts* pre)
{
    if (req.hires_upscale <= 1.001f) {
        throw std::invalid_argument(
            "hires_denoise_only called with hires_upscale <= 1");
    }
    SdxlSplitDecodeOut split;
    split.skip_decode = true;
    SdxlHiresLatentResume hr;
    hr.x_hr_cpu  = x_hr_cpu;
    hr.hr_width  = hr_width;
    hr.hr_height = hr_height;
    // resume_base_image still needs a valid pointer to satisfy the
    // resume-mode check, but the hires_resume short-circuit skips
    // every use of resume_base_image's pixel content. We pass a
    // tiny stub image at the hires resolution so the dimension
    // validation inside the resume block passes.
    GeneratedImage stub;
    stub.width  = hr_width;
    stub.height = hr_height;
    stub.rgb.assign(static_cast<std::size_t>(hr_width) * hr_height * 3, 0);
    // Hydrate the SdxlPreEncodedIn from the public EncodedPrompts.
    // The skip-encode fast path inside sdxl_generate_impl gates on
    // non-regional + no CLIP-LoRAs; pre is silently ignored in those
    // cases (encode runs locally).
    SdxlPreEncodedIn pin{};
    if (pre && pre->pos_sequence.defined() && pre->neg_sequence.defined()) {
        pin.pos_sequence = pre->pos_sequence;
        pin.pos_pooled   = pre->pos_pooled;
        pin.pos_chunks   = pre->pos_chunks;
        pin.neg_sequence = pre->neg_sequence;
        pin.neg_pooled   = pre->neg_pooled;
        pin.neg_chunks   = pre->neg_chunks;
    }
    (void)sdxl_generate_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                             upscaler_aux_finder_, req,
                             /*resume_base_image=*/&stub,
                             /*resume_image_pre_upscaled=*/true,
                             &split,
                             pin.valid() ? &pin : nullptr,
                             &hr);
    PreDecodeResult out;
    out.x_final = split.x_final;
    out.width   = split.width;
    out.height  = split.height;
    return out;
}

namespace {

// Per-LoRA-stack equality. Order matters (LoRAs are applied as a sequence).
bool lora_stacks_match(const std::vector<LoraRequest>& a,
                       const std::vector<LoraRequest>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].name != b[i].name) return false;
        // Float-equality is fine here: scales come from the same query-string
        // parse, so identical strings → identical bits.
        if (a[i].scale != b[i].scale) return false;
    }
    return true;
}

}  // namespace

std::vector<GeneratedImage>
SDXLPipeline::generate_batch(const std::vector<GenerateParams>& reqs) {
    if (!reqs.empty()) apply_vae_dtype(reqs.front());  // batch shares dtype
    return sdxl_generate_batch_impl((*this), bpe_, aux_finder_, vae_aux_finder_,
                                     upscaler_aux_finder_, reqs);
}

// §7.10.7 authoritative batch-compatibility predicate — pipeline-instance-free so
// the SCHEDULER coalescer groups by the EXACT same rules the executor's batched
// forward enforces (no parallel/looser signature can let incompatible reqs fuse
// and get silently coerced onto reqs[0]'s settings). Only SDXL batches in v1; other
// families never fuse. Per-sample seed / prompt / negative_prompt / cfg_scale are
// intentionally NOT compared (the batched mix handles them per-row).
bool generate_needs_advanced_cond(const GenerateParams& p) {
    // Mirrors what sdxl_generate_impl derives at its top. Factored out because
    // TWO places need the same answer and they had silently diverged: the
    // single-shot path serves regional and advanced-conditioning prompts with
    // dedicated branches, while sdxl_generate_batch_impl has neither — it calls
    // plain encode_prompt on the raw string and runs one 2N-wide CFG pass. The
    // batch PREDICATE never inspected the prompts at all, so its stated contract
    // ("nothing incompatible can fuse") had a hole exactly the shape of every
    // prompt feature this pipeline supports.
    // TOTAL — this function must never throw, and that is not defensive
    // programming, it is a hard requirement of where it is called from.
    // parse_composable() throws past kMaxComposableSubprompts, and this
    // predicate runs inside SchedulerDriver::loop's fusion coalescer, which has
    // no try/catch around it: an exception there unwinds out of loop() into the
    // thread-entry net, which logs "NO further work will be scheduled" and lets
    // the scheduler thread exit — every job in the daemon then wedges in Queued
    // until a restart. One 33-AND prompt would do it, and because the predicate
    // is evaluated on BOTH sides of a comparison, that one prompt poisons every
    // pairing it takes part in.
    //
    // "true" is the correct answer for a prompt the parser rejects: it means
    // "needs the advanced-cond path, do not fuse", which is exactly right for
    // something that cannot even be parsed. The single-shot path is NOT made
    // total — its own parse_composable a few hundred lines up still throws and
    // still fails that one job with a real message, which is where a bad prompt
    // should surface.
    try {
        if (detect_regional_keywords(p.positive_prompt)) return true;
        const int sched_steps = p.steps > 0 ? p.steps : 1;
        auto subs = parse_composable(p.positive_prompt);
        if (subs.size() > 1) return true;
        for (const auto& s : subs) {
            if (std::abs(s.weight - 1.0f) > 1e-6f) return true;
            if (parse_prompt_schedule(s.text, sched_steps).size() > 1) return true;
        }
        return parse_prompt_schedule(p.negative_prompt, sched_steps).size() > 1;
    } catch (const std::exception& e) {
        spdlog::debug("advanced-cond predicate: prompt rejected by the parser ({}) "
                      "— treating as not fusable", e.what());
        return true;
    }
}

bool generate_params_can_batch(ModelFamily fam, const GenerateParams& a, const GenerateParams& b) {
    if (fam != ModelFamily::SDXL)     return false;
    // Regional / composable-AND / scheduled / weighted prompts: refuse. The
    // batched executor has no branch for any of them, so fusing one would drop
    // the feature silently — `[a|b]` alternation degrades to the literal token
    // stream at 0.909 weight (parse_attention reads '[' as de-emphasis), and an
    // AND-composed prompt loses every subprompt but the concatenation. Checked
    // on BOTH sides: a compatible peer must not drag an incompatible one in.
    if (generate_needs_advanced_cond(a) || generate_needs_advanced_cond(b)) return false;
    if (a.model      != b.model)      return false;
    if (a.width      != b.width)      return false;
    if (a.height     != b.height)     return false;
    if (a.steps      != b.steps)      return false;
    if (a.prediction != b.prediction) return false;
    if (a.zsnr       != b.zsnr)       return false;
    // Different sampler or scheduler → different sigma schedule + different
    // per-step update math → batching would silently coerce one of them.
    if (parse_sampler(a.sampler)   != parse_sampler(b.sampler))   return false;
    if (parse_scheduler(a.scheduler) != parse_scheduler(b.scheduler)) return false;
    // Hires fix in v1: refuse to batch (different reqs may hit different paths).
    if (a.hires_upscale > 1.001f || b.hires_upscale > 1.001f) return false;
    // img2img / inpaint in v1: refuse to batch outright. sdxl_generate_batch_impl
    // builds the batch latent from per-sample noise ONLY — it never consults
    // init_image / init_mask / denoising_strength (nor the inpaint fill/blur/
    // full-res/mask-invert/soft-inpaint state that the img2img+inpaint forward
    // consumes). Fusing an init-bearing job would silently coerce it onto the
    // txt2img path (or onto another job's init state) → wrong image. txt2img
    // fuses with txt2img only; any init_image/init_mask on either side blocks.
    if (!a.init_image.empty() || !b.init_image.empty()) return false;
    if (!a.init_mask.empty()  || !b.init_mask.empty())  return false;
    if (a.vae_tile_size    != b.vae_tile_size)    return false;
    if (a.vae_tile_overlap != b.vae_tile_overlap) return false;
    if (!lora_stacks_match(a.loras, b.loras))     return false;
    // VAE source must agree — the pipeline only binds one bundle per batch,
    // so different overrides can't be served together.
    if (a.vae_override != b.vae_override) return false;
    if (a.vae_dtype != b.vae_dtype) return false;
    // DeepCache: sdxl_generate_batch_impl has NO feature-reuse branch — it never
    // builds a UNetCache — so a fused member silently runs at full cost with no
    // caching. DeepCache is an APPROXIMATION, so that is an output change, not
    // just a slowdown: a caller who asked for cache_interval=2 gets a different
    // image from the one the single path would produce.
    //
    // Refuse to fuse anything that asked for it, rather than fusing and
    // dropping it. The default is 1 (off), so this costs nothing on the common
    // path and only excludes requests that explicitly opted in.
    if (a.cache_interval > 1 || b.cache_interval > 1) return false;
    return true;
}

bool SDXLPipeline::can_batch(const GenerateParams& a, const GenerateParams& b) const {
    return generate_params_can_batch(ModelFamily::SDXL, a, b);
}

// (detect_sdxl_markers REMOVED — zero callers.)

}  // namespace foxburrow
