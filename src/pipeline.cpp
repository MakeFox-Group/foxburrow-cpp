#include "foxburrow/plan_access.hpp"
#include "foxburrow/sdxl_vae_execution.hpp"
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include <c10/util/ScopeExit.h>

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

#include "foxburrow/weight_source.hpp"
#include "foxburrow/weights.hpp"

#include <set>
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
using InpaintPrep = PreparedInpaint;

InpaintPrep prepare_inpaint(const GenerateParams& req, torch::Device device) {
    if (device.is_cuda() || device.is_meta()) {
        if (!req.prepared_inpaint)
            throw std::logic_error("inpaint GPU operation preceded CPU image preparation");
        auto result = *req.prepared_inpaint;
        if (result.active) {
            result.orig_img = transfer_prepared_tensor(result.orig_img, device);
            result.overlay_mask = transfer_prepared_tensor(result.overlay_mask, device);
            result.mask_proc = transfer_prepared_tensor(result.mask_proc, device);
        }
        return result;
    }
    InpaintPrep p;
    if (req.init_image.empty() || req.init_mask.empty()) return p;
    const int W = req.width, H = req.height;
    auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
    // (a host picture: its sizes are data, read plainly)
    auto picture = fb::weight_sizes(img_hwc);
    if (picture[2] == 4)      img_hwc = img_hwc.slice(2, 0, 3).contiguous();
    else if (picture[2] == 1) img_hwc = img_hwc.expand({picture[0], picture[1], 3}).contiguous();
    if (picture[0] != H || picture[1] != W) img_hwc = lanczos_resize_u8(img_hwc, H, W);

    auto mh = decode_image_bytes(req.init_mask, /*prefer_rgba=*/false);
    // `> 1`, not `>= 3`: a 2-channel grey+alpha PNG is a legal mask and was NOT
    // collapsed, so it reached the downstream single-channel math with two
    // channels and the job failed. Every Anima mask site already uses this test.
    const auto mask_sizes = fb::weight_sizes(mh);   // (a host mask)
    if (mask_sizes[2] > 1) mh = mh.slice(2, 0, 1).contiguous();
    if (mask_sizes[0] != H || mask_sizes[1] != W)
        mh = lanczos_resize_u8(mh.expand({mask_sizes[0], mask_sizes[1], 3}).contiguous(), H, W)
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
    if (req.inpaint_full_res && req.hires_upscale <= 1.001f) {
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

std::shared_ptr<const PreparedInpaint> prepare_sdxl_inpaint_host(const GenerateParams& req,
    c10::ScalarType dtype) {
    auto prepared = std::make_shared<PreparedInpaint>(prepare_inpaint(req, torch::kCPU));
    if (req.init_image.empty() || (req.hires_upscale > 1.001f && req.init_mask.empty())) return prepared;
    if (!prepared->img_proc_hwc.defined()) {
        auto pixels = decode_image_bytes(req.init_image, false);
        const auto picture = fb::weight_sizes(pixels);   // (a host picture)
        if (picture[2] == 4) pixels = pixels.slice(2, 0, 3).contiguous();
        else if (picture[2] == 1) pixels = pixels.expand({picture[0], picture[1], 3}).contiguous();
        if (picture[0] != req.height || picture[1] != req.width)
            pixels = lanczos_resize_u8(pixels, req.height, req.width);
        prepared->img_proc_hwc = std::move(pixels);
    }
    auto image = prepared->img_proc_hwc.to(torch::kFloat32).div_(255.0f)
        .permute({2, 0, 1}).contiguous().unsqueeze(0).to(dtype);
    if (prepared->active && req.inpaint_fill == 0)
        image = masking_fill(image, prepared->mask_proc.to(dtype), true);
    prepared->encode_image = std::move(image);
    return prepared;
}

PreparedSdxlPrompt prepare_sdxl_prompt_literal(const std::string& text, const ClipBPE& tokenizer) {
    // One fragment at weight 1: brackets stay the characters they are.
    const std::vector<PromptFragment> fragments{{text, 1.0f}};
    PreparedSdxlPrompt entry;
    entry.clip_l = build_chunks(fragments, tokenizer, PadTokenPolicy::EOS);
    entry.clip_g = build_chunks(fragments, tokenizer, PadTokenPolicy::Zero);
    if (entry.clip_l.size() != entry.clip_g.size() || entry.clip_l.empty())
        throw std::logic_error("CLIP preparation chunk layout mismatch");
    return entry;
}

void require_computable_guidance(const GenerateParams& req) {
    if (detect_regional_keywords(req.positive_prompt)) return;
    std::vector<ComposableSubprompt> parts;
    // (a prompt the parser itself refuses is refused where it is prepared,
    // with the parser's own message)
    try { parts = parse_composable(req.positive_prompt); } catch (const std::exception&) { return; }
    require_computable_weights(parts, req.cfg_scale);
}

std::shared_ptr<const std::vector<SdxlPromptEmbedding>> sdxl_bundled_embeddings(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack) {
    constexpr std::string_view kPrefix = "bundle_emb.";
    auto found = std::make_shared<std::vector<SdxlPromptEmbedding>>();
    std::set<std::string> seen;
    for (const auto& [bag, scale] : stack) {
        (void)scale;   // an embedding is a word, not a strength: the LoRA's weight does not scale it
        if (!bag) continue;
        const WeightSource source(*bag);
        for (const auto& key : bag->keys()) {
            constexpr std::string_view kLeft = ".clip_l";
            if (key.compare(0, kPrefix.size(), kPrefix) != 0 || key.size() <= kPrefix.size() + kLeft.size() ||
                key.compare(key.size() - kLeft.size(), kLeft.size(), kLeft) != 0) continue;
            const auto name = key.substr(kPrefix.size(), key.size() - kPrefix.size() - kLeft.size());
            if (!seen.insert(name).second) continue;
            const std::string right_key = std::string(kPrefix) + name + ".clip_g";
            if (!source.get(right_key)) {
                spdlog::warn("[lora] bundled embedding '{}' of '{}' has no CLIP-G vectors (not an SDXL embedding); left out",
                             name, bag->label());
                continue;
            }
            SdxlPromptEmbedding embedding;
            embedding.name = name;
            const auto left = source.materialize(key), right = source.materialize(right_key);
            // A bag that describes the file without holding it has shapes and
            // no values: an embedding read from one would be noise.
            if (left.is_meta() || right.is_meta())
                throw std::logic_error("bundled embedding '" + name + "' of '" + bag->label() +
                                       "' was offered to prompt preparation without its values");
            embedding.clip_l = left.to(torch::kCPU, torch::kFloat32).contiguous();
            embedding.clip_g = right.to(torch::kCPU, torch::kFloat32).contiguous();
            const auto l_sizes = fb::weight_sizes(embedding.clip_l), g_sizes = fb::weight_sizes(embedding.clip_g);
            if (l_sizes.size() != 2 || g_sizes.size() != 2 || l_sizes[1] != 768 ||
                g_sizes[1] != 1280 || l_sizes[0] != g_sizes[0] || l_sizes[0] < 1) {
                spdlog::warn("[lora] bundled embedding '{}' of '{}' does not fit SDXL's two encoders ({} / {}); left out",
                             name, bag->label(), fb::sizes_text(embedding.clip_l), fb::sizes_text(embedding.clip_g));
                continue;
            }
            spdlog::info("[lora] '{}' bundles the embedding '{}' ({} vector(s)): a prompt that names it uses it",
                         bag->label(), name, fb::weight_sizes(embedding.clip_l)[0]);
            found->push_back(std::move(embedding));
        }
    }
    return found->empty() ? nullptr : found;
}

std::shared_ptr<const PreparedSdxlPrompts> prepare_sdxl_prompts_host(
    const GenerateParams& req, const ClipBPE& tokenizer, bool weights_used,
    std::shared_ptr<const std::vector<SdxlPromptEmbedding>> embeddings) {
    auto prepared = std::make_shared<PreparedSdxlPrompts>();
    // The names as this tokenizer spells them: the prompt is searched in tokens.
    std::vector<PromptEmbedding> named;
    if (embeddings)
        for (const auto& embedding : *embeddings)
            named.push_back({tokenizer.encode(embedding.name), static_cast<int>(fb::weight_sizes(embedding.clip_l)[0])});
    const auto add = [&](const std::string& text) {
        if (prepared->by_text.count(text)) return;
        const auto fragments = parse_attention(text);
        auto& entry = prepared->by_text[text];
        entry.clip_l = build_chunks(fragments, tokenizer, PadTokenPolicy::EOS, named);
        entry.clip_g = build_chunks(fragments, tokenizer, PadTokenPolicy::Zero, named);
        for (const auto& chunk : entry.clip_l)
            if (!chunk.overrides.empty()) { entry.embeddings = embeddings; break; }
        if (entry.clip_l.size() != entry.clip_g.size() || entry.clip_l.empty())
            throw std::logic_error("CLIP preparation chunk layout mismatch");
    };
    add(""); add(req.positive_prompt); add(req.negative_prompt);
    const auto base_steps = std::max(1, req.steps);
    const auto hires_steps = req.hires_steps > 0 ? req.hires_steps : req.steps;
    const auto scheduled = [&](const std::string& text) {
        for (const auto& part : parse_prompt_schedule(text, base_steps)) add(part.text);
        for (const auto& part : parse_prompt_schedule(text, hires_steps, base_steps, 1.0)) add(part.text);
    };
    scheduled(req.negative_prompt);
    const auto parts = parse_composable(req.positive_prompt);
    // (refused here, on the host. Not for a regional prompt, whose parts'
    // weights are not used; nor for a caller whose prompts are not guided by
    // them at all: a training job's preview prompts.)
    if (weights_used && !detect_regional_keywords(req.positive_prompt))
        require_computable_weights(parts, req.cfg_scale);
    for (const auto& part : parts) scheduled(part.text);
    if (detect_regional_keywords(req.positive_prompt) && req.regional_mode != "off") {
        const auto regions = parse_regional_prompt(req.positive_prompt, req.negative_prompt);
        add(regions.base_prompt);
        for (const auto& region : regions.regions) { add(region.prompt); add(region.negative); }
    }
    return prepared;
}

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
// Convert a vector<int32_t> of token ids into a [1, T] int64 tensor on device.
torch::Tensor ids_to_tensor(const std::vector<int32_t>& ids, torch::Device device) {
    std::vector<int64_t> v(ids.begin(), ids.end());
    auto t = torch::from_blob(v.data(), {1, static_cast<int64_t>(v.size())},
                              torch::TensorOptions().dtype(torch::kLong)).clone();
    return transfer_prepared_tensor(t, device);
}

// The two tensors that put a chunk's textual-inversion vectors in place of
// its token embeddings: `keep` [1, 77, 1] is 0 at an overridden slot and 1
// elsewhere, `replace` [1, 77, hidden] holds the vector there and 0 elsewhere,
// so the encoder computes embedding * keep + replace. Undefined when the chunk
// overrides nothing. Built on the host and sent once per chunk.
struct ChunkOverride {
    torch::Tensor keep, replace;
};
ChunkOverride chunk_override(const PromptChunk& chunk, const std::vector<SdxlPromptEmbedding>* embeddings,
                             bool clip_g, torch::Device device, c10::ScalarType dtype) {
    if (chunk.overrides.empty()) return {};
    if (!embeddings) throw std::logic_error("prompt chunk overrides have no embeddings");
    const auto slots = static_cast<int64_t>(chunk.tokens.size());
    const int64_t hidden = clip_g ? 1280 : 768;
    auto keep = torch::ones({1, slots, 1}, torch::kFloat32);
    auto replace = torch::zeros({1, slots, hidden}, torch::kFloat32);
    for (const auto& entry : chunk.overrides) {
        const auto& embedding = embeddings->at(static_cast<std::size_t>(entry.embedding));
        const auto& vectors = clip_g ? embedding.clip_g : embedding.clip_l;
        keep[0][entry.slot][0] = 0.0f;
        replace[0][entry.slot].copy_(vectors[entry.row]);
    }
    return {transfer_prepared_tensor(keep.to(dtype), device), transfer_prepared_tensor(replace.to(dtype), device)};
}

// Run CLIP-L over a chunk; returns penultimate hidden state [1, 77, 768].
torch::Tensor encode_clip_l_chunk(CLIPLEncoder& clip, const PromptChunk& chunk, torch::Device device,
                                  const std::vector<SdxlPromptEmbedding>* embeddings) {
    auto input_ids = ids_to_tensor(chunk.tokens, device);
    const auto override = chunk_override(chunk, embeddings, /*clip_g=*/false, device,
                                         clip->embeddings->token_embedding->weight.scalar_type());
    return clip->forward(input_ids, /*return_layer=*/-2, override.keep, override.replace);
}

// Run CLIP-G over a chunk; returns {penultimate [1,77,1280], pooled [1,1280]}.
std::pair<torch::Tensor, torch::Tensor>
encode_clip_g_chunk(CLIPGEncoder& clip, const PromptChunk& chunk, torch::Device device,
                    const std::vector<SdxlPromptEmbedding>* embeddings) {
    auto input_ids = ids_to_tensor(chunk.tokens, device);
    const auto override = chunk_override(chunk, embeddings, /*clip_g=*/true, device,
                                         clip->token_embedding->weight.scalar_type());
    return clip->forward(input_ids, /*return_layer=*/-2, override.keep, override.replace);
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
// Where the weights differ within the chunk, a ratio the weights cannot
// account for is replaced by one that cannot cancel (see `sound` below).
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

    auto w_host = torch::from_blob(
        wv.data(),
        {static_cast<int64_t>(wv.size())},
        torch::TensorOptions().dtype(torch::kFloat32))
        .clone();
    auto w = transfer_prepared_tensor(w_host, z.device());  // Keep fp32 emphasis weights.

    const auto  zf        = z.to(torch::kFloat32);
    const float orig_mean = transfer_prepared_scalar<float>(
        reduce_fp32(zf.contiguous(), -1, Fp32Reduction::Mean));
    auto        zw        = zf * w.unsqueeze(0).unsqueeze(-1);   // fp32 throughout
    const float new_mean  = transfer_prepared_scalar<float>(
        reduce_fp32(zw.contiguous(), -1, Fp32Reduction::Mean));

    // The mean can still land near zero (SDXL penultimate outputs are roughly
    // zero-centered), which is what the 1e-4 skip is for. Make every rejection
    // EXPLICIT: the old form relied on NaN comparing false at the 1e-4 test and
    // never reached the isfinite() check below it, and it admitted ratio == 0
    // (from an infinite mean), which then manufactured NaN via inf*0.
    const float ratio = orig_mean / new_mean;

    // The renorm exists to take the weights' common factor back out, but it
    // reads that factor off two SIGNED means. Each is a difference of large
    // terms (the BOS row against the rest), and when the unweighted one
    // cancels to almost nothing the ratio is no longer about the weights: it
    // can be any size, or negative. Measured 2026-11-22 (prod job 34657010,
    // CLIP-L, twelve LoRAs of which three move the encoder, a 75-token chunk
    // nested 10 deep): mean -5.2e-05 -> +2.7e-03, ratio -0.019, so the chunk
    // reached the UNet negated at a twentieth of its size and the picture was
    // a blank white square; 71 of that user's 8,279 jobs that month. A1111's
    // formula gives the same number (reproduced in plain PyTorch to three
    // figures); ComfyUI has no renorm at all.
    //
    // `sound` is the same quotient with nothing to cancel: each token row's
    // sum taken by magnitude. Where the rows share a sign it IS A1111's
    // ratio; on an encoder no LoRA has moved, A1111's sits at 0.72-0.98 of it
    // (the BOS row's sum has the other sign). A1111's ratio is kept, bit for
    // bit, while it is within a factor of two of `sound`, and `sound` stands
    // in for it otherwise: also where the old code skipped the renorm (mean
    // under 1e-4) and left the chunk at its full weighted size.
    //
    // The window of two is a measured one, not a derived one: a ratio outside
    // it can only come from cancellation, but so, less badly, can one inside
    // it, and a prompt whose A1111 ratio was (say) four times `sound` and
    // drew well loses that ratio here.
    //
    // A chunk whose weights are all alike has nothing to read: its ratio is
    // one over the weight whatever the means are, bar their rounding, and it
    // is left exactly as it was (no row sums, no word in the log).
    float sound = 0.0f;
    if (emphasis_reads_token_rows(weights)) {   // positive, not uniform, not scaled down above
        std::vector<float> rows(wv.size(), 0.0f);
        {
            const auto sums = transfer_prepared_tensor(
                reduce_fp32(zf.contiguous(), 2, Fp32Reduction::Sum).contiguous(),
                torch::Device(torch::kCPU)).reshape({-1});
            if (fb::weight_numel(sums) != static_cast<int64_t>(rows.size()) || sums.scalar_type() != torch::kFloat32)
                throw std::logic_error("emphasis: the token rows' sums do not match the weights");
            std::memcpy(rows.data(), sums.data_ptr<float>(), rows.size() * sizeof(float));
        }
        double plain = 0.0, weighted = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const double magnitude = std::fabs(static_cast<double>(rows[i]));
            plain    += magnitude;
            weighted += magnitude * static_cast<double>(wv[i]);
        }
        const double quotient = plain / weighted;
        if (std::isfinite(quotient) && quotient > 0.0) sound = static_cast<float>(quotient);
    }
    constexpr float kRenormAgreement = 2.0f;
    const bool a1111_usable = std::isfinite(new_mean) && std::abs(new_mean) > 1e-4f &&
                              std::isfinite(ratio)    && ratio != 0.0f;
    if (sound > 0.0f &&
        !(a1111_usable && ratio >= sound / kRenormAgreement && ratio <= sound * kRenormAgreement)) {
        spdlog::warn("[emphasis] renorm ratio {:.4g} (mean {:.4e} -> {:.4e}, shape {}) is not the "
                     "weights' doing: {:.4g} used", ratio, orig_mean, new_mean, fb::sizes_text(z), sound);
        zw = zw * sound;
    } else if (a1111_usable) {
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

EncodedSide encode_prepared_prompt(CLIPLEncoder& clip_l, CLIPGEncoder& clip_g,
                          const PreparedSdxlPrompt& prepared, torch::Device device) {
    const auto& chunks_l = prepared.clip_l;
    const auto& chunks_g = prepared.clip_g;
    if (chunks_l.empty() || chunks_l.size() != chunks_g.size())
        throw std::logic_error("prepared CLIP chunk counts differ");
    const int N = static_cast<int>(chunks_l.size());

    std::vector<torch::Tensor> l_pieces;
    std::vector<torch::Tensor> g_pieces;
    torch::Tensor first_pooled;

    for (int i = 0; i < N; ++i) {
        auto z_l = encode_clip_l_chunk(clip_l, chunks_l[i], device, prepared.embeddings.get());
        auto [z_g, p_g] = encode_clip_g_chunk(clip_g, chunks_g[i], device, prepared.embeddings.get());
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
    std::string bad;
    auto flag = torch::full({1}, std::numeric_limits<int>::max(),
        torch::TensorOptions().dtype(torch::kInt32).device(device));
    for (const auto& [name, value] : ts) {
        if (!value.defined() || !value.is_floating_point()) continue;
        if (!value.is_meta()) {
            flag.fill_(std::numeric_limits<int>::max());
            fp8::nan_flag_first(value, 0, flag);
            if (transfer_prepared_scalar<int>(flag) != std::numeric_limits<int>::max()) {
                if (!bad.empty()) bad += ", ";
                bad += name;
            }
        }
    }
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

// A denoise stage produces a latent for its independently scheduled VAE consumer.
struct SdxlSplitDecodeOut {
    torch::Tensor x_final;
    int width = 0;
    int height = 0;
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
using SdxlPreEncodedIn = SDXLPipeline::EncodedPrompts;

static GeneratedImage sdxl_generate_impl(SDXLPipeline& mgr,
                                         const GenerateParams& req_in,
                                         SdxlSplitDecodeOut* split_out = nullptr,
                                         const SdxlPreEncodedIn* pre = nullptr,
                                         const SdxlHiresLatentResume* hires_resume = nullptr,
                                         const torch::Tensor& initial_latent_input = {},
                                         SDXLUNet* metadata_unet = nullptr,
                                         int metadata_batch_width = 1,
                                         const plan::Shape* metadata_latent_hw = nullptr);

}  // anonymous namespace

namespace {
GeneratedImage sdxl_generate_impl(SDXLPipeline& mgr,
                                  const GenerateParams& req_in,
                                  SdxlSplitDecodeOut* split_out,
                                  const SdxlPreEncodedIn* pre,
                                  const SdxlHiresLatentResume* hires_resume,
                                  const torch::Tensor& initial_latent_input, SDXLUNet* metadata_unet,
                                  int metadata_batch_width, const plan::Shape* metadata_latent_hw) {
    // Handles released on EVERY exit, throws included (D2). The staged
    // mid-function releases stay — they free bytes earlier on success; this
    // guarantees the floor.
    SDXLPipeline::HandleScope _handles{&mgr};
    GenerateParams req = req_in;  // local copy we may patch with auto-detected defaults
    const bool resume_mode = hires_resume && hires_resume->valid();
    if (!split_out) throw std::logic_error("SDXL denoise requires an output destination");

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
    if (!req.resolved_loras.empty())
        throw std::logic_error("SDXL LoRA stack was not baked during CPU preparation");
    const std::string unet_at_output_sig;
    LoraScope unet_access;
    // Declared here, engaged where the CLIP factors are applied below. They
    // must outlive the ENCODE, not just the apply: the factors sit in the
    // weights until replaced, so releasing after apply() would let another lane
    // rewrite them mid-encode.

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
    const auto device = mgr.device();
    const auto dtype  = mgr.inference_dtype();
    const int execution_batch = metadata_unet ? std::max(1, metadata_batch_width) : 1;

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
    if (!prompt_is_regional) require_computable_weights(pos_subs, req.cfg_scale);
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

    if (!pre || !pre->valid())
        throw std::logic_error("SDXL denoise requires completed conditioning stage");
    std::unordered_map<std::string, EncodedSide> prepared_on_device;
    const auto encoded_for = [&](const std::string& text) -> EncodedSide {
        if (const auto found = prepared_on_device.find(text); found != prepared_on_device.end())
            return found->second;
        const auto found = pre->by_text.find(text);
        if (found == pre->by_text.end()) throw std::logic_error("undeclared SDXL conditioning text");
        if (auto* planning = MetaOperatorPlanningScope::current()) {
            planning->plan().initial_h2d_bytes = checked_resource_add(planning->plan().initial_h2d_bytes,
                checked_resource_add(fb::weight_bytes(found->second.sequence), fb::weight_bytes(found->second.pooled)));
        }
        EncodedSide side{transfer_prepared_tensor(found->second.sequence.to(dtype), device),
                         transfer_prepared_tensor(found->second.pooled.to(dtype), device), found->second.num_chunks};
        prepared_on_device.emplace(text, side);
        return side;
    };
    const auto pad_side = [&](EncodedSide& side, int target) {
        if (side.num_chunks >= target) return;
        const auto empty = encoded_for("");
        std::vector<torch::Tensor> pieces{side.sequence};
        for (int n = side.num_chunks; n < target; ++n) pieces.push_back(empty.sequence);
        side.sequence = torch::cat(pieces, 1);
        side.num_chunks = target;
    };
    RegionalPromptResult rp_parsed;
    if (prompt_is_regional && req.regional_mode != "off")
        rp_parsed = parse_regional_prompt(req.positive_prompt, req.negative_prompt);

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
            if (!cache.count(t)) cache.emplace(t, encoded_for(t));
        };
        for (auto& e : neg_sched0) touch(e.text);
        for (auto& ps : pos_sched0) for (auto& e : ps) touch(e.text);
        for (auto& e : neg_hr) touch(e.text);
        for (auto& ps : pos_hr) for (auto& e : ps) touch(e.text);

        // Pad all to a common chunk count BEFORE wiring (so copies are padded).
        int target = 0;
        for (auto& kv : cache) target = std::max(target, kv.second.num_chunks);
        for (auto& kv : cache) pad_side(kv.second, target);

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
        pos = encoded_for(req.positive_prompt);
        neg = encoded_for(req.negative_prompt);
        const auto target = std::max(pos.num_chunks, neg.num_chunks);
        pad_side(pos, target); pad_side(neg, target);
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
                encoded_for(r.prompt));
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
            base_side = encoded_for(rp_parsed.base_prompt);

        // Align all positive regions to the same chunk count. The base layer
        // participates in the max: it is concatenated against the same token
        // axis, so a longer base prompt must widen everyone, not get truncated.
        int max_pos_chunks = 0;
        for (const auto& s : region_pos_sides)
            max_pos_chunks = std::max(max_pos_chunks, s.num_chunks);
        if (have_base)
            max_pos_chunks = std::max(max_pos_chunks, base_side.num_chunks);
        for (auto& s : region_pos_sides)
            pad_side(s, max_pos_chunks);
        if (have_base) {
            pad_side(base_side, max_pos_chunks);
            base_embeds_stack = base_side.sequence.to(dtype);   // [1, 77*chunks, 2048]
        }
        std::vector<torch::Tensor> seq_pieces;
        for (auto& s : region_pos_sides) seq_pieces.push_back(s.sequence);
        region_embeds_stack = torch::cat(seq_pieces, /*dim=*/0).to(dtype);

        if (rp_parsed.has_per_region_neg) {
            region_neg_sides.reserve(rp_parsed.regions.size());
            for (const auto& r : rp_parsed.regions) {
                region_neg_sides.push_back(
                    encoded_for(r.negative));
            }
            int max_neg_chunks = 0;
            for (const auto& s : region_neg_sides)
                max_neg_chunks = std::max(max_neg_chunks, s.num_chunks);
            for (auto& s : region_neg_sides)
                pad_side(s, max_neg_chunks);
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
    if (execution_batch > 1) {
        context_batch = torch::cat({neg.sequence.repeat({execution_batch, 1, 1}),
                                    pos.sequence.repeat({execution_batch, 1, 1})}, 0).to(dtype);
        added_cond_batch = torch::cat({added_cond_neg.repeat({execution_batch, 1}),
                                       added_cond_pos.repeat({execution_batch, 1})}, 0).to(dtype);
    }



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
        pad_side(neg, target_chunks);
        for (auto& s : region_pos_sides) pad_side(s, target_chunks);
        for (auto& s : region_neg_sides) pad_side(s, target_chunks);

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
                                           req.steps, schedule, torch::Device(torch::kCPU))
                      .to(torch::kFloat32);

    // The latent's sizes: a plan's trace hands them in as formulas of its symbols (metadata_latent_hw).
    const plan::Dim H_latent = metadata_latent_hw ? (*metadata_latent_hw)[0] : plan::Dim(req.height / 8);
    const plan::Dim W_latent = metadata_latent_hw ? (*metadata_latent_hw)[1] : plan::Dim(req.width / 8);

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
    bool inpaint_full_res_active = false;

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
        if (!initial_latent_input.defined())
            throw std::logic_error("SDXL image denoise preceded initial VAE encoding stage");
        init_latent = transfer_prepared_tensor(initial_latent_input.to(dtype), device);
        const bool have_mask = req.prepared_inpaint && req.prepared_inpaint->active;
        if (have_mask) {
            const auto& pixels = *req.prepared_inpaint;
            mask_proc = transfer_prepared_tensor(pixels.mask_proc, device);
            inpaint_full_res_active = pixels.full_res;
        }

        // 6. Truncate the sigma schedule (Forge img2img t_enc math).
        sigmas = build_sigmas_for_sampler(sampler_choice, scheduler_choice,
                                          req.steps, schedule_natural, torch::Device(torch::kCPU))
                     .to(torch::kFloat32);
        const float strength = std::clamp(req.denoising_strength, 0.0f, 1.0f);
        const int total = static_cast<int>(fb::raw_size(sigmas, 0));
        const int steps_n = total - 1;
        const int t_enc = static_cast<int>(std::min(strength, 0.999f)
                                           * static_cast<float>(steps_n));
        const int start_idx = std::clamp(steps_n - t_enc - 1, 0, total - 1);
        sigmas = sigmas.slice(0, start_idx, total).contiguous();
        spdlog::info("img2img: sigma start_idx={}/{} → {} sigmas, {} denoise steps, "
                     "sigma_start={:.3f}",
                     start_idx, total - 1, fb::raw_size(sigmas, 0), fb::raw_size(sigmas, 0) - 1,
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
                                   .size(std::vector<int64_t>{H_latent.value(), W_latent.value()})   // (inpaint: exact tier)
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
                         H_latent.value(), W_latent.value(), inpaint_soft ? "soft" : "binary",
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
        if (!req.prepared_inpaint || !req.prepared_inpaint->mask_proc.defined())
            throw std::logic_error("SDXL hires mask was not prepared on CPU");
        mask_proc = transfer_prepared_tensor(req.prepared_inpaint->mask_proc, device);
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
            auto n = fb::randn(fb::shape(init_latent), gen, init_latent.options());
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
            {execution_batch, 4, H_latent, W_latent}, device);
        const double sigma_start = sigmas[0].item<double>();
        auto init = init_latent.to(torch::kFloat32);
        if (execution_batch > 1 && fb::dim(init, 0) == 1)
            init = init.repeat({execution_batch, 1, 1, 1});
        x = init + noise * sigma_start;
        x = x.to(dtype);
    } else {
        // t2i: pure noise at sigma_max.
        x = foxburrow::build_init_noise_for(gen,
            req.subseed, req.subseed_strength,
            {execution_batch, 4, H_latent, W_latent}, device);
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
    auto& unet = metadata_unet ? *metadata_unet : mgr.unet_slot();
    if (!metadata_unet) {
        vram_hold = mgr.ensure_vram_for_stage(0, {ComponentKind::UNet});
        (void)mgr.get_unet();
        const auto token = mgr.token_unet();
        if (token == kNoTenant)
            throw std::logic_error("SDXL UNet load published no residency token");
        vram_hold.adopt(mgr.device().index(), token);
        if (!vram_hold.holds(token))
            throw std::runtime_error("SDXL UNet residency retired before execution pin");
        // NOW the copy exists, so the guard has something to guard. Held for the rest
        // of the function: at-output factors sit in the weights until replaced, so
        // releasing after the apply would let another lane rewrite them mid-sample.
        unet_access = mgr.access_unet(unet_at_output_sig);
    }
    const auto stream_session_release = c10::make_scope_exit(
        [streamed_unet = unet->streaming() ? unet : SDXLUNet{nullptr}] () mutable {
        if (streamed_unet) streamed_unet->stream_session.reset();
    });
    if (!metadata_unet && unet->streaming())
        unet->begin_stream_session(device, dtype, mgr.prepared_unet_source());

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
    int progress_total = static_cast<int>(fb::raw_size(sigmas, 0)) - 1;   // audit: non-const so the hires pass can reset it (was overshooting >100%)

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
        // (host sigmas: their count is data)
        active_sigmas.assign(sc.data_ptr<float>(), sc.data_ptr<float>() + fb::weight_numel(sc));
        active_total = std::max(1, static_cast<int>(fb::weight_numel(sc)) - 1);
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

    // The prompt part weight whose guidance a denoise step found to have
    // overflowed (the model's outputs finite, their weighted combination
    // not); 0 while none has.
    float weight_overflow = 0.0f;
    auto denoise = [&](const torch::Tensor& x_in, double sigma) -> torch::Tensor {
        if (!metadata_unet) report_step(progress_step, progress_total);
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
                + fb::randn(fb::shape(init_l), gen, init_l.options()) * sigma;
            x_eff = x_in * (1.0 - keep) + noised * keep;
        }
        // Same preconditioning for both eps and v-pred: scale x by 1/sqrt(σ²+1)
        // before the UNet (sigma_data = 1).
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_eff * c_in;
        // sigma -> continuous t via DDPM schedule (memoized; see sigma_to_t_f).
        float t = sigma_to_t_f(sigma);
        // FRACTIONAL timestep (k-diffusion/Forge): sigma_to_t interpolates in
        // log-sigma space, so t carries a fractional part. timestep_embedding
        // floats it anyway; truncating to kLong here dropped the interpolation
        // (e.g. 543.7 -> 543), perturbing the conditioning every step. Keep fp32.
        auto t_batched = fb::full({fb::dim(x_scaled, 0) * 2}, t, torch::TensorOptions().dtype(torch::kFloat32).device(device));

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
                    fb::raw_size(x_in, 2), fb::raw_size(x_in, 3),   // (regional: the exact tier)
                    x_in.device(), x_in.scalar_type());
                spdlog::info("regional/latent: masks built {}", fb::sizes_text(latent_masks));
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
            float largest = 1.0f;
            for (int k = 0; k < B - 1; ++k) {
                out = out + (ch[k + 1] - out_un) * (weights[k] * req.cfg_scale);
                if (std::abs(weights[k]) > std::abs(largest)) largest = weights[k];
            }
            // A PART WEIGHTED ABOVE 1: was it the weight that broke the
            // picture? Proven here and nowhere else: the model's own outputs
            // of this step are finite and their weighted combination is not.
            // Only then is a non-finite picture the request's doing (see
            // where the denoise checks its result); anything else stays a
            // fault to retry. (The flag tensor is made in a planning replay
            // too, so the plan holds it.)
            if (std::abs(largest) > 1.0f && weight_overflow == 0.0f) {
                auto bad = torch::full({1}, std::numeric_limits<int>::max(), mo.options().dtype(torch::kInt32));
                if (!mo.is_meta()) {
                    fp8::nan_flag_first(mo, 0, bad);
                    if (transfer_prepared_scalar<int>(bad) == std::numeric_limits<int>::max()) {
                        fp8::nan_flag_first(out, 0, bad);
                        if (transfer_prepared_scalar<int>(bad) != std::numeric_limits<int>::max())
                            weight_overflow = largest;
                    }
                }
            }
            return apply_inpaint_blend(calc_denoised(out.to(x_in.dtype())), sigma);
        }

        // ---- Default / attention-mode path: single batched UNet pass ----
        auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);
        auto model_out = unet->forward(x_batched, t_batched, context_batch,
                                       added_cond_batch, &deepcache);
        auto chunks = model_out.chunk(2, /*dim=*/0);
        auto out_uncond = chunks[0];
        auto out_cond   = chunks[1];
        auto out_cfg = out_uncond + req.cfg_scale * (out_cond - out_uncond);
        auto out = out_cfg.to(x_in.dtype());
        return apply_inpaint_blend(calc_denoised(out), sigma);
    };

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
            rp_parsed.regions, H_latent.value(), W_latent.value(), device, dtype);   // (regional: exact tier)
        spdlog::info("regional/attn: state ready — region_embeds={}, masks={}, uncond={}",
                     fb::sizes_text(rstate.region_embeds), fb::sizes_text(rstate.region_masks),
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
            x_hr = transfer_prepared_tensor(hires_resume->x_hr_cpu.to(dtype), device);
            if (execution_batch > 1 && fb::dim(x_hr, 0) == 1)
                x_hr = x_hr.repeat({execution_batch, 1, 1, 1});
            spdlog::info("sdxl hires-resume: using upstream x_hr {} from CPU", fb::sizes_text(x_hr));
        } else {
            throw std::logic_error("hires denoise requires an upstream latent stage");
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
                                     hr_steps, schedule_natural, torch::Device(torch::kCPU))
                .to(torch::kFloat32);
        const int total = static_cast<int>(fb::raw_size(sigmas_hr_full, 0));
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
                     fb::raw_size(sigmas_hr, 0), fb::raw_size(sigmas_hr, 0) - 1);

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
        // (x_hr's own latent sizes, H_lat_hr x W_lat_hr: in a plan's trace, formulas of its symbols)
        auto noise_hr = fb::randn({execution_batch, 4, fb::dim(x_hr, 2), fb::dim(x_hr, 3)}, gen_hr,
                                  torch::TensorOptions().dtype(torch::kFloat32).device(device));
        x_hr = x_hr.to(torch::kFloat32) + noise_hr * sigma_start;
        x_hr = x_hr.to(dtype);

        // 4) Rebuild added_cond with the new target size — matches A1111 hires.
        auto added_cond_pos_hr = make_added_cond(
            pos.pooled, req.height, req.width, 0, 0, hr_height, hr_width).to(device);
        auto added_cond_neg_hr = make_added_cond(
            neg.pooled, req.height, req.width, 0, 0, hr_height, hr_width).to(device);
        added_cond_batch = torch::cat({added_cond_neg_hr, added_cond_pos_hr}, /*dim=*/0).to(dtype);
        if (execution_batch > 1) {
            // Text conditioning is already batched above and does not change
            // with image size. Reuse the existing text tensor.
            added_cond_batch = torch::cat({added_cond_neg_hr.repeat({execution_batch, 1}),
                                           added_cond_pos_hr.repeat({execution_batch, 1})}, 0).to(dtype);
        }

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
        progress_total = static_cast<int>(fb::raw_size(sigmas_hr, 0)) - 1;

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


    }

    auto first_bad = torch::full({1}, std::numeric_limits<int>::max(),
        x_final.options().dtype(torch::kInt32));
    if (!x_final.is_meta()) fp8::nan_flag_first(x_final, 0, first_bad);
    if (!x_final.is_meta() && transfer_prepared_scalar<int>(first_bad) != std::numeric_limits<int>::max()) {
        // A step whose model outputs were finite and whose weighted guidance
        // was not (weight_overflow, set by the step itself): the prompt's
        // part weight overflowed the picture, as it will on every card. That
        // is the request's (terminal, with what to change), not a fault to
        // retry. Any other non-finite picture is retried as it always was:
        // a weighted prompt is no proof that the weight did it. (A weight
        // that could not have been meant is refused before anything runs:
        // require_computable_weights.)
        if (weight_overflow != 0.0f) throw std::runtime_error(prompt_weight_overflow(weight_overflow, req.cfg_scale));
        throw std::runtime_error("SDXL denoise produced nonfinite latent");
    }

    // Denoise is done with the UNet -- drop this manager's handle before the
    // decode reserves. The module stays resident (the next denoise on this
    // variant is a hit) but is now genuinely evictable, which the VAE decode
    // may well need on a 12 GiB card. Same reasoning and same shape as
    // release_clip_handles() above; hold_pin on the live reservation is what
    // protects a component mid-forward, not a strong member between stages.
    mgr.release_unet_handle();

    split_out->x_final = x_final.detach();
    split_out->width = out_width;
    split_out->height = out_height;
    GeneratedImage result;
    result.width = out_width;
    result.height = out_height;
    return result;
}

}  // anonymous namespace

torch::Tensor sdxl_denoise_metadata_forward(const PreparedSdxlWeights& prepared,
    GenerateParams request, const SDXLPipeline::EncodedPrompts& conditioning,
    SDXLUNet& unet, bool hires, int width, int height, const torch::Tensor& input,
    const ClipBPE& tokenizer, int batch_width, const plan::Shape& latent_hw) {
    SDXLPipeline pipeline(torch::Device(torch::kMeta), prepared.inference_dtype, tokenizer);
    if (request.prediction == PredictionType::Epsilon && prepared.checkpoint->v_pred)
        request.prediction = PredictionType::VPrediction;
    if (request.zsnr < 0) request.zsnr = prepared.checkpoint->ztsnr ? 1 : 0;
    SdxlSplitDecodeOut output;
    SdxlHiresLatentResume resume{input, width, height};
    if (!hires) {
        if (request.hires_upscale > 1.001f) request.inpaint_full_res = false;
        request.hires_upscale = 1.0f;
    }
    (void)sdxl_generate_impl(pipeline, request, &output, &conditioning,
        hires ? &resume : nullptr, hires ? torch::Tensor{} : input, &unet, batch_width, &latent_hw);
    return output.x_final;
}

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
    if (!bundle.sdxl_prepared || (!bundle.sdxl_prepared->unet_representation &&
                                 !bundle.sdxl_prepared->unet_blocks))
        throw std::logic_error("SDXL execution requires prepared UNet representation");
    if (!prepared_unet_ || prepared_unet_->unet_key.hash != bundle.sdxl_prepared->unet_key.hash)
        release_unet_handle();
    prepared_unet_ = std::move(bundle.sdxl_prepared);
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

torch::Tensor SDXLPipeline::initial_vae_encode_only(const GenerateParams& req) {
    HandleScope handles{this};
    apply_vae_dtype(req);
    if (!req.prepared_inpaint || !req.prepared_inpaint->encode_image.defined())
        throw std::logic_error("initial VAE stage has no prepared input pixels");
    const auto image = transfer_prepared_tensor(req.prepared_inpaint->encode_image.to(inference_dtype()), device());
    return sdxl_vae_encode_to_latent(*this, image, inference_dtype(), req.vae_tile_overlap,
        {ComponentKind::VAE});
}

std::vector<SDXLPipeline::PreDecodeResult>
SDXLPipeline::generate_base_batch_no_decode(
    const std::vector<BaseDenoiseBatchItem>& items) {
    if (items.size() < 2)
        throw std::invalid_argument("SDXL denoise batch requires at least two members");
    if (items.size() > 16)
        throw std::invalid_argument("SDXL denoise batch exceeds the hard width ceiling");
    const auto* first_request = items.front().request;
    const auto first_sampler = first_request && !first_request->sampler.empty()
        ? parse_sampler(first_request->sampler) : std::optional<Sampler>{Sampler::EulerA};
    const auto first_scheduler = first_request && !first_request->scheduler.empty()
        ? parse_scheduler(first_request->scheduler)
        : std::optional<SigmaScheduler>{SigmaScheduler::Karras};
    if (!first_sampler || !first_scheduler)
        throw std::invalid_argument("fused SDXL request has an invalid sampler or scheduler");
    for (const auto& item : items) {
        if (!item.request || !item.prompts || !item.prompts->valid())
            throw std::logic_error("SDXL denoise batch has incomplete prepared input");
        const auto sampler = item.request->sampler.empty()
            ? std::optional<Sampler>{Sampler::EulerA} : parse_sampler(item.request->sampler);
        const auto scheduler = item.request->scheduler.empty()
            ? std::optional<SigmaScheduler>{SigmaScheduler::Karras}
            : parse_scheduler(item.request->scheduler);
        const auto resolved_prediction = item.request->prediction == PredictionType::Epsilon
            && detected_v_prediction() ? PredictionType::VPrediction : item.request->prediction;
        const auto first_prediction = first_request->prediction == PredictionType::Epsilon
            && detected_v_prediction() ? PredictionType::VPrediction : first_request->prediction;
        const int resolved_zsnr = item.request->zsnr < 0
            ? (detected_ztsnr() ? 1 : 0) : item.request->zsnr;
        const int first_zsnr = first_request->zsnr < 0
            ? (detected_ztsnr() ? 1 : 0) : first_request->zsnr;
        if (!sampler || !scheduler || *sampler != *first_sampler
            || *scheduler != *first_scheduler || *sampler != Sampler::EulerA
            || item.request->width != first_request->width
            || item.request->height != first_request->height
            || item.request->steps != first_request->steps
            || resolved_prediction != first_prediction || resolved_zsnr != first_zsnr
            || !item.request->init_image.empty() || !item.request->init_mask.empty()
            || item.request->subseed_strength != 0.0f
            || item.request->cache_interval > 1
            || generate_needs_advanced_cond(*item.request))
            throw std::invalid_argument("SDXL request is outside the exact fused EulerA base path");
    }

    HandleScope handles{this};
    apply_vae_dtype(*items.front().request);
    torch::NoGradGuard no_grad;
    const auto device = this->device();
    const auto dtype = inference_dtype();
    const auto& first = *items.front().request;
    const int64_t batch = static_cast<int64_t>(items.size());

    auto hold = ensure_vram_for_stage(0, {ComponentKind::UNet});
    auto& unet = get_unet();
    if (unet->streaming())
        throw std::logic_error("fused SDXL denoise requires a resident UNet plan");
    const auto token = token_unet();
    if (token == kNoTenant) throw std::logic_error("fused SDXL UNet has no residency token");
    hold.adopt(device.index(), token);
    auto access = access_unet({});

    DDPMSchedule schedule;
    int resolved_zsnr = first.zsnr;
    if (resolved_zsnr < 0) resolved_zsnr = detected_ztsnr() ? 1 : 0;
    if (resolved_zsnr > 0) {
        schedule.sigmas = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.log_sigmas = torch::log(schedule.sigmas);
    }
    auto sigmas = build_sigmas_for_sampler(Sampler::EulerA, *first_scheduler, first.steps,
                                           schedule, torch::Device(torch::kCPU))
                      .to(torch::kFloat32);

    std::vector<torch::Tensor> neg_seq, pos_seq, neg_pooled, pos_pooled;
    std::vector<float> cfg_values;
    neg_seq.reserve(items.size()); pos_seq.reserve(items.size());
    neg_pooled.reserve(items.size()); pos_pooled.reserve(items.size());
    cfg_values.reserve(items.size());
    int chunks = 1;
    for (const auto& item : items) {
        const auto& req = *item.request;
        const auto pos_it = item.prompts->by_text.find(req.positive_prompt);
        const auto neg_it = item.prompts->by_text.find(req.negative_prompt);
        if (pos_it == item.prompts->by_text.end() || neg_it == item.prompts->by_text.end()
            || !item.prompts->by_text.contains(""))
            throw std::logic_error("fused SDXL conditioning text was not prepared");
        chunks = std::max({chunks, pos_it->second.num_chunks, neg_it->second.num_chunks});
    }
    const auto padded_sequence = [chunks](const auto& side, const auto& empty) {
        if (side.num_chunks >= chunks) return side.sequence;
        return torch::cat({side.sequence,
            empty.sequence.repeat({1, chunks - side.num_chunks, 1})}, 1);
    };
    for (const auto& item : items) {
        const auto& req = *item.request;
        const auto pos_it = item.prompts->by_text.find(req.positive_prompt);
        const auto neg_it = item.prompts->by_text.find(req.negative_prompt);
        const auto& empty = item.prompts->by_text.at("");
        pos_seq.push_back(padded_sequence(pos_it->second, empty).to(dtype));
        neg_seq.push_back(padded_sequence(neg_it->second, empty).to(dtype));
        pos_pooled.push_back(pos_it->second.pooled.to(dtype));
        neg_pooled.push_back(neg_it->second.pooled.to(dtype));
        cfg_values.push_back(req.cfg_scale);
    }
    auto neg_seq_batch = transfer_prepared_tensor(torch::cat(neg_seq, 0), device);
    auto pos_seq_batch = transfer_prepared_tensor(torch::cat(pos_seq, 0), device);
    auto neg_pool_batch = transfer_prepared_tensor(torch::cat(neg_pooled, 0), device);
    auto pos_pool_batch = transfer_prepared_tensor(torch::cat(pos_pooled, 0), device);
    auto context = torch::cat({neg_seq_batch, pos_seq_batch}, 0);
    auto added = torch::cat({
        make_added_cond(neg_pool_batch, first.height, first.width, 0, 0,
                        first.height, first.width).to(device, dtype),
        make_added_cond(pos_pool_batch, first.height, first.width, 0, 0,
                        first.height, first.width).to(device, dtype)}, 0);
    auto cfg = torch::tensor(cfg_values,
        torch::TensorOptions().dtype(dtype).device(device)).view({batch, 1, 1, 1});

    std::vector<at::Generator> generators;
    std::vector<torch::Tensor> initial_rows;
    generators.reserve(items.size()); initial_rows.reserve(items.size());
    std::random_device random;
    const int64_t h = first.height / 8, w = first.width / 8;
    for (const auto& item : items) {
        int64_t seed = item.request->seed;
        if (seed == -1) {
            seed = (static_cast<int64_t>(random()) << 32) | random();
            if (seed < 0) seed = -seed;
        }
        generators.push_back(make_job_generator(device, static_cast<std::uint64_t>(seed)));
        auto noise = build_init_noise_for(generators.back(), item.request->subseed, 0.0f,
                                           {1, 4, h, w}, device);
        initial_rows.push_back(noise * sigmas[0].item<double>());
    }
    auto x = torch::cat(initial_rows, 0).to(dtype);
    const bool v_pred = (first.prediction == PredictionType::VPrediction)
                     || (first.prediction == PredictionType::Epsilon && detected_v_prediction());
    const auto sigma_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    const int64_t steps = fb::raw_size(sigmas, 0) - 1;
    std::map<double, float> timestep_cache;
    for (int64_t step = 0; step < steps; ++step) {
        bool any_live = false;
        for (const auto& item : items) {
            const bool cancelled = item.cancelled && item.cancelled();
            any_live |= !cancelled;
            if (item.progress && !cancelled)
                item.progress(static_cast<int>(step), static_cast<int>(steps));
        }
        if (!any_live) throw CancelledSignal{};
        const double sigma = sigma_cpu[step].item<double>();
        const double sigma_next = sigma_cpu[step + 1].item<double>();
        auto found = timestep_cache.find(sigma);
        if (found == timestep_cache.end()) {
            const float value = schedule.sigma_to_t(torch::tensor({sigma}, torch::kFloat32)).item<float>();
            found = timestep_cache.emplace(sigma, value).first;
        }
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto scaled = x * c_in;
        auto model_input = torch::cat({scaled, scaled}, 0);
        auto timesteps = torch::full({batch * 2}, found->second,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto model_output = unet->forward(model_input, timesteps, context, added, nullptr);
        auto branches = model_output.chunk(2, 0);
        auto guided = branches[0] + cfg * (branches[1] - branches[0]);
        auto model_out = guided.to(x.dtype());
        auto denoised = v_pred
            ? x * (1.0 / (sigma * sigma + 1.0))
                + model_out * (-sigma / std::sqrt(sigma * sigma + 1.0))
            : x - sigma * model_out;
        double sigma_up = 0.0, sigma_down = 0.0;
        if (sigma_next > 0.0) {
            const double up_sq = sigma_next * sigma_next
                * (sigma * sigma - sigma_next * sigma_next) / (sigma * sigma);
            sigma_up = std::min(sigma_next, std::sqrt(std::max(0.0, up_sq)));
            sigma_down = std::sqrt(std::max(0.0,
                sigma_next * sigma_next - sigma_up * sigma_up));
        }
        x = x + ((x - denoised) / sigma) * (sigma_down - sigma);
        if (sigma_next > 0.0) {
            std::vector<torch::Tensor> noises;
            noises.reserve(items.size());
            for (int64_t row = 0; row < batch; ++row)
                noises.push_back(torch::randn({1, 4, h, w}, generators[row], x.options()));
            x = x + torch::cat(noises, 0) * sigma_up;
        }
    }
    release_unet_handle();
    std::vector<PreDecodeResult> results;
    results.reserve(items.size());
    auto first_bad = torch::full({1}, std::numeric_limits<int>::max(),
        x.options().dtype(torch::kInt32));
    for (int64_t row = 0; row < batch; ++row) {
        if (items[row].cancelled && items[row].cancelled()) {
            results.push_back({{}, first.width, first.height, {}});
            continue;
        }
        auto output = x.slice(0, row, row + 1).detach();
        first_bad.fill_(std::numeric_limits<int>::max());
        fp8::nan_flag_first(output, 0, first_bad);
        if (transfer_prepared_scalar<int>(first_bad) != std::numeric_limits<int>::max())
            results.push_back({{}, first.width, first.height,
                               "fused SDXL denoise produced nonfinite latent"});
        else
            results.push_back({std::move(output), first.width, first.height, {}});
    }
    return results;
}

std::vector<SDXLPipeline::PreDecodeResult>
SDXLPipeline::generate_hires_batch_no_decode(
    const std::vector<BaseDenoiseBatchItem>& items,
    const std::vector<torch::Tensor>& pre_noise_latents) {
    if (items.size() < 2 || items.size() != pre_noise_latents.size())
        throw std::invalid_argument("SDXL hires batch has an invalid member set");
    if (items.size() > 16)
        throw std::invalid_argument("SDXL hires batch exceeds the hard width ceiling");
    const auto* first_request = items.front().request;
    if (!first_request)
        throw std::logic_error("SDXL hires batch has no request");
    const auto first_sampler = first_request->sampler.empty()
        ? std::optional<Sampler>{Sampler::EulerA} : parse_sampler(first_request->sampler);
    const auto first_scheduler = first_request->scheduler.empty()
        ? std::optional<SigmaScheduler>{SigmaScheduler::Karras}
        : parse_scheduler(first_request->scheduler);
    const int first_steps = first_request->hires_steps > 0
        ? first_request->hires_steps : first_request->steps;
    const float first_strength = std::clamp(first_request->hires_denoise, 0.0f, 1.0f);
    const auto resolved_prediction = [&](const GenerateParams& request) {
        return request.prediction == PredictionType::Epsilon && detected_v_prediction()
            ? PredictionType::VPrediction : request.prediction;
    };
    const auto resolved_zsnr = [&](const GenerateParams& request) {
        return request.zsnr < 0 ? (detected_ztsnr() ? 1 : 0) : request.zsnr;
    };
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (!item.request || !item.prompts || !item.prompts->valid()
            || !pre_noise_latents[i].defined())
            throw std::logic_error("SDXL hires batch has incomplete prepared input");
        const auto sampler = item.request->sampler.empty()
            ? std::optional<Sampler>{Sampler::EulerA} : parse_sampler(item.request->sampler);
        const auto scheduler = item.request->scheduler.empty()
            ? std::optional<SigmaScheduler>{SigmaScheduler::Karras}
            : parse_scheduler(item.request->scheduler);
        const int steps = item.request->hires_steps > 0
            ? item.request->hires_steps : item.request->steps;
        if (!sampler || !scheduler || !first_sampler || !first_scheduler
            || *sampler != Sampler::EulerA || *sampler != *first_sampler
            || *scheduler != *first_scheduler || steps != first_steps
            || item.request->hires_denoise != first_request->hires_denoise
            || item.request->width != first_request->width
            || item.request->height != first_request->height
            || item.request->hires_upscale != first_request->hires_upscale
            || item.request->denoising_strength != first_request->denoising_strength
            || resolved_prediction(*item.request) != resolved_prediction(*first_request)
            || resolved_zsnr(*item.request) != resolved_zsnr(*first_request)
            || item.request->subseed_strength != 0.0f
            || item.request->cache_interval > 1
            || item.request->hires_cache_interval > 1
            || !item.request->init_mask.empty()
            || generate_needs_advanced_cond(*item.request))
            throw std::invalid_argument("SDXL request is outside the exact fused EulerA hires path");
    }

    HandleScope handles{this};
    apply_vae_dtype(*first_request);
    torch::NoGradGuard no_grad;
    const auto device = this->device();
    const auto dtype = inference_dtype();
    const int64_t batch = static_cast<int64_t>(items.size());
    const int hr_width = static_cast<int>(
        std::round(first_request->width * first_request->hires_upscale / 64.0)) * 64;
    const int hr_height = static_cast<int>(
        std::round(first_request->height * first_request->hires_upscale / 64.0)) * 64;
    const int64_t h = hr_height / 8, w = hr_width / 8;

    auto hold = ensure_vram_for_stage(0, {ComponentKind::UNet});
    auto& unet = get_unet();
    if (unet->streaming())
        throw std::logic_error("fused SDXL hires denoise requires a resident UNet plan");
    const auto token = token_unet();
    if (token == kNoTenant) throw std::logic_error("fused SDXL UNet has no residency token");
    hold.adopt(device.index(), token);
    auto access = access_unet({});

    // Hires/img2img always derives its truncated schedule from the natural
    // DDPM schedule.  zSNR changes the full-noise base schedule, not the
    // user-facing refinement strength.
    DDPMSchedule natural_schedule;
    auto full_sigmas = build_sigmas_for_sampler(
        Sampler::EulerA, *first_scheduler, first_steps, natural_schedule,
        torch::Device(torch::kCPU)).to(torch::kFloat32);
    const int total = static_cast<int>(fb::raw_size(full_sigmas, 0));
    const int steps_n = total - 1;
    const int t_enc = static_cast<int>(std::min(first_strength, 0.999f)
                                       * static_cast<float>(steps_n));
    const int start_idx = std::clamp(steps_n - t_enc - 1, 0, total - 1);
    auto sigmas = full_sigmas.slice(0, start_idx, total).contiguous();
    const double sigma_start = sigmas[0].item<double>();

    std::vector<torch::Tensor> neg_seq, pos_seq, neg_pooled, pos_pooled;
    std::vector<float> cfg_values;
    neg_seq.reserve(items.size()); pos_seq.reserve(items.size());
    neg_pooled.reserve(items.size()); pos_pooled.reserve(items.size());
    cfg_values.reserve(items.size());
    int chunks = 1;
    for (const auto& item : items) {
        const auto& req = *item.request;
        const auto pos_it = item.prompts->by_text.find(req.positive_prompt);
        const auto neg_it = item.prompts->by_text.find(req.negative_prompt);
        if (pos_it == item.prompts->by_text.end() || neg_it == item.prompts->by_text.end()
            || !item.prompts->by_text.contains(""))
            throw std::logic_error("fused SDXL hires conditioning text was not prepared");
        chunks = std::max({chunks, pos_it->second.num_chunks, neg_it->second.num_chunks});
    }
    const auto padded_sequence = [chunks](const auto& side, const auto& empty) {
        if (side.num_chunks >= chunks) return side.sequence;
        return torch::cat({side.sequence,
            empty.sequence.repeat({1, chunks - side.num_chunks, 1})}, 1);
    };
    std::vector<int64_t> sequence_shape, pooled_shape;
    for (const auto& item : items) {
        const auto& req = *item.request;
        const auto pos_it = item.prompts->by_text.find(req.positive_prompt);
        const auto neg_it = item.prompts->by_text.find(req.negative_prompt);
        const auto& empty = item.prompts->by_text.at("");
        const auto pos_sequence = padded_sequence(pos_it->second, empty);
        const auto neg_sequence = padded_sequence(neg_it->second, empty);
        if (sequence_shape.empty()) {
            // (the encoded conditioning: host tensors of the job, their shapes read plainly)
            sequence_shape = fb::weight_sizes(pos_sequence);
            pooled_shape = fb::weight_sizes(pos_it->second.pooled);
        }
        if (fb::weight_sizes(pos_sequence) != sequence_shape
            || fb::weight_sizes(neg_sequence) != sequence_shape
            || fb::weight_sizes(pos_it->second.pooled) != pooled_shape
            || fb::weight_sizes(neg_it->second.pooled) != pooled_shape)
            throw std::invalid_argument("fused SDXL hires conditioning shapes differ");
        pos_seq.push_back(pos_sequence.to(dtype));
        neg_seq.push_back(neg_sequence.to(dtype));
        pos_pooled.push_back(pos_it->second.pooled.to(dtype));
        neg_pooled.push_back(neg_it->second.pooled.to(dtype));
        cfg_values.push_back(req.cfg_scale);
    }
    auto neg_seq_batch = transfer_prepared_tensor(torch::cat(neg_seq, 0), device);
    auto pos_seq_batch = transfer_prepared_tensor(torch::cat(pos_seq, 0), device);
    auto neg_pool_batch = transfer_prepared_tensor(torch::cat(neg_pooled, 0), device);
    auto pos_pool_batch = transfer_prepared_tensor(torch::cat(pos_pooled, 0), device);
    auto context = torch::cat({neg_seq_batch, pos_seq_batch}, 0);
    auto added = torch::cat({
        make_added_cond(neg_pool_batch, first_request->height, first_request->width, 0, 0,
                        hr_height, hr_width).to(device, dtype),
        make_added_cond(pos_pool_batch, first_request->height, first_request->width, 0, 0,
                        hr_height, hr_width).to(device, dtype)}, 0);
    auto cfg = torch::tensor(cfg_values,
        torch::TensorOptions().dtype(dtype).device(device)).view({batch, 1, 1, 1});

    std::vector<at::Generator> generators;
    std::vector<torch::Tensor> rows;
    generators.reserve(items.size()); rows.reserve(items.size());
    std::random_device random;
    for (std::size_t i = 0; i < items.size(); ++i) {
        auto latent = pre_noise_latents[i];
        if (fb::rank(latent) != 4 || fb::dim(latent, 0) != 1 || fb::dim(latent, 1) != 4
            || fb::dim(latent, 2) != h || fb::dim(latent, 3) != w)
            throw std::invalid_argument("fused SDXL hires latent geometry differs");
        int64_t seed = items[i].request->seed;
        if (seed == -1) {
            seed = (static_cast<int64_t>(random()) << 32) | random();
            if (seed < 0) seed = -seed;
        }
        generators.push_back(make_job_generator(
            device, static_cast<std::uint64_t>(seed) + 0x9E3779B97F4A7C15ULL));
        auto noise = torch::randn({1, 4, h, w}, generators.back(),
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto hydrated = transfer_prepared_tensor(latent.to(torch::kFloat32), device);
        rows.push_back((hydrated + noise * sigma_start).to(dtype));
    }
    auto x = torch::cat(rows, 0);
    const bool v_pred = resolved_prediction(*first_request) == PredictionType::VPrediction;
    const auto sigma_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    const int64_t denoise_steps = fb::raw_size(sigmas, 0) - 1;
    std::map<double, float> timestep_cache;
    for (int64_t step = 0; step < denoise_steps; ++step) {
        bool any_live = false;
        for (const auto& item : items) {
            const bool cancelled = item.cancelled && item.cancelled();
            any_live |= !cancelled;
            if (!cancelled && item.progress)
                item.progress(static_cast<int>(step), static_cast<int>(denoise_steps));
        }
        if (!any_live) throw CancelledSignal{};
        const double sigma = sigma_cpu[step].item<double>();
        const double sigma_next = sigma_cpu[step + 1].item<double>();
        auto found = timestep_cache.find(sigma);
        if (found == timestep_cache.end()) {
            const float value = natural_schedule.sigma_to_t(
                torch::tensor({sigma}, torch::kFloat32)).item<float>();
            found = timestep_cache.emplace(sigma, value).first;
        }
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto scaled = x * c_in;
        auto model_input = torch::cat({scaled, scaled}, 0);
        auto timesteps = torch::full({batch * 2}, found->second,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto model_output = unet->forward(model_input, timesteps, context, added, nullptr);
        auto branches = model_output.chunk(2, 0);
        auto guided = branches[0] + cfg * (branches[1] - branches[0]);
        auto model_out = guided.to(x.dtype());
        auto denoised = v_pred
            ? x * (1.0 / (sigma * sigma + 1.0))
                + model_out * (-sigma / std::sqrt(sigma * sigma + 1.0))
            : x - sigma * model_out;
        double sigma_up = 0.0, sigma_down = 0.0;
        if (sigma_next > 0.0) {
            const double up_sq = sigma_next * sigma_next
                * (sigma * sigma - sigma_next * sigma_next) / (sigma * sigma);
            sigma_up = std::min(sigma_next, std::sqrt(std::max(0.0, up_sq)));
            sigma_down = std::sqrt(std::max(0.0,
                sigma_next * sigma_next - sigma_up * sigma_up));
        }
        x = x + ((x - denoised) / sigma) * (sigma_down - sigma);
        if (sigma_next > 0.0) {
            std::vector<torch::Tensor> noises;
            noises.reserve(items.size());
            for (int64_t row = 0; row < batch; ++row)
                noises.push_back(torch::randn({1, 4, h, w}, generators[row], x.options()));
            x = x + torch::cat(noises, 0) * sigma_up;
        }
    }
    release_unet_handle();
    std::vector<PreDecodeResult> results;
    results.reserve(items.size());
    auto first_bad = torch::full({1}, std::numeric_limits<int>::max(),
        x.options().dtype(torch::kInt32));
    for (int64_t row = 0; row < batch; ++row) {
        if (items[row].cancelled && items[row].cancelled()) {
            results.push_back({{}, hr_width, hr_height, {}});
            continue;
        }
        auto output = x.slice(0, row, row + 1).detach();
        first_bad.fill_(std::numeric_limits<int>::max());
        fp8::nan_flag_first(output, 0, first_bad);
        if (transfer_prepared_scalar<int>(first_bad) != std::numeric_limits<int>::max())
            results.push_back({{}, hr_width, hr_height,
                               "fused SDXL hires denoise produced nonfinite latent"});
        else
            results.push_back({std::move(output), hr_width, hr_height, {}});
    }
    return results;
}

SDXLPipeline::PreDecodeResult
SDXLPipeline::generate_base_no_decode(const GenerateParams& req,
                                      const EncodedPrompts* pre, const torch::Tensor& initial_latent) {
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
    if (!pre || !pre->valid())
        throw std::logic_error("SDXL generation requires prepared conditioning");
    (void)sdxl_generate_impl((*this), patched,
                             &split,
                             pre, nullptr, initial_latent);
    PreDecodeResult out;
    out.x_final = split.x_final;
    out.width   = split.width;
    out.height  = split.height;
    return out;
}

// Encodes every prepared prompt once and releases this stage's component handles.
SDXLPipeline::EncodedPrompts
SDXLPipeline::encode_prompts_only(const GenerateParams& req) {
    EncodedPrompts out;
    if (!req.prepared_prompts)
        throw std::logic_error("CLIP execution preceded CPU prompt preparation");
    // Handles released on EVERY exit (D2): the old release at the tail sat
    // AFTER the NonFiniteConditioning throw, so every tripwire hit leaked
    // the CLIP handles and wedged the tenant against eviction.
    SDXLPipeline::HandleScope _handles{this};
    auto vram_hold = (*this).ensure_vram_for_stage(
        0,
        {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
    auto& clip_l = (*this).get_clip_l();
    auto& clip_g = (*this).get_clip_g();
    if (!req.resolved_loras.empty())
        throw std::logic_error("CLIP execution requires a CPU-baked LoRA stack");
    LoraScope clip_l_access = access_clip_l({});
    LoraScope clip_g_access = access_clip_g({});
    torch::NoGradGuard no_grad;
    const auto release_streams = c10::make_scope_exit(
        [l = clip_l->stream_host ? clip_l : CLIPLEncoder{nullptr},
         g = clip_g->stream_host ? clip_g : CLIPGEncoder{nullptr}]() mutable {
        if (l) l->stream_session.reset();
        if (g) g->stream_session.reset();
    });
    const auto begin_stream = [&](auto& encoder, torch::nn::ModuleList& layers, const std::string& prefix) {
        if (!encoder->stream_host) return;
        if (encoder->stream_session)
            throw std::logic_error("CLIP streaming session outlived its execution");
        std::vector<StreamedBlockSequence::Block> blocks;
        for (std::size_t i = 0; i < layers->size(); ++i)
            blocks.push_back({prefix + std::to_string(i) + ".", layers[i], {}, {}, {}});
        encoder->stream_session = std::make_shared<StreamedBlockSequence>(encoder->stream_host,
            device(), inference_dtype_, encoder->stream_tenant, std::move(blocks));
    };
    begin_stream(clip_l, clip_l->encoder->layers, "encoder.layers.");
    begin_stream(clip_g, clip_g->transformer->resblocks, "transformer.resblocks.");
    for (const auto& [text, chunks] : req.prepared_prompts->by_text) {
        const auto side = encode_prepared_prompt(clip_l, clip_g, chunks, device());
        auto first_bad = torch::full({1}, std::numeric_limits<int>::max(),
            side.sequence.options().dtype(torch::kInt32));
        fp8::nan_flag_first(side.sequence, 0, first_bad);
        fp8::nan_flag_first(side.pooled, 0, first_bad);
        if (transfer_prepared_scalar<int>(first_bad) != std::numeric_limits<int>::max())
            throw NonFiniteConditioning("text encoder produced nonfinite conditioning");
        out.by_text.emplace(text, EncodedPrompt{
            side.sequence.detach().cpu(), side.pooled.detach().cpu(), side.num_chunks});
    }
    release_clip_handles();
    return out;
}

// Shared device pixel conversion, including prepared inpaint paste-back.
torch::Tensor sdxl_vae_decode_pixels(const torch::Tensor& img, const GenerateParams& req) {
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
        InpaintPrep ip = prepare_inpaint(req, img.device());
        if (ip.active && ip.orig_img.defined() && ip.overlay_mask.defined()) {
            namespace F = torch::nn::functional;
            const auto Hout = fb::dim(img_01, 2), Wout = fb::dim(img_01, 3);
            auto to_out = [&](const torch::Tensor& t) {
                if (fb::dim(t, 2) == Hout && fb::dim(t, 3) == Wout) return t;
                return fb::interpolate(t, {Hout, Wout}, "bilinear");
            };
            auto orig_o = to_out(ip.orig_img).to(img_01.dtype());
            auto mask_o = to_out(ip.overlay_mask).clamp(0.0f, 1.0f).to(img_01.dtype());
            torch::Tensor decoded_full;
            if (ip.full_res) {
                // (the full-res paste-back: the box scales by the decoded size over the request's, plain numbers
                // the plan's key does not carry as symbols: exact)
                fb::exact_only("SDXL full-res inpaint paste-back reads the request's size");
                const auto out_w = Wout.value(), out_h = Hout.value();
                const double sx = double(out_w) / double(req.width);
                const double sy = double(out_h) / double(req.height);
                int ox1 = std::clamp((int)(ip.x1 * sx), 0, (int)out_w - 1);
                int oy1 = std::clamp((int)(ip.y1 * sy), 0, (int)out_h - 1);
                int ox2 = std::clamp((int)(ip.x2 * sx), ox1 + 1, (int)out_w);
                int oy2 = std::clamp((int)(ip.y2 * sy), oy1 + 1, (int)out_h);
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

    return (img_01 * 255.0f).round().to(torch::kUInt8);
}

torch::Tensor sdxl_hires_encode_pixels(const torch::Tensor& host, torch::Device device,
    c10::ScalarType dtype) {
    return transfer_prepared_tensor(host.to(dtype), device).permute({2, 0, 1})
        .unsqueeze(0).contiguous().div(255.0f).clamp(0.0f, 1.0f);
}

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
    auto x_final = transfer_prepared_tensor(x_final_cpu.to(inference_dtype()), device());
    // Pass an EMPTY aux finder — the stage scheduler already placed
    // this stage on its chosen GPU based on eviction-aware scoring.
    // Letting sdxl_vae_decode_to_image's internal aux finder re-route
    // mid-stream can land the larger hires latent on a card that
    // doesn't fit it (observed: hires post-denoise UNet+CLIPs+VAE
    // accumulated → aux picks the OTHER card thinking it's roomier,
    // even though that card's true free is lower than reported).
    auto img = sdxl_vae_decode_to_image(
        (*this), x_final, req.vae_tile_overlap);
    auto img_u8 = sdxl_vae_decode_pixels(img, req).cpu();
    auto img_chw = img_u8.squeeze(0).contiguous();
    auto img_hwc = img_chw.permute({1, 2, 0}).contiguous();
    GeneratedImage out;
    out.width  = width;
    out.height = height;
    out.rgb.assign(img_hwc.data_ptr<uint8_t>(),
                   img_hwc.data_ptr<uint8_t>() + (width * height * 3));
    return out;
}

GeneratedImage SDXLPipeline::generate_hires_pre(const GeneratedImage& base,
                                                const GenerateParams& req)
{
    HandleScope handles{this};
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
    auto img01 = transfer_prepared_tensor(cpu_u8.to(dtype), device)
                       .permute({2, 0, 1})
                       .unsqueeze(0)
                       .div(255.0f)
                       .clamp(0.0f, 1.0f);

    auto up = sdxl_esrgan_upscale(
        (*this), img01, req.hires_upscaler, req.upscale_tile_batch);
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
                                   const GenerateParams& req)
{
    SDXLPipeline::HandleScope handles{this};
    apply_vae_dtype(req);
    const int width = static_cast<int>(std::round(req.width * req.hires_upscale / 64.0)) * 64;
    const int height = static_cast<int>(std::round(req.height * req.hires_upscale / 64.0)) * 64;
    if (req.hires_upscale <= 1.001f || width != upscaled.width || height != upscaled.height)
        throw std::invalid_argument("hires VAE encode image does not match requested geometry");
    if (upscaled.rgb.size() != static_cast<std::size_t>(width) * height * 3)
        throw std::invalid_argument("hires VAE encode image byte count does not match geometry");
    const auto host = torch::from_blob(const_cast<std::uint8_t*>(upscaled.rgb.data()),
        {height, width, 3}, torch::TensorOptions().dtype(torch::kUInt8));
    const auto image = sdxl_hires_encode_pixels(host, device(), inference_dtype());
    const auto latent = sdxl_vae_encode_to_latent(*this, image, inference_dtype(),
        req.vae_tile_overlap, {ComponentKind::VAE});
    HiresEncodeResult result;
    result.x_hr_pre_noise = latent.detach();
    result.hr_width = width;
    result.hr_height = height;
    return result;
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
    SdxlHiresLatentResume hr;
    hr.x_hr_cpu  = x_hr_cpu;
    hr.hr_width  = hr_width;
    hr.hr_height = hr_height;
    if (!pre || !pre->valid())
        throw std::logic_error("SDXL generation requires prepared conditioning");
    (void)sdxl_generate_impl((*this), req,
                             &split,
                             pre,
                             &hr);
    PreDecodeResult out;
    out.x_final = split.x_final;
    out.width   = split.width;
    out.height  = split.height;
    return out;
}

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

}  // namespace foxburrow
