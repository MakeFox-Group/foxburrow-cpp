#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_pipeline.hpp"

#include "foxburrow/component_manager.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/job_store.hpp"        // for report_step()
#include "foxburrow/lora.hpp"
#include "foxburrow/oom_recovery.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae_cache.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

namespace foxburrow {

namespace {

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

// Forge's emphasis for SDXL is the no-renorm variant: just scale token
// embeddings by per-token weights. (A1111's EmphasisOriginal renormalizes by
// orig_mean/new_mean — numerically unstable for zero-centered SDXL CLIP outputs.
// EmphasisOriginalNoNorm is what forge actually uses for SDXL.)
torch::Tensor apply_emphasis(const torch::Tensor& z, const std::vector<float>& weights) {
    auto w = torch::from_blob(
        const_cast<float*>(weights.data()),
        {static_cast<int64_t>(weights.size())},
        torch::TensorOptions().dtype(torch::kFloat32))
        .clone()
        .to(z.device())
        .to(z.dtype());
    return z * w.unsqueeze(0).unsqueeze(-1);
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

// Static helper holding the full SDXL generation pipeline. Called by
// SDXLPipeline::generate() at the bottom of this file.
static GeneratedImage sdxl_generate_impl(ComponentManager& mgr,
                                         const ClipBPE& bpe,
                                         const AuxDeviceFinder& aux_finder,
                                         const VAEAuxFinder& vae_aux_finder,
                                         const UpscalerAuxFinder& upscaler_aux_finder,
                                         const GenerateRequest& req_in);

}  // anonymous namespace

namespace {
GeneratedImage sdxl_generate_impl(ComponentManager& mgr, const ClipBPE& bpe,
                                  const AuxDeviceFinder& aux_finder,
                                  const VAEAuxFinder& vae_aux_finder,
                                  const UpscalerAuxFinder& upscaler_aux_finder,
                                  const GenerateRequest& req_in) {
    auto aux_finder_ = aux_finder;
    auto vae_aux_finder_ = vae_aux_finder;
    auto upscaler_aux_finder_ = upscaler_aux_finder;
    GenerateRequest req = req_in;  // local copy we may patch with auto-detected defaults
    if (req.width % 8 != 0 || req.height % 8 != 0) {
        throw std::invalid_argument("width and height must be multiples of 8");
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
    if (req.zsnr < 0 && mgr.detected_ztsnr()) {
        req.zsnr = 1;
        spdlog::info("auto-detected ztsnr from checkpoint state_dict marker");
    }

    // LoRAs patch weights in place. If LoRAs were applied last time or are
    // applied this time, invalidate any currently-warm components so that
    // get_*() reloads pristine base weights from the pinned safetensors,
    // ready to receive (possibly different) LoRA deltas this request.
    static thread_local bool last_request_had_loras = false;
    if (!req.resolved_loras.empty() || last_request_had_loras) {
        mgr.invalidate_loaded();
    }
    last_request_had_loras = !req.resolved_loras.empty();

    torch::NoGradGuard no_grad;

    // ---------- Stage 1: text encoding (positive + negative) ----------
    // CLIP encode activations are tiny (~100 MB even for many chunks). Predictor
    // only triggers eviction if there literally isn't room for CLIPs + activations.
    mgr.ensure_vram_for_stage(/*activation_bytes=*/128ULL * 1024 * 1024,
                              {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
    auto& clip_l = mgr.get_clip_l();
    auto& clip_g = mgr.get_clip_g();

    // Apply CLIP-L LoRAs (lora_te1_* keys). My CLIP-L module mirrors the HF
    // naming so the standard kohya/A1111 LoRA convention applies directly.
    // CLIP-G LoRAs (lora_te2_*) are HF-style but my CLIP-G is OpenCLIP-style
    // with fused q/k/v — skip them for now (most SDXL LoRAs are UNet-only).
    for (const auto& [lfile, lscale] : req.resolved_loras) {
        if (!lfile) continue;
        int n = apply_lora(*clip_l, *lfile, "lora_te1_", lscale);
        if (n > 0) spdlog::info("lora: applied {} CLIP-L params (scale={:.2f})", n, lscale);
    }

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
    RegionalPromptResult rp_parsed;   // populated only when regional path is active
    bool regional_attn   = false;     // attention-mode active
    bool regional_latent = false;     // latent-mode active
    if (detect_regional_keywords(req.positive_prompt) && req.regional_mode != "off") {
        rp_parsed = parse_regional_prompt(req.positive_prompt, req.negative_prompt);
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

    auto pos = encode_prompt(clip_l, clip_g, bpe, req.positive_prompt, device);
    auto neg = encode_prompt(clip_l, clip_g, bpe, req.negative_prompt, device);
    align_chunk_counts(pos, neg, clip_l, clip_g, bpe, device);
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
    if (regional_active) {
        region_pos_sides.reserve(rp_parsed.regions.size());
        for (const auto& r : rp_parsed.regions) {
            region_pos_sides.push_back(
                encode_prompt(clip_l, clip_g, bpe, r.prompt, device));
        }
        // Align all positive regions to the same chunk count.
        int max_pos_chunks = 0;
        for (const auto& s : region_pos_sides)
            max_pos_chunks = std::max(max_pos_chunks, s.num_chunks);
        for (auto& s : region_pos_sides)
            pad_encoded_to(s, max_pos_chunks, clip_l, clip_g, bpe, device);
        std::vector<torch::Tensor> seq_pieces;
        for (auto& s : region_pos_sides) seq_pieces.push_back(s.sequence);
        region_embeds_stack = torch::cat(seq_pieces, /*dim=*/0).to(dtype);

        if (rp_parsed.has_per_region_neg) {
            region_neg_sides.reserve(rp_parsed.regions.size());
            for (const auto& r : rp_parsed.regions) {
                region_neg_sides.push_back(
                    encode_prompt(clip_l, clip_g, bpe, r.negative, device));
            }
            int max_neg_chunks = 0;
            for (const auto& s : region_neg_sides)
                max_neg_chunks = std::max(max_neg_chunks, s.num_chunks);
            for (auto& s : region_neg_sides)
                pad_encoded_to(s, max_neg_chunks, clip_l, clip_g, bpe, device);
            std::vector<torch::Tensor> neg_pieces;
            for (auto& s : region_neg_sides) neg_pieces.push_back(s.sequence);
            uncond_region_embeds_stack = torch::cat(neg_pieces, /*dim=*/0).to(dtype);
        }
    }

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
        pad_encoded_to(neg, target_chunks, clip_l, clip_g, bpe, device);
        for (auto& s : region_pos_sides) pad_encoded_to(s, target_chunks, clip_l, clip_g, bpe, device);
        for (auto& s : region_neg_sides) pad_encoded_to(s, target_chunks, clip_l, clip_g, bpe, device);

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
    // For v-pred models we usually rescale to zero terminal SNR. This makes
    // sigma_max effectively infinite (well, ~very large) and is what forge /
    // NoobAI-VPred / similar expect. Without it, v-pred outputs are washed
    // out / off-color. eps models leave this alone.
    const bool use_zsnr =
        (req.zsnr < 0) ? (req.prediction == PredictionType::VPrediction)
                       : (req.zsnr != 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
        spdlog::info("zSNR sigma rescale applied (sigma_max {:.2f} -> {:.2f})",
                     /*orig*/ 14.6f, schedule.sigmas[schedule.num_timesteps - 1].item<float>());
    }
    const double sigma_max = schedule.sigmas[schedule.num_timesteps - 1].item<double>();
    const double sigma_min = schedule.sigmas[0].item<double>();

    // Resolve sampler + scheduler from request (default = Euler A + Karras).
    const auto sampler_choice   = parse_sampler(req.sampler).value_or(Sampler::EulerA);
    const auto scheduler_choice = parse_scheduler(req.scheduler).value_or(SigmaScheduler::Karras);
    spdlog::info("sampler={} scheduler={}",
                 to_string(sampler_choice), to_string(scheduler_choice));
    auto sigmas = build_sigmas(scheduler_choice, req.steps, schedule, device)
                      .to(torch::kFloat32);

    const int64_t H_latent = req.height / 8;
    const int64_t W_latent = req.width  / 8;

    // ---------- img2img: encode init image, truncate sigma schedule ----------
    // Runs BEFORE the UNet stage so it can borrow the VAE and let the UNet
    // eviction predictor see VAE freshly resident afterwards. Same A1111 /
    // forge convention as the hires-fix tail path: clamp denoising_strength
    // to [0, 1], start at idx = round((1 - strength) * (N - 1)), keep the
    // suffix of sigmas.
    torch::Tensor init_latent;          // defined only when img2img
    if (!req.init_image.empty()) {
        spdlog::info("img2img: init_image={} bytes, denoising_strength={:.3f}, target {}×{}",
                     req.init_image.size(), req.denoising_strength,
                     req.width, req.height);

        // 1. Decode bytes → HWC uint8, Lanczos-resize to target W×H.
        auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
        // Drop alpha if present (VAE expects 3 channels).
        if (img_hwc.size(2) == 4) {
            img_hwc = img_hwc.slice(2, 0, 3).contiguous();
        } else if (img_hwc.size(2) == 1) {
            img_hwc = img_hwc.expand({img_hwc.size(0), img_hwc.size(1), 3}).contiguous();
        }
        if (img_hwc.size(0) != req.height || img_hwc.size(1) != req.width) {
            img_hwc = lanczos_resize_u8(img_hwc, req.height, req.width);
        }

        // 2. To fp [-1, 1] NCHW on device, inference dtype.
        auto img_pm1 = img_hwc.to(at::kFloat).div_(127.5f).sub_(1.0f);
        img_pm1 = img_pm1.permute({2, 0, 1}).contiguous()
                          .unsqueeze(0)
                          .to(device, dtype);

        // 3. VAE encode (tiled, on local device). Same memory budget as the
        //    hires-fix encode; activation peak scales with image area.
        const std::size_t encode_act_bytes = static_cast<std::size_t>(
            1400.0 * 1024 * 1024
            * double(req.width * req.height) / (512.0 * 512.0));
        mgr.ensure_vram_for_stage(encode_act_bytes, {ComponentKind::VAE});
        auto vae_for_enc = mgr.get_vae();

        if (device.is_cuda()) cudaDeviceSynchronize();
        auto t_enc0 = std::chrono::steady_clock::now();
        // Use the request's vae_tile_size (0 = full image) and the encode
        // tile-batch override if the caller set one, else fall back to
        // vae_tile_batch.
        const int enc_tile_batch = (req.vae_enc_tile_batch > 0)
                                 ? req.vae_enc_tile_batch
                                 : std::max(1, req.vae_tile_batch);
        const int enc_tile = req.vae_tile_size;    // 0 = no tiling
        auto z_mean = tiled_vae_encode_mean(vae_for_enc, img_pm1,
                                            /*tile=*/enc_tile,
                                            /*overlap=*/req.vae_tile_overlap,
                                            /*tile_batch=*/enc_tile_batch);
        if (device.is_cuda()) cudaDeviceSynchronize();
        auto t_enc1 = std::chrono::steady_clock::now();
        spdlog::info("img2img VAE.encode: {} ms (latent [{},{},{},{}], tile={}, batch={})",
                     std::chrono::duration_cast<std::chrono::milliseconds>(t_enc1 - t_enc0).count(),
                     z_mean.size(0), z_mean.size(1), z_mean.size(2), z_mean.size(3),
                     enc_tile, enc_tile_batch);

        init_latent = (z_mean * kSDXLScalingFactor).to(dtype);

        // 4. Truncate the sigma schedule. karras_sigmas returns
        //    [sigma_max, ..., sigma_min, 0] (length N+1, decreasing). For
        //    img2img we keep the tail [start_idx : N+1].
        const float strength = std::clamp(req.denoising_strength, 0.0f, 1.0f);
        const int total = static_cast<int>(sigmas.size(0));
        const int start_idx = std::clamp(
            static_cast<int>(std::round((1.0f - strength) * (total - 1))),
            0, total - 1);
        sigmas = sigmas.slice(0, start_idx, total).contiguous();
        spdlog::info("img2img: sigma start_idx={}/{} → {} sigmas, {} denoise steps, "
                     "sigma_start={:.3f}",
                     start_idx, total - 1, sigmas.size(0), sigmas.size(0) - 1,
                     sigmas[0].item<double>());
    }

    // Seed RNG (process-global). For the single-threaded prototype this is fine;
    // multi-GPU dispatcher will move to per-call generators.
    int64_t seed = req.seed;
    if (seed < 0) {
        std::random_device rd;
        seed = (static_cast<int64_t>(rd()) << 32) | rd();
        if (seed < 0) seed = -seed;
    }
    torch::manual_seed(static_cast<uint64_t>(seed));

    torch::Tensor x;
    if (init_latent.defined()) {
        // img2img: x_init = init_latent + noise * sigma_start.
        auto noise = torch::randn({1, 4, H_latent, W_latent},
                                  torch::TensorOptions().dtype(torch::kFloat32).device(device));
        const double sigma_start = sigmas[0].item<double>();
        x = init_latent.to(torch::kFloat32) + noise * sigma_start;
        x = x.to(dtype);
    } else {
        // t2i: pure noise at sigma_max.
        x = torch::randn({1, 4, H_latent, W_latent},
                         torch::TensorOptions().dtype(torch::kFloat32).device(device));
        // k-diffusion convention: scale initial noise by sigma_max.
        x = x * sigmas[0].item<double>();
        x = x.to(dtype);
    }

    // ---------- Stage 2: denoise with UNet ----------
    // UNet activation memory scales roughly with image area. Empirically
    // ~600 MB at 640x768 fp16 (one step at a time, residuals + attention).
    {
        const double pixel_scale = double(req.width * req.height) / (640.0 * 768.0);
        const std::size_t unet_activations =
            static_cast<std::size_t>(600.0 * 1024 * 1024 * pixel_scale);
        mgr.ensure_vram_for_stage(unet_activations, {ComponentKind::UNet});
    }
    auto& unet = mgr.get_unet();

    // Apply UNet LoRAs (lora_unet_*) — the heart of where SDXL LoRAs land.
    for (const auto& [lfile, lscale] : req.resolved_loras) {
        if (!lfile) continue;
        int n = apply_lora(*unet, *lfile, "lora_unet_", lscale);
        spdlog::info("lora: applied {} UNet params (scale={:.2f})", n, lscale);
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
    deepcache.interval  = regional_latent ? 1 : std::max(1, req.cache_interval);
    deepcache.branch_id = std::clamp(req.cache_branch_id, 0, 2);
    if (regional_latent && req.cache_interval > 1) {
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
    const int progress_total = static_cast<int>(sigmas.size(0)) - 1;
    auto denoise = [&](const torch::Tensor& x_in, double sigma) -> torch::Tensor {
        report_step(progress_step, progress_total);
        ++progress_step;
        // Same preconditioning for both eps and v-pred: scale x by 1/sqrt(σ²+1)
        // before the UNet (sigma_data = 1).
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_in * c_in;

        // sigma -> continuous t via DDPM schedule.
        auto sigma_t = torch::tensor({sigma}, torch::kFloat32);
        auto t = schedule.sigma_to_t(sigma_t).item<float>();
        auto t_batched = torch::full({2}, t, torch::TensorOptions().dtype(torch::kLong).device(device));

        // calculate_denoised (forge's parameterisation, sigma_data = 1):
        //   eps:   x_denoised = x_in - sigma * out
        //   vpred: x_denoised = x_in / (sigma² + 1) - out * sigma / sqrt(sigma² + 1)
        auto calc_denoised = [&](const torch::Tensor& out) {
            if (v_pred) {
                const double c_skip = 1.0 / (sigma * sigma + 1.0);
                const double c_out  = -sigma / std::sqrt(sigma * sigma + 1.0);
                return x_in * c_skip + out * c_out;
            }
            return x_in - sigma * out;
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

                auto model_out = with_oom_recovery(
                    mgr.device(), mgr.registry(),
                    std::unordered_set<VRAMRegistry::Token>{mgr.token_unet()},
                    [&]{ return unet->forward(x_batched, t_batched,
                                              ctx_i, added_i,
                                              /*cache=*/nullptr); });
                auto ch = model_out.chunk(2, /*dim=*/0);
                auto out_cfg = ch[0] + req.cfg_scale * (ch[1] - ch[0]);
                out_cfg = out_cfg.to(x_in.dtype());

                auto xden_i = calc_denoised(out_cfg);
                // mask: [1, 1, H, W] (index_select preserves the leading dim)
                auto mask_i = latent_masks.slice(0, i, i + 1);
                composite = composite + xden_i * mask_i;
            }
            return composite;
        }

        // ---- Default / attention-mode path: single batched UNet pass ----
        auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);
        auto model_out = with_oom_recovery(
            mgr.device(), mgr.registry(),
            std::unordered_set<VRAMRegistry::Token>{mgr.token_unet()},
            [&]{ return unet->forward(x_batched, t_batched, context_batch,
                                       added_cond_batch, /*cache=*/&deepcache); });
        auto chunks = model_out.chunk(2, /*dim=*/0);
        auto out_uncond = chunks[0];
        auto out_cond   = chunks[1];
        auto out_cfg = out_uncond + req.cfg_scale * (out_cond - out_uncond);
        auto out = out_cfg.to(x_in.dtype());
        return calc_denoised(out);
    };

    // Diagnostics: initial noise + context stats
    {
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
    torch::Tensor x_final;
    {
        RegionalScope rscope(regional_attn ? &rstate : nullptr);
        x_final = sample(sampler_choice, x, sigmas, denoise,
                         /*generator=*/nullptr,
                         /*eta=*/1.0, /*s_noise=*/1.0);
    }

    {
        auto xf = x_final.to(torch::kFloat32);
        spdlog::info("x_final: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     xf.mean().item<float>(), xf.std().item<float>(),
                     xf.min().item<float>(), xf.max().item<float>());
    }

    // ---------- Optional hires-fix pass (latent or ESRGAN upscale + img2img refine) ----------
    int out_width  = req.width;
    int out_height = req.height;
    if (req.hires_upscale > 1.001f) {
        const int hr_width  = static_cast<int>(std::round(req.width  * req.hires_upscale / 8.0)) * 8;
        const int hr_height = static_cast<int>(std::round(req.height * req.hires_upscale / 8.0)) * 8;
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
        if (use_esrgan) {
            // Pixel path: VAE decode → ESRGAN upscale → resize → VAE encode.
            //
            // The worst stage memory-wise is the VAE encode at upscaled res
            // (~4 GiB activations at 2048²). Historically we evicted UNet
            // for the duration and reloaded it for the hires denoise pass,
            // costing ~1–2 s of reload over PCIe.
            //
            // New policy: try to keep UNet + VAE both resident. The encode
            // is already tiled (512 px / 64 latent), so its activation peak
            // is bounded. If even the smallest tiled stage doesn't fit
            // alongside UNet, fall back to the old evict-UNet behavior.
            const std::size_t base_decode_act = static_cast<std::size_t>(
                1400.0 * 1024 * 1024
                * double(req.width * req.height) / (512.0 * 512.0));
            const int enc_tile_for_budget =
                (hr_width > 1024 || hr_height > 1024) ? 512 : std::max(hr_width, hr_height);
            const std::size_t enc_act_per_tile = static_cast<std::size_t>(
                1400.0 * 1024 * 1024
                * double(enc_tile_for_budget) * double(enc_tile_for_budget)
                / (512.0 * 512.0));
            // Smallest ESRGAN tile we'd ever try: 128 (+ 20 pad) at batch=1.
            const std::size_t esrgan_min_act = estimate_rrdbnet_peak_bytes(
                /*tile_in=*/148, /*batch=*/1, /*scale=*/2);
            const std::size_t worst_stage = std::max({
                base_decode_act, enc_act_per_tile, esrgan_min_act});

            const std::size_t budget_if_kept =
                mgr.available_for_activations({ComponentKind::UNet, ComponentKind::VAE});
            const bool can_keep_unet = worst_stage <= budget_if_kept;
            if (can_keep_unet) {
                spdlog::info("hires-fix: keeping UNet+VAE resident "
                             "(worst stage {:.1f} MiB ≤ budget {:.1f} MiB)",
                             worst_stage / (1024.0 * 1024.0),
                             budget_if_kept / (1024.0 * 1024.0));
            } else {
                spdlog::info("hires-fix: budget tight ({:.1f} MiB needed > {:.1f} MiB free w/ UNet kept) "
                             "— evicting UNet for decode→upscale→encode",
                             worst_stage / (1024.0 * 1024.0),
                             budget_if_kept / (1024.0 * 1024.0));
                mgr.unload_unet();
            }

            // 1) Decode current latent to image at base resolution.
            const std::set<ComponentKind> keep_decode = can_keep_unet
                ? std::set<ComponentKind>{ComponentKind::UNet, ComponentKind::VAE}
                : std::set<ComponentKind>{ComponentKind::VAE};
            mgr.ensure_vram_for_stage(base_decode_act, keep_decode);
            auto vae_dec = mgr.get_vae();
            auto z_for_dec = x_final.to(torch::kFloat32) / kSDXLScalingFactor;
            auto img = vae_dec->decode(z_for_dec);  // [1,3,H,W] in [-1,1]
            // Convert to [0,1] for ESRGAN.
            auto img01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);

            // Drop the decoded latent so we don't carry it through ESRGAN.
            x_final = torch::Tensor();

            // 2) Run ESRGAN — handoff to a card with the upscaler already
            // resident (any card, not just pinned). Falls back to a card
            // with enough free VRAM, then to local with eviction. Uses
            // the unified placement algorithm shared with VAE handoff.
            //
            // Predicted bytes: libtorch RRDBNet (~140 MiB) + TRT engine if
            // any (~35 MiB weights + ~1152 MiB scratch) + activation peak
            // (depends on tile size, typically <500 MiB at default tile).
            // Estimate ~1.5 GiB for placement decision; the actual loaded
            // engine + tile pick happen after the device is chosen.
            constexpr std::size_t kEsrganPredictedBytes = 1500ULL * 1024 * 1024;
            std::optional<torch::Device> aux_dev;
            if (upscaler_aux_finder_) {
                aux_dev = upscaler_aux_finder_(req.hires_upscaler, kEsrganPredictedBytes);
            } else if (aux_finder_) {
                // Legacy fallback if the smart finder isn't wired up.
                aux_dev = aux_finder_(req.hires_upscaler);
            }
            const torch::Device esrgan_dev = aux_dev.value_or(device);
            torch::Tensor img01_for_esrgan = img01;
            if (esrgan_dev != device) {
                auto t_xfer = std::chrono::steady_clock::now();
                img01_for_esrgan = img01.to(esrgan_dev, /*non_blocking=*/true);
                if (esrgan_dev.is_cuda()) {
                    c10::cuda::CUDAGuard g(esrgan_dev);
                    torch::cuda::synchronize(esrgan_dev.index());
                }
                auto ms_xfer = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_xfer).count();
                spdlog::info("hires-fix ESRGAN: handing off to {} (pinned aux) — "
                             "image xfer {:.1f} ms ({:.1f} MiB)",
                             esrgan_dev.str(), ms_xfer,
                             (img01.numel() * img01.element_size()) / (1024.0 * 1024.0));
            }

            auto slot = global_upscaler_cache().get_slot(req.hires_upscaler, esrgan_dev);
            auto& net = slot.net;
            // Pick budget locally on whichever card actually runs ESRGAN.
            std::size_t esrgan_budget;
            if (esrgan_dev == device) {
                esrgan_budget = mgr.available_for_activations(keep_decode);
            } else {
                // Aux card — use raw free VRAM (we don't manage that card's
                // ComponentManager from here).
                c10::cuda::CUDAGuard g(esrgan_dev);
                std::size_t free_b = 0, total_b = 0;
                cudaMemGetInfo(&free_b, &total_b);
                esrgan_budget = static_cast<std::size_t>(double(free_b) * 0.85);
            }
            const int img_h = static_cast<int>(img01_for_esrgan.size(2));
            const int img_w = static_cast<int>(img01_for_esrgan.size(3));
            TrtRrdbnet* engine = pick_upscale_engine(slot, img_h, img_w, esrgan_budget);
            const int auto_tile = pick_rrdbnet_tile_size(
                net->scale_, img_h, img_w,
                std::max(1, req.upscale_tile_batch),
                esrgan_budget, /*tile_pad=*/10);
            RrdbnetTiledOptions up_opts;
            up_opts.tile_size     = (engine && engine->use() != "tile")
                                    ? std::max(img_h, img_w)
                                    : auto_tile;
            up_opts.tile_pad      = 10;
            up_opts.tile_batch    = std::max(1, req.upscale_tile_batch);
            up_opts.channels_last = true;
            up_opts.trt           = engine;
            spdlog::info("hires-fix ESRGAN: dev={} engine={} tile_size={} (scale={} budget={:.1f} MiB)",
                         esrgan_dev.str(),
                         engine ? engine->kind() : "libtorch",
                         up_opts.tile_size, net->scale_,
                         esrgan_budget / (1024.0 * 1024.0));
            torch::Tensor up_remote;
            {
                std::lock_guard<std::mutex> fwd_lock(*slot.mu);
                up_remote = rrdbnet_tiled_forward(net, img01_for_esrgan, up_opts).clamp(0.0f, 1.0f);
            }
            // Keep the image on `esrgan_dev` if it's an aux card — the VAE
            // encode below will run there too (coordinated placement),
            // saving the 30+ MiB image transfer back-and-forth. Only the
            // small latent crosses back at the end. If ESRGAN ran locally,
            // up_remote is already on `device`.
            torch::Tensor up = up_remote;
            // Track where the encode will happen — same as ESRGAN by default,
            // unless overridden below for purely-local case.
            const bool esrgan_was_remote = (esrgan_dev != device);
            spdlog::info("hires-fix ESRGAN: '{}' upscaled to [{}, {}]",
                         req.hires_upscaler, up.size(2), up.size(3));
            img01 = torch::Tensor();   // free original-res image

            // 3) Resize ESRGAN output to the requested hr resolution (bicubic).
            //    Model output may be 2× or 4× the input — independent of
            //    req.hires_upscale. We follow A1111: rescale to the requested
            //    target size as a final step.
            if (up.size(2) != hr_height || up.size(3) != hr_width) {
                namespace F = torch::nn::functional;
                up = F::interpolate(up,
                    F::InterpolateFuncOptions()
                        .size(std::vector<int64_t>{int64_t(hr_height), int64_t(hr_width)})
                        .mode(torch::kBicubic)
                        .align_corners(false))
                    .clamp(0.0f, 1.0f);
            }

            // 4) Back to [-1,1] for the VAE encoder.
            auto img_pm1 = up.mul(2.0f).sub(1.0f);
            up = torch::Tensor();   // free pre-conversion image

            // 5) Encode → latent mean. Tile the encode at large resolutions —
            //    a single-shot encode of a 2048² image needs >5 GiB of fp32
            //    activations. 512-pixel tiles (= 64 latent units) match the
            //    decoder tile size and give clean seam-free reconstruction.
            const int enc_tile = (hr_width > 1024 || hr_height > 1024) ? 512 : 0;
            const int enc_overlap = 64;
            // enc_tile_batch: explicit request > vae_tile_batch > 1.
            const int enc_tile_batch =
                req.vae_enc_tile_batch > 0 ? req.vae_enc_tile_batch
                                           : std::max(1, req.vae_tile_batch);
            // Activation budget for a (tile_batch) tiles or full image.
            const int budget_px = (enc_tile > 0) ? enc_tile : std::max(hr_width, hr_height);
            const std::size_t encode_act_bytes =
                static_cast<std::size_t>(1400.0 * 1024 * 1024
                    * double(budget_px * budget_px) / (512.0 * 512.0) * enc_tile_batch);

            // Choose the encode device:
            //   - If ESRGAN ran on an aux, the image is already there →
            //     encode on the aux (coordinated placement), latent
            //     crosses back at the end (5-10x smaller than image).
            //   - Else (ESRGAN ran local), encode local; eviction wraps
            //     in ensure_vram_for_stage as before.
            const torch::Device encode_dev = esrgan_was_remote ? esrgan_dev : device;

            if (encode_dev == device) {
                mgr.ensure_vram_for_stage(encode_act_bytes, keep_decode);
            }
            spdlog::info("hires-fix VAE.encode: image [{}x{}], tile={}, overlap={}, "
                         "tile_batch={}, on {} (esrgan_was_remote={})",
                         hr_width, hr_height, enc_tile, enc_overlap, enc_tile_batch,
                         encode_dev.str(), esrgan_was_remote);

            torch::Tensor z_mean;
            auto enc_t0 = std::chrono::steady_clock::now();
            if (encode_dev == device) {
                if (mgr.device().is_cuda()) cudaDeviceSynchronize();
                z_mean = tiled_vae_encode_mean(vae_dec, img_pm1,
                                               /*tile=*/enc_tile,
                                               /*overlap=*/enc_overlap,
                                               /*tile_batch=*/enc_tile_batch);
                if (mgr.device().is_cuda()) cudaDeviceSynchronize();
            } else {
                // Cross-GPU encode: image is already on encode_dev (from
                // ESRGAN handoff); load VAE there via the global cache.
                auto vae_file = mgr.current_vae_override()
                              ? mgr.current_vae_override()
                              : mgr.current_checkpoint();
                const std::string vae_prefix =
                    mgr.current_vae_override() ? "" : "first_stage_model.";
                auto handle = global_vae_cache().get(
                    vae_file, vae_prefix, encode_dev, mgr.label());
                {
                    c10::cuda::CUDAGuard g(encode_dev);
                    z_mean = tiled_vae_encode_mean(handle.model, img_pm1,
                                                    /*tile=*/enc_tile,
                                                    /*overlap=*/enc_overlap,
                                                    /*tile_batch=*/enc_tile_batch);
                    torch::cuda::synchronize(encode_dev.index());
                }
            }
            auto enc_t1 = std::chrono::steady_clock::now();
            spdlog::info("hires-fix VAE.encode: {} ms on {}",
                         std::chrono::duration_cast<std::chrono::milliseconds>(enc_t1 - enc_t0).count(),
                         encode_dev.str());
            // Transfer latent back to local device for hires denoise (UNet
            // lives there). Latent is tiny (~few hundred KiB at hires).
            if (encode_dev != device) {
                auto t_back = std::chrono::steady_clock::now();
                z_mean = z_mean.to(device, /*non_blocking=*/true);
                if (device.is_cuda()) {
                    c10::cuda::CUDAGuard g(device);
                    torch::cuda::synchronize(device.index());
                }
                const auto ms_back = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_back).count();
                spdlog::info("hires-fix VAE.encode: latent xfer {} → {} in {:.1f} ms ({:.1f} KiB)",
                             encode_dev.str(), device.str(), ms_back,
                             (z_mean.numel() * z_mean.element_size()) / 1024.0);
            }
            x_hr = (z_mean * kSDXLScalingFactor).to(dtype);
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

        // 2) Build a hires Karras schedule and slice off the high-sigma front
        //    for img2img. karras_sigmas returns [sigma_max, ..., sigma_min, 0]
        //    (DECREASING). denoise=1 → start at idx 0 (full schedule); denoise=0
        //    → start at sigma_min (no-op). Standard A1111: keep the tail.
        auto sigmas_hr_full = karras_sigmas(hr_steps, sigma_min, sigma_max, 7.0, device).to(torch::kFloat32);
        const int total = static_cast<int>(sigmas_hr_full.size(0));
        int start_idx = std::clamp(
            static_cast<int>(std::round((1.0f - hr_denoise) * (total - 1))),
            0, total - 1);
        auto sigmas_hr = sigmas_hr_full.slice(0, start_idx, total);  // keep [start_idx, total)
        const double sigma_start = sigmas_hr[0].item<double>();
        spdlog::info("hires-fix: sigma_start={:.3f} (idx {}/{}), {} sigmas → {} denoise steps",
                     sigma_start, start_idx, total - 1,
                     sigmas_hr.size(0), sigmas_hr.size(0) - 1);

        // 3) Add noise at sigma_start: x_noised = x_hr + noise * sigma_start.
        //    (k-diffusion / forge img2img convention.)
        torch::manual_seed(static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ULL);
        auto noise_hr = torch::randn({1, 4, H_lat_hr, W_lat_hr},
                                     torch::TensorOptions().dtype(torch::kFloat32).device(device));
        x_hr = x_hr.to(torch::kFloat32) + noise_hr * sigma_start;
        x_hr = x_hr.to(dtype);

        // 4) Rebuild added_cond with the new target size — matches A1111 hires.
        auto added_cond_pos_hr = make_added_cond(
            pos.pooled, req.height, req.width, 0, 0, hr_height, hr_width).to(device);
        auto added_cond_neg_hr = make_added_cond(
            neg.pooled, req.height, req.width, 0, 0, hr_height, hr_width).to(device);
        added_cond_batch = torch::cat({added_cond_neg_hr, added_cond_pos_hr}, /*dim=*/0).to(dtype);

        // 5) Ensure activation budget at the new resolution, and free the VAE
        //    (we just used it for the encode and won't need it again until the
        //    final decode after this block). Then reload UNet — the ESRGAN
        //    branch evicted it for the encode.
        {
            mgr.unload_vae();
            const double pixel_scale = double(hr_width * hr_height) / (640.0 * 768.0);
            const std::size_t unet_activations =
                static_cast<std::size_t>(600.0 * 1024 * 1024 * pixel_scale);
            mgr.ensure_vram_for_stage(unet_activations, {ComponentKind::UNet});
            (void)mgr.get_unet();   // rebind the lambda's UNet reference
            // Re-apply LoRAs onto the reloaded UNet (the unload/reload cycle
            // lost the prior in-place patch).
            if (use_esrgan) {
                for (const auto& [lfile, lscale] : req.resolved_loras) {
                    if (!lfile) continue;
                    apply_lora(*unet, *lfile, "lora_unet_", lscale);
                }
            }
        }

        // Reset DeepCache for the hires pass: the latent resolution AND the
        // step indices both change, so the previously cached deep feature is
        // no longer compatible. Apply the hires-specific cache interval if
        // the request specified one; otherwise inherit the base interval.
        deepcache.cached_feature = torch::Tensor();
        deepcache.step_idx = 0;
        if (req.hires_cache_interval > 0) {
            deepcache.interval = req.hires_cache_interval;
        }
        if (deepcache.interval > 1) {
            spdlog::info("DeepCache (hires): interval={}, branch_id={}",
                         deepcache.interval, deepcache.branch_id);
        }

        // 6) Re-sample from the noised hires latent through the truncated schedule.
        //    Hires-fix uses the same sampler the user picked for the base pass.
        x_final = sample(sampler_choice, x_hr, sigmas_hr, denoise,
                         /*generator=*/nullptr, /*eta=*/1.0, /*s_noise=*/1.0);
        out_width  = hr_width;
        out_height = hr_height;

        auto xf = x_final.to(torch::kFloat32);
        spdlog::info("hires-fix x_final: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     xf.mean().item<float>(), xf.std().item<float>(),
                     xf.min().item<float>(), xf.max().item<float>());
    }

    // ---------- Stage 3: VAE decode (tiled) ----------
    // VAE decodes one tile at a time. Per-tile fp32 peak (cuDNN workspace +
    // intermediate activations + skip residuals chained across the decoder)
    // measured at ~1.4 GiB on SDXL at 64-latent / 512px tiles — the 400 MiB
    // figure that originally lived here was off by ~3× and triggered an OOM
    // on the 4060 Ti once the predictor decided UNet could co-reside with VAE.
    // Scale with tile area; tile_batch multiplies peak directly.
    const int sdxl_tile_size = req.vae_tile_size > 0 ? req.vae_tile_size : 64;
    const int sdxl_tile_batch = std::max(1, req.vae_tile_batch);
    // Predict VAE peak BEFORE ensure_vram_for_stage so the cross-GPU
    // decision sees the actual current free state — running eviction
    // first would always make the local card "have room" and the cross-
    // GPU branch would never fire even when transferring would be cheaper.
    const std::size_t predicted_vae_activations = [&]{
        const auto key = StagePeakMeter::Key{
            "sdxl:vae_decode",
            hash_shape({sdxl_tile_size, sdxl_tile_batch})};
        const std::size_t measured = mgr.registry().peaks().predicted(key);
        const int tile_pixels = sdxl_tile_size * 8 * sdxl_tile_size * 8;
        const std::size_t seed = static_cast<std::size_t>(
            1400.0 * 1024 * 1024 * (double)tile_pixels / (512.0 * 512.0)
            * sdxl_tile_batch);
        return measured > 0 ? measured : seed;
    }();
    // Full bytes the local card would have to clear for an in-place decode:
    // activations + cuDNN workspace + the VAE weights themselves if not yet
    // resident. The aux finder returns a sibling device when local can't
    // meet this WITHOUT eviction — i.e. we'd rather pay one small latent
    // transfer than evict a 5 GiB UNet and reload it later.
    const std::size_t predicted_vae_bytes =
        predicted_vae_activations +
        320ULL * 1024 * 1024 +    // VAE weights
        256ULL * 1024 * 1024;      // cuDNN workspace headroom

    torch::Device decode_device = mgr.device();
    if (vae_aux_finder_) {
        // Pass the exact VAE file pointer + prefix so the finder can check
        // VAECache residency on each sibling. With the operator-configured
        // override in foxburrow.ini, all SDXL checkpoints share the same
        // VAE file — a sibling that loaded it for a DIFFERENT checkpoint
        // is still a cache hit for this request.
        const auto* vae_file = mgr.current_vae_override()
                             ? mgr.current_vae_override().get()
                             : mgr.current_checkpoint().get();
        const std::string vae_prefix =
            mgr.current_vae_override() ? "" : "first_stage_model.";
        if (auto aux = vae_aux_finder_(predicted_vae_bytes, vae_file, vae_prefix); aux) {
            decode_device = *aux;
        }
    }

    // Only run local-side eviction if we're staying local — cross-GPU
    // handoff means we DON'T want to evict our UNet just so VAE could
    // co-reside, because the whole point of going cross-GPU is to keep
    // the UNet where it is.
    if (decode_device == mgr.device()) {
        mgr.ensure_vram_for_stage(predicted_vae_activations,
                                  {ComponentKind::VAE});
    }

    auto vae_t0 = std::chrono::steady_clock::now();
    if (mgr.device().is_cuda()) cudaDeviceSynchronize();

    torch::Tensor img;
    if (decode_device == mgr.device()) {
        // Local path — load VAE OUTSIDE the recovery scope so its token
        // can be put in `active`. Otherwise the recovery loop happily
        // evicts the just-loaded VAE on every retry (it has the lowest
        // score: tiny + acc=1) and we thrash forever.
        auto vae_ref = mgr.get_vae();
        auto z_for_vae = (x_final.to(torch::kFloat32) / kSDXLScalingFactor);
        spdlog::info("z_for_vae: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     z_for_vae.mean().item<float>(), z_for_vae.std().item<float>(),
                     z_for_vae.min().item<float>(), z_for_vae.max().item<float>());

        StagePeakMeter::Probe probe(
            mgr.registry().peaks(),
            StagePeakMeter::Key{"sdxl:vae_decode",
                                hash_shape({sdxl_tile_size, sdxl_tile_batch})});
        img = with_oom_recovery(
            mgr.device(), mgr.registry(),
            std::unordered_set<VRAMRegistry::Token>{mgr.token_vae()},
            [&]{
                return tiled_vae_decode(vae_ref, z_for_vae, sdxl_tile_size,
                                         req.vae_tile_overlap, sdxl_tile_batch);
            });
        if (mgr.device().is_cuda()) cudaDeviceSynchronize();
        probe.sample();
    } else {
        // Cross-GPU path — transfer latent, decode on aux via VAECache.
        const auto t_xfer_start = std::chrono::steady_clock::now();
        auto x_final_aux = x_final.to(decode_device, /*non_blocking=*/true);
        if (decode_device.is_cuda()) {
            c10::cuda::CUDAGuard g(decode_device);
            torch::cuda::synchronize(decode_device.index());
        }
        const auto ms_xfer = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_xfer_start).count();
        spdlog::info("vae-aux: latent {:.1f} KiB transferred {} → {} in {:.1f} ms",
                     (x_final.numel() * x_final.element_size()) / 1024.0,
                     mgr.device().str(), decode_device.str(), ms_xfer);

        auto* aux_registry = vram_registry_for(decode_device);
        if (!aux_registry) aux_registry = &mgr.registry();  // best-effort fallback

        // Load VAE on aux BEFORE entering recovery so the token can sit
        // in the active set — otherwise recovery would evict the just-
        // loaded VAE on every retry.
        auto vae_file = mgr.current_vae_override()
                      ? mgr.current_vae_override()
                      : mgr.current_checkpoint();
        const std::string prefix =
            mgr.current_vae_override() ? "" : "first_stage_model.";
        auto handle = global_vae_cache().get(
            vae_file, prefix, decode_device, mgr.label());
        auto z_for_vae = (x_final_aux.to(torch::kFloat32) / kSDXLScalingFactor);

        // Cross-GPU we'd rather clamp tile_batch to 1 — the target was
        // chosen because it has more free VRAM, not because it's gigantic.
        // Forcing 1 keeps the worst-case activation peak well below local
        // (would-have-been-OOM) and respects the spirit of the handoff.
        const int aux_tile_batch = 1;

        StagePeakMeter::Probe probe(
            aux_registry->peaks(),
            StagePeakMeter::Key{"sdxl:vae_decode",
                                hash_shape({sdxl_tile_size, aux_tile_batch})});
        img = with_oom_recovery(
            decode_device, *aux_registry,
            std::unordered_set<VRAMRegistry::Token>{handle.token},
            [&]{
                return tiled_vae_decode(handle.model, z_for_vae,
                                         sdxl_tile_size,
                                         req.vae_tile_overlap, aux_tile_batch);
            });
        if (decode_device.is_cuda()) {
            c10::cuda::CUDAGuard g(decode_device);
            torch::cuda::synchronize(decode_device.index());
        }
        probe.sample();

        // Transfer image back to the original device so the rest of the
        // pipeline (encoding, output assembly) works without surprises.
        const auto t_back_start = std::chrono::steady_clock::now();
        img = img.to(mgr.device(), /*non_blocking=*/true);
        if (mgr.device().is_cuda()) cudaDeviceSynchronize();
        const auto ms_back = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_back_start).count();
        spdlog::info("vae-aux: image {:.1f} MiB transferred {} → {} in {:.1f} ms",
                     (img.numel() * img.element_size()) / (1024.0 * 1024.0),
                     decode_device.str(), mgr.device().str(), ms_back);
    }
    auto vae_t1 = std::chrono::steady_clock::now();
    spdlog::info("VAE decode: {} ms (tile={}lat={}px, overlap={}, tile_batch={})",
                 std::chrono::duration_cast<std::chrono::milliseconds>(vae_t1 - vae_t0).count(),
                 sdxl_tile_size, sdxl_tile_size * 8, req.vae_tile_overlap, sdxl_tile_batch);
    {
        spdlog::info("vae img: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     img.mean().item<float>(), img.std().item<float>(),
                     img.min().item<float>(), img.max().item<float>());
    }
    // Keep VAE warm too — next request's ensure_vram_for will evict if needed.

    // [-1, 1] → [0, 1] → uint8 RGB row-major
    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);                 // [1, 3, H, W]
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
sdxl_generate_batch_impl(ComponentManager& mgr, const ClipBPE& bpe,
                         const AuxDeviceFinder& aux_finder,
                         const VAEAuxFinder& vae_aux_finder,
                         const UpscalerAuxFinder& upscaler_aux_finder,
                         const std::vector<GenerateRequest>& reqs_in)
{
    const int N = static_cast<int>(reqs_in.size());
    if (N == 0) return {};
    if (N == 1) {
        std::vector<GeneratedImage> out;
        out.push_back(sdxl_generate_impl(mgr, bpe, aux_finder, vae_aux_finder,
                                          upscaler_aux_finder, reqs_in[0]));
        return out;
    }

    // Patch all reqs with auto-detected prediction/zsnr (identical across the
    // batch by can_batch contract; do it once on a representative).
    std::vector<GenerateRequest> reqs = reqs_in;
    if (reqs[0].prediction == PredictionType::Epsilon && mgr.detected_v_prediction()) {
        for (auto& r : reqs) r.prediction = PredictionType::VPrediction;
        spdlog::info("[batch] auto-detected v_prediction from checkpoint");
    }
    if (reqs[0].zsnr < 0 && mgr.detected_ztsnr()) {
        for (auto& r : reqs) r.zsnr = 1;
    }

    if (reqs[0].width % 8 != 0 || reqs[0].height % 8 != 0) {
        throw std::invalid_argument("width and height must be multiples of 8");
    }

    const auto device = mgr.device();
    const auto dtype  = mgr.inference_dtype();

    // Same LoRA-warmth bookkeeping as the single-shot path.
    static thread_local bool last_request_had_loras_batch = false;
    if (!reqs[0].resolved_loras.empty() || last_request_had_loras_batch) {
        mgr.invalidate_loaded();
    }
    last_request_had_loras_batch = !reqs[0].resolved_loras.empty();

    torch::NoGradGuard no_grad;

    auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[batch] generating {} samples at {}x{}, steps={}",
                 N, reqs[0].width, reqs[0].height, reqs[0].steps);

    // ---------- Stage 1: text encoding for all N requests ----------
    mgr.ensure_vram_for_stage(/*activation_bytes=*/128ULL * 1024 * 1024,
                              {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
    auto& clip_l = mgr.get_clip_l();
    auto& clip_g = mgr.get_clip_g();

    for (const auto& [lfile, lscale] : reqs[0].resolved_loras) {
        if (!lfile) continue;
        int n = apply_lora(*clip_l, *lfile, "lora_te1_", lscale);
        if (n > 0) spdlog::info("[batch] lora: applied {} CLIP-L params (scale={:.2f})", n, lscale);
    }

    std::vector<EncodedSide> negs, poses;
    negs.reserve(N); poses.reserve(N);
    for (int i = 0; i < N; ++i) {
        auto pos = encode_prompt(clip_l, clip_g, bpe, reqs[i].positive_prompt, device);
        auto neg = encode_prompt(clip_l, clip_g, bpe, reqs[i].negative_prompt, device);
        align_chunk_counts(pos, neg, clip_l, clip_g, bpe, device);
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
    const bool use_zsnr =
        (reqs[0].zsnr < 0) ? (reqs[0].prediction == PredictionType::VPrediction)
                           : (reqs[0].zsnr != 0);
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
    const auto sampler_choice   = parse_sampler(reqs[0].sampler).value_or(Sampler::EulerA);
    const auto scheduler_choice = parse_scheduler(reqs[0].scheduler).value_or(SigmaScheduler::Karras);
    auto sigmas = build_sigmas(scheduler_choice, reqs[0].steps, schedule, device)
                      .to(torch::kFloat32);

    // ---------- Per-sample seeded initial noise ----------
    const int64_t H_latent = reqs[0].height / 8;
    const int64_t W_latent = reqs[0].width  / 8;
    std::vector<torch::Tensor> noise_rows;
    noise_rows.reserve(N);
    for (int i = 0; i < N; ++i) {
        int64_t seed = reqs[i].seed;
        if (seed < 0) {
            std::random_device rd;
            seed = (static_cast<int64_t>(rd()) << 32) | rd();
            if (seed < 0) seed = -seed;
        }
        torch::manual_seed(static_cast<uint64_t>(seed));
        auto row = torch::randn({1, 4, H_latent, W_latent},
                                torch::TensorOptions().dtype(torch::kFloat32).device(device));
        noise_rows.push_back(row);
    }
    auto x = torch::cat(noise_rows, /*dim=*/0);   // [N, 4, H, W]
    x = x * sigmas[0].item<double>();
    x = x.to(dtype);

    // ---------- Stage 2: batched denoise ----------
    // Activation memory scales with (pixels * batch).
    {
        const double pixel_scale = double(reqs[0].width * reqs[0].height) / (640.0 * 768.0);
        const std::size_t unet_activations =
            static_cast<std::size_t>(600.0 * 1024 * 1024 * pixel_scale * N);
        mgr.ensure_vram_for_stage(unet_activations, {ComponentKind::UNet});
    }
    auto& unet = mgr.get_unet();
    for (const auto& [lfile, lscale] : reqs[0].resolved_loras) {
        if (!lfile) continue;
        int n = apply_lora(*unet, *lfile, "lora_unet_", lscale);
        spdlog::info("[batch] lora: applied {} UNet params (scale={:.2f})", n, lscale);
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
    auto denoise = [&](const torch::Tensor& x_in, double sigma) -> torch::Tensor {
        report_step(progress_step, progress_total);
        ++progress_step;
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_in * c_in;                       // [N, 4, H, W]
        auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);  // [2N, 4, H, W]
        auto sigma_t = torch::tensor({sigma}, torch::kFloat32);
        auto t = schedule.sigma_to_t(sigma_t).item<float>();
        auto t_batched = torch::full({2 * N}, t,
                                     torch::TensorOptions().dtype(torch::kLong).device(device));

        auto model_out = unet->forward(x_batched, t_batched, context_batch, added_cond_batch);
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

    auto t_unet0 = std::chrono::steady_clock::now();
    auto x_final = sample(sampler_choice, x, sigmas, denoise,
                          /*generator=*/nullptr, /*eta=*/1.0, /*s_noise=*/1.0);
    auto t_unet1 = std::chrono::steady_clock::now();
    spdlog::info("[batch] UNet sampling: {} ms ({} samples, {} steps)",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_unet1 - t_unet0).count(),
                 N, reqs[0].steps);

    // ---------- Stage 3: batched VAE decode ----------
    const int sdxl_tile_size = reqs[0].vae_tile_size > 0 ? reqs[0].vae_tile_size : 64;
    const int sdxl_tile_batch = std::max(1, reqs[0].vae_tile_batch);
    {
        const int tile_pixels = sdxl_tile_size * 8 * sdxl_tile_size * 8;
        const std::size_t seed =
            static_cast<std::size_t>(1400.0 * 1024 * 1024
                * double(tile_pixels) / (512.0 * 512.0) * N * sdxl_tile_batch);
        // Cold-start seed; the StagePeakMeter overrides this once we've
        // observed one batch decode at this shape.
        const auto key = StagePeakMeter::Key{
            "sdxl:vae_decode_batch",
            hash_shape({sdxl_tile_size, sdxl_tile_batch, N})};
        const std::size_t measured = mgr.registry().peaks().predicted(key);
        const std::size_t vae_activations = measured > 0 ? measured : seed;
        mgr.ensure_vram_for_stage(vae_activations, {ComponentKind::VAE});
    }
    auto z_for_vae = x_final.to(torch::kFloat32) / kSDXLScalingFactor;
    auto vae = mgr.get_vae();
    auto t_vae0 = std::chrono::steady_clock::now();
    auto img = tiled_vae_decode(vae, z_for_vae, sdxl_tile_size, reqs[0].vae_tile_overlap, sdxl_tile_batch);  // [N, 3, H, W]
    auto t_vae1 = std::chrono::steady_clock::now();
    spdlog::info("[batch] VAE decode: {} ms",
                 std::chrono::duration_cast<std::chrono::milliseconds>(t_vae1 - t_vae0).count());

    // ---------- Pack outputs ----------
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
                           const ClipBPE& bpe, VRAMRegistry* registry)
    : mgr_(device, inference_dtype, registry), bpe_(bpe) {}

void SDXLPipeline::set_bundle(Bundle bundle) {
    mgr_.set_checkpoint(std::move(bundle.primary));
    // bundle.vae is optional — null means "use the VAE embedded in the
    // checkpoint", non-null means a standalone VAE file (e.g.
    // sdxl-vae-fp16-fix) supplied by the dispatcher per request.
    mgr_.set_vae_override(std::move(bundle.vae));
}

GeneratedImage SDXLPipeline::generate(const GenerateRequest& req) {
    return sdxl_generate_impl(mgr_, bpe_, aux_finder_, vae_aux_finder_,
                              upscaler_aux_finder_, req);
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
SDXLPipeline::generate_batch(const std::vector<GenerateRequest>& reqs) {
    return sdxl_generate_batch_impl(mgr_, bpe_, aux_finder_, vae_aux_finder_,
                                     upscaler_aux_finder_, reqs);
}

bool SDXLPipeline::can_batch(const GenerateRequest& a, const GenerateRequest& b) const {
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
    // Per-sample CFG scales differ — handled in the batched mix.
    // Hires fix in v1: refuse to batch (different reqs may hit different paths).
    if (a.hires_upscale > 1.001f || b.hires_upscale > 1.001f) return false;
    if (a.vae_tile_size    != b.vae_tile_size)    return false;
    if (a.vae_tile_overlap != b.vae_tile_overlap) return false;
    if (!lora_stacks_match(a.loras, b.loras))     return false;
    // VAE source must agree — the pipeline only binds one bundle per batch,
    // so different overrides can't be served together.
    if (a.vae_override != b.vae_override) return false;
    return true;
}

SDXLMarkers detect_sdxl_markers(SafetensorsFile& f) {
    SDXLMarkers m;
    m.v_pred = f.get("v_pred").has_value();
    m.ztsnr  = f.get("ztsnr").has_value();
    return m;
}

}  // namespace foxburrow
