#include "foxburrow/operators.hpp"

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/job_store.hpp"
#include "foxburrow/oom_recovery.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

// Local helpers — encode a single CLIP chunk. These mirror the
// previously-private helpers in pipeline.cpp's anonymous namespace,
// hoisted here so the operator catalog is self-contained.
namespace {

torch::Tensor encode_clip_l_chunk_op(CLIPLEncoder& clip, const PromptChunk& chunk,
                                      torch::Device device, torch::Dtype out_dtype) {
    auto ids = torch::tensor(chunk.tokens,
        torch::TensorOptions().dtype(torch::kLong).device(device)).unsqueeze(0);
    auto z = clip->forward(ids);   // [1, 77, 768]
    return z.to(out_dtype);
}

std::pair<torch::Tensor, torch::Tensor>
encode_clip_g_chunk_op(CLIPGEncoder& clip, const PromptChunk& chunk,
                       torch::Device device, torch::Dtype out_dtype) {
    auto ids = torch::tensor(chunk.tokens,
        torch::TensorOptions().dtype(torch::kLong).device(device)).unsqueeze(0);
    auto [seq, pooled] = clip->forward(ids);   // [1,77,1280], [1,1280]
    return {seq.to(out_dtype), pooled.to(out_dtype)};
}

}  // namespace

// ---------------------------------------------------------------------------
// op_clip_l_encode
// ---------------------------------------------------------------------------
EncodedSideL op_clip_l_encode(
    CLIPLEncoder& clip_l,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype)
{
    auto frags = parse_attention(prompt);
    auto chunks = build_chunks(frags, bpe, PadTokenPolicy::EOS);
    std::vector<torch::Tensor> pieces;
    pieces.reserve(chunks.size());
    for (auto& c : chunks) {
        pieces.push_back(encode_clip_l_chunk_op(clip_l, c, device, out_dtype));
    }
    EncodedSideL out;
    out.sequence  = torch::cat(pieces, /*dim=*/1);   // [1, 77*N, 768]
    out.num_chunks = static_cast<int>(chunks.size());
    return out;
}

// ---------------------------------------------------------------------------
// op_clip_g_encode
// ---------------------------------------------------------------------------
EncodedSideG op_clip_g_encode(
    CLIPGEncoder& clip_g,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype)
{
    auto frags = parse_attention(prompt);
    auto chunks = build_chunks(frags, bpe, PadTokenPolicy::Zero);
    std::vector<torch::Tensor> seq_pieces;
    seq_pieces.reserve(chunks.size());
    // SDXL convention: pooled comes from the LAST chunk only. Forge / A1111
    // align on this.
    torch::Tensor last_pooled;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        auto [seq, pooled] = encode_clip_g_chunk_op(clip_g, chunks[i], device, out_dtype);
        seq_pieces.push_back(std::move(seq));
        if (i + 1 == chunks.size()) last_pooled = std::move(pooled);
    }
    EncodedSideG out;
    out.sequence   = torch::cat(seq_pieces, /*dim=*/1);   // [1, 77*N, 1280]
    out.pooled     = last_pooled;                          // [1, 1280]
    out.num_chunks = static_cast<int>(chunks.size());
    return out;
}

// ---------------------------------------------------------------------------
// op_concat_sdxl_conds
// ---------------------------------------------------------------------------
torch::Tensor op_concat_sdxl_conds(const EncodedSideL& l,
                                    const EncodedSideG& g,
                                    torch::Dtype out_dtype)
{
    if (l.num_chunks != g.num_chunks) {
        throw std::invalid_argument(
            "op_concat_sdxl_conds: CLIP-L (" + std::to_string(l.num_chunks)
            + " chunks) and CLIP-G (" + std::to_string(g.num_chunks)
            + " chunks) must be chunk-aligned");
    }
    // SDXL combines the two embedding streams along the FEATURE dim:
    // [1, 77*N, 768] + [1, 77*N, 1280] → [1, 77*N, 2048].
    return torch::cat({l.sequence, g.sequence}, /*dim=*/-1).to(out_dtype);
}

// ---------------------------------------------------------------------------
// op_unet_sample
//
// The denoising loop, lifted out of the closure in sdxl_generate_impl.
// Same math; explicit inputs. Builds an internal denoise lambda that
// captures the params + a per-call regional_latent mask cache.
// ---------------------------------------------------------------------------
torch::Tensor op_unet_sample(
    SDXLUNet& unet,
    VRAMRegistry& registry,
    VRAMRegistry::Token unet_token,
    const DDPMSchedule& schedule,
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const torch::Tensor& context_batch,
    torch::Tensor&       added_cond_batch,
    Sampler sampler_choice,
    bool   v_pred,
    float  cfg_scale,
    UNetCache* deepcache,
    RegionalLatentParams* regional_latent,
    RegionalAttnState*    attn_state,
    const MaskBlendCtx*   mask_blend,
    std::function<void(int, int)> progress_cb,
    at::Generator* generator)
{
    if (regional_latent && attn_state) {
        throw std::invalid_argument(
            "op_unet_sample: regional_latent and attn_state are mutually exclusive");
    }

    const torch::Device device = x_init.device();
    const int progress_total = static_cast<int>(sigmas.size(0)) - 1;
    int progress_step = 0;

    // Lazy latent-mode mask cache. Materialized on first denoise call
    // once we know the latent dims (they come from x_in passed in).
    torch::Tensor latent_masks;

    // Soft-inpaint per-step latent blend. Forge's latent_blend with a
    // magnitude-preserving interpolation. Returns the blended x_0.
    auto soft_latent_blend =
        [&](const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& t,
            float detail_preservation) -> torch::Tensor
    {
        // t is per-channel mask broadcastable to a/b ([1,4,H,W] or [1,1,H,W]).
        // For per-channel norm we reduce only the slot-0 channel of t when
        // multi-channel (matches Forge's t3 = t[0].unsqueeze(0).unsqueeze(0)).
        auto t2 = t;
        torch::Tensor t3;
        if (t.dim() == 4) {
            t3 = t.slice(/*dim=*/1, /*start=*/0, /*end=*/1);  // [N, 1, H, W]
        } else {
            t3 = t;
        }
        auto one_minus_t2 = 1.0 - t2;
        auto one_minus_t3 = 1.0 - t3;

        // Linear interp in sampler dtype.
        auto image_interp = a * one_minus_t2 + b * t2;

        // Magnitudes are computed in fp64 to safely raise to high powers.
        auto a_f64 = a.to(torch::kFloat64);
        auto b_f64 = b.to(torch::kFloat64);
        auto t3_64 = t3.to(torch::kFloat64);
        auto one_minus_t3_64 = 1.0 - t3_64;

        auto eps_t = torch::tensor(1.0e-5, a_f64.options());
        auto current_mag = image_interp.to(torch::kFloat64)
                              .norm(/*p=*/2, /*dim=*/{1}, /*keepdim=*/true)
                              .add(eps_t);
        auto a_mag = a_f64.norm(/*p=*/2, /*dim=*/{1}, /*keepdim=*/true)
                          .pow(detail_preservation) * one_minus_t3_64;
        auto b_mag = b_f64.norm(/*p=*/2, /*dim=*/{1}, /*keepdim=*/true)
                          .pow(detail_preservation) * t3_64;
        auto desired_mag = (a_mag + b_mag).pow(1.0 / detail_preservation);

        auto scale_tensor = (desired_mag / current_mag).to(image_interp.dtype());
        return image_interp * scale_tensor;
    };

    // Materialize once per call: the modified-mask cache keyed by sigma
    // is not worth it (sigmas differ each step). Just compute inline.
    auto apply_mask_blend =
        [&](const torch::Tensor& denoised, double sigma) -> torch::Tensor
    {
        if (!mask_blend) return denoised;
        // Move/cast init_latent + nmask to denoised's dtype/device lazily.
        // We don't cache here because the sampler may run on a different
        // device than where they were prepared.
        auto init_l = mask_blend->init_latent.to(denoised.device(), denoised.dtype());
        auto nmask  = mask_blend->nmask.to(denoised.device(), denoised.dtype());

        if (!mask_blend->soft) {
            // Standard binary blend (also Forge default path).
            auto mask = 1.0 - nmask;
            return denoised * nmask + init_l * mask;
        }
        // Soft path. modified_nmask = pow(nmask, sigma^power * scale).
        const double exponent =
            std::pow(std::max(sigma, 0.0), mask_blend->power) * mask_blend->scale;
        auto modified_nmask = nmask.pow(exponent);
        return soft_latent_blend(init_l, denoised, modified_nmask,
                                  mask_blend->detail_preservation);
    };

    auto denoise = [&](const torch::Tensor& x_in, double sigma) -> torch::Tensor {
        if (progress_cb) progress_cb(progress_step, progress_total);
        ++progress_step;

        // Preconditioning (sigma_data = 1): scale x by 1/√(σ²+1).
        const double c_in = 1.0 / std::sqrt(sigma * sigma + 1.0);
        auto x_scaled = x_in * c_in;

        // sigma → continuous t via DDPM schedule.
        auto sigma_t = torch::tensor({sigma}, torch::kFloat32);
        auto t = schedule.sigma_to_t(sigma_t).item<float>();
        // t_batched length matches the doubled batch dim (2 × N samples).
        // x_in has shape [N, 4, H, W] (N≥1 for peer-batched runs); after
        // the CFG cat below it becomes [2N, 4, H, W], and the UNet needs
        // [2N] timesteps. The old hard-coded {2} length crashed for N>1.
        const int64_t batched_B = x_in.size(0) * 2;
        auto t_batched = torch::full({batched_B}, t,
            torch::TensorOptions().dtype(torch::kLong).device(device));

        auto calc_denoised = [&](const torch::Tensor& out) {
            if (v_pred) {
                const double c_skip = 1.0 / (sigma * sigma + 1.0);
                const double c_out  = -sigma / std::sqrt(sigma * sigma + 1.0);
                return x_in * c_skip + out * c_out;
            }
            return x_in - sigma * out;
        };

        // Latent regional mode — per-region UNet pass + mask composite.
        if (regional_latent) {
            if (!latent_masks.defined() && regional_latent->rp_parsed) {
                latent_masks = build_region_masks(
                    regional_latent->rp_parsed->regions,
                    x_in.size(2), x_in.size(3),
                    x_in.device(), x_in.scalar_type());
            }
            auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);
            torch::Tensor composite = torch::zeros_like(x_in);
            for (std::size_t i = 0; i < regional_latent->context_batches.size(); ++i) {
                auto& ctx_i   = regional_latent->context_batches[i];
                auto& added_i = regional_latent->added_cond_batches[i];
                auto model_out = with_oom_recovery(
                    device, registry,
                    std::unordered_set<VRAMRegistry::Token>{unet_token},
                    [&]{ return unet->forward(x_batched, t_batched,
                                              ctx_i, added_i,
                                              /*cache=*/nullptr); });
                auto ch = model_out.chunk(2, /*dim=*/0);
                auto out_cfg = ch[0] + cfg_scale * (ch[1] - ch[0]);
                out_cfg = out_cfg.to(x_in.dtype());
                auto xden_i = calc_denoised(out_cfg);
                auto mask_i = latent_masks.slice(0, i, i + 1);
                composite = composite + xden_i * mask_i;
            }
            // ADDBASE: one extra UNet pass with the base prompt's
            // conditioning, blended uniformly into the composite. Since
            // build_region_masks normalizes Σ mask_i = 1 at every pixel,
            // the composite above is a convex combination — multiplying
            // it by (1 - base_ratio) and adding base_ratio * x_den_base
            // preserves the per-pixel weighting. Skips entirely when
            // base_context is empty or base_ratio == 0.
            if (regional_latent->base_context.defined()
                && regional_latent->base_ratio > 0.0f)
            {
                auto base_out = with_oom_recovery(
                    device, registry,
                    std::unordered_set<VRAMRegistry::Token>{unet_token},
                    [&]{ return unet->forward(x_batched, t_batched,
                                              regional_latent->base_context,
                                              regional_latent->base_added_cond,
                                              /*cache=*/nullptr); });
                auto bch = base_out.chunk(2, /*dim=*/0);
                auto base_cfg = bch[0] + cfg_scale * (bch[1] - bch[0]);
                base_cfg = base_cfg.to(x_in.dtype());
                auto x_den_base = calc_denoised(base_cfg);
                const float br = regional_latent->base_ratio;
                composite = composite * (1.0f - br) + x_den_base * br;
            }
            return apply_mask_blend(composite, sigma);
        }

        // Default / attention-mode: one batched UNet pass for CFG.
        auto x_batched = torch::cat({x_scaled, x_scaled}, /*dim=*/0);
        auto model_out = with_oom_recovery(
            device, registry,
            std::unordered_set<VRAMRegistry::Token>{unet_token},
            [&]{ return unet->forward(x_batched, t_batched,
                                      context_batch,
                                      added_cond_batch,
                                      deepcache); });
        auto chunks = model_out.chunk(2, /*dim=*/0);
        auto out_uncond = chunks[0];
        auto out_cond   = chunks[1];
        auto out_cfg    = out_uncond + cfg_scale * (out_cond - out_uncond);
        auto out        = out_cfg.to(x_in.dtype());
        return apply_mask_blend(calc_denoised(out), sigma);
    };

    RegionalScope rscope(attn_state);
    return sample(sampler_choice, x_init, sigmas, denoise,
                  generator,
                  /*eta=*/1.0, /*s_noise=*/1.0);
}

// ---------------------------------------------------------------------------
// op_vae_decode / op_vae_encode — facades, model-handle versions.
// ---------------------------------------------------------------------------
torch::Tensor op_vae_decode(
    AutoencoderKL& vae,
    const torch::Tensor& x_latent_scaled,
    int tile_size,
    int tile_overlap,
    int tile_batch)
{
    auto z = x_latent_scaled.to(torch::kFloat32) / kSDXLScalingFactor;
    return tiled_vae_decode(vae, z, tile_size, tile_overlap, std::max(1, tile_batch));
}

torch::Tensor op_vae_encode(
    AutoencoderKL& vae,
    const torch::Tensor& img_pm1,
    torch::Dtype out_dtype,
    int tile_size,
    int tile_overlap,
    int tile_batch)
{
    auto z = tiled_vae_encode_mean(vae, img_pm1, tile_size, tile_overlap,
                                    std::max(1, tile_batch));
    return (z * kSDXLScalingFactor).to(out_dtype);
}

// ---------------------------------------------------------------------------
// op_esrgan / op_bicubic
// ---------------------------------------------------------------------------
torch::Tensor op_esrgan(
    UpscalerSlot& slot,
    const torch::Tensor& img01,
    int tile_batch,
    std::size_t budget_bytes)
{
    const int img_h = static_cast<int>(img01.size(2));
    const int img_w = static_cast<int>(img01.size(3));
    auto& net = slot.net;
    const int up_tile_batch = std::max(1, tile_batch);
    const int auto_tile = pick_rrdbnet_tile_size(
        net->scale_, img_h, img_w, up_tile_batch,
        budget_bytes, /*tile_pad=*/10);
    RrdbnetTiledOptions opts;
    opts.tile_size     = auto_tile;
    opts.tile_pad      = 10;
    opts.tile_batch    = up_tile_batch;
    opts.channels_last = true;
    std::lock_guard<std::mutex> lk(*slot.mu);
    return rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
}

torch::Tensor op_bicubic(const torch::Tensor& img01,
                          int target_h, int target_w)
{
    if (img01.size(2) == target_h && img01.size(3) == target_w) return img01;
    namespace F = torch::nn::functional;
    return F::interpolate(img01,
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{int64_t(target_h), int64_t(target_w)})
            .mode(torch::kBicubic)
            .align_corners(false))
        .clamp(0.0f, 1.0f);
}

}  // namespace foxburrow
