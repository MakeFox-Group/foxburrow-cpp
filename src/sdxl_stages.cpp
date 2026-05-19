#include "foxburrow/sdxl_stages.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/operators.hpp"
#include "foxburrow/sdxl_helpers.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae_cache.hpp"

#include <spdlog/spdlog.h>

#include <ATen/Generator.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>

#include <chrono>
#include <future>
#include <memory>

namespace foxburrow {

namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Per-job per-device CUDA generator. torch::manual_seed reseeds ALL
// CUDA devices' default generators globally — two concurrent jobs on
// different workers would clobber each other and produce identical
// noise tensors (the seed of whichever called manual_seed last wins
// on every device). A local generator scopes seeding to this one
// call's randn / sampler usage and is concurrency-safe.
at::Generator make_job_generator(c10::Device device, uint64_t seed) {
    auto gen = at::cuda::detail::createCUDAGenerator(device.index());
    {
        std::lock_guard<std::mutex> lock(gen.mutex());
        gen.set_current_seed(seed);
    }
    return gen;
}

// Append empty-prompt chunk encodings to an EncodedSideL until it
// reaches `target_chunks`. Idempotent when already at target. Goes
// through the real CLIP-L forward pass (NOT zero-fill) because the
// model has positional biases that make the embedding of an EOS
// chunk meaningfully different from zeros — A1111 / forge match
// behavior depends on it.
void pad_encoded_l_to(EncodedSideL& s, int target_chunks,
                      CLIPLEncoder& clip_l, const ClipBPE& bpe,
                      torch::Device device, torch::Dtype dtype) {
    if (s.num_chunks >= target_chunks) return;
    auto frags  = parse_attention("");
    auto chunks = build_chunks(frags, bpe, PadTokenPolicy::EOS);
    const auto& chunk = chunks[0];
    for (int i = s.num_chunks; i < target_chunks; ++i) {
        auto ids = torch::tensor(chunk.tokens,
            torch::TensorOptions().dtype(torch::kLong).device(device)).unsqueeze(0);
        auto z = clip_l->forward(ids).to(dtype);
        s.sequence = torch::cat({s.sequence, z}, /*dim=*/1);
    }
    s.num_chunks = target_chunks;
}

// Same for EncodedSideG. The pooled embedding rolls forward to the
// last chunk encoded — SDXL convention takes pooled from the LAST
// chunk only (matches op_clip_g_encode).
void pad_encoded_g_to(EncodedSideG& s, int target_chunks,
                      CLIPGEncoder& clip_g, const ClipBPE& bpe,
                      torch::Device device, torch::Dtype dtype) {
    if (s.num_chunks >= target_chunks) return;
    auto frags  = parse_attention("");
    auto chunks = build_chunks(frags, bpe, PadTokenPolicy::Zero);
    const auto& chunk = chunks[0];
    for (int i = s.num_chunks; i < target_chunks; ++i) {
        auto ids = torch::tensor(chunk.tokens,
            torch::TensorOptions().dtype(torch::kLong).device(device)).unsqueeze(0);
        auto [zseq, zp] = clip_g->forward(ids);
        s.sequence = torch::cat({s.sequence, zseq.to(dtype)}, /*dim=*/1);
        s.pooled   = zp.to(dtype);
    }
    s.num_chunks = target_chunks;
}

// Image <-> CPU uint8 tensor adapters (StageBus carries tensors).
torch::Tensor image_to_tensor(const GeneratedImage& img) {
    auto t = torch::empty({img.height, img.width, 3},
                          torch::TensorOptions().dtype(torch::kUInt8));
    std::memcpy(t.data_ptr<std::uint8_t>(), img.rgb.data(), img.rgb.size());
    return t;
}

GeneratedImage tensor_to_image(const torch::Tensor& t) {
    auto c = t.to(torch::kCPU).contiguous();
    GeneratedImage out;
    out.height = static_cast<int>(c.size(0));
    out.width  = static_cast<int>(c.size(1));
    out.rgb.resize(static_cast<std::size_t>(out.height) * out.width * 3);
    std::memcpy(out.rgb.data(), c.data_ptr<std::uint8_t>(), out.rgb.size());
    return out;
}

// ---------------------------------------------------------------------------
// Stage VRAM prediction — uses REAL per-component byte sums from the
// safetensors file headers (via sdxl_component_bytes_on_device), plus
// a resolution-scaled activation estimate, plus cuDNN workspace.
//
// Activation bytes follow the calibrated formula the daemon already
// uses internally (600 MB at 640×768 for UNet, 1400 MB at 512² for
// VAE). StagePeakMeter learns the device-specific actuals at runtime
// — we could query it for the candidate worker, but at stage-build
// time placement hasn't happened yet, so the formula is the floor.
//
// cuDNN workspace: matches the daemon's reserved workspace (256 MB
// default, 384 MB on the 4060 Ti per foxburrow.ini).
constexpr std::size_t kCudnnWorkspaceBytes = 256ULL * 1024 * 1024;

// Look up the SDXL checkpoint file (cached safetensors) for a given
// model name via the dispatcher's ModelRegistry and FileCache.
// Returns nullptr if the checkpoint isn't discovered or accessible.
std::shared_ptr<SafetensorsFile> open_checkpoint(
    Dispatcher* disp, const std::string& model_label)
{
    if (!disp) return nullptr;
    auto entry = disp->registry().find_checkpoint(model_label);
    if (!entry) return nullptr;
    try {
        return disp->checkpoint_cache().get(entry->path);
    } catch (...) {
        return nullptr;
    }
}

// Look up a standalone VAE override file. The `vae_label` is the bare
// stem (e.g. "sdxl-vae-fp16-fix"); the file lives in the vaes dir
// configured in [dirs] of foxburrow.ini.
std::shared_ptr<SafetensorsFile> open_vae_override(
    Dispatcher* disp, const std::string& vae_label)
{
    if (!disp || vae_label.empty()) return nullptr;
    const auto& cfg = disp->config();
    auto path = resolve_vae_path(vae_label, cfg.vaes_dir);
    if (path.empty()) return nullptr;
    try {
        return disp->vae_cache().get(path);
    } catch (...) {
        return nullptr;
    }
}

// SDXL UNet sample stage. Weight bytes come from the checkpoint
// file's `model.diffusion_model.*` tensors at the pipeline's
// inference dtype. Activations scale with pixel count.
std::size_t predict_sdxl_unet_bytes(
    Dispatcher* disp,
    const std::string& model_label,
    int height, int width,
    c10::ScalarType inference_dtype)
{
    std::size_t weight_bytes = ComponentSizes::unet_bytes;   // safe fallback
    std::size_t measured = 0;
    if (auto file = open_checkpoint(disp, model_label); file) {
        measured = sdxl_component_bytes_on_device(
            *file, ComponentKind::UNet, inference_dtype, /*vae_override=*/false);
        if (measured > 0) weight_bytes = measured;
    }
    // SDXL UNet activations scale SUB-linearly with pixel count: the
    // network downsamples 8× internally and channel counts are fixed,
    // so feature-map memory is dominated by the FIRST downsample
    // level. Linear-in-pixel-count overstates by ~3× at hires sizes.
    // We cap at a measured-typical worst-case ceiling so the fit
    // resolver doesn't reject jobs the GPU can actually run.
    const double pixel_scale = double(width * height) / (640.0 * 768.0);
    std::size_t activation_bytes = static_cast<std::size_t>(
        600.0 * 1024.0 * 1024.0 * pixel_scale);
    constexpr std::size_t kActivationCeiling = 2560ULL * 1024 * 1024;
    if (activation_bytes > kActivationCeiling) {
        activation_bytes = kActivationCeiling;
    }
    return weight_bytes + activation_bytes + kCudnnWorkspaceBytes;
}

// SDXL text-encode stage. Weight bytes = CLIP-L + CLIP-G summed from
// the checkpoint file. Activations are tiny (~50 MB) so we use a
// flat allowance.
std::size_t predict_sdxl_text_encode_bytes(
    Dispatcher* disp,
    const std::string& model_label,
    c10::ScalarType inference_dtype)
{
    std::size_t clip_l = ComponentSizes::clip_l_bytes;
    std::size_t clip_g = ComponentSizes::clip_g_bytes;
    if (auto file = open_checkpoint(disp, model_label); file) {
        if (auto m = sdxl_component_bytes_on_device(
                *file, ComponentKind::CLIP_L, inference_dtype, false); m > 0)
            clip_l = m;
        if (auto m = sdxl_component_bytes_on_device(
                *file, ComponentKind::CLIP_G, inference_dtype, false); m > 0)
            clip_g = m;
    }
    constexpr std::size_t activation_bytes = 128ULL * 1024 * 1024;
    return clip_l + clip_g + activation_bytes + kCudnnWorkspaceBytes;
}

// SDXL VAE encode/decode. Weight bytes come from the standalone VAE
// override (if configured) or from `first_stage_model.*` inside the
// checkpoint. Activations scale per-TILE — the daemon always tiles
// the VAE (decode default 64 latent units = 512 px tile;
// encode auto-tiles at 512 px when output > 1024 px). Predicting
// at whole-image size overstates by 100×+ at hires resolutions.
std::size_t predict_sdxl_vae_bytes(
    Dispatcher* disp,
    const std::string& model_label,
    const std::string& vae_override_label,
    int height, int width,
    int tile_size,
    c10::ScalarType inference_dtype)
{
    std::size_t weight_bytes = ComponentSizes::vae_bytes_fp32;
    if (!vae_override_label.empty()) {
        if (auto file = open_vae_override(disp, vae_override_label); file) {
            if (auto m = sdxl_component_bytes_on_device(
                    *file, ComponentKind::VAE, inference_dtype,
                    /*vae_override=*/true); m > 0)
                weight_bytes = m;
        }
    } else if (auto file = open_checkpoint(disp, model_label); file) {
        if (auto m = sdxl_component_bytes_on_device(
                *file, ComponentKind::VAE, inference_dtype, false); m > 0)
            weight_bytes = m;
    }
    // The runtime ALWAYS tiles when handling VAE work for hires-fix:
    //   • decode → tiled_vae_decode default 64 latent units (= 512 px)
    //   • encode → enc_tile = 512 when output ≥ 1024 px (else 0)
    // Even with tile_size=0 (whole image), the daemon's helper falls
    // back to a 512-px tile internally. So our prediction uses the
    // effective per-tile pixel area, not the whole image.
    int tile_px;
    if (tile_size > 0) {
        // Caller passed an explicit tile. For decode this is in
        // latent units; multiply by 8. For encode this is in
        // pixels; pass through. We can't distinguish at this call
        // site so we apply the larger (pixel-space) interpretation
        // and clamp to 1024 to bound the prediction. Specific call
        // sites can override by passing 512.
        tile_px = std::min(tile_size * 8, 1024);
    } else if (std::max(width, height) > 1024) {
        tile_px = 512;   // matches the daemon's auto-tile threshold
    } else {
        // Small output: no tile — process whole image. Activation
        // peak follows full image area.
        tile_px = std::max(width, height);
    }
    const std::size_t activation_bytes = static_cast<std::size_t>(
        1400.0 * 1024.0 * 1024.0
        * double(tile_px * tile_px) / (512.0 * 512.0));
    return weight_bytes + activation_bytes + kCudnnWorkspaceBytes;
}

// ESRGAN-family upscaler. The .pth file size is the floor; runtime
// adds ~1.15 GB of TRT scratch when an engine is loaded plus ~500 MB
// of activations at tile-batch=1. We add those as fixed allowances
// because they're TRT-internal and not exposed via a clean API.
std::size_t predict_esrgan_bytes(
    Dispatcher* disp,
    const std::string& upscaler_name)
{
    std::size_t weight_bytes = 150ULL * 1024 * 1024;   // typical floor
    if (disp) {
        auto path = global_upscaler_cache().resolve(upscaler_name);
        if (!path.empty()) {
            std::error_code ec;
            auto sz = std::filesystem::file_size(path, ec);
            if (!ec && sz > 0) weight_bytes = static_cast<std::size_t>(sz);
        }
    }
    constexpr std::size_t trt_scratch_bytes = 1150ULL * 1024 * 1024;
    constexpr std::size_t activation_bytes  = 500ULL * 1024 * 1024;
    return weight_bytes + trt_scratch_bytes + activation_bytes + kCudnnWorkspaceBytes;
}

// Run a typed callable inside the worker_loop on `worker_index`. The
// callable receives the worker's bundle-set SDXLPipeline*. Returns the
// typed result the callable produced.
//
// Implementation: pushes a Job onto the worker's main-lane queue via
// submit_with_invoke. The Job's invoke closure runs `work(sdxl)` and
// publishes the typed result through a captured promise. The returned
// future (from submit_with_invoke) is awaited so we know worker_loop
// finished its bookkeeping. The result-promise future delivers the
// typed value.
template <typename Result>
Result run_op_on_worker(Dispatcher* disp,
                        int worker_index,
                        const std::string& job_id,
                        const GenerateRequest& req,
                        std::function<Result(SDXLPipeline*, const GenerateRequest&)> work)
{
    auto result_p = std::make_shared<std::promise<Result>>();
    auto result_f = result_p->get_future();

    auto invoke = [result_p, work = std::move(work)]
        (Pipeline* p, const GenerateRequest& r) -> GeneratedImage
    {
        // Critical: disable autograd for the whole op invocation.
        // Without this, intermediate tensors carry autograd graphs
        // that retain references to module weights (CLIP-L, CLIP-G,
        // UNet, ...). Those refs survive even after our local tensors
        // go out of scope and OUTLIVE the worker_loop call — which
        // means unload_clip_l() in a later stage can't actually free
        // the GPU memory, and the next stage OOMs trying to allocate.
        // This is the fix that lets every op in the per-op DAG free
        // its weights cleanly between hand-offs.
        torch::NoGradGuard no_grad;
        try {
            auto* sdxl = static_cast<SDXLPipeline*>(p);
            result_p->set_value(work(sdxl, r));
        } catch (...) {
            try { result_p->set_exception(std::current_exception()); } catch (...) {}
            throw;   // let worker_loop also know it failed
        }
        return GeneratedImage{};   // dummy — typed result goes through promise
    };

    auto job_fut = disp->submit_with_invoke(GenerateRequest(req),
                                             std::move(invoke),
                                             worker_index, job_id);
    job_fut.get();        // worker_loop done; throws if it threw
    return result_f.get();
}

// ===========================================================================
// Stage 1 — TEXT ENCODE
//
// Runs CLIP-L + CLIP-G (pos + neg) on a single worker. Multi-output
// stage publishes:
//   slot 0: context_batch       [2, S, 2048] in dtype  (uncond, cond)
//   slot 1: added_cond_base     [2, 2816]    in dtype  (base resolution)
//   slot 2: pooled_pos          [1, 1280]    in dtype  (for hires)
//   slot 3: pooled_neg          [1, 1280]    in dtype  (for hires)
//   slot 4: sigmas              [N+1]        fp32      (base sigmas)
// ===========================================================================

struct TextEncodeOut {
    torch::Tensor context_batch;
    torch::Tensor added_cond_base;
    torch::Tensor pooled_pos;
    torch::Tensor pooled_neg;
    torch::Tensor sigmas;
};

TextEncodeOut do_text_encode(SDXLPipeline* sdxl, const GenerateRequest& req,
                              SDXLOpJobCtx& jctx)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    auto dtype  = mgr.inference_dtype();

    // Ensure CLIPs resident — small (~1.5 GB combined) but the
    // pipeline owns eviction policy, so route through ensure_*.
    mgr.ensure_vram_for_stage(128ULL * 1024 * 1024,
                              {ComponentKind::CLIP_L, ComponentKind::CLIP_G});
    auto& clip_l = mgr.get_clip_l();
    auto& clip_g = mgr.get_clip_g();

    // LoRA application (CLIP-L only — SDXL convention).
    for (const auto& [lfile, lscale] : req.resolved_loras) {
        if (!lfile) continue;
        apply_lora(*clip_l, *lfile, "lora_te1_", lscale);
    }

    const ClipBPE& bpe = sdxl->bpe();
    auto pos_l = op_clip_l_encode(clip_l, bpe, req.positive_prompt, device, dtype);
    auto pos_g = op_clip_g_encode(clip_g, bpe, req.positive_prompt, device, dtype);
    auto neg_l = op_clip_l_encode(clip_l, bpe, req.negative_prompt, device, dtype);
    auto neg_g = op_clip_g_encode(clip_g, bpe, req.negative_prompt, device, dtype);

    // ── Regional prompting (ADDBASE / ADDCOMM / ADDCOL / ADDROW) ────────
    //
    // If the positive prompt contains regional keywords and the user
    // didn't request "off", encode each region's prompt separately.
    // The per-region tensors land on jctx so the unet_sample stages
    // can rebuild the [uncond, cond] batches at base AND hires
    // resolution. Two modes:
    //   "attn"   — per-region cross-attention via thread_local hook;
    //              UNet still gets a single (uncond, cond) batch built
    //              from the original positive/negative.
    //   "latent" — N UNet passes per step (one per region), composited
    //              by mask. UNet sees per-region (uncond, cond) batches.
    // Either way, the main pos/neg encoding above is still done — for
    // attn it's the base context_batch; for latent it's unused by the
    // denoise lambda but slot 0 still has to publish *something*
    // (downstream stages don't care since regional_*_active flips them
    // to the regional path).
    //
    // ADDBASE: parsed by parse_regional_prompt() into rp.base_prompt.
    // When present (and latent mode), encode it once here and stash on
    // jctx; the unet_sample stages add a single extra UNet pass per
    // step whose denoised output gets blended at regional_base_ratio.
    std::vector<EncodedSideL> region_pos_l;
    std::vector<EncodedSideG> region_pos_g;
    std::vector<EncodedSideL> region_neg_l;
    std::vector<EncodedSideG> region_neg_g;
    EncodedSideL base_l;
    EncodedSideG base_g;
    bool have_base       = false;
    bool regional_attn   = false;
    bool regional_latent = false;
    if (req.regional_mode != "off"
        && detect_regional_keywords(req.positive_prompt))
    {
        auto rp = parse_regional_prompt(req.positive_prompt, req.negative_prompt);
        if (rp.regions.size() > 1) {
            if (req.regional_mode == "latent")  regional_latent = true;
            else                                regional_attn   = true;
            spdlog::info("regional: mode={}, {} region(s), per-region-neg={}, base='{}'",
                         req.regional_mode, rp.regions.size(),
                         int(rp.has_per_region_neg),
                         rp.base_prompt);
            for (std::size_t i = 0; i < rp.regions.size(); ++i) {
                const auto& r = rp.regions[i];
                spdlog::info("  region {}: ({:.3f},{:.3f})-({:.3f},{:.3f})  "
                             "pos='{}'  neg='{}'",
                             i, r.x0, r.y0, r.x1, r.y1, r.prompt, r.negative);
            }
            // Encode positive per region.
            region_pos_l.reserve(rp.regions.size());
            region_pos_g.reserve(rp.regions.size());
            for (const auto& r : rp.regions) {
                region_pos_l.push_back(
                    op_clip_l_encode(clip_l, bpe, r.prompt, device, dtype));
                region_pos_g.push_back(
                    op_clip_g_encode(clip_g, bpe, r.prompt, device, dtype));
            }
            // Encode per-region negatives only when they differ.
            if (rp.has_per_region_neg) {
                region_neg_l.reserve(rp.regions.size());
                region_neg_g.reserve(rp.regions.size());
                for (const auto& r : rp.regions) {
                    region_neg_l.push_back(
                        op_clip_l_encode(clip_l, bpe, r.negative, device, dtype));
                    region_neg_g.push_back(
                        op_clip_g_encode(clip_g, bpe, r.negative, device, dtype));
                }
            }
            // Encode the base prompt when ADDBASE was present and the
            // user enabled blending (base_ratio > 0). Both latent and
            // attn modes consume it; cost is one extra UNet pass per
            // step (latent) or one extra cross-attn SDPA per layer per
            // step (attn).
            if (!rp.base_prompt.empty() && req.regional_base_ratio > 0.0f) {
                base_l = op_clip_l_encode(clip_l, bpe, rp.base_prompt, device, dtype);
                base_g = op_clip_g_encode(clip_g, bpe, rp.base_prompt, device, dtype);
                have_base = true;
                spdlog::info("regional: ADDBASE active, mode={}, base_ratio={:.2f}, "
                             "prompt='{}'",
                             req.regional_mode, req.regional_base_ratio,
                             rp.base_prompt);
            }
        }
        jctx.rp_parsed              = std::move(rp);
        jctx.regional_attn_active   = regional_attn;
        jctx.regional_latent_active = regional_latent;
    }
    const bool regional_active = regional_attn || regional_latent;

    // Chunk-align everything to a single seq_len. For non-regional the
    // max is across pos/neg only; for regional we also include every
    // region's L/G chunk counts so the per-region [1, S, 2048] tensors
    // share a uniform S with the base pair (the unet_sample stages
    // assume uniform seq_len when assembling per-region (uncond, cond)
    // batches).
    int target_chunks = std::max({pos_l.num_chunks, pos_g.num_chunks,
                                  neg_l.num_chunks, neg_g.num_chunks});
    for (auto& s : region_pos_l) target_chunks = std::max(target_chunks, s.num_chunks);
    for (auto& s : region_pos_g) target_chunks = std::max(target_chunks, s.num_chunks);
    for (auto& s : region_neg_l) target_chunks = std::max(target_chunks, s.num_chunks);
    for (auto& s : region_neg_g) target_chunks = std::max(target_chunks, s.num_chunks);
    if (have_base) {
        target_chunks = std::max(target_chunks, base_l.num_chunks);
        target_chunks = std::max(target_chunks, base_g.num_chunks);
    }

    pad_encoded_l_to(pos_l, target_chunks, clip_l, bpe, device, dtype);
    pad_encoded_l_to(neg_l, target_chunks, clip_l, bpe, device, dtype);
    pad_encoded_g_to(pos_g, target_chunks, clip_g, bpe, device, dtype);
    pad_encoded_g_to(neg_g, target_chunks, clip_g, bpe, device, dtype);
    for (auto& s : region_pos_l) pad_encoded_l_to(s, target_chunks, clip_l, bpe, device, dtype);
    for (auto& s : region_pos_g) pad_encoded_g_to(s, target_chunks, clip_g, bpe, device, dtype);
    for (auto& s : region_neg_l) pad_encoded_l_to(s, target_chunks, clip_l, bpe, device, dtype);
    for (auto& s : region_neg_g) pad_encoded_g_to(s, target_chunks, clip_g, bpe, device, dtype);
    if (have_base) {
        pad_encoded_l_to(base_l, target_chunks, clip_l, bpe, device, dtype);
        pad_encoded_g_to(base_g, target_chunks, clip_g, bpe, device, dtype);
    }

    // Combine L + G along feature dim → [1, S, 2048]
    auto seq_pos = torch::cat({pos_l.sequence, pos_g.sequence}, /*dim=*/-1).to(dtype);
    auto seq_neg = torch::cat({neg_l.sequence, neg_g.sequence}, /*dim=*/-1).to(dtype);

    // Per-region L+G concat into jctx.region_seq_* / pooled_*. The
    // pooled embeddings persist (cond uses last-chunk pooled per
    // op_clip_g_encode convention) so unet_sample can rebuild
    // added_cond at base AND hires resolution from the same data.
    if (regional_active) {
        jctx.region_seq_pos.reserve(region_pos_l.size());
        jctx.region_pooled_pos.reserve(region_pos_l.size());
        for (std::size_t i = 0; i < region_pos_l.size(); ++i) {
            jctx.region_seq_pos.push_back(
                torch::cat({region_pos_l[i].sequence, region_pos_g[i].sequence},
                           /*dim=*/-1).to(dtype));
            jctx.region_pooled_pos.push_back(region_pos_g[i].pooled);
        }
        if (jctx.rp_parsed.has_per_region_neg) {
            jctx.region_seq_neg.reserve(region_neg_l.size());
            jctx.region_pooled_neg.reserve(region_neg_l.size());
            for (std::size_t i = 0; i < region_neg_l.size(); ++i) {
                jctx.region_seq_neg.push_back(
                    torch::cat({region_neg_l[i].sequence, region_neg_g[i].sequence},
                               /*dim=*/-1).to(dtype));
                jctx.region_pooled_neg.push_back(region_neg_g[i].pooled);
            }
        } else {
            // Shared negative — use the already-aligned base neg.
            jctx.shared_neg_seq    = seq_neg;
            jctx.shared_pooled_neg = neg_g.pooled;
        }
        if (have_base) {
            // Always store the shared negative when base is active —
            // the base UNet pass uses it as its uncond half regardless
            // of has_per_region_neg.
            if (!jctx.shared_neg_seq.defined()) {
                jctx.shared_neg_seq    = seq_neg;
                jctx.shared_pooled_neg = neg_g.pooled;
            }
            jctx.base_seq = torch::cat({base_l.sequence, base_g.sequence},
                                       /*dim=*/-1).to(dtype);
            jctx.base_pooled = base_g.pooled;
        }
    }

    // For attn mode the cond pooled used to build added_cond comes from
    // the FIRST region's positive (matches A1111 / regional-prompter
    // convention). Latent mode rebuilds per-region added_cond anyway, so
    // the base added_cond's pooled choice doesn't matter there.
    const auto& cond_pooled_for_base = regional_attn
        ? region_pos_g[0].pooled
        : pos_g.pooled;

    // Build added_cond for base resolution.
    auto added_pos = make_added_cond(cond_pooled_for_base,
        req.height, req.width, 0, 0, req.height, req.width).to(device);
    auto added_neg = make_added_cond(neg_g.pooled,
        req.height, req.width, 0, 0, req.height, req.width).to(device);

    TextEncodeOut out;
    out.context_batch = torch::cat({seq_neg, seq_pos}, /*dim=*/0).to(dtype);
    out.added_cond_base = torch::cat({added_neg, added_pos}, /*dim=*/0).to(dtype);
    out.pooled_pos = regional_attn ? region_pos_g[0].pooled : pos_g.pooled;
    out.pooled_neg = neg_g.pooled;

    // Sigmas (with optional zSNR rescale).
    DDPMSchedule schedule;
    const bool use_zsnr = (req.zsnr < 0)
        ? (req.prediction == PredictionType::VPrediction)
        : (req.zsnr != 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
    }
    const auto sampler_choice   = parse_sampler(req.sampler).value_or(Sampler::EulerA);
    const auto scheduler_choice = parse_scheduler(req.scheduler).value_or(SigmaScheduler::Karras);
    out.sigmas = build_sigmas(scheduler_choice, req.steps, schedule, device)
                    .to(torch::kFloat32);

    (void)sampler_choice;
    return out;
}

// ===========================================================================
// Regional payload builders — assemble RegionalLatentParams /
// RegionalAttnState from jctx.region_* at a given resolution. Per-region
// pooled embeds are re-projected into added_cond using the target h/w,
// so the same jctx state serves both base and hires unet_sample stages.
//
// These run on the unet_sample worker's device — jctx tensors are
// migrated cross-card via .to(device, dtype).
// ===========================================================================

RegionalLatentParams build_regional_latent_params(
    const SDXLOpJobCtx& jctx, torch::Device device, c10::ScalarType dtype,
    int out_h, int out_w)
{
    RegionalLatentParams rl;
    rl.rp_parsed = &jctx.rp_parsed;
    const std::size_t N = jctx.region_seq_pos.size();
    rl.context_batches.reserve(N);
    rl.added_cond_batches.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        // Per-region uncond side: per-region neg if present, else shared.
        const torch::Tensor& uncond_seq = jctx.rp_parsed.has_per_region_neg
            ? jctx.region_seq_neg[i]
            : jctx.shared_neg_seq;
        const torch::Tensor& uncond_pooled = jctx.rp_parsed.has_per_region_neg
            ? jctx.region_pooled_neg[i]
            : jctx.shared_pooled_neg;
        const torch::Tensor& cond_seq    = jctx.region_seq_pos[i];
        const torch::Tensor& cond_pooled = jctx.region_pooled_pos[i];

        auto ctx = torch::cat(
            {uncond_seq.to(device, dtype), cond_seq.to(device, dtype)},
            /*dim=*/0).to(dtype);

        auto an = make_added_cond(uncond_pooled.to(device, dtype),
            out_h, out_w, 0, 0, out_h, out_w).to(device);
        auto ap = make_added_cond(cond_pooled.to(device, dtype),
            out_h, out_w, 0, 0, out_h, out_w).to(device);
        auto added = torch::cat({an, ap}, /*dim=*/0).to(dtype);

        rl.context_batches.push_back(std::move(ctx));
        rl.added_cond_batches.push_back(std::move(added));
    }
    // ADDBASE: build (uncond, base) context + added_cond. Same shared
    // negative as the regions use; cond side is the base prompt.
    if (jctx.base_seq.defined()) {
        rl.base_context = torch::cat(
            {jctx.shared_neg_seq.to(device, dtype),
             jctx.base_seq.to(device, dtype)},
            /*dim=*/0).to(dtype);
        auto an = make_added_cond(jctx.shared_pooled_neg.to(device, dtype),
            out_h, out_w, 0, 0, out_h, out_w).to(device);
        auto ap = make_added_cond(jctx.base_pooled.to(device, dtype),
            out_h, out_w, 0, 0, out_h, out_w).to(device);
        rl.base_added_cond = torch::cat({an, ap}, /*dim=*/0).to(dtype);
        rl.base_ratio = std::clamp(jctx.req.regional_base_ratio, 0.0f, 1.0f);
    }
    return rl;
}

RegionalAttnState build_regional_attn_state(
    const SDXLOpJobCtx& jctx, torch::Device device, c10::ScalarType dtype,
    int out_h, int out_w)
{
    RegionalAttnState st;
    st.active = true;
    const std::size_t N = jctx.region_seq_pos.size();

    // Stack region cond embeds → [N, S, 2048].
    std::vector<torch::Tensor> cond_pieces;
    cond_pieces.reserve(N);
    for (const auto& t : jctx.region_seq_pos) {
        cond_pieces.push_back(t.to(device, dtype));
    }
    st.region_embeds = torch::cat(cond_pieces, /*dim=*/0).to(dtype);

    if (jctx.rp_parsed.has_per_region_neg) {
        std::vector<torch::Tensor> uncond_pieces;
        uncond_pieces.reserve(N);
        for (const auto& t : jctx.region_seq_neg) {
            uncond_pieces.push_back(t.to(device, dtype));
        }
        st.uncond_region_embeds = torch::cat(uncond_pieces, /*dim=*/0).to(dtype);
    } else {
        st.uncond_text_embeds = jctx.shared_neg_seq.to(device, dtype);
    }

    // Spatial masks at latent resolution. The cross-attn layers cache
    // downsampled variants by sequence length on first call.
    st.region_masks = build_region_masks(
        jctx.rp_parsed.regions,
        /*lat_h=*/out_h / 8, /*lat_w=*/out_w / 8,
        device, dtype);

    // ADDBASE: hand the base prompt's cond embedding to the cross-attn
    // layer for the extra non-regional SDPA + blend. Negative side
    // doesn't get a base blend (uncond uses the shared negative).
    if (jctx.base_seq.defined()) {
        st.base_embeds = jctx.base_seq.to(device, dtype);
        st.base_ratio  = std::clamp(jctx.req.regional_base_ratio, 0.0f, 1.0f);
    }
    return st;
}

// ===========================================================================
// Stage 2 — UNET SAMPLE (base)
//
// Inputs:
//   slot 0 of text_encode → context_batch
//   slot 1 of text_encode → added_cond_base
//   slot 4 of text_encode → sigmas
// Output:
//   slot 0: x_final latent [1, 4, H_lat, W_lat]
// ===========================================================================

torch::Tensor do_unet_sample_base(SDXLPipeline* sdxl,
                                   const GenerateRequest& req,
                                   const SDXLOpJobCtx& jctx,
                                   torch::Tensor context_batch,
                                   torch::Tensor added_cond_base,
                                   torch::Tensor sigmas)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    auto dtype  = mgr.inference_dtype();

    // Move bus inputs onto this worker's device + dtype if they
    // arrived from another card.
    context_batch = context_batch.to(device, dtype);
    added_cond_base = added_cond_base.to(device, dtype);
    sigmas = sigmas.to(device, torch::kFloat32);

    const int64_t H_latent = req.height / 8;
    const int64_t W_latent = req.width  / 8;

    // Per-job CUDA generator, seeded from jctx.seed. Used for both the
    // initial noise tensor and any per-step ancestral noise inside
    // op_unet_sample. Scoped to this device so concurrent jobs on
    // sibling cards cannot race.
    auto gen = make_job_generator(device, static_cast<uint64_t>(jctx.seed));

    // Initial latent. Two paths:
    //   • txt2img: pure noise scaled by sigma_max — standard k-diffusion
    //   • img2img: VAE-encode the supplied init image, truncate the
    //     sigma schedule at (1 - denoising_strength)*(N-1), seed with
    //     init_latent + noise*sigma_start. /enhance is img2img — this
    //     path is the difference between "refined original" and "new
    //     image from prompt".
    //
    // img2img runs VAE encode BEFORE the UNet handle is fetched. The
    // encode's ensure_vram_for_stage(keep={VAE}) is free to evict UNet,
    // which would leave a dangling ModuleHolder if we grabbed UNet first.
    torch::Tensor x;
    if (!req.init_image.empty()) {
        // Decode bytes → [H, W, 3 or 4] uint8 on CPU.
        auto img_hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);
        if (img_hwc.size(2) == 4) {
            img_hwc = img_hwc.slice(2, 0, 3).contiguous();
        } else if (img_hwc.size(2) == 1) {
            img_hwc = img_hwc.expand({img_hwc.size(0), img_hwc.size(1), 3}).contiguous();
        }
        if (img_hwc.size(0) != req.height || img_hwc.size(1) != req.width) {
            img_hwc = lanczos_resize_u8(img_hwc, req.height, req.width);
        }
        // → [1, 3, H, W] in [-1, 1] on device, inference dtype.
        auto img_pm1 = img_hwc.to(at::kFloat).div_(127.5f).sub_(1.0f);
        img_pm1 = img_pm1.permute({2, 0, 1}).contiguous()
                          .unsqueeze(0)
                          .to(device, dtype);

        // VAE encode at base resolution. Use the same tile params as the
        // hires-fix path's encode for consistency. The pipeline's VAE
        // override gets resolved here automatically via mgr.get_vae().
        const int enc_tile_batch = req.vae_enc_tile_batch > 0
            ? req.vae_enc_tile_batch
            : std::max(1, req.vae_tile_batch);
        const int enc_tile = req.vae_tile_size;
        const std::size_t encode_act_bytes = static_cast<std::size_t>(
            1400.0 * 1024 * 1024
            * double(req.width * req.height) / (512.0 * 512.0));
        mgr.ensure_vram_for_stage(encode_act_bytes, {ComponentKind::VAE});
        auto vae_for_enc = mgr.get_vae();
        auto z_mean = tiled_vae_encode_mean(vae_for_enc, img_pm1,
            /*tile=*/enc_tile,
            /*overlap=*/req.vae_tile_overlap,
            /*tile_batch=*/enc_tile_batch);
        auto init_latent = (z_mean * kSDXLScalingFactor).to(dtype);

        // Truncate sigmas at denoising_strength.
        const float strength = std::clamp(req.denoising_strength, 0.0f, 1.0f);
        const int total = static_cast<int>(sigmas.size(0));
        const int start_idx = std::clamp(
            static_cast<int>(std::round((1.0f - strength) * (total - 1))),
            0, total - 1);
        sigmas = sigmas.slice(0, start_idx, total).contiguous();

        const double sigma_start = sigmas[0].item<double>();
        auto noise = torch::randn({1, 4, H_latent, W_latent}, gen,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        x = init_latent.to(torch::kFloat32) + noise * sigma_start;
        x = x.to(dtype);

        spdlog::info("op.unet_sample_base[{}]: img2img init, strength={:.2f}, "
                     "sigma_start={:.3f} ({} of {} steps)",
                     jctx.job_id, strength, sigma_start,
                     static_cast<int>(sigmas.size(0)) - 1, total - 1);
    } else {
        // txt2img: pure noise at sigma_max.
        x = torch::randn({1, 4, H_latent, W_latent}, gen,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        x = (x * sigmas[0].item<double>()).to(dtype);
    }

    // Now reserve VRAM and grab the UNet handle. Any earlier eviction
    // (e.g. by the VAE encode above) is already done; this re-loads the
    // UNet if it was evicted, and returns a live ModuleHolder.
    const double pixel_scale = double(req.width * req.height) / (640.0 * 768.0);
    const std::size_t unet_activations =
        static_cast<std::size_t>(600.0 * 1024 * 1024 * pixel_scale);
    mgr.ensure_vram_for_stage(unet_activations, {ComponentKind::UNet});
    auto& unet = mgr.get_unet();
    for (const auto& [lfile, lscale] : req.resolved_loras) {
        if (!lfile) continue;
        apply_lora(*unet, *lfile, "lora_unet_", lscale);
    }

    DDPMSchedule schedule;
    const bool use_zsnr = (req.zsnr < 0)
        ? (req.prediction == PredictionType::VPrediction)
        : (req.zsnr != 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
    }
    const auto sampler_choice = parse_sampler(req.sampler).value_or(Sampler::EulerA);
    const bool v_pred = (req.prediction == PredictionType::VPrediction);

    UNetCache deepcache;
    // DeepCache assumes constant conditioning across steps. In latent
    // regional mode the UNet is called with a different conditioning
    // EACH region within EACH step — the cache would corrupt outputs.
    // Force it off there. Attention mode keeps the single batched
    // (uncond, cond) call so the cache is still safe.
    deepcache.interval  = jctx.regional_latent_active
        ? 1
        : std::max(1, req.cache_interval);
    deepcache.branch_id = std::clamp(req.cache_branch_id, 0, 2);
    if (jctx.regional_latent_active && req.cache_interval > 1) {
        spdlog::info("op.unet_sample_base[{}]: DeepCache forced off (regional latent)",
                     jctx.job_id);
    }

    // Build regional payload at BASE resolution if applicable. The
    // unet_sample stage may run on a different worker than text_encode,
    // so jctx.region_* tensors get migrated to `device` inside the
    // helpers.
    RegionalLatentParams rl;
    RegionalAttnState    rattn;
    RegionalLatentParams* rl_ptr     = nullptr;
    RegionalAttnState*    rattn_ptr  = nullptr;
    if (jctx.regional_latent_active) {
        rl = build_regional_latent_params(jctx, device, dtype,
                                          req.height, req.width);
        rl_ptr = &rl;
    } else if (jctx.regional_attn_active) {
        rattn = build_regional_attn_state(jctx, device, dtype,
                                          req.height, req.width);
        rattn_ptr = &rattn;
    }

    report_active_stage(device, PipelineStage::Generating);

    return op_unet_sample(
        unet,
        mgr.registry(),
        mgr.token_unet(),
        schedule,
        x,
        sigmas,
        context_batch,
        added_cond_base,
        sampler_choice,
        v_pred,
        req.cfg_scale,
        &deepcache,
        rl_ptr,
        rattn_ptr,
        /*progress_cb=*/{},
        /*generator=*/&gen);
}

// ===========================================================================
// do_unet_sample_base_batched — peer-batched variant of the above.
//
// Called by Stage::run_batched when the scheduler groups N compatible
// unet_sample_base stages on the same worker. Pre-conditions enforced
// by can_batch_with: every peer shares model + LoRAs + dims + sampler
// + cfg + prediction + zsnr + cache config, none have init_image, none
// have regional active.
//
// Pipeline:
//   1) Materialize each peer's context_batch / added_cond_base on
//      this device. Each is [2, S, *] = (uncond, cond).
//   2) Combine into [2N, S, *] in order [all uncond, all cond] —
//      matches what op_unet_sample expects when x has batch dim N
//      (it cats x with itself for the CFG forward, producing
//      [2N, 4, H, W]).
//   3) Build per-peer initial noise using each peer's seed (so the
//      batched run is reproducible per-job for deterministic
//      samplers). Stack to [N, 4, H_lat, W_lat].
//   4) Apply LoRAs once (peers share the stack by precondition).
//   5) op_unet_sample with the batched inputs → [N, 4, H_lat, W_lat].
//   6) Caller scatters slices back to each peer's bus.
// ===========================================================================
torch::Tensor do_unet_sample_base_batched(
    SDXLPipeline* sdxl,
    const GenerateRequest& req,   // primary's resolved request
    const std::vector<SDXLOpJobCtx*>& jctxs,
    const std::vector<torch::Tensor>& ctx_each,    // each [2, S, 2048]
    const std::vector<torch::Tensor>& add_each,    // each [2, 2816]
    const torch::Tensor& sigmas_in)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    auto dtype  = mgr.inference_dtype();
    const std::size_t N = jctxs.size();

    auto sigmas = sigmas_in.to(device, torch::kFloat32);

    // Combine per-peer context_batch + added_cond:
    //   uncond_combined = cat(each.chunk(2)[0])  →  [N, S, 2048]
    //   cond_combined   = cat(each.chunk(2)[1])  →  [N, S, 2048]
    //   ctx_combined    = cat([uncond_combined, cond_combined], dim=0)  →  [2N, S, 2048]
    std::vector<torch::Tensor> ctx_uncond, ctx_cond, add_uncond, add_cond;
    ctx_uncond.reserve(N); ctx_cond.reserve(N);
    add_uncond.reserve(N); add_cond.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        auto c = ctx_each[i].to(device, dtype);
        auto a = add_each[i].to(device, dtype);
        ctx_uncond.push_back(c.slice(0, 0, 1));
        ctx_cond  .push_back(c.slice(0, 1, 2));
        add_uncond.push_back(a.slice(0, 0, 1));
        add_cond  .push_back(a.slice(0, 1, 2));
    }
    auto context_batch = torch::cat({
        torch::cat(ctx_uncond, /*dim=*/0),
        torch::cat(ctx_cond,   /*dim=*/0),
    }, /*dim=*/0).to(dtype);
    auto added_cond_base = torch::cat({
        torch::cat(add_uncond, /*dim=*/0),
        torch::cat(add_cond,   /*dim=*/0),
    }, /*dim=*/0).to(dtype);

    // Latent dims (same across peers by precondition).
    const int64_t H_latent = req.height / 8;
    const int64_t W_latent = req.width  / 8;

    // Build initial noise per-peer using each peer's seed; stack.
    // Using one generator-per-peer keeps single-job and batched-N
    // outputs identical for the noise generation step (deterministic
    // samplers will produce identical results to a single-job run).
    const double sigma_init = sigmas[0].item<double>();
    std::vector<torch::Tensor> x_pieces;
    x_pieces.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        auto gen_i = make_job_generator(device,
            static_cast<uint64_t>(jctxs[i]->seed));
        auto noise = torch::randn({1, 4, H_latent, W_latent}, gen_i,
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        x_pieces.push_back((noise * sigma_init).to(dtype));
    }
    auto x = torch::cat(x_pieces, /*dim=*/0);   // [N, 4, H_lat, W_lat]

    // Reserve VRAM and grab UNet. Activation budget scales linearly
    // with batch dim — the placer's static fit check was bypassed for
    // batched stages (it can't model the combined footprint), so
    // ensure_vram_for_stage's runtime measurement is the gate here.
    const double pixel_scale = double(req.width * req.height) / (640.0 * 768.0);
    const std::size_t unet_activations =
        static_cast<std::size_t>(600.0 * 1024 * 1024 * pixel_scale
            * static_cast<double>(N));
    mgr.ensure_vram_for_stage(unet_activations, {ComponentKind::UNet});
    auto& unet = mgr.get_unet();
    for (const auto& [lfile, lscale] : req.resolved_loras) {
        if (!lfile) continue;
        apply_lora(*unet, *lfile, "lora_unet_", lscale);
    }

    DDPMSchedule schedule;
    const bool use_zsnr = (req.zsnr < 0)
        ? (req.prediction == PredictionType::VPrediction)
        : (req.zsnr != 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
    }
    const auto sampler_choice = parse_sampler(req.sampler).value_or(Sampler::EulerA);
    const bool v_pred = (req.prediction == PredictionType::VPrediction);

    UNetCache deepcache;
    deepcache.interval  = std::max(1, req.cache_interval);
    deepcache.branch_id = std::clamp(req.cache_branch_id, 0, 2);

    // Ancestral noise generator — derived from the primary's seed for
    // reproducibility (with stochastic samplers, peer-N output won't
    // match each single-job run; deterministic samplers are unaffected).
    auto sample_gen = make_job_generator(device,
        static_cast<uint64_t>(jctxs[0]->seed) ^ 0xA5A5A5A5A5A5A5A5ULL);

    report_active_stage(device, PipelineStage::Generating);

    return op_unet_sample(
        unet,
        mgr.registry(),
        mgr.token_unet(),
        schedule,
        x,
        sigmas,
        context_batch,
        added_cond_base,
        sampler_choice,
        v_pred,
        req.cfg_scale,
        &deepcache,
        /*regional_latent=*/nullptr,
        /*attn_state=*/nullptr,
        /*progress_cb=*/{},
        /*generator=*/&sample_gen);
}

// ===========================================================================
// Stage 3 — VAE DECODE (base, hires path only)
//
// Inputs:
//   slot 0 of unet_sample_base → x_final latent
// Output:
//   slot 0: base_image_uint8 [H, W, 3]
// ===========================================================================

torch::Tensor do_vae_decode_base(SDXLPipeline* sdxl,
                                  const GenerateRequest& req,
                                  torch::Tensor x_final)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    x_final = x_final.to(device);

    // Suppress the vae-aux cross-card finder when the job is hard-pinned
    // (`?worker=N`). Otherwise the VAE migrates to whichever card already
    // has the module loaded, defeating the pin.
    auto img = sdxl_vae_decode_to_image(
        mgr, x_final,
        req.vae_tile_size, req.vae_tile_overlap, req.vae_tile_batch,
        req.hard_pinned ? VAEAuxFinder{} : sdxl->vae_aux_finder());

    // [-1,1] → [0,1] → uint8 [H, W, 3]
    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    auto img_u8 = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();
    return img_u8.squeeze(0).permute({1, 2, 0}).contiguous();
}

// ===========================================================================
// Stage 4 — ESRGAN (hires only)
//
// Inputs:
//   slot 0 of vae_decode_base → base_image_uint8
// Output:
//   slot 0: upscaled_uint8 (already bicubic-resized to hr target)
// ===========================================================================

torch::Tensor do_esrgan(SDXLPipeline* sdxl,
                        const GenerateRequest& req,
                        torch::Tensor base_image_uint8)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    auto dtype  = mgr.inference_dtype();

    // Decode the [H, W, 3] uint8 tensor to [1, 3, H, W] float [0,1] on device.
    auto img01 = base_image_uint8.to(device, dtype)
                                  .permute({2, 0, 1})
                                  .unsqueeze(0)
                                  .div(255.0f)
                                  .clamp(0.0f, 1.0f);
    const int hr_width  = static_cast<int>(std::round(req.width  * req.hires_upscale / 8.0)) * 8;
    const int hr_height = static_cast<int>(std::round(req.height * req.hires_upscale / 8.0)) * 8;

    // Run ESRGAN locally on this worker's device (the stage placement
    // engine has already routed us to the upscaler-warm card; no aux
    // probing here — that's the SCHEDULER's job, not the op's).
    auto esrgan = sdxl_esrgan_upscale(
        mgr, img01, req.hires_upscaler,
        req.upscale_tile_batch, /*aux_dev=*/std::nullopt,
        /*keep_components=*/{});
    auto up = std::move(esrgan.img_upscaled);
    up = sdxl_bicubic_to_target(up, hr_height, hr_width);

    // Back to uint8 [H, W, 3] for the bus.
    auto up_u8 = (up * 255.0f).round().to(torch::kUInt8).cpu();
    return up_u8.squeeze(0).permute({1, 2, 0}).contiguous();
}

// ===========================================================================
// Stage 5 — VAE ENCODE (hires)
//
// Inputs:
//   slot 0 of esrgan → upscaled_uint8
// Output:
//   slot 0: x_hr_latent (un-noised) [1, 4, H_hr_lat, W_hr_lat]
// ===========================================================================

torch::Tensor do_vae_encode_hires(SDXLPipeline* sdxl,
                                   const GenerateRequest& req,
                                   torch::Tensor upscaled_uint8)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    auto dtype  = mgr.inference_dtype();

    const int hr_width  = static_cast<int>(std::round(req.width  * req.hires_upscale / 8.0)) * 8;
    const int hr_height = static_cast<int>(std::round(req.height * req.hires_upscale / 8.0)) * 8;
    (void)hr_width; (void)hr_height;

    auto up01 = upscaled_uint8.to(device, dtype)
                              .permute({2, 0, 1})
                              .unsqueeze(0)
                              .div(255.0f)
                              .clamp(0.0f, 1.0f);

    // tile_size=0 → defer to the VRAM-aware selector inside
    // sdxl_vae_encode_to_latent. It compares (a) smaller tiles (always
    // fit, slower) vs (b) eviction + bigger tile (faster, pays
    // reload-next cost) and picks the cheaper option for THIS card's
    // current free VRAM. Replaces the old hardcoded "512 if >1024² else
    // 0" rule which was conservative for everything and never adapted.
    const int enc_tile = 0;
    const int enc_overlap = 64;
    const int enc_tile_batch = req.vae_enc_tile_batch > 0
        ? req.vae_enc_tile_batch
        : std::max(1, req.vae_tile_batch);

    return sdxl_vae_encode_to_latent(
        mgr, up01, device, dtype,
        enc_tile, enc_overlap, enc_tile_batch,
        /*keep_components=*/{ComponentKind::VAE});
}

// ===========================================================================
// Stage 6 — UNET SAMPLE (hires)
//
// Inputs:
//   slot 0 of text_encode  → context_batch
//   slot 2 of text_encode  → pooled_pos
//   slot 3 of text_encode  → pooled_neg
//   slot 0 of vae_encode_hires → x_hr_latent
// Output:
//   slot 0: x_final_hires [1, 4, H_hr_lat, W_hr_lat]
// ===========================================================================

torch::Tensor do_unet_sample_hires(SDXLPipeline* sdxl,
                                    const GenerateRequest& req,
                                    const SDXLOpJobCtx& jctx,
                                    torch::Tensor context_batch,
                                    torch::Tensor pooled_pos,
                                    torch::Tensor pooled_neg,
                                    torch::Tensor x_hr)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    auto dtype  = mgr.inference_dtype();

    context_batch = context_batch.to(device, dtype);
    pooled_pos    = pooled_pos.to(device, dtype);
    pooled_neg    = pooled_neg.to(device, dtype);
    x_hr          = x_hr.to(device, dtype);

    const int hr_width  = static_cast<int>(std::round(req.width  * req.hires_upscale / 8.0)) * 8;
    const int hr_height = static_cast<int>(std::round(req.height * req.hires_upscale / 8.0)) * 8;
    const int hr_steps  = (req.hires_steps > 0) ? req.hires_steps : req.steps;
    const float hr_denoise = std::clamp(req.hires_denoise, 0.0f, 1.0f);

    // Hires sigmas slice.
    DDPMSchedule schedule;
    const bool use_zsnr = (req.zsnr < 0)
        ? (req.prediction == PredictionType::VPrediction)
        : (req.zsnr != 0);
    if (use_zsnr) {
        auto rescaled = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
        schedule.sigmas = rescaled;
        schedule.log_sigmas = torch::log(rescaled);
    }
    const double sigma_max = schedule.sigmas[DDPMSchedule::num_timesteps - 1].item<double>();
    const double sigma_min = schedule.sigmas[0].item<double>();
    auto sigmas_full = karras_sigmas(hr_steps, sigma_min, sigma_max, 7.0, device)
                            .to(torch::kFloat32);
    const int total = static_cast<int>(sigmas_full.size(0));
    int start_idx = std::clamp(
        static_cast<int>(std::round((1.0f - hr_denoise) * (total - 1))),
        0, total - 1);
    auto sigmas_hr = sigmas_full.slice(0, start_idx, total).contiguous();
    const double sigma_start = sigmas_hr[0].item<double>();

    // Noise + scale. Per-job generator; offset jctx.seed so the hires
    // re-noise stream is decorrelated from the base sample's noise.
    const int64_t H_lat_hr = hr_height / 8;
    const int64_t W_lat_hr = hr_width  / 8;
    auto gen = make_job_generator(device,
        static_cast<uint64_t>(jctx.seed) + 0x9E3779B97F4A7C15ULL);
    auto noise = torch::randn({1, 4, H_lat_hr, W_lat_hr}, gen,
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto x_noised = x_hr.to(torch::kFloat32) + noise * sigma_start;
    x_noised = x_noised.to(dtype);

    // Rebuild added_cond at hires target size.
    auto added_pos_hr = make_added_cond(pooled_pos,
        req.height, req.width, 0, 0, hr_height, hr_width).to(device);
    auto added_neg_hr = make_added_cond(pooled_neg,
        req.height, req.width, 0, 0, hr_height, hr_width).to(device);
    auto added_cond_hr = torch::cat({added_neg_hr, added_pos_hr}, /*dim=*/0).to(dtype);

    // Ensure UNet resident (may need eviction + LoRA reapply if VAE
    // encode just ran on this card and pushed UNet out).
    {
        mgr.unload_vae();   // we won't need VAE again until final decode
        const double pixel_scale = double(hr_width * hr_height) / (640.0 * 768.0);
        const std::size_t unet_activations =
            static_cast<std::size_t>(600.0 * 1024 * 1024 * pixel_scale);
        mgr.ensure_vram_for_stage(unet_activations, {ComponentKind::UNet});
    }
    auto& unet = mgr.get_unet();
    for (const auto& [lfile, lscale] : req.resolved_loras) {
        if (!lfile) continue;
        apply_lora(*unet, *lfile, "lora_unet_", lscale);
    }

    const auto sampler_choice = parse_sampler(req.sampler).value_or(Sampler::EulerA);
    const bool v_pred = (req.prediction == PredictionType::VPrediction);

    UNetCache deepcache;
    // Latent regional mode → cache off (see do_unet_sample_base comment).
    deepcache.interval = jctx.regional_latent_active
        ? 1
        : (req.hires_cache_interval > 0
            ? req.hires_cache_interval
            : std::max(1, req.cache_interval));
    deepcache.branch_id = std::clamp(req.cache_branch_id, 0, 2);
    if (jctx.regional_latent_active
        && (req.hires_cache_interval > 1 || req.cache_interval > 1)) {
        spdlog::info("op.unet_sample_hires[{}]: DeepCache forced off (regional latent)",
                     jctx.job_id);
    }

    // Build regional payload at HIRES resolution if applicable.
    RegionalLatentParams rl;
    RegionalAttnState    rattn;
    RegionalLatentParams* rl_ptr     = nullptr;
    RegionalAttnState*    rattn_ptr  = nullptr;
    if (jctx.regional_latent_active) {
        rl = build_regional_latent_params(jctx, device, dtype, hr_height, hr_width);
        rl_ptr = &rl;
    } else if (jctx.regional_attn_active) {
        rattn = build_regional_attn_state(jctx, device, dtype, hr_height, hr_width);
        rattn_ptr = &rattn;
    }

    report_active_stage(device, PipelineStage::Refining);

    return op_unet_sample(
        unet,
        mgr.registry(),
        mgr.token_unet(),
        schedule,
        x_noised,
        sigmas_hr,
        context_batch,
        added_cond_hr,
        sampler_choice,
        v_pred,
        req.cfg_scale,
        &deepcache,
        rl_ptr,
        rattn_ptr,
        /*progress_cb=*/{},
        /*generator=*/&gen);
}

// ===========================================================================
// Stage 7 — VAE DECODE (final)
//
// Inputs:
//   slot 0 of (unet_sample_hires | unet_sample_base) → x_final
// Output:
//   slot 0: final_image_uint8 [H, W, 3]
// ===========================================================================

torch::Tensor do_vae_decode_final(SDXLPipeline* sdxl,
                                   const GenerateRequest& req,
                                   torch::Tensor x_final)
{
    auto& mgr   = sdxl->manager();
    auto device = mgr.device();
    x_final = x_final.to(device);

    // Same hard-pin behavior as do_vae_decode_base — see comment there.
    auto img = sdxl_vae_decode_to_image(
        mgr, x_final,
        req.vae_tile_size, req.vae_tile_overlap, req.vae_tile_batch,
        req.hard_pinned ? VAEAuxFinder{} : sdxl->vae_aux_finder());

    auto img_01 = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    auto img_u8 = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();
    return img_u8.squeeze(0).permute({1, 2, 0}).contiguous();
}

}  // namespace

// ===========================================================================
// build_sdxl_op_stage_graph — wire every leaf op as its own Stage.
// ===========================================================================

StageGraph build_sdxl_op_stage_graph(std::shared_ptr<SDXLOpJobCtx> jctx)
{
    StageGraph g;
    g.job_id   = jctx->job_id;
    g.job_kind = JobKind::Generate;

    const bool is_hires = jctx->req.hires_upscale > 1.001f;
    const std::string& jid = jctx->job_id;

    // Real per-stage VRAM predictions, sourced from the SDXL
    // checkpoint's actual safetensors header. We walk
    // model.diffusion_model.* / conditioner.embedders.* /
    // first_stage_model.* and sum tensor bytes at the inference
    // dtype, then add resolution-scaled activations + cuDNN
    // workspace. The fit_resolver in the placement engine uses
    // these to reject cards that physically can't fit the work —
    // the numbers come from real file data, not constants.
    auto* disp = jctx->dispatcher;
    const c10::ScalarType inference_dtype = disp->config().inference_dtype;
    const int hr_width  = static_cast<int>(std::round(jctx->req.width  * jctx->req.hires_upscale / 8.0)) * 8;
    const int hr_height = static_cast<int>(std::round(jctx->req.height * jctx->req.hires_upscale / 8.0)) * 8;
    const std::size_t text_encode_bytes = predict_sdxl_text_encode_bytes(
        disp, jctx->req.model, inference_dtype);
    const std::size_t unet_bytes_base = predict_sdxl_unet_bytes(
        disp, jctx->req.model, jctx->req.height, jctx->req.width,
        inference_dtype);
    const std::size_t unet_bytes_hires = predict_sdxl_unet_bytes(
        disp, jctx->req.model, hr_height, hr_width, inference_dtype);
    const std::size_t vae_decode_base_bytes = predict_sdxl_vae_bytes(
        disp, jctx->req.model, jctx->req.vae_override,
        jctx->req.height, jctx->req.width,
        jctx->req.vae_tile_size, inference_dtype);
    const std::size_t vae_decode_final_bytes = predict_sdxl_vae_bytes(
        disp, jctx->req.model, jctx->req.vae_override,
        is_hires ? hr_height : jctx->req.height,
        is_hires ? hr_width  : jctx->req.width,
        jctx->req.vae_tile_size, inference_dtype);
    const std::size_t vae_encode_hires_bytes = predict_sdxl_vae_bytes(
        disp, jctx->req.model, jctx->req.vae_override,
        hr_height, hr_width,
        (hr_width > 1024 || hr_height > 1024) ? 512 : 0,
        inference_dtype);
    const std::size_t esrgan_bytes = is_hires
        ? predict_esrgan_bytes(disp, jctx->req.hires_upscaler)
        : 0;

    // Predicted run-time heuristics for the cost scorer.
    const double base_step_ms = 60.0;
    const int    steps        = jctx->req.steps > 0 ? jctx->req.steps : 8;
    const int    hires_steps  = jctx->req.hires_steps > 0
                              ? jctx->req.hires_steps : steps;

    // ---- text_encode --------------------------------------------------------
    Stage te;
    te.id      = jid + ".text_encode";
    te.kind    = stage_kind::kTextEncodePos;
    te.job_id  = jid;
    te.op_tag  = "clip_g_encode";          // capacity proxy
    te.needed_models = {
        jctx->req.model + ".clip_l",
        jctx->req.model + ".clip_g",
    };
    te.predicted_bytes = text_encode_bytes;
    te.predicted_ms    = 200.0;
    te.output_consumers = {
        /*0: context_batch  →*/   (is_hires ? 2 : 1),    // base + hires unet
        /*1: added_cond_base →*/  1,                      // base unet
        /*2: pooled_pos     →*/   (is_hires ? 1 : 0),
        /*3: pooled_neg     →*/   (is_hires ? 1 : 0),
        /*4: sigmas         →*/   1,                      // base unet
    };
    te.run = [jctx](StageContext& sc) {
        auto out = run_op_on_worker<TextEncodeOut>(
            jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
            [&jctx](SDXLPipeline* sdxl, const GenerateRequest& r) {
                return do_text_encode(sdxl, r, *jctx);
            });
        sc.output_slot(0, std::move(out.context_batch));
        sc.output_slot(1, std::move(out.added_cond_base));
        sc.output_slot(2, std::move(out.pooled_pos));
        sc.output_slot(3, std::move(out.pooled_neg));
        sc.output_slot(4, std::move(out.sigmas));
        spdlog::info("op.text_encode[{}]: done on worker[{}]",
                     jctx->req.model, sc.worker_index);
    };
    g.stages.push_back(std::move(te));

    // ---- unet_sample_base ---------------------------------------------------
    Stage usb;
    usb.id      = jid + ".unet_sample_base";
    usb.kind    = stage_kind::kDenoiseBase;
    usb.job_id  = jid;
    usb.op_tag  = "unet_sample";
    usb.needed_models = {jctx->req.model + ".unet"};
    usb.predicted_bytes = unet_bytes_base;
    usb.predicted_ms    = base_step_ms * steps;
    usb.inputs = {
        {jid + ".text_encode", 0},
        {jid + ".text_encode", 1},
        {jid + ".text_encode", 4},
    };
    usb.output_consumers = {1};   // base decode (hires) or final decode
    usb.run = [jctx](StageContext& sc) {
        auto ctx_t = sc.input(sc.stage->inputs[0]);
        auto add_t = sc.input(sc.stage->inputs[1]);
        auto sig_t = sc.input(sc.stage->inputs[2]);
        auto x_final = run_op_on_worker<torch::Tensor>(
            jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
            [&jctx, ctx_t = std::move(ctx_t), add_t = std::move(add_t),
             sig_t = std::move(sig_t)]
            (SDXLPipeline* sdxl, const GenerateRequest& r) mutable {
                return do_unet_sample_base(sdxl, r, *jctx,
                    std::move(ctx_t), std::move(add_t), std::move(sig_t));
            });
        sc.output(std::move(x_final));
        spdlog::info("op.unet_sample_base[{}]: done on worker[{}]",
                     jctx->req.model, sc.worker_index);
    };

    // ── Peer batching wiring ────────────────────────────────────────
    // The scheduler can group multiple ready unet_sample_base stages
    // from different jobs into a single batched UNet forward, when
    // they share the same model + LoRAs + dimensions + sampler params.
    // op_state points at this stage's jctx so can_batch_with can
    // peek at peer state via the same cast.
    //
    // Disabled: empirically measured at ~6% per-image speedup on a
    // 5080 with libtorch cu126 — not worth the scheduling complexity
    // until Blackwell-tuned kernels ship in a newer libtorch. Flip
    // batchable=true to re-enable; the can_batch_with / run_batched
    // wiring below stays so we can rebench when the stack updates.
    usb.batchable = false;
    usb.batch_max = 4;
    usb.op_state  = jctx.get();
    usb.can_batch_with = [jctx](const Stage& other) -> bool {
        if (!other.op_state) return false;
        const auto* ob = static_cast<const SDXLOpJobCtx*>(other.op_state);
        const auto& a = jctx->req;
        const auto& b = ob->req;
        // Hard equality on every param that affects per-sample behavior.
        if (a.model         != b.model)         return false;
        if (a.width         != b.width)         return false;
        if (a.height        != b.height)        return false;
        if (a.steps         != b.steps)         return false;
        if (a.sampler       != b.sampler)       return false;
        if (a.scheduler     != b.scheduler)     return false;
        if (a.cfg_scale     != b.cfg_scale)     return false;
        if (a.prediction    != b.prediction)    return false;
        if (a.zsnr          != b.zsnr)          return false;
        if (a.cache_interval  != b.cache_interval)  return false;
        if (a.cache_branch_id != b.cache_branch_id) return false;
        // img2img and regional both require per-sample setup the
        // batched runner doesn't handle yet. Reject if EITHER side
        // is doing them.
        if (!a.init_image.empty() || !b.init_image.empty()) return false;
        if (jctx->regional_attn_active || jctx->regional_latent_active) return false;
        if (ob->regional_attn_active   || ob->regional_latent_active)   return false;
        // LoRA stack must be byte-identical: same files in same order
        // at same scales. Different scales would need per-sample
        // weight patching which we don't do.
        if (a.resolved_loras.size() != b.resolved_loras.size()) return false;
        for (std::size_t i = 0; i < a.resolved_loras.size(); ++i) {
            if (a.resolved_loras[i].first  != b.resolved_loras[i].first)  return false;
            if (a.resolved_loras[i].second != b.resolved_loras[i].second) return false;
        }
        return true;
    };
    usb.run_batched = [jctx](std::vector<StageContext>& ctxs) {
        const std::size_t N = ctxs.size();
        // Collect per-peer jctxs (primary at index 0).
        std::vector<SDXLOpJobCtx*> jctxs;
        jctxs.reserve(N);
        for (auto& c : ctxs) {
            jctxs.push_back(static_cast<SDXLOpJobCtx*>(c.stage->op_state));
        }
        // Gather bus inputs per peer.
        std::vector<torch::Tensor> ctx_each, add_each;
        ctx_each.reserve(N); add_each.reserve(N);
        for (auto& c : ctxs) {
            ctx_each.push_back(c.input(c.stage->inputs[0]));
            add_each.push_back(c.input(c.stage->inputs[1]));
        }
        auto sig_t = ctxs[0].input(ctxs[0].stage->inputs[2]);

        // Run the batched op on the primary's pipeline. The custom_invoke
        // receives the resolved primary request (LoRAs etc); peers share
        // the same LoRA stack by precondition.
        auto x_batched = run_op_on_worker<torch::Tensor>(
            jctx->dispatcher, ctxs[0].worker_index, jctx->job_id, jctx->req,
            [jctxs = std::move(jctxs),
             ctx_each = std::move(ctx_each),
             add_each = std::move(add_each),
             sig_t = std::move(sig_t)]
            (SDXLPipeline* sdxl, const GenerateRequest& r) mutable -> torch::Tensor
            {
                return do_unet_sample_base_batched(
                    sdxl, r, jctxs, ctx_each, add_each, sig_t);
            });

        // Scatter: split [N, 4, H, W] across peers' bus output slot 0.
        for (std::size_t i = 0; i < N; ++i) {
            auto slice = x_batched.slice(0, static_cast<int64_t>(i),
                                            static_cast<int64_t>(i) + 1).contiguous();
            ctxs[i].output(std::move(slice));
        }
        spdlog::info("op.unet_sample_base[batched-{}]: done on worker[{}]",
                     N, ctxs[0].worker_index);
    };

    g.stages.push_back(std::move(usb));

    if (is_hires) {
        // ---- vae_decode_base ------------------------------------------------
        Stage vdb;
        vdb.id      = jid + ".vae_decode_base";
        vdb.kind    = stage_kind::kVaeDecodeBase;
        vdb.job_id  = jid;
        vdb.op_tag  = "vae_decode";
        vdb.needed_models = {
            jctx->req.vae_override.empty()
                ? (jctx->req.model + ".vae")
                : jctx->req.vae_override,
        };
        vdb.predicted_bytes = vae_decode_base_bytes;
        vdb.predicted_ms    = 400.0;
        vdb.inputs = {{jid + ".unet_sample_base", 0}};
        vdb.output_consumers = {1};
        vdb.run = [jctx](StageContext& sc) {
            auto x = sc.input(sc.stage->inputs[0]);
            auto img = run_op_on_worker<torch::Tensor>(
                jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
                [x = std::move(x)](SDXLPipeline* sdxl, const GenerateRequest& r) mutable {
                    return do_vae_decode_base(sdxl, r, std::move(x));
                });
            sc.output(std::move(img));
            spdlog::info("op.vae_decode_base[{}]: done on worker[{}]",
                         jctx->req.model, sc.worker_index);
        };
        g.stages.push_back(std::move(vdb));

        // ---- esrgan ---------------------------------------------------------
        Stage es;
        es.id      = jid + ".esrgan";
        es.kind    = stage_kind::kEsrgan;
        es.job_id  = jid;
        es.op_tag  = "esrgan";
        es.needed_models = {jctx->req.hires_upscaler};
        es.predicted_bytes = esrgan_bytes;
        es.predicted_ms    = 400.0;
        es.inputs = {{jid + ".vae_decode_base", 0}};
        es.output_consumers = {1};
        es.run = [jctx](StageContext& sc) {
            auto img = sc.input(sc.stage->inputs[0]);
            auto up = run_op_on_worker<torch::Tensor>(
                jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
                [img = std::move(img)](SDXLPipeline* sdxl, const GenerateRequest& r) mutable {
                    return do_esrgan(sdxl, r, std::move(img));
                });
            sc.output(std::move(up));
            spdlog::info("op.esrgan[{}]: done on worker[{}]",
                         jctx->req.model, sc.worker_index);
        };
        g.stages.push_back(std::move(es));

        // ---- vae_encode_hires -----------------------------------------------
        Stage veh;
        veh.id      = jid + ".vae_encode_hires";
        veh.kind    = stage_kind::kVaeEncodeHires;
        veh.job_id  = jid;
        veh.op_tag  = "vae_encode";
        veh.needed_models = {
            jctx->req.vae_override.empty()
                ? (jctx->req.model + ".vae")
                : jctx->req.vae_override,
        };
        veh.predicted_bytes = vae_encode_hires_bytes;
        veh.predicted_ms    = 1000.0;
        veh.inputs = {{jid + ".esrgan", 0}};
        veh.output_consumers = {1};
        veh.run = [jctx](StageContext& sc) {
            auto img = sc.input(sc.stage->inputs[0]);
            auto z = run_op_on_worker<torch::Tensor>(
                jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
                [img = std::move(img)](SDXLPipeline* sdxl, const GenerateRequest& r) mutable {
                    return do_vae_encode_hires(sdxl, r, std::move(img));
                });
            sc.output(std::move(z));
            spdlog::info("op.vae_encode_hires[{}]: done on worker[{}]",
                         jctx->req.model, sc.worker_index);
        };
        g.stages.push_back(std::move(veh));

        // ---- unet_sample_hires ----------------------------------------------
        Stage ush;
        ush.id      = jid + ".unet_sample_hires";
        ush.kind    = stage_kind::kDenoiseHires;
        ush.job_id  = jid;
        ush.op_tag  = "unet_sample";
        ush.needed_models = {jctx->req.model + ".unet"};
        ush.predicted_bytes = unet_bytes_hires;
        ush.predicted_ms    = base_step_ms * hires_steps
                              * jctx->req.hires_upscale
                              * jctx->req.hires_upscale * 0.4;
        ush.inputs = {
            {jid + ".text_encode", 0},
            {jid + ".text_encode", 2},
            {jid + ".text_encode", 3},
            {jid + ".vae_encode_hires", 0},
        };
        ush.output_consumers = {1};
        ush.run = [jctx](StageContext& sc) {
            auto ctx_t = sc.input(sc.stage->inputs[0]);
            auto pp_t  = sc.input(sc.stage->inputs[1]);
            auto pn_t  = sc.input(sc.stage->inputs[2]);
            auto xhr   = sc.input(sc.stage->inputs[3]);
            auto x_final = run_op_on_worker<torch::Tensor>(
                jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
                [&jctx, ctx_t = std::move(ctx_t),
                 pp_t = std::move(pp_t), pn_t = std::move(pn_t),
                 xhr = std::move(xhr)]
                (SDXLPipeline* sdxl, const GenerateRequest& r) mutable {
                    return do_unet_sample_hires(sdxl, r, *jctx,
                        std::move(ctx_t), std::move(pp_t),
                        std::move(pn_t), std::move(xhr));
                });
            sc.output(std::move(x_final));
            spdlog::info("op.unet_sample_hires[{}]: done on worker[{}]",
                         jctx->req.model, sc.worker_index);
        };
        g.stages.push_back(std::move(ush));
    }

    // ---- vae_decode_final ---------------------------------------------------
    Stage vdf;
    vdf.id      = jid + ".vae_decode_final";
    vdf.kind    = stage_kind::kVaeDecodeFinal;
    vdf.job_id  = jid;
    vdf.op_tag  = "vae_decode";
    vdf.needed_models = {
        jctx->req.vae_override.empty()
            ? (jctx->req.model + ".vae")
            : jctx->req.vae_override,
    };
    vdf.predicted_bytes = vae_decode_final_bytes;
    vdf.predicted_ms    = is_hires ? 800.0 : 400.0;
    vdf.inputs = is_hires
        ? std::vector<OutputRef>{{jid + ".unet_sample_hires", 0}}
        : std::vector<OutputRef>{{jid + ".unet_sample_base",  0}};
    vdf.output_consumers = {1};
    vdf.run = [jctx](StageContext& sc) {
        auto x = sc.input(sc.stage->inputs[0]);
        auto img = run_op_on_worker<torch::Tensor>(
            jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
            [x = std::move(x)](SDXLPipeline* sdxl, const GenerateRequest& r) mutable {
                return do_vae_decode_final(sdxl, r, std::move(x));
            });
        sc.output(std::move(img));
        spdlog::info("op.vae_decode_final[{}]: done on worker[{}]",
                     jctx->req.model, sc.worker_index);
    };
    g.stages.push_back(std::move(vdf));

    // ---- finalize -----------------------------------------------------------
    Stage fin;
    fin.id     = jid + ".finalize";
    fin.kind   = stage_kind::kFinalize;
    fin.job_id = jid;
    fin.inputs = {{jid + ".vae_decode_final", 0}};
    fin.output_consumers = {1};
    fin.predicted_bytes  = 0;
    fin.predicted_ms     = 50.0;
    fin.run = [](StageContext& sc) {
        sc.output(sc.input(sc.stage->inputs[0]));
    };
    g.stages.push_back(std::move(fin));

    g.result_stage_id = jid + ".finalize";
    return g;
}

}  // namespace foxburrow
