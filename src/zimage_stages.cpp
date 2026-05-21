#include "foxburrow/zimage_stages.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/flow_match_sampler.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/flux_vae.hpp"
#include "foxburrow/job_store.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/s3_dit.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/zimage_pipeline.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <future>
#include <random>
#include <stdexcept>

namespace foxburrow {

namespace {

// ---------------------------------------------------------------------------
// run_op_on_zworker — Z-Image counterpart to sdxl_stages::run_op_on_worker.
// Submits a Job through the dispatcher's worker_loop with a custom_invoke
// that casts the abstract Pipeline* to ZImagePipeline* and calls `work`.
// Blocks until the work completes; returns the typed result via a
// captured promise. Errors propagate through the future.
// ---------------------------------------------------------------------------
template <typename Result>
Result run_op_on_zworker(
    Dispatcher* disp,
    int worker_index,
    const std::string& job_id,
    const GenerateRequest& req,
    std::function<Result(ZImagePipeline*, const GenerateRequest&)> work)
{
    auto result_p = std::make_shared<std::promise<Result>>();
    auto result_f = result_p->get_future();

    auto invoke = [result_p, work = std::move(work)]
        (Pipeline* p, const GenerateRequest& r) -> GeneratedImage
    {
        // Disable autograd for the whole op — see sdxl_stages.cpp for the
        // rationale: intermediate tensors with autograd graphs retain
        // refs to module weights and prevent the next stage's eviction
        // from freeing GPU memory.
        torch::NoGradGuard no_grad;
        try {
            auto* zi = dynamic_cast<ZImagePipeline*>(p);
            if (!zi) {
                throw std::runtime_error(
                    "run_op_on_zworker: pipeline is not a ZImagePipeline");
            }
            result_p->set_value(work(zi, r));
        } catch (...) {
            try { result_p->set_exception(std::current_exception()); } catch (...) {}
            throw;   // let worker_loop see the failure too
        }
        return GeneratedImage{};   // dummy — typed result goes through the promise
    };

    auto job_fut = disp->submit_with_invoke(GenerateRequest(req),
                                             std::move(invoke),
                                             worker_index, job_id);
    job_fut.get();        // worker_loop done; throws if it threw
    return result_f.get();
}

// File-size helpers. Z-Image components live in separate safetensors,
// so the file's data section IS the component bytes (modulo dtype
// conversion). For predicted_bytes we approximate streaming peaks
// (much smaller than full-resident) because that's what actually
// matters for the per-card fit check — see header doc.

constexpr std::size_t kCudnnWs = 256ULL * 1024 * 1024;
constexpr std::size_t kMiB     = 1024ULL * 1024ULL;

// Qwen3 streaming peak: ~1 GiB resident (embeddings + final norm) +
// ~300 MiB layer streaming window + ~200 MiB activations.
constexpr std::size_t kQwen3StreamingPeak = 1500ULL * kMiB;

// S3-DiT streaming peak: ~50 MiB resident + ~400 MiB active block buffer.
// Activations scale with image: ~600 MiB at 640×768, scaling roughly
// quadratically with edge length. Capped because the streaming
// architecture limits per-step working set.
constexpr std::size_t kDiTBaseFootprint   = 500ULL * kMiB;

// Flux VAE peak (fp32): ~330 MiB weights + decode activation that
// scales with (image_h * image_w) at ~4500 bytes/pixel. Tiled decode
// caps this at the tile size's footprint.
constexpr double      kFluxVAEBytesPerImagePx = 4500.0;
constexpr std::size_t kFluxVAEWeights      = 330ULL * kMiB;

// ---------------------------------------------------------------------------
// Operator implementations. These run inside run_op_on_zworker → custom_invoke
// → ZImagePipeline*, so the pipeline is bound to the worker's device.
// Mirror the SDXL counterparts in sdxl_stages.cpp but use Z-Image semantics
// (chat-template, flow-match Euler, fp32 latents, tiled Flux VAE).
// ---------------------------------------------------------------------------

torch::Tensor do_zimage_text_encode(ZImagePipeline* zi,
                                    const GenerateRequest& req,
                                    ZImageOpJobCtx& /*jctx*/)
{
    auto device = zi->device();

    // Ensure room for Qwen3 (streaming) + activations BEFORE loading.
    zi->ensure_vram_for_stage(/*activation_bytes=*/256ULL * kMiB,
                              {ZImagePipeline::Component::Qwen3});

    auto& qwen = zi->load_qwen();

    // Chat-templated tokenization (with enable_thinking=true) — matches
    // ZImagePipeline::generate's encode path.
    auto wrapped = zi->tokenizer().apply_chat_template(
        req.positive_prompt, /*enable_thinking=*/true);
    auto ids = zi->tokenizer().encode(wrapped);
    if (ids.empty()) ids.push_back(zi->tokenizer().bos_id);
    spdlog::info("[{}] zimage_text_encode: {} tokens", device.str(), ids.size());

    auto input_ids = torch::from_blob(
        ids.data(),
        {1, static_cast<int64_t>(ids.size())},
        torch::TensorOptions().dtype(torch::kLong))
        .clone()
        .to(device);

    const auto t0 = std::chrono::steady_clock::now();
    auto text_hidden = qwen->encode_penultimate(input_ids);   // [1, T, 2560] in dtype
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] qwen3 encode: T={} hidden=[1,{},{}] in {} ms",
                 device.str(), ids.size(),
                 text_hidden.size(1), text_hidden.size(2), ms);

    // We must NOT unload qwen here — the eviction policy owns that
    // decision. If the next request also needs qwen, keeping it warm
    // wins; if dit_sample needs the room, the registry's two-tier
    // policy will evict qwen (it's soft_active when dit_sample's
    // ensure_vram_for_stage runs).
    return text_hidden.contiguous();
}

torch::Tensor do_zimage_dit_sample(ZImagePipeline* zi,
                                   const GenerateRequest& req,
                                   ZImageOpJobCtx& jctx,
                                   torch::Tensor text_hidden_in)
{
    auto device = zi->device();
    auto dtype  = zi->inference_dtype();

    if (req.width % 16 != 0 || req.height % 16 != 0) {
        throw std::invalid_argument(
            "Z-Image: width/height must be multiples of 16");
    }

    // Activation budget scales with image size. Use the streaming
    // peak (cap at 2.5 GiB so the fit-check on tight 8 GB cards
    // doesn't reject 640×768 jobs unnecessarily).
    const double pixel_scale = double(req.width * req.height)
                              / (640.0 * 768.0);
    std::size_t act = static_cast<std::size_t>(600.0 * kMiB * pixel_scale);
    constexpr std::size_t kActivationCeiling = 2560ULL * kMiB;
    if (act > kActivationCeiling) act = kActivationCeiling;

    zi->ensure_vram_for_stage(act, {ZImagePipeline::Component::DiT});

    // Move/cast incoming text_hidden onto our device + dtype. Even if
    // text_encode ran on this same worker we still .to(...) defensively
    // — the bus may have transferred it through CPU first, and the
    // request's batch dtype could differ from text_encode's.
    auto text_hidden = text_hidden_in.to(device, dtype).contiguous();

    const int64_t H_lat = req.height / 8;
    const int64_t W_lat = req.width  / 8;

    // -1 means "pick a random seed". Any other negative is a valid
    // signed seed (bot's GetRandomInt32 returns signed int32).
    int64_t seed = jctx.seed;
    if (seed == -1) {
        std::random_device rd;
        seed = (static_cast<int64_t>(rd()) << 32) | rd();
        if (seed < 0) seed = -seed;
    }
    auto gen = make_job_generator(device, static_cast<uint64_t>(seed));
    auto x = build_init_noise_for(gen,
        req.subseed, req.subseed_strength,
        {1, 16, H_lat, W_lat}, device);
    spdlog::info("[{}] zimage init latent: [1,16,{},{}] fp32 seed={}{}",
                 device.str(), H_lat, W_lat, seed,
                 (req.subseed >= 0 && req.subseed_strength > 0.0f)
                     ? std::string(" subseed=") + std::to_string(req.subseed)
                       + " strength=" + std::to_string(req.subseed_strength)
                     : "");

    auto& dit = zi->load_dit();

    // LoRAs (Z-Image arch only — dispatcher already filtered).
    {
        std::vector<ZImageLora> dit_loras;
        dit_loras.reserve(req.resolved_loras.size());
        for (std::size_t i = 0; i < req.resolved_loras.size(); ++i) {
            ZImageLora L;
            L.file  = req.resolved_loras[i].first;
            L.scale = req.resolved_loras[i].second;
            L.name  = (i < req.loras.size())
                ? req.loras[i].name
                : ("lora#" + std::to_string(i));
            dit_loras.emplace_back(std::move(L));
        }
        if (!dit_loras.empty()) {
            spdlog::info("[{}] Z-Image LoRAs: {} active",
                         device.str(), dit_loras.size());
            for (const auto& l : dit_loras) {
                spdlog::info("  - {} (scale={:.3f})", l.name, l.scale);
            }
        }
        dit->set_streamer_loras(std::move(dit_loras));
    }

    const int N_img_tokens = static_cast<int>((H_lat * W_lat) / 4);
    auto schedule = make_flow_match_schedule(req.steps > 0 ? req.steps : 8,
                                              N_img_tokens);
    spdlog::info("[{}] flow-match: {} steps, sigma_first={:.4f}, sigma_last={:.4f}",
                 device.str(),
                 static_cast<int>(schedule.sigmas.size()) - 1,
                 schedule.sigmas.front(), schedule.sigmas.back());

    int step_counter = 0;
    const int progress_total = static_cast<int>(schedule.sigmas.size()) - 1;
    const std::string& jid = jctx.job_id;
    auto denoise = [&](const torch::Tensor& xt_f32, float t_val, double /*sigma*/) {
        global_job_store().set_progress(
            jid, (100 * step_counter) / std::max(1, progress_total));
        auto t_b = torch::tensor({t_val},
                                 torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto xt_bf16 = xt_f32.to(dtype);
        auto raw = dit->forward(xt_bf16, t_b, text_hidden);
        // Tongyi-MAI pipeline negates the model output before the Euler
        // step (see ZImagePipeline::generate for the explanation).
        auto v = (-raw).to(torch::kFloat32);
        ++step_counter;
        return v;
    };

    const auto t0 = std::chrono::steady_clock::now();
    auto x_final = sample_flow_match_euler(x, schedule, denoise);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] dit_sample: {} ms ({} steps)",
                 device.str(), ms, progress_total);

    // Drop reference to text_hidden inside this function; the registry
    // will evict qwen3 on the next ensure_vram pass when vae_decode's
    // budget asks for room.
    return x_final.to(torch::kFloat32).contiguous();
}

torch::Tensor do_zimage_vae_decode(ZImagePipeline* zi,
                                   const GenerateRequest& req,
                                   ZImageOpJobCtx& /*jctx*/,
                                   torch::Tensor x_final_in)
{
    auto device = zi->device();

    // Conservative activation estimate at the full image resolution
    // (decode peak before any tile chunking is applied below).
    const std::size_t act_full = static_cast<std::size_t>(
        kFluxVAEBytesPerImagePx * req.height * req.width);
    zi->ensure_vram_for_stage(act_full, {ZImagePipeline::Component::VAE});

    auto& vae = zi->load_vae();

    auto z_for_vae = x_final_in.to(device, torch::kFloat32).contiguous();
    const auto Hl = static_cast<int>(z_for_vae.size(2));
    const auto Wl = static_cast<int>(z_for_vae.size(3));

    // Tile selection — copy the auto-tile logic from
    // ZImagePipeline::generate (kept identical so we don't divert from
    // the existing tuning). req.vae_tile_size > 0 = caller pin; otherwise
    // we measure free VRAM and pick the largest square tile that fits a
    // 90% safety budget.
    constexpr double kBytesPerPx        = kFluxVAEBytesPerImagePx;
    constexpr double kVAEDecodeSafetyM  = 0.90;
    int tile_lat       = req.vae_tile_size;
    int tile_overlap   = req.vae_tile_overlap;
    bool auto_picked   = false;
    if (tile_lat <= 0 && device.is_cuda()) {
        std::size_t free_b = 0, total_b = 0;
        {
            c10::cuda::CUDAGuard g(device);
            cudaMemGetInfo(&free_b, &total_b);
        }
        const double budget_b = static_cast<double>(free_b) * kVAEDecodeSafetyM;
        const double full_need = kBytesPerPx * (8.0 * Hl) * (8.0 * Wl);
        if (full_need <= budget_b) {
            tile_lat = 0;   // full-frame fits
        } else {
            const double max_pixels_per_tile = budget_b / kBytesPerPx;
            int max_tile_img = static_cast<int>(std::floor(std::sqrt(max_pixels_per_tile)));
            max_tile_img = (max_tile_img / 64) * 64;
            if (max_tile_img < 256) max_tile_img = 256;
            tile_lat = max_tile_img / 8;
            const int min_lat = std::min(Hl, Wl);
            if (tile_lat >= min_lat) tile_lat = 0;
            else {
                if (tile_overlap <= 0) tile_overlap = std::max(8, tile_lat / 8);
                auto_picked = true;
            }
        }
        spdlog::info("[{}] Flux VAE: free={:.2f} GiB; full-decode need~{:.2f} GiB → {}",
                     device.str(),
                     free_b   / (1024.0 * 1024.0 * 1024.0),
                     full_need / (1024.0 * 1024.0 * 1024.0),
                     tile_lat > 0
                         ? "TILED (tile_lat=" + std::to_string(tile_lat) +
                           ", overlap=" + std::to_string(tile_overlap) +
                           (auto_picked ? ", auto)" : ", user)")
                         : std::string("FULL-FRAME"));
    }

    torch::Tensor img;
    const auto t0 = std::chrono::steady_clock::now();
    if (tile_lat > 0 && (tile_lat < Hl || tile_lat < Wl)) {
        img = tiled_vae_decode(vae, z_for_vae, tile_lat, tile_overlap);
    } else {
        img = vae->decode(z_for_vae);
    }
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] Flux VAE decode: {} ms (tile={}, overlap={})",
                 device.str(), ms, tile_lat, tile_overlap);

    // Pack to uint8 RGB [H, W, 3] on CPU — matches the SDXL vae_decode_final
    // result shape, so on_stage_job_done's PNG encoder can consume it
    // identically.
    auto img_01  = ((img + 1.0f) * 0.5f).clamp(0.0f, 1.0f);
    auto img_u8  = (img_01 * 255.0f).round().to(torch::kUInt8).cpu();
    auto img_chw = img_u8.squeeze(0).contiguous();
    auto img_hwc = img_chw.permute({1, 2, 0}).contiguous();
    return img_hwc;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public bytes predictors.
// ---------------------------------------------------------------------------

std::size_t predict_zimage_text_encode_bytes(Dispatcher* /*disp*/,
                                             c10::ScalarType /*inference_dtype*/)
{
    return kQwen3StreamingPeak + kCudnnWs;
}

std::size_t predict_zimage_dit_sample_bytes(Dispatcher* /*disp*/,
                                            int height, int width,
                                            c10::ScalarType /*inference_dtype*/)
{
    const double pixel_scale = double(width * height) / (640.0 * 768.0);
    std::size_t act = static_cast<std::size_t>(600.0 * kMiB * pixel_scale);
    constexpr std::size_t kActivationCeiling = 2560ULL * kMiB;
    if (act > kActivationCeiling) act = kActivationCeiling;
    return kDiTBaseFootprint + act + kCudnnWs;
}

std::size_t predict_zimage_vae_decode_bytes(Dispatcher* /*disp*/,
                                            int height, int width,
                                            int tile_size)
{
    // For tile_size > 0 the decode peak is the TILE area, not the full
    // image — tiled_vae_decode processes one tile at a time.
    const int eff_h = (tile_size > 0) ? (tile_size * 8) : height;
    const int eff_w = (tile_size > 0) ? (tile_size * 8) : width;
    const std::size_t act = static_cast<std::size_t>(
        kFluxVAEBytesPerImagePx * eff_h * eff_w);
    return kFluxVAEWeights + act + kCudnnWs;
}

// ---------------------------------------------------------------------------
// Stage graph builder.
// ---------------------------------------------------------------------------

StageGraph build_zimage_op_stage_graph(std::shared_ptr<ZImageOpJobCtx> jctx)
{
    StageGraph g;
    g.job_id   = jctx->job_id;
    g.job_kind = JobKind::Generate;

    const std::string& jid = jctx->job_id;
    auto* disp = jctx->dispatcher;
    const c10::ScalarType dtype = disp->config().inference_dtype;

    const std::size_t te_bytes = predict_zimage_text_encode_bytes(disp, dtype);
    const std::size_t dit_bytes = predict_zimage_dit_sample_bytes(
        disp, jctx->req.height, jctx->req.width, dtype);
    const std::size_t vae_bytes = predict_zimage_vae_decode_bytes(
        disp, jctx->req.height, jctx->req.width, jctx->req.vae_tile_size);

    // Z-Image step cost is roughly model+image-dependent. Use a rough
    // 120 ms/step at 640×768 and scale linearly with pixel count. The
    // cost-resolver uses predicted_ms only as an extra tiebreaker — it
    // doesn't need precision.
    const int steps = jctx->req.steps > 0 ? jctx->req.steps : 8;
    const double pixel_scale =
        double(jctx->req.width * jctx->req.height) / (640.0 * 768.0);
    const double step_ms     = 120.0 * pixel_scale;
    const double dit_run_ms  = step_ms * steps;

    // ---- text_encode --------------------------------------------------------
    Stage te;
    te.id     = jid + ".zimage_text_encode";
    te.kind   = stage_kind::kTextEncodePos;
    te.job_id = jid;
    te.op_tag = "qwen3_encode";
    te.needed_models = { "zimage.qwen3" };
    te.predicted_bytes = te_bytes;
    te.predicted_ms    = 800.0;
    te.output_consumers = { /*0: text_hidden →*/ 1 };  // consumed once by dit_sample
    te.run = [jctx](StageContext& sc) {
        auto h = run_op_on_zworker<torch::Tensor>(
            jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
            [&jctx](ZImagePipeline* zi, const GenerateRequest& r) {
                return do_zimage_text_encode(zi, r, *jctx);
            });
        sc.output_slot(0, std::move(h));
        spdlog::info("op.zimage_text_encode: done on worker[{}]", sc.worker_index);
    };
    g.stages.push_back(std::move(te));

    // ---- dit_sample ---------------------------------------------------------
    Stage ds;
    ds.id     = jid + ".dit_sample";
    ds.kind   = stage_kind::kDenoiseBase;
    ds.job_id = jid;
    ds.op_tag = "dit_sample";
    ds.needed_models = { "zimage.s3_dit" };
    ds.predicted_bytes = dit_bytes;
    ds.predicted_ms    = dit_run_ms;
    ds.inputs = { {jid + ".zimage_text_encode", 0} };
    ds.output_consumers = { 1 };   // consumed once by vae_decode
    ds.run = [jctx](StageContext& sc) {
        auto text_hidden = sc.input(sc.stage->inputs[0]);
        auto x_final = run_op_on_zworker<torch::Tensor>(
            jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
            [&jctx, text_hidden = std::move(text_hidden)]
            (ZImagePipeline* zi, const GenerateRequest& r) mutable {
                return do_zimage_dit_sample(zi, r, *jctx, std::move(text_hidden));
            });
        sc.output_slot(0, std::move(x_final));
        spdlog::info("op.dit_sample: done on worker[{}]", sc.worker_index);
    };
    g.stages.push_back(std::move(ds));

    // ---- vae_decode ---------------------------------------------------------
    Stage vd;
    vd.id     = jid + ".vae_decode";
    vd.kind   = stage_kind::kVaeDecodeFinal;
    vd.job_id = jid;
    vd.op_tag = "flux_vae_decode";
    vd.needed_models = { "zimage.flux_vae" };
    vd.predicted_bytes = vae_bytes;
    vd.predicted_ms    = 600.0 * std::max(1.0, pixel_scale);
    vd.inputs = { {jid + ".dit_sample", 0} };
    vd.output_consumers = { 1 };   // consumed once by finalize
    vd.run = [jctx](StageContext& sc) {
        auto x_final = sc.input(sc.stage->inputs[0]);
        auto img = run_op_on_zworker<torch::Tensor>(
            jctx->dispatcher, sc.worker_index, jctx->job_id, jctx->req,
            [&jctx, x_final = std::move(x_final)]
            (ZImagePipeline* zi, const GenerateRequest& r) mutable {
                return do_zimage_vae_decode(zi, r, *jctx, std::move(x_final));
            });
        sc.output_slot(0, std::move(img));
        spdlog::info("op.zimage_vae_decode: done on worker[{}]", sc.worker_index);
    };
    g.stages.push_back(std::move(vd));

    // ---- finalize -----------------------------------------------------------
    Stage fin;
    fin.id     = jid + ".finalize";
    fin.kind   = stage_kind::kFinalize;
    fin.job_id = jid;
    fin.inputs = { {jid + ".vae_decode", 0} };
    fin.output_consumers = { 1 };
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
