// wan_generate — the full Wan 2.2 TI2V-5B text/image-to-video path, end to end,
// as a standalone entry point.
//
// This is deliberately NOT the daemon path. It runs the same phases the stage
// DAG will run, in the same order, with the same residency discipline, so that
// every numerical and VRAM question is answered before any of it is wired into
// the scheduler. Each phase here becomes one stage there:
//
//   text_encode   umT5-XXL -> [1,512,4096] context      (encoder resident alone)
//   image_encode  VAE      -> clean latent frame 0      (I2V only)
//   dit_sample    DiT      -> denoised latent           (DiT resident alone)
//   vae_decode    VAE      -> pixels, streamed per chunk
//   encode_video  NVENC    -> H.264 in MP4, on-GPU
//
// The residency discipline is the point. Measured on a 5080: the DiT alone is
// 10.0 GiB fp16 and peaks at 14.5 GiB in forward at 1280x704x121f, and the VAE
// decode is a multi-GB activation pyramid on its own. They DO NOT FIT TOGETHER.
// So each phase drops its model before the next loads, and the decode streams
// chunk-by-chunk into the encoder instead of materialising the clip. Nothing
// here is opportunistic — every free is load-bearing.

#include "foxburrow/wan_generate.hpp"
#include "foxburrow/wan_dit.hpp"
#include "foxburrow/wan_vae.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/wan_pipeline.hpp"
#include "foxburrow/umt5.hpp"
#include "foxburrow/t5_tokenizer.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/safetensors.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <fstream>

namespace foxburrow {

namespace {

double gib(std::size_t b) { return b / (1024.0 * 1024.0 * 1024.0); }

std::size_t vram_used(int dev) {
    std::size_t free_b = 0, total_b = 0;
    c10::cuda::CUDAGuard g(dev);
    cudaMemGetInfo(&free_b, &total_b);
    return total_b - free_b;
}

void report(int dev, const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    c10::cuda::CUDAGuard g(dev);
    cudaMemGetInfo(&free_b, &total_b);
    spdlog::info("[wan] VRAM {:<22} {:.2f} / {:.2f} GiB", tag,
                 gib(total_b - free_b), gib(total_b));
}

// Release a module's memory AND hand the freed segments back to the driver.
// Dropping the module alone only returns the blocks to the caching allocator,
// where they stay reserved and are invisible to the next model's allocation —
// which is exactly how a "should have fit" OOM happens.
void release_to_driver(int dev) {
    c10::cuda::CUDAGuard g(dev);
    c10::cuda::CUDACachingAllocator::emptyCache();
}

// Load an image as [3,H,W] float in [-1,1], resized to the target geometry.
// Reuses the existing image_io decode + Lanczos-3 resize rather than adding a
// second image path to the tree.
torch::Tensor load_image_chw(const std::string& path, int width, int height) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("wan: cannot open init image " + path);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
    auto hwc = decode_image_bytes(bytes, /*prefer_rgba=*/false);       // [H,W,C] u8
    if (hwc.size(2) == 4) hwc = hwc.narrow(2, 0, 3).contiguous();
    if (hwc.size(0) != height || hwc.size(1) != width)
        // (new_h, new_w) — HEIGHT FIRST. Passing (width, height) here produced a
        // transposed init image, so a 1280x704 request encoded to a latent of
        // H=80/W=44 and the sampler died with "size of tensor a (80) must match
        // tensor b (44)". Invisible in every earlier test because the init image
        // already matched the requested geometry, so this branch never ran.
        hwc = lanczos_resize_u8(hwc, height, width);
    return hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(127.5f).sub_(1.0f);
}

// Write a decoded chunk [t,3,H,W] (values in [0,1]) out as PNGs, numbered from
// `start`. Per-chunk rather than over the whole clip so the debug path does not
// reintroduce the very accumulation the streaming decode exists to avoid.
// Returns the number of frames written.
int64_t dump_png_chunk(const torch::Tensor& chunk, const std::string& dir, int64_t start) {
    std::filesystem::create_directories(dir);
    auto u8 = chunk.mul(255.0f).clamp(0, 255).to(torch::kUInt8)
                   .permute({0, 2, 3, 1}).contiguous().cpu();          // [t,H,W,3]
    const int H = static_cast<int>(u8.size(1)), W = static_cast<int>(u8.size(2));
    for (int64_t i = 0; i < u8.size(0); ++i) {
        auto fr  = u8[i].contiguous();
        auto png = encode_png_rgb(W, H,
            std::span<const uint8_t>(fr.data_ptr<uint8_t>(),
                                     static_cast<std::size_t>(fr.numel())));
        char name[64];
        std::snprintf(name, sizeof name, "frame_%04ld.png", static_cast<long>(start + i));
        std::ofstream fo(std::filesystem::path(dir) / name, std::ios::binary);
        fo.write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
    }
    return u8.size(0);
}

struct Timer {
    const char* what;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    double ms() const {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0).count();
    }
};

// ---------------------------------------------------------------------------
// Text encode
// ---------------------------------------------------------------------------
// Returns [1, 512, 4096]. The umT5 encoder is ~5.6 GiB even at fp8, so it is
// loaded, run for both prompts, and dropped before anything else touches VRAM.
std::pair<torch::Tensor, torch::Tensor>
encode_prompts(const std::filesystem::path& dir, torch::Device dev,
               const std::string& positive, const std::string& negative,
               int text_len) {
    Timer t{"text"};
    auto tok = T5Tokenizer::load(dir / ".." / ".." / "assets" / "umt5_tokenizer" /
                                 "tokenizer.json");

    UmT5Config cfg;
    UmT5Encoder enc(cfg);
    auto f = SafetensorsFile::open(dir / "umt5_xxl_fp8_e4m3fn_scaled.safetensors");
    // bf16, NOT fp16: the native fp8 GEMM (at::_scaled_mm) emits bf16, so asking
    // for fp16 silently drops umT5 onto the dequant path — twice the VRAM (11.2
    // vs 5.6 GiB) and a slower matmul, for no benefit. The DiT consumes the
    // context through its own cast, so the encoder dtype need not match it.
    enc->load(*f, dev, torch::kBFloat16);
    spdlog::info("[wan] umT5 loaded in {:.1f}s (fp8 native: {})",
                 t.ms() / 1000.0, enc->fp8_native());
    report(dev.index(), "umT5 loaded");

    // Wan's contract (ComfyUI wan.py): encode() already appends </s>, then pad
    // to text_len with 0 and mask the real tokens. The PADDING IS ATTENDED by
    // the DiT's cross-attention (there is no mask there), so it must be a
    // genuine zero context rather than uninitialised memory.
    auto run = [&](const std::string& text) {
        auto ids = tok.encode(text);
        if (static_cast<int>(ids.size()) > text_len) ids.resize(text_len);
        const int64_t n = static_cast<int64_t>(ids.size());
        auto id_t   = torch::zeros({1, text_len}, torch::kInt64);
        auto mask_t = torch::zeros({1, text_len}, torch::kInt64);
        for (int64_t i = 0; i < n; ++i) {
            id_t[0][i]   = ids[static_cast<std::size_t>(i)];
            mask_t[0][i] = 1;
        }
        auto out = enc->forward(id_t.to(dev), mask_t.to(dev));
        // Zero the padded tail: Wan slices to the real length and the DiT sees
        // zeros beyond it. Leaving the encoder's output there instead changes
        // cross-attention for every token.
        out.slice(1, n, text_len).zero_();
        return out.contiguous();
    };

    auto pos = run(positive);
    auto neg = run(negative);
    spdlog::info("[wan] prompts encoded -> [{},{},{}] in {:.1f}s",
                 pos.size(0), pos.size(1), pos.size(2), t.ms() / 1000.0);
    return {pos, neg};
}

}  // namespace

// ---------------------------------------------------------------------------

int wan_generate(const WanGenerateArgs& a) {
    torch::NoGradGuard ng;
    const std::filesystem::path dir(a.models_dir);
    const torch::Device dev(torch::kCUDA, a.device_index);
    c10::cuda::CUDAGuard guard(a.device_index);

    int width = a.width, height = a.height, frames = a.frames;
    wan_snap_geometry(width, height, frames);

    const int64_t lh = height / 16, lw = width / 16;
    const int64_t lt = (frames - 1) / 4 + 1;
    spdlog::info("[wan] {}x{} x{}f @ {} steps, shift {:.1f}, cfg {:.1f} -> latent [1,48,{},{},{}]",
                 width, height, frames, a.steps, a.shift, a.cfg, lt, lh, lw);

    // The VAE runs bf16 (see wan_vae.hpp): it keeps fp32's exponent range, which
    // the decoder's late upsample stages need, at half the activation peak.
    const auto vae_dtype = torch::kBFloat16;
    // fp8 forces bf16: at::_scaled_mm emits bf16, so an fp16 DiT would feed bf16
    // GEMM outputs into fp16 residuals. fp16 is otherwise marginally preferred
    // for the non-quantized path (slightly better mantissa at these magnitudes).
    const auto dit_dtype = a.fp8 ? torch::kBFloat16 : torch::kFloat16;

    // ---- phase 1: text ----------------------------------------------------
    auto [ctx_pos, ctx_neg] = encode_prompts(dir, dev, a.prompt, a.negative, 512);
    release_to_driver(a.device_index);
    report(a.device_index, "after umT5 freed");

    // ---- phase 2: image encode (I2V) --------------------------------------
    // The 5B is a T2V architecture (in_dim == out_dim == 48): image conditioning
    // is NOT a channel concat. Frame 0 of the latent is overwritten with the
    // clean image latent at every step and given timestep 0. See wan_dit.hpp.
    torch::Tensor cond_latent;      // [1,48,1,lh,lw] or undefined for pure T2V
    {
        auto vae_f = SafetensorsFile::open(dir / "wan2.2_vae.safetensors");
        WanVAE vae;
        vae->load(*vae_f, dev, vae_dtype);
        report(a.device_index, "VAE loaded (encode)");

        if (!a.init_image.empty()) {
            auto img = load_image_chw(a.init_image, width, height);   // [3,H,W] in [-1,1]
            auto x = img.unsqueeze(0).unsqueeze(2).to(dev).to(vae_dtype);  // [1,3,1,H,W]
            Timer t{"enc"};
            cond_latent = wan_process_in(vae->encode(x)).to(dit_dtype);
            spdlog::info("[wan] image encoded -> [{},{},{},{},{}] in {:.0f} ms",
                         cond_latent.size(0), cond_latent.size(1), cond_latent.size(2),
                         cond_latent.size(3), cond_latent.size(4), t.ms());
        }
    }
    release_to_driver(a.device_index);
    report(a.device_index, "after VAE freed");

    // ---- phase 3: sample --------------------------------------------------
    torch::Tensor latent;
    {
        WanDiTConfig dcfg;
        dcfg.use_sage         = a.sage;
        dcfg.ffn_chunk_tokens = a.ffn_chunk;
        WanDiT dit(dcfg);
        auto dit_f = SafetensorsFile::open(dir / a.checkpoint);
        Timer tl{"dit-load"};
        dit->load(*dit_f, dev, dit_dtype);
        spdlog::info("[wan] DiT loaded in {:.1f}s", tl.ms() / 1000.0);

        // Quantize BEFORE applying the LoRA. quantize_to_fp8 releases the bf16
        // weight storage, so doing it second would be fine for the at-output
        // factors but would briefly hold both representations resident — the
        // opposite of the point. Order also keeps the LoRA factors themselves
        // out of the quantizer, which is correct: they are low-rank and small,
        // and quantizing a rank-64 factor would cost accuracy for ~1 MiB.
        if (a.fp8) {
            dit->quantize_blocks_to_fp8();
            release_to_driver(a.device_index);
            report(a.device_index, "DiT quantized fp8");
        }
        if (!a.lora.empty()) {
            auto lf = SafetensorsFile::open(a.lora);
            std::size_t lora_bytes = 0;
            apply_wan_lora(*dit, *lf, a.lora_scale, &lora_bytes);
        }
        report(a.device_index, "DiT loaded");

        auto opts = torch::TensorOptions().dtype(dit_dtype).device(dev);
        auto gen  = at::cuda::detail::createCUDAGenerator(a.device_index);
        gen.set_current_seed(static_cast<uint64_t>(a.seed));
        latent = torch::randn({1, 48, lt, lh, lw}, gen, opts);

        // Per-frame denoise mask: conditioned frames are 0 (left alone), the
        // rest 1. wan_frame_timesteps turns this into the per-frame timestep
        // vector the DiT's modulation path consumes.
        auto frame_mask = torch::ones({lt}, torch::TensorOptions().dtype(torch::kFloat32));
        if (cond_latent.defined()) frame_mask[0] = 0.0f;

        const auto sigmas = wan_sigmas(a.steps, a.shift);
        const bool do_cfg = a.cfg > 1.0 + 1e-3;
        WanStepper stepper(wan_sampler_from_name(a.sampler));
        spdlog::info("[wan] sampler {}", wan_sampler_name(stepper.sampler));

        for (int i = 0; i < a.steps; ++i) {
            const double s_cur = sigmas[static_cast<std::size_t>(i)];
            const double s_nxt = sigmas[static_cast<std::size_t>(i) + 1];

            // Re-impose the clean conditioning frame BEFORE the model call. It
            // is noised by the euler update like everything else, so without
            // this the "conditioning" drifts away over the schedule and the
            // first frame stops matching the input image.
            if (cond_latent.defined())
                latent.select(2, 0).copy_(cond_latent.select(2, 0));

            auto tt = wan_frame_timesteps(frame_mask, s_cur, dev);
            Timer ts{"step"};
            // CFG as ONE BATCHED forward instead of two sequential ones.
            //
            // Guidance needs the model evaluated on the same latent under the
            // positive and the negative context. Run separately those are two B=1
            // forwards, and at these shapes a B=1 GEMM is latency-bound rather than
            // compute-bound — the card is waiting on launches, not arithmetic.
            // Stacking them into a single B=2 forward does the identical arithmetic
            // (every op here is batch-independent: RoPE broadcasts over B, the
            // per-frame timestep is already [B,T], attention is [B,H,L,D]) while
            // halving the number of launches.
            //
            // It costs VRAM: activations double. FOXBURROW_WAN_NO_CFG_BATCH forces
            // the sequential path for A/B and for cards where the batched
            // activation will not fit.
            static const bool kNoCfgBatch = std::getenv("FOXBURROW_WAN_NO_CFG_BATCH") != nullptr;
            torch::Tensor v;
            if (do_cfg && !kNoCfgBatch) {
                auto x2 = torch::cat({latent, latent}, 0);
                auto t2 = torch::cat({tt, tt}, 0);
                auto c2 = torch::cat({ctx_pos, ctx_neg}, 0);
                auto v2 = dit->forward(x2, t2, c2);
                auto v_pos = v2.narrow(0, 0, 1);
                auto v_neg = v2.narrow(0, 1, 1);
                v = v_neg + (v_pos - v_neg) * static_cast<float>(a.cfg);
            } else if (do_cfg) {
                v = dit->forward(latent, tt, ctx_pos);
                auto v_neg = dit->forward(latent, tt, ctx_neg);
                v = v_neg + (v - v_neg) * static_cast<float>(a.cfg);
            } else {
                v = dit->forward(latent, tt, ctx_pos);
            }

            // Flow-match step. Euler is x + v*dsigma; the multistep methods reuse
            // the previous step's estimate and cost no extra forward.
            latent = stepper.step(latent, v.to(latent.scalar_type()),
                                  s_cur, s_nxt, i);

            spdlog::info("[wan] step {}/{}  sigma {:.4f} -> {:.4f}  {:.0f} ms",
                         i + 1, a.steps, s_cur, s_nxt, ts.ms());
        }
        if (cond_latent.defined())
            latent.select(2, 0).copy_(cond_latent.select(2, 0));

        report(a.device_index, "after sampling");
        latent = wan_process_out(latent.to(vae_dtype));
    }
    release_to_driver(a.device_index);
    report(a.device_index, "after DiT freed");

    // ---- phase 4+5: streaming decode -> encode ----------------------------
    // Decoded chunks are handed to the encoder and dropped immediately. The clip
    // is never resident in full: at 1280x704x121f that buffer alone would be
    // 1.2 GiB at fp16, on top of the decoder's own activation peak.
    std::vector<std::uint8_t> mp4;
    {
        auto vae_f = SafetensorsFile::open(dir / "wan2.2_vae.safetensors");
        WanVAE vae;
        vae->load(*vae_f, dev, vae_dtype);
        report(a.device_index, "VAE loaded (decode)");

        // The encoder session opens BEFORE the decode so an NVENC failure (no
        // driver, session cap reached, bad geometry) surfaces now rather than
        // after minutes of decoding that would have to be thrown away.
        VideoEncodeParams vp;
        vp.width   = width;
        vp.height  = height;
        vp.fps_num = a.fps;
        vp.cq      = a.cq;
        VideoEncoderSession enc(vp, a.device_index);

        std::size_t peak = 0;
        int64_t dumped = 0;
        Timer td{"decode"};
        vae->decode_streaming(latent, [&](torch::Tensor px, int64_t idx) {
            // [-1,1] -> [0,1] for the encoder's colour conversion.
            px = px.add(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
            auto chunk = px.squeeze(0).permute({1, 0, 2, 3}).contiguous();  // [t,3,H,W]

            if (!a.dump_frames.empty()) dumped += dump_png_chunk(chunk, a.dump_frames, dumped);

            // Encode and drop. submit() guarantees the tensor may be RELEASED
            // once it returns (it records an event and tells the allocator the
            // conversion kernel still reads this block) — but not mutated, so
            // nothing here reuses the buffer in place.
            enc.submit(chunk);
            chunk = torch::Tensor();

            peak = std::max(peak, vram_used(a.device_index));
            spdlog::info("[wan] decoded+encoded latent frame {}/{}", idx + 1, lt);
        });
        latent = torch::Tensor();
        spdlog::info("[wan] decode complete in {:.1f}s, peak {:.2f} GiB",
                     td.ms() / 1000.0, gib(peak));

        Timer te{"encode"};
        mp4 = enc.finish();
        spdlog::info("[wan] NVENC finished {} frames -> {:.2f} MiB (flush {:.0f} ms)",
                     enc.frames_submitted(), mp4.size() / (1024.0 * 1024.0), te.ms());
    }
    release_to_driver(a.device_index);

    std::ofstream out(a.output, std::ios::binary);
    out.write(reinterpret_cast<const char*>(mp4.data()),
              static_cast<std::streamsize>(mp4.size()));
    out.close();
    spdlog::info("[wan] wrote {} ({:.2f} MiB)", a.output, mp4.size() / (1024.0 * 1024.0));
    report(a.device_index, "final");
    return 0;
}

}  // namespace foxburrow
