#include "foxburrow/ltx_pipeline.hpp"

#include "foxburrow/video_encoder.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/image_ops.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <filesystem>
#include <random>
#include <stdexcept>

#include <algorithm>
#include <cmath>

namespace foxburrow {

int64_t ltx_latent_frames(int frames) {
    // F = 8N - 7  =>  N = (F + 7) / 8
    return std::max<int64_t>(1, (static_cast<int64_t>(frames) + 7) / 8);
}

void ltx_snap_geometry(int& width, int& height, int& frames) {
    const int w0 = width, h0 = height, f0 = frames;

    // /32: the TAE folds 4x by pixel-unshuffle and 8x more through three stride-2
    // stages. This is NOT the same rule as Wan's despite the same number.
    auto snap32 = [](int v) { return std::max(32, (v / 32) * 32); };
    width  = snap32(width);
    height = snap32(height);

    // Frames must land on 8N-7 — the decoder emits 8N and drops a 7-frame
    // temporal warm-up, so any other count cannot be produced exactly.
    if (frames < 1) frames = 1;
    const int64_t n = ltx_latent_frames(frames);
    frames = static_cast<int>(8 * n - 7);

    if (w0 != width || h0 != height || f0 != frames) {
        spdlog::info("[ltx] geometry snapped {}x{}x{}f -> {}x{}x{}f "
                     "(dims /32, frames 8N-7)", w0, h0, f0, width, height, frames);
    }
}

std::vector<double> ltx_sigmas(int steps, int64_t tokens,
                               double base_shift, double max_shift,
                               bool stretch, double terminal) {
    std::vector<double> s;
    s.reserve(static_cast<std::size_t>(steps) + 1);

    // The shift interpolates between a 1024-token and a 4096-token reference and
    // EXTRAPOLATES beyond them, so a 720p clip gets a genuinely different ladder
    // from a 480p one. Reusing one for the other is a quality change.
    const double x1 = 1024.0, x2 = 4096.0;
    const double mm = (max_shift - base_shift) / (x2 - x1);
    const double b  = base_shift - mm * x1;
    const double sigma_shift = static_cast<double>(tokens) * mm + b;
    const double es = std::exp(sigma_shift);

    for (int i = 0; i <= steps; ++i) {
        const double lin = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        // power == 1 in the reference, so the inner term is a plain (1/s - 1).
        s.push_back(lin != 0.0 ? es / (es + (1.0 / lin - 1.0)) : 0.0);
    }

    if (stretch) {
        // Rescale so the last NON-ZERO sigma lands exactly on `terminal`. Without
        // this the ladder stops short of the terminal and the final step does not
        // fully denoise.
        double last_one_minus = 0.0;
        for (double v : s) if (v != 0.0) last_one_minus = 1.0 - v;
        if (last_one_minus > 0.0) {
            const double scale = last_one_minus / (1.0 - terminal);
            for (double& v : s) if (v != 0.0) v = 1.0 - (1.0 - v) / scale;
        }
    }
    return s;
}

LtxTokens ltx_patchify(const torch::Tensor& latent) {
    TORCH_CHECK(latent.dim() == 5, "ltx_patchify expects [B,T,C,h,w]; got dim=", latent.dim());
    const int64_t B = latent.size(0), T = latent.size(1), C = latent.size(2),
                  h = latent.size(3), w = latent.size(4);

    // LTX's patch size is 1 in every axis — the 4x pixel patching already happened
    // inside the TAE — so this is a reshape, not a fold. Token order is
    // t-major, then h, then w, which is what the position grid below must match.
    auto tok = latent.permute({0, 1, 3, 4, 2}).reshape({B, T * h * w, C}).contiguous();

    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(latent.device());
    auto ti = torch::arange(T, opt).view({T, 1, 1}).expand({T, h, w}).reshape({-1});
    auto hi = torch::arange(h, opt).view({1, h, 1}).expand({T, h, w}).reshape({-1});
    auto wi = torch::arange(w, opt).view({1, 1, w}).expand({T, h, w}).reshape({-1});
    return {tok, torch::stack({ti, hi, wi}, 0)};
}

torch::Tensor ltx_unpatchify(const torch::Tensor& tokens, int64_t T, int64_t h, int64_t w) {
    TORCH_CHECK(tokens.dim() == 3, "ltx_unpatchify expects [B,L,C]");
    const int64_t B = tokens.size(0), C = tokens.size(2);
    TORCH_CHECK(tokens.size(1) == T * h * w,
                "ltx_unpatchify: token count ", tokens.size(1), " != T*h*w = ", T * h * w);
    return tokens.view({B, T, h, w, C}).permute({0, 1, 4, 2, 3}).contiguous();
}


// ===========================================================================
// LtxPipeline — the staged path
// ===========================================================================

namespace {

// Set once from main() out of [dirs].ltx. A process-wide value rather than a
// constructor argument because pipelines are built per-GPU by the dispatcher,
// which has no reason to know about a family's file layout.
std::filesystem::path g_ltx_dir = "models/ltx23";

// The four files that make up an LTX install. Kept here rather than in the
// Bundle because Pipeline::Bundle carries only three handles and LTX needs a
// fourth (the text projection).
constexpr const char* kGemmaFile = "gemma_3_12B_it_fp8_scaled.safetensors";
constexpr const char* kProjFile  = "ltx-2.3_text_projection_bf16.safetensors";
// The FULL decoder, not taeltx2_3 (that one is a preview stand-in and
// shimmers frame to frame).
constexpr const char* kTaeFile   = "LTX23_video_vae_bf16.safetensors";
constexpr const char* kDitFile   =
    "ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled.safetensors";

std::string lora_key(const GenerateParams& req) {
    std::string k;
    for (const auto& lr : req.loras) k += "#" + lr.name + "@" + std::to_string(lr.scale);
    return k;
}

}  // namespace

void set_ltx_dir(const std::filesystem::path& p) { if (!p.empty()) g_ltx_dir = p; }
std::filesystem::path ltx_dir() { return g_ltx_dir; }

LtxPipeline::LtxPipeline(torch::Device device, c10::ScalarType inference_dtype)
    : device_(device), dtype_(inference_dtype) {}

LtxPipeline::~LtxPipeline() = default;

void LtxPipeline::set_bundle(Bundle bundle) { bundle_ = std::move(bundle); }

// Hand the freed blocks back to the driver. Dropping the module holder only
// returns them to the caching allocator, which still counts as device_used and
// will still OOM the next component's load.
void LtxPipeline::release_free_vram() {
    c10::cuda::CUDAGuard g(device_.index());
    c10::cuda::CUDACachingAllocator::emptyCache();
}

void LtxPipeline::invalidate_loaded() {
    unload_text(); unload_conn(); unload_dit(); unload_tae();
}

GeneratedImage LtxPipeline::generate(const GenerateParams&) {
    // Same contract as Wan: the output is an MP4, which GeneratedImage cannot
    // express. GenerateJob::decomposes() returns true for LTX so nothing should
    // ever reach here.
    throw std::runtime_error(
        "LtxPipeline::generate: LTX is stage-decomposed; the atomic path is not valid");
}

LtxPipeline::Geometry LtxPipeline::geometry_for(const GenerateParams& req) {
    Geometry g;
    g.width = req.width; g.height = req.height; g.frames = req.frames;
    ltx_snap_geometry(g.width, g.height, g.frames);
    g.lt = ltx_latent_frames(g.frames);
    g.lh = g.height / LtxTinyAEImpl::kSpatialScale;
    g.lw = g.width  / LtxTinyAEImpl::kSpatialScale;
    g.fps = req.fps > 0 ? req.fps : 15;
    return g;
}

// ---- component residency -------------------------------------------------

LtxTextEncoder& LtxPipeline::load_text() {
    if (!text_) {
        auto gf = SafetensorsFile::open(g_ltx_dir / kGemmaFile);
        auto pf = SafetensorsFile::open(g_ltx_dir / kProjFile);
        text_ = LtxTextEncoder();
        text_->load(*gf, *pf, device_, dtype_);
    }
    return text_;
}
void LtxPipeline::unload_text() { text_ = LtxTextEncoder{nullptr}; }
bool LtxPipeline::text_loaded() const { return static_cast<bool>(text_); }

LtxConnector& LtxPipeline::load_conn() {
    // Gemma (10.9 GiB) must be GONE before the connector's 1.9 lands: the two
    // together exceed a 16 GiB card. The VRAM ledger cannot do this for us —
    // these modules are held by the pipeline, not registered as tracked
    // components, so from the registry's point of view the card is full of
    // untracked memory it has no handle on (that is exactly what
    // "tracked=0 | UNTRACKED-live=14719 MiB" in the OOM diagnostic meant).
    // Releasing explicitly, in stage order, is what makes the DAG fit.
    if (!conn_ && text_) { unload_text(); release_free_vram(); }
    if (!conn_) {
        auto df = bundle_.primary ? bundle_.primary
                                  : SafetensorsFile::open(g_ltx_dir / kDitFile);
        conn_ = LtxConnector(LtxDiTImpl::config_from(*df));
        conn_->load(*df, device_, dtype_);
    }
    return conn_;
}
void LtxPipeline::unload_conn() { conn_ = LtxConnector{nullptr}; }
bool LtxPipeline::conn_loaded() const { return static_cast<bool>(conn_); }

LtxDiT& LtxPipeline::load_dit(const GenerateParams& req) {
    // A LoRA'd DiT is a DIFFERENT residency identity: the deltas are attached
    // at-output on the module, so reusing a resident DiT across different LoRA
    // stacks would apply the wrong ones. Reload when the stack changes.
    const std::string key = lora_key(req);
    if (dit_ && key != dit_lora_key_) unload_dit();
    // NOTHING else may be resident when the 13.9 GiB DiT loads — including the
    // VAE, which the i2v guide encode pulls in just before this stage. Leaving
    // its 1.56 GiB behind puts the denoise at 15.45 GiB against a 15.05 GiB
    // budget and OOMs at 720p; the decode stage reloads it afterwards.
    if (!dit_ && (text_ || conn_ || tae_)) {
        unload_text(); unload_conn(); unload_tae(); release_free_vram();
    }
    if (!dit_) {
        auto df = bundle_.primary ? bundle_.primary
                                  : SafetensorsFile::open(g_ltx_dir / kDitFile);
        dit_ = LtxDiT(LtxDiTImpl::config_from(*df));
        dit_->load(*df, device_, dtype_);
        for (const auto& [file, scale] : req.resolved_loras)
            dit_->apply_lora(*file, scale, device_, dtype_);
        dit_lora_key_ = key;
    }
    return dit_;
}
void LtxPipeline::unload_dit() { dit_ = LtxDiT{nullptr}; dit_lora_key_.clear(); }
bool LtxPipeline::dit_loaded() const { return static_cast<bool>(dit_); }

LtxVideoVAE& LtxPipeline::load_tae() {
    // The decode needs only the latent, so the DiT goes first — otherwise the
    // clip allocation lands on a card still holding 13.9 GiB of weights.
    if (!tae_ && (dit_ || text_ || conn_)) {
        unload_text(); unload_conn(); unload_dit(); release_free_vram();
    }
    if (!tae_) {
        auto tf = SafetensorsFile::open(g_ltx_dir / kTaeFile);
        tae_ = LtxVideoVAE();
        tae_->load(*tf, device_, dtype_);
    }
    return tae_;
}
void LtxPipeline::unload_tae() { tae_ = LtxVideoVAE{nullptr}; }
bool LtxPipeline::tae_loaded() const { return static_cast<bool>(tae_); }

// ---- stages --------------------------------------------------------------

torch::Tensor LtxPipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard ng;
    return load_text()->encode(req.positive_prompt, device_, dtype_);
}

torch::Tensor LtxPipeline::stage_connect(const GenerateParams&, const torch::Tensor& ctx) {
    torch::NoGradGuard ng;
    return load_conn()->forward(ctx.to(device_));
}

torch::Tensor LtxPipeline::stage_image_encode(const GenerateParams& req, const Geometry& geo) {
    torch::NoGradGuard ng;
    if (req.init_image.empty())
        throw std::logic_error("ltx_image_encode: no init image (T2V DAGs must not emit this stage)");

    auto hwc = decode_image_bytes(req.init_image, /*prefer_rgba=*/false);   // [H,W,C] u8
    if (hwc.size(2) == 4) hwc = hwc.narrow(2, 0, 3).contiguous();
    if (hwc.size(0) != geo.height || hwc.size(1) != geo.width)
        // (new_h, new_w) — HEIGHT FIRST. Passing (width, height) here silently
        // transposes the init image and the sampler then dies on a latent shape
        // mismatch; it only shows up when the image does not already match the
        // requested geometry.
        hwc = lanczos_resize_u8(hwc, geo.height, geo.width);

    // The TAE works in [0,1], NOT [-1,1] — see ltx_tae.hpp. Feeding [-1,1] here
    // does not fail, it just encodes a washed-out frame.
    auto img = hwc.permute({2, 0, 1}).to(torch::kFloat32).div_(255.0f);      // [3,H,W]

    auto& tae = load_tae();
    // [1,T,3,H,W]: encode() repeat-pads T up to a multiple of 8, so one frame in
    // gives exactly one latent frame out.
    auto x = img.unsqueeze(0).unsqueeze(0).to(device_).to(dtype_);
    auto lat = tae->encode(x);                                               // [1,1,128,lh,lw]
    return lat.narrow(1, 0, 1).contiguous();
}

torch::Tensor LtxPipeline::stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                                            const torch::Tensor& ctx,
                                            const torch::Tensor& cond) {
    torch::NoGradGuard ng;
    auto& dit = load_dit(req);

    int64_t seed = req.seed;
    if (seed == -1) seed = static_cast<int64_t>(std::random_device{}()) & 0x7fffffff;
    auto gen = at::cuda::detail::createCUDAGenerator(device_.index());
    gen.set_current_seed(static_cast<uint64_t>(seed));

    auto x5 = torch::randn({1, geo.lt, LtxVideoVAEImpl::kLatentChannels, geo.lh, geo.lw}, gen,
                           torch::TensorOptions().device(device_).dtype(torch::kFloat32));
    auto tok = ltx_patchify(x5.to(dtype_));
    auto x = tok.tokens.to(torch::kFloat32);

    const auto sigmas = ltx_sigmas(req.steps, geo.tokens());
    auto c = ctx.to(device_).to(dtype_);

    // I2V: the conditioning frame is latent frame 0, and token order is t-major,
    // so it occupies the FIRST lh*lw tokens. Those tokens are held at the clean
    // value across every step — the same "frame 0 overwritten every step at
    // timestep 0" trick WanPipeline uses, and for the same reason: this is a T2V
    // architecture (in_channels == out_channels == 128), so there is no channel
    // concat to feed conditioning through.
    const int64_t n0 = geo.lh * geo.lw;
    torch::Tensor cond_tok;
    if (cond.defined() && cond.numel() > 0) {
        cond_tok = cond.to(device_).to(torch::kFloat32)
                       .permute({0, 1, 3, 4, 2})              // [1,1,lh,lw,128]
                       .reshape({1, n0, LtxVideoVAEImpl::kLatentChannels});
        x.narrow(1, 0, n0).copy_(cond_tok);
    }

    for (int i = 0; i < req.steps; ++i) {
        auto v = dit->forward(x.to(dtype_), c, sigmas[static_cast<std::size_t>(i)],
                              tok.pos, static_cast<double>(geo.fps),
                              cond_tok.defined() ? n0 : 0).to(torch::kFloat32);
        x = x + v * (sigmas[static_cast<std::size_t>(i) + 1] -
                     sigmas[static_cast<std::size_t>(i)]);
        if (cond_tok.defined()) x.narrow(1, 0, n0).copy_(cond_tok);
    }
    return ltx_unpatchify(x.to(dtype_), geo.lt, geo.lh, geo.lw);
}

torch::Tensor LtxPipeline::stage_vae_decode(const GenerateParams&, const Geometry&,
                                            const torch::Tensor& latent) {
    torch::NoGradGuard ng;
    auto px = load_tae()->decode(latent.to(device_));    // [1, 8T-7, 3, H, W] in [0,1]
    return px.squeeze(0).clamp(0.0f, 1.0f).contiguous();
}

std::vector<std::uint8_t> LtxPipeline::stage_encode_video(const Geometry& geo,
                                                          const torch::Tensor& clip) {
    VideoEncodeParams vp;
    vp.width   = geo.width;
    vp.height  = geo.height;
    vp.fps_num = geo.fps;
    vp.cq      = 23;
    VideoEncoderSession enc(vp, device_.index());
    enc.submit(clip.to(device_));
    return enc.finish();
}

}  // namespace foxburrow
