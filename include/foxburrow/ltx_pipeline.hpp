#pragma once

// LTX 2.3 video pipeline — geometry, sigma schedule and token patchify.
//
// Reference: comfy_extras/nodes_lt.py (LTXVScheduler) and
// comfy/ldm/lightricks/symmetric_patchifier.py.
//
// GEOMETRY. The TAE is 32x spatial and 8x temporal, so width and height must be
// /32 and the frame count must satisfy F = 8*N - 7 for an integer N of latent
// frames (the decoder discards a 7-frame temporal warm-up). Those two rules are
// not interchangeable with Wan's /32-and-4n+1: same spatial divisor, different
// temporal structure.
//
// The DiT consumes a FLAT token sequence, not a 5D latent: the [B,T,128,h,w]
// latent is flattened to [B, T*h*w, 128] and each token carries its (t,h,w)
// position for the 3D rotary. LTX's patch size is 1 in every axis, so patchify is
// a reshape rather than a fold — the 4x pixel patching already happened inside
// the TAE.

#include "foxburrow/gemma3_tokenizer.hpp"
#include "foxburrow/job_params.hpp"
#include "foxburrow/ltx_dit.hpp"
#include "foxburrow/ltx_tae.hpp"
#include "foxburrow/ltx_upsampler.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/ltx_text.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/vram_ledger.hpp"
#include "foxburrow/pipeline.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <vector>

namespace foxburrow {

// Snap to what the TAE can represent: dims /32, frames to the nearest 8N-7.
// Resolved paths of the four LTX weight files, so the dispatcher can pull them
// through the shared checkpoint cache instead of each being opened per job.
std::filesystem::path ltx_gemma_path();
std::filesystem::path ltx_proj_path();
std::filesystem::path ltx_vae_path();
std::filesystem::path ltx_dit_path();

// Resident bytes the INSTALLED Gemma build will occupy ON `device`. The NVFP4
// file stays packed at 4 bits only where there are fp4 tensor cores (Blackwell,
// sm_100/sm_120); on Ada it is dequantised to BF16 at load, which is a different
// order of magnitude. Admission has to see the device-specific figure or it will
// happily place the text encoder on a card that cannot hold it.
std::size_t ltx_gemma_resident_bytes(torch::Device device);

// MEASURED resident working set for the whole LTX family, summed from the
// INSTALLED files' real tensor shapes. Memoised per arch. Returns 0 when the
// files are not available, so callers fall back to the vram_coeff constants
// rather than declaring a zero-footprint family. See the definition for why a
// constant cannot be trusted here (NVFP4 packing + the per-arch dequant fork).
std::size_t ltx_measured_keep_bytes(bool fp4_cores);

void ltx_snap_geometry(int& width, int& height, int& frames);

// Snap a requested frame size to the nearest LTX-native shape by aspect. LTX
// is trained at a specific frame size and loses coherence at arbitrary ones.
void ltx_native_geometry(int& width, int& height);

// comfy.utils.common_upscale(..., "bilinear", "center"): centre-CROP to the
// target aspect, then bilinear-resize to exactly (out_h, out_w).
//
// This is what the working reference workflow does to the guide frame, via
// LTXVImgToVideoConditionOnly.encode_image. It is deliberately NOT a letterbox:
// bars are content the model has to reconcile against a first frame that has
// them and generated frames that do not.
torch::Tensor ltx_center_crop_resize(const torch::Tensor& src, int64_t out_h, int64_t out_w);


// Latent frame count for a pixel frame count (inverse of F = 8N-7).
int64_t ltx_latent_frames(int frames);

// LTXVScheduler's sigma ladder, resolution-aware.
//
//   sigmas = linspace(1, 0, steps+1)
//   shift  = tokens * (max_shift - base_shift)/(4096-1024) + base_shift - mm*1024
//   sigmas = exp(shift) / (exp(shift) + (1/sigmas - 1))     [power = 1]
//   optionally stretched so the last non-zero value lands on `terminal`
//
// The shift is a function of TOKEN COUNT, so the schedule genuinely differs
// between 480p and 720p — reusing one resolution's ladder at another is a real
// quality change, not a rounding detail.
// Ancestral Euler step for CONST (flow-matching) sigmas, matching
// k_diffusion's sample_euler_ancestral_cfg_pp, which is what the official
// blueprint's base pass uses.
//
// For CONST, half-logSNR is -logit(sigma), so alpha = 1 - sigma. At cfg 1.0 the
// CFG++ term collapses (uncond == cond) and with eta=0 the whole thing reduces
// algebraically to x + v*(s_next - s) — plain Euler. With eta=1 it does NOT:
// it takes a shorter deterministic step and adds noise back, which is where the
// base pass gets its detail.
struct LtxAncestral { double sigma_down, sigma_up, alpha_t, alpha_s; };
LtxAncestral ltx_ancestral_step(double sigma, double sigma_next, double eta);

// The published 8-step ladder for the distilled checkpoint (base pass).
const std::vector<double>& ltx_distilled_sigmas();

// The blueprint's SECOND pass, run after the x2 latent upsample. Three steps,
// starting at 0.85 — it is a refinement, not a re-generation.
const std::vector<double>& ltx_refine_sigmas();

// manual_8step_ladder: when true (the historical default) an 8-step job returns
// the fixed ManualSigmas ladder the base distilled-1.1 checkpoint was trained on.
// Set false to fall through to the LTXVScheduler formula even at 8 steps — the
// schedule Sulphur's published workflow specifies. Selected per-job from
// GenerateParams::scheduler, so it is a DB setting flip, not a rebuild.
std::vector<double> ltx_sigmas(int steps, int64_t tokens,
                               double base_shift = 0.95, double max_shift = 2.05,
                               bool stretch = true, double terminal = 0.1,
                               bool manual_8step_ladder = true);

// True when the scheduler string selects the LTXVScheduler formula ("ltxv" /
// "ltxvscheduler", case-insensitive). Anything else — including the empty
// string and the SDXL default "karras" — keeps the distilled manual ladder.
bool ltx_scheduler_is_ltxv(const std::string& scheduler);

// [B,T,C,h,w] latent -> [B, T*h*w, C] tokens, plus a [3, L] (t,h,w) position grid.
struct LtxTokens {
    torch::Tensor tokens;   // [B, L, C]
    torch::Tensor pos;      // [3, L] float positions for RoPE
};
LtxTokens ltx_patchify(const torch::Tensor& latent);

// Inverse: [B, L, C] -> [B,T,C,h,w].
torch::Tensor ltx_unpatchify(const torch::Tensor& tokens, int64_t T, int64_t h, int64_t w);

// Directory holding the four LTX files ([dirs].ltx). Set once from main().
void set_ltx_dir(const std::filesystem::path& p);
std::filesystem::path ltx_dir();

// [ltx] cuda_graph — capture+replay the resident DiT step. Set once at startup
// from the INI; read by LtxDiTImpl::forward_av_graphed. Default off.
void ltx_set_cuda_graph(bool on);
bool ltx_cuda_graph_enabled();

// Per-CARD: may the LTX video decode tile, or must it evict until an untiled
// decode fits? [GPU-...] ltx_tiled_decode, defaulting to [defaults]. Set at
// startup; default false (evict rather than tile — tiling costs real quality
// because the decoder's convs zero-pad at every tile border).
void ltx_set_tiled_decode_allowed(int cuda_index, bool allowed);
bool ltx_tiled_decode_allowed(int cuda_index);

// ---------------------------------------------------------------------------
// LtxPipeline — the staged (production) LTX-2.3 path.
//
// Component residency is the whole reason this decomposes. On a 16 GiB card the
// three heavy pieces CANNOT co-exist:
//
//   Gemma 3 12B text encoder     10.9 GiB
//   video_embeddings_connector    1.9 GiB
//   DiT                          13.5 GiB (peaks 15.3 at 720p)
//   TAE                           0.1 GiB
//
// So each stage names its OWN component as its ModelRef and the VRAM ledger
// evicts between them, exactly as the Wan family does. Running this as one
// atomic job would need ~26 GiB.
//
// The connector is its own stage rather than a tail of the text encode: it is a
// different 1.9 GiB component, it is timestep-independent (so it runs once), and
// splitting it lets the ledger drop Gemma before the DiT loads.
class LtxPipeline : public Pipeline {
public:
    LtxPipeline(torch::Device device, c10::ScalarType inference_dtype);
    ~LtxPipeline() override;

    ModelFamily family() const override { return ModelFamily::LTX; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;
    // LTX produces an MP4, not a GeneratedImage — same as Wan. GenerateJob::
    // decomposes() returns true for LTX and every path goes through the DAG.
    GeneratedImage generate(const GenerateParams& req) override;

    torch::Device   device()          const { return device_; }
    c10::ScalarType inference_dtype() const { return dtype_; }

    // Legal geometry, derived once and re-derived identically (it is pure) by
    // every stage and every cost formula, so the admission gate and the run can
    // never disagree about size.
    struct Geometry {
        int     width = 0, height = 0, frames = 0;
        int64_t lt = 0, lh = 0, lw = 0;    // latent [1,lt,128,lh,lw]
        int     fps = 25;
        int64_t tokens() const { return lt * lh * lw; }
        // The blueprint samples at HALF resolution and upsamples the latent x2.
        int64_t blh = 0, blw = 0;             // base-pass latent dims
        int64_t base_tokens() const { return lt * blh * blw; }
    };
    static Geometry geometry_for(const GenerateParams& req);

    // ──────────────────────── stage entry points ────────────────────────
    torch::Tensor stage_text_encode(const GenerateParams& req);   // -> [1,T,4096]
    torch::Tensor stage_connect(const GenerateParams& req,
                                const torch::Tensor& ctx);        // -> [1,T,4096]
    // I2V ONLY. TAE-encodes req.init_image into the single clean conditioning
    // latent frame [1,1,128,lh,lw]. An INDEPENDENT DAG root — it reads the
    // request's image, not the text context, so it runs in parallel with the
    // text encode and on a TAE-warm card rather than the Gemma-warm one.
    torch::Tensor stage_image_encode(const GenerateParams& req, const Geometry& geo);

    // Guide strength for I2V. The blueprint's base pass uses 0.7: the guide
    // frames get denoise_mask = 1 - strength, so their timestep is
    // 0.3 * sigma rather than 0, and the latent is BLENDED rather than pinned.
    // Pinning at 1.0 preserves the input frame exactly but gives the model no
    // freedom to reinterpret it, which reads as the subject twisting.
    // Guidance rescale, LTX_2_3_HQ_PARAMS.video_guider_params.rescale_scale in
    // Lightricks' own ltx-pipelines constants. Applied after CFG:
    //   factor = rescale*(cond.std()/pred.std()) + (1-rescale)
    static constexpr double kGuideRescale = 0.45;

    // ResizeImageMaskNode long-edge target from the working workflow.
    static constexpr int64_t kGuideLongEdge = 1536;

    static constexpr double kGuideStrength = 0.7;

    // `cond` is the [1,1,128,lh,lw] conditioning frame, or undefined for T2V.
    torch::Tensor stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                                   const torch::Tensor& ctx,
                                   const torch::Tensor& cond = {});   // -> latent
    torch::Tensor stage_vae_decode(const GenerateParams& req, const Geometry& geo,
                                   const torch::Tensor& latent);  // -> [t,3,H,W] in [0,1]
    std::vector<std::uint8_t> stage_encode_video(const GenerateParams& req,
                                                 const Geometry& geo,
                                                 const torch::Tensor& clip);

    // Component load/unload, each independently evictable.
    LtxTextEncoder& load_text();  void unload_text();  bool text_loaded()  const;
    LtxConnector&   load_conn();  void unload_conn();  bool conn_loaded()  const;
    LtxConnector&   load_audio_conn();
    LtxDiT&         load_dit(const GenerateParams& req);
    void unload_dit();  bool dit_loaded() const;
    // activation_bytes: the stage's own working set, reserved alongside the
    // weights so the ledger evicts for the whole requirement up front rather
    // than leaving the decode to discover a full card afterwards.
    LtxVideoVAE&    load_tae(std::size_t activation_bytes = 0);
    void unload_tae();   bool tae_loaded()   const;
    LtxLatentUpsampler& load_ups(); void unload_ups();  bool ups_loaded()   const;

    // Return freed blocks to the driver, not just to the caching allocator.
    void release_free_vram();

private:
    torch::Device   device_;
    c10::ScalarType dtype_;
    Bundle          bundle_;

    LtxTextEncoder text_{nullptr};
    LtxConnector   conn_{nullptr};
    LtxDiT         dit_{nullptr};
    LtxVideoVAE    tae_{nullptr};
    LtxLatentUpsampler ups_{nullptr};
    // The DiT is mutated by the at-output LoRA stack, so a LoRA'd DiT is a
    // DISTINCT residency identity — see the Wan decomposer's dit_label note.
    std::string    dit_lora_key_;
    // Mutation guard for the SHARED per-card DiT copy. Its forward streams
    // blocks in place, so it is exclusive-only — there is no read-only path to
    // share, unlike the at-output LoRA case. Held from load_dit() to the end of
    // sampling; reset in unload_dit() so a later load of a different payload
    // cannot lock the copy this pipeline no longer holds.
    std::shared_ptr<std::shared_mutex> dit_mu_;

    // One line per stage boundary: mean/std/min/max + non-finite count, with the
    // lane and ledger token. Corruption is never subtle at this level, so the
    // FIRST bad line names the stage that broke — which is the diagnostic every
    // hunt so far has had to do without, inferring from stage durations instead.
    // `sharing` = concurrent holders of the shared module this stage ran
    // against (SharedModuleGuard::concurrent()); <0 omits the field.
    void fingerprint(const char* stage, const torch::Tensor& t,
                     ledger::Token tok = ledger::kInvalidToken,
                     int sharing = -1) const;

    // A MUTEX ALONE DOES NOT SERIALISE THE GPU.
    //
    // The guards below stop two lanes ENQUEUEING against one shared module at
    // the same time. They do not stop the resulting KERNELS from overlapping:
    // lane A takes the lock, enqueues its forward on stream A, releases the lock
    // and returns while those kernels are still running; lane B then enqueues on
    // stream B and the two execute concurrently on one module.
    //
    // That is harmless for a pure-read forward and silent corruption for
    // anything that writes module-owned tensors — and "does this forward write
    // module state" is not a property any caller can check, nor one that stays
    // true as the model code changes. So make the lock mean what it looks like
    // it means: close the stream before handing the module to the next lane.
    //
    // Ordering is done with an EVENT, not cudaStreamSynchronize: the next holder
    // makes its stream wait on the previous holder's completion, so the GPU stays
    // busy and only the host-side handoff is ordered. A blocking sync here would
    // stall the whole lane on every shared-component stage.
    struct SharedModuleGuard {
        // Exclusive = one holder, for forwards that MUTATE the module (block
        // streaming, CUDA-graph capture) and for the load/restore that writes
        // its weights. Shared = many concurrent holders, for forwards that only
        // READ the weights.
        //
        // The distinction exists because gating the guard off entirely for
        // stateless forwards -- which is what "the DiT forward is pure now, it
        // needs no lock" concluded -- threw away the CUDA event fence along with
        // the mutual exclusion, and the fence is needed by BOTH modes.
        //
        // Lanes draw distinct streams (lane.cpp: getStreamFromPool) and every
        // stage runs under CUDAStreamGuard(lane_.stream()) (gpu_runner.cpp). So
        // lane 0 restoring a shared component enqueues its H2D on lane 0's
        // stream while lane 1 reads those same weights on lane 1's stream, with
        // nothing ordering the read behind the write. ltx_record_module_stream
        // does NOT close this: recordStream keeps the allocator from REUSING
        // freed storage early, it does not make one stream wait for another.
        //
        // The result is a torn read of partially-copied weights: finite, roughly
        // the right magnitude, and completely wrong -- which is why the stage
        // fingerprints stayed in-band while the video came out corrupt.
        enum class Mode { Exclusive, Shared };
        SharedModuleGuard() = default;
        SharedModuleGuard(const std::shared_ptr<std::shared_mutex>& mu,
                          torch::Device dev, Mode mode = Mode::Exclusive);
        ~SharedModuleGuard();
        SharedModuleGuard(SharedModuleGuard&&) = delete;
        SharedModuleGuard& operator=(SharedModuleGuard&&) = delete;
        // How many holders this module had at the moment WE acquired it,
        // ourselves included. 1 means we had it to ourselves.
        //
        // Worth carrying because reconstructing it after the fact is the
        // expensive part of every cross-lane investigation: proving the
        // corruption tracked concurrency meant pairing each fingerprint with a
        // "done in Nms" line, subtracting to get a start time, and sweeping for
        // overlaps. Emitting it on the fingerprint turns that into a grep.
        [[nodiscard]] int concurrent() const noexcept { return observed_; }
    private:
        std::unique_lock<std::shared_mutex> wlk_;
        std::shared_lock<std::shared_mutex> rlk_;
        torch::Device dev_{torch::kCPU};
        void* key_     = nullptr; // the guarded mutex, identifying the module
        bool  armed_   = false;
        Mode  mode_    = Mode::Exclusive;
        int   observed_ = 0;      // holders at acquisition, us included
    };

    // SHARED-COPY GUARDS for the components that are NOT block-streamed.
    //
    // ResidencySlot gives per-lane copies only to models reporting streamed(),
    // which for LTX is the DiT alone. The TAE, both connectors and Gemma
    // therefore collapse to slot 0 and ONE module serves every lane of the card
    // -- and their forwards are not pure reads (the LTX VAE is timestep
    // conditioned; the encoders carry per-call state on the module).
    //
    // Measured, prod jobs 30890498/30890519: job A's VAE_DECODE ran 01:52:34.971
    // for 9310 ms while job B's VAE_ENCODE ran 01:52:35.937 for 8354 ms -- eight
    // seconds of overlap on one TAE. Every stage in both jobs shows a real
    // duration (nothing ran against freed storage, unlike 30890266), and the
    // video was still corrupt.
    //
    // Held EXCLUSIVELY across the forward. These are short stages next to
    // dit_sample, so serialising them costs little; sharing them costs
    // correctness.
    std::shared_ptr<std::shared_mutex> tae_mu_;
    std::shared_ptr<std::shared_mutex> conn_mu_;
    std::shared_ptr<std::shared_mutex> aconn_mu_;
    std::shared_ptr<std::shared_mutex> text_mu_;
    // Registry tokens: what makes this residency VISIBLE to the ledger, so it
    // can be evicted for another family and counted against admission.
    ledger::Token text_token_ = ledger::kInvalidToken;
    ledger::Token conn_token_ = ledger::kInvalidToken;
    LtxConnector        aconn_{nullptr};
    ledger::Token aconn_token_ = ledger::kInvalidToken;
    ledger::Token dit_token_  = ledger::kInvalidToken;
    ledger::Token tae_token_  = ledger::kInvalidToken;
    ledger::Token ups_token_  = ledger::kInvalidToken;
};

}  // namespace foxburrow
