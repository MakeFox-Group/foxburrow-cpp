#pragma once

// MiniMax-H3 fl2va — first/last-frame-to-video-and-audio.
//
// The engine that makes H3 different from every other family here: video and
// audio are denoised JOINTLY, in one packed token stream, by one model. There is
// no separate audio model and no post-hoc soundtrack; lip sync and sound effects
// land on the right frame because attention crosses the two modalities at every
// layer.
//
// GEOMETRY. Canvas dims are multiples of 32 and the VAE is 16x spatial, so the
// latent grid is dim/16 and the DiT's 2x2 patching halves it again. Frames snap
// to the model's 17k+5 grid at 24 fps, and the latent frame count is NOT
// frames/4: the VAE is causal, so it is 2 for a 5-frame clip and 5 per 17-frame
// block after that. Audio runs on its own clock — 40 latent frames per second,
// stereo, so audio_t = round(frames/24 * 40) and the two streams meet only
// through the shared schedule.
//
// COMPONENT RESIDENCY is why this decomposes into stages. The four pieces do not
// co-exist comfortably even on 32 GiB:
//
//   Qwen3-VL-32B text encoder   packed ~15.7 GiB (streams; ~4 GiB resident)
//   DiT                         packed ~11.9 GiB
//   video VAE                   ~5.2 GiB, and its decode activations dwarf it
//   audio VAE                   ~0.6 GiB
//
// so each stage names its OWN component as its ModelRef and the VRAM ledger
// evicts between them, exactly as LTX and Wan do.
//
// THE DAG. Audio and video decode are INDEPENDENT of each other — they consume
// different halves of the sampler's output and different models — so they are
// siblings, not a chain. On a multi-lane card that is real parallelism; on one
// lane it costs nothing.
//
//   h3_text_encode ─┐
//   h3_image_encode ┴─> h3_dit_sample ─┬─> h3_vae_decode ──┐
//                                      └─> h3_audio_decode ┴─> h3_encode_video
//
// h3_image_encode is fl2va-only and an INDEPENDENT root: it reads the request's
// keyframes, not the text, so it runs in parallel with the 32B text encode and
// happily on a different card (the video VAE is 5 GiB against the encoder's 16).

#include "foxburrow/residency.hpp"
#include "foxburrow/job_params.hpp"
#include "foxburrow/minimax_h3_audio_vae.hpp"
#include "foxburrow/minimax_h3_dit.hpp"
#include "foxburrow/minimax_h3_text.hpp"
#include "foxburrow/minimax_h3_vae.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/shared_module_guard.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace foxburrow {

// [dirs].h3 — the directory holding all four weight files plus the tokenizer.
void set_h3_dir(const std::filesystem::path& p);
std::filesystem::path h3_dir();
std::filesystem::path h3_adaln_curve_grid_path();
std::filesystem::path h3_text_dir();
std::filesystem::path h3_text_path();
std::filesystem::path h3_video_vae_path();
std::filesystem::path h3_audio_vae_path();
std::filesystem::path h3_tokenizer_path();

struct H3TextEmbeddingSnapshot {
    torch::Tensor states;
    torch::Tensor tags;
};

struct PreparedH3Inputs {
    std::shared_ptr<const PreparedH3Text> text;
    // An attempt owns the exact cache contents priced by its resource plan.
    // Removing the LRU entry cannot turn an admitted hit into an encoder load.
    std::optional<H3TextEmbeddingSnapshot> cached_text;
    std::vector<torch::Tensor> keyframes;
    // ref2va reference pictures, [1, 3, h, w] in [-1, 1], each at its own size,
    // and the condition noise of each ([rows, patch_dim]).
    std::vector<torch::Tensor> references;
    std::vector<torch::Tensor> reference_noise;
    MinimaxH3Pack pack;
    torch::Tensor video_noise, audio_noise, condition_noise;
    std::vector<double> sigmas;
    // TWO-PASS. When set, everything above describes the FIRST pass, at half
    // the request's width and height, and this holds the second: the pack,
    // keyframes and references at the full size, the noise mixed into the
    // upscaled latent (video_noise; the sound is kept, so it has none), and
    // the few sigmas that finish it. Its text is the first pass's.
    std::shared_ptr<const PreparedH3Inputs> refine;
};
// The sigmas of the second pass: `steps` steps from `start` to 0, spaced as
// the model's own schedule is (evenly in its unshifted time).
std::vector<double> h3_refine_sigmas(int steps, double start, double shift);
std::shared_ptr<const PreparedH3Inputs> prepare_h3_inputs(
    const GenerateParams& req, const Pipeline::Bundle& bundle);

c10::ScalarType h3_prepared_tensor_dtype(std::string_view key, c10::ScalarType stored,
    ModelSubkind component, c10::ScalarType inference);
Weights h3_prepared_host_weights(const ModelSource& source, ModelSubkind component,
                                c10::ScalarType inference);
using H3VelocityFn = std::function<std::pair<torch::Tensor, torch::Tensor>(
    const torch::Tensor&, const torch::Tensor&, double, int)>;
// The integrator H3 runs for a request (plan DESIGN 9.2 E8): Euler, ErSde, Lcm or ResMultistep as named, else
// ResMultistep -- for an unnamed request (the default ComfyUI's templates and the NVFP4 release specify) and, as
// it always has, for any other word (stage_dit_sample warns; the bot names the integrator: VideoSamplerH3).
Sampler h3_sampler(const GenerateParams& req);
// Whether the request asks for H3's beta ladder (Beta, or beta57, which the old "starts with beta" test read
// as beta) rather than its simple one.
bool h3_beta_schedule(const GenerateParams& req);
// noise_seed seeds the noise a stochastic sampler (er_sde, lcm) adds between
// steps, drawn on the CPU as the job's other noise is, so a seed reproduces the
// clip on any card. audio_kept: the audio is a kept sound (the second pass),
// handed to the velocity as it is and returned unchanged.
std::pair<torch::Tensor, torch::Tensor> h3_integrate_latents(
    torch::Tensor video, torch::Tensor audio, const std::vector<double>& sigmas,
    Sampler sampler, double audio_scale, std::int64_t noise_seed, bool audio_kept,
    const H3VelocityFn& velocity);

// A seed offset by k for one of a job's noise streams, wrapping rather than
// overflowing (seed + k on a signed seed near its maximum is undefined).
inline std::int64_t h3_seed_plus(std::int64_t seed, std::uint64_t k) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(seed) + k);
}
ComponentPayloadHash h3_component_payload(const PreparedGenerateHost& prepared,
    ModelSubkind component, bool streamed = false, int depth = 0);

class MinimaxH3Pipeline : public Pipeline {
public:
    MinimaxH3Pipeline(torch::Device device, c10::ScalarType inference_dtype);
    ~MinimaxH3Pipeline() override;

    ModelFamily family() const override { return ModelFamily::MinimaxH3; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;
    // Produces an MP4, not a GeneratedImage — every path goes through the DAG.

    torch::Device   device()          const { return device_; }
    c10::ScalarType inference_dtype() const { return dtype_; }

    // Legal geometry, derived once and re-derived identically (it is pure) by
    // every stage and every cost formula, so admission and the run can never
    // disagree about size.
    struct Geometry {
        int width = 0, height = 0, frames = 0;
        int output_frames = 0;
        // The size of the video handed back: the sampled canvas, or the
        // requested size centred inside it when the model cannot sample that
        // size exactly (1280x720 is sampled at 1280x736 and cropped).
        int out_width = 0, out_height = 0;
        int64_t lat_t = 0, lat_h = 0, lat_w = 0;   // video latent [1,24,lat_t,lat_h,lat_w]
        int64_t audio_t = 0;                       // audio latent [1,32,2,audio_t]
        int fps = 24;
        // DiT rows after 2x2 patching, which is what attention actually costs.
        int64_t video_tokens() const { return lat_t * (lat_h / 2) * (lat_w / 2); }
        int64_t frame_rows()   const { return (lat_h / 2) * (lat_w / 2); }
    };
    // The geometry of the video the request gets (what is decoded and encoded).
    static Geometry geometry_for(const GenerateParams& req);
    // Whether the request is sampled in two passes: it asks for two, or it
    // leaves the choice open and its size is above what one pass is allowed
    // (kSinglePassPixels). A request for one pass above that is scaled down.
    static bool two_pass_for(const GenerateParams& req);
    // The geometry the first pass samples at: half the width and height for a
    // two-pass request, geometry_for otherwise.
    static Geometry base_geometry_for(const GenerateParams& req);

    // The largest canvas one pass samples, and the largest two passes finish.
    static constexpr double kSinglePassPixels = 768.0 * 1344.0;
    static constexpr double kTwoPassPixels    = 1088.0 * 1920.0;
    // Snap a request to the model's canvas rules: the area cap of its mode,
    // both axes to a multiple of 32 (64 for two passes, so that half of each
    // is still a multiple of 32).
    static void snap_canvas(int& width, int& height, bool two_pass = false);
    // Snap up to the 17k+5 frame grid (minimum 5).
    static int  snap_frames(int frames);
    // Latent frame count for a pixel frame count. NOT frames/4 — see the header.
    static int64_t latent_frames(int frames);

    // ──────────────────────── stage entry points ────────────────────────
    struct TextOut { torch::Tensor states, tags; };
    TextOut stage_text_encode(const GenerateParams& req);

    // fl2va only. VAE-encodes the keyframes and patchifies them into the DiT's
    // conditioning rows, returning them already concatenated in presentation
    // order. Returns an undefined tensor for t2va.
    torch::Tensor stage_image_encode(const GenerateParams& req, const Geometry& geo);

    struct SampleOut { torch::Tensor video, audio; };
    // The pre-sample release set — text encoder, both VAEs, the other video
    // engine's warm DiT — plus a full fence settle, hoisted out of
    // stage_dit_sample so the STAGE DECOMPOSER can run it BEFORE the
    // framework's reserve_stage_run. Run after, the ~25.9 GiB just-used text
    // encoder was still a RESIDENT tenant at the dit_sample reserve, the
    // backstop hot-veto spared it (idle 0.3 s < 5 s), and the torch gate read
    // the job's OWN encoder as an unreachable shortfall — second torch in
    // 27 s, TORCH COOLDOWN, job bounced (glucose 04:27:01, 0f0d005), while
    // the release that would have freed it ran 5 ms later. Idempotent: the
    // second call inside stage_dit_sample unloads nothing and settles 0.

    void release_for_dit_sample();
    // The request's steps from noise: the whole of a one-pass request, the
    // first pass (at half the width and height) of a two-pass one. `geo` is
    // the video the request gets either way; `cond_rows` are the image stage's.
    SampleOut stage_dit_sample(const GenerateParams& req, const Geometry& geo,
                               const torch::Tensor& text_states,
                               const torch::Tensor& text_tags,
                               const torch::Tensor& cond_rows);
    // The second pass of a two-pass request, its own stage (h3_dit_refine):
    // the first pass's clean video latent is doubled by the learned upscaler,
    // noise is mixed back in, and the same DiT finishes it at `geo`. The
    // first pass's sound is returned as it came.
    SampleOut stage_dit_refine(const GenerateParams& req, const Geometry& geo,
                               const torch::Tensor& text_states,
                               const torch::Tensor& cond_rows,
                               const torch::Tensor& base_video,
                               const torch::Tensor& base_audio);

    // -> [T, 3, H, W] in [0, 1]
    torch::Tensor stage_vae_decode(const GenerateParams& req, const Geometry& geo,
                                   const torch::Tensor& latent);
    // -> [2, L] fp32 at 32 kHz
    torch::Tensor stage_audio_decode(const GenerateParams& req, const Geometry& geo,
                                     const torch::Tensor& latent);
    std::vector<std::uint8_t> stage_encode_video(const GenerateParams& req,
                                                 const Geometry& geo,
                                                 const torch::Tensor& clip,
                                                 const torch::Tensor& waveform);

    // Component load/unload, each independently evictable.
    MinimaxH3TextEncoder& load_text(const PreparedGenerateHost& prepared);   void unload_text();
    // Handle only — the store keeps the module warm; this stops THIS pipeline
    // being the live holder whose refcount makes every eviction DECLINE.
    // Called at the END of the stage that used it, on the lane that holds it:
    // H3 stages hop lanes, so the DiT lane's unload_text() cannot reach a
    // handle a DIFFERENT lane's pipeline still holds (measured: 14.7 GiB of
    // Qwen3VL alive through the DiT because the text lane kept its handle).
    void release_text() { text_token_ = kNoTenant; text_ = MinimaxH3TextEncoder{nullptr}; }
    // `req` only for its LoRA stack: the DiT is shared and cached, so a job whose
    // stack differs from the resident copy's must get a rebuilt module rather
    // than one carrying someone else's deltas.
    MinimaxH3DiT&         load_dit(const GenerateParams& req);
    void unload_dit();
    // Handle+token only — the store keeps the DiT resident and warm
    // (resident-unless-won't-fit). Safe because the applied-LoRA record
    // lives on the copy (dit_sig_), not on this pipeline. See release_vvae.
    void release_dit();
    MinimaxH3VideoVAE&    load_vvae(std::size_t activation_bytes = 0);
    void unload_vvae();
    MinimaxH3AudioVAE&    load_avae();   void unload_avae();

    // RELEASE THIS PIPELINE'S REFERENCE ONLY -- do not drop the store entry.
    //
    // unload_vvae()/unload_avae() force the module out of the content-addressed
    // store, which costs a reload on the next job whether or not the room was
    // needed. These instead just let go: the cache still owns the module, so it
    // stays resident and is still a HIT next time, but the eviction ladder can
    // now reclaim it IF a stage actually needs the space. Without this the
    // ladder picks the VAEs as victims, frees nothing, and reports the card
    // full -- the ComponentModuleCache unload hook declines while any other
    // holder references the module (use_count > 1), and these handles are
    // exactly such holders. Same fix as AnimaPipeline::unload_vae/unload_qwen.
    void release_vvae();
    void release_avae();

private:
    SampleOut sample_pass(const GenerateParams& req, const Geometry& geo,
                          const torch::Tensor& text_states, const torch::Tensor& cond_rows,
                          bool refining, const torch::Tensor& base_video,
                          const torch::Tensor& base_audio);

    torch::Device   device_;
    c10::ScalarType dtype_;
    Bundle          bundle_;

    MinimaxH3TextEncoder text_{nullptr};
    MinimaxH3DiT         dit_{nullptr};
    MinimaxH3VideoVAE    vvae_{nullptr};
    MinimaxH3AudioVAE    avae_{nullptr};

    // SHARED-COPY GUARDS. ResidencySlot gives per-lane copies only to models
    // reporting streamed(), which here is nothing — so all four components
    // collapse to slot 0 and ONE module serves every lane of the card. Their
    // forwards are not pure reads (the text encoder streams weights INTO its own
    // layers; the DiT's denoise writes module-owned scratch), so two lanes
    // enqueueing against one copy is silent corruption, not a race on nothing.
    //
    // Held EXCLUSIVELY across each forward, with a CUDA event fence rather than a
    // stream sync so the GPU stays busy and only the host-side handoff is
    // ordered. See shared_module_guard.hpp.
    std::shared_ptr<std::shared_mutex> text_mu_, dit_mu_, vvae_mu_, avae_mu_;

    // Payload of the resident text encoder, so unload_text() can drop the STORE
    // entry and not merely this pipeline's handle. See unload_text().
    // Payloads of the resident components, so unload_*() can drop the STORE
    // entry and not merely this pipeline's handle. On a card where no two H3
    // components co-fit, "keep it warm for reuse" is never the right call — the
    // next stage always needs the space.
    ComponentPayloadHash text_payload_{};
    ComponentPayloadHash dit_payload_{};
    // The SHARED copy's applied-LoRA signature (DeviceCopy::applied_lora_sig,
    // same contract as SDXL's LoraScope): the MASTER's record of what stack
    // its weights currently carry. A lane-local key here was wrong twice
    // over — two pipelines sharing one copy desynced (one silently ran
    // without its stack after the other cleared it), and releasing the
    // handle between jobs lost the knowledge while the master kept the
    // mutated weights (double-apply on re-acquire). The store's sig travels
    // with the copy, so neither can happen.
    std::shared_ptr<std::string> dit_sig_;
    ComponentPayloadHash vvae_payload_{};
    ComponentPayloadHash avae_payload_{};
    TenantId text_token_ = kNoTenant;
    TenantId dit_token_  = kNoTenant;
    // What load_dit() decided this job costs, so the denoise can tell whether it
    // is about to fill the card without recomputing the fit.
    std::size_t   dit_weight_bytes_     = 0;
    TenantId vvae_token_ = kNoTenant;
    TenantId avae_token_ = kNoTenant;
};

// The pack a text of `text_len` tokens (`text_tags`, or none for plain text) makes at `geo`: the request's
// keyframes, and its references' grids from the sized pictures (prepare_h3_inputs; the DiT plan's bucket).
MinimaxH3Pack h3_build_pack(const MinimaxH3Config& config, const GenerateParams& req,
    const MinimaxH3Pipeline::Geometry& geo, const torch::Tensor& text_tags, int64_t text_len,
    const std::vector<torch::Tensor>& references);
// The pixel frames the request's keyframes anchor (the first, the last), as the pack takes them.
std::vector<int64_t> h3_keyframe_frames(const GenerateParams& req, int64_t frames);

}  // namespace foxburrow
