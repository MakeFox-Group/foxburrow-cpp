// v2::Job — the new typed Job hierarchy.
//
// Lives in foxburrow::v2 namespace during migration so it coexists with
// the existing variant-based foxburrow::Job (job.hpp / job_store.hpp).
// When the old types are removed (in the consumer-migration commit),
// the v2 namespace is promoted back to foxburrow.
//
// Per ARCHITECTURE.md §1.5 + COMPONENTS.md §C. Atomic kinds (TagJob,
// CaptionJob, BgremoveJob, UpscaleJob) implement run(Gpu&) directly;
// composite GenerateJob implements decompose(ctx) to build a Stage DAG.
// The two paths share zero virtual methods between Job and Stage —
// they are deliberately separate hierarchies.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model.hpp"          // ModelRef + ResidencyToken

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {
class Dispatcher;
}

namespace foxburrow::v2 {

class Stage;
struct PipelineCtx;

// Set the global Dispatcher pointer that GenerateJob::run dispatches
// into. Called once from main.cpp after Dispatcher init. Nullable —
// when unset, GenerateJob::run throws.
void set_dispatcher_for_generate(foxburrow::Dispatcher* d);
foxburrow::Dispatcher* dispatcher_for_generate();

using JobId = std::string;

// Top-level kind. Atomic kinds map 1:1 to a concrete Job subclass;
// composite kinds (Generate) carry a family that maps to a Pipeline.
enum class JobKind : std::uint8_t {
    Unknown        = 0,
    Generate       = 10,    // composite (decompose to Stage DAG)
    Upscale        = 20,    // atomic
    Tag            = 21,    // atomic
    Bgremove       = 22,    // atomic
    Caption        = 23,    // atomic
};

std::string_view to_string(JobKind k);

// Coarse scheduling class — drives priority bias inside the scheduler
// (Tag gets a fast-lane bonus, Hires a separate admission cap, etc.).
enum class SchedulingClass : std::uint8_t {
    Generate      = 0,
    GenerateHires = 1,
    Upscale       = 2,
    Tag           = 3,
    Caption       = 4,
    Bgremove      = 5,
};

enum class JobState : std::uint8_t {
    Queued     = 0,
    Assigned   = 1,
    Running    = 2,
    Done       = 3,
    Failed     = 4,
    Cancelled  = 5,
};

struct JobResult {
    // Final delivery payload. Atomic jobs write here in run(); composite
    // jobs' FinalizeStage writes here. Empty until Done.
    std::vector<std::uint8_t> bytes;
    std::string               content_type;   // "image/png", "application/json"
};

struct JobTimings {
    std::chrono::steady_clock::time_point submitted_at{};
    std::chrono::steady_clock::time_point assigned_at{};
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point completed_at{};
};

class Job {
public:
    Job(JobId id, JobKind kind, SchedulingClass sc);
    virtual ~Job();

    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    // Identity
    const JobId&     id()           const { return id_; }
    JobKind          kind()         const { return kind_; }
    SchedulingClass  sched_class()  const { return sched_class_; }

    // The "primary model" the scheduler uses for routing / residency
    // scoring. Atomic jobs return their single model; composite jobs
    // return the family's hero model (e.g. SDXL UNet).
    virtual ModelRef primary_model() const = 0;

    // Cost (true value; for composite jobs derived from the DAG).
    virtual std::size_t expected_vram_cost(const Gpu& g) const = 0;

    // State (atomic atomic — observable from any thread).
    JobState         state()        const { return state_.load(std::memory_order_acquire); }
    void             set_state(JobState s);
    double           progress_pct() const { return progress_.load(std::memory_order_acquire); }
    void             set_progress(double pct);
    std::string      error_message() const;
    void             set_error(std::string msg);
    std::optional<int> pinned_gpu() const { return pinned_gpu_; }
    void             set_pinned_gpu(int gpu_index);
    const JobTimings& timings()      const { return timings_; }

    // Result accessor (for HTTP/WS handler to ship to the client).
    const JobResult& result()       const;
    void             set_result(JobResult r);

    // Decomposition: composite jobs override decomposes()→true and
    // implement decompose(); atomic jobs override and implement run().
    virtual bool decomposes() const = 0;
    virtual std::vector<std::shared_ptr<Stage>>
        decompose(const PipelineCtx& ctx);   // default: throw
    virtual void run(Gpu& g);                // default: throw

private:
    JobId             id_;
    JobKind           kind_;
    SchedulingClass   sched_class_;
    std::atomic<JobState> state_{JobState::Queued};
    std::atomic<double>   progress_{0.0};
    std::optional<int>    pinned_gpu_;
    JobTimings            timings_{};
    std::string           error_;
    JobResult             result_;
    mutable std::mutex    mu_;   // protects error_ + result_
};

// ============================================================================
// Atomic Job subclasses
// ============================================================================

class TagJob : public Job {
public:
    TagJob(JobId id, ModelRef tagger,
           std::vector<std::uint8_t> image_bytes,
           double threshold = 0.2, int top_k = 250);

    ModelRef primary_model() const override { return tagger_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return false; }
    void run(Gpu& g) override;

private:
    ModelRef tagger_;
    std::vector<std::uint8_t> image_;
    double threshold_;
    int    top_k_;
};

class CaptionJob : public Job {
public:
    CaptionJob(JobId id, ModelRef vlm,
               std::vector<std::uint8_t> image_bytes,
               std::string system_prompt = {},
               std::string user_prompt   = {},
               int max_new_tokens = 256,
               double temperature = 0.6,
               double top_p       = 0.9,
               std::uint64_t seed = 0);

    ModelRef primary_model() const override { return vlm_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return false; }
    void run(Gpu& g) override;

private:
    ModelRef vlm_;
    std::vector<std::uint8_t> image_;
    std::string system_prompt_, user_prompt_;
    int    max_new_tokens_;
    double temperature_, top_p_;
    std::uint64_t seed_;
};

class BgremoveJob : public Job {
public:
    BgremoveJob(JobId id, ModelRef bgrem,
                std::vector<std::uint8_t> image_bytes,
                std::string output_format = "rgba");

    ModelRef primary_model() const override { return bgrem_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return false; }
    void run(Gpu& g) override;

private:
    ModelRef bgrem_;
    std::vector<std::uint8_t> image_;
    std::string output_format_;
};

class UpscaleJob : public Job {
public:
    UpscaleJob(JobId id, ModelRef upscaler,
               std::vector<std::uint8_t> image_bytes,
               int tile_size_override = 0,
               int tile_pad = 8,
               int tile_batch_override = 0);

    ModelRef primary_model() const override { return upscaler_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return false; }
    void run(Gpu& g) override;

private:
    ModelRef upscaler_;
    std::vector<std::uint8_t> image_;
    int tile_size_override_, tile_pad_, tile_batch_override_;
};

// ============================================================================
// Composite Job (Generate)
// ============================================================================

// Request payload for a Generate job. Wraps the existing
// GenerateRequest fields without depending on the legacy pipeline
// header. The Pipeline reads this in decompose().
struct GenerateParams {
    std::string positive_prompt, negative_prompt;
    std::string model_label;     // checkpoint name
    int  width = 1024, height = 1024;
    int  steps = 20;
    double cfg = 7.0;
    std::int64_t seed = -1;
    std::int64_t subseed = -1;
    double subseed_strength = 0.0;
    // Img2img / inpaint (optional)
    std::vector<std::uint8_t> init_image;
    std::vector<std::uint8_t> init_mask;
    double denoising_strength = 0.7;
    // Hires
    double hires_upscale = 0.0;     // 0 = no hires
    int    hires_steps = 0;
    double hires_denoise = 0.35;
    std::string hires_upscaler;
    // Soft inpaint
    bool   soft_inpainting = false;
    double soft_mask_blend_power = 1.0;
    double soft_mask_blend_scale = 0.5;
    double soft_inpaint_detail_preservation = 4.0;
    // VAE override (file stem; empty = embedded)
    std::string vae_override;
};

class GenerateJob : public Job {
public:
    GenerateJob(JobId id, ModelFamily family, GenerateParams params);

    ModelFamily      family()        const { return family_; }
    const GenerateParams& params()   const { return params_; }

    ModelRef primary_model() const override;
    std::size_t expected_vram_cost(const Gpu& g) const override;

    // Step 1.C scaffold reported decomposes()==true so the
    // PipelineRegistry path could be exercised. The v2 consumer
    // migration runs Generate ATOMICALLY through Dispatcher::submit_with_invoke
    // — the legacy pipeline owns the actual decomposition into
    // text_encode / dit / vae steps. True Stage-level v2 decomposition
    // lands when each Pipeline grows standalone phase entry points.
    bool decomposes() const override { return false; }
    void run(Gpu& g) override;

    // The scaffold DAG remains available for tests + future scheduler
    // planning that wants to model the per-op cost shape without
    // actually running them through v2.
    std::vector<std::shared_ptr<Stage>>
        decompose(const PipelineCtx& ctx) override;

private:
    ModelFamily      family_;
    GenerateParams   params_;
};

}  // namespace foxburrow::v2
