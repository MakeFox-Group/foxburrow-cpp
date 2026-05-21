#include "foxburrow/v2/job.hpp"

#include "foxburrow/image_ops.hpp"
#include "foxburrow/job.hpp"  // legacy TagParams etc.
#include "foxburrow/v2/pipeline.hpp"
#include "foxburrow/v2/stage.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <mutex>
#include <stdexcept>

namespace foxburrow::v2 {

std::string_view to_string(JobKind k) {
    switch (k) {
        case JobKind::Generate: return "generate";
        case JobKind::Upscale:  return "upscale";
        case JobKind::Tag:      return "tag";
        case JobKind::Bgremove: return "bgremove";
        case JobKind::Caption:  return "caption";
        default:                return "unknown";
    }
}

Job::Job(JobId id, JobKind kind, SchedulingClass sc)
    : id_(std::move(id)), kind_(kind), sched_class_(sc) {
    timings_.submitted_at = std::chrono::steady_clock::now();
}

Job::~Job() = default;

void Job::set_state(JobState s) {
    state_.store(s, std::memory_order_release);
    const auto now = std::chrono::steady_clock::now();
    switch (s) {
        case JobState::Assigned:  timings_.assigned_at  = now; break;
        case JobState::Running:   timings_.started_at   = now; break;
        case JobState::Done:
        case JobState::Failed:
        case JobState::Cancelled: timings_.completed_at = now; break;
        default: break;
    }
}

void Job::set_progress(double pct) {
    if (pct < 0.0) pct = 0.0;
    if (pct > 100.0) pct = 100.0;
    progress_.store(pct, std::memory_order_release);
}

std::string Job::error_message() const {
    std::lock_guard lk(mu_);
    return error_;
}

void Job::set_error(std::string msg) {
    std::lock_guard lk(mu_);
    error_ = std::move(msg);
}

void Job::set_pinned_gpu(int gpu_index) {
    pinned_gpu_ = gpu_index;
}

const JobResult& Job::result() const {
    std::lock_guard lk(mu_);
    return result_;
}

void Job::set_result(JobResult r) {
    std::lock_guard lk(mu_);
    result_ = std::move(r);
}

std::vector<std::shared_ptr<Stage>>
Job::decompose(const PipelineCtx&) {
    throw std::logic_error(
        "Job::decompose called on non-composite Job (id=" + id_ + ")");
}

void Job::run(Gpu&) {
    throw std::logic_error(
        "Job::run called on composite Job (id=" + id_ + ") — must decompose first");
}

// ============================================================================
// Atomic subclass stubs
//
// Per Step 1.C scope: types + identity + cost surfaces. The run()
// bodies that execute the actual model load + forward + result land
// in the consumer-migration commit. For now they throw "not yet
// wired" so any accidental invocation fails loudly rather than
// silently misbehaving.
// ============================================================================

TagJob::TagJob(JobId id, ModelRef tagger,
               std::vector<std::uint8_t> image_bytes,
               double threshold, int top_k)
    : Job(std::move(id), JobKind::Tag, SchedulingClass::Tag),
      tagger_(std::move(tagger)),
      image_(std::move(image_bytes)),
      threshold_(threshold), top_k_(top_k) {}

std::size_t TagJob::expected_vram_cost(const Gpu& /*g*/) const {
    // Activation cost of the tagger forward (small — JTP-3 is ~1 GiB
    // weights + ~200 MiB activations). Use the file-size proxy via
    // the registered Model when available; for now a rough constant.
    return 256ull * 1024 * 1024;
}

void TagJob::run(Gpu& g) {
    // Delegate to the existing legacy entry point — same load path,
    // same tagger cache. v2 owns the scheduling decision; legacy
    // owns the execution code. As more atomic kinds get migrated
    // they all follow this delegation pattern; native v2 execution
    // (no legacy dependency) lands stage-by-stage.
    foxburrow::TagParams params;
    params.tagger_name = tagger_.label;
    params.input       = image_;
    params.threshold   = static_cast<float>(threshold_);
    params.top_k       = top_k_;
    auto json = foxburrow::run_tag(params, g.device());
    auto body = json.dump();
    JobResult r;
    r.content_type = "application/json";
    r.bytes.assign(body.begin(), body.end());
    set_result(std::move(r));
    set_state(JobState::Done);
}

CaptionJob::CaptionJob(JobId id, ModelRef vlm,
                       std::vector<std::uint8_t> image_bytes,
                       std::string system_prompt, std::string user_prompt,
                       int max_new_tokens, double temperature,
                       double top_p, std::uint64_t seed)
    : Job(std::move(id), JobKind::Caption, SchedulingClass::Caption),
      vlm_(std::move(vlm)),
      image_(std::move(image_bytes)),
      system_prompt_(std::move(system_prompt)),
      user_prompt_(std::move(user_prompt)),
      max_new_tokens_(max_new_tokens),
      temperature_(temperature), top_p_(top_p), seed_(seed) {}

std::size_t CaptionJob::expected_vram_cost(const Gpu& /*g*/) const {
    // JoyCaption: NF4 ~8 GiB weights + KV cache for max_new_tokens.
    return 9ull * 1024 * 1024 * 1024;
}

void CaptionJob::run(Gpu&) {
    throw std::logic_error("CaptionJob::run not yet wired (Step 1.C migration)");
}

BgremoveJob::BgremoveJob(JobId id, ModelRef bgrem,
                         std::vector<std::uint8_t> image_bytes,
                         std::string output_format)
    : Job(std::move(id), JobKind::Bgremove, SchedulingClass::Bgremove),
      bgrem_(std::move(bgrem)),
      image_(std::move(image_bytes)),
      output_format_(std::move(output_format)) {}

std::size_t BgremoveJob::expected_vram_cost(const Gpu& /*g*/) const {
    return 2ull * 1024 * 1024 * 1024;
}

void BgremoveJob::run(Gpu&) {
    throw std::logic_error("BgremoveJob::run not yet wired (Step 1.C migration)");
}

UpscaleJob::UpscaleJob(JobId id, ModelRef upscaler,
                       std::vector<std::uint8_t> image_bytes,
                       int tile_size_override, int tile_pad,
                       int tile_batch_override)
    : Job(std::move(id), JobKind::Upscale, SchedulingClass::Upscale),
      upscaler_(std::move(upscaler)),
      image_(std::move(image_bytes)),
      tile_size_override_(tile_size_override),
      tile_pad_(tile_pad),
      tile_batch_override_(tile_batch_override) {}

std::size_t UpscaleJob::expected_vram_cost(const Gpu& /*g*/) const {
    return 1500ull * 1024 * 1024;  // RealESRGAN + tiled forward activations
}

void UpscaleJob::run(Gpu&) {
    throw std::logic_error("UpscaleJob::run not yet wired (Step 1.C migration)");
}

// ============================================================================
// GenerateJob (composite)
// ============================================================================

GenerateJob::GenerateJob(JobId id, ModelFamily family, GenerateParams params)
    : Job(std::move(id), JobKind::Generate,
          (params.hires_upscale > 1.0 ? SchedulingClass::GenerateHires
                                      : SchedulingClass::Generate)),
      family_(family), params_(std::move(params)) {}

ModelRef GenerateJob::primary_model() const {
    ModelSubkind sk;
    switch (family_) {
        case ModelFamily::SDXL:   sk = ModelSubkind::SdxlUnet;    break;
        case ModelFamily::SD15:   sk = ModelSubkind::Sd15Unet;    break;
        case ModelFamily::ZImage: sk = ModelSubkind::ZImageS3Dit; break;
        case ModelFamily::Flux2:  sk = ModelSubkind::Flux2Dit;    break;
        default:                  sk = ModelSubkind::Unknown;     break;
    }
    return ModelRef{family_, sk, params_.model_label};
}

std::size_t GenerateJob::expected_vram_cost(const Gpu& g) const {
    // Sum: weights of primary model + per-stage activations from the
    // DAG. For Step 1.C scaffold, return a family-keyed empirical
    // peak (matches the audit numbers from the 2026-05-19 session):
    //   SDXL  1024² fp16 ~7 GiB (CLIPs + UNet + VAE + activations)
    //   Z-Image           ~6 GiB
    //   Flux2             ~14 GiB
    //   SD15              ~3 GiB
    (void)g;
    switch (family_) {
        case ModelFamily::SDXL:   return 7ull  * 1024 * 1024 * 1024;
        case ModelFamily::SD15:   return 3ull  * 1024 * 1024 * 1024;
        case ModelFamily::ZImage: return 6ull  * 1024 * 1024 * 1024;
        case ModelFamily::Flux2:  return 14ull * 1024 * 1024 * 1024;
        default:                  return 4ull  * 1024 * 1024 * 1024;
    }
}

std::vector<std::shared_ptr<Stage>>
GenerateJob::decompose(const PipelineCtx& ctx) {
    auto pipe = PipelineRegistry::instance().for_family(family_);
    if (!pipe) {
        throw std::runtime_error(
            std::string("GenerateJob::decompose: no Pipeline registered for family ")
            + std::string(family_to_string(family_)));
    }
    return pipe->decompose(*this, ctx);
}

}  // namespace foxburrow::v2
