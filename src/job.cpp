#include "foxburrow/job.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"

#include <openssl/rand.h>   // result delivery secrets (next_result_secret)
#include <array>

#include "foxburrow/config.hpp"     // DefaultsConfig / GpuConfig
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/job.hpp"         // legacy TagParams etc.
#include "foxburrow/stage_decomposer.hpp"    // legacy GenerateParams + GeneratedImage
#include "foxburrow/png_writer.hpp"
#include "foxburrow/upscale_op.hpp"  // legacy UpscaleParams + run_upscale
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"   // FusedGenerateJob delivers members via on_job_complete
#include "foxburrow/cost_model.hpp"   // §7.8.6 kSdxlUnetSeedBpp for N-wide fused VRAM cost
#include "foxburrow/progress.hpp"

#include <algorithm>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <mutex>
#include <stdexcept>

namespace foxburrow {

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

namespace {
std::uint64_t next_job_attempt() {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t next_result_revision() {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

// 128 random bits, hex. Minted alongside every revision; see JobResult::secret
// for why a counter alone was not a credential. RAND_bytes failing is not a
// condition to limp past -- a result with a guessable secret is exactly the
// hole this exists to close -- so it throws, and set_result's caller sees it.
std::string next_result_secret() {
    std::array<unsigned char, 16> bytes{};
    if (RAND_bytes(bytes.data(), static_cast<int>(bytes.size())) != 1)
        throw std::runtime_error("cannot mint a result delivery secret");
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * bytes.size());
    for (const auto b : bytes) { out += hex[b >> 4]; out += hex[b & 0x0f]; }
    return out;
}
}  // namespace

Job::Job(JobId id, JobKind kind, SchedulingClass sc)
    : id_(std::move(id)), attempt_id_(next_job_attempt()), kind_(kind), sched_class_(sc) {
    timings_.submitted_at = std::chrono::steady_clock::now();
    // SLA wait anchor defaults to the submit time (no back-date). The claim handler overrides it via
    // set_enqueued_ms_ago() when the bot supplies queued_ms_ago, so an un-back-dated job behaves exactly
    // as before (wait measured from submit).
    timings_.enqueued_at = timings_.submitted_at;
}

Job::~Job() {
    release_holds_();
}

void Job::add_hold(std::shared_ptr<void> h) {
    if (!h) return;
    // A job already terminal takes no new hold: the release ran at set_state and
    // nothing would release a late one until the destructor (reap ttl later).
    //
    // The state test runs UNDER mu_, and that ordering is the whole guarantee.
    // set_state publishes the terminal state and removes holds under mu_;
    // so either this push lands before that swap and is released by it,
    // or mu_ is acquired after that swap and the state read here is
    // already terminal. Testing the state before taking mu_ left a window in
    // which a prep thread finishing a read just as the job was cancelled pushed
    // a hold nobody released until ~Job at reap (~120 s), keeping one bag
    // unevictable for a dead job.
    std::lock_guard lk(mu_);
    const JobState cur = state_.load(std::memory_order_acquire);
    if (cur == JobState::Done || cur == JobState::Failed || cur == JobState::Cancelled) return;
    for (const auto& e : holds_) if (e == h) return;   // idempotent: prep + probe + prepare all resolve the same bag
    holds_.push_back(std::move(h));
}

void Job::drop_hold(const std::shared_ptr<void>& h) {
    if (!h) return;
    std::shared_ptr<void> gone;
    {
        std::lock_guard lk(mu_);
        for (auto it = holds_.begin(); it != holds_.end(); ++it) {
            if (*it == h) {
                gone = std::move(*it);
                holds_.erase(it);
                break;
            }
        }
    }
    // `gone` dies here, outside mu_ (see release_holds_).
}

void Job::release_holds_() {
    std::vector<std::shared_ptr<void>> gone;
    {
        std::lock_guard lk(mu_);
        gone.swap(holds_);
    }
    // `gone` dies here, outside mu_. Usually the pool still holds the entry and
    // this is a refcount decrement; when the pool has already dropped it, this
    // is the last reference and the bag's host allocations are freed here.
}

bool Job::set_state(JobState s) {
    std::vector<std::shared_ptr<void>> released;
    {
        // Serialize competing writers and timing readers. Publishing an atomic
        // state alone cannot protect speculative ordinary timestamp writes.
        std::lock_guard lk(mu_);
        if (!transition_locked_(s, released)) return false;
    }
    // Releasing the final reference can free GiB of host storage. Do that
    // outside mu_, after the terminal transition prevents new holds.
    return true;
}

bool Job::transition_locked_(JobState s, std::vector<std::shared_ptr<void>>& released) {
    const JobState cur = state_.load(std::memory_order_relaxed);
    if (cur == JobState::Cancelled || cur == JobState::Failed || cur == JobState::Done)
        return cur == s;
    const auto now = std::chrono::steady_clock::now();
    switch (s) {
        case JobState::Assigned: timings_.assigned_at = now; break;
        case JobState::Running: timings_.started_at = now; break;
        case JobState::Done:
        case JobState::Failed:
        case JobState::Cancelled:
            timings_.completed_at = now;
            released.swap(holds_);
            break;
        default: break;
    }
    state_.store(s, std::memory_order_release);
    return true;
}

bool Job::fail(std::string error) {
    std::vector<std::shared_ptr<void>> released;
    {
        std::lock_guard lk(mu_);
        const auto cur = state_.load(std::memory_order_relaxed);
        if (cur == JobState::Done || cur == JobState::Failed || cur == JobState::Cancelled)
            return false;
        error_ = std::move(error);
        transition_locked_(JobState::Failed, released);
    }
    return true;
}

void Job::on_execution_failed(std::string error) {
    WorkQueue::instance().on_job_failed(*this, std::move(error));
}

Job::TerminalSnapshot Job::terminal_snapshot() const {
    std::lock_guard lk(mu_);
    return {state_.load(std::memory_order_relaxed), error_, timings_};
}

Job::SchedulingSnapshot Job::scheduling_snapshot() const {
    std::lock_guard lk(mu_);
    return {state_.load(std::memory_order_relaxed), pinned_gpu_, service_tier_,
            urgency_budget_ms_, home_gpu_, pin_firmed_, arm_gen_};
}

JobTimings Job::timings() const {
    std::lock_guard lk(mu_);
    return timings_;
}

void Job::set_enqueued_ms_ago(std::int64_t ms) {
    std::lock_guard lk(mu_);
    timings_.enqueued_at = timings_.submitted_at - std::chrono::milliseconds(ms < 0 ? 0 : ms);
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
    std::lock_guard lk(mu_);
    pinned_gpu_ = gpu_index;
}

JobResult Job::result() const {
    std::lock_guard lk(mu_);
    return result_;               // copy under the lock — see job.hpp
}

Job::ResultMeta Job::result_meta() const {
    std::lock_guard lk(mu_);
    return ResultMeta{result_.content_type, result_.bytes.size(), result_.revision,
                      result_.secret};
}

void Job::set_result(JobResult r) {
    // Mint OUTSIDE the lock: RAND_bytes can throw, and a throw under mu_ would
    // leave the job's result state half-written.
    const auto secret = r.bytes.empty() ? std::string{} : next_result_secret();
    std::lock_guard lk(mu_);
    r.revision = r.bytes.empty() ? 0 : next_result_revision();
    r.secret   = secret;
    result_ = std::move(r);
}

bool Job::renew_result_revision() {
    const auto secret = next_result_secret();
    std::lock_guard lk(mu_);
    if (state_.load(std::memory_order_relaxed) != JobState::Done || result_.bytes.empty())
        return false;
    // A new revision is a new credential. The old token stops working the
    // moment the result is re-offered, which is the point of renewing.
    result_.revision = next_result_revision();
    result_.secret   = secret;
    return true;
}

bool Job::release_result(std::uint64_t expected_revision) {
    JobResult released;
    {
        std::lock_guard lk(mu_);
        if (expected_revision == 0 || result_.revision != expected_revision
            || state_.load(std::memory_order_relaxed) != JobState::Done)
            return false;
        released.bytes.swap(result_.bytes);
        result_.revision = 0;
        result_.secret.clear();   // the credential dies with the bytes
    }
    return true;
}

std::vector<std::shared_ptr<Stage>>
Job::decompose(const StageDecomposerCtx&) {
    throw std::logic_error(
        "Job::decompose called on non-composite Job (id=" + id_ + ")");
}

void Job::run(Lane&) {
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

void TagJob::run(Lane& lane)
{
    Gpu& g = lane.card();
    // Delegate to the existing legacy entry point — same load path,
    // same tagger cache. The scheduler owns the scheduling decision; legacy
    // owns the execution code. As more atomic kinds get migrated
    // they all follow this delegation pattern; native execution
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
    // The caller publishes completion after run returns; queued jobs use WorkQueue.
}

// ============================================================================
// Single-stage wrappers for the atomic-op jobs that now decompose (caption /
// bgremove / upscale). Each is one self-finalizing compute Stage that reuses
// the existing op verbatim, then delivers the JobResult via on_job_complete —
// so these jobs go through the SAME stage scheduler + VRAM-ledger admission +
// residency/eviction path + per-stage timing as Generate. No input slots ⇒ the
// stage is Ready immediately. TagJob stays atomic (runs on the tagger pool).
// ============================================================================
namespace {

class VlmStage : public Stage {
public:
    // Atomic aux stages own their model for the whole call and protect it with
    // their own keep-set at the forward (run_caption / bgremove / upscale each
    // build one from the live residency snapshot). They are single-model and
    // single-shot, so there is no cross-stage residency to declare here.
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    VlmStage(JobId jid, ModelRef model, std::vector<std::uint8_t> image,
             std::string system_prompt, std::string user_prompt,
             int max_new_tokens, double temperature, double top_p, std::uint64_t seed)
        : Stage(jid, "caption", SchedulingClass::Caption, std::move(model)),
          image_(std::move(image)), system_prompt_(std::move(system_prompt)),
          user_prompt_(std::move(user_prompt)), max_new_tokens_(max_new_tokens),
          temperature_(temperature), top_p_(top_p), seed_(seed) {}
    std::size_t expected_vram_cost(const Gpu&) const override { return 9ull * 1024 * 1024 * 1024; }
    void run(Lane& lane, foxburrow::StageBus&) override { Gpu& g = lane.card();
        foxburrow::CaptionParams params;
        params.input          = image_;
        params.model          = model_ref().label;
        params.system_prompt  = system_prompt_;
        params.user_prompt    = user_prompt_;
        params.max_new_tokens = max_new_tokens_;
        params.temperature    = static_cast<float>(temperature_);
        params.top_p          = static_cast<float>(top_p_);
        params.seed           = static_cast<int64_t>(seed_);
        auto* disp = dispatcher_for_generate();
        if (!disp) {
            throw std::runtime_error(
                "VlmStage::run: no Dispatcher set "
                "(set_dispatcher_for_generate not called from main)");
        }
        auto json = foxburrow::run_caption(params, g.device(), *disp);
        auto body = json.dump();
        JobResult r;
        r.content_type = "application/json";
        r.bytes.assign(body.begin(), body.end());
        WorkQueue::instance().on_stage_job_complete(id(), std::move(r));
        set_state(StageState::Done);
    }
private:
    std::vector<std::uint8_t> image_;
    std::string system_prompt_, user_prompt_;
    int max_new_tokens_;
    double temperature_, top_p_;
    std::uint64_t seed_;
};

class BgremoveStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    BgremoveStage(JobId jid, ModelRef model, std::vector<std::uint8_t> image, std::string output_format)
        : Stage(jid, "bgremove", SchedulingClass::Bgremove, std::move(model)),
          image_(std::move(image)), output_format_(std::move(output_format)) {}
    std::size_t expected_vram_cost(const Gpu&) const override { return 2ull * 1024 * 1024 * 1024; }
    void run(Lane& lane, foxburrow::StageBus&) override { Gpu& g = lane.card();
        foxburrow::BgremoveParams params;
        params.bgremover_name = model_ref().label;
        params.input          = image_;
        params.output_format  = output_format_;
        auto png = foxburrow::run_bgremove(params, g.device());
        JobResult r;
        r.content_type = "image/png";
        r.bytes = std::move(png);
        WorkQueue::instance().on_stage_job_complete(id(), std::move(r));
        set_state(StageState::Done);
    }
private:
    std::vector<std::uint8_t> image_;
    std::string output_format_;
};

class UpscaleStage : public Stage {
public:
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    UpscaleStage(JobId jid, ModelRef model, std::vector<std::uint8_t> image,
                 int tile_size_override, int tile_pad, int tile_batch_override)
        : Stage(jid, "upscale", SchedulingClass::Upscale, std::move(model)),
          image_(std::move(image)), tile_size_override_(tile_size_override),
          tile_pad_(tile_pad), tile_batch_override_(tile_batch_override) {}
    std::size_t expected_vram_cost(const Gpu&) const override { return 1500ull * 1024 * 1024; }
    void run(Lane& lane, foxburrow::StageBus&) override { Gpu& g = lane.card();
        foxburrow::UpscaleParams params;
        params.upscaler_name       = model_ref().label;
        params.input               = image_;
        params.tile_size_override  = tile_size_override_;
        params.tile_pad            = tile_pad_;
        params.tile_batch_override = tile_batch_override_;
        foxburrow::GpuConfig      gpu_cfg;
        foxburrow::DefaultsConfig defaults;
        auto result = foxburrow::run_upscale(params, g.device(), gpu_cfg, defaults);
        JobResult r;
        r.content_type = "image/png";
        r.bytes        = std::move(result.png);
        WorkQueue::instance().on_stage_job_complete(id(), std::move(r));
        set_state(StageState::Done);
    }
private:
    std::vector<std::uint8_t> image_;
    int tile_size_override_, tile_pad_, tile_batch_override_;
};

}  // namespace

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

std::vector<std::shared_ptr<Stage>> CaptionJob::decompose(const StageDecomposerCtx& /*ctx*/) {
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<VlmStage>(
        id(), vlm_, std::move(image_), std::move(system_prompt_), std::move(user_prompt_),
        max_new_tokens_, temperature_, top_p_, seed_));
    return stages;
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

std::vector<std::shared_ptr<Stage>> BgremoveJob::decompose(const StageDecomposerCtx& /*ctx*/) {
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<BgremoveStage>(
        id(), bgrem_, std::move(image_), std::move(output_format_)));
    return stages;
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

std::vector<std::shared_ptr<Stage>> UpscaleJob::decompose(const StageDecomposerCtx& /*ctx*/) {
    std::vector<std::shared_ptr<Stage>> stages;
    stages.push_back(std::make_shared<UpscaleStage>(
        id(), upscaler_, std::move(image_), tile_size_override_, tile_pad_, tile_batch_override_));
    return stages;
}

// ============================================================================
// GenerateJob (composite)
// ============================================================================

GenerateJob::GenerateJob(JobId id, ModelFamily family, GenerateParams params)
    : Job(std::move(id), JobKind::Generate,
          (params.hires_upscale > 1.0 ? SchedulingClass::GenerateHires
                                      : SchedulingClass::Generate)),
      family_(family), params_(std::move(params)) {
    // Every accepted life owns a fresh identity, including same-ID retries.
    params_.prepared_sdxl = family_ == ModelFamily::SDXL
        ? std::make_shared<PreparedSdxlModel>(attempt_id(), params_.model) : nullptr;
    // Z-Image / Flux2 "hires" = a single generate pass at the upscaled target
    // resolution (capability + direct large-gen; no separate ESRGAN +
    // re-denoise pass). Bake the upscale into width/height ONCE here so the
    // decomposer, the per-stage cost, and the run() path (which reads params)
    // all agree. Round to a multiple of 16 — the exact divisibility BOTH
    // require (zimage_pipeline.cpp:861, flux2's kVaeStride). SDXL and Anima keep
    // their own real hires pass and are untouched. SchedulingClass above already
    // saw hires_upscale.
    // FLUX2 TOO. compute_derived_caps advertises `flux2_hires` alongside
    // `sdxl_hires`, so the bot routes hires jobs here — but Flux2StageDecomposer
    // builds a fixed 5-stage DAG with no hires branch and nothing in
    // flux2_pipeline reads hires_upscale, so the request silently returned a
    // base-resolution image and reported success. Every other family either runs
    // a real hires pass (SDXL, Anima) or bakes the upscale into the dims
    // (Z-Image); Flux2 did neither while claiming the capability.
    //
    // The Z-Image single-pass bake is the right shape for it rather than an
    // ESRGAN tail: Flux2's spatial constraint is kVaeStride == 16, the SAME
    // divisibility the round16 lambda below already enforces, so
    // check_stride_aligned accepts the baked dims. Baking at construction also
    // makes every downstream consumer agree at once — the decomposer reads the
    // already-scaled params, per-stage expected_vram_cost is computed at the
    // real output resolution, and the submit-time wont_fit check sees the truth.
    if ((family_ == ModelFamily::ZImage || family_ == ModelFamily::Flux2)
        && params_.hires_upscale > 1.001) {
        // Finding C (defense in depth): clamp the upscaled dimension so the
        // `d*up` product and the int cast can't overflow. The HTTP boundary
        // already rejects an out-of-range width*hires with a 400; this guards
        // any other construction path. 8192 leaves every legitimate Z-Image
        // hires size unchanged.
        constexpr int kMaxEdge = 8192;
        auto round16 = [](int d, double up) {
            const double scaled = std::min(static_cast<double>(d) * up,
                                           static_cast<double>(kMaxEdge));
            const int s = static_cast<int>(scaled + 0.5);
            return std::max(16, (s / 16) * 16);
        };
        params_.width  = round16(params_.width,  params_.hires_upscale);
        params_.height = round16(params_.height, params_.hires_upscale);
    }
}

ModelRef GenerateJob::primary_model() const {
    ModelSubkind sk;
    switch (family_) {
        case ModelFamily::SDXL:   sk = ModelSubkind::SdxlUnet;    break;
        case ModelFamily::SD15:   sk = ModelSubkind::Sd15Unet;    break;
        case ModelFamily::ZImage: sk = ModelSubkind::ZImageS3Dit; break;
        case ModelFamily::Flux2:  sk = ModelSubkind::Flux2Dit;    break;
        case ModelFamily::Anima:  sk = ModelSubkind::AnimaDit;    break;
        case ModelFamily::LTX:    sk = ModelSubkind::LtxDit;      break;
        case ModelFamily::MinimaxH3: sk = ModelSubkind::H3Dit;   break;
        default:                  sk = ModelSubkind::Unknown;     break;
    }
    return ModelRef{family_, sk, params_.model};
}

std::size_t GenerateJob::expected_vram_cost(const Gpu& g) const {
    // Derived from the Stage DAG: the worst single-stage footprint
    // dominates because stages on the same job run sequentially. We
    // ask the family's StageDecomposer for the DAG once, then take the
    // max of per-stage expected_vram_cost. Per EXPECTATIONS.md §2 the
    // numbers are formula-derived inside each Stage subclass — see
    // stage_decomposers.cpp for the activation-bytes calculations.
    auto pipe = StageDecomposerRegistry::instance().for_family(family_);
    if (!pipe) {
        // NO GUESS. The eight-literal family table that used to sit here is
        // deleted (plan step 8).
        //
        // It could only ever run for a family with NO decomposer registered --
        // and decompose(), thirty lines below, THROWS for exactly that family.
        // So the table's whole effect was to hand the scheduler a plausible
        // upper bound for work the daemon was about to refuse: the job placed,
        // occupied a card, and failed at decomposition instead of failing at
        // admission where the reason is legible.
        //
        // Zero rather than SIZE_MAX, deliberately. SIZE_MAX makes can_ever_fit
        // false on every card, so the job DEFERS forever -- an unregistered
        // family would look like a capacity problem on a fleet with plenty of
        // room. Zero lets it place and fail immediately with decompose()'s own
        // message, which names the missing family.
        return 0;
    }
    StageDecomposerCtx ctx{id(), sched_class()};
    // decompose() is purely combinatorial — no I/O, no kernel.
    auto stages = pipe->decompose(*this, ctx);
    std::size_t peak = 0;
    for (const auto& s : stages) {
        peak = std::max(peak, s->expected_vram_cost(g));
    }
    return peak;
}

std::vector<std::shared_ptr<Stage>>
GenerateJob::decompose(const StageDecomposerCtx& ctx) {
    auto pipe = StageDecomposerRegistry::instance().for_family(family_);
    if (!pipe) {
        throw std::runtime_error(
            std::string("GenerateJob::decompose: no StageDecomposer registered for family ")
            + std::string(family_to_string(family_)));
    }
    auto stages = pipe->decompose(*this, ctx);
    for (auto& s : stages) s->set_service_tier(service_tier());   // §U.7 stamp tier onto every stage
    for (auto& s : stages) s->set_urgency_budget_ms(urgency_budget_ms());   // §U.7 and the SLA ceiling
    return stages;
}

bool GenerateJob::decomposes() const {
    // Every Generate family decomposes into a real Stage DAG now —
    // SDXL (coarse-phase: generate_base / hires_pre / hires_post /
    // finalize), Z-Image (5 fine-phase stages), Flux2 (5 fine-phase
    // stages). SD15 falls through to atomic run() because no
    // SD15Pipeline ships today.
    switch (family_) {
        case ModelFamily::SDXL:
        case ModelFamily::ZImage:
        case ModelFamily::Flux2:
        case ModelFamily::Anima:  return true;   // Anima decomposes into the same stage DAG (AnimaStageDecomposer)
        case ModelFamily::LTX:    return true;   // LTX video decomposes into LtxStageDecomposer's five-stage DAG
        // H3 has no atomic path at all: its generate() throws, because video and
        // audio decode are siblings in the DAG rather than a chain.
        case ModelFamily::MinimaxH3: return true;
        default:                  return false;
    }
}

void GenerateJob::run(Lane& lane)
{
    auto* disp = dispatcher_for_generate();
    if (!disp) {
        throw std::runtime_error(
            "GenerateJob::run: no Dispatcher set "
            "(set_dispatcher_for_generate not called from main)");
    }
    // Atomic-execution fallback for composite Generate jobs. Reachable
    // only if decomposes() returns false (no family does today — every
    // Generate family decomposes into a real Stage DAG). The Dispatcher
    // enriches a copy of params_ in-place (resolve_loras + per-card
    // defaults); the Job's canonical params_ stays untouched.
    GeneratedImage img = disp->generate_direct(lane.index(), params_);

    JobResult r;
    r.content_type = "image/png";
    r.bytes = foxburrow::encode_png_rgb(img.width, img.height,
        std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
    set_result(std::move(r));
    // The caller publishes completion after run returns; queued jobs use WorkQueue.
}

namespace {
foxburrow::Dispatcher* g_disp_for_gen = nullptr;
}
void set_dispatcher_for_generate(foxburrow::Dispatcher* d) { g_disp_for_gen = d; }
foxburrow::Dispatcher* dispatcher_for_generate()           { return g_disp_for_gen; }

// ---- FusedGenerateJob (§7.10.7 micro-batch) --------------------------------
FusedGenerateJob::FusedGenerateJob(JobId id, ModelFamily family,
                                   std::vector<std::shared_ptr<GenerateJob>> members)
    : Job(std::move(id), JobKind::Generate,
          members.empty() ? SchedulingClass::Generate : members[0]->sched_class()),
      family_(family), members_(std::move(members)) {
    // §U.7 the fused wrapper takes the most-urgent member tier: Free ONLY if EVERY
    // member is free, else Premium (default) — never starve the batch below its hottest member.
    bool all_free = !members_.empty();
    for (const auto& m : members_)
        if (m->service_tier() != ServiceTier::Free) { all_free = false; break; }
    if (all_free) set_service_tier(ServiceTier::Free);
}

ModelRef FusedGenerateJob::primary_model() const {
    return members_.empty() ? ModelRef{} : members_[0]->primary_model();
}

std::size_t FusedGenerateJob::expected_vram_cost(const Gpu& g) const {
    if (members_.empty()) return 0;
    // §7.8.6 N-WIDE demand: the UNet/VAE weights load ONCE (already in member[0]'s
    // cost), but the UNet activation scales with the fused width. member[0]'s cost
    // is weights + ONE sample's activation; add the (N-1) MARGINAL per-sample
    // activations (≈ bytes-per-pixel × pixels, the same kSdxlUnetSeedBpp the
    // per-stage reservation uses) so admission counts the REAL batched footprint
    // and a fused formation can't under-admit and OOM. Only SDXL fuses (v1).
    const std::size_t base = members_[0]->expected_vram_cost(g);
    const auto& p = members_[0]->params();
    const std::size_t per_sample = static_cast<std::size_t>(p.width) *
        static_cast<std::size_t>(p.height) *
        static_cast<std::size_t>(vram_coeff::kSdxlUnetSeedBpp);
    return base + (members_.size() - 1) * per_sample;
}

void FusedGenerateJob::run(Lane& lane)
{
    // A retry can have fewer consumers than its first invocation. Keep an
    // immutable per-invocation row mapping; removing one member mid-forward
    // would change the meaning of the already-created batch tensor rows.
    const auto live = [](const std::shared_ptr<GenerateJob>& member) {
        const auto state = member->state();
        return state != JobState::Done && state != JobState::Failed
            && state != JobState::Cancelled;
    };
    std::vector<std::shared_ptr<GenerateJob>> selected;
    selected.reserve(members_.size());
    for (const auto& member : members_)
        if (live(member)) selected.push_back(member);
    ThreadStageHooks hooks{
        [&selected, &live](int step, int total) {
            if (total <= 0) return;
            for (const auto& member : selected)
                if (live(member)) member->set_progress(100.0 * step / total);
        },
        {},
        [&selected, &live] {
            return std::none_of(selected.begin(), selected.end(), live);
        }};
    throw_if_cancelled();
    auto* disp = dispatcher_for_generate();
    if (!disp) throw std::runtime_error("FusedGenerateJob: no Dispatcher set");
    // The wrapper is not a WorkQueue owner. Bind against each real member and
    // retain snapshots across the forward, including a head cancelled mid-run.
    std::vector<std::shared_ptr<const PreparedSdxlWeights>> prepared;
    std::vector<std::shared_ptr<GenerateJob>> prepared_members;
    for (const auto& member : selected) {
        if (!live(member)) continue;
        try {
            auto weights = disp->prepare_sdxl_for_execution(*member);
            prepared.push_back(std::move(weights));
            prepared_members.push_back(member);
        } catch (const CancelledSignal&) {
            if (live(member)) throw;
        }
    }
    selected = std::move(prepared_members);  // rows are fixed before any forward
    throw_if_cancelled();
    std::vector<GenerateParams> reqs;
    reqs.reserve(selected.size());
    for (const auto& member : selected) {
        reqs.push_back(member->params());
    }
    if (!members_started_) {
        members_started_ = true;
        for (const auto& member : selected)
            WorkQueue::instance().on_job_started(*member, lane.index());
    }
    throw_if_cancelled();
    // Exceptions must reach the runner's OOM/fault classifier. Members remain
    // live through local recovery and only the final failure is fanned out.
    bool same_contents = true;
    for (std::size_t i = 1; i < prepared.size(); ++i)
        if (prepared[i] && prepared[0] &&
            (prepared[i]->base.sha256 != prepared[0]->base.sha256 ||
             prepared[i]->stack_sig != prepared[0]->stack_sig ||
             prepared[i]->vae_dtype != prepared[0]->vae_dtype ||
             prepared[i]->vae_commitment != prepared[0]->vae_commitment)) same_contents = false;
    if (!same_contents) {
        // A replacement between members' resolutions cannot change a frozen
        // attempt. Run its own weights sequentially within the admitted lane.
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto& member = selected[i];
            if (!live(member)) continue;
            ThreadStageHooks one_member{
                [&member](int step, int total) {
                    if (total > 0) member->set_progress(100.0 * step / total);
                }, {}, [&member, &live] { return !live(member); }};
            try {
                const auto img = disp->generate_direct(lane.index(), reqs[i]);
                if (!live(member)) continue;
                JobResult result;
                result.content_type = "image/png";
                result.bytes = foxburrow::encode_png_rgb(img.width, img.height,
                    std::span<const std::uint8_t>(img.rgb.data(), img.rgb.size()));
                WorkQueue::instance().on_job_complete(*member, std::move(result));
            } catch (const CancelledSignal&) {
                if (live(member)) throw;
            }
        }
        set_state(JobState::Done);
        return;
    }
    auto imgs = disp->generate_batch_direct(lane.index(), reqs);
    if (imgs.size() != selected.size())
        throw std::runtime_error("fused batch produced a different number of images than members");
    for (std::size_t i = 0; i < selected.size(); ++i) {
        if (!live(selected[i])) continue;
        JobResult result;
        result.content_type = "image/png";
        result.bytes = foxburrow::encode_png_rgb(imgs[i].width, imgs[i].height,
            std::span<const std::uint8_t>(imgs[i].rgb.data(), imgs[i].rgb.size()));
        WorkQueue::instance().on_job_complete(*selected[i], std::move(result));
    }
    set_state(JobState::Done);
}

void FusedGenerateJob::on_execution_failed(std::string error) {
    for (const auto& member : members_)
        WorkQueue::instance().on_job_failed(*member, error);
    fail(std::move(error));
}

}  // namespace foxburrow
