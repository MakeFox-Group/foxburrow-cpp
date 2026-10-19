#include "foxburrow/job.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/model_cache.hpp"

#include <openssl/rand.h>   // result delivery secrets (next_result_secret)
#include <array>

#include "foxburrow/config.hpp"     // DefaultsConfig / GpuConfig
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/job.hpp"        // legacy TagParams etc.
#include "foxburrow/stage_decomposer.hpp"    // legacy GenerateParams + GeneratedImage
#include "foxburrow/png_writer.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/embed_local.hpp"   // kInvalidImage
#include "foxburrow/embedder_cache.hpp"
#include "foxburrow/text_embedder.hpp"
#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/work_queue.hpp"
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
        case JobKind::Embed:    return "embed";
        case JobKind::Train:    return "train";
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

void fund_encoded_image(EncodedImageBytes& image, ModelType type) {
    if (image.empty() || image.funded()) return;
    if (!ModelCache::initialised())
        throw std::logic_error("request image admission preceded host memory initialization");
    auto& pool = ModelCache::system().pool_for(type);
    auto claim = pool.adopt_existing_host(image.allocation_bytes(), image.data());
    image.retain_funding(std::move(claim));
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
    if (s == JobState::Done || s == JobState::Failed || s == JobState::Cancelled) {
        terminal_cv_.notify_all();
        if (Gpus::initialised()) Gpus::instance().mark_job_reservations_terminal(id_, attempt_id_);
    }
    return true;
}

JobState Job::wait_terminal(std::chrono::steady_clock::time_point deadline) const {
    std::unique_lock lk(mu_);
    terminal_cv_.wait_until(lk, deadline, [&] {
        const auto s = state_.load(std::memory_order_relaxed);
        return s == JobState::Done || s == JobState::Failed || s == JobState::Cancelled;
    });
    return state_.load(std::memory_order_relaxed);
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
    terminal_cv_.notify_all();
    if (Gpus::initialised()) Gpus::instance().mark_job_reservations_terminal(id_, attempt_id_);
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
            urgency_budget_ms_, home_gpu_};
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

std::size_t Job::result_size() const {
    std::lock_guard lk(mu_);
    return result_.bytes.size();
}

Job::ResultMeta Job::result_meta() const {
    std::lock_guard lk(mu_);
    return ResultMeta{result_.content_type, result_.bytes.size(), result_.revision,
                      result_.secret, result_.meta};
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
    // (And it is kept its full time from here: a result offered again a
    // moment before its keeping time ran out would be reaped between the
    // offer and its collection.)
    timings_.completed_at = std::chrono::steady_clock::now();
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
        result_.meta.clear();     // and the description of them
    }
    return true;
}

TagJob::TagJob(JobId id, ModelRef tagger,
               EncodedImageBytes image_bytes,
               double threshold, int top_k)
    : Job(std::move(id), JobKind::Tag, SchedulingClass::Tag),
      tagger_(std::move(tagger)),
      image_(std::move(image_bytes)),
      threshold_(threshold), top_k_(top_k) {}

void TagJob::fund_request_storage() {
    fund_encoded_image(image_, ModelType::of(tagger_));
}


namespace {
class TagStage final : public Stage {
public:
    TagStage(JobId job, ModelRef model, double threshold, int top_k)
        : Stage(std::move(job), "tag", SchedulingClass::Tag, std::move(model)),
          threshold_(threshold), top_k_(top_k) {
        declare_input(OutputRef{0, 0});
        declare_input(OutputRef{0, 1});
        declare_input(OutputRef{0, 2});
    }
    std::shared_ptr<ModelBase> prepared_model() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1)
            throw std::logic_error("tagger stage has no prepared host source");
        return storage->owners.front();
    }
    void set_image_geometry(int height, int width, int grid_height, int grid_width) {
        image_height_ = height; image_width_ = width;
        grid_height_ = grid_height; grid_width_ = grid_width;
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& input) const override {
        if (input.size() != 3 || !input.front().defined())
            throw std::logic_error("tagger planning has no prepared image tensors");
        return {tagger_resource_plan(prepared_model(), card, image_height_, image_width_)};
    }
    void run(Lane& lane, StageBus& bus) override {
        PreparedTaggerInput input;
        input.image = take_or_cached(bus, 0, lane.card().device());
        input.coordinates = take_or_cached(bus, 1, lane.card().device());
        input.valid = take_or_cached(bus, 2, lane.card().device());
        input.grid_height = grid_height_; input.grid_width = grid_width_;
        TagParams params;
        params.tagger_name = prepared_model()->key().ref.label;
        params.threshold = static_cast<float>(threshold_);
        params.top_k = top_k_;
        const auto body = run_tag(params, lane.card().device(), input).dump();
        JobResult result;
        result.content_type = "application/json";
        result.bytes.assign(body.begin(), body.end());
        set_job_result(std::move(result));
    }
private:
    double threshold_;
    int top_k_;
    int image_height_ = 0, image_width_ = 0;
    int grid_height_ = 0, grid_width_ = 0;
};

class TagHostPrepStage final : public Stage {
public:
    TagHostPrepStage(const std::shared_ptr<TagStage>& target, EncodedImageBytes image)
        : Stage(target->job_id(), "tag_load", SchedulingClass::Tag, target->model_ref()),
          target_(target), image_(std::move(image)) {
        declare_output({0, 1}); declare_output({1, 1}); declare_output({2, 1});
    }
    StageRole role() const override { return StageRole::Prep; }
    // A pooled tagger reads nothing: image decode only, no cpu_load slot.
    bool prep_is_warm() const override { return global_tagger_cache().is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("tagger preparation lost its target stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        const auto owner = global_tagger_cache().prepare(model_ref().label);
        storage->owners.push_back(owner);
        auto image = decode_image_bytes(image_, true);
        auto input = prepare_tagger_image(owner, image);
        image_.reset();
        target->set_image_geometry(static_cast<int>(image.size(0)), static_cast<int>(image.size(1)),
            input.grid_height, input.grid_width);
        target->set_host_preparation(std::move(storage));
        if (!input.coordinates.defined()) input.coordinates = torch::empty({0}, torch::kLong);
        if (!input.valid.defined()) input.valid = torch::empty({0}, torch::kBool);
        bus.publish(id(), 0, std::move(input.image), torch::Device(torch::kCPU));
        bus.publish(id(), 1, std::move(input.coordinates), torch::Device(torch::kCPU));
        bus.publish(id(), 2, std::move(input.valid), torch::Device(torch::kCPU));
    }
private:
    std::weak_ptr<TagStage> target_;
    EncodedImageBytes image_;
};

class BgremoveStage final : public Stage {
public:
    BgremoveStage(JobId jid, ModelRef model)
        : Stage(jid, "bgremove", SchedulingClass::Bgremove, std::move(model)) {
        declare_input(OutputRef{0, 0}); declare_output({0, 1});
    }
    std::shared_ptr<ModelBase> prepared_model() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1)
            throw std::logic_error("background removal stage has no prepared host source");
        return storage->owners.front();
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& input) const override {
        if (input.size() != 1 || input.front().sizes() != torch::IntArrayRef({1, 3, 1024, 1024}))
            throw std::logic_error("background removal planning requires the prepared image");
        return {bgremover_resource_plan(prepared_model(), card)};
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto input = take_or_cached(bus, 0, lane.card().device());
        auto result = run_bgremove(prepared_model()->key().ref.label, lane.card().device(), input);
        bus.publish(id(), 0, std::move(result), lane.card().device());
    }
};

class BgremoveHostPrepStage final : public Stage {
public:
    BgremoveHostPrepStage(const std::shared_ptr<BgremoveStage>& target, EncodedImageBytes image)
        : Stage(target->job_id(), "bgremove_load", SchedulingClass::Bgremove, target->model_ref()),
          target_(target), image_(std::move(image)) {
        declare_output({0, 1}); declare_output({1, 1});
    }
    StageRole role() const override { return StageRole::Prep; }
    bool prep_is_warm() const override { return global_bgremover_cache().is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("background preparation lost its target stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(global_bgremover_cache().prepare(model_ref().label, c10::kHalf));
        auto image = decode_image_bytes(image_, false);
        auto normalized = birefnet_preprocess(image, torch::Device(torch::kCPU), c10::kHalf);
        image_.reset();
        target->set_host_preparation(std::move(storage));
        bus.publish(id(), 0, std::move(normalized), torch::Device(torch::kCPU));
        bus.publish(id(), 1, std::move(image), torch::Device(torch::kCPU));
    }
private:
    std::weak_ptr<BgremoveStage> target_;
    EncodedImageBytes image_;
};

class BgremoveFinalizeStage final : public Stage {
public:
    BgremoveFinalizeStage(JobId jid, ModelRef model, std::string format)
        : Stage(jid, "bgremove_finalize", SchedulingClass::Bgremove, std::move(model)),
          format_(std::move(format)) {
        declare_input(OutputRef{1, 0}); declare_input(OutputRef{0, 1});
    }
    StageRole role() const override { return StageRole::Prep; }
    torch::Device input_device(const Gpu&, std::size_t) const override { return torch::Device(torch::kCPU); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto logit = take_or_cached(bus, 0, torch::Device(torch::kCPU));
        const auto image = take_or_cached(bus, 1, torch::Device(torch::kCPU));
        JobResult result;
        result.content_type = "image/png";
        result.bytes = finalize_bgremove(image, logit, format_);
        set_job_result(std::move(result));
    }
private:
    std::string format_;
};

// EMBED's GPU stage: the vision tower over the prepared patches, under the
// plan for exactly this patch grid; the encoding is copied to the host and is
// the job's result.
class EmbedStage final : public Stage {
public:
    EmbedStage(JobId jid, ModelRef model, int max_soft_tokens)
        : Stage(std::move(jid), "embed", SchedulingClass::Embed, std::move(model)), max_soft_tokens_(max_soft_tokens) {
        for (int slot = 0; slot < 4; ++slot) declare_input(OutputRef{0, slot});
    }
    std::shared_ptr<ModelBase> prepared_model() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1)
            throw std::logic_error("embed stage has no prepared vision tower");
        return storage->owners.front();
    }
    // Written by the preparation thread before it publishes; read by the
    // planning and running threads (atomics: no ordering is assumed from the bus).
    void set_geometry(std::int64_t height, std::int64_t width, std::int64_t resized_height, std::int64_t resized_width) {
        height_.store(height); width_.store(width);
        resized_height_.store(resized_height); resized_width_.store(resized_width);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 4 || !inputs.front().defined())
            throw std::logic_error("embed planning has no prepared patches");
        return {embedder_resource_plan(prepared_model(), card, resized_height_ / gemma4::kVisionPatch,
                                       resized_width_ / gemma4::kVisionPatch)};
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto device = lane.card().device();
        gemma4::VisionInput input;
        input.patches = take_or_cached(bus, 0, device);
        input.positions = take_or_cached(bus, 1, device);
        input.rope_cos = take_or_cached(bus, 2, device);
        input.rope_sin = take_or_cached(bus, 3, device);
        input.patches_high = resized_height_ / gemma4::kVisionPatch;
        input.patches_wide = resized_width_ / gemma4::kVisionPatch;
        const auto prepared = prepared_model();
        const auto tower = global_embedder_cache().get(prepared->key().ref.label, device);
        const auto encoding = transfer_prepared_tensor(gemma4::encode_image(tower->weights, input), torch::Device(torch::kCPU));
        JobResult result;
        result.content_type = "application/octet-stream";
        const auto* bytes = static_cast<const std::uint8_t*>(encoding.data_ptr());
        result.bytes.assign(bytes, bytes + encoding.nbytes());
        result.meta = nlohmann::json{
            {"shape", {encoding.size(0), encoding.size(1)}},
            {"dtype", "bf16"},
            {"byte_order", "little"},
            {"encoder", embedder_identity(prepared)},
            {"model", prepared->key().ref.label},
            {"preprocessing", {{"max_soft_tokens", max_soft_tokens_},
                               {"processor", gemma4::kVisionPreprocessing},
                               {"source", {height_.load(), width_.load()}},
                               {"resized", {resized_height_.load(), resized_width_.load()}}}}}.dump();
        set_job_result(std::move(result));
    }
private:
    int max_soft_tokens_;
    std::atomic<std::int64_t> height_{0}, width_{0}, resized_height_{0}, resized_width_{0};
};

// EMBED's CPU preparation: the tower's host master, and the image decoded as
// PIL decodes it, resized and cut into patches with their RoPE tables.
class EmbedHostPrepStage final : public Stage {
public:
    EmbedHostPrepStage(const std::shared_ptr<EmbedStage>& target, EncodedImageBytes image, int max_soft_tokens)
        : Stage(target->job_id(), "embed_load", SchedulingClass::Embed, target->model_ref()),
          target_(target), image_(std::move(image)), max_soft_tokens_(max_soft_tokens) {
        for (int slot = 0; slot < 4; ++slot) declare_output({slot, 1});
    }
    StageRole role() const override { return StageRole::Prep; }
    bool prep_is_warm() const override { return global_embedder_cache().is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("embed preparation lost its target stage");
        // The image first: a bad one fails the job before the tower is read,
        // and its bytes are released on every path.
        torch::Tensor rgb;
        gemma4::VisionInput input;
        try {
            rgb = gemma4::decode_image_for_vision(image_.data(), image_.size());
            input = gemma4::preprocess_image(rgb, max_soft_tokens_);
        } catch (const std::invalid_argument& e) {
            // The image itself: marked so a requester can tell it from a burrow fault.
            image_.reset();
            throw std::invalid_argument(std::string(kInvalidImage) + e.what());
        } catch (...) {
            image_.reset();
            throw;
        }
        image_.reset();
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(global_embedder_cache().prepare(model_ref().label));
        target->set_geometry(rgb.size(0), rgb.size(1), input.patches_high * gemma4::kVisionPatch,
                             input.patches_wide * gemma4::kVisionPatch);
        target->set_host_preparation(std::move(storage));
        const torch::Device cpu(torch::kCPU);
        bus.publish(id(), 0, std::move(input.patches), cpu);
        bus.publish(id(), 1, std::move(input.positions), cpu);
        bus.publish(id(), 2, std::move(input.rope_cos), cpu);
        bus.publish(id(), 3, std::move(input.rope_sin), cpu);
    }
private:
    std::weak_ptr<EmbedStage> target_;
    EncodedImageBytes image_;
    int max_soft_tokens_;
};

// A text EMBED's GPU stage: the text embedder over the text's tokens, under
// the plan for exactly that many; the vector is copied to the host and is the
// job's result.
class TextEmbedStage final : public Stage {
public:
    TextEmbedStage(JobId jid, ModelRef model)
        : Stage(std::move(jid), "embed", SchedulingClass::Embed, std::move(model)) {
        declare_input(OutputRef{0, 0});
    }
    std::shared_ptr<ModelBase> prepared_model() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1)
            throw std::logic_error("text embed stage has no prepared text embedder");
        return storage->owners.front();
    }
    // Written by the preparation thread before it publishes; read by the
    // planning and running threads (atomics: no ordering is assumed from the bus).
    void set_text(std::int64_t bytes, bool truncated) {
        bytes_.store(bytes);
        truncated_.store(truncated);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 1 || !inputs.front().defined() || inputs.front().dim() != 2)
            throw std::logic_error("text embed planning has no prepared tokens");
        return {text_embedder_resource_plan(prepared_model(), card, inputs.front().size(1))};
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto device = lane.card().device();
        const auto ids = take_or_cached(bus, 0, device);
        const auto prepared = prepared_model();
        const auto embedder = global_text_embedder_cache().get(prepared->key().ref.label, device);
        const auto vector = transfer_prepared_tensor(text_embed(*embedder, ids), torch::Device(torch::kCPU)).contiguous();
        JobResult result;
        result.content_type = "application/octet-stream";
        const auto* bytes = static_cast<const std::uint8_t*>(vector.data_ptr());
        result.bytes.assign(bytes, bytes + vector.nbytes());
        result.meta = nlohmann::json{
            {"kind", "text"},
            {"shape", {vector.size(0)}},
            {"dtype", "f32"},
            {"byte_order", "little"},
            {"encoder", text_embedder_identity(prepared)},
            {"model", prepared->key().ref.label},
            {"preprocessing", {{"tokens", ids.size(1)},
                               {"bytes", bytes_.load()},
                               {"truncated", truncated_.load()},
                               {"max_tokens", kTextEmbedMaxTokens},
                               {"pooling", "last_token"},
                               {"normalized", true}}}}.dump();
        set_job_result(std::move(result));
    }
private:
    std::atomic<std::int64_t> bytes_{0};   // (the text's UTF-8 bytes)
    std::atomic<bool> truncated_{false};
};

// A text EMBED's CPU preparation: the embedder's host master, and the text's
// tokens as the embedder reads them (text_embedder_tokens).
class TextEmbedHostPrepStage final : public Stage {
public:
    TextEmbedHostPrepStage(const std::shared_ptr<TextEmbedStage>& target, EncodedImageBytes text)
        : Stage(target->job_id(), "embed_load", SchedulingClass::Embed, target->model_ref()),
          target_(target), text_(std::move(text)) {
        declare_output({0, 1});
    }
    StageRole role() const override { return StageRole::Prep; }
    bool prep_is_warm() const override { return global_text_embedder_cache().is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("text embed preparation lost its target stage");
        std::vector<std::int64_t> ids;
        bool truncated = false;
        const auto bytes = static_cast<std::int64_t>(text_.size());
        auto storage = std::make_shared<PreparedHostStorage>();
        try {
            storage->owners.push_back(global_text_embedder_cache().prepare(model_ref().label));
            ids = text_embedder_tokens(storage->owners.front(),
                                       std::string(reinterpret_cast<const char*>(text_.data()), text_.size()), truncated);
        } catch (...) {
            text_.reset();
            throw;
        }
        // (the text's bytes released on every path once read)
        text_.reset();
        target->set_text(bytes, truncated);
        target->set_host_preparation(std::move(storage));
        auto tensor = torch::tensor(ids, torch::TensorOptions().dtype(torch::kLong)).unsqueeze(0).contiguous();
        bus.publish(id(), 0, std::move(tensor), torch::Device(torch::kCPU));
    }
private:
    std::weak_ptr<TextEmbedStage> target_;
    EncodedImageBytes text_;
};

class UpscaleStage final : public Stage {
public:
    UpscaleStage(JobId jid, ModelRef model, int tile_size, int tile_pad, int tile_batch)
        : Stage(std::move(jid), "upscale", SchedulingClass::Upscale, std::move(model)),
          tile_size_(tile_size), tile_pad_(tile_pad), tile_batch_(tile_batch) {
        declare_input(OutputRef{0, 0});
    }
    std::shared_ptr<ModelBase> prepared_model() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1)
            throw std::logic_error("upscale stage has no prepared model source");
        return storage->owners.front();
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        if (inputs.size() != 1 || !inputs.front().defined())
            throw std::logic_error("upscale planning has no prepared image");
        auto* dispatcher = dispatcher_for_generate();
        if (!dispatcher || card.lane_indices().empty())
            throw std::logic_error("upscale planning has no device configuration");
        const int batch = tile_batch_ > 0 ? tile_batch_ : std::max(1,
            eff_upscale_tile_batch(dispatcher->gpu_config(card.lane_indices().front()), dispatcher->defaults()));
        auto plans = upscaler_resource_plans(prepared_model(), card, inputs.front().sizes().vec(),
            inputs.front().scalar_type(), tile_pad_, batch, tile_size_, true);
        for (auto& plan : plans) {
            // Output encoding keeps the clamped float image, one float scaling
            // result and a byte image through its blocking host transfer.
            plan.workspace_reuse_bytes = checked_resource_add(plan.workspace_reuse_bytes,
                checked_resource_add(plan.output_bytes, plan.output_bytes / sizeof(float)));
        }
        return plans;
    }
    void run(Lane& lane, StageBus& bus) override {
        UpscaleParams params;
        params.upscaler_name = prepared_model()->key().ref.label;
        params.tile_pad = tile_pad_;
        const auto input = take_or_cached(bus, 0, lane.card().device());
        auto result = run_upscale(params, lane.card().device(), input);
        JobResult output;
        output.content_type = "image/png";
        output.bytes = std::move(result.png);
        set_job_result(std::move(output));
    }
private:
    int tile_size_, tile_pad_, tile_batch_;
};

class UpscaleHostPrepStage final : public Stage {
public:
    UpscaleHostPrepStage(const std::shared_ptr<UpscaleStage>& target,
                        EncodedImageBytes image)
        : Stage(target->job_id(), "upscale_load", SchedulingClass::Upscale, target->model_ref()),
          target_(target), image_(std::move(image)) { declare_output({0, 1}); }
    StageRole role() const override { return StageRole::Prep; }
    bool prep_is_warm() const override { return global_upscaler_cache().is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("upscale preparation lost its target stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(global_upscaler_cache().prepare(model_ref().label));
        auto image = decode_image_bytes(image_, false);
        if (image.dim() != 3 || image.size(2) < 3)
            throw std::invalid_argument("upscale needs an RGB image");
        auto rgb = image.slice(2, 0, 3).to(torch::kFloat32).div_(255.0f)
            .permute({2, 0, 1}).unsqueeze(0).contiguous();
        target->set_host_preparation(std::move(storage));
        bus.publish(id(), 0, std::move(rgb), torch::Device(torch::kCPU));
        image_.reset();
    }
private:
    std::weak_ptr<UpscaleStage> target_;
    EncodedImageBytes image_;
};

}  // namespace

std::vector<std::shared_ptr<Stage>> TagJob::decompose(const StageDecomposerCtx&) {
    auto tag = std::make_shared<TagStage>(id(), tagger_, threshold_, top_k_);
    auto prepare = std::make_shared<TagHostPrepStage>(tag, std::move(image_));
    return {std::move(prepare), std::move(tag)};
}

BgremoveJob::BgremoveJob(JobId id, ModelRef bgrem,
                         EncodedImageBytes image_bytes,
                         std::string output_format)
    : Job(std::move(id), JobKind::Bgremove, SchedulingClass::Bgremove),
      bgrem_(std::move(bgrem)),
      image_(std::move(image_bytes)),
      output_format_(std::move(output_format)) {}

void BgremoveJob::fund_request_storage() {
    fund_encoded_image(image_, ModelType::of(bgrem_));
}


std::vector<std::shared_ptr<Stage>> BgremoveJob::decompose(const StageDecomposerCtx&) {
    auto remove = std::make_shared<BgremoveStage>(id(), bgrem_);
    auto prepare = std::make_shared<BgremoveHostPrepStage>(remove, std::move(image_));
    auto finalize = std::make_shared<BgremoveFinalizeStage>(id(), bgrem_, std::move(output_format_));
    return {std::move(prepare), std::move(remove), std::move(finalize)};
}

EmbedJob::EmbedJob(JobId id, ModelRef tower, EncodedImageBytes image_bytes, int max_soft_tokens, bool exclusive)
    : Job(std::move(id), JobKind::Embed, SchedulingClass::Embed),
      tower_(std::move(tower)), image_(std::move(image_bytes)),
      max_soft_tokens_(max_soft_tokens), exclusive_(exclusive) {}

void EmbedJob::fund_request_storage() {
    fund_encoded_image(image_, ModelType::of(tower_));
}

std::vector<std::shared_ptr<Stage>> EmbedJob::decompose(const StageDecomposerCtx&) {
    auto encode = std::make_shared<EmbedStage>(id(), tower_, max_soft_tokens_);
    auto prepare = std::make_shared<EmbedHostPrepStage>(encode, std::move(image_), max_soft_tokens_);
    return {std::move(prepare), std::move(encode)};
}

TextEmbedJob::TextEmbedJob(JobId id, ModelRef embedder, EncodedImageBytes text)
    : Job(std::move(id), JobKind::Embed, SchedulingClass::Embed),
      embedder_(std::move(embedder)), text_(std::move(text)) {}

void TextEmbedJob::fund_request_storage() {
    fund_encoded_image(text_, ModelType::of(embedder_));
}

std::vector<std::shared_ptr<Stage>> TextEmbedJob::decompose(const StageDecomposerCtx&) {
    auto encode = std::make_shared<TextEmbedStage>(id(), embedder_);
    auto prepare = std::make_shared<TextEmbedHostPrepStage>(encode, std::move(text_));
    return {std::move(prepare), std::move(encode)};
}

UpscaleJob::UpscaleJob(JobId id, ModelRef upscaler,
                       EncodedImageBytes image_bytes,
                       int tile_size_override, int tile_pad,
                       int tile_batch_override)
    : Job(std::move(id), JobKind::Upscale, SchedulingClass::Upscale),
      upscaler_(std::move(upscaler)),
      image_(std::move(image_bytes)),
      tile_size_override_(tile_size_override),
      tile_pad_(tile_pad),
      tile_batch_override_(tile_batch_override) {}

void UpscaleJob::fund_request_storage() {
    fund_encoded_image(image_, ModelType::of(upscaler_));
}


std::vector<std::shared_ptr<Stage>> UpscaleJob::decompose(const StageDecomposerCtx&) {
    auto upscale = std::make_shared<UpscaleStage>(id(), upscaler_, tile_size_override_,
        tile_pad_, tile_batch_override_);
    auto preparation = std::make_shared<UpscaleHostPrepStage>(upscale, std::move(image_));
    return {std::move(preparation), std::move(upscale)};
}

// ============================================================================
// GenerateJob (composite)
// ============================================================================

GenerateJob::GenerateJob(JobId id, ModelFamily family, GenerateParams params)
    : GenerateJob(std::move(id), JobKind::Generate,
          (params.hires_upscale > 1.0 ? SchedulingClass::GenerateHires
                                      : SchedulingClass::Generate),
          family, std::move(params)) {}

GenerateJob::GenerateJob(JobId id, JobKind kind, SchedulingClass scheduling,
                         ModelFamily family, GenerateParams params)
    : Job(std::move(id), kind, scheduling),
      family_(family), params_(std::move(params)) {
    requested_width_ = params_.width;
    requested_height_ = params_.height;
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
    if (family_ == ModelFamily::SDXL) {
        constexpr int kMaxEdge = 8192;
        const auto round8 = [kMaxEdge](int value) {
            value = std::clamp(value, 1, kMaxEdge);
            return std::max(8, ((value + 4) / 8) * 8);
        };
        params_.width = round8(params_.width);
        params_.height = round8(params_.height);
    }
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

void GenerateJob::fund_request_storage() {
    const auto type = ModelType{family_, ModelRole::Checkpoint};
    fund_encoded_image(params_.init_image, type);
    fund_encoded_image(params_.end_image, type);
    fund_encoded_image(params_.init_mask, type);
    for (auto& image : params_.ref_images) fund_encoded_image(image, type);
}

void GenerateJob::release_request_storage() noexcept {
    params_.init_image.release_storage();
    params_.end_image.release_storage();
    params_.init_mask.release_storage();
    for (auto& image : params_.ref_images) image.release_storage();
}

bool GenerateJob::stage_consumes_request_storage(
    std::string_view op, bool preparation_stage) const {
    // SDXL enhance decodes the supplied image directly as an independent CPU
    // root so it can overlap text preparation. Every other encoded-image read
    // is inside an explicit host-preparation stage.
    return preparation_stage || (family_ == ModelFamily::SDXL && op == "sdxl_enhance_source");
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

namespace {
foxburrow::Dispatcher* g_disp_for_gen = nullptr;
}
void set_dispatcher_for_generate(foxburrow::Dispatcher* d) { g_disp_for_gen = d; }
foxburrow::Dispatcher* dispatcher_for_generate()           { return g_disp_for_gen; }

}  // namespace foxburrow
