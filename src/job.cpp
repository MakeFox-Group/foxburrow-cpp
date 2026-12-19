#include "foxburrow/failure.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/job_wait_clock.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/model_cache.hpp"

#include <limits>
#include <openssl/rand.h>   // result delivery secrets (next_result_secret)
#include <array>

#include "foxburrow/config.hpp"     // DefaultsConfig / GpuConfig
#include "foxburrow/stage_resource_plan.hpp"   // card_gpu_config
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/job.hpp"        // legacy TagParams etc.
#include "foxburrow/stage_decomposer.hpp"    // legacy GenerateParams + GeneratedImage
#include "foxburrow/png_writer.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/upscaler_kind.hpp"
#include "foxburrow/tagger_kind.hpp"
#include "foxburrow/bgremover_kind.hpp"
#include "foxburrow/embed_local.hpp"   // kInvalidImage
#include "foxburrow/embedder_kind.hpp"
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

#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {
struct JobKindWord {
    JobKind          kind;
    std::string_view word;
};
constexpr std::array<JobKindWord, 6> kJobKindWords{{
    {JobKind::Generate, "generate"},
    {JobKind::Upscale,  "upscale"},
    {JobKind::Tag,      "tag"},
    {JobKind::Bgremove, "bgremove"},
    {JobKind::Embed,    "embed"},
    {JobKind::Train,    "train"},
}};
// (by index: the enum's own order, checked)
constexpr std::array<std::string_view, 6> kJobStateWords{"queued", "assigned", "running", "done", "failed",
                                                         "cancelled"};
static_assert(static_cast<std::size_t>(JobState::Cancelled) + 1 == kJobStateWords.size(),
              "kJobStateWords: one word per JobState, in enum order");
}  // namespace

std::string_view to_wire(JobKind kind) {
    for (const auto& row : kJobKindWords)
        if (row.kind == kind) return row.word;
    return "unknown";
}

std::optional<JobKind> job_kind_from_wire(std::string_view word) {
    for (const auto& row : kJobKindWords)
        if (row.word == word) return row.kind;
    return std::nullopt;
}

std::string_view to_wire(JobState state) {
    const auto index = static_cast<std::size_t>(state);
    return index < kJobStateWords.size() ? kJobStateWords[index] : std::string_view("unknown");
}

std::optional<JobState> job_state_from_wire(std::string_view word) {
    for (std::size_t index = 0; index < kJobStateWords.size(); ++index)
        if (kJobStateWords[index] == word) return static_cast<JobState>(index);
    return std::nullopt;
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
    wait_clock_ = std::make_shared<JobWaitClock>(timings_.submitted_at);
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
    const bool terminal = s == JobState::Done || s == JobState::Failed || s == JobState::Cancelled;
    {
        // Serialize competing writers and timing readers. Publishing an atomic
        // state alone cannot protect speculative ordinary timestamp writes.
        std::lock_guard lk(mu_);
        if (!transition_locked_(s, released)) return false;
        // (with the terminal state, inside the one section: the clock's mutex is a leaf)
        if (terminal) wait_clock_->freeze(std::chrono::steady_clock::now());
    }
    // Releasing the final reference can free GiB of host storage. Do that
    // outside mu_, after the terminal transition prevents new holds.
    if (terminal) {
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

bool Job::fail(Failure failure) {
    std::vector<std::shared_ptr<void>> released;
    {
        std::lock_guard lk(mu_);
        const auto cur = state_.load(std::memory_order_relaxed);
        if (cur == JobState::Done || cur == JobState::Failed || cur == JobState::Cancelled)
            return false;
        failure_ = std::move(failure);
        transition_locked_(JobState::Failed, released);
        wait_clock_->freeze(std::chrono::steady_clock::now());
    }
    terminal_cv_.notify_all();
    if (Gpus::initialised()) Gpus::instance().mark_job_reservations_terminal(id_, attempt_id_);
    return true;
}

Job::TerminalSnapshot Job::terminal_snapshot() const {
    std::lock_guard lk(mu_);
    return {state_.load(std::memory_order_relaxed), failure_.message, failure_.reason, timings_};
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

void Job::set_progress(double pct) {
    if (pct < 0.0) pct = 0.0;
    if (pct > 100.0) pct = 100.0;
    progress_.store(pct, std::memory_order_release);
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
            throw PlannedBeforePreparation("tagger stage has no prepared host source");
        return storage->owners.front();
    }
    void set_token_grid(int grid_height, int grid_width) {
        grid_height_ = grid_height; grid_width_ = grid_width;
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu&, const std::vector<torch::Tensor>&) const override {
        // A TAG JOB IS NEVER PLANNED: it runs in its card's tagger seat and commits the seat's plan, made
        // once for every picture when the seat was sized (Gpu::claim_tag_stage, tagger_seat_plan).
        throw std::logic_error("a tag stage is not planned: it commits its tagger seat's plan");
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
    bool prep_is_warm() const override { return tagger_is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("tagger preparation lost its target stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        const auto owner = prepare_tagger(model_ref().label);
        storage->owners.push_back(owner);
        auto image = decode_image_bytes(image_, true);
        auto input = prepare_tagger_image(owner, image);
        image_.reset();
        target->set_token_grid(input.grid_height, input.grid_width);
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
            throw PlannedBeforePreparation("background removal stage has no prepared host source");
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
    bool prep_is_warm() const override { return bgremover_is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("background preparation lost its target stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(prepare_bgremover(model_ref().label));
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
            throw PlannedBeforePreparation("embed stage has no prepared vision tower");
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
            throw PlannedBeforePreparation("embed planning has no prepared patches");
        const auto [rows, columns] = gemma4::vision_patch_grid(resized_height_, resized_width_);
        return {embedder_resource_plan(prepared_model(), card, rows, columns)};
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto device = lane.card().device();
        gemma4::VisionInput input;
        input.patches = take_or_cached(bus, 0, device);
        input.positions = take_or_cached(bus, 1, device);
        input.rope_cos = take_or_cached(bus, 2, device);
        input.rope_sin = take_or_cached(bus, 3, device);
        const auto [rows, columns] = gemma4::vision_patch_grid(resized_height_, resized_width_);
        input.patches_high = rows;
        input.patches_wide = columns;
        const auto prepared = prepared_model();
        const auto tower = embedder_on(device, prepared->key().ref.label);
        const auto encoding = transfer_prepared_tensor(gemma4::encode_image(tower->weights(), input), torch::Device(torch::kCPU));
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
    bool prep_is_warm() const override { return embedder_is_warm(model_ref().label); }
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
            throw RequestInvalid(std::string(kInvalidImage) + e.what());
        } catch (...) {
            image_.reset();
            throw;
        }
        image_.reset();
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(prepare_embedder(model_ref().label));
        target->set_geometry(rgb.size(0), rgb.size(1), input.patches_high.traced_value() * gemma4::kVisionPatch,
                             input.patches_wide.traced_value() * gemma4::kVisionPatch);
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

// One text of a text EMBED as prepared: its tokens (the end token included),
// its UTF-8 bytes, and whether it was cut (text_embedder_tokens).
struct TextEmbedText {
    std::int64_t tokens = 0;
    std::int64_t bytes = 0;
    bool truncated = false;
};

// The most padded tokens one forward reads on `card`
// (text_embed_batch_tokens: [defaults], or the card's own).
std::int64_t text_embed_batch_tokens(const Gpu& card) {
    auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("text embed batching has no device configuration");
    return eff_text_embed_batch_tokens(card_gpu_config(card), dispatcher->defaults());
}

std::vector<std::int64_t> token_counts(const std::vector<TextEmbedText>& texts) {
    std::vector<std::int64_t> tokens;
    tokens.reserve(texts.size());
    for (const auto& text : texts) tokens.push_back(text.tokens);
    return tokens;
}

// The batch budget of the plan the running stage was admitted under: its run
// splits its texts exactly as that plan did (attention runs only the
// geometries its plan declared), whatever a config reload changed meanwhile.
std::int64_t committed_text_embed_batch_tokens() {
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("text embed runs without a committed plan");
    if (plan->text_embed_batch_tokens <= 0)
        throw std::logic_error("text embed runs under a plan with no batch budget (representation '" +
                               plan->representation + "')");
    return plan->text_embed_batch_tokens;
}

// The exact plan for texts of these token counts on `card`: their forwards
// (text_embed_forwards) run one after another, so each memory term is the
// largest forward's, the compute terms add up, and every forward's operator
// plans are declared (attention runs only geometries its stage declared).
StageResourcePlan text_embed_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                  const std::vector<std::int64_t>& tokens, std::int64_t budget) {
    if (tokens.empty()) throw std::logic_error("text embed planning has no prepared texts");
    std::optional<StageResourcePlan> merged;
    std::map<std::pair<std::size_t, std::int64_t>, StageResourcePlan> shapes;
    std::map<std::pair<std::size_t, std::int64_t>, std::uint64_t> repeats;
    for (const auto& forward : text_embed_forwards(tokens, budget)) {
        const std::pair shape{forward.size(), text_embed_padded_tokens(tokens[forward.front()])};
        if (++repeats[shape] == 1)
            shapes.emplace(shape, text_embedder_resource_plan(prepared, card, static_cast<std::int64_t>(shape.first),
                                                              shape.second));
    }
    for (auto& [shape, plan] : shapes) {
        const auto times = repeats.at(shape);
        plan.compute_ms *= static_cast<double>(times);
        plan.compute_operations *= static_cast<double>(times);
        plan.operator_invocations *= times;
        plan.once_compute_operations *= static_cast<double>(times);   // (each forward is its own plan's stage)
        plan.once_operator_invocations *= times;
        plan.forward_count *= times;
        if (!merged) {
            merged = std::move(plan);
            continue;
        }
        auto& into = *merged;
        into.activation_bytes = std::max(into.activation_bytes, plan.activation_bytes);
        into.output_bytes = std::max(into.output_bytes, plan.output_bytes);
        into.workspace_reuse_bytes = std::max(into.workspace_reuse_bytes, plan.workspace_reuse_bytes);
        into.library_workspace_bytes = std::max(into.library_workspace_bytes, plan.library_workspace_bytes);
        into.input_copy_bytes = std::max(into.input_copy_bytes, plan.input_copy_bytes);
        into.external_bytes = std::max(into.external_bytes, plan.external_bytes);
        into.transient_load_bytes = std::max(into.transient_load_bytes, plan.transient_load_bytes);
        into.compute_ms += plan.compute_ms;
        into.compute_operations += plan.compute_operations;
        into.operator_invocations += plan.operator_invocations;
        into.once_compute_operations += plan.once_compute_operations;
        into.once_operator_invocations += plan.once_operator_invocations;
        into.forward_count += plan.forward_count;
        const auto unite = [](auto& to, const auto& from) {
            for (const auto& item : from)
                if (std::find(to.begin(), to.end(), item) == to.end()) to.push_back(item);
        };
        unite(into.attention_plans, plan.attention_plans);
        unite(into.convolution_plans, plan.convolution_plans);
        unite(into.nvfp4_plans, plan.nvfp4_plans);
        unite(into.sage_plans, plan.sage_plans);
        unite(into.workspace_prewarm, plan.workspace_prewarm);
    }
    merged->text_embed_batch_tokens = budget;
    return std::move(*merged);
}

// The vectors of texts given as their token rows ([tokens] int64 each, on the
// host), in their order: [width] fp32 each on the host. Each forward pads its
// rows (text_embed_padded_tokens of its longest) with the end token, after
// every row's own end token. `budget`: the one the stage was planned with.
std::vector<torch::Tensor> text_embed_rows(Lane& lane, const std::shared_ptr<ModelBase>& prepared,
                                           const std::vector<torch::Tensor>& rows, std::int64_t budget) {
    const auto device = lane.card().device();
    auto embedder = text_embedder_on(device, prepared->key().ref.label);
    std::vector<std::int64_t> tokens;
    tokens.reserve(rows.size());
    for (const auto& row : rows) tokens.push_back(row.size(0));
    std::vector<torch::Tensor> vectors(rows.size());
    for (const auto& forward : text_embed_forwards(tokens, budget)) {
        const auto batch = static_cast<std::int64_t>(forward.size());
        auto ids = torch::full({batch, text_embed_padded_tokens(tokens[forward.front()])}, kTextEmbedEndToken,
                               torch::TensorOptions().dtype(torch::kLong));
        auto last = torch::empty({batch}, torch::TensorOptions().dtype(torch::kLong));
        auto* last_data = last.data_ptr<std::int64_t>();
        for (std::int64_t row = 0; row < batch; ++row) {
            const auto index = forward[static_cast<std::size_t>(row)];
            ids[row].narrow(0, 0, tokens[index]).copy_(rows[index]);
            last_data[row] = tokens[index] - 1;
        }
        const auto started = std::chrono::steady_clock::now();
        const auto out = transfer_prepared_tensor(
            text_embed(embedder, transfer_prepared_tensor(ids, device), transfer_prepared_tensor(last, device)),
            torch::Device(torch::kCPU)).contiguous();
        spdlog::info("[text-embed] {} cuda={} forward of {}x{} tokens in {:.1f} ms", prepared->key().ref.label,
                     lane.card().cuda_index(), batch, ids.size(1),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
        for (std::int64_t row = 0; row < batch; ++row) vectors[forward[static_cast<std::size_t>(row)]] = out[row];
    }
    return vectors;
}

// A text EMBED's result: `list` (the request's `texts`), [N, width] and each
// text's preprocessing; else (its `text`) [width] and the one text's.
JobResult text_embed_result(const std::shared_ptr<ModelBase>& prepared, const std::vector<TextEmbedText>& texts,
                            bool list, const std::vector<torch::Tensor>& vectors) {
    if (vectors.size() != texts.size() || vectors.empty())
        throw std::logic_error("text embed result does not match its texts");
    const auto width = vectors.front().size(0);
    JobResult result;
    result.content_type = "application/octet-stream";
    result.bytes.reserve(vectors.size() * static_cast<std::size_t>(width) * sizeof(float));
    for (const auto& vector : vectors) {
        const auto* bytes = static_cast<const std::uint8_t*>(vector.data_ptr());
        result.bytes.insert(result.bytes.end(), bytes, bytes + vector.nbytes());
    }
    const auto preprocessing = [](const TextEmbedText& text) {
        return nlohmann::json{{"tokens", text.tokens}, {"bytes", text.bytes}, {"truncated", text.truncated}};
    };
    nlohmann::json shared{{"max_tokens", kTextEmbedMaxTokens}, {"pooling", "last_token"}, {"normalized", true}};
    nlohmann::json shape;
    if (list) {
        shape = {static_cast<std::int64_t>(vectors.size()), width};
        shared["texts"] = nlohmann::json::array();
        for (const auto& text : texts) shared["texts"].push_back(preprocessing(text));
    } else {
        shape = {width};
        shared.update(preprocessing(texts.front()));
    }
    result.meta = nlohmann::json{
        {"kind", "text"},
        {"shape", std::move(shape)},
        {"dtype", "f32"},
        {"byte_order", "little"},
        {"encoder", text_embedder_identity(prepared)},
        {"model", prepared->key().ref.label},
        {"preprocessing", std::move(shared)}}.dump();
    return result;
}

// A text EMBED's GPU stage: the text embedder over the texts' tokens, in as
// few forwards as text_embed_batch_tokens allows, under the plan for exactly
// those; the vectors are copied to the host and are the job's result. Peers
// waiting beside it on the same embedder may run in its forwards
// (TextEmbedComposite).
class TextEmbedStage final : public Stage {
public:
    TextEmbedStage(JobId jid, ModelRef model, bool list)
        : Stage(std::move(jid), "embed", SchedulingClass::Embed, std::move(model)), list_(list) {
        declare_input(OutputRef{0, 0});
    }
    std::shared_ptr<ModelBase> prepared_model() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1)
            throw PlannedBeforePreparation("text embed stage has no prepared text embedder");
        return storage->owners.front();
    }
    // Its prepared embedder's key; none once its preparation is released.
    std::optional<ContentKey> prepared_key() const {
        const auto storage = retain_host_preparation();
        if (!storage || storage->owners.size() != 1) return std::nullopt;
        return storage->owners.front()->key();
    }
    bool list() const noexcept { return list_; }
    // Written by the preparation thread before it publishes; read by the
    // planning and running threads (under the mutex: no ordering is assumed
    // from the bus).
    void set_texts(std::vector<TextEmbedText> texts) {
        std::lock_guard lock(texts_mutex_);
        texts_ = std::move(texts);
    }
    std::vector<TextEmbedText> texts() const {
        std::lock_guard lock(texts_mutex_);
        return texts_;
    }
    // The texts' token rows, from the preparation's one flat tensor.
    std::vector<torch::Tensor> take_rows(StageBus& bus) {
        const auto flat = take_or_cached(bus, 0, torch::Device(torch::kCPU));
        const auto texts = this->texts();
        std::vector<torch::Tensor> rows;
        rows.reserve(texts.size());
        std::int64_t offset = 0;
        for (const auto& text : texts) {
            rows.push_back(flat.narrow(0, offset, text.tokens));
            offset += text.tokens;
        }
        if (offset != flat.size(0)) throw std::logic_error("text embed tokens do not match their texts");
        return rows;
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        const auto storage = retain_host_preparation();
        return storage && !storage->owners.empty()
            ? std::vector<ContentKey>{storage->owners.front()->key()} : std::vector<ContentKey>{};
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        return {text_embed_plan(prepared_model(), card, token_counts(texts()), text_embed_batch_tokens(card))};
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto prepared = prepared_model();
        const auto vectors = text_embed_rows(lane, prepared, take_rows(bus), committed_text_embed_batch_tokens());
        set_job_result(text_embed_result(prepared, texts(), list_, vectors));
    }
private:
    const bool list_;
    mutable std::mutex texts_mutex_;
    std::vector<TextEmbedText> texts_;
};

// Text EMBED stages of several jobs on one embedder as ONE stage: their texts
// in shared forwards, each job's vectors its own result. Built by the scheduler
// before placement, as an SDXL denoise cohort is.
class TextEmbedComposite final : public Stage {
public:
    TextEmbedComposite(std::vector<std::shared_ptr<TextEmbedStage>> members, std::vector<std::uint64_t> epochs)
        : Stage(members.front()->job_id(), members.front()->op_tag(), members.front()->sched_class(),
                members.front()->model_ref()),
          members_(std::move(members)), epochs_(std::move(epochs)) {
        if (members_.size() < 2 || members_.size() != epochs_.size())
            throw std::invalid_argument("invalid text embed composite");
        std::string cohort_id = members_.front()->id() + "~text-embed-cohort";
        for (const auto& member : members_) cohort_id += ":" + member->id();
        set_id(std::move(cohort_id));
        set_attempt_id(members_.front()->attempt_id());
        set_model_identity(members_.front()->model_identity());
        if (!set_state(StageState::Ready)) throw std::logic_error("cannot ready text embed composite");
    }
    std::vector<std::shared_ptr<Stage>> composite_members() const override {
        return {members_.begin(), members_.end()};
    }
    std::vector<std::uint64_t> composite_claim_epochs() const override { return epochs_; }
    std::vector<StageExecutionMember> execution_members() const override {
        std::vector<StageExecutionMember> result;
        for (const auto& member : members_) result.push_back({member->id(), member->job_id(), member->attempt_id()});
        return result;
    }
    std::vector<torch::Tensor> retained_inputs(const StageBus& bus) const override {
        std::vector<torch::Tensor> result;
        for (const auto& member : members_) {
            auto inputs = member->retained_inputs(bus);
            result.insert(result.end(), inputs.begin(), inputs.end());
        }
        return result;
    }
    std::vector<std::shared_ptr<PreparedHostStorage>> retain_host_preparations() const override {
        std::vector<std::shared_ptr<PreparedHostStorage>> result;
        std::unordered_set<const PreparedHostStorage*> seen;
        for (const auto& member : members_)
            for (auto& storage : member->retain_host_preparations())
                if (storage && seen.insert(storage.get()).second) result.push_back(std::move(storage));
        return result;
    }
    std::vector<ContentKey> keep_set(const Gpu& card) const override { return members_.front()->keep_set(card); }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        std::vector<std::int64_t> tokens;
        for (const auto& member : members_)
            for (const auto& text : member->texts()) tokens.push_back(text.tokens);
        return {text_embed_plan(members_.front()->prepared_model(), card, tokens, text_embed_batch_tokens(card))};
    }
    void run(Lane& lane, StageBus& bus) override {
        // Every member's texts run, as planned (the forwards' shapes are the
        // plan's): a member cancelled meanwhile whose rows are gone runs as
        // rows of its texts' lengths, and its vectors are dropped.
        const auto live = [](const Stage& member) { return !member.withdrawn(); };
        std::vector<torch::Tensor> rows;
        std::vector<std::pair<std::size_t, std::size_t>> spans(members_.size(), {0, 0});
        for (std::size_t i = 0; i < members_.size(); ++i) {
            std::vector<torch::Tensor> own;
            try {
                own = members_[i]->take_rows(bus);
            } catch (...) {
                if (live(*members_[i])) throw;
                for (const auto& text : members_[i]->texts())
                    own.push_back(torch::full({text.tokens}, kTextEmbedEndToken,
                                              torch::TensorOptions().dtype(torch::kLong)));
            }
            spans[i] = {rows.size(), own.size()};
            rows.insert(rows.end(), std::make_move_iterator(own.begin()), std::make_move_iterator(own.end()));
        }
        spdlog::info("[text-embed-cohort] physical_stage={} jobs={} texts={} cuda={}", id(), members_.size(),
                     rows.size(), lane.card().cuda_index());
        const auto prepared = members_.front()->prepared_model();
        const auto vectors = text_embed_rows(lane, prepared, rows, committed_text_embed_batch_tokens());
        for (std::size_t i = 0; i < members_.size(); ++i) {
            const auto [first, count] = spans[i];
            if (count == 0 || !live(*members_[i])) continue;
            members_[i]->set_job_result(text_embed_result(
                prepared, members_[i]->texts(), members_[i]->list(),
                {vectors.begin() + static_cast<std::ptrdiff_t>(first),
                 vectors.begin() + static_cast<std::ptrdiff_t>(first + count)}));
        }
    }
private:
    std::vector<std::shared_ptr<TextEmbedStage>> members_;
    std::vector<std::uint64_t> epochs_;
};

// A text EMBED's CPU preparation: the embedder's host master, and the texts'
// tokens as the embedder reads them (text_embedder_tokens), published as one
// flat [all tokens] tensor.
class TextEmbedHostPrepStage final : public Stage {
public:
    TextEmbedHostPrepStage(const std::shared_ptr<TextEmbedStage>& target, EncodedImageBytes texts,
                           std::vector<std::size_t> sizes)
        : Stage(target->job_id(), "embed_load", SchedulingClass::Embed, target->model_ref()),
          target_(target), texts_(std::move(texts)), sizes_(std::move(sizes)) {
        declare_output({0, 1});
    }
    StageRole role() const override { return StageRole::Prep; }
    bool prep_is_warm() const override { return text_embedder_is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("text embed preparation lost its target stage");
        std::vector<std::int64_t> ids;
        std::vector<TextEmbedText> texts;
        auto storage = std::make_shared<PreparedHostStorage>();
        try {
            storage->owners.push_back(prepare_text_embedder(model_ref().label));
            const auto* data = reinterpret_cast<const char*>(texts_.data());
            std::size_t offset = 0;
            texts.reserve(sizes_.size());
            for (const auto size : sizes_) {
                if (offset + size > texts_.size()) throw std::logic_error("text embed texts overrun their bytes");
                TextEmbedText text;
                const auto own = text_embedder_tokens(storage->owners.front(), std::string(data + offset, size),
                                                      text.truncated);
                text.tokens = static_cast<std::int64_t>(own.size());
                text.bytes = static_cast<std::int64_t>(size);
                ids.insert(ids.end(), own.begin(), own.end());
                texts.push_back(text);
                offset += size;
            }
        } catch (...) {
            texts_.reset();
            throw;
        }
        // (the texts' bytes released on every path once read)
        texts_.reset();
        target->set_texts(std::move(texts));
        target->set_host_preparation(std::move(storage));
        auto tensor = torch::tensor(ids, torch::TensorOptions().dtype(torch::kLong)).contiguous();
        bus.publish(id(), 0, std::move(tensor), torch::Device(torch::kCPU));
    }
private:
    std::weak_ptr<TextEmbedStage> target_;
    EncodedImageBytes texts_;
    std::vector<std::size_t> sizes_;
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
            throw PlannedBeforePreparation("upscale stage has no prepared model source");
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
            throw PlannedBeforePreparation("upscale planning has no prepared image");
        auto* dispatcher = dispatcher_for_generate();
        if (!dispatcher) throw std::logic_error("upscale planning has no device configuration");
        const int batch = tile_batch_ > 0 ? tile_batch_ : std::max(1,
            eff_upscale_tile_batch(card_gpu_config(card), dispatcher->defaults()));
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
    bool prep_is_warm() const override { return upscaler_is_warm(model_ref().label); }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus& bus) override {
        const auto target = target_.lock();
        if (!target) throw std::logic_error("upscale preparation lost its target stage");
        auto storage = std::make_shared<PreparedHostStorage>();
        storage->owners.push_back(prepare_upscaler(model_ref().label));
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

TextEmbedJob::TextEmbedJob(JobId id, ModelRef embedder, EncodedImageBytes texts, std::vector<std::size_t> sizes,
                           bool list)
    : Job(std::move(id), JobKind::Embed, SchedulingClass::Embed),
      embedder_(std::move(embedder)), texts_(std::move(texts)), sizes_(std::move(sizes)), list_(list) {}

void TextEmbedJob::fund_request_storage() {
    fund_encoded_image(texts_, ModelType::of(embedder_));
}

std::vector<std::shared_ptr<Stage>> TextEmbedJob::decompose(const StageDecomposerCtx&) {
    auto encode = std::make_shared<TextEmbedStage>(id(), embedder_, list_);
    auto prepare = std::make_shared<TextEmbedHostPrepStage>(encode, std::move(texts_), sizes_);
    return {std::move(prepare), std::move(encode)};
}

bool text_embed_fusion_candidate(const std::shared_ptr<Stage>& stage) {
    const auto text = std::dynamic_pointer_cast<TextEmbedStage>(stage);
    return text && text->state() == StageState::Ready && text->retain_host_preparation() && !text->texts().empty();
}

bool text_embed_fusion_compatible(const std::shared_ptr<Stage>& left, const std::shared_ptr<Stage>& right) {
    if (!text_embed_fusion_candidate(left) || !text_embed_fusion_candidate(right)) return false;
    // (a preparation released meanwhile: not compatible, rather than thrown)
    const auto a = std::static_pointer_cast<TextEmbedStage>(left)->prepared_key();
    const auto b = std::static_pointer_cast<TextEmbedStage>(right)->prepared_key();
    return a && b && *a == *b;
}

std::vector<std::int64_t> text_embed_token_counts(const std::shared_ptr<Stage>& stage) {
    const auto text = std::dynamic_pointer_cast<TextEmbedStage>(stage);
    if (!text) throw std::invalid_argument("non-text stage in a text embed cohort");
    return token_counts(text->texts());
}

std::int64_t text_embed_card_batch_tokens(const Gpu& card) {
    return text_embed_batch_tokens(card);
}

std::shared_ptr<Stage> make_text_embed_composite(std::vector<std::shared_ptr<Stage>> members,
                                                 std::vector<std::uint64_t> claim_epochs) {
    std::vector<std::shared_ptr<TextEmbedStage>> texts;
    texts.reserve(members.size());
    for (auto& member : members) {
        auto cast = std::dynamic_pointer_cast<TextEmbedStage>(member);
        if (!cast) throw std::invalid_argument("non-text stage in a text embed cohort");
        texts.push_back(std::move(cast));
    }
    return std::make_shared<TextEmbedComposite>(std::move(texts), std::move(claim_epochs));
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
          (params.wants_hires() ? SchedulingClass::GenerateHires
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
    // divisibility the hires formula below gives (the nearest 16), so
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
        && params_.wants_hires()) {
        // (the HTTP boundary already rejects an out-of-range width*hires with a 400; the clamps here
        // guard any other construction path)
        // The size is the one hires formula's (pipeline.cpp hires_ratio_size, the nearest 16 here as the
        // nearest 64 for SDXL and 16 for Anima and MOSS), then held inside the edge limit on the grid.
        constexpr int kMaxEdge = 8192;
        params_.width = std::clamp(params_.width, 1, kMaxEdge);
        params_.height = std::clamp(params_.height, 1, kMaxEdge);
        const auto [width, height] = hires_ratio_size(params_, 16);
        params_.width = std::clamp(width, 16, kMaxEdge);
        params_.height = std::clamp(height, 16, kMaxEdge);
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

std::vector<std::pair<std::string, std::int64_t>> GenerateJob::probe_shape() const {
    if (family_ != ModelFamily::SDXL && family_ != ModelFamily::Moss && family_ != ModelFamily::Anima) return {};
    if (!params_.init_image.empty() || !params_.init_mask.empty()) return {};
    if (params_.width <= 0 || params_.height <= 0 || params_.steps <= 0) return {};
    // (Anima's and MOSS's prepared prompts carry their step schedule, PreparedAnimaText::base and
    // PreparedMossSchedule::steps: the job's own steps are the only ones its denoise can be planned at. Four
    // Anima probes of another step count failed on that, glucose 12-18, T8; MOSS has no such check and would
    // have planned a sigma schedule of the probe's steps around forwards of the job's. Their canvas alone is
    // their shape; SDXL's schedule is parsed from the request, the probe's.)
    if (family_ != ModelFamily::SDXL) return {{"width", params_.width}, {"height", params_.height}};
    return {{"width", params_.width}, {"height", params_.height}, {"steps", params_.steps}};
}

void apply_probe_shape(GenerateParams& request) {
    const auto* probe = plan::PlanProbeScope::current();
    if (!probe) return;
    for (const auto& [name, value] : probe->shape) {
        if (value <= 0 || value > std::numeric_limits<int>::max()) throw plan::PlanProbeRefused("unknown_symbol");
        if (name == "width") request.width = static_cast<int>(value);
        else if (name == "height") request.height = static_cast<int>(value);
        else if (name == "steps") request.steps = static_cast<int>(value);
        else throw plan::PlanProbeRefused("unknown_symbol");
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
        case ModelFamily::Moss:   sk = ModelSubkind::MossDit;     break;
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
    return stages;
}

namespace {
foxburrow::Dispatcher* g_disp_for_gen = nullptr;
}
void set_dispatcher_for_generate(foxburrow::Dispatcher* d) { g_disp_for_gen = d; }
foxburrow::Dispatcher* dispatcher_for_generate()           { return g_disp_for_gen; }

}  // namespace foxburrow
