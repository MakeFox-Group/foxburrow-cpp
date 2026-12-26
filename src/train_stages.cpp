// Training job stages. See train_job.hpp for how a training job relates to a
// generation job, and train_state.hpp for the trainable state.

#include "foxburrow/cuda_arena.hpp"   // fb::TracedPoolGrowth
#include "foxburrow/pixel_encoding.hpp"
#include "foxburrow/safetensors.hpp"   // master_from_file
#include "foxburrow/failure.hpp"
#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/train_job.hpp"

#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/diffusion_text_model.hpp"   // the text encoder's shape twin (Anima's `te` target)
#include "foxburrow/anima_text.hpp"
#include "foxburrow/cosmos_dit.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_graph_session.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/image_family_resource_plan.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/scheduler_driver.hpp"   // request_pass: a tagger withheld from inside planning
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/sdxl_helpers.hpp"
#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/sdxl_resource_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/stage_decomposers.hpp"
#include "foxburrow/thread_guard.hpp"
#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_autograd.hpp"
#include "foxburrow/train_loss.hpp"
#include "foxburrow/train_state.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/vae_tile_selector.hpp"
#include "foxburrow/weight_source.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/work_queue.hpp"

#include <ATen/Context.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/autograd/autograd.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <thread>

namespace foxburrow {

std::vector<std::string> train_caption_variants(const TrainParams& params, const TrainImage& image,
                                                std::uint64_t image_index);

GenerateParams train_base_request(const TrainParams& params) {
    GenerateParams request;
    request.ns = params.ns;
    request.model = params.model;
    request.width = params.resolution;
    request.height = params.resolution;
    request.steps = 1;
    request.seed = static_cast<std::int64_t>(params.seed & 0x7fffffffffffffffULL);
    return request;
}

TrainJob::TrainJob(JobId id, TrainParams params, std::shared_ptr<const TrainDataset> dataset,
                   std::int64_t resume_step)
    : GenerateJob(std::move(id), JobKind::Train, SchedulingClass::Train, params.family,
                  train_base_request(params)),
      train_(std::move(params)), run_(std::make_shared<TrainRun>()), resume_step_(resume_step) {
    run_->dataset = std::move(dataset);
    if (resume_step_ < 0 || resume_step_ > static_cast<std::int64_t>(run_->dataset->steps.size()))
        throw std::runtime_error("the committed training state is beyond this request's schedule");
    // The request's own figure; else the target segment time over the step
    // time last observed for this kind of step; else the configured count.
    const auto& tuning = training_tuning();
    if (train_.segment_steps > 0) {
        segment_steps_ = train_.segment_steps;
    } else if (const double observed = observed_train_step_ms(train_); observed > 0.0) {
        segment_steps_ = static_cast<int>(std::clamp(
            tuning.segment_target_seconds * 1000.0 / observed, 1.0, 1000000.0));
    } else {
        segment_steps_ = std::max(1, tuning.segment_steps);
    }
}

struct TrainSaver::State {
    struct Piece { std::string name; std::function<void()> work; };
    std::mutex mu;
    std::condition_variable changed;
    std::deque<Piece> waiting;
    bool working = false, stopping = false;
};

TrainSaver::TrainSaver() : state_(std::make_shared<State>()) {
    thread_ = std::thread([state = state_] {
        for (;;) {
            State::Piece piece;
            {
                std::unique_lock lock(state->mu);
                state->changed.wait(lock, [&] { return state->stopping || !state->waiting.empty(); });
                // (what was given is finished before it stops)
                if (state->waiting.empty()) return;
                piece = std::move(state->waiting.front());
                state->waiting.pop_front();
                state->working = true;
            }
            guarded_iteration("train-saver", piece.work);
            // (the piece goes, with whatever it held, before the saver says it is idle)
            piece = {};
            {
                std::lock_guard lock(state->mu);
                state->working = false;
            }
            state->changed.notify_all();
        }
    });
}

TrainSaver::~TrainSaver() {
    {
        std::lock_guard lock(state_->mu);
        state_->stopping = true;
    }
    state_->changed.notify_all();
    if (std::this_thread::get_id() == thread_.get_id()) thread_.detach();
    else if (thread_.joinable()) thread_.join();
}

void TrainSaver::post(std::function<void()> work, const std::string& replaces) {
    {
        std::lock_guard lock(state_->mu);
        if (!replaces.empty())
            std::erase_if(state_->waiting, [&](const State::Piece& piece) { return piece.name == replaces; });
        state_->waiting.push_back({replaces, std::move(work)});
    }
    state_->changed.notify_all();
}

void TrainSaver::drain() {
    std::unique_lock lock(state_->mu);
    state_->changed.wait(lock, [&] { return state_->waiting.empty() && !state_->working; });
}

namespace {
std::filesystem::path train_saved_path(const std::string& job_id) {
    return train_job_directory(job_id) / "saved.json";
}
}  // namespace

void write_train_saved(const std::string& job_id, const std::vector<TrainRun::Saved>& saved) {
    nlohmann::json list = nlohmann::json::array();
    for (const auto& entry : saved)
        list.push_back({{"tag", entry.tag}, {"sha256", entry.sha256}, {"epoch", entry.epoch},
                        {"step", entry.step}, {"bytes", entry.bytes}});
    const auto path = train_saved_path(job_id);
    std::filesystem::create_directories(path.parent_path());
    // Written whole beside, made durable, then put in place: a burrow stopped
    // in the middle leaves the list as it was. Under a name of this write's
    // own: two attempts of one job may each be saving (the paused LoRA of the
    // one that is ending, the first epoch of the one that follows).
    static std::atomic<std::uint64_t> sequence{0};
    auto beside = path;
    beside += "." + std::to_string(::getpid()) + "." + std::to_string(sequence.fetch_add(1)) + ".new";
    const auto text = list.dump();
    const int fd = ::open(beside.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("cannot write the list of saved LoRAs");
    bool written = true;
    for (std::size_t done = 0; written && done < text.size();) {
        const auto wrote = ::write(fd, text.data() + done, text.size() - done);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) written = false;
        else done += static_cast<std::size_t>(wrote);
    }
    written = written && ::fsync(fd) == 0;
    ::close(fd);
    std::error_code error;
    if (written) std::filesystem::rename(beside, path, error);
    if (!written || error) {
        std::filesystem::remove(beside, error);
        throw std::runtime_error("cannot write the list of saved LoRAs");
    }
    // (the new name is on disk once its directory is: without this the list
    // is whole in the file and may still be the old one after a power loss)
    if (const int directory = ::open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        directory >= 0) {
        (void)::fsync(directory);
        ::close(directory);
    }
}

void forget_train_saved(const std::string& job_id) {
    std::error_code ignored;
    std::filesystem::remove(train_saved_path(job_id), ignored);
}

std::vector<TrainRun::Saved> read_train_saved(const std::string& job_id) {
    std::vector<TrainRun::Saved> saved;
    try {
        std::ifstream in(train_saved_path(job_id), std::ios::binary);
        if (!in) return saved;
        const auto list = nlohmann::json::parse(in);
        if (!list.is_array()) return saved;
        for (const auto& entry : list) {
            TrainRun::Saved one;
            one.tag = entry.at("tag").get<std::string>();
            one.sha256 = entry.at("sha256").get<std::string>();
            one.epoch = entry.at("epoch").get<int>();
            one.step = entry.at("step").get<std::int64_t>();
            one.bytes = entry.at("bytes").get<std::size_t>();
            saved.push_back(std::move(one));
        }
    } catch (const std::exception& error) {
        // (a list that cannot be read is a list of nothing: the run goes on,
        // and saves what it saves from here)
        spdlog::warn("[train] job={} the list of its saved LoRAs is unreadable: {}", job_id, error.what());
        saved.clear();
    }
    return saved;
}

namespace {

// One piece of a training job's file work, timed as a stage row of its own:
// which file, from when to when, on the CPU (it uses no card). The thread is
// the row's for the CPU meter while this lives, so the row carries the
// energy the work drew.
class TrainFileWork {
public:
    TrainFileWork(const std::string& job_id, StageKind kind, std::string file)
        : stage_id_(job_id + "#file" + std::to_string(sequence_.fetch_add(1))), job_id_(job_id), kind_(kind),
          file_(std::move(file)), began_(now_utc_ms()), meter_(stage_id_),
          cover_((watch_train_cover(job_id), job_id), std::string(to_string(kind)) + " " + file_) {}
    ~TrainFileWork() {
        try { publish_stage_timing(stage_id_, job_id_, -1, kind_, file_, began_, now_utc_ms()); }
        catch (...) {}
    }
    TrainFileWork(const TrainFileWork&) = delete;
    TrainFileWork& operator=(const TrainFileWork&) = delete;

private:
    static inline std::atomic<std::uint64_t> sequence_{0};
    std::string stage_id_, job_id_;
    StageKind kind_;
    std::string file_;
    std::int64_t began_;
    CpuMeter::Scope meter_;
    // (a run is watched for idle gaps from its first file work on, which is
    // the decoding of its pictures, before any card is its)
    TrainCoverScope cover_;
};

bool job_is_over(const Job& job) {
    const auto state = job.state();
    return state == JobState::Failed || state == JobState::Cancelled;
}

// The adapter as `state` holds it, written as the LoRA `tag` of the job
// (epoch<N>, or paused), put among this burrow's private LoRAs and announced
// (a `train_checkpoint` frame). One that cannot be kept does not end the
// training it is a picture of: it is logged, and the job goes on without it.
void save_checkpoint(const TrainJob& job, const TrainState& state, const std::string& tag, int epoch);

std::shared_ptr<TrainJob> train_job_for(const Stage& stage) {
    auto job = WorkQueue::instance().get_job_for_stage(stage.id());
    auto train = std::dynamic_pointer_cast<TrainJob>(job);
    if (!train)
        throw std::runtime_error("stage " + stage.id() + ": parent job is not a training job");
    return train;
}

// Where a freshly initialised state starts when the request does not start
// from nothing: the committed state of the job it resumes, or the weights of
// the private LoRA it continues.
void load_starting_point(const TrainParams& params, TrainState& state) {
    if (!params.resume_job.empty()) {
        train::load_train_state(params, state);
        return;
    }
    if (params.init_lora.empty()) return;
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("training preparation has no dispatcher");
    // (one sent a moment ago is Ready when its upload was answered: adopt_written)
    const auto files = dispatcher->registry().private_lora_files(params.init_lora, Viewer::of(params.ns));
    const auto file = !files.empty() ? files.front() : std::filesystem::path{};
    if (file.empty())
        throw JobFailure(ErrorReason::RequestInvalid, "invalid training request: the LoRA to continue from (sha256 "
            + params.init_lora + ") is not among this burrow's private LoRAs");
    train::load_initial_adapter(params, state, file);
    // A run that goes on from where it had got to elsewhere: the LoRA is what
    // the steps before `start_step` learned, and the optimizer begins there,
    // with empty moments. Its own clock counts from this step (a zeroed
    // moment corrected as if it were `start_step` steps old is not corrected
    // at all, and the first updates come out several times too large).
    state.step = params.start_step;
    state.optimizer_born = params.start_step;
    state.optimizer_ramp = params.start_step > 0 ? params.start_ramp_steps : 0;
    // Prodigy's learned step size is the one thing of the optimizer that the
    // LoRA carries (write_trained_lora): it took the whole run so far to
    // find, and from its starting value the rest of a decayed schedule would
    // not find it again.
    if (params.start_step > 0
        && (params.optimizer.name == "prodigy" || params.optimizer.name == "prodigy_schedulefree")) {
        double d = 0.0;
        if (const auto opened = SafetensorsFile::open_header(file)) {
            const auto learned = opened->metadata().find("foxburrow_prodigy_d");
            if (learned != opened->metadata().end()) {
                try { d = std::stod(learned->second); }
                catch (const std::exception&) { d = 0.0; }   // (not a number: as if it were not there)
            }
        }
        // (a number a Prodigy run could have learned: its d starts at a
        // millionth and ends, for these adapters, well under one)
        if (std::isfinite(d) && d > 1.0)
            spdlog::warn("[train] the LoRA to go on from carries a Prodigy step size of {}: not one a run learns, "
                         "not taken (the optimizer finds its own from the start value)", d);
        if (std::isfinite(d) && d <= 1.0 && !state.scalars.empty() && d > state.scalars[0]) {
            state.scalars[0] = d;
            // (prodigy keeps the largest d it has had beside d itself)
            if (params.optimizer.name == "prodigy" && state.scalars.size() > 1) state.scalars[1] = d;
        }
    }
    spdlog::info("[train] adapter continues from private lora sha256={}{}", params.init_lora,
                 params.start_step > 0 ? " at step " + std::to_string(params.start_step) : std::string());
}

// The base request as a generation stage would see it: dispatcher defaults
// applied and the prepared identity's inputs attached.
GenerateParams train_request(const TrainJob& job, const Stage* stage = nullptr) {
    auto request = job.params();
    if (const auto* dispatcher = dispatcher_for_generate())
        dispatcher->apply_generate_defaults(request);
    if (request.prepared_sdxl) {
        request.prepared_inpaint = request.prepared_sdxl->image_inputs();
        request.prepared_prompts = request.prepared_sdxl->prompt_inputs();
    }
    if (stage) {
        if (const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage->model_identity())) {
            request.prepared_host = identity->snapshot();
            if (request.prepared_host) request.resolved_loras = request.prepared_host->loras;
        }
    }
    return request;
}

SDXLPipeline* sdxl_pipeline_for(Lane& lane, GenerateParams& request) {
    auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::runtime_error("training stage has no dispatcher");
    auto* pipeline = dynamic_cast<SDXLPipeline*>(
        dispatcher->prepare_pipeline_for_generate(lane.index(), request));
    if (!pipeline) throw std::runtime_error("training stage: prepared pipeline is not SDXL");
    pipeline->set_lane_slot(lane.split_slot());
    return pipeline;
}

std::vector<ContentKey> identity_keys(const Stage& stage, std::vector<ModelSubkind> kinds) {
    if (const auto& identity = stage.model_identity()) return identity->component_keys(kinds);
    return {};
}

StageResourcePlan host_plan(const char* representation) {
    StageResourcePlan plan;
    plan.representation = representation;
    plan.complete = true;
    return plan;
}

// ---------------------------------------------------------------------------
// MASKED LOSS (TrainParams::masked). A picture's mask is its coverage, a byte
// per pixel of the bucket's crop (255 = learn, 0 = do not); what a step reads
// is a weight per latent position.
// ---------------------------------------------------------------------------

// The loss weights of one picture from its coverage (uint8 [H, W], both whole
// multiples of 8): fp32 [H / 8, W / 8] on the host, each the mean coverage of
// the position's 8x8 pixels taken from `unmasked` (none of it) to 1 (all).
torch::Tensor mask_loss_weights(const torch::Tensor& coverage, double unmasked) {
    if (coverage.dim() != 2 || coverage.scalar_type() != torch::kUInt8 || coverage.size(0) % 8
        || coverage.size(1) % 8)
        throw std::logic_error("a training mask is a byte per pixel of a bucket's crop");
    namespace F = torch::nn::functional;
    const auto share = F::avg_pool2d(coverage.to(torch::kFloat32).div_(255.0f).unsqueeze(0).unsqueeze(0),
                                     F::AvgPool2dFuncOptions(8));
    return (share * (1.0 - unmasked) + unmasked).squeeze(0).squeeze(0).contiguous();
}

// A step's loss weights as the step reads them (kStepWeight), on the host:
// one per sample, fp32 [B]; or, for a masked run, one per sample and latent
// position, fp32 [B, h * w], the sample's weight times its picture's mask
// (flipped where the step uses the picture's flipped latent). A picture with
// no mask counts whole.
torch::Tensor step_loss_weights(const TrainParams& params, TrainRun& run, const TrainStep& step,
                                const std::vector<float>& weights, std::int64_t h, std::int64_t w) {
    auto per_sample = torch::tensor(weights);
    if (!params.masked()) return per_sample;
    std::vector<torch::Tensor> rows;
    {
        std::lock_guard lock(run.mu);
        for (std::size_t row = 0; row < step.images.size(); ++row) {
            const auto image = static_cast<std::size_t>(step.images[row]);
            auto mask = run.masks.size() > image ? run.masks[image] : torch::Tensor();
            if (!mask.defined()) {
                rows.push_back(torch::ones({h * w}));
                continue;
            }
            if (mask.size(0) != h || mask.size(1) != w)
                throw std::logic_error("a training mask does not have its picture's latent geometry");
            // (exactly when the step takes the flipped latent: see the segment stages)
            const bool flipped = step.flipped[row] && run.latents_flipped.size() > image
                && run.latents_flipped[image].defined();
            rows.push_back((flipped ? mask.flip({1}) : mask).reshape({h * w}));
        }
    }
    return (torch::stack(rows, 0) * per_sample.unsqueeze(1)).contiguous();
}

// The same input's shape for a planning replay.
at::Tensor meta_step_loss_weights(const TrainParams& params, std::int64_t batch, std::int64_t h, std::int64_t w) {
    const auto meta = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
    return params.masked() ? at::empty({batch, h * w}, meta) : at::empty({batch}, meta);
}

std::int64_t elements(const std::vector<std::int64_t>& shape) {
    std::int64_t count = 1;
    for (const auto extent : shape) count *= extent;
    return count;
}

// A short digest of host tensors' bytes, in order: what two runs of one
// request are compared by (the caches a run builds, the state each segment
// commits). Undefined tensors are skipped.
std::string tensor_digest(const std::vector<torch::Tensor>& tensors) {
    std::string bytes;
    for (const auto& tensor : tensors) {
        if (!tensor.defined()) continue;
        const auto host = tensor.contiguous();
        bytes.append(static_cast<const char*>(host.const_data_ptr()), host.nbytes());
    }
    return payload_hash_of(bytes).digest.hex().substr(0, 16);
}

// One bucket's latent cache, as a line two runs can be compared by.
void log_latent_cache(const TrainJob& job, const std::vector<int>& images, int width, int height) {
    std::vector<torch::Tensor> cached;
    {
        std::lock_guard lock(job.run()->mu);
        for (const int index : images) {
            cached.push_back(job.run()->latents[static_cast<std::size_t>(index)]);
            if (job.run()->latents_flipped.size() > static_cast<std::size_t>(index))
                cached.push_back(job.run()->latents_flipped[static_cast<std::size_t>(index)]);
        }
    }
    spdlog::info("[train] job={} cached latents {}x{} images={} digest={}", job.id(), width, height,
                 images.size(), tensor_digest(cached));
}

// The text rows a cache stage produced, likewise.
void log_text_cache(const TrainJob& job, const char* what, const std::vector<std::vector<TrainRun::TextRow>>& text) {
    std::vector<torch::Tensor> cached;
    for (const auto& variants : text)
        for (const auto& row : variants) {
            cached.push_back(row.sequence);
            cached.push_back(row.pooled);
        }
    spdlog::info("[train] job={} cached {} rows={} digest={}", job.id(), what, cached.size(), tensor_digest(cached));
}

// What of a retained input a plan replay depends on, in the plan's key: its
// type, shape, strides and offset, and whether it is on the card already.
void key_input_layout(plan::PlanKey& key, const Gpu& card, const torch::Tensor& input) {
    key.count("input.dtype", static_cast<int>(input.scalar_type()))
       .count("input.layout", static_cast<int>(input.layout()))
       .choice("input.device", input.device().str())
       .flag("input.local", input.device() == card.device())
       .count("input.offset", input.storage_offset())
       .count("input.rank", input.dim());
    for (std::int64_t d = 0; d < input.dim(); ++d)
        key.count("input." + std::to_string(d), input.size(d))
           .count("input.stride." + std::to_string(d), input.stride(d));
}

// A training stage's plans through plan_stage (exact tier). Keyed by the
// stage (the attempt's run state -- adapters, dataset, prompts -- which the
// builders read and no typed field names yet) and the card's identity (what
// it keeps), as the stage's own cache was, with the fields `fields` adds.
std::vector<StageResourcePlan> train_plans(const Stage& stage, const Gpu& card,
    const std::function<void(plan::PlanKey&)>& fields,
    const std::function<std::vector<StageResourcePlan>()>& build) {
    plan::PlanRequest request{plan::PlanKey("train", stage.op_tag(), card.cuda_index(),
        fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()))};
    request.templated = false;
    request.per_stage = true;
    request.key.digest("stage", stage.id()).digest("card", card.uuid());
    fields(request.key);
    request.trace = [&](std::span<const plan::Dim>) { return plan::drafts_of(build()); };
    return plan::plan_stage(request);
}

// A segment's plan alternatives differ in which blocks are checkpointed
// (train::CheckpointingScope's period: 0 none, 1 every block, N every N-th);
// the committed plan's representation says which the stage must run.
constexpr const char* kCheckpointTag = ":checkpoint=";

int committed_plan_checkpoints() {
    const auto plan = StageResourcePlanScope::current();
    if (!plan) return 0;
    const auto at = plan->representation.find(kCheckpointTag);
    if (at == std::string::npos) return 0;
    return std::atoi(plan->representation.c_str() + at + std::strlen(kCheckpointTag));
}

void log_training_plans(const TrainJob& job, const char* op, const Gpu& card,
                        const std::vector<StageResourcePlan>& plans) {
    // budget_mib is what a plan has to fit: the arena's budget as sealed at
    // boot (the card less its driver fence and the native footprint measured
    // then), not the carved size. The carved size was printed here as
    // card_mib, and read as "fits" for a plan the budget cannot hold: on an
    // RTX 5070 the two are 11,352 and 9,592 MiB.
    auto* arena = fb::FbCudaAllocator::instance().arena(card.cuda_index());
    const double budget = arena ? arena->space_stats().budget / 1048576.0 : 0.0;
    for (const auto& plan : plans)
        spdlog::info("[train-plan] job={} op={} cuda={} representation={} resident_mib={:.0f} "
                     "workspace_mib={:.0f} live_peak_mib={:.0f} total_mib={:.0f} budget_mib={:.0f} fits={} "
                     "operators={}",
                     job.id(), op, card.cuda_index(), plan.representation,
                     plan.resident_weights_bytes / 1048576.0, plan.workspace_bytes() / 1048576.0,
                     (plan.activation_bytes + plan.output_bytes) / 1048576.0,
                     plan.total_bytes() / 1048576.0, budget,
                     plan.total_bytes() / 1048576.0 <= budget ? "yes" : "no", plan.operator_invocations);
}

// A latent cache stage offers one encode, not generation's whole ladder of
// tile sizes: a tiled encode is a different latent from the whole-image one,
// and the scheduler picks among tiles by what the card holds at that moment,
// so two runs of one request cached different latents (8.1.45). The card is
// the job's own, so the choice depends on the card alone: the whole image
// when its plan fits the card, else the largest tile (and tile batch) that
// does. With nothing fitting, the ladder is returned and placement refuses.
std::vector<StageResourcePlan> least_tiled_plan(const Gpu& card, std::vector<StageResourcePlan> plans) {
    const StageResourcePlan* chosen = nullptr;
    const auto better = [](const StageResourcePlan& a, const StageResourcePlan& b) {
        const bool a_whole = a.tile_width == 0, b_whole = b.tile_width == 0;
        if (a_whole != b_whole) return a_whole;
        if (a.tile_width != b.tile_width) return a.tile_width > b.tile_width;
        return a.tile_batch > b.tile_batch;
    };
    // THE CARD ALONE, on a tagging card too: what the card can give beside its
    // tagger is the card less the tagger's room, a figure fixed when the seat
    // was sized and the same whether the tagger is seated at this instant,
    // being loaded, or withheld. (Taken from what the tagger held at the
    // moment of asking, the choice would be one thing while the tagger was
    // seated and another while it was not: the very dependence on the card's
    // state this function exists to remove.) Only when nothing fits beside
    // the tagger is the card taken whole: that one plan then does not fit
    // beside it, and leave_tagger_room withholds the tagger for the job.
    const auto whole = card.whole_vram();
    const auto room = card.tagger_room_bytes();
    for (const auto capacity : {whole > room ? whole - room : std::size_t{0}, whole}) {
        for (const auto& plan : plans) {
            if (!plan.complete || plan.total_bytes() > capacity) continue;
            if (!chosen || better(plan, *chosen)) chosen = &plan;
        }
        if (chosen) return {*chosen};
    }
    return plans;
}

// ---------------------------------------------------------------------------
// THE TAGGER COMES FIRST.
//
// The tagger is its own entity (Gpu, "THE CARD'S TAGGER"): on a tagging card
// its weights and a tag job's working memory are held by a standing
// reservation in the allocator's ledger, and tag jobs run on the card's
// tagger lane, beside whatever the card's scheduler slots are doing. A
// training job owns its card's scheduler slots for minutes; it does not own
// the tagger, and every plan of every training stage is one that fits the
// card with the tagger's memory held.
//
// THE ONE EXCEPTION. When NO plan of a training stage fits the card beside
// the tagger, and one fits the card whole, the job takes the card whole: the
// card's tagger is withheld (Gpu::set_tagger_withheld) until the job leaves
// the card. The card stops being counted and advertised as a tagger AT ONCE,
// so the bot stops choosing it (and the whole burrow, if that was its only
// tagger); the tag jobs already on the tagger finish, and it is then unloaded
// and its reservation released (SchedulerDriver::reconcile_taggers). Only
// when the job has to have the memory: a job that can run beside the tagger
// in any of its plans does, in that plan.
//
// Decided per stage, latched per job: any stage of the job may find that the
// tagger has to go, once; nothing brings it back before the job leaves the
// card (Gpu::set_training_owner), and then it is seated again before any
// other work is placed there.
// ---------------------------------------------------------------------------

// The alternatives a training stage may use on its card: all of them once the
// tagger is withheld for the job, else only those that fit beside the tagger.
// Applied to every training stage's plans.
std::vector<StageResourcePlan> leave_tagger_room(const TrainJob& job, const Gpu& card,
                                                 std::vector<StageResourcePlan> plans) {
    const auto key = job_attempt_key(job.id(), job.attempt_id());
    if (card.training_owner() != key) return plans;   // (planning for a card that is not the job's)
    if (card.tagger_decision(key).value_or(false)) return plans;
    // What the card's tagger holds, as its seat was last sized (from the
    // tagger's own resource plans: tagger_seat_budget). Nothing on a card
    // that is not a tagging card, or whose tagger has never been seated.
    const std::size_t room = card.tagger_room_bytes();
    if (!room) return plans;
    // (the one figure every fit test of this card uses: Gpu::whole_vram)
    const std::size_t budget = card.whole_vram();
    // (by the stage's own bytes: a first run's code room is a one-off, never a
    // reason to withhold the tagger for the whole training job)
    const auto whole = [&](const StageResourcePlan& plan) {
        return plan.complete && plan.structural_bytes() <= budget;
    };
    const auto beside = [&](const StageResourcePlan& plan) {
        return plan.complete && checked_resource_add(plan.structural_bytes(), room) <= budget;
    };
    if (std::ranges::none_of(plans, beside)) {
        // (a replay made ahead of the stage's turn decides nothing that
        // lasts: the stage's own replay, in its turn, withholds the tagger)
        if (std::ranges::any_of(plans, whole) && !ahead_plan_replay()
            && card.set_tagger_withheld(key, true)) {
            if (auto* dispatcher = dispatcher_for_generate()) dispatcher->fire_status_dirty();
            // (the pass that unloads the tagger, and then places this stage)
            if (auto* driver = scheduler_driver_instance()) driver->request_pass();
        }
        return plans;
    }
    card.set_tagger_withheld(key, false);
    plans.erase(std::remove_if(plans.begin(), plans.end(), [&](const auto& plan) {
        return plan.complete && !beside(plan);
    }), plans.end());
    return plans;
}

// Writes one preview image into the job's directory, records it for the job's
// release, and announces it (a `train_preview` frame names it; the image is
// read from the job's preview route).
void write_preview(const TrainJob& job, const std::string& tag, int sample, int width, int height,
                   std::span<const std::uint8_t> rgb) {
    const auto directory = train_job_directory(job.id()) / "previews";
    std::filesystem::create_directories(directory);
    const auto name = tag + "_" + std::to_string(sample) + ".png";
    const auto path = directory / name;
    // (the picture's encoding and its write are file work with a row of
    // their own, like every file a run writes)
    TrainFileWork timed(job.id(), StageKind::TRAIN_PREVIEW, "previews/" + name);
    const auto png = encode_png_rgb(width, height, rgb);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        if (!out) throw std::runtime_error("cannot write training preview image");
    }
    TrainPreview preview;
    {
        std::lock_guard lock(job.run()->mu);
        job.run()->files.push_back(path);
        preview.step = job.run()->state.step;
    }
    spdlog::info("[train] job={} preview {} sample={} -> {}", job.id(), tag, sample, path.string());
    preview.job_id = job.id();
    preview.attempt_id = job.attempt_id();
    preview.tag = tag;
    preview.sample = sample;
    preview.name = name;
    preview.bytes = png.size();
    preview.width = width;
    preview.height = height;
    publish_train_preview(preview);
}

// The block sizes of a training segment's pool as a histogram. `side`: plan or
// plan-graph (the replay's free slots, [training] pool_trace), stage or
// stage-graph (the segment's real pool at its end), simulated (the plan's
// whole simulated pool, StageResourcePlan::simulated_pool), unsimulated (the
// real pool's blocks past the simulation's count of their size, E40),
// traced-not-reached (the sizes an earlier segment found unsimulated whose
// growth past this segment's plan never came: the trace armed for them said
// nothing), traced-holder-live (the bytes of the
// traced growths' holders still live at this read: freed after it -- by the
// commit, the epoch's save, or (typically) the segment's teardown in
// leave_card -- their [pool-growth-holder] line carries that free's stack).
void log_pool_histogram(const char* side, const std::string& job, int begin, int end,
                        const std::vector<std::size_t>& sizes) {
    std::map<std::size_t, int> histogram;
    std::size_t total = 0;
    for (const auto size : sizes) {
        ++histogram[size];
        total += size;
    }
    std::string text;
    for (const auto& [size, count] : histogram)
        text += " " + std::to_string(size) + "x" + std::to_string(count);
    spdlog::info("[train-pool] side={} job={} steps={}..{} blocks={} bytes={} sizes:{}",
                 side, job, begin, end, sizes.size(), total, text);
}

// The geometry of one step's batch: what a plan replays and a graph captures.
struct TrainBatchShape {
    int width = 0, height = 0, batch = 0;
    bool operator<(const TrainBatchShape& other) const {
        return std::tie(width, height, batch) < std::tie(other.width, other.height, other.batch);
    }
    bool operator==(const TrainBatchShape&) const = default;
};

TrainBatchShape train_step_shape(const TrainDataset& dataset, int index) {
    const auto& step = dataset.steps[static_cast<std::size_t>(index)];
    const auto& bucket = dataset.buckets[static_cast<std::size_t>(step.bucket)];
    return {bucket.width, bucket.height, static_cast<int>(step.images.size())};
}

// The device tensors one step's loss reads, in a fixed order per family.
using StepInputs = std::vector<at::Tensor>;
// Every family's list begins with these four: the clean latents and the
// noise (fp32 [B, ...]), each sample's noise level and loss weight (fp32 [B]).
enum StepInput : std::size_t { kStepClean = 0, kStepNoise, kStepSigma, kStepWeight, kStepCommon };

// What a step regresses: the parameterisation, the dtype the denoiser reads
// its noised input in, and the denoiser's prediction for that input and the
// step's other inputs.
// The request's regression loss (noise.loss) as a step applies it. The Huber
// kinds take a threshold per sample from its noise level:
//   constant     c = huber_c * huber_scale
//   snr          c = (1 - huber_c) / (1 + sigma)^2 + huber_c   (SDXL: near 1,
//                so nearly squared error, at clean levels; huber_c at noisy ones)
//   exponential  c = huber_c^s * huber_scale                   (Anima, s the
//                noise level 0..1: huber_scale at clean levels, huber_c times
//                it at pure noise)
// the reference trainer's three schedules (sd-scripts'
// get_huber_threshold_if_needed; its exponential for SDXL reads the timestep
// index, which a step here does not carry).
struct StepLoss {
    train::LossKind kind = train::LossKind::L2;
    std::string schedule = "constant";
    double huber_c = 0.1, huber_scale = 1.0;
};

StepLoss step_loss(const TrainNoiseSpec& noise) {
    StepLoss loss;
    loss.kind = noise.loss == "l1" ? train::LossKind::L1 : noise.loss == "huber" ? train::LossKind::Huber
        : noise.loss == "smooth_l1" ? train::LossKind::SmoothL1 : train::LossKind::L2;
    loss.schedule = noise.huber_schedule;
    loss.huber_c = noise.huber_c;
    loss.huber_scale = noise.huber_scale;
    return loss;
}

// The Huber kinds' threshold of every sample, fp32 [B] beside `sigma`;
// undefined for the other kinds.
at::Tensor loss_threshold(const StepLoss& loss, const at::Tensor& sigma) {
    if (loss.kind != train::LossKind::Huber && loss.kind != train::LossKind::SmoothL1) return {};
    if (loss.schedule == "snr") return (sigma + 1.0).square().reciprocal() * (1.0 - loss.huber_c) + loss.huber_c;
    if (loss.schedule == "exponential") return (sigma * std::log(loss.huber_c)).exp() * loss.huber_scale;
    return at::full_like(sigma, loss.huber_c * loss.huber_scale);
}

struct StepObjective {
    train::Prediction kind = train::Prediction::Epsilon;
    StepLoss loss;
    c10::ScalarType input_dtype = at::kFloat;
    std::function<at::Tensor(const at::Tensor& noised, const StepInputs&)> predict;
    // The inputs of samples [first, first + count) of a step of `batch`
    // samples, for a step taken as micro-batches. Unset: every input's
    // leading dimension is a whole number of rows per sample.
    std::function<StepInputs(const StepInputs&, std::int64_t first, std::int64_t count, std::int64_t batch)> slice;
};

// A segment's plan alternatives also differ in how many samples of a step go
// through the denoiser at once: all of them, or micro-batches of this many
// whose gradients accumulate before the one update (WP-11: a batch a card
// cannot hold whole still trains on it, as the same steps). 0 = the whole
// batch. Set by the stage for the committed alternative and by its replay.
thread_local int micro_batch_size = 0;

class MicroBatchScope {
public:
    explicit MicroBatchScope(int size) noexcept : previous_(micro_batch_size) { micro_batch_size = size; }
    ~MicroBatchScope() { micro_batch_size = previous_; }
    MicroBatchScope(const MicroBatchScope&) = delete;
    MicroBatchScope& operator=(const MicroBatchScope&) = delete;
private:
    int previous_;
};

constexpr const char* kMicroTag = ":micro=";

int committed_plan_micro_batch() {
    const auto plan = StageResourcePlanScope::current();
    if (!plan) return 0;
    const auto at = plan->representation.find(kMicroTag);
    if (at == std::string::npos) return 0;
    return std::atoi(plan->representation.c_str() + at + std::strlen(kMicroTag));
}

// Samples [first, first + count) of a step's inputs, with their loss weights
// scaled by count / batch: a micro-batch's loss is a mean over its own
// samples, so the micro-batches' losses and gradients then add up to the
// whole batch's.
StepInputs micro_batch_inputs(const StepObjective& objective, const StepInputs& inputs, std::int64_t first,
                              std::int64_t count, std::int64_t batch) {
    StepInputs part;
    if (objective.slice) {
        part = objective.slice(inputs, first, count, batch);
    } else {
        for (const auto& input : inputs) {
            if (input.dim() < 1 || input.size(0) % batch)
                throw std::logic_error("a step input does not divide into its batch");
            const auto rows = input.size(0) / batch;
            part.push_back(input.narrow(0, first * rows, count * rows));
        }
    }
    part[kStepWeight] = part[kStepWeight] * (static_cast<double>(count) / static_cast<double>(batch));
    return part;
}

// [training] kernel_check: the noise/target and loss kernels of one step
// against the operator expressions they replace (autograd for the gradient).
void check_loss_kernels(const StepObjective& objective, const StepInputs& inputs,
    const train::NoisedInput& noised, const at::Tensor& prediction, const train::LossGradient& result,
    const at::Tensor& scale) {
    at::Tensor reference_input, reference_target, reference_loss, reference_gradient;
    {
        at::AutoGradMode no_grad(false);
        const auto& x0 = inputs[kStepClean];
        const auto& noise = inputs[kStepNoise];
        std::vector<std::int64_t> shape(static_cast<std::size_t>(x0.dim()), 1);
        shape[0] = x0.size(0);
        const auto sigma = inputs[kStepSigma].view(shape);
        if (objective.kind == train::Prediction::Flow) {
            reference_input = x0 * (1.0 - sigma) + noise * sigma;
            reference_target = noise - x0;
        } else {
            const auto norm = (sigma * sigma + 1.0).rsqrt();
            reference_input = (x0 + noise * sigma) * norm;
            reference_target = objective.kind == train::Prediction::Velocity ? (noise - sigma * x0) * norm : noise;
        }
        reference_input = reference_input.to(objective.input_dtype);
    }
    {
        at::AutoGradMode record(true);
        const auto leaf = prediction.detach().requires_grad_(true);
        std::vector<std::int64_t> spatial;
        for (std::int64_t dim = 1; dim < leaf.dim(); ++dim) spatial.push_back(dim);
        const auto difference = leaf.to(at::kFloat) - noised.target;
        at::Tensor element = difference.pow(2);
        if (objective.loss.kind == train::LossKind::L1) element = difference.abs();
        if (const auto c = loss_threshold(objective.loss, inputs[kStepSigma]); c.defined()) {
            std::vector<std::int64_t> shape(static_cast<std::size_t>(leaf.dim()), 1);
            shape[0] = leaf.size(0);
            const auto per = c.view(shape);
            const auto bowl = (difference.pow(2) + per.pow(2)).sqrt() - per;
            element = objective.loss.kind == train::LossKind::Huber ? bowl * per * 2.0 : bowl * 2.0;
        }
        const auto& weight = inputs[kStepWeight];
        if (weight.dim() == 2) {
            // A masked run: a weight per sample and latent position, shared
            // by every channel, and the mean over all elements.
            std::vector<std::int64_t> positions(static_cast<std::size_t>(leaf.dim()), 1);
            positions[0] = leaf.size(0);
            positions[positions.size() - 2] = leaf.size(-2);
            positions[positions.size() - 1] = leaf.size(-1);
            reference_loss = (element * weight.view(positions)).mean();
        } else {
            const auto per_sample = element.mean(spatial);
            reference_loss = (per_sample * weight).mean();
        }
        reference_gradient = torch::autograd::grad({reference_loss * scale.to(at::kFloat)}, {leaf}).at(0);
    }
    at::AutoGradMode no_grad(false);
    const auto relative = [](const at::Tensor& got, const at::Tensor& want) {
        const auto b = want.detach().to(at::kFloat);
        const double peak = b.abs().max().item<float>();
        const double error = (got.detach().to(at::kFloat) - b).abs().max().item<float>();
        return peak > 0.0 ? error / peak : error;
    };
    spdlog::info("[train-kernel-check] loss kernels: input={:.3e} target={:.3e} loss={:.3e} gradient={:.3e} "
                 "(largest difference over the reference's peak)",
                 relative(noised.input, reference_input), relative(noised.target, reference_target),
                 relative(result.loss, reference_loss.reshape({1})),
                 relative(result.gradient, reference_gradient));
}

// One optimizer step from device tensors: noise the latents, forward, loss
// and its gradient, backward, update. Everything that differs from step to
// step is read from the device (the inputs, state.hyper and state.status),
// never from a host value, and the step leaves its outcome there
// (state.status), so the same launches serve every step of one batch shape
// and the host waits for none of them. That makes this the region a CUDA
// graph captures, and it is the one body a plan replays and a segment runs.
//
// step_gradient is everything before the update: it leaves the step's
// gradient in state.grads and returns the loss. `digests`, when given,
// receives digests of the prediction and of that gradient.
at::Tensor step_gradient(const TrainState& layout, train::DeviceState& state,
    const std::unordered_map<std::string, const void*>& modules, c10::ScalarType dtype,
    const StepInputs& inputs, const StepObjective& objective, std::string* digests = nullptr) {
    at::Tensor value;
    {
        train::StageThreadAutograd autograd;
        train::GradientSink sink;
        const auto table = train::bind_adapters(layout, state, modules, dtype, &sink);
        train::AdapterScope scope(&table, &sink);
        const auto noised = train::noise_inputs(objective.kind, inputs[kStepClean], inputs[kStepNoise],
                                                inputs[kStepSigma], objective.input_dtype);
        const auto prediction = objective.predict(noised.input, inputs);
        if (training_tuning().pool_trace) {
            // Where the pool stands between forward and backward.
            static std::atomic<int> meta_lines{0}, stage_lines{0};
            if (prediction.is_meta()) {
                if (meta_lines.fetch_add(1) < 12) {
                    const auto pool = current_meta_pool_state();
                    spdlog::info("[train-pool] side=plan-after-forward capacity={} live={}", pool.capacity, pool.live);
                    // In use = every slot grown, less the free ones.
                    auto in_use = current_meta_pool_slot_sizes();
                    for (const auto size : pool.free_slots)
                        if (const auto found = std::find(in_use.begin(), in_use.end(), size); found != in_use.end())
                            in_use.erase(found);
                    log_pool_histogram("plan-after-forward-live", "-", 0, 0, in_use);
                }
            } else if (stage_lines.fetch_add(1) < 4) {
                if (const auto& owner = fb::ExecutionScope::current())
                    if (auto* arena = fb::FbCudaAllocator::instance().arena(prediction.device().index())) {
                        log_pool_histogram("stage-after-forward-live", "-", 0, 0,
                                           arena->execution_pool_block_sizes(*owner, /*live_only=*/true));
                    }
            }
        }
        // The loss and its gradient at the model's output, already times the
        // fp16 loss scale (read where the update keeps it): backward starts
        // there, with no loss graph.
        const auto result = train::weighted_loss(objective.loss.kind, prediction, noised.target,
                                                 inputs[kStepWeight],
                                                 loss_threshold(objective.loss, inputs[kStepSigma]),
                                                 state.status.select(0, train::kStatusLossScale));
        value = result.loss;
        if (train::take_kernel_check(prediction)) check_loss_kernels(objective, inputs, noised, prediction, result,
                                                                     state.status.select(0, train::kStatusLossScale));
        if (!prediction.requires_grad())
            throw std::logic_error("a training step's prediction does not depend on any adapter");
        prediction.backward(result.gradient);
        if (digests) {
            const torch::Device cpu(torch::kCPU);
            *digests = "prediction=" + tensor_digest({transfer_prepared_tensor(prediction.detach(), cpu)})
                + " gradient=" + tensor_digest({transfer_prepared_tensor(state.grads, cpu)});
        }
    }
    return value;
}

void train_step(const TrainOptimizerSpec& optimizer, const TrainState& layout,
    train::DeviceState& state, const std::unordered_map<std::string, const void*>& modules,
    c10::ScalarType dtype, const StepInputs& inputs, const StepObjective& objective) {
    if (inputs.size() < kStepCommon) throw std::logic_error("a training step is missing its common inputs");
    if (training_tuning().step_digest && !inputs[kStepClean].is_meta()) {
        // [training] step_digest: the step's forward and backward run three
        // times from the same state and inputs. The digests say whether two
        // runs of one request agree step by step, and `repeatable` whether
        // the step itself gives the same bytes twice on this card.
        std::string first, second;
        step_gradient(layout, state, modules, dtype, inputs, objective, &first);
        state.grads.zero_();
        step_gradient(layout, state, modules, dtype, inputs, objective, &second);
        state.grads.zero_();
        spdlog::info("[train-step-digest] {} repeatable={}{}", first, first == second,
                     first == second ? "" : " (second pass: " + second + ")");
        if (!train::CheckpointingScope::enabled()) {
            // The same gradient with every block checkpointed, against the
            // one autograd keeps whole: the largest difference per group of
            // adapters, over that group's largest gradient, beside the same
            // figure for two whole passes (what the card's own run-to-run
            // differences come to). A checkpointed block that failed to hand
            // a gradient on shows as a difference of 1 in the group upstream
            // of it. (Three copies of the gradient outside the stage's plan.)
            const auto gradient = [&](bool checkpointed) {
                train::CheckpointingScope checkpointing(checkpointed);
                step_gradient(layout, state, modules, dtype, inputs, objective);
                auto copy = state.grads.clone();
                state.grads.zero_();
                return copy;
            };
            const auto whole = gradient(false), again = gradient(false), checkpointed = gradient(true);
            struct Group { double peak = 0.0, repeat = 0.0, checkpoint = 0.0; };
            std::map<std::string, Group> groups;
            at::AutoGradMode no_grad(false);
            for (const auto& entry : layout.adapters) {
                auto& group = groups[entry.component != TrainComponent::Denoiser ? "text_encoders"
                    : entry.module.rfind("llm_adapter.", 0) == 0 ? "llm_adapter" : "denoiser"];
                for (const auto& [role, index] : entry.slots) {
                    const auto& slot = layout.slots[index];
                    const auto take = [&](const at::Tensor& flat) {
                        return flat.narrow(0, slot.offset, elements(slot.shape));
                    };
                    group.peak = std::max<double>(group.peak, take(whole).abs().max().item<float>());
                    group.repeat = std::max<double>(group.repeat,
                        (take(again) - take(whole)).abs().max().item<float>());
                    group.checkpoint = std::max<double>(group.checkpoint,
                        (take(checkpointed) - take(whole)).abs().max().item<float>());
                }
            }
            for (const auto& [name, group] : groups)
                spdlog::info("[train-step-digest] checkpointing group={} gradient_peak={:.3e} "
                             "repeat_difference={:.3e} checkpoint_difference={:.3e}",
                             name, group.peak, group.peak > 0.0 ? group.repeat / group.peak : 0.0,
                             group.peak > 0.0 ? group.checkpoint / group.peak : 0.0);
        }
    }
    const auto batch = inputs[kStepClean].size(0);
    at::Tensor value;
    if (micro_batch_size <= 0 || micro_batch_size >= batch) {
        value = step_gradient(layout, state, modules, dtype, inputs, objective);
    } else {
        // Micro-batches: each one's gradient accumulates into the step's
        // flat gradient and its (already weighted) loss into the step's.
        for (std::int64_t first = 0; first < batch; first += micro_batch_size) {
            const auto count = std::min<std::int64_t>(micro_batch_size, batch - first);
            const auto loss = step_gradient(layout, state, modules, dtype,
                micro_batch_inputs(objective, inputs, first, count, batch), objective);
            value = value.defined() ? value + loss : loss;
        }
    }
    train::optimizer_step(optimizer, state, value);
}

// A segment's plan may also carry one captured graph per batch shape; the
// committed plan's representation says whether the stage runs them.
constexpr const char* kGraphTag = ":graph=";

bool committed_plan_graphs() {
    const auto plan = StageResourcePlanScope::current();
    return plan && plan->graph_storage_bytes != 0
        && plan->representation.find(std::string(kGraphTag) + "1") != std::string::npos;
}

// A segment's alternatives are offered fastest first within each kind
// (captured, uncaptured): every step down keeps less and computes more. An
// alternative that has not run yet is priced from its arithmetic alone,
// which is far below what a launch-bound training step costs, so beside one
// that has run it always looked cheaper, and a job spent a segment on each
// slower alternative in turn to find that out (an SDXL job ran its second
// segment uncaptured at 160 ms/step against 127, and would have gone on down
// the checkpointing ladder). Each alternative therefore names every one
// before it of its kind as a compute floor: it is priced no faster than any
// of those that has been measured, at its own work. (Every one, not the one
// before: a card that cannot hold the one before never measures it.) The
// first captured and the first uncaptured alternative stay free of each
// other, so which of the two is faster on a card is still found by running
// each once.
void chain_training_plan_costs(std::vector<StageResourcePlan>& alternatives) {
    std::vector<std::string> faster[2];
    for (auto& plan : alternatives) {
        const bool graph = plan.representation.find(std::string(kGraphTag) + "1") != std::string::npos;
        auto& before = faster[graph ? 1 : 0];
        plan.compute_floors = before;
        if (std::find(before.begin(), before.end(), plan.representation) == before.end())
            before.push_back(plan.representation);
    }
}

// The batch shapes of steps [begin, end) that get a captured graph: those
// with the most steps there, at most [training] cuda_graph_shapes of them. A
// shape's first step warms its graph's pool and its second is captured, so a
// shape with fewer than three steps would gain nothing. The plan prices
// exactly these and the stage captures exactly these.
std::vector<TrainBatchShape> train_graph_shapes(const TrainDataset& dataset, int begin, int end) {
    std::map<TrainBatchShape, int> steps;
    for (int index = begin; index < end; ++index) ++steps[train_step_shape(dataset, index)];
    std::vector<std::pair<TrainBatchShape, int>> ordered(steps.begin(), steps.end());
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    std::vector<TrainBatchShape> shapes;
    const auto limit = static_cast<std::size_t>(std::max(1, training_tuning().cuda_graph_shapes));
    for (const auto& [shape, count] : ordered)
        if (count >= 3 && shapes.size() < limit) shapes.push_back(shape);
    return shapes;
}

// An instantiated step graph holds driver memory outside the arena. A
// segment's plan declares it as external bytes and the stage claims it before
// it captures, so the arena hands that much back to the driver. The figure is
// what this process measured for a graph of the same request, plan alternative
// and batch shape (they fix the graph's nodes), and [training]
// cuda_graph_unmeasured_mib until one has been built.
std::string train_graph_key(const TrainParams& params, int checkpoint, const TrainBatchShape& shape) {
    return params.request_digest + ":checkpoint=" + std::to_string(checkpoint) + ":micro="
        + std::to_string(micro_batch_size) + ":" + std::to_string(shape.width)
        + "x" + std::to_string(shape.height) + "x" + std::to_string(shape.batch);
}

std::mutex graph_driver_mu;
std::map<std::string, std::size_t> graph_driver_measured;   // guarded by graph_driver_mu

std::size_t train_graph_driver_bytes(const std::string& key) {
    std::lock_guard lock(graph_driver_mu);
    const auto found = graph_driver_measured.find(key);
    return found == graph_driver_measured.end() ? training_tuning().cuda_graph_unmeasured_bytes : found->second;
}

void note_train_graph_driver_bytes(const std::string& key, std::size_t bytes) {
    std::lock_guard lock(graph_driver_mu);
    // Bounded: one entry per request, alternative and shape ever captured.
    if (graph_driver_measured.size() >= 4096) graph_driver_measured.clear();
    auto& measured = graph_driver_measured[key];
    measured = std::max(measured, bytes);
}

// Requests whose step failed to capture in this process: they are offered no
// graph alternative again (the capture would fail the same way every time).
std::set<std::string> graph_failed_requests;   // guarded by graph_driver_mu

void note_train_graph_failed(const TrainParams& params) {
    std::lock_guard lock(graph_driver_mu);
    if (graph_failed_requests.size() >= 4096) graph_failed_requests.clear();
    graph_failed_requests.insert(params.request_digest);
    spdlog::error("[train-graph] a step of request {} failed to capture; the request runs without graphs "
                  "from here on", params.request_digest);
}

bool train_graph_failed(const TrainParams& params) {
    std::lock_guard lock(graph_driver_mu);
    return graph_failed_requests.count(params.request_digest) != 0;
}

// One alternative of a segment (train_plan_modes).
struct TrainPlanMode {
    bool graph = false;
    int checkpoint = 0;     // train::CheckpointingScope's period
    int micro = 0;          // samples per micro-batch; 0 = the whole batch
};

// The checkpointing periods a segment is offered, keeping the most first (see
// train_plan_modes).
constexpr int kCheckpointPeriods[] = {0, 4, 2, -4, 1};

// Where an alternative stands on the ladder train_plan_modes offers, keeping
// the most first: the checkpointing periods in order, then micro-batches from
// the largest down. Captured or not, the same steps keep the same activations
// (the captured form keeps a graph pool beside them), so the two share a rung:
// an overrun of the captured form drops the uncaptured one beside it too, the
// safe side, since which of the two outgrew the plan is not known. The rungs
// are an order, not consecutive (micro-batches start at 7).
int train_plan_rung(const TrainParams& params, const TrainPlanMode& mode) {
    constexpr int periods = static_cast<int>(std::size(kCheckpointPeriods));
    if (mode.micro > 0) return periods + std::max(1, params.batch) / mode.micro;
    const auto* const found = std::find(std::begin(kCheckpointPeriods), std::end(kCheckpointPeriods),
                                        mode.checkpoint);
    return static_cast<int>(found - std::begin(kCheckpointPeriods));
}

// Requests that outgrew an alternative's plan on a card of this process that
// could not fund the excess, by request and card: the deepest rung outgrown.
// That card offers the request nothing on that rung or above it again, in
// either form. A re-run rebuilt the same plans and picked the same alternative,
// so the request failed the same way on every retry (glucose 2026-10-26: SDXL
// LoRA jobs whose uncheckpointed segment ran past 8.6 GiB live against a
// 7.3 GiB plan, on a card with 0.8 GiB to spare; 109 failures from 03:49 to
// 09:04, one job up to 15 times, a checkpointed alternative never tried).
//
// By request, not by segment: a request's segments are cut from one schedule
// of the same buckets, and a segment that outgrew a rung tells the next one of
// the same request more than its plan does. Only the steps' overruns count
// (run_training_steps): the resident weights and everything the stage loads
// before its steps are the same on every rung, so another rung would not help.
std::map<std::string, int> overran_plan_rungs;   // guarded by graph_driver_mu
std::deque<std::string> overran_plan_order;      // its keys, oldest first; guarded by graph_driver_mu

std::string train_plan_overrun_key(const TrainParams& params, int cuda_index) {
    return params.request_digest + ":cuda=" + std::to_string(cuda_index);
}

// The alternative a segment plan's representation names. (Its graph form as
// the representation names it, as train_plan_modes made it:
// committed_plan_graphs also asks that the plan bought graph storage, which
// says whether the stage captures, not which alternative it is.)
TrainPlanMode plan_mode_of(const std::string& representation) {
    const auto number_after = [&](const char* tag) {
        const auto at = representation.find(tag);
        return at == std::string::npos ? 0 : std::atoi(representation.c_str() + at + std::strlen(tag));
    };
    return {representation.find(std::string(kGraphTag) + "1") != std::string::npos,
            number_after(kCheckpointTag), number_after(kMicroTag)};
}

// Called with the exception a segment's steps ended in: an allocation the card
// refused beyond the committed plan marks that alternative's rung.
void note_train_plan_overran(const TrainJob& job, int cuda_index, const std::exception& error) {
    const auto* typed = dynamic_cast<const JobFailure*>(&error);
    if (!typed || typed->reason() != ErrorReason::PlanOverdraft) return;
    const auto plan = StageResourcePlanScope::current();
    if (!plan) return;
    const auto& params = job.train();
    const auto mode = plan_mode_of(plan->representation);
    const auto rung = train_plan_rung(params, mode);
    bool again = false;
    {
        std::lock_guard lock(graph_driver_mu);
        const auto key = train_plan_overrun_key(params, cuda_index);
        // Bounded: one entry per request and card that ever overran. The
        // oldest makes room, never all of them (a cleared record would offer
        // every request its outgrown alternatives again at once).
        auto [entry, inserted] = overran_plan_rungs.try_emplace(key, rung);
        again = !inserted && entry->second >= rung;
        if (!inserted) entry->second = std::max(entry->second, rung);
        if (inserted) {
            // A map entry that failed to join the order could never be
            // evicted: it leaves the map again. Only then is the oldest let go,
            // so a failure costs no other request its record.
            try {
                overran_plan_order.push_back(key);
            } catch (...) {
                overran_plan_rungs.erase(entry);
                throw;
            }
            while (overran_plan_rungs.size() > 4096 && !overran_plan_order.empty()) {
                overran_plan_rungs.erase(overran_plan_order.front());
                overran_plan_order.pop_front();
            }
        }
    }
    if (again) {
        // A rung already outgrown: the last alternative, which
        // without_outgrown_plans offers when every one is outgrown (a
        // deterministic request's only one among them), or a plan committed
        // before the rung was.
        spdlog::error("[train-plan] job={} cuda={} outgrew its plan (checkpoint={} graph={} micro={}) on a rung "
                      "request {} had already outgrown on this card; if it is the last alternative, none fits",
                      job.id(), cuda_index, mode.checkpoint, mode.graph ? 1 : 0, mode.micro,
                      params.request_digest);
        return;
    }
    // (Its later [train-plan] lines list every alternative: the stage leaves
    // out the outgrown ones when it offers them, after the plans are built.)
    spdlog::error("[train-plan] job={} cuda={} outgrew its plan (checkpoint={} graph={} micro={}) and the card "
                  "could not fund the excess; request {} is offered nothing that keeps as much on this card again "
                  "(unless this is its last alternative)",
                  job.id(), cuda_index, mode.checkpoint, mode.graph ? 1 : 0, mode.micro, params.request_digest);
}

// The deepest rung the request has outgrown on the card, or -1.
int train_plan_outgrown_rung(const TrainParams& params, int cuda_index) {
    std::lock_guard lock(graph_driver_mu);
    const auto found = overran_plan_rungs.find(train_plan_overrun_key(params, cuda_index));
    return found == overran_plan_rungs.end() ? -1 : found->second;
}

// How many step graphs each card has instantiated since the burrow started.
// Destroying a graph does not always return all of its driver memory:
// measured 2026-10-07 on an RTX 5090 (CUDA 13), the driver's free memory
// beyond the arena's account fell by 0.55 MiB for every SDXL or Anima step
// graph built and destroyed, linearly over 128 graphs, and by nothing over
// the same segments run without graphs; over the jobs of 2026-10-08 by
// between nothing and 0.33 MiB a graph (see [training] cuda_graph_lifetime
// in config.hpp). So a card builds at most [training] cuda_graph_lifetime of
// them; after that its segments are offered no graph alternative until the
// burrow restarts.
constexpr int kGraphCountCards = 64;
std::array<std::atomic<int>, kGraphCountCards> graphs_instantiated{};

bool train_graphs_available(int cuda_index, std::size_t wanted) {
    if (cuda_index < 0 || cuda_index >= kGraphCountCards) return false;
    const auto built = graphs_instantiated[static_cast<std::size_t>(cuda_index)].load(std::memory_order_relaxed);
    return static_cast<std::size_t>(built) + wanted <= static_cast<std::size_t>(training_tuning().cuda_graph_lifetime);
}

void note_train_graph_instantiated(int cuda_index) {
    if (cuda_index < 0 || cuda_index >= kGraphCountCards) return;
    const auto built = graphs_instantiated[static_cast<std::size_t>(cuda_index)].fetch_add(1) + 1;
    if (built == training_tuning().cuda_graph_lifetime)
        spdlog::warn("[train-graph] cuda={} has built {} step graphs since the burrow started; its training "
                     "segments run without graphs from here on (each graph leaves driver memory behind)",
                     cuda_index, built);
}

// One batch shape's captured step. The graph reads its inputs at fixed
// addresses: they are copied into `inputs` before each replay.
struct ShapeGraph {
    StepInputs inputs;
    bool settled = false;       // a step of the shape has run without growing the pool
    std::size_t index = 0;      // which of the session's graphs, once ready
    bool ready = false;
    bool abandoned = false;
    // The driver memory claimed for the graph (external allocations of this
    // stage's execution), and how much that is.
    std::vector<std::uint64_t> claims;
    std::size_t claimed = 0;
};

// A step's noise for latents of `sizes` (fp32 on the card), from the step's
// seed: unit Gaussian, plus the request's noise offset (one constant per
// sample and channel) and multi-resolution noise (coarser Gaussian fields
// upsampled onto it, weighted discount^level, the sum rescaled to unit
// deviation), in that order, as the reference trainers apply them.
at::Tensor training_noise(const TrainNoiseSpec& spec, at::IntArrayRef sizes, const TrainStep& step,
                          const torch::Device& device) {
    auto generator = make_job_generator(device, step.seed);
    const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
    auto noise = at::randn(sizes, generator, fp32);
    const auto batch = sizes[0], channels = sizes[1], height = sizes[2], width = sizes[3];
    if (spec.offset > 0.0)
        noise = noise + spec.offset * at::randn({batch, channels, 1, 1}, generator, fp32);
    if (spec.multires_iterations > 0) {
        // Each level is coarser by a factor drawn between 2 and 4 per level.
        std::mt19937_64 rng(step.seed ^ 0x9d2c5680a11ce5ULL);
        std::uniform_real_distribution<double> factor(2.0, 4.0);
        for (int level = 0; level < spec.multires_iterations; ++level) {
            const double shrink = std::pow(factor(rng), level);
            const auto h = std::max<std::int64_t>(1, static_cast<std::int64_t>(static_cast<double>(height) / shrink));
            const auto w = std::max<std::int64_t>(1, static_cast<std::int64_t>(static_cast<double>(width) / shrink));
            const auto coarse = at::randn({batch, channels, h, w}, generator, fp32);
            noise = noise + at::upsample_bilinear2d(coarse, {height, width}, /*align_corners=*/false)
                * std::pow(spec.multires_discount, level);
            if (h == 1 || w == 1) break;
        }
        noise = noise / noise.std();
    }
    return noise;
}

// E40: a captured training plan's graph session's stream workspace, made in the simulated pool first and held to
// the replay's end -- as CudaGraphSession makes it, its pool's first allocation, before the segment's state. None
// without graphs (the lane's stream workspace is made at the lane's warm-up, outside every stage).
at::Tensor simulated_session_workspace(bool graph) {
    if (!graph) return {};
    return at::empty({static_cast<std::int64_t>(CudaGraphSession::library_workspace_bytes())},
                     at::TensorOptions().device(at::kMeta).dtype(at::kByte));
}

// Grows the current workspace pool to hold blocks of `sizes`: allocates them
// all, then releases them into the pool's cache. The same on a card and in a
// planning replay (see segment_pool_prewarm).
void prewarm_pool(const std::vector<std::size_t>& sizes, const at::TensorOptions& where) {
    std::vector<at::Tensor> held;
    held.reserve(sizes.size());
    for (const auto bytes : sizes)
        held.push_back(at::empty({static_cast<std::int64_t>(bytes)}, where.dtype(at::kByte)));
}

// Runs optimizer steps [begin, end) of a job on the resident frozen `models`.
// `make_inputs` builds one scheduled step's device tensors and `objective`
// predicts from them, with gradients recorded on this thread and the step's
// adapters bound. Uploads the committed state first and commits the stepped
// state to the host master at the end.
//
// A step whose gradient is not finite is skipped on the card (and, under
// fp16's loss scale, halves the scale): the schedule moves on, as a gradient
// scaler does. The host learns of it when it next reads the status words --
// every tenth step and at the end of the segment -- which is also the only
// time it waits for the card.
void run_segment_steps(const TrainJob& job, const train::TrainModules& models, const torch::Device& device,
    c10::ScalarType dtype, int begin, int end, int cuda_index,
    const std::function<StepInputs(const TrainStep&)>& make_inputs, const StepObjective& family_objective);

// run_segment_steps, and steps that outgrew their plan mark its rung, so the
// request's re-run on this card takes one that keeps less
// (note_train_plan_overran).
void run_training_steps(const TrainJob& job, const train::TrainModules& models, const torch::Device& device,
    c10::ScalarType dtype, int begin, int end, int cuda_index,
    const std::function<StepInputs(const TrainStep&)>& make_inputs, const StepObjective& family_objective) {
    try {
        run_segment_steps(job, models, device, dtype, begin, end, cuda_index, make_inputs, family_objective);
    } catch (const std::exception& error) {
        // (The record never replaces the error the steps ended in.)
        try {
            note_train_plan_overran(job, cuda_index, error);
        } catch (...) {}
        throw;
    }
}

void run_segment_steps(const TrainJob& job, const train::TrainModules& models, const torch::Device& device,
    c10::ScalarType dtype, int begin, int end, int cuda_index,
    const std::function<StepInputs(const TrainStep&)>& make_inputs, const StepObjective& family_objective) {
    const auto& params = job.train();
    // (the family's objective with the request's loss: the same in the replay)
    auto objective = family_objective;
    objective.loss = step_loss(params.noise);
    if (begin == 0 && training_tuning().kernel_check > 0) train::set_kernel_checks(training_tuning().kernel_check);
    const auto& run = job.run();
    const auto& dataset = *run->dataset;
    for (const auto* model : {models.denoiser, models.clip_l, models.clip_g, models.qwen}) {
        if (!model) continue;
        for (const auto& parameter : model->parameters())
            if (parameter.requires_grad())
                throw std::logic_error("frozen base parameter still records gradients");
    }
    TrainState host;
    {
        std::lock_guard lock(run->mu);
        host = run->state;
    }
    // A segment commits as it goes ([training] commit_seconds), so a retry of
    // one finds the committed step inside it and goes on from there.
    if (host.step < begin || host.step >= end)
        throw std::logic_error("the committed training step is not in this segment");
    const int first = static_cast<int>(host.step);
    // fp16 gradients underflow without a loss scale; bf16 and fp32 need none.
    const bool scaled = dtype == at::kHalf;
    if (training_tuning().kernel_selftest) {
        // [training] kernel_selftest, once per process.
        static std::atomic<bool> ran{false};
        if (!ran.exchange(true)) train::run_kernel_selftest(device);
    }
    const auto modules = train::adapter_modules(models, host);
    const auto total_steps = static_cast<std::int64_t>(dataset.steps.size());
    const auto segment_begin = std::chrono::steady_clock::now();
    std::int64_t segment_samples = 0;

    // Captured steps, when the committed plan bought their storage: one graph
    // per batch shape, all in one pool with everything else the segment puts
    // on the card -- the trained state, the steps that run operator by
    // operator, each step's inputs -- and all on one stream. A graph's
    // temporaries are then blocks the next step of any kind reuses, so the
    // segment holds what a segment without graphs holds, plus each graph's
    // fixed inputs. A shape's first step runs in full (everything a first
    // step sets up exists before a capture), its second is captured and
    // replayed, every later one is a replay.
    const bool graphs = committed_plan_graphs();
    std::unique_ptr<CudaGraphSession> session;
    std::map<TrainBatchShape, ShapeGraph> shape_graphs;
    if (graphs) {
        for (const auto& shape : train_graph_shapes(dataset, begin, end)) shape_graphs[shape];
        // (A session needs the card's driver for a moment; another lane's
        // driver work holds it for a moment at most.)
        for (int attempt = 0; attempt < 500 && !(session = CudaGraphSession::try_create()); ++attempt)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!session) throw JobFailure(ErrorReason::CardUnavailable,
            "the card's driver stayed busy: no stream for the captured steps");
    }
    // The segment's work on the card: on the lane's stream in the stage's
    // workspace, or with graphs on the session's stream in its pool.
    const auto on_card = [&](const std::function<void()>& work) {
        if (!session) return work();
        session->on_capture_stream([&] { session->run_in_pool(work); });
    };
    train::DeviceState state;
    auto* const arena = fb::FbCudaAllocator::instance().arena(device.index());
    // The graphs live for this segment only and are destroyed here, on this
    // thread, before the stage returns: an instantiated graph holds driver
    // memory outside the arena, and graphs left to deferred retirement were
    // still alive when the next segment built its own (2026-10-06: the
    // driver ran out and the burrow exited). Everything that lives in the
    // pool goes first.
    const auto leave_card = [&]() noexcept {
        for (auto& [shape, graph] : shape_graphs) graph.inputs.clear();
        state = train::DeviceState{};
        if (session) {
            // Destruction needs the capture gate; another lane's capture
            // holds it for a moment at most.
            bool retired = false;
            for (int attempt = 0; attempt < 200 && !(retired = session->retire_now()); ++attempt)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (!retired) {
                try {
                    spdlog::warn("[train-graph] job={} the segment's graphs could not be destroyed at its end; "
                                 "left to deferred retirement", job.id());
                } catch (...) {}
            }
            session.reset();
        }
        for (auto& [shape, graph] : shape_graphs) {
            if (arena)
                for (const auto claim : graph.claims) arena->release_external(claim);
            graph.claims.clear();
            graph.claimed = 0;
        }
    };
    const auto leave_on_unwind = c10::make_scope_exit(leave_card);
    on_card([&] {
        state = train::make_device_state(host, params.optimizer, device, scaled);
        // (A run that continues a LoRA starts from that file's magnitudes, as from
        // its other tensors: they are not set to the base weights' norms again.)
        train::prepare_dora(host, params.optimizer, state, modules,
                            /*initialise=*/first == 0 && params.init_lora.empty());
        train::prepare_dropout(params.adapter, host, state);
        // The pool the committed plan starts with (a segment of several shapes).
        if (const auto plan = StageResourcePlanScope::current())
            prewarm_pool(plan->workspace_prewarm, at::TensorOptions().device(device));
    });
    // E40: the sizes an earlier segment of this run found unsimulated, traced where this one grows them (the pool
    // exists now; a diagnostic that cannot be armed is said, never the segment's failure).
    if (session) try {
        std::vector<std::size_t> sizes;
        {
            // (consumed: a segment that unwinds before its end leaves no word armed for the next)
            std::lock_guard lock(run->mu);
            sizes = std::move(run->unsimulated_pool);
            run->unsimulated_pool.clear();
        }
        // (each size armed past THIS segment's plan's count of it, less the blocks of it the pool holds already --
        //  the session's workspace, the state and the prewarm grew before this point, and the plan counts them)
        std::vector<std::pair<std::size_t, std::size_t>> traced;
        if (!sizes.empty()) {
            std::map<std::size_t, std::size_t> planned, held;
            if (const auto plan = StageResourcePlanScope::current())
                for (const auto size : plan->simulated_pool) ++planned[size];
            for (const auto size : session->pool_block_sizes()) ++held[size];
            for (const auto size : sizes) {
                const auto p = planned[size], h = held[size];
                traced.emplace_back(size, p > h ? p - h : 0);
            }
            if (!session->trace_pool_growth(traced)) {
                spdlog::warn("[train-pool] job={} the graph pool's growth could not be traced", job.id());
            } else {
                // (said once armed, so the trace is read right: held past the plan's count means an extra of this
                //  size grew before the trace could see it -- the state, the dropout, the prewarm -- and the traced
                //  growth is then the next one, a planned one most likely)
                for (const auto& [size, pass] : traced)
                    spdlog::info("[train-pool] side=traced-armed job={} steps={}..{} bytes={} planned={} held={} "
                                 "pass={}{}", job.id(), begin, end, size, planned[size], held[size], pass,
                                 held[size] > planned[size]
                                     ? " (an extra grew before arming: the traced growth may be a planned one)" : "");
            }
        }
    } catch (...) {}
    const int checkpointed = train::CheckpointingScope::period();
    // Driver memory for a graph, charged to this stage's execution so the
    // arena gives that much back to the driver. False when it cannot.
    const auto claim_driver_memory = [&](ShapeGraph& graph, std::size_t bytes) {
        if (!bytes) return true;
        const auto& execution = fb::ExecutionScope::current();
        if (!arena || !execution) return false;
        const auto charge = arena->external_allocation_size(bytes);
        const auto claim = arena->claim_external(charge, fb::current_alloc_owner().name + ":train-graph",
                                                 *execution);
        if (!claim) return false;
        graph.claims.push_back(claim);
        graph.claimed += charge;
        return true;
    };

    // One step, on the card (see on_card).
    const auto run_step = [&](int index, const TrainStep& step, double lr) {
        const auto inputs = make_inputs(step);
        // (the optimizer's own clock: steps since its moments were empty,
        // which is not the schedule's step for a run that went on from an
        // epoch's LoRA)
        train::set_step_hyper(params.optimizer, state, lr, index - host.optimizer_born);
        train::set_step_dropout(params.adapter, host, state, step.seed);

        const auto step_shape = train_step_shape(dataset, index);
        const auto found_graph = shape_graphs.find(step_shape);
        auto* graph = found_graph == shape_graphs.end() ? nullptr : &found_graph->second;
        if (!graph || graph->abandoned) {
            train_step(params.optimizer, host, state, modules, dtype, inputs, objective);
            return;
        }
        // A graph reads its inputs at fixed addresses: tensors of the pool
        // that live as long as the graph, each step's values copied in.
        const auto load_inputs = [&] {
            for (std::size_t slot = 0; slot < inputs.size(); ++slot) graph->inputs[slot].copy_(inputs[slot]);
        };
        if (graph->ready) {
            load_inputs();
            session->replay(graph->index);
            // The host goes no further ahead of the card than one step.
            session->synchronize();
            return;
        }
        // They are made before the shape's first step. The arena cannot grow
        // a pool while a capture is in progress, so the shape's steps run in
        // full, with those in place, until one finds every block it asks for
        // in the pool; the next is captured.
        if (graph->inputs.empty())
            for (const auto& input : inputs) graph->inputs.push_back(at::empty_like(input));
        if (!graph->settled) {
            const auto blocks = session->pool_block_count();
            train_step(params.optimizer, host, state, modules, dtype, inputs, objective);
            graph->settled = session->pool_block_count() == blocks;
            return;
        }
        // The driver memory the plan declared for this graph is claimed
        // before anything is captured.
        const auto graph_key = train_graph_key(params, checkpointed, step_shape);
        if (!graph->claimed && !claim_driver_memory(*graph, train_graph_driver_bytes(graph_key))) {
            spdlog::warn("[train-graph] job={} no driver memory for the graph of {}x{} batch {}; "
                         "this shape runs operator by operator", job.id(), step_shape.width, step_shape.height,
                         step_shape.batch);
            graph->abandoned = true;
            train_step(params.optimizer, host, state, modules, dtype, inputs, objective);
            return;
        }
        // (The values go in before the capture begins: the copy is not part
        // of the step.)
        load_inputs();
        session->synchronize();
        // Another capture holds the process-wide gate: run this step
        // operator by operator and capture at the shape's next one.
        if (!session->try_capture_begin()) {
            train_step(params.optimizer, host, state, modules, dtype, inputs, objective);
            return;
        }
        // (A capture that fails closes the session, and with it the pool the
        // state lives in: the stage fails and is retried from the committed
        // state, and the request is offered no graph again in this process.)
        try {
            train_step(params.optimizer, host, state, modules, dtype, graph->inputs, objective);
            session->capture_end();
        } catch (...) {
            note_train_graph_failed(params);
            throw;
        }
        // What the graph really took of the driver, for this segment's claim
        // and every later plan of this request. (The driver hands memory out
        // in chunks, so the same graph measures a chunk more or less from one
        // build to the next: later plans declare the largest seen and one
        // chunk beyond it.)
        const auto measured = session->driver_bytes();
        note_train_graph_driver_bytes(graph_key, measured + (arena ? arena->external_allocation_size(1) : 0));
        note_train_graph_instantiated(cuda_index);
        spdlog::info("[train-graph] job={} captured the step for {}x{} batch {} nodes={} driver_mib={:.1f} "
                     "claimed_mib={:.1f}", job.id(), step_shape.width, step_shape.height, step_shape.batch,
                     session->node_count(), measured / 1048576.0, graph->claimed / 1048576.0);
        if (measured > graph->claimed && !claim_driver_memory(*graph, measured - graph->claimed))
            spdlog::warn("[train-graph] job={} the graph of {}x{} batch {} took {:.1f} MiB more driver memory "
                         "than the segment could claim", job.id(), step_shape.width, step_shape.height,
                         step_shape.batch, (measured - graph->claimed) / 1048576.0);
        graph->index = session->graph_count() - 1;
        graph->ready = true;
        session->replay(graph->index);
        session->synchronize();
    };

    // Commit: the host master becomes the state after the steps run so far,
    // and is published. Its file is written BESIDE the training, by the run's
    // saver: the steps do not wait for half a gigabyte to reach the disk. (A
    // claim that resumes this job reads the step it continues from out of
    // that file, so it never finds a step the file does not hold; the steps
    // between the file and what was published here are done again.)
    const auto self = std::dynamic_pointer_cast<const TrainJob>(WorkQueue::instance().get_job(job.id()));
    const auto saver = [&]() -> TrainSaver& {
        std::lock_guard lock(run->mu);
        if (!run->saver) run->saver = std::make_shared<TrainSaver>();
        return *run->saver;
    };
    const auto commit = [&] {
        on_card([&] { train::commit_device_state(host, state); });
        {
            std::lock_guard lock(run->mu);
            if (std::find(run->files.begin(), run->files.end(), train::train_state_path(job.id()))
                    == run->files.end())
                run->files.push_back(train::train_state_path(job.id()));
            run->state = host;
        }
        // (`host` as it is now: a commit replaces its tensors, it does not
        // write into them, so the copy the saver holds stays this step's)
        saver().post([self, snapshot = host] {
            if (!self || job_is_over(*self)) return;
            TrainFileWork timed(self->id(), StageKind::TRAIN_STATE, "state.safetensors");
            train::write_train_state(self->id(), self->train(), snapshot);
        }, "state");
    };
    // AN EPOCH'S LoRA, of every epoch and whatever the request asks: written,
    // put among the private LoRAs and announced beside the training, from the
    // state as the epoch's last step left it.
    const int steps_per_epoch = dataset.steps_per_epoch;
    const auto save_epoch = [&](int epochs_done) {
        saver().post([self, snapshot = host, epochs_done] {
            if (!self || job_is_over(*self)) return;
            save_checkpoint(*self, snapshot, "epoch" + std::to_string(epochs_done), epochs_done);
        });
    };
    // PAUSE (a `train_pause` frame): the run stops at this step. What it has
    // learned so far is written as a LoRA and announced as the checkpoint
    // "paused", and then the job ends itself, as a cancelled one ends: the
    // card is free from that moment. Whoever asked gets the checkpoint first
    // and the job's end after it.
    // The card is given up at once: the LoRA is written by the run's saver,
    // beside whatever the card does next, and announced when it is there
    // (after the job's end, then; with no hash when it could not be saved,
    // so that whoever asked is answered either way).
    const auto pause_here = [&](int index) {
        commit();
        spdlog::info("[train] job={} paused at step={}/{}", job.id(), host.step, total_steps);
        const int epoch = dataset.steps_per_epoch > 0 ? index / dataset.steps_per_epoch : 0;
        saver().post([self, snapshot = host, epoch] {
            if (self) save_checkpoint(*self, snapshot, "paused", epoch);
        });
        if (self) WorkQueue::instance().cancel(*self);
        throw CancelledSignal{};
    };
    auto committed_at = segment_begin;
    const auto commit_every = std::chrono::seconds(std::max(1, training_tuning().commit_seconds));

    for (int index = first; index < end; ++index) {
        throw_if_cancelled();
        if (run->pause_requested.load(std::memory_order_acquire)) pause_here(index);
        const auto& step = dataset.steps[static_cast<std::size_t>(index)];
        double lr = train::learning_rate(params.optimizer, index, total_steps);
        // (A run that began part-way, with an optimizer that knows nothing
        // yet: the rate is brought up to the schedule's over the ramp. Read
        // from the run's state, where it is kept with the step the optimizer
        // began at: a run stopped inside its ramp and continued from that
        // state finishes the ramp.)
        if (host.optimizer_born > 0 && host.optimizer_ramp > 0 && index >= host.optimizer_born
            && index < host.optimizer_born + host.optimizer_ramp)
            lr *= static_cast<double>(index - host.optimizer_born + 1) / static_cast<double>(host.optimizer_ramp);
        on_card([&] { run_step(index, step, lr); });
        ++host.step;
        segment_samples += static_cast<std::int64_t>(step.images.size());
        // The last step of an epoch that is not the run's last: the epoch's
        // LoRA is saved from here (the run's last epoch is its result).
        const bool epoch_ends = steps_per_epoch > 0 && (index + 1) % steps_per_epoch == 0
            && index + 1 < total_steps;
        if (epoch_ends && index + 1 < end) {
            commit();
            committed_at = std::chrono::steady_clock::now();
            save_epoch((index + 1) / steps_per_epoch);
        }
        // Inside a long segment the state is committed as it goes, so a
        // burrow that stops loses at most that much work.
        else if (index + 1 < end && std::chrono::steady_clock::now() - committed_at >= commit_every) {
            commit();
            committed_at = std::chrono::steady_clock::now();
            spdlog::info("[train] job={} committed step={}/{}", job.id(), host.step, total_steps);
        }
        if ((index - first) % 10 == 0 || index + 1 == end) on_card([&] {
            // The one place the host waits for the card and learns how the
            // steps since the last read went.
            const auto status = train::read_status(state);
            if (!scaled && status.skipped > 0)
                throw std::runtime_error("training produced a non-finite gradient");
            if (status.loss_scale < 1.0)
                throw std::runtime_error("training loss scale collapsed: gradients are not finite");
            // Prodigy's own step-size estimate d, read with the status (the
            // rate it steps at is d times lr).
            std::string adapted;
            if (state.scalars.defined() && params.optimizer.name.rfind("prodigy", 0) == 0) {
                at::AutoGradMode no_grad(false);
                const auto scalars = transfer_prepared_tensor(state.scalars, torch::Device(torch::kCPU));
                adapted = fmt::format(" d={:.3e}", scalars[0].item<double>());
            }
            spdlog::info("[train] job={} step={}/{} epoch={} loss={:.5f} loss_ema={:.5f} lr={:.3e} scale={} "
                         "skipped={}{}",
                         job.id(), host.step, total_steps, step.epoch, status.loss, status.loss_ema, lr,
                         status.loss_scale, status.skipped, adapted);
            if (const auto context = current_stage_load_context(); context.active) {
                TrainProgress progress;
                progress.stage_id = context.stage_id;
                progress.job_id = context.job_id;
                progress.gpu_index = context.gpu_index;
                progress.attempt_id = context.attempt_id;
                progress.step = host.step;
                progress.total_steps = total_steps;
                progress.epoch = step.epoch;
                progress.loss = status.loss;
                progress.loss_ema = status.loss_ema;
                progress.lr = lr;
                const double seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - segment_begin).count();
                progress.samples_per_s = seconds > 0.0 ? static_cast<double>(segment_samples) / seconds : 0.0;
                publish_train_progress(progress);
            }
        });
        report_step(index + 1 - begin, end - begin);   // of the whole segment, a resumed one included
    }

    // E40: the segment's real pool -- the captured steps' pool when it ran in one, else its workspace pool --
    // against the plan's simulation of it, compared block size by block size: any block the simulation did not
    // grow names both pools and the blocks it missed (every segment under [training] pool_trace). Before the
    // commit and with the session alive, so a diagnostic that cannot be made is lost, never the segment.
    try {
        // (the sizes armed at the segment's start whose growth past the plan never came; the run's word was
        //  consumed there, so a comparison that throws leaves nothing stale; a line that cannot be said costs only
        //  itself)
        // (and the traced growths' holders still live at this read: no [pool-growth-holder] line has said them)
        if (session) try {
            const auto traced = session->traced_pool_growth();
            if (!traced.unsaid.empty())
                log_pool_histogram("traced-not-reached", job.id(), begin, end, traced.unsaid);
            if (!traced.holders_live.empty())
                log_pool_histogram("traced-holder-live", job.id(), begin, end, traced.holders_live);
        } catch (...) {
            try {
                spdlog::warn("[train-pool] job={} steps={}..{} the trace's unsaid sizes and live holders could "
                             "not be read",
                             job.id(), begin, end);
            } catch (...) {}
        }
        std::vector<std::size_t> real;
        if (session) real = session->pool_block_sizes();
        else if (const auto& owner = fb::ExecutionScope::current())
            if (auto* pools = fb::FbCudaAllocator::instance().arena(device.index()))
                real = pools->execution_pool_block_sizes(*owner);
        const auto plan = StageResourcePlanScope::current();
        std::vector<std::size_t> missed;   // (the real pool's blocks past the simulation's count of their size)
        if (plan && !plan->simulated_pool.empty()) {
            std::map<std::size_t, long long> count;
            for (const auto size : plan->simulated_pool) ++count[size];
            for (const auto size : real)
                if (--count[size] < 0) missed.push_back(size);
        }
        if (training_tuning().pool_trace || !missed.empty()) {
            log_pool_histogram(session ? "stage-graph" : "stage", job.id(), begin, end, real);
            if (plan) log_pool_histogram("simulated", job.id(), begin, end, plan->simulated_pool);
            log_pool_histogram("unsimulated", job.id(), begin, end, missed);
        }
        if (session && plan && !missed.empty()) {
            // (for the next segment's graph pool to trace: each size once, armed there past its own plan's count --
            //  a size the simulation never grew at its first growth; one it grew too (the 512 B extras,
            //  12-23..12-25) at the first growth past the plan's, the first extra while the run grows it in order)
            const std::set<std::size_t> each(missed.begin(), missed.end());
            std::lock_guard lock(run->mu);
            run->unsimulated_pool.assign(each.begin(), each.end());
        }
    } catch (...) {
        // (said, so a comparison that could not be made is not read as one that found nothing)
        try {
            spdlog::warn("[train-pool] job={} steps={}..{} the real pool could not be compared with the plan's",
                         job.id(), begin, end);
        } catch (...) {}
    }

    commit();
    // (a segment that ends with an epoch: that epoch's LoRA)
    if (steps_per_epoch > 0 && end % steps_per_epoch == 0 && end < total_steps && end > first)
        save_epoch(end / steps_per_epoch);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - segment_begin).count();
    // The state, the graphs and their pool go now (the scope exit above is
    // for the paths that unwind). Logged with it: the driver's free memory
    // beside the arena's own headroom. What the driver holds beyond the
    // arena's account is their difference, and a difference that shrinks
    // from segment to segment is driver memory that did not come back.
    std::string graph_note;
    {
        int captured = 0;
        for (const auto& [shape, graph] : shape_graphs) captured += graph.ready ? 1 : 0;
        leave_card();
        std::size_t free_bytes = 0, total_bytes = 0;
        if (arena && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
            graph_note = fmt::format(" graphs={} driver_free_mib={:.0f} arena_headroom_mib={:.0f}", captured,
                                     free_bytes / 1048576.0, arena->headroom_bytes() / 1048576.0);
    }
    const auto digest = tensor_digest({host.params});
    std::lock_guard lock(run->mu);
    run->segment_step_ms.push_back(elapsed_ms / std::max(1, end - first));
    note_train_step_ms(params, run->segment_step_ms.back());
    spdlog::info("[train] job={} segment steps={}..{} elapsed_ms={:.0f} ms_per_step={:.1f} cuda={} state={}{}",
                 job.id(), first, end, elapsed_ms, run->segment_step_ms.back(), cuda_index, digest, graph_note);
}

// Shape twins of SDXL's two text encoders for a layout or a planning replay
// (a request that trains them): every tensor on Meta in the compute dtype, as
// the resident encoders hold them.
struct SdxlClipShapes {
    CLIPLEncoder clip_l{nullptr};
    CLIPGEncoder clip_g{nullptr};
};

SdxlClipShapes make_sdxl_clip_shapes(c10::ScalarType dtype) {
    ShapeModuleConstructionScope construction;
    at::NoGradGuard no_grad;
    SdxlClipShapes shapes{CLIPLEncoder(), CLIPGEncoder()};
    const auto bind = [&](torch::nn::Module& module) {
        const auto each = [&](auto entries) {
            for (auto& entry : entries) {
                auto& target = entry.value();
                if (!target.defined() || !target.numel()) continue;
                bind_inference_tensor(target, at::empty(target.sizes(),
                    at::TensorOptions().device(at::kMeta).dtype(dtype)));
            }
        };
        each(module.named_parameters(true));
        each(module.named_buffers(true));
    };
    bind(*shapes.clip_l);
    bind(*shapes.clip_g);
    return shapes;
}

// ---------------------------------------------------------------------------
// Dataset preparation (CPU lane): decode, resize and crop every image into its
// bucket, build the caption variants, tokenise them, and lay out and
// initialise the trainable state from the prepared base model's shapes.
// ---------------------------------------------------------------------------
class TrainPrepStage final : public Stage {
public:
    TrainPrepStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef base_ready)
        : Stage(std::move(job), StageOp{model.family, StageStep::TrainPrep},
                scheduling, model) {
        declare_after(base_ready);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override { return {host_plan("train-dataset-preparation")}; }

    void run(Lane&, StageBus&) override {
        const auto job = train_job_for(*this);
        // (the attempt's stages are watched for gaps from here, and this one,
        // which runs on no card, is the first of them)
        begin_train_cover(job->id());
        const TrainCoverScope covered(job->id(), op_tag());
        const auto& params = job->train();
        const auto& run = job->run();
        const auto& dataset = *run->dataset;
        // What the request asks of the base model that only the model can
        // answer, before any image is decoded for it.
        if (params.family == ModelFamily::SDXL && params.noise.input_perturbation > 0.0) {
            const auto request = train_request(*job);
            const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
            if (!prepared || !prepared->checkpoint)
                throw std::logic_error("training preparation preceded base model preparation");
            if (prepared->checkpoint->v_pred)
                throw JobFailure(ErrorReason::RequestInvalid,
                    "invalid training request: noise input_perturbation is for models that "
                                         "predict the noise; " + params.model + " predicts v");
        }

        // Host memory is funded before it is taken, through the pool the base
        // model's host masters live in: first every image's pixels in bucket
        // geometry, then (below, once the layout and the prompts are known)
        // the latents, the text rows and the state. The pool makes room by
        // dropping idle masters, or says it cannot, which is a capacity
        // answer for the bot.
        auto& pool = ModelCache::system().pool_for(ModelType::of(model_ref()));
        std::size_t pixel_bytes = 0;
        for (const auto& image : dataset.images) {
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(image.bucket)];
            pixel_bytes = checked_resource_add(pixel_bytes,
                static_cast<std::size_t>(bucket.width) * static_cast<std::size_t>(bucket.height) * 3);
        }
        const auto fund = [&](std::shared_ptr<ModelPool::HostReservation> held, std::size_t bytes) {
            try {
                return std::make_shared<ModelPool::HostReservation>(
                    held ? pool.top_up(std::move(*held), bytes) : pool.reserve_host(bytes));
            } catch (const HostCapacityUnavailable& blocked) {
                throw JobFailure(ErrorReason::HostFull, std::string("host pool could not seat this stage now: training "
                    "working set of ") + std::to_string(bytes >> 20) + " MiB (" + blocked.what() + ")");
            }
        };
        // (a masked run's loss weights, one fp32 per latent position of each
        // picture, are part of the working set from the start: the alpha
        // masks are made in the loop below. Not a held-out picture's: it is
        // measured unmasked and has none.)
        std::size_t mask_bytes = 0;
        if (params.masked())
            for (const auto& image : dataset.images) {
                if (image.validation) continue;
                const auto& bucket = dataset.buckets[static_cast<std::size_t>(image.bucket)];
                mask_bytes = checked_resource_add(mask_bytes, static_cast<std::size_t>(bucket.width / 8)
                    * static_cast<std::size_t>(bucket.height / 8) * sizeof(float));
            }
        auto funding = fund(nullptr, checked_resource_add(pixel_bytes, mask_bytes));
        const bool alpha_masks = params.mask_source == "alpha";
        std::vector<torch::Tensor> masks(params.masked() ? dataset.images.size() : 0);
        std::atomic<int> alpha_pictures{0}, trained_pictures{0};
        std::atomic<bool> alpha_covers{false};   // some trained picture's alpha is above zero somewhere

        std::vector<torch::Tensor> pixels(dataset.images.size());
        std::vector<std::vector<std::string>> variants(dataset.images.size());
        // THE PICTURES ARE DECODED ON EVERY CORE. One file at a time took a
        // dataset's whole decode on one core while the card the job is given
        // next waited for it (measured 2026-10-09: 130 pictures, most of 14 s).
        // An image trained at several resolutions is that many entries in a
        // row, all of one file: a file is one piece of work, decoded once for
        // all of its entries. Each worker holds one decoded file at a time;
        // what it leaves behind are its entries' bucket-sized pictures, which
        // is the working set funded above.
        std::vector<std::pair<std::size_t, std::size_t>> files;   // [first entry, one past its last)
        for (std::size_t index = 0; index < dataset.images.size(); ++index) {
            if (files.empty() || dataset.images[files.back().first].source != dataset.images[index].source)
                files.emplace_back(index, index + 1);
            else
                files.back().second = index + 1;
        }
        std::atomic<std::size_t> next_file{0};
        std::atomic<bool> stop{false};
        const auto job_stopped = [&] {
            const auto state = job->state();
            return state == JobState::Cancelled || state == JobState::Failed;
        };
        const auto decode_files = [&] {
            std::vector<std::uint8_t> encoded;
            try {
                for (auto at = next_file.fetch_add(1); at < files.size(); at = next_file.fetch_add(1)) {
                    if (stop.load(std::memory_order_relaxed) || job_stopped()) {
                        stop = true;
                        return;
                    }
                    const auto& first = dataset.images[files[at].first];
                    encoded.resize(first.length);
                    {
                        std::ifstream picture(train_picture_path(first.sha256), std::ios::binary);
                        picture.read(reinterpret_cast<char*>(encoded.data()),
                                     static_cast<std::streamsize>(first.length));
                        if (!picture)
                            throw JobFailure(ErrorReason::TrainPicturesMissing, "training picture " + first.sha256
                                + " disappeared before preparation");
                    }
                    torch::Tensor decoded;
                    torch::Tensor decoded_alpha;   // uint8 [H, W, 1] of the file, when it has an alpha channel
                    try {
                        auto raw = decode_image_bytes(encoded.data(), encoded.size(), false);
                        // (grey + alpha or RGBA: the last channel. A picture
                        // without one has no mask and is trained whole.)
                        if (alpha_masks && raw.dim() == 3 && (raw.size(2) == 2 || raw.size(2) == 4))
                            decoded_alpha = raw.slice(2, raw.size(2) - 1, raw.size(2)).contiguous();
                        decoded = to_rgb_hwc(std::move(raw));
                    }
                    catch (const RequestInvalid& e) {   // (the picture's own: a fault of the card or the host is not)
                        throw JobFailure(ErrorReason::RequestInvalid,
                            "invalid training dataset: image " + std::to_string(first.source)
                            + " cannot be decoded (" + e.what() + ")");
                    }
                    for (std::size_t index = files[at].first; index < files[at].second; ++index) {
                        const auto& image = dataset.images[index];
                        const auto& bucket = dataset.buckets[static_cast<std::size_t>(image.bucket)];
                        if (decoded.size(0) != image.height || decoded.size(1) != image.width)
                            throw JobFailure(ErrorReason::RequestInvalid, "invalid training dataset: image "
                                + std::to_string(image.source) + " does not have its manifest dimensions");
                        auto resized = (decoded.size(0) == image.resized_height
                                && decoded.size(1) == image.resized_width)
                            ? decoded : lanczos_resize_u8(decoded, image.resized_height, image.resized_width);
                        // (A copy of its own, of the bucket's size: a crop of
                        // rows alone, or none, would otherwise be a view that
                        // keeps the whole picture alive beside the working
                        // set funded for it.)
                        pixels[index] = resized.narrow(0, image.crop_top, bucket.height)
                            .narrow(1, image.crop_left, bucket.width).clone(at::MemoryFormat::Contiguous);
                        trained_pictures += image.validation ? 0 : 1;
                        if (decoded_alpha.defined() && !image.validation) {
                            // The alpha channel through the picture's own resize and crop.
                            const auto plane = (decoded_alpha.size(0) == image.resized_height
                                    && decoded_alpha.size(1) == image.resized_width)
                                ? decoded_alpha
                                : lanczos_resize_u8(decoded_alpha, image.resized_height, image.resized_width);
                            const auto coverage = plane.narrow(0, image.crop_top, bucket.height)
                                .narrow(1, image.crop_left, bucket.width).squeeze(2).contiguous();
                            if (coverage.max().item<std::uint8_t>() != 0) alpha_covers = true;
                            masks[index] = mask_loss_weights(coverage, params.mask_unmasked_weight);
                            ++alpha_pictures;
                        }
                        variants[index] = train_caption_variants(params, image, index);
                    }
                }
            } catch (...) {
                // (one file that cannot be read fails the job: the others stop)
                stop = true;
                throw;
            }
        };
        const auto decode_begin = std::chrono::steady_clock::now();
        const auto decoders = static_cast<unsigned>(std::min<std::size_t>(
            files.size(), std::max(1u, std::thread::hardware_concurrency())));
        {
            // (one row for the batch: its files are read at once, on every core)
            TrainFileWork timed(job->id(), StageKind::TRAIN_DECODE,
                                std::to_string(files.size()) + " pictures");
            run_pool(decoders, decode_files, "train-decode");
        }
        // (the workers have no stage hooks of their own: a job cancelled
        // while they ran is found here, by this thread's)
        report_step(static_cast<int>(dataset.images.size()), static_cast<int>(dataset.images.size()));
        // (stopped for a job that is over, and this thread was not told: the
        // pictures are not all there, and nothing may go on as if they were)
        if (stop) throw CancelledSignal{};
        spdlog::info("[train] job={} decoded {} file(s) into {} picture(s) on {} thread(s) in {:.0f} ms",
                     job->id(), files.size(), dataset.images.size(), decoders,
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - decode_begin).count());
        if (alpha_masks) {
            spdlog::info("[train] job={} alpha masks: {} of {} trained picture entries have an alpha channel; the "
                         "rest are trained whole", job->id(), alpha_pictures.load(), trained_pictures.load());
            // A MASKED REQUEST WITH NO MASK IN IT: no trained picture has an
            // alpha channel, or every alpha is zero everywhere. Trained so,
            // the run would be an unmasked one, or one that counts every
            // picture at the unmasked weight alone (at 0: learns nothing),
            // and report success; that is not what was asked for. It is the
            // request's to change, so it is refused as one, not retried.
            // Judged from the alpha itself, not from the weights, which at
            // an unmasked weight close to 1 no longer tell a covered position
            // from an uncovered one.
            if (!alpha_pictures)
                throw JobFailure(ErrorReason::RequestInvalid,
                    "invalid training request: mask source alpha, and none of the "
                    + std::to_string(trained_pictures.load()) + " pictures has an alpha channel");
            if (!alpha_covers)
                throw JobFailure(ErrorReason::RequestInvalid,
                    "invalid training request: mask source alpha, and the alpha of every "
                                         "picture that has one is zero everywhere: nothing would be learned");
        }

        TrainState state;
        std::shared_ptr<PreparedSdxlPrompts> prompts;
        std::shared_ptr<const PreparedAnimaText> anima_prompts;
        std::vector<std::vector<std::size_t>> anima_variants;
        std::size_t anima_empty = 0;
        std::vector<std::pair<std::size_t, std::size_t>> anima_samples;
        std::vector<TrainRun::AnimaTextRow> anima_rows;   // (Anima `te`: token rows, in place of a text cache)
        // What the caches will hold, for the funding below.
        std::size_t latent_channels = 0, latent_element = 0, text_bytes = 0;
        if (params.family == ModelFamily::SDXL) {
            const auto request = train_request(*job);
            const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
            if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks))
                throw std::logic_error("training preparation preceded base model preparation");
            auto shape = sdxl_unet_shape(*prepared);
            if (train::trains_text_encoders(params)) {
                auto clips = make_sdxl_clip_shapes(prepared->inference_dtype);
                train::layout_adapters(train::TrainModules{&*shape, &*clips.clip_l, &*clips.clip_g}, params, state);
            } else {
                train::layout_adapters(*shape, params, state);
            }
            train::initialise_state(state, params.optimizer, params.seed);
            load_starting_point(params, state);
            // One token preparation per distinct caption text, plus the empty
            // caption used for dropped captions and for padding short ones.
            prompts = std::make_shared<PreparedSdxlPrompts>();
            const auto& tokenizer = dispatcher_for_generate()->clip_tokenizer();
            const auto add = [&](const std::string& text) {
                if (prompts->by_text.count(text)) return;
                GenerateParams one;
                one.positive_prompt = text;
                // (encoded only: a preview's guidance takes no part weights)
                const auto prepared_text = prepare_sdxl_prompts_host(one, tokenizer, /*weights_used=*/false);
                prompts->by_text[text] = prepared_text->by_text.at(text);
            };
            add("");
            // Captions are literal text, as the reference trainers read
            // them: a tag's brackets are part of the tag, not emphasis.
            // Preview prompts are prompts, with a prompt's syntax.
            for (const auto& image_variants : variants)
                for (const auto& text : image_variants)
                    if (!prompts->by_text.count(text))
                        prompts->by_text[text] = prepare_sdxl_prompt_literal(text, tokenizer);
            for (const auto& sample : params.samples) { add(sample.prompt); add(sample.negative); }
            // Latents in the inference dtype; and, unless the text encoders
            // run in the step, one context and pooled row per caption variant
            // (and the empty caption) at max_chunks windows, and each preview
            // prompt pair at the longer of its two.
            latent_channels = 4;
            latent_element = c10::elementSize(prepared->inference_dtype);
            if (!train::trains_text_encoders(params)) {
                const auto row = [&](std::size_t windows) {
                    return (windows * 77 * 2048 + 1280) * latent_element;
                };
                // (One row per entry's variant: entries with the same text
                // share a row in the cache, so this is the most it holds.)
                std::size_t rows = 1;
                for (const auto& image_variants : variants) rows += image_variants.size();
                text_bytes = rows * row(static_cast<std::size_t>(params.max_chunks));
                for (const auto& sample : params.samples)
                    text_bytes += 2 * row(std::max(prompts->by_text.at(sample.prompt).clip_l.size(),
                                                   prompts->by_text.at(sample.negative).clip_l.size()));
            }
        } else if (params.family == ModelFamily::Anima) {
            const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(model_identity());
            const auto host = identity ? identity->snapshot() : nullptr;
            if (!host) throw std::logic_error("training preparation preceded base model preparation");
            auto shape = make_anima_dit_shape(*host);
            // (with the `te` target the text encoder's linears are laid out
            // too, after the DiT's)
            Qwen3Model qwen_shape{nullptr};
            if (train::trains_text_encoders(params))
                qwen_shape = make_diffusion_qwen3_shape(ModelFamily::Anima, family_fixed_dtype(ModelFamily::Anima).value());
            train::layout_adapters(train::TrainModules{&*shape, nullptr, nullptr,
                                                       qwen_shape ? &*qwen_shape : nullptr}, params, state);
            train::initialise_state(state, params.optimizer, params.seed);
            load_starting_point(params, state);
            // One prompt list: the empty caption, every caption variant, then
            // every preview prompt and its negative.
            std::vector<std::string> texts{""};
            for (const auto& image_variants : variants)
                for (const auto& text : image_variants) texts.push_back(text);
            // (the empty caption and the captions are literal text; preview
            // prompts are prompts, with a prompt's syntax)
            const auto captions = texts.size();
            for (const auto& sample : params.samples) { texts.push_back(sample.prompt); texts.push_back(sample.negative); }
            std::vector<std::size_t> indices;
            anima_prompts = dispatcher_for_generate()->prepare_anima_prompts(texts, captions, indices);
            std::size_t next = 0;
            anima_empty = indices.at(next++);
            for (const auto& image_variants : variants) {
                anima_variants.emplace_back();
                for (std::size_t variant = 0; variant < image_variants.size(); ++variant)
                    anima_variants.back().push_back(indices.at(next++));
            }
            for (std::size_t sample = 0; sample < params.samples.size(); ++sample) {
                const auto positive = indices.at(next++);
                anima_samples.emplace_back(positive, indices.at(next++));
            }
            // fp32 latents of 16 channels; per distinct prompt its text rows
            // (Qwen3 states in bf16, or with the text encoder in the step its
            // Qwen3 token ids; T5 ids and weights) and, unless the context is
            // computed in the step, its context padded to 512 tokens.
            latent_channels = 16;
            latent_element = sizeof(float);
            const bool text_encoder = train::trains_text_encoders(params);
            const bool in_step = train::anima_text_in_step(params);
            for (const auto& prompt : anima_prompts->prompts) {
                text_bytes += prompt.qwen_ids.size() * (text_encoder ? sizeof(std::int64_t) : 1024 * 2)
                    + prompt.t5_ids.size() * (sizeof(std::int64_t) + sizeof(float));
                if (!in_step) text_bytes += std::max<std::size_t>(prompt.t5_ids.size(), 512) * 1024 * 2;
            }
            // With the text encoder in the step there is no text cache stage:
            // a prompt's rows are its token ids, made here.
            if (text_encoder) {
                for (const auto& prompt : anima_prompts->prompts) {
                    if (prompt.qwen_ids.empty())
                        throw std::logic_error("Anima prompt has no Qwen3 tokens; prepare_anima_text pads to one");
                    TrainRun::AnimaTextRow row;
                    row.ids = torch::tensor(prompt.qwen_ids, torch::kInt64).unsqueeze(0);
                    row.t5 = torch::tensor(prompt.t5_ids, torch::kInt64).unsqueeze(0);
                    row.t5w = torch::tensor(prompt.t5_weights, torch::kFloat32).unsqueeze(0);
                    anima_rows.push_back(std::move(row));
                }
            }
        } else {
            throw std::runtime_error("training for this model family is not implemented");
        }
        // The latents (both orientations with flip), and the state four
        // times: a segment's commit builds the new host master while the one
        // it replaces is still published, and the run's saver may hold two
        // earlier ones meanwhile (the one it is writing, and the one that
        // waits behind it).
        std::size_t latent_bytes = 0;
        for (const auto& image : dataset.images) {
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(image.bucket)];
            // (a held-out image has no flipped latent)
            latent_bytes += latent_channels * static_cast<std::size_t>(bucket.width / 8)
                * static_cast<std::size_t>(bucket.height / 8) * latent_element
                * (params.flip && !image.validation ? 2 : 1);
        }
        std::size_t state_bytes = state.params.nbytes() + state.m.nbytes() + state.v.nbytes();
        for (const auto& aux : state.aux) state_bytes += aux.nbytes();
        if (state.ema.defined()) state_bytes += state.ema.nbytes();
        const auto working_set = pixel_bytes + mask_bytes + latent_bytes + text_bytes + 4 * state_bytes;
        funding = fund(std::move(funding), working_set);

        std::lock_guard lock(run->mu);
        run->pixels = std::move(pixels);
        run->masks = std::move(masks);
        run->latents.assign(dataset.images.size(), {});
        run->text.assign(dataset.images.size(), {});
        run->caption_variants = std::move(variants);
        run->sdxl_prompts = std::move(prompts);
        run->anima_prompts = std::move(anima_prompts);
        run->anima_variant_prompt = std::move(anima_variants);
        run->anima_empty_prompt = anima_empty;
        run->anima_sample_prompt = std::move(anima_samples);
        if (!anima_rows.empty()) run->anima_text_rows = std::move(anima_rows);
        run->state = std::move(state);
        run->host_funding = std::move(funding);
        spdlog::info("[train] job={} prepared images={} buckets={} steps={} adapters={} parameters={} "
                     "host_mib={:.0f} (pixels {:.0f}, masks {:.0f}, latents {:.0f}, text {:.0f}, state {:.0f})",
                     job->id(), dataset.images.size(), dataset.buckets.size(), dataset.steps.size(),
                     run->state.adapters.size(), run->state.numel, working_set / 1048576.0,
                     pixel_bytes / 1048576.0, mask_bytes / 1048576.0, latent_bytes / 1048576.0,
                     text_bytes / 1048576.0, 4 * state_bytes / 1048576.0);
    }
};

// ---------------------------------------------------------------------------
// Latent cache: one stage per bucket geometry, so each is planned by the same
// VAE encode replay a generation job's image encode uses.
// ---------------------------------------------------------------------------
// (the loop of the cache's encodes, one image or flipped copy a pass: the plan traces one pass, which every pass folds
//  onto, so the shadow offsets walk each encode on the plan's one traced encode: 9.6 (c5h))
const std::string kCacheEncodes = "train_cache_encodes";
class SdxlTrainCacheLatentsStage final : public Stage {
public:
    SdxlTrainCacheLatentsStage(JobId job, SchedulingClass scheduling, ModelRef model,
                               OutputRef prepared, int bucket, int width, int height)
        : Stage(std::move(job), StageOp{ModelFamily::SDXL, StageStep::TrainCacheLatents}, scheduling, std::move(model)),
          bucket_(bucket), width_(width), height_(height) {
        declare_after(prepared);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlVae});
    }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        // A deterministic request's latents are encoded deterministically too.
        train::DeterministicScope deterministic(job->train().deterministic);
        auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || !prepared->metadata_ready) return {};
        const int max_batch = vae_tile_batch_limit(request, card, true);
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key.digest("sdxl", request.prepared_sdxl->commitment()).count("width", width_).count("height", height_)
               .count("max_batch", max_batch).count("vae_tile_size", request.vae_tile_size)
               .count("vae_tile_overlap", request.vae_tile_overlap);
        }, [&] {
            // The encode replay reads only this tensor's layout: one image of
            // this bucket, as the host prepares it for upload.
            auto pixels = std::make_shared<PreparedInpaint>();
            pixels->encode_image = at::empty({1, 3, height_, width_},
                at::TensorOptions().dtype(prepared->inference_dtype));
            request.prepared_inpaint = std::move(pixels);
            return least_tiled_plan(card, sdxl_vae_resource_plans(*prepared, card, keep_set(card), width_, height_,
                /*encode=*/true, request.vae_tile_overlap, max_batch, request.vae_tile_size, request,
                /*source_prepared_pixels=*/true, {}, -1, kCacheEncodes));
        });
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        train::DeterministicScope deterministic(job->train().deterministic);
        const auto& run = job->run();
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto dtype = pipeline->inference_dtype();
        const auto& images = run->dataset->buckets[static_cast<std::size_t>(bucket_)].images;
        const bool flips = job->train().flip;
        // The encodes, one pass each of the plan's loop (kCacheEncodes: its one traced pass, which every pass walks:
        // RepeatPasses::Independent -- each pass's latent goes to the host in it, nothing carried): each image still
        // to cache (an in-place retry skips those cached), then its flipped copy (a
        // held-out image is measured as it is: no flipped latent).
        // (the pixels are read in each pass, and released after the image's last: never all held at once)
        struct Encode {
            int index;
            bool flipped;
        };
        std::vector<Encode> encodes;
        throw_if_cancelled();   // (a bucket wholly cached -- an in-place retry -- still answers a cancel)
        for (const int index : images) {
            {
                std::lock_guard lock(run->mu);
                if (!run->pixels[static_cast<std::size_t>(index)].defined()) continue;
            }
            encodes.push_back({index, false});
            if (flips && !run->dataset->images[static_cast<std::size_t>(index)].validation)
                encodes.push_back({index, true});
        }
        int done = 0;
        torch::Tensor own;   // (the image's own latent, held for its flipped pass)
        fb::plan_repeat(kCacheEncodes, plan::Dim(static_cast<std::int64_t>(encodes.size())), [&](std::int64_t pass) {
            throw_if_cancelled();
            const auto& work = encodes[static_cast<std::size_t>(pass)];
            const auto encode = [&](const torch::Tensor& hwc) {
                const auto host = hwc.to(torch::kFloat32).div_(255.0f).permute({2, 0, 1})
                    .contiguous().unsqueeze(0).to(dtype);
                // (the prepared pixels arrive as the plan's meta_input makes them; the cast the plan traces after
                //  it is the card's -- a no-op, the host prepared them in the inference dtype)
                const auto image = fb::arriving_input(host, pipeline->device()).to(dtype);
                const auto latent = sdxl_vae_encode_to_latent(*pipeline, image, dtype,
                    request.vae_tile_overlap, {ComponentKind::VAE});
                return transfer_prepared_tensor(latent, torch::Device(torch::kCPU)).squeeze(0);
            };
            torch::Tensor pixels;
            {
                std::lock_guard lock(run->mu);
                pixels = run->pixels[static_cast<std::size_t>(work.index)];
            }
            torch::Tensor flipped;
            if (work.flipped) flipped = encode(pixels.flip({1}).contiguous());
            else own = encode(pixels);
            // (the image is done after its last pass: its flipped one, or its own when it has none)
            const bool last = static_cast<std::size_t>(pass) + 1 == encodes.size() ||
                              encodes[static_cast<std::size_t>(pass) + 1].index != work.index;
            if (!last) return;
            std::lock_guard lock(run->mu);
            run->latents[static_cast<std::size_t>(work.index)] = std::move(own);
            if (flips) {
                if (run->latents_flipped.size() != run->latents.size())
                    run->latents_flipped.assign(run->latents.size(), {});
                run->latents_flipped[static_cast<std::size_t>(work.index)] = std::move(flipped);
            }
            run->pixels[static_cast<std::size_t>(work.index)] = torch::Tensor();
            report_step(++done, static_cast<int>(images.size()));
        }, fb::RepeatPasses::Independent);
        log_latent_cache(*job, images, width_, height_);
        // A tiled encode is not the latent a whole-image encode gives (each
        // tile normalises on its own): said, so a difference between two
        // cards' results can be traced to it.
        if (const auto tiles = selected_vae_tiles(); tiles.tile_size > 0)
            spdlog::info("[train] job={} latents {}x{} were encoded in tiles of {} (batch {}): "
                         "the whole image does not fit this card", job->id(), width_, height_,
                         tiles.tile_size, tiles.tile_batch);
    }
private:
    int bucket_, width_, height_;
};

// ---------------------------------------------------------------------------
// Text cache: every caption variant through CLIP-L and CLIP-G once.
// ---------------------------------------------------------------------------
class SdxlTrainCacheTextStage final : public Stage {
public:
    SdxlTrainCacheTextStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef prepared)
        : Stage(std::move(job), StageOp{ModelFamily::SDXL, StageStep::TrainCacheText}, scheduling, std::move(model)) {
        declare_after(prepared);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlClipL, ModelSubkind::SdxlClipG});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        std::shared_ptr<const PreparedSdxlPrompts> prompts;
        {
            std::lock_guard lock(job->run()->mu);
            prompts = job->run()->sdxl_prompts;
        }
        if (!prepared || !prompts) return {};
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key.digest("sdxl", request.prepared_sdxl->commitment());
        }, [&] {
            return sdxl_text_resource_plans(*prepared, *prompts, card, keep_set(card));
        });
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        const auto& params = job->train();
        auto request = train_request(*job);
        {
            std::lock_guard lock(run->mu);
            request.prepared_prompts = run->sdxl_prompts;
        }
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto encoded = pipeline->encode_prompts_only(request);
        const auto& empty = encoded.by_text.at("");
        if (empty.num_chunks != 1) throw std::logic_error("empty caption did not encode to one chunk");
        // Every cached sequence has exactly max_chunks chunks, so a batch
        // stacks: short captions are padded with the empty caption's chunk
        // (what the encoder produces for an empty 77-token window) and long
        // ones are truncated.
        const auto fixed = [&](const SDXLPipeline::EncodedPrompt& prompt) {
            std::vector<torch::Tensor> pieces;
            const int kept = std::min(prompt.num_chunks, params.max_chunks);
            pieces.push_back(prompt.sequence.narrow(1, 0, 77 * kept));
            for (int chunk = kept; chunk < params.max_chunks; ++chunk) pieces.push_back(empty.sequence);
            return TrainRun::TextRow{torch::cat(pieces, 1).squeeze(0).contiguous(),
                                     prompt.pooled.squeeze(0).contiguous(), {}};
        };
        // (One row per distinct text: entries with the same caption share its
        // tensors, as an image's entries at several resolutions may.)
        std::map<std::string, TrainRun::TextRow> rows;
        std::vector<std::vector<TrainRun::TextRow>> text(run->caption_variants.size());
        for (std::size_t image = 0; image < run->caption_variants.size(); ++image) {
            for (const auto& caption : run->caption_variants[image]) {
                const auto [row, fresh] = rows.try_emplace(caption);
                if (fresh) row->second = fixed(encoded.by_text.at(caption));
                text[image].push_back(row->second);
            }
        }
        // Preview prompts keep their own length; the two sides of one
        // classifier-free-guidance pair are padded to the longer of the two.
        std::vector<TrainRun::SampleText> samples;
        for (const auto& sample : params.samples) {
            const auto& positive = encoded.by_text.at(sample.prompt);
            const auto& negative = encoded.by_text.at(sample.negative);
            const int chunks = std::max(positive.num_chunks, negative.num_chunks);
            const auto padded = [&](const SDXLPipeline::EncodedPrompt& prompt) {
                std::vector<torch::Tensor> pieces{prompt.sequence};
                for (int chunk = prompt.num_chunks; chunk < chunks; ++chunk) pieces.push_back(empty.sequence);
                return TrainRun::TextRow{torch::cat(pieces, 1).squeeze(0).contiguous(),
                                         prompt.pooled.squeeze(0).contiguous(), {}};
            };
            samples.push_back({padded(positive), padded(negative)});
        }
        log_text_cache(*job, "text", text);
        std::lock_guard lock(run->mu);
        run->text = std::move(text);
        run->empty_text = fixed(empty);
        run->sample_text = std::move(samples);
    }
};

// The clean shared UNet copy of this card, pinned for the stage and held
// read-only: adapters live in the stage's thread-local scope, never in the
// module, so the copy stays the one generation uses.
class ResidentSdxlUnet {
public:
    explicit ResidentSdxlUnet(SDXLPipeline& pipeline)
        : hold_(pipeline.ensure_vram_for_stage(0, {ComponentKind::UNet})), unet_(pipeline.unet_slot()) {
        (void)pipeline.get_unet();
        const auto token = pipeline.token_unet();
        if (token == kNoTenant) throw std::logic_error("training UNet load published no residency token");
        hold_.adopt(pipeline.device().index(), token);
        if (!hold_.holds(token))
            throw std::runtime_error("training UNet residency retired before execution pin");
        access_ = pipeline.access_unet({});
        if (unet_->streaming()) throw std::logic_error("training requires a resident UNet");
    }
    SDXLUNet& unet() { return unet_; }
private:
    TenancyPins hold_;
    SDXLUNet& unet_;
    LoraScope access_;
};

// Weight bookkeeping of the resident UNet for a training-side plan: the same
// figures a denoise plan declares for the same prepared representation.
SDXLUNet sdxl_train_unet_model(const PreparedSdxlWeights& prepared, const Gpu& card,
                               StageResourcePlan& plan) {
    auto unet = foxburrow::sdxl_unet_plan_model(prepared, plan);
    plan.representation = "layout:" + std::to_string(unet.layout_hash);
    plan.retained_components = {prepared.unet_key};
    // (a training step's UNet is the resident one: its convolutions packed as the loader packs them, the pack's
    //  scratch in the plan's load measure)
    sdxl_unet_plan_card_weights(unet.model, prepared, card, plan, true);
    return unet.model;
}

// ---------------------------------------------------------------------------
// Text encoders inside the step (SDXL's `te` adapter target). The captions
// are then not cached: every stage that conditions the UNet holds both
// encoders beside it and encodes the token rows it needs itself, with the
// step's adapters bound, so the previews show the encoders as trained.
//
// The emphasis weights a prompt's (parentheses:1.2) carry are applied after
// the encoders as generation applies them (apply_emphasis in pipeline.cpp:
// scale each token's state, then restore the window's mean), here as device
// operators inside the step so the gradient passes through them. A job none
// of whose texts carries a weight runs none of it.
// ---------------------------------------------------------------------------

// Both text encoders of this card, resident and pinned for the stage and held
// read-only like the UNet (ResidentSdxlUnet).
class ResidentSdxlClips {
public:
    explicit ResidentSdxlClips(SDXLPipeline& pipeline)
        : hold_(pipeline.ensure_vram_for_stage(0, {ComponentKind::CLIP_L, ComponentKind::CLIP_G})) {
        clip_l_ = pipeline.get_clip_l();
        clip_g_ = pipeline.get_clip_g();
        for (const auto token : {pipeline.token_clip_l(), pipeline.token_clip_g()}) {
            if (token == kNoTenant) throw std::logic_error("training text encoder load published no residency token");
            hold_.adopt(pipeline.device().index(), token);
            if (!hold_.holds(token))
                throw std::runtime_error("training text encoder residency retired before execution pin");
        }
        access_l_ = pipeline.access_clip_l({});
        access_g_ = pipeline.access_clip_g({});
        if (clip_l_->stream_host || clip_g_->stream_host)
            throw std::logic_error("training requires resident text encoders");
    }
    CLIPLEncoder& clip_l() { return clip_l_; }
    CLIPGEncoder& clip_g() { return clip_g_; }
private:
    TenancyPins hold_;
    CLIPLEncoder clip_l_{nullptr};
    CLIPGEncoder clip_g_{nullptr};
    LoraScope access_l_, access_g_;
};

// Anima's text encoder, resident for a stage that runs it with the training
// adapters bound (the `te` adapter target). Loaded as the stage's committed
// plan describes it (resident, the request's empty adapter stack: the shared
// copy a generation without LoRAs uses), read-shared, and let go at the end.
class ResidentAnimaQwen {
public:
    explicit ResidentAnimaQwen(AnimaPipeline& pipeline) : pipeline_(pipeline) {
        pipeline_.release_qwen_handle();
        // (A constructor that throws runs no destructor: the pipeline's hold
        // on the encoder, which keeps the shared copy from being unloaded for
        // every family that uses it, is let go here as well.)
        try {
            qwen_ = pipeline_.load_qwen();
            if (qwen_->streamer_.enabled()) throw std::logic_error("training requires a resident text encoder");
            for (const auto& module : qwen_->modules(/*include_self=*/false))
                if (const auto* linear = dynamic_cast<const nn::LinearImpl*>(module.get());
                    linear && !linear->loras.empty())
                    throw std::logic_error("training requires a text encoder without adapters of its own");
            guard_.emplace(pipeline_.qwen_mutex(), pipeline_.device(), SharedModuleGuard::Mode::Shared);
            record_module_stream(*qwen_, pipeline_.device());
        } catch (...) {
            guard_.reset();
            pipeline_.release_qwen_handle();
            throw;
        }
    }
    ~ResidentAnimaQwen() {
        guard_.reset();
        pipeline_.release_qwen_handle();
    }
    ResidentAnimaQwen(const ResidentAnimaQwen&) = delete;
    ResidentAnimaQwen& operator=(const ResidentAnimaQwen&) = delete;
    Qwen3Model& qwen() { return qwen_; }
private:
    AnimaPipeline& pipeline_;
    Qwen3Model qwen_{nullptr};
    std::optional<SharedModuleGuard> guard_;
};

// What a plan that also holds both encoders adds to one that holds the UNet:
// their resident bytes and upload, as the text-encode stage's plan declares
// them for the same prepared weights.
void add_sdxl_clip_residency(StageResourcePlan& plan, const PreparedSdxlWeights& prepared, const Gpu& card,
                             const std::vector<ContentKey>& clip_keys) {
    const auto text = sdxl_text_resource_plans(prepared, PreparedSdxlPrompts{}, card, clip_keys);
    if (text.empty() || text.front().streamed)
        throw std::logic_error("SDXL text-encoder plan has no resident alternative");
    const auto& resident = text.front();
    plan.retained_components.insert(plan.retained_components.end(), resident.retained_components.begin(),
                                    resident.retained_components.end());
    plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, resident.resident_weights_bytes);
    plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, resident.initial_h2d_bytes);
    // (the encoders load in the stage beside the UNet: each load's scratch its own pool, held to the stage's end, E42)
    plan.transient_load_bytes = checked_resource_add(plan.transient_load_bytes, resident.transient_load_bytes);
}

// The components a stage that conditions the UNet keeps on its card.
std::vector<ModelSubkind> sdxl_training_components(bool text_encoders) {
    if (!text_encoders) return {ModelSubkind::SdxlUnet};
    return {ModelSubkind::SdxlUnet, ModelSubkind::SdxlClipL, ModelSubkind::SdxlClipG};
}

std::vector<ContentKey> sdxl_clip_keys(const Stage& stage) {
    return identity_keys(stage, {ModelSubkind::SdxlClipL, ModelSubkind::SdxlClipG});
}

constexpr std::int64_t kClipTokens = 77;

// Host token rows of `texts`, each as exactly `chunks` 77-token windows (a
// short text is padded with the empty prompt's window, a long one cut):
// row = text * chunks + window.
struct SdxlTokenRows {
    torch::Tensor ids_l, ids_g;            // int64 [rows, 77]
    torch::Tensor eos;                     // fp32 [rows, 77, 1], 1 at CLIP-G's end-of-text token
    torch::Tensor emphasis;                // fp32 [rows, 77, 2], each token's weight for CLIP-L and CLIP-G
};

// Whether any tokenised text of the job weighs a token other than 1.
bool sdxl_prompts_weighted(const PreparedSdxlPrompts& prompts) {
    for (const auto& [text, prepared] : prompts.by_text)
        for (const auto* chunks : {&prepared.clip_l, &prepared.clip_g})
            for (const auto& chunk : *chunks)
                for (const float weight : chunk.weights)
                    if (weight != 1.0f) return true;
    return false;
}

SdxlTokenRows sdxl_token_rows(const PreparedSdxlPrompts& prompts, const std::vector<std::string>& texts,
                              int chunks) {
    const auto& empty = prompts.by_text.at("");
    if (empty.clip_l.empty() || empty.clip_g.empty())
        throw std::logic_error("the empty caption has no token window");
    const auto rows = static_cast<std::int64_t>(texts.size()) * chunks;
    SdxlTokenRows out;
    out.ids_l = torch::zeros({rows, kClipTokens}, torch::kLong);
    out.ids_g = torch::zeros({rows, kClipTokens}, torch::kLong);
    out.eos = torch::zeros({rows, kClipTokens, 1}, torch::kFloat32);
    auto* left = out.ids_l.data_ptr<std::int64_t>();
    auto* right = out.ids_g.data_ptr<std::int64_t>();
    out.emphasis = torch::ones({rows, kClipTokens, 2}, torch::kFloat32);
    auto* eos = out.eos.data_ptr<float>();
    auto* emphasis = out.emphasis.data_ptr<float>();
    for (std::size_t text = 0; text < texts.size(); ++text) {
        const auto found = prompts.by_text.find(texts[text]);
        if (found == prompts.by_text.end()) throw std::logic_error("a training text was not tokenised");
        const auto& prepared = found->second;
        for (int window = 0; window < chunks; ++window) {
            const bool own = static_cast<std::size_t>(window) < prepared.clip_l.size();
            const auto& l = own ? prepared.clip_l[static_cast<std::size_t>(window)] : empty.clip_l.front();
            const auto& g = own ? prepared.clip_g[static_cast<std::size_t>(window)] : empty.clip_g.front();
            if (l.tokens.size() != static_cast<std::size_t>(kClipTokens) || g.tokens.size() != l.tokens.size()
                || l.weights.size() != l.tokens.size() || g.weights.size() != l.tokens.size())
                throw std::logic_error("a prepared CLIP window is not 77 tokens");
            const auto row = static_cast<std::int64_t>(text) * chunks + window;
            // End of text is the largest id of CLIP-G's window (it pads with
            // 0); the first one, as the encoder's own argmax picks it.
            std::int64_t last = 0;
            for (std::int64_t token = 0; token < kClipTokens; ++token) {
                left[row * kClipTokens + token] = l.tokens[static_cast<std::size_t>(token)];
                right[row * kClipTokens + token] = g.tokens[static_cast<std::size_t>(token)];
                emphasis[(row * kClipTokens + token) * 2] = l.weights[static_cast<std::size_t>(token)];
                emphasis[(row * kClipTokens + token) * 2 + 1] = g.weights[static_cast<std::size_t>(token)];
                if (g.tokens[static_cast<std::size_t>(token)] > g.tokens[static_cast<std::size_t>(last)]) last = token;
            }
            eos[row * kClipTokens + last] = 1.0f;
        }
    }
    return out;
}

// How many windows a text's own tokens take.
int sdxl_text_chunks(const PreparedSdxlPrompts& prompts, const std::string& text) {
    return static_cast<int>(prompts.by_text.at(text).clip_l.size());
}

// Both encoders over token rows of `batch` texts: the cross-attention context
// [batch, windows * 77, 2048] (CLIP-L's and CLIP-G's penultimate states side
// by side, a text's windows end to end) and each text's pooled embedding
// [batch, 1280], which is its first window's. `eos` is in the compute dtype.
struct SdxlTextOutput {
    at::Tensor context, pooled;
};

// One encoder's states [rows, 77, C] with each token scaled by its weight
// [rows, 77, 1] and every window's mean restored, in fp32. A window whose
// scaled mean is too near zero to divide by keeps the scaled states, and the
// half range is kept on the way back. This is A1111's rule as it stands.
// Generation (apply_emphasis, pipeline.cpp) has since 062a92f9 one thing
// more: a ratio that cancellation rather than the weights produced is
// replaced there. That is NOT done here, so a weighted caption on an encoder
// whose window mean has cancelled trains against the ratio generation would
// have replaced.
at::Tensor sdxl_emphasised(const at::Tensor& states, const at::Tensor& weights) {
    const auto plain = states.to(at::kFloat);
    const auto scaled = plain * weights;
    const std::vector<std::int64_t> window{1, 2};
    const auto before = plain.mean(window, /*keepdim=*/true);
    const auto after = scaled.mean(window, /*keepdim=*/true);
    const auto usable = at::logical_and(after.abs().gt(1e-4), before.ne(0));
    auto restored = scaled * at::where(usable, before / after, at::ones_like(after));
    if (states.scalar_type() == at::kHalf) restored = restored.clamp(-65504.0, 65504.0);
    return restored.to(states.scalar_type());
}

// `emphasis` is the rows' token weights [rows, 77, 2] in fp32, or undefined
// when no text of the job carries one.
SdxlTextOutput sdxl_encode_token_rows(CLIPLEncoder& clip_l, CLIPGEncoder& clip_g, const at::Tensor& ids_l,
    const at::Tensor& ids_g, const at::Tensor& eos, const at::Tensor& emphasis, std::int64_t batch) {
    if (batch <= 0 || ids_l.size(0) % batch || ids_l.sizes() != ids_g.sizes())
        throw std::logic_error("text token rows do not divide into the batch");
    const auto windows = ids_l.size(0) / batch;
    auto left = clip_l->forward(ids_l);
    auto right = clip_g->forward_masked(ids_g, eos, /*return_layer=*/-2);
    if (emphasis.defined()) {
        left = sdxl_emphasised(left, emphasis.narrow(-1, 0, 1));
        right.first = sdxl_emphasised(right.first, emphasis.narrow(-1, 1, 1));
    }
    const auto context = at::cat({left, right.first}, -1)
        .view({batch, windows * kClipTokens, left.size(-1) + right.first.size(-1)});
    return {context, right.second.view({batch, windows, right.second.size(-1)}).select(1, 0)};
}

// ---------------------------------------------------------------------------
// One optimizer step of SDXL. The same expressions run on the resident UNet
// during a segment and on the Meta shape module while planning it.
// ---------------------------------------------------------------------------
struct SdxlTrainBatch {
    at::Tensor latents;      // [B, 4, h, w] fp32
    at::Tensor noise;        // [B, 4, h, w] fp32
    at::Tensor sigma;        // [B] fp32
    at::Tensor weight;       // [B] fp32 loss weight
    at::Tensor context;      // [B, T, 2048] compute dtype
    at::Tensor added;        // [B, 2816] compute dtype
    at::Tensor timestep;     // [B] fp32

    // As the ordered list a step runner carries (the common four first).
    std::vector<at::Tensor> tensors() const {
        return {latents, noise, sigma, weight, context, added, timestep};
    }
};
enum SdxlStepInput : std::size_t { kSdxlContext = kStepCommon, kSdxlAdded, kSdxlTimestep, kSdxlInputs };

// SDXL's objective: epsilon or v prediction on the variance-preserving input,
// read by the UNet in the compute dtype.
StepObjective sdxl_objective(SDXLUNet& unet, bool v_prediction, c10::ScalarType dtype) {
    StepObjective objective;
    objective.kind = v_prediction ? train::Prediction::Velocity : train::Prediction::Epsilon;
    objective.input_dtype = dtype;
    objective.predict = [&unet](const at::Tensor& noised, const StepInputs& inputs) {
        if (inputs.size() != kSdxlInputs) throw std::logic_error("SDXL training step expects seven inputs");
        return unet->forward(noised, inputs[kSdxlTimestep], inputs[kSdxlContext], inputs[kSdxlAdded], nullptr);
    };
    return objective;
}

// The same step with the text encoders inside it: the inputs carry token rows
// in place of a cached context and pooled embedding, and the size
// conditioning the pooled embedding is joined with.
enum SdxlTextStepInput : std::size_t {
    kSdxlIdsL = kStepCommon,   // int64 [B * windows, 77]
    kSdxlIdsG,                 // int64 [B * windows, 77]
    kSdxlEos,                  // compute dtype [B * windows, 77, 1]
    kSdxlEmphasis,             // fp32 [B * windows, 77, 2]
    kSdxlSize,              // fp32 [B, 1536]
    kSdxlTextTimestep,         // fp32 [B]
    kSdxlTextInputs
};

StepObjective sdxl_text_objective(SDXLUNet& unet, CLIPLEncoder& clip_l, CLIPGEncoder& clip_g,
                                  bool v_prediction, c10::ScalarType dtype, bool weighted) {
    StepObjective objective;
    objective.kind = v_prediction ? train::Prediction::Velocity : train::Prediction::Epsilon;
    objective.input_dtype = dtype;
    objective.predict = [&unet, &clip_l, &clip_g, dtype, weighted](const at::Tensor& noised,
                                                                   const StepInputs& inputs) {
        if (inputs.size() != kSdxlTextInputs)
            throw std::logic_error("SDXL text-encoder training step expects ten inputs");
        const auto text = sdxl_encode_token_rows(clip_l, clip_g, inputs[kSdxlIdsL], inputs[kSdxlIdsG],
            inputs[kSdxlEos], weighted ? inputs[kSdxlEmphasis] : at::Tensor(), noised.size(0));
        const auto added = at::cat({text.pooled.to(at::kFloat), inputs[kSdxlSize]}, -1).to(dtype);
        return unet->forward(noised, inputs[kSdxlTextTimestep], text.context, added, nullptr);
    };
    return objective;
}

// The batch shapes of steps [begin, end) in schedule order, run-length coded.
// A segment's plan depends on the order (see replay_segment_schedule), so this
// is what identifies it in the plan cache.
void key_segment_shapes(plan::PlanKey& key, const TrainDataset& dataset, int begin, int end) {
    std::int64_t runs = 0;
    for (int index = begin; index < end; ++runs) {
        const auto shape = train_step_shape(dataset, index);
        int run = 1;
        while (index + run < end && train_step_shape(dataset, index + run) == shape) ++run;
        const auto name = "segment." + std::to_string(runs);
        key.count(name + ".width", shape.width).count(name + ".height", shape.height)
           .count(name + ".batch", shape.batch).count(name + ".steps", run);
        index += run;
    }
    key.count("segment.runs", runs);
}

// A segment's working memory is one best-fit block pool that lives for the
// whole stage and never splits or returns a block, so how large it grows
// depends on the order the batch shapes arrive in. Replays the segment's
// steps on Meta in schedule order through the same pool model. A step that
// leaves the pool exactly as it found it will do so every time it meets that
// pool again, so a shape is replayed only until that holds for it; any growth
// since makes every shape due again. Must run inside a pooled Meta trace.
void replay_segment_schedule(const TrainDataset& dataset, int begin, int end,
    const std::function<void(const TrainBatchShape&)>& step) {
    SettledReplays<TrainBatchShape> replays;
    for (int index = begin; index < end; ++index) {
        const auto shape = train_step_shape(dataset, index);
        if (!replays.settled(shape)) replays.replay(shape, [&] { step(shape); });
    }
}

// The workspace pool a segment of several batch shapes should start with.
//
// Left to grow as steps arrive, the pool depends on their order: a shape's
// blocks serve a later, smaller shape (best fit finds each tensor a block at
// least its size and at most four times it, plan::pool_block_serves), but
// not a later, larger one, which grows a full set of its own beside them (as
// does a shape whose tensors are less than a quarter the size of the free
// blocks: the rule refuses blocks that large). Three Anima buckets of one
// resolution came to 32 GiB that way against 19 GiB for the largest alone,
// and the segment fell back to checkpointing. Replays the shapes largest
// first, each until it leaves the pool unchanged, in a pool of its own, and
// returns the blocks that pool grew. Empty for a segment of one shape. Must
// run inside the segment's pooled Meta trace (the state vectors it steps
// live there).
std::vector<std::size_t> segment_pool_prewarm(const TrainDataset& dataset, int begin, int end,
    const std::function<void(const TrainBatchShape&)>& step) {
    std::set<TrainBatchShape> distinct;
    for (int index = begin; index < end; ++index) distinct.insert(train_step_shape(dataset, index));
    if (distinct.size() < 2) return {};
    std::vector<TrainBatchShape> shapes(distinct.begin(), distinct.end());
    // Largest by what passes through the denoiser at once: of a step taken
    // in micro-batches, its largest micro-batch. (Ordered by whole batches, a
    // batch of four in a smaller bucket came before a batch of two in a
    // larger one, whose micro-batch of two is the larger, and the pool grew
    // both sets: 6.3 GiB against 3.1.)
    const auto elements = [](const TrainBatchShape& shape) {
        const int together = micro_batch_size > 0 ? std::min(shape.batch, micro_batch_size) : shape.batch;
        return static_cast<std::int64_t>(shape.width) * shape.height * together;
    };
    std::stable_sort(shapes.begin(), shapes.end(), [&](const TrainBatchShape& a, const TrainBatchShape& b) {
        return elements(a) > elements(b);
    });
    MetaAllocationTraceScope pool(512, true);
    for (const auto& shape : shapes) {
        // A step that leaves the pool as it found it will do so again.
        for (int pass = 0; pass < 16; ++pass) {
            const auto before = current_meta_pool_state();
            step(shape);
            if (before == current_meta_pool_state()) break;
        }
    }
    return current_meta_pool_slot_sizes();
}

// The alternatives a segment offers, fastest first: {graph, checkpoint}.
// A captured step is one submission instead of thousands of launches, which
// is worth more than the forward that checkpointing repeats.
//
// A deterministic request offers one: checkpointed and uncaptured. Which
// alternative a card takes depends on what else it holds at that moment, and
// a retry must not take another; and the matrix-form attention such a request
// runs keeps a [heads, tokens, tokens] fp32 matrix per attention, which only
// one block at a time can afford.
//
// Checkpointing is a period (train::CheckpointingScope): no block, every
// fourth, every second, three of every four, every block. Each step down
// keeps fewer blocks' activations and runs more blocks' forward twice, so
// the ones between are what a card takes that cannot hold the whole graph
// but can hold more than one block of it (WP-6c).
//
// Below every block checkpointed there is one more thing to give up: the
// batch. With more than one sample a step, the same step is also offered as
// micro-batches of half the batch, a quarter, down to one sample, whose
// gradients accumulate before the one update (every block checkpointed: the
// alternatives a card takes only when the whole batch fits it in no form).
// (The stage offers them less the rungs outgrown: without_outgrown_plans.)
std::vector<TrainPlanMode> train_plan_modes(const TrainParams& params, const Gpu& card,
                                            std::size_t graph_shapes) {
    std::vector<TrainPlanMode> modes;
    if (params.deterministic) return {{false, 1, 0}};
    // (No captured step with Anima's text encoder or LLM adapter in it: the
    // text rows a step reads are as long as its captions, and a graph's inputs
    // are fixed. And
    // none once the card has built its lifetime's worth of graphs.)
    const bool graphs = training_tuning().cuda_graph && !train::anima_text_in_step(params) && graph_shapes > 0
        && train_graphs_available(card.cuda_index(), graph_shapes) && !train_graph_failed(params);
    if (graphs)
        for (const int period : kCheckpointPeriods) modes.push_back({true, period, 0});
    for (const int period : kCheckpointPeriods) modes.push_back({false, period, 0});
    for (int micro = params.batch / 2; micro >= 1; micro /= 2) {
        if (graphs) modes.push_back({true, 1, micro});
        modes.push_back({false, 1, micro});
    }
    // Diagnostic ([training] plan_only): one alternative only, to measure it.
    // "whole", "checkpoint" (every block), "checkpoint2", "checkpoint4",
    // "checkpoint3of4", "micro1", "micro2" (every block checkpointed, in
    // micro-batches of that many samples), each with "+graph" for the
    // captured form.
    const auto& only = training_tuning().plan_only;
    if (!only.empty()) {
        // (A segment that is offered no graph -- no shape with enough steps,
        // or the card's lifetime of graphs used up -- runs the same choice
        // of checkpointing without one, rather than nothing.)
        const auto name = only.substr(0, only.find('+'));
        const bool micro_form = name.rfind("micro", 0) == 0;
        const int micro = micro_form ? std::atoi(name.c_str() + std::strlen("micro")) : 0;
        const int checkpoint = micro_form || name == "checkpoint" ? 1 : name == "whole" ? 0
            : name == "checkpoint3of4" ? -4 : std::atoi(name.c_str() + std::strlen("checkpoint"));
        const bool graph = only.find("graph") != std::string::npos
            && std::any_of(modes.begin(), modes.end(), [](const auto& mode) { return mode.graph; });
        // A request the named alternative does not exist for (micro-batches
        // of two, of a batch of two) keeps every alternative: a segment
        // offered no plan is never placed, and holds its card while it waits.
        const auto wanted = [&](const auto& mode) {
            return mode.graph == graph && mode.checkpoint == checkpoint && mode.micro == micro;
        };
        if (std::any_of(modes.begin(), modes.end(), wanted))
            std::erase_if(modes, [&](const auto& mode) { return !wanted(mode); });
        else
            spdlog::warn("[train] plan_only = {} names no alternative of this request (batch {}); offering all",
                         only, params.batch);
    }
    return modes;
}

// A segment's alternatives as its stage offers them: the cached plans, less
// every one on a rung the request has outgrown on this card
// (note_train_plan_overran). Filtered here, on each read, and not in the
// replay: the cache keeps every alternative under a key that does not change
// when a rung is outgrown, so a stage whose plans were built ahead is not
// rebuilt on the scheduler's thread. When every one is outgrown, the last
// (the one that keeps least, and a deterministic request's only one) stays: a
// segment offered no plan is never placed.
std::vector<StageResourcePlan> without_outgrown_plans(const TrainParams& params, const Gpu& card,
                                                      std::vector<StageResourcePlan> plans) {
    const auto outgrown = train_plan_outgrown_rung(params, card.cuda_index());
    if (outgrown < 0 || plans.empty()) return plans;
    auto last = plans.back();
    std::erase_if(plans, [&](const auto& plan) {
        return train_plan_rung(params, plan_mode_of(plan.representation)) <= outgrown;
    });
    if (plans.empty()) plans.push_back(std::move(last));
    return plans;
}

// The body of every segment plan, inside the caller's pooled Meta trace and
// operator-planning scope: the segment's steps in schedule order, as the
// stage runs them operator by operator. With `graph` the stage runs all of
// it in the pool its captured steps share (run_training_steps), so the
// caller's trace is that pool: the same steps, and from each captured
// shape's second step on the fixed inputs its graph reads, which stay. The
// caller declares the trace's high-water as the plan's graph storage.
//
// `meta_inputs(shape, variant)` gives a step's inputs. A family whose steps
// of one batch shape differ in the sizes of other inputs (Anima with its LLM
// adapter in the step: every caption has its own token counts) names
// `variants` input sets that between them bound every such step, and each
// replayed step runs all of them; a captured graph has no such freedom, so
// that family offers none.
void replay_training_plan(const TrainDataset& dataset, int begin, int end,
    const TrainOptimizerSpec& optimizer, const TrainState& layout, train::DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, c10::ScalarType dtype, bool graph,
    const std::function<StepInputs(const TrainBatchShape&, int)>& meta_inputs,
    const StepObjective& family_objective, const TrainParams& params, int checkpoint, int variants = 1) {
    // (the family's objective with the request's loss: the same in the run)
    auto objective = family_objective;
    objective.loss = step_loss(params.noise);
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("a training plan replays inside an operator-planning scope");
    if (graph && variants != 1) throw std::logic_error("a captured training step has one input geometry");
    auto& plan = scope->plan();
    const auto run_step = [&](const StepInputs& inputs) {
        train::set_step_hyper(optimizer, device, optimizer.lr, 0);
        train::set_step_dropout(params.adapter, layout, device, 0);
        train_step(optimizer, layout, device, modules, dtype, inputs, objective);
    };
    const auto step = [&](const TrainBatchShape& shape) {
        for (int variant = 0; variant < variants; ++variant) run_step(meta_inputs(shape, variant));
    };
    const auto graph_shapes = graph ? train_graph_shapes(dataset, begin, end) : std::vector<TrainBatchShape>{};
    {
        // The pool the segment starts with (several shapes only): found in a
        // pool of its own, then grown in the segment's, as the stage does.
        // Its steps are not the segment's: their cost figures are dropped.
        const auto operations = plan.compute_operations;
        const auto invocations = plan.operator_invocations;
        plan.workspace_prewarm = segment_pool_prewarm(dataset, begin, end, step);
        plan.compute_operations = operations;
        plan.operator_invocations = invocations;
        prewarm_pool(plan.workspace_prewarm, at::TensorOptions().device(at::kMeta));
    }
    int replayed = 0;
    // (With graphs: how many steps of each captured shape have been
    // replayed, and the fixed inputs made before its first.)
    std::map<TrainBatchShape, int> seen;
    std::vector<StepInputs> fixed;
    const auto captured = [&](const TrainBatchShape& shape) {
        return std::find(graph_shapes.begin(), graph_shapes.end(), shape) != graph_shapes.end();
    };
    replay_segment_schedule(dataset, begin, end, [&](const TrainBatchShape& shape) {
        if (captured(shape)) {
            const auto inputs = meta_inputs(shape, 0);
            if (++seen[shape] == 1) {
                fixed.emplace_back();
                for (const auto& input : inputs) fixed.back().push_back(at::empty_like(input));
            }
            run_step(inputs);
        } else {
            step(shape);
        }
        replayed += variants;
    });
    // (E40: the whole simulated pool, for the stage to compare its real one with)
    plan.simulated_pool = current_meta_pool_slot_sizes();
    if (training_tuning().pool_trace) {
        // Free slots only: the state vectors hold theirs for the whole stage.
        const auto pool = current_meta_pool_state();
        log_pool_histogram(graph ? "plan-graph" : "plan", "live=" + std::to_string(pool.live),
                           begin, end, pool.free_slots);
    }
    // The replay ran only as many steps as the pool needed to settle; the
    // stage runs all of them. Price the whole segment, so alternatives and
    // segments of different lengths are compared on what they will cost.
    const double steps = static_cast<double>(std::max(1, end - begin));
    const double scale = steps / static_cast<double>(std::max(1, replayed));
    plan.compute_operations *= scale;
    plan.operator_invocations = static_cast<std::uint64_t>(
        std::llround(static_cast<double>(plan.operator_invocations) * scale));
    if (!graph) return;
    const auto& shapes = graph_shapes;
    std::size_t driver = 0;
    auto* const arena = fb::FbCudaAllocator::instance().arena(scope->cuda_index());
    for (const auto& shape : shapes) {
        // The instantiated graph's driver memory, as the stage will claim it.
        const auto graph_driver = train_graph_driver_bytes(train_graph_key(params, checkpoint, shape));
        driver = checked_resource_add(driver, arena && graph_driver
            ? arena->external_allocation_size(graph_driver) : graph_driver);
    }
    plan.external_bytes = checked_resource_add(plan.external_bytes, driver);
    // A replay is one submission per step, whatever the step launches eagerly
    // (the arithmetic, and so compute_operations, is unchanged); the steps of
    // a shape without a graph still launch everything.
    int replayed_steps = 0;
    for (int index = begin; index < end; ++index)
        if (std::find(shapes.begin(), shapes.end(), train_step_shape(dataset, index)) != shapes.end())
            ++replayed_steps;
    const double all_steps = static_cast<double>(std::max(1, end - begin));
    const double eager_share = (all_steps - replayed_steps) / all_steps;
    plan.operator_invocations = static_cast<std::uint64_t>(replayed_steps)
        + static_cast<std::uint64_t>(std::llround(static_cast<double>(plan.operator_invocations) * eager_share));
}

// Replays complete optimizer steps (forward, loss, backward, update) of the
// segment on Meta, with the trainable state inside the trace.
std::vector<StageResourcePlan> sdxl_train_segment_plans(const PreparedSdxlWeights& prepared,
    const TrainJob& job, const Gpu& card, int begin, int end, const std::vector<ContentKey>& clip_keys) {
    const auto& params = job.train();
    const auto& run = *job.run();
    TrainState layout;
    {
        std::lock_guard lock(job.run()->mu);
        if (!run.state.initialised) return {};
        layout.slots = run.state.slots;
        layout.adapters = run.state.adapters;
        layout.numel = run.state.numel;
    }
    const auto dtype = prepared.inference_dtype;
    const std::int64_t tokens = 77LL * params.max_chunks;
    const bool text_encoders = train::trains_text_encoders(params);
    std::vector<StageResourcePlan> alternatives;
    // Alternatives, each replayed exactly: every block's activations kept for
    // backward, or blocks checkpointed (less memory, one more forward); and
    // each of those with the step of every batch shape captured as a CUDA
    // graph (its pool is extra durable storage), or run operator by operator.
    for (const auto& [graph, checkpoint, micro] : train_plan_modes(params, card,
             train_graph_shapes(*run.dataset, begin, end).size())) {
        MicroBatchScope micro_batches(micro);
        StageResourcePlan plan;
        auto model = sdxl_train_unet_model(prepared, card, plan);
        plan.representation = "sdxl-train:" + plan.representation
            + ":adapter=" + params.adapter.type + ":rank=" + std::to_string(params.adapter.rank)
            + kCheckpointTag + std::to_string(checkpoint) + kGraphTag + (graph ? "1" : "0")
            + kMicroTag + std::to_string(micro);
        plan.forward_count = static_cast<std::uint64_t>(std::max(1, end - begin));
        SdxlClipShapes clips;
        if (text_encoders) {
            clips = make_sdxl_clip_shapes(dtype);
            add_sdxl_clip_residency(plan, prepared, card, clip_keys);
            plan.representation += ":te=1";
        }
        const auto modules = train::adapter_modules(train::TrainModules{&*model,
            text_encoders ? &*clips.clip_l : nullptr, text_encoders ? &*clips.clip_g : nullptr}, layout);
        train::CheckpointingScope checkpointing(checkpoint);
        train::DeterministicScope deterministic(params.deterministic);
        MetaAllocationTraceScope trace(512, true);
        MetaOperatorPlanningScope operators(card.cuda_index(), plan,
            fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
        const auto meta = at::TensorOptions().device(at::kMeta);
        const auto session_workspace = simulated_session_workspace(graph);   // (E40: first, held to the end)
        auto device = train::make_meta_state(layout, params.optimizer);
        train::prepare_dora(layout, params.optimizer, device, modules,
                            /*initialise=*/begin == 0 && params.init_lora.empty());
        train::prepare_dropout(params.adapter, layout, device);
        const auto meta_inputs = [&](const TrainBatchShape& shape, int) -> StepInputs {
            const std::int64_t batch = shape.batch, h = shape.height / 8, w = shape.width / 8;
            if (text_encoders) {
                const std::int64_t rows = batch * params.max_chunks;
                std::vector<at::Tensor> sizes;
                for (std::int64_t row = 0; row < batch; ++row)
                    sizes.push_back(make_size_cond(torch::Device(at::kMeta), shape.height, shape.width, 0, 0,
                                                   shape.height, shape.width));
                // In SdxlTextStepInput order.
                return {at::empty({batch, 4, h, w}, meta.dtype(at::kFloat)),        // latents
                        at::empty({batch, 4, h, w}, meta.dtype(at::kFloat)),        // noise
                        at::empty({batch}, meta.dtype(at::kFloat)),                 // sigma
                        meta_step_loss_weights(params, batch, h, w),                // weight
                        at::empty({rows, kClipTokens}, meta.dtype(at::kLong)),      // CLIP-L ids
                        at::empty({rows, kClipTokens}, meta.dtype(at::kLong)),      // CLIP-G ids
                        at::empty({rows, kClipTokens, 1}, meta.dtype(dtype)),       // end-of-text mask
                        at::empty({rows, kClipTokens, 2}, meta.dtype(at::kFloat)),  // token weights
                        at::cat(sizes, 0),                                    // size conditioning
                        at::empty({batch}, meta.dtype(at::kFloat))};                // timestep
            }
            SdxlTrainBatch inputs;
            inputs.latents = at::empty({batch, 4, h, w}, meta.dtype(at::kFloat));
            inputs.context = at::empty({batch, tokens, 2048}, meta.dtype(dtype));
            std::vector<at::Tensor> rows;
            for (std::int64_t row = 0; row < batch; ++row)
                rows.push_back(make_added_cond(at::empty({1, 1280}, meta.dtype(dtype)),
                    shape.height, shape.width, 0, 0, shape.height, shape.width));
            inputs.added = at::cat(rows, 0).to(dtype);
            inputs.noise = at::empty({batch, 4, h, w}, meta.dtype(at::kFloat));
            inputs.sigma = at::empty({batch}, meta.dtype(at::kFloat));
            inputs.timestep = at::empty({batch}, meta.dtype(at::kFloat));
            inputs.weight = meta_step_loss_weights(params, batch, h, w);
            return inputs.tensors();
        };
        const auto objective = text_encoders
            ? sdxl_text_objective(model, clips.clip_l, clips.clip_g, prepared.checkpoint->v_pred, dtype,
                                  run.sdxl_prompts && sdxl_prompts_weighted(*run.sdxl_prompts))
            : sdxl_objective(model, prepared.checkpoint->v_pred, dtype);
        replay_training_plan(*run.dataset, begin, end, params.optimizer, layout, device, modules, dtype,
                             graph, meta_inputs, objective, params, checkpoint);
        if (graph) {
            // Everything replayed lives in the pool the captured steps share, the session stream's BLAS workspace
            // with it (E40: simulated there first, simulated_session_workspace; it was a term beside the pool, and
            // the run's workspace took a pool block the simulation kept free). The operators' own workspaces are
            // the replay's allocations already.
            plan.graph_storage_bytes = trace.graph_pool_bytes();
            plan.workspaces_in_graph_pool = true;   // (E61: its operators' workspaces among the pool's allocations)
            plan.complete = true;
            alternatives.push_back(std::move(plan));
        } else {
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {});
            alternatives.push_back(std::move(draft.plan));
        }
    }
    chain_training_plan_costs(alternatives);
    log_training_plans(job, "train_sdxl_segment", card, alternatives);
    return alternatives;
}

// The noise level (training timestep, 0 the least noise) one SDXL sample is
// trained at. `timestep` names the density over the request's
// [min_timestep, max_timestep):
//   uniform       every level alike (the reference trainer's; with the whole
//                 range and no shift it is the same draw as before, so a
//                 seed's run is unchanged)
//   logit_normal  sigmoid(logit_mean + logit_std z): the middle levels, where
//                 most of a picture is decided (OneTrainer's LOGIT_NORMAL)
//   cubic_high    1 - u^3: the noisy levels, where layout and structure are
//                 decided (T2I-Adapter 3.4; ai-toolkit's "content")
//   cubic_low     u^3: the clean levels, where texture and line are decided
//                 (ai-toolkit's "style")
// and `shift`, when not 1, moves the whole density toward the noisy end as a
// flow model's shift does: s u / ((s - 1) u + 1) (OneTrainer's timestep_shift).
int sdxl_training_timestep(const TrainNoiseSpec& noise, std::mt19937_64& rng) {
    const int levels = DDPMSchedule::num_timesteps;
    const int low = noise.min_timestep, high = noise.max_timestep;
    if (noise.timestep == "uniform" && low == 0 && high == levels && noise.shift == 1.0)
        return static_cast<int>(rng() % static_cast<std::uint64_t>(levels));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    double u = 0.0;
    if (noise.timestep == "logit_normal") {
        std::normal_distribution<double> normal(noise.logit_mean, noise.logit_std);
        u = 1.0 / (1.0 + std::exp(-normal(rng)));
    } else {
        u = unit(rng);
        if (noise.timestep == "cubic_high") u = 1.0 - u * u * u;
        else if (noise.timestep == "cubic_low") u = u * u * u;
    }
    if (noise.shift != 1.0) u = noise.shift * u / ((noise.shift - 1.0) * u + 1.0);
    return std::clamp(low + static_cast<int>(u * (high - low)), low, high - 1);
}

class SdxlTrainSegmentStage final : public Stage {
public:
    SdxlTrainSegmentStage(JobId job, SchedulingClass scheduling, ModelRef model,
                          const std::vector<OutputRef>& after, int begin, int end, bool text_encoders)
        : Stage(std::move(job), StageOp{ModelFamily::SDXL, StageStep::TrainSegment}, scheduling, std::move(model)),
          begin_(begin), end_(end), text_encoders_(text_encoders) {
        declare_after(after);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, sdxl_training_components(text_encoders_));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks)) return {};

        bool weighted = false;
        if (text_encoders_) {
            std::lock_guard lock(job->run()->mu);
            weighted = job->run()->sdxl_prompts && sdxl_prompts_weighted(*job->run()->sdxl_prompts);
        }
        return without_outgrown_plans(job->train(), card, train_plans(*this, card, [&](plan::PlanKey& key) {
            key.digest("sdxl", request.prepared_sdxl->commitment()).flag("weighted", weighted);
            key_segment_shapes(key, *job->run()->dataset, begin_, end_);
        }, [&] {
            return sdxl_train_segment_plans(*prepared, *job, card, begin_, end_, sdxl_clip_keys(*this));
        }));
    }

    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& run = job->run();
        const auto& dataset = *run->dataset;
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto prepared = request.prepared_sdxl->snapshot();
        if (!prepared) throw std::logic_error("training segment lost its prepared base model");
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();

        ResidentSdxlUnet resident(*pipeline);
        auto& unet = resident.unet();
        for (const auto& parameter : unet->parameters())
            if (parameter.requires_grad())
                throw std::logic_error("frozen base parameter still records gradients");

        DDPMSchedule schedule;
        if (prepared->checkpoint->ztsnr) {
            schedule.sigmas = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
            schedule.log_sigmas = torch::log(schedule.sigmas);
        }
        const bool v_prediction = prepared->checkpoint->v_pred;
        const std::int64_t tokens = 77LL * params.max_chunks;

        // A request that trains the text encoders runs them inside the step.
        std::optional<ResidentSdxlClips> clips;
        std::shared_ptr<const PreparedSdxlPrompts> prompts;
        if (text_encoders_) {
            clips.emplace(*pipeline);
            std::lock_guard lock(run->mu);
            prompts = run->sdxl_prompts;
            if (!prompts) throw std::logic_error("training segment lost its tokenised captions");
        }
        const train::TrainModules models{&*unet, clips ? &*clips->clip_l() : nullptr,
                                         clips ? &*clips->clip_g() : nullptr};
        const auto objective = clips
            ? sdxl_text_objective(unet, clips->clip_l(), clips->clip_g(), v_prediction, dtype,
                                  sdxl_prompts_weighted(*prompts))
            : sdxl_objective(unet, v_prediction, dtype);

        train::CheckpointingScope checkpointing(committed_plan_checkpoints());
        MicroBatchScope micro_batches(committed_plan_micro_batch());
        train::DeterministicScope deterministic(params.deterministic);
        run_training_steps(*job, models, device, dtype, begin_, end_, lane.card().cuda_index(),
                           [&](const TrainStep& step) -> StepInputs {
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(step.bucket)];
            const auto batch = static_cast<std::int64_t>(step.images.size());

            // Host side of the step: gather cached rows (or, with the text
            // encoders in the step, each row's caption), sample timesteps.
            std::vector<torch::Tensor> latents, sequences, pooled;
            std::vector<std::string> captions;
            std::vector<float> sigmas, timesteps, weights;
            std::mt19937_64 rng(step.seed ^ 0x7153d5a5ULL);
            {
                std::lock_guard lock(run->mu);
                for (std::size_t row = 0; row < step.images.size(); ++row) {
                    const auto image = static_cast<std::size_t>(step.images[row]);
                    const bool flipped = step.flipped[row] && run->latents_flipped.size() > image
                        && run->latents_flipped[image].defined();
                    latents.push_back(flipped ? run->latents_flipped[image] : run->latents[image]);
                    if (clips) {
                        captions.push_back(step.variants[row] < 0 ? std::string()
                            : run->caption_variants[image].at(static_cast<std::size_t>(step.variants[row])));
                        continue;
                    }
                    const auto& text = step.variants[row] < 0 ? run->empty_text
                        : run->text[image].at(static_cast<std::size_t>(step.variants[row]));
                    sequences.push_back(text.sequence);
                    pooled.push_back(text.pooled);
                }
            }
            for (std::int64_t row = 0; row < batch; ++row) {
                const auto t = sdxl_training_timestep(params.noise, rng);
                const double sigma = schedule.sigmas[t].item<float>();
                sigmas.push_back(static_cast<float>(sigma));
                timesteps.push_back(static_cast<float>(t));
                // Min-SNR weighting: SNR = 1/sigma^2; eps target weight
                // min(SNR, g)/SNR, v target weight min(SNR, g)/(SNR + 1).
                // P2 weighting (Choi et al. 2022, as OneTrainer applies it)
                // takes its place when asked for: (1 + SNR)^-gamma, with the
                // v target's SNR + 1 for SNR.
                double weight = 1.0;
                if (params.noise.p2_gamma > 0.0) {
                    const double snr = 1.0 / (sigma * sigma) + (v_prediction ? 1.0 : 0.0);
                    weight = std::pow(1.0 + snr, -params.noise.p2_gamma);
                } else if (params.noise.min_snr_gamma > 0.0) {
                    const double snr = 1.0 / (sigma * sigma);
                    const double clipped = std::min(snr, params.noise.min_snr_gamma);
                    weight = v_prediction ? clipped / (snr + 1.0) : clipped / snr;
                }
                // The reference trainer caps the SNR these three read at 1000.
                const double capped = std::min(1.0 / (sigma * sigma), 1000.0);
                if (params.noise.scale_v_pred_loss && v_prediction) weight *= capped / (capped + 1.0);
                if (params.noise.v_pred_like_loss > 0.0 && !v_prediction)
                    weight += weight / (capped / (capped + 1.0)) * params.noise.v_pred_like_loss;
                if (params.noise.debiased) weight *= v_prediction ? 1.0 / (capped + 1.0) : 1.0 / std::sqrt(capped);
                // Regularisation images count at the request's prior weight.
                if (dataset.images[static_cast<std::size_t>(step.images[static_cast<std::size_t>(row)])].regularisation)
                    weight *= params.prior_weight;
                weights.push_back(static_cast<float>(weight));
            }
            // The clean latents, on the host. INPUT PERTURBATION adds sigma *
            // gamma * xi to them there (train::perturbed_latents; an epsilon
            // model's option: the preparation refuses it for a v model,
            // whose target reads x0). On the host and uploaded in fp32, which
            // is what the step reads them in, so the card holds nothing a
            // plan does not know of.
            auto stacked = torch::stack(latents, 0);
            if (params.noise.input_perturbation > 0.0)
                stacked = train::perturbed_latents(stacked, sigmas, params.noise.input_perturbation, step.seed);

            if (clips) {
                const auto rows = sdxl_token_rows(*prompts, captions, params.max_chunks);
                std::vector<at::Tensor> sizes;
                for (std::size_t row = 0; row < step.images.size(); ++row) {
                    const auto& image = dataset.images[static_cast<std::size_t>(step.images[row])];
                    sizes.push_back(make_size_cond(device, image.height, image.width, image.crop_top,
                                                   image.crop_left, bucket.height, bucket.width));
                }
                const auto clean = transfer_prepared_tensor(stacked, device).to(at::kFloat);
                // In SdxlTextStepInput order.
                return {clean,
                        training_noise(params.noise, clean.sizes(), step, device),
                        transfer_prepared_tensor(torch::tensor(sigmas), device),
                        transfer_prepared_tensor(step_loss_weights(params, *run, step, weights,
                            bucket.height / 8, bucket.width / 8), device),
                        transfer_prepared_tensor(rows.ids_l, device),
                        transfer_prepared_tensor(rows.ids_g, device),
                        transfer_prepared_tensor(rows.eos.to(dtype), device),
                        transfer_prepared_tensor(rows.emphasis, device),
                        at::cat(sizes, 0),
                        transfer_prepared_tensor(torch::tensor(timesteps), device)};
            }
            SdxlTrainBatch inputs;
            inputs.latents = transfer_prepared_tensor(stacked, device).to(at::kFloat);
            inputs.context = transfer_prepared_tensor(torch::stack(sequences, 0), device).to(dtype);
            if (inputs.context.size(1) != tokens)
                throw std::logic_error("cached caption does not have the training sequence length");
            const auto pooled_device = transfer_prepared_tensor(torch::stack(pooled, 0), device);
            std::vector<at::Tensor> rows;
            for (std::size_t row = 0; row < step.images.size(); ++row) {
                const auto& image = dataset.images[static_cast<std::size_t>(step.images[row])];
                rows.push_back(make_added_cond(pooled_device.narrow(0, static_cast<std::int64_t>(row), 1),
                    image.height, image.width, image.crop_top, image.crop_left, bucket.height, bucket.width));
            }
            inputs.added = at::cat(rows, 0).to(dtype);
            inputs.noise = training_noise(params.noise, inputs.latents.sizes(), step, device);
            inputs.sigma = transfer_prepared_tensor(torch::tensor(sigmas), device);
            inputs.timestep = transfer_prepared_tensor(torch::tensor(timesteps), device);
            inputs.weight = transfer_prepared_tensor(step_loss_weights(params, *run, step, weights,
                bucket.height / 8, bucket.width / 8), device);
            return inputs.tensors();
        }, objective);
    }
private:
    int begin_, end_;
    bool text_encoders_;
};

// ---------------------------------------------------------------------------
// Preview sampling: one image of a sample prompt, denoised here with the
// current adapter (or without it for the baseline), decoded by the stage below.
// ---------------------------------------------------------------------------

// One classifier-free-guidance UNet evaluation: the unconditional and
// conditional rows as one batch of two.
at::Tensor sdxl_sample_model(SDXLUNet& unet, const at::Tensor& x, const at::Tensor& timestep,
    const at::Tensor& context, const at::Tensor& added, double input_scale, double cfg,
    c10::ScalarType dtype) {
    const auto scaled = (x * input_scale).to(dtype);
    const auto out = unet->forward(at::cat({scaled, scaled}, 0), timestep, context, added, nullptr);
    const auto halves = out.chunk(2, 0);
    return (halves[0] + cfg * (halves[1] - halves[0])).to(x.scalar_type());
}

class SdxlTrainSampleStage final : public Stage {
public:
    SdxlTrainSampleStage(JobId job, SchedulingClass scheduling, ModelRef model,
                         const std::vector<OutputRef>& after, int sample, bool baseline, bool text_encoders)
        : Stage(std::move(job), StageOp{ModelFamily::SDXL, StageStep::TrainPreview}, scheduling, std::move(model)),
          sample_(sample), baseline_(baseline), text_encoders_(text_encoders) {
        declare_after(after);
        declare_output({0, 1});
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, sdxl_training_components(text_encoders_));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks)) return {};
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        std::int64_t tokens = 0;
        bool weighted = false;
        TrainState layout;
        {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (!run.state.initialised) return {};
            if (text_encoders_) {
                // The prompts are encoded here: their own token windows.
                if (!run.sdxl_prompts) return {};
                weighted = sdxl_prompts_weighted(*run.sdxl_prompts);
                tokens = kClipTokens * std::max(sdxl_text_chunks(*run.sdxl_prompts, sample.prompt),
                                                sdxl_text_chunks(*run.sdxl_prompts, sample.negative));
            } else {
                if (run.sample_text.size() <= static_cast<std::size_t>(sample_)) return {};
                tokens = run.sample_text[static_cast<std::size_t>(sample_)].positive.sequence.size(0);
            }
            layout.slots = run.state.slots;
            layout.adapters = run.state.adapters;
            layout.numel = run.state.numel;
        }
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key.digest("sdxl", request.prepared_sdxl->commitment()).count("width", sample.width)
               .count("height", sample.height).count("tokens", tokens).flag("baseline", baseline_)
               .flag("text_encoders", text_encoders_).flag("weighted", weighted);
        }, [&] {
            StageResourcePlan plan;
            auto model = sdxl_train_unet_model(*prepared, card, plan);
            plan.representation = "sdxl-train-preview:" + plan.representation;
            plan.forward_count = static_cast<std::uint64_t>(sample.steps);
            const auto dtype = prepared->inference_dtype;
            SdxlClipShapes clips;
            if (text_encoders_) {
                clips = make_sdxl_clip_shapes(dtype);
                add_sdxl_clip_residency(plan, *prepared, card, sdxl_clip_keys(*this));
                plan.representation += ":te=1";
            }
            const auto modules = train::adapter_modules(train::TrainModules{&*model,
                text_encoders_ ? &*clips.clip_l : nullptr, text_encoders_ ? &*clips.clip_g : nullptr}, layout);
            torch::NoGradGuard no_grad;
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan,
                fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
            const auto meta = at::TensorOptions().device(at::kMeta);
            const std::int64_t h = sample.height / 8, w = sample.width / 8;
            train::DeviceState device;
            train::AdapterTable table;
            if (!baseline_) {
                device.params = at::empty({layout.numel}, meta.dtype(at::kFloat));
                table = train::bind_adapters(layout, device, modules, dtype);
            }
            train::AdapterScope scope(baseline_ ? nullptr : &table);
            at::Tensor context, pooled;
            if (text_encoders_) {
                // Both prompts through both encoders, as the stage does.
                const std::int64_t rows = 2 * tokens / kClipTokens;
                const auto text = sdxl_encode_token_rows(clips.clip_l, clips.clip_g,
                    at::empty({rows, kClipTokens}, meta.dtype(at::kLong)),
                    at::empty({rows, kClipTokens}, meta.dtype(at::kLong)),
                    at::empty({rows, kClipTokens, 1}, meta.dtype(dtype)),
                    weighted ? at::empty({rows, kClipTokens, 2}, meta.dtype(at::kFloat)) : at::Tensor(), 2);
                context = text.context;
                pooled = text.pooled;
            } else {
                context = at::empty({2, tokens, 2048}, meta.dtype(dtype));
                pooled = at::empty({2, 1280}, meta.dtype(dtype));
            }
            const auto added = at::cat({
                make_added_cond(pooled.narrow(0, 0, 1), sample.height, sample.width, 0, 0,
                                sample.height, sample.width),
                make_added_cond(pooled.narrow(0, 1, 1), sample.height, sample.width, 0, 0,
                                sample.height, sample.width)}, 0).to(dtype);
            auto x = at::empty({1, 4, h, w}, meta.dtype(at::kFloat));
            const auto timestep = at::empty({2}, meta.dtype(at::kFloat));
            // One sampler step: the model evaluation and the Euler update.
            const auto out = sdxl_sample_model(model, x, timestep, context, added, 1.0, sample.cfg, dtype);
            const auto denoised = x - out;
            x = x + (x - denoised) * 1.0;
            const auto output = x.to(dtype);
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            return std::vector<StageResourcePlan>{std::move(draft.plan)};
        });
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto prepared = request.prepared_sdxl->snapshot();
        if (!prepared) throw std::logic_error("training preview lost its prepared base model");
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();
        ResidentSdxlUnet resident(*pipeline);
        auto& unet = resident.unet();
        std::optional<ResidentSdxlClips> clips;
        if (text_encoders_) clips.emplace(*pipeline);

        TrainState host;
        TrainRun::SampleText text;
        std::shared_ptr<const PreparedSdxlPrompts> prompts;
        {
            std::lock_guard lock(run->mu);
            host = run->state;
            if (clips) prompts = run->sdxl_prompts;
            else text = run->sample_text.at(static_cast<std::size_t>(sample_));
        }
        if (clips && !prompts) throw std::logic_error("training preview lost its tokenised prompts");
        train::DeviceState state;
        train::AdapterTable table;
        if (!baseline_) {
            state.params = transfer_prepared_tensor(
                train::inference_params(job->train().optimizer, host), device);
            const train::TrainModules models{&*unet, clips ? &*clips->clip_l() : nullptr,
                                             clips ? &*clips->clip_g() : nullptr};
            table = train::bind_adapters(host, state, train::adapter_modules(models, host), dtype);
        }
        train::AdapterScope scope(baseline_ ? nullptr : &table);

        DDPMSchedule schedule;
        if (prepared->checkpoint->ztsnr) {
            schedule.sigmas = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
            schedule.log_sigmas = torch::log(schedule.sigmas);
        }
        const bool v_prediction = prepared->checkpoint->v_pred;
        const auto sigmas = build_sigmas(SigmaScheduler::Karras, sample.steps, schedule,
                                         torch::Device(torch::kCPU)).to(torch::kFloat32);
        at::Tensor context, pooled;
        if (clips) {
            // The unconditional and conditional prompts through the encoders
            // as they now are (as they were, for the baseline), padded to the
            // longer of the two.
            const int windows = std::max(sdxl_text_chunks(*prompts, sample.prompt),
                                         sdxl_text_chunks(*prompts, sample.negative));
            const auto rows = sdxl_token_rows(*prompts, {sample.negative, sample.prompt}, windows);
            const auto encoded = sdxl_encode_token_rows(clips->clip_l(), clips->clip_g(),
                transfer_prepared_tensor(rows.ids_l, device), transfer_prepared_tensor(rows.ids_g, device),
                transfer_prepared_tensor(rows.eos.to(dtype), device),
                sdxl_prompts_weighted(*prompts) ? transfer_prepared_tensor(rows.emphasis, device) : at::Tensor(),
                2);
            context = encoded.context;
            pooled = encoded.pooled;
        } else {
            context = transfer_prepared_tensor(
                torch::stack({text.negative.sequence, text.positive.sequence}, 0), device).to(dtype);
            pooled = transfer_prepared_tensor(
                torch::stack({text.negative.pooled, text.positive.pooled}, 0), device);
        }
        const auto added = at::cat({
            make_added_cond(pooled.narrow(0, 0, 1), sample.height, sample.width, 0, 0, sample.height, sample.width),
            make_added_cond(pooled.narrow(0, 1, 1), sample.height, sample.width, 0, 0, sample.height, sample.width)},
            0).to(dtype);
        auto generator = make_job_generator(device, sample.seed);
        const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
        auto x = at::randn({1, 4, sample.height / 8, sample.width / 8}, generator, fp32)
            * static_cast<double>(sigmas[0].item<float>());
        // Euler steps over the Karras schedule.
        for (int step = 0; step < sample.steps; ++step) {
            throw_if_cancelled();
            const double sigma = sigmas[step].item<float>();
            const double next = sigmas[step + 1].item<float>();
            const float t = schedule.sigma_to_t(torch::tensor({static_cast<float>(sigma)})).item<float>();
            const auto timestep = at::full({2}, t, fp32);
            const auto out = sdxl_sample_model(unet, x, timestep, context, added,
                1.0 / std::sqrt(sigma * sigma + 1.0), sample.cfg, dtype);
            const auto denoised = v_prediction
                ? x * (1.0 / (sigma * sigma + 1.0)) - out * (sigma / std::sqrt(sigma * sigma + 1.0))
                : x - out * sigma;
            x = x + (x - denoised) * ((next - sigma) / sigma);
            report_step(step + 1, sample.steps);
        }
        bus.publish(id(), 0, x.to(dtype), device);
    }
private:
    int sample_;
    bool baseline_;
    bool text_encoders_;
};

// ---------------------------------------------------------------------------
// Held-out validation: the loss on the images kept out of training
// (TrainParams::validation_images), at fixed noise levels with fixed noise,
// with the adapter as it stands (or without it for the baseline). One forward
// per image and level, through the operators a training step runs: on a
// thread that is in a training step (StageThreadAutograd) with gradient mode
// on and nothing that asks for a gradient, under the request's determinism.
// (With gradient mode off the model takes generation's operators where it
// asks "is this being recorded": Anima's quantised attention, its fused
// residual and norm.) So the figure is the error the training loss is made
// of. An image's text, where the stage computes it, is computed once for all
// its levels.
//
// A measurement that cannot be made (its inputs are gone, or its figure is
// not a number) does not end the training it measures: the stage logs why
// and the job goes on. Anything else a forward can throw is the runner's to
// see, as from any stage: it is what tells an exhausted card from a failed one.
// ---------------------------------------------------------------------------

// What a measurement that cannot be made throws; the stage's run() takes it.
struct ValidationUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The plan being replayed into: a replay of a validation stage runs inside
// an operator-planning scope.
StageResourcePlan& validation_plan() {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("a validation plan replays inside an operator-planning scope");
    return scope->plan();
}

// What the replay of one image ran: how much of the plan's arithmetic is the
// image's own text (computed once an image) and how many forwards (one a
// level) the rest is.
struct ValidationReplay {
    double text_operations = 0.0, text_invocations = 0.0;
    int forwards = 0;
};

// A stage's working memory is a best-fit block pool that never splits or
// returns a block (see replay_segment_schedule), so what it grows to depends
// on the order its shapes arrive in. The stage measures the held-out images
// one after the other, each at every level before the next, and the replay
// runs that sequence through the same pool model: `image(geometry, tally)`
// does on Meta what the stage does for one image and tallies what it ran
// (replay_validation_text, replay_validation_levels). A geometry met again
// with no growth since leaves the pool as it found it, and is not replayed.
//
// The replay therefore runs only as many images and forwards as the pool
// needs to settle, where the stage computes every image's text once and runs
// a forward per image and level: the plan's arithmetic is priced for all of
// it, each geometry at what its own replayed images cost. Must run inside a
// pooled Meta trace and an operator-planning scope.
template <class Geometry>
void replay_validation(const std::vector<Geometry>& sequence, std::size_t levels,
                       const std::function<void(const Geometry&, ValidationReplay&)>& image) {
    auto& plan = validation_plan();
    const double base_operations = plan.compute_operations;
    const auto base_invocations = plan.operator_invocations;
    // Per geometry: what its replayed images cost, text and forwards apart.
    struct Cost {
        double text_operations = 0.0, text_invocations = 0.0, forward_operations = 0.0, forward_invocations = 0.0;
        int images = 0, forwards = 0, count = 0;   // replayed images and forwards; images of it in the sequence
    };
    std::map<Geometry, Cost> costs;
    SettledReplays<Geometry> replays;
    for (const auto& geometry : sequence) {
        auto& cost = costs[geometry];
        ++cost.count;
        if (replays.settled(geometry)) continue;
        replays.replay(geometry, [&] {
            const double operations = plan.compute_operations;
            const auto invocations = plan.operator_invocations;
            ValidationReplay tally;
            image(geometry, tally);
            cost.text_operations += tally.text_operations;
            cost.text_invocations += tally.text_invocations;
            cost.forward_operations += plan.compute_operations - operations - tally.text_operations;
            cost.forward_invocations += static_cast<double>(plan.operator_invocations - invocations)
                - tally.text_invocations;
            cost.forwards += tally.forwards;
            ++cost.images;
        });
    }
    double operations = 0.0, invocations = 0.0;
    for (const auto& [geometry, cost] : costs) {
        const double images = static_cast<double>(std::max(1, cost.images));
        const double forwards = static_cast<double>(std::max(1, cost.forwards));
        operations += cost.text_operations / images * cost.count
            + cost.forward_operations / forwards * cost.count * static_cast<double>(levels);
        invocations += cost.text_invocations / images * cost.count
            + cost.forward_invocations / forwards * cost.count * static_cast<double>(levels);
    }
    plan.compute_operations = base_operations + operations;
    plan.operator_invocations = base_invocations + static_cast<std::uint64_t>(std::llround(invocations));
}

// The image's own text, replayed by `text`: what it adds to the plan's
// arithmetic is tallied apart from the forwards'.
void replay_validation_text(ValidationReplay& tally, const std::function<void()>& text) {
    const auto& plan = validation_plan();
    const auto operations = plan.compute_operations;
    const auto invocations = plan.operator_invocations;
    text();
    tally.text_operations += plan.compute_operations - operations;
    tally.text_invocations += static_cast<double>(plan.operator_invocations - invocations);
}

// One image's levels: `forward` once per level, until two in a row have left
// the pool as they found it (every later one then does too: one alone could
// be a level whose own sum happened to sit in a larger block than the next
// one's).
void replay_validation_levels(ValidationReplay& tally, std::size_t levels, const std::function<void()>& forward) {
    int unchanged = 0;
    for (std::size_t level = 0; level < levels && unchanged < 2; ++level) {
        const auto before = current_meta_pool_state();
        forward();
        ++tally.forwards;
        unchanged = before == current_meta_pool_state() ? unchanged + 1 : 0;
    }
}

// What of a request decides a validation stage's plan besides its
// geometries: the adapters bound and the operators the request runs with.
void key_validation(plan::PlanKey& key, const TrainParams& params) {
    key.choice("adapter", params.adapter.type).count("rank", params.adapter.rank)
       .count("conv_rank", params.adapter.conv_rank).flag("dora", params.adapter.dora)
       .count("lokr_factor", params.adapter.lokr_factor).flag("deterministic", params.deterministic)
       .count("targets", static_cast<std::int64_t>(params.adapter.targets.size()));
    for (std::size_t i = 0; i < params.adapter.targets.size(); ++i)
        key.choice("target." + std::to_string(i), params.adapter.targets[i]);
}

// The seed of one held-out entry's noise at one level: the same in every
// measurement of a job, so its figures compare.
std::uint64_t validation_seed(const TrainParams& params, int entry, std::size_t level) {
    return params.seed ^ (0x9e3779b97f4a7c15ULL * (static_cast<std::uint64_t>(entry) * 131ULL + level + 1));
}

// The plain squared error of one step's inputs: what validation reports,
// whatever loss and weighting the request trains with. (Nothing here asks
// for a gradient; the prediction is detached all the same, so that no
// operator that records regardless can chain one forward to the next
// through the sums.)
at::Tensor validation_error(const StepObjective& objective, const StepInputs& inputs) {
    const auto noised = train::noise_inputs(objective.kind, inputs[kStepClean], inputs[kStepNoise],
                                            inputs[kStepSigma], objective.input_dtype);
    const auto prediction = objective.predict(noised.input, inputs).detach();
    at::AutoGradMode no_grad(false);
    return (prediction.to(at::kFloat) - noised.target).square().mean();
}

// The held-out entries with the latents the caches made for them.
struct ValidationImage {
    int entry = 0;
    torch::Tensor latent;
};

std::vector<ValidationImage> validation_images(const TrainRun& run) {
    std::vector<ValidationImage> images;
    for (const int entry : run.dataset->validation) {
        const auto at = static_cast<std::size_t>(entry);
        if (at >= run.latents.size() || !run.latents[at].defined())
            throw ValidationUnavailable("a held-out image has no cached latent");
        images.push_back({entry, run.latents[at]});
    }
    return images;
}

// A held-out image's first caption variant in one of the run's per-entry
// lists (its text rows, its caption text, its prompt index).
template <class Lists>
const auto& validation_caption(const Lists& lists, int entry) {
    const auto at = static_cast<std::size_t>(entry);
    if (at >= lists.size() || lists[at].empty())
        throw ValidationUnavailable("a held-out image has no cached caption");
    return lists[at].front();
}

// Reports one measurement: `sums` holds, per level, the summed error of the
// held-out images on the card.
void publish_validation(const TrainJob& job, const std::string& tag, const std::vector<at::Tensor>& sums,
                        std::size_t images) {
    TrainValidation validation;
    validation.job_id = job.id();
    validation.attempt_id = job.attempt_id();
    validation.tag = tag;
    validation.images = static_cast<int>(images);
    validation.levels = job.train().validation_levels;
    for (const auto& sum : sums) {
        const double loss = static_cast<double>(sum.item<float>()) / static_cast<double>(std::max<std::size_t>(1, images));
        if (!std::isfinite(loss)) throw ValidationUnavailable("the loss is not a finite number");
        validation.losses.push_back(loss);
        validation.loss += loss / static_cast<double>(sums.size());
    }
    {
        std::lock_guard lock(job.run()->mu);
        validation.step = job.run()->state.step;
    }
    std::string per_level;
    for (std::size_t level = 0; level < validation.losses.size(); ++level)
        per_level += fmt::format(" {:.2f}:{:.5f}", validation.levels[level], validation.losses[level]);
    spdlog::info("[train] job={} validation {} step={} images={} loss={:.5f} (by level{})", job.id(), tag,
                 validation.step, validation.images, validation.loss, per_level);
    publish_train_validation(validation);
}

class SdxlTrainValidateStage final : public Stage {
public:
    SdxlTrainValidateStage(JobId job, SchedulingClass scheduling, ModelRef model,
                           const std::vector<OutputRef>& after, std::string tag, bool baseline, bool text_encoders)
        : Stage(std::move(job), StageOp{ModelFamily::SDXL, StageStep::TrainValidate}, scheduling, std::move(model)),
          tag_(std::move(tag)), baseline_(baseline), text_encoders_(text_encoders) {
        declare_after(after);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, sdxl_training_components(text_encoders_));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& dataset = *job->run()->dataset;
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks)) return {};
        bool weighted = false;
        TrainState layout;
        {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (!run.state.initialised) return {};
            if (text_encoders_) {
                if (!run.sdxl_prompts) return {};
                weighted = sdxl_prompts_weighted(*run.sdxl_prompts);
            }
            layout.slots = run.state.slots;
            layout.adapters = run.state.adapters;
            layout.numel = run.state.numel;
        }
        // One forward of one image at a time: the held-out images' buckets,
        // in the order the stage takes them.
        using Shape = std::pair<int, int>;   // width, height
        std::vector<Shape> sequence;
        for (const int entry : dataset.validation) {
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(
                dataset.images[static_cast<std::size_t>(entry)].bucket)];
            sequence.emplace_back(bucket.width, bucket.height);
        }
        const std::size_t levels = params.validation_levels.size();
        const std::int64_t tokens = kClipTokens * params.max_chunks;
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key.digest("sdxl", request.prepared_sdxl->commitment());
            key.count("geometries", static_cast<std::int64_t>(sequence.size()));
            for (std::size_t i = 0; i < sequence.size(); ++i)
                key.count("geometry." + std::to_string(i) + ".width", sequence[i].first)
                   .count("geometry." + std::to_string(i) + ".height", sequence[i].second);
            key.count("levels", static_cast<std::int64_t>(levels)).count("tokens", tokens).flag("baseline", baseline_)
               .flag("text_encoders", text_encoders_).flag("weighted", weighted);
            key_validation(key, params);
        }, [&] {
            StageResourcePlan plan;
            auto model = sdxl_train_unet_model(*prepared, card, plan);
            plan.representation = "sdxl-train-validate:" + plan.representation;
            plan.forward_count = static_cast<std::uint64_t>(sequence.size() * levels);
            const auto dtype = prepared->inference_dtype;
            SdxlClipShapes clips;
            if (text_encoders_) {
                clips = make_sdxl_clip_shapes(dtype);
                add_sdxl_clip_residency(plan, *prepared, card, sdxl_clip_keys(*this));
                plan.representation += ":te=1";
            }
            const auto modules = train::adapter_modules(train::TrainModules{&*model,
                text_encoders_ ? &*clips.clip_l : nullptr, text_encoders_ ? &*clips.clip_g : nullptr}, layout);
            // (the operators of a training step, nothing recorded: see above)
            train::DeterministicScope deterministic(params.deterministic);
            train::StageThreadAutograd training_operators;
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan,
                fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
            const auto meta = at::TensorOptions().device(at::kMeta);
            train::DeviceState device;
            train::AdapterTable table;
            if (!baseline_) {
                device.params = at::empty({layout.numel}, meta.dtype(at::kFloat));
                table = train::bind_adapters(layout, device, modules, dtype);
            }
            train::AdapterScope scope(baseline_ ? nullptr : &table);
            const auto objective = sdxl_objective(model, prepared->checkpoint->v_pred, dtype);
            // The sums the stage keeps on the card, one per level.
            std::vector<at::Tensor> sums;
            for (std::size_t level = 0; level < levels; ++level) sums.push_back(at::empty({}, meta.dtype(at::kFloat)));
            replay_validation<Shape>(sequence, levels, [&](const Shape& shape, ValidationReplay& tally) {
                const auto [width, height] = shape;
                const std::int64_t h = height / 8, w = width / 8;
                // The image's text, once for all its levels. (The rows are
                // made one by one, in the order the stage uploads them.)
                at::Tensor context, added;
                replay_validation_text(tally, [&] {
                    if (text_encoders_) {
                        const std::int64_t rows = params.max_chunks;
                        const auto ids_l = at::empty({rows, kClipTokens}, meta.dtype(at::kLong));
                        const auto ids_g = at::empty({rows, kClipTokens}, meta.dtype(at::kLong));
                        const auto eos = at::empty({rows, kClipTokens, 1}, meta.dtype(dtype));
                        const auto emphasis = weighted
                            ? at::empty({rows, kClipTokens, 2}, meta.dtype(at::kFloat)) : at::Tensor();
                        const auto text = sdxl_encode_token_rows(clips.clip_l, clips.clip_g, ids_l, ids_g, eos,
                                                                 emphasis, 1);
                        context = text.context.detach();
                        const auto size = make_size_cond(torch::Device(at::kMeta), height, width, 0, 0, height, width);
                        added = at::cat({text.pooled.detach().to(at::kFloat), size}, -1).to(dtype);
                    } else {
                        context = at::empty({1, tokens, 2048}, meta.dtype(dtype));
                        added = make_added_cond(at::empty({1, 1280}, meta.dtype(dtype)), height, width, 0, 0,
                                                height, width).to(dtype);
                    }
                });
                const auto clean = at::empty({1, 4, h, w}, meta.dtype(at::kFloat));             // latents
                std::size_t level = 0;
                replay_validation_levels(tally, levels, [&] {
                    // In SdxlStepInput order.
                    const StepInputs inputs{clean,
                                            at::empty({1, 4, h, w}, meta.dtype(at::kFloat)),    // noise
                                            at::empty({1}, meta.dtype(at::kFloat)),             // sigma
                                            at::empty({1}, meta.dtype(at::kFloat)),             // weight
                                            context, added,
                                            at::empty({1}, meta.dtype(at::kFloat))};            // timestep
                    sums[level] = sums[level] + validation_error(objective, inputs);
                    ++level;
                });
            });
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {});
            return std::vector<StageResourcePlan>{std::move(draft.plan)};
        });
    }
    void run(Lane& lane, StageBus&) override {
        try {
            measure(lane);
        } catch (const ValidationUnavailable& unavailable) {
            spdlog::error("[train] job={} validation {} could not be made: {}", train_job_for(*this)->id(), tag_,
                          unavailable.what());
        }
    }
private:
    void measure(Lane& lane) {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& run = job->run();
        const auto& dataset = *run->dataset;
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto prepared = request.prepared_sdxl->snapshot();
        if (!prepared) throw ValidationUnavailable("the prepared base model is gone");
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();
        ResidentSdxlUnet resident(*pipeline);
        auto& unet = resident.unet();
        std::optional<ResidentSdxlClips> clips;
        if (text_encoders_) clips.emplace(*pipeline);

        TrainState host;
        std::shared_ptr<const PreparedSdxlPrompts> prompts;
        std::vector<ValidationImage> images;
        std::vector<TrainRun::TextRow> text;      // cached text encoders: each image's first caption variant
        std::vector<std::string> captions;        // text encoders in the stage: its text
        {
            std::lock_guard lock(run->mu);
            host = run->state;
            images = validation_images(*run);
            for (const auto& image : images) {
                if (clips) captions.push_back(validation_caption(run->caption_variants, image.entry));
                else text.push_back(validation_caption(run->text, image.entry));
            }
            if (clips) prompts = run->sdxl_prompts;
        }
        if (clips && !prompts) throw ValidationUnavailable("the tokenised captions are gone");
        const bool v_prediction = prepared->checkpoint->v_pred;
        // (the operators of a training step, nothing recorded: see above)
        train::DeterministicScope deterministic(params.deterministic);
        train::StageThreadAutograd training_operators;
        train::DeviceState state;
        train::AdapterTable table;
        if (!baseline_) {
            state.params = transfer_prepared_tensor(train::inference_params(params.optimizer, host), device);
            const train::TrainModules models{&*unet, clips ? &*clips->clip_l() : nullptr,
                                             clips ? &*clips->clip_g() : nullptr};
            table = train::bind_adapters(host, state, train::adapter_modules(models, host), dtype);
        }
        train::AdapterScope scope(baseline_ ? nullptr : &table);
        const auto objective = sdxl_objective(unet, v_prediction, dtype);

        DDPMSchedule schedule;
        if (prepared->checkpoint->ztsnr) {
            schedule.sigmas = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
            schedule.log_sigmas = torch::log(schedule.sigmas);
        }
        const std::int64_t tokens = kClipTokens * params.max_chunks;
        const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
        const std::size_t levels = params.validation_levels.size();
        std::vector<at::Tensor> sums;
        for (std::size_t level = 0; level < levels; ++level) sums.push_back(at::zeros({}, fp32));
        const int forwards = static_cast<int>(images.size() * levels);
        int done = 0;
        for (std::size_t index = 0; index < images.size(); ++index) {
            const auto& image = dataset.images[static_cast<std::size_t>(images[index].entry)];
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(image.bucket)];
            // The image's text, once for all its levels: through the encoders
            // as they now stand, or from the cache.
            at::Tensor context, added;
            if (clips) {
                // (uploaded one by one, in the order the plan's replay makes them)
                const auto rows = sdxl_token_rows(*prompts, {captions[index]}, params.max_chunks);
                const auto ids_l = transfer_prepared_tensor(rows.ids_l, device);
                const auto ids_g = transfer_prepared_tensor(rows.ids_g, device);
                const auto eos = transfer_prepared_tensor(rows.eos.to(dtype), device);
                const auto emphasis = sdxl_prompts_weighted(*prompts)
                    ? transfer_prepared_tensor(rows.emphasis, device) : at::Tensor();
                const auto encoded = sdxl_encode_token_rows(clips->clip_l(), clips->clip_g(), ids_l, ids_g, eos,
                                                            emphasis, 1);
                context = encoded.context.detach();
                const auto size = make_size_cond(device, image.height, image.width, image.crop_top, image.crop_left,
                                                 bucket.height, bucket.width);
                added = at::cat({encoded.pooled.detach().to(at::kFloat), size}, -1).to(dtype);
            } else {
                if (!text[index].sequence.defined() || !text[index].pooled.defined()
                    || text[index].sequence.size(0) != tokens)
                    throw ValidationUnavailable("a cached caption does not have the training sequence length");
                context = transfer_prepared_tensor(text[index].sequence.unsqueeze(0), device).to(dtype);
                added = make_added_cond(transfer_prepared_tensor(text[index].pooled.unsqueeze(0), device),
                    image.height, image.width, image.crop_top, image.crop_left, bucket.height, bucket.width).to(dtype);
            }
            const auto clean = transfer_prepared_tensor(images[index].latent.unsqueeze(0), device).to(at::kFloat);
            for (std::size_t level = 0; level < levels; ++level) {
                throw_if_cancelled();
                // A level is a share of the model's thousand training timesteps.
                const int t = std::clamp(static_cast<int>(params.validation_levels[level] * DDPMSchedule::num_timesteps),
                                         0, DDPMSchedule::num_timesteps - 1);
                const float sigma = schedule.sigmas[t].item<float>();
                auto generator = make_job_generator(device, validation_seed(params, images[index].entry, level));
                // In SdxlStepInput order.
                const StepInputs inputs{clean, at::randn(clean.sizes(), generator, fp32), at::full({1}, sigma, fp32),
                                        at::ones({1}, fp32), context, added,
                                        at::full({1}, static_cast<float>(t), fp32)};
                sums[level] = sums[level] + validation_error(objective, inputs);
                report_step(++done, forwards);
            }
        }
        publish_validation(*job, tag_, sums, images.size());
    }
    std::string tag_;
    bool baseline_;
    bool text_encoders_;
};

class SdxlTrainSampleDecodeStage final : public Stage {
public:
    SdxlTrainSampleDecodeStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef latent, int sample,
                               std::string tag)
        : Stage(std::move(job), StageOp{ModelFamily::SDXL, StageStep::TrainPreviewDecode}, scheduling,
                std::move(model)),
          sample_(sample),
          tag_(std::move(tag)) {
        declare_input(latent);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlVae});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        const auto job = train_job_for(*this);
        auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || !prepared->metadata_ready || inputs.size() != 1 || !inputs.front().defined())
            return {};
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        const int max_batch = vae_tile_batch_limit(request, card, false);
        // The replay depends on the latent's device and layout, which are
        // only known once the producer has published: they are in the key.
        // (It was rebuilt on every call, so the replay the plan workers had
        // run was run again by placement on the scheduler's thread, half a
        // second with nothing else placed.)
        request.width = sample.width;
        request.height = sample.height;
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key.digest("sdxl", request.prepared_sdxl->commitment()).count("width", sample.width)
               .count("height", sample.height).count("max_batch", max_batch)
               .count("vae_tile_size", request.vae_tile_size).count("vae_tile_overlap", request.vae_tile_overlap);
            key_input_layout(key, card, inputs.front());
        }, [&] {
            return sdxl_vae_resource_plans(*prepared, card, keep_set(card), sample.width, sample.height,
                /*encode=*/false, request.vae_tile_overlap, max_batch, request.vae_tile_size, request,
                /*source_prepared_pixels=*/false, inputs.front());
        });
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto job = train_job_for(*this);
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto latent = take_or_cached(bus, 0, lane.card().device());
        auto request = train_request(*job);
        request.width = sample.width;
        request.height = sample.height;
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto image = pipeline->vae_decode_x_final(latent, sample.width, sample.height, request);
        write_preview(*job, tag_, sample_, image.width, image.height,
                      std::span<const std::uint8_t>(image.rgb.data(), image.rgb.size()));
    }
private:
    int sample_;
    std::string tag_;
};

// ===========================================================================
// Anima. The same job shape as SDXL on the Cosmos DiT: Qwen3 text rows, the
// DiT's own LLM adapter turns them into cross-attention context once per
// caption, the VAE encodes each bucket, and segments train the rectified-flow
// velocity objective. Plans come from AnimaPipeline::component_plans, the
// bookkeeping behind every Anima generation stage's plan.
// ===========================================================================

AnimaPipeline* anima_pipeline_for(Lane& lane, GenerateParams& request) {
    auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::runtime_error("training stage has no dispatcher");
    auto* pipeline = dynamic_cast<AnimaPipeline*>(
        dispatcher->prepare_pipeline_for_generate(lane.index(), request));
    if (!pipeline) throw std::runtime_error("training stage: prepared pipeline is not Anima");
    pipeline->set_lane_slot(lane.split_slot());
    return pipeline;
}

std::shared_ptr<const PreparedGenerateHost> anima_host(const Stage& stage) {
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    return identity ? identity->snapshot() : nullptr;
}

// A DiT-retaining plan owns the prepared host weights its load reads.
std::vector<StageResourcePlan> with_anima_dit_weights(std::vector<StageResourcePlan> plans,
                                                      const PreparedGenerateHost& host) {
    const auto weights = host.anima_dit_weights ? host.anima_dit_weights->snapshot() : nullptr;
    if (!weights) throw std::logic_error("Anima training plan lost prepared DiT ownership");
    for (auto& plan : plans) plan.prepared_models.push_back(weights);
    return plans;
}

// What a stage that also keeps Anima's text encoder on its card (the `te`
// adapter target: the encoder runs inside the stage) adds to one that keeps
// the DiT: the encoder's resident bytes and upload, as its own text plan
// declares them for the same source (from the source's header, like every
// text plan), and the adapter stack its load reads (the request's: none).
// Empty until the base model's preparation has published that stack. (The
// text plan is plan_stage's, remembered there; the stack is attached to every
// copy returned.)
std::optional<StageResourcePlan> anima_text_encoder_residency(const Stage& stage, const Gpu& card,
    const PreparedGenerateHost& host) {
    // One snapshot: the stack is published by whichever storage preparation
    // ran last and held weakly, so a second look may find it gone.
    const auto factors = host.text_lora_factors ? host.text_lora_factors->snapshot() : nullptr;
    if (!factors) return std::nullopt;
    // (a text plan wants a prompt layout; the residency does not depend on it)
    auto layout = std::make_shared<PreparedAnimaText>();
    layout->prompts.push_back(PreparedAnimaPrompt{{}, {0}, {0}, {1.0f}});
    layout->qwen_tokens = layout->t5_tokens = 1;
    auto textual = host;
    textual.anima_text = std::move(layout);
    const auto text = diffusion_text_resource_plans(stage, card, textual);
    const auto resident = std::find_if(text.begin(), text.end(), [](const StageResourcePlan& plan) {
        return plan.complete && !plan.streamed;
    });
    if (resident == text.end()) {
        // The stack expired while the text plan was made (its plans are then
        // all incomplete): not ready, like a stack never published.
        if (!host.text_lora_factors->snapshot()) return std::nullopt;
        throw std::logic_error("Anima text-encoder plan has no resident alternative");
    }
    // What is taken from it must be what a resident copy costs whatever the
    // prompts: nothing uploaded per forward, nothing streamed.
    if (resident->h2d_bytes_per_forward || !resident->streaming_layouts.empty())
        throw std::logic_error("Anima text-encoder residency depends on its prompt layout");
    // (the text plan carries the stack it was made with: diffusion_text_resource_plans' finish)
    return *resident;
}

// The components a stage that runs the DiT keeps on its card.
std::vector<ModelSubkind> anima_training_components(bool text_encoder) {
    if (text_encoder) return {ModelSubkind::AnimaDit, ModelSubkind::AnimaQwen3};
    return {ModelSubkind::AnimaDit};
}

// Added to every alternative per call, never cached: it owns prepared host
// weights (see with_anima_dit_weights).
std::vector<StageResourcePlan> with_anima_text_encoder(std::vector<StageResourcePlan> plans,
                                                       const StageResourcePlan& residency) {
    for (auto& plan : plans) {
        plan.retained_components.insert(plan.retained_components.end(), residency.retained_components.begin(),
                                        residency.retained_components.end());
        plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes,
                                                           residency.resident_weights_bytes);
        plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, residency.initial_h2d_bytes);
        // (a load beside the stage's others: its scratch its own pool, held to the stage's end, E42)
        plan.transient_load_bytes = checked_resource_add(plan.transient_load_bytes, residency.transient_load_bytes);
        plan.prepared_models.insert(plan.prepared_models.end(), residency.prepared_models.begin(),
                                    residency.prepared_models.end());
    }
    return plans;
}

// The base model's files in a training plan's key.
void key_anima_host(plan::PlanKey& key, const PreparedGenerateHost& host) {
    plan::key_content(key, "primary", host.bundle.primary);
    plan::key_content(key, "text_encoder", host.bundle.text_encoder);
    plan::key_content(key, "vae", host.bundle.vae);
}

class AnimaTrainCacheTextStage final : public Stage {
public:
    AnimaTrainCacheTextStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef prepared)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainCacheText}, scheduling, std::move(model)) {
        declare_after(prepared);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::AnimaQwen3});
    }
    // The host description with the training captions as its prompt layout.
    std::shared_ptr<const PreparedGenerateHost> caption_host() const {
        const auto host = anima_host(*this);
        const auto job = train_job_for(*this);
        std::shared_ptr<const PreparedAnimaText> prompts;
        {
            std::lock_guard lock(job->run()->mu);
            prompts = job->run()->anima_prompts;
        }
        if (!host || !prompts) return nullptr;
        auto custom = std::make_shared<PreparedGenerateHost>(*host);
        custom->anima_text = std::move(prompts);
        return custom;
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto host = caption_host();
        if (!host || !host->text_lora_factors || !host->text_lora_factors->snapshot()) return {};
        return diffusion_text_resource_plans(*this, card, *host);
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        auto request = train_request(*job, this);
        request.prepared_host = caption_host();
        if (!request.prepared_host) throw std::logic_error("Anima caption encode lost its prepared prompts");
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto cond = pipeline->stage_text_encode(request);
        const torch::Device cpu(torch::kCPU);
        std::vector<TrainRun::AnimaTextRow> rows;
        for (const auto& prompt : request.prepared_host->anima_text->prompts) {
            const auto qwen = static_cast<std::int64_t>(prompt.qwen_ids.size());
            const auto t5 = static_cast<std::int64_t>(prompt.t5_ids.size());
            rows.push_back({
                transfer_prepared_tensor(cond.qh.narrow(1, prompt.qwen_offset, qwen).contiguous(), cpu),
                transfer_prepared_tensor(cond.t5.narrow(1, prompt.t5_offset, t5).contiguous(), cpu),
                transfer_prepared_tensor(cond.t5w.narrow(1, prompt.t5_offset, t5).contiguous(), cpu), {}});
        }
        std::lock_guard lock(run->mu);
        run->anima_text_rows = std::move(rows);
    }
};

// Cross-attention context of every prompt, from the DiT's own LLM adapter. The
// adapter is frozen, so its output is cached once per caption instead of being
// recomputed on every optimizer step.
class AnimaTrainCacheContextStage final : public Stage {
public:
    AnimaTrainCacheContextStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef text)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainCacheContext}, scheduling,
                std::move(model)) {
        declare_after(text);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::AnimaDit});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto host = anima_host(*this);
        std::shared_ptr<const PreparedAnimaText> prompts;
        {
            std::lock_guard lock(job->run()->mu);
            prompts = job->run()->anima_prompts;
        }
        if (!host || !prompts || !host->anima_dit_weights || !host->anima_dit_weights->snapshot()) return {};
        // The adapter's attention geometry follows each prompt's own token
        // counts, so every distinct (Qwen3, T5) length pair is replayed and
        // declared; an undeclared geometry is refused at execution.
        std::set<std::pair<std::int64_t, std::int64_t>> lengths;
        for (const auto& prompt : prompts->prompts)
            lengths.emplace(static_cast<std::int64_t>(prompt.qwen_ids.size()),
                            static_cast<std::int64_t>(prompt.t5_ids.size()));
        const auto request = train_request(*job, this);
        // (The plan cache holds no host owners; they are attached per call.)
        return with_anima_dit_weights(train_plans(*this, card, [&](plan::PlanKey& key) {
            key_anima_host(key, *host);
            key.count("prompts", static_cast<std::int64_t>(prompts->prompts.size()))
               .count("qwen_tokens", prompts->qwen_tokens).count("t5_tokens", prompts->t5_tokens);
        }, [&] {
            AnimaPipeline::ComponentPlanRequest components;
            components.label = op_tag();
            components.dit = true;
            components.requires_forward = false;
            components.resident_only = true;
            components.body = [&](AnimaPipeline& pipeline, torch::Tensor& output, AnimaPipeline::InpaintConditioning&) {
                auto dit = pipeline.load_dit();
                const auto meta = at::TensorOptions().device(at::kMeta);
                for (const auto& [qwen, t5] : lengths) {
                    const auto context = dit->compute_context(
                        at::empty({1, qwen, 1024}, meta.dtype(at::kBFloat16)),
                        at::empty({1, t5}, meta.dtype(at::kLong)), at::empty({1, t5}, meta.dtype(at::kFloat)));
                    // Execution moves each context to the host before the next.
                    output = context;
                }
            };
            return AnimaPipeline::component_plans(*this, card, request, 0, 0, components);
        }), *host);
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        auto request = train_request(*job, this);
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto release = c10::make_scope_exit([pipeline] { pipeline->release_dit_handle(); });
        auto dit = pipeline->load_dit();
        SharedModuleGuard guard(pipeline->dit_mutex(), pipeline->device(), SharedModuleGuard::Mode::Shared);
        record_module_stream(*dit, pipeline->device());
        std::vector<TrainRun::AnimaTextRow> rows;
        {
            std::lock_guard lock(run->mu);
            rows = run->anima_text_rows;
        }
        const torch::Device cpu(torch::kCPU);
        std::vector<torch::Tensor> contexts;
        for (std::size_t index = 0; index < rows.size(); ++index) {
            throw_if_cancelled();
            const auto& row = rows[index];
            const auto context = dit->compute_context(
                transfer_prepared_tensor(row.qh, pipeline->device()),
                transfer_prepared_tensor(row.t5, pipeline->device()),
                transfer_prepared_tensor(row.t5w, pipeline->device()));
            contexts.push_back(transfer_prepared_tensor(context, cpu).squeeze(0).contiguous());
            report_step(static_cast<int>(index + 1), static_cast<int>(rows.size()));
        }
        const auto row_of = [&](std::size_t prompt) { return TrainRun::TextRow{contexts.at(prompt), {}, {}}; };
        spdlog::info("[train] job={} cached contexts rows={} digest={} (text encoder rows digest={})", job->id(),
                     contexts.size(), tensor_digest(contexts), [&] {
                         std::vector<torch::Tensor> encoded;
                         for (const auto& row : rows) encoded.push_back(row.qh);
                         return tensor_digest(encoded);
                     }());
        std::lock_guard lock(run->mu);
        run->text.assign(run->anima_variant_prompt.size(), {});
        for (std::size_t image = 0; image < run->anima_variant_prompt.size(); ++image)
            for (const auto prompt : run->anima_variant_prompt[image]) run->text[image].push_back(row_of(prompt));
        run->empty_text = row_of(run->anima_empty_prompt);
        run->sample_text.clear();
        for (const auto& [positive, negative] : run->anima_sample_prompt)
            run->sample_text.push_back({row_of(positive), row_of(negative)});
        run->anima_text_rows.clear();
    }
};

class AnimaTrainCacheLatentsStage final : public Stage {
public:
    AnimaTrainCacheLatentsStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef prepared, int bucket,
                                int width, int height)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainEncodeLatents}, scheduling,
                std::move(model)),
          bucket_(bucket),
          width_(width),
          height_(height) {
        declare_after(prepared);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::AnimaVae});
    }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        train::DeterministicScope deterministic(job->train().deterministic);
        const auto host = anima_host(*this);
        if (!host) return {};
        const auto request = train_request(*job, this);
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key_anima_host(key, *host);
            key.count("width", width_).count("height", height_).count("vae_tile_size", request.vae_tile_size)
               .count("vae_tile_batch", request.vae_tile_batch);
        }, [&] {
            AnimaPipeline::ComponentPlanRequest components;
            components.label = op_tag();
            components.vae_encode = true;
            components.resident_only = true;
            components.body = [&](AnimaPipeline& pipeline, torch::Tensor& output, AnimaPipeline::InpaintConditioning&) {
                output = pipeline.encode_latent(at::empty({1, 3, height_, width_},
                    at::TensorOptions().device(at::kMeta).dtype(at::kFloat)));
            };
            return least_tiled_plan(card,
                AnimaPipeline::component_plans(*this, card, request, width_, height_, components));
        });
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        train::DeterministicScope deterministic(job->train().deterministic);
        const auto& run = job->run();
        auto request = train_request(*job, this);
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto& images = run->dataset->buckets[static_cast<std::size_t>(bucket_)].images;
        const bool flips = job->train().flip;
        const torch::Device cpu(torch::kCPU);
        int done = 0;
        for (const int index : images) {
            throw_if_cancelled();
            torch::Tensor pixels;
            {
                std::lock_guard lock(run->mu);
                pixels = run->pixels[static_cast<std::size_t>(index)];
            }
            if (!pixels.defined()) continue;   // an in-place retry: this image is already cached
            const auto encode = [&](const torch::Tensor& hwc) {
                // [-1, 1] pixels, as the generation image stages feed the VAE.
                const auto host = hwc.to(torch::kFloat32).div_(127.5f).sub_(1.0f).permute({2, 0, 1})
                    .contiguous().unsqueeze(0);
                const auto latent = pipeline->encode_latent(transfer_prepared_tensor(host, pipeline->device()));
                return transfer_prepared_tensor(latent, cpu).squeeze(0);
            };
            auto latent = encode(pixels);
            // (a held-out image is measured as it is: no flipped latent)
            torch::Tensor flipped;
            if (flips && !run->dataset->images[static_cast<std::size_t>(index)].validation)
                flipped = encode(pixels.flip({1}).contiguous());
            std::lock_guard lock(run->mu);
            run->latents[static_cast<std::size_t>(index)] = std::move(latent);
            if (flips) {
                if (run->latents_flipped.size() != run->latents.size())
                    run->latents_flipped.assign(run->latents.size(), {});
                run->latents_flipped[static_cast<std::size_t>(index)] = std::move(flipped);
            }
            run->pixels[static_cast<std::size_t>(index)] = torch::Tensor();
            report_step(++done, static_cast<int>(images.size()));
        }
        log_latent_cache(*job, images, width_, height_);
    }
private:
    int bucket_, width_, height_;
};

// Anima's objective: rectified flow, x_t = (1 - s) x0 + s e with target
// e - x0, the DiT fed fp32 latents and s directly, as the reference trainers
// do. Its inputs are the common four and the cached context.
enum AnimaStepInput : std::size_t { kAnimaContext = kStepCommon, kAnimaInputs };

StepObjective anima_objective(AnimaDiT& dit) {
    StepObjective objective;
    objective.kind = train::Prediction::Flow;
    objective.input_dtype = at::kFloat;
    objective.predict = [&dit](const at::Tensor& noised, const StepInputs& inputs) {
        if (inputs.size() != kAnimaInputs) throw std::logic_error("Anima training step expects five inputs");
        return dit->forward_with_context(noised, inputs[kStepSigma], inputs[kAnimaContext]);
    };
    return objective;
}

// ---------------------------------------------------------------------------
// The LLM adapter inside the step (Anima's `llm` adapter target). The context
// is then not cached: a step's inputs are, after the common four, each
// sample's text rows as the text cache holds them -- the Qwen3 hidden states
// [1, Nq, 1024], the T5 ids [1, Nt] and their weights [1, Nt], every caption
// at its own lengths -- and the adapter turns them into the context there,
// with the step's adapters bound. Previews do the same for their prompts.
// ---------------------------------------------------------------------------
constexpr std::size_t kAnimaTextRowInputs = 3;

// The contexts of text rows starting at inputs[first], one sample each. With
// the text encoder in the step (`qwen` given: Anima's `te` adapter target) a
// sample's first row is its Qwen3 token ids and the encoder runs here, with
// the step's adapters bound, exactly as generation's text encode runs it
// (anima_text_hidden); without, it is the cached hidden states.
at::Tensor anima_contexts(AnimaDiT& dit, Qwen3Model* qwen, const StepInputs& inputs, std::size_t first,
                          std::int64_t batch) {
    if (inputs.size() != first + kAnimaTextRowInputs * static_cast<std::size_t>(batch))
        throw std::logic_error("Anima in-step text expects three text inputs per sample");
    std::vector<at::Tensor> contexts;
    for (std::int64_t row = 0; row < batch; ++row) {
        const auto at_row = first + kAnimaTextRowInputs * static_cast<std::size_t>(row);
        const auto hidden = qwen ? anima_text_hidden(*qwen, inputs[at_row]) : inputs[at_row];
        contexts.push_back(dit->compute_context(hidden, inputs[at_row + 1], inputs[at_row + 2]));
    }
    return contexts.size() == 1 ? contexts.front() : at::cat(contexts, 0);
}

StepObjective anima_text_objective(AnimaDiT& dit, Qwen3Model* qwen) {
    StepObjective objective;
    objective.kind = train::Prediction::Flow;
    objective.input_dtype = at::kFloat;
    objective.predict = [&dit, qwen](const at::Tensor& noised, const StepInputs& inputs) {
        return dit->forward_with_context(noised, inputs[kStepSigma],
                                         anima_contexts(dit, qwen, inputs, kStepCommon, noised.size(0)));
    };
    // (After the common four the inputs are three per sample, not rows.)
    objective.slice = [](const StepInputs& inputs, std::int64_t first, std::int64_t count, std::int64_t) {
        StepInputs part;
        for (std::size_t input = 0; input < kStepCommon; ++input)
            part.push_back(inputs[input].narrow(0, first, count));
        for (std::int64_t row = first; row < first + count; ++row)
            for (std::size_t field = 0; field < kAnimaTextRowInputs; ++field)
                part.push_back(inputs[kStepCommon + kAnimaTextRowInputs * static_cast<std::size_t>(row) + field]);
        return part;
    };
    return objective;
}

// Token counts (Qwen3, T5) of a prepared prompt: the lengths of its text rows.
using AnimaTextLengths = std::pair<std::int64_t, std::int64_t>;

AnimaTextLengths anima_text_lengths(const PreparedAnimaText& prompts, std::size_t prompt) {
    const auto& prepared = prompts.prompts.at(prompt);
    return {static_cast<std::int64_t>(prepared.qwen_ids.size()), static_cast<std::int64_t>(prepared.t5_ids.size())};
}

// Meta text rows of one sample at `lengths`, in the order a step carries them:
// with `ids` the Qwen3 token ids (the text encoder runs in the step), else its
// hidden states.
void append_meta_text_rows(StepInputs& inputs, const AnimaTextLengths& lengths, bool ids) {
    const auto meta = at::TensorOptions().device(at::kMeta);
    if (ids) inputs.push_back(at::empty({1, lengths.first}, meta.dtype(at::kLong)));
    else inputs.push_back(at::empty({1, lengths.first, 1024}, meta.dtype(at::kBFloat16)));
    inputs.push_back(at::empty({1, lengths.second}, meta.dtype(at::kLong)));
    inputs.push_back(at::empty({1, lengths.second}, meta.dtype(at::kFloat)));
}

// A sample's text rows on the card, likewise (a row holds one or the other).
void append_text_rows(StepInputs& inputs, const TrainRun::AnimaTextRow& row, const torch::Device& device) {
    const auto& first = row.ids.defined() ? row.ids : row.qh;
    if (!first.defined() || !row.t5.defined() || !row.t5w.defined())
        throw std::logic_error("Anima in-step text lost its text rows");
    inputs.push_back(transfer_prepared_tensor(first, device));
    inputs.push_back(transfer_prepared_tensor(row.t5, device));
    inputs.push_back(transfer_prepared_tensor(row.t5w, device));
}

// Declares the text encoder's attention geometries for every Qwen3 length in
// `lengths`, as declare_llm_adapter_geometries below does the LLM adapter's
// (the encoder is run once at each length; its layers share one geometry).
void declare_qwen_geometries(Qwen3Model& qwen, const std::set<std::int64_t>& lengths) {
    train::StageThreadAutograd autograd;
    MetaAllocationTraceScope pool(512, true);
    const auto meta = at::TensorOptions().device(at::kMeta);
    for (const auto length : lengths)
        [[maybe_unused]] const auto hidden = anima_text_hidden(qwen, at::empty({1, length}, meta.dtype(at::kLong)));
}

// Declares the LLM adapter's attention geometries for every text length in
// `lengths` (an undeclared geometry is refused at execution), in a pool of
// its own so the caller's replay is not disturbed. Run as a training step
// runs it: the attention a step takes is not the one generation may take.
void declare_llm_adapter_geometries(AnimaDiT& dit, const std::set<AnimaTextLengths>& lengths) {
    train::StageThreadAutograd autograd;
    MetaAllocationTraceScope pool(512, true);
    const auto meta = at::TensorOptions().device(at::kMeta);
    for (const auto& [qwen, t5] : lengths)
        [[maybe_unused]] const auto context = dit->compute_context(
            at::empty({1, qwen, 1024}, meta.dtype(at::kBFloat16)),
            at::empty({1, t5}, meta.dtype(at::kLong)), at::empty({1, t5}, meta.dtype(at::kFloat)));
}

class AnimaTrainSegmentStage final : public Stage {
public:
    AnimaTrainSegmentStage(JobId job, SchedulingClass scheduling, ModelRef model,
                           const std::vector<OutputRef>& after, int begin, int end, bool text_encoder)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainSegment}, scheduling, std::move(model)),
          begin_(begin), end_(end), text_encoder_(text_encoder) {
        declare_after(after);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, anima_training_components(text_encoder_));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto host = anima_host(*this);
        if (!host || !host->anima_dit_weights || !host->anima_dit_weights->snapshot()) return {};
        TrainState layout;
        {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (!run.state.initialised) return {};
            layout.slots = run.state.slots;
            layout.adapters = run.state.adapters;
            layout.numel = run.state.numel;
        }
        const auto& dataset = *job->run()->dataset;
        const auto request = train_request(*job, this);
        const auto& params = job->train();
        // With the context computed in the step (the text encoder or the LLM
        // adapter trains): the text lengths of every caption a step may read
        // (the empty one included). Two input sets bound them all: the
        // longest of each, and the longest Qwen3 row with the shortest T5
        // row, whose context has the most padding appended. (The text
        // encoder's activations grow with the Qwen3 row, longest in both.)
        const bool llm = train::anima_text_in_step(params);
        const bool te = text_encoder_;
        // The text encoder's residency, added to the cached plans per call.
        std::optional<StageResourcePlan> encoder;
        if (te) {
            encoder = anima_text_encoder_residency(*this, card, *host);
            if (!encoder) return {};
        }
        std::set<AnimaTextLengths> lengths;
        if (llm) {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (!run.anima_prompts) return {};
            lengths.insert(anima_text_lengths(*run.anima_prompts, run.anima_empty_prompt));
            for (const auto& variants : run.anima_variant_prompt)
                for (const auto prompt : variants) lengths.insert(anima_text_lengths(*run.anima_prompts, prompt));
        }
        AnimaTextLengths longest{0, 0}, most_padded{0, 0};
        if (llm) {
            most_padded.second = lengths.begin()->second;
            for (const auto& [qwen, t5] : lengths) {
                longest.first = std::max(longest.first, qwen);
                longest.second = std::max(longest.second, t5);
                most_padded.second = std::min(most_padded.second, t5);
            }
            most_padded.first = longest.first;
        }
        auto cached = train_plans(*this, card, [&](plan::PlanKey& key) {
            key_anima_host(key, *host);
            key_segment_shapes(key, dataset, begin_, end_);
            key.choice("adapter", params.adapter.type).count("rank", params.adapter.rank).flag("llm", llm).flag("te", te);
        }, [&] {
            std::vector<StageResourcePlan> alternatives;
            // The text encoder's shape twin, made outside the replay so that
            // its weights are not counted as the stage's activations (the
            // DiT's twin is made the same way, by the planning pipeline).
            Qwen3Model qwen{nullptr};
            if (te) qwen = make_diffusion_qwen3_shape(ModelFamily::Anima, family_fixed_dtype(ModelFamily::Anima).value());
            for (const auto& [graph, checkpoint, micro] : train_plan_modes(params, card,
                     train_graph_shapes(dataset, begin_, end_).size())) {
            AnimaPipeline::ComponentPlanRequest components;
            components.label = op_tag() + kCheckpointTag + std::to_string(checkpoint)
                + kGraphTag + (graph ? "1" : "0") + kMicroTag + std::to_string(micro) + (te ? ":te=1" : "");
            components.dit = true;
            components.record_gradients = true;
            components.resident_only = true;
            std::size_t graph_driver = 0;
            std::vector<std::size_t> prewarm, simulated;
            components.body = [&](AnimaPipeline& pipeline, torch::Tensor&, AnimaPipeline::InpaintConditioning&) {
                train::CheckpointingScope checkpointing(checkpoint);
                MicroBatchScope micro_batches(micro);
                train::DeterministicScope deterministic(params.deterministic);
                auto dit = pipeline.load_dit();
                const auto modules = train::adapter_modules(
                    train::TrainModules{&*dit, nullptr, nullptr, te ? &*qwen : nullptr}, layout);
                const auto meta = at::TensorOptions().device(at::kMeta);
                const auto session_workspace = simulated_session_workspace(graph);   // (E40: first, held)
                auto device = train::make_meta_state(layout, params.optimizer);
                train::prepare_dora(layout, params.optimizer, device, modules,
                                    /*initialise=*/begin_ == 0 && params.init_lora.empty());
                train::prepare_dropout(params.adapter, layout, device);
                const auto meta_inputs = [&](const TrainBatchShape& shape, int variant) -> StepInputs {
                    const std::int64_t batch = shape.batch, h = shape.height / 8, w = shape.width / 8;
                    StepInputs inputs{at::empty({batch, 16, h, w}, meta.dtype(at::kFloat)),       // x0
                                      at::empty({batch, 16, h, w}, meta.dtype(at::kFloat)),       // noise
                                      at::empty({batch}, meta.dtype(at::kFloat)),                 // sigma
                                      meta_step_loss_weights(params, batch, h, w)};               // weight
                    if (!llm) {
                        inputs.push_back(at::empty({batch, 512, 1024}, meta.dtype(at::kBFloat16)));   // context
                        return inputs;
                    }
                    for (std::int64_t row = 0; row < batch; ++row)
                        append_meta_text_rows(inputs, variant == 0 ? longest : most_padded, te);
                    return inputs;
                };
                if (llm) {
                    // Every caption's own lengths, for the adapter's attention
                    // (and, with the text encoder in the step, for its own).
                    auto& plan = MetaOperatorPlanningScope::current()->plan();
                    const auto operations = plan.compute_operations;
                    const auto invocations = plan.operator_invocations;
                    declare_llm_adapter_geometries(dit, lengths);
                    if (te) {
                        std::set<std::int64_t> qwen_lengths;
                        for (const auto& [qwen_length, t5] : lengths) qwen_lengths.insert(qwen_length);
                        declare_qwen_geometries(qwen, qwen_lengths);
                    }
                    plan.compute_operations = operations;
                    plan.operator_invocations = invocations;
                }
                const auto objective = llm ? anima_text_objective(dit, te ? &qwen : nullptr) : anima_objective(dit);
                replay_training_plan(dataset, begin_, end_, params.optimizer, layout, device, modules,
                                     at::kBFloat16, graph, meta_inputs, objective, params, checkpoint,
                                     llm && longest != most_padded ? 2 : 1);
                graph_driver = MetaOperatorPlanningScope::current()->plan().external_bytes;
                prewarm = MetaOperatorPlanningScope::current()->plan().workspace_prewarm;
                simulated = MetaOperatorPlanningScope::current()->plan().simulated_pool;
            };
            auto plans = AnimaPipeline::component_plans(*this, card, request, 0, 0, components);
            for (auto& plan : plans) {
                // (a training segment's steps and its workspace are this stage's own, rewritten below: the
                //  component's simulation does not describe its run, so it takes no static offsets -- its pool
                //  figure, before any use of it)
                plan.drop_offsets();
                if (graph) {
                    // Everything replayed lives in the pool the captured
                    // steps share, not in the stage's workspace -- the session
                    // stream's BLAS workspace with it (E40: simulated there
                    // first, simulated_session_workspace, no term beside it).
                    plan.graph_storage_bytes = plan.workspace_reuse_bytes;
                    plan.workspaces_in_graph_pool = true;   // (E61: and its operators' workspaces with it)
                    plan.workspace_reuse_bytes = 0;
                    plan.activation_bytes = 0;
                }
                plan.external_bytes = graph_driver;
                plan.workspace_prewarm = prewarm;
                plan.simulated_pool = simulated;
                plan.forward_count = static_cast<std::uint64_t>(std::max(1, end_ - begin_));
                alternatives.push_back(std::move(plan));
            }
            }
            chain_training_plan_costs(alternatives);
            log_training_plans(*job, "train_anima_segment", card, alternatives);
            return alternatives;
        });
        cached = without_outgrown_plans(params, card, std::move(cached));
        if (encoder) cached = with_anima_text_encoder(std::move(cached), *encoder);
        return with_anima_dit_weights(std::move(cached), *host);
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& run = job->run();
        auto request = train_request(*job, this);
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto release = c10::make_scope_exit([pipeline] { pipeline->release_dit_handle(); });
        auto dit = pipeline->load_dit();
        if (dit->streamed()) throw std::logic_error("training requires a resident DiT");
        SharedModuleGuard guard(pipeline->dit_mutex(), pipeline->device(), SharedModuleGuard::Mode::Shared);
        record_module_stream(*dit, pipeline->device());
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();
        const bool llm = train::anima_text_in_step(params);
        // A request that trains the text encoder runs it inside the step.
        std::optional<ResidentAnimaQwen> encoder;
        if (text_encoder_) encoder.emplace(*pipeline);
        Qwen3Model* qwen = encoder ? &encoder->qwen() : nullptr;
        train::CheckpointingScope checkpointing(committed_plan_checkpoints());
        MicroBatchScope micro_batches(committed_plan_micro_batch());
        train::DeterministicScope deterministic(params.deterministic);
        run_training_steps(*job, train::TrainModules{&*dit, nullptr, nullptr, qwen ? &**qwen : nullptr}, device,
                           dtype, begin_, end_, lane.card().cuda_index(),
                           [&](const TrainStep& step) -> StepInputs {
            const auto batch = static_cast<std::int64_t>(step.images.size());
            std::vector<torch::Tensor> latents, contexts;
            std::vector<TrainRun::AnimaTextRow> text_rows;
            {
                std::lock_guard lock(run->mu);
                for (std::size_t row = 0; row < step.images.size(); ++row) {
                    const auto image = static_cast<std::size_t>(step.images[row]);
                    const bool flipped = step.flipped[row] && run->latents_flipped.size() > image
                        && run->latents_flipped[image].defined();
                    latents.push_back(flipped ? run->latents_flipped[image] : run->latents[image]);
                    if (llm) {
                        // The caption's text-encoder rows; the adapter runs in the step.
                        const auto prompt = step.variants[row] < 0 ? run->anima_empty_prompt
                            : run->anima_variant_prompt.at(image).at(static_cast<std::size_t>(step.variants[row]));
                        text_rows.push_back(run->anima_text_rows.at(prompt));
                        continue;
                    }
                    const auto& text = step.variants[row] < 0 ? run->empty_text
                        : run->text[image].at(static_cast<std::size_t>(step.variants[row]));
                    contexts.push_back(text.sequence);
                }
            }
            // Noise level per sample. "sigmoid": s = sigmoid(scale * n);
            // "shift": the same pushed through the flow shift the model
            // samples with; "uniform": s ~ U(0, 1).
            std::mt19937_64 rng(step.seed ^ 0x7153d5a5ULL);
            std::normal_distribution<double> normal(0.0, 1.0);
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            // "flux_shift": the sigmoid draw pushed through exp(mu) / (exp(mu)
            // + 1/s - 1), mu linear in the batch's patch count (0.5 at 256,
            // 1.15 at 4096). "logit_normal" and "mode" draw u with that
            // density and take the model's training level of index
            // floor(1000 u): the thousand levels run from 1 down to 0.001,
            // through the flow shift. An image's timestep_offset moves its
            // normal draw (sigmoid, shift, flux_shift).
            const auto& sampler = params.noise.timestep;
            const auto shifted = [&](double s) {
                return params.noise.shift * s / (1.0 + (params.noise.shift - 1.0) * s);
            };
            const double patches = static_cast<double>((latents.front().size(-2) / 2) * (latents.front().size(-1) / 2));
            const double mu = 0.5 + (1.15 - 0.5) / (4096.0 - 256.0) * (patches - 256.0);
            std::vector<float> sigmas, weights;
            for (std::int64_t row = 0; row < batch; ++row) {
                const auto& image = run->dataset->images[static_cast<std::size_t>(step.images[static_cast<std::size_t>(row)])];
                double sigma = uniform(rng);
                if (sampler == "logit_normal" || sampler == "mode") {
                    double u = sigma;
                    if (sampler == "logit_normal")
                        u = 1.0 / (1.0 + std::exp(-(params.noise.logit_mean + params.noise.logit_std * normal(rng))));
                    else
                        u = 1.0 - u - params.noise.mode_scale * (std::pow(std::cos(M_PI * u / 2.0), 2) - 1.0 + u);
                    const int index = std::clamp(static_cast<int>(u * 1000.0), 0, 999);
                    sigma = shifted(static_cast<double>(1000 - index) / 1000.0);
                } else if (sampler != "uniform") {
                    sigma = 1.0 / (1.0 + std::exp(-params.noise.sigmoid_scale * (normal(rng) + image.timestep_offset)));
                    if (sampler == "shift") sigma = shifted(sigma);
                    if (sampler == "flux_shift") sigma = std::exp(mu) / (std::exp(mu) + (1.0 / sigma - 1.0));
                }
                sigmas.push_back(static_cast<float>(sigma));
                // Loss weight by noise level, then the prior weight of a
                // regularisation image.
                double weight = 1.0;
                if (params.noise.weighting == "sigma_sqrt") weight = 1.0 / (sigma * sigma);
                if (params.noise.weighting == "cosmap") weight = 2.0 / (M_PI * (1.0 - 2.0 * sigma + 2.0 * sigma * sigma));
                if (image.regularisation) weight *= params.prior_weight;
                weights.push_back(static_cast<float>(weight));
            }
            const auto x0 = transfer_prepared_tensor(torch::stack(latents, 0), device).to(at::kFloat);
            at::Tensor context;
            if (!llm) context = transfer_prepared_tensor(torch::stack(contexts, 0), device).to(dtype);
            const auto noise = training_noise(params.noise, x0.sizes(), step, device);
            const auto sigma = transfer_prepared_tensor(torch::tensor(sigmas), device);
            const auto weight = transfer_prepared_tensor(step_loss_weights(params, *run, step, weights,
                x0.size(-2), x0.size(-1)), device);
            StepInputs inputs{x0, noise, sigma, weight};
            if (llm) {
                for (const auto& row : text_rows) append_text_rows(inputs, row, device);
                return inputs;
            }
            inputs.push_back(context);
            return inputs;
        }, llm ? anima_text_objective(dit, qwen) : anima_objective(dit));
    }
private:
    int begin_, end_;
    bool text_encoder_;
};

// Preview: Euler steps of the rectified flow over the model's shifted schedule.
class AnimaTrainSampleStage final : public Stage {
public:
    AnimaTrainSampleStage(JobId job, SchedulingClass scheduling, ModelRef model,
                          const std::vector<OutputRef>& after, int sample, bool baseline, bool text_encoder)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainPreview}, scheduling, std::move(model)),
          sample_(sample), baseline_(baseline), text_encoder_(text_encoder) {
        declare_after(after);
        declare_output({0, 1});
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, anima_training_components(text_encoder_));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto host = anima_host(*this);
        if (!host || !host->anima_dit_weights || !host->anima_dit_weights->snapshot()) return {};
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        // With the text encoder or the LLM adapter trained, the stage
        // computes both prompts' contexts itself, at their own text lengths
        // (with the text encoder, from their token ids through it).
        const bool llm = train::anima_text_in_step(job->train());
        const bool te = text_encoder_;
        std::optional<StageResourcePlan> encoder;
        if (te) {
            encoder = anima_text_encoder_residency(*this, card, *host);
            if (!encoder) return {};
        }
        AnimaTextLengths positive{0, 0}, negative{0, 0};
        TrainState layout;
        {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (!run.state.initialised) return {};
            layout.slots = run.state.slots;
            layout.adapters = run.state.adapters;
            layout.numel = run.state.numel;
            if (llm) {
                if (!run.anima_prompts || run.anima_sample_prompt.size() <= static_cast<std::size_t>(sample_))
                    return {};
                const auto& prompts = run.anima_sample_prompt[static_cast<std::size_t>(sample_)];
                positive = anima_text_lengths(*run.anima_prompts, prompts.first);
                negative = anima_text_lengths(*run.anima_prompts, prompts.second);
            }
        }
        const auto request = train_request(*job, this);
        auto cached = train_plans(*this, card, [&](plan::PlanKey& key) {
            key_anima_host(key, *host);
            key.count("width", sample.width).count("height", sample.height).flag("baseline", baseline_)
               .flag("llm", llm).flag("te", te).count("positive.qwen", positive.first)
               .count("positive.t5", positive.second).count("negative.qwen", negative.first)
               .count("negative.t5", negative.second);
        }, [&] {
            // (the text encoder's shape twin: outside the replay, as in the
            // segment's plan)
            Qwen3Model qwen{nullptr};
            if (te) qwen = make_diffusion_qwen3_shape(ModelFamily::Anima, family_fixed_dtype(ModelFamily::Anima).value());
            AnimaPipeline::ComponentPlanRequest components;
            components.label = op_tag() + (te ? ":te=1" : "");
            components.dit = true;
            components.resident_only = true;
            components.body = [&](AnimaPipeline& pipeline, torch::Tensor& output, AnimaPipeline::InpaintConditioning&) {
                auto dit = pipeline.load_dit();
                const auto meta = at::TensorOptions().device(at::kMeta);
                train::DeviceState device;
                train::AdapterTable table;
                if (!baseline_) {
                    device.params = at::empty({layout.numel}, meta.dtype(at::kFloat));
                    table = train::bind_adapters(layout, device, train::adapter_modules(
                        train::TrainModules{&*dit, nullptr, nullptr, te ? &*qwen : nullptr}, layout), at::kBFloat16);
                }
                train::AdapterScope scope(baseline_ ? nullptr : &table);
                auto x = at::empty({1, 16, sample.height / 8, sample.width / 8}, meta.dtype(at::kFloat));
                at::Tensor context, negative_context;
                if (llm) {
                    StepInputs rows;
                    append_meta_text_rows(rows, positive, te);
                    append_meta_text_rows(rows, negative, te);
                    context = dit->compute_context(te ? anima_text_hidden(qwen, rows[0]) : rows[0], rows[1], rows[2]);
                    negative_context = dit->compute_context(te ? anima_text_hidden(qwen, rows[3]) : rows[3],
                                                            rows[4], rows[5]);
                } else {
                    context = at::empty({1, 512, 1024}, meta.dtype(at::kBFloat16));
                    negative_context = context;
                }
                const auto sigma = at::empty({1}, meta.dtype(at::kFloat));
                const auto conditional = dit->forward_with_context(x, sigma, context);
                const auto unconditional = dit->forward_with_context(x, sigma, negative_context);
                x = x + (unconditional + (conditional - unconditional) * sample.cfg) * 1.0;
                output = x;
            };
            auto plans = AnimaPipeline::component_plans(*this, card, request, sample.width, sample.height,
                                                        components);
            for (auto& plan : plans) plan.forward_count = static_cast<std::uint64_t>(2 * sample.steps);
            return plans;
        });
        if (encoder) cached = with_anima_text_encoder(std::move(cached), *encoder);
        return with_anima_dit_weights(std::move(cached), *host);
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto request = train_request(*job, this);
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto release = c10::make_scope_exit([pipeline] { pipeline->release_dit_handle(); });
        auto dit = pipeline->load_dit();
        SharedModuleGuard guard(pipeline->dit_mutex(), pipeline->device(), SharedModuleGuard::Mode::Shared);
        record_module_stream(*dit, pipeline->device());
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();
        const bool llm = train::anima_text_in_step(job->train());
        std::optional<ResidentAnimaQwen> encoder;
        if (text_encoder_) encoder.emplace(*pipeline);
        Qwen3Model* qwen = encoder ? &encoder->qwen() : nullptr;
        TrainState host;
        TrainRun::SampleText text;
        TrainRun::AnimaTextRow positive_rows, negative_rows;
        {
            std::lock_guard lock(run->mu);
            host = run->state;
            if (llm) {
                const auto& prompts = run->anima_sample_prompt.at(static_cast<std::size_t>(sample_));
                positive_rows = run->anima_text_rows.at(prompts.first);
                negative_rows = run->anima_text_rows.at(prompts.second);
            } else {
                text = run->sample_text.at(static_cast<std::size_t>(sample_));
            }
        }
        train::DeviceState state;
        train::AdapterTable table;
        if (!baseline_) {
            state.params = transfer_prepared_tensor(
                train::inference_params(job->train().optimizer, host), device);
            table = train::bind_adapters(host, state, train::adapter_modules(
                train::TrainModules{&*dit, nullptr, nullptr, qwen ? &**qwen : nullptr}, host), dtype);
        }
        train::AdapterScope scope(baseline_ ? nullptr : &table);
        at::Tensor positive, negative;
        if (llm) {
            // Both prompts through the text encoder (when it is trained) and
            // the LLM adapter as they now are (as they were, for the baseline).
            StepInputs rows;
            append_text_rows(rows, positive_rows, device);
            append_text_rows(rows, negative_rows, device);
            positive = dit->compute_context(qwen ? anima_text_hidden(*qwen, rows[0]) : rows[0], rows[1], rows[2]);
            negative = dit->compute_context(qwen ? anima_text_hidden(*qwen, rows[3]) : rows[3], rows[4], rows[5]);
        } else {
            positive = transfer_prepared_tensor(text.positive.sequence.unsqueeze(0), device).to(dtype);
            negative = transfer_prepared_tensor(text.negative.sequence.unsqueeze(0), device).to(dtype);
        }
        // The model's schedule: SGM-uniform at shift 3, Anima's default.
        const std::vector<double> sigmas = flow_sgm_uniform_sigmas(sample.steps, 3.0);
        auto generator = make_job_generator(device, sample.seed);
        const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
        auto x = at::randn({1, 16, sample.height / 8, sample.width / 8}, generator, fp32);
        for (int step = 0; step < sample.steps; ++step) {
            throw_if_cancelled();
            const auto sigma = at::full({1}, sigmas[static_cast<std::size_t>(step)], fp32);
            const auto conditional = dit->forward_with_context(x, sigma, positive);
            const auto unconditional = dit->forward_with_context(x, sigma, negative);
            const auto velocity = unconditional + (conditional - unconditional) * sample.cfg;
            x = x + velocity * (sigmas[static_cast<std::size_t>(step) + 1] - sigmas[static_cast<std::size_t>(step)]);
            report_step(step + 1, sample.steps);
        }
        bus.publish(id(), 0, x, device);
    }
private:
    int sample_;
    bool baseline_;
    bool text_encoder_;
};

// Held-out validation (see SdxlTrainValidateStage): a level is the noise
// level itself.
class AnimaTrainValidateStage final : public Stage {
public:
    AnimaTrainValidateStage(JobId job, SchedulingClass scheduling, ModelRef model,
                            const std::vector<OutputRef>& after, std::string tag, bool baseline, bool text_encoder)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainValidate}, scheduling, std::move(model)),
          tag_(std::move(tag)), baseline_(baseline), text_encoder_(text_encoder) {
        declare_after(after);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, anima_training_components(text_encoder_));
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& dataset = *job->run()->dataset;
        const auto host = anima_host(*this);
        if (!host || !host->anima_dit_weights || !host->anima_dit_weights->snapshot()) return {};
        const bool llm = train::anima_text_in_step(params);
        const bool te = text_encoder_;
        std::optional<StageResourcePlan> encoder;
        if (te) {
            encoder = anima_text_encoder_residency(*this, card, *host);
            if (!encoder) return {};
        }
        // One forward of one image at a time: the held-out images' geometries
        // (the bucket and, with the context computed in the stage, the
        // caption's text lengths), in the order the stage takes them.
        struct Geometry {
            int width = 0, height = 0;
            AnimaTextLengths lengths{0, 0};
            bool operator<(const Geometry& other) const {
                return std::tie(width, height, lengths) < std::tie(other.width, other.height, other.lengths);
            }
        };
        std::vector<Geometry> sequence;
        TrainState layout;
        {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (!run.state.initialised) return {};
            if (llm && !run.anima_prompts) return {};
            layout.slots = run.state.slots;
            layout.adapters = run.state.adapters;
            layout.numel = run.state.numel;
            for (const int entry : dataset.validation) {
                const auto& bucket = dataset.buckets[static_cast<std::size_t>(
                    dataset.images[static_cast<std::size_t>(entry)].bucket)];
                Geometry geometry{bucket.width, bucket.height, {0, 0}};
                if (llm) {
                    // (The preparation lists every image's prompts with the
                    // state, under one lock: a prepared run without them is
                    // a fault, not a card the stage does not fit.)
                    const auto at = static_cast<std::size_t>(entry);
                    if (at >= run.anima_variant_prompt.size() || run.anima_variant_prompt[at].empty()
                        || run.anima_variant_prompt[at].front() >= run.anima_prompts->prompts.size())
                        throw std::logic_error("a held-out image of a prepared training run has no prompt");
                    geometry.lengths = anima_text_lengths(*run.anima_prompts, run.anima_variant_prompt[at].front());
                }
                sequence.push_back(geometry);
            }
        }
        const std::size_t levels = params.validation_levels.size();
        const auto request = train_request(*job, this);
        auto cached = train_plans(*this, card, [&](plan::PlanKey& key) {
            key_anima_host(key, *host);
            key.count("geometries", static_cast<std::int64_t>(sequence.size()));
            for (std::size_t i = 0; i < sequence.size(); ++i) {
                const auto name = "geometry." + std::to_string(i);
                key.count(name + ".width", sequence[i].width).count(name + ".height", sequence[i].height)
                   .count(name + ".qwen", sequence[i].lengths.first).count(name + ".t5", sequence[i].lengths.second);
            }
            key.count("levels", static_cast<std::int64_t>(levels)).flag("baseline", baseline_);
            key_validation(key, params);
            key.flag("llm", llm).flag("te", te);
        }, [&] {
            // (the text encoder's shape twin: outside the replay, as in the
            // segment's plan)
            Qwen3Model qwen{nullptr};
            if (te) qwen = make_diffusion_qwen3_shape(ModelFamily::Anima, family_fixed_dtype(ModelFamily::Anima).value());
            AnimaPipeline::ComponentPlanRequest components;
            components.label = op_tag() + (te ? ":te=1" : "");
            components.dit = true;
            components.resident_only = true;
            components.body = [&](AnimaPipeline& pipeline, torch::Tensor&, AnimaPipeline::InpaintConditioning&) {
                auto dit = pipeline.load_dit();
                const auto meta = at::TensorOptions().device(at::kMeta);
                // (the operators of a training step, nothing recorded: see
                // SdxlTrainValidateStage's notes)
                train::DeterministicScope deterministic(params.deterministic);
                train::StageThreadAutograd training_operators;
                train::DeviceState device;
                train::AdapterTable table;
                if (!baseline_) {
                    device.params = at::empty({layout.numel}, meta.dtype(at::kFloat));
                    table = train::bind_adapters(layout, device, train::adapter_modules(
                        train::TrainModules{&*dit, nullptr, nullptr, te ? &*qwen : nullptr}, layout), at::kBFloat16);
                }
                train::AdapterScope scope(baseline_ ? nullptr : &table);
                const auto objective = anima_objective(dit);
                // The sums the stage keeps on the card, one per level.
                std::vector<at::Tensor> sums;
                for (std::size_t level = 0; level < levels; ++level)
                    sums.push_back(at::empty({}, meta.dtype(at::kFloat)));
                replay_validation<Geometry>(sequence, levels,
                        [&](const Geometry& geometry, ValidationReplay& tally) {
                    const std::int64_t h = geometry.height / 8, w = geometry.width / 8;
                    // The image's context, once for all its levels.
                    at::Tensor context;
                    replay_validation_text(tally, [&] {
                        if (llm) {
                            StepInputs rows;
                            append_meta_text_rows(rows, geometry.lengths, te);
                            context = anima_contexts(dit, te ? &qwen : nullptr, rows, 0, 1).detach();
                        } else {
                            context = at::empty({1, 512, 1024}, meta.dtype(at::kBFloat16));
                        }
                    });
                    const auto clean = at::empty({1, 16, h, w}, meta.dtype(at::kFloat));          // x0
                    std::size_t level = 0;
                    replay_validation_levels(tally, levels, [&] {
                        // In AnimaStepInput order.
                        const StepInputs inputs{clean,
                                                at::empty({1, 16, h, w}, meta.dtype(at::kFloat)),  // noise
                                                at::empty({1}, meta.dtype(at::kFloat)),            // sigma
                                                at::empty({1}, meta.dtype(at::kFloat)),            // weight
                                                context};
                        sums[level] = sums[level] + validation_error(objective, inputs);
                        ++level;
                    });
                });
            };
            auto plans = AnimaPipeline::component_plans(*this, card, request, 0, 0, components);
            for (auto& plan : plans) plan.forward_count = static_cast<std::uint64_t>(sequence.size() * levels);
            return plans;
        });
        if (encoder) cached = with_anima_text_encoder(std::move(cached), *encoder);
        return with_anima_dit_weights(std::move(cached), *host);
    }
    void run(Lane& lane, StageBus&) override {
        try {
            measure(lane);
        } catch (const ValidationUnavailable& unavailable) {
            spdlog::error("[train] job={} validation {} could not be made: {}", train_job_for(*this)->id(), tag_,
                          unavailable.what());
        }
    }
private:
    void measure(Lane& lane) {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& run = job->run();
        auto request = train_request(*job, this);
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto release = c10::make_scope_exit([pipeline] { pipeline->release_dit_handle(); });
        auto dit = pipeline->load_dit();
        SharedModuleGuard guard(pipeline->dit_mutex(), pipeline->device(), SharedModuleGuard::Mode::Shared);
        record_module_stream(*dit, pipeline->device());
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();
        const bool llm = train::anima_text_in_step(params);
        std::optional<ResidentAnimaQwen> encoder;
        if (text_encoder_) encoder.emplace(*pipeline);
        Qwen3Model* qwen = encoder ? &encoder->qwen() : nullptr;
        TrainState host;
        std::vector<ValidationImage> images;
        std::vector<TrainRun::AnimaTextRow> text_rows;   // the context computed here: each image's first caption variant
        std::vector<torch::Tensor> contexts;             // the cached context of the same
        {
            std::lock_guard lock(run->mu);
            host = run->state;
            images = validation_images(*run);
            for (const auto& image : images) {
                if (!llm) {
                    contexts.push_back(validation_caption(run->text, image.entry).sequence);
                    continue;
                }
                const auto prompt = validation_caption(run->anima_variant_prompt, image.entry);
                if (prompt >= run->anima_text_rows.size())
                    throw ValidationUnavailable("a held-out image's text rows are gone");
                text_rows.push_back(run->anima_text_rows[prompt]);
            }
        }
        // (the operators of a training step, nothing recorded: see
        // SdxlTrainValidateStage's notes)
        train::DeterministicScope deterministic(params.deterministic);
        train::StageThreadAutograd training_operators;
        train::DeviceState state;
        train::AdapterTable table;
        if (!baseline_) {
            state.params = transfer_prepared_tensor(train::inference_params(params.optimizer, host), device);
            table = train::bind_adapters(host, state, train::adapter_modules(
                train::TrainModules{&*dit, nullptr, nullptr, qwen ? &**qwen : nullptr}, host), dtype);
        }
        train::AdapterScope scope(baseline_ ? nullptr : &table);
        const auto objective = anima_objective(dit);
        const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
        const std::size_t levels = params.validation_levels.size();
        std::vector<at::Tensor> sums;
        for (std::size_t level = 0; level < levels; ++level) sums.push_back(at::zeros({}, fp32));
        const int forwards = static_cast<int>(images.size() * levels);
        int done = 0;
        for (std::size_t index = 0; index < images.size(); ++index) {
            // The image's context, once for all its levels: through the text
            // encoder (when it is trained) and the LLM adapter as they now
            // stand, or from the cache.
            at::Tensor context;
            if (llm) {
                StepInputs rows;
                append_text_rows(rows, text_rows[index], device);
                context = anima_contexts(dit, qwen, rows, 0, 1).detach();
            } else {
                if (!contexts[index].defined()) throw ValidationUnavailable("a held-out image's cached context is gone");
                context = transfer_prepared_tensor(contexts[index].unsqueeze(0), device).to(dtype);
            }
            const auto clean = transfer_prepared_tensor(images[index].latent.unsqueeze(0), device).to(at::kFloat);
            for (std::size_t level = 0; level < levels; ++level) {
                throw_if_cancelled();
                const auto sigma = static_cast<float>(params.validation_levels[level]);
                auto generator = make_job_generator(device, validation_seed(params, images[index].entry, level));
                // In AnimaStepInput order.
                const StepInputs inputs{clean, at::randn(clean.sizes(), generator, fp32), at::full({1}, sigma, fp32),
                                        at::ones({1}, fp32), context};
                sums[level] = sums[level] + validation_error(objective, inputs);
                report_step(++done, forwards);
            }
        }
        publish_validation(*job, tag_, sums, images.size());
    }
    std::string tag_;
    bool baseline_;
    bool text_encoder_;
};

class AnimaTrainSampleDecodeStage final : public Stage {
public:
    AnimaTrainSampleDecodeStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef latent, int sample,
                                std::string tag)
        : Stage(std::move(job), StageOp{ModelFamily::Anima, StageStep::TrainPreviewDecode}, scheduling,
                std::move(model)),
          sample_(sample),
          tag_(std::move(tag)) {
        declare_input(latent);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::AnimaVae});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        const auto job = train_job_for(*this);
        const auto host = anima_host(*this);
        if (!host || inputs.size() != 1 || !inputs.front().defined()) return {};
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto request = train_request(*job, this);
        request.width = sample.width;
        request.height = sample.height;
        // (cached by the latent's layout, like the SDXL preview decode: an
        // uncached replay is run again by placement on the scheduler's thread)
        return train_plans(*this, card, [&](plan::PlanKey& key) {
            key_anima_host(key, *host);
            key.count("width", sample.width).count("height", sample.height);
            key_input_layout(key, card, inputs.front());
        }, [&] {
            AnimaPipeline::ComponentPlanRequest components;
            components.label = op_tag();
            components.vae_decode = true;
            components.resident_only = true;
            const auto latent = fb::meta_like(inputs.front());
            components.body = [&](AnimaPipeline& pipeline, torch::Tensor& output, AnimaPipeline::InpaintConditioning&) {
                output = pipeline.stage_vae_decode(request, latent);
                // This stage also packs the image (generation does that in a
                // stage of its own): stage_pack_image's own conversion, traced.
                // With the smallest tiles the decode leaves no free block that
                // large, and the copy was 12 MiB the plan did not have.
                [[maybe_unused]] const auto bytes = signed_to_bytes(output);
            };
            return AnimaPipeline::component_plans(*this, card, request, sample.width, sample.height, components);
        });
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto job = train_job_for(*this);
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto latent = take_or_cached(bus, 0, lane.card().device());
        auto request = train_request(*job, this);
        request.width = sample.width;
        request.height = sample.height;
        auto* pipeline = anima_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto image = pipeline->stage_pack_image(request, pipeline->stage_vae_decode(request, latent));
        write_preview(*job, tag_, sample_, image.width, image.height,
                      std::span<const std::uint8_t>(image.rgb.data(), image.rgb.size()));
    }
private:
    int sample_;
    std::string tag_;
};

// ---------------------------------------------------------------------------
// Export (CPU lane): write the adapter file and publish it as the job result.
// ---------------------------------------------------------------------------
// Round trip of an exported file through the loader that will serve it. The
// file is read back from disk and merged by the production LoRA bake into a
// zero weight for every adapted layer; the result must act on inputs as the
// training forward's adapter did, checked on random inputs pushed through
// both the merged weight and the training adapter built from the file. A
// layer the bake does not recognise, or one it reconstructs differently, fails
// the job: a file that trains well and loads wrong is not a result.
void verify_export(const TrainJob& job, const std::filesystem::path& path, const TrainState& state) {
    torch::NoGradGuard no_grad;
    const auto file = own_file([&] { return SafetensorsFile::open(path); });
    if (!file) throw std::runtime_error("training export cannot be read back");
    // (the file's own form, as the loader that serves it reads it)
    auto lora = std::make_shared<Weights>(master_from_file(*file, path.filename().string(), "", torch::kHalf));
    const auto stems = lora_module_stems(WeightSource(*lora));
    if (stems.size() != state.adapters.size())
        throw std::runtime_error("training export carries " + std::to_string(stems.size())
            + " adapter(s) by the loader's reading, trained " + std::to_string(state.adapters.size()));
    double worst = 0.0;
    std::string worst_module;
    constexpr std::int64_t kProbes = 8;
    auto generator = at::make_generator<at::CPUGeneratorImpl>(0x7a11'5eedULL);
    // The weight the adapter is merged into. Without DoRA the merge is
    // additive, so a zero weight shows the delta alone. DoRA's merged weight
    // depends on the base weight, which this stage does not hold: both sides
    // are given the same stand-in weight (fixed pseudo-random values), which
    // checks the loader's reconstruction against the training forward for
    // that weight as it would for the real one. One per layer shape, shared:
    // the bake copies its input.
    const bool dora = job.train().adapter.dora;
    std::map<std::vector<std::int64_t>, torch::Tensor> bases;
    for (const auto& entry : state.adapters) {
        train::Adapter adapter;
        adapter.kind = entry.kind;
        adapter.scale = entry.scale;
        const auto get = [&](const char* role) -> at::Tensor {
            const auto found = entry.slots.find(role);
            if (found == entry.slots.end()) return {};
            return file->materialize(state.slots[found->second].key).to(torch::kFloat32);
        };
        adapter.down = get("down"); adapter.up = get("up");
        adapter.w1 = get("w1"); adapter.w1a = get("w1a"); adapter.w1b = get("w1b");
        adapter.w2 = get("w2"); adapter.w2a = get("w2a"); adapter.w2b = get("w2b");
        if (auto magnitude = get("magnitude"); magnitude.defined()) adapter.magnitude = magnitude.view({-1});
        const bool conv = entry.kernel > 0;
        const std::vector<std::int64_t> shape = conv
            ? std::vector<std::int64_t>{entry.out, entry.in, entry.kernel, entry.kernel}
            : std::vector<std::int64_t>{entry.out, entry.in};
        auto& base = bases[shape];
        if (!base.defined())
            base = dora && !conv ? torch::randn(shape, generator) * 0.05 : torch::zeros(shape);
        // The row the loader merges this adapter into, by the component's own
        // key. One part of CLIP-G's fused projection is merged as rows of the
        // whole [3H, H] weight: the stand-in weight goes in as those rows
        // (the other parts zero) and the same rows are read back.
        torch::Tensor loaded;
        if (const auto part = entry.module.find('#'); part != std::string::npos) {
            const auto index = std::string("qkv").find(entry.module.at(part + 1));
            if (entry.component != TrainComponent::ClipG || index == std::string::npos || entry.in != entry.out)
                throw std::logic_error("training export: malformed fused-projection adapter " + entry.module);
            const auto place = static_cast<std::int64_t>(index) * entry.out;
            auto fused = torch::zeros({3 * entry.out, entry.in});
            fused.narrow(0, place, entry.out).copy_(base);
            const auto merged_rows = baked_lora_row_delta(lora, "",
                entry.module.substr(0, part) + ".in_proj_weight", fused, /*clip_g=*/true);
            if (merged_rows.defined()) loaded = merged_rows.narrow(0, place, entry.out);
        } else if (entry.component == TrainComponent::ClipG) {
            loaded = baked_lora_row_delta(lora, "", entry.module + ".weight", base, /*clip_g=*/true);
        } else {
            loaded = baked_lora_row_delta(lora, entry.component == TrainComponent::ClipL ? "lora_te1_text_model_"
                : entry.component == TrainComponent::Qwen3 ? "lora_te_" : "lora_unet_",
                entry.module + ".weight", base);
        }
        if (!loaded.defined())
            throw std::runtime_error("training export: the LoRA loader does not recognise the adapter of "
                + entry.module);
        // The two are compared through what they do to a few random inputs:
        // the merged weight applied to x, and the adapter's own output for x
        // on top of the base weight's.
        torch::Tensor trained, merged;
        if (conv) {
            const auto probes = torch::randn({1, entry.in, 6, 6}, generator);
            const auto through = [&](const torch::Tensor& weight) {
                return torch::conv2d(probes, weight, {}, {entry.stride, entry.stride},
                                     {entry.padding, entry.padding}, {entry.dilation, entry.dilation});
            };
            trained = train::apply_conv_adapter(adapter, probes, through(base), entry.stride,
                                                entry.padding, entry.dilation);
            merged = through(loaded);
        } else {
            const auto probes = torch::randn({kProbes, entry.in}, generator);
            trained = train::apply_linear_adapter(adapter, probes, fb::linear(probes, base), base, {});
            merged = fb::linear(probes, loaded);
        }
        const double reference = trained.abs().max().item<double>();
        const double error = (merged - trained).abs().max().item<double>();
        const double relative = reference > 0.0 ? error / reference : error;
        if (relative > worst) {
            worst = relative;
            worst_module = entry.module;
        }
    }
    // Both sides start from the same fp16 file tensors and multiply in fp32.
    if (worst > 1e-3)
        throw std::runtime_error("training export: the LoRA loader reconstructs " + worst_module
            + " differently from training (relative error " + std::to_string(worst) + ")");
    spdlog::info("[train] job={} export round trip: {} adapter(s) recognised by the LoRA loader, "
                 "worst relative delta error {:.2e}", job.id(), stems.size(), worst);
}

// The adapter as `state` holds it, written as a LoRA file named `file_name`
// in the job's directory (recorded for the job's release) and read back
// through the production loader. Returns the path and how many tensors.
std::pair<std::filesystem::path, std::size_t> write_trained_lora(const TrainJob& job, const TrainState& state,
                                                                 const std::string& file_name) {
    const auto& params = job.train();
    std::map<std::string, torch::Tensor> tensors;
    const auto trained = train::inference_params(params.optimizer, state);
    for (const auto& slot : state.slots)
        tensors[slot.key] = trained.narrow(0, slot.offset, elements(slot.shape))
            .view(slot.shape).to(torch::kHalf).contiguous();
    for (const auto& adapter : state.adapters)
        tensors[adapter.stem + ".alpha"] = torch::tensor(static_cast<float>(adapter.alpha)).to(torch::kHalf);
    std::map<std::string, std::string> metadata{
        {"ss_network_module", "networks.lora"},
        {"ss_network_dim", std::to_string(params.adapter.rank)},
        {"ss_network_alpha", std::to_string(params.adapter.alpha)},
        {"ss_base_model", params.model},
        {"ss_output_name", params.output_name},
        {"ss_steps", std::to_string(state.step)},
        {"ss_dataset_sha256", params.dataset_sha256},
        // The values kohya's trainers write. The A1111 family (Forge,
        // reForge) reads a file with metadata but without an "sdxl_" one as
        // SD1, and hides it from its LoRA page while an SDXL model is loaded.
        {"ss_base_model_version", params.family == ModelFamily::SDXL ? "sdxl_base_v1-0" : "anima"},
        {"modelspec.architecture", params.family == ModelFamily::SDXL
            ? "stable-diffusion-xl-v1-base/lora" : "anima/lora"},
    };
    // (Prodigy's learned step size, for a run that goes on from this LoRA
    // with a new optimizer: see load_starting_point)
    if ((params.optimizer.name == "prodigy" || params.optimizer.name == "prodigy_schedulefree")
        && !state.scalars.empty()) {
        std::ostringstream d;
        d.precision(17);
        d << state.scalars[0];
        metadata["foxburrow_prodigy_d"] = d.str();
    }
    const auto directory = train_job_directory(job.id());
    const auto path = directory / file_name;
    own_file([&] {
        std::filesystem::create_directories(directory);
        safetensors_write(path, tensors, metadata);
    });
    {
        std::lock_guard lock(job.run()->mu);
        job.run()->files.push_back(path);
    }
    verify_export(job, path, state);
    return {path, tensors.size()};
}

void save_checkpoint(const TrainJob& job, const TrainState& state, const std::string& tag, int epoch) {
    try {
        std::filesystem::path path;
        std::size_t count = 0;
        {
            TrainFileWork timed(job.id(), StageKind::TRAIN_SAVE, tag + ".safetensors");
            std::tie(path, count) = write_trained_lora(job, state, tag + ".safetensors");
        }
        std::string sha256;
        {
            TrainFileWork timed(job.id(), StageKind::TRAIN_SAVE, "private/" + tag);
            sha256 = install_private_lora(path, job.train().ns);
        }
        if (sha256.empty()) return;   // no private LoRA directory here: nothing to offer
        TrainCheckpoint checkpoint;
        checkpoint.job_id = job.id();
        checkpoint.attempt_id = job.attempt_id();
        checkpoint.tag = tag;
        checkpoint.epoch = epoch;
        checkpoint.step = state.step;
        checkpoint.sha256 = sha256;
        checkpoint.bytes = static_cast<std::size_t>(std::filesystem::file_size(path));
        spdlog::info("[train] job={} {} (step {}) saved as private lora sha256={} ({} tensors)", job.id(), tag,
                     state.step, sha256, count);
        std::vector<TrainRun::Saved> saved;
        {
            std::lock_guard lock(job.run()->mu);
            job.run()->saved.push_back({tag, sha256, epoch, state.step, checkpoint.bytes});
            saved = job.run()->saved;
            // (the list is one of the attempt's files, released with its state)
            auto& files = job.run()->files;
            if (std::find(files.begin(), files.end(), train_saved_path(job.id())) == files.end())
                files.push_back(train_saved_path(job.id()));
        }
        // The list is kept beside the run's state too: a run that is
        // continued from that state after this burrow was restarted says
        // again what it had saved, to a bot that may not have heard of the
        // last of it (the LoRA written as the burrow was going down).
        try { write_train_saved(job.id(), saved); }
        catch (const std::exception& error) {
            spdlog::warn("[train] job={} could not keep the list of its saved LoRAs: {}", job.id(), error.what());
        }
        publish_train_checkpoint(checkpoint);
        return;
    } catch (const std::exception& error) {
        spdlog::error("[train] job={} could not save {}: {}", job.id(), tag, error.what());
    }
    // A paused run's last word is said even when there is nothing to show
    // for it: the frame with no hash tells whoever asked that the run has
    // stopped and left no LoRA of that moment.
    if (tag == "paused") {
        TrainCheckpoint checkpoint;
        checkpoint.job_id = job.id();
        checkpoint.attempt_id = job.attempt_id();
        checkpoint.tag = tag;
        checkpoint.epoch = epoch;
        checkpoint.step = state.step;
        publish_train_checkpoint(checkpoint);
    }
}

class TrainExportStage final : public Stage {
public:
    TrainExportStage(JobId job, SchedulingClass scheduling, ModelRef model,
                     const std::vector<OutputRef>& after)
        : Stage(std::move(job), StageOp{model.family, StageStep::TrainExport},
                scheduling, model) {
        declare_after(after);
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override { return {host_plan("train-export")}; }

    void run(Lane&, StageBus&) override {
        const auto job = train_job_for(*this);
        TrainState state;
        std::shared_ptr<TrainSaver> saver;
        {
            std::lock_guard lock(job->run()->mu);
            state = job->run()->state;
            saver = job->run()->saver;
        }
        // (the epochs' LoRAs that are still being written are finished and
        // announced before the result is: the job is not over before them)
        if (saver) saver->drain();
        if (state.step != static_cast<std::int64_t>(job->run()->dataset->steps.size()))
            throw std::logic_error("training export preceded the final optimizer step");
        TrainFileWork timed(job->id(), StageKind::TRAIN_EXPORT, "result.safetensors");
        const auto [path, count] = write_trained_lora(*job, state, "result.safetensors");
        std::ifstream in(path, std::ios::binary);
        JobResult result;
        result.content_type = "application/octet-stream";
        result.bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (result.bytes.empty()) throw std::runtime_error("training export produced an empty file");
        spdlog::info("[train] job={} exported {} tensors bytes={} path={}", job->id(), count,
                     result.bytes.size(), path.string());
        // The result is usable on this burrow as <lora:sha256=HEX:w> from here
        // on. Not being able to install it does not lose the training: the
        // file still goes back to whoever asked for it.
        try {
            const auto sha256 = install_private_lora(path, job->train().ns);
            if (!sha256.empty())
                spdlog::info("[train] job={} installed as private lora sha256={}", job->id(), sha256);
        } catch (const std::exception& error) {
            spdlog::error("[train] job={} could not install its result as a private lora: {}",
                          job->id(), error.what());
        }
        set_job_result(std::move(result));
    }
};

}  // namespace

namespace {
thread_local bool replaying_ahead = false;
}
void set_ahead_plan_replay(bool ahead) { replaying_ahead = ahead; }
bool ahead_plan_replay() { return replaying_ahead; }

std::vector<StageResourcePlan> training_plans_beside_tagger(const Stage& stage, const Gpu& card,
                                                            std::vector<StageResourcePlan> plans) {
    return leave_tagger_room(*train_job_for(stage), card, std::move(plans));
}

std::vector<std::shared_ptr<Stage>> TrainJob::decompose(const StageDecomposerCtx& ctx) {
    const auto& dataset = *run_->dataset;
    const auto label = train_.model;
    const auto scheduling = sched_class();
    const bool anima = family() == ModelFamily::Anima;
    if (!anima && family() != ModelFamily::SDXL)
        throw std::runtime_error("training for this model family is not implemented");
    std::vector<std::shared_ptr<Stage>> stages;
    const auto ref = [&](ModelSubkind kind) { return ModelRef{family(), kind, label}; };
    // Anima stages share the generation host description and each GPU stage
    // is preceded by its own host-storage preparation, as in generation.
    const auto anima_identity = anima
        ? std::make_shared<PreparedGenerateModel>(ref(ModelSubkind::Unknown)) : nullptr;
    const auto identify = [&](const std::shared_ptr<Stage>& stage) {
        if (anima) stage->set_model_identity(anima_identity);
        else stage->set_model_identity(params().prepared_sdxl);
    };
    const auto push_host = [&](std::shared_ptr<Stage> stage) {
        identify(stage);
        stages.push_back(std::move(stage));
        return static_cast<int>(stages.size()) - 1;
    };
    const auto push_gpu = [&](std::shared_ptr<Stage> stage) {
        identify(stage);
        if (anima) {
            const int preparation = static_cast<int>(stages.size());
            stages.push_back(make_generate_stage_storage_prep(stage, anima_identity));
            stage->require_preparation(OutputRef{preparation, 0});
        }
        stages.push_back(std::move(stage));
        return static_cast<int>(stages.size()) - 1;
    };
    const auto denoiser = anima ? ModelSubkind::AnimaDit : ModelSubkind::SdxlUnet;
    const auto vae = anima ? ModelSubkind::AnimaVae : ModelSubkind::SdxlVae;
    const bool text_encoders = train::trains_text_encoders(train_);

    // Stage 0 is the base model's host preparation (the storage preparations
    // above order after index 0).
    const int load = anima
        ? push_host(make_generate_host_prep_stage(ctx.job_id, scheduling, ref(ModelSubkind::Unknown), anima_identity))
        : push_host(make_sdxl_load_prep_stage(ctx.job_id, scheduling, ref(ModelSubkind::SdxlUnet)));
    const int prep = push_host(std::make_shared<TrainPrepStage>(ctx.job_id, scheduling, ref(denoiser),
                                                                OutputRef{load, 0}));
    std::vector<OutputRef> caches;
    const OutputRef pixels_ready{prep, 0};
    for (std::size_t bucket = 0; bucket < dataset.buckets.size(); ++bucket) {
        const auto& shape = dataset.buckets[bucket];
        caches.push_back({anima
            ? push_gpu(std::make_shared<AnimaTrainCacheLatentsStage>(ctx.job_id, scheduling, ref(vae),
                pixels_ready, static_cast<int>(bucket), shape.width, shape.height))
            : push_gpu(std::make_shared<SdxlTrainCacheLatentsStage>(ctx.job_id, scheduling, ref(vae),
                pixels_ready, static_cast<int>(bucket), shape.width, shape.height)), 0});
    }
    if (anima && text_encoders) {
        // (With the text encoder in the step there is nothing to cache: the
        // preparation made every prompt's token rows, and segments and
        // previews encode them.)
    } else if (anima) {
        const int text = push_gpu(std::make_shared<AnimaTrainCacheTextStage>(ctx.job_id, scheduling,
            ref(ModelSubkind::AnimaQwen3), OutputRef{prep, 0}));
        // (With the LLM adapter in the step the context is not cached:
        // segments and previews compute it from the text rows.)
        if (train::anima_text_in_step(train_)) caches.push_back({text, 0});
        else caches.push_back({push_gpu(std::make_shared<AnimaTrainCacheContextStage>(ctx.job_id, scheduling,
            ref(denoiser), OutputRef{text, 0})), 0});
    } else if (!text_encoders) {
        // (With the text encoders in the step there is nothing to cache:
        // segments and previews encode their own token rows.)
        caches.push_back({push_gpu(std::make_shared<SdxlTrainCacheTextStage>(ctx.job_id, scheduling,
            ref(ModelSubkind::SdxlClipL), OutputRef{prep, 0})), 0});
    }
    // A preview set: one denoise + one decode stage per sample prompt. Returns
    // the denoise stages (what the next segment waits for, so a preview shows
    // the state it is named after) and appends the decodes to `finals`.
    std::vector<OutputRef> finals;
    const auto preview_set = [&](const std::vector<OutputRef>& after, const std::string& tag, bool baseline) {
        std::vector<OutputRef> denoises;
        for (std::size_t index = 0; index < train_.samples.size(); ++index) {
            const int sample = static_cast<int>(index);
            const int denoise = anima
                ? push_gpu(std::make_shared<AnimaTrainSampleStage>(ctx.job_id, scheduling, ref(denoiser),
                    after, sample, baseline, text_encoders))
                : push_gpu(std::make_shared<SdxlTrainSampleStage>(ctx.job_id, scheduling, ref(denoiser),
                    after, sample, baseline, text_encoders));
            denoises.push_back({denoise, 0});
            finals.push_back({anima
                ? push_gpu(std::make_shared<AnimaTrainSampleDecodeStage>(ctx.job_id, scheduling, ref(vae),
                    OutputRef{denoise, 0}, sample, tag))
                : push_gpu(std::make_shared<SdxlTrainSampleDecodeStage>(ctx.job_id, scheduling, ref(vae),
                    OutputRef{denoise, 0}, sample, tag)), 0});
        }
        return denoises;
    };
    // The loss on the held-out images, measured wherever a preview set is
    // due: one stage, which the next segment waits for like a preview.
    const bool validates = !dataset.validation.empty();
    const auto validation = [&](const std::vector<OutputRef>& after, const std::string& tag, bool baseline) {
        return OutputRef{anima
            ? push_gpu(std::make_shared<AnimaTrainValidateStage>(ctx.job_id, scheduling, ref(denoiser),
                after, tag, baseline, text_encoders))
            : push_gpu(std::make_shared<SdxlTrainValidateStage>(ctx.job_id, scheduling, ref(denoiser),
                after, tag, baseline, text_encoders)), 0};
    };
    const bool watched = !train_.samples.empty() || validates;
    const int total = static_cast<int>(dataset.steps.size());
    // A resumed run starts at its committed step: the baseline and the epoch
    // previews before it were rendered by the run that committed it.
    const int first = static_cast<int>(resume_step_);
    std::vector<OutputRef> ready = caches;
    if (first == 0 && train_.sample_baseline && !train_.samples.empty()) {
        const auto baseline = preview_set(caches, "base", true);
        ready.insert(ready.end(), baseline.begin(), baseline.end());
    }
    if (first == 0 && validates) ready.push_back(validation(caches, "base", true));
    int next_preview_epoch = train_.sample_every_epochs;
    if (train_.sample_every_epochs > 0 && dataset.steps_per_epoch > 0)
        while (next_preview_epoch <= first / dataset.steps_per_epoch)
            next_preview_epoch += train_.sample_every_epochs;
    if (first == total && watched) {
        // Every step was already committed: only the final previews and
        // measurement remain.
        const auto after = ready;
        if (!train_.samples.empty()) {
            const auto previews = preview_set(after, "final", false);
            ready.insert(ready.end(), previews.begin(), previews.end());
        }
        if (validates) ready.push_back(validation(after, "final", false));
    }
    // A segment ends where a preview is due (the last step of a preview
    // epoch) and at the last step; the steps between two such points are cut
    // into equal segments of at most segment_steps_.
    const int preview_span = watched && train_.sample_every_epochs > 0
        && dataset.steps_per_epoch > 0 ? train_.sample_every_epochs * dataset.steps_per_epoch : 0;
    for (int begin = first, end = first; begin < total; begin = end) {
        const int stop = preview_span > 0 ? std::min(total, (begin / preview_span + 1) * preview_span) : total;
        const int pieces = (stop - begin + segment_steps_ - 1) / segment_steps_;
        end = begin + (stop - begin + pieces - 1) / pieces;
        const int segment = anima
            ? push_gpu(std::make_shared<AnimaTrainSegmentStage>(ctx.job_id, scheduling, ref(denoiser),
                ready, begin, end, text_encoders))
            : push_gpu(std::make_shared<SdxlTrainSegmentStage>(ctx.job_id, scheduling, ref(denoiser),
                ready, begin, end, text_encoders));
        ready = {OutputRef{segment, 0}};
        // Preview after the segment that completes a preview epoch, and after the last step.
        const int epochs_done = dataset.steps_per_epoch > 0 ? end / dataset.steps_per_epoch : 0;
        const bool last = end == total;
        const bool epoch_preview = train_.sample_every_epochs > 0 && epochs_done >= next_preview_epoch;
        if (watched && (last || epoch_preview)) {
            const auto tag = last ? std::string("final") : "epoch" + std::to_string(epochs_done);
            const auto after = ready;
            if (!train_.samples.empty()) {
                const auto previews = preview_set(after, tag, false);
                ready.insert(ready.end(), previews.begin(), previews.end());
            }
            if (validates) ready.push_back(validation(after, tag, false));
            while (train_.sample_every_epochs > 0 && next_preview_epoch <= epochs_done)
                next_preview_epoch += train_.sample_every_epochs;
            // (The LoRA those previews show is saved by the segment itself,
            // as every epoch's is: see run_training_steps.)
        }
    }
    finals.insert(finals.end(), ready.begin(), ready.end());
    push_host(std::make_shared<TrainExportStage>(ctx.job_id, scheduling, ref(denoiser), finals));
    return stages;
}

}  // namespace foxburrow
