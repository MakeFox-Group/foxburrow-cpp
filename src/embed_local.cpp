#include "foxburrow/embed_local.hpp"
#include "foxburrow/failure.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/embedder_kind.hpp"
#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/model_registry.hpp"   // default_unit_name
#include "foxburrow/progress.hpp"
#include "foxburrow/work_queue.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>

namespace foxburrow {

std::shared_ptr<EmbedJob> submit_local_embed(EncodedImageBytes image) {
    auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher || !dispatcher->capability_enabled_anywhere(kCapEmbed))
        throw NoEncoder("this burrow has no card that can encode images");
    // (the kind's one empty-name rule: the tower a request naming none is given)
    const auto tower = default_unit_name(ModelKind::VisionEmbedder);
    if (tower.empty()) throw NoEncoder("this burrow has no vision encoder installed");
    static std::atomic<std::uint64_t> next{1};
    auto job = std::make_shared<EmbedJob>(
        "llm-embed-" + std::to_string(next.fetch_add(1, std::memory_order_relaxed)),
        ModelRef{ModelFamily::Unknown, ModelSubkind::Gemma4Vision, tower},
        std::move(image), gemma4::kMaxSoftTokens, /*exclusive=*/true);
    // A conversation is waiting on it: forced from the first pass.
    job->set_urgency_budget_ms(1.0);
    {
        auto admission = WorkQueue::instance().acquire_admission();
        WorkQueue::instance().submit(job);
    }
    return job;
}

LocalEmbedding await_local_embed(const std::shared_ptr<EmbedJob>& job,
                                 std::chrono::steady_clock::time_point deadline) {
    const auto state = job->wait_terminal(deadline);
    if (state == JobState::Failed) {
        const auto terminal = job->terminal_snapshot();
        // A decode failure is the client's image, not the burrow (the preparation stage's RequestInvalid);
        // said from its own words on, without the stage's prefix.
        if (terminal.reason == ErrorReason::RequestInvalid) {
            const auto at = terminal.error.find(kInvalidImage);
            throw std::invalid_argument(at == std::string::npos ? terminal.error : terminal.error.substr(at));
        }
        throw JobFailure(terminal.reason, "image encoding failed: " + terminal.error);
    }
    if (state == JobState::Cancelled) throw JobFailure(ErrorReason::Cancelled, "image encoding was cancelled");
    if (state != JobState::Done) {
        WorkQueue::instance().cancel(*job);
        throw std::runtime_error("image encoding did not finish in time");
    }
    const auto result = job->result();
    job->release_result(result.revision);
    LocalEmbedding out;
    std::int64_t rows = 0, cols = 0;
    try {
        out.meta = nlohmann::json::parse(result.meta);
        const auto& shape = out.meta.at("shape");
        rows = shape.at(0).get<std::int64_t>();
        cols = shape.at(1).get<std::int64_t>();
    } catch (const nlohmann::json::exception& e) {
        throw std::logic_error(std::string("image encoding came back without a readable description: ") + e.what());
    }
    if (cols != gemma4::kVisionWidth || out.meta.value("dtype", "") != "bf16"
        || static_cast<std::int64_t>(result.bytes.size()) != rows * cols * 2)
        throw std::runtime_error("image encoding has an unexpected shape");
    out.tokens = torch::empty({rows, cols}, torch::kBFloat16);
    std::memcpy(out.tokens.data_ptr(), result.bytes.data(), result.bytes.size());
    return out;
}

void discard_local_embed(const std::shared_ptr<EmbedJob>& job) {
    if (!job) return;
    const auto state = job->state();
    if (state == JobState::Done) {
        job->release_result(job->result_meta().revision);
    } else if (state != JobState::Failed && state != JobState::Cancelled) {
        WorkQueue::instance().cancel(*job);
    }
}

}  // namespace foxburrow
