#include "foxburrow/job.hpp"
#include "foxburrow/owned_tasks.hpp"
#include <algorithm>
#include <barrier>
#include <cassert>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace spdlog {
namespace level { enum level_enum { info, warn }; }
template<class... T> void info(T&&...) {}
template<class... T> void log(T&&...) {}
}
namespace fmt { template<class... T> std::string format(T&&...) { return {}; } }
namespace foxburrow {
using StageId = std::string;
enum class StageState { Ready, Done, Failed, Cancelled };
class Stage {
public:
    StageState state() const { return state_; }
    void set_state(StageState value) { state_ = value; }
    void clear_input_cache() {}
private:
    StageState state_ = StageState::Ready;
};
struct StageBookkeeping { std::shared_ptr<Stage> stage; std::weak_ptr<Job> owner; };
class StageBus { public: void clear_stages(const std::vector<StageId>&) {} };
enum class ErrorClass { Unknown };
inline ErrorClass classify_error(const std::string&) { return ErrorClass::Unknown; }
struct JobSubmitted { JobId id; int kind; std::uint64_t attempt_id; };
struct DemandUpdated { ModelRef model; double amount; };
struct JobDone {
    JobId id;
    std::size_t bytes;
    double queue_ms = -1, exec_ms = -1;
    std::uint64_t attempt_id = 0;
};
struct JobFailed { JobId id; std::string error; ErrorClass cls; std::uint64_t attempt_id; };
struct ResultReleased { JobId id; std::uint64_t attempt_id; };
class EventBus {
public:
    void unsubscribe(std::uint64_t) {}
    void flush() {}
    std::vector<std::uint64_t> done, failed, submitted, released;
    template<class T> void publish(const T& ev) {
        if constexpr (std::is_same_v<T, JobDone>) done.push_back(ev.attempt_id);
        if constexpr (std::is_same_v<T, JobFailed>) failed.push_back(ev.attempt_id);
        if constexpr (std::is_same_v<T, JobSubmitted>) submitted.push_back(ev.attempt_id);
        if constexpr (std::is_same_v<T, ResultReleased>) released.push_back(ev.attempt_id);
    }
};
enum class TrafficKind { Generate, Upscale, Tag, Caption, Bgremove };
struct TrafficStats { void on_complete(TrafficKind, const std::string&, int, double) {} };
inline TrafficStats& global_traffic_stats() { static TrafficStats stats; return stats; }
inline const char* rtt_family_name(const Job&) { return "probe"; }
inline double rtt_budget_ms(const Job&) { return 0; }
class WorkQueue {
public:
    void submit(std::shared_ptr<Job> job);
    std::shared_ptr<Job> get_job_for_stage(const StageId& id) const;
    void on_stage_job_complete(const StageId& id, JobResult result);
    void on_job_complete(const Job& expected_attempt, JobResult result);
    void on_job_failed(const Job& expected_attempt, std::string error);
    bool release_result(const JobId& id, std::uint64_t expected_revision);
    mutable std::mutex mu_;
    EventBus* bus_ = nullptr;
    StageBus* stage_bus_ = nullptr;
    std::unordered_map<JobId, std::shared_ptr<Job>> jobs_;
    std::unordered_map<JobId, std::vector<StageId>> stages_by_job_;
    std::unordered_map<StageId, StageBookkeeping> stages_;
};

struct ProbeLoaderGate {
    int permits() const { return 2; }
    int inflight() const { return 0; }
};
inline ProbeLoaderGate& model_loader_gate() { static ProbeLoaderGate gate; return gate; }
class SchedulerDriver {
public:
    ~SchedulerDriver() { stop(); }
    void stop();
    bool try_begin_warm(bool job_origin);
    void end_warm();
    void wake();
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false}, wake_pending_{false}, prep_pending_{false};
    std::thread thread_;
    EventBus events_;
    std::uint64_t sub_job_submitted_ = 0, sub_stage_ready_ = 0, sub_gpu_ready_ = 0, sub_gpu_online_ = 0;
    OwnedTasks prep_tasks_;
    std::atomic<std::size_t> warm_in_flight_{0}, load_in_flight_{0};
    std::size_t load_lane_limit_ = 2;
    std::vector<int> runners_;
};
