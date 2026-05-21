// v2::Pipeline — the decompose() interface for composite Jobs.
//
// Per ARCHITECTURE.md §1.5 + COMPONENTS.md §C. One concrete Pipeline
// per ModelFamily (SDXL, ZImage, Flux2). GenerateJob::decompose looks
// up the matching pipeline via PipelineRegistry::for_family and
// delegates.
//
// Step 1.C status: interface + registry. Concrete pipeline subclasses
// land alongside the Stage subclasses that build their DAGs.

#pragma once

#include "foxburrow/model_family.hpp"
#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/stage.hpp"

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace foxburrow::v2 {

class Pipeline;

// Per-job context passed to Pipeline::decompose. Today carries the
// job's ID + sched_class + the params; future expansion (per-burrow
// hints, etc.) lands here.
struct PipelineCtx {
    JobId           job_id;
    SchedulingClass sched_class = SchedulingClass::Generate;
    // GenerateJob's full params; pipelines cast to GenerateJob &
    // access via job.params() when needed.
};

class Pipeline {
public:
    virtual ~Pipeline() = default;

    virtual ModelFamily family() const = 0;

    // Build the Stage DAG for `job` (must be a GenerateJob). Returns
    // the stages in dependency order (topological). The WorkQueue
    // admits them via admit_stage_dag.
    virtual std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const PipelineCtx& ctx) = 0;
};

class PipelineRegistry {
public:
    static PipelineRegistry& instance();
    static void              reset_for_tests();

    void register_pipeline(std::shared_ptr<Pipeline> p);
    std::shared_ptr<Pipeline> for_family(ModelFamily f) const;

private:
    PipelineRegistry() = default;
    mutable std::mutex mu_;
    std::unordered_map<ModelFamily, std::shared_ptr<Pipeline>> by_family_;
};

}  // namespace foxburrow::v2
