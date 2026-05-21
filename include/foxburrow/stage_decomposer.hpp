// v2::StageDecomposer — the decompose() interface for composite Jobs.
//
// Per ARCHITECTURE.md §1.5 + COMPONENTS.md §C. One concrete StageDecomposer
// per ModelFamily (SDXL, ZImage, Flux2). GenerateJob::decompose looks
// up the matching pipeline via StageDecomposerRegistry::for_family and
// delegates.
//
// Step 1.C status: interface + registry. Concrete pipeline subclasses
// land alongside the Stage subclasses that build their DAGs.

#pragma once

#include "foxburrow/model_family.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage.hpp"

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class StageDecomposer;

// Per-job context passed to StageDecomposer::decompose. Today carries the
// job's ID + sched_class + the params; future expansion (per-burrow
// hints, etc.) lands here.
struct StageDecomposerCtx {
    JobId           job_id;
    SchedulingClass sched_class = SchedulingClass::Generate;
    // GenerateJob's full params; pipelines cast to GenerateJob &
    // access via job.params() when needed.
};

class StageDecomposer {
public:
    virtual ~StageDecomposer() = default;

    virtual ModelFamily family() const = 0;

    // Build the Stage DAG for `job` (must be a GenerateJob). Returns
    // the stages in dependency order (topological). The WorkQueue
    // admits them via admit_stage_dag.
    virtual std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx& ctx) = 0;
};

class StageDecomposerRegistry {
public:
    static StageDecomposerRegistry& instance();
    static void              reset_for_tests();

    void register_pipeline(std::shared_ptr<StageDecomposer> p);
    std::shared_ptr<StageDecomposer> for_family(ModelFamily f) const;

private:
    StageDecomposerRegistry() = default;
    mutable std::mutex mu_;
    std::unordered_map<ModelFamily, std::shared_ptr<StageDecomposer>> by_family_;
};

}  // namespace foxburrow
