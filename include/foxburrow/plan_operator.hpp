#pragma once

// Library operator uses and the operator cache (design-unified-plan-system-2026-12-16.md §5.3, §5.5).
//
// A library operator (convolution, attention, Sage, NVFP4, FP8, the reductions) plans through ONE path,
// trace_use(): the operator kind, its geometry as Dims and its flags. The registered preparer for the kind
// turns plain geometry into a prepared operator (descriptors, the chosen kernel, its workspace sizes); the
// same preparer serves the trace and the template's evaluation, through a process-wide strong LRU (4,096
// entries per kind) in front of the operators' own weak caches, so a prepared operator outlives the plans
// that used it. A prepared operator holds host memory only: its workspace is a size, allocated at execution.

#include "foxburrow/plan_dim.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace foxburrow::plan {

struct PreparedUse {
    std::vector<std::size_t> workspaces;       // bytes as the operator asks them (aligned by the caller)
    double compute_operations = 0.0;           // one execution's
    std::uint64_t invocations = 1;             // kernel launches one execution counts
    // Which kernel the operator chose for this geometry, as a number that changes whenever what it
    // allocates or how its output is laid out changes (0 for an operator with one way to run).
    std::int64_t choice = 0;
    // The library workspace one execution must have funded, when more than its workspaces' aligned sum
    // (managed_flash_attention_lse funds the native operator's whole storage); 0: the sum.
    std::size_t funding = 0;
    // true: the workspaces are not all held at once (a reduction frees each sub-iterator's buffers before the
    // next), and `funding` is what one execution holds at its fullest: it replaces their sum.
    bool funding_is_peak = false;
    // Adds the prepared operator to a plan (once: a plan lists each prepared operator one time).
    std::function<void(StageResourcePlan&)> attach;
    // The prepared operator itself (ConvolutionPlan, AttentionPlan, ...), for the caller that executes on
    // Meta through it.
    std::shared_ptr<const void> handle;
};

using UsePreparer = std::function<PreparedUse(int cuda_index, std::span<const std::int64_t> geometry,
                                              std::span<const std::int64_t> flags)>;

// The calling thread's state a preparation depends on besides geometry and flags (convolution: whether a
// cuDNN measuring scope is open), made part of the cache key so one state's result never serves another.
using UseContext = std::function<std::int64_t()>;

// Registered once per kind at startup (install_* functions of each operator).
void register_operator_kind(const std::string& kind, UsePreparer preparer, UseContext context = {});
bool operator_kind_registered(const std::string& kind);
// A registered kind's preparer replaced (its prepared uses forgotten), the one it had returned: a host tool's
// stand-in for a library operator it cannot prepare out of the daemon (no managed arena on the card), put back
// by the same call after. Throws for a kind not registered.
UsePreparer replace_operator_preparer(const std::string& kind, UsePreparer preparer);

// The cache: the prepared operator for (kind, card, geometry, flags).
std::shared_ptr<const PreparedUse> prepare_use(const std::string& kind, int cuda_index,
                                               std::span<const std::int64_t> geometry,
                                               std::span<const std::int64_t> flags);

// A library operator planning on Meta, under MetaOperatorPlanningScope: records the use in the recording
// PlanTrace (if any), prepares the operator, attaches it to the scope's plan, makes its workspaces through
// the scope (so the trace counts them as the use's), and adds its invocations and compute to the plan.
// Returns the prepared use and its workspace tensors (keep them alive for the workspace's real scope).
// The general form: the use stays open while the operator's own Meta execution runs, so the workspaces it
// makes through MetaOperatorPlanningScope (in the native order, between its outputs) are the use's. The
// preparer must report exactly those workspaces. Totals and the plan attachment happen at construction.
class OperatorUseScope {
public:
    OperatorUseScope(const std::string& kind, const Shape& geometry, std::vector<std::int64_t> flags);
    ~OperatorUseScope();
    OperatorUseScope(const OperatorUseScope&) = delete;
    OperatorUseScope& operator=(const OperatorUseScope&) = delete;
    const PreparedUse& prepared() const noexcept { return *prepared_; }
    const std::shared_ptr<const PreparedUse>& shared() const noexcept { return prepared_; }
private:
    std::shared_ptr<const PreparedUse> prepared_;
    std::uint32_t use_ = 0;
    bool recorded_ = false;
};

// While one is open on this thread, the operator uses made are work done once a stage, not once a forward
// (StageResourcePlan::once_compute_operations): an exact trace counts them there, a template's use sites are
// marked and evaluate there. Nested scopes are one.
class OnceWorkScope {
public:
    OnceWorkScope();
    ~OnceWorkScope();
    OnceWorkScope(const OnceWorkScope&) = delete;
    OnceWorkScope& operator=(const OnceWorkScope&) = delete;
    static bool active() noexcept;
};

struct TracedUse {
    std::shared_ptr<const PreparedUse> prepared;
    std::vector<at::Tensor> workspaces;
};
TracedUse trace_use(const std::string& kind, const Shape& geometry, std::vector<std::int64_t> flags);

// The operator uses a template evaluation prepared, for its log line.
std::size_t operator_cache_entries();
// The time this thread has spent preparing operators (prepare_use's misses: a new geometry's library queries,
// which execution would need anyway and which are cached per geometry), in ms since the thread began: the plan
// cache reports it apart from the evaluation it interrupts (GET /api/v1/plan, design §12 Q-F).
double operator_preparation_ms() noexcept;

}  // namespace foxburrow::plan
