#pragma once

#include "foxburrow/plan_trace.hpp"   // PlanTracePause: a measured load is never a stage program's

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace at { class Tensor; }

namespace foxburrow {
struct MetaAllocationTraceState;

// THE STRUCTURE OF A PLAN'S TRACES (owner, 2026-12-16: measure how many code
// paths each op's plan takes across job shapes). One record per trace made
// while a PlanStructureScope is open on the thread:
//   sequence     -- the order of every operator, allocation and free (which
//                   allocation each free releases), with no sizes in it: two
//                   shapes that run the same code in the same order share it;
//   operator_set -- the set of operator triples (three in a row) the trace
//                   ran, in no order and counted once: two shapes that differ
//                   only in how many times a loop went round share it.
struct PlanStructureRecord {
    std::size_t allocations = 0, frees = 0, operators = 0;
    std::uint64_t sequence = 0, operator_set = 0;
};
class PlanStructureScope {
public:
    PlanStructureScope();
    // On a thread that carries the asking thread's LibTorch state (plan::plan_each: at::ThreadLocalState, the
    // asker's operator observer in it): no second observer, which would count every operator twice, and no
    // whole-trace file.
    struct Carried {};
    explicit PlanStructureScope(Carried);
    ~PlanStructureScope();
    PlanStructureScope(const PlanStructureScope&) = delete;
    PlanStructureScope& operator=(const PlanStructureScope&) = delete;
    bool empty() const noexcept { return records_.empty(); }
    // A plan-pool thread's traces for one of the asking thread's requests (plan::plan_each): taken out of its
    // scope there, and added after the asker's own here (the pool threads' in request order).
    std::vector<PlanStructureRecord> release() noexcept { return std::exchange(records_, {}); }
    void adopt(std::vector<PlanStructureRecord> records);
    // This thread's scope, if any.
    static PlanStructureScope* current() noexcept;
    // [plan-structure]: one line for a build that traced anything (a plan
    // served from a cache traces nothing, and logs nothing): the job, the
    // inputs' shapes, and every trace's structure.
    void log(const std::string& stage, const std::string& op, int cuda, const std::string& job, bool ahead,
             double elapsed_ms, const std::vector<at::Tensor>& inputs) const;
    // (a trace not made on the Meta allocator: ResourceLiveness)
    static void record(const PlanStructureRecord& record);
    // [scheduler] plan_trace_dir: where every build's whole trace is written
    // (empty: nowhere). Set once at startup, before any plan is built.
    static void set_trace_directory(const std::string& directory);
    // The whole-trace file, when it is being written. One line an event:
    //   T <n>          the build's n-th trace begins      E peak pool   a trace ends
    //   g<t>.<n>       the n-th allocation of the build's earlier trace t is freed
    //   <id>           an operator begins; D <id> <text> defines the id at its
    //                  first use: name|inputs, a tensor as 4x128x128:2 (sizes
    //                  : bytes an element), an integer as i7, a list as [..]
    //   x<id>          it ends; the id's text is its outputs
    //   a<asked>/<charged>   an allocation (bytes asked, bytes charged after a pooled slot)
    //   f<n>           the trace's n-th allocation freed
    //   r<asked>/<charged>;<shape>:<bytes an element>   a ResourceLiveness tensor; q<n> its free
    static bool tracing() noexcept;
    static void event(const std::string& text);            // interned: an operator's begin or end
    static void ended(const std::string& outputs);         // the innermost operator ends: x<id of outputs>
    // A library operator's workspace (MetaOperatorPlanningScope::workspace): its allocation written inside an
    // operator record "fb::workspace|i<bytes>", so the tools tell it from a formula buffer of the same shape.
    class Workspace {
    public:
        explicit Workspace(std::size_t bytes);
        ~Workspace();
        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;
    private:
        std::size_t bytes_;
        bool open_;
    };
    static void raw(const std::string& token);             // written as it is
    static void begun(const void*& build, std::size_t& ordinal);   // a trace begins: T <ordinal>
    static void freed(const void* build, std::size_t ordinal, bool open, std::size_t index);
private:
    friend class MetaAllocationTraceScope;
    PlanStructureScope* previous_;
    std::vector<PlanStructureRecord> records_;
    std::uint64_t observer_ = 0;
    bool observing_ = false;
    std::size_t begun_ = 0;
    struct Trace;
    std::unique_ptr<Trace> trace_;
};
std::uint64_t plan_structure_mix(std::uint64_t state, std::uint64_t value) noexcept;

// Traces storage ownership while executing the real tensor expressions on Meta.
// Alignment describes the target allocator's physical size classes; host traces
// use one byte, CUDA traces use the managed device tensor alignment.
class MetaAllocationTraceScope {
public:
    explicit MetaAllocationTraceScope(std::size_t alignment = 1, bool graph_pool = false);
    ~MetaAllocationTraceScope();
    MetaAllocationTraceScope(const MetaAllocationTraceScope&) = delete;
    MetaAllocationTraceScope& operator=(const MetaAllocationTraceScope&) = delete;
    std::size_t live_bytes() const noexcept;
    std::size_t peak_bytes() const noexcept;
    std::size_t allocation_count() const noexcept;
    std::size_t allocated_bytes() const noexcept;
    std::size_t graph_pool_bytes() const noexcept;
    // A number no other scope of this process has: the scope's body in a PlanTrace (plan_trace.hpp).
    std::uint64_t serial() const noexcept;
    // The next such number (every simulation a PlanTrace counts as a body takes one: this scope, a
    // ResourceLiveness).
    static std::uint64_t new_serial() noexcept;
    std::size_t alignment() const noexcept;
    bool graph_pool() const noexcept;
private:
    std::shared_ptr<MetaAllocationTraceState> previous_, state_;
};
// A component's load measured on Meta in its own simulation (its own MetaAllocationTraceScope) with the plan trace
// paused (never a stage program's sites, nor operators in its PlanTrace -- a MetaOperatorPlanningScope the caller
// holds still prices any library operator the load calls), at the device tensor alignment: what it keeps (`live`: its
// resident weights), its peak, and the bytes it allocated. `transient()` is its scratch past what it keeps -- a
// dtype conversion's temporary, a packing copy, an adapter's reconstruction -- which a load inside a stage holds in
// the stage's pool beside its program: every family declares it as transient_load_bytes (E35). Peak minus the
// final live bytes: exact where the scratch peaks with every kept tensor bound (a conversion after the restore, a
// load whose weights are paused out of the trace -- H3's), an under-bound otherwise; a plain restore
// (restore_module_from_host) makes none -- it binds and copies in place.
struct MetaLoadMeasure {
    std::size_t live = 0, peak = 0, allocated = 0;
    std::size_t transient() const noexcept { return peak > live ? peak - live : 0; }
};
template <class Load>
MetaLoadMeasure measure_meta_load(Load&& load) {
    const plan::PlanTracePause untraced;
    MetaAllocationTraceScope scope(512);
    std::forward<Load>(load)();
    return {scope.live_bytes(), scope.peak_bytes(), scope.allocated_bytes()};
}
// Descriptor-only library queries allocate Meta descriptors, not GPU storage.
class MetaAllocationTracePause {
public:
    MetaAllocationTracePause();
    ~MetaAllocationTracePause();
    MetaAllocationTracePause(const MetaAllocationTracePause&) = delete;
    MetaAllocationTracePause& operator=(const MetaAllocationTracePause&) = delete;
private:
    std::shared_ptr<MetaAllocationTraceState> previous_;
};
}
