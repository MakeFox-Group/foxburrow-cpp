#include "foxburrow/plan_operator.hpp"

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_trace.hpp"

#include "foxburrow/lru_map.hpp"

#include <boost/container/small_vector.hpp>

#include <chrono>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow::plan {

namespace {

constexpr std::size_t kEntriesPerKind = 4096;

// (geometry and flags kept inline: a template evaluation looks up every library use it replays, hundreds in a
//  UNet, and two heap allocations a lookup were a share of its time, glucose 12-17)
struct CacheKey {
    int cuda = -1;
    std::int64_t context = 0;
    boost::container::small_vector<std::int64_t, 16> geometry;
    boost::container::small_vector<std::int64_t, 8> flags;
    bool operator==(const CacheKey&) const = default;
};
struct CacheKeyHash {
    std::size_t operator()(const CacheKey& k) const noexcept {
        std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(k.cuda)
                        ^ (static_cast<std::uint64_t>(k.context) << 32);
        const auto mix = [&](std::int64_t v) {
            h ^= static_cast<std::uint64_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        for (const auto v : k.geometry) mix(v);
        mix(-1);
        for (const auto v : k.flags) mix(v);
        return static_cast<std::size_t>(h);
    }
};

struct Kind {
    UsePreparer preparer;
    std::uint64_t generation = 0;   // (counts preparer replacements: a preparation made by a replaced one is not kept)
    UseContext context;
    LruMap<CacheKey, std::shared_ptr<const PreparedUse>, CacheKeyHash> prepared{kEntriesPerKind};
};

std::mutex registry_mutex;
std::unordered_map<std::string, std::unique_ptr<Kind>>& registry() {
    static std::unordered_map<std::string, std::unique_ptr<Kind>> kinds;
    return kinds;
}

}  // namespace

void register_operator_kind(const std::string& kind, UsePreparer preparer, UseContext context) {
    std::lock_guard lock(registry_mutex);
    auto& slot = registry()[kind];
    if (slot) throw std::logic_error("plan: operator kind " + kind + " registered twice");
    slot = std::make_unique<Kind>();
    slot->preparer = std::move(preparer);
    slot->context = std::move(context);
}

UsePreparer replace_operator_preparer(const std::string& kind, UsePreparer preparer) {
    std::lock_guard lock(registry_mutex);
    const auto it = registry().find(kind);
    if (it == registry().end() || !it->second) throw std::logic_error("plan: operator kind " + kind + " not registered");
    auto& slot = *it->second;
    std::swap(slot.preparer, preparer);
    ++slot.generation;
    slot.prepared = decltype(slot.prepared){kEntriesPerKind};   // (no answer of the other preparer serves)
    return preparer;
}

bool operator_kind_registered(const std::string& kind) {
    std::lock_guard lock(registry_mutex);
    return registry().count(kind) != 0;
}

namespace {
thread_local double preparation_ms = 0;   // (operator_preparation_ms)
}

std::shared_ptr<const PreparedUse> prepare_use(const std::string& kind, int cuda_index,
                                               std::span<const std::int64_t> geometry,
                                               std::span<const std::int64_t> flags) {
    CacheKey key{cuda_index, 0, {geometry.begin(), geometry.end()}, {flags.begin(), flags.end()}};
    UsePreparer preparer;
    std::uint64_t generation = 0;
    {
        std::lock_guard lock(registry_mutex);
        const auto it = registry().find(kind);
        if (it == registry().end()) throw std::logic_error("plan: operator kind " + kind + " is not registered");
        auto& k = *it->second;
        if (k.context) key.context = k.context();
        if (const auto* hit = k.prepared.find(key)) return *hit;
        preparer = k.preparer;
        generation = k.generation;
    }
    // (prepared outside the lock: preparing a convolution queries cuDNN; two threads preparing one geometry
    // at once both prepare, and the operators' own caches share the result. The preparation's own Meta
    // tensors and operators are not the plan's: neither the allocator trace nor the recording PlanTrace
    // sees them.)
    std::shared_ptr<const PreparedUse> prepared;
    {
        MetaAllocationTracePause allocations;
        PlanTracePause operators;
        const auto started = std::chrono::steady_clock::now();
        struct Timed {   // (counted however the preparation ends)
            std::chrono::steady_clock::time_point started;
            ~Timed() {
                preparation_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                                      .count();
            }
        } timed{started};
        prepared = std::make_shared<const PreparedUse>(preparer(cuda_index, geometry, flags));
    }
    std::lock_guard lock(registry_mutex);
    auto& k = *registry().at(kind);
    if (k.generation != generation) return prepared;   // (its preparer was replaced meanwhile: served, not kept)
    if (const auto* hit = k.prepared.find(key)) return *hit;
    return k.prepared.put(key, std::move(prepared));
}

double operator_preparation_ms() noexcept { return preparation_ms; }

std::size_t operator_cache_entries() {
    std::lock_guard lock(registry_mutex);
    std::size_t n = 0;
    for (const auto& [name, kind] : registry()) n += kind->prepared.size();
    return n;
}

namespace {
thread_local int once_work_depth = 0;
}
OnceWorkScope::OnceWorkScope() { ++once_work_depth; }
OnceWorkScope::~OnceWorkScope() { --once_work_depth; }
bool OnceWorkScope::active() noexcept { return once_work_depth > 0; }

OperatorUseScope::OperatorUseScope(const std::string& kind, const Shape& geometry, std::vector<std::int64_t> flags) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("plan: a library operator planned outside MetaOperatorPlanningScope");
    auto* trace = PlanTrace::active();
    const auto values = traced_values(geometry);
    prepared_ = prepare_use(kind, scope->cuda_index(), values, flags);   // (paused inside: prepare_use)
    if (trace) {
        use_ = trace->begin_use(kind, geometry, std::move(flags), &scope->plan());
        recorded_ = true;
        trace->note_use_totals(use_, prepared_->invocations, prepared_->compute_operations, prepared_->choice,
                               prepared_->funding, prepared_->funding_is_peak, OnceWorkScope::active());
    }
    try {
        auto& plan = scope->plan();
        if (prepared_->attach) prepared_->attach(plan);
        plan.operator_invocations += prepared_->invocations;
        plan.compute_operations += prepared_->compute_operations;
        if (OnceWorkScope::active()) {
            plan.once_operator_invocations += prepared_->invocations;
            plan.once_compute_operations += prepared_->compute_operations;
        }
    } catch (...) {   // (the destructor does not run for a constructor that throws)
        if (recorded_) trace->end_use(use_);
        throw;
    }
}

OperatorUseScope::~OperatorUseScope() {
    if (!recorded_) return;
    if (auto* trace = PlanTrace::active()) trace->end_use(use_);
}

TracedUse trace_use(const std::string& kind, const Shape& geometry, std::vector<std::int64_t> flags) {
    OperatorUseScope use(kind, geometry, std::move(flags));
    TracedUse out;
    out.prepared = use.shared();
    out.workspaces = MetaOperatorPlanningScope::current()->workspaces(out.prepared->workspaces);
    return out;
}

}  // namespace foxburrow::plan
