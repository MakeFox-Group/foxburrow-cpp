#include "foxburrow/plan_operator.hpp"

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_trace.hpp"

#include <list>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow::plan {

namespace {

constexpr std::size_t kEntriesPerKind = 4096;

struct CacheKey {
    int cuda = -1;
    std::vector<std::int64_t> geometry, flags;
    bool operator==(const CacheKey&) const = default;
};
struct CacheKeyHash {
    std::size_t operator()(const CacheKey& k) const noexcept {
        std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(k.cuda);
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
    // LRU: most recent at the front.
    std::list<std::pair<CacheKey, std::shared_ptr<const PreparedUse>>> order;
    std::unordered_map<CacheKey, decltype(order)::iterator, CacheKeyHash> index;
};

std::mutex registry_mutex;
std::unordered_map<std::string, std::unique_ptr<Kind>>& registry() {
    static std::unordered_map<std::string, std::unique_ptr<Kind>> kinds;
    return kinds;
}

}  // namespace

void register_operator_kind(const std::string& kind, UsePreparer preparer) {
    std::lock_guard lock(registry_mutex);
    auto& slot = registry()[kind];
    if (slot) throw std::logic_error("plan: operator kind " + kind + " registered twice");
    slot = std::make_unique<Kind>();
    slot->preparer = std::move(preparer);
}

bool operator_kind_registered(const std::string& kind) {
    std::lock_guard lock(registry_mutex);
    return registry().count(kind) != 0;
}

std::shared_ptr<const PreparedUse> prepare_use(const std::string& kind, int cuda_index,
                                               std::span<const std::int64_t> geometry,
                                               std::span<const std::int64_t> flags) {
    CacheKey key{cuda_index, {geometry.begin(), geometry.end()}, {flags.begin(), flags.end()}};
    UsePreparer preparer;
    {
        std::lock_guard lock(registry_mutex);
        const auto it = registry().find(kind);
        if (it == registry().end()) throw std::logic_error("plan: operator kind " + kind + " is not registered");
        auto& k = *it->second;
        if (const auto hit = k.index.find(key); hit != k.index.end()) {
            k.order.splice(k.order.begin(), k.order, hit->second);
            return hit->second->second;
        }
        preparer = k.preparer;
    }
    // (prepared outside the lock: preparing a convolution queries cuDNN; two threads preparing one geometry
    // at once both prepare, and the operators' own caches share the result)
    auto prepared = std::make_shared<const PreparedUse>(preparer(cuda_index, geometry, flags));
    std::lock_guard lock(registry_mutex);
    auto& k = *registry().at(kind);
    if (const auto hit = k.index.find(key); hit != k.index.end()) return hit->second->second;
    k.order.emplace_front(key, prepared);
    k.index.emplace(std::move(key), k.order.begin());
    if (k.order.size() > kEntriesPerKind) {
        k.index.erase(k.order.back().first);
        k.order.pop_back();
    }
    return prepared;
}

std::size_t operator_cache_entries() {
    std::lock_guard lock(registry_mutex);
    std::size_t n = 0;
    for (const auto& [name, kind] : registry()) n += kind->order.size();
    return n;
}

OperatorUseScope::OperatorUseScope(const std::string& kind, const Shape& geometry, std::vector<std::int64_t> flags) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("plan: a library operator planned outside MetaOperatorPlanningScope");
    auto* trace = PlanTrace::active();
    const auto values = traced_values(geometry);
    {
        MetaAllocationTracePause descriptors;   // (descriptor queries allocate no plan storage)
        prepared_ = prepare_use(kind, scope->cuda_index(), values, flags);
    }
    if (trace) {
        use_ = trace->begin_use(kind, geometry, std::move(flags), &scope->plan());
        recorded_ = true;
        trace->note_use_totals(use_, prepared_->invocations, prepared_->compute_operations, prepared_->choice);
    }
    try {
        auto& plan = scope->plan();
        if (prepared_->attach) prepared_->attach(plan);
        plan.operator_invocations += prepared_->invocations;
        plan.compute_operations += prepared_->compute_operations;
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
