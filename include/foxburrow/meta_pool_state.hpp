#pragma once
#include <atomic>
#include <cstddef>
#include <set>
#include <string>
#include <vector>
namespace foxburrow {
// Diagnostic ([training] pool_trace): when non-zero, every growth of at least
// this many bytes -- of a pooled planning trace and of a stage's workspace
// pool alike -- is logged with the call stack that asked for it
// ([pool-growth] side=plan|stage), so a plan that came up short can be
// matched allocation by allocation against the stage.
inline std::atomic<std::size_t> pool_growth_trace_bytes{0};
// Diagnostic ([scheduler] plan_trace_dir; E23): when set, every stage's execution workspace pool records its
// allocations and frees in the plan trace's own format (a<asked>/<charged>, f<n>) and writes them when the pool
// retires, as <dir>/<owner>.cuda<N>.run.trace beside the plan's trace of the same stage, so plan and run can be
// compared allocation by allocation. Set once at startup, before any stage runs; read-only after.
inline std::string stage_run_trace_directory;
// A trace file's name for a stage, an op or an owner: '/' and ' ' as '_' (the plan's and the run's traces, one rule).
inline std::string trace_file_name(std::string name) {
    for (auto& letter : name) if (letter == '/' || letter == ' ') letter = '_';
    return name;
}
// The run trace a never-retiring pool (the seated tagger's) keeps in memory at most, in lines; past it, one
// "truncated" line and nothing more (a diagnostic bounded, never the arena).
inline constexpr std::size_t kRunTraceMaxLines = std::size_t(1) << 20;
struct MetaPoolState {
    std::size_t capacity = 0;
    std::size_t live = 0;
    std::vector<std::size_t> free_slots;
    bool operator==(const MetaPoolState&) const = default;
};
// The active pooled Meta trace's state; throws when the active trace is not pooled.
MetaPoolState current_meta_pool_state();
// Whether a pooled Meta trace is active (current_meta_pool_state answers).
bool meta_pool_active() noexcept;
// Whether any Meta allocation trace is active on this thread (pooled or not): its allocations are no card's.
bool meta_allocation_trace_active() noexcept;
// Diagnostic: the size of every slot the active pooled trace has grown.
std::vector<std::size_t> current_meta_pool_slot_sizes();

// Keyed steps replayed through one growing pooled trace: a step that left the
// pool as it found it does so every time it meets that pool again, so its key
// is settled until the pool grows (any growth makes every key due again).
template <class Key>
class SettledReplays {
public:
    bool settled(const Key& key) const { return settled_.count(key) > 0; }
    template <class Step>
    void replay(const Key& key, Step&& step) {
        const auto before = current_meta_pool_state();
        step();
        if (before == current_meta_pool_state()) settled_.insert(key);
        else settled_.clear();
    }
private:
    std::set<Key> settled_;
};
}
