#pragma once
#include <atomic>
#include <cstddef>
#include <vector>
namespace foxburrow {
// Diagnostic ([training] pool_trace): when non-zero, every growth of at least
// this many bytes -- of a pooled planning trace and of a stage's workspace
// pool alike -- is logged with the call stack that asked for it
// ([pool-growth] side=plan|stage), so a plan that came up short can be
// matched allocation by allocation against the stage.
inline std::atomic<std::size_t> pool_growth_trace_bytes{0};
struct MetaPoolState {
    std::size_t capacity = 0;
    std::size_t live = 0;
    std::vector<std::size_t> free_slots;
    bool operator==(const MetaPoolState&) const = default;
};
MetaPoolState current_meta_pool_state();
// Diagnostic: the size of every slot the active pooled trace has grown.
std::vector<std::size_t> current_meta_pool_slot_sizes();
}
