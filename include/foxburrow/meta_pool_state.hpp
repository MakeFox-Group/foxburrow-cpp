#pragma once
#include <cstddef>
#include <vector>
namespace foxburrow {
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
