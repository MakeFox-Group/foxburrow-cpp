#include "foxburrow/fp8_weight_cache.hpp"

namespace foxburrow::fp8w {

// Never destroyed: a background save may outlive static teardown's start (drain()
// is what shutdown waits on, not this object's lifetime).
WeightDiskCache& cache() {
    static auto* instance = new WeightDiskCache("fp8w", "foxburrow-fp8-weights", "2", /*durable=*/false);
    return *instance;
}

}  // namespace foxburrow::fp8w
