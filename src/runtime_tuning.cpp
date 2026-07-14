// Process-global runtime tuning instance — see include/foxburrow/runtime_tuning.hpp.

#include "foxburrow/runtime_tuning.hpp"

namespace foxburrow {

RuntimeTuning& runtime_tuning() {
    static RuntimeTuning t;
    return t;
}

}  // namespace foxburrow
