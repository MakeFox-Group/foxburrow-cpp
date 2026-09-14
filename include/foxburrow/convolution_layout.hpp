#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace foxburrow {
// The descriptor and its metadata output must use identical storage layout,
// including otherwise ambiguous strides when a spatial extent equals one.
inline std::vector<std::int64_t> convolution_output_strides(
    const std::vector<std::int64_t>& input_strides,
    const std::vector<std::int64_t>& output) {
    std::vector<std::int64_t> strides(output.size(), 1);
    std::int64_t next = 1;
    const auto append = [&](std::size_t axis) {
        strides[axis] = next;
        if (output[axis] <= 0 || next > std::numeric_limits<std::int64_t>::max() / output[axis])
            throw std::overflow_error("convolution output stride overflow");
        next *= output[axis];
    };
    if (output.size() >= 4 && input_strides.at(1) == 1) {
        append(1);
        for (std::size_t axis = output.size(); axis-- > 2;) append(axis);
        append(0);
    } else {
        for (std::size_t axis = output.size(); axis-- > 0;) append(axis);
    }
    return strides;
}
}
