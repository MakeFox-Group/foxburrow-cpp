#pragma once

#include "foxburrow/stage.hpp"

#include <stdexcept>

namespace foxburrow {

class SdxlCohortUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool sdxl_denoise_fusion_candidate(const std::shared_ptr<Stage>& stage);
bool sdxl_denoise_fusion_compatible(const std::shared_ptr<Stage>& left,
                                    const std::shared_ptr<Stage>& right);
std::shared_ptr<Stage> make_sdxl_denoise_composite(
    std::vector<std::shared_ptr<Stage>> members,
    std::vector<std::uint64_t> claim_epochs);

}  // namespace foxburrow
