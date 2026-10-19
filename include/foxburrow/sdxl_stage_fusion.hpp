#pragma once

#include "foxburrow/stage.hpp"

#include <stdexcept>

namespace foxburrow {

class SdxlCohortUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool sdxl_denoise_fusion_candidate(const std::shared_ptr<Stage>& stage);
// Structural compatibility is available while a peer still waits for text
// encoding. Full compatibility additionally requires encoded prompt chunk
// counts and is used before a physical cohort is built.
bool sdxl_denoise_fusion_structurally_compatible(
    const std::shared_ptr<Stage>& left, const std::shared_ptr<Stage>& right);
bool sdxl_denoise_fusion_compatible(const std::shared_ptr<Stage>& left,
                                    const std::shared_ptr<Stage>& right);
// Structurally compatible, and not already known to differ in padded prompt
// chunk count (a peer still waiting on its text encode may yet join; one
// whose count is known to differ never will, so it holds no cohort barrier).
bool sdxl_denoise_fusion_could_join(const std::shared_ptr<Stage>& left,
                                    const std::shared_ptr<Stage>& right);
std::shared_ptr<Stage> make_sdxl_denoise_composite(
    std::vector<std::shared_ptr<Stage>> members,
    std::vector<std::uint64_t> claim_epochs);

}  // namespace foxburrow
