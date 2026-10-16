#pragma once

// Tag + bgremove ops factored out of http_server.cpp so both the legacy
// sync endpoints and the async /jobs runner call into the same code path.
// (upscale lives in upscale_op.hpp for parity with the rest of the
// upscaler pipeline files.)

#include "foxburrow/job.hpp"

#include <torch/torch.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <vector>

namespace foxburrow {

struct PreparedTaggerInput;

// Run tagging. Returns the JSON shape served by /tag:
//   {"model","architecture","device","count","tags":[{"tag","score"}...]}
nlohmann::json run_tag(const TagParams& params, torch::Device device, const PreparedTaggerInput& input);

// Run background removal. `output_format` is "rgba" (default) or "alpha".
// Returns the encoded PNG bytes.
torch::Tensor run_bgremove(const std::string& name, torch::Device device,
                           const torch::Tensor& normalized);
std::vector<std::uint8_t> finalize_bgremove(const torch::Tensor& image,
    const torch::Tensor& logit, const std::string& output_format);

}  // namespace foxburrow
