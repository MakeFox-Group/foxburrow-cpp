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

struct CaptionSequencePlan;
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

// Run VLM captioning (JoyCaption). Returns a JSON object:
//   {"model","device","caption","tokens_generated","total_ms"}.
// `dispatcher` resolves the captioner through load_vlm_pooled().
nlohmann::json run_caption(const CaptionParams& params, torch::Device device,
                           Dispatcher& dispatcher, const std::shared_ptr<ModelBase>& prepared_vlm,
                           const torch::Tensor& pixels, const CaptionSequencePlan& sequence);

}  // namespace foxburrow
