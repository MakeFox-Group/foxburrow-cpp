#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/failure.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/bgremover_kind.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/fp8_quant.hpp"
#include <climits>
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/tagger.hpp"
#include "foxburrow/tagger_kind.hpp"
#include "foxburrow/weights.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <stdexcept>
#include <mutex>
#include <map>
#include <memory>
#include <atomic>

namespace foxburrow {

nlohmann::json run_tag(const TagParams& params, torch::Device device, const PreparedTaggerInput& input) {
    if (!StageResourcePlanScope::current())
        throw std::logic_error("tagging requires a committed stage resource plan");
    const auto& mname = params.tagger_name;
    const auto tagger = tagger_on(device, mname);
    const auto probs = tagger->forward_prepared(input, device);
    if (!transfer_prepared_scalar<bool>(probs.isfinite().all()))
        throw JobFailure(ErrorReason::OutputNonFinite, "tagger returned non-finite scores");
    auto top     = jtp_top_tags(probs, tagger->tags(),
                                params.threshold, params.top_k);

    nlohmann::json out;
    out["model"]        = mname;
    out["architecture"] = tagger->architecture();
    out["device"]       = device.str();
    out["count"]        = top.size();
    nlohmann::json arr  = nlohmann::json::array();
    for (const auto& r : top) {
        arr.push_back({{"tag", r.tag}, {"score", r.score}});
    }
    out["tags"] = std::move(arr);
    return out;
}

torch::Tensor run_bgremove(const std::string& name, torch::Device device,
                           const torch::Tensor& normalized) {
    if (!device.is_cuda() || !StageResourcePlanScope::current())
        throw std::logic_error("background removal requires a committed GPU stage plan");
    if (normalized.sizes() != torch::IntArrayRef({1, 3, 1024, 1024}) ||
        normalized.scalar_type() != c10::kHalf || normalized.device() != device)
        throw std::logic_error("background removal input does not match its prepared geometry");
    auto net = bgremover_on(device, name);   // (a ModuleHolder: const would make its forward const)
    auto outputs = net->forward(normalized);
    auto result = outputs.back().squeeze(0).squeeze(0);
    auto nonfinite = torch::full({1}, INT_MAX, result.options().dtype(torch::kInt32));
    fp8::nan_flag_first(result, 0, nonfinite);
    if (transfer_prepared_scalar<int>(nonfinite) != INT_MAX)
        throw JobFailure(ErrorReason::OutputNonFinite, "background removal returned non-finite logits");
    return result;
}

std::vector<std::uint8_t> finalize_bgremove(const torch::Tensor& img_hwc,
    const torch::Tensor& logit, const std::string& output_format) {
    if (!img_hwc.device().is_cpu() || !logit.device().is_cpu())
        throw std::logic_error("background removal finalization requires host tensors");
    const int H = static_cast<int>(img_hwc.size(0));
    const int W = static_cast<int>(img_hwc.size(1));
    const int C = static_cast<int>(img_hwc.size(2));
    const auto alpha = birefnet_postprocess_alpha(logit, H, W);
    const std::uint8_t* a   = alpha.data_ptr<std::uint8_t>();
    const std::uint8_t* src = img_hwc.data_ptr<std::uint8_t>();

    if (output_format == "alpha") {
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(H) * W * 3);
        for (std::size_t i = 0; i < static_cast<std::size_t>(H) * W; ++i) {
            rgb[3 * i + 0] = a[i];
            rgb[3 * i + 1] = a[i];
            rgb[3 * i + 2] = a[i];
        }
        return encode_png_rgb(W, H, rgb);
    }
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(H) * W * 4);
    for (std::size_t i = 0; i < static_cast<std::size_t>(H) * W; ++i) {
        if (C >= 3) {
            rgba[4 * i + 0] = src[C * i + 0];
            rgba[4 * i + 1] = src[C * i + 1];
            rgba[4 * i + 2] = src[C * i + 2];
        } else {
            rgba[4 * i + 0] = src[i];
            rgba[4 * i + 1] = src[i];
            rgba[4 * i + 2] = src[i];
        }
        rgba[4 * i + 3] = a[i];
    }
    return encode_png_rgba(W, H, rgba);
}

}  // namespace foxburrow
