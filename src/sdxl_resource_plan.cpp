#include "foxburrow/sdxl_resource_plan.hpp"

#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"

#include <ATen/Context.h>

#include <algorithm>
#include <charconv>
#include <functional>
#include <string_view>

namespace foxburrow {
namespace {
int segment_index(std::string_view key, std::string_view prefix) {
    if (!key.starts_with(prefix)) return -1;
    key.remove_prefix(prefix.size());
    const auto end = key.find('.');
    int value = -1;
    const auto result = std::from_chars(key.data(), key.data() + std::min(end, key.size()), value);
    return result.ec == std::errc{} ? value : -1;
}
std::int64_t ceil_half(std::int64_t value) { return (value + 1) / 2; }
}

void plan_sdxl_convolutions(StageResourcePlan& plan, const PreparedSdxlWeights& prepared,
                           const Gpu& card, SdxlConvolutionOperation operation,
                           int image_width, int image_height, int batch) {
    if (image_width <= 0 || image_height <= 0 || batch <= 0)
        throw std::invalid_argument("invalid SDXL convolution plan geometry");
    if (!prepared.checkpoint)
        throw std::logic_error("SDXL convolution planning has no prepared weights");
    const bool unet = operation == SdxlConvolutionOperation::Denoise;
    const bool encode = operation == SdxlConvolutionOperation::Encode;
    const auto dtype = unet ? prepared.inference_dtype : prepared.vae_dtype;
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto visit = [&](std::string key, const std::vector<std::int64_t>& shape) {
        if (shape.size() != 4 || !key.ends_with(".weight")) return;
        if (key.starts_with("model.diffusion_model.")) key.erase(0, 22);
        if (key.starts_with("first_stage_model.")) key.erase(0, 18);
        std::int64_t h = image_height;
        std::int64_t w = image_width;
        std::int64_t stride = 1;
        std::int64_t padding = shape[2] / 2;
        if (unet) {
            h /= 8; w /= 8;
            const int input = segment_index(key, "input_blocks.");
            const int output = segment_index(key, "output_blocks.");
            if (input >= 0) {
                if (input > 3) { h = ceil_half(h); w = ceil_half(w); }
                if (input > 6) { h = ceil_half(h); w = ceil_half(w); }
                if (input == 3 || input == 6) stride = 2;
            } else if (output >= 0) {
                if (output < 6) { h = ceil_half(h); w = ceil_half(w); }
                if (output < 3) { h = ceil_half(h); w = ceil_half(w); }
                // The final child of blocks 2 and 5 upsamples before its conv.
                if (key.find(".conv.weight") != std::string::npos) {
                    if (output == 2) { h = ceil_half(image_height / 8); w = ceil_half(image_width / 8); }
                    if (output == 5) { h = image_height / 8; w = image_width / 8; }
                }
            } else if (key.starts_with("middle_block.")) {
                h = ceil_half(ceil_half(h)); w = ceil_half(ceil_half(w));
            } else if (!key.starts_with("out.")) {
                throw std::logic_error("unrecognized SDXL convolution: " + key);
            }
        } else if (encode) {
            if (!key.starts_with("encoder.") && !key.starts_with("quant_conv.")) return;
            const int down = segment_index(key, "encoder.down.");
            if (down >= 0) {
                for (int i = 0; i < down; ++i) { h /= 2; w /= 2; }
                if (key.find(".downsample.") != std::string::npos) {
                    // Encoder explicitly pads the right/bottom edge first.
                    ++h; ++w; stride = 2; padding = 0;
                }
            } else if (!key.starts_with("encoder.conv_in.")) {
                h /= 8; w /= 8;
            }
        } else {
            if (!key.starts_with("decoder.") && !key.starts_with("post_quant_conv.")) return;
            const int up = segment_index(key, "decoder.up.");
            if (up >= 0) {
                h /= (std::int64_t{1} << up); w /= (std::int64_t{1} << up);
                if (key.find(".upsample.") != std::string::npos) { h *= 2; w *= 2; }
            } else if (!key.starts_with("decoder.conv_out.")) {
                h /= 8; w /= 8;
            }
        }
        ConvolutionGeometry geometry;
        geometry.input_shape = {batch, shape[1], h, w};
        geometry.weight_shape = shape;
        geometry.stride = {stride, stride};
        geometry.padding = {padding, padding};
        geometry.dtype = dtype;
        geometry.deterministic = at::globalContext().deterministicCuDNN();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        const auto selected = prepare_convolution(card.cuda_index(), geometry, limit);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, selected->workspace_bytes());
        plan.convolution_plans.push_back(selected);
    };
    const auto& weights = unet ? prepared.checkpoint->unet : prepared.checkpoint->vae;
    if (weights) {
        for (const auto& key : weights->keys()) {
            const auto* tensor = weights->get(key);
            if (tensor && tensor->defined())
                visit(key, std::vector<std::int64_t>(tensor->sizes().begin(), tensor->sizes().end()));
        }
    } else if (!unet && prepared.verified_vae_source) {
        for (const auto& key : prepared.verified_vae_source.keys())
            if (const auto tensor = prepared.verified_vae_source.get(key)) visit(key, tensor->shape);
    } else {
        throw std::logic_error("SDXL convolution planning has no selected component storage");
    }
    if (plan.convolution_plans.empty())
        throw std::logic_error("SDXL convolution planning selected no operations");
}
}  // namespace foxburrow
