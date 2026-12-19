#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"   // kSdxlPrefix*: the SDXL component prefixes
#include "foxburrow/dtype.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/sdxl_components.hpp"

#include <spdlog/spdlog.h>

#include <mutex>
#include <unordered_map>

namespace foxburrow {
namespace {
thread_local std::shared_ptr<HostBlockSource> current_source;
}

std::shared_ptr<const HostBlockManifest> describe_sdxl_unet_host_blocks(
    const FileContentIdentity& source, c10::ScalarType dtype, const SdxlTuning& tuning) {
    source.require_current();
    // A streamed block's linears keep e4m3 as storage only (the prefetcher widens them for
    // at::linear) and its convolutions stay dense: the 8-bit compute paths do not apply.
    if (tuning.fp8_enabled && (tuning.linear_int8 || tuning.fp8_conv)) {
        static std::once_flag told;
        std::call_once(told, [] {
            spdlog::info("[sdxl] block-streamed UNets stream e4m3 weights as storage: [sdxl] linear_int8 and "
                         "fp8_conv do not apply to them");
        });
    }
    auto header = SafetensorsFile::open_header_selected(source.path,
        {kSdxlPrefixUnet}, source.version);
    ShapeModuleConstructionScope construction;
    SDXLUNet model;
    std::vector<HostBlockDescriptor> blocks;
    for (const auto& [prefix, module] : model->stream_blocks()) {
        HostBlockDescriptor block{prefix, {}};
        const auto add = [&](auto entries) {
            for (const auto& entry : entries) {
                const auto& target = entry.value();
                if (!target.defined() || !target.numel()) continue;
                const auto name = prefix + entry.key();
                const auto key = kSdxlPrefixUnet + name;
                const auto input = header->get(key);
                if (!input || input->shape != target.sizes().vec())
                    throw std::logic_error("SDXL block metadata shape mismatch: " + key);
                const auto stored = safetensors_dtype_to_torch(input->dtype);
                const auto target_dtype = c10::isFloatingType(stored) ? dtype : stored;
                if (tuning.fp8_enabled && sdxl_fp8_selected(name, target, tuning)) {
                    const auto metadata = at::empty(input->shape, target.options().device(at::kMeta).dtype(target_dtype));
                    const auto plan = plan_sdxl_fp8_tensor(metadata, tuning);
                    auto transform = std::make_shared<HostBlockTransform>();
                    transform->identity = "sdxl-fp8:pc=" + std::to_string(tuning.fp8_per_channel)
                        + ":protect=" + std::to_string(tuning.fp8_protect_ffn_down);
                    transform->source_key = key;
                    transform->input_dtype = target_dtype;
                    transform->scratch_bytes = plan.scratch_bytes;
                    const auto stem = name.substr(0, name.size() - std::string("weight").size());
                    transform->outputs.push_back({stem + "weight_fp8", c10::kFloat8_e4m3fn, input->shape});
                    transform->outputs.push_back({stem + "weight_scale", c10::kFloat, {1}});
                    if (sdxl_fp8_rowwise(input->shape, tuning))
                        transform->outputs.push_back({stem + "weight_scale_res", c10::kBFloat16, {input->shape.at(0)}});
                    transform->apply = [tuning](const torch::Tensor& value, const std::vector<torch::Tensor>& outputs) {
                        // The matrix is quantised straight into its declared
                        // output; plan_sdxl_fp8_tensor's scratch assumes so.
                        const auto transformed = quantize_sdxl_host_tensor(value, tuning, outputs.at(0));
                        std::size_t index = 0;
                        for (const auto& tensor : transformed) {
                            if (!tensor.defined()) continue;
                            const auto& destination = outputs.at(index++);
                            if (destination.sizes() != tensor.sizes() || destination.scalar_type() != tensor.scalar_type())
                                throw std::logic_error("FP8 host transform differs from its immutable declaration");
                            if (!destination.is_same(tensor)) destination.copy_(tensor);
                        }
                        if (index != outputs.size()) throw std::logic_error("FP8 host transform output count mismatch");
                    };
                    block.transforms.push_back(std::move(transform));
                } else block.tensors.push_back({key, name, target_dtype});
            }
        };
        add(module->named_parameters(true)); add(module->named_buffers(true));
        blocks.push_back(std::move(block));
    }
    return std::make_shared<HostBlockManifest>(source.sha256 + ":sdxl-unet:"
        + std::to_string(static_cast<int>(dtype)) + ":fp8=" + std::to_string(tuning.fp8_enabled)
        + ":pc=" + std::to_string(tuning.fp8_per_channel) + ":protect="
        + std::to_string(tuning.fp8_protect_ffn_down), source.path, std::move(header), blocks);
}

SDXLUNet make_sdxl_unet_shape(const HostBlockManifest& manifest, c10::ScalarType dtype,
                            const SdxlTuning& tuning) {
    Weights representation(manifest.identity(), "", dtype, -1);
    for (const auto& block : manifest.blocks()) for (const auto& tensor : block.tensors) {
        if (!representation.get(tensor.identity.weight_key))
            representation.insert(tensor.identity.weight_key, at::empty(tensor.shape,
                at::TensorOptions().device(at::kMeta).dtype(tensor.identity.dtype)));
    }
    // Streamed blocks quantise their linears in the file's row order: no GEGLU interleave.
    auto plain = tuning;
    plain.fp8_geglu_interleave = false;
    return make_sdxl_unet_shape(representation, dtype, plain);
}

SdxlHostBlockScope::SdxlHostBlockScope(std::shared_ptr<HostBlockSource> source)
    : previous_(std::move(current_source)) { current_source = std::move(source); }
SdxlHostBlockScope::~SdxlHostBlockScope() { current_source = std::move(previous_); }
std::shared_ptr<HostBlockSource> SdxlHostBlockScope::current() { return current_source; }

} // namespace foxburrow
