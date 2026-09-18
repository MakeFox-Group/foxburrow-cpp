#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/module_load.hpp"

#include <unordered_map>

namespace foxburrow {
namespace {
thread_local std::shared_ptr<HostBlockSource> current_source;
}

std::shared_ptr<const HostBlockManifest> describe_sdxl_unet_host_blocks(
    const FileContentIdentity& source, c10::ScalarType dtype) {
    source.require_current();
    auto header = SafetensorsFile::open_header_selected(source.path,
        {"model.diffusion_model."}, source.version);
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
                const auto key = "model.diffusion_model." + name;
                const auto input = header->get(key);
                if (!input || input->shape != target.sizes().vec())
                    throw std::logic_error("SDXL block metadata shape mismatch: " + key);
                const auto stored = safetensors_dtype_to_torch(input->dtype);
                block.tensors.push_back({key, name, c10::isFloatingType(stored) ? dtype : stored});
            }
        };
        add(module->named_parameters(true)); add(module->named_buffers(true));
        blocks.push_back(std::move(block));
    }
    return std::make_shared<HostBlockManifest>(source.sha256 + ":sdxl-unet:"
        + std::to_string(static_cast<int>(dtype)), source.path, std::move(header), blocks);
}

SDXLUNet make_sdxl_unet_shape(const HostBlockManifest& manifest) {
    ShapeModuleConstructionScope construction;
    SDXLUNet model;
    std::unordered_map<std::string, const HostBlockManifest::Tensor*> tensors;
    for (const auto& block : manifest.blocks()) for (const auto& tensor : block.tensors)
        tensors.emplace(tensor.identity.weight_key, &tensor);
    const auto bind = [&](auto entries) {
        for (const auto& entry : entries) {
            const auto& target = entry.value();
            if (!target.defined() || !target.numel()) continue;
            const auto found = tensors.find(entry.key());
            if (found == tensors.end() || found->second->shape != target.sizes().vec())
                throw std::logic_error("SDXL host descriptor differs from UNet shape: " + entry.key());
            bind_inference_tensor(target, at::empty(target.sizes(),
                target.options().device(at::kMeta).dtype(found->second->identity.dtype)));
        }
    };
    bind(model->named_parameters(true)); bind(model->named_buffers(true));
    return model;
}

SdxlHostBlockScope::SdxlHostBlockScope(std::shared_ptr<HostBlockSource> source)
    : previous_(std::move(current_source)) { current_source = std::move(source); }
SdxlHostBlockScope::~SdxlHostBlockScope() { current_source = std::move(previous_); }
std::shared_ptr<HostBlockSource> SdxlHostBlockScope::current() { return current_source; }

} // namespace foxburrow
