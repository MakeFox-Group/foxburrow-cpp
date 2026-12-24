#include "foxburrow/pixel_encoding.hpp"

#include "foxburrow/pipeline.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/weights.hpp"

#include <cstdint>
#include <stdexcept>

namespace foxburrow {

torch::Tensor unit_to_bytes(const torch::Tensor& unit) {
    auto scaled = unit * 255.0f;
    scaled.round_().clamp_(0.0f, 255.0f);
    // (NCHW-contiguous whatever the input's layout, in the conversion's own kernel: a picture handed to another
    //  stage has one layout, so its consumer's program and plan key are one -- E47)
    return scaled.to(torch::kUInt8, /*non_blocking=*/false, /*copy=*/false, c10::MemoryFormat::Contiguous);
}

torch::Tensor signed_to_bytes(const torch::Tensor& pm1) {
    auto scaled = pm1.clamp(-1.0f, 1.0f);
    scaled.add_(1.0f).mul_(127.5f).round_().clamp_(0.0f, 255.0f);
    return scaled.to(torch::kUInt8, /*non_blocking=*/false, /*copy=*/false, c10::MemoryFormat::Contiguous);
}

torch::Tensor signed_to_unit(const torch::Tensor& pm1, torch::Device device, c10::MemoryFormat format) {
    // (clamp makes the tensor the in-place steps write: never the caller's)
    auto unit = pm1.to(device, torch::kFloat32).clamp(-1.0f, 1.0f);
    unit.add_(1.0f).mul_(0.5f);
    return unit.contiguous(format);
}

torch::Tensor host_rgb_to_unit(const torch::Tensor& host, torch::Device device, c10::ScalarType dtype,
                               c10::MemoryFormat format) {
    // The bytes go up as bytes and convert on the card. (A plan's trace has no host: its meta picture stands for
    // the host's, and the upload is the card's copy, allocated as the run's is.)
    const auto uploaded = device.is_meta() ? fb::empty(fb::shape(host), host.options())
                                           : transfer_prepared_tensor(host, device);
    // (the divide makes the tensor the clamp writes: the others may be the upload itself)
    auto unit = uploaded.to(dtype).permute({2, 0, 1}).unsqueeze(0).contiguous(format).div(255.0f);
    unit.clamp_(0.0f, 1.0f);
    return unit;
}

GeneratedImage pack_rgb_bytes(const torch::Tensor& bytes) {
    const auto host = transfer_prepared_tensor(bytes, torch::kCPU).squeeze(0).permute({1, 2, 0}).contiguous();
    const auto sizes = fb::weight_sizes(host);   // (the host picture's)
    if (sizes.size() != 3 || sizes[2] != 3 || host.scalar_type() != torch::kUInt8)
        throw std::logic_error("pack_rgb_bytes needs a [1,3,H,W] uint8 picture");
    GeneratedImage out;
    out.height = static_cast<int>(sizes[0]);
    out.width = static_cast<int>(sizes[1]);
    out.rgb.assign(host.data_ptr<std::uint8_t>(), host.data_ptr<std::uint8_t>() + fb::weight_numel(host));
    return out;
}

}  // namespace foxburrow
