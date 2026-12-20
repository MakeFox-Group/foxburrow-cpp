#include "foxburrow/upscale_op.hpp"

#include "foxburrow/esrgan_common.hpp"
#include "foxburrow/pipeline.hpp"   // GeneratedImage
#include "foxburrow/pixel_encoding.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/upscaler_kind.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <span>
#include <stdexcept>

namespace foxburrow {

std::vector<std::uint8_t> run_upscale(const UpscaleParams& params, torch::Device device, const torch::Tensor& image01) {
    if (!image01.defined() || image01.dim() != 4 || image01.size(0) != 1 || image01.size(1) != 3 ||
        image01.device() != device || image01.scalar_type() != torch::kFloat32)
        throw std::invalid_argument("upscale requires its prepared [1,3,H,W] float32 picture on its device");
    const auto slot = upscaler_on(device, params.upscaler_name);
    // (the copy held for the forward; the non-finite check releases it before it retires a corrupt copy)
    TenancyPins pin;
    if (slot.registry_token != kNoTenant) {
        pin.adopt(device.index(), slot.registry_token);
        if (!pin.holds(slot.registry_token)) throw std::runtime_error("upscaler copy lost before execution ownership");
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto picture = pack_rgb_bytes(run_upscale_picture(slot, image01, device,
        unit_picture_upscale_io(params.tile_pad, params.channels_last), &pin));
    const auto upscaled = std::chrono::steady_clock::now();
    auto png = encode_png_rgb(picture.width, picture.height, std::span<const std::uint8_t>(picture.rgb));
    const auto ms = [](auto from, auto to) { return std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count(); };
    spdlog::info("upscale: gpu={} model={} {}x{}->{}x{} forward={}ms encode={}ms", device.index(), params.upscaler_name,
                 image01.size(3), image01.size(2), picture.width, picture.height, ms(begin, upscaled),
                 ms(upscaled, std::chrono::steady_clock::now()));
    return png;
}

}  // namespace foxburrow
