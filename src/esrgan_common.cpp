#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/failure.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/pixel_encoding.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/weights.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace foxburrow {

UpscaleIo host_picture_upscale_io(c10::ScalarType dtype, int target_width, int target_height) {
    UpscaleIo io;
    io.input = PictureEncoding::HostRgb;
    io.output = PictureEncoding::Bytes;
    io.compute_dtype = dtype;
    io.target = std::pair<plan::Dim, plan::Dim>{target_height, target_width};
    io.channels_last = true;
    return io;
}

UpscaleIo signed_picture_upscale_io(int target_width, int target_height) {
    UpscaleIo io;
    io.input = PictureEncoding::Signed;
    io.output = PictureEncoding::Signed;
    io.target = std::pair<plan::Dim, plan::Dim>{target_height, target_width};
    return io;
}

UpscaleIo unit_picture_upscale_io(int tile_pad, bool channels_last) {
    UpscaleIo io;
    io.tile_pad = tile_pad;
    io.channels_last = channels_last;
    return io;
}

void settle_upscale_target(UpscaleIo& io, std::int64_t height, std::int64_t width, int scale) {
    if (scale < 1 || height < 1 || width < 1) throw std::invalid_argument("upscale needs positive sizes and scale");
    if (io.target && io.target->first.value() == height * scale && io.target->second.value() == width * scale)
        io.target.reset();
}

namespace {

RrdbnetTiledOptions planned_tiling(const UpscaleIo& io) {
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("RRDB execution requires a committed stage plan");
    RrdbnetTiledOptions tiling;
    tiling.tile_size = plan->tile_width;
    tiling.tile_batch = std::max(1, plan->tile_batch);
    tiling.tile_pad = io.tile_pad;
    tiling.channels_last = io.channels_last;
    return tiling;
}

[[noreturn]] void retire_corrupt_copy_and_throw(const UpscaleRunCopy& run) {
    bool evicted = false;
    if (!run.slot.tenant.empty() && run.card.has_residency()) {
        // (our own pin blocks the retire: dropped first; the tensors stay alive through slot.net)
        if (run.self_pin) *run.self_pin = TenancyPins{};
        evicted = run.card.retire_tenant(run.slot.tenant) > 0;
        if (!evicted)
            spdlog::warn("esrgan: retire_tenant('{}') evicted nothing (still pinned or already gone): the corrupt "
                         "copy may survive for the retry", run.slot.tenant);
    }
    throw JobFailure(ErrorReason::OutputNonFinite,
        std::string("esrgan: non-finite output: corrupt resident weights suspected; ") +
        (evicted ? "copy evicted, retry will reload" : "copy NOT evicted, retry may repeat"));
}

}  // namespace

void require_unit_picture(const torch::Tensor& picture, torch::Device device) {
    if (!picture.defined() || fb::rank(picture) != 4 || fb::raw_size(picture, 0) != 1 ||
        fb::raw_size(picture, 1) != 3 || picture.device() != device || picture.scalar_type() != torch::kFloat32)
        throw std::invalid_argument("upscale needs its [1,3,H,W] float32 picture in [0,1] on its execution device");
}

torch::Tensor upscale_picture(RRDBNet& net, const torch::Tensor& picture, torch::Device device,
                              const UpscaleIo& io, const RrdbnetTiledOptions& tiling,
                              const std::optional<UpscaleRunCopy>& run) {
    torch::NoGradGuard no_grad;
    const auto format = io.channels_last ? c10::MemoryFormat::ChannelsLast : c10::MemoryFormat::Contiguous;
    torch::Tensor unit;
    switch (io.input) {
    case PictureEncoding::HostRgb: unit = host_rgb_to_unit(picture, device, io.compute_dtype, format); break;
    case PictureEncoding::Signed: unit = signed_to_unit(picture, device, format); break;
    case PictureEncoding::Unit:
        require_unit_picture(picture, device);
        unit = picture;
        break;
    case PictureEncoding::Bytes: throw std::invalid_argument("upscale input cannot be device bytes");
    }
    auto up = rrdbnet_tiled_forward(net, unit, tiling).clamp(0.0f, 1.0f);
    {
        // (the check on both sides: the plan's trace allocates what the check does -- the flag, and a copy only of a
        //  picture not dense in any order; read on the card only)
        auto flag = torch::full({1}, INT_MAX, up.options().dtype(torch::kInt32));
        if (run || up.is_meta()) fp8::nan_flag_first(up, 0, flag);
        if (run && transfer_prepared_scalar<int>(flag) != INT_MAX) retire_corrupt_copy_and_throw(*run);
    }
    if (io.target) {
        up = fb::interpolate(up, {io.target->first, io.target->second}, "bicubic");
        up.clamp_(0.0f, 1.0f);
    }
    // (E47: a picture handed to another stage is NCHW-contiguous whatever the net ran in, so every consumer's
    //  program, and its plan key, is one -- a channels-last handoff split each consumer's keys by the input's
    //  layout. The tiled canvas is NCHW, where contiguous() is the tensor itself; the untiled forward's output,
    //  resized or not (the bicubic resize keeps its input's format), is channels-last when the net ran so, and is
    //  copied here. Signed: the channels-last original is released right after its copy, not held through the
    //  scaling. Bytes: made dense after the uint8 cast, the quarter-size copy, the float original held to the end)
    switch (io.output) {
    case PictureEncoding::Bytes: return unit_to_bytes(up).contiguous();
    case PictureEncoding::Signed:
        up = up.contiguous();
        return up.mul_(2.0f).sub_(1.0f);
    case PictureEncoding::HostRgb:
    case PictureEncoding::Unit: break;
    }
    throw std::invalid_argument("upscale output must be device bytes or a [-1,1] picture");
}

torch::Tensor run_upscale_picture(const UpscalerSlot& slot, const torch::Tensor& picture, torch::Device device,
                                  UpscaleIo io, TenancyPins* self_pin) {
    if (!device.is_cuda()) throw std::invalid_argument("an upscale runs on a card");
    const bool host = io.input == PictureEncoding::HostRgb;
    settle_upscale_target(io, fb::raw_size(picture, host ? 0 : 2), fb::raw_size(picture, host ? 1 : 3),
                          slot.net->scale_);
    auto net = slot.net;
    return upscale_picture(net, picture, device, io, planned_tiling(io),
                           UpscaleRunCopy{slot, Gpus::instance().card(device.index()), self_pin});
}

}  // namespace foxburrow
