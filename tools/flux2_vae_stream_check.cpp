// flux2_vae_stream_check — the streamed FLUX.2 VAE (MOSS) against the plain one.
//
//   flux2_vae_stream_check VAE.safetensors IMAGE OUT_PREFIX [TILE]
//
// Encodes IMAGE (cropped to a multiple of 16) and decodes the latent four ways:
// plain (the whole network at once), streamed (forward_streamed), and tiled at
// TILE /8-latent units (default 32) through tiled_vae_decode, which now runs the
// streamed decoder per tile with the cosine blend. Prints each path's PSNR
// against plain and its metadata-replay peak (what the scheduler is told it
// needs), and writes OUT_PREFIX_{plain,streamed,tiled}.png. The encoder is
// compared the same way (plain vs streamed latent). Run on a card with room
// for the plain decode of IMAGE (cuda:0; the metadata planning it runs first
// needs a card, so there is no CPU mode).

#include "foxburrow/card_lock.hpp"
#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/tiled_vae.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace foxburrow;

namespace {

double psnr(const torch::Tensor& a, const torch::Tensor& b) {
    // Images in [-1, 1]: peak-to-peak 2.
    const double mse = (a.to(torch::kFloat64) - b.to(torch::kFloat64)).pow(2).mean().item<double>();
    return mse <= 0 ? INFINITY : 10.0 * std::log10(4.0 / mse);
}

void save(const torch::Tensor& image, const std::string& path) {
    auto u8 = image.squeeze(0).clamp(-1, 1).add(1).mul(127.5).round().to(torch::kUInt8)
                  .permute({1, 2, 0}).contiguous().cpu();
    const auto png = encode_png_rgb(static_cast<int>(u8.size(1)), static_cast<int>(u8.size(0)),
        std::span<const uint8_t>(u8.data_ptr<uint8_t>(), static_cast<std::size_t>(u8.numel())));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(png.data()),
                                                static_cast<std::streamsize>(png.size()));
}

// Run `f` on Meta to declare its operators (attention plans) and measure the
// replay's peak, then for real inside that plan.
torch::Tensor run(const char* name, Flux2VAE& real, Flux2VAE& meta, const torch::Tensor& input,
                  const std::function<torch::Tensor(Flux2VAE&, const torch::Tensor&)>& f) {
    auto plan = std::make_shared<StageResourcePlan>();
    std::size_t peak = 0;
    {
        MetaOperatorPlanningScope operators(0, *plan, std::size_t{64} << 30);
        MetaAllocationTraceScope trace(512, true);
        (void)f(meta, torch::empty(input.sizes(), input.options().device(torch::kMeta)));
        peak = trace.peak_bytes();
    }
    StageResourcePlanScope scope(plan);
    c10::cuda::CUDACachingAllocator::resetPeakStats(0);
    const auto before = c10::cuda::CUDACachingAllocator::getDeviceStats(0).allocated_bytes[0].current;
    torch::cuda::synchronize();
    const auto start = std::chrono::steady_clock::now();
    auto out = f(real, input);
    torch::cuda::synchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const double measured =
        (c10::cuda::CUDACachingAllocator::getDeviceStats(0).allocated_bytes[0].peak - before) / 1048576.0;
    std::printf("%-22s replay peak %8.1f MiB  measured peak %8.1f MiB  %8.1f ms\n", name, peak / 1048576.0,
                measured, ms);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s VAE.safetensors IMAGE OUT_PREFIX [TILE]\n", argv[0]);
        return 2;
    }
    torch::NoGradGuard no_grad;
    // (the daemon's order, main.cpp: managed convolutions, then the Meta kernels and operator kinds)
    foxburrow::install_managed_convolutions();
    foxburrow::install_meta_operator_planning();
    const int tile = argc > 4 ? std::stoi(argv[4]) : 32;
    const auto device = torch::Device(torch::kCUDA, 0);
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)

    auto file = SafetensorsFile::open(argv[1]);
    Flux2VAE vae;
    for (auto& item : vae->named_parameters(true))
        item.value().set_data(file->materialize(item.key()).to(device, torch::kFloat32));
    for (auto& item : vae->named_buffers(true))
        if (file->get(item.key()))
            item.value().set_data(file->materialize(item.key()).to(device, torch::kFloat32));
    Flux2VAE meta{nullptr};
    {
        ShapeModuleConstructionScope shape;
        meta = Flux2VAE();
        meta->to(torch::kMeta, torch::kFloat32);
    }

    std::ifstream in(argv[2], std::ios::binary);
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in), {}};
    auto hwc = to_rgb_hwc(decode_image_bytes(bytes));
    const auto H = hwc.size(0) / 16 * 16, W = hwc.size(1) / 16 * 16;
    auto image = hwc.narrow(0, 0, H).narrow(1, 0, W).permute({2, 0, 1}).unsqueeze(0)
                     .to(device, torch::kFloat32).div(127.5).sub(1).contiguous();
    std::printf("image %lldx%lld, tile %d (/8 latent units)\n", static_cast<long long>(W),
                static_cast<long long>(H), tile);

    auto z_plain = run("encode plain", vae, meta, image,
        [](Flux2VAE& v, const torch::Tensor& x) { return v->encoder->forward(x); });
    auto z_streamed = run("encode streamed", vae, meta, image,
        [](Flux2VAE& v, const torch::Tensor& x) { return v->encoder->forward_streamed(x); });
    std::printf("encode streamed vs plain: max |diff| %.3g (latent range %.3g)\n",
                (z_streamed - z_plain).abs().max().item<double>(), z_plain.abs().max().item<double>());

    // The decoder's input as MOSS hands it over (mean half, post_quant_conv input).
    auto z32 = vae->quant_conv->forward(z_plain).chunk(2, 1)[0].contiguous();
    z_plain = torch::Tensor();
    z_streamed = torch::Tensor();

    auto plain = run("decode plain", vae, meta, z32, [](Flux2VAE& v, const torch::Tensor& z) {
        return v->decoder->forward(v->post_quant_conv->forward(z));
    });
    auto streamed = run("decode streamed", vae, meta, z32, [](Flux2VAE& v, const torch::Tensor& z) {
        return v->decoder->forward_streamed(v->post_quant_conv->forward(z));
    });
    auto tiled = run("decode tiled", vae, meta, z32, [tile](Flux2VAE& v, const torch::Tensor& z) {
        return tiled_vae_decode(v, z, tile, flux2_vae_tile_overlap(tile), 1);
    });
    std::printf("decode PSNR vs plain: streamed %.2f dB, tiled %.2f dB; input round trip (plain) %.2f dB\n",
                psnr(streamed, plain), psnr(tiled, plain), psnr(plain.clamp(-1, 1), image));
    save(plain, std::string(argv[3]) + "_plain.png");
    save(streamed, std::string(argv[3]) + "_streamed.png");
    save(tiled, std::string(argv[3]) + "_tiled.png");
    return 0;
}
