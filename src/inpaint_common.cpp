#include "foxburrow/inpaint_common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace foxburrow {

// Body moved VERBATIM from pipeline.cpp's anonymous-namespace inpaint_gauss_blur so
// SDXL stays bit-identical; only the name changed. See the header for why Anima's
// divergent copy was the wrong one.
torch::Tensor mask_feather(const torch::Tensor& m, double sigma) {
    if (sigma <= 0.0) return m;
    namespace F = torch::nn::functional;
    const int64_t H = m.size(2), W = m.size(3), C = m.size(1);
    int ds = 1;
    double s = sigma;
    while (s > 16.0 && (H / (ds * 2)) >= 8 && (W / (ds * 2)) >= 8) { ds *= 2; s /= 2.0; }
    auto mf = m.to(torch::kFloat32);
    if (ds > 1) {
        mf = F::interpolate(mf, F::InterpolateFuncOptions()
                 .size(std::vector<int64_t>{H / ds, W / ds})
                 .mode(torch::kArea));
    }
    // reflect-pad requires r < dim; clamp the radius to the (downsampled) extent
    // so a large radius on a small/narrow tensor can't crash reflection_pad2d
    // (was: HTTP 500 on a 640-wide fill=0 inpaint).
    const int64_t Hd = mf.size(2), Wd = mf.size(3);
    int r = static_cast<int>(2.5 * s + 0.5);
    r = std::min<int>(r, static_cast<int>(std::min(Hd, Wd)) - 1);
    if (r < 1) {   // too small to blur — return (upsampled) as-is
        if (ds > 1)
            mf = F::interpolate(mf, F::InterpolateFuncOptions()
                     .size(std::vector<int64_t>{H, W}).mode(torch::kBilinear).align_corners(false));
        return mf.to(m.dtype());
    }
    const int k = 2 * r + 1;
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(m.device());
    auto idx = torch::arange(-r, r + 1, opt);
    auto g = torch::exp(-(idx * idx) / (2.0 * s * s));
    g = g / g.sum();
    auto wx = g.view({1, 1, 1, k}).expand({C, 1, 1, k}).contiguous();
    auto wy = g.view({1, 1, k, 1}).expand({C, 1, k, 1}).contiguous();
    auto xpad = F::pad(mf, F::PadFuncOptions({r, r, 0, 0}).mode(torch::kReflect));
    auto bx = torch::conv2d(xpad, wx, /*bias=*/torch::Tensor{},
                            /*stride=*/at::IntArrayRef{1, 1},
                            /*padding=*/at::IntArrayRef{0, 0},
                            /*dilation=*/at::IntArrayRef{1, 1}, /*groups=*/C);
    auto ypad = F::pad(bx, F::PadFuncOptions({0, 0, r, r}).mode(torch::kReflect));
    auto by = torch::conv2d(ypad, wy, /*bias=*/torch::Tensor{},
                            /*stride=*/at::IntArrayRef{1, 1},
                            /*padding=*/at::IntArrayRef{0, 0},
                            /*dilation=*/at::IntArrayRef{1, 1}, /*groups=*/C);
    if (ds > 1) {
        by = F::interpolate(by, F::InterpolateFuncOptions()
                 .size(std::vector<int64_t>{H, W})
                 .mode(torch::kBilinear).align_corners(false));
    }
    return by.to(m.dtype());
}

}  // namespace foxburrow
