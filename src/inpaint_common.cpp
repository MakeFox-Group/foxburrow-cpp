#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/reduction_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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


// Bodies moved VERBATIM from pipeline.cpp so SDXL stays bit-identical.
bool crop_region(const torch::Tensor& mask, int pad, int W, int H,
                         int& x1, int& y1, int& x2, int& y2) {
    auto nz = (mask.squeeze().to(torch::kCPU) > (0.5f / 255.0f));   // [H,W]
    auto rows = nz.any(/*dim=*/1);
    auto cols = nz.any(/*dim=*/0);
    auto rnz = torch::nonzero(rows);
    auto cnz = torch::nonzero(cols);
    if (rnz.size(0) == 0 || cnz.size(0) == 0) return false;
    y1 = rnz[0].item<int>();  y2 = rnz[rnz.size(0) - 1].item<int>() + 1;
    x1 = cnz[0].item<int>();  x2 = cnz[cnz.size(0) - 1].item<int>() + 1;
    if (pad > 0) {
        // WIDEN before adding. `x2 + pad` in int is signed overflow -- UB -- for
        // a large pad, and in practice it wraps NEGATIVE, which std::min then
        // happily keeps, giving x2 < x1 and a negative-size narrow() downstream.
        // inpaint_full_res_padding comes straight off the wire with only a
        // >= 0 floor, so the value is caller-controlled.
        //
        // Clamping in 64-bit is the fix rather than validating at one call site:
        // both the SDXL and Anima inpaint paths reach here, and padding past the
        // image edge is already meaningless (it clamps to W/H), so a huge value
        // has no legitimate reading to preserve.
        const std::int64_t p = pad;
        x1 = static_cast<int>(std::max<std::int64_t>(x1 - p, 0));
        y1 = static_cast<int>(std::max<std::int64_t>(y1 - p, 0));
        x2 = static_cast<int>(std::min<std::int64_t>(x2 + p, W));
        y2 = static_cast<int>(std::min<std::int64_t>(y2 + p, H));
    }
    return true;
}

void expand_region(int& x1, int& y1, int& x2, int& y2,
                           int proc_w, int proc_h, int img_w, int img_h) {
    const double ratio_crop = double(x2 - x1) / double(y2 - y1);
    const double ratio_proc = double(proc_w) / double(proc_h);
    if (ratio_crop > ratio_proc) {
        const int diff = static_cast<int>(double(x2 - x1) / ratio_proc - (y2 - y1));
        y1 -= diff / 2;
        y2 += diff - diff / 2;
        if (y2 >= img_h) { int d = y2 - img_h; y2 -= d; y1 -= d; }
        if (y1 < 0) { y2 -= y1; y1 = 0; }
        if (y2 >= img_h) y2 = img_h;
    } else {
        const int diff = static_cast<int>(double(y2 - y1) * ratio_proc - (x2 - x1));
        x1 -= diff / 2;
        x2 += diff - diff / 2;
        if (x2 >= img_w) { int d = x2 - img_w; x2 -= d; x1 -= d; }
        if (x1 < 0) { x2 -= x1; x1 = 0; }
        if (x2 >= img_w) x2 = img_w;
    }
}

torch::Tensor masking_fill(const torch::Tensor& img01,
                           const torch::Tensor& mask01,
                           bool clamp01) {
    namespace F = torch::nn::functional;
    auto img   = img01.to(torch::kFloat32);
    auto known = (1.0 - mask01).clamp(0.0, 1.0).to(torch::kFloat32);  // 1=keep
    const double eps = 1e-6;
    // Push-pull pyramid: 2x2-avg-pool the premultiplied image + coverage weight
    // until the hole is a few pixels (so the coarsest level is fully known —
    // GUARANTEES the centre of a large hole is filled, never left black), then
    // pull back up blending each finer level's known pixels over the coarser
    // estimate. Robust at every size (only avg-pool + bilinear — no >dim kernel).
    std::vector<torch::Tensor> pim{ img * known }, pw{ known };
    // Pool down to ~1px so the coarsest level is fully covered even for a large
    // centred hole (stopping early left the hole centre at zero coverage → black).
    while (pim.back().size(2) > 1 && pim.back().size(3) > 1) {
        auto opt = F::AvgPool2dFuncOptions(2).stride(2);
        pim.push_back(F::avg_pool2d(pim.back(), opt));
        pw.push_back(F::avg_pool2d(pw.back(), opt));
    }
    torch::Tensor up = pim.back() / (pw.back() + eps);          // coarsest normalized estimate
    for (int i = static_cast<int>(pim.size()) - 2; i >= 0; --i) {
        up = F::interpolate(up, F::InterpolateFuncOptions()
                 .size(std::vector<int64_t>{pim[i].size(2), pim[i].size(3)})
                 .mode(torch::kBilinear).align_corners(false));
        auto w    = pw[i].clamp(0.0, 1.0);
        auto fine = pim[i] / (pw[i] + eps);
        up = fine * w + up * (1.0 - w);                         // known where covered, else coarser
    }
    auto filled = img * known + up * (1.0 - known);             // restore exact known pixels
    return (clamp01 ? filled.clamp(0.0, 1.0) : filled).to(img01.dtype());
}

// Body lifted VERBATIM from pipeline.cpp's apply_inpaint_blend lambda, so SDXL stays
// bit-identical. The .to(device,dtype) alignment is a no-op for callers whose tensors
// already match (Anima), so it is safe to keep for both.
torch::Tensor apply_inpaint_blend(const torch::Tensor& denoised,
                                  const torch::Tensor& z0,
                                  const torch::Tensor& keep,
                                  double sigma,
                                  bool soft,
                                  double power,
                                  double scale,
                                  double detail)
{
    auto init_l = z0.to(denoised.device(), denoised.dtype());
    auto nmask  = keep.to(denoised.device(), denoised.dtype());
    if (!soft) {
        // Binary blend: where nmask is 1, keep z0; where 0, take the new denoised.
        // Continuous mask values blend proportionally.
        return denoised * (1.0 - nmask) + init_l * nmask;
    }
    // Soft blend — Forge soft_inpainting.py latent_blend(a=init, b=denoised,
    // t=modified_nmask) where modified_nmask = REPAINT_mask ^ (sigma^power * scale).
    const double exponent = std::pow(std::max(sigma, 0.0), power) * scale;
    auto t       = (1.0 - nmask).pow(exponent);   // modified_nmask = repaint^e
    auto one_t   = 1.0 - t;
    auto image_interp = init_l * one_t + denoised * t;   // a*(1-t) + b*t
    // Per-pixel magnitude rescale across channels (detail preservation).
    auto a_f64 = init_l.to(torch::kFloat64);
    auto b_f64 = denoised.to(torch::kFloat64);
    auto t_64     = t.to(torch::kFloat64);
    auto one_t_64 = 1.0 - t_64;
    auto eps_t = torch::tensor(1.0e-5, a_f64.options());
    auto current_mag = reduce_tensor(image_interp.to(torch::kFloat64).contiguous(), 1, Fp32Reduction::NormTwo, true)
                          .add(eps_t);
    auto a_mag = reduce_tensor(a_f64.contiguous(), 1, Fp32Reduction::NormTwo, true)
                      .pow(detail) * one_t_64;   // init weight = 1-t
    auto b_mag = reduce_tensor(b_f64.contiguous(), 1, Fp32Reduction::NormTwo, true)
                      .pow(detail) * t_64;        // denoised weight = t
    auto desired_mag = (a_mag + b_mag).pow(1.0 / detail);
    auto scale_t = (desired_mag / current_mag).to(image_interp.dtype());
    return image_interp * scale_t;
}

}  // namespace foxburrow
