#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/plan_access.hpp"
#include <ATen/native/UpSample.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace foxburrow {

namespace {
torch::Tensor cpu_mask_bilinear(const torch::Tensor& input, int64_t height, int64_t width) {
    auto source = input.contiguous();
    // (a host preparation: its sizes are plain, recorded as guards if a host plan traces it)
    auto output = torch::empty({fb::raw_size(source, 0), fb::raw_size(source, 1), height, width}, source.options());
    if (source.is_meta()) return output;
    TORCH_CHECK(source.device().is_cpu() && source.scalar_type() == torch::kFloat32,
                "CPU mask resize requires float32 storage");
    const auto old_h = fb::raw_size(source, 2), old_w = fb::raw_size(source, 3);
    const auto hs = at::native::area_pixel_compute_scale<float>(old_h, height, false, std::nullopt);
    const auto ws = at::native::area_pixel_compute_scale<float>(old_w, width, false, std::nullopt);
    const auto* src = source.const_data_ptr<float>();
    auto* dst = output.data_ptr<float>();
    for (int64_t plane = 0; plane < fb::raw_size(source, 0) * fb::raw_size(source, 1); ++plane)
        for (int64_t y = 0; y < height; ++y) {
            int64_t y0, y1; float hy0, hy1;
            at::native::compute_source_index_and_lambda<float,float>(y0,y1,hy0,hy1,hs,y,old_h,height,false);
            const auto* row0 = src + (plane * old_h + y0) * old_w;
            const auto* row1 = src + (plane * old_h + y1) * old_w;
            for (int64_t x = 0; x < width; ++x) {
                int64_t x0, x1; float wx0, wx1;
                at::native::compute_source_index_and_lambda<float,float>(x0,x1,wx0,wx1,ws,x,old_w,width,false);
                dst[(plane * height + y) * width + x] =
                    (row0[x0] * wx0 + row0[x1] * wx1) * hy0 +
                    (row1[x0] * wx0 + row1[x1] * wx1) * hy1;
            }
        }
    return output;
}
}

namespace {
// The feather's coarse grid: the mask area-averaged down by a whole factor (fb::interpolate's area mode
// stands in for the missing Meta kernel itself).
torch::Tensor area_downsample(const torch::Tensor& mask, int64_t factor) {
    return fb::interpolate(mask, {foxburrow::plan::floordiv(fb::dim(mask, 2), factor),
                                 foxburrow::plan::floordiv(fb::dim(mask, 3), factor)}, "area");
}
}  // namespace

torch::Tensor mask_feather_cpu(const torch::Tensor& m, double sigma) {
    TORCH_CHECK(m.device().is_cpu() || m.is_meta(), "CPU mask feather received a device tensor");
    if (sigma <= 0.0) return m;
    namespace F = torch::nn::functional;
    const auto height = fb::raw_size(m, 2), width = fb::raw_size(m, 3);
    int downsample = 1;
    double local_sigma = sigma;
    while (local_sigma > 16.0 && height / (downsample * 2) >= 8 && width / (downsample * 2) >= 8) {
        downsample *= 2; local_sigma /= 2.0;
    }
    auto source = m.to(torch::kFloat32);
    if (downsample > 1) source = area_downsample(source, downsample);
    const auto h = fb::raw_size(source, 2), w = fb::raw_size(source, 3);
    const auto radius = std::min<int64_t>(static_cast<int64_t>(2.5 * local_sigma + 0.5), std::min(h,w) - 1);
    if (radius < 1)
        return (downsample > 1 ? cpu_mask_bilinear(source,height,width) : source).to(m.dtype());
    auto coordinates = torch::arange(-radius, radius + 1, source.options());
    auto coefficients = coordinates.square().neg_();
    const auto denominator = torch::full({}, 2.0 * local_sigma * local_sigma, source.options());
    coefficients.div_(denominator).exp_();
    coefficients.div_(coefficients.sum());
    auto horizontal_pad = F::pad(source, F::PadFuncOptions({radius,radius,0,0}).mode(torch::kReflect));
    auto horizontal = torch::zeros_like(source);
    for (int64_t i = 0; i < radius * 2 + 1; ++i)
        horizontal.addcmul_(horizontal_pad.narrow(3,i,w), coefficients.select(0,i));
    auto vertical_pad = F::pad(horizontal, F::PadFuncOptions({0,0,radius,radius}).mode(torch::kReflect));
    auto output = torch::zeros_like(source);
    for (int64_t i = 0; i < radius * 2 + 1; ++i)
        output.addcmul_(vertical_pad.narrow(2,i,h), coefficients.select(0,i));
    if (downsample > 1) output = cpu_mask_bilinear(output,height,width);
    return output.to(m.dtype());
}

// Body moved VERBATIM from pipeline.cpp's anonymous-namespace inpaint_gauss_blur so
// SDXL stays bit-identical; only the name changed. See the header for why Anima's
// divergent copy was the wrong one.
torch::Tensor mask_feather(const torch::Tensor& m, double sigma) {
    if (m.device().is_cpu()) return mask_feather_cpu(m, sigma);
    if (sigma <= 0.0) return m;
    // (on Dims: a plan's trace follows the mask's size; each size decision below is a guard)
    const auto H = fb::dim(m, 2), W = fb::dim(m, 3);
    const auto C = fb::raw_size(m, 1);   // (the channels: structure, 1 for a mask)
    std::int64_t ds = 1;
    double s = sigma;
    while (s > 16.0 && plan::floordiv(H, ds * 2) >= plan::Dim(8) && plan::floordiv(W, ds * 2) >= plan::Dim(8)) {
        ds *= 2;
        s /= 2.0;
    }
    auto mf = m.to(torch::kFloat32);
    if (ds > 1) mf = area_downsample(mf, ds);
    const auto Hd = fb::dim(mf, 2), Wd = fb::dim(mf, 3);
    auto r = static_cast<std::int64_t>(2.5 * s + 0.5);
    // (a mask narrower than the kernel: the radius is its size, a value pinned by its guard)
    if (plan::Dim(r) > plan::min(Hd, Wd) - plan::Dim(1)) r = (plan::min(Hd, Wd) - plan::Dim(1)).value();
    if (r < 1) {   // too small to blur — return (upsampled) as-is
        if (ds > 1)
            mf = fb::interpolate(mf, {H, W}, "bilinear");
        return mf.to(m.dtype());
    }
    const auto k = 2 * r + 1;
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(m.device());
    auto idx = torch::arange(-r, r + 1, opt);
    auto g = torch::exp(-(idx * idx) / (2.0 * s * s));
    g = g / g.sum();
    auto wx = g.view({1, 1, 1, k}).expand({C, 1, 1, k}).contiguous();
    auto wy = g.view({1, 1, k, 1}).expand({C, 1, k, 1}).contiguous();
    auto xpad = fb::pad(mf, {r, r, 0, 0}, "reflect");
    auto bx = torch::conv2d(xpad, wx, /*bias=*/torch::Tensor{},
                            /*stride=*/at::IntArrayRef{1, 1},
                            /*padding=*/at::IntArrayRef{0, 0},
                            /*dilation=*/at::IntArrayRef{1, 1}, /*groups=*/C);
    auto ypad = fb::pad(bx, {0, 0, r, r}, "reflect");
    auto by = torch::conv2d(ypad, wy, /*bias=*/torch::Tensor{},
                            /*stride=*/at::IntArrayRef{1, 1},
                            /*padding=*/at::IntArrayRef{0, 0},
                            /*dilation=*/at::IntArrayRef{1, 1}, /*groups=*/C);
    if (ds > 1) {
        by = fb::interpolate(by, {H, W}, "bilinear");
    }
    return by.to(m.dtype());
}

InpaintBox inpaint_box(int x1, int y1, int x2, int y2) { return {x1, y1, y2 - y1, x2 - x1}; }

torch::Tensor paste_inpaint_box(const torch::Tensor& original, const torch::Tensor& decoded, const InpaintBox& box,
                                double lo, double hi) {
    auto patch = fb::interpolate(decoded, {box.height, box.width}, "bicubic").clamp(lo, hi);
    auto pasted = original.clone();
    fb::slice(fb::slice(pasted, 2, box.y1, box.y1 + box.height), 3, box.x1, box.x1 + box.width).copy_(patch);
    return pasted;
}

torch::Tensor blend_inpaint_overlay(const torch::Tensor& original, const torch::Tensor& image,
                                    const torch::Tensor& overlay) {
    return original * (1.0 - overlay) + image * overlay;
}


// Bodies moved VERBATIM from pipeline.cpp so SDXL stays bit-identical.
bool crop_region(const torch::Tensor& mask, int pad, int W, int H,
                         int& x1, int& y1, int& x2, int& y2) {
    TORCH_CHECK(W > 0 && H > 0 && mask.numel() == static_cast<int64_t>(W) * H,
                "crop region mask does not match its declared geometry");
    const auto values = mask.to(torch::Device(torch::kCPU), torch::kFloat32).contiguous();
    const auto* pixels = values.const_data_ptr<float>();
    x1 = W; y1 = H; x2 = y2 = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (pixels[static_cast<int64_t>(y) * W + x] > (0.5f / 255.0f)) {
                x1 = std::min(x1,x); y1 = std::min(y1,y);
                x2 = std::max(x2,x + 1); y2 = y + 1;
            }
    if (x2 == 0) return false;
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
    // (the pyramid's depth follows the picture's size: each level's test is a guard)
    while (fb::dim(pim.back(), 2) > plan::Dim(1) && fb::dim(pim.back(), 3) > plan::Dim(1)) {
        // (F::avg_pool2d(2)'s own call: kernel 2, stride 2, no padding, floor, padding counted, no divisor)
        pim.push_back(torch::avg_pool2d(pim.back(), {2, 2}, {2, 2}));
        pw.push_back(torch::avg_pool2d(pw.back(), {2, 2}, {2, 2}));
    }
    torch::Tensor up = pim.back() / (pw.back() + eps);          // coarsest normalized estimate
    for (int i = static_cast<int>(pim.size()) - 2; i >= 0; --i) {
        up = fb::interpolate(up, {fb::dim(pim[i], 2), fb::dim(pim[i], 3)}, "bilinear");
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

bool inpaint_only_masked(const GenerateParams& req) {
    return !req.init_image.empty() && !req.init_mask.empty() && req.inpaint_full_res && req.hires_upscale <= 1.001f;
}

}  // namespace foxburrow
