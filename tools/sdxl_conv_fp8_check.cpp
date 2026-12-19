// sdxl_conv_fp8_check — [sdxl] fp8_conv's two kernels against references, on a CUDA card
// with e4m3 tensor cores (sm_89+), in both formats (e4m3 and, fp8_conv_format = int8, s8).
// A GUARD: non-zero exit on failure.
//
// group_norm_silu_nhwc_fp8: its bytes must be exactly q(v / scale) of group_norm_nhwc's
// fp16 SiLU output v (the same values, one rounding more), and the scale must cover every
// |v| (nothing saturates).
// sdxl_fp8::conv: against conv2d in fp32 of the same quantised operands, scales, bias and
// residual, within the kernel's accumulation and fp16 output rounding.
// The modules as the ResBlock wires them, with how far each format lands from fp16.
//
// sdxl_conv_fp8_check [cuda index] [kernel table]
#include "foxburrow/card_lock.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/group_norm_nhwc.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"
#include "foxburrow/train_autograd.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

int failures = 0;
constexpr auto kChannelsLast = at::MemoryFormat::ChannelsLast;

// Values in the format's units -> its bytes: e4m3 (saturating at 448), or s8 rounded half to
// even (a NaN to 0, saturating at 127).
torch::Tensor quantised(const torch::Tensor& units, bool int8) {
    if (!int8) return units.clamp(-448, 448).to(torch::kFloat8_e4m3fn);
    const auto clamped = units.clamp(-127, 127);
    return torch::where(clamped.isnan(), torch::zeros_like(clamped), clamped).round().to(torch::kChar);
}
const char* format(bool int8) { return int8 ? "int8" : "fp8"; }

void check_group_norm(const torch::Device& device, int64_t n, int64_t c, int64_t h, int64_t w, double spread,
                      double gamma, bool int8) {
    const auto half = torch::TensorOptions().dtype(torch::kHalf).device(device);
    const auto x = (torch::randn({n, c, h, w}, half.dtype(torch::kFloat)) * spread + 0.3)
                       .to(half).contiguous(kChannelsLast);
    const auto weight = (torch::randn({c}, half.dtype(torch::kFloat)) * gamma).to(half);
    const auto bias = (torch::randn({c}, half.dtype(torch::kFloat)) * 0.5).to(half);
    const auto [q, scale] = foxburrow::fused::group_norm_silu_nhwc_fp8(x, weight, bias, 32, 1e-5, int8);
    const auto v = foxburrow::fused::group_norm_nhwc(x, weight, bias, 32, 1e-5, true).to(torch::kFloat);
    const float s = scale.item<float>(), top = int8 ? 127.0f : 448.0f;
    // (By the [1] device tensor: a true division, as the kernel's. Dividing by the float
    // multiplies by its reciprocal, which differs in the last bit and flips rare ties.)
    const auto expected = quantised(v / scale, int8).contiguous(kChannelsLast);
    const auto got = q.contiguous(kChannelsLast);
    const auto bytes = [](const torch::Tensor& t) { return t.view(torch::kUInt8); };
    const bool same = got.sizes() == expected.sizes() && got.scalar_type() == expected.scalar_type() &&
                      torch::equal(bytes(got), bytes(expected));
    if (!same && got.sizes() == expected.sizes())
        std::printf("  %ld of %ld bytes differ\n", static_cast<long>(bytes(got).ne(bytes(expected)).sum().item<int64_t>()),
                    static_cast<long>(got.numel()));
    const float peak = v.abs().max().item<float>();
    // The bound is the stored values' (to the fp32 divide's last bit).
    const bool covered = peak <= s * top * (1.0f + 1e-6f);
    const bool tight = peak >= s * top * 0.25f;   // (a bound far above the peak wastes range)
    char name[96];
    std::snprintf(name, sizeof name, "gn+silu %s %ldx%ldx%ldx%ld g%.1f", format(int8), static_cast<long>(n),
                  static_cast<long>(c), static_cast<long>(h), static_cast<long>(w), gamma);
    std::printf("%-40s %s  peak=%.4f bound=%.4f%s%s\n", name, same && covered ? "ok  " : "FAIL", peak, s * top,
                same ? "" : "  BYTES DIFFER", tight ? "" : "  (loose)");
    if (!same || !covered) ++failures;
}

// The promote's quantise ([Cout, Cin, k, k] -> [Cout, k, k, Cin] and [Cout] scales) as the
// torch expression the host check holds it to.
std::pair<torch::Tensor, torch::Tensor> quantise_weight(const torch::Tensor& weight, bool int8) {
    const auto fp32 = weight.to(torch::kFloat32);
    const auto maximum = fp32.abs().amax({1, 2, 3});
    const auto scale = torch::where(maximum > 0, maximum / (int8 ? 127.0 : 448.0), torch::ones_like(maximum));
    const auto matrix = quantised(fp32 / scale.view({-1, 1, 1, 1}), int8).permute({0, 2, 3, 1}).contiguous();
    return {matrix, scale.contiguous()};
}

// stride 2: the down path's resampling convolution (pad 1, an odd input included).
void check_conv(const torch::Device& device, int64_t n, int64_t cin, int64_t cout, int64_t h, int64_t w,
                bool residual, bool int8, int64_t stride = 1) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto x = quantised(torch::randn({n, cin, h, w}, f32) * 40, int8).contiguous(kChannelsLast);
    const auto x_scale = torch::full({1}, 0.0123f, f32);
    const auto [wq, w_scale] = quantise_weight(torch::randn({cout, cin, 3, 3}, f32) * 0.02, int8);
    const auto bias = (torch::randn({cout}, f32) * 0.1).to(torch::kHalf);
    const int64_t oh = (h + 2 - 3) / stride + 1, ow = (w + 2 - 3) / stride + 1;
    const auto skip = residual ? torch::randn({n, cout, oh, ow}, f32).to(torch::kHalf).contiguous(kChannelsLast)
                               : torch::Tensor{};
    auto out = at::empty({n, cout, oh, ow}, f32.dtype(torch::kHalf), kChannelsLast);
    const bool ran = foxburrow::sdxl_fp8::conv(x, x_scale, wq, w_scale, bias, skip, stride, 1, out);
    // Reference: the same quantised values, in fp32.
    const auto xf = x.to(torch::kFloat) * x_scale;
    const auto wf = (wq.to(torch::kFloat) * w_scale.view({-1, 1, 1, 1})).permute({0, 3, 1, 2}).contiguous();
    auto ref = at::conv2d(xf, wf, bias.to(torch::kFloat), {stride, stride}, {1, 1});
    // (The kernel rounds the convolution to fp16 before the residual add, as the separate add did.)
    if (residual) ref = ref.to(torch::kHalf).to(torch::kFloat) + skip.to(torch::kFloat);
    const float scale = ref.abs().max().item<float>();
    const float err = ran ? (out.to(torch::kFloat) - ref).abs().max().item<float>() : -1.0f;
    const bool ok = ran && err <= 2e-3f * scale;
    char name[96];
    std::snprintf(name, sizeof name, "conv %s %ldx%ld->%ld %ldx%ld%s%s", format(int8), static_cast<long>(n),
                  static_cast<long>(cin), static_cast<long>(cout), static_cast<long>(h), static_cast<long>(w),
                  residual ? " +skip" : "", stride == 2 ? " s2" : "");
    std::printf("%-40s %s  max err %.3g of %.3g%s\n", name, ok ? "ok  " : "FAIL", err, scale, ran ? "" : "  REFUSED");
    if (!ok) ++failures;
}

// A [N, Cout] residual broadcast over each sample's pixels (a ResBlock's time embedding): the
// bytes of conv (fp16) + emb[:, :, None, None] (fp16 add) -- compared exactly against the
// kernel's own plain output plus the separate add.
void check_conv_broadcast(const torch::Device& device, int64_t n, int64_t cin, int64_t cout, int64_t h, int64_t w,
                          bool int8) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto x = quantised(torch::randn({n, cin, h, w}, f32) * 40, int8).contiguous(kChannelsLast);
    const auto x_scale = torch::full({1}, 0.0123f, f32);
    const auto [wq, w_scale] = quantise_weight(torch::randn({cout, cin, 3, 3}, f32) * 0.02, int8);
    const auto bias = (torch::randn({cout}, f32) * 0.1).to(torch::kHalf);
    const auto emb = torch::randn({n, cout}, f32).to(torch::kHalf);
    auto plain = at::empty({n, cout, h, w}, f32.dtype(torch::kHalf), kChannelsLast);
    auto fused = at::empty_like(plain, at::MemoryFormat::ChannelsLast);
    const bool ran = foxburrow::sdxl_fp8::conv(x, x_scale, wq, w_scale, bias, {}, 1, 1, plain) &&
                     foxburrow::sdxl_fp8::conv(x, x_scale, wq, w_scale, bias, emb, 1, 1, fused);
    const auto separate = (plain + emb.unsqueeze(-1).unsqueeze(-1)).contiguous(kChannelsLast);
    const bool ok = ran && torch::equal(fused.view(torch::kShort), separate.view(torch::kShort));
    char name[96];
    std::snprintf(name, sizeof name, "conv %s +emb broadcast %ldx%ld->%ld %ldx%ld", format(int8),
                  static_cast<long>(n), static_cast<long>(cin), static_cast<long>(cout), static_cast<long>(h),
                  static_cast<long>(w));
    std::printf("%-40s %s%s\n", name, ok ? "ok  (bytes identical)" : "FAIL", ran ? "" : "  REFUSED");
    if (!ok) ++failures;
}

// The convolution reading its input nearest-upsampled (sdxl_fp8::conv upsample_h/w), against
// at::upsample_nearest2d of the same e4m3 values then fp32 conv2d; an exact 2x and an odd
// target (the up path's `upsample_size` case).
void check_upsample_conv(const torch::Device& device, int64_t c, int64_t h, int64_t w, int64_t uh, int64_t uw) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto x = quantised(torch::randn({2, c, h, w}, f32) * 40, false).contiguous(kChannelsLast);
    const auto x_scale = torch::full({1}, 0.0123f, f32);
    const auto [wq, w_scale] = quantise_weight(torch::randn({c, c, 3, 3}, f32) * 0.02, false);
    const auto bias = (torch::randn({c}, f32) * 0.1).to(torch::kHalf);
    auto out = at::empty({2, c, uh, uw}, f32.dtype(torch::kHalf), kChannelsLast);
    const bool ran = foxburrow::sdxl_fp8::conv(x, x_scale, wq, w_scale, bias, {}, 1, 1, out, uh, uw);
    const auto up = at::upsample_nearest2d(x.to(torch::kFloat) * x_scale, {uh, uw});
    const auto wf = (wq.to(torch::kFloat) * w_scale.view({-1, 1, 1, 1})).permute({0, 3, 1, 2}).contiguous();
    const auto ref = at::conv2d(up, wf, bias.to(torch::kFloat), {1, 1}, {1, 1});
    const float peak = ref.abs().max().item<float>();
    const float err = ran ? (out.to(torch::kFloat) - ref).abs().max().item<float>() : -1.0f;
    const bool ok = ran && err <= 2e-3f * peak;
    char name[96];
    std::snprintf(name, sizeof name, "conv fp8 upsampled %ld %ldx%ld->%ldx%ld", static_cast<long>(c),
                  static_cast<long>(h), static_cast<long>(w), static_cast<long>(uh), static_cast<long>(uw));
    std::printf("%-40s %s  max err %.3g of %.3g%s\n", name, ok ? "ok  " : "FAIL", err, peak, ran ? "" : "  REFUSED");
    if (!ok) ++failures;
}

// The modules as the ResBlock wires them: GroupNormImpl::forward_silu_fp8 into a shelled
// Conv2dImpl::forward_fp8 with the skip as residual, against the same quantised values
// through fp32 conv2d -- and how far the whole path lands from the fp16 one (mean relative
// difference of the convolution's own output; the skip is left out of that measure).
void check_modules(const torch::Device& device, int64_t cin, int64_t cout, int64_t h, int64_t w, bool int8) {
    torch::manual_seed(cin * 7 + cout);   // (the same layer for both formats)
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    foxburrow::nn::GroupNorm norm(32, cin, 1e-5, true);
    foxburrow::nn::Conv2d conv(cin, cout, 3, 1, 1);
    const auto x = torch::randn({2, cin, h, w}, f32).to(torch::kHalf).contiguous(kChannelsLast);
    const auto skip = torch::randn({2, cout, h, w}, f32).to(torch::kHalf).contiguous(kChannelsLast);
    norm->weight.set_data((torch::randn({cin}, f32) * 0.5 + 1).to(torch::kHalf));
    norm->bias.set_data((torch::randn({cin}, f32) * 0.2).to(torch::kHalf));
    const auto dense = (torch::randn({cout, cin, 3, 3}, f32) * 0.02).to(torch::kHalf);
    conv->bias.set_data((torch::randn({cout}, f32) * 0.05).to(torch::kHalf));
    // The fp16 path, before the shell replaces the weight.
    conv->weight.set_data(dense.contiguous(kChannelsLast));
    const auto fp16 = conv->forward(norm->forward_silu(x)).to(torch::kFloat);
    const auto [wq, w_scale] = quantise_weight(dense, int8);
    conv->prepare_fp8_shell(int8);
    conv->weight_fp8.set_data(wq);
    conv->weight_scale.set_data(w_scale);
    const bool eligible = conv->fp8_forward_eligible(x) && norm->uses_nhwc(x);
    const auto [values, scale] = norm->forward_silu_fp8(x, conv->fp8_int8());
    const auto got = eligible ? conv->forward_fp8(values, scale, skip).to(torch::kFloat) : torch::Tensor{};
    const auto xf = values.to(torch::kFloat) * scale;
    auto ref = at::conv2d(xf, conv->fp8_dense_weight(torch::kFloat), conv->bias.to(torch::kFloat), {1, 1}, {1, 1});
    ref = ref.to(torch::kHalf).to(torch::kFloat) + skip.to(torch::kFloat);
    const float peak = ref.abs().max().item<float>();
    const float err = eligible ? (got - ref).abs().max().item<float>() : -1.0f;
    const auto own = eligible ? got - skip.to(torch::kFloat) : torch::Tensor{};
    const float drift = eligible ? ((own - fp16).abs().mean() / fp16.abs().mean()).item<float>() : -1.0f;
    // (The drift is the format's own rounding -- a few percent -- and is bounded only loosely,
    // to catch a mis-wiring such as a wrong scale.)
    const bool ok = eligible && err <= 2e-3f * peak && drift < 0.06f;
    char name[96];
    std::snprintf(name, sizeof name, "modules %s gn->conv %ld->%ld %ldx%ld", format(int8), static_cast<long>(cin),
                  static_cast<long>(cout), static_cast<long>(h), static_cast<long>(w));
    std::printf("%-40s %s  max err %.3g of %.3g; vs fp16 mean rel %.2e%s\n", name, ok ? "ok  " : "FAIL", err, peak,
                drift, eligible ? "" : "  NOT ELIGIBLE");
    if (!ok) ++failures;
}

// The GEGLU epilogue's |max| (sdxl_fp8::gemm geglu_amax): the down projection's quantise from
// it (fp8::quantize_with_amax) must give the scale and every byte quantize_dynamic gives over
// the same output.
void check_geglu_amax(const torch::Device& device, int64_t m, int64_t k, int64_t n, bool with_inf) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto x = (torch::randn({m, k}, f32) * 30).clamp(-448, 448).to(torch::kFloat8_e4m3fn);
    const auto w = (torch::randn({n, k}, f32) * 30).clamp(-448, 448).to(torch::kFloat8_e4m3fn);
    const auto x_scale = torch::full({1}, with_inf ? 1e3f : 0.01f, f32);
    const auto w_scale = torch::full({1}, 0.002f, f32);
    const auto bias = (torch::randn({n}, f32) * 0.1).to(torch::kHalf);
    auto out = at::empty({m, n / 2}, f32.dtype(torch::kHalf));
    at::Tensor amax;
    const bool ran = foxburrow::sdxl_fp8::gemm(x, w, x_scale, w_scale, bias, {}, foxburrow::sdxl_fp8::Epilogue::Geglu,
                                               out, &amax);
    bool ok = ran && amax.defined();
    float got_max = -1, want_max = -1;
    if (ok) {
        const auto a = foxburrow::fp8::quantize_dynamic(out);
        const auto b = foxburrow::fp8::quantize_with_amax(out, amax);
        got_max = amax.item<float>();
        // (NaN dropped as fmaxf drops it; Inf kept -- nan_to_num would make it float-max.)
        const auto magnitude = out.to(torch::kFloat).abs();
        want_max = torch::where(magnitude.isnan(), torch::zeros_like(magnitude), magnitude).max().item<float>();
        ok = torch::equal(a.x_fp8.view(torch::kUInt8), b.x_fp8.view(torch::kUInt8)) &&
             a.scale.item<float>() == b.scale.item<float>() &&
             (got_max == want_max || (std::isinf(got_max) && std::isinf(want_max)));
    }
    char name[96];
    std::snprintf(name, sizeof name, "geglu amax %ldx%ld->%ld%s", static_cast<long>(m), static_cast<long>(k),
                  static_cast<long>(n / 2), with_inf ? " (inf)" : "");
    std::printf("%-40s %s  amax %.6g (direct %.6g)%s\n", name, ok ? "ok  " : "FAIL", got_max, want_max,
                ran ? "" : "  REFUSED");
    if (!ok) ++failures;
}

// fp8::layer_norm_dynamic against at::layer_norm then quantize_dynamic: its row statistics
// are its own, so an fp16 output can differ by an ulp -- and its e4m3 code by at most one
// step -- in a small fraction of elements; the scale within that.
// special: an all-equal row (variance 0) and a row holding an Inf.
void check_layer_norm(const torch::Device& device, int64_t rows, int64_t c, double spread, bool special = false) {
    const auto half = torch::TensorOptions().dtype(torch::kHalf).device(device);
    auto x = (torch::randn({2, rows / 2, c}, half.dtype(torch::kFloat)) * spread + 0.5).to(half);
    if (special) {
        x[0][3].fill_(0.75);
        x[1][5][7] = std::numeric_limits<float>::infinity();
    }
    const auto g = (torch::randn({c}, half.dtype(torch::kFloat)) * 0.3 + 1).to(half);
    const auto b = (torch::randn({c}, half.dtype(torch::kFloat)) * 0.1).to(half);
    const auto reference = foxburrow::fp8::quantize_dynamic(at::layer_norm(x, {c}, g, b, 1e-5).reshape({-1, c}));
    const auto got = foxburrow::fp8::layer_norm_dynamic(x, g, b, 1e-5);
    const auto differ = reference.x_fp8.view(torch::kUInt8).ne(got.x_fp8.view(torch::kUInt8));
    const double fraction = differ.to(torch::kFloat).mean().item<double>();
    // One e4m3 step at most, by value (codes are not ordered across zero): 2^-3 of the
    // larger magnitude, or the subnormal step 2^-9.
    const auto va = reference.x_fp8.to(torch::kFloat), vg = got.x_fp8.to(torch::kFloat);
    // (NaN where both are NaN -- an Inf row's -- counts as agreeing.)
    const auto both_nan = va.isnan().logical_and(vg.isnan());
    const int64_t far = (va - vg).abs().gt(torch::maximum(va.abs(), vg.abs()) * 0.125 + 1.0 / 512)
                            .logical_and(both_nan.logical_not()).sum().item<int64_t>() +
                        va.isnan().logical_xor(vg.isnan()).sum().item<int64_t>();
    const float sa = reference.scale.item<float>(), sg = got.scale.item<float>();
    const bool ok = got.x_fp8.sizes() == reference.x_fp8.sizes() && far == 0 && fraction < 0.01 &&
                    std::fabs(sa - sg) <= 1e-3f * sa;
    char name[96];
    std::snprintf(name, sizeof name, "layernorm fp8 %ldx%ld", static_cast<long>(rows), static_cast<long>(c));
    std::printf("%-40s %s  bytes differing %.4f%% (none by more than one code: %s); scale %.6g vs %.6g\n", name,
                ok ? "ok  " : "FAIL", fraction * 100, far == 0 ? "yes" : "NO", sg, sa);
    if (!ok) ++failures;
}

// Per-row s8 (the per-token s8 linears' input): fp8::quantize_rows_s8 against the torch
// expression -- scale = row |max| / 127, value * (127 / max) rounded half to even -- byte
// for byte; and fp8::layer_norm_rows_s8 against at::layer_norm then the same (an fp16 ulp
// may move a value one step).
void check_rows_s8(const torch::Device& device, int64_t rows, int64_t c) {
    const auto half = torch::TensorOptions().dtype(torch::kHalf).device(device);
    auto x = (torch::randn({rows, c}, half.dtype(torch::kFloat)) * 2).to(half);
    x[3].zero_();   // a zero row: scale 1
    // An Inf and a NaN: they alone saturate / write 0, their rows keep the finite values' scale.
    x[5][7] = std::numeric_limits<float>::infinity();
    x[6][2] = -std::numeric_limits<float>::infinity();
    x[7][9] = std::numeric_limits<float>::quiet_NaN();
    const auto reference = [](const torch::Tensor& v) {
        // (Tensor / tensor: true divisions, as the kernel's -- ATen's scalar forms multiply
        // by a reciprocal, which differs in the last bit.)
        const auto f = v.to(torch::kFloat);
        auto top = torch::where(f.isfinite(), f.abs(), torch::zeros_like(f)).amax(1, true);
        top = torch::where(top.gt(0), top, torch::ones_like(top));
        const auto k127 = torch::full_like(top, 127.0f);
        const auto scaled = (f * (k127 / top)).clamp(-127, 127);
        const auto q = torch::where(scaled.isnan(), torch::zeros_like(scaled), scaled).round().to(torch::kChar);
        return std::pair{q, (top / k127).reshape({-1})};
    };
    const auto got = foxburrow::fp8::quantize_rows_s8(x);
    const auto [rq, rs] = reference(x);
    const bool rows_ok = torch::equal(got.x_fp8, rq) && torch::equal(got.scale, rs);
    if (!rows_ok)
        std::printf("  rows: %ld bytes and %ld scales differ\n",
                    static_cast<long>(got.x_fp8.ne(rq).sum().item<int64_t>()),
                    static_cast<long>(got.scale.ne(rs).sum().item<int64_t>()));
    const auto g = (torch::randn({c}, half.dtype(torch::kFloat)) * 0.3 + 1).to(half);
    const auto b = (torch::randn({c}, half.dtype(torch::kFloat)) * 0.1).to(half);
    const auto ln = foxburrow::fp8::layer_norm_rows_s8(x, g, b, 1e-5);
    const auto [lq, ls] = reference(at::layer_norm(x, {c}, g, b, 1e-5));
    const auto step = (ln.x_fp8.to(torch::kInt) - lq.to(torch::kInt)).abs();
    const int64_t far = step.gt(1).sum().item<int64_t>();
    const double fraction = step.gt(0).to(torch::kFloat).mean().item<double>();
    const bool ln_ok = far == 0 && fraction < 0.01 && (ln.scale - ls).abs().le(ls * 1e-3).all().item<bool>();
    char name[96];
    std::snprintf(name, sizeof name, "s8 rows %ldx%ld", static_cast<long>(rows), static_cast<long>(c));
    std::printf("%-40s %s  rows %s; layernorm rows %.4f%% differ (by one step at most: %s)\n", name,
                rows_ok && ln_ok ? "ok  " : "FAIL", rows_ok ? "byte-identical" : "DIFFER", fraction * 100,
                far == 0 ? "yes" : "NO");
    if (!rows_ok || !ln_ok) ++failures;
}

// The per-token s8 GEMM (sdxl_fp8::gemm on kChar operands, per-row scales) against fp32 of
// the same s8 values: plain, residual and GEGLU epilogues.
void check_s8_gemm(const torch::Device& device, int64_t m, int64_t n, int64_t k) {
    using foxburrow::sdxl_fp8::Epilogue;
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto x = foxburrow::fp8::quantize_rows_s8((torch::randn({m, k}, f32) * 3).to(torch::kHalf));
    const auto wf = torch::randn({n, k}, f32) * 0.02;
    const auto w_scale = (wf.abs().amax(1) / 127).contiguous();
    const auto wq = (wf / w_scale.unsqueeze(1)).round().clamp(-127, 127).to(torch::kChar).contiguous();
    const auto bias = (torch::randn({n}, f32) * 0.1).to(torch::kHalf);
    const auto skip = torch::randn({m, n}, f32).to(torch::kHalf);
    const auto product = at::matmul(x.x_fp8.to(torch::kFloat) * x.scale.unsqueeze(1),
                                     (wq.to(torch::kFloat) * w_scale.unsqueeze(1)).t()) + bias.to(torch::kFloat);
    for (const auto epilogue : {Epilogue::Plain, Epilogue::Residual, Epilogue::Geglu}) {
        const bool geglu = epilogue == Epilogue::Geglu;
        auto out = at::empty({m, geglu ? n / 2 : n}, f32.dtype(torch::kHalf));
        const bool ran = foxburrow::sdxl_fp8::gemm(x.x_fp8, wq, x.scale, w_scale, bias,
                                                   epilogue == Epilogue::Residual ? skip : torch::Tensor{}, epilogue, out);
        torch::Tensor ref = product;
        if (epilogue == Epilogue::Residual) ref = product.to(torch::kHalf).to(torch::kFloat) + skip.to(torch::kFloat);
        if (geglu) {   // interleaved groups of 64: [value | gate] per 128 columns
            const auto h = product.to(torch::kHalf).to(torch::kFloat).reshape({m, n / 128, 2, 64});
            const auto value = h.select(2, 0), gate = h.select(2, 1);
            ref = (value * at::gelu(gate)).reshape({m, n / 2});
        }
        const float peak = ref.abs().max().item<float>();
        const float err = ran ? (out.to(torch::kFloat) - ref).abs().max().item<float>() : -1.0f;
        const bool ok = ran && err <= 2e-3f * peak;
        char name[96];
        std::snprintf(name, sizeof name, "s8 gemm %ldx%ldx%ld %s", static_cast<long>(m), static_cast<long>(n),
                      static_cast<long>(k), geglu ? "geglu" : epilogue == Epilogue::Residual ? "+skip" : "plain");
        std::printf("%-40s %s  max err %.3g of %.3g%s\n", name, ok ? "ok  " : "FAIL", err, peak, ran ? "" : "  REFUSED");
        if (!ok) ++failures;
    }
}

// A linear promoted as s8 ([sdxl] linear_int8) through LinearImpl, against fp32 of the same
// s8 operands: forward; forward_fused with a residual 2 bytes off alignment (staged for the
// kernel); a bf16 call (dense, bf16 out); and a training step's output and d/dx.
void check_s8_linear(const torch::Device& device, int64_t m, int64_t n, int64_t k) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    foxburrow::nn::Linear lin(k, n, true);
    const auto wf = torch::randn({n, k}, f32) * 0.02;
    const auto w_scale = (wf.abs().amax(1) / 127).contiguous();
    const auto wq = (wf / w_scale.unsqueeze(1)).round().clamp(-127, 127).to(torch::kChar).contiguous();
    const auto bias = (torch::randn({n}, f32) * 0.1).to(torch::kHalf);
    lin->prepare_int8_shell();
    lin->weight_fp8.set_data(wq);
    lin->weight_scale.set_data(w_scale);
    lin->bias.set_data(bias);
    const auto x = (torch::randn({m, k}, f32) * 3).to(torch::kHalf);
    const auto w_dense = wq.to(torch::kFloat) * w_scale.unsqueeze(1);
    const auto q = foxburrow::fp8::quantize_rows_s8(x);
    const auto product = at::matmul(q.x_fp8.to(torch::kFloat) * q.scale.unsqueeze(1), w_dense.t()) + bias.to(torch::kFloat);
    const float peak = product.abs().max().item<float>();
    const auto within = [&](const torch::Tensor& got, const torch::Tensor& ref, float tolerance) {
        return got.defined() && got.sizes() == ref.sizes() &&
               (got.to(torch::kFloat) - ref).abs().max().item<float>() <= tolerance * peak;
    };
    const bool plain = within(lin->forward(x), product, 2e-3f);
    // (A residual whose data starts 2 bytes into its storage: not 16-byte aligned.)
    const auto backing = torch::randn({m * n + 8}, f32).to(torch::kHalf);
    const auto skip = backing.narrow(0, 1, m * n).view({m, n});
    const bool staged = within(lin->forward_fused(x, skip, false),
                               product.to(torch::kHalf).to(torch::kFloat) + skip.to(torch::kFloat), 2e-3f);
    const auto bf16_out = lin->forward(x.to(torch::kBFloat16));
    const bool bf16 = bf16_out.scalar_type() == torch::kBFloat16 && within(bf16_out, product, 2e-2f);
    bool trained = false;
    {
        foxburrow::train::StageThreadAutograd step;
        torch::AutoGradMode grad(true);
        const auto xt = x.clone().requires_grad_(true);
        const auto y = lin->forward(xt);
        const auto upstream = torch::randn({m, n}, f32).to(torch::kHalf);
        y.backward(upstream);
        const auto dx = at::matmul(upstream.to(torch::kFloat), w_dense);
        const float dx_peak = dx.abs().max().item<float>();
        trained = within(y.detach(), product, 2e-3f) && xt.grad().defined() &&
                  (xt.grad().to(torch::kFloat) - dx).abs().max().item<float>() <= 2e-3f * dx_peak;
    }
    const bool ok = plain && staged && bf16 && trained;
    char name[96];
    std::snprintf(name, sizeof name, "s8 linear %ldx%ldx%ld", static_cast<long>(m), static_cast<long>(n),
                  static_cast<long>(k));
    std::printf("%-40s %s  forward %s, unaligned residual %s, bf16 %s, training %s\n", name, ok ? "ok  " : "FAIL",
                plain ? "ok" : "BAD", staged ? "ok" : "BAD", bf16 ? "ok" : "BAD", trained ? "ok" : "BAD");
    if (!ok) ++failures;
}

// The GEGLU projection as an s8 layer, its rows interleaved ([sdxl] linear_int8 with
// fp8_geglu_interleave): forward_fused's GEGLU epilogue; forward()'s [value | gate] (the
// ordinary path's de-interleave); a training step's d/dx in that order; and the dequantised
// weight's bytes against the fp32 product cast. The training step also arms the backward's
// kernel_check so its path runs (it only logs; the d/dx reference here is the same one).
void check_s8_geglu_linear(const torch::Device& device, int64_t m, int64_t n, int64_t k) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    foxburrow::nn::Linear lin(k, n, true);
    // (Rows already in the interleaved order: groups of 64 value rows, then their 64 gates.)
    const auto wf = torch::randn({n, k}, f32) * 0.02;
    const auto w_scale = (wf.abs().amax(1) / 127).contiguous();
    const auto wq = (wf / w_scale.unsqueeze(1)).round().clamp(-127, 127).to(torch::kChar).contiguous();
    const auto bias = (torch::randn({n}, f32) * 0.1).to(torch::kHalf);
    lin->prepare_int8_shell();
    lin->weight_fp8.set_data(wq);
    lin->weight_scale.set_data(w_scale);
    lin->bias.set_data(bias);
    lin->set_geglu_rows_interleaved(true);
    const auto w_dense = wq.to(torch::kFloat) * w_scale.unsqueeze(1);
    const bool weight_bytes = torch::equal(lin->int8_dense_weight(torch::kHalf), w_dense.to(torch::kHalf)) &&
                              torch::equal(lin->int8_dense_weight(torch::kBFloat16), w_dense.to(torch::kBFloat16));
    const auto x = (torch::randn({m, k}, f32) * 3).to(torch::kHalf);
    const auto q = foxburrow::fp8::quantize_rows_s8(x);
    const auto product = at::matmul(q.x_fp8.to(torch::kFloat) * q.scale.unsqueeze(1), w_dense.t()) + bias.to(torch::kFloat);
    const auto h = product.to(torch::kHalf).to(torch::kFloat).reshape({m, n / 128, 2, 64});
    const auto geglu_ref = (h.select(2, 0) * at::gelu(h.select(2, 1))).reshape({m, n / 2});
    const auto ordered = foxburrow::nn::LinearImpl::deinterleave_geglu_(product);
    const auto within = [](const torch::Tensor& got, const torch::Tensor& ref, float tolerance) {
        return got.defined() && got.sizes() == ref.sizes() &&
               (got.to(torch::kFloat) - ref).abs().max().item<float>() <= tolerance * ref.abs().max().item<float>();
    };
    const bool fused = within(lin->forward_fused(x, torch::Tensor{}, true), geglu_ref, 2e-3f);
    const bool plain = within(lin->forward(x), ordered, 2e-3f);
    bool trained = false;
    {
        foxburrow::train::StageThreadAutograd step;
        torch::AutoGradMode grad(true);
        // (Disarmed however the block leaves: set to 0, not restored -- nothing in this tool
        // arms them before, and train_autograd has no getter.)
        struct ArmedChecks {
            ArmedChecks() { foxburrow::train::set_kernel_checks(1); }
            ~ArmedChecks() { foxburrow::train::set_kernel_checks(0); }
        } armed;
        const auto xt = x.clone().requires_grad_(true);
        const auto y = lin->forward(xt);   // [value | gate]
        const auto upstream = torch::randn({m, n}, f32).to(torch::kHalf);
        y.backward(upstream);
        const auto dx = at::matmul(upstream.to(torch::kFloat), lin->true_weight_fp32());
        trained = within(y.detach(), ordered, 2e-3f) && xt.grad().defined() && within(xt.grad(), dx, 2e-3f);
    }
    const bool ok = weight_bytes && fused && plain && trained;
    char name[96];
    std::snprintf(name, sizeof name, "s8 geglu linear %ldx%ldx%ld", static_cast<long>(m), static_cast<long>(n),
                  static_cast<long>(k));
    std::printf("%-40s %s  dense weight %s, fused geglu %s, [value | gate] %s, training %s\n", name,
                ok ? "ok  " : "FAIL", weight_bytes ? "byte-identical" : "DIFFERS", fused ? "ok" : "BAD",
                plain ? "ok" : "BAD", trained ? "ok" : "BAD");
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::atoi(argv[1]) : 0;
    foxburrow::hold_card_for_tool(index);   // (one process per card, before its first context)
    foxburrow::sdxl_fp8::configure(true, argc > 2 ? argv[2] : "");
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    torch::NoGradGuard no_grad;
    // The references are fp32 convolutions: not TF32, which cuDNN would otherwise use.
    at::globalContext().setAllowTF32CuDNN(false);
    at::globalContext().setAllowTF32CuBLAS(false);
    for (const bool int8 : {false, true}) {
        torch::manual_seed(11);
        for (const double gamma : {1.0, 4.0, 0.05}) {
            check_group_norm(device, 2, 320, 128, 128, 1.0, gamma, int8);
            check_group_norm(device, 2, 640, 64, 64, 3.0, gamma, int8);
            check_group_norm(device, 2, 2560, 32, 32, 0.5, gamma, int8);
        }
        check_group_norm(device, 1, 960, 125, 93, 2.0, 1.0, int8);   // odd sizes, one sample
        check_conv(device, 2, 320, 320, 128, 128, false, int8);
        check_conv(device, 2, 320, 320, 128, 128, false, int8, 2);   // the down path's stride 2
        check_conv(device, 2, 640, 640, 45, 90, false, int8, 2);     // odd input: 45 -> 23
        check_conv(device, 1, 640, 640, 63, 47, false, int8, 2);
        check_conv(device, 2, 320, 640, 64, 64, false, int8);
        check_conv(device, 2, 2560, 1280, 32, 32, false, int8);
        check_conv(device, 2, 640, 640, 64, 64, true, int8);
        check_conv(device, 2, 1280, 1280, 32, 32, true, int8);
        check_conv(device, 1, 960, 320, 125, 93, false, int8);        // odd sizes: partial tiles, borders
        check_conv(device, 2, 320, 320, 7, 5, true, int8);            // smaller than one tile
        check_modules(device, 640, 640, 64, 64, int8);
        check_modules(device, 1920, 1280, 32, 32, int8);
        check_modules(device, 320, 320, 128, 128, int8);
    }
    for (const bool int8 : {false, true}) {
        check_conv_broadcast(device, 2, 640, 1280, 32, 32, int8);
        check_conv_broadcast(device, 2, 320, 320, 125, 93, int8);   // partial tiles, a tile spanning two samples
    }
    check_upsample_conv(device, 1280, 32, 32, 64, 64);
    check_upsample_conv(device, 640, 23, 45, 45, 90);    // odd target: not 2x everywhere
    check_upsample_conv(device, 640, 64, 48, 128, 96);
    check_geglu_amax(device, 8192, 640, 5120, false);
    check_geglu_amax(device, 2048, 1280, 10240, false);
    check_geglu_amax(device, 77, 1280, 10240, false);     // partial tiles
    check_geglu_amax(device, 1024, 640, 5120, true);      // overflow to Inf in the output
    check_layer_norm(device, 2 * 4096, 640, 1.0);
    check_layer_norm(device, 2 * 1024, 1280, 3.0);
    check_layer_norm(device, 2 * 1023, 1280, 0.05);       // odd rows, small spread
    check_layer_norm(device, 2 * 16384, 640, 20.0);
    check_layer_norm(device, 2 * 512, 640, 1.0, /*special=*/true);
    check_rows_s8(device, 8192, 640);
    check_rows_s8(device, 2047, 1280);
    check_s8_gemm(device, 8192, 1280, 1280);
    check_s8_gemm(device, 4095, 5120, 640);      // partial M tile
    check_s8_gemm(device, 77, 2560, 1280);
    check_s8_linear(device, 4096, 1280, 1280);
    check_s8_linear(device, 77, 640, 640);
    check_s8_geglu_linear(device, 2048, 5120, 640);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
