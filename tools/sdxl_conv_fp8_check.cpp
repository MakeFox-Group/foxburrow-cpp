// sdxl_conv_fp8_check — [sdxl] fp8_conv's two kernels against references, on a CUDA card
// with e4m3 tensor cores (sm_89+). A GUARD: non-zero exit on failure.
//
// group_norm_silu_nhwc_fp8: its bytes must be exactly e4m3(v / scale) of group_norm_nhwc's
// fp16 SiLU output v (the same values, one rounding more), and the scale must cover every
// |v| (nothing saturates beyond fp16's last-ulp rounding).
// sdxl_fp8::conv: against conv2d in fp32 of the same e4m3 operands, scales, bias and
// residual, within the kernel's fp32 accumulation and fp16 output rounding.
//
// sdxl_conv_fp8_check [cuda index] [kernel table]
#include "foxburrow/group_norm_nhwc.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <cstdlib>

namespace {

int failures = 0;
constexpr auto kChannelsLast = at::MemoryFormat::ChannelsLast;

void check_group_norm(const torch::Device& device, int64_t n, int64_t c, int64_t h, int64_t w, double spread,
                      double gamma) {
    const auto half = torch::TensorOptions().dtype(torch::kHalf).device(device);
    const auto x = (torch::randn({n, c, h, w}, half.dtype(torch::kFloat)) * spread + 0.3)
                       .to(half).contiguous(kChannelsLast);
    const auto weight = (torch::randn({c}, half.dtype(torch::kFloat)) * gamma).to(half);
    const auto bias = (torch::randn({c}, half.dtype(torch::kFloat)) * 0.5).to(half);
    const auto [q, scale] = foxburrow::fused::group_norm_silu_nhwc_fp8(x, weight, bias, 32, 1e-5);
    const auto v = foxburrow::fused::group_norm_nhwc(x, weight, bias, 32, 1e-5, true).to(torch::kFloat);
    const float s = scale.item<float>();
    // (By the [1] device tensor: a true division, as the kernel's. Dividing by the float
    // multiplies by its reciprocal, which differs in the last bit and flips rare ties.)
    const auto expected = (v / scale).clamp(-448, 448).to(torch::kFloat8_e4m3fn).contiguous(kChannelsLast);
    const auto got = q.contiguous(kChannelsLast);
    const bool same = got.sizes() == expected.sizes() &&
                      torch::equal(got.view(torch::kUInt8), expected.view(torch::kUInt8));
    if (!same)
        std::printf("  %ld of %ld bytes differ\n",
                    static_cast<long>(got.view(torch::kUInt8).ne(expected.view(torch::kUInt8)).sum().item<int64_t>()),
                    static_cast<long>(got.numel()));
    const float peak = v.abs().max().item<float>();
    // The bound is the stored values' (to the fp32 divide's last bit).
    const bool covered = peak <= s * 448.0f * (1.0f + 1e-6f);
    const bool tight = peak >= s * 448.0f * 0.25f;   // (a bound far above the peak wastes range)
    char name[96];
    std::snprintf(name, sizeof name, "gn+silu fp8 %ldx%ldx%ldx%ld g%.1f", static_cast<long>(n),
                  static_cast<long>(c), static_cast<long>(h), static_cast<long>(w), gamma);
    std::printf("%-40s %s  peak=%.4f bound=%.4f%s%s\n", name, same && covered ? "ok  " : "FAIL", peak, s * 448.0f,
                same ? "" : "  BYTES DIFFER", tight ? "" : "  (loose)");
    if (!same || !covered) ++failures;
}

// The promote's quantise ([Cout, Cin, k, k] -> e4m3 [Cout, k, k, Cin] and [Cout] scales) as
// the torch expression the host check holds it to.
std::pair<torch::Tensor, torch::Tensor> quantise_weight(const torch::Tensor& weight) {
    const auto fp32 = weight.to(torch::kFloat32);
    const auto maximum = fp32.abs().amax({1, 2, 3});
    const auto scale = torch::where(maximum > 0, maximum / 448.0, torch::ones_like(maximum));
    const auto matrix = (fp32 / scale.view({-1, 1, 1, 1})).clamp(-448, 448).to(torch::kFloat8_e4m3fn)
                            .permute({0, 2, 3, 1}).contiguous();
    return {matrix, scale.contiguous()};
}

void check_conv(const torch::Device& device, int64_t n, int64_t cin, int64_t cout, int64_t h, int64_t w,
                bool residual) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto x = (torch::randn({n, cin, h, w}, f32) * 40).clamp(-448, 448).to(torch::kFloat8_e4m3fn)
                       .contiguous(kChannelsLast);
    const auto x_scale = torch::full({1}, 0.0123f, f32);
    const auto [wq, w_scale] = quantise_weight(torch::randn({cout, cin, 3, 3}, f32) * 0.02);
    const auto bias = (torch::randn({cout}, f32) * 0.1).to(torch::kHalf);
    const auto skip = residual ? torch::randn({n, cout, h, w}, f32).to(torch::kHalf).contiguous(kChannelsLast)
                               : torch::Tensor{};
    auto out = at::empty({n, cout, h, w}, f32.dtype(torch::kHalf), kChannelsLast);
    const bool ran = foxburrow::sdxl_fp8::conv(x, x_scale, wq, w_scale, bias, skip, 1, 1, out);
    // Reference: the same e4m3 values, in fp32.
    const auto xf = x.to(torch::kFloat) * x_scale;
    const auto wf = (wq.to(torch::kFloat) * w_scale.view({-1, 1, 1, 1})).permute({0, 3, 1, 2}).contiguous();
    auto ref = at::conv2d(xf, wf, bias.to(torch::kFloat), {1, 1}, {1, 1});
    // (The kernel rounds the convolution to fp16 before the residual add, as the separate add did.)
    if (residual) ref = ref.to(torch::kHalf).to(torch::kFloat) + skip.to(torch::kFloat);
    const float scale = ref.abs().max().item<float>();
    const float err = ran ? (out.to(torch::kFloat) - ref).abs().max().item<float>() : -1.0f;
    const bool ok = ran && err <= 2e-3f * scale;
    char name[96];
    std::snprintf(name, sizeof name, "conv fp8 %ldx%ld->%ld %ldx%ld%s", static_cast<long>(n), static_cast<long>(cin),
                  static_cast<long>(cout), static_cast<long>(h), static_cast<long>(w), residual ? " +skip" : "");
    std::printf("%-40s %s  max err %.3g of %.3g%s\n", name, ok ? "ok  " : "FAIL", err, scale, ran ? "" : "  REFUSED");
    if (!ok) ++failures;
}

// The modules as the ResBlock wires them: GroupNormImpl::forward_silu_fp8 into an fp8-shelled
// Conv2dImpl::forward_fp8 with the skip as residual, against the same e4m3 values through
// fp32 conv2d -- and, for scale, how far the whole fp8 path lands from the fp16 one.
void check_modules(const torch::Device& device, int64_t cin, int64_t cout, int64_t h, int64_t w) {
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
    const auto fp16 = conv->forward(norm->forward_silu(x)).to(torch::kFloat) + skip.to(torch::kFloat);
    const auto [wq, w_scale] = quantise_weight(dense);
    conv->prepare_fp8_shell();
    conv->weight_fp8.set_data(wq);
    conv->weight_scale.set_data(w_scale);
    const bool eligible = conv->fp8_forward_eligible(x) && norm->uses_nhwc(x);
    const auto [values, scale] = norm->forward_silu_fp8(x);
    const auto got = eligible ? conv->forward_fp8(values, scale, skip).to(torch::kFloat) : torch::Tensor{};
    const auto xf = values.to(torch::kFloat) * scale;
    auto ref = at::conv2d(xf, conv->fp8_dense_weight(torch::kFloat), conv->bias.to(torch::kFloat), {1, 1}, {1, 1});
    ref = ref.to(torch::kHalf).to(torch::kFloat) + skip.to(torch::kFloat);
    const float peak = ref.abs().max().item<float>();
    const float err = eligible ? (got - ref).abs().max().item<float>() : -1.0f;
    const float drift = eligible ? ((got - fp16).abs().mean() / fp16.abs().mean()).item<float>() : -1.0f;
    const bool ok = eligible && err <= 2e-3f * peak;
    char name[96];
    std::snprintf(name, sizeof name, "modules gn->conv %ld->%ld %ldx%ld +skip", static_cast<long>(cin),
                  static_cast<long>(cout), static_cast<long>(h), static_cast<long>(w));
    std::printf("%-40s %s  max err %.3g of %.3g; fp8 vs fp16 mean rel %.2e%s\n", name, ok ? "ok  " : "FAIL", err, peak,
                drift, eligible ? "" : "  NOT ELIGIBLE");
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::atoi(argv[1]) : 0;
    foxburrow::sdxl_fp8::configure(true, argc > 2 ? argv[2] : "");
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    torch::NoGradGuard no_grad;
    torch::manual_seed(11);
    for (const double gamma : {1.0, 4.0, 0.05}) {
        check_group_norm(device, 2, 320, 128, 128, 1.0, gamma);
        check_group_norm(device, 2, 640, 64, 64, 3.0, gamma);
        check_group_norm(device, 2, 2560, 32, 32, 0.5, gamma);
    }
    check_group_norm(device, 1, 960, 125, 93, 2.0, 1.0);   // odd sizes, one sample
    check_conv(device, 2, 320, 320, 128, 128, false);
    check_conv(device, 2, 320, 640, 64, 64, false);
    check_conv(device, 2, 2560, 1280, 32, 32, false);
    check_conv(device, 2, 640, 640, 64, 64, true);
    check_conv(device, 2, 1280, 1280, 32, 32, true);
    check_conv(device, 1, 960, 320, 125, 93, false);        // odd sizes: partial tiles, borders
    check_conv(device, 2, 320, 320, 7, 5, true);            // smaller than one tile
    check_modules(device, 640, 640, 64, 64);
    check_modules(device, 1920, 1280, 32, 32);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
