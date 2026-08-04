#include "foxburrow/nvfp4_native.hpp"

#include <ATen/BlasBackend.h>
#include <ATen/ops/_scaled_mm_v2.h>

#include "foxburrow/nvfp4.hpp"

#include <spdlog/spdlog.h>

#include <cuda_runtime.h>

#include <mutex>
#include <exception>
#include <unordered_map>
#include <vector>

namespace foxburrow::nvfp4 {

namespace {

constexpr double kE2M1Max = 6.0;     // largest magnitude representable in fp4 e2m1
constexpr double kE4M3Max = 448.0;   // largest magnitude in the fp8 block scale
constexpr int64_t kBlock  = 16;      // NVFP4 block size

std::mutex g_caps_mu;
std::unordered_map<int, bool> g_caps_cache;

bool device_supports_nvfp4(int device_idx) {
    {
        std::lock_guard lk(g_caps_mu);
        auto it = g_caps_cache.find(device_idx);
        if (it != g_caps_cache.end()) return it->second;
    }
    cudaDeviceProp prop{};
    bool ok = false;
    if (cudaGetDeviceProperties(&prop, device_idx) == cudaSuccess) {
        // NVFP4 tensor cores land with Blackwell: sm_100 (datacentre) and
        // sm_120 (5080/5090). Ada (sm_89) has fp8 but no fp4.
        ok = (prop.major >= 10);
    }
    std::lock_guard lk(g_caps_mu);
    g_caps_cache[device_idx] = ok;
    return ok;
}

// Quantise fp32 magnitudes to the fp4 e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6} and
// pack two values per byte, low nibble first -- the ordering ComfyUI's unpack
// assumes (HIGH nibble = even column) read from the other side.
at::Tensor pack_e2m1(const at::Tensor& x /* [M,K] fp32, already scaled */) {
    static const float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto grid = torch::from_blob(const_cast<float*>(kGrid), {8},
                                 torch::TensorOptions().dtype(torch::kFloat32))
                    .clone().to(x.device());

    auto sign = (x < 0).to(torch::kLong) * 8;          // sign bit is 0b1000
    auto mag  = x.abs().clamp(0.0, kE2M1Max);

    // Nearest grid point: midpoints between consecutive levels.
    auto mid = ((grid.narrow(0, 0, 7) + grid.narrow(0, 1, 7)) / 2).contiguous();
    auto idx = torch::searchsorted(mid, mag.reshape({-1}).contiguous()).reshape(mag.sizes());
    auto code = (idx + sign).to(torch::kUInt8);        // [M,K] nibble values 0..15

    // Only the column count is needed for the even/odd nibble split; the row
    // count was read into an `M` that nothing used.
    const int64_t K = code.size(1);
    auto even = code.narrow(1, 0, K).slice(1, 0, K, 2);   // columns 0,2,4,...
    auto odd  = code.narrow(1, 0, K).slice(1, 1, K, 2);   // columns 1,3,5,...
    // HIGH nibble = even column, LOW = odd, matching dequant_nvfp4_to_bf16.
    return (even.to(torch::kInt32) * 16 + odd.to(torch::kInt32)).to(torch::kUInt8).contiguous();
}

// ComfyUI float.to_blocked(): pad rows to 128 / cols to 4, then rearrange into
// (32,16) tiles. The hardware wants the scales in exactly this layout when told
// SwizzleType::SWIZZLE_32_4_4.
at::Tensor to_blocked(const at::Tensor& scale /* [rows, cols] */) {
    const int64_t rows = scale.size(0), cols = scale.size(1);
    const int64_t nrb = (rows + 127) / 128;
    const int64_t ncb = (cols + 3) / 4;
    const int64_t prows = nrb * 128, pcols = ncb * 4;

    auto padded = scale;
    if (rows != prows || cols != pcols) {
        padded = torch::zeros({prows, pcols}, scale.options());
        padded.narrow(0, 0, rows).narrow(1, 0, cols).copy_(scale);
    }
    return padded.view({nrb, 128, ncb, 4})
                 .permute({0, 2, 1, 3})
                 .reshape({-1, 4, 32, 4})
                 .transpose(1, 2)
                 .reshape({prows, pcols})
                 .contiguous();
}

struct QuantNvfp4 {
    at::Tensor packed;        // [M, K/2] uint8
    at::Tensor block_scale;   // fp8_e4m3, blocked/swizzled
    at::Tensor global_scale;  // [1] fp32
};

// Dynamic activation quantisation, mirroring ComfyUI's
// stochastic_round_quantize_nvfp4_block but with round-to-nearest: the block
// scale absorbs the block's amax, the global scale keeps those block scales
// inside e4m3's range.
QuantNvfp4 dynamic_quant_bf16_to_nvfp4(const at::Tensor& x_bf16) {
    const int64_t K = x_bf16.size(-1);
    TORCH_CHECK(K % kBlock == 0, "nvfp4: K=", K, " must be a multiple of ", kBlock);

    // Fused CUDA path: the whole per-element quant+pack in two passes over the
    // activation instead of the ~10-op ATen chain that made NVFP4 slower than
    // fp8. Returns the packed weights, the UNswizzled [M,NB] e4m3 block scale
    // and the fp32 global scale; only the small block-scale swizzle stays in
    // ATen (to_blocked), which is cheap relative to the [M,K] activation.
    if (x_bf16.is_cuda() && x_bf16.scalar_type() == torch::kBFloat16) {
        auto [packed, bs, global_scale] = quant_activation_cuda(x_bf16);
        return { packed, to_blocked(bs), global_scale };
    }

    // Reference fallback (CPU / non-bf16): identical numerics via ATen ops.
    auto x = x_bf16.reshape({-1, K}).to(torch::kFloat32);
    const int64_t M = x.size(0), NB = K / kBlock;

    auto blocks = x.view({M, NB, kBlock});
    auto amax   = blocks.abs().amax(-1);                          // [M, NB]

    // Global scale chosen so the largest block scale lands at e4m3's ceiling.
    auto gmax = amax.max().clamp_min(1e-12);
    auto global_scale = (gmax / (kE2M1Max * kE4M3Max)).reshape({1});

    auto bs = (amax / kE2M1Max / global_scale).clamp(0.0, kE4M3Max)
                  .to(c10::kFloat8_e4m3fn);                        // [M, NB]
    auto bs_f = bs.to(torch::kFloat32).clamp_min(1e-12);

    auto scaled = blocks / (global_scale * bs_f).unsqueeze(-1);
    auto packed = pack_e2m1(scaled.reshape({M, K}).nan_to_num());

    return { packed, to_blocked(bs), global_scale };
}

}  // namespace

bool has_nvfp4_tensorcores(torch::Device device) {
    if (!device.is_cuda()) return false;
    return device_supports_nvfp4(device.index());
}

at::Tensor nvfp4_linear_native(const at::Tensor&, const at::Tensor&,
                               const at::Tensor&, const at::Tensor&, const at::Tensor&);

namespace {
// Native-path trust, decided once per process on real weights.
//
// A wrong scale layout here does not throw -- it returns plausible-looking
// numbers that are simply wrong, which is precisely how the blocked-scale bug
// behaved (featureless output, sharpness 8 vs 879, no error anywhere). So the
// first call checks the hardware GEMM against the software dequant and, if they
// disagree, permanently falls back rather than quietly generating mush.
std::once_flag g_verify_once;
bool g_native_ok = true;

void verify_native_once(const at::Tensor& w_fp4, const at::Tensor& w_block_scale,
                        const at::Tensor& w_global_scale) {
    std::call_once(g_verify_once, [&] {
        try {
            const int64_t N = w_fp4.size(0), K = w_fp4.size(1) * 2;
            const int64_t M = 16;
            auto x = torch::randn({M, K},
                torch::TensorOptions().device(w_fp4.device()).dtype(torch::kBFloat16));

            auto got = nvfp4_linear_native(x, w_fp4, w_block_scale, w_global_scale, torch::Tensor{});

            // Reference: dequantise the weights and use an ordinary GEMM. Slow,
            // but it is the path we already trust.
            auto w_bf16 = foxburrow::dequant_nvfp4_to_bf16(
                w_fp4, w_block_scale, w_global_scale.to(torch::kFloat32).item<float>(),
                K, /*blocked_scale=*/true);
            auto want = at::matmul(x.to(torch::kFloat32), w_bf16.to(torch::kFloat32).t());

            auto a = got.to(torch::kFloat32).flatten();
            auto b = want.flatten();
            const double cosine =
                (a.dot(b) / (a.norm() * b.norm() + 1e-12)).item<double>();

            // fp4 is a coarse grid and the activation quant is lossy, so exact
            // agreement is not the bar -- direction is. A correct GEMM lands well
            // above 0.99; a mis-read scale layout collapses toward 0.
            g_native_ok = (cosine > 0.97);
            if (g_native_ok) {
                spdlog::info("[nvfp4] native GEMM verified against dequant "
                             "(cosine {:.5f}) on {}x{}", cosine, N, K);
            } else {
                spdlog::error("[nvfp4] native GEMM DISAGREES with dequant "
                              "(cosine {:.5f}) — falling back to software dequant. "
                              "Weights stay packed; expect the slower path.", cosine);
            }
        } catch (const std::exception& e) {
            g_native_ok = false;
            spdlog::error("[nvfp4] native GEMM unavailable ({}) — using dequant", e.what());
        }
    });
}
}  // namespace

bool native_gemm_trusted() { return g_native_ok; }

// One-shot latch so a caller can ask the NEXT nvfp4 GEMM on this thread to
// self-check its quantiser. thread_local: each lane probes its own call.
namespace { thread_local bool t_nvfp4_probe = false; }
void nvfp4_probe_arm()  { t_nvfp4_probe = true; }
bool nvfp4_probe_take() { const bool v = t_nvfp4_probe; t_nvfp4_probe = false; return v; }

// The raw hardware path. Called directly by the verifier: routing it through
// nvfp4_linear() would re-enter std::call_once from inside its own callback,
// which deadlocks -- the text encode hung on its first Linear and the job sat
// unplaceable until the stall watchdog killed it.
at::Tensor nvfp4_linear_native(const at::Tensor& x_bf16,
                               const at::Tensor& w_fp4,
                               const at::Tensor& w_block_scale,
                               const at::Tensor& w_global_scale,
                               const at::Tensor& bias)
{
    TORCH_CHECK(x_bf16.dim() >= 2, "nvfp4_linear: input must be rank >= 2");
    TORCH_CHECK(w_fp4.dim() == 2,  "nvfp4_linear: weight must be 2-D");

    const auto orig_sizes = x_bf16.sizes().vec();
    const int64_t K = orig_sizes.back();
    const int64_t N = w_fp4.size(0);
    TORCH_CHECK(w_fp4.size(1) * 2 == K,
                "nvfp4_linear: packed weight in-dim ", w_fp4.size(1) * 2,
                " != input last dim ", K);

    auto q = dynamic_quant_bf16_to_nvfp4(x_bf16);

    // SPLIT QUANT FROM GEMM.
    //
    // Two identical forwards diverge at block 0, and inside it only ff_out
    // (K=16384) and a2v's to_out0 (K=2048) move — attn1/attn2 to_out0 (K=4096)
    // are bit-exact, as are rms_norm, the affine modulation, v2a and ff_in. All
    // of them go through THIS function, so the difference is shape-dependent and
    // sits either in the dynamic activation quantiser or in _scaled_mm_v2.
    //
    // The quantiser is the one with a per-tensor scale: a single float derived
    // from an atomicMax over the whole activation, which every element is then
    // divided by. If it differs between two calls on identical input, every
    // output shifts together — which is what a max-abs-diff of 0.719 against a
    // mean element magnitude of ~0.55 looks like, and is far too large to be
    // GEMM accumulation-order noise.
    if (nvfp4_probe_take()) {
        auto q2 = dynamic_quant_bf16_to_nvfp4(x_bf16);
        const double dg = (q.global_scale.to(torch::kFloat32)
                           - q2.global_scale.to(torch::kFloat32))
                              .abs().max().item<double>();
        const double db = (q.block_scale.to(torch::kFloat32)
                           - q2.block_scale.to(torch::kFloat32))
                              .abs().max().item<double>();
        const double dp = (q.packed.to(torch::kInt32)
                           - q2.packed.to(torch::kInt32))
                              .abs().max().item<double>();
        const double gs = q.global_scale.to(torch::kFloat32).item<double>();
        spdlog::log((dg > 0.0 || db > 0.0 || dp > 0.0) ? spdlog::level::warn
                                                       : spdlog::level::info,
                    "[nvfp4-det] M={} K={} global_scale={:.9e} | dglobal={:.3e} "
                    "dblock={:.3e} dpacked={:.3e} {}",
                    x_bf16.numel() / K, K, gs, dg, db, dp,
                    (dg > 0.0 || db > 0.0 || dp > 0.0) ? "QUANT NON-DETERMINISTIC"
                                                       : "quant reproducible");
    }

    // Both operands are reinterpreted as the packed fp4 type. The bytes are
    // unchanged -- this only tells the GEMM how to read them.
    auto a = q.packed.view(c10::kFloat4_e2m1fn_x2);
    auto b = w_fp4.view(c10::kFloat4_e2m1fn_x2).t();   // (K, N) column-major, no copy

    std::optional<at::Tensor> bias_opt;
    if (bias.defined() && bias.numel() > 0)
        bias_opt = bias.scalar_type() == torch::kBFloat16 ? bias : bias.to(torch::kBFloat16);

    using at::blas::ScalingType;
    using at::blas::SwizzleType;

    // Two-level scaling, block then tensor, for each operand. The weight's block
    // scales are passed in the layout they were STORED in -- swizzled -- which is
    // what SWIZZLE_32_4_4 means.
    std::vector<at::Tensor> scale_a{ q.block_scale, q.global_scale };
    std::vector<at::Tensor> scale_b{ w_block_scale,
                                     w_global_scale.to(torch::kFloat32).reshape({1}) };
    std::vector<int64_t> recipe{ static_cast<int64_t>(ScalingType::BlockWise1x16),
                                 static_cast<int64_t>(ScalingType::TensorWise) };
    std::vector<int64_t> swizzle{ static_cast<int64_t>(SwizzleType::SWIZZLE_32_4_4),
                                  static_cast<int64_t>(SwizzleType::NO_SWIZZLE) };

    auto out = at::_scaled_mm_v2(
        a, b,
        scale_a, recipe, swizzle,
        scale_b, recipe, swizzle,
        bias_opt,
        /*out_dtype=*/torch::kBFloat16,
        /*contraction_dim=*/{},
        /*use_fast_accum=*/false);

    auto out_sizes = orig_sizes;
    out_sizes.back() = N;
    return out.reshape(out_sizes);
}


at::Tensor nvfp4_linear(const at::Tensor& x_bf16,
                        const at::Tensor& w_fp4,
                        const at::Tensor& w_block_scale,
                        const at::Tensor& w_global_scale,
                        const at::Tensor& bias)
{
    verify_native_once(w_fp4, w_block_scale, w_global_scale);
    if (g_native_ok)
        return nvfp4_linear_native(x_bf16, w_fp4, w_block_scale, w_global_scale, bias);

    // Verified-bad or unavailable: dequantise and use the ordinary GEMM.
    const int64_t K = w_fp4.size(1) * 2;
    auto w_bf16 = foxburrow::dequant_nvfp4_to_bf16(
        w_fp4, w_block_scale, w_global_scale.to(torch::kFloat32).item<float>(),
        K, /*blocked_scale=*/true).to(x_bf16.scalar_type());
    auto y = at::matmul(x_bf16, w_bf16.t());
    if (bias.defined() && bias.numel() > 0) y = y + bias.to(y.scalar_type());
    return y;
}

}  // namespace foxburrow::nvfp4
