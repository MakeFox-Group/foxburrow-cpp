// convrot_check — the int8-ConvRot row quantiser has TWO kernels: the whole-row
// shared-memory fast path and the grouped two-pass path used when a row will not
// fit the device's opt-in dynamic smem (the 32B text encoder's K = 25600
// down_proj on sm_120). They must produce byte-identical int8 and bit-identical
// scales. This runs both on the same random rows and diffs them, and checks
// both against a scalar CPU reference of the same arithmetic.
//
// Needs a CUDA device. Exit 0 = pass.

#include "foxburrow/card_lock.hpp"
#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

// Radix-4 butterfly, EXACTLY the kernel's butterfly4 (int8_convrot.cu):
// n_i = s - 2*o_{3-i} with s = sum of the four, via fmaf. Same operation
// order so the reference is bit-comparable, not merely mathematically equal.
void butterfly4(float& o0, float& o1, float& o2, float& o3) {
    const float s  = o0 + o1 + o2 + o3;
    const float n0 = std::fmaf(-2.0f, o3, s);
    const float n1 = std::fmaf(-2.0f, o2, s);
    const float n2 = std::fmaf(-2.0f, o1, s);
    const float n3 = std::fmaf(-2.0f, o0, s);
    o0 = n0; o1 = n1; o2 = n2; o3 = n3;
}

// Scalar reference: per 256-group Kronecker transform, /16 normalisation,
// row absmax -> scale = absmax/127 (floored), rint (half-to-even), clamp.
void reference_rows(const torch::Tensor& x_f32, torch::Tensor& q_out, torch::Tensor& s_out) {
    const int64_t M = x_f32.size(0), K = x_f32.size(1);
    auto xa = x_f32.accessor<float, 2>();
    auto qa = q_out.accessor<int8_t, 2>();
    auto sa = s_out.accessor<float, 2>();
    std::vector<float> row(K);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < K; ++i) row[i] = xa[m][i];
        for (int stride = 1; stride <= 64; stride <<= 2) {
            for (int64_t g = 0; g < K / 256; ++g) {
                for (int r = 0; r < 64; ++r) {
                    const int lo = r % stride, hi = r / stride;
                    const int64_t base = g * 256 + hi * (stride << 2) + lo;
                    butterfly4(row[base], row[base + stride], row[base + 2 * stride], row[base + 3 * stride]);
                }
            }
        }
        float amax = 0.0f;
        for (int64_t i = 0; i < K; ++i) { row[i] *= (1.0f / 16.0f); amax = std::fmax(amax, std::fabs(row[i])); }
        const float s = std::fmax(amax / 127.0f, 1e-30f);
        sa[m][0] = s;
        const float inv = 1.0f / s;
        for (int64_t i = 0; i < K; ++i) {
            const float v = std::fmin(std::fmax(std::nearbyint(row[i] * inv), -128.0f), 127.0f);
            qa[m][i] = static_cast<int8_t>(v);
        }
    }
}

int check_one(int64_t M, int64_t K, c10::ScalarType dt, bool fast_path_possible) {
    torch::manual_seed(1234 + K);
    auto x = torch::randn({M, K}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
    // A few extreme rows so rounding-at-.5 and clamp paths are exercised.
    x.index_put_({0}, x.index({0}) * 1000.0f);
    x.index_put_({1}, torch::zeros({K}, x.options()));
    auto xd = x.to(dt);

    // Grouped path (forced).
    foxburrow::int8cr::set_convrot_force_grouped(true);
    auto [qg, sg] = foxburrow::int8cr::rotate_and_quantize_rows(xd);
    torch::cuda::synchronize();
    foxburrow::int8cr::set_convrot_force_grouped(false);

    // Reference from the SAME (dtype-rounded) input the kernels saw.
    auto x_ref = xd.to(torch::kFloat32).cpu().contiguous();
    auto q_ref = torch::empty({M, K}, torch::kInt8);
    auto s_ref = torch::empty({M, 1}, torch::kFloat32);
    reference_rows(x_ref, q_ref, s_ref);

    int fails = 0;
    {
        auto qd = (qg.cpu().to(torch::kInt32) - q_ref.to(torch::kInt32)).abs();
        const int64_t bad = qd.gt(1).sum().item<int64_t>();          // >1 LSB is a real bug
        const int64_t off1 = qd.eq(1).sum().item<int64_t>();          // 1 LSB = fp reassociation at a rounding edge
        const double smax = (sg.cpu() - s_ref).abs().max().item<double>();
        std::printf("  grouped vs ref  K=%-6lld %-9s  >1LSB=%lld  1LSB=%lld  scale|d|max=%.3g\n",
                    (long long)K, c10::toString(dt), (long long)bad, (long long)off1, smax);
        if (bad != 0) fails++;
    }
    if (fast_path_possible) {
        auto [qf, sf] = foxburrow::int8cr::rotate_and_quantize_rows(xd);
        torch::cuda::synchronize();
        const int64_t qdiff = (qf.cpu().to(torch::kInt32) - qg.cpu().to(torch::kInt32)).abs().gt(0).sum().item<int64_t>();
        const double sdiff = (sf.cpu() - sg.cpu()).abs().max().item<double>();
        std::printf("  fast vs grouped K=%-6lld %-9s  q-mismatch=%lld  scale|d|max=%.3g\n",
                    (long long)K, c10::toString(dt), (long long)qdiff, sdiff);
        // Same butterflies in the same order per element; both then multiply by
        // 1/16 and by 1/s. Identical inputs -> identical outputs is the contract.
        if (qdiff != 0 || sdiff != 0.0) fails++;
    }
    return fails;
}

// The rows cuBLASLt's int8 GEMM wants (a multiple of 32) are made where the activation is quantised, for every
// row count alike (plan design E20): the rows past M are zeros, the rows before them are what an unpadded
// quantisation gives, and a linear over M rows gives, row for row, what a linear over those rows alone gives
// whether M is a multiple of 32 or not.
int check_row_pad(int64_t K, c10::ScalarType dt) {
    constexpr int64_t kAligned = 64, kUnaligned = 65, kOutputs = 96, kAlign = 32;
    torch::manual_seed(4321 + K);
    const auto options = torch::TensorOptions().device(torch::kCUDA);
    const auto x = torch::randn({kUnaligned, K}, options.dtype(torch::kFloat32)).to(dt);
    int fails = 0;
    {
        auto [plain, plain_scale] = foxburrow::int8cr::rotate_and_quantize_rows(x);
        auto [padded, padded_scale] = foxburrow::int8cr::rotate_and_quantize_rows(x, foxburrow::int8cr::kGroupSize, kAlign);
        torch::cuda::synchronize();
        const int64_t rows = padded.size(0);
        const bool shape = rows == (kUnaligned + kAlign - 1) / kAlign * kAlign && padded_scale.size(0) == kUnaligned;
        const int64_t differ = shape ? padded.narrow(0, 0, kUnaligned).ne(plain).sum().item<int64_t>() : -1;
        const int64_t nonzero = shape ? padded.narrow(0, kUnaligned, rows - kUnaligned).ne(0).sum().item<int64_t>() : -1;
        const int64_t scales = shape ? padded_scale.ne(plain_scale).sum().item<int64_t>() : -1;
        std::printf("  padded rows     K=%-6lld %-9s  rows=%lld  q-mismatch=%lld  pad-nonzero=%lld  scale-mismatch=%lld\n",
                    (long long)K, c10::toString(dt), (long long)rows, (long long)differ, (long long)nonzero,
                    (long long)scales);
        if (!shape || differ != 0 || nonzero != 0 || scales != 0) fails++;
    }
    {
        const auto weight = torch::randint(-127, 128, {kOutputs, K}, options.dtype(torch::kInt8));
        const auto weight_scale = torch::rand({kOutputs}, options.dtype(torch::kFloat32)) * 0.01f + 0.001f;
        const auto whole = foxburrow::int8cr::int8_convrot_linear(x, weight, weight_scale, torch::Tensor{});
        const auto aligned = foxburrow::int8cr::int8_convrot_linear(x.narrow(0, 0, kAligned).contiguous(), weight,
                                                                   weight_scale, torch::Tensor{});
        torch::cuda::synchronize();
        // (bit for bit: the two are compared as the integers their formats store)
        const auto bits = [](const torch::Tensor& t) {
            return t.contiguous().view(t.element_size() == 2 ? torch::kInt16 : torch::kInt32);
        };
        const int64_t differ = bits(whole.narrow(0, 0, kAligned)).ne(bits(aligned)).sum().item<int64_t>();
        std::printf("  linear, 65 rows against its first 64  K=%-6lld %-9s  bit-mismatch=%lld\n", (long long)K,
                    c10::toString(dt), (long long)differ);
        if (differ != 0) fails++;
    }
    return fails;
}

}  // namespace

namespace {

// The NVFP4 quantiser's block scales at whole 128 x 4 tiles (plan design E20): the packed values and the global
// scale are the unpadded quantisation's, the scales inside [M, NB] are its scales byte for byte, and every
// scale past them is zero, whether the columns are whole tiles (K = 2048: 128 blocks) or not (K = 2080: 130).
int check_scale_tiles(int64_t M, int64_t K) {
    torch::manual_seed(977 + M + K);
    const auto x = torch::randn({M, K}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32)).to(torch::kBFloat16);
    const auto [packed, scale, global] = foxburrow::nvfp4::quant_activation_cuda(x);
    foxburrow::nvfp4::ScaleTiles tiles;
    const auto [tiled_packed, tiled_scale, tiled_global] = foxburrow::nvfp4::quant_activation_cuda(x, &tiles);
    torch::cuda::synchronize();
    const int64_t blocks = scale.size(1), rows = (M + 127) / 128 * 128, columns = (blocks + 3) / 4 * 4;
    const bool shape = scale.size(0) == M && tiled_scale.size(0) == rows && tiled_scale.size(1) == columns &&
                       tiles.row_tiles.value() == rows / 128 && tiles.column_tiles.value() == columns / 4;
    int64_t packed_differ = -1, inside_differ = -1, outside_nonzero = -1, global_differ = -1;
    if (shape) {
        // (the scales compared as the bytes they are)
        const auto plain_bytes = scale.view(torch::kUInt8), tiled_bytes = tiled_scale.view(torch::kUInt8);
        packed_differ = tiled_packed.ne(packed).sum().item<int64_t>();
        global_differ = tiled_global.ne(global).sum().item<int64_t>();
        inside_differ = tiled_bytes.narrow(0, 0, M).narrow(1, 0, blocks).ne(plain_bytes).sum().item<int64_t>();
        outside_nonzero = tiled_bytes.ne(0).sum().item<int64_t>() - tiled_bytes.narrow(0, 0, M).narrow(1, 0, blocks).ne(0).sum().item<int64_t>();
    }
    std::printf("  nvfp4 scale tiles  M=%-4lld K=%-5lld  scales [%lld, %lld]  packed-mismatch=%lld  global-mismatch=%lld  "
                "scale-mismatch=%lld  pad-nonzero=%lld\n",
                (long long)M, (long long)K, (long long)rows, (long long)columns, (long long)packed_differ,
                (long long)global_differ, (long long)inside_differ, (long long)outside_nonzero);
    return shape && packed_differ == 0 && global_differ == 0 && inside_differ == 0 && outside_nonzero == 0 ? 0 : 1;
}

}  // namespace

int main() {
    if (!torch::cuda::is_available()) { std::printf("no CUDA device; skipping\n"); return 0; }
    foxburrow::hold_card_for_tool(0);   // (the current device: one process per card, before its first context)
    int fails = 0;
    // K values: a VAE-sized row (fits), the H3 MLP down_proj (K=25600, whole-row
    // needs 100 KiB -- over sm_120's opt-in cap, so fast path is not attempted
    // there), and a couple of odd multiples of 256.
    for (c10::ScalarType dt : {c10::ScalarType::BFloat16, c10::ScalarType::Half, c10::ScalarType::Float}) {
        fails += check_one(37, 8192,  dt, /*fast_path_possible=*/true);
        fails += check_one(37, 4096,  dt, true);
        fails += check_one(37, 5120,  dt, true);
        fails += check_one(9,  25600, dt, false);
    }
    for (c10::ScalarType dt : {c10::ScalarType::BFloat16, c10::ScalarType::Half}) fails += check_row_pad(5120, dt);
    for (const int64_t rows : {128, 130})
        for (const int64_t width : {2048, 2080}) fails += check_scale_tiles(rows, width);
    std::printf(fails ? "convrot_check: FAIL (%d)\n" : "convrot_check: OK\n", fails);
    return fails ? 1 : 0;
}
