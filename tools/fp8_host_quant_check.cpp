// fp8_host_quant_check — the fused per-tensor host quantise in
// quantize_sdxl_host_tensor must produce the SAME BYTES as the torch expression
// it replaced (fp32 cast, |x| max, divide by the fp32 scale, clamp, e4m3 cast).
//
// A GUARD (non-zero exit on failure), host-only: torch, no CUDA device. The
// fused pass exists for speed (the old one cost 11-13 s per baked LoRA stack on
// maltose); a promoted model must not change because of it.
//
// Cases: half, bfloat16 and float sources; small (one thread) and large (split)
// tensors; values past the e4m3 range; -0, subnormals, a NaN, a negative NaN,
// +Inf and -Inf maxima, an all-zero tensor. Every case also runs inside the
// funded scratch its own plan declares, as prepare_sdxl_fp8_host runs it: the
// fused pass must fit what plan_sdxl_fp8_tensor reserved.
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/host_storage_claim.hpp"
#include "foxburrow/host_tensor_allocation.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/sdxl_components.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

std::array<torch::Tensor, 2> reference(const torch::Tensor& source) {
    const auto fp32 = source.to(torch::kFloat32);
    const auto maximum = fp32.abs().max().item<double>();
    double scale = maximum > 0 ? maximum / foxburrow::fp8::kE4M3Max : 1;
    if (!(scale > 0)) scale = 1;
    auto scalar = torch::full({1}, scale, source.options().dtype(torch::kFloat32));
    auto matrix = (fp32 / scalar)
        .clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max).to(torch::kFloat8_e4m3fn).contiguous();
    return {matrix, scalar};
}

bool same_bytes(const torch::Tensor& a, const torch::Tensor& b) {
    return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type()
        && (a.nbytes() == 0 || std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0);
}

int failures = 0;

// One quantise as the promote runs it: the matrix's destination handed in as
// `into`, allocations traced. The funded scratch bumps through its slab by the
// same aligned sizes the trace adds up, so traced <= planned is the condition
// for the real pass to fit the scratch prepare_sdxl_fp8_host reserves.
struct Placed {
    std::array<torch::Tensor, 3> values;
    torch::Tensor into;
    std::size_t traced = 0, planned = 0;
};
Placed place(const torch::Tensor& source, const foxburrow::SdxlTuning& tuning) {
    Placed result;
    result.planned = foxburrow::plan_sdxl_fp8_tensor(source, tuning).scratch_bytes;
    result.into = torch::empty(source.sizes(), torch::kFloat8_e4m3fn);
    foxburrow::HostTensorAllocationTraceScope trace;
    result.values = foxburrow::quantize_sdxl_host_tensor(source, tuning, result.into);
    result.traced = trace.allocated_bytes();
    return result;
}

void check(const std::string& name, const torch::Tensor& source) {
    foxburrow::SdxlTuning tuning;
    tuning.fp8_enabled = true;
    tuning.fp8_per_channel = false;
    const auto placed = place(source, tuning);
    const auto expected = reference(source);
    // And without `into`, as any other caller may.
    const auto fused = foxburrow::quantize_sdxl_host_tensor(source, tuning);
    const bool identical = same_bytes(fused[0], expected[0]) && same_bytes(fused[1], expected[1])
        && !fused[2].defined() && placed.values[0].is_same(placed.into) && same_bytes(placed.into, expected[0])
        && same_bytes(placed.values[1], expected[1]) && !placed.values[2].defined();
    const bool fits = placed.traced <= placed.planned;
    std::printf("%-34s %s  scale=%g  allocated=%zu planned=%zu%s\n", name.c_str(), identical && fits ? "ok  " : "FAIL",
                fused[1].item<float>(), placed.traced, placed.planned, fits ? "" : "  OVER PLAN");
    if (!identical || !fits) ++failures;
}

// The torch-expression paths (per-channel scales; dtypes without a fused
// pass) with `into`: the same bytes as without it, within their plan.
void check_torch_path(const std::string& name, const torch::Tensor& source, bool per_channel) {
    foxburrow::SdxlTuning tuning;
    tuning.fp8_enabled = true;
    tuning.fp8_per_channel = per_channel;
    const auto placed = place(source, tuning);
    const auto free = foxburrow::quantize_sdxl_host_tensor(source, tuning);
    bool identical = placed.values[0].is_same(placed.into) && same_bytes(placed.into, free[0])
        && same_bytes(placed.values[1], free[1]) && placed.values[2].defined() == free[2].defined()
        && (!free[2].defined() || same_bytes(placed.values[2], free[2]));
    if (!per_channel) {
        const auto expected = reference(source);
        identical = identical && same_bytes(placed.into, expected[0]) && same_bytes(placed.values[1], expected[1]);
    }
    const bool fits = placed.traced <= placed.planned;
    std::printf("%-34s %s  allocated=%zu planned=%zu%s\n", name.c_str(), identical && fits ? "ok  " : "FAIL",
                placed.traced, placed.planned, fits ? "" : "  OVER PLAN");
    if (!identical || !fits) ++failures;
}

// Funding for the end-to-end fill below: the pools' claims only account.
struct CheckClaim final : foxburrow::HostStorageClaim {
    void bind(const void*) override {}
    const void* accounting_owner() const noexcept override { return this; }
};

// The promote end to end, as prepare_sdxl_fp8_host runs it: plan a small
// UNet-shaped bag, reserve exactly the plan, fill it (the worker pool and, per
// channel, the torch path), then compare every output with its reference.
// A convolution weight [Cout, Cin, k, k] as [sdxl] fp8_conv stores it, by the torch
// expression: each output channel / (its absmax / 448), clamped, e4m3, to [Cout, k, k, Cin].
// int8: s8, scale = absmax / 127, each value rounded half to even (a NaN to 0).
std::array<torch::Tensor, 2> conv_reference(const torch::Tensor& source, bool int8 = false) {
    const double limit = int8 ? 127.0 : foxburrow::fp8::kE4M3Max;
    const auto fp32 = source.to(torch::kFloat32);
    const auto maximum = fp32.abs().amax({1, 2, 3}).to(torch::kDouble);
    auto scale = torch::where(maximum > 0, maximum / limit, torch::ones_like(maximum));
    scale = torch::where(maximum.isnan(), torch::ones_like(maximum), scale).to(torch::kFloat32);
    const auto divided = (fp32 / scale.view({-1, 1, 1, 1})).clamp(-limit, limit);
    const auto matrix = (int8 ? torch::where(divided.isnan(), torch::zeros_like(divided), divided).round()
                                    .to(torch::kChar)
                              : divided.to(torch::kFloat8_e4m3fn))
        .permute({0, 2, 3, 1}).contiguous();
    return {matrix, scale.contiguous()};
}

// A linear weight [N, K] as [sdxl] linear_int8 stores it: s8 rows, scale = row |max| / 127.
std::array<torch::Tensor, 2> rows_s8_reference(const torch::Tensor& source) {
    const auto fp32 = source.to(torch::kFloat32);
    const auto maximum = fp32.abs().amax(1).to(torch::kDouble);
    auto scale = torch::where(maximum > 0, maximum / 127.0, torch::ones_like(maximum));
    scale = torch::where(maximum.isnan().logical_or(scale.isinf()), torch::ones_like(maximum), scale)
                .to(torch::kFloat32);
    const auto divided = (fp32 / scale.unsqueeze(1)).clamp(-127, 127);
    const auto matrix = torch::where(divided.isnan(), torch::zeros_like(divided), divided).round().to(torch::kChar);
    return {matrix.contiguous(), scale.contiguous()};
}

void check_fill(const std::string& name, c10::ScalarType dtype, bool per_channel, bool interleave = false,
                bool conv = false, bool int8 = false, bool linear_int8 = false) {
    foxburrow::SdxlTuning tuning;
    tuning.fp8_enabled = true;
    tuning.fp8_per_channel = per_channel;
    tuning.fp8_protect_ffn_down = false;
    tuning.fp8_geglu_interleave = interleave;
    tuning.fp8_conv = conv;
    tuning.fp8_conv_int8 = int8;
    tuning.linear_int8 = linear_int8;
    const std::string block = "down_blocks.2.attentions.0.transformer_blocks.3.";
    foxburrow::Weights clean("check.clean", "", dtype, -1);
    const auto add = [&](const std::string& key, std::vector<std::int64_t> shape, double spread) {
        clean.insert(key, (torch::randn(shape) * spread).to(dtype));
    };
    add(block + "attn1.to_q.weight", {1280, 1280}, 0.03);
    add(block + "attn2.to_k.weight", {1280, 2048}, 0.03);
    add(block + "ff.net.0.proj.weight", {10240, 1280}, 0.02);
    add(block + "ff.net.2.weight", {1280, 5120}, 0.02);
    add(block + "ff.net.0.proj.weight", {10240, 1280}, 0.02);   // the GEGLU projection
    add(block + "ff.net.0.proj.bias", {10240}, 0.01);
    add(block + "attn1.to_out.0.bias", {1280}, 0.01);              // kept: not a 2-D weight
    add(block + "norm1.weight", {1280}, 1.0);                       // kept
    add("down_blocks.2.resnets.0.conv1.weight", {1280, 640, 3, 3}, 0.02);   // kept: not in a block
    add("conv_in.weight", {320, 4, 3, 3}, 0.1);
    // ResBlock convolutions ([sdxl] fp8_conv): quantised when it is on, kept otherwise.
    add("input_blocks.4.0.in_layers.2.weight", {640, 320, 3, 3}, 0.02);
    add("input_blocks.4.0.out_layers.3.weight", {640, 640, 3, 3}, 0.02);
    add("input_blocks.4.0.in_layers.2.bias", {640}, 0.01);           // kept
    add("input_blocks.4.0.skip_connection.weight", {640, 320, 1, 1}, 0.02);   // kept: not GroupNorm-fed
    add("input_blocks.0.0.weight", {320, 4, 3, 3}, 0.1);              // kept: Cin 4
    add("output_blocks.2.2.conv.weight", {640, 640, 3, 3}, 0.02);    // upsampler: e4m3 only
    add("input_blocks.3.0.op.weight", {320, 320, 3, 3}, 0.02);       // downsampler: e4m3 only
    {
        // A channel with a NaN (scale 1), an all-zero channel, one far above the rest, one
        // with an Inf (scale Inf: the channel's finite values 0, the Inf NaN -- the torch
        // expression's result, and the linears' fused pass's).
        auto special = torch::randn({320, 960, 3, 3}) * 0.02;
        special[3][7][1][1] = std::numeric_limits<float>::quiet_NaN();
        special[5].zero_();
        special[9] *= 300;
        special[11][2][0][2] = -std::numeric_limits<float>::infinity();
        clean.insert("output_blocks.6.0.in_layers.2.weight", special.to(dtype));
    }
    clean.insert("empty.weight", torch::empty({0}, dtype));        // kept, zero bytes
    // Selected but empty, both ways: no rows, and rows with no columns (which
    // per channel would once have taken the torch path and thrown). Either way
    // the fused path: no bytes, scale 1, no residual.
    clean.insert(block + "attn2.to_v.weight", torch::empty({0, 1280}, dtype));
    clean.insert(block + "attn1.to_k.weight", torch::empty({1280, 0}, dtype));
    // Kept and strided (a transposed view): copied through insert_host.
    clean.insert("down_blocks.2.downsamplers.0.conv.weight", (torch::randn({640, 1280}) * 0.02).to(dtype).t());
    clean.finalize();

    const auto plan = foxburrow::plan_sdxl_fp8_host(clean, tuning);
    foxburrow::Weights storage("check.fp8", "", dtype, -1);
    storage.retain_preparation(std::make_shared<CheckClaim>());
    bool ok = storage.reserve_storage(plan.destination_bytes);
    std::unique_ptr<foxburrow::HostTensorScratch> scratch;
    if (plan.scratch_bytes) {
        auto backing = foxburrow::HostWeightSlab::make(plan.scratch_bytes, std::make_shared<CheckClaim>());
        if (!backing) throw std::bad_alloc();
        scratch = std::make_unique<foxburrow::HostTensorScratch>(std::move(backing));
    }
    try {
        foxburrow::fill_sdxl_fp8_host(storage, clean, tuning, scratch.get(), name);
    } catch (const std::exception& e) {
        std::printf("%-34s FAIL  %s\n", name.c_str(), e.what());
        ++failures;
        return;
    }
    std::size_t outputs = 0;
    // With interleave, the GEGLU projection's rows (weight and bias) must come out in
    // exactly the order the hand-written epilogue reads: interleave_geglu_rows'.
    const auto order = [&](const std::string& key, const torch::Tensor& t) {
        return interleave && (key.ends_with("ff.net.0.proj.weight") || key.ends_with("ff.net.0.proj.bias"))
            ? foxburrow::sdxl_fp8::interleave_geglu_rows(t) : t;
    };
    for (const auto& key : clean.keys()) {
        const auto& source = *clean.get(key);
        if (foxburrow::sdxl_linear_int8_selected(key, source, tuning)) {
            const auto stem = key.substr(0, key.size() - std::string("weight").size());
            const auto* matrix = storage.get(stem + "weight_int8");
            const auto* scale = storage.get(stem + "weight_scale");
            // (A GEGLU projection's rows, and so its scales, in the interleaved order.)
            const auto ordered = interleave && key.ends_with("ff.net.0.proj.weight")
                ? foxburrow::sdxl_fp8::interleave_geglu_rows(source.contiguous()) : source.contiguous();
            const auto expected = rows_s8_reference(ordered);
            ok = ok && matrix && scale && same_bytes(*matrix, expected[0]) && same_bytes(*scale, expected[1]);
            outputs += 2;
            continue;
        }
        if (linear_int8 && (key.ends_with("attn1.to_q.weight") || key.ends_with("ff.net.0.proj.weight")))
            ok = false;   // (must have been selected)
        if (foxburrow::sdxl_fp8_conv_selected(key, source, tuning)) {
            const auto stem = key.substr(0, key.size() - std::string("weight").size());
            const auto* matrix = storage.get(stem + (int8 ? "weight_int8" : "weight_fp8"));
            const auto* scale = storage.get(stem + "weight_scale");
            const auto expected = conv_reference(source, int8);
            ok = ok && matrix && scale && same_bytes(*matrix, expected[0]) && same_bytes(*scale, expected[1]);
            outputs += 2;
            continue;
        }
        if (conv && (key.ends_with("in_layers.2.weight") || key.ends_with("out_layers.3.weight")))
            ok = false;   // (must have been selected)
        if (conv && !int8 && (key == "output_blocks.2.2.conv.weight" || key == "input_blocks.3.0.op.weight"))
            ok = false;   // (the e4m3 master takes the resampling convolutions too)
        if (!foxburrow::sdxl_fp8_selected(key, source, tuning)) {
            const auto* kept = storage.get(key);
            ok = ok && kept && same_bytes(*kept, order(key, source.contiguous()));
            ++outputs;
            continue;
        }
        const auto stem = key.substr(0, key.size() - std::string("weight").size());
        const auto* matrix = storage.get(stem + "weight_fp8");
        const auto* scale = storage.get(stem + "weight_scale");
        const auto* residual = storage.get(stem + "weight_scale_res");
        // (The reference's full max has no empty case: an empty matrix's
        // expectation is written out -- no bytes, scale 1.)
        const auto expected = source.numel() == 0
            ? std::array<torch::Tensor, 3>{torch::empty(source.sizes(), torch::kFloat8_e4m3fn),
                                           torch::ones({1}, torch::kFloat32), torch::Tensor{}}
            : per_channel ? foxburrow::quantize_sdxl_host_tensor(source, tuning)
                          : [&] { const auto r = reference(source);
                                  return std::array<torch::Tensor, 3>{r[0], r[1], torch::Tensor{}}; }();
        ok = ok && matrix && scale && same_bytes(*matrix, order(key, expected[0])) && same_bytes(*scale, expected[1])
            && (residual != nullptr) == expected[2].defined() && (!residual || same_bytes(*residual, expected[2]));
        outputs += expected[2].defined() ? 3 : 2;
    }
    ok = ok && storage.keys().size() == outputs;
    std::printf("%-34s %s  destination=%zu scratch=%zu\n", name.c_str(), ok ? "ok  " : "FAIL",
                plan.destination_bytes, plan.scratch_bytes);
    if (!ok) ++failures;
}

// A strided transformer linear has no plan for its contiguous copy, so the
// fill refuses it by name instead of quantising through unfunded scratch.
// The convolution quantiser's float -> e4m3 against c10's: every non-negative float up to
// e4m3's 448 (the callers clamp there), every 251st negative one, and NaNs.
void check_e4m3_bits() {
    std::size_t mismatches = 0;
    const auto compare = [&](std::uint32_t bits) {
        float x;
        std::memcpy(&x, &bits, sizeof x);
        if (foxburrow::sdxl_e4m3_bits(x) != c10::Float8_e4m3fn(x).x && ++mismatches <= 5)
            std::printf("  e4m3 %08x (%g): %02x, c10 %02x\n", bits, x, foxburrow::sdxl_e4m3_bits(x),
                        c10::Float8_e4m3fn(x).x);
    };
    constexpr std::uint32_t k448 = 0x43e00000u;
    for (std::uint32_t bits = 0; bits <= k448; ++bits) compare(bits);
    for (std::uint32_t bits = 0x80000000u; bits <= 0x80000000u + k448; bits += 251) compare(bits);
    for (const std::uint32_t nan : {0x7fc00000u, 0x7f800001u, 0xffc00000u, 0xff800001u}) compare(nan);
    std::printf("%-34s %s  mismatches=%zu\n", "conv float -> e4m3", mismatches ? "FAIL" : "ok  ", mismatches);
    if (mismatches) ++failures;
}

void check_strided_refused() {
    foxburrow::SdxlTuning tuning;
    tuning.fp8_enabled = true;
    tuning.fp8_per_channel = false;   // the fused path is the one that refuses
    const std::string key = "up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight";
    foxburrow::Weights clean("check.strided", "", torch::kHalf, -1);
    clean.insert(key, (torch::randn({1280, 1280}) * 0.03).to(torch::kHalf).t());
    clean.finalize();
    const auto plan = foxburrow::plan_sdxl_fp8_host(clean, tuning);
    foxburrow::Weights storage("check.strided.fp8", "", torch::kHalf, -1);
    storage.retain_preparation(std::make_shared<CheckClaim>());
    bool refused = false;
    if (storage.reserve_storage(plan.destination_bytes)) {
        try {
            foxburrow::fill_sdxl_fp8_host(storage, clean, tuning, nullptr, "check.strided");
        } catch (const std::exception& e) {
            refused = std::string(e.what()).find(key) != std::string::npos;
        }
    }
    std::printf("%-34s %s\n", "fill: strided linear refused", refused ? "ok  " : "FAIL");
    if (!refused) ++failures;
}

}  // namespace

int main() {
    // As foxburrowd's start-up: planning traces Meta allocations, and funded
    // scopes need the host allocator installed.
    foxburrow::initialize_lora_preparation_planner();
    foxburrow::install_host_tensor_allocator();
    torch::manual_seed(7);
    for (const auto dtype : {torch::kHalf, torch::kBFloat16, torch::kFloat}) {
        const std::string type = c10::toString(dtype);
        // SDXL shapes: a level-2 GEGLU projection (split across threads) and a small one.
        check(type + " 10240x1280", (torch::randn({10240, 1280}) * 0.05).to(dtype));
        check(type + " 640x640", (torch::randn({640, 640}) * 0.02).to(dtype));
        check(type + " 77x5", (torch::randn({77, 5}) * 3).to(dtype));
        // One outlier row far above the rest, and values that saturate e4m3.
        auto outlier = torch::randn({2048, 1280}) * 0.01;
        outlier[17] *= 400;
        check(type + " outlier row", outlier.to(dtype));
        auto zero = torch::zeros({1280, 1280}).to(dtype);
        check(type + " all zero", zero);
        auto nan = (torch::randn({1280, 1280}) * 0.05);
        nan[3][9] = std::numeric_limits<float>::quiet_NaN();
        check(type + " one NaN", nan.to(dtype));
        auto inf = (torch::randn({1280, 1280}) * 0.05);
        inf[5][2] = std::numeric_limits<float>::infinity();
        inf[6][3] = -std::numeric_limits<float>::infinity();
        check(type + " +Inf and -Inf", inf.to(dtype));
        auto negative_inf = (torch::randn({1280, 1280}) * 0.05);
        negative_inf[8][1] = -std::numeric_limits<float>::infinity();
        check(type + " -Inf maximum", negative_inf.to(dtype));
        auto negative_nan = (torch::randn({1280, 1280}) * 0.05);
        negative_nan[1][1] = -std::numeric_limits<float>::quiet_NaN();
        check(type + " negative NaN", negative_nan.to(dtype));
        // Subnormals of the source type (half's smallest normal is 6.1e-5, bf16's
        // and float's 1.2e-38) beside one ordinary value, and signed zeros.
        auto tiny = torch::randn({1280, 1280}) * (dtype == torch::kHalf ? 1e-6 : 1e-39);
        tiny[0][0] = 0.25;
        tiny[0][1] = -0.0;
        check(type + " subnormals and -0", tiny.to(dtype));
        check(type + " only subnormals", (torch::randn({1280, 1280}) * (dtype == torch::kHalf ? 1e-6 : 1e-39)).to(dtype));
        if (dtype != torch::kFloat) {
            // Every 16-bit pattern through the fused pass's lookup table. With
            // NaN present the scale is 1, so this exercises the clamp, the NaN
            // pass-through and the cast but no rounding divide. The bounded sets
            // below give real divisors: every pattern up to a magnitude bound
            // (both signs), so the scale is bound / 448 and every table entry
            // is a divide that rounds. Weights sit near the 1.0 bound.
            const auto every = torch::arange(65536, torch::kInt32).to(torch::kInt16).view(dtype).reshape({256, 256});
            check(type + " every pattern (scale 1)", every.clone());
            const auto magnitude = torch::arange(65536, torch::kInt32).bitwise_and(0x7fff);
            const auto bounded = [&](double bound) {
                const auto limit = static_cast<std::int32_t>(
                    torch::full({1}, bound).to(dtype).view(torch::kInt16).to(torch::kInt32).item<std::int32_t>());
                return every.reshape({-1}).index({magnitude.le(limit)}).clone();
            };
            const auto infinity = dtype == torch::kHalf ? 65504.0 : 3.3895313892515355e38;
            for (const double bound : {infinity, 8.0, 1.0, 0.0625, 1e-3}) {
                char label[64];
                std::snprintf(label, sizeof label, " every pattern <= %g", bound);
                check(type + label, bounded(bound));
            }
        }
    }
    for (const auto dtype : {torch::kHalf, torch::kBFloat16}) {
        auto outlier = torch::randn({2048, 1280}) * 0.01;
        outlier[17] *= 400;
        check_torch_path(std::string(c10::toString(dtype)) + " per-channel", outlier.to(dtype), true);
    }
    check_torch_path("Double per-tensor", (torch::randn({1280, 640}) * 0.05).to(torch::kDouble), false);
    check_fill("fill: half, per-tensor", torch::kHalf, false);
    check_fill("fill: bf16, per-tensor", torch::kBFloat16, false);
    check_fill("fill: half, per-channel", torch::kHalf, true);
    check_fill("fill: float, per-tensor", torch::kFloat, false);
    check_fill("fill: half, GEGLU interleaved", torch::kHalf, false, true);
    check_fill("fill: bf16, GEGLU interleaved", torch::kBFloat16, false, true);
    check_fill("fill: half, fp8 convolutions", torch::kHalf, false, true, true);
    check_fill("fill: half, per-channel, fp8 conv", torch::kHalf, true, false, true);
    check_fill("fill: bf16, fp8 convolutions", torch::kBFloat16, false, false, true);
    check_fill("fill: float, fp8 convolutions", torch::kFloat, false, false, true);
    check_fill("fill: half, int8 convolutions", torch::kHalf, false, true, true, true);
    check_fill("fill: bf16, int8 convolutions", torch::kBFloat16, true, false, true, true);
    check_fill("fill: float, int8 convolutions", torch::kFloat, false, false, true, true);
    check_fill("fill: half, s8 linears + GEGLU", torch::kHalf, false, true, false, false, true);
    check_fill("fill: bf16, s8 linears", torch::kBFloat16, false, false, true, false, true);
    check_fill("fill: float, s8 linears", torch::kFloat, false, false, false, false, true);
    // (s8 rows beside per-channel e4m3: the s8 layers hold no residual scale.)
    check_fill("fill: half, s8 linears, per-channel", torch::kHalf, true, false, false, false, true);
    check_e4m3_bits();
    check_strided_refused();
    std::printf("%s\n", failures ? "FAILED" : "all identical");
    return failures ? 1 : 0;
}
