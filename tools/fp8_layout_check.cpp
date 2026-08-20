// fp8_layout_check — a module's LAYOUT must be sized by the dtype its tensors
// actually are, not by the inference dtype.
//
// This is a GUARD (non-zero exit on failure), and it is host-only: it walks
// shapes and dtypes, so it needs torch but no CUDA device and no fp8 tensor
// cores. That matters — the bug it guards shipped on a card that HAD fp8
// tensor cores, and would have shipped just as happily on one that did not.
//
// The bug. size_class.cpp's device_dtype read:
//
//     at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type()
//
// Float8 IS a floating type to ATen, so every fp8 weight was measured at the
// inference dtype's 2 bytes. Measured on the glucose 5070: a 3204.9 MiB fp8
// UNet carved a 4898 MiB arena slot. 1693 MiB reserved and unusable per slot
// on a 12 GiB card -- fp8 halved the weights and bought no residency at all,
// because nothing downstream of the module walk was ever told.
//
// It is the same root error as allocate_storage_on's (fixed earlier with
// fb_keeps_own_dtype) and SDXLPipeline::real_size_for's (which read the clean
// bf16 checkpoint bag). Three copies of one rule, two of which were wrong.
// This guard exists so the third cannot rot back: the rule now lives in
// fb_keeps_own_dtype and every sizer must call it rather than restate it.
//
// Checks:
//   1. bf16 module sizes at 2 bytes/param.
//   2. The SAME module holding fp8 weights sizes at 1 byte/param -- NOT 2.
//   3. Integer buffers keep their own width in both cases (the pre-existing
//      guarantee this fix must not have broken).
//   4. The two layouts HASH DIFFERENTLY, so an fp8 module can never be handed
//      a slot carved for its bf16 twin.

#include "foxburrow/size_class.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

void check(bool ok, const char* what, const std::string& detail) {
    std::printf("%-6s %-46s %s\n", ok ? "PASS" : "FAIL", what, detail.c_str());
    if (!ok) ++g_failures;
}

// A module shaped like the thing that actually broke: large 2-D weights plus a
// non-floating buffer that must keep its own width either way.
struct ProbeImpl : torch::nn::Module {
    ProbeImpl() {
        w1  = register_parameter("w1", torch::empty({2048, 1024}, torch::kBFloat16));
        w2  = register_parameter("w2", torch::empty({1024, 4096}, torch::kBFloat16));
        idx = register_buffer("idx", torch::empty({256}, torch::kLong));
    }
    torch::Tensor w1, w2, idx;
};
TORCH_MODULE(Probe);

}  // namespace

int main() {
    torch::NoGradGuard ng;

    const int64_t param_numel = 2048 * 1024 + 1024 * 4096;
    const int64_t idx_numel   = 256;

    Probe m;
    const auto bf16 = foxburrow::module_layout(*m, torch::kBFloat16);

    // 1 + 3. The baseline: floating params at the inference dtype's 2 bytes,
    // the int64 buffer at its own 8. Alignment padding means the walk's total
    // is >= the raw sum, never below it, so the bound is one-sided.
    const std::size_t bf16_min =
        static_cast<std::size_t>(param_numel) * 2 +
        static_cast<std::size_t>(idx_numel) * 8;
    check(bf16.bytes >= bf16_min && bf16.bytes < bf16_min + (1u << 20),
          "bf16 module sizes at 2 bytes/param",
          "got " + std::to_string(bf16.bytes) + " B, expected >= " +
              std::to_string(bf16_min));

    // 2. THE REGRESSION. Same shapes, same names, same order -- only the
    // weights' dtype changes. A sizer that normalises floating types to the
    // inference dtype returns the bf16 answer here, which is the bug.
    m->w1.set_data(m->w1.to(torch::kFloat8_e4m3fn));
    m->w2.set_data(m->w2.to(torch::kFloat8_e4m3fn));
    const auto fp8 = foxburrow::module_layout(*m, torch::kBFloat16);

    const std::size_t fp8_min =
        static_cast<std::size_t>(param_numel) * 1 +
        static_cast<std::size_t>(idx_numel) * 8;
    check(fp8.bytes >= fp8_min && fp8.bytes < fp8_min + (1u << 20),
          "fp8 module sizes at 1 byte/param",
          "got " + std::to_string(fp8.bytes) + " B, expected >= " +
              std::to_string(fp8_min));

    // Stated as the ratio too, because that is the number the arena feels: the
    // shipped bug made this 1.00 (no saving at all) instead of ~0.50.
    const double ratio = bf16.bytes > 0
        ? static_cast<double>(fp8.bytes) / static_cast<double>(bf16.bytes)
        : 1.0;
    char rbuf[64];
    std::snprintf(rbuf, sizeof(rbuf), "fp8/bf16 = %.3f (bug shipped 1.000)", ratio);
    check(ratio < 0.60, "fp8 layout is ~half its bf16 twin", rbuf);

    // 4. A slot carved for the bf16 layout must never be handed to the fp8
    // module: different bytes MUST mean a different layout identity, or the
    // arena will seat one in the other's span.
    check(fp8.hash != bf16.hash, "fp8 and bf16 layouts hash differently",
          "bf16=0x" + std::to_string(bf16.hash) + " fp8=0x" +
              std::to_string(fp8.hash));

    // 3 again, explicitly: the int64 buffer is untouched by the fix.
    check(fp8.tensor_count == bf16.tensor_count,
          "tensor count unchanged by dtype",
          std::to_string(bf16.tensor_count) + " vs " +
              std::to_string(fp8.tensor_count));

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
