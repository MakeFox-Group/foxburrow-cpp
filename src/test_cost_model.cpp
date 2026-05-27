// test_cost_model — covers MeasurementStore load/save/lookup, formula
// implementations, and resolve_activation_bytes precedence.

#include "foxburrow/cost_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace {

int failures = 0;

#define EXPECT(cond)                                                        \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s\n",                        \
                         __FILE__, __LINE__, #cond);                        \
        }                                                                   \
    } while (0)

#define EXPECT_EQ_SZ(a, b)                                                  \
    do {                                                                    \
        std::size_t _a = (a);                                               \
        std::size_t _b = (b);                                               \
        if (_a != _b) {                                                     \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s == %s  (%zu != %zu)\n",    \
                         __FILE__, __LINE__, #a, #b, _a, _b);               \
        }                                                                   \
    } while (0)

std::filesystem::path tmp_path() {
    auto d = std::filesystem::temp_directory_path()
           / ("foxburrow_test_meas_" + std::to_string(::getpid()));
    std::filesystem::create_directories(d);
    return d / "measurements.json";
}

foxburrow::CostKey sample_key(const std::string& op = "sdxl_unet_sample",
                              const std::string& shape = "B=1,H=1024,W=1024,dtype=fp16") {
    return {op, shape, foxburrow::GpuArch::Ada, c10::ScalarType::Half};
}

void test_scalar_type_size() {
    EXPECT_EQ_SZ(foxburrow::scalar_type_size(c10::ScalarType::Half), 2);
    EXPECT_EQ_SZ(foxburrow::scalar_type_size(c10::ScalarType::BFloat16), 2);
    EXPECT_EQ_SZ(foxburrow::scalar_type_size(c10::ScalarType::Float), 4);
    EXPECT_EQ_SZ(foxburrow::scalar_type_size(c10::ScalarType::Double), 8);
}

void test_canonical_shape_hash_format() {
    auto s = foxburrow::canonical_shape_hash(1, 1024, 1024, c10::ScalarType::Half);
    EXPECT(s == "B=1,H=1024,W=1024,dtype=fp16");
    auto s2 = foxburrow::canonical_shape_hash(2, 768, 512, c10::ScalarType::BFloat16);
    EXPECT(s2 == "B=2,H=768,W=512,dtype=bf16");
}

void test_costkey_equality_and_hash() {
    auto a = sample_key();
    auto b = sample_key();
    EXPECT(a == b);
    EXPECT(foxburrow::CostKeyHash{}(a) == foxburrow::CostKeyHash{}(b));

    auto c = sample_key("different_op");
    EXPECT(!(a == c));
}

void test_sdxl_unet_formula_is_pessimistic_and_scales() {
    // At 1024² fp16 batch=1, formula should be 1-5 GiB (pessimistic
    // bracket around the ~2.5 GiB empirical peak).
    auto base = foxburrow::cost_formulas::sdxl_unet_activation_bytes(
        1, 1024, 1024, c10::ScalarType::Half, /*hires=*/false);
    EXPECT(base >= 1ull * 1024 * 1024 * 1024);
    EXPECT(base <= 5ull * 1024 * 1024 * 1024);

    // Larger spatial extent → larger cost.
    auto bigger = foxburrow::cost_formulas::sdxl_unet_activation_bytes(
        1, 1216, 1216, c10::ScalarType::Half, /*hires=*/false);
    EXPECT(bigger > base);

    // Hires bump.
    auto hires = foxburrow::cost_formulas::sdxl_unet_activation_bytes(
        1, 1024, 1024, c10::ScalarType::Half, /*hires=*/true);
    EXPECT(hires > base);

    // fp32 doubles the byte count.
    auto fp32 = foxburrow::cost_formulas::sdxl_unet_activation_bytes(
        1, 1024, 1024, c10::ScalarType::Float, /*hires=*/false);
    EXPECT(fp32 >= base * 2);
}

void test_vae_decode_formula() {
    auto v = foxburrow::cost_formulas::sdxl_vae_decode_activation_bytes(
        128, 128, /*tile=*/128, /*batch=*/1, c10::ScalarType::Half);
    // 1024² output × 700 bytes/pixel ≈ 700 MiB (pessimistic)
    EXPECT(v >= 100ull * 1024 * 1024);
    EXPECT(v <= 2ull * 1024 * 1024 * 1024);

    auto bigger_tile = foxburrow::cost_formulas::sdxl_vae_decode_activation_bytes(
        128, 128, /*tile=*/128, /*batch=*/4, c10::ScalarType::Half);
    EXPECT(bigger_tile > v);
}

void test_clip_text_encode_l_vs_g() {
    auto l = foxburrow::cost_formulas::clip_text_encode_activation_bytes(
        1, 77, c10::ScalarType::BFloat16, /*is_clip_g=*/false);
    auto g = foxburrow::cost_formulas::clip_text_encode_activation_bytes(
        1, 77, c10::ScalarType::BFloat16, /*is_clip_g=*/true);
    // CLIP-G is bigger (more channels, more layers).
    EXPECT(g > l);
}

void test_measurement_store_lifecycle() {
    auto p = tmp_path();
    std::filesystem::remove(p);

    foxburrow::MeasurementStore::reset_for_tests();
    foxburrow::MeasurementStore::init(p);

    auto& store = foxburrow::MeasurementStore::instance();
    EXPECT_EQ_SZ(store.size(), 0);

    auto key = sample_key();
    EXPECT(!store.lookup(key).has_value());

    store.record(key, 1234567890ull);
    EXPECT(store.lookup(key).has_value());
    EXPECT_EQ_SZ(*store.lookup(key), 1234567890ull);
    EXPECT_EQ_SZ(store.size(), 1);

    // File should have been written.
    EXPECT(std::filesystem::exists(p));

    // Reset, re-init, confirm value persists.
    foxburrow::MeasurementStore::reset_for_tests();
    foxburrow::MeasurementStore::init(p);
    auto& store2 = foxburrow::MeasurementStore::instance();
    EXPECT_EQ_SZ(store2.size(), 1);
    EXPECT(store2.lookup(key).has_value());
    EXPECT_EQ_SZ(*store2.lookup(key), 1234567890ull);

    std::filesystem::remove(p);
    foxburrow::MeasurementStore::reset_for_tests();
}

void test_resolve_uses_measurement_then_formula() {
    auto p = tmp_path();
    std::filesystem::remove(p);

    foxburrow::MeasurementStore::reset_for_tests();
    foxburrow::MeasurementStore::init(p);

    auto key = sample_key();
    int formula_calls = 0;
    auto formula = [&] { ++formula_calls; return std::size_t{999}; };

    // No measurement → formula called.
    auto v1 = foxburrow::resolve_activation_bytes(key, formula);
    EXPECT_EQ_SZ(v1, 999);
    EXPECT_EQ_SZ(formula_calls, 1);

    // Record a measurement → formula no longer called.
    foxburrow::MeasurementStore::instance().record(key, 42);
    auto v2 = foxburrow::resolve_activation_bytes(key, formula);
    EXPECT_EQ_SZ(v2, 42);
    EXPECT_EQ_SZ(formula_calls, 1);

    std::filesystem::remove(p);
    foxburrow::MeasurementStore::reset_for_tests();
}

void test_resolve_returns_zero_when_no_formula() {
    foxburrow::MeasurementStore::reset_for_tests();  // ensure not init'd
    auto key = sample_key();
    auto v = foxburrow::resolve_activation_bytes(key, nullptr);
    EXPECT_EQ_SZ(v, 0);
}

// The NEW authority: transient = max(measured_max, formula seed); weights pass
// through exact; from_measurement flips once a peak is observed. This is the
// never-OOM contract — the reservation can never sit below the formula floor
// (robust to a probe that misses a peak) nor below a real observed peak.
void test_vram_cost_resolve_never_below_max_or_formula() {
    foxburrow::StagePeakMeter meter(torch::Device(torch::kCPU));
    foxburrow::StagePeakMeter::Key key{"test:op", 0xABCDEF};

    // No measurement yet → formula seed wins; weights pass through.
    auto c1 = foxburrow::vram_cost::resolve(meter, key, /*formula=*/1000, /*weight=*/500);
    EXPECT_EQ_SZ(c1.transient_bytes, 1000);
    EXPECT_EQ_SZ(c1.weight_bytes, 500);
    EXPECT(!c1.from_measurement);

    // Measured max BELOW the formula → formula FLOOR holds (never under-reserve).
    meter.commit(key, 800);
    auto c2 = foxburrow::vram_cost::resolve(meter, key, 1000, 500);
    EXPECT_EQ_SZ(c2.transient_bytes, 1000);
    EXPECT(c2.from_measurement);

    // Measured max ABOVE the formula → measured RATCHETS the reservation up.
    meter.commit(key, 1500);
    auto c3 = foxburrow::vram_cost::resolve(meter, key, 1000, 500);
    EXPECT_EQ_SZ(c3.transient_bytes, 1500);

    // commit takes the MAX, so a later smaller observation can't lower it.
    meter.commit(key, 900);
    auto c4 = foxburrow::vram_cost::resolve(meter, key, 1000, 500);
    EXPECT_EQ_SZ(c4.transient_bytes, 1500);
}

}  // namespace

int main() {
    test_scalar_type_size();
    test_canonical_shape_hash_format();
    test_costkey_equality_and_hash();
    test_sdxl_unet_formula_is_pessimistic_and_scales();
    test_vae_decode_formula();
    test_clip_text_encode_l_vs_g();
    test_measurement_store_lifecycle();
    test_resolve_uses_measurement_then_formula();
    test_resolve_returns_zero_when_no_formula();
    test_vram_cost_resolve_never_below_max_or_formula();

    if (failures == 0) {
        std::printf("test_cost_model: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_cost_model: %d failure(s)\n", failures);
    return 1;
}
