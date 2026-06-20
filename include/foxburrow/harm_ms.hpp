#pragma once
// harm_ms.hpp — design [cost-eta] Z-4 / §B.17.
//
// The SINGLE harm_ms(B) convoy-shatter pricer (the spec deleted the old "shatter_ms" name —
// clause 1.1). Pure host-local advisory float-ms; exactly ONE harm_ms() in the system (clause 3.1).
// Reads §C per_step_ms (the single throughput authority — passed IN, never re-estimated here,
// clause 2.4/2.6) + host-local steps_remaining/B + a per-(op×family×res×vram_tier)
// batch_efficiency_factor bucket. ADVISORY — never a value() term, never a feasibility gate
// (clause 3.3/5.1).

#include <cstddef>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct HarmInputs {
    int    B = 1;
    int    steps_remaining = 0;            // host-local watermark: total_step_sets − completed (clause 2.3)
    double per_step_ms = 0.0;              // from §C compute_ms_eff/total_step_sets (clause 2.4) — caller supplies
    double batch_efficiency_factor = 1.0;  // (0,1] from BatchEfficiencyStore (clause 2.5)
};

// THE ONE producer (clause 2.1): harm_ms = max(0,(B-1)*steps_remaining*per_step_ms*beff); B<=1 ⇒ 0.
double harm_ms(const HarmInputs&);

struct BeffKey {
    std::string op_tag;
    std::string family;
    int         res_class = 0;
    int         vram_tier = 0;
    bool operator==(const BeffKey& o) const {
        return res_class == o.res_class && vram_tier == o.vram_tier
            && op_tag == o.op_tag && family == o.family;
    }
};
struct BeffKeyHash {
    std::size_t operator()(const BeffKey& k) const noexcept {
        std::size_t h = std::hash<std::string>{}(k.op_tag);
        h ^= std::hash<std::string>{}(k.family) * 0x9E3779B97F4A7C15ULL;
        h ^= (static_cast<std::size_t>(k.res_class) << 5) ^ (static_cast<std::size_t>(k.vram_tier) << 9);
        return h;
    }
};

// Per-bucket self-tuning batch-efficiency factor (clause 2.5): WARM = measured ratio
// per_sample_serial_step_ms / fused_step_ms clamped to (0,1]; COLD = a conservative floor.
class BatchEfficiencyStore {
public:
    static BatchEfficiencyStore& instance();
    double get(const BeffKey&) const;
    void   record_clean(const BeffKey&, double fused_step_ms, double per_sample_serial_step_ms, int B);
    static constexpr double kColdFloor = 0.5;   // cold prior (clause 2.5/4.1)
private:
    mutable std::mutex mu_;
    std::unordered_map<BeffKey, double, BeffKeyHash> beff_;
};

// Formation-side dual (clause 3.2a): expected_shatter = P(premium)*harm_ms(B).
double expected_shatter_ms(const HarmInputs&, double p_premium_arrival);

}  // namespace foxburrow
