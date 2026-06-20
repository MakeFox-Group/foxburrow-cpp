// test_bandwidth_broker.cpp — design [speculation] per-switch RAII bandwidth authority.

#include "foxburrow/bandwidth_broker.hpp"

#include <cstdio>
#include <unordered_map>
#include <utility>

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { std::printf("  FAIL: %s\n", (msg)); ++g_fail; } \
                               else { std::printf("  ok:   %s\n", (msg)); } } while (0)

using namespace foxburrow;

int main() {
    std::printf("=== bandwidth_broker (speculation) ===\n");

    auto& B = BandwidthBroker::instance();
    B.install_topology(std::unordered_map<int, SwitchId>{{0, 100}, {1, 100}, {2, 200}});
    EXPECT(B.switch_of(0) == 100,  "switch_of maps gpu 0 -> switch 100");
    EXPECT(B.switch_of(2) == 200,  "switch_of maps gpu 2 -> switch 200");
    EXPECT(B.switch_of(99) == -1,  "unknown gpu -> -1");

    // calibration: dirty samples discarded.
    B.add_sample(100, 5700.0, false);
    B.add_sample(100, 5000.0, false);
    B.add_sample(100, 9999.0, true);
    EXPECT(B.quantiles(100).calibrated(), "quantiles calibrated after clean samples");
    EXPECT(B.transfer_ms_wc(100, std::uint64_t(1) << 30, 5700.0) > 0.0, "worst-case transfer time > 0");
    const double sh = B.lease_high_share_bpms(100, 2, 5700.0);
    EXPECT(sh > 0.0 && sh < B.lease_high_share_bpms(100, 1, 5700.0), "k=2 share is half of k=1");

    // RAII reserve_real admits under scope, releases on drop.
    EXPECT(B.consumer_count(100) == 0, "no consumers initially");
    {
        auto lease = B.reserve_real(100, std::uint64_t(1) << 30, /*id*/1);
        EXPECT(lease.valid(),                       "reserve_real -> valid lease");
        EXPECT(lease.tier() == BwLease::Tier::Real, "real tier");
        EXPECT(B.consumer_count(100) == 1,          "consumer admitted under lease scope");
    }
    EXPECT(B.consumer_count(100) == 0, "RAII: consumer released on lease drop");

    // speculative pre-debit + reclassify_abort + touch_rekind.
    {
        auto sl = B.try_predebit_speculative(100, /*bytes*/2000, /*id*/7);
        EXPECT(sl.has_value() && sl->valid(),                "speculative pre-debit -> lease");
        EXPECT(sl->tier() == BwLease::Tier::Speculative,     "speculative tier");
        B.reclassify_abort(*sl);
        EXPECT(sl->tier() == BwLease::Tier::AbortReserve,    "reclassify_abort re-tiers");
        const auto refund = B.touch_rekind(100, /*id*/7, /*remaining*/500);
        EXPECT(refund == 1500,                               "touch_rekind refunds saved bytes (2000-500)");
    }
    EXPECT(B.consumer_count(100) == 0, "speculative lease released on drop");

    EXPECT(!B.try_predebit_speculative(999, 1, 1).has_value(), "pre-debit on unknown switch -> nullopt");

    // move semantics: no double-release.
    {
        auto a = B.reserve_real(200, 1024, 42);
        EXPECT(B.consumer_count(200) == 1, "lease on switch 200");
        auto b = std::move(a);
        EXPECT(!a.valid() && b.valid(),    "move transfers ownership");
        EXPECT(B.consumer_count(200) == 1, "no double-admit after move");
    }
    EXPECT(B.consumer_count(200) == 0, "released exactly once after moved lease drops");

    if (g_fail) { std::printf("BANDWIDTH_BROKER: %d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("BANDWIDTH_BROKER: ALL PASS\n");
    return 0;
}
