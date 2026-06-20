// test_component_registry.cpp — design [switch-cost-residency] residency-index core.

#include "foxburrow/component_registry.hpp"

#include <cstdio>

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { std::printf("  FAIL: %s\n", (msg)); ++g_fail; } \
                               else { std::printf("  ok:   %s\n", (msg)); } } while (0)

using namespace foxburrow;

int main() {
    std::printf("=== component_registry (residency index) ===\n");

    ComponentRegistry reg(/*burrow_id*/7);
    const auto pA = payload_hash_of("unet-bytes-A");
    const auto pB = payload_hash_of("unet-bytes-B");   // same logical, different bytes (fp8 vs bf16)
    const LogicalId L{"sdxl:unet:novaXL"};

    EXPECT(reg.resident_anywhere(pA).empty(), "empty before admit");
    EXPECT(!reg.resident_on(pA, 0),           "not resident on dev 0 initially");

    ResidentComponent rcA0; rcA0.payload = pA; rcA0.lid = L; rcA0.device = 0;
    rcA0.bytes = std::size_t(2) << 30; rcA0.tier = EvictTier::WarmResident;
    const auto e0 = reg.admit(rcA0);
    ResidentComponent rcA1 = rcA0; rcA1.device = 1;
    const auto e1 = reg.admit(rcA1);
    EXPECT(e1 > e0,                                       "residency_epoch monotonic");
    EXPECT(reg.resident_on(pA, 0) && reg.resident_on(pA, 1), "resident on both devices");
    EXPECT(reg.resident_anywhere(pA).size() == 2,        "resident_anywhere -> 2 copies");

    ResidentComponent rcB0; rcB0.payload = pB; rcB0.lid = L; rcB0.device = 0; rcB0.bytes = std::size_t(1) << 30;
    reg.admit(rcB0);
    EXPECT(reg.by_logical(L).size() == 2, "by_logical: 2 payloads share the logical (residency != logical)");

    // reuse-CAS at bind
    EXPECT(reg.reuse_cas_bind(pA, 0, /*expect*/0), "reuse_cas_bind matches reuse_epoch 0");
    EXPECT(reg.refcount(pA, 0) == 1,               "refcount incremented on bind");
    EXPECT(!reg.reuse_cas_bind(pA, 0, /*expect*/999), "stale reuse_epoch -> degrade-to-load (false)");
    EXPECT(reg.refcount(pA, 0) == 1,               "failed CAS does not bump refcount");
    const auto re = reg.bump_reuse_epoch(pA, 0);
    EXPECT(!reg.reuse_cas_bind(pA, 0, 0),          "after bump, old reuse_epoch no longer binds");
    EXPECT(reg.reuse_cas_bind(pA, 0, re),          "new reuse_epoch binds");
    EXPECT(reg.refcount(pA, 0) == 2,               "second bind -> refcount 2");
    reg.release_bind(pA, 0);
    EXPECT(reg.refcount(pA, 0) == 1,               "release_bind decrements");

    reg.set_tier(pA, 0, EvictTier::HotResident);
    const auto ref = reg.ref_for(pA, 0);
    EXPECT(ref.has_value() && ref->burrow_id == 7 && ref->device == 0, "ref_for -> burrow+device hint");

    // partial then full evict + affinity prune
    reg.evict(pA, 0);
    EXPECT(!reg.resident_on(pA, 0) && reg.resident_on(pA, 1), "evict removes only the dev-0 copy");
    EXPECT(reg.by_logical(L).size() == 2,                     "affinity intact after partial evict");
    reg.evict(pA, 1);
    const auto aff2 = reg.by_logical(L);
    EXPECT(aff2.size() == 1 && aff2[0] == pB, "last pA copy evicted -> affinity prunes to pB only");

    if (g_fail) { std::printf("COMPONENT_REGISTRY: %d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("COMPONENT_REGISTRY: ALL PASS\n");
    return 0;
}
