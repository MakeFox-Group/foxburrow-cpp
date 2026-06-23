// test_stage_pool — §S.2 stage-pool-exec components: ReadyPool epoch-guarded CLAIM-CAS,
// BondLedger one-shot DAG bond, TailDrainGrouper coalescing, DagAcceptGate whole-DAG
// feasibility. Pure logic; no CUDA, no model files.

#include "foxburrow/ready_pool.hpp"
#include "foxburrow/progress_bond.hpp"
#include "foxburrow/tail_drain.hpp"
#include "foxburrow/accept_gate.hpp"
#include "foxburrow/stage.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {
int failures = 0;
#define CHECK(cond, name)                                                   \
    do {                                                                    \
        if (cond) std::printf("  [PASS] %s\n", name);                       \
        else { ++failures; std::printf("  [FAIL] %s\n", name); }            \
    } while (0)

using namespace foxburrow;

class FakeStage : public Stage {
public:
    FakeStage(JobId job, OpTag op)
        : Stage(std::move(job), std::move(op),
                SchedulingClass::Generate,
                ModelRef{ModelFamily::SDXL, ModelSubkind::SdxlUnet, "fake"}) {}
    std::size_t expected_vram_cost(const Gpu&) const override { return 1024 * 1024; }
    void run(Gpu&, StageBus&) override {}
};

std::shared_ptr<Stage> mk(const std::string& id, const std::string& job, const std::string& op) {
    // admit_stage_dag mints positional ids in production; these ReadyPool tests assign explicit ids
    // (they claim/withdraw by id) via the engine-only set_id.
    auto s = std::make_shared<FakeStage>(job, op);
    s->set_id(id);
    return s;
}
}  // namespace

int main() {
    std::printf("=== ReadyPool: epoch-guarded CLAIM-CAS (exactly-once / idempotent) ===\n");
    {
        ReadyPool pool;
        pool.admit(mk("s1", "j1", "dit_sample"), "j1", "fake", -1);
        CHECK(pool.size() == 1, "admit -> size 1");
        CHECK(pool.try_claim("s1", 5, 0), "first claim (gpu0,ep5) wins");
        CHECK(!pool.try_claim("s1", 5, 1), "second claim (gpu1) -> already_claimed");
        CHECK(pool.try_claim("s1", 5, 0), "replay (gpu0,ep5) idempotent -> true");
        CHECK(!pool.try_claim("s1", 6, 0), "different epoch on Claimed -> false");
        pool.withdraw("s1");
        CHECK(!pool.try_claim("s1", 5, 0), "withdrawn -> false");
        CHECK(pool.size() == 0, "withdraw -> size 0");
    }

    std::printf("=== ReadyPool: home-pin honored by claimable_for_gpu (latent-locality) ===\n");
    {
        ReadyPool pool;
        pool.admit(mk("s2", "j2", "dit_sample"), "j2", "fake", 1);   // home GPU 1
        CHECK(pool.claimable_for_gpu(0).empty(), "gpu0 does NOT see a stage pinned to gpu1");
        CHECK(pool.claimable_for_gpu(1).size() == 1, "gpu1 (home) sees it");
    }

    std::printf("=== BondLedger: one-shot + no-op-rehome-no-consume + rollback (AC-8) ===\n");
    {
        BondLedger L; L.mint_on_refloat("j3", "vae", 7);
        CHECK(!L.authorize_forced_switch("j3", "unet", 0, true), "bonded to a different group -> false");
        CHECK(L.authorize_forced_switch("j3", "vae", 0, false), "no-op rehome -> true, NOT consumed");
        CHECK(L.authorize_forced_switch("j3", "vae", 0, true), "real switch -> true, consumed");
        CHECK(!L.authorize_forced_switch("j3", "vae", 0, true), "already consumed -> false (one-shot)");
        L.rollback("j3", 7);
        CHECK(L.authorize_forced_switch("j3", "vae", 0, true), "rollback un-consumes -> true");
    }

    std::printf("=== TailDrainGrouper: width-cap + window flush ===\n");
    {
        TailDrainGrouper g(1000.0, 3);   // coalesce 1000ms, width_cap 3
        const auto t0 = std::chrono::steady_clock::now();
        g.enqueue(mk("t1", "j4", "vae_decode"), "vae");
        g.enqueue(mk("t2", "j4", "vae_decode"), "vae");
        CHECK(g.drainable(t0).empty(), "2 < cap, window open -> no flush");
        g.enqueue(mk("t3", "j4", "vae_decode"), "vae");
        CHECK(g.drainable(t0).size() == 1, "3 == width_cap -> flush one bucket");
        g.enqueue(mk("t4", "j4", "vae_decode"), "vae");
        CHECK(g.drainable(t0).empty(), "1 < cap, window open -> no flush");
        CHECK(g.drainable(t0 + std::chrono::milliseconds(1500)).size() == 1,
              "window elapsed -> flush the sub-cap bucket (last sample never hangs)");
    }

    std::printf("=== DagAcceptGate: whole-DAG feasibility-at-D / latent-locality ===\n");
    {
        struct P0Only : FeasibilityPredicate {
            bool stage_feasible_at_D(const Stage&, int g, int) const override { return g == 0; }
        } pred;
        std::vector<std::shared_ptr<Stage>> dag = { mk("a", "jX", "text_encode"),
                                                    mk("b", "jX", "dit_sample") };
        DagAcceptGate gate(pred, 2, [&](const JobId&) { return dag; });
        auto ok = gate.try_accept("jX", 0);
        CHECK(ok.accepted && ok.home_gpu == 0, "whole DAG accepts on the one feasible GPU (0)");

        struct None : FeasibilityPredicate {
            bool stage_feasible_at_D(const Stage&, int, int) const override { return false; }
        } none;
        DagAcceptGate g2(none, 2, [&](const JobId&) { return dag; });
        auto bad = g2.try_accept("jX", 0);
        CHECK(!bad.accepted && bad.reject_cause == "cold_infeasible",
              "no feasible GPU at D<3 -> cold_infeasible reject");
    }

    std::printf(failures == 0 ? "\nRESULT: ALL PASS\n" : "\nRESULT: %d FAILED\n", failures);
    return failures ? 1 : 0;
}
