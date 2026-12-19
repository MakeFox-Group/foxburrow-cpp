#pragma once

// feasibility.hpp — forcing's candidates and target (spec §7.8.7: TARGET-AWARE forcing with heat=0).
// (The feasibility LATTICE that stood here, and the AOC caps and eviction horizon it read, went with their one
// caller, the claim's Broker::admit (plan DESIGN 9.2 E5): every input it was given was a pass sentinel but the
// pixel ceiling, which pixel_ceiling_refusal in http_server.cpp asks directly.)


namespace foxburrow {

// A candidate GPU for forcing / cap1-spill: its externality (cost imposed on
// others by forcing here) and whether it carries the horizon-feasible bit.
struct ForceCandidate {
    int gpu_id = -1;
    double externality = 0.0;     // lower = better (argmin-externality)
    // F1 companions (§7.12.1: time_to_progress = D + E_contended + spill_self).
    // Feeding F1 externality ALONE dropped the forced job's OWN cost: forcing
    // went affinity-blind and steered late stages onto max-reload cards — the
    // hour-18 maltose feedback leg. Both are the ms quantities the unforced
    // value() already computed for this candidate; nothing is re-derived.
    double spill_self_ms    = 0.0;  // queue wait on this card (load_penalty)
    double make_resident_ms = 0.0;  // pcie weight load + cross-GPU input xfer
    // The stage's own run on this card: its measured compute there (the card
    // model's fit, stage_compute_cost_ms) and the waits value()'s setup term
    // prices with it. Without it a forced stage went to the card that was
    // cheapest to start, not soonest done: an LTX decode forced off the
    // RTX 5090 (32 s there) onto the RTX 5080, tiled, 84 s (glucose,
    // 2026-12-15 19:28).
    double run_ms = 0.0;
};

struct ForceTarget {
    int gpu_id = -1;
    bool found = false;
};


// (The D0-D3 DEMOTION LADDER is DELETED: DemotionLevel, ReqRole, BlockingTerm,
//  GpuFitViewD, FeasResultD and the predicate over them. Every one had zero
//  references outside this header.
//
//  It could never have fired anyway: the sole try_accept call passes
//  demotion_D = 0 and the live predicate ignores the argument, so no level
//  above D0 was ever evaluated and "fleet_infeasible" was never produced. The
//  work it describes — deciding what is evictable at successive levels of
//  aggression — is done by the eviction-tier escalation in Scheduler and by
//  GpuLedger's admission ladder, both of which are live and tested.)
}  // namespace foxburrow
