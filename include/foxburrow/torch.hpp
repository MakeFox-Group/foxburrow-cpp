#pragma once
// R2 terminal rung (owner ruling 2026-08-31): once every softer rung has run
// and failed, a card is TORCHED — peers killed (they re-queue as capacity),
// residency stripped policy pins included, pools flushed — and the accepted
// work runs on the cleared card. Both refusal entry points call this through
// TorchLedger's progress-stamped grant, never directly in a loop.
#include <cstddef>
#include <string>

#include "foxburrow/job.hpp"

namespace foxburrow {

// How many ONLINE physical cards can run this op — the scarcity measurement
// that replaces any hardcoded "never kill <family>" list. Computed from the
// installed gpu_op_allowed predicate x power state; no guessed constant.
// Empty op_tag answers SIZE_MAX ("runs anywhere").
std::size_t capable_online_cards(const std::string& op_tag);

// Torch `dev`: kill every non-scarcer peer job homed there, strip residency
// (policy pins included), flush pools/stock to the driver. Returns residency
// bytes dropped. Grace is ZERO by design — every rung below the terminal
// (evict-unpinned, stock flush, pool raid, immediate reclaim) already ran
// and failed before anyone reaches here; those rungs ARE the grace.
// `denied` (optional): set true when the per-dev cooldown refused the torch
// (nothing was killed or stripped). Callers that window their OWN retries on
// a successful torch — the drain backstop's per-epoch stamp — must not burn
// the window on a denial (gate #5 B2), and the runner must not log a card as
// TORCHED when it was not (B3). A denial is indistinguishable from a real
// torch that freed 0 bytes by return value alone, hence the out-param.
std::size_t torch_card(int dev, const JobId& own_job,
                       const std::string& own_op, bool* denied = nullptr);

}  // namespace foxburrow
