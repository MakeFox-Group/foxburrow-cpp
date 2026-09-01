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
std::size_t torch_card(int dev, const JobId& own_job,
                       const std::string& own_op);

}  // namespace foxburrow
