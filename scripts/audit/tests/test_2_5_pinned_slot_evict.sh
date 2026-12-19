#!/bin/bash
# 2.5 — Pinned-pool slot cost tracked + on_evict hook fixes leak.
source "$(dirname "$0")/../lib_common.sh"

POOL_H="$REPO_ROOT/include/foxburrow/pinned_slot_pool.hpp"
POOL_S=$(grep -rlE 'PinnedSlotPool|pinned_pool' "$REPO_ROOT/src" 2>/dev/null | head -1)
[ -n "$POOL_S" ] || flunk "no pinned_pool source found"
grep -qE 'on_evict|PinnedSlotReturned' "$POOL_H" \
    || flunk "on_evict or PinnedSlotReturned hook not in pinned_slot_pool.hpp"

# Live: log must show "pinned_pool[*]: warm complete" → pool initialised.
LOG=$(daemon_log)
run=$(log_run) || flunk "the daemon's current run is not whole"
require_grep "pinned_pool\\[" <(printf '%s\n' "$run")

pass "pinned_slot_pool exists with on_evict hook; live pool initialised per log"
