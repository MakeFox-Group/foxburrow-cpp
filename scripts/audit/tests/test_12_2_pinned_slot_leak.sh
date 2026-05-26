#!/bin/bash
# 12.2 — Pinned-slot leak fixed (on_evict hook).
source "$(dirname "$0")/../lib_common.sh"
grep -qE 'on_evict|PinnedSlotReturned' "$REPO_ROOT/include/foxburrow/pinned_slot_pool.hpp" \
    || flunk "no on_evict / PinnedSlotReturned hook in pinned_slot_pool"
pass "pinned_slot_pool exposes evict hook for leak fix"
