#!/bin/bash
# 5.5 — (5) NUMA locality folded into transfer-ms (not a separate fudge factor).
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
# Spec: transfer_ms consults PinnedHostCache::pin_state(label). Local-node
# copy uses kPcieGbps; cross-node uses kCrossNumaGbps.
require_grep "transfer_ms" "$SCH"
grep -qE 'PinnedHostCache.*pin_state|pin_state\(' "$SCH" \
    || flunk "transfer_ms does not consult PinnedHostCache::pin_state"
grep -qE 'kCrossNumaGbps|cross.*numa|cross_node' "$SCH" \
    || flunk "no cross-NUMA bandwidth constant in transfer_ms"
pass "transfer_ms consults PinnedHostCache + uses cross-NUMA bandwidth constant"
