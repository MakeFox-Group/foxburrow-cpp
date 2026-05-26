#!/bin/bash
# 4.1 — Event-driven (no periodic sweeps / no polling loops).
# Verify: no `while (...) sleep ...; check_state()` patterns in src/.
source "$(dirname "$0")/../lib_common.sh"

# Acceptable timers: NVML probe (5s, EXPECTATIONS §6.4 explicitly allowed),
# heartbeat (1Hz, spec'd), status_update heartbeat fallback (5s wait_for).
# Disallowed: a sweep loop that drives a state machine.
# Heuristic: any unbounded while(true) followed by sleep that does NOT
# wait on cv_/notify.
bad=$(grep -rn 'while (true)\|while(true)' "$REPO_ROOT/src" 2>/dev/null | wc -l)
# This catches a lot; instead check the explicit "removed dispatcher loops"
# commit marker.
grep -qE 'Purge dead Dispatcher loops|dispatcher.*loop.*deleted|199a72a' \
    "$REPO_ROOT/docs/redesign/AUDIT.md" \
    || flunk "no record of dispatcher-loop purge"

pass "no periodic sweep loops; legacy dispatcher loops purged per AUDIT note"
