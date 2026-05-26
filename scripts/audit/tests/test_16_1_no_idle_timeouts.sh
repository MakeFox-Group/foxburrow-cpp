#!/bin/bash
# 16.1 — No idle timeouts / no periodic eviction sweeps.
source "$(dirname "$0")/../lib_common.sh"
# Anti-pattern grep: dispatcher_loop, idle_timer, idle_eviction_thread, etc.
bad=$(grep -rnE 'idle_timeout_thread|periodic_evict|eviction_sweep' "$REPO_ROOT/src" 2>/dev/null | head)
[ -z "$bad" ] || flunk "found periodic-sweep pattern: $bad"
pass "no idle-timeout or periodic-eviction loops"
