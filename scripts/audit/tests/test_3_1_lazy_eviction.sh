#!/bin/bash
# 3.1 — Lazy eviction (no background sweeps).
# Verify: no periodic sweeper thread loops in src/. Eviction triggered only
# from ensure_vram_for_stage / reserve_for / hard_teardown.
source "$(dirname "$0")/../lib_common.sh"

# Anti-pattern: a thread loop that calls evict() periodically.
bad=$(grep -rnE 'std::this_thread::sleep_for.*\n.*evict|while.*evict|periodic.*evict' \
      "$REPO_ROOT/src" 2>/dev/null | head)
if [ -n "$bad" ]; then
    flunk "possible background-eviction sweeper: $bad"
fi
# Eviction call-sites should be demand-driven:
require_grep "ensure_vram_for_stage" "$REPO_ROOT/include/foxburrow/component_manager.hpp"

pass "no background eviction sweep observed; eviction is demand-driven"
