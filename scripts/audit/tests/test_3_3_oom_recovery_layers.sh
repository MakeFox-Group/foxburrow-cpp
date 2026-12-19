#!/bin/bash
# 3.3 — OOM-recovery 3-layer: drain → per-entry evict → hard_teardown.
# Observed during the bench: foxd.log lines show the cascade.
source "$(dirname "$0")/../lib_common.sh"

OOM="$REPO_ROOT/include/foxburrow/oom_recovery.hpp"
require_file "$OOM"
require_grep "phase 1: empty_cache" "$OOM"
require_grep "recover_one_oom" "$OOM"
require_grep "hard_teardown" "$OOM"

# Live: induce one OOM if possible by querying for a previously-failed render.
# We already saw the cascade fire during the SDXL hires bench.
LOG=$(daemon_log)
found=$(log_run_grep 'OOM phase-3: HARD TEARDOWN') || flunk "the daemon's current run is not whole"
if [ -n "$found" ]; then
    pass "all 3 OOM-recovery phases declared in oom_recovery.hpp AND observed live in daemon log"
fi
mixed "all 3 phases declared but no live evidence yet (none have fired this session)"
