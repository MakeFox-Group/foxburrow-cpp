#!/bin/bash
# 5.7 — (7) Thermal penalty.
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "thermal_penalty" "$SCH"
require_grep "throttled_now" "$SCH"
pass "thermal_penalty present + consults Gpu::throttled_now()"
