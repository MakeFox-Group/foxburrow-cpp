#!/bin/bash
# 5.6 — (6) Health penalty (recent errors decay).
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "health_penalty" "$SCH"
require_grep "last_error_at" "$SCH"
pass "health_penalty present + consults Gpu::last_error_at()"
