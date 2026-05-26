#!/bin/bash
# 5.2 — (2) Residency bonus in score.
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "residency_bonus" "$SCH"
pass "residency_bonus present in scheduler scoring"
