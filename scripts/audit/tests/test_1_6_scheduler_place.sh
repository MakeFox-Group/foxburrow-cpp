#!/bin/bash
# 1.6 — Scheduler has place(Job) + place(Stage) sharing one scoring core.
# Code check: src/scheduler.cpp must have both methods routed through a
# common score function.
source "$(dirname "$0")/../lib_common.sh"

SCH="$REPO_ROOT/src/scheduler.cpp"
require_file "$SCH"
require_grep "score_and_pick" "$SCH"
# place(Job) and place(Stage) overloads should both exist.
require_grep "Scheduler::place\\(.*Job" "$SCH"
require_grep "Scheduler::place\\(.*Stage" "$SCH"

pass "scheduler.cpp has place(Job) + place(Stage) + shared score_and_pick"
