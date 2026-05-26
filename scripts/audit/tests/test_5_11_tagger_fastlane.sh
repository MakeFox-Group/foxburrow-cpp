#!/bin/bash
# 5.11 — Tagger fast-lane via scheduling-class priority bias (not separate thread).
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "sched_class_bias" "$SCH"
grep -qE 'SchedulingClass::Tag.*-300|Tag.*-300\.0' "$SCH" \
    || flunk "Tag scheduling-class bias (-300) not in scheduler.cpp"
pass "sched_class_bias present + Tag class biased ahead"
