#!/bin/bash
# 5.9 — Stage pin inheritance from parent Job (?gpu=N applies to every stage).
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "pinned_gpu" "$SCH"

# Behavioural: submit with ?gpu=0; daemon log stage execution events should
# all carry [gpu-0] tag.
ensure_daemon
LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=59&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "submit http=$code"
new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"
# Every "stage X done in Yms" line for this run should be tagged [gpu-0].
bad=$(echo "$new" | grep -E 'stage sdxl_[a-z_]+ done' | grep -v 'gpu-0' | head -3)
[ -z "$bad" ] || flunk "stage(s) ran on a non-pinned GPU: $bad"
pass "?gpu=0 propagates to every stage; all observed stages ran on cuda:0"
