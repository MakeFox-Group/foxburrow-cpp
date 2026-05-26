#!/bin/bash
# 7.2 — Burrow→bot lifecycle: submitted/assigned/running/done/failed.
# Verify via WS frame catalog (subscribers in http_server.cpp + producers wired).
source "$(dirname "$0")/../lib_common.sh"

H="$REPO_ROOT/src/http_server.cpp"
# WS handler must subscribe to each lifecycle event and forward as job_event.
for ev in JobSubmitted JobAssigned JobDone JobFailed JobCancelled; do
    grep -qE "subscribe<${ev}>" "$H" || flunk "WS forwarder missing for ${ev}"
done

# Producer side: work_queue + scheduler_driver should publish them.
WQ="$REPO_ROOT/src/work_queue.cpp"
SD="$REPO_ROOT/src/scheduler_driver.cpp"
for ev in JobSubmitted JobAssigned JobDone JobFailed JobCancelled; do
    grep -qE "${ev}" "$WQ" "$SD" || flunk "no producer reference for ${ev}"
done
pass "all 5 lifecycle events have producer + WS forwarder"
