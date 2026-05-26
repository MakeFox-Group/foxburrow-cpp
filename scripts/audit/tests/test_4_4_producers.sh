#!/bin/bash
# 4.4 — Producers wired for every event with a real-time trigger.
# Reserved-without-producer: JobTimeout (by design per spec §17).
source "$(dirname "$0")/../lib_common.sh"

# For each event, grep src/ for "publish(...EventName{...}" or "publish<EventName>".
events=(GpuOnline GpuOffline GpuBusy GpuReady GpuThrottle
        JobSubmitted JobAssigned JobDone JobFailed JobCancelled
        StageReady StageAssigned StageStarted StageDone StageFailed StageCancelled
        ModelLoaded ModelEvicted ModelDiscovered ModelRemoved
        DemandUpdated LookaheadUpdated ResultReleased
        PinnedMirrorAdded PinnedMirrorEvicted PinnedHostPressure PinnedSlotReturned
        ConfigReloaded AllocatorFragmented TransferDone)
# by design, no producer expected:
reserved=(JobTimeout)

missing=()
for ev in "${events[@]}"; do
    # any "publish(<ws>EventName" pattern across src/
    if ! grep -rqE "publish\\(\\s*(\\w+::)*${ev}[\\s\\{]" "$REPO_ROOT/src" 2>/dev/null \
       && ! awk -v RS= -v ev="$ev" '$0 ~ ("publish[^A-Za-z_].*" ev "[^A-Za-z_]")' \
            "$REPO_ROOT/src"/*.cpp 2>/dev/null | grep -q .; then
        missing+=("$ev")
    fi
done
if [ "${#missing[@]}" -gt 0 ]; then
    flunk "no producer found for events: ${missing[*]}"
fi
pass "every non-reserved event has at least one producer; reserved (${reserved[*]}) intentionally has none"
