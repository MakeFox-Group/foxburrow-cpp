#!/bin/bash
# 4.3 — Event catalog: every spec'd event type declared as a struct in events.hpp.
source "$(dirname "$0")/../lib_common.sh"

E="$REPO_ROOT/include/foxburrow/events.hpp"
require_file "$E"
missing=()
for ev in GpuOnline GpuOffline GpuBusy GpuReady GpuThrottle \
          JobSubmitted JobAssigned JobDone JobFailed JobCancelled \
          StageReady StageAssigned StageStarted StageDone StageFailed StageCancelled \
          ModelLoaded ModelEvicted ModelDiscovered ModelRemoved \
          DemandUpdated LookaheadUpdated ResultReleased \
          PinnedMirrorAdded PinnedMirrorEvicted PinnedHostPressure PinnedSlotReturned \
          ConfigReloaded AllocatorFragmented TransferDone JobTimeout; do
    grep -qE "^struct ${ev}\\b" "$E" || missing+=("$ev")
done
[ "${#missing[@]}" -eq 0 ] || flunk "missing event structs: ${missing[*]}"
pass "all 31 spec'd event types declared as structs in events.hpp"
