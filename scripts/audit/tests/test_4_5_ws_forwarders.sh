#!/bin/bash
# 4.5 — WS forwarders subscribe to every event type so external observers see them.
source "$(dirname "$0")/../lib_common.sh"

H="$REPO_ROOT/src/http_server.cpp"
# Subscribers should exist for the major catalog items the bot relies on.
required_subscribers=(JobSubmitted JobAssigned JobDone JobFailed JobCancelled
                      GpuOffline GpuOnline GpuThrottle
                      PinnedMirrorAdded PinnedMirrorEvicted
                      ConfigReloaded ModelDiscovered ModelRemoved
                      TransferDone AllocatorFragmented)
missing=()
for ev in "${required_subscribers[@]}"; do
    grep -qE "subscribe<${ev}>" "$H" || missing+=("$ev")
done
[ "${#missing[@]}" -eq 0 ] || flunk "WS forwarder missing for: ${missing[*]}"
pass "WS forwarders subscribed to all required catalog events"
