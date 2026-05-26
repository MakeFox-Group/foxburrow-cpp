#!/bin/bash
# 8.2 — preserveQueuePosition re-queue (bot side).
source "$(dirname "$0")/../lib_common.sh"

BOT="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs/FoxQueue.cs"
[ -f "$BOT" ] || skip "bot source not at $BOT"
grep -qE 'preserveQueuePosition' "$BOT" \
    || flunk "FoxQueue.Enqueue lacks preserveQueuePosition parameter"
skip "bot code carries preserveQueuePosition; runtime not validated (bot service stale)"
