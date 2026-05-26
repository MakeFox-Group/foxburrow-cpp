#!/bin/bash
# 7.3 — Burrow disconnect → re-queue all in-flight (bot side).
# Bot is not running in this test environment, so this is code-presence only.
source "$(dirname "$0")/../lib_common.sh"

BOT="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs/BurrowWorker.WireV2.cs"
[ -f "$BOT" ] || skip "bot source not present at $BOT"

# On WS close, the bot iterates _burrowActiveTasks and re-queues each.
grep -qE 'preserveQueuePosition' "$BOT" \
    || flunk "BurrowWorker.WireV2 has no preserveQueuePosition re-queue"
grep -qE '_burrowActiveTasks\.Keys' "$BOT" \
    || flunk "BurrowWorker.WireV2 does not iterate _burrowActiveTasks for re-queue"
skip "code present in bot; cannot validate runtime without restarting bot service"
