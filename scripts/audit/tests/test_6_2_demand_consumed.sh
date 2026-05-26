#!/bin/bash
# 6.2 — FoxModelDemand consumed for placement AND pushed to burrows.
source "$(dirname "$0")/../lib_common.sh"
BOT_CS="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs"
[ -d "$BOT_CS" ] || skip "bot dir not present"
grep -rqE 'GetTargetSlots' "$BOT_CS/FoxModelDemand.cs" \
    || flunk "FoxModelDemand.GetTargetSlots missing"
grep -rqE 'SendLookaheadCoalesced|SendLookahead' "$BOT_CS/BurrowWorker.WireV2.cs" \
    || flunk "BurrowWorker has no SendLookahead* method"
grep -rqE 'SendLookaheadCoalesced' "$BOT_CS/FoxQueueScheduler.cs" \
    || flunk "FoxQueueScheduler does not call SendLookaheadCoalesced"
skip "bot demand-push code present; runtime not validated"
