#!/bin/bash
# 6.4 — Capability check collapsed: one source of truth (CanRunJobKind).
source "$(dirname "$0")/../lib_common.sh"
BOT_CS="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs"
[ -d "$BOT_CS" ] || skip "bot dir not present"
# Newer code path uses CanRunJobKind. Legacy Capabilities.Contains still exists
# but should be a back-compat alias.
grep -rqE 'CanRunJobKind' "$BOT_CS" \
    || flunk "no CanRunJobKind method on Worker"
skip "code presence ok; runtime not validated"
