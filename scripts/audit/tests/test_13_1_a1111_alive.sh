#!/bin/bash
# 13.1 — A1111 workers still alive (bot-side, code presence).
source "$(dirname "$0")/../lib_common.sh"
BOT_CS="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs"
[ -d "$BOT_CS" ] || skip "bot dir not present"
[ -f "$BOT_CS/A1111Worker.cs" ] || flunk "A1111Worker.cs missing — bot dropped A1111 support"
grep -qE 'class A1111Worker' "$BOT_CS/A1111Worker.cs" \
    || flunk "A1111Worker class not declared"
skip "A1111Worker present in source; runtime not validated"
