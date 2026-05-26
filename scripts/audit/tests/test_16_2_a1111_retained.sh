#!/bin/bash
# 16.2 — A1111 support retained (back-compat).
source "$(dirname "$0")/../lib_common.sh"
BOT="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs/A1111Worker.cs"
[ -f "$BOT" ] || flunk "A1111Worker.cs missing"
grep -qE 'StableDiffusion ' "$BOT" \
    || flunk "A1111Worker no longer uses Autofocus StableDiffusion client"
pass "A1111Worker.cs intact with Autofocus client"
