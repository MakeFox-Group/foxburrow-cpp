#!/bin/bash
# 9.4 — NF4 GEMV sm120 kernel.
source "$(dirname "$0")/../lib_common.sh"
hit=$(grep -rlE 'nf4_gemv|sm_120|sm120.*nf4|nf4.*sm120' "$REPO_ROOT/src" 2>/dev/null | head -1)
[ -n "$hit" ] || flunk "no NF4 sm120 kernel found"
pass "NF4 sm120 kernel located at $hit"
