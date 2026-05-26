#!/bin/bash
# 15.5 — Wire-level GPU pin renamed from ?worker= to ?gpu= (per PLAN Q12).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
# ?gpu=N must work.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=155&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "?gpu=0 not honoured (http=$code)"
# ?worker=N must NOT be accepted (legacy alias removed per PLAN.md Q12).
grep -qE 'q\.find\("worker"\)' "$REPO_ROOT/src/http_server.cpp" \
    && flunk "?worker= still parsed (should be removed)"
pass "?gpu=N works; ?worker= alias removed from http_server.cpp"
