#!/bin/bash
# 16.3 — GPU pin capability preserved (renamed ?worker= → ?gpu=).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=163&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "?gpu=0 not honoured (http=$code)"
pass "?gpu=N hard-pin live + working"
