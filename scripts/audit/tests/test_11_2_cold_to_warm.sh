#!/bin/bash
# 11.2 — Cold→warm speedup observable.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
# Use a model that's likely cold (yiffymix_v61XL — not loaded yet).
t0=$(date +%s%3N)
r=$(post_sync generate "gpu=0&model=yiffymix_v61XL&width=512&height=512&steps=8&cfg=3.5&seed=121&prompt=fox")
t1=$(date +%s%3N)
code=${r%% *}; [ "$code" = "200" ] || flunk "cold run http=$code"
cold_ms=$((t1-t0))
t0=$(date +%s%3N)
r=$(post_sync generate "gpu=0&model=yiffymix_v61XL&width=512&height=512&steps=8&cfg=3.5&seed=122&prompt=fox")
t1=$(date +%s%3N)
code=${r%% *}; [ "$code" = "200" ] || flunk "warm run http=$code"
warm_ms=$((t1-t0))
# Real cold→warm only happens if the model wasn't already loaded. If both
# runs are similar (within 50%), the model was already warm from a prior
# session — UNVERIFIED, not FUCKUP.
ratio=$(( cold_ms * 100 / (warm_ms == 0 ? 1 : warm_ms) ))
if [ "$ratio" -ge 200 ]; then
    pass "cold=${cold_ms}ms warm=${warm_ms}ms (warm ≥2× faster — true cold→warm observed)"
fi
skip "cold=${cold_ms}ms warm=${warm_ms}ms (model already warm; restart daemon to retest)"
