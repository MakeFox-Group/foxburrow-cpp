#!/bin/bash
# 7.4 — ?gpu=N hard-pin pins every stage to that GPU.
# (We already proved this in 5.9; replay one more for an independent run.)
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"
r=$(post_sync generate "gpu=1&model=z_image_turbo_bf16&width=1024&height=1024&steps=4&cfg=1.0&seed=74&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "submit http=$code"
new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"
bad=$(echo "$new" | grep -E 'stage zimage_[a-z_]+ done' | grep -v 'gpu-1' | head -3)
[ -z "$bad" ] || flunk "stage(s) ran off the pinned GPU: $bad"
pass "?gpu=1 confines every Z-Image stage to cuda:1"
