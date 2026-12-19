#!/bin/bash
# 1.5 — Composite Jobs decompose into a Stage DAG (SDXL/Z-Image/Flux2).
# We already proved this in 1.3. Replay one of each to assert.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"

# SDXL.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=3&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "SDXL: http=$code"

# Z-Image.
r=$(post_sync generate "gpu=1&model=z_image_turbo_bf16&width=1024&height=1024&steps=4&cfg=1.0&seed=3&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "Z-Image: http=$code"

new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"

# For each family we should see ≥3 distinct stage tags executed.
for fam in sdxl zimage; do
    distinct=$(echo "$new" | grep -oE "stage ${fam}_[a-z_]+ done" | sort -u | wc -l)
    [ "$distinct" -ge 3 ] || flunk "${fam}: only ${distinct} distinct stages observed (expected ≥3)"
done

pass "SDXL + Z-Image composite jobs decompose into stage DAGs (≥3 stages each observed)"
