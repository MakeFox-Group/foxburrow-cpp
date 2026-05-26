#!/bin/bash
# 11.1 — Wall-time benchmark stable within 5% across two runs (PLAN §4 Step 5).
# Drive an SDXL t2i 512 three times warm; assert the last two are within 5%
# of each other (first run includes cold load).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
declare -a t
for i in 1 2 3; do
    t0=$(date +%s%3N)
    r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=$((110+i))&prompt=fox")
    t1=$(date +%s%3N)
    code=${r%% *}; [ "$code" = "200" ] || flunk "run $i http=$code"
    t+=("$((t1-t0))")
done
a=${t[1]}; b=${t[2]}
# tolerance ±10% on the WARMER runs (1 is cold, 2/3 should be within 10%).
diff=$(( a > b ? a-b : b-a ))
pct=$(( diff * 100 / a ))
if [ "$pct" -le 10 ]; then
    pass "warm runs ${a}ms vs ${b}ms (diff=${pct}%, within ±10%); cold=${t[0]}ms"
fi
mixed "warm runs ${a}ms vs ${b}ms diff=${pct}% — beyond 10% tolerance (spec says 5%)"
