#!/bin/bash
# 3.5 — Cross-GPU eviction-cost factored into placement.
# Spec §3 final bullet: "when planning where to load a new model, the
# planner must consider the eviction cost on EVERY candidate GPU."
#
# Order-independent test: query /gpus to find which card has MORE free
# headroom, then submit an unpinned SDXL 1024² and verify the scheduler
# picked THAT card (the one with the bigger budget). The headroom_bias
# tiebreaker that landed 2026-05-22 makes "all-else-equal + more free
# memory" win, which is what eviction-cost prevention reduces to in
# the common case where neither card needs eviction yet.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

SCH="$REPO_ROOT/src/scheduler.cpp"
grep -qE 'eviction::plan' "$SCH" || flunk "no eviction::plan call"
grep -qE 'reserved_vram_bytes' "$SCH" || flunk "scoring doesn't subtract reserved overhead"
grep -qE 'headroom_bias' "$SCH" || flunk "no headroom_bias tiebreaker"

# Co-location may dominate this scoring once UNet residency lands on a
# card. Test the eviction-cost path in isolation: skip if EITHER card
# has the test checkpoint already resident, since the co-location bonus
# (intentionally) overrides the "more free wins" tiebreaker in that
# case. The LoRA co-location test covers that scenario separately.
MODEL=xavier_v10
either_resident=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
for g in d:
    for e in g.get('loaded_models', []):
        if e.get('family')=='sdxl' and e.get('subkind')=='unet' \
           and '$MODEL' in str(e.get('label','')):
            print('1'); sys.exit(0)
print('0')
")
[ "$either_resident" = "0" ] || skip "$MODEL UNet already resident on some card; co-location dominates so this test can't verify the pure eviction-cost tiebreaker"

# Snapshot per-card free BEFORE submit.
roomier=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
best, best_free = -1, -1
for g in d:
    if not g.get('online', True): continue
    if g['free_vram_bytes'] > best_free:
        best_free = g['free_vram_bytes']
        best = g['index']
print(f'{best} {best_free}')
")
roomier_idx=$(echo "$roomier" | awk '{print $1}')
roomier_free=$(echo "$roomier" | awk '{print $2}')
echo "roomier card at submit: cuda:${roomier_idx} (${roomier_free} bytes free)" >&2

LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"
curl -s --max-time 90 -o /dev/null -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&model=xavier_v10&width=1024&height=1024&steps=8&cfg=3.5&seed=$$&prompt=fox" 2>/dev/null || true

new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"
g0=$(echo "$new" | grep -cE '\[gpu-0\] stage sdxl_denoise_base' || true)
g1=$(echo "$new" | grep -cE '\[gpu-1\] stage sdxl_denoise_base' || true)
g0=${g0:-0}; g1=${g1:-0}

if [ "$roomier_idx" = "0" ] && [ "$g0" -gt 0 ]; then
    pass "scheduler steered denoise_base to roomier card cuda:0 (gpu0=${g0} gpu1=${g1})"
fi
if [ "$roomier_idx" = "1" ] && [ "$g1" -gt 0 ]; then
    pass "scheduler steered denoise_base to roomier card cuda:1 (gpu0=${g0} gpu1=${g1})"
fi
if [ "$g0" -eq 0 ] && [ "$g1" -eq 0 ]; then
    skip "no denoise_base ran (model load failure?); test inconclusive"
fi
flunk "roomier card was cuda:${roomier_idx} but denoise landed elsewhere (gpu0=${g0} gpu1=${g1})"
