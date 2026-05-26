#!/bin/bash
# §3 (lazy eviction) — "Until the triggering event, every loaded model
# stays hot. No idle timeouts. No background eviction sweeps. No
# periodic GC." Behavioural verification: load a checkpoint, do
# nothing for 10 s, and confirm the checkpoint is still resident.
#
# Source-level audit (rows 16.1 / 17.4) already grep-confirms there are
# no idle-timeout loops. This test is the behavioural counterpart.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

MODEL=xavier_v10
# Pin to cuda:1 (5080 16 GiB) so the warm submit doesn't run hot
# against the 4070S's residency budget.
echo "load $MODEL on cuda:1" >&2
curl -s -o /dev/null --max-time 90 -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=1&model=${MODEL}&width=1024&height=1024&steps=6&cfg=3.5&seed=$$&prompt=fox" \
    2>/dev/null || flunk "warm submit failed"

# Confirm UNet resident.
unet_bytes_before=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
g1 = [g for g in d if g['index']==1][0]
print(sum(e['bytes'] for e in g1.get('loaded_models', [])
          if e.get('family')=='sdxl' and e.get('subkind')=='unet'
          and '$MODEL' in str(e.get('label',''))))
")
[ "$unet_bytes_before" -gt 0 ] || flunk "UNet didn't load resident after warm submit"

# Idle wait. Sleep across the largest "could-be-idle-timeout" window
# we'd plausibly find in any sane GC implementation. If a sweep is
# going to fire it'll fire by 10 s.
sleep 10

unet_bytes_after=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
g1 = [g for g in d if g['index']==1][0]
print(sum(e['bytes'] for e in g1.get('loaded_models', [])
          if e.get('family')=='sdxl' and e.get('subkind')=='unet'
          and '$MODEL' in str(e.get('label',''))))
")
[ "$unet_bytes_after" -eq "$unet_bytes_before" ] \
    || flunk "UNet eviction fired during 10 s idle window — was ${unet_bytes_before} B, now ${unet_bytes_after} B (some idle-timeout sweep is running)"

pass "UNet stayed resident across 10 s of idle (${unet_bytes_after} B; no background eviction sweep)"
