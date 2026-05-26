#!/bin/bash
# §12 (stability) — Daemon must survive any single-job OOM and continue
# serving subsequent requests. Stress: pin a hires-fix to the smaller
# card to force a deficit, confirm the daemon stays up and accepts a
# follow-up plain SDXL on the larger card.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Find the smaller-VRAM online card.
small_idx=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
on = [g for g in d if g.get('online', True)]
on.sort(key=lambda g: g['total_vram_bytes'])
print(on[0]['index'])
")

# Force-stress: 2× hires on the smaller card. May OOM-and-recover or
# may complete after eviction; either way daemon must survive.
echo "stress submit pinned to cuda:${small_idx}" >&2
curl -s -o /dev/null --max-time 240 -X POST \
    "${BASE}/jobs/generate?wait_timeout=240000&gpu=${small_idx}&model=xavier_v10&width=1024&height=1024&steps=20&cfg=5.5&seed=$$&prompt=fox&hires_upscale=2&hires_steps=12&hires_denoise=0.45&hires_upscaler=RealESRGAN_x2plus" \
    2>/dev/null || true

# Daemon must respond.
status_code=$(curl -s -o /dev/null -w '%{http_code}' "${BASE}/status")
[ "$status_code" = "200" ] || flunk "daemon /status returned ${status_code} after stress submit — daemon may have crashed"

# A follow-up Generate must succeed. Pick the OTHER card so we test
# routing-around-degradation regardless of whether smaller card went
# offline.
large_idx=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
on = [g for g in d if g.get('online', True)]
on.sort(key=lambda g: -g['total_vram_bytes'])
print(on[0]['index'])
")
code=$(curl -s -o /dev/null --max-time 90 -w '%{http_code}' -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=${large_idx}&model=xavier_v10&width=1024&height=1024&steps=6&cfg=3.5&seed=$(($$+1))&prompt=cat")
[ "$code" = "200" ] || flunk "follow-up Generate on cuda:${large_idx} returned ${code} — daemon not recovering routing after stress"

pass "daemon survived stress, recovered routing — follow-up Generate on cuda:${large_idx} returned 200"
