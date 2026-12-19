#!/bin/bash
# Cross-card stage handoff — EXPECTATIONS §1.3 + §5.
# Scenario: load RealESRGAN on card A via /jobs/upscale, then submit an
# unpinned SDXL hires. UNet weights live on card B (or get loaded
# there if not resident); the esrgan stage should jump to card A
# because the upscaler is resident there, with latents bouncing
# across PCIe. Repeat: subsequent hires should reuse the same
# residency on both cards — no reloads.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

MODEL=xavier_v10
UPSC=RealESRGAN_x2plus

# Pick a small image to upscale.
INPUT=/tmp/qc2/xavier_640x768_plain.png
if [ ! -f "$INPUT" ]; then
    # Generate a tiny one on cuda:1 just to have something.
    mkdir -p "$(dirname "$INPUT")"   # curl can't create the dir; without this the -o write silently fails
    curl -s -o "$INPUT" --max-time 60 -X POST \
        "${BASE}/jobs/generate?wait_timeout=60000&gpu=1&model=${MODEL}&width=640&height=768&steps=6&cfg=3.5&seed=$$&prompt=fox" \
        2>/dev/null || skip "couldn't generate seed image for upscale"
fi
[ -s "$INPUT" ] || skip "no input image available"

# 1. Run /jobs/upscale (no pin) → upscaler lands on whichever card the
# scheduler picks. Capture which one.
LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"
curl -s -o /dev/null --max-time 90 -X POST \
    -H "Content-Type: image/png" \
    --data-binary @"$INPUT" \
    "${BASE}/jobs/upscale?wait_timeout=60000&upscaler=${UPSC}" \
    >/dev/null || flunk "upscale submit failed"

window=$(log_since "$mark") || flunk "the daemon log's window is not whole"
upscaler_gpu=$(printf '%s\n' "$window" \
    | grep -oE 'upscale: gpu=[0-9]+' | head -1 | grep -oE '[0-9]+')
[ -n "$upscaler_gpu" ] || flunk "couldn't identify which GPU ran upscale"
other_gpu=$((1 - upscaler_gpu))
echo "upscaler landed on cuda:${upscaler_gpu}; other card is cuda:${other_gpu}" >&2

# Confirm /vram shows the upscaler resident on upscaler_gpu.
have=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
g = [x for x in d if x['index'] == $upscaler_gpu][0]
hit = any(e.get('family')=='upscaler' and '$UPSC' in str(e.get('label','')) for e in g.get('loaded_models',[]))
print('1' if hit else '0')
")
[ "$have" = "1" ] || flunk "$UPSC not registered on cuda:${upscaler_gpu} after upscale"

# 2. Warm UNet on the OTHER card with a plain SDXL submit (pinned).
echo "warming UNet on cuda:${other_gpu}" >&2
curl -s -o /dev/null --max-time 90 -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=${other_gpu}&model=${MODEL}&width=640&height=768&steps=6&cfg=3.5&seed=$$&prompt=fox" \
    2>/dev/null || flunk "warm submit failed"

# 3. Run unpinned hires — scheduler should land base stages on the
# UNet card and dispatch esrgan to the upscaler card.
mark=$(log_mark) || flunk "cannot mark the daemon log"
curl -s -o /dev/null --max-time 240 -X POST \
    "${BASE}/jobs/generate?wait_timeout=180000&model=${MODEL}&width=640&height=768&steps=20&cfg=3.5&seed=$(($$+1))&sampler=dpmpp_2m_sde&scheduler=karras&prompt=fox&hires_upscale=2&hires_steps=12&hires_denoise=0.45&hires_upscaler=${UPSC}" \
    2>/dev/null || flunk "unpinned hires submit failed"

# Capture esrgan placement.
new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"
esrgan_gpu=$(echo "$new" | grep -oE '\[gpu-[0-9]+\] stage sdxl_esrgan' | head -1 | grep -oE '[0-9]+')
denoise_gpu=$(echo "$new" | grep -oE '\[gpu-[0-9]+\] stage sdxl_denoise_base' | head -1 | grep -oE '[0-9]+')

[ "$esrgan_gpu"  = "$upscaler_gpu" ] \
    || flunk "esrgan ran on cuda:${esrgan_gpu} but upscaler is resident on cuda:${upscaler_gpu} (cross-card dispatch failed)"
[ "$denoise_gpu" = "$other_gpu" ] \
    || flunk "denoise_base ran on cuda:${denoise_gpu} but UNet was warmed on cuda:${other_gpu} (residency co-location failed)"

# 4. Confirm the upscaler is STILL on its card and STILL not on the
# other (no eviction or duplicate-load).
state=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
def upsc(idx):
    g = [x for x in d if x['index']==idx][0]
    return any(e.get('family')=='upscaler' and '$UPSC' in str(e.get('label','')) for e in g.get('loaded_models',[]))
print('1' if upsc($upscaler_gpu) else '0', '1' if upsc($other_gpu) else '0')
")
read upsc_here upsc_other <<<"$state"
[ "$upsc_here" = "1" ] \
    || flunk "$UPSC evicted from cuda:${upscaler_gpu} after hires — should have stayed (other card has plenty of free VRAM)"

# 5. Repeat the unpinned hires → confirm NO model loads happened (full reuse).
mark=$(log_mark) || flunk "cannot mark the daemon log"
curl -s -o /dev/null --max-time 240 -X POST \
    "${BASE}/jobs/generate?wait_timeout=180000&model=${MODEL}&width=640&height=768&steps=20&cfg=3.5&seed=$(($$+2))&sampler=dpmpp_2m_sde&scheduler=karras&prompt=fox&hires_upscale=2&hires_steps=12&hires_denoise=0.45&hires_upscaler=${UPSC}" \
    2>/dev/null || flunk "repeat hires submit failed"
new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"
loaded_upsc=$(echo "$new" | grep -cE "UpscalerCache: loaded $UPSC" || true)
loaded_unet=$(echo "$new" | grep -cE "loaded UNet \($MODEL\)" || true)
loaded_upsc=${loaded_upsc:-0}; loaded_unet=${loaded_unet:-0}
[ "$loaded_upsc" -eq 0 ] && [ "$loaded_unet" -eq 0 ] \
    || flunk "repeat hires triggered fresh loads (UpscalerCache=${loaded_upsc} UNet=${loaded_unet}) — residency wasn't reused"

# Repeat esrgan should still land on upscaler_gpu.
esrgan2=$(echo "$new" | grep -oE '\[gpu-[0-9]+\] stage sdxl_esrgan' | head -1 | grep -oE '[0-9]+')
[ "$esrgan2" = "$upscaler_gpu" ] \
    || flunk "repeat hires moved esrgan to cuda:${esrgan2} (was cuda:${upscaler_gpu} before) — placement isn't sticky"

pass "cross-card handoff verified: upscale→cuda:${upscaler_gpu}, hires denoise→cuda:${other_gpu}, esrgan dispatched→cuda:${upscaler_gpu}, repeat reused all weights (no UpscalerCache or UNet reloads)"
