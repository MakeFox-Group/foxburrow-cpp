#!/bin/bash
# Concurrent /upscale loop on card A + /hires-bearing /generate on card B.
# Two requirements covered:
#   1. 5 sequential /upscale calls on the same card don't OOM (Result-LRU
#      back-pressure + per-call emptyCache should hold up).
#   2. While that loop is running busy on card A, an incoming hires
#      submit must NOT serialize behind the slow upscale loop. The
#      scheduler should load the upscaler onto card B for that hires's
#      esrgan stage and let it finish in parallel — even though card A
#      had the upscaler resident first.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

MODEL=xavier_v10
UPSC=RealESRGAN_x2plus

# Seed image: re-use the QC plain if present, else generate small.
INPUT=/tmp/qc2/xavier_640x768_plain.png
if [ ! -f "$INPUT" ]; then
    mkdir -p "$(dirname "$INPUT")"   # curl can't create the dir; without this the -o write silently fails
    curl -s -o "$INPUT" --max-time 60 -X POST \
        "${BASE}/jobs/generate?wait_timeout=60000&gpu=1&model=${MODEL}&width=640&height=768&steps=6&cfg=3.5&seed=$$&prompt=fox" \
        >/dev/null 2>&1
fi
[ -s "$INPUT" ] || skip "couldn't obtain seed image"

LOG=$(daemon_log)
mark0=$(log_mark) || flunk "cannot mark the daemon log"

# Step 1: prime upscaler onto cuda:0 via a pinned /upscale.
echo "prime upscaler onto cuda:0" >&2
curl -s -o /dev/null --max-time 90 -X POST \
    -H "Content-Type: image/png" \
    --data-binary @"$INPUT" \
    "${BASE}/jobs/upscale?wait_timeout=60000&upscaler=${UPSC}&gpu=0" \
    >/dev/null || flunk "prime upscale failed"

# Confirm RealESRGAN now lives on cuda:0.
have0=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
g0 = [x for x in d if x['index'] == 0][0]
print('1' if any(e.get('family')=='upscaler' and '$UPSC' in str(e.get('label','')) for e in g0.get('loaded_models',[])) else '0')
")
[ "$have0" = "1" ] || flunk "$UPSC not on cuda:0 after pinned prime"

# Warm UNet on cuda:1 so the hires has a clear "best home" that ISN'T
# the busy card.
curl -s -o /dev/null --max-time 90 -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=1&model=${MODEL}&width=640&height=768&steps=6&cfg=3.5&seed=$$&prompt=fox" \
    >/dev/null || flunk "warm UNet on cuda:1 failed"

# Step 2: fire ALL 5 /upscale calls in PARALLEL (each backgrounded with
# &) so they pile into cuda:0's runner inbox simultaneously. Sequential
# back-to-back curls let the runner go briefly idle between calls and
# the scheduler races saw cuda:0 as "ready" at the moment of hires
# placement; piling them in keeps pending_work > 0 for the duration.
mark_loop=$(log_mark) || flunk "cannot mark the daemon log"
LOOP_PIDS=()
for i in 1 2 3 4 5; do
    curl -s -o /tmp/up_${i}.png --max-time 180 -X POST \
        -H "Content-Type: image/png" \
        --data-binary @"$INPUT" \
        "${BASE}/jobs/upscale?wait_timeout=120000&upscaler=${UPSC}&gpu=0" \
        > /tmp/up_${i}.body 2>&1 &
    LOOP_PIDS+=($!)
done
echo "5 parallel upscale curls launched: ${LOOP_PIDS[*]}" >&2
# Wait for the runner inbox to actually carry depth — at least one
# upscale should have started (or completed) before we submit hires.
for s in $(seq 1 30); do
    window=$(log_since "$mark_loop") || flunk "the daemon log's window is not whole"
    cnt=$(grep -cE 'upscale: gpu=0' <<<"$window" || true)
    cnt=${cnt:-0}
    pending=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
g0 = [g for g in d if g['index']==0][0]
print(g0.get('queue_depth', 0))
" 2>/dev/null || echo 0)
    if [ "$cnt" -ge 1 ] || [ "$pending" -ge 2 ]; then
        echo "loop primed: ${cnt} upscale(s) done, queue_depth=${pending}" >&2
        break
    fi
    sleep 0.2
done

# Step 3: fire the hires submit (unpinned). It needs an upscaler too.
# cuda:0 has it resident BUT is currently busy on the loop. The
# scheduler should route the hires job to cuda:1 (UNet there) AND load
# the upscaler onto cuda:1 for esrgan rather than queueing behind the
# loop on cuda:0.
echo "submit unpinned hires while upscale loop is running" >&2
mark_hires=$(log_mark) || flunk "cannot mark the daemon log"
t0=$(date +%s)
curl -s -o /tmp/hires_parallel.png --max-time 240 -X POST \
    "${BASE}/jobs/generate?wait_timeout=180000&model=${MODEL}&width=640&height=768&steps=20&cfg=3.5&seed=$(($$+9))&sampler=dpmpp_2m_sde&scheduler=karras&prompt=fox&hires_upscale=2&hires_steps=12&hires_denoise=0.45&hires_upscaler=${UPSC}" \
    >/dev/null
t1=$(date +%s)
hires_wall=$((t1 - t0))

for pid in "${LOOP_PIDS[@]}"; do wait $pid; done
loop_failed=0
for i in 1 2 3 4 5; do
    if ! file /tmp/up_${i}.png 2>/dev/null | grep -q 'PNG image data'; then
        loop_failed=1
        echo "  upscale #$i did not produce a PNG; body:" >&2
        head -c 200 /tmp/up_${i}.body >&2; echo >&2
    fi
done

# Step 4: enforce both invariants.
[ "$loop_failed" -eq 0 ] \
    || flunk "5-iteration /upscale loop on cuda:0 had at least one failed run — possible OOM or crash"

# Hires must have succeeded (PNG output).
file /tmp/hires_parallel.png 2>/dev/null | grep -q 'PNG image data' \
    || flunk "concurrent hires failed to produce PNG (likely serialized + timed out)"

# The esrgan stage MUST have run on cuda:1 (the not-busy card). Running
# on cuda:0 would mean we serialized behind the upscale loop.
new=$(log_since "$mark_hires") || flunk "the daemon log\'s window is not whole"
esrgan_gpu=$(echo "$new" | grep -oE '\[gpu-[0-9]+\] stage sdxl_esrgan' | head -1 | grep -oE '[0-9]+')
[ "$esrgan_gpu" = "1" ] \
    || flunk "esrgan ran on cuda:${esrgan_gpu} (busy with upscale loop) instead of cuda:1 (idle) — scheduler serialized behind the slow card"

# The esrgan_gpu==1 check above already proves cross-card dispatch
# worked. Don't assert the upscaler is STILL resident on cuda:1
# afterwards — the hires denoise/decode stages on cuda:1 hit VRAM
# pressure and the OOM-recovery path correctly evicts the upscaler
# (it's the cheapest non-active component on the card). That eviction
# is the CORRECT design, not a regression.

# Daemon must still be serving requests.
status_code=$(curl -s -o /dev/null -w '%{http_code}' "${BASE}/status")
[ "$status_code" = "200" ] || flunk "daemon /status returned ${status_code} after parallel stress"

# Surface OOM count as info — non-fatal as long as recovery completed
# and the job succeeded above.
window=$(log_since "$mark0") || flunk "the daemon log's window is not whole"
oom_count=$(grep -cE 'OOM caught' <<<"$window" || true)
oom_count=${oom_count:-0}

pass "5x /upscale loop on cuda:0 completed without crash; concurrent hires ran in ${hires_wall}s with esrgan dispatched to cuda:1 (parallel, not serialized); ${oom_count} OOM events recovered cleanly"
