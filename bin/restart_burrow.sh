#!/bin/bash
# Restart foxburrowd, waiting on CONDITIONS rather than fixed sleeps.
#
# The old sequence was `pkill; sleep 22; launch; sleep 50` -- ~72s every time,
# regardless of how long anything actually took. Both waits exist for real
# reasons, but neither is a fixed duration:
#
#   - after the kill, the CUDA context has to tear down before a new process can
#     take the card. That is observable as the GPU's memory dropping, so poll it.
#   - after the launch, the daemon is ready when its API answers. Poll that.
#
# Typically ~25s instead of ~72s, and it never returns before the daemon is
# actually serving -- which the fixed sleep could not guarantee either.
set -u
ROOT=/home/makefoxbot/dev/foxburrow-cpp
LOG=${1:-/home/makefoxbot/dev/tmp/h3run.log}
PORT=15888

pkill -x foxburrowd 2>/dev/null
for _ in $(seq 1 60); do pgrep -x foxburrowd >/dev/null || break; sleep 0.5; done

# CUDA context teardown: wait for the card to actually release its memory. The
# 20s fixed sleep this replaces was sized for the worst case; usually it is far
# less, and occasionally more (a wedged context), which the sleep would miss.
for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tail -1)
    [ -n "${used:-}" ] && [ "$used" -lt 500 ] && break
    sleep 0.5
done

cd "$ROOT" || exit 1
nohup ./build/foxburrowd --config foxburrow.ini > "$LOG" 2>&1 &

# Ready when the API answers, not when a timer expires.
for i in $(seq 1 120); do
    if curl -sf --max-time 2 "http://127.0.0.1:$PORT/api/v1/status" >/dev/null 2>&1; then
        echo "[restart] burrow up in $((i/2))s"
        exit 0
    fi
    pgrep -x foxburrowd >/dev/null || { echo "[restart] FAILED — process died; see $LOG"; tail -5 "$LOG"; exit 1; }
    sleep 0.5
done
echo "[restart] TIMEOUT — no API after 60s; see $LOG"
exit 1
