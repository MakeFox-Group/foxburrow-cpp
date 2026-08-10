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
TMPDIR_FB=/home/makefoxbot/dev/tmp
PORT=15888

# DEFAULT LOG = the NEXT run<N>.log, never a fixed name.
#
# This defaulted to a constant h3run.log, which quietly broke every observer the
# moment it was used: the health check reads "the newest run*.log", so a restart
# froze run31.log at the instant of the kill and pointed the live daemon at a
# file nobody was watching. The checks then read a dead file and reported it
# healthy -- the worst possible failure for a monitor, since it is
# indistinguishable from "nothing is wrong" right when something is.
#
# Rolling the number forward keeps one log per daemon lifetime (so a restart is
# always visible as a boundary) AND keeps "newest run*.log" true by
# construction. An explicit path argument still wins, for one-off runs.
if [ $# -ge 1 ]; then
    LOG=$1
else
    n=0
    for f in "$TMPDIR_FB"/run[0-9]*.log; do
        [ -e "$f" ] || continue
        b=${f##*/run}; b=${b%.log}
        case "$b" in ''|*[!0-9]*) continue ;; esac
        [ "$b" -gt "$n" ] && n=$b
    done
    LOG="$TMPDIR_FB/run$((n + 1)).log"
fi

pkill -x foxburrowd 2>/dev/null
for _ in $(seq 1 60); do pgrep -x foxburrowd >/dev/null || break; sleep 0.5; done

# CUDA context teardown: wait for EVERY card to actually release its memory.
# The 20s fixed sleep this replaces was sized for the worst case; usually it is
# far less, and occasionally more (a wedged context), which the sleep would
# miss. `tail -1` here watched ONE GPU (the last in enumeration order) on a
# multi-GPU box, so a wedged context on any other card sailed through the gate
# and the new daemon's carve raced the old context's teardown (D57).
for _ in $(seq 1 60); do
    worst=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
    [ -n "${worst:-}" ] && [ "$worst" -lt 500 ] && break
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
