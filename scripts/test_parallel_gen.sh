#!/bin/bash
# Submit N /generate jobs concurrently and report wall-clock + per-worker
# distribution. Used to verify the stage path fans out across workers
# (after the routing flip) and to baseline against the legacy path
# (before the flip). Daemon must already be running.

set -u
N=${N:-4}
ROOT=$(cd "$(dirname "$0")"/.. && pwd)
BASE_URL=http://127.0.0.1:15888/api/v1/jobs/generate

red()   { printf '\033[31m%s\033[0m\n' "$*"; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
blue()  { printf '\033[34m%s\033[0m\n' "$*"; }
MARK=$(python3 "$ROOT/tools/testset/daemon_log.py" mark) || { red "cannot mark the daemon log"; exit 1; }   # across segments

mkdir -p /tmp/foxgen
rm -f /tmp/foxgen/*.png
# Use a unique mark so we can grep the log for ONLY this run's events
SEED_BASE=$((RANDOM * 1000 + RANDOM))

blue "Submitting $N parallel /generate jobs (seed base $SEED_BASE)..."
t0=$(date +%s.%N)
pids=()
for i in $(seq 1 "$N"); do
    SEED=$((SEED_BASE + i))
    (curl -sS \
        "${BASE_URL}?model=yiffymix_v61XL&prompt=a%20fox%20number%20${i}&width=512&height=512&steps=6&cfg=5&wait=true&seed=${SEED}" \
        -o /tmp/foxgen/r${i}.png \
        -w "[%{http_code} ${SEED} $(date +%s.%3N)] /tmp/foxgen/r${i}.png %{size_download} B\n") &
    pids+=($!)
done

for p in "${pids[@]}"; do wait "$p"; done
t1=$(date +%s.%N)
wall=$(python3 -c "print(f'{$t1 - $t0:.2f}')")
echo
green "Wall clock: ${wall}s for $N jobs"

# Per-worker distribution since MARK
echo
blue "Worker assignments (since this run started):"
WINDOW=$(python3 "$ROOT/tools/testset/daemon_log.py" since "$MARK") || { red "the daemon log's window is not whole"; exit 1; }
printf '%s\n' "$WINDOW" | awk '
    /scheduler: job/ && /generate/ {
        if (printed[$0] == 0) { print; printed[$0]=1 }
    }
' | tail -$((N+2))

echo
blue "Result PNG sizes:"
ls -la /tmp/foxgen/r*.png 2>/dev/null | awk '{print "  "$NF": "$5" B"}'
