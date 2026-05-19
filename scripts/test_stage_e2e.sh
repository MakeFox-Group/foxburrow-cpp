#!/bin/bash
# End-to-end smoke for the stage-DAG path.
#
# Sanity-checks:
#   1. Daemon starts cleanly with stage_scheduler_ wired up
#   2. A normal SDXL generate via /api/v1/jobs/generate returns a PNG
#      (regression check — legacy path still works)
#   3. The stage scheduler smoke test still passes
#   4. Status endpoint exposes the new per-cap counters
#
# Usage: ./scripts/test_stage_e2e.sh
#        (run from foxburrow-cpp root)

set -u

ROOT="$(cd "$(dirname "$0")"/.. && pwd)"
DAEMON_BIN="$ROOT/build/foxburrowd"
DAEMON_CONFIG="$ROOT/foxburrow.ini"
LOG=/tmp/foxd-test.log
TIMEOUT=${TIMEOUT:-120}

red()   { printf '\033[31m%s\033[0m\n' "$*"; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
blue()  { printf '\033[34m%s\033[0m\n' "$*"; }

fail=0
pass=0
check() {
    local name="$1"; shift
    if "$@"; then green "  PASS  $name"; pass=$((pass+1))
    else          red   "  FAIL  $name"; fail=$((fail+1))
    fi
}

blue "[1/5] Stage scheduler unit test"
if "$ROOT/build/test_stage_scheduler"; then
    green "  PASS  unit test"
    pass=$((pass+1))
else
    red "  FAIL  unit test"
    fail=$((fail+1))
fi

blue "[2/5] Start daemon"
pkill -9 -x foxburrowd 2>/dev/null
sleep 1
cd "$ROOT" || exit 1
nohup "$DAEMON_BIN" --config "$DAEMON_CONFIG" > "$LOG" 2>&1 &
DAEMON_PID=$!
sleep 6
# Wait for "http: listening" to appear (≤ 60s)
for i in $(seq 1 60); do
    if grep -q "http: listening" "$LOG"; then break; fi
    sleep 1
done
if grep -q "http: listening" "$LOG"; then
    green "  PASS  daemon listening (PID $DAEMON_PID)"
    pass=$((pass+1))
else
    red "  FAIL  daemon never reached listening state"
    tail -30 "$LOG"
    fail=$((fail+1))
    exit 1
fi

blue "[3/5] Status endpoint exposes per-cap counters"
STATUS=$(curl -sS http://127.0.0.1:15888/api/v1/status)
echo "$STATUS" | python3 -c "
import json, sys
d = json.load(sys.stdin)
caps = d.get('max_concurrent_caps') or {}
assert 'sdxl_hires' in caps, 'sdxl_hires missing'
assert 'sdxl' in caps, 'sdxl missing'
print(f'    sdxl={caps[\"sdxl\"]} sdxl_hires={caps[\"sdxl_hires\"]}')
" && check "per-cap counters" true || check "per-cap counters" false

blue "[4/5] Stage runners started for each worker"
if grep -q "stage-runner ready" "$LOG"; then
    n=$(grep -c "stage-runner ready" "$LOG")
    green "  PASS  $n stage-runner thread(s) ready"
    pass=$((pass+1))
else
    red "  FAIL  no stage-runner threads in log"
    fail=$((fail+1))
fi

blue "[5/5] Legacy /generate still produces a PNG"
GEN=$(curl -sS \
    "http://127.0.0.1:15888/api/v1/jobs/generate?model=yiffymix_v61XL&prompt=a%20fox&width=512&height=512&steps=4&cfg=5&wait=true&seed=42" \
    -o /tmp/test_gen.png \
    -w "%{http_code} %{size_download}")
read code size <<< "$GEN"
if [ "$code" = "200" ] && [ "$size" -gt 5000 ]; then
    # Verify PNG signature
    sig=$(head -c 8 /tmp/test_gen.png | xxd -p | head -c 16)
    if [ "$sig" = "89504e470d0a1a0a" ]; then
        green "  PASS  generate returned $size B PNG (http $code)"
        pass=$((pass+1))
    else
        red "  FAIL  response body is not a PNG (sig=$sig)"
        fail=$((fail+1))
    fi
else
    red "  FAIL  generate http=$code size=$size"
    fail=$((fail+1))
fi

echo
if [ $fail -eq 0 ]; then
    green "ALL $pass CHECKS PASSED"
    exit 0
fi
red   "$fail FAILED / $pass passed"
echo "  daemon log: $LOG"
exit 1
