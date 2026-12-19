#!/usr/bin/env bash
# One round of the LLM checks after a block of changes (LLM_PROGRESS.md):
# the KV manager's invariants, the engine against the reference, then the
# service: its startup line, the endpoint smoke test, the queue check, and
# decode rates at 1, 8, 24 and 32 conversations from the daemon's own lines.
#   tools/llm/block_test.sh [out dir]
set -u
cd "$(dirname "$0")/../.."
out=${1:-$HOME/block_test}
mkdir -p "$out"
ini=conf/foxburrow.ini
base=http://127.0.0.1:15888
log=logs/foxburrowd.log
model=$HOME/models/gemma4-26b-qat-heretic-w4g32

sudo -n systemctl stop foxburrow
build/gemma4_kv_check > "$out/kv.txt" 2>&1; echo "kv_check rc=$?"; tail -2 "$out/kv.txt"
build/gemma4_sample_check > "$out/sample.txt" 2>&1; echo "sample_check rc=$?"; grep -E "FAILED|rows:|^ok" "$out/sample.txt"
build/gemma4_engine_check "$model" 0 64 < "$HOME/g4fwd.jsonl" > "$out/engine.txt" 2> "$out/engine.err"
echo "engine_check rc=$?"; grep -E "^case|same tokens|DIFFER|parking|in flight|refused|failed|timed out|^speculation|^jump-forward|^overlap|^experts by expert" "$out/engine.txt"

start_mark=$(python3 tools/testset/daemon_log.py mark "$log")
sudo -n systemctl start foxburrow
key=$(grep -m1 -oP '^api_key\s*=\s*\K\S+' "$ini")
for _ in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $key" "$base/api/v1/llm/models")
    [ "$code" = 200 ] && break
    sleep 2
done
python3 tools/testset/daemon_log.py since "$start_mark" "$log" | grep -E "working set|ready on|decode graphs|failed to load|error" | head -8

timeout 900 python3 tools/llm/gemma4_endpoint_smoke.py "$base" "$ini" > "$out/smoke.txt" 2>&1
echo "smoke rc=$? ok=$(grep -c '^ok' "$out/smoke.txt")"; grep -vE '^ok|^  |^$' "$out/smoke.txt" | head -10
timeout 1800 python3 tools/llm/queue_check.py "$base" "$ini" > "$out/queue.txt" 2>&1
echo "queue rc=$?"; grep -vE '^  |^$' "$out/queue.txt" | head -20
mark=$(python3 tools/testset/daemon_log.py mark "$log")
timeout 1800 python3 tools/llm/kv_tier_check.py "$base" "$ini" . > "$out/tier.txt" 2>&1
echo "kv tier rc=$?"; grep -vE '^$' "$out/tier.txt" | head -8
python3 tools/testset/daemon_log.py since "$mark" "$log" | grep -E "back from RAM|kv tier" | tail -3

for run in "1 1000 0" "1 1000 0.8" "4 1000 0.8" "8 1000 0" "24 1000 0" "32 1000 0" "4 30000 0"; do
    set -- $run
    n=$1
    mark=$(python3 tools/testset/daemon_log.py mark "$log")
    timeout 1200 python3 tools/llm/bench_parallel.py "$base" "$ini" . "$2" "$n" 300 "$3" > "$out/par$n-$2-$3.txt" 2>&1
    echo "parallel $n at $2, temperature $3 rc=$?"
    # (the timed replies' end lines: the warming ones have one token)
    python3 tools/testset/daemon_log.py since "$mark" "$log" | grep " end: " | grep -vE "completion 1 " | grep -oE "[0-9.]+ tok/s" \
        | awk -v n="$n" '{s+=$1; c++} END {if (c) printf "  %d streams: %d replies, %.1f tok/s each (mean), %.0f together\n", n, c, s/c, s/c*n}'
done
