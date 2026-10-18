#!/usr/bin/env bash
# After workload_matrix.sh (LLM_PROGRESS.md Block 12): the daemon rebuilt
# and checked (smoke, queue, KV tier), the 64K set again with the driver's
# cap slack, the parallel sweep, then the side by side with vLLM (owner,
# 2026-10-18: vLLM windows any time): prod's busiest 15 minutes at 1x and
# 4x with a 32K cap and thinking off, on vLLM, then on foxburrow, each its
# own seed pair. foxburrow is running again at the end, whatever happens.
#   tools/llm/post_matrix.sh <trace> <text dir> [out dir]
set -u
if [ $# -lt 2 ]; then
    echo "usage: tools/llm/post_matrix.sh <trace> <text dir> [out dir]" >&2
    exit 2
fi
trace=$(realpath "$1")
text=$(realpath "$2")
out=$(realpath -m "${3:-$HOME/post_matrix}")
cd "$(dirname "$0")/../.."
mkdir -p "$out"
ini=conf/foxburrow.ini
base=http://127.0.0.1:15888
log=logs/foxburrowd.log
vllm_pid=""
finish() {
    if [ -n "$vllm_pid" ] && kill -0 "$vllm_pid" 2>/dev/null; then
        kill "$vllm_pid"
        for _ in $(seq 1 60); do kill -0 "$vllm_pid" 2>/dev/null || break; sleep 1; done
    fi
    systemctl is-active -q foxburrow || sudo -n systemctl start foxburrow
}
trap finish EXIT

wait_ready() {   # <url> <key> <seconds>
    for _ in $(seq 1 "$3"); do
        [ "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $2" "$1")" = 200 ] && return 0
        sleep 2
    done
    return 1
}
key=$(grep -m1 -oP '^api_key\s*=\s*\K\S+' "$ini")
drive() {   # <name> <extra driver args...>
    local name=$1
    shift
    timeout 3600 python3 tools/llm/workload_driver.py --ini "$ini" --trace "$trace" --text "$text" --busiest \
        --minutes 15 --prewarm 60 --out "$out/$name.jsonl" "$@" > "$out/$name.txt" 2>&1
    echo "$name rc=$?"
}

echo "== build"
ninja-build -C build foxburrowd gemma4_engine_bench gemma4_kv_check > "$out/build.txt" 2>&1 || { echo "build failed"; exit 1; }
build/gemma4_kv_check > "$out/kv.txt" 2>&1; echo "kv_check rc=$? $(tail -1 "$out/kv.txt")"
sudo -n systemctl restart foxburrow
wait_ready "$base/api/v1/llm/models" "$key" 120 || { echo "the daemon did not come up"; exit 1; }
timeout 900 python3 tools/llm/gemma4_endpoint_smoke.py "$base" "$ini" > "$out/smoke.txt" 2>&1
echo "smoke rc=$? ok=$(grep -c '^ok' "$out/smoke.txt") fail=$(grep -c '^FAIL' "$out/smoke.txt")"
timeout 1800 python3 tools/llm/queue_check.py "$base" "$ini" > "$out/queue.txt" 2>&1; echo "queue rc=$?"
timeout 1800 python3 tools/llm/kv_tier_check.py "$base" "$ini" . > "$out/tier.txt" 2>&1; echo "kv tier rc=$?"

echo "== the 64K set again"
seed=300
for speed in 1 2 4 8; do
    seed=$((seed + 1))
    drive "x$speed-cap65536" --base "$base" --speed "$speed" --cap 65536 --seed "$seed" --log "$log"
done

echo "== the parallel sweep"
tools/llm/parallel_sweep.sh "$text" "$out/sweep"
wait_ready "$base/api/v1/llm/models" "$key" 120 || { echo "the daemon did not come back after the sweep"; exit 1; }

echo "== vLLM"
sudo -n systemctl stop foxburrow || { echo "could not stop foxburrow"; exit 1; }
nohup setsid "$HOME/vllm/serve-gemma26b-qat.sh" > /dev/null 2>&1 < /dev/null &
vllm_pid=$!
vkey_file=$HOME/vllm/conf/api_key
if ! wait_ready "http://127.0.0.1:8000/v1/models" "$(cat "$vkey_file")" 450; then
    echo "vLLM did not come up (see ~/logs/vllm-gemma26b-qat.log)"
else
    for speed in 1 4; do
        drive "vllm-x$speed-cap32768" --base http://127.0.0.1:8000 --api openai --key-file "$vkey_file" \
            --no-thinking --speed "$speed" --cap 32768 --seed "$((400 + speed))"
    done
fi
kill "$vllm_pid"
for _ in $(seq 1 60); do kill -0 "$vllm_pid" 2>/dev/null || break; sleep 1; done
vllm_pid=""
sudo -n systemctl start foxburrow
wait_ready "$base/api/v1/llm/models" "$key" 120 || { echo "the daemon did not come back after vLLM"; exit 1; }
for speed in 1 4; do
    drive "foxburrow-x$speed-cap32768" --base "$base" --no-thinking --speed "$speed" --cap 32768 \
        --seed "$((400 + speed))" --log "$log"
done
echo "== done"
