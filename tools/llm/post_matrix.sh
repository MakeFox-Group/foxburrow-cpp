#!/usr/bin/env bash
# After workload_matrix.sh (LLM_PROGRESS.md Block 12): the daemon rebuilt
# and checked (smoke, queue, KV tier), the 64K set again with the driver's
# cap slack, the parallel sweep, then the side by side with vLLM (owner,
# 2026-10-18: vLLM windows any time): prod's busiest 15 minutes at 1x and
# 4x with a 32K cap and thinking off, on vLLM, then on foxburrow, the two
# sharing each speed's seed (the same text). foxburrow is started again at
# the end whatever happens short of a SIGKILL of this script, and never
# while a vLLM of this script's still holds the card.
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

# vLLM gone, its whole session (setsid made its pid the group's): TERM, a
# minute, then KILL; true only once no process of the group is left.
vllm_stuck=0
stop_vllm() {
    [ "$vllm_stuck" = 0 ] || return 1
    [ -n "$vllm_pid" ] || return 0
    kill -TERM -- "-$vllm_pid" 2>/dev/null
    for _ in $(seq 1 60); do pgrep -g "$vllm_pid" > /dev/null || break; sleep 1; done
    if pgrep -g "$vllm_pid" > /dev/null; then
        kill -KILL -- "-$vllm_pid" 2>/dev/null
        for _ in $(seq 1 30); do pgrep -g "$vllm_pid" > /dev/null || break; sleep 1; done
    fi
    if pgrep -g "$vllm_pid" > /dev/null; then
        echo "vLLM's processes (group $vllm_pid) did not end: foxburrow is not started beside them" >&2
        vllm_stuck=1
        return 1
    fi
    vllm_pid=""
}
finish() {
    if ! stop_vllm; then
        echo "foxburrow LEFT STOPPED: vLLM's processes (group $vllm_pid) still hold the card" >&2
        return
    fi
    if ! systemctl is-active -q foxburrow; then
        sudo -n systemctl start foxburrow
        echo "foxburrow started again (rc $?): $(systemctl is-active foxburrow)"
    fi
}
trap finish EXIT

wait_ready() {   # <url> <key> <tries, 2 s apart>: a 200 (foxburrow's LLM routes answer 503 while it loads)
    for _ in $(seq 1 "$3"); do
        [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $2" "$1")" = 200 ] && return 0
        sleep 2
    done
    return 1
}
vllm_ready() {   # <tries, 2 s apart>: vLLM's models route answers 200; false at once when it has exited
    for _ in $(seq 1 "$1"); do
        # (its own pid, there from the fork through nohup's, setsid's and the
        # serve script's execs -- the serve scripts exec vllm, and setsid does
        # not fork here: no job control, so the child leads no group; its
        # process group exists only once setsid ran)
        kill -0 "$vllm_pid" 2>/dev/null || return 1
        [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $(cat "$vkey_file")" \
            http://127.0.0.1:8000/v1/models)" = 200 ] && return 0
        sleep 2
    done
    return 1
}
key=$(python3 -c "import configparser, sys; c = configparser.ConfigParser(strict=False, interpolation=None); c.read(sys.argv[1]); print(c['llm']['api_key'])" "$ini")
drive() {   # <name> <extra driver args...>
    local name=$1
    shift
    timeout 3600 python3 tools/llm/workload_driver.py --ini "$ini" --trace "$trace" --text "$text" --busiest \
        --minutes 15 --prewarm 60 --out "$out/$name.jsonl" "$@" > "$out/$name.txt" 2>&1
    echo "$name rc=$?"
}

echo "== build"
if pgrep -x ninja-build > /dev/null; then
    echo "a ninja-build is running on this machine: not building beside it" >&2
    exit 1
fi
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

echo "== foxburrow, 32K cap, thinking off (the side by side's foxburrow half), and its greedy record"
for speed in 1 4; do
    extra=()
    [ "$speed" = 1 ] && extra=(--bodies "$out/bodies-cap32768.jsonl")
    drive "foxburrow-x$speed-cap32768" --base "$base" --no-thinking --speed "$speed" --cap 32768 \
        --seed "$((400 + speed))" --log "$log" "${extra[@]}"
done
timeout 3600 python3 tools/llm/quality_gate.py --ini "$ini" --bodies "$out/bodies-cap32768.jsonl" --limit 40 \
    --ref "$base" --record "$out/gate-foxburrow.jsonl" > "$out/gate-record-foxburrow.txt" 2>&1
gate_foxburrow=$?
echo "gate record foxburrow rc=$gate_foxburrow"
gate_vllm=1   # (only a recording made in this run is compared)

echo "== vLLM"
# (our w4g32 weights, as foxburrow serves them, and a bf16 KV cache: the
# side by side of one model; serve-gemma26b-qat.sh's AutoRound model is gone)
vkey_file=$HOME/vllm/conf/api_key
if pgrep -f "vllm serve" > /dev/null || [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/v1/models)" != 000 ]; then
    echo "a vLLM is already running or port 8000 answers: not starting another" >&2
    exit 1
fi
sudo -n systemctl stop foxburrow || { echo "could not stop foxburrow"; exit 1; }
nohup setsid "$HOME/vllm/serve-gemma26b-w4.sh" > /dev/null 2>&1 < /dev/null &
vllm_pid=$!
if ! vllm_ready 450; then
    echo "vLLM did not come up (see ~/logs/vllm-gemma26b-w4.log)"
else
    for speed in 1 4; do
        drive "vllm-x$speed-cap32768" --base http://127.0.0.1:8000 --api openai --key-file "$vkey_file" \
            --no-thinking --speed "$speed" --cap 32768 --seed "$((400 + speed))"
    done
    timeout 3600 python3 tools/llm/quality_gate.py --ini "$ini" --bodies "$out/bodies-cap32768.jsonl" --limit 40 \
        --ref http://127.0.0.1:8000 --ref-api openai --ref-key-file "$vkey_file" --record "$out/gate-vllm.jsonl" \
        > "$out/gate-record-vllm.txt" 2>&1
    gate_vllm=$?
    echo "gate record vllm rc=$gate_vllm"
fi
stop_vllm || exit 1
sudo -n systemctl start foxburrow
wait_ready "$base/api/v1/llm/models" "$key" 120 || { echo "the daemon did not come back after vLLM"; exit 1; }
# (vLLM the reference, as the parity tests have it; recordings, so no card is needed; only both
# recordings of this run, each made whole: a file left from an earlier run is never compared)
if [ "$gate_foxburrow" = 0 ] && [ "$gate_vllm" = 0 ]; then
    python3 tools/llm/quality_gate.py --ini "$ini" --bodies "$out/bodies-cap32768.jsonl" --limit 40 \
        --ref "file:$out/gate-vllm.jsonl" --cand "file:$out/gate-foxburrow.jsonl" --out "$out/gate.jsonl" \
        > "$out/gate.txt" 2>&1
    rc=$?
    # (a gate that died before its summary shows how it ended)
    summary=$(grep -m1 '^summary:' "$out/gate.txt") || summary="no summary: $(tail -4 "$out/gate.txt" | tr '\n' ' ')"
    echo "gate rc=$rc: $summary"
else
    echo "gate not compared: a recording failed (foxburrow rc $gate_foxburrow, vLLM rc $gate_vllm)"
fi
echo "== done"
