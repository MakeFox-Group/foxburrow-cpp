#!/usr/bin/env bash
# The prod-shaped load runs (LLM_PROGRESS.md): prod's busiest 15 minutes of
# the trace at 1, 2, 4 and 8 times its rate, capped at 64K and 32K; then
# with every conversation started long (32K, 60K). Each run its own seed,
# so no run reuses an earlier one's cache. Summaries in <out dir>/*.txt,
# every request in *.jsonl.
#   tools/llm/workload_matrix.sh <trace> <text dir> [out dir]
set -u
cd "$(dirname "$0")/../.."
trace=$1
text=$2
out=${3:-$HOME/workload_runs}
mkdir -p "$out"
seed=100
for run in "1 65536 -" "2 65536 -" "4 65536 -" "8 65536 -" "1 32768 -" "4 32768 -" \
           "1 65536 32000" "2 65536 32000" "4 65536 32000" "1 65536 60000" "2 65536 60000"; do
    set -- $run
    seed=$((seed + 1))
    name="x$1-cap$2-size$3"
    size=()
    [ "$3" != - ] && size=(--size "$3")
    timeout 3600 python3 tools/llm/workload_driver.py --base http://127.0.0.1:15888 --ini conf/foxburrow.ini \
        --trace "$trace" --text "$text" --busiest --minutes 15 --speed "$1" --cap "$2" "${size[@]}" \
        --prewarm 60 --seed "$seed" --out "$out/$name.jsonl" --log logs/foxburrowd.log > "$out/$name.txt" 2>&1
    echo "$name rc=$?"
done
