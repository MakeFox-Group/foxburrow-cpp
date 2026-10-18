#!/usr/bin/env bash
# Each conversation's decode rate with N long conversations decoding at once
# (LLM_PROGRESS.md): gemma4_engine_bench, the daemon stopped (the bench sizes
# its pool as the daemon does), N conversations of 32,000 and of 60,000
# tokens of public-domain text (distinct slices), 300 tokens each, greedy,
# no speculation (a chat reply's decode). Restarts the daemon after.
#   tools/llm/parallel_sweep.sh <text dir> [out dir]
set -u
cd "$(dirname "$0")/../.."
text=$1
out=${2:-$HOME/parallel_sweep}
mkdir -p "$out"
model=$HOME/models/gemma4-26b-qat-heretic-w4g32
sudo -n systemctl stop foxburrow
for run in "32000 1" "32000 2" "32000 4" "32000 6" "32000 8" "32000 10" \
           "60000 1" "60000 2" "60000 4" "60000 6" "60000 7"; do
    set -- $run
    timeout 1800 build/gemma4_engine_bench --no-speculate "$model" 0 "$2" "$1" 300 "$text"/*.txt \
        > "$out/n$2-$1.txt" 2>&1
    echo "$2 x $1 rc=$?: $(tail -1 "$out/n$2-$1.txt")"
done
sudo -n systemctl start foxburrow
