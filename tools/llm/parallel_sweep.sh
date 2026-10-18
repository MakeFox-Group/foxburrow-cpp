#!/usr/bin/env bash
# Each conversation's decode rate with N long conversations decoding at once
# (LLM_PROGRESS.md): gemma4_engine_bench, the daemon stopped (the bench sizes
# its pool as the daemon does), N conversations of 32,000 and of 60,000
# tokens of public-domain text (distinct slices), 300 tokens each, greedy,
# no speculation (a chat reply's decode). The daemon is started again
# however the sweep ends. A run whose conversations the pool cannot hold
# says so (refused) and the sweep goes on.
#   tools/llm/parallel_sweep.sh <text dir> [out dir]
set -u
if [ $# -lt 1 ]; then
    echo "usage: tools/llm/parallel_sweep.sh <text dir> [out dir]" >&2
    exit 2
fi
text=$(realpath "$1")
out=$(realpath -m "${2:-$HOME/parallel_sweep}")
cd "$(dirname "$0")/../.."
shopt -s nullglob
files=("$text"/*.txt)
if [ ${#files[@]} -eq 0 ]; then
    echo "no .txt files in $text" >&2
    exit 2
fi
mkdir -p "$out"
model=$HOME/models/gemma4-26b-qat-heretic-w4g32
# (set before the stop: an exit at any moment after, the stop itself
# interrupted included, starts the daemon -- if it was running, so one held
# stopped on purpose stays so; starting one still running does nothing)
case "$(systemctl show -p ActiveState --value foxburrow)" in
    active|activating|reloading) trap 'sudo -n systemctl start foxburrow' EXIT ;;
esac
if ! sudo -n systemctl stop foxburrow; then
    echo "could not stop foxburrow: no sweep beside the live daemon" >&2
    exit 1
fi
for run in "32000 1" "32000 2" "32000 4" "32000 6" "32000 8" "32000 10" \
           "60000 1" "60000 2" "60000 4" "60000 6" "60000 7"; do
    set -- $run
    # (--foreground: a Ctrl-C reaches the bench, and the trap starts the daemon)
    timeout --foreground 1800 build/gemma4_engine_bench --no-speculate "$model" 0 "$2" "$1" 300 "${files[@]}" \
        > "$out/n$2-$1.txt" 2>&1
    echo "$2 x $1 rc=$?: $(tail -1 "$out/n$2-$1.txt")"
done
