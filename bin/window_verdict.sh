#!/usr/bin/env bash
# window_verdict.sh [runlog] — rule on every flip gate from one run log.
# Exit 0 = every gate PASSES for the window this log covers; nonzero = the
# named gate(s) failed. This is the command the Band/arena deletion decisions
# and the fleet flip cite — the gates' criteria, encoded once.
set -u
# With no argument, the daemon's current run, across its segments (tools/testset/daemon_log.py).
if [ $# -ge 1 ]; then
    L=$1
else
    L=$(mktemp)
    trap 'rm -f "$L"' EXIT
    python3 "$(dirname "$0")/../tools/testset/daemon_log.py" run > "$L" || { echo "cannot read the daemon's current run"; exit 9; }
fi
[ -r "$L" ] || { echo "no log: $L"; exit 9; }
echo "== window verdict: $L"
fail=0
v() { # name value threshold-op
    local name=$1 val=$2 op=$3 thr=${4:-0}
    local ok
    case $op in
        eq0) [ "$val" -eq 0 ] && ok=PASS || ok=FAIL;;
        ge)  [ "$val" -ge "$thr" ] && ok=PASS || ok=FAIL;;
    esac
    printf "  %-34s %-8s %s\n" "$name" "$val" "$ok"
    [ "$ok" = FAIL ] && fail=1 || true
}
v "jobs completed (rtt lines)"        "$(grep -c '\[rtt\]' "$L")"                    ge 10
v "CUDA OOM"                          "$(grep -ciE 'CUDA out of memory|ALLOCATOR OOM about to throw' "$L")" eq0
v "stages dead to the wire (OOM)"     "$(grep -c 'failing with the OOM error' "$L")" eq0
v "NaN latents (mean=nan)"            "$(grep -c 'mean=nan' "$L")"                   eq0
v "corruption tripwires"              "$(grep -c '\[tripwire\]' "$L")"               eq0
v "FATAL/terminate"                   "$(grep -c 'FATAL' "$L")"                      eq0
v "shadow structural divergences"     "$(grep -c 'fb-shadow.*DIVERGENCE' "$L")"      eq0
v "map persistent divergences"        "$(grep -c 'PERSISTENT DIVERGENCE' "$L")"      eq0
v "peak-ab DIVERGES"                  "$(grep -c 'peak-ab..DIVERGES' "$L")"          eq0
v "slot pin AUTHORITY disagreements"  "$(grep -c 'AUTHORITY DISAGREEMENT' "$L")"     eq0
v "slot REMNANT bugs"                 "$(grep -c 'REMNANT-BUG' "$L")"                eq0
v "poisoned bytes events"             "$(grep -c 'QUARANTINED' "$L")"                eq0
# Informational (understood classes, not gate failures):
echo "  -- informational --"
printf "  %-34s %s\n" "occupancy disagreements (ghosts)" "$(grep -c 'OCCUPANCY DIS' "$L")"
printf "  %-34s %s\n" "generation cadence offsets"       "$(grep -c 'GENERATION DIS' "$L")"
printf "  %-34s %s\n" "map AGREE ticks"                  "$(grep -c 'map-ab.*AGREE' "$L")"
printf "  %-34s %s\n" "wholesale-exact refills"          "$(grep -c 'WHOLESALE-EXACT' "$L")"
printf "  %-34s %s\n" "stock OOMs (carve+stock refused)" "$(grep -c 'stock-oom' "$L")"
printf "  %-34s %s\n" "foreign fence pressure warnings"  "$(grep -c 'FOREIGN FENCE PRESSURE' "$L")"
if [ $fail -eq 0 ]; then echo "== VERDICT: PASS — this window supports the flips it covers"; else echo "== VERDICT: FAIL — do not flip on this window"; fi
exit $fail
