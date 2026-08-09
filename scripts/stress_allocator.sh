#!/bin/bash
# stress_allocator.sh — adversarial load for the foxburrow CUDA allocator.
#
# Six phases, each targeting a way the arena could fail that a smoke test
# cannot reach:
#
#   1 PRESSURE     escalating resolution until the card is genuinely short.
#                  Proves a real shortfall degrades (tiles / evicts / errors
#                  cleanly) instead of taking the daemon or the card down.
#   2 CONTENTION   small and large jobs interleaved and concurrent, so a big
#                  allocation has to succeed while a small one holds the band
#                  fragmented mid-flight.
#   3 EVICTION     cycle N distinct checkpoints so every job forces a swap.
#                  Counts cold loads, which is the H2D bill: re-running the
#                  SAME cycle must not cost more than the first pass, or
#                  eviction is picking victims it is about to need again.
#   4 CHURN        sustained mixed-size traffic. Fragmentation shows up as
#                  degradation over time, so the pass criterion is that late
#                  jobs are no slower and no less successful than early ones.
#   5 FRAGMENT     pathological size spread -- 16 geometries, none a multiple
#                  of the last, so almost every allocation must split and
#                  merge. This is the shape that exposed the missing coalesce.
#   6 DETERMINISM  identical seed and prompt must render byte-identically
#                  after all of the above has churned the arena.
#
# NOTE on phase 6: byte-identity is NECESSARY, not SUFFICIENT. A weight-slot
# bug once produced a fully BLACK render that was byte-identical across runs --
# deterministically wrong, and an md5 comparison passed it. Look at the output.
#
# Read-only with respect to config: it drives the REST API and reads the log.
set -u

BASE=${BASE:-localhost:15888/api/v1}
LOG=${LOG:-/home/makefoxbot/dev/tmp/h3run.log}
OUT=${OUT:-/home/makefoxbot/dev/tmp/stress}
GPU=${GPU:-0}
mkdir -p "$OUT"

mapfile -t MODELS < <(curl -s "$BASE/models" | python3 -c "
import sys,json
d=json.load(sys.stdin)
print('\n'.join(c['name'] for c in d['checkpoints'] if c.get('kind')=='sdxl'))")
[ ${#MODELS[@]} -ge 4 ] || { echo "need >=4 sdxl checkpoints, found ${#MODELS[@]}"; exit 1; }

# Phase boundaries are recorded as the daemon log's LINE COUNT at that moment,
# not as a marker written into the log. Writing a marker looked simpler and did
# not work: the daemon holds the file open and appending from another process
# does not survive, so every since_mark() returned 0 and the counters below
# silently measured the WHOLE log instead of one phase. That made pass A look
# like 41 loads instead of 6 -- a broken measurement quietly producing
# plausible numbers, which is worse than one that errors.
declare -A MARKS
MARK() { MARKS[$1]=$(wc -l < "$LOG"); }
since_mark() { echo "$(( ${MARKS[$1]:-0} + 1 ))"; }

# gen <tag> <model> <w> <h> <steps> <seed> -> prints "code ms"
gen() {
    local tag=$1 m=$2 w=$3 h=$4 st=$5 sd=$6
    local t0 t1 code
    t0=$(date +%s%3N)
    code=$(curl -s -o "$OUT/$tag.png" -w "%{http_code}" -X POST \
        "$BASE/jobs/generate?wait_timeout=600000&gpu=$GPU&model=$m&prompt=stress&width=$w&height=$h&steps=$st&seed=$sd")
    t1=$(date +%s%3N)
    echo "$code $((t1-t0))"
}

pass=0; fail=0
note() { printf '  %-58s %s\n' "$1" "$2"; }
check() { if [ "$2" = "$3" ] || [ "${4:-}" = "ge" ] && [ "$2" -ge "$3" ] 2>/dev/null; then
            pass=$((pass+1)); note "$1" "PASS ($2)"; else fail=$((fail+1)); note "$1" "FAIL ($2, want $3)"; fi; }

echo "== foxburrow allocator stress =="
echo "models=${#MODELS[@]} gpu=$GPU"

# ---------------------------------------------------------------- phase 1
echo
echo "-- phase 1: memory pressure (escalating resolution) --"
MARK P1
p1_ok=0; p1_err=0
for dim in 768 1024 1280 1536 1792 2048; do
    read -r code ms < <(gen "p1_$dim" "${MODELS[0]}" $dim $dim 8 4242)
    if [ "$code" = "200" ]; then p1_ok=$((p1_ok+1)); note "${dim}x${dim}" "ok ${ms}ms"
    else p1_err=$((p1_err+1)); note "${dim}x${dim}" "HTTP $code (${ms}ms)"; fi
done
alive=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/gpus")
check "daemon alive after pressure sweep" "$alive" "200"
online=$(curl -s "$BASE/gpus" | python3 -c "import sys,json;print(sum(1 for g in json.load(sys.stdin) if g['online']))")
check "all GPUs still online" "$online" "2"

# ---------------------------------------------------------------- phase 2
echo
echo "-- phase 2: small/large contention --"
MARK P2
pids=(); i=0
for round in 1 2 3; do
    ( gen "p2_s$round" "${MODELS[0]}" 512 512 6 $((100+round)) > "$OUT/p2_s$round.res" ) & pids+=($!)
    ( gen "p2_l$round" "${MODELS[0]}" 1536 1536 6 $((200+round)) > "$OUT/p2_l$round.res" ) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
p2_ok=$(cat "$OUT"/p2_*.res | awk '$1==200' | wc -l)
check "concurrent small+large all succeeded" "$p2_ok" "6"

# ---------------------------------------------------------------- phase 3
echo
echo "-- phase 3: eviction + H2D cost --"
N=6
MARK P3A
for k in $(seq 0 $((N-1))); do
    read -r code ms < <(gen "p3a_$k" "${MODELS[$k]}" 768 768 6 7)
    note "pass A ${MODELS[$k]:0:28}" "$code ${ms}ms"
done
a_line=$(since_mark P3A)
loads_a=$(tail -n +$a_line "$LOG" | grep -c "loaded UNet")
MARK P3B
for k in $(seq 0 $((N-1))); do
    read -r code ms < <(gen "p3b_$k" "${MODELS[$k]}" 768 768 6 7)
    note "pass B ${MODELS[$k]:0:28}" "$code ${ms}ms"
done
b_line=$(since_mark P3B)
loads_b=$(tail -n +$b_line "$LOG" | grep -c "loaded UNet")
note "UNet cold loads: pass A=$loads_a pass B=$loads_b (N=$N models)" ""
# The right bar is the THEORETICAL MINIMUM, not "no worse than pass A".
#
# One SDXL checkpoint is ~6.6 GiB and the card is 11.6 GiB, so a 6-model cycle
# has a working set roughly 4x the card: every model MUST be re-fetched once per
# pass no matter how clever eviction is. One load per model IS optimal, and
# pass A can legitimately come in under it when a model is already resident from
# an earlier phase -- which is why comparing B against A flagged optimal
# behaviour as a regression.
#
# What would be a real defect is MORE than one load per model in a pass: that
# means a component was evicted and re-fetched inside a single cycle, i.e.
# eviction threw out something it was about to need.
if [ "$loads_b" -le "$N" ]; then pass=$((pass+1))
    note "H2D at theoretical minimum (<= 1 load/model)" "PASS ($loads_b <= $N)"
else fail=$((fail+1))
    note "H2D at theoretical minimum (<= 1 load/model)" "FAIL ($loads_b > $N)"; fi

# ---------------------------------------------------------------- phase 4
echo
echo "-- phase 4: sustained mixed churn (fragmentation) --"
MARK P4
early_ms=0; late_ms=0; early_n=0; late_n=0; churn_fail=0
for k in $(seq 1 24); do
    m=${MODELS[$(( k % 4 ))]}
    case $((k % 4)) in
        0) w=512;  h=512  ;;
        1) w=1024; h=1024 ;;
        2) w=768;  h=1024 ;;
        3) w=1280; h=768  ;;
    esac
    read -r code ms < <(gen "p4_$k" "$m" $w $h 6 $((900+k)))
    [ "$code" = "200" ] || churn_fail=$((churn_fail+1))
    if [ $k -le 8 ]; then early_ms=$((early_ms+ms)); early_n=$((early_n+1));
    elif [ $k -gt 16 ]; then late_ms=$((late_ms+ms)); late_n=$((late_n+1)); fi
done
check "no churn failures" "$churn_fail" "0"
ea=$((early_ms/early_n)); la=$((late_ms/late_n))
note "avg wall: first 8 = ${ea}ms, last 8 = ${la}ms" ""
# Degradation over a fixed workload is the fragmentation signature.
if [ "$la" -le $(( ea * 130 / 100 )) ]; then pass=$((pass+1)); note "no slowdown over sustained churn" "PASS"
else fail=$((fail+1)); note "no slowdown over sustained churn" "FAIL (${ea}ms -> ${la}ms)"; fi

# ---------------------------------------------------------------- phase 5
echo
echo "-- phase 5: EXTREME fragmentation (pathological size spread) --"
MARK P5
# Deliberately adversarial: every job a different geometry, none a multiple of
# the last, so the free list can never satisfy a request from an exact-size
# hole and must split and merge on nearly every allocation. This is the shape
# that exposed the missing coalesce -- a band that only ever splits fills with
# rubble and starts refusing medium requests part-way through a run.
frag_fail=0; frag_first=0; frag_last=0; fn=0
for dims in 512x512 1088x704 768x1216 960x960 1152x832 704x1088 1280x704 832x1152 \
            576x1344 1216x768 640x1280 1344x576 896x1024 1024x896 1408x512 512x1408; do
    w=${dims%x*}; h=${dims#*x}
    m=${MODELS[$(( fn % 3 ))]}
    read -r code ms < <(gen "p5_$dims" "$m" "$w" "$h" 5 $((500+fn)))
    [ "$code" = "200" ] || { frag_fail=$((frag_fail+1)); note "$dims" "HTTP $code"; }
    fn=$((fn+1))
    [ $fn -le 4 ] && frag_first=$((frag_first+ms))
    [ $fn -gt 12 ] && frag_last=$((frag_last+ms))
done
check "no failures under pathological size spread" "$frag_fail" "0"
ff=$((frag_first/4)); fl=$((frag_last/4))
note "avg wall: first 4 = ${ff}ms, last 4 = ${fl}ms" ""
if [ "$fl" -le $(( ff * 150 / 100 )) ]; then pass=$((pass+1)); note "no fragmentation degradation" "PASS"
else fail=$((fail+1)); note "no fragmentation degradation" "FAIL (${ff}ms -> ${fl}ms)"; fi

# ---------------------------------------------------------------- phase 6
echo
echo "-- phase 6: determinism under load --"
MARK P6
for i in 1 2 3; do gen "p6_$i" "${MODELS[0]}" 1024 1024 12 31337 > /dev/null; done
uniq_n=$(md5sum "$OUT"/p6_*.png | awk '{print $1}' | sort -u | wc -l)
check "identical seed+prompt renders byte-identically" "$uniq_n" "1"

# ---------------------------------------------------------------- allocator health
echo
echo "-- allocator health over the whole run --"
p1_line=$(since_mark P1)
tail -n +$p1_line "$LOG" > "$OUT/run.log"
ooms=$(grep -c "ALLOCATOR OOM" "$OUT/run.log")
dirty=$(grep -c "did NOT drain" "$OUT/run.log")
teardowns=$(grep -c "defrag teardown" "$OUT/run.log")
offline=$(grep -c "going offline" "$OUT/run.log")
note "allocator OOM throws" "$ooms"
note "dirty band drains"    "$dirty"
note "defrag teardowns"     "$teardowns"
note "cards taken offline"  "$offline"
check "no card went offline" "$offline" "0"
check "no defrag teardowns"  "$teardowns" "0"

echo
echo "== $pass passed, $fail failed =="
exit $(( fail > 0 ? 1 : 0 ))
