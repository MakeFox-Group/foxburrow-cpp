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
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/foxburrowd.log"   # the daemon log symlink (live segment)
OUT=${OUT:-/home/makefoxbot/dev/tmp/stress}
GPU=${GPU:-0}
mkdir -p "$OUT"

mapfile -t MODELS < <(curl -s "$BASE/models" | python3 -c "
import sys,json
d=json.load(sys.stdin)
print('\n'.join(c['name'] for c in d['checkpoints'] if c.get('kind')=='sdxl'))")
[ ${#MODELS[@]} -ge 4 ] || { echo "need >=4 sdxl checkpoints, found ${#MODELS[@]}"; exit 1; }

# Phase boundaries are recorded as a position in the daemon log at that moment,
# not as a marker written into the log. Writing a marker looked simpler and did
# not work: the daemon holds the file open and appending from another process
# does not survive, so every since_mark() returned 0 and the counters below
# silently measured the WHOLE log instead of one phase. That made pass A look
# like 41 loads instead of 6 -- a broken measurement quietly producing
# plausible numbers, which is worse than one that errors.
declare -A MARKS
# A mark is a daemon_log.py token (segment:offset); since() reads across the log's segments and fails when a
# segment inside the window was removed.
DLOG="$(cd "$(dirname "$0")/.." && pwd)/tools/testset/daemon_log.py"
# (a mark or a window that cannot be had ends the run: a measurement over a window the reader could not give
# whole is the plausible-looking wrong number this script's comment above warns of)
MARK() { MARKS[$1]=$(python3 "$DLOG" mark "$LOG") || { echo "cannot mark the daemon log ($1)" >&2; exit 1; }; }
since() { python3 "$DLOG" since "${MARKS[$1]}" "$LOG"; }
# window <phase> — the phase's lines into $WINDOW, or the run ends
window() { WINDOW=$(since "$1") || { echo "the daemon log's window since $1 is not whole" >&2; exit 1; }; }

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
# check <label> <got> <want> [ge]
#
# Two modes, kept apart on purpose. This was one expression --
#   [ a = b ] || [ mode = ge ] && [ a -ge b ]
# -- and `||` and `&&` bind equally and associate LEFT in shell, so it read as
#   ( equal OR ge-mode ) AND numeric-ge
# The numeric test then ran on every comparison, including ones whose operands
# are not numbers. Two identical md5 hashes therefore reported
#   FAIL (a86092ed..., want a86092ed...)
# which is the worst thing a test harness can do: contradict itself and send
# someone hunting a daemon bug that is not there. It only stayed hidden because
# every earlier caller happened to compare integers.
check() {
    local label=$1 got=$2 want=$3 mode=${4:-eq} ok=0
    if [ "$mode" = "ge" ]; then
        [ "$got" -ge "$want" ] 2>/dev/null && ok=1
    else
        [ "$got" = "$want" ] && ok=1
    fi
    if [ "$ok" = "1" ]; then pass=$((pass+1)); note "$label" "PASS ($got)"
    else fail=$((fail+1)); note "$label" "FAIL ($got, want $want)"; fi
}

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
window P3A
loads_a=$(grep -c "loaded UNet" <<<"$WINDOW" || true)
MARK P3B
for k in $(seq 0 $((N-1))); do
    read -r code ms < <(gen "p3b_$k" "${MODELS[$k]}" 768 768 6 7)
    note "pass B ${MODELS[$k]:0:28}" "$code ${ms}ms"
done
window P3B
loads_b=$(grep -c "loaded UNet" <<<"$WINDOW" || true)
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

# ---------------------------------------------------------------- phase 7
#
# THE OTHER OPERATIONS. Phases 1-6 are all plain txt2img, which is one shape of
# allocation out of several -- and every bug found by widening past it was real:
# the LoRA bake sized its staging from a driver poll that reports the slice we
# did NOT carve, and the resident bake left the UNet slot answering to the clean
# checkpoint name while residency answered to "<model>#bake=<sig>", so the UNet
# a LoRA job denoises through was never pinned.
#
# Each check is "does the operation still produce a plausible image", not a hash:
# a fixed hash would break on any legitimate kernel-selection change, and the
# failure mode that matters here is a blank or NaN frame returning HTTP 200.
echo
echo "-- phase 7: operation coverage (hires / LoRA / upscale / bgremove / img2img) --"
MARK P7

# stats <file> -> "w h mean std", or "FAIL" when it is not a decodable image.
stats() {
    python3 - "$1" <<'PY' 2>/dev/null || echo "FAIL"
import sys
from PIL import Image
import numpy as np
im = Image.open(sys.argv[1]).convert("RGB")
a  = np.asarray(im).astype(float)
print("%d %d %.2f %.2f" % (im.width, im.height, a.mean(), a.std()))
PY
}

# A frame is "alive" if it decodes AND has real variation. std <= 1 catches the
# whole family this suite exists to catch: all-black, all-grey, all-NaN-to-zero.
alive() {
    local tag=$1 f=$2 want_w=${3:-0}
    local s; s=$(stats "$f")
    if [ "$s" = "FAIL" ]; then fail=$((fail+1)); note "$tag" "FAIL (not an image)"; return; fi
    local w h m sd; read -r w h m sd <<<"$s"
    local flat; flat=$(awk -v x="$sd" 'BEGIN{print (x<=1.0)?1:0}')
    if [ "$flat" = "1" ]; then
        fail=$((fail+1)); note "$tag" "FAIL (blank: ${w}x${h} mean=$m std=$sd)"
    elif [ "$want_w" != "0" ] && [ "$w" != "$want_w" ]; then
        fail=$((fail+1)); note "$tag" "FAIL (${w}x${h}, want width $want_w)"
    else
        pass=$((pass+1)); note "$tag" "PASS (${w}x${h} mean=$m std=$sd)"
    fi
}

# 7a hires — a second denoise at a larger geometry, so the transient peak lands
#    well above the base pass.
curl -s -o "$OUT/p7_hires.png" -X POST "$BASE/jobs/generate?wait_timeout=900000&gpu=$GPU&model=${MODELS[0]}&prompt=stress&width=1024&height=1024&steps=8&seed=7&hires_upscale=1.5" >/dev/null
alive "hires 1.5x renders" "$OUT/p7_hires.png" 1536

# 7b LoRA stack — the resident bake, which is the path that rewrites a slot's
#    contents in place and must rename its occupant to match.
mapfile -t SDXL_LORAS < <(curl -s "$BASE/loras" | python3 -c "
import sys,json
d=json.load(sys.stdin)
rows=d.get('loras',d) if isinstance(d,dict) else d
print('\n'.join(l['name'] for l in rows if l.get('arch')=='sdxl')[:4096])" 2>/dev/null | head -8)
if [ ${#SDXL_LORAS[@]} -ge 2 ]; then
    tags=""; for n in "${SDXL_LORAS[@]}"; do tags="$tags <lora:$n:0.4>"; done
    enc=$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "$tags")
    curl -s -o "$OUT/p7_lora.png" -X POST "$BASE/jobs/generate?wait_timeout=1800000&gpu=$GPU&model=${MODELS[0]}&prompt=stress$enc&width=1024&height=1024&steps=8&seed=7" >/dev/null
    alive "${#SDXL_LORAS[@]}-LoRA stack renders" "$OUT/p7_lora.png" 1024
    # Twice: the second run takes the warm baked master, which is where a slot
    # whose occupant is misnamed reports "already resident" and skips a refill
    # it needed.
    curl -s -o "$OUT/p7_lora2.png" -X POST "$BASE/jobs/generate?wait_timeout=1800000&gpu=$GPU&model=${MODELS[0]}&prompt=stress$enc&width=1024&height=1024&steps=8&seed=7" >/dev/null
    a1=$(md5sum "$OUT/p7_lora.png"  | awk '{print $1}')
    a2=$(md5sum "$OUT/p7_lora2.png" | awk '{print $1}')
    check "LoRA stack reproduces on the warm bake" "$a1" "$a2"
else
    note "LoRA stack" "SKIP (need >=2 sdxl loras, found ${#SDXL_LORAS[@]})"
fi

# 7c upscale / 7d bgremove / 7e img2img all take the image as the request BODY.
if [ -s "$OUT/p7_hires.png" ]; then
    curl -s -o "$OUT/p7_upscale.png" -X POST --data-binary "@$OUT/p7_hires.png" \
        -H "Content-Type: image/png" "$BASE/jobs/upscale?wait_timeout=900000&gpu=$GPU" >/dev/null
    alive "ESRGAN upscale renders" "$OUT/p7_upscale.png"

    curl -s -o "$OUT/p7_bgremove.png" -X POST --data-binary "@$OUT/p7_hires.png" \
        -H "Content-Type: image/png" "$BASE/jobs/bgremove?wait_timeout=900000&gpu=$GPU" >/dev/null
    # Judged on the ALPHA channel: an RGB-plausible frame with a uniformly
    # opaque alpha is a bgremove that did nothing.
    bg_a=$(python3 - "$OUT/p7_bgremove.png" <<'PY' 2>/dev/null || echo "FAIL"
import sys
from PIL import Image
import numpy as np
a = np.asarray(Image.open(sys.argv[1]).convert("RGBA")).astype(float)[..., 3]
print("%.2f" % a.std())
PY
)
    if [ "$bg_a" = "FAIL" ]; then fail=$((fail+1)); note "bgremove produces an alpha channel" "FAIL"
    elif awk -v x="$bg_a" 'BEGIN{exit !(x>1.0)}'; then
        pass=$((pass+1)); note "bgremove produces an alpha channel" "PASS (alpha std=$bg_a)"
    else fail=$((fail+1)); note "bgremove produces an alpha channel" "FAIL (flat alpha std=$bg_a)"; fi

    # img2img exercises the VAE ENCODE, which no other phase touches.
    curl -s -o "$OUT/p7_img2img.png" -X POST --data-binary "@$OUT/p7_hires.png" \
        -H "Content-Type: image/png" \
        "$BASE/jobs/generate?wait_timeout=900000&gpu=$GPU&model=${MODELS[0]}&prompt=stress&width=1024&height=1024&steps=8&seed=7&denoising_strength=0.6" >/dev/null
    alive "img2img (VAE encode) renders" "$OUT/p7_img2img.png" 1024
else
    note "upscale / bgremove / img2img" "SKIP (no source frame from 7a)"
fi

# ---------------------------------------------------------------- allocator health
echo
echo "-- allocator health over the whole run --"
since P1 > "$OUT/run.log" || { echo "the daemon log's window since P1 is not whole" >&2; exit 1; }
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
