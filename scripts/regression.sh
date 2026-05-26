#!/bin/bash
# regression — determinism smoke test. Runs each kind+params through the
# job path TWICE and asserts the two outputs are byte-identical (same
# seed → same image). Catches non-determinism regressions (uninitialised
# RNG, race in the scheduler/stage handoff, dtype drift) and dead paths
# (empty body / job failure).
#
# Pre-conditions:
#   - foxburrowd is running on $PORT (default 15888).
#   - A real PNG exists at $IMG (default /tmp/regression_test.png).
#   - Models referenced in test cases are configured in foxburrow.ini.
#
# Exit 0 if every case is deterministic; non-zero on first divergence.

set -u
PORT="${PORT:-15888}"
IMG="${IMG:-/tmp/regression_test.png}"
BASE="http://127.0.0.1:${PORT}/api/v1/jobs"

red()   { printf '\033[31m%s\033[0m\n' "$*"; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
blue()  { printf '\033[34m%s\033[0m\n' "$*"; }

pass=0
fail=0

# run_once <kind_path> <query> <out_file> [<body_file>]
# Submits synchronously (wait_timeout) so the response body is the result.
run_once() {
    local kind="$1"; local query="$2"; local out="$3"; local body="${4:-}"
    local body_arg=()
    if [ -n "$body" ]; then body_arg=(--data-binary @"$body"); fi
    curl -s -X POST "${body_arg[@]}" \
         "${BASE}/${kind}?${query}&wait_timeout=180000" -o "$out" > /dev/null
}

# run_case <name> <kind> <query> [<body_file>]
run_case() {
    local name="$1"; local kind="$2"; local query="$3"; local body="${4:-}"
    local out_a="/tmp/reg_${name}_a.png"
    local out_b="/tmp/reg_${name}_b.png"

    run_once "$kind" "$query" "$out_a" "$body"
    run_once "$kind" "$query" "$out_b" "$body"

    local size_a; size_a=$(stat -c%s "$out_a" 2>/dev/null || echo 0)
    local size_b; size_b=$(stat -c%s "$out_b" 2>/dev/null || echo 0)
    if [ "$size_a" -eq 0 ] || [ "$size_b" -eq 0 ]; then
        red "  $name: empty body (a=$size_a b=$size_b)"; fail=$((fail+1)); return 1
    fi

    local h1; h1=$(md5sum "$out_a" | awk '{print $1}')
    local h2; h2=$(md5sum "$out_b" | awk '{print $1}')
    if [ "$h1" = "$h2" ]; then
        green "  $name: DETERMINISTIC  size=${size_a}  md5=${h1:0:12}…"
        pass=$((pass+1))
    else
        red   "  $name: NON-DETERMINISTIC a=${h1:0:12}… b=${h2:0:12}… size_a=${size_a} size_b=${size_b}"
        fail=$((fail+1))
    fi
}

blue "=== SDXL Generate (txt2img) — same params, two runs ==="
run_case sdxl_xavier_640x768_s20  generate \
    "prompt=fox+sitting+on+grass+under+blue+sky&model=xavier_v10&width=640&height=768&steps=20&cfg=3.5&seed=42"
run_case sdxl_xavier_512x512_s10  generate \
    "prompt=portrait+of+a+wolf&model=xavier_v10&width=512&height=512&steps=10&cfg=7.0&seed=1"
run_case sdxl_xavier_768x768_s15  generate \
    "prompt=a+forest+at+dawn&model=xavier_v10&width=768&height=768&steps=15&cfg=5.0&seed=999"

blue "=== Upscale ==="
run_case upscale_x4 upscale "upscaler=RealESRGAN_x4plus" "$IMG"

blue "=== Bgremove ==="
run_case bgremove_rmbg bgremove "model=RMBG-2.0&format=rgba" "$IMG"

blue "=== Tag ==="
run_case tag_top10 tag "model=JTP-3&top_k=10" "$IMG"

echo
echo "RESULT: $pass deterministic, $fail non-deterministic"
[ "$fail" -eq 0 ]
