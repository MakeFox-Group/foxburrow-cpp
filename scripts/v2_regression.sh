#!/bin/bash
# v2_regression — runs the same kind+params through legacy and v2 paths
# (?v2=1) and compares MD5s. The goal is to catch ANY divergence between
# the two execution paths before the legacy code is retired.
#
# Pre-conditions:
#   - foxburrowd is running on $PORT (default 15888) with both legacy
#     and v2 active.
#   - A real PNG exists at $IMG (default /tmp/v2_test.png).
#   - Models referenced in test cases are configured in foxburrow.ini.
#
# Exit 0 if every comparison matches; non-zero on first divergence.

set -u
PORT="${PORT:-15888}"
IMG="${IMG:-/tmp/v2_test.png}"
BASE="http://127.0.0.1:${PORT}/api/v1/jobs"

red()   { printf '\033[31m%s\033[0m\n' "$*"; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
blue()  { printf '\033[34m%s\033[0m\n' "$*"; }

pass=0
fail=0

# poll <job_id> [timeout_ms]
poll() {
    local jid="$1"; local tmo="${2:-180000}"
    local deadline=$(( $(date +%s%3N) + tmo ))
    while [ $(date +%s%3N) -lt $deadline ]; do
        local state
        state=$(curl -s "http://127.0.0.1:${PORT}/api/v1/jobs/${jid}" \
                | python3 -c "import sys,json;print(json.load(sys.stdin).get('state','?'))" 2>/dev/null)
        if [ "$state" = "done" ]; then return 0; fi
        if [ "$state" = "failed" ] || [ "$state" = "cancelled" ]; then return 1; fi
        sleep 0.2
    done
    return 1
}

# compare <name> <kind_path> <query_extra> [<body_file>]
#
# Legacy paths differ by kind:
#   - generate / upscale → async, returns {job_id}, poll /jobs/<id>/result
#   - tag / bgremove     → SYNC inline body (fast lane), use response directly
# v2 (?v2=1) is always sync inline.
compare() {
    local name="$1"; local kind="$2"; local query="$3"; local body="${4:-}"
    local out_v1="/tmp/v2reg_${name}_v1.png"
    local out_v2="/tmp/v2reg_${name}_v2.png"

    local body_arg=()
    if [ -n "$body" ]; then body_arg=(--data-binary @"$body"); fi

    # --- v1 (legacy) — sync for tag/bgremove, async-polled otherwise ---
    if [ "$kind" = "tag" ] || [ "$kind" = "bgremove" ]; then
        curl -s -X POST "${body_arg[@]}" "${BASE}/${kind}?${query}" \
             -o "$out_v1" > /dev/null
    else
        local jid
        jid=$(curl -s -X POST "${body_arg[@]}" "${BASE}/${kind}?${query}" \
            | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('job_id',''))" 2>/dev/null)
        if [ -z "$jid" ]; then red "  $name: legacy submit failed"; fail=$((fail+1)); return 1; fi
        if ! poll "$jid"; then red "  $name: legacy job did not complete"; fail=$((fail+1)); return 1; fi
        curl -s "http://127.0.0.1:${PORT}/api/v1/jobs/${jid}/result" -o "$out_v1" > /dev/null
    fi
    local size_v1; size_v1=$(stat -c%s "$out_v1" 2>/dev/null || echo 0)

    # --- v2 (sync) ---
    curl -s -X POST "${body_arg[@]}" "${BASE}/${kind}?${query}&v2=1&wait_timeout=180000" -o "$out_v2" > /dev/null
    local size_v2; size_v2=$(stat -c%s "$out_v2" 2>/dev/null || echo 0)

    if [ "$size_v1" -eq 0 ] || [ "$size_v2" -eq 0 ]; then
        red "  $name: empty body (v1=$size_v1 v2=$size_v2)"; fail=$((fail+1)); return 1
    fi

    local h1; h1=$(md5sum "$out_v1" | awk '{print $1}')
    local h2; h2=$(md5sum "$out_v2" | awk '{print $1}')
    if [ "$h1" = "$h2" ]; then
        green "  $name: MATCH  size=${size_v1}  md5=${h1:0:12}…"
        pass=$((pass+1))
    else
        red   "  $name: DIVERGE v1=${h1:0:12}… v2=${h2:0:12}… size_v1=${size_v1} size_v2=${size_v2}"
        fail=$((fail+1))
    fi
}

blue "=== SDXL Generate (txt2img) — same params, two paths ==="
compare sdxl_xavier_640x768_s20  generate \
    "prompt=fox+sitting+on+grass+under+blue+sky&model=xavier_v10&width=640&height=768&steps=20&cfg=3.5&seed=42"
compare sdxl_xavier_512x512_s10  generate \
    "prompt=portrait+of+a+wolf&model=xavier_v10&width=512&height=512&steps=10&cfg=7.0&seed=1"
compare sdxl_xavier_768x768_s15  generate \
    "prompt=a+forest+at+dawn&model=xavier_v10&width=768&height=768&steps=15&cfg=5.0&seed=999"

blue "=== Upscale ==="
compare upscale_x4 upscale "upscaler=RealESRGAN_x4plus" "$IMG"

blue "=== Bgremove ==="
compare bgremove_rmbg bgremove "model=RMBG-2.0&format=rgba" "$IMG"

blue "=== Tag ==="
compare tag_top10 tag "model=JTP-3&top_k=10" "$IMG"

echo
echo "RESULT: $pass match, $fail diverge"
[ "$fail" -eq 0 ]
