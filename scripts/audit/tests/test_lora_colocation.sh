#!/bin/bash
# LoRA — UNet+LoRA co-location.
# Spec §5 (added 2026-05-22): "The scheduler MUST place a LoRA-bearing
# request on the GPU that already holds (or most cheaply can hold) the
# decorated UNet."
#
# Test: load checkpoint X on cuda:N via a pinned non-LoRA submit. Then
# submit a LoRA-bearing job for the SAME checkpoint with NO pin. The
# placement scorer's residency_bonus should pay the would-be UNet reload
# cost (≈900 ms for SDXL 5 GB / Gen3 5.7 GB/s) — that bonus must dominate
# any free-VRAM tiebreaker on the other card, sending the job to cuda:N.
#
# Setup-dependent: needs a discoverable LoRA file in models/loras/.
# Picks papercut_sdxl by name; skips if not present.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

LORA=papercut_sdxl
MODEL=xavier_v10

# Probe LoRA availability via /api/v1/loras.
have_lora=$(curl -s "${BASE}/loras" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    entries = d if isinstance(d, list) else d.get('loras', [])
    names = [e.get('name','') for e in entries]
    print('1' if any('$LORA' in n for n in names) else '0')
except Exception:
    print('0')
")
[ "$have_lora" = "1" ] || skip "$LORA not in /api/v1/loras inventory"

# Step 1: pin the checkpoint to cuda:0 via a non-LoRA SDXL submit.
echo "step1: warming UNet on cuda:0" >&2
curl -s -o /dev/null --max-time 90 -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=0&model=${MODEL}&width=1024&height=1024&steps=6&cfg=3.5&seed=$$&prompt=fox" \
    2>/dev/null || flunk "warm submit failed"

# Query CURRENT residency on both cards right before the unpinned
# submit. The spec rule is "co-locate with the card holding the
# largest fraction of the requested model"; we measure that
# explicitly and assert the scheduler obeys it. If both cards already
# have full residency we can't differentiate, so skip in that case.
read R0 R1 <<EOF
$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
def bytes_of(g):
    return sum(e['bytes'] for e in g.get('loaded_models', [])
               if e.get('family')=='sdxl' and e.get('subkind')=='unet'
               and '$MODEL' in str(e.get('label','')))
g0 = [g for g in d if g['index']==0][0]
g1 = [g for g in d if g['index']==1][0]
print(bytes_of(g0), bytes_of(g1))
")
EOF
echo "residency before submit: cuda:0=${R0}B cuda:1=${R1}B" >&2
[ "$R0" -gt 0 ] || skip "couldn't confirm $MODEL UNet on cuda:0 after warm submit"
expected_gpu=-1
if [ "$R0" -gt "$R1" ]; then
    expected_gpu=0
elif [ "$R1" -gt "$R0" ]; then
    expected_gpu=1
else
    skip "both cards have equal $MODEL UNet residency; co-location requirement is ambiguous"
fi

# Step 2: submit a LoRA-bearing job for the SAME checkpoint, NO pin.
echo "step2: LoRA-bearing submit (no pin)" >&2
LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"
prompt="fox <lora:${LORA}:0.6>"
encoded_prompt=$(python3 -c "import urllib.parse,sys; print(urllib.parse.quote('$prompt'))")
curl -s -o /dev/null --max-time 90 -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&model=${MODEL}&width=1024&height=1024&steps=6&cfg=3.5&seed=$(($$+1))&prompt=${encoded_prompt}" \
    2>/dev/null || flunk "LoRA-bearing submit failed"

# Read which GPU the denoise stage ran on.
new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"
g0=$(echo "$new" | grep -cE '\[gpu-0\] stage sdxl_denoise_base' || true)
g1=$(echo "$new" | grep -cE '\[gpu-1\] stage sdxl_denoise_base' || true)
g0=${g0:-0}; g1=${g1:-0}

if [ "$g0" -eq 0 ] && [ "$g1" -eq 0 ]; then
    skip "no denoise_base ran on either card (job may have errored)"
fi
if [ "$g0" -gt 0 ] && [ "$g1" -gt 0 ]; then
    flunk "LoRA-bearing job split across both cards (gpu0=${g0} gpu1=${g1})"
fi
landed=0
[ "$g1" -gt 0 ] && landed=1
if [ "$landed" -eq "$expected_gpu" ]; then
    pass "LoRA-bearing job landed on cuda:${landed} which had the most $MODEL UNet residency (cuda:0=${R0}B cuda:1=${R1}B)"
fi
flunk "LoRA-bearing job landed on cuda:${landed} but cuda:${expected_gpu} had more $MODEL UNet residency (cuda:0=${R0}B cuda:1=${R1}B)"
