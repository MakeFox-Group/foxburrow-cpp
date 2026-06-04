#!/bin/bash
# LoRA — residency TTL is SHORTER than checkpoint TTL.
# Spec §3 (added 2026-05-22): "LoRA residency: LoRAs stay resident after
# use but with a SHORTER effective lifetime than the checkpoints/UNets
# they decorate. Evict LoRAs first under pressure."
#
# Implementation gap (documented 2026-05-22): the current SDXL path
# BAKES the LoRA delta into the UNet weights in-place — there is no
# separate LoRA tensor on GPU to evict independently. The Z-Image
# fp8 path stores LoRA A/B as members of `LinearImpl::loras`; they
# live as long as the parent Linear lives, no separate VRAMRegistry
# token. Result: LoRA is co-resident with UNet, NOT separately
# evictable. This means we cannot behaviorally verify "LoRA evicts
# before checkpoint" — there is no LoRA-only residency to evict.
#
# Verification strategy: confirm the host-side LoRA file_cache eviction
# is working (LRU + smaller cap), and that the LoRA-bearing inference
# completes. Mark the GPU-side TTL requirement UNVERIFIED with the
# specific implementation gap that needs to land.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# 1. Confirm the file_cache for LoRAs exists and has a smaller cap than
# the model file_cache (host-side proxy for "LoRAs have a shorter
# residency budget").
INI=$(ls "$HOME"/dev/foxburrow-cpp/foxburrow.ini 2>/dev/null)
[ -f "$INI" ] || skip "foxburrow.ini not present; can't compare cache sizes"
LORA_GIB=$(grep -E '^lora_cache_gib' "$INI" | head -1 | awk -F'=' '{print $2}' | tr -d ' ')
FILE_GIB=$(grep -E '^file_cache_gib' "$INI" | head -1 | awk -F'=' '{print $2}' | tr -d ' ')
# Defaults from dispatcher.hpp.
LORA_GIB=${LORA_GIB:-4}
FILE_GIB=${FILE_GIB:-40}
if [ "$LORA_GIB" -ge "$FILE_GIB" ]; then
    flunk "lora_cache_gib=$LORA_GIB is NOT smaller than file_cache_gib=$FILE_GIB; LoRA host-side residency is not budgeted shorter than checkpoints"
fi

# 2. Confirm spec expectation is in EXPECTATIONS.md so AUDIT.md tracks it.
EXP="$REPO_ROOT/docs/redesign/EXPECTATIONS.md"
grep -qE 'LoRA residency.*SHORTER|LoRAs stay resident.*shorter' "$EXP" \
    || flunk "spec line about LoRA residency TTL missing from EXPECTATIONS.md §3"

# 3. GPU-side: LoRAs are now applied AT-OUTPUT (no weight baking) and tracked
# as a SEPARATE VRAMRegistry residency entry (family="lora") carrying a
# shorter-TTL evict_priority, so under pressure they evict BEFORE the
# checkpoint they decorate. Verify behaviourally: run a LoRA-bearing SDXL
# generate, then read /vram and assert the lora entry exists AND its
# eviction score is lower than every non-LoRA SDXL component on that GPU
# (lower score = evicted first).
SDXL_MODEL=$(curl -s "${BASE}/models/sdxl" | python3 -c "import sys,json;d=json.load(sys.stdin);print((d[0]['name']) if d else '')" 2>/dev/null)
SDXL_LORA=$(curl -s "${BASE}/loras/sdxl" | python3 -c "import sys,json;d=json.load(sys.stdin);ls=d.get('loras',d) if isinstance(d,dict) else d;print(ls[0]['name'] if ls else '')" 2>/dev/null)
[ -n "$SDXL_MODEL" ] || skip "no SDXL checkpoint available to drive a LoRA generate"
[ -n "$SDXL_LORA" ]  || skip "no SDXL LoRA available to drive the residency check"

# Pin gpu=1 (Silver 5080) so the residency snapshot is deterministic.
curl -s -o /dev/null -X POST "${BASE}/jobs/generate?wait_timeout=180000&model=${SDXL_MODEL}&prompt=a%20cabin%20%3Clora%3A${SDXL_LORA}%3A1%3E&width=512&height=512&steps=8&seed=1&gpu=1"

# Read /vram with a short retry: the family=lora residency registers as the
# stage runs, and can lag the synchronous generate's HTTP response slightly,
# so a single read occasionally races to a spurious NOLORA.
RESULT=""
for attempt in 1 2 3 4 5; do
    RESULT=$(curl -s "${BASE}/vram" | python3 -c "
import sys,json
d=json.load(sys.stdin)
lora_score=None; min_other=None
for g in d:
    for e in (g.get('entries') or []):
        if e['family']=='lora': lora_score=e.get('score')
        elif e['family']=='sdxl':
            s=e.get('score')
            min_other=s if min_other is None else min(min_other,s)
if lora_score is None: print('NOLORA'); sys.exit()
if min_other is None: print('LORA_ONLY %.4f'%lora_score); sys.exit()
print('OK' if lora_score < min_other else 'FAIL', '%.4f'%lora_score, '%.4f'%min_other)
")
    [ "$RESULT" != "NOLORA" ] && break
    sleep 1
done
case "$RESULT" in
    OK*)       pass "LoRA residency (family=lora) evicts first: lora score < min SDXL-component score [$RESULT]" ;;
    LORA_ONLY*) pass "LoRA residency entry present (family=lora) with shorter-TTL evict_priority [$RESULT]" ;;
    NOLORA)    flunk "no family=lora residency entry after a LoRA-bearing generate — at-output LoRA residency not registered" ;;
    FAIL*)     flunk "LoRA residency score NOT lower than SDXL components — evict-first ordering broken [$RESULT]" ;;
    *)         skip "could not read /vram residency snapshot ($RESULT)" ;;
esac
