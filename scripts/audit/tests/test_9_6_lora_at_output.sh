#!/bin/bash
# 9.6 — LoRA scaling at-output on fp8/MXFP8 DiT.
source "$(dirname "$0")/../lib_common.sh"
hit=$(grep -rlE 'lora_at_output|LoraAtOutput|apply_lora_at_output|@ A\.T.*@ B\.T' \
      "$REPO_ROOT/src" "$REPO_ROOT/include" 2>/dev/null | head -3)
[ -n "$hit" ] || flunk "no at-output LoRA application path found"
pass "at-output LoRA path located"
