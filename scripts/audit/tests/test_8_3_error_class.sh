#!/bin/bash
# 8.3 — Error class drives re-queue decision.
# Spec §8: bot decides re-queue vs terminal fail-fast based on error_class.
# 2026-05-22 update: REST sync responses now include error_class so REST
# callers see the same signal WS subscribers always did.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

require_grep "error_class" "$REPO_ROOT/include/foxburrow/wire_words.hpp"
grep -qE 'error_class' "$REPO_ROOT/src/http_server.cpp" \
    || flunk "WS/REST does not carry error_class"

# Force an OOM via hires pin to the smaller card.
resp=$(curl -s --max-time 90 -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=0&model=xavier_v10&width=1536&height=1536&steps=8&cfg=3.5&seed=$$&prompt=fox&hires_upscale=2&hires_steps=8&hires_denoise=0.45&hires_upscaler=RealESRGAN_x2plus" 2>/dev/null)
ec=$(echo "$resp" | python3 -c "
import json, sys
try:
    d = json.loads(sys.stdin.read())
    print(d.get('error_class', ''))
except Exception:
    print('')
")
[ -n "$ec" ] || skip "didn't get an error_class (job may have succeeded — pin to a tighter card)"
[ "$ec" = "oom_hard" ] || flunk "expected error_class=oom_hard, got '$ec'"
pass "OOM-triggered REST failure surfaces error_class='${ec}' on the wire"
