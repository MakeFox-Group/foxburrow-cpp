#!/bin/bash
# 13.5 — Legacy per-kind REST endpoints removed (per PLAN.md Q2 revisit).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
for path in generate upscale tag bgremove; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "${BASE}/${path}")
    [ "$code" = "404" ] || flunk "/api/v1/${path} returned ${code} (expected 404 — endpoint should be removed)"
done
pass "legacy /api/v1/{generate,upscale,tag,bgremove} all 404 (removed per PLAN.md Q2)"
