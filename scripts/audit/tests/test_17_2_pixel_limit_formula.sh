#!/bin/bash
# 17.2 — Pixel-limit formula derives bytes_per_pixel from cost_model.
source "$(dirname "$0")/../lib_common.sh"
DISP="$REPO_ROOT/src/dispatcher.cpp"
require_grep "sdxl_unet_activation_bytes" "$DISP"
require_grep "bytes_per_pixel" "$DISP"

# Behavioural: /status pixel_limits.generate > 0
n=$(curl -s "${BASE}/status" | python3 -c "
import json, sys
d = json.load(sys.stdin); pl = d.get('pixel_limits', {})
print(pl.get('generate', 0))")
[ "${n:-0}" -gt 0 ] || flunk "pixel_limits.generate not surfaced or zero"
pass "pixel_limits.generate=${n} (formula consults cost_model)"
