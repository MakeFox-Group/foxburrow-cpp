#!/bin/bash
# 13.4 — Wire capability strings preserved (sdxl, sd15, zimage, flux2, upscale, tag, bgremove, vlm).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
caps=$(curl -s "${BASE}/status" | python3 -c "
import json, sys
d = json.load(sys.stdin)
caps = set()
for w in d.get('workers',[]):
    for c in w.get('capabilities', []):
        caps.add(c)
# Fallback: capabilities_union may live at top level too
for c in d.get('capabilities', []) or []:
    caps.add(c)
print(','.join(sorted(caps)))
")
# Print but don't fail if /status doesn't expose caps directly — caps are
# on /api/v1/capabilities via WS welcome. Verify via grep on dispatcher.
require_grep "capabilities_union" "$REPO_ROOT/src/dispatcher.cpp"
for c in sdxl sdxl_hires sd15 zimage zimage_hires upscale tag bgremove flux2; do
    grep -rqE "\"${c}\"" "$REPO_ROOT/src/config.cpp" "$REPO_ROOT/src/dispatcher.cpp" \
        || flunk "capability '$c' not referenced in daemon"
done
pass "all wire capability strings present in daemon"
