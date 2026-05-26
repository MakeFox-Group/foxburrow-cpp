#!/bin/bash
# 15.2 — /gpus per-GPU residency view (already exercised in 1.14 / 7.1).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
ok=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
print('OK' if (isinstance(d, list) and len(d) >= 1) else 'EMPTY')
")
[ "$ok" = "OK" ] || flunk "/gpus returned $ok"
pass "/gpus endpoint live + lists GPUs"
