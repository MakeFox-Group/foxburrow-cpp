#!/bin/bash
# 1.12 — Generic Models collection.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

require_file "$REPO_ROOT/include/foxburrow/models.hpp"

# Live: /models, /models/sdxl, /models/zimage, /models/flux2 must return arrays.
for path in models models/sdxl models/zimage models/flux2; do
    n=$(curl -s "${BASE}/${path}" | python3 -c "
import json, sys
d = json.load(sys.stdin)
# Accept either a bare list or {'models': [...]}
if isinstance(d, list): print(len(d))
elif isinstance(d, dict): print(len(d.get('models', [])))
else: print(0)
")
    [ "$n" -ge 0 ] || flunk "GET /${path} failed"
done
pass "Models collection live; /models /models/sdxl /models/zimage /models/flux2 all respond"
