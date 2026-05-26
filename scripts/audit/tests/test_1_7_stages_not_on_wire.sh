#!/bin/bash
# 1.7 — Stages do NOT cross the wire. The HTTP + WS API exposes only Jobs.
# Verify: /jobs/<id> returns job-level state; no /stages/<id> endpoint.
# Spec §1.7.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Submit one composite job.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=4&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "submit failed http=$code"

# /api/v1/jobs returns a Job list, not Stages.
listed=$(curl -s "${BASE}/jobs" | python3 -c "
import json, sys
d = json.load(sys.stdin)
keys = sorted({k for j in d.get('jobs', d) for k in (j.keys() if isinstance(j,dict) else [])}) if d else []
# If the list contains stage_id at top level, that would be a leak.
print('|'.join(keys))
")
echo "$listed" | grep -q "stage_id" && flunk "/jobs leaks stage_id to wire"

# /api/v1/stages should not exist as a public listing endpoint.
code=$(curl -s -o /dev/null -w "%{http_code}" "${BASE}/stages")
[ "$code" = "404" ] || flunk "/stages endpoint returned $code (expected 404)"

pass "/jobs exposes Jobs only; /stages does not exist on the wire"
