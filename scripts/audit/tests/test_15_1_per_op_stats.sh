#!/bin/bash
# 15.1 — /status carries per_op_stats with p50/p95/p99.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon
err=$(curl -s "${BASE}/status" | python3 -c "
import json, sys
d = json.load(sys.stdin)
ops = d.get('per_op_stats', [])
if not ops:
    print('NO per_op_stats array'); sys.exit(0)
problems = []
for s in ops:
    for k in ('op_tag','samples','p50_ms','p95_ms','p99_ms'):
        if k not in s:
            problems.append(f'{s.get(\"op_tag\",\"?\")} missing {k}')
print('|'.join(problems))
")
[ -z "$err" ] || flunk "$err"
pass "per_op_stats present with p50/p95/p99 per op_tag"
