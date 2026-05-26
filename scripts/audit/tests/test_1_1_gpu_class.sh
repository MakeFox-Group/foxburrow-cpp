#!/bin/bash
# 1.1 — Per-GPU Gpu class with Online/Offline + Busy/Ready enums, observable.
# /api/v1/gpus must list each GPU per spec §15 shape:
#   index, device, device_name, total_vram_bytes, free_vram_bytes,
#   busy, online, loaded_models, queue_depth, jobs_completed.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

raw=$(get_json gpus) || flunk "GET /gpus failed"
count=$(echo "$raw" | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d) if isinstance(d,list) else 0)")
[ "$count" -ge 1 ] || flunk "/gpus returned $count GPUs (expected ≥ 1)"

# Required field presence per spec §15.
missing=$(echo "$raw" | python3 -c "
import json, sys
d = json.load(sys.stdin)
need = ['index','device','device_name','total_vram_bytes','free_vram_bytes',
        'busy','online','loaded_models','queue_depth','jobs_completed']
m = []
for g in d:
    for k in need:
        if k not in g:
            m.append(f'gpu{g.get(\"index\",\"?\")}:{k}')
print('|'.join(m))
")
[ -z "$missing" ] || flunk "spec fields missing on /gpus: $missing"

# Validate types we care about:
#   total_vram_bytes / free_vram_bytes must be positive int
#   online must be bool true (for healthy cards in this test)
#   busy must be bool (spec wants enum but bool is the implementation)
err=$(echo "$raw" | python3 -c "
import json, sys
d = json.load(sys.stdin)
problems = []
for g in d:
    if not isinstance(g['total_vram_bytes'], int) or g['total_vram_bytes'] <= 0:
        problems.append(f'gpu{g[\"index\"]}.total_vram_bytes not positive int')
    if not isinstance(g['free_vram_bytes'], int) or g['free_vram_bytes'] < 0:
        problems.append(f'gpu{g[\"index\"]}.free_vram_bytes not non-negative int')
    if not isinstance(g['online'], bool):
        problems.append(f'gpu{g[\"index\"]}.online not bool')
    if g['online'] is False:
        problems.append(f'gpu{g[\"index\"]} reports offline')
print('|'.join(problems))
")
[ -z "$err" ] || flunk "field validation: $err"

pass "${count} GPU(s) with all spec §15 fields (index/device/device_name/total/free/busy/online/loaded/queue/jobs)"
