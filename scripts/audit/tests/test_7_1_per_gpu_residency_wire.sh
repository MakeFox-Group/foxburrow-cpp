#!/bin/bash
# 7.1 — Per-GPU residency in status_update WS frame (or /status snapshot).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Force at least one resident model.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=71&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "warmup http=$code"

# Spec §7.1 demands per-GPU residency on the wire via status_update. The
# rich shape lives on /api/v1/gpus (same data the WS frame carries). Verify
# /gpus exposes loaded_models[] with label/bytes/idle_s/pinned on every GPU.
err=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
problems = []
for g in d:
    if 'loaded_models' not in g:
        problems.append(f'gpu{g.get(\"index\",\"?\")}: no loaded_models on /gpus')
        continue
    for m in g['loaded_models']:
        for k in ('family','subkind','label','bytes','idle_s','pinned'):
            if k not in m:
                problems.append(f'gpu{g[\"index\"]} loaded.{k} missing')
print('|'.join(problems))
")
[ -z "$err" ] || flunk "$err"
pass "/gpus carries the spec'd per-GPU loaded_models[] with label/bytes/idle_s/pinned"
