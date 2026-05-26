#!/bin/bash
# 1.14 — Per-GPU loaded models + bytes observable via /gpus.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Force at least one model onto a GPU.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=14&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "warm-up submit failed http=$code"

# /gpus loaded_models[*] must include family + subkind + label + bytes + idle_s + pinned.
bad=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
problems = []
total_loaded = 0
for g in d:
    for m in g.get('loaded_models', []):
        total_loaded += 1
        for k in ('family','subkind','label','bytes','idle_s','pinned'):
            if k not in m:
                problems.append(f'gpu{g[\"index\"]} loaded {m.get(\"label\",\"?\")} missing {k}')
print(f'total_loaded={total_loaded}')
if problems:
    print('PROBLEMS:' + '|'.join(problems))
")
echo "$bad" | grep -q PROBLEMS && flunk "loaded_models shape: ${bad#*PROBLEMS:}"
total=$(echo "$bad" | head -1 | cut -d= -f2)
[ "$total" -ge 1 ] || flunk "expected ≥1 loaded model after warm-up, saw $total"

pass "${total} loaded models reported with full per-GPU breakdown (family/subkind/label/bytes/idle_s/pinned)"
