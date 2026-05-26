#!/bin/bash
# 2.3 — cudaMemGetInfo delta as authoritative residency (VRAMRegistry::register_entry).
source "$(dirname "$0")/../lib_common.sh"

REG="$REPO_ROOT/src/vram_registry.cpp"
require_file "$REG"
require_grep "cudaMemGetInfo" "$REG"
require_grep "register_entry" "$REG"

# Live: /gpus' free_vram_bytes should be << total_vram_bytes after loading models.
ensure_daemon
# Force at least one load.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=23&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "warm-up failed http=$code"

result=$(curl -s "${BASE}/gpus" | python3 -c "
import json, sys
d = json.load(sys.stdin)
for g in d:
    if g['index'] == 0:
        free = g['free_vram_bytes']; total = g['total_vram_bytes']
        used = total - free
        print(f'gpu0 used={used/1024**3:.2f}G total={total/1024**3:.2f}G')
        if used > 500*1024*1024:
            print('OK')
        else:
            print('FAIL: used < 500MB after load')
" )
echo "$result" | grep -q "^OK$" || flunk "$result"
pass "cudaMemGetInfo delta surfaces real usage ($(echo "$result" | head -1))"
