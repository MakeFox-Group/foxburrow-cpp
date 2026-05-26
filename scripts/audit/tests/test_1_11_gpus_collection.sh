#!/bin/bash
# 1.11 — Generic Gpus collection (singleton).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

require_file "$REPO_ROOT/include/foxburrow/gpus.hpp"
require_grep "static Gpus& instance" "$REPO_ROOT/include/foxburrow/gpus.hpp"

# Live check: /gpus must list ≥1 entry → Gpus is populated.
n=$(curl -s "${BASE}/gpus" | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")
[ "$n" -ge 1 ] || flunk "Gpus collection looks empty (/gpus returned $n)"

pass "Gpus singleton declared + populated (${n} entries)"
