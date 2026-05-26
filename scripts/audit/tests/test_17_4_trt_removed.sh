#!/bin/bash
# 17.4 — TRT fully removed.
source "$(dirname "$0")/../lib_common.sh"
hits=$(grep -rinE 'trt|tensorrt' "$REPO_ROOT/src" "$REPO_ROOT/include" "$REPO_ROOT/conf" 2>/dev/null | grep -v 'build/' | wc -l)
[ "$hits" -eq 0 ] || flunk "$hits TRT references still in src/include/conf"
pass "zero TRT references in src/include/conf"
