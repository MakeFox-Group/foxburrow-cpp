#!/bin/bash
# 17.4 — TRT fully removed.
source "$(dirname "$0")/../lib_common.sh"
# Match real TensorRT artifacts only. The old bare 'trt' regex matched the
# substring in 'strtod' (brownian_tree.cpp), a false positive. TensorRT shows
# up as TensorRT / the nvinfer lib / a standalone TRT token — none of which
# appear inside an unrelated identifier.
hits=$(grep -rnE 'TensorRT|nvinfer|\bTRT\b' "$REPO_ROOT/src" "$REPO_ROOT/include" "$REPO_ROOT/conf" 2>/dev/null | grep -v 'build/' | wc -l)
[ "$hits" -eq 0 ] || flunk "$hits TRT references still in src/include/conf"
pass "zero TRT references in src/include/conf"
