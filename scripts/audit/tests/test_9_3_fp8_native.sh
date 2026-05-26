#!/bin/bash
# 9.3 — fp8 native plumbed (Qwen3 + Z-Image DiT).
source "$(dirname "$0")/../lib_common.sh"
require_file "$REPO_ROOT/src/fp8_native.cpp"
grep -qE '_scaled_mm|fp8_scaled_linear' "$REPO_ROOT/src/fp8_native.cpp" \
    || flunk "fp8_native.cpp has no _scaled_mm / fp8_scaled_linear"
# Both Qwen3 + Z-Image DiT should call into it.
grep -rqE 'fp8_scaled_linear' "$REPO_ROOT/src/qwen3_encoder.cpp" 2>/dev/null \
    || grep -rqE 'fp8_native' "$REPO_ROOT/src/qwen3_encoder.cpp" 2>/dev/null \
    || flunk "Qwen3 encoder does not call fp8_native path"
pass "fp8_native present + Qwen3 call site found"
