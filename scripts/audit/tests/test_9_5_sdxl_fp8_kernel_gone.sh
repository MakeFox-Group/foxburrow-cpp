#!/bin/bash
# 9.5 — SDXL fp8 weight-only kernel DELETED (per PLAN.md Q10).
source "$(dirname "$0")/../lib_common.sh"
[ -f "$REPO_ROOT/src/fp8_weight_gemm.cu" ] && flunk "fp8_weight_gemm.cu still exists"
[ -f "$REPO_ROOT/include/foxburrow/fp8_weight_gemm.hpp" ] && flunk "fp8_weight_gemm.hpp still exists"
grep -rqE 'FOXBURROW_SDXL_FP8' "$REPO_ROOT/src" "$REPO_ROOT/include" "$REPO_ROOT/conf" 2>/dev/null \
    && flunk "FOXBURROW_SDXL_FP8 env var still referenced"
pass "SDXL fp8 weight-only kernel fully removed (no source, no header, no env var)"
