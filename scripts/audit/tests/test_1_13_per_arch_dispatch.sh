#!/bin/bash
# 1.13 — Per-arch dispatch (sm120, MXFP8, NF4).
source "$(dirname "$0")/../lib_common.sh"

# NF4 sm120 kernel: per memory `project_foxburrow_nf4_sm120`.
NF4="$REPO_ROOT/src/nf4_kernel.cu"
[ -f "$NF4" ] || NF4=$(grep -rln "nf4_gemv\|NF4 GEMV\|sm120.*nf4\|nf4.*sm120" "$REPO_ROOT/src" 2>/dev/null | head -1)
[ -n "$NF4" ] && [ -f "$NF4" ] || flunk "NF4 sm120 kernel not located in src/"

# fp8 native: src/fp8_native.cpp.
FP8="$REPO_ROOT/src/fp8_native.cpp"
require_file "$FP8"
grep -qE "_scaled_mm|fp8_scaled_linear" "$FP8" || flunk "fp8_scaled_linear / _scaled_mm not in fp8_native.cpp"

# Arch dispatch in cost or kernel paths.
grep -qE "GpuArch::Blackwell|GpuArch::Hopper|sm_120|compute_capability" \
    "$REPO_ROOT/include/foxburrow/gpu.hpp" || flunk "Gpu arch enum/dispatch missing"

pass "NF4 sm120 kernel + fp8 native + arch enum all present"
