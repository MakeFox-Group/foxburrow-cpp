#!/bin/bash
# 1.13 — Per-arch dispatch (sm120, MXFP8).
source "$(dirname "$0")/../lib_common.sh"

# fp8 native: src/fp8_native.cpp.
FP8="$REPO_ROOT/src/fp8_native.cpp"
require_file "$FP8"
grep -qE "_scaled_mm|fp8_scaled_linear" "$FP8" || flunk "fp8_scaled_linear / _scaled_mm not in fp8_native.cpp"

# Arch dispatch in cost or kernel paths.
grep -qE "GpuArch::Blackwell|GpuArch::Hopper|sm_120|compute_capability" \
    "$REPO_ROOT/include/foxburrow/gpu.hpp" || flunk "Gpu arch enum/dispatch missing"

pass "fp8 native + arch enum present"
