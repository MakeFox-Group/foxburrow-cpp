#!/bin/bash
# 9.7 — Variation seed (subseed + subseed_strength) wired SDXL/Z-Image/Flux2.
source "$(dirname "$0")/../lib_common.sh"
hit=$(grep -rlE 'build_init_noise_for' "$REPO_ROOT/src" "$REPO_ROOT/include" 2>/dev/null | head -3)
[ -n "$hit" ] || flunk "build_init_noise_for (slerp blend) missing"
require_grep "subseed" "$REPO_ROOT/include/foxburrow/pipeline.hpp"
require_grep "subseed_strength" "$REPO_ROOT/include/foxburrow/pipeline.hpp"
pass "build_init_noise_for present + subseed/subseed_strength parsed in pipeline"
