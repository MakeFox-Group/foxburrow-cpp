#!/bin/bash
# 5.10 — SDXL / Z-Image / Flux2 stage DAGs all wired.
source "$(dirname "$0")/../lib_common.sh"
SD="$REPO_ROOT/src/stage_decomposers.cpp"
require_file "$SD"
for fam in Sdxl ZImage Flux2; do
    grep -qE "${fam}.*Decompose" "$SD" \
        || grep -qE "decompose_${fam,,}" "$SD" \
        || grep -qE "${fam}TextEncodeStage" "$SD" \
        || flunk "stage decomposer for '$fam' missing"
done
pass "SDXL + Z-Image + Flux2 stage decomposers all present"
