#!/bin/bash
# 5.1 — (1) PCIe transfer-cost in placement score. Spec §5.
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "transfer_ms" "$SCH"
require_grep "weight_load_ms" "$SCH"
# PCIe Gen3 x8 ceiling per memory: 5.7 GB/s.
grep -qE 'kPcieGbps|5\.7|5700' "$SCH" \
    || flunk "PCIe bandwidth constant not in scheduler.cpp"
pass "PCIe transfer-cost terms present in scoring (transfer_ms + weight_load_ms + Gen3 5.7GB/s constant)"
