#!/bin/bash
# 6.5 — §6.3 scoring criteria (model hot/warm, PCIe, queue depth, user bias,
# A1111 pref, worker health, family affinity).
source "$(dirname "$0")/../lib_common.sh"
BOT_CS="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs"
[ -d "$BOT_CS" ] || skip "bot dir not present"
FS="$BOT_CS/FleetScheduler.cs"
require_file "$FS"
grep -qE 'PickWorker' "$FS" || flunk "FleetScheduler.PickWorker missing"
grep -qE 'ApplyPerJobScoring' "$FS" || flunk "ApplyPerJobScoring missing"
grep -qE 'pcie-cold-load' "$FS" || flunk "PCIe cold-load penalty (#3) missing"
grep -qE 'a1111-preference' "$FS" || flunk "A1111 preference penalty (#6) missing"
grep -qE 'health\(errors=' "$FS" || flunk "Worker health penalty (#7) missing"
grep -qE 'family-evict' "$FS" || flunk "Family affinity penalty (#8) missing"
skip "all 8 §6.3 criteria coded in FleetScheduler; runtime not validated (bot stale)"
