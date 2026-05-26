#!/bin/bash
# 5.4 — (4) Shared-component bonus with designated "VAE card" role.
# Spec: "encourage the least-busy card to become the VAE card rather
# than thrashing it." The 2026-05-22 update added a 1000-ms VAE-card
# bonus (vs the prior 50-ms flat share-bonus) when a card holds the
# standalone VAE for the request's family — promoting it to "VAE card"
# for the duration the VAE stays loaded.
source "$(dirname "$0")/../lib_common.sh"
SCH="$REPO_ROOT/src/scheduler.cpp"
require_grep "shared_component_bonus" "$SCH"
grep -qE 'vae_card' "$SCH" || flunk "no 'vae_card' designation in shared_component_bonus"
grep -qE '1000\.0' "$SCH" || flunk "VAE-card 1000ms bonus not applied"
pass "shared_component_bonus has VAE-card designation (1000ms bonus when standalone VAE is resident)"
