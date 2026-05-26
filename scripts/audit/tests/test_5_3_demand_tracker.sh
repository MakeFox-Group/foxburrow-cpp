#!/bin/bash
# 5.3 — (3) Demand tracker (decay-weighted, debounced).
source "$(dirname "$0")/../lib_common.sh"
D="$REPO_ROOT/src/demand_tracker.cpp"
require_file "$D"
grep -qE 'half_life|decay|weight|debounce' "$D" \
    || flunk "no decay/half-life/weight/debounce term in demand_tracker.cpp"

# Live: send a lookahead hint via WS, see DemandUpdated event fire.
# Skip if no Python WS lib; do at least the inline events.publish call site.
require_grep "DemandUpdated" "$REPO_ROOT/src/http_server.cpp"
pass "DemandTracker present + DemandUpdated publish site in http_server"
