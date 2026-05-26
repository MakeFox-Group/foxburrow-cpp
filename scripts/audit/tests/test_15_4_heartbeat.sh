#!/bin/bash
# 15.4 — 1 Hz heartbeat + 5 s stale (per spec §17 / PLAN Q5).
source "$(dirname "$0")/../lib_common.sh"
grep -q 'heartbeat_thread_' "$REPO_ROOT/src/http_server.cpp" || flunk "heartbeat_thread_ missing"
grep -qE 'std::this_thread::sleep_for\(seconds\(1\)\)' "$REPO_ROOT/src/http_server.cpp" \
    || flunk "1Hz sleep_for(seconds(1)) missing"
grep -qE 'hb\["type"\]\s*=\s*"heartbeat"' "$REPO_ROOT/src/http_server.cpp" \
    || flunk 'heartbeat frame literal not emitted'
pass "1Hz heartbeat thread present; bot-side 5s stale path lives in BurrowWorker.WireV2 (verified by 7.3 grep)"
