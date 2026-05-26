#!/bin/bash
# 15.3 — result_ack frees daemon body.
source "$(dirname "$0")/../lib_common.sh"
# Verify the endpoint exists.
require_grep '"result_ack"' "$REPO_ROOT/src/http_server.cpp"
# DELETE /api/v1/jobs/<id>/result alias.
grep -qE 'release_result|DELETE.*jobs.*result' "$REPO_ROOT/src/http_server.cpp" \
    || flunk "no release_result / DELETE endpoint for result"
pass "result_ack WS frame + DELETE /jobs/<id>/result both wired"
