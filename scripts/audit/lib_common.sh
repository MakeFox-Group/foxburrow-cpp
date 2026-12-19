#!/bin/bash
# lib_common.sh — shared helpers for the per-AUDIT-row test scripts.
# Source from each test_*.sh; never run directly.
#
# Exit-code convention (used by run_audit.sh to roll up status):
#   0 = PASS                — test observed the spec behavior end-to-end
#   1 = FAIL (MAJOR MASSIVE FUCKUP) — spec behavior NOT observed; row needs
#                                     to be rewritten or the code fixed
#   2 = UNVERIFIED          — couldn't be tested in current environment
#                             (e.g. bot-side test with the bot running on
#                             a stale binary)
#   3 = PARTIAL             — some sub-claims observed, others not

PORT="${FOXBURROW_PORT:-15888}"
BASE="http://127.0.0.1:${PORT}/api/v1"
WS_URL="ws://127.0.0.1:${PORT}/api/v1/ws"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVID_DIR="$REPO_ROOT/docs/redesign/evidence/audit_suite"
TMP_DIR="${AUDIT_TMP:-/tmp/audit_suite}"
mkdir -p "$EVID_DIR" "$TMP_DIR"

# ----- output helpers -----
_color(){ printf '\033[%sm%s\033[0m\n' "$1" "$2"; }
say(){     _color 36 "$*"; }                 # cyan: progress
ok(){      _color 32 "PASS: $*"; }           # green
fail(){    _color "1;31" "MAJOR MASSIVE FUCKUP: $*"; } # bold red
unver(){   _color 33 "UNVERIFIED: $*"; }     # yellow
partial(){ _color 35 "PARTIAL: $*"; }        # magenta

pass()   { ok "$@";    exit 0; }
flunk()  { fail "$@";  exit 1; }
skip()   { unver "$@"; exit 2; }
mixed()  { partial "$@"; exit 3; }

# ----- daemon helpers -----
ensure_daemon(){
    if ! curl -s --max-time 2 "${BASE}/status" >/dev/null; then
        flunk "daemon not responding on ${BASE} — start it before running tests"
    fi
}

# get_json <path> [field]   — GET ${BASE}/<path>, optionally extract a json field
get_json(){
    local path="$1"; local field="${2:-}"
    local raw
    raw=$(curl -s --max-time 10 "${BASE}/${path}") || return 1
    if [ -n "$field" ]; then
        echo "$raw" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d$field)"
    else
        echo "$raw"
    fi
}

# post_sync <kind> <query> [body-file] → emits "<http-code> <bytes> <md5>"
# Drives the daemon's REST sync POST. Returns the body via stdout's md5 + bytes.
post_sync(){
    local kind="$1"; local query="$2"; local body="${3:-}"
    local out="$TMP_DIR/post_$$_$(date +%s%N).bin"
    local code
    if [ -n "$body" ]; then
        code=$(curl -s -w "%{http_code}" -o "$out" -X POST \
               --data-binary "@$body" "${BASE}/jobs/${kind}?wait_timeout=180000&${query}")
    else
        code=$(curl -s -w "%{http_code}" -o "$out" -X POST \
               "${BASE}/jobs/${kind}?wait_timeout=180000&${query}")
    fi
    local sz md5
    sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    md5=$(md5sum "$out" 2>/dev/null | cut -d' ' -f1)
    echo "${code} ${sz} ${md5} ${out}"
}

# require_file <path>        — pass-or-flunk
require_file(){
    [ -f "$1" ] || flunk "expected file does not exist: $1"
}

# require_grep <pattern> <file>
require_grep(){
    grep -qE "$1" "$2" || flunk "pattern '$1' not in $2"
}

# require_grep_count <pattern> <file> <min>
require_grep_count(){
    local c; c=$(grep -cE "$1" "$2" 2>/dev/null || echo 0)
    [ "$c" -ge "$3" ] || flunk "pattern '$1' in $2: got $c, need >= $3"
}

# daemon_log — the live daemon log: the repository's logs/foxburrowd.log, the symlink to the live segment.
daemon_log(){ echo "$REPO_ROOT/logs/foxburrowd.log"; }
# log_mark / log_since MARK — what the daemon wrote after a mark, across its log's segments
# (tools/testset/daemon_log.py, the one reader; a segment removed inside the window fails the read).
log_mark(){ python3 "$REPO_ROOT/tools/testset/daemon_log.py" mark "$(daemon_log)"; }
log_since(){ python3 "$REPO_ROOT/tools/testset/daemon_log.py" since "$1" "$(daemon_log)"; }
# log_run_grep REGEX — the lines of the daemon's current run that match (its boot lines are in its first segment,
# not the live one), streamed by the reader: a run of many segments is never held in a shell variable. Fails
# (status 3) when the run is not whole; no match is an empty answer, not a failure.
log_run_grep(){ python3 "$REPO_ROOT/tools/testset/daemon_log.py" run --grep "$1" "$(daemon_log)"; }
# log_run_count REGEX — how many lines of the current run match (fails as log_run_grep does).
log_run_count(){
    local found
    found=$(log_run_grep "$1") || return
    if [ -z "$found" ]; then echo 0; else printf '%s\n' "$found" | wc -l; fi
}
# require_run_grep REGEX — flunks unless the current run is whole and has a matching line.
require_run_grep(){
    local found
    found=$(log_run_grep "$1") || flunk "the daemon's current run is not whole"
    [ -n "$found" ] || flunk "pattern '$1' not in the daemon's current run"
}

# count_grep <regex> <file>      — safe int (0 if no match, no spurious newlines).
# Use this everywhere instead of `grep -cE ... || echo 0` which appends "0\n0"
# when grep returns 0 matches with exit 1 (which then breaks `[ -gt 0 ]` /
# `[ -eq 0 ]` checks silently and lets fuckups slip through as PASS).
count_grep(){
    local n
    n=$(grep -cE "$1" "$2" 2>/dev/null || true)
    echo "${n:-0}"
}
