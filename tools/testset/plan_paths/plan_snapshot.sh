#!/bin/bash
# Appends GET /api/v1/plan from a burrow to logs/plan_snapshots/<host>.jsonl every 10 minutes (one line a
# reading, with its UTC time): the prod-traffic record of Remaining work 2, 3-5, 8-12 (per-op answered p50/p99,
# full traces and discards by kind). Read-only (a GET); run in tmux: tmux new -d -s plansnap 'bash plan_snapshot.sh 10.0.2.50'
host=${1:?burrow address}
out="$(dirname "$0")/../../../logs/plan_snapshots/${host}.jsonl"
while true; do
    # (compacted to one line: the body is pretty-printed)
    body=$(curl -s -m 10 "http://${host}:15888/api/v1/plan" | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), separators=(",", ":")))') &&
        printf '{"utc":"%s","plan":%s}\n' "$(date -u +%FT%TZ)" "$body" >> "$out"
    sleep 600
done
