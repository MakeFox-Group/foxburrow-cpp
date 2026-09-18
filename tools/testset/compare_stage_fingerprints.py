#!/usr/bin/env python3
"""Locate exact stage-output divergence in completed real-daemon runs."""
import argparse
import collections
import json
from pathlib import Path
import re

PATTERN = re.compile(
    r"\[stage-fingerprint\] job=(\S+) attempt=(\d+) stage=(\S+) op=(\S+) "
    r"slot=(-?\d+) lane=(\d+) device=(\S+) dtype=(\S+) shape=(\[[^\]]*\]) "
    r"strides=(\[[^\]]*\]) bytes=(\d+) sha256=([0-9a-f]{64})")


def read_run(directory):
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("passed") is not True:
        raise ValueError(f"workload did not pass daemon assertions: {directory}")
    requests = [json.loads(line) for line in (directory / "selected_jobs.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (directory / "jobs.jsonl").read_text().splitlines()]
    by_index = {row["index"]: row for row in rows}
    if len(rows) != len(requests) or set(by_index) != set(range(len(requests))):
        raise ValueError("incomplete or duplicated workload results")
    records = collections.defaultdict(list)
    log = (directory / "daemon.log").read_text()
    for match in PATTERN.finditer(log):
        job, attempt, stage, op, slot, lane, device, dtype, shape, strides, size, digest = match.groups()
        records[job].append({"attempt": int(attempt), "stage": stage, "op": op, "slot": int(slot),
                             "lane": int(lane), "device": device, "dtype": dtype,
                             "shape": json.loads(shape), "strides": json.loads(strides),
                             "bytes": int(size), "sha256": digest})
    ordered = []
    for index in range(len(requests)):
        row = by_index[index]
        values = records[row["job_id"]]
        if row.get("status") != "ok" or not values:
            raise ValueError(f"case {index} has no successful fingerprinted output")
        if len({value["attempt"] for value in values}) != 1:
            raise ValueError(f"case {index} mixes execution attempts")
        identities = {(value["stage"], value["slot"]) for value in values}
        if len(identities) != len(values):
            raise ValueError(f"case {index} republishes a fingerprint slot")
        if re.search(r"\[stage-fingerprint\] job=" + re.escape(row["job_id"]) + r" .*status=", log):
            raise ValueError(f"case {index} has unsupported fingerprint outputs")
        values.sort(key=lambda value: (int(value["stage"].rsplit("#", 1)[1]), value["slot"]))
        ordered.append(values)
    return requests, ordered


def differences(left, right):
    mismatches = []
    fields = ("op", "slot", "dtype", "shape", "bytes", "sha256")
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        if a is None or b is None or any(a[key] != b[key] for key in fields):
            mismatches.append({"output_index": index, "left": a, "right": b})
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path, nargs="?")
    args = parser.parse_args()
    requests, left = read_run(args.left)
    comparisons = []
    if args.right:
        other_requests, right = read_run(args.right)
        if requests != other_requests:
            raise ValueError("runs submitted different requests")
        pairs = [(index, index, left[index], right[index]) for index in range(len(left))]
    else:
        seen, pairs = {}, []
        for index, request in enumerate(requests):
            identity = json.dumps(request, sort_keys=True)
            previous = seen.setdefault(identity, index)
            if previous != index:
                pairs.append((previous, index, left[previous], left[index]))
        if not pairs:
            raise ValueError("run contains no identical repeated requests")
    for first, second, a, b in pairs:
        changed = differences(a, b)
        comparisons.append({"left_case": first, "right_case": second,
                            "differing_outputs": len(changed), "first_divergence": changed[0] if changed else None})
    passed = all(row["differing_outputs"] == 0 for row in comparisons)
    print(json.dumps({"passed": passed, "comparisons": comparisons}, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
