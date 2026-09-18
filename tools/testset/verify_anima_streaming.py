#!/usr/bin/env python3
"""Verify decoded-output parity between two completed real-daemon workload runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image


def read_run(directory, representation):
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("passed") is not True:
        raise ValueError(f"{representation} workload did not pass all daemon assertions")
    selected = [json.loads(line) for line in (directory / "selected_jobs.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (directory / "jobs.jsonl").read_text().splitlines()]
    if len(rows) != len(selected) or len(rows) != summary.get("expected"):
        raise ValueError(f"{representation} workload results are incomplete")
    by_index = {row["index"]: row for row in rows}
    if len(by_index) != len(rows) or set(by_index) != set(range(len(selected))):
        raise ValueError(f"{representation} workload indexes are duplicated or missing")
    log = (directory / "daemon.log").read_text()
    pixels = []
    for index, request in enumerate(selected):
        row = by_index[index]
        if row.get("status") != "ok" or row.get("case") != request.get("_case"):
            raise ValueError(f"{representation} case {index} did not return its expected result")
        pattern = re.compile(r"\[anima-dit-plan\] job=" + re.escape(row["job_id"]) +
                             r" representation=(resident|streamed) depth=(\d+) cuda=(\d+)")
        modes = pattern.findall(log)
        if not modes or any(mode != representation or (int(depth) > 0) != (mode == "streamed")
                            for mode, depth, device in modes):
            raise ValueError(f"{representation} case {index} has no matching execution representation proof")
        artifact = Path(row["artifact"])
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != row.get("sha256"):
            raise ValueError(f"{representation} case {index} artifact changed after receipt")
        with Image.open(artifact) as image:
            image.load()
            pixels.append((image.size, image.mode, image.tobytes()))
    return selected, pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resident", type=Path)
    parser.add_argument("streamed", type=Path)
    args = parser.parse_args()
    resident_jobs, resident = read_run(args.resident, "resident")
    streamed_jobs, streamed = read_run(args.streamed, "streamed")
    if resident_jobs != streamed_jobs:
        raise ValueError("resident and streamed runs submitted different requests")
    mismatches = [index for index, pair in enumerate(zip(resident, streamed)) if pair[0] != pair[1]]
    if mismatches:
        raise ValueError(f"decoded output differs for case indexes {mismatches}")
    print(json.dumps({"passed": True, "images_compared": len(resident),
                      "comparison": "exact decoded pixels", "resident": str(args.resident),
                      "streamed": str(args.streamed)}, indent=2))


if __name__ == "__main__":
    main()
