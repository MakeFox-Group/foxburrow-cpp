#!/usr/bin/env python3
"""Verify decoded-output parity between two completed real-daemon workload runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image


def read_run(directory, representation, family, component):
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
        operation = (r"sdxl_vae_(?:encode|decode)(?:_\w+)?" if component == "vae" else
                     r"sdxl_text_encode" if component == "text" else
                     (r"anima_dit_sample" if family == "anima" else r"sdxl_denoise_(?:base|hires)"))
        pattern = re.compile(r"\[stage-plan\] job=" + re.escape(row["job_id"]) +
                             r" stage=\S+ op=" + operation +
                             r" cuda=\d+ representation=\S+ .*? streamed=(true|false)\b")
        modes = pattern.findall(log)
        wanted = "true" if representation == "streamed" else "false"
        if not modes or any(mode != wanted for mode in modes):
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
    parser.add_argument("--family", choices=("anima", "sdxl"), required=True)
    parser.add_argument("--component", choices=("denoise", "text", "vae"), default="denoise")
    args = parser.parse_args()
    if args.component in ("text", "vae") and args.family != "sdxl":
        parser.error("text/VAE component comparison currently covers SDXL only")
    resident_jobs, resident = read_run(args.resident, "resident", args.family, args.component)
    streamed_jobs, streamed = read_run(args.streamed, "streamed", args.family, args.component)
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
