#!/usr/bin/env python3
"""Compare actual resident-GPU outputs with full and bounded host sources."""
import argparse
import json
from pathlib import Path

from verify_streaming import read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("bounded", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.bounded / "manifest.json").read_text())
    for setting in ("assert_host_capacity", "assert_host_block_sources"):
        if str(manifest["config"].get(setting, "")).lower() not in ("true", "yes", "1", "on"):
            raise ValueError("bounded run omitted required assertion: " + setting)
    full_jobs, full_pixels, _, _ = read_run(args.full, "resident", "sdxl", "denoise")
    bounded_jobs, bounded_pixels, _, _ = read_run(args.bounded, "resident", "sdxl", "denoise")
    if full_jobs != bounded_jobs:
        raise ValueError("full and bounded host runs submitted different requests")
    mismatches = [index for index, pair in enumerate(zip(full_pixels, bounded_pixels)) if pair[0] != pair[1]]
    if mismatches:
        raise ValueError(f"decoded output differs for case indexes {mismatches}")
    print(json.dumps({"passed": True, "images_compared": len(full_pixels),
        "comparison": "exact decoded pixels; resident GPU execution in both runs",
        "full": str(args.full), "bounded": str(args.bounded)}, indent=2))


if __name__ == "__main__":
    main()
