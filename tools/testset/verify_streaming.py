#!/usr/bin/env python3
"""Verify decoded-output parity between two completed real-daemon workload runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image


def verify_sessions(log, stage_ids, family, component):
    pattern = re.compile(r"\[stream-session\] action=(begin|end) job=(\S+) stage=(\S+) "
                         r"attempt=(\d+) cuda=(\d+) lane=(\S+) owner=(\d+) tenant=(\S+)")
    active, used, witnessed = {}, set(), set()
    peak = 0
    def relevant(tenant):
        if family == "anima":
            return (".anima_vae:" if component == "vae" else ".anima_dit:") in tenant
        if component == "vae":
            return ".standalone:streamed:" in tenant or ".embedded:streamed:" in tenant
        if component == "text":
            return ".clip_l:streamed:" in tenant or ".clip_g:streamed:" in tenant
        return ".unet:streamed:" in tenant
    for match in pattern.finditer(log):
        action, job, stage, attempt, card, lane, owner, tenant = match.groups()
        identity = (job, stage, attempt, card, lane, tenant)
        if action == "begin":
            if owner in used or owner in active:
                raise ValueError(f"stream ring owner {owner} was reused")
            if not lane.isdecimal() or not tenant.endswith(":lane=" + lane):
                raise ValueError(f"stream session {owner} has no private lane identity")
            if any(row[3] == card and row[5] == tenant for row in active.values()):
                raise ValueError(f"mutable stream shell {tenant} overlaps on card {card}")
            used.add(owner)
            active[owner] = identity
            if stage in stage_ids and relevant(tenant):
                expected_job, expected_card = stage_ids[stage]
                if job != expected_job or card != expected_card:
                    raise ValueError(f"stream session {owner} differs from its committed stage")
                witnessed.add(stage)
                peak = max(peak, len({row[4] for row in active.values()
                    if row[3] == card and row[1] in stage_ids and relevant(row[5])}))
        elif active.pop(owner, None) != identity:
            raise ValueError(f"stream session {owner} has no matching lifetime")
    if active:
        raise ValueError("stream sessions remained live at workload completion")
    if witnessed != set(stage_ids):
        raise ValueError(f"streamed stages lack private session proof: {sorted(set(stage_ids) - witnessed)}")
    return peak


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
    geometry = []
    streamed_stages = {}
    for index, request in enumerate(selected):
        row = by_index[index]
        if row.get("status") != "ok" or row.get("case") != request.get("_case"):
            raise ValueError(f"{representation} case {index} did not return its expected result")
        if component == "vae":
            operation = (r"sdxl_vae_(?:encode|decode)(?:_\w+)?" if family == "sdxl" else
                         r"anima_(?:vae_decode|hires_encode|enhance_encode|inpaint_encode" +
                         (r"|init_latent)" if request.get("kind") == "img2img" else r")"))
        elif component == "text":
            operation = r"sdxl_text_encode"
        else:
            operation = r"anima_dit_sample" if family == "anima" else r"sdxl_denoise_(?:base|hires)"
        pattern = re.compile(r"\[stage-plan\] job=" + re.escape(row["job_id"]) +
                             r" stage=\S+ op=" + operation +
                             r" cuda=\d+ representation=\S+ .*? streamed=(true|false)\b")
        modes = pattern.findall(log)
        wanted = "true" if representation == "streamed" else "false"
        if not modes or any(mode != wanted for mode in modes):
            raise ValueError(f"{representation} case {index} has no matching execution representation proof")
        if representation == "streamed":
            stages = re.compile(r"\[stage-plan\] job=" + re.escape(row["job_id"]) +
                r" stage=(\S+) op=" + operation + r" cuda=(\d+) representation=\S+ .*? streamed=true\b")
            for stage, card in stages.findall(log):
                streamed_stages[stage] = (row["job_id"], card)
        if component == "vae":
            detail = re.compile(r"\[stage-plan\] job=" + re.escape(row["job_id"]) +
                r" stage=\S+ op=(" + operation + r") cuda=\d+ "
                r"representation=\S+ tile=(\d+)x(\d+)x(\d+) batch=(\d+)")
            plans = detail.findall(log)
            needs_encode = request.get("kind") == "img2img" or bool(request.get("init_image")) or (
                float(request.get("hires_upscale", 1)) > 1.001 and
                request.get("hires_upscaler", "") not in ("", "latent"))
            if needs_encode and not any("encode" in plan[0] or plan[0] == "anima_init_latent" for plan in plans):
                raise ValueError(f"{representation} case {index} has no required VAE encode proof")
            if not any("decode" in plan[0] for plan in plans):
                raise ValueError(f"{representation} case {index} has no VAE decode proof")
            explicit_tile = int(request.get("tile_size", 0))
            if explicit_tile and any(int(plan[1]) != explicit_tile or int(plan[2]) != explicit_tile
                                     for plan in plans):
                raise ValueError(f"{representation} case {index} changed explicit VAE tile geometry")
            if any(int(plan[4]) != 1 for plan in plans):
                raise ValueError(f"{representation} case {index} changed fixed VAE tile batch")
            geometry.append(sorted(plans))
        artifact = Path(row["artifact"])
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != row.get("sha256"):
            raise ValueError(f"{representation} case {index} artifact changed after receipt")
        with Image.open(artifact) as image:
            image.load()
            pixels.append((image.size, image.mode, image.tobytes()))
    peak = verify_sessions(log, streamed_stages, family, component) if representation == "streamed" else 0
    return selected, pixels, geometry, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resident", type=Path)
    parser.add_argument("streamed", type=Path)
    parser.add_argument("--family", choices=("anima", "sdxl"), required=True)
    parser.add_argument("--component", choices=("denoise", "text", "vae"), default="denoise")
    args = parser.parse_args()
    if args.component == "text" and args.family != "sdxl":
        parser.error("text component comparison currently covers SDXL only")
    resident_jobs, resident, resident_geometry, _ = read_run(args.resident, "resident", args.family, args.component)
    streamed_jobs, streamed, streamed_geometry, peak = read_run(args.streamed, "streamed", args.family, args.component)
    manifest = json.loads((args.streamed / "manifest.json").read_text())
    minimum = int(manifest["config"].get("min_stream_concurrency", 1))
    if minimum < 1:
        raise ValueError("min_stream_concurrency must be positive")
    if peak < minimum:
        raise ValueError(f"observed {peak} concurrent private sessions; required {minimum}")
    if resident_jobs != streamed_jobs:
        raise ValueError("resident and streamed runs submitted different requests")
    if resident_geometry != streamed_geometry:
        raise ValueError("resident and streamed VAE executions used different stage/tile geometry")
    mismatches = [index for index, pair in enumerate(zip(resident, streamed)) if pair[0] != pair[1]]
    if mismatches:
        raise ValueError(f"decoded output differs for case indexes {mismatches}")
    print(json.dumps({"passed": True, "images_compared": len(resident), "peak_private_stream_sessions": peak,
                      "comparison": "exact decoded pixels", "resident": str(args.resident),
                      "streamed": str(args.streamed)}, indent=2))


if __name__ == "__main__":
    main()
