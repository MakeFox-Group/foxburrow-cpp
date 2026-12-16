#!/usr/bin/env python3
"""Builds fb_plan_paths.jsonl: one job for every job shape prod ran (prod_shapes_2026-12-16.tsv: the
last 150k finished queue rows, counted by family and shape; no prompts, no users), so that the
daemon's [plan-structure] lines show how many code paths each op's plan takes across real shapes.

Steps are low on purpose: a plan reads the step count only as its forward count.
Run: python3 make_set.py   (writes ../fb_plan_paths.jsonl)"""
import collections, json, pathlib

HERE = pathlib.Path(__file__).parent
MODELS = {"sdxl": "xavier_v10", "anima": "homosimileAnima_v10", "moss": "mossImage_sft",
          "h3": "minimax_h3_fl2va_pruned_nvfp4", "ltx": "sulphur-2-ltx-2.3-distill-nvfp4"}
FAMILY = {"Illustrious": "sdxl", "NoobAI": "sdxl", "Pony": "sdxl", "SDXL Lightning": "sdxl",
          "Anima": "anima", "MOSS Image": "moss", "H3": "h3", "LTX": "ltx"}
# Prompt lengths spread over what prod sends (the H3 DiT's text rows are part of its sequence).
WORDS = "a red fox walking through tall grass at dusk, soft wind, warm light, slow camera move, ".split()
PROMPTS = [" ".join((WORDS * 80)[:n]) for n in (12, 60, 160, 320, 520)]
VIDEO_TOP = 60        # the most common (size, frames) shapes per video family, by prod job count
HIRES_TOP = {"sdxl": 40, "anima": 11, "moss": 15}

dims, hires, video = (collections.defaultdict(collections.Counter) for _ in range(3))
for line in (HERE / "prod_shapes_2026-12-16.tsv").read_text().splitlines():
    part = line.split("\t")
    family = FAMILY.get(part[1]) if len(part) > 1 else None
    if not family: continue
    if part[0] == "DIM": dims[family][(int(part[2]), int(part[3]))] += int(part[4])
    if part[0] == "HIRES": hires[family][(int(part[2]), int(part[3]))] += int(part[5])
    if part[0] == "VID": video[family][(int(part[2]), int(part[3]), int(part[4]))] += int(part[6])

jobs, seed = [], 700000
def add(**job):
    global seed
    seed += 1
    jobs.append({"kind": "generate", "seed": seed, "sampler": "Euler A", **job})

for family in ("sdxl", "anima", "moss"):
    for (width, height), _ in dims[family].most_common():
        add(model=MODELS[family], width=width, height=height, steps=4, cfg=4.0, prompt=PROMPTS[len(jobs) % 2])
    kept = 0
    for (width, height), _ in hires[family].most_common():
        if kept == HIRES_TOP[family]: break
        if width % 16 or height % 16: continue      # (the base picture is half the output, and a multiple of 8)
        kept += 1
        add(model=MODELS[family], width=width // 2, height=height // 2, steps=4, cfg=4.0,
            prompt=PROMPTS[0], hires_upscale=2.0, hires_denoise=0.5, hires_upscaler="RealESRGAN_x2plus",
            _output_width=width, _output_height=height)
for family in ("h3", "ltx"):
    shapes = [shape for shape, _ in video[family].most_common(VIDEO_TOP)]
    seen = {(w, h) for w, h, _ in shapes}
    # every other size prod ran, once, at the shortest length
    shapes += [(w, h, 121) for (w, h, _), _ in video[family].most_common() if (w, h) not in seen and not seen.add((w, h))]
    for width, height, frames in shapes:
        add(model=MODELS[family], width=width, height=height, frames=frames, fps=24, steps=2, cfg=1.0,
            prompt=PROMPTS[len(jobs) % len(PROMPTS)])

(HERE.parent / "fb_plan_paths.jsonl").write_text("".join(json.dumps(job, sort_keys=True) + "\n" for job in jobs))
count = collections.Counter((job["model"], "hires" if "hires_upscale" in job else "frames" in job and "video" or "base") for job in jobs)
for key, n in sorted(count.items()): print(n, *key)
print(len(jobs), "jobs")
