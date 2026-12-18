#!/usr/bin/env python3
"""Builds the two passes of the settle test (design-unified-plan-system-2026-12-16.md, P3): does the plan
system stop tracing on prod-shaped work? Pass A and pass B are independent draws from prod's own shape and
step distributions (prod_shapes_2026-12-16.tsv: sizes, steps, hires sizes and video sizes and lengths per
family, weighted by their job counts). Pass A fills the template store; pass B, run after it, is held-out
work from the same distribution, so its full traces per op (and their reasons) and its template share say
how far coverage has settled, and any discard is a defect (items 3, 4, 5, 8, 9, 11, 12).

Families glucose serves: SDXL (Illustrious and NoobAI, with hires), MOSS, Anima, H3 (every prod length
class, 121/241/361/481 frames, one each) and LTX. Steps are prod's (a plan reads them as its loop counts:
item 9). Video sizes are prod's, capped at 832x832 (a few minutes a pass on two lanes).

Pass C, a third independent draw, shows the trend past B. Run: python3 make_settle_set.py   (writes
../fb_settle_a.jsonl, ../fb_settle_b.jsonl and ../fb_settle_c.jsonl)"""
import collections, json, pathlib, random

HERE = pathlib.Path(__file__).parent
PROMPT = "a red fox walking through tall grass at dusk, soft wind, warm light, slow camera move"
MODELS = {"Illustrious": "xavier_v10", "NoobAI": "willysNoobRealism_vPredV20", "MOSS Image": "mossImage_sft",
          "Anima": "homosimileAnima_v10", "H3": "tenErosMaxCompact_v10", "LTX": "sulphur-2-ltx-2.3-distill-nvfp4"}
SAMPLERS = ["Euler A"] * 6 + ["DPM++ 2M"] * 3 + ["Euler"]   # round 37's prod mix
COUNTS = {"Illustrious": (26, 9), "NoobAI": (10, 3), "MOSS Image": (6, 0), "Anima": (6, 0)}   # (base, hires)
VIDEO_CAP = 832 * 832
VIDEO_FLOOR = 256   # the owner's smallest video side since 12-16 (config.hpp nvenc_min_*; makefoxsrv refuses it too)

rows = collections.defaultdict(list)   # (kind, family) -> [(fields, weight)]
for line in (HERE / "prod_shapes_2026-12-16.tsv").read_text().splitlines():
    f = line.split("\t")
    if f[0] in ("DIM", "STEP", "HIRES", "VID"):
        rows[f[0], f[1]].append(([int(x) for x in f[2:-1]], int(f[-1])))

def draw(rng, kind, family, keep=lambda v: True):
    pool = [(v, w) for v, w in rows[kind, family] if keep(v)]
    return rng.choices([v for v, _ in pool], [w for _, w in pool])[0]

def make(pass_name, seed):
    rng, jobs = random.Random(seed), []
    def add(case, **job):
        jobs.append({"_case": f"{pass_name}{len(jobs):02d}_{case}", "kind": "generate", "prompt": PROMPT,
                     "seed": seed * 1000 + len(jobs), **job})
    for family, (base, hires) in COUNTS.items():
        for i in range(base + hires):
            steps = draw(rng, "STEP", family)[0]
            job = dict(model=MODELS[family], cfg=5.0, sampler=rng.choice(SAMPLERS), steps=steps)
            if i < base:
                width, height = draw(rng, "DIM", family)
                add(f"{family.split()[0].lower()}_{width}x{height}_{steps}", width=width, height=height, **job)
            else:   # prod's hires output sizes, made from a base of half the side (2x, prod's commonest); the
                    # output is on the engine's 64 grid (pipeline.cpp hires_ratio_size)
                out_w, out_h, hires_steps = draw(rng, "HIRES", family, lambda v: v[0] >= 1024 and v[1] >= 1024)
                width, height = out_w // 2 // 8 * 8, out_h // 2 // 8 * 8
                add(f"{family.split()[0].lower()}_hires_{out_w}x{out_h}_{steps}", width=width, height=height,
                    hires_upscale=2.0, hires_steps=hires_steps, hires_denoise=0.4, hires_upscaler="RealESRGAN_x2plus",
                    _output_width=round(width * 2 / 64) * 64, _output_height=round(height * 2 / 64) * 64, **job)
    for frames in (121, 241, 361, 481):   # every H3 length class (361: never traced before)
        width, height, _, fps = draw(rng, "VID", "H3", lambda v: v[2] == frames and v[0] * v[1] <= VIDEO_CAP
                                          and min(v[0], v[1]) >= VIDEO_FLOOR)
        add(f"h3_{width}x{height}x{frames}", model=MODELS["H3"], width=width, height=height, frames=frames, fps=fps,
            steps=8, cfg=1.0, sampler="LCM")
    for _ in range(2):
        width, height, frames, fps = draw(rng, "VID", "LTX", lambda v: v[0] * v[1] <= VIDEO_CAP and min(v[0], v[1]) >= VIDEO_FLOOR)
        add(f"ltx_{width}x{height}x{frames}", model=MODELS["LTX"], width=width, height=height, frames=frames,
            fps=fps, steps=8, cfg=1.0, sampler="Euler A")
    rng.shuffle(jobs)
    return jobs

for name, seed in (("a", 46001), ("b", 46002), ("c", 46003)):
    path = HERE.parent / f"fb_settle_{name}.jsonl"
    path.write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in make(name, seed)))
    print(path, sum(1 for _ in path.open()))
