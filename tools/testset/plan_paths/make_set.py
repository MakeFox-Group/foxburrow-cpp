#!/usr/bin/env python3
"""Builds fb_plan_paths.jsonl, the job set of the plan-paths test. It is SHORT on purpose (owner:
a few minutes): not every prod shape, but the shapes and settings likely to change WHAT CODE a
plan's trace runs, on every architecture and weight format the development burrow holds.
With [scheduler] plan_trace_dir set, every plan build writes its whole trace; analyse.py reads them.

  * images: a ladder from the smallest prod size to the largest, both orientations, a size that
    is not a multiple of 64, and hires; each weight format of each family;
  * video: three sizes at the shortest length, the commonest size at 5/10/20 s, the largest prod shape;
  * what changes which code runs: prompt length (chunks; H3's text rows), a negative prompt, BREAK,
    AND, a LoRA, the cache interval, img2img, image-to-video, CFG 1;
  * upscalers, tagger, background remover, embedder at four input sizes.

Steps are 1-2: a plan reads the step count only as its forward count (one case checks that).
Run: python3 make_set.py   (writes ../fb_plan_paths.jsonl)"""
import collections, json, pathlib

HERE = pathlib.Path(__file__).parent
WORDS = "a red fox walking through tall grass at dusk, soft wind, warm light, slow camera move, ".split()
def words(n): return " ".join((WORDS * 80)[:n])
SHORT, MEDIUM, LONG = words(12), words(160), words(520)
IMAGE_LADDER = [(512, 512), (640, 768), (1024, 1024), (832, 1216), (1216, 832), (1000, 1304), (1536, 1024), (2048, 2048)]
IMAGES = {   # family: (the model run on the whole ladder, the other weight formats / architectures run on three sizes)
    "sdxl":   ("xavier_v10", ["willysNoobRealism_vPredV20", "prefectPonyXL_v60", "novaFurryXL_V160"]),
    "anima":  ("homosimileAnima_v10", ["nova3DCGAM_v3029B", "novaFurryAM_v4029B"]),
    "moss":   ("mossImage_sft", ["mossImage_sft8step", "kromoss"]),
    "zimage": ("z_image_turbo_bf16", ["z-image-turbo-fp8-e4m3fn", "z_Image_Turbo_MXFP8"]),
}
VIDEO = {
    "h3":  ("minimax_h3_fl2va_pruned_nvfp4", ["minimax_h3_fl2va_pruned_w4a8_mixed", "minimax_h3_ref2va_pruned_w4a8_mixed",
                                              "tenErosMax_v10"]),
    "ltx": ("sulphur-2-ltx-2.3-distill-nvfp4", ["sulphur-2-ltx-2.3-distill-fp8", "sulphur_dev_nvfp4"]),
}
VIDEO_SIZES = [(416, 512), (536, 536), (704, 416)]           # small prod sizes, three aspects
VIDEO_LENGTHS = [121, 241, 481]
VIDEO_LARGEST = {"h3": (1024, 1024, 121), "ltx": (872, 1048, 481)}
INPUTS = [(512, 512), (768, 512), (1024, 1536), (2048, 2048)]

jobs, seed = [], 700000
def add(case, kind="generate", **job):
    global seed
    seed += 1
    if kind in ("generate", "img2img"): job = {"seed": seed, "sampler": "Euler A", **job}
    jobs.append({"kind": kind, "_case": case, **job})

for family, (full, others) in IMAGES.items():
    base = dict(steps=2, cfg=1.0 if family == "zimage" else 4.0)
    for width, height in IMAGE_LADDER:
        add("ladder", model=full, width=width, height=height, prompt=SHORT, **base)
    for model in others:
        for width, height in (IMAGE_LADDER[1], IMAGE_LADDER[2], IMAGE_LADDER[6]):
            add("format", model=model, width=width, height=height, prompt=SHORT, **base)
    if family == "zimage": continue
    for width, height in ((640, 768), (1024, 1024)):
        add("hires", model=full, width=width, height=height, prompt=SHORT, hires_upscale=2.0, hires_denoise=0.5,
            hires_upscaler="RealESRGAN_x2plus", _output_width=width * 2, _output_height=height * 2, **base)
    width, height = IMAGE_LADDER[1]
    case = dict(model=full, width=width, height=height, **base)
    add("prompt-medium", prompt=MEDIUM, **case)
    add("prompt-long", prompt=LONG, **case)
    add("negative", prompt=SHORT, negative="blurry, low quality, artifacts", **case)
    add("negative-long", prompt=SHORT, negative=MEDIUM, **case)
    add("break", prompt="a fox in studio light BREAK intricate fur, forest background BREAK soft rim light",
        negative="blurry BREAK distorted", **case)
    add("and", prompt="a fennec fox AND a sunlit forest", **case)
    add("cfg-1", prompt=SHORT, **{**case, "cfg": 1.0})
    add("steps-12", prompt=SHORT, **{**case, "steps": 12})
    add("img2img", "img2img", prompt=SHORT, denoising_strength=0.5, **{**case, "steps": 4})
    add("img2img-other-input", "img2img", prompt=SHORT, denoising_strength=0.5, _input_width=1024, _input_height=1536,
        **{**case, "steps": 4})
    if family == "sdxl":
        add("cache-interval", prompt=SHORT, cache_interval=3, **{**case, "steps": 8})
        add("lora", prompt=SHORT + " <lora:papercut_sdxl:0.5>", **{**case, "model": "novaFurryXL_V160"})
    if family == "anima":
        add("lora", prompt=SHORT + " <lora:Birisoba__ANIMA__epoch_20:0.5>", **case)

for family, (full, others) in VIDEO.items():
    base = dict(fps=24, steps=2, cfg=1.0)
    for width, height in VIDEO_SIZES:
        add("size", model=full, width=width, height=height, frames=121, prompt=SHORT, **base)
    for frames in VIDEO_LENGTHS[1:]:
        add("length", model=full, width=VIDEO_SIZES[1][0], height=VIDEO_SIZES[1][1], frames=frames, prompt=SHORT, **base)
    width, height, frames = VIDEO_LARGEST[family]
    add("largest", model=full, width=width, height=height, frames=frames, prompt=SHORT, **base)
    case = dict(model=full, width=VIDEO_SIZES[0][0], height=VIDEO_SIZES[0][1], frames=121, **base)
    add("prompt-medium", prompt=MEDIUM, **case)
    add("prompt-long", prompt=LONG, **case)
    add("steps-8", prompt=SHORT, **{**case, "steps": 8})
    add("image-to-video", "img2img", prompt=SHORT, denoising_strength=0.5, **case)
    for model in others:
        dev = "dev" in model
        add("format", model=model, width=VIDEO_SIZES[0][0], height=VIDEO_SIZES[0][1], frames=121, prompt=SHORT,
            **{**base, **({"cfg": 3.0, "negative": "blurry, low quality"} if dev else {})})

for width, height in INPUTS:
    add("upscale", "upscale", upscaler="RealESRGAN_x2plus", _input_width=width, _input_height=height)
    if width * height <= 1024 * 1536:
        add("upscale", "upscale", upscaler="RealESRGAN_x4plus", _input_width=width, _input_height=height)
    add("bgremove", "bgremove", model="RMBG-2.0", _input_width=width, _input_height=height)
    add("tag", "tag", model="JTP-3", _input_width=width, _input_height=height, threshold=0, top_k=50)
    add("embed", "embed", _input_width=width, _input_height=height)

# The answers that decide the design come first (owner: print them as soon as possible, so a run can
# stop the moment the design is the wrong direction): the shape ladders of the busiest families, with
# the settings that must NOT change a plan's code, then everything else. Each pool runs in this order.
FIRST = {("xavier_v10", "ladder"), ("xavier_v10", "steps-12"), ("xavier_v10", "cfg-1"), ("xavier_v10", "prompt-long"),
         ("minimax_h3_fl2va_pruned_nvfp4", "size"), ("minimax_h3_fl2va_pruned_nvfp4", "length"),
         ("minimax_h3_fl2va_pruned_nvfp4", "prompt-long"), ("minimax_h3_fl2va_pruned_nvfp4", "steps-8")}
SECOND = {"ladder", "size", "length"}
def priority(job):
    key = (job.get("model"), job["_case"])
    return 0 if key in FIRST else 1 if job["_case"] in SECOND else 2
jobs.sort(key=priority)
(HERE.parent / "fb_plan_paths.jsonl").write_text("".join(json.dumps(job, sort_keys=True) + "\n" for job in jobs))
print(len(jobs), "jobs:", dict(collections.Counter("video" if "frames" in job else job["kind"] for job in jobs)),
      len({job.get("model") or job.get("upscaler") or job["kind"] for job in jobs}), "models")
