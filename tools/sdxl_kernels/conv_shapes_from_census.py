#!/usr/bin/env python3
"""The FP8 convolution census's shapes from the prod job census: SDXL's ResBlock 3x3
convolutions at every image size that carries real work.

  conv_shapes_from_census.py <census.tsv> <plain out> <residual out> [sizes per kind]
                             [--resample <down out> <up out>]

census.tsv is the prod shape census (type, -, hires, model, w, h, hires w, hires h, jobs,
steps, hires steps, seconds). Sizes are weighted by steps * pixels; the heaviest `sizes per
kind` (default 40) base sizes and as many hires sizes are kept. Output lines are
fp8_conv_bench's "batch h w cin cout ks stride" (batch 2: the CFG pair).

The ResBlocks' convolutions per level (latent, /2, /4): in_layers.2 maps the block's input
channels (the up path's concatenations included) to its width, out_layers.3 maps the width
to itself and takes the skip in its residual epilogue.

With --resample, also the up/down-sampling convolutions at the same sizes: the Downsamples'
3x3 stride-2 (input_blocks.3.0.op, 320 at the latent; input_blocks.6.0.op, 640 at /2) as
plain-census lines, and the Upsamples' 3x3 on the nearest-upsampled grid (output_blocks.2.2,
1280 from /4 to /2's size; output_blocks.5.2, 640 from /2 to the latent's) as
fp8_conv_bench's up-mode lines "batch h w cin cout ks stride uh uw" (h w the source)."""
import collections
import sys

args = sys.argv[1:]
resample = None
if "--resample" in args:
    at = args.index("--resample")
    resample = args[at + 1:at + 3]
    if len(resample) != 2:
        sys.exit("--resample takes two output files: down, up")
    args = args[:at] + args[at + 3:]
census, plain_out, residual_out = args[:3]
per_kind = int(args[3]) if len(args) > 3 else 40

base, hires = collections.Counter(), collections.Counter()
for line in open(census):
    f = line.rstrip("\n").split("\t")
    if len(f) < 11:
        continue
    w, h, hw, hh, steps, hsteps = int(f[4]), int(f[5]), int(f[6]), int(f[7]), int(f[9]), int(f[10])
    base[(w, h)] += steps * w * h
    if hw:
        hires[(hw, hh)] += hsteps * hw * hh
sizes = [s for s, _ in base.most_common(per_kind)] + [s for s, _ in hires.most_common(per_kind)]


def levels(w, h):
    lw, lh = w // 8, h // 8
    out = [(lh, lw)]
    for _ in range(2):   # 3x3 stride-2 pad-1 downsample: ceil(x / 2)
        lh, lw = (lh + 1) // 2, (lw + 1) // 2
        out.append((lh, lw))
    return out


conv1 = {0: [(320, 320), (960, 320), (640, 320)],
         1: [(320, 640), (640, 640), (1920, 640), (1280, 640), (960, 640)],
         2: [(640, 1280), (1280, 1280), (2560, 1280), (1920, 1280)]}
conv2 = {0: [(320, 320)], 1: [(640, 640)], 2: [(1280, 1280)]}
plain, residual = [], []
seen = set()
for w, h in sizes:
    for level, (lh, lw) in enumerate(levels(w, h)):
        for table, geoms in ((plain, conv1), (residual, conv2)):
            for cin, cout in geoms[level]:
                line = f"2 {lh} {lw} {cin} {cout} 3 1"
                if (id(table), line) not in seen:
                    seen.add((id(table), line))
                    table.append(line)
open(plain_out, "w").write("\n".join(plain) + "\n")
open(residual_out, "w").write("\n".join(residual) + "\n")
print(f"{len(sizes)} sizes: {len(plain)} plain shapes, {len(residual)} residual shapes")
if resample:
    down, up = [], []
    for w, h in sizes:
        lv = levels(w, h)
        # (The Downsample takes level L's grid to level L+1's; the Upsample takes level L+1's
        # back up to level L's own size -- the skip it meets -- not twice L+1's.)
        for level, channels in ((0, 320), (1, 640)):
            (lh, lw) = lv[level]
            line = f"2 {lh} {lw} {channels} {channels} 3 2"
            if line not in down:
                down.append(line)
        for level, channels in ((1, 1280), (0, 640)):
            (th, tw), (sh, sw) = lv[level], lv[level + 1]
            line = f"2 {sh} {sw} {channels} {channels} 3 1 {th} {tw}"
            if line not in up:
                up.append(line)
    open(resample[0], "w").write("\n".join(down) + "\n")
    open(resample[1], "w").write("\n".join(up) + "\n")
    print(f"resampling: {len(down)} downsample shapes, {len(up)} upsample shapes")
