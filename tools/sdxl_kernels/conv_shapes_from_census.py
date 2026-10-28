#!/usr/bin/env python3
"""The FP8 convolution census's shapes from the prod job census: SDXL's ResBlock 3x3
convolutions at every image size that carries real work.

  conv_shapes_from_census.py <census.tsv> <plain out> <residual out> [sizes per kind]

census.tsv is the prod shape census (type, -, hires, model, w, h, hires w, hires h, jobs,
steps, hires steps, seconds). Sizes are weighted by steps * pixels; the heaviest `sizes per
kind` (default 40) base sizes and as many hires sizes are kept. Output lines are
fp8_conv_bench's "batch h w cin cout ks stride" (batch 2: the CFG pair).

The ResBlocks' convolutions per level (latent, /2, /4): in_layers.2 maps the block's input
channels (the up path's concatenations included) to its width, out_layers.3 maps the width
to itself and takes the skip in its residual epilogue."""
import collections
import sys

census, plain_out, residual_out = sys.argv[1:4]
per_kind = int(sys.argv[4]) if len(sys.argv) > 4 else 40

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
