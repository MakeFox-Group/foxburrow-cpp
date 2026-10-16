#!/usr/bin/env python3
"""Writes a Gemma 4 checkpoint's vision tower as the file an EMBED burrow loads
(LLM_DESIGN §6.1): <embedders dir>/<name>/model.safetensors.

    extract_vision_tower.py <checkpoint dir> <out file>

The tensors keep their names under `model.vision_tower.`, stripped of that
prefix, in bf16: the same names and bytes the LLM card digests for its encoder
identity, so encodings made from this file are accepted by that card. The
projector (`model.embed_vision.*`) stays with the LLM.
"""

import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "model.vision_tower."


def main():
    checkpoint, out = sys.argv[1], sys.argv[2]
    index = json.load(open(os.path.join(checkpoint, "model.safetensors.index.json")))["weight_map"]
    tensors = {}
    for shard in sorted(set(index.values())):
        with safe_open(os.path.join(checkpoint, shard), "pt") as f:
            for name in f.keys():
                if name.startswith(PREFIX):
                    tensors[name[len(PREFIX):]] = f.get_tensor(name).to(torch.bfloat16).contiguous()
    if not tensors:
        raise SystemExit(f"no {PREFIX}* tensors in {checkpoint}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_file(tensors, out + ".partial", metadata={"source": os.path.basename(os.path.normpath(checkpoint))})
    os.replace(out + ".partial", out)
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    print(f"{len(tensors)} tensors, {total / 2**20:.1f} MiB -> {out}")


if __name__ == "__main__":
    main()
