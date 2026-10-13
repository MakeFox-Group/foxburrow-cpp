#!/usr/bin/env python3
"""Reference cases for tools/h3_upscaler_check.cpp.

Runs the reference H3 clean-latent 2x upscaler (upscaler.py of
ComfyUI-H3-Latent-Upscaler-Mamad8) on a few random video latents and writes
each input with the reference output:

    h3_upscaler_cases.py <reference pack dir> <upscaler.safetensors> <out.safetensors>

The sizes cover a window-aligned grid, one that needs window padding in both
directions (the shifted blocks pad again), and a single latent frame.
"""
import importlib.util
import sys

import torch
from safetensors.torch import load_file, save_file

pack, checkpoint, out_path = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("h3_upscaler_reference", f"{pack}/upscaler.py")
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference   # its dataclasses look their module up while it loads
spec.loader.exec_module(reference)

info = reference.read_checkpoint_info(checkpoint)
model = reference.build_upscaler(load_file(checkpoint), info).float()

torch.manual_seed(20261013)
cases = {"aligned": (5, 16, 24), "padded": (7, 11, 21), "one_frame": (1, 9, 13)}
out = {}
with torch.inference_mode():
    for name, (frames, height, width) in cases.items():
        latent = torch.randn(1, 24, frames, height, width)
        out[f"input::{name}"] = latent
        out[f"expect::{name}"] = model(latent).contiguous()
save_file(out, out_path)
print("wrote", out_path, {k: tuple(v.shape) for k, v in out.items() if k.startswith("expect")})
