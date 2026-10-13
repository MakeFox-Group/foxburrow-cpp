#!/usr/bin/env python3
"""Reference cases for tools/ltx_upsampler_check.cpp.

Runs the reference LTX latent upsampler (ComfyUI's
comfy/ldm/lightricks/latent_upsampler.py, built on plain torch.nn layers) on a
few random latents and writes each input with the reference output:

    ltx_upsampler_cases.py <ComfyUI dir> <upsampler.safetensors> <out.safetensors>
"""
import importlib.util
import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

comfy, checkpoint, out_path = sys.argv[1:4]
spec = importlib.util.spec_from_file_location(
    "ltx_upsampler_reference", f"{comfy}/comfy/ldm/lightricks/latent_upsampler.py")
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)

with safe_open(checkpoint, framework="pt", device="cpu") as handle:
    config = json.loads(handle.metadata()["config"])
model = reference.LatentUpsampler.from_config(config, operations=torch.nn)
model.load_state_dict(load_file(checkpoint), strict=True)
model = model.float().eval()

torch.manual_seed(20261013)
cases = {"clip": (3, 6, 10), "one_frame": (1, 5, 7)}
out = {}
with torch.inference_mode():
    for name, (frames, height, width) in cases.items():
        latent = torch.randn(1, 128, frames, height, width)
        out[f"input::{name}"] = latent
        out[f"expect::{name}"] = model(latent).contiguous()
save_file(out, out_path)
print("wrote", out_path, {k: tuple(v.shape) for k, v in out.items() if k.startswith("expect")})
