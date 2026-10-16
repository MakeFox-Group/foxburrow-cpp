#!/usr/bin/env python3
"""Reference image encodings from transformers' own Gemma 4 vision tower, for
gemma4_vision_check (run with the vLLM venv's Python, which has transformers):

    gemma4_vision_reference.py <model dir> <cuda index> <out dir> <image>...

For each image n, writes to <out dir>:
  n.json          {"image", "height", "width", "patches_high", "patches_wide", "tokens"}
  n.rgb.u8        the decoded RGB as vLLM makes it (PIL decode, EXIF upright,
                  transparency on white), uint8 [H, W, 3]
  n.pixels.f32    the processor's pixel values, real patches only, [P, 768]
  n.ref32.f32     the tower's output in fp32, [tokens, 1152]
  n.ref16.f32     the tower's output in bf16, as float32
  n.layerL.ref32.f32 / .ref16.f32   encoder layer L's output (L in 0, 13, 26), [P, 1152]
The processor is Gemma4ImageProcessor at max_soft_tokens 1120 (owner rule).
"""

import json
import os
import sys

import numpy
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel
from vllm.multimodal.image import convert_image_mode, normalize_image

LAYERS = (0, 13, 26)


def load_tower(model_dir, dtype, device):
    config = AutoConfig.from_pretrained(model_dir).vision_config
    config._attn_implementation = "sdpa"
    model = Gemma4VisionModel(config)
    prefix = "model.vision_tower."
    state = {}
    index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    for shard in sorted(set(index.values())):
        with safe_open(os.path.join(model_dir, shard), "pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = f.get_tensor(k)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    if missing or unexpected:
        raise SystemExit(f"weights: missing {missing}, unexpected {unexpected}")
    return model.to(device=device, dtype=dtype).eval()


def save(path, t):
    t.detach().to("cpu").contiguous().numpy().tofile(path)


def main():
    model_dir, cuda, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    images = sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda", cuda)
    processor = Gemma4ImageProcessor(max_soft_tokens=1120)
    towers = {"ref32": load_tower(model_dir, torch.float32, device), "ref16": load_tower(model_dir, torch.bfloat16, device)}
    for n, path in enumerate(images):
        # As vLLM loads a request's image: upright by its EXIF orientation,
        # transparency composited onto white.
        image = normalize_image(Image.open(path))
        rgb = convert_image_mode(image, "RGB")
        image = rgb
        numpy.asarray(rgb).tofile(f"{out}/{n}.rgb.u8")
        batch = processor(images=[image], return_tensors="pt")
        pixels, positions = batch["pixel_values"], batch["image_position_ids"]
        real = (positions[0] != -1).all(-1)
        save(f"{out}/{n}.pixels.f32", pixels[0][real].float())
        P = int(real.sum())
        xs, ys = positions[0][real][:, 0], positions[0][real][:, 1]
        meta = {"image": path, "height": rgb.height, "width": rgb.width, "patches_high": int(ys.max()) + 1,
                "patches_wide": int(xs.max()) + 1, "tokens": int(batch["num_soft_tokens_per_image"][0]), "patches": P}
        for name, tower in towers.items():
            # Each traced encoder layer's output, taken by a hook on the layer.
            captured = {}
            hooks = [tower.encoder.layers[L].register_forward_hook(
                         lambda module, args, output, L=L: captured.__setitem__(L, output[0] if isinstance(output, tuple) else output))
                     for L in LAYERS]
            with torch.no_grad():
                result = tower(pixel_values=pixels.to(device, tower.dtype), pixel_position_ids=positions.to(device))
            for h in hooks:
                h.remove()
            save(f"{out}/{n}.{name}.f32", result.last_hidden_state.float())
            for L in LAYERS:
                h = captured[L]
                h = h[0] if h.dim() == 3 else h
                save(f"{out}/{n}.layer{L}.{name}.f32", h[real.to(device)].float())
        json.dump(meta, open(f"{out}/{n}.json", "w"))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
