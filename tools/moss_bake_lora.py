#!/usr/bin/env python3
"""Bake a LoRA into a MOSS-Image DiT, offline, and quantize the result to ConvRot W8A8 once.

    moss_bake_lora.py BASE_BF16 LORA OUT_INT8 --quantizer quantize_convrot.py [--strength 1.0] [--steps 8]
                      [--compare PUBLISHED_INT8]

BASE_BF16   the bf16 ComfyUI single file (fused layers.N.proj.qkv), e.g. lodestones' kromoss_bf16_*.safetensors
            or moss_image_sft_bf16.safetensors.
LORA        a kohya LoRA on the DiT: diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}
            .lora_down.weight / .lora_up.weight / .alpha (the Kromoss 8-step DMD2 LoRA is one).
OUT_INT8    the baked file in the published ConvRot layout ([N, K] int8); run tools/moss_int8_layout on it
            before the engine reads it.
--quantizer lodestones' quantize_convrot.py (huggingface.co/lodestones/Kromoss): its quantize() and blob()
            are used as they are, so the file is the format the published int8 files are.

Each block linear is merged in fp32 (W + strength * alpha/rank * up @ down, q/k/v into their rows of the
fused qkv) and quantized once from that; nothing passes through int8 twice. With --steps the file's
__metadata__ carries foxburrow_moss_steps: the engine then runs it as a distilled model (that many
steps, CFG 1 and Euler in every pass, img2img/hires/enhance included). --compare quantizes BASE_BF16 *without* the LoRA first and checks it
against a published int8 file, which proves the pipeline reproduces the published quantization.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK = re.compile(r"^layers\.(\d+)\.proj\.(qkv|o|ffn_up_gate|ffn_down)\.weight$")
LORA = re.compile(r"^diffusion_model\.layers\.(\d+)\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)\.lora_down\.weight$")


def load_quantizer(path):
    spec = importlib.util.spec_from_file_location("quantize_convrot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lora_deltas(path, strength):
    """{(block, module): fp32 delta} for every LoRA pair, alpha/rank and strength applied."""
    deltas = {}
    with safe_open(path, "pt") as f:
        keys = set(f.keys())
        for key in sorted(keys):
            if not key.endswith(".lora_down.weight"):
                continue
            match = LORA.match(key)
            if not match:
                raise SystemExit(f"LoRA key outside the DiT's block linears: {key}")
            stem = key[: -len(".lora_down.weight")]
            down = f.get_tensor(key).float()
            up = f.get_tensor(stem + ".lora_up.weight").float()
            rank = down.shape[0]
            alpha = f.get_tensor(stem + ".alpha").float().item() if stem + ".alpha" in keys else float(rank)
            deltas[(int(match.group(1)), match.group(2))] = (up @ down) * (strength * alpha / rank)
        unused = [k for k in keys if not (k.endswith(".lora_down.weight") or k.endswith(".lora_up.weight")
                                          or k.endswith(".alpha"))]
        if unused:
            raise SystemExit(f"LoRA tensors this bake does not apply: {unused[:6]}")
    return deltas


def quantize_file(base, deltas, quantizer, groupsize=256):
    out, worst, applied = {}, (1.0, ""), 0
    with safe_open(base, "pt") as f:
        keys = list(f.keys())
        blocks = sorted({int(m.group(1)) for k in keys if (m := BLOCK.match(k))})
        for key in keys:
            tensor = f.get_tensor(key)
            match = BLOCK.match(key)
            if not match:
                out[key] = tensor
                continue
            block, kind = int(match.group(1)), match.group(2)
            weight = tensor.float()
            if kind == "qkv":
                width = weight.shape[0] // 3
                for index, part in enumerate(("q", "k", "v")):
                    if (block, part) in deltas:
                        weight[index * width:(index + 1) * width] += deltas.pop((block, part))
                        applied += 1
            elif (block, kind) in deltas:
                weight += deltas.pop((block, kind))
                applied += 1
            q, scale, cos = quantizer.quantize(weight, groupsize, False)
            if cos <= 0.99:
                raise SystemExit(f"broken quantization of {key}: cos {cos:.5f}")
            worst = min(worst, (cos, key))
            stem = key[: -len(".weight")]
            out[key], out[stem + ".weight_scale"] = q, scale
            out[stem + ".comfy_quant"] = quantizer.blob({"format": "int8_tensorwise", "convrot": True,
                                                         "convrot_groupsize": groupsize})
    for block in blocks:
        out[f"layers.{block}.comfy_attention.config"] = quantizer.blob({"attention": "comfy_kitchen_int8"})
    if deltas:
        raise SystemExit(f"LoRA modules with no target in the base: {sorted(deltas)[:6]}")
    print(f"merged {applied} LoRA deltas; worst quantization cos {worst[0]:.6f} ({worst[1]})", flush=True)
    return out


def compare(out, reference):
    with safe_open(reference, "pt") as f:
        if set(f.keys()) != set(out):
            raise SystemExit(f"key sets differ from {reference}: {sorted(set(f.keys()) ^ set(out))[:6]}")
        same = total = 0
        for key in f.keys():
            ref = f.get_tensor(key)
            if ref.dtype == torch.int8:
                same += (ref == out[key]).sum().item()
                total += ref.numel()
    if not total:
        raise SystemExit(f"{reference} has no int8 tensors to compare against")
    print(f"unmerged base vs {reference}: int8 values equal {100 * same / total:.4f}%", flush=True)
    return same / total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("lora")
    parser.add_argument("output")
    parser.add_argument("--quantizer", required=True)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--compare")
    args = parser.parse_args()
    # The engine reads 1..64 (moss_baked_steps); anything else would only fail
    # once jobs ran on the file.
    if args.steps and not 1 <= args.steps <= 64:
        parser.error("--steps must be 1..64")
    torch.set_grad_enabled(False)
    quantizer = load_quantizer(args.quantizer)
    started = time.time()
    if args.compare:
        if compare(quantize_file(args.base, {}, quantizer), args.compare) < 0.999:
            raise SystemExit("the unmerged quantization does not reproduce the published file")
    out = quantize_file(args.base, lora_deltas(args.lora, args.strength), quantizer)
    metadata = {"foxburrow_moss_bake": f"{sha256(args.lora)}@{args.strength:g}"}
    if args.steps > 0:
        metadata["foxburrow_moss_steps"] = str(args.steps)
    save_file(out, args.output, metadata=metadata)
    print(f"{args.output}: {len(out)} tensors, metadata {metadata}, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
