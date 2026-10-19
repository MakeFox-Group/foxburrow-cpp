#!/usr/bin/env python3
"""A Qwen3(-Embedding) checkpoint to INT8 ConvRot (int8_convrot.hpp): every
decoder linear rotated by the block-diagonal normalised regular Hadamard the
burrow's kernel applies to its activations, then quantised per output row to
int8 with an fp32 scale; the embedding table and the norms stay bf16.

    quantize_qwen3_int8_convrot.py <source model dir> <output model dir>

The output directory gets model.safetensors (bare `layers.N...` names, as
Qwen3-Embedding's own; a linear's `.weight` I8 [N, K], `.weight_scale` F32
[N, 1] and `.comfy_quant`, its group as ComfyUI writes it) and the source's
config.json and tokenizer files. Since the rotation R is orthogonal and
symmetric, x W^T == (x R)(W R)^T: the kernel rotates x, the file holds W R.
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 256
LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def hadamard():
    """The 256x256 normalised regular Hadamard ComfyUI's comfy_kitchen builds:
    the 4-fold Kronecker power of h4, over sqrt(256)."""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h / 16.0


def tensors(src):
    index = src / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    for name in files:
        with safe_open(src / name, framework="pt") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    rotation = hadamard()
    assert torch.allclose(rotation @ rotation.T, torch.eye(GROUP, dtype=torch.float64), atol=1e-12)
    meta = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}).encode()
    out, worst = {}, 0.0
    for key, tensor in tensors(src):
        name = key.removeprefix("model.")
        # (an LM head is never read by an embedder: a source that has one untied leaves it out)
        if name.startswith("lm_head."):
            continue
        parts = name.removesuffix(".weight").split(".", 2)
        is_linear = name.startswith("layers.") and name.endswith(".weight") and len(parts) == 3 and parts[2] in LINEARS
        if not is_linear:
            out[name] = tensor.to(torch.bfloat16).contiguous()
            continue
        w = tensor.to(torch.float64)
        n, k = w.shape
        assert k % GROUP == 0, f"{name}: K {k} is not a multiple of {GROUP}"
        rotated = (w.reshape(n, k // GROUP, GROUP) @ rotation).reshape(n, k)
        scale = rotated.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        q = torch.round(rotated / scale).clamp(-127, 127)
        # (the error the rounding leaves, relative to the rotated row: a check, not a gate)
        err = ((q * scale - rotated).norm(dim=1) / rotated.norm(dim=1).clamp_min(1e-12)).max().item()
        worst = max(worst, err)
        base = name.removesuffix(".weight")
        out[base + ".weight"] = q.to(torch.int8).contiguous()
        out[base + ".weight_scale"] = scale.to(torch.float32).contiguous()
        out[base + ".comfy_quant"] = torch.frombuffer(bytearray(meta), dtype=torch.uint8).clone()
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt", "quantization": "int8_convrot_256"})
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "special_tokens_map.json", "generation_config.json", "config_sentence_transformers.json",
                 "modules.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    # (sentence-transformers' module directories, which modules.json names)
    for module in ("1_Pooling", "2_Normalize"):
        if (src / module).is_dir():
            shutil.copytree(src / module, dst / module, dirs_exist_ok=True)
    print(f"{len(out)} tensors to {dst / 'model.safetensors'}; worst row rounding error {worst:.4f}")


if __name__ == "__main__":
    main()
