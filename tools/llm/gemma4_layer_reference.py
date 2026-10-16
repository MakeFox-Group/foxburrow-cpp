#!/usr/bin/env python3
"""Each layer of our forward pass against Hugging Face's own decoder layer.

    ~/vllm/.venv/bin/python tools/llm/gemma4_layer_reference.py <bf16 model dir> <trace.pt>

The trace (gemma4_forward_check with a trace dir) holds the token ids, the
residual stream entering layer 0, and the stream after every layer. Each HF
Gemma4TextDecoderLayer is built from the bf16 checkpoint one layer at a time on
the GPU and run on OUR input to that layer, so a difference measures that one
layer's arithmetic, not drift carried in from earlier layers. Our weights are
the int4 conversion (lossless within bf16 rounding), so a small relative
difference (about 1e-3) is expected everywhere; a layer far above its
neighbours is a defect.
"""

import json
import sys

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding


def main():
    bf16_dir, trace_path = sys.argv[1], sys.argv[2]
    cfg = AutoConfig.from_pretrained(bf16_dir).text_config
    cfg._attn_implementation = "eager"
    data = torch.load(trace_path)
    ids, xs = data[0], data[1:]
    T = ids.numel()
    index = json.load(open(f"{bf16_dir}/model.safetensors.index.json"))["weight_map"]
    dev = torch.device("cuda")
    rot = Gemma4TextRotaryEmbedding(cfg).to(dev)
    pos = torch.arange(T, device=dev)[None]
    q = torch.arange(T, device=dev)[:, None]
    k = torch.arange(T, device=dev)[None, :]
    neg = torch.finfo(torch.bfloat16).min
    masks = {
        "full_attention": torch.where(k <= q, 0.0, neg),
        "sliding_attention": torch.where((k <= q) & (q - k < cfg.sliding_window), 0.0, neg),
    }
    worst = 0.0
    for layer_index in range(cfg.num_hidden_layers):
        layer = Gemma4TextDecoderLayer(cfg, layer_index).to(dev, torch.bfloat16)
        prefix = f"model.language_model.layers.{layer_index}."
        state = {}
        for key, file in index.items():
            if key.startswith(prefix):
                with safe_open(f"{bf16_dir}/{file}", "pt", device="cuda") as fh:
                    state[key[len(prefix):]] = fh.get_tensor(key)
        layer.load_state_dict(state, strict=True)
        layer_type = cfg.layer_types[layer_index]
        x = xs[layer_index].to(dev)[None]
        with torch.no_grad():
            cos_sin = rot(x, pos, layer_type)
            mask = masks[layer_type].to(torch.bfloat16)[None, None]
            y = layer(x, None, shared_kv_states={}, position_embeddings=cos_sin, attention_mask=mask, position_ids=pos)
        ours = xs[layer_index + 1].to(dev)[None]
        rel = ((y.float() - ours.float()).norm() / y.float().norm()).item()
        last = ((y[0, -1].float() - ours[0, -1].float()).norm() / y[0, -1].float().norm()).item()
        worst = max(worst, rel)
        print(f"layer {layer_index:2d} {layer_type:17s} relative difference {rel:.2e} (last token {last:.2e})", flush=True)
        del layer, state
        torch.cuda.empty_cache()
    print(f"worst {worst:.2e}")


if __name__ == "__main__":
    main()
