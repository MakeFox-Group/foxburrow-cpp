#!/usr/bin/env python3
"""Reference output for tools/gemma4_text_check.cpp.

Run with the vLLM venv on maltose-gpuvm (it has transformers and vLLM):

    ~/vllm/.venv/bin/python tools/llm/gemma4_text_reference.py <model dir> < cases.jsonl > ref.jsonl

The tokenizer is Hugging Face's own, the template is rendered by
transformers' apply_chat_template, and messages pass through vLLM's own
_postprocess_messages, so nothing here restates the C++ port's reading of
either. The one step written out by hand is vLLM's "openai" content format
(each part wrapped as {"type": "text"} / {"type": "image"}, a tool message's
text parts joined with "\\n"), whose vLLM function needs a live model config.
Our two deliberate extensions (image_embeds parts as images, and earlier
reasoning taken from reasoning_content / reasoning_details as well as
reasoning) are applied the same way here, so they do not show as mismatches.
"""

import json
import sys

from transformers import AutoTokenizer
from vllm.entrypoints.chat_utils import _postprocess_messages

TEXT_TYPES = ("text", "input_text", "output_text")
IMAGE_TYPES = ("image_url", "input_image", "image_embeds")


def normalize(messages):
    out = []
    for m in messages:
        role = m["role"]
        content = m.get("content")
        if content is None:
            content = []
        elif isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append({"type": "text", "text": p})
                continue
            t = p["type"]
            if t in TEXT_TYPES:
                if p.get("text") is not None:
                    parts.append({"type": "text", "text": p["text"]})
            elif t == "refusal":
                if p.get("refusal") is not None:
                    parts.append({"type": "text", "text": p["refusal"]})
            elif t in IMAGE_TYPES:
                parts.append({"type": "image"})
            else:
                raise ValueError(f"unsupported content part type: {t}")
        r = {"role": role, "content": parts}
        if role == "assistant":
            if m.get("tool_calls") is not None:
                r["tool_calls"] = [json.loads(json.dumps(c)) for c in m["tool_calls"]]
            reasoning = m.get("reasoning")
            if not isinstance(reasoning, str):
                reasoning = m.get("reasoning_content")
            if not isinstance(reasoning, str):
                details = m.get("reasoning_details")
                if isinstance(details, list):
                    reasoning = "".join(d["text"] for d in details if isinstance(d, dict) and isinstance(d.get("text"), str))
            if isinstance(reasoning, str) and reasoning:
                r["reasoning"] = reasoning
                r["reasoning_content"] = reasoning
        elif role == "tool":
            if "tool_call_id" in m:
                r["tool_call_id"] = m["tool_call_id"]
            if all(p["type"] == "text" for p in parts):
                r["content"] = "\n".join(p["text"] for p in parts)
        if isinstance(m.get("name"), str):
            r["name"] = m["name"]
        out.append(r)
    _postprocess_messages(out)
    return out


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            if "text" in case:
                out = {"ids": tok.encode(case["text"], add_special_tokens=False)}
            elif "decode" in case:
                text = tok.decode(case["decode"], skip_special_tokens=False)
                out = {"text": text, "stream": text}
            else:
                kwargs = {"enable_thinking": case.get("enable_thinking", False)}
                tools = case.get("tools") or None
                prompt = tok.apply_chat_template(
                    normalize(case["messages"]), tools=tools, tokenize=False,
                    add_generation_prompt=case.get("add_generation_prompt", True), **kwargs)
                out = {"prompt": prompt, "ids": tok.encode(prompt, add_special_tokens=False)}
        except Exception as e:  # noqa: BLE001 - a refused case is part of the comparison
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
