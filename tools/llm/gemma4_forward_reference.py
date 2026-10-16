#!/usr/bin/env python3
"""vLLM's logits for the same token ids as tools/gemma4_forward_check.cpp.

    ~/vllm/.venv/bin/python tools/llm/gemma4_forward_reference.py <model dir> <greedy tokens> <top k> < cases.jsonl > ref.jsonl

Writes the same shape as the C++ check: prompt_top[t] is the distribution
that predicts token t+1, greedy is the greedy continuation, greedy_top[g] is
the distribution that predicts greedy[g+1]. Logprobs are vLLM's raw ones (the
soft-capped logits, before any sampling transform). Text only.
"""

import json
import sys

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def top(entry, k):
    items = sorted(entry.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 1 << 30)
    return [[tid, lp.logprob] for tid, lp in items if lp.rank is not None and lp.rank <= k][:k]


def main():
    model_dir, greedy, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    cases = [json.loads(line) for line in sys.stdin if line.strip()]
    longest = max(len(c["ids"]) for c in cases) + greedy + 8
    llm = LLM(model=model_dir, max_model_len=longest, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 0, "audio": 0}, enable_prefix_caching=False,
              max_logprobs=k)
    params = SamplingParams(temperature=0.0, max_tokens=greedy, logprobs=k, prompt_logprobs=k,
                            stop_token_ids=[1, 106, 50])
    outputs = llm.generate([TokensPrompt(prompt_token_ids=c["ids"]) for c in cases], params)
    for out in outputs:
        prompt_lp = out.prompt_logprobs
        prompt_top = [top(prompt_lp[i], k) for i in range(1, len(prompt_lp))]
        gen = out.outputs[0]
        steps = [top(e, k) for e in gen.logprobs]
        # gen.logprobs[0] predicts greedy[0], which the C++ side reports as the
        # last prompt position; the rest predict greedy[1:].
        prompt_top.append(steps[0] if steps else [])
        print(json.dumps({"prompt_top": prompt_top, "greedy": list(gen.token_ids), "greedy_top": steps[1:]}), flush=True)


if __name__ == "__main__":
    main()
