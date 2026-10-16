#!/usr/bin/env python3
"""Compare two forward-check outputs (ours, reference), case by case.

    python3 tools/llm/gemma4_forward_compare.py ref.jsonl ours.jsonl

For each case: top-1 agreement over the prompt positions, the mean and
largest |logprob difference| over the top-5 ids both sides list, and how many
greedy tokens agree before the first difference.
"""

import json
import sys


def main():
    ref = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    ours = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
    if len(ref) != len(ours):
        sys.exit(f"case count differs: {len(ref)} vs {len(ours)}")
    worst_ok = True
    for n, (r, o) in enumerate(zip(ref, ours)):
        rp, op = r["prompt_top"], o["prompt_top"]
        positions = min(len(rp), len(op))
        top1 = sum(1 for t in range(positions) if rp[t] and op[t] and rp[t][0][0] == op[t][0][0])
        diffs = []
        for t in range(positions):
            rd = {tid: lp for tid, lp in rp[t][:5]}
            for tid, lp in op[t][:5]:
                if tid in rd:
                    diffs.append(abs(rd[tid] - lp))
        rg, og = r["greedy"], o["greedy"]
        agree = 0
        while agree < min(len(rg), len(og)) and rg[agree] == og[agree]:
            agree += 1
        mean = sum(diffs) / len(diffs) if diffs else float("nan")
        worst = max(diffs) if diffs else float("nan")
        print(f"case {n}: positions {positions}, top-1 {top1}/{positions}, top-5 |dlogprob| mean {mean:.4f} max {worst:.4f}, "
              f"greedy {agree}/{min(len(rg), len(og))} agree"
              + (f", prefill {o.get('prefill_ms', 0):.0f} ms, decode {o.get('decode_ms_per_token', 0):.0f} ms/token" if "prefill_ms" in o else ""))
        worst_ok = worst_ok and top1 == positions and agree == min(len(rg), len(og))
    sys.exit(0 if worst_ok else 1)


if __name__ == "__main__":
    main()
